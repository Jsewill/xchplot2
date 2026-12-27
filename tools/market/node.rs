//! The peer never supplies confirmation data. Ask our own Chia full node
//! for the genesis, sync state, deposit, depth and CAT parent spend. There
//! are no wallet RPC calls in the market.
use super::{
    fees::{Pending, Rates, SAMPLE, TARGETS},
    node_reader::Reader,
    settlement::{asset_hash, Ticket},
    terms::*,
    ContextHost,
};
use crate::desktop::{Cancelled, Process};
use anyhow::{bail, ensure, Context, Result};
use coin_protocol::{Bytes32, Coin, CoinSpend, SpendBundle};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::ffi::CStr;
use std::io::{Read, Seek};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

const CONFIRMATIONS: u64 = 6;

#[derive(Clone, clap::Args, Default)]
pub struct Config {
    /// Path to the installed Chia CLI. Automatic if omitted.
    #[arg(long, global = true, value_name = "FILE")]
    pub chia_executable: Option<PathBuf>,
    /// Chia configuration folder. Defaults to the Chia CLI's own selection.
    #[arg(long, global = true, value_name = "DIR")]
    pub chia_root: Option<PathBuf>,
}

pub struct Node {
    exe: PathBuf,
    root: Option<PathBuf>,
    network: Network,
    cancelled: Cancelled,
    // Multiple orders can be funded and delivered concurrently. Share the
    // local CLI slot instead of starting one Chia process per provider.
    cli: Mutex<Option<Reader>>,
}

#[derive(Clone, Deserialize)]
struct Record {
    coin: Coin,
    confirmed_block_index: u64,
    spent_block_index: u64,
}

#[derive(Deserialize)]
struct Peak {
    height: u64,
    timestamp: Option<u64>,
    prev_transaction_block_height: Option<u64>,
}

impl Peak {
    fn transaction_height(&self) -> Result<u64> {
        if self.timestamp.is_some() {
            return Ok(self.height);
        }
        self.prev_transaction_block_height
            .filter(|&h| h < self.height)
            .context(
                "The node didn't report its most recent transaction block. Check sync and retry.",
            )
    }
}

#[derive(Clone, Copy)]
struct ChainClock {
    height: u64,
    transaction_height: u64,
    timestamp: u64,
}

#[derive(Clone)]
pub struct Deposit {
    pub coin: Coin,
    pub parent: Option<CoinSpend>,
    pub spent: bool,
    pub confirmed: bool,
    pub seconds_left: u64,
    pub undo_until: Option<u64>,
}

#[derive(Clone, Default)]
pub struct Invoice {
    pub payments: Vec<Deposit>,
    pub allowances: Vec<Deposit>,
}

pub struct Observed {
    pub payment: Option<Deposit>,
    pub allowance: Option<Deposit>,
}

pub struct Outcome {
    pub paid: u64,
    pub returned: u64,
    pub fee: u64,
}

/// The caller may have spent several blocks reading the review screen.
pub enum Deadline {
    Undo(u64),
    Payout(u64),
    Refund,
}

impl Deposit {
    pub fn active(&self) -> Result<bool> {
        ensure!(
            !self.spent,
            "This payment has already been spent. Check the order status before resuming."
        );
        ensure!(self.seconds_left > 0, "The payment deadline has passed on the blockchain. Do not pay again. The buyer can review a refund.");
        Ok(self.confirmed && self.undo_until.is_none())
    }
}

impl Node {
    pub fn open(ctx: &ContextHost) -> Result<Self> {
        let exe = if let Some(exe) = &ctx.node.chia_executable {
            exe.canonicalize()
                .context("Cannot find --chia-executable. Choose the installed Chia CLI.")?
        } else {
            let mut buf = vec![0 as std::ffi::c_char; 32768];
            ensure!((ctx.host.host_path)(std::ptr::null(),false,buf.as_mut_ptr(),buf.len()) && buf[0]!=0,
                "A paid order needs the Chia CLI and a synced testnet node. Set --chia-executable FILE or try {} demo without a node.", ctx.command());
            // The host's executable finder returns a terminated UTF-8 path.
            PathBuf::from(unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str()?)
        };
        let node = Self {
            cli: Mutex::new(Reader::start(&exe, ctx.node.chia_root.as_deref())),
            exe,
            root: ctx.node.chia_root.clone(),
            network: ctx.network,
            cancelled: ctx.host.cancelled,
        };
        node.peak()?;
        Ok(node)
    }

    fn rpc(&self, method: &str, body: Value) -> Result<Value> {
        let mut slot = self
            .cli
            .lock()
            .map_err(|_| anyhow::anyhow!("Chia request interrupted"))?;
        ensure!(!(self.cancelled)(), "Cancelled");
        let start = Instant::now();
        let result =
            if let Some(reader) = slot.as_ref().filter(|_| method.starts_with("get_")) {
                if let Some(value) = reader.read(method, &body, || {
                    (self.cancelled)() || start.elapsed() >= Duration::from_secs(30)
                }) {
                    value
                } else {
                    // Retry only a read. A spend always runs exactly once via the CLI.
                    *slot = None;
                    ensure!(!(self.cancelled)(), "Cancelled");
                    ensure!(start.elapsed() < Duration::from_secs(30),
                    "Chia full node took too long to answer {method}. Check the node, then retry.");
                    self.invoke(method, body, start)?
                }
            } else {
                self.invoke(method, body, start)?
            };
        ensure!(
            result["success"] == true,
            "The local Chia node rejected {method}. Check the selected network and node log."
        );
        Ok(result)
    }

    fn invoke(&self, method: &str, body: Value, start: Instant) -> Result<Value> {
        let mut cmd = Command::new(&self.exe);
        if let Some(root) = &self.root {
            cmd.arg("--root-path").arg(root);
        }
        let mut out = tempfile::tempfile()?;
        let mut err = tempfile::tempfile()?;
        let mut child = Process(
            cmd.args(["rpc", "full_node", method])
                .arg(body.to_string())
                .stdin(Stdio::null())
                .stdout(out.try_clone()?)
                .stderr(err.try_clone()?)
                .spawn()
                .with_context(|| {
                    format!(
                        "Cannot run {}. Check --chia-executable.",
                        self.exe.display()
                    )
                })?,
        );
        loop {
            ensure!(!(self.cancelled)(), "Cancelled");
            if let Some(status) = child.0.try_wait()? {
                if !status.success() {
                    err.rewind()?;
                    let mut msg = Vec::new();
                    err.take(512).read_to_end(&mut msg)?;
                    let msg = String::from_utf8_lossy(&msg)
                        .chars()
                        .filter(|c| !c.is_control())
                        .collect::<String>();
                    bail!(
                        "chia rpc full_node {method} failed. Check the node and --chia-root. {msg}"
                    )
                }
                break;
            }
            ensure!(
                start.elapsed() < Duration::from_secs(30),
                "Chia full node took too long to answer {method}. Check the node, then retry."
            );
            thread::sleep(Duration::from_millis(20));
        }
        out.rewind()?;
        serde_json::from_reader(out.take(8 << 20))
            .with_context(|| format!("Invalid reply from chia rpc full_node {method}"))
    }

    fn peak(&self) -> Result<Peak> {
        let info = self.rpc("get_network_info", json!({}))?;
        let network = info["network_name"].as_str().unwrap_or_default();
        let genesis = info["genesis_challenge"]
            .as_str()
            .context("Missing Chia genesis challenge")?;
        let matches = match self.network {
            Network::Testnet11 => network == "testnet11",
            Network::Simulator => network == "simulator" || network == "simulator0",
        };
        ensure!(matches && parse_id(genesis)?==self.network.genesis() && info["network_prefix"]=="txch",
            "Wrong Chia network. Select the {:?} node with --chia-root. Mainnet payments are disabled.",self.network);
        let raw = self.rpc("get_blockchain_state", json!({}))?;
        let state = &raw["blockchain_state"];
        ensure!(
            state["sync"]["synced"] == true && state["sync"]["sync_mode"] == false,
            "Let the Chia full node finish syncing before continuing this order."
        );
        serde_json::from_value(state["peak"].clone())
            .context("Cannot determine the local Chia block height")
    }

    // Time conditions on the next spend use the last transaction block.
    // Several ordinary blocks can pass without advancing this clock.
    fn clock(&self, peak: &Peak) -> Result<ChainClock> {
        if let Some(timestamp) = peak.timestamp {
            return Ok(ChainClock {
                height: peak.height,
                transaction_height: peak.height,
                timestamp,
            });
        }
        let height = peak.transaction_height()?;
        let reply = self.rpc("get_block_record_by_height", json!({"height":height}))?;
        let block = &reply["block_record"];
        ensure!(
            block["height"] == height,
            "Transaction block changed. Check the node and retry."
        );
        let timestamp = block["timestamp"]
            .as_u64()
            .context("Cannot check the refund time on this node. Check sync and retry.")?;
        Ok(ChainClock {
            height: peak.height,
            transaction_height: height,
            timestamp,
        })
    }

    pub fn rates(&self) -> Result<Rates> {
        let reply = self.rpc("get_fee_estimate", json!({"cost":SAMPLE,"target_times":TARGETS}))
            .context("Cannot get network fee estimates. Check your node or choose an explicit --fee when closing an order.")?;
        Rates::from_node(
            self.network,
            serde_json::from_value(reply)
                .context("Missing fee estimates. Check sync and your Chia version.")?,
        )
    }

    pub fn pending(&self, coin: Coin) -> Result<Option<Pending>> {
        let reply = self.rpc(
            "get_mempool_items_by_coin_name",
            json!({"coin_name":coin.coin_id()}),
        )?;
        let mut items: Vec<Pending> = serde_json::from_value(reply["mempool_items"].clone())
            .context("Cannot check pending payments. Check your Chia node before resubmitting.")?;
        ensure!(
            items.len() <= 1,
            "Several transactions are pending for this deposit. Wait for confirmation."
        );
        Ok(items.pop())
    }

    pub fn deposits(&self, ticket: &Ticket<'_>) -> Result<Invoice> {
        self.lookup(std::slice::from_ref(ticket))?
            .pop()
            .context("Missing invoice")
    }

    /// A wallet order has a different invoice for every file. Keep the
    /// query within the CLI argument limit even for large orders on Windows.
    pub fn lookup(&self, tickets: &[Ticket<'_>]) -> Result<Vec<Invoice>> {
        if tickets.is_empty() {
            return Ok(Vec::new());
        }
        let peak = self.peak()?;
        let mut clock = None;
        let mut result = Vec::with_capacity(tickets.len());
        let chunk_size = if tickets.iter().any(|t| t.fee_note.is_some()) {
            64
        } else {
            128
        };
        for chunk in tickets.chunks(chunk_size) {
            let mut hashes = Vec::with_capacity(128);
            let mut positions = HashMap::new();
            for (i, ticket) in chunk.iter().enumerate() {
                hashes.push(ticket.puzzle_hash);
                positions.insert(ticket.puzzle_hash, (i, false));
                if let Some(note) = &ticket.fee_note {
                    hashes.push(note.puzzle_hash);
                    positions.insert(note.puzzle_hash, (i, true));
                }
            }
            ensure!(
                positions.len() == hashes.len(),
                "Duplicate invoice in order"
            );
            let reply = if let [hash] = hashes.as_slice() {
                self.rpc(
                    "get_coin_records_by_puzzle_hash",
                    json!({"puzzle_hash":hash,"include_spent_coins":true}),
                )?
            } else {
                self.rpc(
                    "get_coin_records_by_puzzle_hashes",
                    json!({"puzzle_hashes":hashes,"include_spent_coins":true}),
                )?
            };
            let records: Vec<Record> = serde_json::from_value(reply["coin_records"].clone())?;
            let mut grouped = vec![Invoice::default(); chunk.len()];
            for record in records {
                let &(index, allowance) = positions
                    .get(&record.coin.puzzle_hash)
                    .context("Full node returned a different puzzle hash")?;
                let time = match clock {
                    Some(time) => time,
                    None => *clock.insert(self.clock(&peak)?),
                };
                let group = &mut grouped[index];
                let deposits = if allowance {
                    &mut group.allowances
                } else {
                    &mut group.payments
                };
                deposits.push(self.deposit(&chunk[index], time, record, allowance)?);
            }
            for mut invoice in grouped {
                invoice.payments.sort_by_key(|d| d.coin.coin_id());
                invoice.allowances.sort_by_key(|d| d.coin.coin_id());
                result.push(invoice);
            }
        }
        Ok(result)
    }

    fn deposit(
        &self,
        ticket: &Ticket<'_>,
        clock: ChainClock,
        record: Record,
        allowance: bool,
    ) -> Result<Deposit> {
        let coin = record.coin;
        let spent = record.spent_block_index != 0;
        let block = if spent {
            record.spent_block_index
        } else {
            record.confirmed_block_index
        };
        let confirmed = block > 0 && block.saturating_add(CONFIRMATIONS - 1) <= clock.height;
        let seconds_left = ticket.deadline.saturating_sub(clock.timestamp);
        let cutoff = record
            .confirmed_block_index
            .saturating_add(ticket.undo_blocks);
        let undo_until = (!spent
            && seconds_left > 0
            && ticket.undo_blocks > 0
            && coin.amount
                == if allowance {
                    ticket.order.fee_allowance
                } else {
                    ticket.amount
                }
            && clock.transaction_height < cutoff)
            .then_some(cutoff);
        let parent = if !allowance
            && ticket.inner_hash != ticket.puzzle_hash
            && !spent
            && (confirmed || undo_until.is_some())
        {
            let parent = self.rpc(
                "get_puzzle_and_solution",
                json!({"coin_id":coin.parent_coin_info,"height":record.confirmed_block_index}),
            )?;
            let spend: CoinSpend = serde_json::from_value(parent["coin_solution"].clone())?;
            ticket.check_parent(coin, &spend)?;
            Some(spend)
        } else {
            None
        };
        Ok(Deposit {
            coin,
            parent,
            spent,
            confirmed,
            seconds_left,
            undo_until,
        })
    }

    pub fn payment(
        &self,
        ticket: &Ticket<'_>,
        expected: Option<Bytes32>,
        expected_allowance: Option<Bytes32>,
    ) -> Result<Observed> {
        let deposits = self.deposits(ticket)?;
        let payment = self.matching(ticket, &deposits.payments, expected, false)?;
        let allowance = self.matching(ticket, &deposits.allowances, expected_allowance, true)?;
        Ok(Observed { payment, allowance })
    }

    // When stopping an order without a named deposit, an incorrect transfer
    // can already have been refunded. Never treat it as an empty invoice
    // when the buyer is looking for payment instructions.
    pub fn payment_for_cancellation(&self, ticket: &Ticket<'_>) -> Result<Observed> {
        let invoice = self.deposits(ticket)?;
        let remaining = |entries: &[Deposit], amount: u64, allowance: bool| {
            if entries.iter().any(|d| d.coin.amount == amount) {
                return self.matching(ticket, entries, None, allowance);
            }
            for deposit in entries {
                ensure!(
                    deposit.spent
                        && deposit.confirmed
                        && self.outcome(ticket.order, deposit, allowance)?.paid == 0,
                    "Check the return of the incorrect deposit before stopping this order."
                );
            }
            Ok(None)
        };
        Ok(Observed {
            payment: remaining(&invoice.payments, ticket.amount, false)?,
            allowance: remaining(&invoice.allowances, ticket.order.fee_allowance, true)?,
        })
    }

    fn matching(
        &self,
        ticket: &Ticket<'_>,
        deposits: &[Deposit],
        expected: Option<Bytes32>,
        allowance: bool,
    ) -> Result<Option<Deposit>> {
        let amount = if allowance {
            ticket.order.fee_allowance
        } else {
            ticket.amount
        };
        let mut matching = deposits.iter().filter(|d| {
            d.coin.amount == amount && expected.is_none_or(|id| id == d.coin.coin_id())
        });
        let Some(found) = matching.next() else {
            ensure!(deposits.is_empty(), "Deposit does not match this invoice. Do not send more. Check the order and use market refund for an incorrect amount.");
            return Ok(None);
        };
        // An undo from another terminal can leave the buyer pointing at a
        // spent coin. Do not close the order over another open deposit or
        // replace the saved coin with it.
        let other_open = ticket.order.payment == Payment::Escrow
            && expected.is_some()
            && found.spent
            && deposits.iter().any(|d| d.coin.amount == amount && !d.spent);
        if matching.next().is_some() || other_open {
            // Never replace a coin already pinned by either party. A buyer
            // who returned an accidental duplicate can resume once the node
            // proves every other matching deposit went back in full.
            let duplicate = "Several deposits match. Do not send more. Check market status --chain. For a fresh duplicate, use market undo with --coin. Otherwise review market refund after the deadline.";
            ensure!(
                expected.is_none() && ticket.order.payment == Payment::Escrow,
                "{duplicate}"
            );
            let mut open = None;
            for deposit in deposits.iter().filter(|d| d.coin.amount == amount) {
                if deposit.spent {
                    ensure!(
                        deposit.confirmed
                            && self.outcome(ticket.order, deposit, allowance)?.paid == 0,
                        "{duplicate}"
                    );
                } else {
                    ensure!(open.replace(deposit).is_none(), "{duplicate}");
                }
            }
            return Ok(Some(open.unwrap_or(found).clone()));
        }
        Ok(Some(found.clone()))
    }

    pub fn outcome(&self, order: &Order, deposit: &Deposit, allowance: bool) -> Result<Outcome> {
        ensure!(
            deposit.spent && deposit.confirmed,
            "The settlement has not confirmed yet"
        );
        let reply = self.rpc(
            "get_coin_records_by_parent_ids",
            json!({
                "parent_ids":[deposit.coin.coin_id()], "include_spent_coins":true
            }),
        )?;
        let outputs: Vec<Record> = serde_json::from_value(reply["coin_records"].clone())?;
        let asset = if allowance {
            Asset::Xch
        } else {
            order.offer().asset
        };
        let payout = asset_hash(asset, order.offer().payout);
        let refund = asset_hash(asset, order.refund);
        let mut paid = 0u64;
        let mut total = 0u64;
        for r in outputs {
            ensure!(
                r.coin.parent_coin_info == deposit.coin.coin_id(),
                "Wrong payment parent"
            );
            let addr = r.coin.puzzle_hash;
            ensure!(
                (!allowance && addr == payout) || addr == refund,
                "Unrecognized settlement output"
            );
            if addr == payout {
                paid = paid
                    .checked_add(r.coin.amount)
                    .context("Payment overflow")?;
            }
            total = total
                .checked_add(r.coin.amount)
                .context("Output overflow")?;
        }
        let fee = deposit
            .coin
            .amount
            .checked_sub(total)
            .context("Settlement outputs exceed the deposit")?;
        ensure!(
            fee <= order.fee_allowance && (asset == Asset::Xch || fee == 0),
            "Incomplete settlement outputs"
        );
        Ok(Outcome {
            paid,
            returned: total - paid,
            fee,
        })
    }

    pub fn submit(&self, bundle: &SpendBundle, deadline: Deadline) -> Result<Bytes32> {
        let peak = self.peak()?;
        match deadline {
            Deadline::Undo(cutoff) => ensure!(peak.transaction_height()? < cutoff,
                "The undo window closed during review. Nothing submitted. Use market cancel to stop further work."),
            Deadline::Payout(cutoff) => ensure!(self.clock(&peak)?.timestamp < cutoff,
                "The payout deadline passed during review. No further transactions submitted. The buyer can review a refund."),
            Deadline::Refund => {}
        }
        // chia-protocol emits variable-length Program values as bare hex.
        // The reference full-node RPC requires a 0x prefix on both programs.
        let spends: Vec<_> = bundle
            .coin_spends
            .iter()
            .map(|spend| {
                json!({
                    "coin":spend.coin,
                    "puzzle_reveal":format!("0x{}",hex::encode(spend.puzzle_reveal.as_ref())),
                    "solution":format!("0x{}",hex::encode(spend.solution.as_ref())),
                })
            })
            .collect();
        let result = self.rpc(
            "push_tx",
            json!({"spend_bundle":{
                "coin_spends":spends,
                "aggregated_signature":bundle.aggregated_signature,
            }}),
        )?;
        ensure!(
            result["status"] == "SUCCESS",
            "The node has not accepted the spend yet. Check status before resubmitting."
        );
        Ok(bundle.name())
    }
}
