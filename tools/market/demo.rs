//! No account state, real keys, farm, Chia node or external network. This
//! uses the actual pool, producer, buyer, publication and receipt paths.
use super::{
    exchange::{Chain, Customer, Provider},
    ledger::Record,
    plot::{self, Destination, Keys, Resources},
    pool, purchase,
    settlement::{Action, Ticket, UNDO_BLOCKS},
    store::Store,
    terms::*,
    transport::*,
    ContextHost,
};
use anyhow::{anyhow, ensure, Context, Result};
use chia_bls::SecretKey;
use clvm_traits::FromClvm;
use clvmr::{run_program, serde::node_from_bytes, Allocator, ChiaDialect, MEMPOOL_MODE};
use coin_bls::{aggregate_verify, PublicKey};
use coin_protocol::{Bytes32, SpendBundle};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

fn check_spend(bundle: &SpendBundle, payout: Bytes32, price: u64) -> Result<()> {
    let mut a = Allocator::new();
    let spend = &bundle.coin_spends[0];
    let puzzle = node_from_bytes(&mut a, spend.puzzle_reveal.as_ref())?;
    let solution = node_from_bytes(&mut a, spend.solution.as_ref())?;
    let result = run_program(
        &mut a,
        &ChiaDialect::new(MEMPOOL_MODE),
        puzzle,
        solution,
        10_000_000,
    )?;
    let mut signed = Vec::new();
    let mut amounts = Vec::new();
    for row in Vec::<clvmr::NodePtr>::from_clvm(&a, result.1)? {
        let items = Vec::<clvmr::NodePtr>::from_clvm(&a, row)?;
        match u8::from_clvm(&a, items[0])? {
            50 => {
                let mut message = a.atom(items[2]).as_ref().to_vec();
                message.extend_from_slice(spend.coin.coin_id().as_ref());
                message.extend_from_slice(Network::Simulator.signature_domain().as_ref());
                signed.push((PublicKey::from_clvm(&a, items[1])?, message));
            }
            51 => amounts.push((
                Bytes32::from_clvm(&a, items[1])?,
                u64::from_clvm(&a, items[2])?,
            )),
            73 => ensure!(
                u64::from_clvm(&a, items[1])? == spend.coin.amount,
                "Incorrect deposit"
            ),
            82 => ensure!(
                u64::from_clvm(&a, items[1])? == UNDO_BLOCKS,
                "Unexpected undo window"
            ),
            85 => ensure!(u64::from_clvm(&a, items[1])? > now(), "Demo expired"),
            _ => anyhow::bail!("Unexpected payment condition"),
        }
    }
    ensure!(
        amounts == [(payout, price)],
        "Unexpected payment destination or amount"
    );
    ensure!(
        signed.len() == 2
            && aggregate_verify(
                &bundle.aggregated_signature,
                signed
                    .iter()
                    .map(|(key, message)| (key, message.as_slice()))
            ),
        "Receipt signatures did not match the payment conditions"
    );
    Ok(())
}

pub fn run(ctx: &ContextHost, direct: bool) -> Result<()> {
    println!("Paid compute demo  /  This computer only  /  Simulated funds");
    let root = tempfile::tempdir()?;
    let make = |name: &str| -> Result<Store> {
        let folder = root.path().join(name);
        std::fs::create_dir(&folder)?;
        Store::at(folder, true)
    };
    let provider = make("provider")?;
    let customer = make("buyer")?;
    let board = make("pool")?;
    let server = TcpListener::bind("127.0.0.1:0")?;
    server.set_nonblocking(true)?;
    let addr = server.local_addr()?;
    let worker = Listener::new(&provider.identity, direct)?;
    let directory = Listener::new(&board.identity, true)?;
    let link = if direct {
        worker.link(addr, Role::Provider)?
    } else {
        directory.link(addr, Role::Pool)?
    };
    let key = provider.identity.key();
    let network = Network::Simulator;
    let members = if ctx.groups { 2 } else { 1 };
    let terms = Offer {
        network,
        plot_format: PLOT_FORMAT.into(),
        pool: link.pool_id()?,
        endpoint: Endpoint {
            addr,
            pin: worker.pin(),
        },
        provider: key.public_key(),
        payout: random()?,
        asset: Asset::Xch,
        price: 10_000_000_000,
        strength: 2,
        capacity: u32::from(members),
        max_group: members,
        accepts_wallet: false,
        available: true,
        expires: now() + OFFER_LIFETIME,
    };
    let stop = AtomicBool::new(false);
    let producer = plot::engine(ctx, Some(root.path()))?;
    let resources = Resources::practice();
    let socket = if direct {
        Some(server.try_clone()?)
    } else {
        None
    };
    let (proofs, amount) = thread::scope(|scope| -> Result<(u64, u64)> {
        let board_task = if direct {
            None
        } else {
            let stop = &stop;
            Some(scope.spawn(move || {
                pool::serve(
                    server,
                    directory,
                    network,
                    vec![],
                    Default::default(),
                    || stop.load(Ordering::Relaxed),
                )
            }))
        };
        let seller = scope.spawn(|| -> Result<()> {
            let mut seller = Provider {
                ctx,
                store: &provider,
                chain: Chain::Demo,
                engine: &producer,
                limits: &resources,
                terms: terms.clone(),
                active: None,
                product: None,
                served: 0,
                continuous: false,
                auto_settle: false,
            };
            while !stop.load(Ordering::Relaxed) && !producer.closing() && seller.served == 0 {
                let stream = if let Some(ref socket) = socket {
                    match socket.accept() {
                        Ok((stream, _)) => stream,
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(10));
                            continue;
                        }
                        Err(e) => return Err(e.into()),
                    }
                } else {
                    let Some(stream) = pool::wait(link, seller.quote()?, &key, || {
                        producer.closing() || stop.load(Ordering::Relaxed)
                    })?
                    else {
                        continue;
                    };
                    stream
                };
                seller
                    .serve(&worker, stream, None)
                    .context("Serving the local order")?;
            }
            Ok(())
        });
        let order = (|| -> Result<Bytes32> {
            let quote = if direct {
                super::exchange::direct(link, network)?
            } else {
                let start = Instant::now();
                loop {
                    if let Some(quote) = pool::offers(link, network)?.0.pop() {
                        break quote;
                    }
                    ensure!(
                        start.elapsed() < Duration::from_secs(10) && !seller.is_finished(),
                        "Demo provider did not appear"
                    );
                    thread::sleep(Duration::from_millis(40));
                }
            };
            println!(
                "\n  1   {}. Ordering {} k18 members at {} each…",
                if direct {
                    "Direct connection"
                } else {
                    "Matched one provider in a private pool"
                },
                members,
                quote.body.asset.display(quote.body.price)
            );
            let keys = Keys::new(
                SecretKey::from_seed(random()?.as_ref()).public_key(),
                random()?,
                1,
            )?;
            let order = Order {
                work: Work::Files {
                    groups: keys.groups(quote.body.strength),
                    members,
                    collection: 0,
                },
                quote,
                buyer: customer.identity.key().public_key(),
                refund: random()?,
                payment: Payment::Escrow,
                fee_allowance: 0,
                deliver_by: now() + 600,
            };
            let record = purchase::create(
                &customer,
                order,
                link,
                !direct,
                false,
                super::ledger::Target::Plots(keys),
                Destination::open(ctx, root.path())?,
            )?;
            let mut buyer = Customer::new(&customer, ctx, record);
            purchase::run(ctx, &mut buyer, Chain::Demo, false)?;
            buyer.record.id()
        })();
        stop.store(true, Ordering::Relaxed);
        let provider_result = seller.join().map_err(|_| anyhow!("Provider stopped"))?;
        if let Some(task) = board_task {
            task.join().map_err(|_| anyhow!("Demo pool stopped"))??;
        }
        provider_result?;
        let id = order.context("Completing the local purchase")?;
        let saved = Record::load(&provider, id)?;
        let receipt = &saved
            .completed
            .first()
            .context("Missing receipt")?
            .acceptance
            .body;
        let contract = Ticket::new(saved.order(), 0)?;
        let bundle = contract.spend(
            receipt.deposit,
            None,
            Action::Pay(
                receipt
                    .authorization
                    .as_ref()
                    .context("Missing buyer signature")?,
                &key,
            ),
        )?;
        check_spend(&bundle, terms.payout, contract.amount)?;
        println!(
            "  4   Receipt accepted. The provider would receive {}.",
            terms.asset.display(contract.amount)
        );
        let buyer = Record::load(&customer, id)?;
        let file = buyer
            .buyer()?
            .files
            .first()
            .context("Missing verified file")?;
        Ok((file.proofs, contract.amount))
    })?;
    drop((customer, provider, board, producer));
    root.close()?;
    ctx.event(
        "demo",
        serde_json::json!({
            "network": network, "direct": direct, "members": members, "k": network.k(),
            "proofs": proofs, "asset": terms.asset.label(), "price": terms.asset.units(terms.price),
            "paid": terms.asset.units(amount)
        }),
    );
    println!("\nDone. Temporary files removed. No wallet was accessed.");
    Ok(())
}
