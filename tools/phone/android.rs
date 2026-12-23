//! A disposable, approval-only broker. All requests that change its state
//! come from the loopback dashboard. External pools keep their own policies.
use super::checks::{manifest, Engine, Process};
use super::{Result, MIB};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

pub(super) struct Pool {
    broker: String,
    id: String,
    note: String,
    // A process handle belongs only to an isolated broker we launched.
    process: Option<Mutex<Process>>,
    state: Mutex<State>,
    pub cancel: AtomicBool,
}
struct State {
    verified: BTreeSet<String>,
    result: Value,
    started: Instant,
    approved: bool,
}

fn number(v: &Value) -> Result<u64> {
    v.as_u64()
        .ok_or_else(|| "Incomplete broker statistics. Reconnect the phone.".into())
}
fn workers(v: &Value) -> Result<&[Value]> {
    v["workers"]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| "Waiting for the phone broker.".into())
}
fn ready(worker: &Value, checked: bool) -> bool {
    let hw = &worker["hardware"];
    let Some(offered) = hw["partition"]["host_bytes"].as_u64() else {
        return false;
    };
    let Some(standing) = hw["standing_host_bytes"].as_u64() else {
        return false;
    };
    checked
        && worker["admission"] == "accepting"
        && offered > 512 * MIB
        && offered > standing
        && worker["capacity"]["host_bytes"]
            .as_u64()
            .is_some_and(|v| v >= offered - standing)
        && worker["capacity"]["cpus"].as_u64().is_some_and(|n| n > 0)
        && worker["reserved"]["slots"] == 0
}

fn valid_request(s: &str) -> bool {
    s.len() == 12
        && s.bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

impl Pool {
    pub fn start(
        engine: &Engine,
        ip: Ipv4Addr,
        existing: Option<SocketAddrV4>,
        groups: bool,
    ) -> Self {
        let mut pool = Self {
            broker: String::new(),
            id: String::new(),
            note: String::new(),
            process: None,
            state: Mutex::new(State {
                verified: BTreeSet::new(),
                result: json!({}),
                started: Instant::now(),
                approved: false,
            }),
            cancel: AtomicBool::new(false),
        };
        if let Some(address) = existing {
            pool.broker = address.to_string();
            pool.note="Use the existing pool's approval screen. Closing this page leaves that pool running.".into();
        } else if !groups {
            pool.note =
                "Practice plots are available. This build does not host Android workers.".into();
        } else if let Err(e) = pool.launch(engine, ip) {
            pool.process = None;
            pool.broker.clear();
            eprintln!("[phone] Android test pool unavailable. {e} Browser practice still works.");
            pool.note="The Android test pool could not start. Check the terminal. You can still make a browser plot.".into();
        }
        pool
    }

    fn launch(&mut self, engine: &Engine, ip: Ipv4Addr) -> Result<()> {
        let port = TcpListener::bind((ip, 18449))
            .or_else(|_| TcpListener::bind((ip, 0)))
            .and_then(|s| s.local_addr())
            .map_err(|e| e.to_string())?
            .port();
        self.broker = format!("{ip}:{port}");
        engine.run(
            engine.root(),
            &[
                "compute",
                "create",
                "--name",
                "Switchboard",
                "--directory",
                "compute",
                "--no-start",
                "--broker-policy",
                "approve",
                "--broker-port",
                &port.to_string(),
                "--discovery",
                "off",
            ],
            20,
            None,
        )?;
        let proc = engine
            .command(
                engine.root(),
                &[
                    "compute",
                    "broker",
                    "--directory",
                    "compute",
                    "--listen",
                    &self.broker,
                    "--discovery",
                    "off",
                    "--pairing",
                    "on",
                ],
            )
            .spawn()
            .map_err(|e| e.to_string())?;
        self.process = Some(Mutex::new(Process(proc)));
        let until = Instant::now() + Duration::from_secs(8);
        loop {
            if !self.alive() || engine.closing() {
                return Err("The broker stopped during startup.".into());
            }
            if std::net::TcpStream::connect_timeout(
                &self.broker.parse().unwrap(),
                Duration::from_millis(200),
            )
            .is_ok()
            {
                let status = self.snapshot(engine)?;
                let id = status["pool_id"]
                    .as_str()
                    .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                    .ok_or("The broker did not report a pool ID.")?;
                self.id = id.into();
                println!(
                    "[phone] Android pool {} at {}. Approve matching requests on this computer.",
                    &id[..12],
                    self.broker
                );
                return Ok(());
            }
            if Instant::now() >= until {
                return Err("Timed out starting the broker.".into());
            }
            thread::sleep(Duration::from_millis(100));
        }
    }
    fn alive(&self) -> bool {
        self.process
            .as_ref()
            .is_some_and(|p| matches!(p.lock().unwrap().0.try_wait(), Ok(None)))
    }

    pub fn info(&self) -> Value {
        json!({"broker":self.broker,"pool":self.id.get(..12).unwrap_or(""),"identity":self.id,
            "note":self.note,"managed":self.process.is_some()})
    }

    fn compute(&self, engine: &Engine, args: &[&str]) -> Result<Value> {
        if !self.alive() {
            return Err("The test broker is unavailable. Restart xchplot2 phone.".into());
        }
        let mut command = vec!["compute"];
        command.extend_from_slice(args);
        command.extend(["--directory", "compute", "--broker", &self.broker, "--json"]);
        let output = engine.run(engine.root(), &command, 7, None)?;
        serde_json::from_slice(&output).map_err(|_| "Cannot read the broker response.".into())
    }

    fn snapshot(&self, engine: &Engine) -> Result<Value> {
        let mut info = self.compute(engine, &["status", "--timeout-ms", "2000"])?;
        let brokers = info["brokers"]
            .as_array_mut()
            .ok_or("Check the test broker.")?;
        if brokers.len() != 1
            || brokers[0]["authenticated"] != true
            || (!self.id.is_empty() && brokers[0]["pool_id"] != self.id)
        {
            return Err("Cannot confirm this test broker. Check the terminal.".into());
        }
        Ok(brokers.remove(0))
    }
    fn pending(&self, engine: &Engine) -> Result<Vec<String>> {
        let waiting = self.compute(engine, &["approve"])?;
        Ok(waiting["pending"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|v| {
                v["purpose"] == "worker" && v["name"] == "Android" && v["policy"] == "approve"
            })
            .filter_map(|v| {
                v["request"]
                    .as_str()
                    .filter(|s| valid_request(s))
                    .map(str::to_owned)
            })
            .collect())
    }

    pub fn dashboard(&self, engine: &Engine) -> Result<Value> {
        let mut info = self.info();
        if self.process.is_none() {
            return Ok(info);
        }
        let snapshot = self.snapshot(engine)?;
        let pending = self.pending(engine)?;
        let workers = workers(&snapshot)?;
        let one = if let [one] = workers { Some(one) } else { None };
        let state = self.state.lock().unwrap();
        let mut result = state.result.clone();
        if result["stage"] == "working" {
            result["elapsed"] = json!(state.started.elapsed().as_secs());
            result["active"] =
                json!(snapshot["jobs"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|job| job["kind"] == "generate-cpu"
                        && job["k"] == result["k"]
                        && job["state"] == "running"));
        }
        let checked = one
            .and_then(|w| w["identity"].as_str())
            .is_some_and(|id| state.verified.contains(id));
        info["count"] = json!(workers.len());
        info["approved"] = json!(state.approved);
        info["result"] = result;
        info["pending"] = json!(pending);
        info["delivered"] = snapshot["validated_deliveries"]["generation_members"].clone();
        info["checked"] = json!(checked);
        info["large"] = json!(one.is_some_and(|w| ready(w, checked)));
        info["accepting"] = json!(one.is_some_and(|w| w["admission"] == "accepting"));
        Ok(info)
    }

    pub fn decide(&self, engine: &Engine, decision: &str, request: &str) -> Result<()> {
        if !matches!(decision, "approve" | "deny")
            || !valid_request(request)
            || !self.pending(engine)?.iter().any(|s| s == request)
        {
            return Err("This request expired. Tap Pair phone again.".into());
        }
        if decision == "approve" && !workers(&self.snapshot(engine)?)?.is_empty() {
            return Err("One phone is still registered. Stop lending there first. If it disconnected, wait for it to disappear and try again.".into());
        }
        self.compute(engine, &[decision, request])?;
        let mut state = self.state.lock().unwrap();
        state.approved |= decision == "approve";
        state.result = json!({});
        Ok(())
    }

    pub fn begin(&self, engine: &Engine, k: u8) -> Result<Value> {
        if !matches!(k, 18 | 22 | 28) {
            return Err("Choose k18, k22 or k28.".into());
        }
        engine.room(k)?;
        let snapshot = self.snapshot(engine)?;
        let [w] = workers(&snapshot)? else {
            return Err("Start lending on just one phone first.".into());
        };
        if w["admission"] != "accepting" {
            return Err("Wait for the phone to be ready.".into());
        }
        let mut state = self.state.lock().unwrap();
        let id = w["identity"].as_str().ok_or("Cannot identify the phone.")?;
        if w["instance"].as_str().is_none() {
            return Err("Reconnect the Android worker.".into());
        }
        if k == 28 && !ready(w, state.verified.contains(id)) {
            return Err("Pass a small check first. Then stop lending, choose Auto k28 and start lending again.".into());
        }
        self.cancel.store(false, Ordering::Relaxed);
        state.started = Instant::now();
        state.result = json!({"stage":"working","k":k});
        Ok(snapshot)
    }

    pub fn complete(&self, engine: &Engine, k: u8, before: Value) {
        let result = self.test(engine, k, &before);
        let mut state = self.state.lock().unwrap();
        match result {
            Ok(test) => {
                state
                    .verified
                    .insert(before["workers"][0]["identity"].as_str().unwrap().into());
                println!(
                    "[phone] Android k{k} matched. {} full proofs verified.",
                    test["proofs"]
                );
                state.result = test;
            }
            Err(e) => state.result = json!({"stage":"failed","error":e}),
        }
    }

    fn test(&self, engine: &Engine, k: u8, before: &Value) -> Result<Value> {
        // The same independent CPU fixtures used for the Android device checks.
        let (count, digest) = match k {
            18 => (
                3,
                "e2237d6e77b42ffa86e6466cc91a2d15134798f6ad8658593e39c52cd0a2b4a3",
            ),
            22 => (
                3,
                "d620814b5051db78f6a27c8fa5f599e7e0e684310351c427ab36562addf8ddd9",
            ),
            28 => (
                1,
                "b9f895c47bd29855f47ec5d6668dfa035f5eefbb138fbe06cc089c86a42a1336",
            ),
            _ => return Err("Unsupported check.".into()),
        };
        let work = engine.work()?;
        let path = work.path();
        manifest(path, k, &"ab".repeat(32), Some(count))?;
        let timeout = if k == 28 { 720 } else { 60 };
        let start = Instant::now();
        engine.run(
            path,
            &[
                "batch",
                "job.tsv",
                "--devices",
                "cpu",
                "--max-host-ram",
                if k == 28 { "4G" } else { "512M" },
                "--workers",
                "2",
                "--window-bytes",
                "64K",
                "--checkpoint-bytes",
                "64K",
                "--no-progress",
                "--compute-directory",
                "../compute",
                "--compute-broker",
                &self.broker,
                "--compute-local",
                "off",
                "--compute-timeout-ms",
                &(timeout * 1000).to_string(),
            ],
            timeout + 20,
            Some(&self.cancel),
        )?;
        let seconds = (start.elapsed().as_secs_f64() * 100.).round() / 100.;
        self.state.lock().unwrap().result = json!({"stage":"checking","k":k});
        let after = self.snapshot(engine)?;
        let first = &before["validated_deliveries"];
        let last = &after["validated_deliveries"];
        if workers(&after)?.len() != 1
            || after["workers"][0]["instance"] != before["workers"][0]["instance"]
            || after["workers"][0]["identity"] != before["workers"][0]["identity"]
            || number(&last["generation_members"])?
                .checked_sub(number(&first["generation_members"])?)
                != Some(u64::from(count))
        {
            return Err(
                "The worker changed. Keep just one phone lending until verification finishes."
                    .into(),
            );
        }
        let transferred = number(&last["payload_bytes"])?
            .checked_sub(number(&first["payload_bytes"])?)
            .ok_or("The broker restarted. Pair again.")?;
        let mut file = File::open(path.join("out/member.gplot")).map_err(|e| e.to_string())?;
        let mut hash = Sha256::new();
        let mut block = vec![0; 1024 * 1024];
        loop {
            if engine.closing() || self.cancel.load(Ordering::Relaxed) {
                return Err("Check cancelled.".into());
            }
            let n = file.read(&mut block).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            hash.update(&block[..n]);
        }
        if super::hex(&hash.finalize()) != digest {
            return Err(
                "The file differs from the CPU reference. Stop and report this device.".into(),
            );
        }
        drop(file);
        let proofs = engine.verify(path, Some(&self.cancel))?;
        Ok(
            json!({"stage":"verified","k":k,"members":count,"size":transferred,"proofs":proofs,"seconds":seconds}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn k28_requires_a_verified_worker_with_the_full_reviewed_allowance() {
        let mut w = json!({"admission":"accepting","hardware":{"partition":{"host_bytes":3258974208u64},"standing_host_bytes":37688902},
            "capacity":{"host_bytes":3221285306u64,"cpus":2},"reserved":{"slots":0}});
        assert!(!ready(&w, false));
        assert!(ready(&w, true));
        w["capacity"]["host_bytes"] = json!(3221285305u64);
        assert!(!ready(&w, true));
        w["hardware"]["partition"]["host_bytes"] = json!(512 * MIB);
        assert!(!ready(&w, true));
        assert!(valid_request("baf974eca102"));
        assert!(!valid_request("abcdef123456h"));
    }
}
