//! A disposable, approval-only broker. All requests that change its state
//! come from the loopback dashboard. External pools keep their own policies.
use super::checks::{manifest, Engine, Process};
use super::lending::{Lending, Session};
use super::{BrowserWorker, Result, MIB};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub(super) struct Pool {
    page: Ipv4Addr,
    version: String,
    broker: String,
    id: String,
    note: String,
    pub forwarding: Option<&'static str>,
    // A process handle belongs only to an isolated broker we launched.
    process: Option<Mutex<Process>>,
    state: Mutex<State>,
    pub lending: Lending,
}
struct State {
    verified: BTreeSet<String>,
    last_verified: String,
    result: Value,
    started: Instant,
    delivered_before: Option<u64>,
    approved: bool,
    cancel: Arc<AtomicBool>,
}

pub(super) struct Trial {
    before: Value,
    browser: Option<Arc<Session>>,
    cancel: Arc<AtomicBool>,
}

impl State {
    fn result_for(&self, phone: Option<&str>) -> Value {
        // Paired phones can take turns without another approval. Keep the
        // check controls and any error visible even if the worker changes.
        if self.result["stage"] == "verified" && phone.is_some_and(|id| id != self.last_verified) {
            return json!({});
        }
        self.result.clone()
    }

    fn progress(&self, snapshot: &Value, result: &mut Value) {
        if result["stage"] != "working" && result["stage"] != "checking" {
            return;
        }
        result["elapsed"] = json!(self.started.elapsed().as_secs());
        // The broker reports lifetime totals. Never count an earlier check
        // towards the current one, even after a reconnect or a counter reset.
        let accepted = snapshot["validated_deliveries"]["generation_members"]
            .as_u64()
            .zip(self.delivered_before)
            .and_then(|(now, before)| now.checked_sub(before))
            .filter(|&n| result["members"].as_u64().is_some_and(|limit| n <= limit));
        result["accepted"] = json!(accepted);
        if result["stage"] == "working" {
            result["active"] =
                json!(snapshot["jobs"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|job| job["kind"] == "generate-cpu"
                        && job["k"] == result["k"]
                        && job["state"] == "running"));
        }
    }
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

// The broker counts deliveries from every paired phone. A phone can
// disconnect and reconnect during the test, so compare the assignments too.
fn delivery_bytes(before: &Value, after: &Value, k: u8, count: u32) -> Result<u64> {
    const CHANGED: &str =
        "The worker changed. Keep just one phone lending until verification finishes.";
    let [phone] = workers(before)? else {
        return Err(CHANGED.into());
    };
    let [current] = workers(after)? else {
        return Err(CHANGED.into());
    };
    if current["identity"] != phone["identity"] || current["instance"] != phone["instance"] {
        return Err(CHANGED.into());
    }
    fn jobs(snapshot: &Value) -> Result<&[Value]> {
        snapshot["jobs"]
            .as_array()
            .filter(|_| snapshot["truncated"] == false)
            .map(Vec::as_slice)
            .ok_or_else(|| {
                "Incomplete task history. Restart the phone session and try again.".into()
            })
    }
    let mut previous = 0;
    for job in jobs(before)? {
        previous = previous.max(number(&job["id"])?);
    }
    let mut remaining = u64::from(count);
    for job in jobs(after)? {
        if number(&job["id"])? <= previous || job["kind"] == "encode" {
            continue;
        }
        if job["worker_identity"] != phone["identity"]
            || job["worker_instance"] != phone["instance"]
            || job["kind"] != "generate-cpu"
            || job["k"] != k
        {
            return Err(CHANGED.into());
        }
        remaining = remaining
            .checked_sub(number(&job["work_units"])?)
            .ok_or(CHANGED)?;
    }
    let first = &before["validated_deliveries"];
    let last = &after["validated_deliveries"];
    if remaining != 0
        || number(&last["generation_members"])?.checked_sub(number(&first["generation_members"])?)
            != Some(u64::from(count))
    {
        return Err(
            "Could not confirm every member. Keep the phone connected and try again.".into(),
        );
    }
    number(&last["payload_bytes"])?
        .checked_sub(number(&first["payload_bytes"])?)
        .ok_or_else(|| "The broker restarted. Pair again.".into())
}
fn slots(worker: &Value) -> Option<(u64, u64)> {
    worker["capacity"]["slots"]
        .as_u64()
        .zip(worker["reserved"]["slots"].as_u64())
}
fn busy(worker: &Value) -> bool {
    slots(worker).is_some_and(|(slots, used)| used > 0 && used >= slots)
}
fn accepting(worker: &Value) -> bool {
    worker["generation_compatible"] == true
        && worker["admission"] == "accepting"
        && worker["capacity"]["cpus"].as_u64().is_some_and(|n| n > 0)
        && slots(worker).is_some_and(|(slots, used)| used < slots)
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
        && accepting(worker)
        && offered > 512 * MIB
        && offered > standing
        && worker["capacity"]["host_bytes"]
            .as_u64()
            .is_some_and(|v| v >= offered - standing)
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
        worker: Option<BrowserWorker>,
        version: &str,
    ) -> Self {
        let mut pool = Self {
            page: ip,
            version: version.into(),
            broker: String::new(),
            id: String::new(),
            note: String::new(),
            forwarding: None,
            process: None,
            state: Mutex::new(State {
                verified: BTreeSet::new(),
                last_verified: String::new(),
                result: json!({}),
                started: Instant::now(),
                delivered_before: None,
                approved: false,
                cancel: Arc::default(),
            }),
            lending: Lending::new(worker),
        };
        if let Some(address) = existing {
            pool.broker = address.to_string();
            pool.note="Use the existing pool's approval screen. Closing this page leaves that pool running.".into();
            // The phone page can be on Wi-Fi even when the broker is local.
            if *address.ip() == super::LOCAL {
                pool.forwarding = Some("Android app only: 127.0.0.1 refers to the phone. Pairing the app requires USB or emulator port forwarding. For a direct connection, restart the phone session with --broker set to the pool's private address and port.");
            }
        } else if !groups {
            pool.note =
                "Practice plots are available. To pair the Android app with a running pool, use --broker.".into();
        } else if let Err(e) = pool.launch(engine, ip) {
            pool.process = None;
            pool.broker.clear();
            eprintln!("[phone] Test pool unavailable. {e} Browser practice still works.");
            pool.note="The test pool could not start. Check the terminal. You can still make a browser plot.".into();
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
                    "--max-workers",
                    "1",
                    // Keep all recent assignments within one status listing.
                    "--max-tasks",
                    "128",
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
                eprintln!(
                    "[phone] Test pool {} at {}. Approve matching requests on this computer.",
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

    pub fn can_lend(&self) -> bool {
        !self.broker.is_empty() && self.lending.enabled()
    }

    // An address supplied with --broker belongs to an existing pool.
    // Only the child we launched adds a listener to this session.
    pub fn local_broker(&self) -> Option<&str> {
        self.process.as_ref().map(|_| self.broker.as_str())
    }

    pub fn lend(&self, engine: &Engine, full: bool) -> Result<String> {
        if !self.can_lend() || (self.process.is_some() && !self.alive()) {
            return Err("Browser lending is unavailable. Check the computer’s terminal.".into());
        }
        if self.process.is_none() && !full {
            return Err("Allow full-size work to join an existing pool.".into());
        }
        let broker = self.broker.parse().map_err(|_| "Check the pool address.")?;
        let source = super::worker_source(self.page, broker)?;
        self.lending
            .start(engine, &self.broker, &self.id, source, full)
    }

    pub fn info(&self) -> Value {
        json!({"broker":self.broker,"pool":self.id.get(..12).unwrap_or(""),"identity":self.id,
            "shared":super::shared(self.page),"version":self.version,"note":self.note,
            "lending":self.can_lend(),"managed":self.process.is_some(),"forwarding":self.forwarding})
    }

    fn compute(&self, engine: &Engine, args: &[&str]) -> Result<Value> {
        if !self.alive() {
            return Err(
                "The test broker is unavailable. Restart the phone session on the computer.".into(),
            );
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
        let browser = self.lending.dashboard();
        Ok(waiting["pending"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|v| {
                v["purpose"] == "worker"
                    && (v["name"] == "Android"
                        || (v["name"] == "Browser"
                            && browser.as_ref().is_some_and(|tab| {
                                tab["active"] == true && tab["request"] == v["request"]
                            })))
                    && v["policy"] == "approve"
            })
            .filter_map(|v| {
                v["request"]
                    .as_str()
                    .filter(|s| valid_request(s))
                    .map(str::to_owned)
            })
            .collect())
    }

    pub fn dashboard(&self, engine: &Engine) -> Value {
        let mut info = self.info();
        info["lender"] = json!(self.lending.dashboard());
        if self.process.is_some() {
            if let Err(error) = self.status(engine, &mut info) {
                // The lab still owns its broker and can cancel the local
                // check even when the broker cannot report its workers.
                info["note"] = json!(error);
                info["result"] = self.state.lock().unwrap().result.clone();
            }
        }
        info
    }

    fn status(&self, engine: &Engine, info: &mut Value) -> Result<()> {
        let snapshot = self.snapshot(engine)?;
        let workers = workers(&snapshot)?;
        let pending = if workers.is_empty() {
            self.pending(engine)?
        } else {
            Vec::new()
        };
        let one = if let [one] = workers { Some(one) } else { None };
        let phone = one.and_then(|w| w["identity"].as_str());
        let browser = one
            .and_then(|w| w["instance"].as_str())
            .is_some_and(|id| self.lending.for_worker(id).is_some());
        info["browser_worker"] = json!(browser);
        let state = self.state.lock().unwrap();
        let mut result = state.result_for(phone);
        state.progress(&snapshot, &mut result);
        let checked = phone.is_some_and(|id| state.verified.contains(id));
        info["count"] = json!(workers.len());
        info["approved"] = json!(state.approved);
        info["result"] = result;
        info["pending"] = json!(pending);
        info["delivered"] = snapshot["validated_deliveries"]["generation_members"].clone();
        info["checked"] = json!(checked);
        let full_browser =
            browser && info["lender"]["active"] == true && info["lender"]["full"] == true;
        let mut large = one.is_some_and(|w| ready(w, checked));
        if checked && one.is_some_and(accepting) && (full_browser || large) {
            if let Err(reason) = engine.room(28) {
                info["large_note"] = json!(reason);
                large = false;
            } else if !large {
                info["large_note"] = json!("Waiting for the worker’s full RAM allowance. Leave the phone connected and try again when memory is available.");
            }
        }
        info["large"] = json!(large);
        info["incompatible"] = json!(one.is_some_and(|w| w["generation_compatible"] != true));
        info["busy"] = json!(one.is_some_and(busy));
        info["accepting"] = json!(one.is_some_and(accepting));
        Ok(())
    }

    pub fn decide(&self, engine: &Engine, decision: &str, request: &str) -> Result<()> {
        if !matches!(decision, "approve" | "deny")
            || !valid_request(request)
            || !self.pending(engine)?.iter().any(|s| s == request)
        {
            return Err(
                "This request expired. Reconnect the browser or tap Pair phone in the app.".into(),
            );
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

    pub fn cancel(&self) {
        self.state
            .lock()
            .unwrap()
            .cancel
            .store(true, Ordering::Relaxed);
    }

    pub fn begin(&self, engine: &Engine, k: u8) -> Result<Trial> {
        if !matches!(k, 18 | 22 | 28) {
            return Err("Choose k18, k22 or k28.".into());
        }
        let snapshot = self.snapshot(engine)?;
        let [w] = workers(&snapshot)? else {
            return Err("Start lending on just one phone first.".into());
        };
        if w["generation_compatible"] != true {
            return Err("The phone and computer use different plotters. Reload this page or install the matching Android app and start lending again.".into());
        }
        if busy(w) {
            return Err("The phone is finishing another task. Wait for it to become ready.".into());
        }
        if !accepting(w) {
            return Err("Wait for the phone to be ready.".into());
        }
        let id = w["identity"].as_str().ok_or("Cannot identify the phone.")?;
        let instance = w["instance"].as_str().ok_or("Reconnect the worker.")?;
        if k == 28 && !ready(w, self.state.lock().unwrap().verified.contains(id)) {
            return Err(
                "Allow k28 when starting the worker. Pass a small check in that session before trying k28."
                    .into(),
            );
        }
        engine.room(k)?;
        // A cancellation after launch must survive until the check thread runs.
        let tab = self.lending.for_worker(instance);
        let cancel = match &tab {
            Some(session) => session.start_check()?,
            None => Arc::default(),
        };
        self.state.lock().unwrap().cancel = cancel.clone();
        Ok(Trial {
            before: snapshot,
            browser: tab,
            cancel,
        })
    }

    pub fn complete(&self, engine: &Engine, k: u8, trial: Trial) {
        let count = if k == 28 { 1 } else { 3 };
        // Only publish a running check once the thread has actually started.
        {
            let mut state = self.state.lock().unwrap();
            state.started = Instant::now();
            state.delivered_before =
                trial.before["validated_deliveries"]["generation_members"].as_u64();
            state.result = json!({"stage":"working","k":k,"members":count});
        }
        let result = self.test(engine, k, count, &trial);
        let mut state = self.state.lock().unwrap();
        match result {
            Ok(test) => {
                let phone = trial.before["workers"][0]["identity"].as_str().unwrap();
                state.verified.insert(phone.into());
                state.last_verified = phone.into();
                eprintln!(
                    "[phone] Worker k{k} matched. {} full proofs verified.",
                    test["proofs"]
                );
                state.result = test;
            }
            Err(e) => {
                let message = if trial.cancel.load(Ordering::Relaxed) {
                    if trial.browser.as_ref().is_some_and(|tab| !tab.active()) {
                        "The browser disconnected. Reopen the phone link, tap Start lending and approve the new request."
                    } else {
                        "Check cancelled."
                    }
                } else {
                    &e
                };
                state.result = json!({"stage":"failed","error":message});
            }
        }
    }

    fn test(&self, engine: &Engine, k: u8, count: u32, trial: &Trial) -> Result<Value> {
        // The same independent CPU fixtures used for the Android device checks.
        let digest = match k {
            18 => "e2237d6e77b42ffa86e6466cc91a2d15134798f6ad8658593e39c52cd0a2b4a3",
            22 => "d620814b5051db78f6a27c8fa5f599e7e0e684310351c427ab36562addf8ddd9",
            28 => "b9f895c47bd29855f47ec5d6668dfa035f5eefbb138fbe06cc089c86a42a1336",
            _ => return Err("Unsupported check.".into()),
        };
        let work = engine.work()?;
        let path = work.path();
        manifest(path, k, &"ab".repeat(32), Some(count))?;
        // WebAssembly has a single CPU lane and no hardware AES instructions.
        let timeout = match (trial.browser.is_some(), k) {
            (true, 28) => 3600,
            (true, 22) => 300,
            (false, 28) => 720,
            _ => 60,
        };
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
            Some(&trial.cancel),
        )?;
        let seconds = (start.elapsed().as_secs_f64() * 100.).round() / 100.;
        self.state.lock().unwrap().result["stage"] = json!("checking");
        let after = self.snapshot(engine)?;
        let transferred = delivery_bytes(&trial.before, &after, k, count)?;
        let mut file = File::open(path.join("out/member.gplot")).map_err(|e| e.to_string())?;
        let mut hash = Sha256::new();
        let mut block = vec![0; 1024 * 1024];
        loop {
            if engine.closing() || trial.cancel.load(Ordering::Relaxed) {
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
        let proofs = engine.verify(path, Some(&trial.cancel))?;
        Ok(
            json!({"stage":"verified","k":k,"members":count,"size":transferred,"proofs":proofs,"seconds":seconds}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn forwarding_depends_on_the_broker_address() {
        extern "C" fn not_cancelled() -> bool {
            false
        }
        extern "C" fn no_room(_: *const std::ffi::c_char) -> u64 {
            0
        }
        let engine = Engine::new(not_cancelled, no_room, "phone").unwrap();
        let lan = Ipv4Addr::new(192, 168, 1, 20);
        let local = Ipv4Addr::LOCALHOST;
        let info = |page, broker| {
            let pool = Pool::start(
                &engine,
                page,
                Some(SocketAddrV4::new(broker, 18444)),
                true,
                None,
                "1.2.3",
            );
            assert!(pool.local_broker().is_none());
            pool.info()
        };
        let forwarded = info(lan, local);
        assert_eq!(forwarded["broker"], "127.0.0.1:18444");
        assert_eq!(forwarded["version"], "1.2.3");
        let note = forwarded["forwarding"].as_str().unwrap();
        assert!(note.contains("port forwarding") && note.contains("--broker"));
        assert_eq!(info(local, local), forwarded);
        assert!(info(local, lan)["forwarding"].is_null());
        assert!(info(lan, lan)["forwarding"].is_null());
    }

    #[test]
    fn switching_paired_phones_hides_the_previous_phones_verification() {
        let mut state = State {
            verified: BTreeSet::from(["first".into(), "second".into()]),
            last_verified: "second".into(),
            result: json!({"stage":"verified","k":18}),
            started: Instant::now(),
            delivered_before: Some(7),
            approved: true,
            cancel: Arc::default(),
        };
        assert_eq!(state.result_for(Some("first")), json!({}));
        assert_eq!(state.result_for(None), state.result);
        assert_eq!(state.result_for(Some("second")), state.result);
        let mut live = json!({"stage":"working","k":18,"members":3});
        for (now, accepted) in [
            (7, Some(0)),
            (8, Some(1)),
            (10, Some(3)),
            (6, None),
            (11, None),
        ] {
            state.progress(
                &json!({"validated_deliveries":{"generation_members":now},
                "jobs":[{"kind":"generate-cpu","k":18,"state":"running"}]}),
                &mut live,
            );
            assert_eq!(live["accepted"], json!(accepted));
            assert_eq!(live["active"], true);
        }
        for stage in ["working", "checking", "failed"] {
            state.result = json!({"stage":stage});
            assert_eq!(state.result_for(Some("first")), state.result);
        }
    }

    #[test]
    fn check_only_credits_the_phone_that_generated_all_members() {
        let before = json!({"workers":[{"identity":"phone","instance":"run"}],
            "truncated":false,"jobs":[{"id":7,"worker_identity":"previous"}],
            "validated_deliveries":{"generation_members":3,"payload_bytes":30}});
        let mut after = before.clone();
        after["jobs"] = json!([
            {"id":9,"kind":"generate-cpu","k":18,"worker_identity":"phone","worker_instance":"run","work_units":1},
            {"id":7,"worker_identity":"previous"},
            {"id":8,"kind":"generate-cpu","k":18,"worker_identity":"phone","worker_instance":"run","work_units":2}
        ]);
        after["validated_deliveries"] = json!({"generation_members":6,"payload_bytes":98});
        assert_eq!(delivery_bytes(&before, &after, 18, 3).unwrap(), 68);
        for (field, value) in [
            ("worker_identity", json!("other")),
            ("worker_instance", json!("restarted")),
            ("work_units", json!(1)),
            ("k", json!(22)),
        ] {
            let mut changed = after.clone();
            changed["jobs"][2][field] = value;
            assert!(delivery_bytes(&before, &changed, 18, 3).is_err());
        }
        after["truncated"] = json!(true);
        assert!(delivery_bytes(&before, &after, 18, 3).is_err());
    }

    #[test]
    fn wait_for_an_open_slot_before_starting_another_check() {
        let mut w = json!({"admission":"accepting","generation_compatible":true,
            "capacity":{"cpus":2,"slots":1},"reserved":{"slots":1}});
        assert!(busy(&w) && !accepting(&w) && !ready(&w, true));
        w["reserved"]["slots"] = json!(0);
        assert!(!busy(&w) && accepting(&w));
        w["capacity"]["cpus"] = json!(0);
        assert!(!accepting(&w));
        w["capacity"] = json!({"cpus":2});
        assert!(!accepting(&w));
    }
    #[test]
    fn k28_requires_a_verified_worker_with_the_full_reviewed_allowance() {
        let mut w = json!({"admission":"accepting","hardware":{"partition":{"host_bytes":3258974208u64},"standing_host_bytes":37688902},
            "capacity":{"host_bytes":3221285306u64,"cpus":2,"slots":1},"reserved":{"slots":0}});
        assert!(!ready(&w, false));
        assert!(!ready(&w, true));
        w["generation_compatible"] = json!(false);
        assert!(!ready(&w, true));
        w["generation_compatible"] = json!(true);
        assert!(ready(&w, true));
        w["capacity"]["host_bytes"] = json!(3221285305u64);
        assert!(!ready(&w, true));
        w["hardware"]["partition"]["host_bytes"] = json!(512 * MIB);
        assert!(!ready(&w, true));
        assert!(valid_request("baf974eca102"));
        assert!(!valid_request("abcdef123456h"));
    }
}
