//! Bounded, replaceable dashboard samples. These frames are display-only.
//! The job ID associates readings with a previously authorized farm.
//! It cannot grant control, select a drive, or issue a command.
use crate::now;
use serde_json::{json, Value};
use std::collections::VecDeque;

const FRAME_BYTES: usize = 2 * 1024 * 1024;

#[derive(Default)]
pub(super) struct Progress {
    last: Option<(u64, Value)>,
    frame_bytes: usize,
    summary: Value,
    history: VecDeque<(u64, u64, Option<u64>)>,
}

impl Progress {
    fn accept(&mut self, data: &[u8]) {
        let Ok(frame) = serde_json::from_slice::<Value>(data) else {
            return;
        };
        if frame["dashboard"] != 1 {
            return;
        }
        if self
            .last
            .as_ref()
            .is_some_and(|(_, previous)| previous["jobId"] != frame["jobId"])
        {
            self.history.clear();
        }
        let at = now();
        if let Some(n) = frame["members"].as_u64().filter(|_| frame["stale"] != true) {
            if self.history.back().is_none_or(|(t, _, _)| *t != at) {
                if self.history.len() == 300 {
                    self.history.pop_front();
                }
                self.history
                    .push_back((at, n, frame["scratch"]["written"].as_u64()));
            }
        }
        self.last = Some((at, frame));
        self.frame_bytes = data.len();
    }
    pub(super) fn frame_bytes(&self) -> usize {
        self.frame_bytes
    }
    pub(super) fn archived(&self) -> bool {
        !self.summary.is_null()
    }
    pub(super) fn archive(&mut self) {
        // Only for completed tasks. A paired device following an offered
        // start can still read its final aggregate after local detail expires.
        *self = Self {
            summary: self.aggregate(),
            ..Default::default()
        };
    }
    pub(super) fn job_id(&self) -> Option<&str> {
        let (_, frame) = self.last.as_ref()?;
        frame["jobId"].as_str().filter(|job| !job.is_empty())
    }

    pub fn view(&self) -> Value {
        let Some((time, frame)) = &self.last else {
            return Value::Null;
        };
        json!({"time":time,"frame":frame,"history":self.history})
    }

    /// Only the allowlisted, numeric last readings leave the computer. In
    /// particular, the job's labels, endpoint names and paths remain private.
    pub fn for_farm(&self, job: &str) -> Option<Value> {
        let (_, frame) = self.last.as_ref()?;
        (!job.is_empty() && frame["jobId"].as_str() == Some(job)).then(|| self.aggregate())
    }
    pub fn aggregate(&self) -> Value {
        let Some((time, frame)) = &self.last else {
            return self.summary.clone();
        };
        let mut metrics = json!({"time":time});
        for key in [
            "generated",
            "received",
            "assembled",
            "members",
            "files",
            "target",
            "secondsPerMember",
            "elapsed",
        ] {
            if frame[key].is_number() {
                metrics[key] = frame[key].clone();
            }
        }
        if let Some(workers) = frame["workers"].as_array() {
            // A shared view gets the reported count, never the worker or device names.
            metrics["workerCount"] = json!(workers.len());
        }
        metrics["stale"] = json!(frame["stale"] == true);
        metrics["exact"] = json!(frame["exact"] == true);
        if let Some(items) = frame["resources"].as_array() {
            let resources: Vec<Value> = items
                .iter()
                .take(14)
                .filter_map(|s| {
                    let kind = s["kind"].as_str()?;
                    if !matches!(kind, "cpu" | "ram" | "write" | "receive" | "gpu") {
                        return None;
                    }
                    let point = s["points"].as_array()?.last()?;
                    Some(json!({"kind":kind,"value":point[1].as_f64(),"scale":s["scale"].as_f64()}))
                })
                .collect();
            metrics["resources"] = json!(resources);
        }
        metrics
    }
}

// Live order events stay on the owner’s device. Keep one copy of the
// latest state per order, separate from both the dashboard and approval
// data. A delivery supersedes its funding instructions.
#[derive(Default)]
pub(super) struct Orders {
    recent: VecDeque<(usize, Value)>,
    pub limited: bool,
}
impl Orders {
    const LIMIT: usize = 256 * 1024;
    fn live(item: &Value) -> bool {
        matches!(item["event"].as_str(), Some("invoice" | "invitation"))
    }
    fn accept(&mut self, data: &[u8]) {
        let Ok(value) = serde_json::from_slice::<Value>(data) else {
            return;
        };
        if value["market"] != true || !value["event"].is_string() {
            return;
        }
        self.recent
            .retain(|(_, old)| old["orderId"] != value["orderId"]);
        if data.len() > Self::LIMIT {
            self.limited = true;
            return;
        }
        let mut total = self.recent.iter().map(|(bytes, _)| bytes).sum::<usize>() + data.len();
        self.recent.push_back((data.len(), value));
        while self.recent.len() > 32 || total > Self::LIMIT {
            let i = self
                .recent
                .iter()
                .position(|(_, old)| !Self::live(old))
                .unwrap_or(0);
            if let Some((bytes, _)) = self.recent.remove(i) {
                total -= bytes
            }
            self.limited = true;
        }
    }
    pub fn finish(&mut self) {
        self.recent.retain(|(_, event)| !Self::live(event));
    }
    pub fn reports(&self) -> impl Iterator<Item = Value> + '_ {
        self.recent.iter().map(|(_, event)| event.clone())
    }
}

#[derive(Default)]
pub(super) struct Records {
    bytes: Vec<u8>,
    reading: bool,
    market: bool,
}

impl Records {
    pub fn new(market: bool) -> Self {
        Self {
            market,
            ..Self::default()
        }
    }
    /// Consume RFC 7464 records from stderr, preserving ordinary diagnostics.
    /// A missing newline never allows an unbounded read or a partial frame.
    pub fn push(&mut self, mut input: &[u8], stream: &super::process::Output) {
        while !input.is_empty() {
            let n = input
                .iter()
                .position(|b| *b == 0x1e || (self.reading && *b == b'\n'))
                .unwrap_or(input.len());
            let (chunk, rest) = input.split_at(n);
            if self.reading {
                if self.bytes.len() + chunk.len() <= FRAME_BYTES {
                    self.bytes.extend_from_slice(chunk);
                } else {
                    self.reading = false;
                    self.bytes.clear();
                }
            } else if !chunk.is_empty() {
                stream.diagnostic_bytes(chunk);
            }
            let Some((&delimiter, more)) = rest.split_first() else {
                break;
            };
            if delimiter == b'\n' && self.reading {
                if self.market {
                    stream.orders.lock().unwrap().accept(&self.bytes);
                } else {
                    stream.progress.lock().unwrap().accept(&self.bytes);
                }
            }
            self.reading = delimiter == 0x1e;
            self.bytes.clear();
            input = more;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controller::process::Output;
    #[test]
    fn order_progress_is_bounded_and_private_to_the_current_order() {
        let output = Output::default();
        let mut decoder = Records::new(true);
        for n in 0..40 {
            let frame = format!("\x1e{{\"orderId\":{n},\"market\":true,\"event\":\"invoice\"}}\n");
            for chunk in frame.as_bytes().chunks(5) {
                decoder.push(chunk, &output)
            }
        }
        let mut orders = output.orders.lock().unwrap();
        assert_eq!(orders.reports().count(), 32);
        assert!(orders.limited);
        orders.accept(br#"{"orderId":39,"market":true,"event":"funded"}"#);
        assert_eq!(orders.reports().count(), 32);
        orders.accept(br#"{"market":true,"event":"invitation"}"#);
        assert!(orders.reports().all(|v| v["event"] != "funded"));
        orders.accept(br#"{"orderId":38,"market":true,"event":"funded"}"#);
        orders.finish();
        let remaining = orders.reports().collect::<Vec<_>>();
        assert_eq!(
            remaining,
            vec![json!({"orderId":38,"market":true,"event":"funded"})]
        );
        assert_eq!(output.progress.lock().unwrap().aggregate(), Value::Null);
        assert!(output.messages().is_empty());
    }
    #[test]
    fn replacing_a_drive_cannot_transfer_its_shared_readings() {
        let mut p = Progress::default();
        p.accept(br#"{"dashboard":1,"jobId":"one","members":7}"#);
        assert!(p.for_farm("two").is_none());
        let first = p.for_farm("one").unwrap();
        assert_eq!(first["members"], 7);
        assert!(first.get("jobId").is_none());
        p.accept(br#"{"dashboard":1,"jobId":"two","members":2}"#);
        assert!(p.for_farm("one").is_none());
        assert_eq!(p.for_farm("two").unwrap()["members"], 2);
        assert_eq!(p.history.len(), 1);
        assert_eq!(p.history[0].1, 2);
        p.accept(br#"{"dashboard":1,"members":512}"#);
        assert!(p.for_farm("two").is_none());
    }

    #[test]
    fn broken_record_resynchronizes_without_exposing_details() {
        let output = Output::default();
        let mut decoder = Records::default();
        let bytes=b"One\n\x1e{\"dashboard\":1,\x1e{\"dashboard\":1,\"files\":7,\"members\":98,\"workers\":[{\"name\":\"private worker\"}],\"destinations\":[{\"label\":\"private label\"}],\"received\":\"secret\",\"resources\":[{\"kind\":\"gpu\",\"name\":\"private device\",\"points\":[[0,32]]}],\"path\":\"private drive\"}\r\nTwo\n";
        for chunk in bytes.chunks(7) {
            decoder.push(chunk, &output)
        }
        assert_eq!(output.diagnostic(), "One\nTwo\n");
        let progress = output.progress.lock().unwrap();
        let public = progress.aggregate();
        assert_eq!(public["members"], 98);
        assert_eq!(public["workerCount"], 1);
        assert!(public.get("workers").is_none() && public.get("destinations").is_none());
        assert_eq!(public["resources"][0]["value"], 32.0);
        assert!(!public.to_string().contains("private"));
        assert!(!public.to_string().contains("secret"));
        assert_eq!(progress.view()["frame"]["path"], "private drive");
    }
}
