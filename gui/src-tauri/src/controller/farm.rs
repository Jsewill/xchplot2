use super::{command::Form, Controller};
use crate::{now, save, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;

/// Only the locator and the last aggregate are persisted. Paths, observations,
/// proof failures and credentials never go in the remote representation.
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Farm {
    pub id: String,
    pub locator: Form,
    pub seen: u64,
    pub summary: Value,
    #[serde(skip)]
    pub sample: Option<Value>,
    #[serde(skip)]
    pub history: VecDeque<(u64, u64, u64)>,
}
impl Farm {
    pub fn fresh(&self) -> bool {
        self.sample.is_some() && now().saturating_sub(self.seen) < 10
    }
    pub fn revision(&self) -> Option<&str> {
        let sample = self.sample.as_ref()?;
        if !self.fresh()
            || sample["replot_status"] == true
            || sample["inspection_complete"] != true
            || !matches!(
                sample["update_status"].as_str(),
                Some("none" | "applied" | "cancelled" | "refused")
            )
        {
            return None;
        }
        sample["control_scope"].as_str()
    }
    pub fn target(&self) -> Form {
        let Some(sample) = &self.sample else {
            return self.locator.clone();
        };
        let (field, option) = if sample["replot_status"] == true {
            ("review_path", "from-plan")
        } else {
            ("job_directory", "job")
        };
        let Some(path) = sample[field].as_str().filter(|s| !s.is_empty()) else {
            return self.locator.clone();
        };
        let mut target = Form::new("status");
        target.set(option, path);
        target
    }
    pub fn view(&self) -> Value {
        json!({"id":self.id,"locator":self.locator,"target":self.target(),"seen":self.seen,"summary":self.summary,"fresh":self.fresh()})
    }
}
fn number(v: &Value) -> u64 {
    v.as_u64().unwrap_or_default()
}
fn label<'a>(value: &'a Value, allowed: &[&str]) -> &'a str {
    value
        .as_str()
        .filter(|s| allowed.contains(s))
        .unwrap_or("unknown")
}

pub(super) fn summary(sample: &Value) -> Value {
    let empty = Vec::new();
    let replot = sample["replot_status"] == true;
    let drives = sample[if replot {
        "current_space_observations"
    } else {
        "destinations"
    }]
    .as_array()
    .unwrap_or(&empty);
    let sum = |key: &str| {
        drives
            .iter()
            .map(|d| number(&d[key]))
            .fold(0u64, u64::saturating_add)
    };
    let control = if replot {
        "effective_control"
    } else {
        "control"
    };
    let active = drives.iter().any(|d| d["owner"]["lock_held"] == true)
        || sample["coordinator"]["status"] == "running";
    let files = if replot {
        number(&sample["completed_farmable_replacements"])
    } else {
        sum("completed_files")
    };
    let goal = if replot {
        number(&sample["replacement_groups"])
    } else {
        sum("admitted_files")
    };
    let missing = drives
        .iter()
        .filter(|d| {
            d[if replot {
                "matches_reviewed_identity"
            } else {
                "available"
            }] == false
        })
        .count();
    let attention = sample["diagnosis"]["blocking"] == true
        || sample["inspection_complete"] == false
        || missing > 0;
    let state = match sample["diagnosis"]["status"].as_str() {
        Some("migration-complete") => "complete",
        Some("history-unknown") => "not-started",
        _ if attention => "needs-attention",
        _ => label(
            &sample["diagnosis"]["status"],
            &[
                "complete",
                "running",
                "available",
                "incomplete",
                "unavailable",
                "paused",
                "draining",
                "drained",
                "waiting",
                "stopped",
                "blocked",
                "ready",
                "retired",
                "pending",
                "needs-attention",
                "partial",
                "queued",
            ],
        ),
    };
    json!({
        "replot":replot, "active":active, "drives":drives.len().max(number(&sample["required_destinations"]) as usize),
        "missing":missing,
        "bytes":sum("charged_bytes"), "remaining":sum("remaining_allowance_bytes"),
        "members":sum("completed_members"),"admitted":sum("admitted_members"),"files":files,"groups":goal,
        "retired":number(&sample["completed_retirements"]),
        "awaiting":number(&sample["awaiting_farming_confirmation"]),
        "attention":attention, "state":state,
        "pending":if replot {
            sample["coordinator"]["destinations"].as_array().is_some_and(|entries|entries.iter().any(|d|d["lock_held"]==true&&d["control_acknowledged"]==false))
        }else{drives.iter().any(|d|d["control_status"]=="pending-boundary")},
        "control":label(&sample[control],&["active","paused","drained","drain","pause","retired"]),
    })
}
impl Controller {
    pub fn observe_farm(&self, locator: Form, sample: &Value) {
        self.record_farm(locator, sample, false)
    }
    fn save_farms(&self, farms: &VecDeque<Farm>) {
        if let Err(e) = save(&self.root.join("recent.json"), farms) {
            *self.warning.lock().unwrap() = Some(e)
        }
    }
    pub(super) fn record_farm(&self, locator: Form, sample: &Value, final_read: bool) {
        let Some(id) = sample["job_id"]
            .as_str()
            .filter(|v| !v.is_empty() && v.len() <= 128)
        else {
            return;
        };
        let now = now();
        let mut farms = self.farms.lock().unwrap();
        // If the same path now refers to a new job, stop offering controls on
        // the previous observation immediately. Retain its last known totals.
        for old in farms
            .iter_mut()
            .filter(|f| f.locator == locator && f.id != id)
        {
            if number(&old.sample.as_ref().unwrap_or(&Value::Null)["observed_at_unix_ms"])
                > number(&sample["observed_at_unix_ms"])
            {
                return;
            }
            old.sample = None;
        }
        // A quick continuation may finish between observations. Its final
        // totals must survive restart even if both reads say "complete".
        let mut persist = final_read;
        let mut farm = match farms.iter().position(|f| f.id == id) {
            Some(i) => farms.remove(i).unwrap(),
            None => {
                persist = true;
                Farm {
                    id: id.into(),
                    locator: locator.clone(),
                    seen: 0,
                    summary: Value::Null,
                    sample: None,
                    history: Default::default(),
                }
            }
        };
        if let Some(old) = farm.sample.as_ref() {
            if number(&old["observed_at_unix_ms"]) >= number(&sample["observed_at_unix_ms"])
                && number(&old["observed_at_unix_ms"]) > 0
            {
                farms.push_front(farm);
                if final_read {
                    self.save_farms(&farms);
                }
                return;
            }
        }
        if farm.locator != locator {
            persist = true;
            farm.locator = locator
        }
        let mut totals = summary(sample);
        let members = number(&totals["members"]);
        let bytes = number(&totals["bytes"]);
        if farm.history.back().is_none_or(|(t, _, _)| *t != now) {
            if farm.history.len() >= 300 {
                farm.history.pop_front();
            }
            farm.history.push_back((now, members, bytes));
        }
        if let Some(&(at, old, _)) = farm
            .history
            .iter()
            .find(|(at, before, _)| now.saturating_sub(*at) <= 300 && *before < members)
        {
            let seconds = now.saturating_sub(at) as f64 / (members - old) as f64;
            if seconds > 0.0 {
                totals["secondsPerMember"] = json!(seconds);
                totals["secondsLeft"] =
                    json!(seconds * number(&totals["admitted"]).saturating_sub(members) as f64);
            }
        }
        persist |= farm.summary["control"] != totals["control"]
            || farm.summary["active"] != totals["active"]
            || farm.summary["state"] != totals["state"];
        farm.seen = now;
        farm.summary = totals;
        farm.sample = Some(sample.clone());
        farms.push_front(farm);
        farms.truncate(48);
        if persist {
            self.save_farms(&farms);
        }
    }
    pub fn farm_detail(&self, id: &str) -> Result<Value> {
        let farms = self.farms.lock().unwrap();
        let f = farms
            .iter()
            .find(|v| v.id == id)
            .ok_or("Reopen the job to make its details available.")?;
        Ok(json!({"farm":f.view(),"sample":f.sample,"history":f.history}))
    }
    pub fn forget(&self, id: &str) -> Result<Value> {
        if self.sharing.lock().unwrap().active_for(id) {
            return Err("Turn off access for this farm before removing it from this computer’s recent list.".into());
        }
        let mut farms = self.farms.lock().unwrap();
        let mut updated = farms.clone();
        updated.retain(|f| f.id != id);
        save(&self.root.join("recent.json"), &updated)?;
        *farms = updated;
        drop(farms);
        self.notify();
        Ok(json!(true))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_final_read_saves_new_totals_even_without_a_state_change() {
        let temp = tempfile::tempdir().unwrap();
        let open = || Controller::new(temp.path().into(), temp.path().into()).unwrap();
        let owner = open();
        let mut locator = Form::new("status");
        locator.set("job", "/drive");
        let report = |at, members| {
            json!({
                "job_id":"one","observed_at_unix_ms":at,"diagnosis":{"status":"complete"},
                "destinations":[{"completed_members":members}]
            })
        };
        owner.observe_farm(locator.clone(), &report(10, 1));
        owner.record_farm(locator.clone(), &report(20, 2), true);
        let saved = open().farm_detail("one").unwrap();
        assert_eq!(saved["farm"]["summary"]["members"], 2);
        assert_eq!(saved["farm"]["fresh"], false);
        assert_eq!(saved["sample"], Value::Null);
        // A newer watcher sample can land before the final subprocess returns.
        owner.observe_farm(locator.clone(), &report(40, 4));
        owner.record_farm(locator, &report(30, 3), true);
        assert_eq!(
            open().farm_detail("one").unwrap()["farm"]["summary"]["members"],
            4
        );
    }

    #[test]
    fn controls_use_confirmed_targets_and_preserve_the_watched_selector() {
        let mut locator = Form::new("status");
        locator.set("job", "/farm/preview");
        let mut farm = Farm {
            id: "one".into(),
            locator,
            seen: 0,
            summary: Value::Null,
            sample: Some(json!({"job_directory":"/drive"})),
            history: Default::default(),
        };
        assert_eq!(farm.target().first("job"), Some("/drive"));
        farm.sample = Some(json!({"replot_status":true,"review_path":"/review"}));
        assert_eq!(farm.target().first("from-plan"), Some("/review"));
        assert_eq!(farm.locator.first("job"), Some("/farm/preview"));
    }
    #[test]
    fn pending_migration_controls_follow_the_running_coordinator() {
        let mut report = json!({"replot_status":true,"diagnosis":{"status":"draining"},
            "coordinator":{"destinations":[{"lock_held":true,"control_acknowledged":false}]}});
        assert_eq!(summary(&report)["state"], "draining");
        assert_eq!(summary(&report)["pending"], true);
        report["coordinator"]["destinations"][0]["lock_held"] = json!(false);
        assert_eq!(summary(&report)["pending"], false);
    }
    #[test]
    fn migrated_drives_report_their_own_completed_members() {
        let mut report = json!({
          "replot_status":true,"diagnosis":{"status":"migration-complete"},
          "completed_farmable_replacements":2,"replacement_groups":2,"completed_retirements":1,
          "current_space_observations":[
            {"directory":"not-shared","matches_reviewed_identity":true,"completed_members":77,"admitted_members":77},
            {"directory":"private","matches_reviewed_identity":true,"completed_members":58,"admitted_members":58}]
        });
        let totals = summary(&report);
        assert_eq!(totals["state"], "complete");
        assert_eq!(totals["drives"], 2);
        assert_eq!(totals["members"], 135);
        assert_eq!(totals["admitted"], 135);
        assert!(!totals.to_string().contains("private"));
        report["current_space_observations"][1]["matches_reviewed_identity"] = json!(false);
        assert_eq!(summary(&report)["missing"], 1);
        assert_eq!(summary(&report)["attention"], true);
    }
    #[test]
    fn never_forward_owner_fields() {
        let output = summary(
            &json!({"destinations":[{"directory":"private","owner":{"host":"private"},"completed_members":8,"diagnosis":"private"}],"diagnosis":{"status":"private"},"control":"private","job_id":"private","farm_config":"private"}),
        );
        assert_eq!(output["members"], 8);
        assert!(!output.to_string().contains("private"));
    }
}
