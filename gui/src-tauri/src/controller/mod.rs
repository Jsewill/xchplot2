//! Owner-only endpoint. No local command object is ever decoded by the network service.
mod command;
mod farm;
mod jobs;
mod phone;
mod process;
mod progress;
mod share;
use crate::{load, now, unique, Result, PROTOCOL};
pub use command::Form;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::watch;

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", deny_unknown_fields)]
pub enum Request {
    Snapshot {
        #[serde(default)]
        after: Option<String>,
    },
    Submit {
        request: String,
        form: Form,
        #[serde(default)]
        watch: bool,
    },
    Confirm {
        request: String,
        id: String,
        #[serde(default)]
        offer: bool,
    },
    Outcome {
        request: String,
    },
    Stop {
        id: String,
    },
    Detail {
        id: String,
    },
    Phone {
        id: String,
        action: phone::Action,
    },
    Progress {
        id: String,
    },
    Farm {
        id: String,
    },
    Forget {
        id: String,
    },
    Share {
        config: share::Config,
    },
    Private,
    Invite,
    Approve {
        id: String,
        #[serde(default)]
        operator: bool,
    },
    Revoke {
        id: String,
    },
    Access,
}

pub struct Controller {
    instance: String,
    engine: Result<process::Engine>,
    root: PathBuf,
    jobs: Mutex<jobs::Registry>,
    farms: Mutex<VecDeque<farm::Farm>>,
    sharing: Mutex<share::Sharing>,
    warning: Mutex<Option<String>>,
    changes: watch::Sender<u64>,
}
impl Controller {
    pub fn new(root: PathBuf, package: PathBuf) -> Result<Arc<Self>> {
        let mut receipts: VecDeque<jobs::Receipt> = load(&root.join("actions.json"))?;
        for r in &mut receipts {
            if matches!(
                r.outcome.as_str(),
                "pending" | "review" | "ready" | "checking" | "running" | "stopping"
            ) {
                r.outcome = "inspect".into();
            }
        }
        let farms = load(&root.join("recent.json"))?;
        let (changes, _) = watch::channel(0);
        Ok(Arc::new(Self {
            root,
            engine: process::inspect(&package),
            instance: unique()?,
            changes,
            warning: Default::default(),
            jobs: Mutex::new(jobs::Registry {
                receipts,
                ..Default::default()
            }),
            farms: Mutex::new(farms),
            sharing: Default::default(),
        }))
    }
    pub fn busy(&self) -> bool {
        let active = self.sharing.lock().unwrap().online();
        active || self.jobs.lock().unwrap().busy()
    }
    pub fn sweep(&self) {
        let expired = self.jobs.lock().unwrap().sweep();
        let share_change = self.sharing.lock().unwrap().sweep();
        if expired || share_change {
            self.notify()
        }
    }
    fn notify(&self) {
        self.changes.send_modify(|v| *v = v.wrapping_add(1))
    }
    fn revision(&self) -> String {
        format!("{}.{}", self.instance, *self.changes.borrow())
    }
    async fn snapshot(&self, after: Option<String>) -> Result<Value> {
        let mut changes = self.changes.subscribe();
        if after.as_deref() == Some(self.revision().as_str())
            && tokio::time::timeout(Duration::from_secs(20), changes.changed())
                .await
                .is_err()
        {
            return Ok(json!({"unchanged":true,"revision":after,"time":now()}));
        }
        let revision = self.revision();
        let access = self.sharing.lock().unwrap().overview();
        let farms = self
            .farms
            .lock()
            .unwrap()
            .iter()
            .map(farm::Farm::view)
            .collect::<Vec<_>>();
        let engine = self.engine.as_ref();
        let jobs = self.jobs.lock().unwrap();
        Ok(json!({"protocol":PROTOCOL,"revision":revision,"time":now(),
            "version":env!("CARGO_PKG_VERSION"),"platform":std::env::consts::OS,
            "engine":engine.ok().and_then(|build|build.path.file_name()?.to_str()),"build":engine.ok(),
            "error":engine.err(),"warning":*self.warning.lock().unwrap(),
            "tasks":jobs.tasks.iter().rev().collect::<Vec<_>>(),"recent":jobs.receipts.iter().rev().take(20).collect::<Vec<_>>(),
            "farms":farms,"access":access}))
    }
    pub async fn dispatch(self: &Arc<Self>, request: Request) -> Result<Value> {
        match request {
            Request::Snapshot { after } => self.snapshot(after).await,
            Request::Submit {
                form,
                request,
                watch,
            } => self.submit(request, form, watch, None),
            Request::Confirm { id, request, offer } => self.confirm(request, &id, offer, None),
            Request::Outcome { request } => Ok(self
                .jobs
                .lock()
                .unwrap()
                .outcome(&request)
                .unwrap_or(Value::Null)),
            Request::Stop { id } => self.stop(&id),
            Request::Detail { id } => self.details(&id),
            Request::Phone { id, action } => {
                let session = self.phone_session(&id)?;
                session.run(action).await
            }
            Request::Progress { id } => self.progress(&id),
            Request::Farm { id } => self.farm_detail(&id),
            Request::Forget { id } => self.forget(&id),
            Request::Share { config } => self.share(config).await,
            Request::Private => self.private(),
            Request::Invite => self.invite(),
            Request::Access => Ok(self.sharing.lock().unwrap().overview()),
            Request::Approve { id, operator } => self.approve(&id, operator),
            Request::Revoke { id } => self.revoke(&id),
        }
    }
}
