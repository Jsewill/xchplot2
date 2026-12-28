use super::{
    command::{Form, Launch},
    process::{self, Output},
    Controller,
};
use crate::{now, save, unique, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{atomic::Ordering, Arc},
};

const MAX_ACTIVE: usize = 12;
const MAX_TASKS: usize = 48;
// Combined stdout allocations and encoded dashboard sizes for completed
// tasks. Active tasks, pending approvals and order events are separate.
const HISTORY_BYTES: usize = 16 * 1024 * 1024;
const REVIEW_TTL: u64 = 15 * 60;

#[derive(Serialize, Deserialize, Clone)]
pub(super) struct Receipt {
    pub request: String,
    pub task: String,
    pub action: String,
    pub time: u64,
    pub outcome: String,
}

#[derive(Serialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Phase {
    Checking,
    Review,
    Ready,
    Running,
    Stopping,
    Stopped,
    Done,
    Incomplete,
    Failed,
    Expired,
}
impl Phase {
    pub fn busy(self) -> bool {
        matches!(self, Self::Checking | Self::Running | Self::Stopping)
    }
    pub fn held(self) -> bool {
        self.busy() || matches!(self, Self::Review | Self::Ready)
    }
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Task {
    pub id: String,
    pub command: String,
    pub title: String,
    pub phase: Phase,
    pub created: u64,
    pub started: u64,
    pub updated: u64,
    pub version: u64,
    pub code: Option<i32>,
    pub error: Option<String>,
    pub scope: Option<Form>,
    pub can_offer: bool,
    pub watch: bool,
    #[serde(skip)]
    output: Arc<Output>,
    #[serde(skip)]
    json: bool,
    #[serde(skip)]
    approval: Option<Approval>,
    #[serde(skip)]
    pub(super) shared: Option<String>,
}
struct Fill {
    selector: Form,
    job: Option<String>,
}
impl Fill {
    fn reviewed(form: &Form, reports: &[Value]) -> Option<Self> {
        let plan = reports.iter().find(|v| {
            v["farming_plan"] == true || v["replot_review"] == true || v["farming_status"] == true
        })?;
        // A parent folder, paths list or exported preview need not identify a
        // saved job. Prefer a participating drive from the ordinary review.
        // Migrations must retain the selected review and its policy binding.
        let mut selector = form.locator();
        if plan["farming_plan"] == true {
            let drive = plan["destinations"].as_array()?.iter().find(|d| {
                d["available"] == true
                    && d["membership"] == "member"
                    && d["directory"].as_str().is_some_and(|path| !path.is_empty())
            });
            if let Some(path) = drive.and_then(|d| d["directory"].as_str()) {
                let mut status = Form::new("status");
                status.set("job", path);
                selector = Some(status);
            }
        }
        Some(Self {
            selector: selector?,
            job: plan["job_id"].as_str().map(String::from),
        })
    }

    fn identify(&mut self, stream: &Output) -> Option<(&Form, &str)> {
        // A new ordinary job gets its identity at execution. Explicit text
        // progress options disable the dashboard, but not the JSON plan.
        if self.job.is_none() {
            self.job = stream.progress.lock().unwrap().job_id().map(String::from);
        }
        if self.job.is_none() {
            self.job = stream
                .messages()
                .iter()
                .find(|v| v["farming_plan"] == true)
                .and_then(|v| v["job_id"].as_str())
                .map(String::from);
        }
        Some((
            &self.selector,
            self.job.as_deref().filter(|s| !s.is_empty())?,
        ))
    }
}

impl Task {
    pub(super) fn new(id: String, form: &Form, launch: &Launch, watch: bool) -> Self {
        let now = now();
        Self {
            id,
            command: form.command.clone(),
            title: launch.title.clone(),
            phase: Phase::Running,
            created: now,
            started: now,
            updated: now,
            version: 1,
            output: Arc::new(Output::new(watch)),
            json: launch.json,
            approval: None,
            scope: form.locator(),
            code: None,
            error: None,
            can_offer: false,
            watch,
            shared: None,
        }
    }
    pub(super) fn aggregate(&self) -> Value {
        self.output.progress.lock().unwrap().aggregate()
    }
    pub(super) fn farm_progress(&self, id: &str) -> Option<Value> {
        self.output.progress.lock().unwrap().for_farm(id)
    }
    fn change(&mut self, phase: Phase) {
        self.phase = phase;
        self.updated = now();
        self.version += 1;
    }
    pub fn expires(&self) -> u64 {
        self.updated + REVIEW_TTL
    }
    fn discard(&mut self) {
        if let Some(Approval {
            generated: Some(path),
            ..
        }) = self.approval.take()
        {
            // This is an unapproved throwaway preview in our own private directory.
            let _ = std::fs::remove_file(path);
        }
        self.change(Phase::Expired);
    }
}

#[derive(Clone)]
struct Approval {
    form: Form,
    generated: Option<PathBuf>,
    expected: Option<String>,
}
fn scope(status: &Value, field: &str) -> Result<String> {
    status[field].as_str().filter(|s|s.len()==64 && s.bytes().all(|c|c.is_ascii_hexdigit()))
        .map(str::to_owned)
        .ok_or_else(||"The plotter could not confirm the selected job and drives. Check that the drives are connected, then reopen the saved job.".into())
}
impl Approval {
    fn check_job(&self, report: &Value) -> Result<()> {
        if self
            .form
            .farm
            .as_deref()
            .is_some_and(|id| report["job_id"].as_str() != Some(id))
        {
            return Err("The selected location no longer confirms the same job. Reconnect its drive or open the new job separately.".into());
        }
        Ok(())
    }
    fn bind(&mut self, output: &Output) -> Result<()> {
        if self.form.control() {
            let reports = output.messages();
            let status = reports
                .last()
                .filter(|v| v["farming_status"] == true || v["replot_status"] == true)
                .ok_or("Open the saved job and check its current status before trying again.")?;
            self.check_job(status)?;
            self.expected = Some(scope(status, "control_scope")?);
            return Ok(());
        }
        if self.form.quote_required() {
            let reports = output.messages();
            let report = reports
                .last()
                .ok_or("No complete quote arrived. Check the order and try again.")?;
            let hire = self.form.command == "market hire";
            // A preview without a live fee check or the required destinations
            // is still useful for budgeting. It is never a reservation.
            if hire && report["ready"] != true {
                return Ok(());
            }
            let quote = report["quote"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or(if hire {
                    "The provider did not return a complete quote. Check the price and try again."
                } else {
                    "No eligible transaction. Check the current deposits and deadlines."
                })?;
            self.expected = Some(quote.to_owned());
            return Ok(());
        }
        if self.form.command != "fill" {
            return Ok(());
        }
        let reports = output.messages();
        let Some(report) = reports
            .iter()
            .find(|v| {
                v.get("farming_plan").is_some()
                    || v.get("replot_review").is_some()
                    || v.get("replot").is_some()
            })
            .or(reports.last())
        else {
            return Err(
                "No complete plan came back. Narrow your selection or inspect the plan separately."
                    .into(),
            );
        };
        self.check_job(report)?;
        if report["feasible"] == false || report["farming_feasible"] == false {
            return Err("This layout cannot be admitted. Check the planner’s recommendations and review again.".into());
        }
        if self.form.yes("replot") != (report["replot_review"] == true) {
            return Err("The saved job and selected mode differ. Choose Replot for a migration or Use free space for an ordinary fill.".into());
        }
        if let Some(path) = self.generated.as_ref() {
            if !path.is_file() {
                return Err("No migration review was saved. Check the preview, then choose an available location.".into());
            }
            let mut grant = self.form.copy_as(
                "fill",
                &[
                    "farmer-pk",
                    "pool-contract-address",
                    "pool-ph",
                    "seed",
                    "devices",
                    "backend",
                    "workers",
                    "tier",
                    "max-vram",
                    "vram-margin",
                    "max-host-ram",
                    "compute",
                    "compute-directory",
                    "compute-broker",
                    "compute-ca",
                    "compute-key",
                    "compute-cert",
                    "compute-owner-id",
                    "compute-local",
                    "compute-inflight",
                    "compute-output",
                    "compute-listen",
                    "compute-advertise",
                    "compute-codec-ram",
                    "compute-frame-bytes",
                    "compute-writers",
                    "compute-timeout-ms",
                    "compute-socket-timeout-ms",
                    "offer-ram",
                    "offer-vram",
                    "offer-backend",
                    "offer-slots",
                    "offer-cpus",
                    "pace",
                    "farm-adapter",
                    "farm-adapter-timeout-ms",
                    "chia-root",
                    "chia-executable",
                    "config",
                    "scratch-write-limit",
                    "construction",
                    "cache-release",
                    "temp-dir",
                    "temp-dirs",
                    "temp-capacity-bytes",
                    "destination-temp",
                    "member-storage",
                    "window-bytes",
                    "checkpoint-bytes",
                    "batch-members",
                    "generation-overlap",
                    "io-overlap",
                    "device",
                    "phase-timing",
                ],
            );
            grant.set(
                "from-plan",
                path.to_str()
                    .ok_or("Use a UTF-8 app folder for migration reviews.")?,
            );
            grant.set("replot", "yes");
            self.form = grant;
        }
        self.expected = Some(scope(report, "fill_scope")?);
        Ok(())
    }
}

#[derive(Default)]
pub struct Registry {
    pub tasks: VecDeque<Task>,
    pub(super) receipts: VecDeque<Receipt>,
}
impl Registry {
    pub fn busy(&self) -> bool {
        self.tasks.iter().any(|t| t.phase.held())
    }
    pub fn sweep(&mut self) -> bool {
        let mut changed = false;
        for task in &mut self.tasks {
            if matches!(task.phase, Phase::Review | Phase::Ready) && task.expires() < now() {
                task.discard();
                changed = true
            }
            if task.command == "market room" && task.phase == Phase::Done && task.expires() < now()
            {
                task.output.orders.lock().unwrap().finish();
            }
        }
        if changed {
            self.trim_history(None);
        }
        changed
    }
    fn trim_history(&mut self, newest: Option<&str>) {
        let mut bytes: usize = self
            .tasks
            .iter()
            .filter(|t| !t.phase.held())
            .map(|t| t.output.history_bytes())
            .sum();
        // Keep the latest result even when a long-running watch is the oldest
        // item in activity. Trim whole large reports, never JSON fragments.
        for task in &mut self.tasks {
            if bytes <= HISTORY_BYTES {
                break;
            }
            if task.phase.held() || Some(task.id.as_str()) == newest {
                continue;
            }
            let released = task.output.trim_history();
            if released != 0 {
                bytes -= released;
                task.version += 1;
            }
        }
    }
    fn room(&mut self) -> Result<()> {
        if self.tasks.iter().filter(|t| t.phase.held()).count() >= MAX_ACTIVE {
            return Err(
                "Finish a running action or dismiss an old review before starting another.".into(),
            );
        }
        while self.tasks.len() >= MAX_TASKS {
            let i = self
                .tasks
                .iter()
                .position(|t| !t.phase.held())
                .ok_or("Wait for a running action to finish.")?;
            self.tasks.remove(i);
        }
        Ok(())
    }
    fn find(&self, id: &str) -> Result<&Task> {
        self.tasks.iter().find(|t|t.id==id).ok_or_else(||"This action is no longer in recent activity. Reopen the saved job to check its status.".to_owned())
    }
    fn find_mut(&mut self, id: &str) -> Result<&mut Task> {
        self.tasks.iter_mut().find(|t| t.id == id).ok_or_else(|| {
            "This action has expired. Review the current job before retrying.".to_owned()
        })
    }
    pub fn outcome(&self, request: &str) -> Option<Value> {
        self.receipts
            .iter()
            .find(|r| r.request == request)
            .map(|r| json!({"id":r.task,"outcome":r.outcome}))
    }
    fn receive(
        &mut self,
        controller: &Controller,
        request: &str,
        id: &str,
        action: &str,
        durable: bool,
    ) -> Result<()> {
        if request.len() < 16
            || request.len() > 96
            || !request
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
        {
            return Err("A request ID is missing. Reopen the app and try again.".into());
        }
        let mut next = self.receipts.clone();
        if next.len() >= 256 {
            let i = next
                .iter()
                .position(|r| !self.tasks.iter().any(|t| t.id == r.task && t.phase.held()))
                .ok_or("Wait for one action to finish.")?;
            next.remove(i);
        }
        next.push_back(Receipt {
            request: request.into(),
            task: id.into(),
            action: action.into(),
            time: now(),
            outcome: "pending".into(),
        });
        if durable {
            save(&controller.root.join("actions.json"), &next)?
        }
        self.receipts = next;
        Ok(())
    }
    fn record(&mut self, controller: &Controller, id: &str, phase: Phase, durable: bool) {
        if !phase.held() {
            self.trim_history(Some(id));
        }
        for receipt in self.receipts.iter_mut().filter(|r| r.task == id) {
            receipt.outcome = serde_json::to_value(phase)
                .unwrap()
                .as_str()
                .unwrap()
                .into();
        }
        if durable && save(&controller.root.join("actions.json"), &self.receipts).is_err() {
            if let Ok(task) = self.find_mut(id) {
                task.error.get_or_insert("The action finished but its receipt could not be saved. Check the job before retrying.".into());
            }
        }
    }
}

impl Controller {
    pub(super) fn phone_session(&self, id: &str) -> Result<super::phone::Session> {
        let task = self.jobs.lock().unwrap().find(id)?.clone();
        if task.command != "phone" || task.phase != Phase::Running || !task.json {
            return Err("Open a running phone session first.".into());
        }
        super::phone::Session::from_messages(&task.output.messages())
    }

    pub(super) fn progress(&self, id: &str) -> Result<Value> {
        let output = self.jobs.lock().unwrap().find(id)?.output.clone();
        let result = output.progress.lock().unwrap().view();
        Ok(result)
    }
    pub(super) fn details(&self, id: &str) -> Result<Value> {
        let task = self.jobs.lock().unwrap().find(id)?.clone();
        let mut result = task.output.details(task.json);
        result["task"] = json!(task);
        if task.command == "market room" && task.phase == Phase::Done {
            result["expires"] = json!(task.expires());
        }
        if let Some(approval) = &task.approval {
            let mut form = approval.form.clone();
            let volunteer = form.command.starts_with("compute ");
            form.values.retain(|k, _| {
                (k == "pool" && volunteer)
                    || !matches!(
                        k.as_str(),
                        "link"
                            | "privateLink"
                            | "source"
                            | "sources"
                            | "seed"
                            | "memo"
                            | "pool"
                            | "compute-key"
                            | "key"
                            | "owner-share"
                    )
            });
            result["form"] = json!(form);
            result["expires"] = json!(task.expires());
        }
        Ok(result)
    }

    pub(super) fn submit(
        self: &Arc<Self>,
        request: String,
        form: Form,
        watch: bool,
        external: Option<(String, String)>,
    ) -> Result<Value> {
        let mut jobs = self.jobs.lock().unwrap();
        if let Some(previous) = jobs.outcome(&request) {
            return Ok(previous);
        }
        let form = form.normalize()?;
        form.check_backend(self.engine.as_ref().map_err(Clone::clone)?.group_commands)?;
        if watch
            && (form.command != "status" || form.html() || form.yes("inspect") || form.yes("live"))
        {
            return Err("Watch a saved job separately from HTML reports, physical inspections and live probes.".into());
        }
        jobs.room()?;
        let mut launch = form.prepare()?;
        let id = unique()?;
        let mut task = Task::new(id.clone(), &form, &launch, watch);
        let mut write = false;
        if let Some((share, scope)) = external {
            if !matches!(form.command.as_str(), "pause" | "drain" | "resume")
                || !form.yes("policy-only")
                || scope.len() != 64
            {
                return Err("This action requires the farm owner.".into());
            }
            launch.args.extend(["--if-scope".into(), scope]);
            task.shared = Some(share);
            write = true;
        } else if form.requires_confirmation() {
            let mut approval = Approval {
                form: form.clone(),
                generated: None,
                expected: None,
            };
            if let Some(mut preview) = form.preview() {
                if form.command == "fill"
                    && form.yes("replot")
                    && !form.yes("resume")
                    && form.first("manifest").is_none()
                    && form.first("from-plan").is_none()
                {
                    let path = self.root.join(format!("migration-{id}.plan"));
                    preview.set(
                        "save-plan",
                        path.to_str().ok_or("Choose a UTF-8 app directory.")?,
                    );
                    approval.generated = Some(path);
                }
                task.change(Phase::Checking);
                launch = preview.prepare()?;
                task.json = launch.json;
            } else {
                task.change(Phase::Review);
            }
            task.approval = Some(approval);
        } else if watch {
            launch.args.push("--watch".into());
        }
        let active = task.phase.busy();
        let phase = task.phase;
        jobs.receive(self, &request, &id, &task.command, write)?;
        jobs.tasks.push_back(task);
        drop(jobs);
        if active {
            self.launch(&id, launch, write, None)
        }
        self.notify();
        Ok(json!({"id":id,"phase":phase}))
    }

    pub(super) fn confirm(
        self: &Arc<Self>,
        request: String,
        id: &str,
        offer: bool,
        remote: Option<&str>,
    ) -> Result<Value> {
        let mut jobs = self.jobs.lock().unwrap();
        if let Some(previous) = jobs.outcome(&request) {
            return Ok(previous);
        }
        jobs.sweep();
        let task = jobs.find(id)?;
        let authorized = match remote {
            Some(grant) => {
                task.phase == Phase::Ready
                    && task.shared.as_deref() == Some(grant)
                    && task.can_offer
                    && !offer
            }
            None => task.phase == Phase::Review || (!offer && task.phase == Phase::Ready),
        };
        if !authorized || (offer && !task.can_offer) {
            return Err(
                "This review is no longer available for that action. Check current activity."
                    .into(),
            );
        }
        let approval = task
            .approval
            .clone()
            .ok_or("Please review the form again.")?;
        let mut launch = approval.form.prepare()?;
        if let Some(scope) = approval.expected {
            let option = if approval.form.quote_required() {
                "--if-quote"
            } else {
                "--if-scope"
            };
            launch.args.extend([option.into(), scope])
        } else if approval.form.control() || approval.form.command == "fill" {
            return Err("The job and drives have not been reviewed. Reopen the job and review them before continuing.".into());
        } else if approval.form.quote_required() {
            return Err(
                "Complete the order details and request a live quote before continuing.".into(),
            );
        }
        jobs.receive(self, &request, id, &approval.form.command, !offer)?;
        let task = jobs.find_mut(id)?;
        let mut fill = None;
        if offer {
            task.change(Phase::Ready);
        } else {
            if approval.form.command == "fill" {
                fill = Fill::reviewed(&approval.form, &task.output.messages());
            }
            task.scope = fill
                .as_ref()
                .map(|f| f.selector.clone())
                .or_else(|| approval.form.locator());
            task.output = Default::default();
            task.json = launch.json;
            task.started = now();
            task.code = None;
            task.approval = None;
            task.change(Phase::Running);
        }
        let phase = task.phase;
        drop(jobs);
        if !offer {
            self.launch(id, launch, true, fill)
        }
        self.notify();
        Ok(json!({"id":id,"phase":phase}))
    }
    pub(super) fn stop(&self, id: &str) -> Result<Value> {
        // Sharing and stopping a watch both take the access lock first. A
        // watcher cannot be stopped between selection and publication.
        let sharing = self.sharing.lock().unwrap();
        if sharing.watching(id) {
            return Err("Turn off remote access for this farm before stopping its watch.".into());
        }
        self.stop_task(id)
    }
    pub(super) fn stop_task(&self, id: &str) -> Result<Value> {
        let mut jobs = self.jobs.lock().unwrap();
        let task = jobs.find_mut(id)?;
        match task.phase {
            Phase::Checking | Phase::Running => {
                task.change(Phase::Stopping);
                task.output.stop.store(true, Ordering::Release);
            }
            Phase::Review | Phase::Ready => task.discard(),
            _ => {}
        }
        let phase = task.phase;
        if phase == Phase::Expired {
            jobs.trim_history(None);
        }
        drop(jobs);
        self.notify();
        Ok(json!({"id":id,"phase":phase}))
    }
}

impl Controller {
    fn launch(self: &Arc<Self>, id: &str, launch: Launch, write: bool, mut fill: Option<Fill>) {
        let owner = self.clone();
        let id = id.to_owned();
        let mut launch = launch;
        let task = self.jobs.lock().unwrap().find(&id).unwrap().clone();
        let order = matches!(
            task.command.as_str(),
            "market resume"
                | "market earn"
                | "market demo"
                | "market pool"
                | "market room"
                | "market check"
                | "market save"
                | "market forget"
                | "market cancel"
        ) || task.command == "market hire" && !launch.json;
        let monitor = task.phase != Phase::Checking
            && (task.command != "status" || launch.json)
            && matches!(
                task.command.as_str(),
                "fill" | "status" | "grow" | "plot" | "batch"
            )
            && !launch.args.iter().any(|a| {
                matches!(
                    a.as_str(),
                    "--plan-only"
                        | "--progress"
                        | "--no-progress"
                        | "--revalidate"
                        | "--inventory"
                        | "--assess-jobs"
                        | "--metadata-only"
                )
            });
        if order || monitor {
            launch.args.push("--progress-json".into());
        }
        let stream = task.output;
        tokio::task::spawn_blocking(move || {
            let mut started = false;
            let result = owner
                .engine
                .as_ref()
                .map_err(Clone::clone)
                .and_then(|engine| {
                    process::execute(&engine.path, launch, stream.clone(), || {
                        let mut jobs = owner.jobs.lock().unwrap();
                        if let Ok(task) = jobs.find_mut(&id) {
                            task.change(task.phase);
                        }
                        drop(jobs);
                        if fill.is_none() {
                            owner.observe(&id);
                        } else if let Some((selector, job)) = fill
                            .as_mut()
                            .filter(|_| !started)
                            .and_then(|f| f.identify(&stream))
                        {
                            started = true;
                            let owner = owner.clone();
                            let selector = selector.clone();
                            let job = job.to_owned();
                            tokio::task::spawn_blocking(move || {
                                owner.refresh_fill(&selector, &job, false)
                            });
                        }
                        owner.notify();
                    })
                });
            owner.observe(&id);
            if let Some((selector, job)) = fill.as_mut().and_then(|f| f.identify(&stream)) {
                owner.refresh_fill(selector, job, true);
            }
            let mut jobs = owner.jobs.lock().unwrap();
            let Ok(task) = jobs.find_mut(&id) else { return };
            let mut phase = match result {
                Err(error) => {
                    task.error = Some(error);
                    Phase::Failed
                }
                Ok(end) => {
                    task.code = end.code;
                    if end.stopped || task.phase == Phase::Stopping {
                        Phase::Stopped
                    }
                    // Status returns 2 with a partial, useful report when a drive
                    // is missing. A local control may still be reviewed, but bind
                    // it to the engine's exact scope just as on a complete report.
                    else if end.code == Some(2)
                        && task.phase == Phase::Checking
                        && task.approval.as_ref().is_some_and(|a| a.form.control())
                    {
                        Phase::Review
                    } else if (end.code == Some(2)
                        && task.command == "status"
                        && stream.messages().last().is_some_and(|v| {
                            v["farming_status"] == true || v["replot_status"] == true
                        }))
                        || (end.code == Some(4)
                            && matches!(task.command.as_str(), "fill" | "resume"))
                    {
                        Phase::Incomplete
                    } else if end.code != Some(0) {
                        Phase::Failed
                    } else if task.phase == Phase::Checking {
                        Phase::Review
                    } else {
                        Phase::Done
                    }
                }
            };
            if phase == Phase::Review {
                if let Some(approval) = task.approval.as_mut() {
                    if let Err(error) = approval.bind(&stream) {
                        task.error = Some(error);
                        phase = Phase::Failed;
                    } else {
                        task.can_offer = approval.expected.is_some()
                            && approval.form.remote_start_allowed()
                            && stream.messages().iter().any(|v| v["existing_job"] == false);
                    }
                }
            } else if phase == Phase::Failed && task.error.is_none() {
                task.error=Some(if stream.diagnostic().trim().is_empty(){
                    "The plotter stopped before completion. Inspect the saved work before restarting."
                }else{"The plotter could not finish. Review the explanation below."}.into());
            }
            // Discard a live invoice or invitation as soon as the session ends.
            if task.command != "market room" || phase != Phase::Done {
                task.output.orders.lock().unwrap().finish();
            }
            if task.command == "phone" && !phase.busy() {
                task.output.forget_output();
            }
            if phase != Phase::Review && task.approval.is_some() {
                task.discard()
            }
            task.change(phase);
            jobs.record(&owner, &id, phase, write);
            drop(jobs);
            owner.notify();
        });
    }
    // A fill emits a plan and publication counters, not a saved status report.
    // Read the saved metadata once on attachment and once on exit, independent
    // of any open window. Do not probe drives or services on each progress tick.
    fn refresh_fill(&self, selector: &Form, job: &str, final_read: bool) {
        let Ok(engine) = &self.engine else { return };
        let Ok(status) = selector.prepare() else {
            return;
        };
        let result = Arc::new(Output::default());
        if process::execute(&engine.path, status, result.clone(), || {}).is_err() {
            return;
        }
        // The selected drive may have been moved, remounted or repurposed.
        // Only the engine's saved status can attach the matching farm.
        if let Some(sample) = result.messages().iter().rev().find(|sample| {
            sample["job_id"] == job
                && (sample["farming_status"] == true || sample["replot_status"] == true)
        }) {
            self.record_farm(selector.clone(), sample, final_read);
            self.notify();
        }
    }
    fn observe(&self, id: &str) {
        let task = self.jobs.lock().unwrap().find(id).ok().cloned();
        let Some(task) = task else { return };
        if !task.json
            || !matches!(
                task.command.as_str(),
                "status" | "pause" | "resume" | "drain" | "retire" | "fill"
            )
        {
            return;
        }
        if let Some(locator) = task.scope {
            // Stderr dashboard frames arrive independently of saved status.
            // A frame alone must never renew the age of an old observation.
            let messages = task.output.new_messages();
            if let Some(sample) = messages
                .iter()
                .rev()
                .find(|v| v["farming_status"] == true || v["replot_status"] == true)
            {
                self.observe_farm(locator, sample);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_history_protects_live_reviews_and_the_latest_completion() {
        use crate::controller::progress::Records;
        let mut jobs = Registry::default();
        let mut form = Form::new("status");
        form.set("job", "/drive");
        let launch = form.prepare().unwrap();
        let frame = format!(
            "\x1e{{\"dashboard\":1,\"jobId\":\"one\",\"members\":17,\"private\":\"{}\"}}\n",
            "x".repeat(1024 * 1024)
        );
        let mut records = Records::default();
        for n in 0..20 {
            let mut task = Task::new(n.to_string(), &form, &launch, false);
            task.phase = match n {
                1 => Phase::Running,
                2 => Phase::Review,
                3 => Phase::Ready,
                _ => Phase::Done,
            };
            records.push(frame.as_bytes(), &task.output);
            jobs.tasks.push_back(task);
        }
        jobs.trim_history(Some("0"));
        for id in ["0", "1", "2", "3", "19"] {
            assert!(jobs.find(id).unwrap().output.history_bytes() > 0);
        }
        let old = jobs.find("4").unwrap();
        assert_eq!(old.output.history_bytes(), 0);
        assert_eq!(old.aggregate()["members"], 17);
        assert!(old.aggregate().get("private").is_none());
        let bytes: usize = jobs
            .tasks
            .iter()
            .filter(|t| !t.phase.held())
            .map(|t| t.output.history_bytes())
            .sum();
        assert!(bytes <= HISTORY_BYTES);
    }

    #[test]
    fn saved_fill_uses_an_available_member_and_retains_the_review_for_migrations() {
        let mut form = Form::new("fill");
        form.set("from-plan", "/review");
        let plan = json!({"farming_plan":true,"destinations":[
            {"directory":"/offline","membership":"member","available":false},
            {"directory":"/old","membership":"detached","available":true},
            {"directory":"/current","membership":"member","available":true}
        ]});
        let fill = Fill::reviewed(&form, &[plan]).unwrap();
        assert_eq!(fill.selector.first("job"), Some("/current"));
        assert!(fill.job.is_none());
        form.set("replot", "yes");
        let mut migration =
            Fill::reviewed(&form, &[json!({"replot_review":true,"job_id":"saved"})]).unwrap();
        let (selector, job) = migration.identify(&Output::default()).unwrap();
        assert_eq!(selector.first("from-plan"), Some("/review"));
        assert_eq!(job, "saved");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn text_progress_does_not_prevent_reopening_a_new_fill() {
        use std::{fs, os::unix::fs::PermissionsExt, time::Duration};
        // A package fixture emits structured reports only. No dashboard,
        // actual drives, plotting or installed executable are involved.
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("xchplot2");
        let script = r#"#!/bin/sh
case "$1" in
  --version) echo '{"version":"VERSION","revision":"test","gpu_build":"sycl","group_commands":true,"tiers":""}' ;;
  fill)
    case " $* " in
      *" --progress-json "*) exit 1 ;;
      *" --plan-only "*) echo '{"farming_plan":true,"fill_scope":"SCOPE","destinations":[{"directory":"/member","membership":"member","available":true}]}' ;;
      *" --progress "*|*" --no-progress "*) echo '{"farming_plan":true,"job_id":"new"}' ;;
      *) exit 1 ;;
    esac ;;
  status)
    [ "$4" = /member ] || exit 1
    echo '{"farming_status":true,"job_id":"new","diagnosis":{"status":"complete"}}' ;;
  *) exit 1 ;;
esac
"#.replace("VERSION",env!("CARGO_PKG_VERSION")).replace("SCOPE",&"a".repeat(64));
        fs::write(&path, script).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
        for option in ["yes", "no"] {
            let root = temp.path().join(option);
            fs::create_dir(&root).unwrap();
            let open = || Controller::new(root.clone(), temp.path().into()).unwrap();
            let owner = open();
            let mut form = Form::new("fill");
            form.set("folders", "/parent");
            form.set("progress", option);
            let submitted = owner.submit(unique().unwrap(), form, false, None).unwrap();
            let id = submitted["id"].as_str().unwrap();
            let wait = || async {
                let mut changes = owner.changes.subscribe();
                loop {
                    let phase = owner.jobs.lock().unwrap().find(id).unwrap().phase;
                    if !phase.busy() {
                        return phase;
                    }
                    changes.changed().await.unwrap();
                }
            };
            assert!(
                tokio::time::timeout(Duration::from_secs(5), wait())
                    .await
                    .unwrap()
                    == Phase::Review
            );
            owner.confirm(unique().unwrap(), id, false, None).unwrap();
            assert!(
                tokio::time::timeout(Duration::from_secs(5), wait())
                    .await
                    .unwrap()
                    == Phase::Done
            );
            assert_eq!(
                open().farm_detail("new").unwrap()["farm"]["locator"]["values"]["job"][0],
                "/member"
            );
        }
    }

    #[test]
    fn a_review_for_a_replacement_drive_cannot_change_the_selected_job() {
        let mut form = Form::new("pause");
        form.farm = Some("reviewed".into());
        let approval = Approval {
            form,
            expected: None,
            generated: None,
        };
        assert!(approval.check_job(&json!({"job_id":"reviewed"})).is_ok());
        assert!(approval.check_job(&json!({"job_id":"another"})).is_err());
        assert!(approval.check_job(&json!({})).is_err());
    }
}
