//! The native window sends a form, never an argv, shell program or command line.
//! Only this module can translate a reviewed field into an engine option.
use crate::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, sync::LazyLock};

#[derive(Deserialize)]
struct Catalog {
    #[serde(rename = "groupCommands")]
    group_commands: Vec<String>,
    #[serde(rename = "groupOptions")]
    group_options: Vec<String>,
    fields: BTreeMap<String, Field>,
    operations: BTreeMap<String, Operation>,
}
#[derive(Deserialize, Default)]
struct Field {
    #[serde(rename = "type")]
    kind: Option<String>,
    multi: Option<bool>,
    choices: Option<Vec<String>>,
}
#[derive(Deserialize)]
struct Operation {
    title: String,
    keys: Vec<String>,
    #[serde(default)]
    pos: Vec<String>,
    #[serde(default)]
    required: Vec<String>,
    #[serde(default)]
    fields: BTreeMap<String, Field>,
    #[serde(default)]
    json: bool,
}
static CATALOG: LazyLock<Catalog> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../catalog.json")).expect("built-in GUI catalog")
});

#[derive(Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Form {
    pub command: String,
    // Optional local selection guard. This is never an engine argument or a grant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub farm: Option<String>,
    #[serde(default)]
    pub values: BTreeMap<String, Vec<String>>,
}

pub struct Launch {
    pub args: Vec<String>,
    pub input: String,
    pub json: bool,
    pub title: String,
}

impl Form {
    pub fn new(name: &str) -> Self {
        Self {
            command: name.to_owned(),
            ..Self::default()
        }
    }
    pub fn first(&self, key: &str) -> Option<&str> {
        self.values.get(key)?.first().map(String::as_str)
    }
    pub fn yes(&self, key: &str) -> bool {
        self.first(key) == Some("yes")
    }
    pub fn set(&mut self, key: &str, value: impl Into<String>) {
        self.values.insert(key.into(), vec![value.into()]);
    }
    pub fn copy_as(&self, command: &str, fields: &[&str]) -> Self {
        let mut out = Self::new(command);
        for field in fields {
            if let Some(values) = self.values.get(*field) {
                out.values.insert((*field).into(), values.clone());
            }
        }
        out
    }
    pub fn locator(&self) -> Option<Form> {
        match self.command.as_str() {
            "plan" | "fill" | "status" | "pause" | "drain" | "resume" | "retire" => {
                let mut locator = self.copy_as("status", &["manifest", "from-plan", "job"]);
                if locator.values.is_empty() {
                    locator.set("job", self.first("folders")?);
                }
                Some(locator)
            }
            _ => None,
        }
    }
    pub(super) fn normalize(self) -> Result<Self> {
        if !matches!(self.command.as_str(), "fill" | "plan") || !self.yes("status") {
            return Ok(self);
        }
        // The CLI permits status as a shorthand. Normalize it before choosing
        // permissions, so no plotting defaults or write options can follow it.
        if self.yes("replot")
            || self.yes("plan-only")
            || self.values.get("folders").is_some_and(|v| v.len() != 1)
        {
            return Err(
                "Choose one saved job to check. Review fill or replot changes separately.".into(),
            );
        }
        let mut status = self
            .locator()
            .ok_or("Choose an existing job folder, review or manifest first.")?;
        for (key, values) in self.values {
            if matches!(
                key.as_str(),
                "folders" | "status" | "replot" | "manifest" | "from-plan"
            ) {
                continue;
            }
            if !CATALOG.operations["status"].keys.contains(&key) {
                return Err(format!(
                    "Remove --{key} to check progress, or open the saved job from Overview."
                ));
            }
            status.values.insert(key, values);
        }
        Ok(status)
    }
    pub(super) fn html(&self) -> bool {
        self.command == "status" && (self.yes("web") || self.first("web-dir").is_some())
    }
    pub(super) fn control(&self) -> bool {
        matches!(
            self.command.as_str(),
            "pause" | "drain" | "resume" | "retire"
        ) || self.command == "fill" && self.yes("cancel-update")
    }
    pub(super) fn quote_required(&self) -> bool {
        matches!(
            self.command.as_str(),
            "market hire" | "market settle" | "market refund" | "market undo"
        )
    }
    pub fn preview(&self) -> Option<Self> {
        if self.control() {
            let mut status = self.locator().unwrap_or_else(|| Form::new("status"));
            for key in ["config", "max-host-ram"] {
                if let Some(v) = self.first(key) {
                    status.set(key, v);
                }
            }
            return Some(status);
        }
        let mut review = self.clone();
        match self.command.as_str() {
            "fill" if !self.yes("plan-only") && !self.yes("status") => {
                review.values.remove("save-plan");
                review.set("plan-only", "yes");
            }
            "market hire" if !self.yes("preview") => review.set("preview", "yes"),
            "market earn" if !self.yes("check") => {
                // The preflight is local. Listing and payment options are incompatible
                // with --check. Mirror the continuous offer's default member limit.
                review = self.copy_as(
                    "market earn",
                    &[
                        "price",
                        "asset",
                        "payout",
                        "max-members",
                        "group-members",
                        "strength",
                        "max-host-ram",
                        "max-vram",
                        "devices",
                        "temp-dir",
                        "profile",
                        "network",
                        "chia-root",
                        "chia-executable",
                    ],
                );
                if self.yes("continuous") && self.first("max-members").is_none() {
                    review.set("max-members", "1024");
                }
                review.set("check", "yes");
            }
            "market settle" | "market refund" | "market undo" if self.yes("submit") => {
                review.values.remove("submit");
            }
            _ => return None,
        }
        Some(review)
    }
    pub fn remote_start_allowed(&self) -> bool {
        self.command == "fill"
            && self.first("folders").is_some()
            && self.farm.is_none()
            && !self.yes("replot")
            && !self.yes("plan-only")
            && !self.yes("resume")
            && self.values.keys().all(|key| {
                matches!(
                    key.as_str(),
                    "folders"
                        | "directory-only"
                        | "max-groups"
                        | "max-total-members"
                        | "leave-free"
                        | "k"
                        | "strength"
                        | "devices"
                        | "tier"
                        | "compute"
                        | "farmer-pk"
                        | "pool-ph"
                        | "pool-contract-address"
                        | "group-members"
                        | "replot"
                        | "collection"
                        | "pace"
                        | "max-host-ram"
                        | "max-vram"
                        | "scratch-write-limit"
                )
            })
    }
    pub fn requires_confirmation(&self) -> bool {
        match self.command.as_str() {
            "status" if self.html() => true,
            "fill" => !self.yes("status") && !self.yes("plan-only"),
            "market hire" => !self.yes("preview"),
            "market earn" => !self.yes("check"),
            "market settle" | "market refund" | "market undo" => self.yes("submit"),
            "practice" => self.first("keep").is_some(),
            "compute approve" | "compute deny" => self.first("request").is_some(),
            "plan"
            | "doctor"
            | "verify"
            | "compute discover"
            | "compute status"
            | "status"
            | "devices"
            | "market demo"
            | "market estimate"
            | "market offers"
            | "market find"
            | "market check"
            | "market status"
            | "compute firewall"
            | "compute service print"
            | "compute service status"
            | "compute members"
            | "completions" => false,
            _ => true,
        }
    }
    // The bundled engine reports its capabilities independently of the host OS.
    // Check before posting a review, even for a form restored from a previous build.
    pub(super) fn check_backend(&self, grouped: bool) -> Result<()> {
        if grouped {
            return Ok(());
        }
        let command = self.command.as_str();
        let group_command = CATALOG
            .group_commands
            .iter()
            .any(|item| command.split(' ').next() == Some(item.as_str()));
        let group_files = matches!(
            command,
            "plot" | "market hire" | "market earn" | "market estimate"
        ) && self
            .first("group-members")
            .is_some_and(|members| members != "1");
        let configured = matches!(command, "plot" | "batch")
            && self.values.keys().any(|k| {
                k.starts_with("compute-")
                    || k.starts_with("offer-")
                    || CATALOG.group_options.contains(k)
            });
        if matches!(command, "market find" | "market pool")
            && (self.first("discovery").is_some_and(|d| d != "off")
                || self.first("interface").is_some()
                || (command == "market pool" && self.first("name").is_some()))
        {
            return Err("This build can connect to a pool by link or directory. Use a Linux or Windows controller for LAN discovery.".into());
        }
        if group_command
            || group_files
            || configured
            || (command == "market hire" && self.first("fill").is_some())
        {
            return Err("This plotter supports single-member files. Use a Linux or Windows controller for grouped plotting, fill and compute pools.".into());
        }
        Ok(())
    }

    pub fn prepare(&self) -> Result<Launch> {
        let op = CATALOG
            .operations
            .get(&self.command)
            .ok_or("This action is not available in this version of xchplot2.")?;
        if self.command == "fill" {
            if self.farm.is_some()
                && self.yes("replot")
                && !self.yes("resume")
                && self.first("from-plan").is_none()
                && self.first("manifest").is_none()
            {
                return Err("Continue this replot from its saved review or select Resume on the original drive.".into());
            }
            // --replot-inventory also selects replotting in the CLI. Never
            // let an advanced option change what the user agreed to review.
            if !self.yes("replot") && self.first("replot-inventory").is_some() {
                return Err(
                    "Choose Replot before selecting an inventory of existing plots.".into(),
                );
            }
            let maintenance = self.control()
                || self.first("relocate").is_some()
                || self.first("repair-damaged").is_some()
                || ["update", "extend", "repair-only"]
                    .iter()
                    .any(|k| self.yes(k));
            if self.yes("replot") && maintenance {
                return Err("Review this saved-job change separately from replotting. Open the saved job first.".into());
            }
            if self.control() && (self.yes("plan-only") || self.yes("status")) {
                return Err("Choose either a saved-job change or a read-only preview.".into());
            }
        }
        if self.command == "verify"
            && self.first("incremental").is_some()
            && self.yes("no-incremental")
        {
            return Err("Choose a verification cache or disable it, then try again.".into());
        }
        if self.command == "compute plotting add-pool"
            && self.first("invitation").is_some()
            && self.first("poolId").is_some()
        {
            return Err("Choose either the pool ID or its invitation file.".into());
        }
        for (key, values) in &self.values {
            if !op.keys.contains(key) && !op.pos.contains(key) {
                return Err(format!(
                    "Remove the unsupported setting “{key}” and try again."
                ));
            }
            if values.is_empty() || values.len() > 16_384 {
                return Err(
                    "Check the number of inputs. For large lists choose a paths file.".into(),
                );
            }
        }
        for key in &op.required {
            if !self.values.contains_key(key) {
                return Err(format!("Choose a value for {}.", key.replace('-', " ")));
            }
        }
        let json = match self.command.as_str() {
            "status" => !self.html(),
            "market hire" => self.yes("preview"),
            _ => op.json,
        };
        let title = if self.command == "fill" && self.yes("replot") {
            "Replot test drives".to_owned()
        } else {
            op.title.clone()
        };
        let mut launch = Launch {
            args: self.command.split(' ').map(str::to_owned).collect(),
            input: String::new(),
            json,
            title,
        };
        if json {
            launch.args.push("--json".into())
        }
        if self.command == "status" && !self.html() {
            launch.args.push("--no-web".into())
        }
        if self.command == "fill" && !self.values.contains_key("replot") {
            launch.args.push("--no-replot".into());
        }
        // Positionals are first so a variable-length --temp-dirs cannot eat the target.
        let mut skipped = false;
        for key in op.pos.iter().chain(&op.keys) {
            // --replot creates a *new* review. A saved migration is selected
            // by the engine from its recorded identity, without either flag.
            if self.command == "fill"
                && key == "replot"
                && self.yes("replot")
                && (self.first("from-plan").is_some()
                    || self.yes("resume")
                    || self.first("manifest").is_some())
            {
                continue;
            }
            let positional = op.pos.contains(key);
            let Some(values) = self.values.get(key) else {
                skipped |= positional;
                continue;
            };
            if positional && skipped {
                return Err("Complete the preceding input first.".into());
            }
            let base = CATALOG
                .fields
                .get(key)
                .ok_or("The app and its action catalog are out of sync.")?;
            let default = Field::default();
            let field = op.fields.get(key).unwrap_or(&default);
            let kind = field
                .kind
                .as_deref()
                .or(base.kind.as_deref())
                .unwrap_or("text");
            let multiple = field.multi.or(base.multi).unwrap_or(false);
            if kind == "pair" {
                if values.len() % 2 != 0 {
                    return Err(format!("Complete both paths for {key}."));
                }
            } else if !multiple && values.len() != 1 {
                return Err(format!("Choose one value for {key}."));
            }
            for (i, value) in values.iter().enumerate() {
                if value.trim().is_empty()
                    || value.len() > 32768
                    || value.starts_with(['-', '@'])
                    || value.chars().any(char::is_control)
                {
                    return Err(format!("Check {key}. Use full paths and single-line values without leading - or @."));
                }
                if kind == "select" {
                    if let Some(choices) = field.choices.as_ref().or(base.choices.as_ref()) {
                        if !choices.contains(value) {
                            return Err(format!("Choose a listed value for {key}."));
                        }
                    }
                }
                if matches!(kind, "switch" | "toggle") {
                    match value.as_str() {
                        "yes" => launch.args.push(format!("--{key}")),
                        "no" if kind == "toggle" => launch.args.push(format!("--no-{key}")),
                        _ => return Err(format!("Select a valid setting for {key}.")),
                    }
                    continue;
                }
                if !positional && !(kind == "pair" && i % 2 == 1 || key == "temp-dirs" && i > 0) {
                    launch.args.push(format!("--{key}"));
                }
                // Private invitations go through the child's input pipe, never the process list.
                if self.command.starts_with("market ")
                    && kind == "private"
                    && (value.contains("://") || key == "privateLink" || key == "link")
                {
                    launch.args.push("-".into());
                    launch.input.push_str(value);
                    launch.input.push('\n');
                } else {
                    launch.args.push(value.clone());
                }
            }
        }
        Ok(launch)
    }
}

pub fn reports(bytes: &[u8]) -> Vec<Value> {
    // The engine writes newline-delimited JSON. Never infer state from a translated message.
    let mut messages: Vec<Value> = bytes
        .rsplit(|b| *b == b'\n')
        .filter(|line| !line.is_empty())
        .filter_map(|line| serde_json::from_slice(line).ok())
        .take(8)
        .collect();
    messages.reverse();
    messages
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_form_catalog_is_consistent() {
        for (command, op) in &CATALOG.operations {
            for key in op.keys.iter().chain(&op.pos) {
                assert!(CATALOG.fields.contains_key(key), "{command} / {key}");
                assert_ne!(op.keys.contains(key), op.pos.contains(key), "{key}");
            }
            for key in op.required.iter().chain(op.fields.keys()) {
                assert!(
                    op.keys.contains(key) || op.pos.contains(key),
                    "{command} / {key}"
                );
            }
        }
    }
    #[test]
    fn single_file_builds_can_connect_and_plot_but_cannot_run_group_work() {
        for name in ["compute join", "plan", "fill", "status", "grow"] {
            assert!(Form::new(name).check_backend(false).is_err());
            assert!(Form::new(name).check_backend(true).is_ok());
        }
        for name in ["market pool", "market find"] {
            let mut form = Form::new(name);
            form.set("discovery", "off");
            form.check_backend(false).unwrap();
            form.set("discovery", "on");
            assert!(form.check_backend(false).is_err());
            form.check_backend(true).unwrap();
        }
        for name in ["plot", "market earn", "market hire", "market estimate"] {
            let mut form = Form::new(name);
            form.set("group-members", "1");
            form.check_backend(false).unwrap();
            form.set("group-members", "2");
            assert!(form.check_backend(false).is_err());
        }
        for option in ["compute-directory", "offer-ram", "construction"] {
            let mut form = Form::new("batch");
            form.set(option, "value");
            assert!(form.check_backend(false).is_err());
        }
        Form::new("practice").check_backend(false).unwrap();
    }

    #[test]
    fn status_never_inherits_plot_or_telemetry_flags() {
        for command in ["fill", "plan"] {
            let mut form = Form::new(command);
            form.set("folders", "/farm");
            form.set("status", "yes");
            form.set("replot", "no");
            let mut status = form.clone().normalize().unwrap();
            assert!(!status.requires_confirmation());
            assert_eq!(
                status.prepare().unwrap().args,
                ["status", "--json", "--no-web", "/farm"]
            );
            status.set("web-dir", "/private");
            assert!(status.requires_confirmation());
            assert_eq!(
                status.prepare().unwrap().args,
                ["status", "/farm", "--web-dir", "/private"]
            );
            form.set("replot", "yes");
            assert!(form.normalize().is_err());
        }
    }
    #[test]
    fn a_saved_replot_cannot_start_a_second_migration() {
        let mut form = Form::new("fill");
        form.set("folders", "/farm");
        form.set("replot", "yes");
        form.farm = Some("test".into());
        assert!(form.prepare().is_err());
        form.set("resume", "yes");
        let launch = form.prepare().unwrap();
        assert!(launch.args.iter().any(|a| a == "--resume"));
        assert!(!launch
            .args
            .iter()
            .any(|a| matches!(a.as_str(), "--replot" | "--no-replot")));
        assert!(!form.remote_start_allowed());
    }
    #[test]
    fn ordinary_fill_never_opts_into_replacement() {
        let mut form = Form::new("fill");
        form.set("folders", "/Data 1");
        form.set("directory-only", "yes");
        assert_eq!(
            form.prepare().unwrap().args,
            [
                "fill",
                "--json",
                "--no-replot",
                "/Data 1",
                "--directory-only"
            ]
        );
        assert!(form.remote_start_allowed());
        form.set("from-plan", "/Data 1/possible replacement");
        assert!(!form.remote_start_allowed());
        form.set("folders", "--replot");
        assert!(form.prepare().is_err());
        form.set("folders", "/Data");
        form.set("shell", "abc");
        assert!(form.prepare().is_err());
    }
    #[test]
    fn approved_migration_opens_the_review_without_toggling_new_work() {
        let mut form = Form::new("fill");
        form.set("replot", "yes");
        form.set("from-plan", "/plans/selected");
        assert_eq!(
            form.prepare().unwrap().args,
            ["fill", "--json", "--from-plan", "/plans/selected"]
        );
        assert!(!form.remote_start_allowed());
        form.set("replot", "no");
        assert!(form
            .prepare()
            .unwrap()
            .args
            .contains(&"--no-replot".to_string()));
    }
    #[test]
    fn public_offers_only_check_the_local_planning_inputs() {
        let mut form = Form::new("market earn");
        for key in ["public", "continuous", "auto-settle", "relay-only"] {
            form.set(key, "yes");
        }
        form.set("group-members", "45");
        let preview = form.preview().unwrap();
        assert_eq!(preview.first("max-members"), Some("1024"));
        assert!(preview.yes("check"));
        assert!(!preview.yes("public"));
        assert!(!preview.yes("auto-settle"));
        assert!(form.yes("public") && form.yes("auto-settle"));
    }

    #[test]
    fn saved_actions_are_reviewed_without_changing_their_scope() {
        for command in ["pause", "drain", "resume", "retire"] {
            let mut action = Form::new(command);
            action.set("job", "/farm");
            action.set("destination", "/farm/two");
            let preview = action.preview().unwrap();
            assert_eq!(
                preview.prepare().unwrap().args,
                ["status", "--json", "--no-web", "/farm"]
            );
        }
        let mut fill = Form::new("fill");
        fill.values
            .insert("folders".into(), vec!["/farm".into(), "/additional".into()]);
        for option in ["update", "extend", "cancel-update"] {
            fill.set(option, "no");
            assert!(fill.preview().unwrap().yes("plan-only"));
            fill.set(option, "yes");
            let review = fill.preview().unwrap();
            if option == "cancel-update" {
                assert_eq!(review.first("job"), Some("/farm"));
                assert_eq!(review.command, "status");
            } else {
                assert!(review.yes("plan-only") && review.yes(option));
                assert_eq!(review.values["folders"], fill.values["folders"]);
            }
            fill.set("replot", "yes");
            assert!(fill.prepare().is_err());
            fill.set(option, "no");
            assert!(fill.preview().unwrap().yes("plan-only"));
            fill.set("replot", "no");
        }
        fill.set("replot-inventory", "/test/inventory");
        assert!(fill.prepare().is_err());
        assert!(!fill.remote_start_allowed());
        fill.set("replot", "yes");
        assert!(fill
            .preview()
            .unwrap()
            .prepare()
            .unwrap()
            .args
            .iter()
            .any(|a| a == "--plan-only"));
    }

    #[test]
    fn private_links_are_not_process_arguments() {
        let mut form = Form::new("market hire");
        form.set("sources", "xchplot2://private");
        form.set("budget", "0.005");
        let preview = form.preview().unwrap().prepare().unwrap();
        assert_eq!(preview.input, "xchplot2://private\n");
        assert!(preview.args.contains(&"--preview".to_owned()));
        assert!(!preview.args.join(" ").contains("private"));
    }
}
