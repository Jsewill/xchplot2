import { SvelteMap } from 'svelte/reactivity';
import * as api from './bridge';
import type { Detail, Device, FarmDetail, Features, Reading, Snapshot, Task } from './bridge';
import { groupCommand, groupOption, marketSource, type Fields, type Form } from './catalog';
import { busy, nameOf } from './format';

export type Sheet =
  | 'new'
  | 'form'
  | 'detail'
  | 'search'
  | 'pair'
  | 'share'
  | 'stop'
  | 'device'
  | 'resource'
  | 'drive'
  | 'worker'
  | 'bay'
  | 'tour'
  | 'control'
  | 'access'
  | 'remove';
type Settings = {
  theme: 'dark' | 'light' | 'contrast';
  compact: boolean;
  motion: boolean;
  notifications: boolean;
  lastFarm: string;
};
const initial: Settings = { theme: 'dark', compact: false, motion: true, notifications: false, lastFarm: '' };
function preferences() {
  try {
    const value = { ...initial, ...JSON.parse(localStorage.getItem('appearance') || '{}') };
    return ['dark', 'light', 'contrast'].includes(value.theme) ? (value as Settings) : initial;
  } catch {
    return initial;
  }
}
const delay = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
const explain = (error: unknown) => (error instanceof Error ? error.message : String(error));
const empty: Snapshot = { revision: '', version: '', tasks: [], farms: [], recent: [], access: {}, time: 0 };
const initialFeatures: Features = { local: false, platform: '', version: '', protocol: 1, scanner: false };
export const now = () => Math.floor(Date.now() / 1000);
export const raw = <T>(v: T) => $state.snapshot(v) as T;

class Model {
  prefs = $state<Settings>(preferences());
  features = $state<Features>(initialFeatures);
  snapshot = $state.raw<Snapshot>(empty);
  peers = $state<Device[]>([]);
  live = $state<Record<string, Reading>>({});
  problems = $state<Record<string, string>>({});
  selected = $state('');
  remoteId = $state('');
  remoteView = $derived(this.live[this.remoteId]);
  detail = $state.raw<Detail>();
  private loadedFarm = $state.raw<FarmDetail>();
  hardware = $state.raw<Reading>();
  pinnedTask = $state('');
  monitor = $state.raw<Reading>();
  visible = $state(!document.hidden);
  selectedMonitor = $derived.by(() => {
    if (this.tour || !this.local || !this.visible) return;
    const reporting = this.snapshot.tasks.filter((t) =>
      ['fill', 'status', 'plot', 'batch', 'grow', 'compute join', 'compute broker'].includes(t.command)
    );
    if (this.sheet === 'detail') return reporting.find((t) => this.taskId === t.id);
    if (!['overview', 'jobs', 'activity', 'resources', 'workers', 'drives'].includes(this.page)) return;
    const pinned = reporting.find((t) => t.id === this.pinnedTask);
    if (pinned) return pinned;
    const active = reporting.filter((t) => busy(t.phase));
    if (this.chosen) {
      const sources = [this.chosen.locator, this.chosen.target]
        .filter(Boolean)
        .map((form) => JSON.stringify(form));
      const same = active.filter((t) => t.scope && sources.includes(JSON.stringify(t.scope)));
      return same.find((t) => t.command === 'fill') || same[0];
    }
    if (active.length === 1) return active[0];
  });
  reading = $derived.by(() => {
    if (!this.monitor || this.monitor.id !== this.selectedMonitor?.id) return;
    const frame = this.monitor.frame;
    if (this.sheet !== 'detail' && !this.pinnedTask && this.chosen && frame?.jobId !== this.chosen.id) return;
    return frame;
  });

  private lost = $state.raw<{ request: string; context: Form; submit: boolean }>();
  private lostRemote = new SvelteMap<string, string>();
  private checkingRemote = new Set<string>();
  checkingControl = $derived(this.lostRemote.has(this.remoteId));
  telemetry = $state.raw<Reading[]>([]);
  page = $state('overview');
  sheet = $state<Sheet | null>(null);
  sidebar = $state(false);
  listings = $state<Record<string, Reading>>({});
  market = $state('Buy');
  private liveMarket = 'Buy';
  profile = $state('default');
  marketNetwork = $state('testnet11');
  workerTab = $state('Workers');
  query = $state('');
  draft = $state<Form>({ command: 'fill', values: {} });
  // A discovery label belongs to one exact route and profile. Private
  // invitations are represented by their saved name, never their content.
  poolHint = $state.raw<{
    name: string;
    value: string;
    network: string;
    profile: string;
    public: boolean;
    scope: string;
  }>();
  selectedPool = $derived.by(() => {
    const hint = this.poolHint;
    const field = marketSource[this.draft.command];
    const values = this.draft.values;
    if (
      field &&
      hint &&
      values.public?.[0] !== 'yes' &&
      hint.network === values.network?.[0] &&
      hint.profile === values.profile?.[0] &&
      values[field]?.length === 1 &&
      hint.value === values[field][0]
    )
      return hint;
  });
  draftTask = $state('');
  filter = $state('');
  preset = $state('');
  link = $state('');
  shareJob = $state('');
  prepared = $state(false);
  invitation = $state<Reading>();
  focusItem = $state<Reading>({});
  tour = $state(false);
  tourIndex = $state(0);
  tourStep = $state(0);
  alert = $state('');
  toast = $state('');
  unavailable = $state('');
  loaded = $state(false);
  sending = $state(false);
  time = $state(now());
  freshReading = $derived(
    !!this.reading &&
      !this.unavailable &&
      this.time - this.monitor!.time < 6 &&
      !!this.selectedMonitor &&
      busy(this.selectedMonitor.phase)
  );
  taskId = $state('');
  platform = $derived(this.features.platform);
  local = $derived(this.features.local && !this.remoteId);
  grouped = $derived(
    this.snapshot.build?.group_commands ?? (this.platform === 'linux' || this.platform === 'windows')
  );
  supportsOption(key: string, command: string) {
    if (!this.grouped && groupOption(command, key)) return false;
    return key !== 'sycl-cpu-test' || this.snapshot.build?.gpu_build === 'sycl';
  }
  tiers = $derived(this.snapshot.build?.tiers.split(' ') ?? []);
  supports(name: string) {
    return this.grouped || !groupCommand(name);
  }
  available = $derived(this.local && !!this.snapshot.engine && !this.unavailable && !this.lost);
  devices = $derived((this.hardware?.devices || []) as Reading[]);
  active = $derived(this.snapshot.tasks.filter((t) => busy(t.phase)));
  chosen = $derived(this.snapshot.farms.find((f) => f.id === this.selected));
  current = $derived(this.chosen && this.loadedFarm?.farm.id === this.selected ? this.loadedFarm : undefined);
  farmName = $derived(
    this.remoteId
      ? this.peers.find((p) => p.id === this.remoteId)?.name || 'Remote farm'
      : this.chosen
        ? nameOf(
            this.chosen.locator.values.job?.[0] ||
              this.chosen.locator.values.manifest?.[0] ||
              this.chosen.locator.values['from-plan']?.[0]
          )
        : 'This computer'
  );
  watching = $derived(
    this.active.find(
      (t) => t.watch && t.scope && JSON.stringify(t.scope) === JSON.stringify(this.chosen?.locator)
    )
  );
  timer?: ReturnType<typeof setTimeout>;
  lastAlert = false;
  private epoch = 0;
  private remoteLoops = new Map<string, AbortController>();
  private requestSerial = 0;
  private readVersion = 0;
  private lastDevices = '';
  private lastFarm = '';
  private pendingProgress?: Task;

  invitationChanged() {
    if (!api.native && location.hash.startsWith('#pair=')) {
      this.link = location.href;
      history.replaceState(null, '', location.pathname);
      this.show('pair');
    }
  }
  async init() {
    try {
      this.features = await api.about();
      this.invitationChanged();
      this.selected = this.prefs.lastFarm;
      if (this.features.local) void this.sync();
      else {
        this.page = 'farms';
        this.loaded = true;
      }
      await this.refreshPeers();
      if (!this.features.local && this.peers.length && !this.link) this.selectRemote(this.peers[0].id);
    } catch (error) {
      this.loaded = true;
      this.alert = explain(error);
    }
  }
  save() {
    try {
      localStorage.setItem('appearance', JSON.stringify(this.prefs));
    } catch {
      this.message('Preferences will last until the window closes.');
    }
  }
  message(text: string) {
    clearTimeout(this.timer);
    this.toast = text;
    this.timer = setTimeout(() => (this.toast = ''), 5500);
  }
  async sync() {
    const epoch = ++this.epoch;
    while (this.epoch === epoch) {
      try {
        const response = await api.local<Snapshot>({
          kind: 'snapshot',
          after: this.snapshot.revision || null,
        });
        if (this.epoch !== epoch) return;
        this.loaded = true;
        this.time = now();
        if (!response.unchanged) await this.accept(response);
        if (this.lost) {
          // A second disconnect must not discard the only reference to a write.
          const { request, context, submit } = this.lost;
          const prev = await api.local({ kind: 'outcome', request });
          this.lost = undefined;
          const sameEditor = this.draft === context && this.local && !this.tour;
          if (sameEditor && prev?.id && this.snapshot.tasks.some((t) => t.id === prev.id)) {
            if (submit) this.draftTask = prev.id;
            this.viewTask(prev.id);
          } else {
            if (sameEditor) this.go('activity');
            this.message(
              prev?.id
                ? 'Reconnected. Check the recorded action in Activity.'
                : 'No receipt was found. Check saved work before submitting another change.'
            );
          }
        }
        this.unavailable = '';
      } catch (e) {
        if (this.epoch !== epoch) return;
        this.loaded = true;
        this.unavailable = explain(e);
        await delay(3500);
      }
    }
  }
  async accept(data: Snapshot) {
    if (data.revision === this.snapshot.revision) return;
    const before = this.snapshot;
    this.snapshot = data;
    if (!this.chosen) {
      this.selected = data.farms[0]?.id ?? '';
      this.loadedFarm = undefined;
      this.lastFarm = '';
    }
    if (this.chosen && !this.remoteId && !this.tour && document.visibilityState !== 'hidden') {
      const marker = [
        this.chosen.id,
        this.chosen.seen,
        this.chosen.fresh,
        JSON.stringify(this.chosen.summary),
      ].join('-');
      if (marker !== this.lastFarm) {
        this.lastFarm = marker;
        void this.loadFarm(this.selected);
      }
    }
    const task = data.tasks.find((t) => t.id === this.taskId);
    if (
      task &&
      this.sheet === 'detail' &&
      (this.detail?.task.id !== task.id || this.detail.task.version !== task.version)
    )
      void this.loadTask(task.id);
    const hardware = data.tasks.find((t) => t.command === 'devices' && t.phase === 'done');
    if (hardware && this.lastDevices !== hardware.id) {
      this.lastDevices = hardware.id;
      const result = await api.local<Detail>({ kind: 'detail', id: hardware.id });
      const snapshot = result.messages.at(-1);
      if (snapshot?.devices) {
        this.hardware = snapshot;
        this.telemetry = [...this.telemetry.slice(-89), { time: hardware.updated, ...snapshot }];
      }
    }
    if (before.revision) {
      for (const t of data.tasks) {
        const old = before.tasks.find((b) => b.id === t.id);
        if (old && old.phase !== t.phase && ['failed', 'incomplete', 'done'].includes(t.phase)) {
          if (this.prefs.notifications && t.command !== 'devices' && t.command !== 'status') {
            void api
              .notify(t.phase === 'done' ? `${t.title} finished.` : `${t.title} needs attention.`)
              .catch(() => {});
          }
          if (
            t.phase === 'done' &&
            ['pause', 'drain', 'resume', 'retire'].includes(t.command) &&
            !this.watching &&
            t.scope
          )
            void this.refreshStatus(t.scope);
        }
      }
      const issue = this.chosen?.summary.attention === true;
      if (issue !== this.lastAlert && this.prefs.notifications && this.chosen?.fresh) {
        void api
          .notify(
            issue ? 'A farm needs attention. Open xchplot2 for the next step.' : 'The farm alert has cleared.'
          )
          .catch(() => {});
      }
      this.lastAlert = issue;
    }
  }
  watchTask(task: Task) {
    this.pinnedTask = task.id;
    this.go('overview');
  }
  async fetchProgress(task: Task) {
    // Other jobs can change the snapshot while this report is unchanged or
    // still crossing the controller bridge. A newer version may overtake it.
    const newer = () => this.monitor?.id !== task.id || this.monitor.version < task.version;
    if (!newer() || (this.pendingProgress?.id === task.id && this.pendingProgress.version === task.version))
      return;
    this.pendingProgress = task;
    try {
      const reading = await api.local({ kind: 'progress', id: task.id });
      if (this.selectedMonitor?.id === task.id && reading && newer()) {
        this.monitor = { id: task.id, version: task.version, ...reading };
      }
    } catch (error) {
      if (this.pendingProgress === task && this.selectedMonitor?.id === task.id) this.message(explain(error));
    } finally {
      if (this.pendingProgress === task) this.pendingProgress = undefined;
    }
  }
  async refreshStatus(scope: Form) {
    if (!this.available || this.tour) return;
    try {
      await api.local({ kind: 'submit', request: api.id(), form: raw(scope) });
    } catch (error) {
      this.message(explain(error));
    }
  }
  async loadFarm(id: string) {
    // A fresh status message can arrive before the revision that registers it.
    // accept() will request details as soon as that job appears in the index.
    if (!id || !this.features.local || this.tour || !this.snapshot.farms.some((f) => f.id === id)) return;
    const version = ++this.readVersion;
    try {
      const data = await api.local<FarmDetail>({ kind: 'farm', id });
      if (this.selected === id && version === this.readVersion) this.loadedFarm = data;
    } catch (e) {
      if (this.selected === id && version === this.readVersion) this.message(explain(e));
    }
  }
  async loadTask(id: string) {
    if (!id || this.tour) return;
    const serial = ++this.requestSerial;
    try {
      const detail = await api.local<Detail>({ kind: 'detail', id });
      if (serial !== this.requestSerial || this.taskId !== id) return;
      this.detail = detail;
      const listing = detail.messages.find((v) => Array.isArray(v.offers) && v.network && v.profile);
      if (listing)
        this.listings[listing.profile + '@' + listing.network] = { ...listing, time: detail.task.updated };
      const fresh = detail.messages
        .slice()
        .reverse()
        .find((v) => v.farming_status || v.replot_status);
      if (fresh?.job_id && detail.task.command === 'status' && this.selected !== fresh.job_id) {
        this.selectFarm(fresh.job_id, false);
      }
    } catch (e) {
      if (serial === this.requestSerial) this.alert = explain(e);
    }
  }
  go(page: string) {
    this.page = page;
    this.sidebar = false;
    this.close();
    document.getElementById('content')?.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }
  show(sheet: Sheet) {
    this.alert = '';
    this.sidebar = false;
    this.sheet = sheet;
    if (sheet === 'search') this.query = '';
  }
  close() {
    if (this.sheet === 'pair') this.link = '';
    this.sheet = null;
    this.poolHint = undefined;
    this.alert = '';
    this.focusItem = {};
    this.query = '';
    this.requestSerial++;
    this.detail = undefined;
    this.taskId = '';
    this.draftTask = '';
    if (this.draft.command !== '') this.draft = { command: '', values: {} };
  }
  inspectBay(row: Reading) {
    if (this.tour) {
      this.showTour(1);
      return;
    }
    // Only a full, current saved status supplies drive control targets.
    // The live diagram can include abbreviated paths from a different job.
    if (row.directory) {
      const report = this.current;
      if (!report?.sample?.job_id || report.sample.job_id !== this.chosen?.id) {
        this.message('Open the saved job to check this drive.');
        return;
      }
      this.focusItem = { ...row, jobId: report.sample.job_id };
      this.show('drive');
      return;
    }
    this.focusItem = { ...row, observed: this.monitor?.time, jobId: this.reading?.jobId };
    this.show('bay');
  }
  changeJob(command: string, extra: Fields = {}, preset = '') {
    const farm = this.chosen;
    if (!farm) {
      this.message('Reopen the saved job to make a change.');
      return;
    }
    const selector = raw((farm.target ?? farm.locator).values);
    if (command === 'fill' && farm.summary.replot) {
      if (!selector['from-plan'] && !selector.manifest) extra.resume = ['yes'];
      extra.replot = ['yes'];
    }
    this.form(command, { ...selector, ...extra }, preset, '', farm.id);
  }
  form(command: string, values: Fields = {}, preset = '', filter = '', farm?: string) {
    if (this.tour) {
      this.tourFor(command);
      return;
    }
    if (!this.local) return;
    if (!this.supports(command)) {
      this.message(
        'Use a Linux or Windows controller for fill and compute pools. On this Mac you can create individual plots or connect to a farm.'
      );
      return;
    }
    this.filter = filter;
    this.preset = preset;
    this.draftTask = '';
    const inputs = raw(values);
    // Never turn a one-time lending session into a login service via a saved config.
    if (command === 'compute firewall' && this.features.platform === 'windows')
      inputs.firewall ??= ['windows'];
    if (command === 'compute join') inputs.background ??= ['no'];
    if (command === 'plan' && !inputs.manifest && !inputs['from-plan'] && !inputs['replot-inventory'])
      inputs.replot ??= ['no'];
    if (command === 'fill' && inputs.job) {
      inputs.folders = inputs.job;
      delete inputs.job;
    }
    if (
      command === 'market hire' &&
      (!this.grouped || inputs.out || (!preset && !inputs.fill && !this.chosen))
    ) {
      this.preset = 'files';
    }
    if (command.startsWith('market ') && command !== 'market demo') {
      inputs.network ??= [this.marketNetwork];
      inputs.profile ??= [this.profile];
    }
    this.draft = { command, values: inputs, farm };
    this.show('form');
  }
  fill(replot = false) {
    this.form('fill', { replot: [replot ? 'yes' : 'no'] }, replot ? 'replot' : 'fill');
  }
  async openJob() {
    this.form('status', {}, 'watch');
    if (!this.local || this.tour) return;
    const target = this.draft;
    try {
      const [folder] = await api.selectPath('folder');
      if (folder && target === this.draft) {
        this.draft.values.job = [folder];
        await this.submit();
      }
    } catch (e) {
      this.alert = explain(e);
    }
  }
  viewTask(id: string) {
    if (this.draftTask !== id) {
      this.draftTask = '';
      this.draft = { command: '', values: {} };
      this.preset = '';
    }
    this.taskId = id;
    this.detail = undefined;
    this.show('detail');
    void this.loadTask(id);
  }
  async act(fn: () => Promise<void>) {
    if (this.sending) return;
    this.alert = '';
    this.sending = true;
    try {
      await fn();
    } catch (e) {
      this.alert = explain(e);
    } finally {
      this.sending = false;
    }
  }
  async send(request: Reading) {
    if (!this.available || this.tour) return;
    const requestId = api.id();
    const target = this.draft;
    await this.act(async () => {
      let action: Reading | null;
      try {
        action = await api.local({ ...request, request: requestId });
      } catch (error) {
        // A rejection has no receipt. A delivered request whose reply was lost
        // can already be running. Ask the controller before accepting a retry.
        try {
          action = await api.local({ kind: 'outcome', request: requestId });
        } catch (disconnected) {
          this.lost = { request: requestId, context: target, submit: request.kind === 'submit' };
          this.unavailable = explain(disconnected);
          throw Error(
            'Checking whether the last action was accepted. Leave the job running until the controller reconnects.'
          );
        }
        if (!action?.id) throw error;
      }
      // A reply to a closed editor must not replace another farm's screen.
      if (this.draft !== target || !this.local || this.tour || !action) return;
      if (request.kind === 'submit') this.draftTask = action.id;
      this.viewTask(action.id);
    });
  }
  async submit(values = this.draft.values) {
    const form = raw({ ...this.draft, values });
    const watch =
      form.command === 'status' &&
      this.preset === 'watch' &&
      !form.values.web &&
      !form.values['web-dir'] &&
      form.values.inspect?.[0] !== 'yes' &&
      form.values.live?.[0] !== 'yes';
    await this.send({ kind: 'submit', form, watch });
  }
  async run(command: string, values: Fields = {}, watch = false) {
    if (this.tour) {
      this.tourFor(command);
      return;
    }
    this.draft = { command, values: raw(values) };
    this.draftTask = '';
    this.preset = '';
    await this.send({ kind: 'submit', form: raw(this.draft), watch });
  }
  async confirm(offer = false) {
    if (!this.taskId || this.detail?.task.phase !== 'review') return;
    await this.send({ kind: 'confirm', id: this.taskId, offer });
  }
  async stop(id: string) {
    if (!this.local || this.tour) return;
    await this.act(async () => {
      await api.local({ kind: 'stop', id });
      this.close();
      this.message('Request received. Check Activity for the final state.');
    });
  }
  stopDialog(task: Task) {
    this.focusItem = task;
    this.show('stop');
  }
  scope(): Fields {
    return raw(this.chosen?.locator.values || {});
  }
  selectFarm(id = '', navigate = true) {
    this.remoteId = '';
    this.pinnedTask = '';
    this.selected = id;
    this.prefs.lastFarm = id;
    this.save();
    if (this.loadedFarm?.farm.id !== id) this.loadedFarm = undefined;
    if (navigate) this.go('overview');
    if (id) void this.loadFarm(id);
  }
  selectRemote(id: string) {
    this.remoteId = id;
    this.go('overview');
  }
  async refreshPeers() {
    const linked = api.native ? undefined : api.linked();
    const devices = api.native ? await api.peer<Device[]>({ kind: 'list' }) : linked ? [linked] : [];
    this.peers = devices;
    for (const [key, abort] of this.remoteLoops) {
      if (!devices.some((p) => p.id === key)) {
        abort.abort();
        this.remoteLoops.delete(key);
        this.lostRemote.delete(key);
        delete this.live[key];
        delete this.problems[key];
      }
    }
    for (const device of devices) {
      if (device.ended) {
        this.live[device.id] = { ended: true };
        continue;
      }
      if (this.remoteLoops.has(device.id)) continue;
      const abort = new AbortController();
      this.remoteLoops.set(device.id, abort);
      if (device.last)
        this.live[device.id] = { ...device.last, fresh: false, canStart: false, canControl: false };
      void this.follow(device.id, abort.signal);
    }
  }
  private async follow(device: string, signal: AbortSignal) {
    const receive = (value: Reading) => {
      if (signal.aborted) return;
      this.live[device] = value;
      delete this.problems[device];
      this.time = now();
      if (value.ended) {
        this.remoteLoops.get(device)?.abort();
        this.lostRemote.delete(device);
        api.accessEnded(device);
      } else if (!value.pending) {
        // A browser event stream can remain open through a failed HTTP reply.
        // Retry only the receipt lookup, once at a time, on fresh samples.
        const request = this.lostRemote.get(device);
        if (request && !this.checkingRemote.has(device)) {
          this.checkingRemote.add(device);
          void this.remoteOutcome(device, request)
            .catch(() => {})
            .finally(() => this.checkingRemote.delete(device));
        }
      }
    };
    while (!signal.aborted) {
      try {
        if (document.hidden || this.tour) {
          await delay(2500);
          continue;
        }
        const prior = this.problems[device] ? undefined : this.live[device]?.revision;
        const sample = await api.remote(
          device,
          prior ? { kind: 'observe', after: prior } : { kind: 'summary' }
        );
        receive(sample);
        if (signal.aborted) return;
        if (!api.native && !sample.pending && !signal.aborted) await api.webStream(device, receive, signal);
      } catch (e) {
        if (signal.aborted) return;
        this.problems[device] = explain(e);
        await delay(4500);
      }
    }
  }
  async pair(link: string, name: string, role: string) {
    if (this.tour) return;
    await this.act(async () => {
      if (this.features.platform === 'android') await api.phoneAccess();
      const device = await api.connect(link.trim(), name, role);
      await this.refreshPeers();
      this.selectRemote(device.id);
    });
  }
  async removeConnection(id: string) {
    await this.act(async () => {
      if (api.native) await api.peer({ kind: 'remove', id });
      else api.unlink();
      this.remoteId = '';
      await this.refreshPeers();
      this.go('farms');
    });
  }
  changeRemote(action: string) {
    const sample = this.remoteView;
    if (!sample || this.problems[this.remoteId] || this.checkingControl) return;
    this.focusItem = { id: this.remoteId, name: sample.name, action, revision: sample.scope };
    this.show('control');
  }
  async applyRemote() {
    const { id, action, revision } = this.focusItem;
    if (id !== this.remoteId || this.tour || this.problems[id] || this.checkingControl) return;
    const target = this.focusItem;
    await this.act(async () => {
      const request = api.id();
      try {
        await api.remote(id, { kind: 'control', request, action, revision });
      } catch (error) {
        // Lost replies are reconciled by reading an owner-scoped receipt.
        // Never replay an action, even after a second interrupted lookup.
        let result: Reading;
        try {
          result = await api.remote(id, { kind: 'outcome', request });
        } catch {
          if (!this.live[id]?.ended && this.remoteLoops.has(id)) this.lostRemote.set(id, request);
          if (this.focusItem === target) this.close();
          return;
        }
        if (result.outcome === 'unknown') throw error;
      }
      if (this.focusItem === target) this.close();
      if (this.remoteId === id) this.message('Request received. Check status for the next safe checkpoint.');
    });
  }
  private async remoteOutcome(device: string, request: string) {
    const result = await api.remote(device, { kind: 'outcome', request });
    if (this.lostRemote.get(device) !== request) return;
    this.lostRemote.delete(device);
    if (this.remoteId === device)
      this.message(
        result.outcome === 'unknown'
          ? 'No receipt found. Inspect the current job before trying again.'
          : 'The controller recorded the request. Status is ' + result.outcome + '.'
      );
  }
  share(id = this.selected, prepared = false) {
    if (!this.local || this.tour) return;
    this.shareJob = id;
    this.prepared = prepared;
    this.show('share');
  }
  async manage(request: Reading) {
    if (!this.local || this.tour) return;
    await this.act(async () => {
      const result = await api.local(raw(request));
      if (request.kind === 'share' || request.kind === 'invite') this.invitation = result;
      if (request.kind === 'private') this.invitation = undefined;
      if (request.kind === 'forget') {
        this.selected = '';
        this.loadedFarm = undefined;
      }
      if (!['invite', 'share'].includes(request.kind)) this.close();
      this.message('Controller settings updated.');
    });
  }
  tourFor(command: string) {
    const order = [
      'market resume',
      'market status',
      'market cancel',
      'market settle',
      'market undo',
      'market refund',
    ];
    const step = command.startsWith('market')
      ? ['market earn', 'market estimate'].includes(command)
        ? 5
        : order.includes(command)
          ? 6
          : 4
      : command === 'phone'
        ? 3
        : command.startsWith('compute')
          ? 2
          : command === 'replot'
            ? 1
            : command === 'fill' || command === 'plan'
              ? 0
              : 7;
    this.showTour(step);
  }
  showTour(index?: number) {
    if (!this.tour) {
      this.liveMarket = this.market;
      this.market = 'Buy';
    }
    this.close();
    this.tour = true;
    this.page = 'overview';
    this.sidebar = false;
    if (index !== undefined) {
      this.tourIndex = index;
      this.tourStep = 0;
      this.show('tour');
    }
  }
  leaveTour() {
    this.tour = false;
    this.market = this.liveMarket;
    this.go('overview');
    if (!this.features.local && !this.remoteId) this.page = 'farms';
  }
}
export const app = new Model();
