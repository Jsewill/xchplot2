<script lang="ts">
  import { driveRows } from './drives';
  import { app } from './model.svelte';
  import type { Reading } from './bridge';
  import {
    age,
    busy,
    bytes,
    count,
    memberTime,
    nameOf,
    open,
    phaseName,
    ratio,
    span,
    titleCase,
  } from './format';
  import Icon from './Icon.svelte';
  import Progress from './Progress.svelte';
  import Chart from './Chart.svelte';
  import TaskList from './TaskList.svelte';
  import FarmMap from './FarmMap.svelte';
  import Illustration from './Illustration.svelte';

  const examples = [
    ['tower', 'Atlas', 'RTX 4090', 56, 'mint'],
    ['laptop', 'Nova', 'RTX 4070', 30, 'gold'],
    ['server', 'Forge', 'Ryzen 9 5950X', 13, 'hot'],
    ['phone', 'Pixel', 'Android CPU', 1, 'lilac'],
  ] as const;
  const examplePace = Array.from(
    { length: 96 },
    (_, n) =>
      1.43 +
      0.09 * Math.sin(n * 0.16) +
      0.05 * Math.sin(n * 0.32) +
      0.028 * Math.cos(n * 0.92) +
      0.008 * Math.sin(n * 2.31)
  );
  const demoBays = [100, 100, 100, 100, 100, 100, 87, 58, 38, 70, 0, 0];
  let tour = $derived(app.tour);
  let task = $derived(app.selectedMonitor?.command !== 'status' ? app.selectedMonitor : undefined);
  let session = $derived(task && app.reading?.members != null ? app.reading : undefined);
  let location = $derived(task?.scope ? Object.values(task.scope.values).flat()[0] : '');
  let summary = $derived(!task ? app.chosen?.summary : undefined);
  let farm = $derived(task ? undefined : app.current);
  let status = $derived(farm?.sample);
  let active = $derived(app.snapshot.tasks.filter((t) => open(t.phase)));
  let bays = $derived<Reading[]>(driveRows(status));
  let done = $derived(summary?.state === 'complete');
  let live = $derived(
    task
      ? app.freshReading && !session?.stale
      : !!app.chosen?.fresh && !app.unavailable && app.time - app.chosen.seen < 10
  );
  let total = $derived(session ? session.target : summary?.replot ? summary.groups : summary?.admitted);
  let finished = $derived(session ? session.members : summary?.replot ? summary.files : summary?.members);
  let progress = $derived(tour ? 68.4 : ratio(finished, total));
  let pace = $derived(session ? session.secondsPerMember : summary?.secondsPerMember);
  let history = $derived(session ? app.monitor?.history : farm?.history);
  let workers = $derived<Reading[]>(tour ? [] : app.reading?.workers || []);
  const demoWorkers = examples.map(([icon, name, device, share]) => ({ icon, name, device, share }));
  const demoDrives = demoBays.map((fraction, i) => ({
    label: 'Bay ' + (i + 1),
    fraction,
    state: fraction === 100 ? 'complete' : fraction ? 'writing' : 'queued',
  }));
  let recorded = $derived(
    !tour &&
      !!app.current?.sample?.job_id &&
      app.current.sample.job_id === app.chosen?.id &&
      (!task || session?.jobId === app.current.sample.job_id)
  );
  let liveBays = $derived<Reading[]>(session?.destinations || []);
  let mapped = $derived(
    tour ? demoDrives : liveBays.length ? liveBays : recorded ? driveRows(app.current?.sample) : []
  );
  let currentMap = $derived(
    tour ||
      (live &&
        (!!liveBays.length ||
          (recorded && !!app.chosen?.fresh && app.time - (app.current?.farm.seen || 0) < 10)))
  );
  function openJob() {
    if (tour) app.showTour(0);
    else if (task) app.viewTask(task.id);
    else app.go('jobs');
  }
  function showDrives() {
    if (tour) app.showTour(1);
    else if (recorded || !task) app.go('drives');
    else app.viewTask(task.id);
  }
  function inspect(row: Reading) {
    if (tour) return app.showTour(row.icon === 'phone' ? 3 : 2);
    app.focusItem = { ...row, observed: app.monitor?.time };
    app.show('worker');
  }
  const generatedHere = $derived(
    !tour && session && !workers.length && session.generated > 0 && session.received === 0
  );
  let deliveries = $derived(
    workers.every((w) => Number.isFinite(w.members))
      ? workers.reduce((sum, w) => sum + w.members, 0)
      : undefined
  );
  let leading = $derived([...workers].sort((a, b) => b.members - a.members).slice(0, 4));
  let refresh = $derived(!live || done || summary?.pending);
  let paused = $derived(summary?.control === 'paused' || summary?.control === 'drained');
  let state = $derived.by(() => {
    if (tour) return 'Fill in progress';
    if (task && !busy(task.phase)) return phaseName[task.phase];
    if (!live) return 'Last known';
    if (session) return 'Live progress';
    if (summary?.pending) return 'Change pending';
    if (done) return summary?.replot ? 'Replot complete' : 'Fill complete';
    if (paused) return titleCase(summary!.control);
    return summary?.active ? 'In progress' : titleCase(summary?.state || 'Saved job');
  });
  let progressLabel = $derived.by(() => {
    if (tour) return 'complete';
    if (!total) return 'published';
    if (session) return session.exact ? 'on disk' : 'of member limit';
    return done ? 'complete' : 'of admitted work';
  });
  function showWorkers() {
    if (tour) app.showTour(2);
    else {
      app.workerTab = 'Workers';
      app.go('workers');
    }
  }
  function action() {
    if (tour) app.showTour(7);
    else if (refresh) app.run('status', app.scope(), !done && !app.watching);
    else if (paused) app.changeJob('resume', { 'policy-only': ['yes'] });
    else app.changeJob('pause');
  }
</script>

{#if task && !session}
  <div class="between">
    <div class="tight">
      <span class="eyebrow">On this computer</span>
      <h2>{task.title}</h2>
      {#if location}<p class="hint">{location}</p>{/if}
    </div>
    <div class="actions">
      <button onclick={() => app.viewTask(task!.id)}>Task details <Icon name="next" /></button>
      {#if task.command === 'compute join' && task.phase === 'running'}
        <button class="danger" disabled={!app.available} onclick={() => app.stopDialog(task!)}>
          <Icon name="stop" />Stop lending
        </button>
      {/if}
      <button onclick={() => app.go('resources')}>Resources <Icon name="arrow" /></button>
      {#if app.pinnedTask}<button class="flat" onclick={() => (app.pinnedTask = '')}>
          Back to overview
        </button>{/if}
    </div>
  </div>
  {#if app.reading}<Progress frame={app.reading} />
  {:else}<section class="panel stack">
      <h2>{task.phase === 'running' ? 'Waiting for the first reading' : 'Task status'}</h2>
      <TaskList tasks={[task]} />
    </section>{/if}
{:else if !tour && (!app.grouped || (!app.chosen && !session))}
  <section class="hero">
    <div class="stack">
      <div class="eyebrow">
        {#if app.available}<span class="dot live"></span>{app.grouped
            ? 'Ready to plan'
            : 'Apple Silicon · Experimental'}{:else}Getting started{/if}
      </div>
      {#if app.grouped}
        <h2 class="display">Many machines.<br />One full farm<span class="mint">.</span></h2>
        <p>
          Choose where your plots go. Check the drives and limits before starting. You can add other machines
          at any time.
        </p>
        <div class="actions">
          <button class="primary" disabled={!app.available} onclick={() => app.fill()}>
            <Icon name="drives" />Fill my farm
          </button>
          <button disabled={!app.available} onclick={() => app.openJob()}>
            <Icon name="folder" />Open job
          </button>
        </div>
      {:else}
        <h2 class="display">Plot on this Mac<span class="mint">.</span></h2>
        <p>
          Create single-member files on the CPU or Metal GPU. Connect to a Linux or Windows farm to follow a
          fill or replot.
        </p>
        <div class="actions">
          <button class="primary" disabled={!app.available} onclick={() => app.form('plot')}>
            <Icon name="file" />Create plot files
          </button>
          <button disabled={!app.available} onclick={() => app.form('batch')}>
            <Icon name="jobs" />Process a manifest
          </button>
        </div>
      {/if}
    </div>
    <button
      class="art preview"
      title="Explore the example farm"
      aria-label="Explore the example farm"
      onclick={() => app.showTour()}
    >
      <Illustration name="farm" alt="A desktop, laptop, server and phone sending work to one farm" />
      <span><Icon name="play" size={14} /> Explore example</span>
    </button>
  </section>
  {#if active.length}
    <section class="panel">
      <div class="between">
        <h2>In progress</h2>
        <button class="link" onclick={() => app.go('activity')}>All activity <Icon name="arrow" /></button>
      </div>
      <TaskList tasks={active} limit={4} />
    </section>
  {/if}
  <section class="tiles">
    <button class="card" disabled={!app.available} onclick={() => app.run('practice')}>
      <span class="tile mint"><Icon name="test" /></span><span class="stretch">
        <strong>Try a practice plot</strong><span class="hint">
          Check plotting and proofs on this computer. No wallet or farm required.
        </span>
      </span><Icon name="arrow" size={17} />
    </button>
    {#if app.grouped}
      <button class="card" disabled={!app.available} onclick={() => app.form('compute join', {}, 'nearby')}>
        <span class="tile gold"><Icon name="workers" /></span><span class="stretch">
          <strong>Lend this device</strong><span class="hint">
            Choose a pool to share spare capacity. Stop whenever you want.
          </span>
        </span><Icon name="arrow" size={17} />
      </button>
    {:else}
      <button class="card" onclick={() => app.go('workers')}>
        <span class="tile gold"><Icon name="phone" /></span><span class="stretch">
          <strong>Connect a phone</strong><span class="hint">
            Try browser practice or pair an Android phone with a running pool.
          </span>
        </span><Icon name="arrow" size={17} />
      </button>
    {/if}
    <button class="card" onclick={() => app.show('pair')}>
      <span class="tile lilac"><Icon name="connect" /></span><span class="stretch">
        <strong>Connect to a farm</strong><span class="hint">
          Use the owner’s invitation to view progress or request controls.
        </span>
      </span><Icon name="arrow" size={17} />
    </button>
  </section>
  <div class="panel between">
    <div class="line">
      <span class="tile"><Icon name="book" /></span>
      <div class="tight">
        <h3>Explore a working farm</h3>
        <p class="hint">Eight guided examples use fictional data. Nothing will run on your computer.</p>
      </div>
    </div>
    <button
      onclick={() => {
        app.showTour();
        app.go('overview');
      }}
    >
      Take the tour <Icon name="arrow" size={16} />
    </button>
  </div>
  <div class="between notice">
    <span class="line">
      <Icon name="test" size={17} />Testnet11 · This plot format is not valid on Chia mainnet.
    </span>
    <button class="link" onclick={() => app.go('guide')}>
      Getting started <Icon name="help" size={16} />
    </button>
  </div>
{:else}
  {#if session?.waiting && live}
    <div class="banner caution" role="status">
      <Icon name="time" />
      <div>
        <strong>Waiting</strong>
        <p>{session.waiting}</p>
      </div>
    </div>
  {:else if !tour && summary?.attention}
    <div class="banner caution attention" role="status">
      <Icon name="alert" />
      <div class="stretch">
        <strong>{status?.diagnosis?.condition || 'Check this job'}</strong>
        <p>
          {status?.diagnosis?.next_safe_action ||
            'Refresh saved progress to check which drives need attention.'}
        </p>
      </div>
      <button class="small" onclick={() => app.go('drives')}>Check drives</button>
    </div>
  {/if}
  <section class="hero running">
    <div class="stack">
      <div class="cluster state">
        <span
          class={['eyebrow', { muted: !tour && !live, gold: !tour && live && (summary?.pending || paused) }]}
        >
          <span class={['dot', { live: tour || live }]}></span>
          {state}
        </span>
        {#if tour || status?.future_k}<small>
            k{tour ? 28 : status?.future_k} · Strength {tour ? 2 : status?.future_strength}
          </small>{/if}
        {#if task}<small>{task.title}</small>{/if}
      </div>
      <div class="line percent">
        <strong>{tour || total ? progress + '%' : count(finished)}</strong>
        <span>{progressLabel}</span>
      </div>
      <div class="tight">
        {#if tour || total}<div
            class="meter mint bars"
            role="progressbar"
            aria-label="Published work"
            aria-valuenow={progress}
          >
            <i style:width={progress + '%'}></i>
          </div>{/if}
        <div class="between hint">
          {#if tour}<span><b class="ink">64.6 TiB</b> of 94.5 TiB</span>
          {:else if session}<span>
              <b class="ink">{count(finished)}</b>{total
                ? (session.exact ? ' of ' : ' of up to ') + count(total)
                : ''}
              {session.stale ? 'last known members' : 'members on disk'}
            </span>
          {:else}<span>
              <b class="ink">{count(finished)}</b>{total ? ' of ' + count(total) : ''}
              {summary?.replot ? 'replacement groups' : 'members'} · {summary?.replot
                ? count(summary?.retired) + ' originals retired'
                : bytes(summary?.bytes)}
            </span>{/if}
          <span class="cluster">
            <Icon name="time" size={15} />{tour
              ? '~12h 55m left'
              : summary?.secondsLeft && live
                ? '~' + span(summary.secondsLeft) + ' left'
                : age(session ? app.monitor?.time : app.chosen?.seen || 0, app.time)}
          </span>
        </div>
        {#if session?.summary && live}<p class="hint">{session.summary}</p>{/if}
        {#if location}<p class="hint truncate" title={location}>{location}</p>{/if}
      </div>
      <div class="actions">
        {#if task}
          <button onclick={() => app.viewTask(task!.id)}>Task details <Icon name="next" size={16} /></button>
          <button class="link" onclick={() => app.go('resources')}>
            Resources <Icon name="arrow" size={16} />
          </button>
          {#if app.pinnedTask}<button class="link" onclick={() => (app.pinnedTask = '')}>
              Back to farm
            </button>{/if}
        {:else}
          <button disabled={!tour && !app.available} onclick={action}>
            <Icon name={tour ? 'pause' : refresh ? 'reload' : paused ? 'play' : 'pause'} size={16} />
            {tour ? 'Pause job' : refresh ? 'Refresh status' : paused ? 'Allow work' : 'Pause job'}
          </button>
          <button class="link" onclick={() => (tour ? app.showTour(0) : app.go('jobs'))}>
            Job details <Icon name="arrow" size={16} />
          </button>
        {/if}
      </div>
    </div>
    <FarmMap
      workers={tour ? demoWorkers : leading}
      generated={generatedHere ? session?.generated : undefined}
      workerCount={tour ? demoWorkers.length : workers.length}
      drives={mapped}
      omitted={tour || !liveBays.length ? 0 : session?.omittedDestinations || 0}
      job={tour ? 'Cedar Farm' : task?.title || app.farmName}
      live={currentMap}
      {inspect}
      {openJob}
      {showWorkers}
      {showDrives}
    />
  </section>
  <div class="grid metrics">
    <section class="panel stack pace">
      <div class="between">
        <h2>Plotting pace</h2>
        <span class="label">{tour ? 'Last hour' : !live ? 'Last reading' : 'Published work'}</span>
      </div>
      {#if tour || pace != null}
        <div class="cluster">
          <b class="metric">{tour ? '1.42' : memberTime(pace)}</b><span class="sub">s/member</span>
          {#if tour}<span class="tag mint"><Icon name="trend" size={14} />8% faster</span>{/if}
        </div>
      {:else}
        <div class="line">
          <span class="tile"><Icon name="time" /></span>
          <h3>Time per member unavailable</h3>
        </div>
      {/if}
      <Chart
        values={tour ? examplePace : undefined}
        data={tour ? [] : history}
        empty={done
          ? 'This view has too few timed publications for a trend. Check Activity for readings from the plotting session.'
          : undefined}
      />
      {#if !tour && done && pace == null}<div>
          <button class="small" onclick={() => app.go('activity')}>
            View activity <Icon name="arrow" size={16} />
          </button>
        </div>{/if}
    </section>
    <section class="panel stack share">
      <div class="between">
        <h2 class="cluster">
          {generatedHere ? 'Generation' : 'Worker share'}
          {#if tour || workers.length}<span class="count">{tour ? 4 : workers.length}</span>{/if}
        </h2>
        <button class="link" aria-label="View all workers" onclick={showWorkers}>
          View all <Icon name="arrow" size={16} />
        </button>
      </div>
      {#if tour}
        <div class="list">
          {#each examples as [icon, name, device, share, color]}
            <button class="row contribution" onclick={() => app.showTour(icon === 'phone' ? 3 : 2)}>
              <span class={'tile ' + color}><Icon name={icon} /></span><span class="identity">
                <b>{name}</b><span class="hint">{device}</span>
              </span>
              <span class={'meter ' + color}><i style:width={share + '%'}></i></span><span class="mono">
                {share}%
              </span>
            </button>
          {/each}
        </div>
      {:else if workers.length}
        <div class="list">
          {#each leading as w, i}
            {const share = $derived(ratio(w.members, deliveries))}
            {const color = $derived(examples[i][4])}
            <button class="row contribution" onclick={() => inspect(w)}>
              <span class={'tile ' + color}><Icon name="tower" /></span>
              <span class="identity">
                <b class="truncate" title={w.name}>{w.name || w.device || 'Worker'}</b>
                <span class="hint truncate" title={w.device}>{count(w.members)} delivered</span>
              </span>
              <span class={'meter ' + color}><i style:width={share + '%'}></i></span><span class="mono">
                {deliveries ? share + '%' : '—'}
              </span>
            </button>
          {/each}
        </div>
        <small>
          {app.freshReading && !app.reading?.stale ? '' : 'Last reading · '}{deliveries
            ? 'Share of reported deliveries'
            : deliveries === 0
              ? 'No deliveries reported'
              : 'Some member counts are missing'}
        </small>
      {:else if generatedHere}
        <div class="line">
          <span class="tile mint"><Icon name="tower" /></span>
          <div class="tight">
            <h3>{count(session?.generated)} {session?.generated === 1 ? 'member' : 'members'} generated</h3>
            <p class="hint">No data received from workers this session.</p>
          </div>
        </div>
        <div>
          <button class="small" onclick={() => app.go('resources')}>
            View resources <Icon name="activity" size={16} />
          </button>
        </div>
      {:else}
        <div class="line">
          <span class="tile"><Icon name="workers" /></span>
          <h3>No worker readings</h3>
        </div>
        <p class="hint">
          {session
            ? 'Shares appear when workers deliver their first members.'
            : 'Saved progress includes published totals. A live compute check shows which workers can help.'}
        </p>
        {#if !session}<div>
            <button
              class="small"
              disabled={!app.available}
              onclick={() => app.run('status', { ...app.scope(), live: ['yes'] })}
            >
              Check compute <Icon name="activity" size={16} />
            </button>
          </div>{/if}
      {/if}
    </section>
  </div>
  {#if !session}
    <section class="panel drives">
      <div class="between">
        <h2>Drive bays</h2>
        <div class="flow legend">
          {#if bays.length || tour}
            <span class="cluster hint">
              <i class="dot mint"></i>{tour ? 6 : bays.filter((d) => d.status === 'complete').length} complete
            </span>
            {#if tour || bays.some((d) => d.owner?.lock_held)}
              <span class="cluster hint">
                <i class="dot gold"></i>{tour ? 4 : bays.filter((d) => d.owner?.lock_held).length}
                {tour ? 'writing' : 'with a writer'}
              </span>
            {/if}
            {#if tour}<span class="cluster hint"><i class="dot muted"></i>2 queued</span>{/if}
            {#if !tour && summary?.missing}<span class="cluster hint">
                <i class="dot hot"></i>{count(summary.missing)} unavailable
              </span>{/if}
          {/if}
        </div>
        <button
          class="link"
          aria-label="View all drives"
          onclick={() => (tour ? app.showTour(1) : app.go('drives'))}
        >
          View all <Icon name="arrow" size={16} />
        </button>
      </div>
      <div class={['bays', { expanded: !tour && bays.length <= 4 }]}>
        {#each tour ? demoBays : bays.slice(0, 24) as d, i}
          {const n = $derived(
            typeof d === 'number'
              ? d
              : d.replot
                ? ratio(d.completed_files, d.admitted_files)
                : ratio(d.completed_members, d.admitted_members)
          )}
          {const issue = $derived(typeof d !== 'number' && (!d.available || d.diagnosis?.blocking))}
          {const color = $derived(issue ? 'hot' : n >= 100 ? 'mint' : n > 0 ? 'gold' : 'muted')}
          {const state = $derived(
            typeof d === 'number'
              ? n >= 100
                ? 'Complete'
                : n > 0
                  ? 'Writing'
                  : 'Queued'
              : !d.available
                ? 'Unavailable'
                : issue
                  ? 'Check drive'
                  : titleCase(d.status || 'Saved')
          )}
          {const label = $derived(
            'Drive ' +
              (i + 1) +
              (typeof d === 'number' ? '' : ' · ' + d.directory) +
              ' · ' +
              state +
              ' · ' +
              n +
              '%'
          )}
          <button
            aria-label={label}
            title={label}
            onclick={() => {
              if (tour) app.showTour(1);
              else if (typeof d !== 'number') app.inspectBay(d);
            }}
          >
            {#if typeof d !== 'number' && bays.length <= 4}
              <span class="line">
                <Icon name={issue ? 'alert' : 'drives'} size={17} />
                <b class="stretch truncate">{nameOf(d.directory)}</b>
                <span class={color}>{state} · {n}%</span>
              </span>
            {:else}
              <span class="between mono">
                {String(i + 1).padStart(2, '0')}
                {#if issue}<span class="hot"><Icon name="alert" size={15} /></span>{:else}<span
                    class={'dot ' + color}
                  ></span>{/if}
              </span>
            {/if}
            <span class={'meter ' + color}><i style:width={n + '%'}></i></span>
          </button>
        {:else}
          <p>Open the job to read the destination details.</p>
        {/each}
      </div>
    </section>
  {/if}
  {#if !tour && app.reading}<Progress frame={app.reading} overview={!!session} />{/if}
{/if}
{#if task && active.some((t) => t.id !== task?.id)}
  <section class="panel">
    <h2>Also on this computer</h2>
    <TaskList tasks={active.filter((t) => t.id !== task?.id)} />
  </section>
{/if}

<style>
  .notice {
    font-size: 0.91rem;
    color: var(--muted);
  }
  .hero .eyebrow + small {
    border-left: 1px solid var(--edge);
    padding-left: 14px;
  }
  .state {
    gap: 14px;
  }
  .percent {
    align-items: baseline;
    color: var(--sub);
    font-size: 1.25rem;
    flex-wrap: wrap;
    line-height: 1;
  }
  .percent strong {
    font-size: clamp(3.4rem, 5.5vw, 6.15rem);
    font-weight: 900;
    line-height: 0.94;
    color: var(--ink);
    letter-spacing: -0.055em;
  }
  .running .stack {
    gap: clamp(16px, 1.6vw, 27px);
  }
  .running .actions {
    gap: 21px;
  }
  .metric {
    font-weight: 900;
    font-size: 2.45rem;
    letter-spacing: -0.045em;
  }
  .metrics {
    grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
  }
  .pace,
  .share {
    gap: 14px;
  }
  .pace .between,
  .share .between {
    min-height: 28px;
  }
  .share .list {
    margin-block: -8px;
  }
  .contribution {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr) minmax(44px, 25%) 52px;
    gap: 12px;
    padding-block: min(10px, var(--row));
  }
  .identity {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1.5fr);
    align-items: center;
    text-align: left;
    gap: 8px;
  }
  .contribution .mono {
    font-weight: 400;
    text-align: right;
  }
  .contribution .hint {
    margin: 0;
  }
  .legend {
    margin-right: auto;
  }
  .bays {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(6.9%, 76px), 1fr));
    gap: 9px;
  }
  .bays.expanded {
    grid-template-columns: repeat(auto-fit, minmax(min(210px, 100%), 1fr));
  }
  .bays button {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 11px;
    font-weight: 400;
    background: var(--raised);
    border-color: var(--line);
    padding: 11px 10px;
  }
  .bays button > .between {
    gap: 3px;
    flex-wrap: nowrap;
  }
  .bays .line {
    gap: 8px;
    font-size: 0.92rem;
    text-align: left;
  }
  .bays button:hover {
    border-color: var(--mint);
  }
  .bays .dot {
    height: 7px;
    width: 7px;
    box-shadow: 0 0 9px currentColor;
  }
  .bays .meter {
    height: 5px;
  }
  @media (min-width: 1021px) and (max-height: 945px) {
    .running {
      padding-block: 23px;
    }
    .running .stack {
      gap: 16px;
    }
    .metrics {
      --chart-height: clamp(96px, 13.5vh, 123px);
    }
    .pace,
    .share,
    .drives {
      padding-block: min(var(--inner), 20px);
    }
    .pace,
    .share {
      gap: 10px;
    }
    .contribution {
      padding-block: 8px;
    }
    .contribution .tile {
      width: 35px;
      height: 35px;
    }
    .share .list {
      margin-block: -5px;
    }
  }
  @media (max-width: 1200px) {
    .identity {
      grid-template-columns: minmax(0, 1fr);
      gap: 3px;
    }
    .contribution {
      gap: 9px;
    }
  }
  @media (max-width: 810px) {
    .metrics {
      grid-template-columns: minmax(0, 1fr);
    }
    .bays {
      grid-template-columns: repeat(6, minmax(0, 1fr));
    }
  }
  @media (max-width: 690px) {
    .running .actions {
      gap: 14px;
    }
    .attention {
      flex-wrap: wrap;
    }
    .attention .stretch {
      flex-basis: 70%;
    }
    .contribution .hint {
      font-size: 0.86rem;
    }
    .contribution .tile {
      width: 34px;
      height: 34px;
    }
    .percent {
      font-size: 1.07rem;
    }
    .legend {
      order: 1;
      width: 100%;
      gap: 12px;
    }
    .legend:empty {
      display: none;
    }
    .bays {
      grid-template-columns: repeat(4, minmax(0, 1fr));
    }
  }
  .hero .preview {
    position: relative;
    padding: 0;
    border: 0;
    width: 100%;
    background: transparent;
  }
  .preview span {
    position: absolute;
    bottom: 0;
    left: 50%;
    transform: translateX(-50%);
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 5px 11px;
    background: #111d33;
    border: 1px solid #5cebd3;
    border-radius: 20px;
    color: #5cebd3;
    font-size: 0.85rem;
    white-space: nowrap;
    opacity: 0;
  }
  .preview:hover span,
  .preview:focus-visible span {
    opacity: 1;
  }
</style>
