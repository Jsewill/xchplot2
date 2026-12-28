<script lang="ts">
  import { driveRows } from './drives';
  import { app } from './model.svelte';
  import { operations, matches } from './catalog';
  import {
    age,
    bytes,
    count,
    memberTime,
    nameOf,
    open,
    phaseName,
    ratio,
    stamp,
    titleCase,
    tone,
  } from './format';
  import type { Reading } from './bridge';
  import TaskList from './TaskList.svelte';
  import Cards from './Cards.svelte';
  import Icon from './Icon.svelte';

  let filter = $state('');
  let mode = $state('All');
  let limit = $state(48);
  let farm = $derived(app.grouped ? app.chosen : undefined);
  let summary = $derived(farm?.summary);
  let fresh = $derived(farm?.fresh && app.time - farm.seen < 10 && !app.unavailable);
  let sample = $derived(app.current?.sample);
  let drives = $derived<Reading[]>(driveRows(sample));
  let found = $derived(
    drives.filter(
      (d) =>
        matches([d.directory, d.control, d.status, d.reason, d.diagnosis?.condition].join(' '), filter) &&
        (mode === 'All' ||
          (mode === 'Needs attention' && (!d.available || d.diagnosis?.blocking)) ||
          (mode === 'In progress' && d.pending_files > 0))
    )
  );
  let tasks = $derived(
    app.snapshot.tasks.filter(
      (task) =>
        matches([task.title, task.command, phaseName[task.phase]].join(' '), filter) &&
        (mode === 'All' ||
          (mode === 'Open' && open(task.phase)) ||
          (mode === 'Needs attention' && tone(task.phase) === 'hot'))
    )
  );
  let earlier = $derived(
    app.snapshot.recent.filter(
      (r) =>
        mode !== 'Open' &&
        (mode === 'All' || tone(r.outcome) === 'hot') &&
        !app.snapshot.tasks.some((t) => r.task === t.id) &&
        matches([r.action, operations[r.action]?.title, phaseName[r.outcome]].join(' '), filter)
    )
  );
  let work = $derived(
    app.snapshot.tasks.filter((t) =>
      ['plan', 'plot', 'fill', 'grow', 'batch', 'resume', 'practice'].includes(t.command)
    )
  );
  let path = $derived(farm ? Object.values(farm.locator.values).flat()[0] : '');
  const controls = ['pause', 'drain', 'resume', 'continue'];
  let suggested = $derived.by(() => {
    if (!fresh || !summary || summary.pending || summary.control === 'retired') return '';
    if (['pause', 'paused', 'drain', 'drained'].includes(summary.control)) return 'resume';
    if (summary.active) return 'pause';
    return ['incomplete', 'ready', 'available', 'stopped'].includes(summary.state) && !summary.attention
      ? 'continue'
      : '';
  });
  function adjust(command: string) {
    app.changeJob(command, command === 'resume' ? { 'policy-only': ['yes'] } : {});
  }
  function update(form: string) {
    if (summary?.replot) app.changeJob('fill', {}, 'migration');
    else app.changeJob('fill', { [form]: ['yes'] }, form === 'extend' ? 'extend' : 'recover');
  }
</script>

{#snippet control(cmd: string)}
  {#if cmd === 'continue'}
    <button onclick={() => update('resume')}><Icon name="play" size={16} />Continue plotting</button>
  {:else}
    <button onclick={() => adjust(cmd)}>
      <Icon size={16} name={cmd === 'resume' ? 'play' : cmd === 'pause' ? 'pause' : 'download'} />
      {cmd === 'resume' ? 'Allow work' : titleCase(cmd)}
    </button>
  {/if}
{/snippet}

{#snippet search(items: string[], label: string)}
  <div class="between">
    <div class="segment" role="group" aria-label="Filter results">
      {#each items as option}
        <button
          aria-pressed={option === mode}
          onclick={() => {
            mode = option;
            limit = 48;
          }}
        >
          {option}
        </button>
      {/each}
    </div>
    <input type="search" bind:value={filter} placeholder={label} aria-label={label} />
  </div>
{/snippet}

{#if app.page === 'activity'}
  <section class="panel stack">
    <div class="between">
      <div class="tight">
        <h2>On this controller</h2>
        <p class="hint">
          Closing the window leaves running tasks alone. Open a row for results or to stop work safely.
        </p>
      </div>
      <span class={['tag', { mint: app.active.length > 0 }]}>{app.active.length} running</span>
    </div>
    {@render search(['All', 'Open', 'Needs attention'], 'Search activity')}
    {#if !tasks.length && (filter || mode !== 'All')}
      <div class="between">
        <p role="status" class="hint">No matching tasks in this session.</p>
        <button
          class="small"
          onclick={() => {
            filter = '';
            mode = 'All';
          }}
        >
          Clear filters
        </button>
      </div>
    {:else}
      <TaskList {tasks} />
    {/if}
  </section>
  {#if earlier.length}
    <section class="panel">
      <h2>Earlier requests</h2>
      <p class="hint">
        Saved receipts survive a restart. Check the job on disk before repeating an interrupted action.
      </p>
      {#each earlier as r}
        <div class="row">
          <span class="stretch">
            <b>{operations[r.action]?.title || r.action}</b><small>{stamp(r.time)}</small>
          </span>
          <span class={'tag ' + tone(r.outcome)}>{phaseName[r.outcome] || titleCase(r.outcome)}</span>
        </div>
      {/each}
    </section>
  {/if}
{:else}
  {#if farm && summary}
    <section class="panel stack">
      <div class="between">
        <div class="stretch tight">
          <div class="cluster">
            <span class={'tag ' + (fresh ? 'mint' : 'muted')}>
              {fresh ? 'Updated' : 'Last known'} · {age(farm.seen, app.time)}
            </span>
            <span class={'tag ' + tone(summary.state)}>
              {summary.pending ? 'Change pending' : titleCase(summary.state)}
            </span>
          </div>
          <h2>{app.farmName}</h2>
          <span class="hint">{path}</span>
        </div>
        <div class="actions">
          {#if app.watching && app.snapshot.access.watch === app.watching.id}
            <button onclick={() => app.share()}><Icon name="eye" />Manage sharing</button>
          {:else if app.watching}
            <button onclick={() => app.stopDialog(app.watching!)}><Icon name="eye" />Stop watching</button>
          {:else}
            <button onclick={() => app.run('status', app.scope(), true)}>
              <Icon name="eye" />Watch status
            </button>
          {/if}
          <button onclick={() => app.form('status', app.scope())}><Icon name="sliders" />Inspect</button>
        </div>
      </div>
      <dl class="facts">
        {#if summary.replot}
          <div>
            <dt>Replacements</dt>
            <dd>{count(summary.files)} / {count(summary.groups)}</dd>
          </div>
          <div>
            <dt>Awaiting confirmation</dt>
            <dd>{count(summary.awaiting)}</dd>
          </div>
          <div>
            <dt>Originals retired</dt>
            <dd>{count(summary.retired)}</dd>
          </div>
        {:else}
          <div>
            <dt>Members on disk</dt>
            <dd>{count(summary.members)}</dd>
          </div>
          <div>
            <dt>Published groups</dt>
            <dd>{count(summary.files)}</dd>
          </div>
          <div>
            <dt>Job size so far</dt>
            <dd>{bytes(summary.bytes)}</dd>
          </div>
          <div>
            <dt>Available to this job</dt>
            <dd>{bytes(summary.remaining)}</dd>
          </div>
        {/if}
        <div>
          <dt>Seconds per member</dt>
          <dd>{memberTime(summary.secondsPerMember)}</dd>
        </div>
      </dl>
      {#if sample?.diagnosis}
        <div class={summary.attention ? 'banner caution' : 'inset line'}>
          <Icon name={summary.attention ? 'alert' : 'activity'} />
          <div>
            <strong>{sample.diagnosis.condition}</strong>
            <p class="hint">{sample.diagnosis.next_safe_action}</p>
          </div>
        </div>
      {/if}
      {#if app.page === 'jobs'}
        <div class="actions">
          {#if suggested}{@render control(suggested)}{/if}
          <button onclick={() => app.go('drives')}>Manage drives <Icon name="next" size={16} /></button>
        </div>
        {#if suggested === 'resume'}
          <p class="hint">
            Allow work lifts the hold. If the plotter has stopped, then choose Continue plotting.
          </p>
        {/if}
        <details>
          <summary>{suggested ? 'More job controls' : 'Job controls'}</summary>
          <div class="tight">
            <p class="hint">
              Pause at the next safe checkpoint or drain to finish work already started. Allow work lifts a
              hold. Continue plotting restarts a stopped job.
            </p>
            <div class="actions">
              {#each controls.filter((cmd) => cmd !== suggested) as cmd}{@render control(cmd)}{/each}
            </div>
          </div>
        </details>
      {:else if summary.replot}
        <p class="hint">
          Replots keep the reviewed drives. Pause a drive before taking it offline. You can reconnect it later
          and resume the same job.
        </p>
      {:else}
        <div class="actions">
          <button onclick={() => update('extend')}><Icon name="add" />Add drives</button>
        </div>
        <details open={summary.attention}>
          <summary>Repair and recovery</summary>
          <div class="tight">
            <p class="hint">
              Check that the right drive is mounted. Repair only restores missing files and stops before
              filling more space.
            </p>
            <div class="actions">
              <button
                onclick={() =>
                  app.changeJob('fill', { resume: ['yes'], ['repair-only']: ['yes'] }, 'recover')}
              >
                Repair only
              </button>
              <button onclick={() => app.changeJob('fill', { resume: ['yes'] }, 'recover')}>
                Recovery options
              </button>
            </div>
          </div>
        </details>
      {/if}
    </section>
  {/if}
  {#if app.page === 'drives'}
    {#if drives.length}
      <section class="panel stack">
        <div class="between">
          <h2>Drive map <small>{count(found.length)} of {count(drives.length)}</small></h2>
          <span class="hint">Progress against admitted work</span>
        </div>
        {@render search(['All', 'In progress', 'Needs attention'], 'Find a drive or state')}
        <div class="tiles">
          {#each found.slice(0, limit) as d}
            {const color = $derived(
              !d.available || d.diagnosis?.blocking ? 'hot' : d.control !== 'active' ? 'gold' : 'mint'
            )}
            <button
              class="bay tight"
              onclick={() => {
                app.inspectBay(d);
              }}
            >
              <span class="line">
                <Icon name="drives" /><b class="stretch truncate">{nameOf(d.directory)}</b>
                <span class={'tag ' + color}>
                  {!d.available
                    ? 'Unavailable'
                    : d.control !== 'active'
                      ? titleCase(d.control || 'Check')
                      : titleCase(d.status || 'Saved')}
                </span>
              </span>
              <span class="hint truncate" title={d.directory}>{d.directory}</span>
              <span class={'meter ' + color}>
                <i style:width={ratio(d.completed_members, d.admitted_members) + '%'}></i>
              </span>
              <span class="between hint">
                <span>{count(d.completed_members)} / {count(d.admitted_members)} members</span><b>
                  {d.replot ? bytes(d.observed_free_bytes) + ' free' : bytes(d.charged_bytes)}
                </b>
              </span>
              {#if d.diagnosis?.blocking}<small class="hot">{d.diagnosis.condition}</small>{/if}
            </button>
          {:else}<p class="hint">No drives match this filter.</p>{/each}
        </div>
        {#if found.length > limit}<button onclick={() => (limit += 48)}>Show more drives</button>{/if}
      </section>
    {:else}
      <section class="panel stack">
        <span class="tile mint big"><Icon name="drives" size={26} /></span>
        <h2>{farm ? 'Refresh the drive list' : 'See what fits before writing'}</h2>
        <p>
          Choose a folder to compare capacity and layout, or open a saved job. A physical inspection can wake
          sleeping disks.
        </p>
        <div class="actions">
          {#if farm}<button class="primary" onclick={() => app.run('status', app.scope())}>
              Read saved status
            </button>{/if}
          <button onclick={() => app.form('plan', { compare: ['yes'] })}>Compare plans</button>
          <button onclick={() => app.form('doctor')}>Check destinations</button>
        </div>
      </section>
    {/if}
  {:else}
    {#if work.length}<section class="panel">
        <div class="between">
          <h2>Recent jobs</h2>
          <button class="link" onclick={() => app.go('activity')}>All activity <Icon name="arrow" /></button>
        </div>
        <TaskList tasks={work} limit={5} />
      </section>{/if}
    <section class="panel stack">
      <h2>Start a job</h2>
      {#if app.grouped}
        <p>Choose a folder and review how much space you can fill. Existing plots stay in place.</p>
        <div class="actions">
          <button class="primary" disabled={!app.available && !app.tour} onclick={() => app.fill()}>
            <Icon name="drives" />Fill my farm
          </button>
          <button disabled={!app.available && !app.tour} onclick={() => app.form('plan')}>
            Preview a farm
          </button>
          <button disabled={!app.available && !app.tour} onclick={() => app.form('practice')}>
            Make a practice plot
          </button>
        </div>
        <details>
          <summary>Plot files, process a batch or inspect a saved job</summary>
          <Cards rows actions={['plot', 'batch', 'grow', 'status']} />
        </details>
        <details>
          <summary>Replot test drives</summary>
          <div class="tight">
            <p>
              Replacing existing plots can permanently delete originals. Rehearse first and review the
              deletion limits.
            </p>
            <div>
              <button disabled={!app.available && !app.tour} onclick={() => app.fill(true)}>
                <Icon name="swap" />Rehearse replacements
              </button>
            </div>
          </div>
        </details>
      {:else}
        <p>Use single-member files on this Mac. Leave Group members blank or set it to 1.</p>
        <Cards actions={['plot', 'practice']} />
        <details><summary>Process a batch</summary><Cards rows actions={['batch']} /></details>
      {/if}
    </section>
  {/if}
{/if}

<style>
  input[type='search'] {
    max-width: min(100%, 320px);
  }
  @media (max-width: 540px) {
    .segment,
    input[type='search'] {
      width: 100%;
      max-width: 100%;
    }
    .segment button {
      flex: 1 1 auto;
      padding-inline: 6px;
    }
  }
  .bay {
    align-items: stretch;
    justify-content: stretch;
    grid-template-columns: minmax(0, 1fr);
    text-align: left;
    padding: 16px;
    gap: 12px;
  }
  .bay .hint {
    font-weight: 400;
  }
</style>
