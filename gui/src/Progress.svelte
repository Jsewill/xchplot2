<script lang="ts">
  import { app } from './model.svelte';
  import { age, busy, bytes, count, memberTime, phaseName, ratio, span, tone } from './format';
  import type { Reading } from './bridge';
  import Icon from './Icon.svelte';
  import Chart from './Chart.svelte';

  let {
    frame,
    compact = false,
    remote = false,
    overview = false,
  }: { frame: Reading; compact?: boolean; remote?: boolean; overview?: boolean } = $props();
  const tabs: Record<string, string> = {
    stages: 'Pipeline',
    decisions: 'Scheduler',
    resources: 'Hardware',
    workers: 'Compute',
    farm: 'Farming',
    overview: 'Job details',
  };
  let active = $state('stages');
  let views = $derived(Object.keys(tabs).filter((k) => frame.views?.[k]?.length));
  let rows = $derived<Reading[]>(frame.views?.[views.includes(active) ? active : views[0]] || []);
  let showHistory = $derived(!compact && !remote && !overview && app.monitor?.history?.length >= 2);
  let progress = $derived(ratio(frame.members, frame.target));
  let seen = $derived(remote ? frame.time : app.monitor?.time);
  let fresh = $derived(
    !frame.stale && (remote ? !app.problems[app.remoteId] && app.time - seen < 8 : app.freshReading)
  );
  // A task may finish after the last dashboard sample was emitted.
  let task = $derived(remote ? undefined : app.selectedMonitor);
  let ended = $derived(task && task.command !== 'status' && !busy(task.phase) ? task.phase : '');
</script>

<section class={compact ? 'inset stack' : 'panel stack'}>
  <div class="between">
    <div class="line">
      <span class={'tile ' + (ended ? tone(ended) : frame.waiting ? 'gold' : 'mint')}>
        <Icon name={ended === 'done' ? 'check' : !ended && frame.waiting ? 'time' : 'activity'} />
      </span>
      <div class="tight">
        <h3>{ended ? phaseName[ended] : frame.state || 'Plot activity'}</h3>
        {#if !ended && !overview && frame.summary}<p class="hint">{frame.summary}</p>{/if}
      </div>
    </div>
    <span class={'tag ' + (fresh ? 'mint' : 'muted')}>
      {fresh ? 'Live' : 'Last reading'} · {age(seen, app.time)}
    </span>
  </div>
  {#if !overview && frame.members != null}
    <div class="tight">
      <div class="between">
        <strong>
          {count(frame.members)}
          {frame.target ? (frame.exact ? 'of ' : 'of up to ') + count(frame.target) : ''}
          {frame.stale ? 'last known members' : 'members on disk'}
        </strong>
        {#if frame.secondsPerMember != null}<b class="mint">
            {memberTime(frame.secondsPerMember)} s/member
          </b>{/if}
      </div>
      {#if frame.target}<div
          class="meter bars mint"
          role="progressbar"
          aria-label={frame.exact ? 'Members on disk' : 'Progress against member limit'}
          aria-valuenow={progress}
        >
          <i style:width={progress + '%'}></i>
        </div>{/if}
    </div>
  {/if}
  {#if frame.generated != null}
    <div class="pipeline">
      {#each [['cpu', 'Generated', count(frame.generated)], ['wave', 'Received', bytes(frame.received)], ['jobs', 'Assembled', count(frame.assembled)], ['drives', 'Groups on disk', count(frame.files)]] as [icon, label, amount], i}
        <div class="tight">
          <span class="cluster"><Icon name={icon} size={16} /><span class="hint">{label}</span></span>
          <span class="figure">{amount}</span>
          {#if i !== 3}<span class="arrow"><Icon name="arrow" size={16} /></span>{/if}
        </div>
      {/each}
    </div>
    {#if frame.waiting && !ended && !overview}<div class="banner caution">
        <Icon name="time" />
        <div>
          <strong>Waiting</strong>
          <p>{frame.waiting}</p>
        </div>
      </div>{/if}
    <p class="hint">
      Generation and network transfers count this session. Assembly can include earlier work. Only published
      groups are on disk.
    </p>
  {:else if frame.metrics?.some((v: Reading) => v.label)}
    <dl class="facts">
      {#each frame.metrics as m}{#if m.label}<div>
            <dt>{m.label}</dt>
            <dd>{m.detail}</dd>
          </div>{/if}{/each}
    </dl>
  {/if}
  {#if !compact}
    {#if showHistory}<Chart data={app.monitor!.history} />{/if}
    {#if frame.lookups?.length}
      <details>
        <summary>Harvester observations · {count(frame.lookups.length)}</summary>
        {#each frame.lookups as lookup}
          <div class="row">
            <span class="stretch">
              <strong>{lookup.source}</strong><small>{count(lookup.count)} completed · {lookup.state}</small>
            </span>
            {#if lookup.count}<span class="hint">
                95% within {span(lookup.p95 / 1e9)} · Slowest {span(lookup.slowest / 1e9)}
              </span>{/if}
          </div>
        {/each}
      </details>
    {/if}
    {#if views.length}
      <div class="tabs" role="group" aria-label="Activity details">
        {#each views as view}
          <button
            aria-pressed={view === (views.includes(active) ? active : views[0])}
            onclick={() => (active = view)}
          >
            {tabs[view]}
          </button>
        {/each}
      </div>
      <div class="list">
        {#each rows as row}
          <div class="reading"><b>{row.label}</b><span class="hint">{row.detail}</span></div>
        {/each}
      </div>
    {/if}
  {/if}
</section>

<style>
  .pipeline {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    padding-block: 8px;
  }
  .pipeline .tight {
    padding: 10px 12px;
    position: relative;
    justify-items: start;
    border-left: 2px solid var(--line);
  }
  .pipeline .tight:last-child {
    border-color: var(--mint);
  }
  .pipeline .cluster {
    color: var(--mint);
  }
  .arrow {
    position: absolute;
    right: -5px;
    top: 40%;
    color: var(--muted);
  }
  .figure {
    font-size: 1.26rem;
    font-weight: 700;
    line-height: 1;
  }
  .reading {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 2fr);
    gap: 12px;
    padding: 11px 0;
  }
  .reading + .reading {
    border-top: 1px solid var(--line);
  }
  @media (max-width: 780px) {
    .pipeline {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .arrow {
      display: none;
    }
    .reading {
      grid-template-columns: minmax(0, 1fr);
      gap: 3px;
    }
  }
</style>
