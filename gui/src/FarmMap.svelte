<script lang="ts">
  import { app } from './model.svelte';
  import { count, nameOf, titleCase, ratio } from './format';
  import type { Reading } from './bridge';
  import Icon from './Icon.svelte';
  import mark from '../../site/assets/mark.svg';

  let {
    workers,
    workerCount,
    generated,
    drives,
    omitted = 0,
    job,
    live,
    inspect,
    openJob,
    showWorkers,
    showDrives,
  }: {
    workers: Reading[];
    workerCount: number;
    generated?: number;
    drives: Reading[];
    omitted?: number;
    job: string;
    live: boolean;
    inspect: (row: Reading) => void;
    openJob: () => void;
    showWorkers: () => void;
    showDrives: () => void;
  } = $props();
  let explain = $state(false);
  const colors = ['mint', 'gold', 'hot', 'lilac'];
  // A contribution is a reported device, not necessarily a distinct host.
  // Connect through the plotter. The feed does not identify point-to-point routes.
  let visible = $derived(workers.slice(0, 4));
  let total = $derived(drives.length + omitted);
  let rows = $derived(drives.slice(0, 12));
  let lanes = $derived(rows.length > 6 ? 4 : Math.min(rows.length, 3));
  const position = (i: number, n: number) =>
    n === 1 ? 50 : n === 2 ? 28 + i * 44 : n === 3 ? 16 + i * 34 : 12.5 + i * 25;
  function driveTone(d: Reading) {
    if (d.attention || d.available === false || d.diagnosis?.blocking) return 'hot';
    if ((d.state || d.status) === 'complete') return 'mint';
    return d.owner?.lock_held || ['active', 'running', 'replotting', 'writing'].includes(d.state || d.status)
      ? 'gold'
      : 'muted';
  }
  function label(d: Reading) {
    return (d.label || nameOf(d.directory)) + ' · ' + titleCase(d.state || d.status || 'Saved');
  }
  function filled(d: Reading) {
    if (d.fraction != null) return d.fraction;
    const goal = d.plannedMembers ?? d.admitted_members;
    return goal
      ? ratio(d.members ?? d.completed_members, goal)
      : ratio(d.files ?? d.completed_files, d.plannedFiles ?? d.admitted_files);
  }
</script>

<section class="map" aria-label="Farm map">
  <div class={['diagram', { quiet: !live }]}>
    <svg
      class="wires"
      viewBox="0 0 600 260"
      preserveAspectRatio="none"
      aria-hidden="true"
      fill="none"
      stroke="currentColor"
      stroke-width="6"
      stroke-linejoin="round"
      stroke-linecap="round"
    >
      {#each visible as w, i}
        {const y = $derived(position(i, visible.length) * 2.6)}
        <g class={colors[i]}>
          <path d={`M128 ${y}H186 Q200 ${y} 210 ${y + (130 - y) * 0.12} L276 130`} />
          <circle cx="167" cy={y} r="6" stroke-width="3" fill="#10192d" />
          <circle cx="167" cy={y} r="1.6" stroke="none" fill="#f9f5e9" />
        </g>
      {:else}
        {#if generated}
          <path d="M128 130H265" class="mint" />
          <circle cx="167" cy="130" r="6" stroke-width="3" class="mint" fill="#10192d" />
        {:else}
          <path d="M128 130H265" stroke-width="3" stroke-dasharray="3 10" class="muted" />
        {/if}
      {/each}
      {#each rows.slice(0, lanes) as d, i}
        {const y = $derived(position(i, lanes) * 2.6)}
        <g class={driveTone(d)}>
          <path d={`M318 130 L385 ${y + (130 - y) * 0.12} Q395 ${y} 410 ${y} H472`} />
          <circle cx="427" cy={y} r="6" stroke-width="3" fill="#10192d" />
          <circle cx="427" cy={y} r="1.6" stroke="none" fill="#f9f5e9" />
        </g>
      {:else}
        <path d="M310 130H472" stroke-width="3" stroke-dasharray="3 10" class="muted" />
      {/each}
    </svg>
    {#each visible as w, i}
      <button
        class={'node ' + colors[i]}
        style:top={position(i, visible.length) + '%'}
        onclick={() => inspect(w)}
        aria-label={'Worker details for ' + (w.name || w.device || 'Worker ' + (i + 1))}
        title={w.device || w.name}
      >
        <Icon name={w.icon || 'tower'} size={26} />
        <span class="truncate">{w.name || w.device || 'Worker ' + (i + 1)}</span>
      </button>
    {:else}
      {#if generated}
        <button class="node mint" onclick={() => app.go('resources')} aria-label="View generation resources">
          <Icon name="tower" size={24} /><span class="truncate">Generation</span>
        </button>
      {:else}
        <button class="node empty" onclick={showWorkers}>
          <Icon name="workers" size={23} /><span>No readings</span>
        </button>
      {/if}
    {/each}
    <button class="hub" aria-label={'Open job details for ' + job} title={job} onclick={openJob}>
      <img src={mark} alt="" />
      <span>Plotter</span>
    </button>
    {#if rows.length}
      <div
        class={[
          'rack',
          {
            single: rows.length === 1,
            double: rows.length === 2,
            wide: rows.length > 3,
            dense: rows.length > 6,
          },
        ]}
      >
        {#each rows as d, i}
          <button
            class={'bay ' + driveTone(d)}
            aria-label={'Destination ' + (i + 1) + ' · ' + label(d)}
            title={label(d)}
            onclick={() => app.inspectBay(d)}
          >
            <span class="bay-label">
              <span>{String(i + 1).padStart(2, '0')}</span>
              <Icon
                name={driveTone(d) === 'hot' ? 'alert' : driveTone(d) === 'mint' ? 'check' : 'drives'}
                size={15}
              />
            </span>
            <span class="meter"><i style:width={filled(d) + '%'}></i></span>
          </button>
        {/each}
      </div>
    {:else}
      <button class="node empty output" onclick={showDrives}>
        <Icon name="drives" size={23} /><span>No readings</span>
      </button>
    {/if}
  </div>
  <div class="legend">
    <button onclick={showWorkers}>
      {workerCount ? count(workerCount) + (workerCount === 1 ? ' worker' : ' workers') : 'Workers'}
      <Icon name="next" size={14} />
    </button>
    <button
      class="key"
      aria-label="How to read this map"
      aria-expanded={explain}
      onclick={() => (explain = !explain)}
    >
      <span>{live ? 'Job map' : 'Last known'}</span><Icon name="help" size={14} />
    </button>
    <button onclick={showDrives}>
      {total ? count(total) + (total === 1 ? ' drive' : ' drives') : 'Drives'}
      <Icon name="next" size={14} />
    </button>
  </div>
  {#if explain}
    <p class="explanation">
      {live ? '' : 'These are the last available readings. '}
      Select a worker, the plotter or a drive for details. The lines show how work is grouped, not network connections.
      {#if generated}The job reports generation without worker transfers.
      {:else if !workers.length}This reading has no worker data.
      {:else if workerCount > visible.length}The four largest contributors are shown.{/if}
      {#if total > 1}Use the drive list for every destination.{/if}
    </p>
  {/if}
</section>

<style>
  .map {
    container-type: inline-size;
    color: #f9f5e9;
    background:
      radial-gradient(#34455d 1px, transparent 1px) center/21px 21px,
      #0e1a31;
    border: 1px solid #344868;
    border-radius: 14px;
    padding: 12px 14px 8px;
    --mint: #5cebd3;
    --gold: #ffc940;
    --lilac: #c0a0ff;
    --hot: #ff8865;
    --muted: #a9bbd4;
    --focus: #5cebd3;
    --ink: #f9f5e9;
    --field: #10192d;
    --track: #3c4e69;
  }
  .diagram {
    position: relative;
    height: clamp(200px, 44cqw, 262px);
  }
  .wires {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }
  .quiet .wires {
    opacity: 0.52;
  }
  .map button {
    background: #14213a;
    border: 1px solid #627c9d;
    color: inherit;
    padding: 0;
    min-height: 0;
    white-space: normal;
    gap: 6px;
  }
  .map button.mint {
    color: var(--mint);
  }
  .map button.gold {
    color: var(--gold);
  }
  .map button.lilac {
    color: var(--lilac);
  }
  .map button.hot {
    color: var(--hot);
  }
  .map button.muted {
    color: var(--muted);
  }
  .map button:hover,
  .map button:focus-visible {
    border-color: var(--mint);
    background: #203754;
    box-shadow: 0 0 0 2px #5cebd338;
  }
  .map .node,
  .map .hub,
  .rack {
    position: absolute;
    top: 50%;
    transform: translateY(-50%);
  }
  .map .node {
    left: 0;
    width: 24%;
    height: clamp(43px, 9cqw, 52px);
    border-color: currentColor;
    border-radius: 9px;
    padding: 0 8px;
    justify-content: flex-start;
  }
  .map .node span {
    font-size: 0.89rem;
    color: var(--ink);
    font-weight: 700;
  }
  .map .empty {
    border-style: dashed;
    color: var(--muted);
  }
  .map .empty span {
    color: var(--muted);
    font-weight: 500;
  }
  .map .output {
    left: auto;
    right: 0;
  }
  .map .hub {
    left: 49%;
    transform: translate(-50%, -50%);
    width: clamp(53px, 14%, 72px);
    aspect-ratio: 1;
    border-radius: 19%;
    border: 2px solid #f9f5e9;
    background: #0c1224;
    padding: 7px;
  }
  .map .hub img {
    width: 100%;
    height: auto;
  }
  .map .hub span {
    position: absolute;
    top: calc(100% + 8px);
    width: max-content;
    white-space: nowrap;
    color: #d6e0ef;
    font: 0.74rem var(--mono);
    letter-spacing: 0.09em;
    text-transform: uppercase;
  }
  .rack {
    right: 0;
    width: 24%;
    height: 100%;
    display: grid;
    grid-template-rows: repeat(3, minmax(0, 1fr));
    grid-auto-flow: column;
    grid-auto-columns: minmax(0, 1fr);
    gap: 6px;
    padding: 8px 6px;
    background: #0c1224;
    border: 2px solid #9daec7;
    border-radius: 8px;
    box-shadow:
      4px -4px #28405e,
      5px -5px #8298b8;
  }
  .rack.dense {
    grid-template-rows: repeat(4, minmax(0, 1fr));
    width: 28%;
    gap: 4px;
    padding: 6px 5px;
  }
  .dense .bay {
    padding: 3px;
  }
  .rack.single {
    height: 36%;
    grid-template-rows: 1fr;
  }
  .rack.double {
    height: 73%;
    grid-template-rows: 1fr 1fr;
  }
  .map .bay {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    align-content: center;
    justify-items: stretch;
    min-width: 0;
    padding: 5px;
    gap: 7px;
    border-radius: 5px;
  }
  .bay-label {
    font: 0.82rem var(--mono);
    white-space: nowrap;
    overflow-wrap: normal;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
  }
  .bay .meter {
    height: 6px;
    border-radius: 1px;
  }
  .legend {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
    padding-top: 5px;
    color: #bacae1;
    font-size: 0.81rem;
  }
  .legend button {
    white-space: nowrap;
    color: #f9f5e9;
    background: #0e1a31;
    border: 1px solid transparent;
    font-size: 0.86rem;
    padding: 5px 0;
    gap: 1px;
  }
  .legend .key {
    gap: 4px;
    font-weight: 500;
    color: #bacae1;
  }
  .explanation {
    border-top: 1px solid #344868;
    padding: 9px 0 2px;
    color: #d6e0ef;
    font-size: 0.88rem;
  }
  @container (max-width:580px) {
    .wide .bay-label {
      justify-content: center;
    }
    .wide .bay:not(.hot) :global(svg),
    .wide .hot .bay-label span {
      display: none;
    }
  }
  @container (max-width:440px) {
    .dense .bay:nth-child(n + 9) {
      display: none;
    }
    .rack {
      width: 28%;
      padding: 5px 4px;
      gap: 4px;
    }
    .map .node {
      padding: 2px 3px;
      width: 29%;
      flex-direction: column;
      gap: 1px;
      justify-content: center;
    }
    .node :global(svg) {
      height: 19px;
      width: 19px;
    }
    .map .node span {
      font-size: 0.76rem;
      max-width: 100%;
      line-height: 1.05;
    }
    .map .empty {
      height: 64px;
    }
    .map .bay {
      padding: 3px;
    }
    .bay-label {
      font-size: 0.73rem;
      justify-content: center;
    }

    .map .hub {
      width: 48px;
    }
    .map .hub span {
      font-size: 0.64rem;
    }
    .legend,
    .legend button {
      font-size: 0.77rem;
    }
  }
  @container (max-width:305px) {
    .legend .key span {
      display: none;
    }
    .dense .bay {
      padding: 2px;
    }
  }
</style>
