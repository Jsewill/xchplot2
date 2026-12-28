<script lang="ts">
  import type { Reading } from './bridge';
  import { count, bytes, span, age } from './format';
  import { app } from './model.svelte';
  import Icon from './Icon.svelte';
  import mark from '../../site/assets/mark.svg';

  // Paired clients receive totals, never individual drive or worker records.
  let { summary, progress, fresh }: { summary: Reading; progress?: Reading; fresh: boolean } = $props();
  let panel = $state('');
  const choose = (part: string) => (panel = panel === part ? '' : part);
  let workers = $derived(progress?.workerCount);
</script>

<section class="flow" aria-label="Shared job map">
  <div class="nodes">
    <button aria-label="Compute totals" aria-expanded={panel === 'compute'} onclick={() => choose('compute')}>
      <Icon name="workers" size={26} />
      <span>{workers ? count(workers) + (workers === 1 ? ' worker' : ' workers') : 'Compute'}</span>
    </button>
    <button aria-label="Plotter totals" aria-expanded={panel === 'job'} onclick={() => choose('job')}>
      <img src={mark} alt="" />
      <span>Plotter</span>
    </button>
    <button
      aria-label="Drive totals"
      aria-expanded={panel === 'drives'}
      onclick={() => choose('drives')}
      class={{ attention: !!summary.missing }}
    >
      <Icon name={summary.missing ? 'alert' : 'drives'} size={26} />
      <span>{count(summary.drives)} {summary.drives === 1 ? 'drive' : 'drives'}</span>
    </button>
  </div>
  {#if panel}
    <div class="tight">
      {#if panel === 'compute'}
        {#if progress && (workers != null || progress.generated != null)}
          <strong>Last compute reading · {age(progress.time, app.time)}</strong>
          {#if progress.generated != null}<span>
              {count(progress.generated)} generated · {bytes(progress.received)} received
            </span>{/if}
          {#if !workers}<span>No individual worker readings.</span>{/if}
        {:else}<strong>No compute readings for this job</strong>{/if}
        <span>Check Workers on the plotting computer for individual contributions.</span>
      {:else if panel === 'job'}
        <strong>{count(summary.files)} groups published</strong>
        {#if progress?.elapsed != null}<span>
            Last reported session length · {span(progress.elapsed)}
          </span>{/if}
        {#if summary.replot}<span>{count(summary.awaiting)} waiting for farming confirmation</span>
        {:else if summary.admitted}<span>
            {count(summary.members)} of {count(summary.admitted)} planned members on disk
          </span>
        {:else}<span>{count(summary.members)} members on disk</span>{/if}
      {:else}
        <strong>{count(summary.missing)} unavailable out of {count(summary.drives)}</strong>
        {#if !summary.replot}<span>{bytes(summary.remaining)} remaining allowance</span>{/if}
        <span>Drive names and locations stay on the plotting computer.</span>
      {/if}
    </div>
  {:else}
    <small>{fresh ? 'Select an item for totals' : 'Last known totals'}</small>
  {/if}
</section>

<style>
  .flow {
    display: grid;
    gap: 12px;
    min-width: 0;
    background:
      radial-gradient(#34455d 1px, transparent 1px) center/21px 21px,
      #0e1a31;
    border: 1px solid #344868;
    border-radius: 14px;
    padding: clamp(9px, 2vw, 22px);
    font-size: 0.92rem;
    text-align: center;
    color: #d6e0ef;
  }
  .nodes {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: clamp(11px, 2.4vw, 44px);
    position: relative;
  }
  .nodes::before {
    position: absolute;
    content: '';
    height: 4px;
    border-radius: 2px;
    top: 50%;
    left: 16%;
    right: 16%;
    background: linear-gradient(to right, #5cebd3 50%, #ffc940 50%);
  }
  button {
    position: relative;
    min-width: 0;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    padding: 10px 2px;
    white-space: normal;
    background: #14213a;
    border-color: currentColor;
    color: #5cebd3;
    font-size: clamp(0.8rem, 1.2vw, 1rem);
  }
  button:nth-child(2) {
    color: #f9f5e9;
  }
  button:last-child {
    color: #ffc940;
  }
  button.attention {
    color: #ff8865;
  }
  button:hover,
  button[aria-expanded='true'],
  button:focus-visible {
    background: #203754;
    box-shadow: 0 0 0 2px currentColor;
  }
  .nodes img {
    width: 26px;
    height: 26px;
  }
  button span,
  .flow strong {
    color: #f9f5e9;
  }
  .flow small {
    color: #bacae1;
  }
</style>
