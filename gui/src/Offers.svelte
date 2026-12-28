<script lang="ts">
  import { app } from './model.svelte';
  import type { Reading } from './bridge';
  import { bytes, count, stamp } from './format';
  import { fillDestination, taskFields, units } from './market';
  import Icon from './Icon.svelte';

  let {
    rows,
    profile,
    network,
    compact = false,
    choose,
  }: {
    rows: Reading[];
    profile: string;
    network: string;
    compact?: boolean;
    choose?: (row: Reading) => void;
  } = $props();
  let page = $state(0);
  const size = 12;
  const expired = (row: Reading) => Boolean(row.expires && row.expires <= app.time);
  const palette = ['mint', 'gold', 'lilac', 'hot'];
  const short = (s: string) => s.slice(0, 10) + '…' + s.slice(-6);
  let start = $derived(page * size < rows.length ? page * size : 0);
  let choice = $state.raw<Reading>();
  let selected = $derived(rows.includes(choice as Reading) ? choice : undefined);
  let destination = $derived(app.grouped && fillDestination());
  let sources = $derived(compact ? taskFields('sources').sources : undefined);
  function hire(row: Reading, files: boolean, compare = false) {
    if (app.tour) return app.showTour(4);
    app.form(
      'market hire',
      {
        ...(compact ? taskFields('chia-executable', 'chia-root') : {}),
        profile: [profile],
        network: [network],
        ...(files ? { strength: [String(row.strength)] } : destination ? { fill: [destination] } : {}),
        ...(!compare ? { provider: [row.id] } : {}),
        asset: [row.assetId || 'xch'],
        'max-price': [row.price],
        ...(row.public
          ? { public: ['yes'] }
          : sources
            ? { sources }
            : row.source
              ? { sources: [row.source] }
              : {}),
      },
      files ? 'files' : 'help'
    );
  }
</script>

<div class={['list', { compact }]}>
  <div class="offer heading label">
    <span>Provider</span><span>Route</span><span>Plot</span><span>Available</span><span>Per member</span>
  </div>
  {#each rows.slice(start, start + size) as row, i}
    <button
      type="button"
      class="row offer"
      aria-expanded={row === selected}
      onclick={() => (app.tour ? app.showTour(4) : (choice = row === selected ? undefined : row))}
    >
      <span class="line">
        <span class={'tile ' + palette[i % 4]}><Icon name={row.device ? 'gpu' : 'monitor'} /></span>
        <span class="truncate">
          <strong>{row.name || short(row.id)}</strong><small>
            {row.device || (row.direct ? 'Direct' : 'Pool listing')}
          </small>
        </span>
      </span>
      <span>
        {row.route}
      </span><span>k{row.k || 28} · S{row.strength}</span>
      <span class={{ gold: row.available === false || expired(row) }}>
        {expired(row) ? 'Expired' : row.available === false ? 'Busy' : units(row.capacity, 'member')}
      </span>
      <span class="mono">
        {row.price}
        <small>
          {row.asset}{row.assetId ? ' ' + short(row.assetId) : ''} <span class="per-member">per member</span>
        </small>
      </span>
      <Icon name={row === selected ? 'down' : 'next'} size={16} />
    </button>
    {#if selected === row && !app.tour}
      <div class="inset stack">
        <p>
          {row.wallet ? 'Prepaid or pay per file' : 'Prepaid only'} · Up to {units(row.maxGroup, 'member')} per
          file · Expires {stamp(row.expires)}
        </p>
        {#if row.assetId}
          <div class="tight"><strong>Test CAT asset ID</strong><span class="mono">{row.assetId}</span></div>
        {/if}
        <details>
          <summary>Provider, payout and file details</summary>
          <dl class="params">
            <div>
              <dt>Provider ID</dt>
              <dd class="mono">{row.id}</dd>
            </div>
            <div>
              <dt>Provider payout</dt>
              <dd class="mono">{row.payout}</dd>
            </div>
            <div>
              <dt>Plot format</dt>
              <dd>{row.format} · k{row.k} · Strength {row.strength}</dd>
            </div>
            {#if row.memberBytes}
              <div>
                <dt>Estimated size per member</dt>
                <dd>{bytes(row.memberBytes)}</dd>
              </div>
            {/if}
            {#if !row.direct}
              <div>
                <dt>Relay traffic remaining</dt>
                <dd>{row.relayLeft == null ? 'Unlimited' : bytes(row.relayLeft)}</dd>
              </div>
            {/if}
          </dl>
        </details>
        {#if !choose && !row.public && !sources && !row.source}
          <p class="hint">Enter the saved name or original invitation again to request a quote.</p>
        {/if}
        {#if expired(row) || !row.available}
          <p class="hint">Refresh the offers before you hire this provider.</p>
        {:else if choose}
          <div>
            <button type="button" class="small primary" onclick={() => choose?.(row)}>Choose seller</button>
          </div>
        {:else}
          <div class="actions">
            {#if app.grouped}<button
                type="button"
                class={{ small: true, primary: !!destination }}
                onclick={() => hire(row, false)}
              >
                Hire for a fill
              </button>{/if}
            <button
              type="button"
              class={{ small: true, primary: !destination }}
              onclick={() => hire(row, true)}
            >
              Buy plot files
            </button>
            <button type="button" class="small" onclick={() => hire(row, true, true)}>
              Compare up to this rate
            </button>
          </div>
        {/if}
      </div>
    {/if}
  {:else}
    <p class="hint">
      No providers match this selection. Try another strength or asset, or check again later.
    </p>
  {/each}
  {#if rows.length > size}
    <div class="between">
      <span class="hint">{start + 1}–{Math.min(rows.length, start + size)} of {count(rows.length)}</span>
      <div class="actions">
        <button type="button" class="small" disabled={!start} onclick={() => (page = start / size - 1)}>
          Previous
        </button>
        <button
          type="button"
          class="small"
          disabled={start + size >= rows.length}
          onclick={() => (page = start / size + 1)}
        >
          Next
        </button>
      </div>
    </div>
  {/if}
</div>

<style>
  .list {
    container-type: inline-size;
  }
  .offer {
    display: grid;
    grid-template-columns: minmax(0, 1.4fr) 1fr 0.83fr 1fr 1fr 16px;
    align-items: center;
    gap: 12px;
  }
  .offer span {
    overflow-wrap: anywhere;
  }
  .offer > span:nth-child(5) {
    text-align: right;
  }
  .offer:not(.heading) {
    font-weight: 400;
  }
  .offer .mono {
    font-size: 0.94rem;
  }
  .offer .mono small {
    display: inline-block;
  }
  .heading {
    padding: 0 0 8px;
    border-bottom: 1px solid var(--line);
  }
  .offer[aria-expanded='true'] {
    background: var(--goldbg);
  }
  .compact .offer {
    font-size: 0.94rem;
  }
  .per-member {
    display: none;
  }
  .mono {
    overflow-wrap: anywhere;
  }
  @container (max-width:700px) {
    .offer {
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) 14px;
      font-size: 0.92rem;
    }
    .per-member {
      display: inline;
    }
    .offer.heading {
      display: none;
    }
    .offer > span:first-child {
      grid-column: 1/3;
    }
    .offer > span:nth-child(5) {
      text-align: left;
      grid-column: 1/3;
    }
    .offer > span:nth-child(4) {
      grid-column: 1;
      grid-row: 2;
    }
    .offer > span:nth-child(3) {
      grid-column: 2;
      grid-row: 2;
    }
    .offer > span:nth-child(2) {
      grid-column: 1/3;
    }
    .offer > :global(svg) {
      grid-column: 3;
      grid-row: 1;
    }
  }
</style>
