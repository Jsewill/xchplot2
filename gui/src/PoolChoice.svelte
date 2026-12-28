<script lang="ts">
  import { onMount } from 'svelte';
  import { app, raw } from './model.svelte';
  import type { Reading } from './bridge';
  import type { Fields } from './catalog';
  import { poolSearch } from './poolSearch.svelte';
  import Icon from './Icon.svelte';
  import Input from './Input.svelte';

  let { command }: { command: string } = $props();
  let removing = $derived(command === 'compute plotting remove-pool');
  let field = $derived(command === 'compute join' ? 'pool' : 'poolId');
  let values = $derived(app.draft.values);
  let pool = $derived(values[field]?.[0] || '');
  const lookup = poolSearch('compute discover');
  let result = $derived(lookup.result);
  let rows = $derived<Reading[]>(
    (result?.pools || []).filter((row: Reading) =>
      removing ? row.plotting_source : field !== 'poolId' || row.plotting_scope !== 'all'
    )
  );
  let selected = $derived(rows.find((row) => row.pool_id === pool));
  let configured = $derived(!!(values.invitation?.length || values.broker?.length));
  let scope = $derived(JSON.stringify([values.directory, values.config, values.interface]));
  let searched = $state('');
  const policy: Record<string, string> = {
    approve: 'Approval needed',
    code: 'Pairing code needed',
    invite: 'Invitation needed',
    open: 'Open',
  };
  const poolName = (row: Reading) => row.brokers?.[0]?.name || (row.enrolled ? 'Saved pool' : 'Nearby pool');
  let limit = $state(5);

  function discover() {
    const options: Fields = {};
    for (const k of ['directory', 'config', 'interface']) if (values[k]) options[k] = raw(values[k]);
    limit = 5;
    searched = scope;
    void lookup.search(options);
  }
  onMount(() => {
    if (command === 'compute join' && !pool && !configured && app.preset === 'nearby') {
      app.preset = '';
      void discover();
    }
  });
</script>

<div class="inset tight">
  <div class="between">
    <h3>Volunteer pool</h3>
    <button class="small" type="button" disabled={lookup.searching || !app.available} onclick={discover}>
      {#if lookup.searching}<span class="wait"></span>Searching…
      {:else}<Icon name="wave" size={16} />{result ? 'Search again' : 'Find pools'}{/if}
    </button>
  </div>
  {#if searched && searched !== scope}
    <p class="hint" role="status">Search again to use the new connection settings.</p>
  {:else if lookup.message}<p class="gold" role="status">{lookup.message}</p>
  {:else if result}
    <div class="list">
      {#each rows.slice(0, limit) as row}
        <button
          type="button"
          class="row"
          disabled={!row.pool_id || (!removing && row.selectable === false)}
          aria-pressed={pool === row.pool_id}
          onclick={() => {
            values[field] = [row.pool_id];
          }}
        >
          <span class="tile mint"><Icon name="pools" /></span>
          <span class="stretch">
            <b>{poolName(row)}</b>
            <small>
              {row.worker_default
                ? 'Saved · Default'
                : row.enrolled
                  ? 'Saved'
                  : policy[row.brokers?.[0]?.join_policy] || 'Check with the owner'} · {row.pool_id?.slice(
                0,
                12
              )}
            </small>
          </span>
          {#if !removing && row.selectable === false}<span class="hint">Use invitation</span>
          {:else if pool === row.pool_id}<Icon name="check" />{/if}
        </button>
      {:else}
        <p class="hint" role="status">
          {removing
            ? 'This search found no pools assigned to plotting.'
            : field === 'poolId' && result.pools.length
              ? 'All the pools found are already available for plotting.'
              : 'No volunteer pools found. Start a fill on another computer on this network, or enter its address.'}
        </p>
      {/each}
    </div>
    {#if rows.length > limit}<button class="link" type="button" onclick={() => (limit += 10)}>
        Show more pools
      </button>{/if}
    {#if result.broker_routes_partial}<p class="gold">
        Some networks could not be checked. You can still enter an address.
      </p>{/if}
  {:else if !pool && !configured}
    <p class="hint" role="status">
      {lookup.searching
        ? 'Looking for saved and nearby pools…'
        : removing
          ? 'Select a pool to stop using its workers for future plotting.'
          : field === 'poolId'
            ? 'Choose a volunteer pool to help with plotting on this computer.'
            : 'Search saved and nearby pools, or continue with your default pool.'}
    </p>
  {/if}
  {#if selected && searched === scope}
    <div class="tight">
      <strong>Confirm the ID with {poolName(selected)}</strong>
      <code>{pool}</code>
    </div>
  {/if}
  <details open={removing || configured || (!!pool && (!selected || searched !== scope))}>
    <summary>{removing ? 'Enter a pool ID' : 'Enter a pool ID, address or invitation'}</summary>
    <div class="stack manual">
      <Input {command} name={field} simple required={removing} />
      {#if !removing}
        <Input {command} name="broker" simple />
        <Input {command} name="invitation" simple />
      {/if}
    </div>
  </details>
</div>

<style>
  .manual {
    padding-top: 10px;
  }
  .row[aria-pressed='true'] {
    color: var(--mint);
  }
  code {
    overflow-wrap: anywhere;
  }
</style>
