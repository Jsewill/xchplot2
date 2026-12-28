<script lang="ts">
  import { app } from './model.svelte';
  import type { Reading } from './bridge';
  import { count } from './format';
  import { choosePool, marketScope } from './market';

  let { data, lending = false }: { data: Reading; lending?: boolean } = $props();
  let scope = $derived(marketScope(data));
  let page = $state(0);

  function open(command: string, pool: Reading) {
    app.form(command, scope);
    choosePool(pool, data);
  }
</script>

<div class="between">
  <h3>
    {data.savedOnly
      ? 'Saved routes'
      : data.public
        ? 'Live public pools'
        : 'Saved, nearby and community routes'}
  </h3>
  <span class="count">{count(data.pools.length + data.directories.length)}</span>
</div>
{#if data.savedOnly}<p class="hint">
    Read from this profile without contacting any pools. Test a relay before buying or selling.
  </p>{/if}
{#each data.directories as name}
  <div class="between">
    <div><b>{name}</b><small> · Community directory</small></div>
    <button
      type="button"
      class="small"
      onclick={() => app.form('market forget', { ...scope, alias: [name] })}
    >
      Forget directory
    </button>
  </div>
{/each}
{#each data.pools.slice(page * 10, page * 10 + 10) as pool}
  <details open={data.pools.length === 1}>
    <summary>{pool.name} · {pool.scope} · {pool.source}</summary>
    <div class="stack">
      <div class="actions">
        {#if !pool.direct}
          <button
            type="button"
            class={['small', { primary: lending }]}
            onclick={() => open('market earn', pool)}
          >
            Sell here
          </button>
        {/if}
        {#if !lending || pool.direct}
          <button type="button" class="small primary" onclick={() => open('market offers', pool)}>
            View offers
          </button>
        {/if}
        {#if !pool.direct}
          <button type="button" class="small" onclick={() => open('market check', pool)}>
            Check relay
          </button>
        {/if}
        {#if !lending}
          {#if pool.public}
            <button type="button" class="small" onclick={() => open('market room', pool)}>
              Create a room
            </button>
          {/if}
          {#if data.savedOnly || !pool.public}
            <button
              type="button"
              class="small"
              onclick={() => app.form('market forget', { ...scope, alias: [pool.name] })}
            >
              Forget name
            </button>
          {:else if pool.link}
            <button type="button" class="small" onclick={() => open('market save', pool)}>
              Save under a name
            </button>
          {/if}
        {/if}
      </div>
      <details>
        <summary>Connection details</summary>
        <dl class="params">
          <div>
            <dt>Route</dt>
            <dd>{pool.route}</dd>
          </div>
          <div>
            <dt>Identity</dt>
            <dd class="mono">{pool.id}</dd>
          </div>
        </dl>
      </details>
    </div>
  </details>
{/each}
{#if !data.pools.length && !data.directories.length}
  <p>
    {data.public
      ? 'No public pools responded. Check your connection and try again.'
      : 'No routes found. Save an invitation or check the public list.'}
  </p>
  <div>
    <button type="button" class="small" onclick={() => app.form('market save', scope)}>
      Save invitation
    </button>
  </div>
{/if}
{#if data.pools.length > 10}<div class="actions">
    <button type="button" disabled={!page} onclick={() => page--}>Previous</button>
    <button type="button" disabled={(page + 1) * 10 >= data.pools.length} onclick={() => page++}>Next</button>
  </div>{/if}

<style>
  dd {
    overflow-wrap: anywhere;
  }
</style>
