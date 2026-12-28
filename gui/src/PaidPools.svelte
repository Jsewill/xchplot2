<script lang="ts">
  import { app } from './model.svelte';
  import { byProfile } from './market';
  import { poolSearch } from './poolSearch.svelte';
  import Icon from './Icon.svelte';
  import MarketPools from './MarketPools.svelte';

  let { browsing = $bindable(false) }: { browsing?: boolean } = $props();
  const lookup = poolSearch('market find');
  let simulator = $derived(app.marketNetwork === 'simulator');
</script>

{#if app.local && app.supports('market find')}
  <section class="inset tight" aria-label="Paid compute">
    <div class="between">
      <div class="line">
        <span class="tile gold"><Icon name="globe" /></span>
        <div>
          <h3>{simulator ? 'Paid compute' : 'Switchboard & other paid pools'}</h3>
          <small>{simulator ? 'Simulator · saved directories only' : 'Testnet11 · test funds only'}</small>
        </div>
      </div>
      <button
        type="button"
        class="small"
        disabled={!app.available || app.sending || lookup.searching}
        onclick={() => {
          browsing = true;
          void lookup.search({ ...byProfile(), public: ['yes'] });
        }}
      >
        {#if lookup.searching}<span class="wait"></span>Checking…
        {:else if browsing && (lookup.message || lookup.result)}Check again
        {:else}Find paid pools{/if}
      </button>
    </div>
    {#if browsing}
      {#if lookup.searching}
        <p class="hint" role="status">Checking public pools. Searching won't list this computer.</p>
      {:else if lookup.message}
        <p class="gold" role="status">{lookup.message}</p>
        <button type="button" class="link" onclick={() => app.form('market find', { public: ['yes'] })}>
          Paid pool search options
        </button>
      {:else if lookup.result}
        <p class="hint" role="status">
          Choose Sell here to set your rate and limits. You review the offer before it goes live.
        </p>
        <MarketPools data={lookup.result} lending />
      {/if}
    {/if}
  </section>
{/if}
