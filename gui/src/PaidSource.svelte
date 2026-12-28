<script lang="ts">
  import { tick } from 'svelte';
  import { app } from './model.svelte';
  import type { Reading } from './bridge';
  import { choosePool } from './market';
  import { poolSearch } from './poolSearch.svelte';
  import Icon from './Icon.svelte';
  import Input from './Input.svelte';
  import SellerChoice from './SellerChoice.svelte';

  let { command, field }: { command: string; field: string } = $props();
  let values = $derived(app.draft.values);
  let profile = $derived(values.profile?.[0] || 'default');
  let network = $derived(values.network?.[0] || 'testnet11');
  let publicOnly = $derived(command === 'market room' || command === 'market save');
  let forget = $derived(command === 'market forget');
  let buyer = $derived(field === 'sources');
  let automatic = $derived(values.public?.[0] === 'yes');
  let selected = $derived(app.selectedPool);
  let routes = $derived(values[field]?.filter((v) => v.trim()) || []);
  let chosen = $derived(automatic || !!routes.length);
  let editing = $state(false);
  let collapsed = $derived(!editing && (!!selected || automatic));
  let control = $state<HTMLButtonElement>();
  let limit = $state(5);
  const lookup = poolSearch('market find');
  let result = $derived(lookup.result);
  let pools = $derived.by((): Reading[] => {
    if (!result) return [];
    if (forget)
      return [
        ...result.pools,
        ...result.directories.map((name: string) => ({ name, scope: 'Community directory' })),
      ];
    return result.pools.filter((p: Reading) => (publicOnly ? p.public && p.link : buyer || !p.direct));
  });
  let title = $derived(
    selected?.name ||
      (automatic
        ? buyer
          ? 'All public pools'
          : 'Automatic public pool'
        : routes.length
          ? routes.length > 1
            ? routes.length + ' sources'
            : 'Saved name or link'
          : command === 'market room'
            ? 'Automatic public relay'
            : command === 'market earn'
              ? 'Direct invitation'
              : 'Choose a paid pool')
  );
  let description = $derived.by(() => {
    if (command === 'market earn' && (selected?.public || automatic))
      return 'Public pool · Anyone can see your offer';
    if (selected) return selected.scope;
    if (automatic)
      return buyer ? 'Compare sellers across live public pools.' : 'Use the first available public pool.';
    if (routes.length) return 'Using the name or link you entered.';
    if (command === 'market earn')
      return 'Choose a pool to sell through it, or share a private link directly.';
    if (command === 'market room')
      return 'Choose a public pool or let xchplot2 pick one for your private room.';
    if (network === 'simulator') return 'Simulator · saved directories only';
    return 'Search saved directories or the project list, including Switchboard.';
  });

  function find(kind: 'public' | 'saved-only' | 'discovery') {
    limit = 5;
    void lookup.search({
      network: [network],
      profile: [profile],
      [kind]: [kind === 'discovery' ? 'on' : 'yes'],
    });
  }
  function pick(pool?: Reading) {
    if (!result) return;
    if (pool) choosePool(pool, result);
    else {
      delete values[field];
      values.public = ['yes'];
      app.poolHint = undefined;
      app.alert = '';
    }
    editing = false;
    void tick().then(() => control?.focus({ preventScroll: true }));
  }
</script>

<section class="inset tight" aria-label={forget ? 'Saved names' : 'Paid compute source'}>
  <div class="between">
    <div class="line">
      <span class="tile gold"><Icon name="globe" /></span>
      <div>
        <h3>{forget ? 'Saved names' : title}</h3>
        <small>{forget ? 'Read this profile without contacting any pools.' : description}</small>
      </div>
    </div>
    {#if collapsed && !forget}
      <button type="button" class="small" bind:this={control} onclick={() => (editing = true)}>
        Change pool
      </button>
    {/if}
  </div>
  {#if !collapsed || forget}
    <div class="actions">
      {#if !forget}
        <button
          type="button"
          class="small"
          disabled={lookup.searching || !app.available}
          onclick={() => find('public')}
        >
          <Icon name="wave" size={16} />Find paid pools
        </button>
      {/if}
      {#if command !== 'market save'}
        <button
          type="button"
          class="small"
          disabled={lookup.searching || !app.available}
          onclick={() => find('saved-only')}
        >
          {forget ? 'List saved names' : 'Saved pools'}
        </button>
      {/if}
      {#if !forget && app.supportsOption('discovery', 'market find')}
        <button
          type="button"
          class="small"
          disabled={lookup.searching || !app.available}
          onclick={() => find('discovery')}
        >
          Nearby
        </button>
      {/if}
      {#if chosen && editing}<button type="button" class="link" onclick={() => (editing = false)}>
          Done
        </button>{/if}
    </div>
    {#if lookup.searching}
      <p class="hint" role="status"><span class="wait"></span>Checking sources…</p>
    {:else if lookup.message}
      <p class="gold" role="status">{lookup.message}</p>
    {:else if result}
      <div class="list">
        <small role="status">
          {result.public
            ? 'Live public pools'
            : result.savedOnly
              ? 'Saved names · offline'
              : 'Nearby, saved and community pools'}
        </small>
        {#if buyer && result.public && pools.length > 1}
          <button type="button" class="row" onclick={() => pick()}>
            <span class="stretch">
              <strong>All public pools</strong><small>Compare every available seller at review.</small>
            </span>
            <Icon name="next" size={16} />
          </button>
        {/if}
        {#each pools.slice(0, limit) as pool}
          <button type="button" class="row" onclick={() => pick(pool)}>
            <span class="stretch">
              <strong>{pool.name}</strong>
              <small>{pool.scope}{pool.route ? ' · ' + pool.route : ''}</small>
            </span>
            <span>{forget ? 'Use name' : pool.direct ? 'Use seller' : 'Use pool'}</span><Icon
              name="next"
              size={16}
            />
          </button>
        {:else}
          <p class="hint" role="status">
            {result.public
              ? 'No public pools responded. Try a saved name or try again later.'
              : forget
                ? 'No saved names in this profile.'
                : result.savedOnly
                  ? 'No compatible saved sources here. Try Find paid pools.'
                  : 'No matching sources found. Try a public search or enter a link.'}
          </p>
        {/each}
      </div>
      {#if pools.length > limit}<button type="button" class="link" onclick={() => (limit += 10)}>
          Show more pools
        </button>{/if}
    {/if}
  {/if}
  {#if forget}
    <Input name={field} {command} simple required />
  {:else}
    <div hidden={collapsed}>
      <details open={editing || (chosen && !selected) || command === 'market save'}>
        <summary>
          {command === 'market save'
            ? 'Paste an invitation'
            : publicOnly
              ? 'Enter a public pool name or link'
              : 'More ways to connect'}
        </summary>
        <div class="tight manual">
          {#if !publicOnly}<Input name="public" {command} simple />{/if}
          <Input name={field} {command} simple />
        </div>
      </details>
    </div>
    {#if command === 'market hire' && chosen}
      {#key JSON.stringify([profile, network, automatic, routes])}
        <SellerChoice {profile} {network} />
      {/key}
    {/if}
  {/if}
</section>

<style>
  .manual {
    padding-block: 8px;
  }
  .row {
    text-align: left;
  }
  .row .stretch {
    overflow-wrap: anywhere;
  }
  .row span:nth-child(2) {
    font-size: 0.92rem;
    color: var(--mint);
  }
  h3 {
    overflow-wrap: anywhere;
  }
</style>
