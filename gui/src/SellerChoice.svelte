<script lang="ts">
  import type { Reading } from './bridge';
  import { app, raw } from './model.svelte';
  import { poolSearch } from './poolSearch.svelte';
  import Offers from './Offers.svelte';

  let { profile, network }: { profile: string; network: string } = $props();
  let values = $derived(app.draft.values);
  let provider = $derived(values.provider?.[0]);
  let asset = $derived(values.asset?.[0] || 'xch');
  let assetLabel = $derived(/^t?xch$/i.test(asset) ? 'TXCH' : 'test CAT');
  let limit = $derived(values['max-price']?.[0]);
  let visible = $state(false);
  let warning = $state('');
  const prices = poolSearch('market offers');

  function compare() {
    warning = '';
    visible = true;
    void prices.search({
      profile: [profile],
      network: [network],
      ...(values.public?.[0] === 'yes'
        ? { public: ['yes'] }
        : { sources: raw(values.sources.filter((v) => v.trim())) }),
    });
  }

  function choose(offer: Reading) {
    // Keep the user's budget in its original asset. Let the quote enforce
    // price and capacity, including any stricter limit already in the draft.
    if (
      offer.assetId
        ? offer.assetId.toLowerCase() !== asset.toLowerCase().replace(/^0x/, '')
        : !/^t?xch$/i.test(asset)
    ) {
      warning = 'This seller uses a different asset. Check the asset and your budget before choosing them.';
      return;
    }
    if (app.preset === 'files' && values.strength?.[0] && Number(values.strength[0]) !== offer.strength) {
      warning = 'This seller offers another strength. Choose a matching seller or change the strength first.';
      return;
    }
    if (values.payment?.[0] === 'wallet' && !offer.wallet) {
      warning = 'This seller needs prepayment. Choose another or change Payment and delivery.';
      return;
    }
    values.provider = [offer.id];
    if (app.preset === 'files') values.strength = [String(offer.strength)];
    if (!values['max-price']?.[0]) values['max-price'] = [offer.price];
    warning = '';
    visible = false;
  }
</script>

<div class="tight sellers">
  <div class="between">
    <div class="tight">
      {#if provider}
        <strong>Seller {provider.slice(0, 12)}…</strong>
        <button type="button" class="link" onclick={() => delete values.provider}>
          Use any matching seller
        </button>
      {:else}
        <small>Your quote will compare matching sellers.</small>
      {/if}
      {#if limit}
        <small>Limit · {limit} {assetLabel} per member</small>
      {/if}
    </div>
    <div class="actions">
      <button type="button" class="small" disabled={prices.searching || !app.available} onclick={compare}>
        {prices.searching ? 'Checking prices…' : visible ? 'Refresh offers' : 'Compare offers'}
      </button>
      {#if visible}<button class="link" type="button" onclick={() => (visible = false)}>
          Hide offers
        </button>{/if}
    </div>
  </div>
  {#if visible}
    {#if prices.message}<p class="gold" role="status">{prices.message}</p>
    {:else if prices.result}
      {#if prices.result.offers.length}
        <p class="hint">Select a seller to see terms. Choosing one keeps any price limit you set.</p>
        <Offers rows={prices.result.offers} {network} {profile} {choose} compact />
        {#if warning}<p class="gold" role="status">{warning}</p>{/if}
      {:else}
        <p class="hint" role="status">No offers right now. Try another pool or refresh later.</p>
      {/if}
    {/if}
  {/if}
</div>

<style>
  .sellers {
    border-top: 1px solid var(--line);
    padding-top: 10px;
  }
</style>
