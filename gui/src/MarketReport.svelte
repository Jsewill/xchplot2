<script lang="ts">
  import { app } from './model.svelte';
  import type { Reading } from './bridge';
  import { bytes, count, span } from './format';
  import { marketScope, taskFields, units } from './market';
  import Icon from './Icon.svelte';
  import MarketPools from './MarketPools.svelte';
  import MarketLive from './MarketLive.svelte';
  import MarketOrder from './MarketOrder.svelte';
  import MarketSettlement from './MarketSettlement.svelte';
  import Offers from './Offers.svelte';
  let { data }: { data: Reading } = $props();
  let query = $state('');
  let page = $state(0);
  let journal = $derived<Reading[]>(
    data.orders?.filter((r: Reading) =>
      [r.role, r.id, r.state, r.asset, r.assetId].join(' ').toLowerCase().includes(query.trim().toLowerCase())
    ) || []
  );
  let scope = $derived(marketScope(data));
  let current = $derived(
    app.draftTask === app.detail?.task.id && app.draft.command === app.detail?.task.command
  );
  function prepareOrder() {
    const values = { ...app.draft.values, ...scope };
    delete values.preview;
    app.form('market hire', values, data.fill ? 'help' : 'files');
  }
  function offer() {
    app.form('market earn', {
      ...scope,
      ...taskFields('devices', 'max-host-ram', 'max-vram', 'temp-dir'),
      strength: [String(data.strength)],
      asset: [data.assetId || 'xch'],
      price: [data.suggested],
      'group-members': [String(data.members)],
      'max-members': [String(data.members)],
    });
  }
  function recalculate() {
    const values = { ...(current ? app.draft.values : {}), ...scope };
    delete values.sample;
    app.form('market estimate', {
      ...values,
      asset: [data.assetId || 'xch'],
      strength: [String(data.strength)],
      'group-members': [String(data.members)],
      ...(data.sizeBasis === 'planner estimate' ? {} : { 'file-bytes': [String(data.bytes)] }),
      'seconds-per-member': values['seconds-per-member'] || [(data.preparation / data.members).toFixed(6)],
    });
  }
</script>

<div class="stack">
  <div class="cluster">
    <span class="tag gold">
      <Icon name="lock" size={14} />{data.network === 'testnet11' ? 'Testnet11' : 'Simulator'}
    </span>
    {#if data.profile}<span class="hint">Profile · <strong>{data.profile}</strong></span>
    {:else}<span class="hint">Temporary demo profile</span>{/if}
    {#if data.asset}<span class="tag">{data.asset}</span>{/if}
  </div>
  {#if data.event}
    <MarketLive {data} />
  {:else if data.settlement}
    <MarketSettlement {data} />
  {:else if data.pools}
    <MarketPools {data} />
  {:else if data.offers}
    <div class="between">
      <h3>Provider offers</h3>
      <b>{count(data.offers.length)}</b>
    </div>
    <p class="hint">Select a seller to review a quote. Checking prices does not reserve work.</p>
    <Offers rows={data.offers} network={data.network} profile={data.profile} compact />
  {:else if data.estimate}
    <div class="inset stack">
      <div>
        <div class="eyebrow">
          Seller estimate · k{data.k} · strength {data.strength} · {units(data.members, 'member')}
        </div>
        <h2>
          {data.suggested
            ? data.suggested + ' ' + data.asset + ' per member'
            : data.total
              ? data.target + ' per member in your currency'
              : 'No costs entered'}
        </h2>
        <p>
          {data.suggested
            ? 'Suggested rate at ' + data.margin + '% margin'
            : !data.total
              ? 'Add a cost for electricity, time or traffic.'
              : !data.assetValue
                ? 'Add a value for the test asset to convert your costs.'
                : data.upload === null
                  ? 'Add the upload rate to calculate a selling price.'
                  : 'Based on your inputs.'}
        </p>
      </div>
      <dl class="facts">
        <div>
          <dt>Prepare one file</dt>
          <dd>{span(data.preparation)}</dd>
        </div>
        <div>
          <dt>Upload one file</dt>
          <dd>{data.upload == null ? 'Excluded' : span(data.upload)}</dd>
        </div>
        <div>
          <dt>Time per member</dt>
          <dd>{(data.elapsed / data.members).toFixed(2)} s</dd>
        </div>
        <div>
          <dt>Members per hour</dt>
          <dd>{data.perHour.toFixed(1)}</dd>
        </div>
        <div>
          <dt>
            {data.sizeBasis === 'measured'
              ? 'Measured'
              : data.sizeBasis === 'entered'
                ? 'Entered'
                : 'Estimated'} file size
          </dt>
          <dd>{bytes(data.bytes)}</dd>
        </div>
        {#if data.wh != null}<div>
            <dt>Energy per member</dt>
            <dd>{data.wh.toFixed(4)} Wh</dd>
          </div>{/if}
      </dl>
    </div>
    {#if data.total}
      <h3>Costs per file in your currency</h3>
      <dl class="facts">
        <div>
          <dt>Electricity</dt>
          <dd>{data.electricity}</dd>
        </div>
        <div>
          <dt>Hardware and time</dt>
          <dd>{data.hardware}</dd>
        </div>
        <div>
          <dt>Traffic</dt>
          <dd>{data.traffic}</dd>
        </div>
        <div>
          <dt>Total</dt>
          <dd>{data.total}</dd>
        </div>
      </dl>
      <dl class="params">
        <div>
          <dt>Break-even per member</dt>
          <dd>{data.cost}{data.minimum ? ' · ' + data.minimum + ' ' + data.asset : ''}</dd>
        </div>
        {#if data.assetId}<div>
            <dt>Test CAT asset ID</dt>
            <dd>{data.assetId}</dd>
          </div>{/if}
        {#if data.current && data.comparison}<div>
            <dt>Your price</dt>
            <dd>{data.current} {data.asset} · {data.comparison}</dd>
          </div>{/if}
        {#if data.afterCosts}<div>
            <dt>After costs per busy hour</dt>
            <dd>~{data.afterCosts} at {data.current ? 'your price' : 'the suggested rate'}</dd>
          </div>{/if}
      </dl>
      <p class="hint">
        Only the costs you entered are included. The buyer pays network fees. Smaller files may cost more per
        member.
      </p>
    {/if}
    <div class="actions">
      {#if data.suggested}<button class="small primary" onclick={offer}>
          Use rate in a new offer <Icon name="arrow" size={16} />
        </button>{/if}
      <button class="small" onclick={recalculate}>Adjust costs without plotting</button>
    </div>
  {:else if data.quote}
    <div class="inset stack">
      <div>
        <div class="eyebrow">
          {data.payment === 'wallet' ? 'Total across all verified files' : 'Total to deposit'}
        </div>
        <h2 class="mint">
          {data.total}
          {data.asset}{data.assetId && data.reserved !== '0' ? ' + ' + data.reserved + ' TXCH' : ''}
        </h2>
        <p class="hint">Wallet fees are extra. Check all amounts in your wallet.</p>
      </div>
      <dl class="facts">
        <div>
          <dt>{data.fill ? 'Members for fill' : 'Complete files'}</dt>
          <dd>{data.fill ? 'Up to ' : ''}{count(data.units)}</dd>
        </div>
        <div>
          <dt>Plot layout</dt>
          <dd>
            {data.format} · k{data.k} · S{data.strength}{data.fill
              ? ''
              : ' · ' + count(data.members) + ' per file'}
          </dd>
        </div>
        <div>
          <dt>Plotting price</dt>
          <dd>{data.price} {data.asset}</dd>
        </div>
        <div>
          <dt>Total closing fee limit</dt>
          <dd>{data.reserved} TXCH</dd>
        </div>
        <div>
          <dt>Invoice count</dt>
          <dd>{count(data.invoices)}</dd>
        </div>
        <div>
          <dt>Estimated wallet fees</dt>
          <dd>~{data.walletEstimate} TXCH</dd>
        </div>
      </dl>
      {#if !data.liveFees}<div class="banner caution">
          <Icon name="time" />
          <p>No live fee quote. This is a baseline estimate. Connect your node to reserve work.</p>
        </div>{/if}
      <p>Closing fees are capped at {data.allowance} TXCH per invoice. You get the unused amount back.</p>
      <details>
        <summary>Compare estimated closing fees</summary>
        <dl class="facts">
          {#each data.closingEstimates as price, i}
            <div>
              <dt>{['Fast', 'Standard', 'Economy'][i]}</dt>
              <dd>{price} TXCH</dd>
            </div>
          {/each}
        </dl>
      </details>
    </div>
    {#if data.assetId}<div>
        <h3>Test CAT asset ID</h3>
        <p class="mono">{data.assetId}</p>
      </div>{/if}
    {#if data.assetId && data.reserved !== '0'}<p>
        Each invoice requires a separate TXCH allowance. Wait for its confirmation and a new address before
        sending the CAT.
      </p>{/if}
    <h3>Who will plot</h3>
    {#each data.providers as provider}
      <details open={data.providers.length === 1}>
        <summary>
          {provider.id.slice(0, 12)}… · {units(provider.units, data.fill ? 'member' : 'file')} · {provider.price}
          {data.asset}/member
        </summary>
        <dl class="params">
          <div>
            <dt>Provider ID</dt>
            <dd>{provider.id}</dd>
          </div>
          <div>
            <dt>Provider payout</dt>
            <dd>{provider.payout}</dd>
          </div>
          <div>
            <dt>Plotting per invoice</dt>
            <dd>{provider.principal} {data.asset}</dd>
          </div>
          <div>
            <dt>Wallet amount per invoice</dt>
            <dd>
              {provider.amount}
              {data.asset}{data.assetId && data.allowance !== '0' ? ' + ' + data.allowance + ' TXCH' : ''}
            </dd>
          </div>
          <div>
            <dt>Invoices</dt>
            <dd>{count(provider.invoices)}</dd>
          </div>
          <div>
            <dt>Route</dt>
            <dd>
              {provider.direct ? 'Direct · ' : data.relayOnly ? 'Relayed · ' : 'Pool · '}{provider.route}
            </dd>
          </div>
        </dl>
      </details>
    {/each}
    <div>
      <h3>Refund to</h3>
      <p class="mono">{data.refund || 'Required before ordering'}</p>
    </div>
    <p>
      Delivery within {span(data.deliverySeconds)}. Allow time for six confirmations by each invoice deadline.
      You can cancel remaining work. Sellers can still claim payment for accepted work.
    </p>
    <p>
      Refunds for unclaimed deposits open {span(data.claimSeconds)} after the delivery deadline by chain time.
    </p>
    {#if data.undoBlocks}<p>
        To undo a deposit, the return must confirm before {data.undoBlocks} transaction blocks have passed.
      </p>{/if}
    {#if data.fill}
      <p>
        Acceptance authorizes payment for each verified member even if the final write fails. Keep the fill
        and buyer running.
      </p>
    {:else if data.payment === 'wallet'}
      <p>Wait for payment instructions after each verified file. Each payment needs your wallet.</p>
    {:else}
      <p>Each accepted file authorizes payment from the deposit. Wallet approval remains separate.</p>
    {/if}
    {#if !data.relayOnly}<p class="hint">
        Direct transfers can share your IP address with the provider. Choose relay only to keep transfers in a
        pool.
      </p>{/if}
    {#if app.detail?.task.phase === 'done'}
      <p class="hint">
        Preview only. No work has been reserved. Check the price and fees again before ordering.
      </p>
      {#if current && app.draft.command === 'market hire'}
        <div>
          <button class="small primary" onclick={prepareOrder}>
            Prepare order <Icon name="arrow" size={16} />
          </button>
        </div>
      {/if}
    {/if}
  {:else if data.orders}
    {#if data.relay}
      <div class="inset tight">
        <h3>Hosted relay · {data.relay.month} UTC</h3>
        <p>
          {count(data.relay.charged)} bytes charged · {data.relay.remaining == null
            ? 'Unlimited'
            : count(data.relay.remaining) + ' bytes remaining'}
        </p>
      </div>
    {/if}
    <div class="between">
      <h3>Saved orders</h3>
      <span class="count">{count(journal.length)}</span>
    </div>
    <p class="hint">
      {data.chain
        ? 'Includes deposits and payouts reported by your node at the time of this check.'
        : 'Local records only. Check your node for current deposits and payouts.'} If you sent funds, do not pay
      again.
    </p>
    {#if data.orders.length > 5}
      <input
        type="search"
        placeholder="Filter by ID, asset, role or state"
        aria-label="Filter orders"
        bind:value={query}
        oninput={() => (page = 0)}
      />
    {/if}
    {#each journal.slice(page * 10, page * 10 + 10) as row (row.role + row.id)}
      <details open={journal.length === 1}>
        <summary>
          {row.role === 'buyer' ? 'Buyer' : 'Seller'} · {row.state} · {row.cost}
          {row.asset} · {row.id.slice(0, 12)}…
        </summary>
        <MarketOrder {data} {row} />
      </details>
    {:else}
      <p>{query ? 'No matching orders.' : 'No saved orders for this profile.'}</p>
    {/each}
    {#if journal.length > 10}<div class="actions">
        <button disabled={!page} onclick={() => page--}>Previous</button>
        <button disabled={(page + 1) * 10 >= journal.length} onclick={() => page++}>Next</button>
      </div>{/if}
  {/if}
</div>

<style>
  dd,
  .mono {
    overflow-wrap: anywhere;
  }
</style>
