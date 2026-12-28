<script lang="ts">
  import { app } from './model.svelte';
  import type { Reading } from './bridge';
  import { bytes, count, ratio } from './format';
  import { deadline, marketScope, orderForm, taskFields, units } from './market';
  import Icon from './Icon.svelte';

  let { data }: { data: Reading } = $props();
  let task = $derived(app.detail?.task);
  let running = $derived(app.available && task?.phase === 'running');
  let room = $derived(
    data.kind === 'room' && app.available && task?.phase === 'done' && app.time < (app.detail?.expires || 0)
  );
  let invoice = $derived(data.event === 'invoice' && running && data.confirmBy > app.time);
  let invitation = $derived(data.event === 'invitation' && (running || room));
  let seller = $derived(data.role === 'provider');
  let revealedFor = $state('');
  let source = $derived(
    data.event === 'saved' && !data.directory
      ? [data.name]
      : data.event === 'checked'
        ? taskFields('source').source
        : undefined
  );
  function setup(estimate: boolean) {
    const fields = {
      ...marketScope(data),
      ...taskFields('max-host-ram', 'max-vram', 'temp-dir'),
      devices: [data.devices],
      strength: [String(data.strength)],
      'group-members': [String(data.maxGroup)],
      asset: [data.assetId || 'xch'],
    };
    if (estimate) app.form('market estimate', { ...fields, sample: ['yes'] });
    else
      app.form('market earn', {
        ...fields,
        'max-members': [String(data.maxGroup)],
        ...taskFields('max-members', 'payout', 'price'),
      });
  }
  const states: Record<string, string> = {
    reserved: 'Order reserved',
    confirming: 'Waiting for confirmations',
    funded: 'Deposit confirmed',
    returning: 'Checking the return of your deposit',
    waiting: 'Waiting for the fill to assign work',
    generating: 'Preparing delivery',
    receiving: 'Receiving delivery',
    checking: 'Checking proof samples',
    handoff: 'Verified · waiting for fill acceptance',
    receipt: 'Sending a signed receipt',
    sent: 'Delivered · waiting for buyer verification',
    accepted: 'Receipt received',
    paused: 'Paused · check the order before continuing',
    cancelled: 'Order stopped',
    completed: 'Delivery complete',
  };
  async function copy(value: string, label: string) {
    try {
      await navigator.clipboard.writeText(value);
      app.message(label + ' copied.');
    } catch {
      app.alert = 'Select and copy the full value shown here.';
    }
  }
</script>

{#if data.event === 'demo'}
  <section class="inset stack">
    <div class="line">
      <span class="tile mint"><Icon name="check" /></span>
      <div class="tight">
        <h3>Both sides completed a simulated order</h3>
        <p class="hint">
          {data.direct ? 'Direct invitation' : 'Private pool'} · Temporary identities on this computer
        </p>
      </div>
    </div>
    <dl class="facts">
      <div>
        <dt>Seller prepared</dt>
        <dd>{count(data.members)} × k{data.k}</dd>
      </div>
      <div>
        <dt>Per member</dt>
        <dd>{data.price} {data.asset}</dd>
      </div>
      <div>
        <dt>Full proofs checked</dt>
        <dd>{count(data.proofs)}</dd>
      </div>
      <div>
        <dt>Simulated payout</dt>
        <dd>{data.paid} {data.asset}</dd>
      </div>
    </dl>
    <p>
      The buyer saved the file and signed a receipt. The seller checked the payment conditions. Temporary
      files were removed. No wallet or Chia node was accessed.
    </p>
    <div>
      <button class="small" onclick={() => app.run('market demo', data.direct ? {} : { direct: ['yes'] })}>
        Try {data.direct ? 'a private pool' : 'a direct invitation'}
      </button>
    </div>
  </section>
{:else if ['checked', 'saved', 'forgotten'].includes(data.event)}
  <section class="inset stack">
    {#if data.event === 'checked'}
      <h3>Relay verified</h3>
      <p>The encrypted 64 KiB sample reached the buyer. The seller verified the reply.</p>
      <dl class="params">
        <div>
          <dt>Route</dt>
          <dd>{data.route}</dd>
        </div>
        <div>
          <dt>Pool identity</dt>
          <dd class="mono">{data.id}</dd>
        </div>
      </dl>
    {:else if data.event === 'saved'}
      <h3>Saved {data.name}</h3>
      <p>
        {data.directory
          ? 'Find pools to check this directory for new entries.'
          : 'Use this name in the same profile to reopen the route.'}
      </p>
    {:else}
      <h3>Removed {data.name}</h3>
      <p>Existing orders keep their recovery links. Shared invitations still work.</p>
    {/if}
    <div class="actions">
      {#if source}
        <button
          class="small"
          onclick={() => app.form('market offers', { ...marketScope(data), sources: source || [] })}
        >
          View offers
        </button>
      {:else if data.directory || data.event === 'checked'}
        <button
          class="small"
          onclick={() => app.form('market find', { ...marketScope(data), public: ['yes'] })}
        >
          Find public pools
        </button>
      {/if}
      <button
        class="small"
        onclick={() => app.run('market find', { ...marketScope(data), 'saved-only': ['yes'] })}
      >
        Saved names
      </button>
    </div>
  </section>
{:else if data.event === 'hardware' || data.kind === 'provider' || data.event === 'seller'}
  <section class="inset stack">
    <h3>
      {data.event === 'hardware'
        ? 'Device and temporary space checked'
        : data.continuous
          ? 'Continuous selling'
          : 'Single selling session'}
    </h3>
    <dl class="facts">
      <div>
        <dt>Device</dt>
        <dd>{data.devices}</dd>
      </div>
      <div>
        <dt>Layout</dt>
        <dd>k{data.k} · S{data.strength}</dd>
      </div>
      <div>
        <dt>Members per file</dt>
        <dd>Up to {count(data.maxGroup)}</dd>
      </div>
      {#if data.capacity}<div>
          <dt>{data.continuous ? 'Members per order' : 'Members per run'}</dt>
          <dd>{count(data.capacity)}</dd>
        </div>{/if}
      {#if data.price}<div>
          <dt>Per member</dt>
          <dd>{data.price} {data.asset}</dd>
        </div>{/if}
      {#if data.route}
        <div>
          <dt>{data.link ? 'Direct' : data.public ? 'Public pool' : 'Private pool or room'}</dt>
          <dd>
            {data.route}{#if data.relayOnly}<small> · Relay only</small>{/if}
          </dd>
        </div>
      {/if}
    </dl>
    <dl class="params">
      {#if data.provider}<div>
          <dt>Provider ID</dt>
          <dd class="mono">{data.provider}</dd>
        </div>{/if}
      {#if data.assetId}<div>
          <dt>Test CAT asset ID</dt>
          <dd class="mono">{data.assetId}</dd>
        </div>{/if}
      {#if data.payout}<div>
          <dt>Payout to</dt>
          <dd class="mono">{data.payout}</dd>
        </div>{/if}
    </dl>
    {#if data.event === 'hardware'}
      <p class="hint">No offer was listed. Memory and scratch needs can change while plotting.</p>
      {#if task?.phase === 'done'}
        <div class="actions">
          <button class="small" onclick={() => setup(true)}>Time one file and estimate costs</button>
          <button class="small" onclick={() => setup(false)}>Set up an offer</button>
        </div>
      {/if}
    {:else}
      <p>
        {data.autoSettle
          ? 'The seller submits payouts automatically.'
          : 'Review a payout in Orders when work closes.'}
        {data.wallet
          ? 'Buyers with the invitation can pay after verification. A buyer can keep a file without paying.'
          : 'Prepaid orders only.'}
      </p>
      <div>
        <button class="small" onclick={() => app.run('market status', marketScope(data))}>Read orders</button>
      </div>
    {/if}
  </section>
{:else if data.orderId}
  <section class="inset stack">
    <div class="between">
      <h3>
        {invoice
          ? data.allowance
            ? 'Send the TXCH allowance first'
            : data.payment === 'wallet'
              ? 'Pay for verified file ' + data.invoice
              : 'Fund this order'
          : states[data.event] || 'Check the order before paying'}
      </h3>
      <span class="tag">{data.asset} · {data.payment === 'wallet' ? 'Per file' : 'Prepaid'}</span>
    </div>
    <div class="tight">
      <div class="between">
        <span>{count(data.accepted)} of {units(data.total, data.unit)} accepted</span><b>
          {data.authorized}
          {data.asset} authorized
        </b>
      </div>
      <div class="meter bars mint"><i style:width={ratio(data.accepted, data.total) + '%'}></i></div>
    </div>
    {#if invoice}
      <div class="banner caution">
        <Icon name="wallet" />
        <div>
          <strong>Approve in your test wallet only.</strong>
          <p>
            If you already sent funds, wait for confirmation. Keep wallet clawback off. Pay the wallet fee on
            top.
          </p>
        </div>
      </div>
      {#if data.separateAllowance}
        <p>
          {data.allowance
            ? 'Use this address for TXCH only. Wait for a separate CAT address.'
            : 'The TXCH allowance was confirmed. Send only the specified CAT to this address.'}
        </p>
      {/if}
      {#if data.assetId && !data.allowance}<div class="tight">
          <strong>Test CAT asset ID</strong><span class="mono">{data.assetId}</span>
        </div>{/if}
      <div class="between">
        <div class="tight">
          <span class="label">Wallet amount</span>
          <h2 class="mint">{data.amount} {data.currency}</h2>
        </div>
        <button class="small" onclick={() => copy(data.amount, 'Exact amount')}>
          <Icon name="copy" size={16} />Copy amount
        </button>
      </div>
      <div class="tight">
        <strong>Send to</strong><span class="mono">{data.send}</span>
        <div>
          <button class="small" onclick={() => copy(data.send, 'Payment address')}>
            <Icon name="copy" size={16} />Copy address
          </button>
        </div>
      </div>
      <dl class="params">
        <div>
          <dt>Wallet fee</dt>
          <dd>
            {data.walletEstimate
              ? 'About ' + data.walletEstimate + ' TXCH extra'
              : 'Check the wallet estimate'}
          </dd>
        </div>
        <div>
          <dt>Confirm by</dt>
          <dd>{deadline(data.confirmBy)} · six confirmations</dd>
        </div>
        <div>
          <dt>Refunds from</dt>
          <dd>{deadline(data.claim)} by chain time</dd>
        </div>
        <div>
          <dt>Return funds to</dt>
          <dd class="mono">{data.refund}</dd>
        </div>
        <div>
          <dt>Provider ID</dt>
          <dd class="mono">{data.provider}</dd>
        </div>
      </dl>
      {#if data.undoBlocks}<p class="hint">
          Undo is available briefly after the node sees the deposit. The return must confirm within the block
          window.
        </p>{/if}
    {:else if data.event === 'invoice'}
      <p class="gold">
        These funding instructions are no longer available. Check the order on your node before continuing.
      </p>
    {:else if data.event === 'confirming'}
      <p class="gold">
        Your node detected the {data.allowance ? 'TXCH allowance' : 'payment'}. Do not send it again.
      </p>
      {#if data.undoUntil && running}
        <p>
          An undo must confirm before transaction block {count(data.undoUntil)}. Check the return amount and
          network fee.
        </p>
        <div>
          <button
            class="small"
            onclick={() => orderForm(data, data.orderId, 'undo', { coin: [data.coin], submit: ['yes'] })}
          >
            Review undo
          </button>
        </div>
      {/if}
    {:else if data.event === 'completed' || data.event === 'cancelled'}
      <p>
        {seller ? 'Check the payout against your signed receipts.' : 'Check the settlement on your node.'}
        {data.unit === 'member'
          ? 'Member acceptance authorizes payment. Check publication separately in the farm overview.'
          : ''}
      </p>
    {:else if data.event === 'waiting'}
      <p>
        Keep the same fill running. If memory or temporary space is tight, work can resume when the controller
        is ready. The delivery deadline still applies.
      </p>
    {:else if data.bytes}
      <p>{bytes(data.bytes)} in this delivery</p>
    {:else if data.proofs}
      <p>{count(data.proofs)} full proofs checked</p>
    {/if}
    <dl class="params">
      <div>
        <dt>Order ID</dt>
        <dd class="mono">{data.orderId}</dd>
      </div>
      {#if data.assetId && (!invoice || data.allowance)}<div>
          <dt>Test CAT asset ID</dt>
          <dd class="mono">{data.assetId}</dd>
        </div>{/if}
      <div>
        <dt>Delivery due</dt>
        <dd>{deadline(data.delivery)}</dd>
      </div>
      {#if data.receipts != null}<div>
          <dt>Receipts acknowledged</dt>
          <dd>{count(data.receipts)}</dd>
        </div>{/if}
    </dl>
    <div>
      <button class="small" onclick={() => orderForm(data, data.orderId, 'status')}>Check on node</button>
    </div>
  </section>
{/if}

{#if invitation}
  <section class="inset stack">
    <div class="line">
      <Icon name="lock" />
      <h3>{data.public ? 'Public pool link' : 'Private ' + data.kind + ' invitation'}</h3>
    </div>
    {#if room}<p>
        Saved as <b>{data.name}</b>. Both sides connect through the pool. Copy the invitation now for the
        other participant.
      </p>{/if}
    {#if !data.public}<p>Anyone with the invitation can participate. Share it privately.</p>{/if}
    <div>
      <button class="small" onclick={() => copy(data.link, 'Invitation')}>
        <Icon name="copy" size={16} />Copy invitation
      </button>
    </div>
    {#key data.link}
      <details ontoggle={(e) => (revealedFor = e.currentTarget.open ? task?.id || '' : '')}>
        <summary>Show {data.public ? 'pool link' : 'private invitation'}</summary>
        {#if revealedFor === task?.id}<textarea
            aria-label="Paid compute invitation"
            readonly
            spellcheck="false"
            value={data.link}></textarea>{/if}
      </details>
    {/key}
    {#if room}
      <div class="actions">
        <button
          class="small"
          onclick={() => app.form('market earn', { ...marketScope(data), pool: [data.name] })}
        >
          Sell in this room
        </button>
        <button
          class="small"
          onclick={() => app.form('market offers', { ...marketScope(data), sources: [data.name] })}
        >
          View offers
        </button>
      </div>
    {/if}
  </section>
{/if}

<style>
  .mono {
    overflow-wrap: anywhere;
  }
  textarea {
    min-height: 8em;
  }
</style>
