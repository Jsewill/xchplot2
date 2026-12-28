<script lang="ts">
  import { app } from './model.svelte';
  import type { Reading } from './bridge';
  import { count, ratio } from './format';
  import { deadline, marketScope, orderForm, units } from './market';
  import Icon from './Icon.svelte';
  let { data, row }: { data: Reading; row: Reading } = $props();
  let buyer = $derived(row.role === 'buyer');
  let prepaid = $derived(row.payment === 'escrow');
  let payoutBlocked = $derived(!buyer && prepaid && row.canStop);
  let page = $state(0);
  const size = 8;
  function review(action: string, coin?: Reading) {
    orderForm(data, row.id, action, {
      submit: ['yes'],
      ...(coin ? { coin: [coin.coin] } : {}),
      ...(coin?.pending ? { fee: ['fast'] } : {}),
    });
  }
</script>

<div class="stack">
  <div class="tight">
    <div class="between">
      <span>{count(row.accepted)} of {units(row.total, row.unit)} accepted</span><b>
        {row.authorized}
        {row.asset} authorized
      </b>
    </div>
    <div class="meter bars mint"><i style:width={ratio(row.accepted, row.total) + '%'}></i></div>
  </div>
  {#if row.unacknowledged}
    <div class="banner caution">
      <Icon name="alert" />
      <p>
        Some signed receipts still need acknowledgment. Continue this order to resend them or recover
        acknowledgment from a confirmed payout.
      </p>
    </div>
  {:else if row.handoff}
    <div class="banner caution">
      <Icon name="time" />
      <p>
        The buyer is waiting for the original fill to accept a verified member. Resume the same fill before
        continuing the order.
      </p>
    </div>
  {/if}
  <dl class="facts">
    <div>
      <dt>Agreed total</dt>
      <dd>{row.cost} {row.asset}</dd>
    </div>
    <div>
      <dt>Per {row.unit}</dt>
      <dd>{row.price} {row.asset}</dd>
    </div>
    {#if row.unit === 'file' && row.members > 1}<div>
        <dt>Per member</dt>
        <dd>{row.perMember} {row.asset}</dd>
      </div>{/if}
    <div>
      <dt>Fee limit per invoice</dt>
      <dd>{row.allowance} TXCH</dd>
    </div>
    {#if prepaid && row.reservation}<div>
        <dt>Initial deposit deadline</dt>
        <dd>{deadline(row.reservation)}</dd>
      </div>{/if}
    <div>
      <dt>Delivery by</dt>
      <dd>{deadline(row.delivery)}</dd>
    </div>
    <div>
      <dt>Refunds from</dt>
      <dd>{deadline(row.claim)} by chain time</dd>
    </div>
    <div>
      <dt>Payment</dt>
      <dd>{prepaid ? 'Prepaid' : 'Per file'}</dd>
    </div>
    {#if buyer}
      <div>
        <dt>Full proofs checked</dt>
        <dd>{count(row.proofs)}</dd>
      </div>
      <div>
        <dt>{row.unit === 'file' ? 'Files saved' : 'Members accepted by fill'}</dt>
        <dd>{count(row.verified)}</dd>
      </div>
      <div>
        <dt>Receipts acknowledged</dt>
        <dd>{count(row.receipts)}</dd>
      </div>
    {/if}
  </dl>
  {#if row.unit === 'member'}<p class="hint">
      A member can be accepted before the file is saved. Check file progress in Overview.
    </p>{/if}
  {#if row.assetId}
    <dl class="params">
      <div>
        <dt>Test CAT asset ID</dt>
        <dd class="mono">{row.assetId}</dd>
      </div>
    </dl>
  {/if}
  <details>
    <summary>Order ID, plot details and payment addresses</summary>
    <dl class="params">
      <div>
        <dt>Order ID</dt>
        <dd class="mono">{row.id}</dd>
      </div>
      <div>
        <dt>Plot format</dt>
        <dd>
          {row.format} · Strength {row.strength}{row.unit === 'file'
            ? ' · ' + count(row.members) + ' per file'
            : ''}
        </dd>
      </div>
      <div>
        <dt>Provider ID</dt>
        <dd class="mono">{row.provider}</dd>
      </div>
      <div>
        <dt>Provider payout</dt>
        <dd class="mono">{row.payout}</dd>
      </div>
      <div>
        <dt>Return funds to</dt>
        <dd class="mono">{row.refund}</dd>
      </div>
    </dl>
  </details>
  {#if row.invoices}
    <div class="between">
      <h3>Invoices on your node</h3>
      {#if row.invoices.length > size}
        <div class="cluster">
          <button class="small" disabled={!page} onclick={() => page--}>Previous</button>
          <span>{page + 1} / {Math.ceil(row.invoices.length / size)}</span>
          <button class="small" disabled={(page + 1) * size >= row.invoices.length} onclick={() => page++}>
            Next
          </button>
        </div>
      {/if}
    </div>
    {#each row.invoices.slice(page * size, (page + 1) * size) as invoice, i}
      <section class="inset stack">
        <div class="tight">
          <h3>Invoice {page * size + i + 1} · {invoice.expected} {row.asset}</h3>
          {#if invoice.separateAllowance}<p>Separate network allowance · {row.allowance} TXCH</p>{/if}
        </div>
        {#if invoice.duplicate}
          <div class="banner caution">
            <Icon name="alert" />
            <p>
              Multiple deposits on this invoice. Check each coin ID and amount before reviewing a return. Do
              not pay again.
            </p>
          </div>
        {/if}
        {#each invoice.deposits as coin}
          {const wrong = $derived(coin.amount !== (coin.allowance ? row.allowance : invoice.expected))}
          {const undo = $derived(buyer && prepaid && coin.undoUntil && !wrong && !coin.expired)}
          {const refund = $derived(buyer && coin.confirmed && !coin.undoUntil && (coin.expired || wrong))}
          {const sharedFee = $derived(
            coin.pairedWith &&
              coin.pending &&
              invoice.deposits.some((c: Reading) => c.coin === coin.pairedWith && c.pending === coin.pending)
          )}
          <div class="tight">
            <div class="between">
              <strong>{coin.allowance ? 'Fee allowance' : 'Payment'} · {coin.amount} {coin.asset}</strong>
              <span class={['tag', coin.spent && coin.confirmed ? 'mint' : 'gold']}>
                {coin.pending
                  ? 'Pending'
                  : coin.spent
                    ? coin.confirmed
                      ? 'Settled'
                      : 'Included · confirming'
                    : coin.undoUntil
                      ? 'Undo window'
                      : !coin.confirmed
                        ? 'Confirming'
                        : coin.expired
                          ? 'Deadline passed'
                          : 'Confirmed · unspent'}
              </span>
            </div>
            <dl class="params">
              <div>
                <dt>Coin ID</dt>
                <dd class="mono">{coin.coin}</dd>
              </div>
              {#if coin.pending && !sharedFee}<div>
                  <dt>Pending transaction</dt>
                  <dd class="mono">{coin.pending}</dd>
                </div>{/if}
              {#if coin.paid != null}
                <div>
                  <dt>To provider</dt>
                  <dd>{coin.paid} {coin.asset}</dd>
                </div>
                <div>
                  <dt>To buyer</dt>
                  <dd>{coin.returned} {coin.asset}</dd>
                </div>
              {/if}
              {#if coin.fee != null && !sharedFee}<div>
                  <dt>Network fee</dt>
                  <dd>{coin.fee} TXCH</dd>
                </div>{/if}
            </dl>
            {#if !coin.spent}
              {#if wrong}<p class="gold">
                  Incorrect amount. The buyer can review an early return after confirmation.
                </p>{/if}
              {#if coin.undoUntil}<p>
                  Undo must confirm before transaction block {count(coin.undoUntil)}.
                </p>{/if}
              {#if coin.pending && !sharedFee}<p class="hint">
                  Wait for a block or review a higher fee for the same transaction. Only one can confirm.
                </p>{/if}
              {#if coin.pairedWith}
                <small>
                  {sharedFee
                    ? 'This allowance is part of the same pending transaction. The fee is shown once above.'
                    : 'The network allowance closes with this CAT payment.'}
                </small>
              {:else if undo || refund || (!buyer && !payoutBlocked && coin.confirmed && !coin.expired && !wrong && !coin.undoUntil && !coin.allowance)}
                <div>
                  <button
                    class="small"
                    onclick={() => review(undo ? 'undo' : refund ? 'refund' : 'settle', coin)}
                  >
                    {coin.pending
                      ? 'Review higher fee'
                      : undo
                        ? 'Review undo'
                        : refund
                          ? 'Review refund'
                          : 'Review payout'}
                  </button>
                </div>
              {/if}
            {/if}
          </div>
        {:else}
          <p>
            No deposit found. If you sent funds, check your wallet and wait for the node to sync before
            continuing.
          </p>
        {/each}
      </section>
    {:else}
      <p class="hint">No file is ready for payment yet.</p>
    {/each}
  {/if}
  <div class="actions">
    <button class="small primary" onclick={() => orderForm(data, row.id, 'status')}>Check on node</button>
    {#if row.canResume}<button class="small" onclick={() => orderForm(data, row.id, 'resume')}>
        Continue order
      </button>{/if}
    {#if row.canStop}<button
        class="small"
        onclick={() => orderForm(data, row.id, 'cancel', buyer ? {} : { provider: ['yes'] })}
      >
        Cancel order
      </button>{/if}
  </div>
  {#if payoutBlocked}
    <p class="hint">
      Finish or cancel the remaining work before claiming a payout. Check the refund deadline.
    </p>
  {:else}
    <details open={!row.invoices}>
      <summary>
        {buyer
          ? prepaid && row.reservation
            ? 'Refund and undo options'
            : 'Refund options'
          : 'Review payout for the whole order'}
      </summary>
      <div class="actions">
        {#if buyer}
          <button class="small" onclick={() => review('refund')}>Review refund</button>
          {#if prepaid && row.reservation}<button class="small" onclick={() => review('undo')}>
              Check undo window
            </button>{/if}
        {:else}
          <button class="small" onclick={() => review('settle')}>Review payout</button>
        {/if}
      </div>
    </details>
  {/if}
  {#if row.canStop}
    <p class="hint">
      {buyer
        ? 'To cancel, stop the buyer task first and leave the seller running. The seller can settle accepted work. If the provider moved, paste the new invitation when continuing or cancelling.'
        : 'Stop your selling task before cancelling this order. Review any payout or refund afterward.'}
    </p>
  {/if}
  {#if !buyer && row.canStop}
    <div>
      <button
        class="link"
        onclick={() =>
          app.form('market earn', {
            ...marketScope(data),
            asset: [row.assetId || 'xch'],
            price: [row.perMember],
            payout: [row.payout],
            strength: [String(row.strength)],
            'group-members': [String(row.members)],
            'max-members': [String(row.members * (row.total - row.accepted))],
            ...(!prepaid ? { 'allow-wallet': ['yes'] } : {}),
            ...(row.continuous ? { continuous: ['yes'] } : {}),
          })}
      >
        Prepare to resume selling <Icon name="arrow" size={16} />
      </button>
    </div>
    <p class="hint">
      Choose the original pool or direct route and restore your local resource limits before publishing again.
    </p>
    {#if row.continuous}<p class="gold">
        Resume in continuous mode. This submits payouts automatically and accepts new orders after each payout
        confirms.
      </p>{/if}
  {/if}
</div>
