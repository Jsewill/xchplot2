<script lang="ts">
  import { app } from './model.svelte';
  import type { Reading } from './bridge';
  import { deadline, orderForm, units } from './market';
  import { count } from './format';
  import Icon from './Icon.svelte';

  let { data }: { data: Reading } = $props();
  let command = $derived(data.settlement === 'payout' ? 'settle' : data.settlement);
  let reviewing = $derived(app.detail?.task.phase === 'review');
  let pending = $derived<Reading[]>(
    data.deposits.filter((coin: Reading) => coin.pending && !coin.pairedWith)
  );
  function prepare() {
    const values =
      app.draftTask === app.detail?.task.id && app.draft.command === 'market ' + command
        ? app.draft.values
        : {};
    orderForm(data, data.orderId, command, {
      ...values,
      submit: ['yes'],
      ...(data.transactions.length === 1 ? { coin: [data.transactions[0].coin] } : {}),
    });
  }
</script>

<section class="inset stack">
  <div class="between">
    <h3>{data.submitted ? 'Submitted' : reviewing ? 'Review' : 'Preview'} · {data.settlement}</h3>
    <span class="tag">{units(data.transactions.length, 'transaction')}</span>
  </div>
  {#if data.submitted}
    <div class="banner caution">
      <Icon name="time" />
      <p>
        Your node accepted the submission. Check confirmation before retrying. Only a settled coin confirms
        the outcome.
      </p>
    </div>
  {:else if data.deposits.length && data.deposits.every((coin: Reading) => coin.spent && coin.confirmed)}
    <p>
      Your node reports all selected deposits as settled. Check the order for the final payout, refund and
      fees.
    </p>
  {:else if !data.transactions.length}
    <p class="gold">
      No eligible transaction. Check confirmation, the undo window and the refund time on your node. Do not
      top up a funded address.
    </p>
  {:else}
    <p>
      {reviewing
        ? 'Review every transfer. A change to a coin, recipient or fee will require a fresh review.'
        : 'Preview only. The app will check fees and deposits again before you confirm.'}
    </p>
  {/if}
  <dl class="params">
    <div>
      <dt>Order ID</dt>
      <dd class="mono">{data.orderId}</dd>
    </div>
    {#if data.assetId}<div>
        <dt>Test CAT asset ID</dt>
        <dd class="mono">{data.assetId}</dd>
      </div>{/if}
    <div>
      <dt>Provider payout</dt>
      <dd class="mono">{data.payout}</dd>
    </div>
    <div>
      <dt>Buyer refund</dt>
      <dd class="mono">{data.refund}</dd>
    </div>
    <div>
      <dt>Refunds from</dt>
      <dd>{deadline(data.claim)} by chain time</dd>
    </div>
    <div>
      <dt>Limit per invoice</dt>
      <dd>{data.allowance} TXCH</dd>
    </div>
    <div>
      <dt>Total network fees</dt>
      <dd><strong>{data.totalFee} TXCH</strong></dd>
    </div>
  </dl>
</section>

{#each data.transactions as tx, i}
  <div class="tight">
    <h3>Transfer {i + 1}</h3>
    {#if tx.replaces}<p class="gold">
        This replaces a pending transaction at a higher fee. Only one can confirm.
      </p>{/if}
    {#if tx.undoUntil}<p class="gold">
        The return must confirm before transaction block {count(tx.undoUntil)}.
      </p>{/if}
    <dl class="facts">
      <div>
        <dt>To provider</dt>
        <dd>{tx.paid} {tx.asset}</dd>
      </div>
      <div>
        <dt>To buyer</dt>
        <dd>{tx.returned} {tx.asset}</dd>
      </div>
      {#if tx.feeChange != null}<div>
          <dt>Allowance returned</dt>
          <dd>{tx.feeChange} TXCH</dd>
        </div>{/if}
      <div>
        <dt>Network fee</dt>
        <dd>{tx.fee} TXCH <small>{tx.feeTarget}</small></dd>
      </div>
    </dl>
    {#if tx.warning}<p class="gold">{tx.warning}</p>{/if}
    <dl class="params">
      <div>
        <dt>Coin ID</dt>
        <dd class="mono">{tx.coin}</dd>
      </div>
      {#if tx.allowanceCoin}<div>
          <dt>Allowance ID</dt>
          <dd class="mono">{tx.allowanceCoin}</dd>
        </div>{/if}
      {#if tx.replaces}<div>
          <dt>Replacing</dt>
          <dd class="mono">{tx.replaces}</dd>
        </div>{/if}
      {#if data.submitted}<div>
          <dt>Transaction ID</dt>
          <dd class="mono">{data.submitted[i]}</dd>
        </div>{/if}
    </dl>
  </div>
{/each}
{#if !reviewing}
  {#if !data.submitted && !data.transactions.length}
    {#each pending as deposit}
      <div class="tight">
        <p>Pending with a network fee of {deposit.fee} TXCH. Wait for a block or review a replacement.</p>
        <p class="mono">{deposit.pending}</p>
        <div>
          <button
            class="small"
            onclick={() =>
              orderForm(data, data.orderId, command, {
                coin: [deposit.coin],
                fee: ['fast'],
                submit: ['yes'],
              })}
          >
            Review higher fee
          </button>
        </div>
      </div>
    {/each}
  {/if}
  <div class="actions">
    {#if !data.submitted && data.transactions.length}
      <button class="small primary" onclick={prepare}>Review for submission</button>
    {/if}
    <button class="small" onclick={() => orderForm(data, data.orderId, 'status')}>Check on node</button>
  </div>
{/if}
