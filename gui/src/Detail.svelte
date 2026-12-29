<script lang="ts">
  import { app, raw } from './model.svelte';
  import { fieldFor, operations, payments, sensitive, plots } from './catalog';
  import { local } from './bridge';
  import { busy, phaseName, stamp, span, tone } from './format';
  import Icon from './Icon.svelte';
  import Progress from './Progress.svelte';
  import Report from './Report.svelte';

  let detail = $derived(app.detail);
  let task = $derived(detail?.task);
  let printable = $derived(
    detail?.messages.filter((message) => !['invoice', 'invitation'].includes(message.event)) ?? []
  );
  let form = $derived(detail?.form);
  let command = $derived(task?.command ?? '');
  let lending = $derived(command === 'compute join' ? form?.values : undefined);
  let limits = $derived(
    Object.entries(lending || {}).filter(([key]) => key.startsWith('offer-') || key === 'device')
  );
  let incompleteQuote = $derived(command === 'market hire' && detail?.messages.at(-1)?.ready !== true);
  let check = $state(false);
  let offer = $state(false);
  let replot = $derived(form?.values.replot?.[0] === 'yes');
  let systemDrive = $derived(
    command === 'fill' && detail?.messages.some((row) => row.system_destinations?.length)
  );
  let migrationControl = $derived(
    !!detail?.messages.some((row) => row.replot_status === true) &&
      ['resume', 'drain', 'retire'].includes(command)
  );
  let spending = $derived(
    payments.includes(command) ||
      (command === 'market earn' && form?.values.continuous?.[0] === 'yes') ||
      ['market hire', 'market resume', 'market cancel'].includes(command) ||
      form?.values['auto-settle']?.[0] === 'yes'
  );
  let dangerous = $derived(
    replot ||
      systemDrive ||
      migrationControl ||
      spending ||
      ['retire', 'compute revoke', 'compute service remove', 'market forget'].includes(command)
  );
  let confirm = $derived.by(() => {
    if (offer) return 'Prepare for one start';
    if (replot) return 'Authorize replot';
    return (
      (
        {
          status: 'Create private page',
          fill: 'Start fill',
          pause: 'Pause work',
          drain: 'Finish in-flight work',
          resume: 'Resume work',
          retire: 'Retire selection',
          'compute join': 'Start lending',
          'compute leave': 'Stop lending',
          'compute approve': 'Approve worker',
          'compute deny': 'Deny request',
          'market earn': 'Publish offer',
          'market hire': 'Reserve work',
          'market undo': 'Submit undo',
          'market settle': 'Submit claim',
          'market refund': 'Submit refund',
          'market resume': 'Continue order',
          'market cancel': 'Cancel order',
          phone: 'Start phone session',
        } as Record<string, string>
      )[command] ||
      operations[command]?.title ||
      'Confirm'
    );
  });
  let editForm = $derived(app.draftTask === task?.id && app.draft.command === command ? app.draft : form);
  async function edit() {
    if (!task || !editForm) return;
    const original = raw(editForm);
    if (task.phase === 'review' || task.phase === 'ready') {
      try {
        await local({ kind: 'stop', id: task.id });
      } catch (e) {
        app.alert = String(e);
        return;
      }
    }
    app.form(original.command, original.values, app.preset, '', original.farm);
  }
</script>

{#if task && detail}
  <div class="stack">
    <div class="between">
      <div class="line">
        <span class={'tag ' + tone(task.phase)}>
          {#if busy(task.phase)}<span class="wait"></span>{/if}{phaseName[task.phase]}
        </span>
        <span class="hint">{stamp(task.created)}</span>
      </div>
      <span class="mono muted">{task.command}</span>
    </div>
    {#if task.phase === 'review'}
      <h3>Review on this computer</h3>
      {#if command === 'status'}
        <div class="banner">
          <Icon name="eye" />
          <div>
            <strong>Private HTML status</strong>
            <p>
              Anyone who can read this folder can see the live report. Stop watching to remove the page. The
              controller does not open a network port.
            </p>
          </div>
        </div>
      {:else if migrationControl}
        <div class="banner caution">
          <Icon name="alert" />
          <div>
            <strong>Changing a replot job</strong>
            <p>
              This change can let an existing replacement finish and permanently delete its original PoS1
              plots. Review this job and the selected drives first.
            </p>
          </div>
        </div>
      {:else if replot}
        <div class="banner caution">
          <Icon name="alert" />
          <div>
            <strong>Replotting can permanently delete existing plots.</strong>
            <p>
              Use test drives only. Check source limits, protected paths and early deletion before approving
              this review.
            </p>
          </div>
        </div>
      {:else if plots.includes(command)}
        <div class="banner caution">
          <Icon name="test" />
          <div>
            <strong>Testnet11 only</strong>
            <p>These plots will not work on mainnet. Use a v2 Plot NFT even when self-pooling.</p>
          </div>
        </div>
      {:else if command === 'retire'}
        <div class="banner caution">
          <Icon name="drives" />
          <p>
            Retiring stops future work on the selected destinations. Published plots remain. In-flight files
            may finish first.
          </p>
        </div>
      {:else if command === 'market earn'}
        <div class="banner caution">
          <Icon name="wallet" />
          <div>
            <strong>Test funds only</strong>
            {#if app.selectedPool?.public && app.draftTask === task.id}
              <p>
                Your offer on <strong>{app.selectedPool.name}</strong> is public. Anyone can see your provider ID,
                price and payout address.
              </p>
            {:else if form?.values.public?.[0] === 'yes'}
              <p>This offer is public. Anyone can see your provider ID, price and payout address.</p>
            {:else}
              <p>
                A pool selected by name or link can be public. On a public pool, anyone can see your provider
                ID, price and payout address. Share private invitations only with intended buyers.
              </p>
            {/if}
            {#if form?.values.continuous?.[0] === 'yes'}<p>
                This offer stays online, submitting and confirming a payout after each prepaid order. Choose
                Stop to stop accepting work.
              </p>
            {:else if form?.values['auto-settle']?.[0] === 'yes'}<p>
                The seller will automatically submit eligible payouts.
              </p>{/if}
            {#if form?.values['allow-wallet']?.[0] === 'yes'}<p>
                Pay per file requires trust. A buyer can keep a file without paying.
              </p>{/if}
          </div>
        </div>
      {:else if payments.includes(command)}
        <div class="banner caution">
          <Icon name="wallet" />
          <div>
            <strong>Submit directly to your test node</strong>
            <p>
              Check the amounts, fees and recipients. Confirming here submits the reviewed transactions
              without another prompt from your wallet.
            </p>
          </div>
        </div>
      {:else if command === 'market cancel'}
        <div class="banner caution">
          <Icon name="wallet" />
          <p>
            Cancel the remaining work. The provider can still claim accepted deliveries. Check the payout and
            any refund on your node.
          </p>
        </div>
      {:else if spending}
        <div class="banner caution">
          <Icon name="wallet" />
          <p>
            Test funds only. Check the profile, exact amount and destination before continuing. Approve
            deposits in your wallet.
          </p>
        </div>
      {:else if command === 'compute join'}
        {#if lending}
          <dl class="params">
            {#if lending.pool}<div>
                <dt>Pool ID</dt>
                <dd>{lending.pool[0]}</dd>
              </div>{/if}
            {#if lending.invitation}<div>
                <dt>Invitation</dt>
                <dd>{lending.invitation[0]}</dd>
              </div>{/if}
            {#if lending.broker}<div>
                <dt>Pool address</dt>
                <dd>{lending.broker.join(' · ')}</dd>
              </div>{/if}
            {#if !lending.pool && !lending.broker && !lending.invitation}
              <div>
                <dt>Pool</dt>
                <dd>Saved pool or a single nearby pool</dd>
              </div>
            {/if}
            <div>
              <dt>When to lend</dt>
              <dd>
                {lending['lend-when']?.[0] === 'idle'
                  ? 'Only when idle'
                  : lending['lend-when']?.[0] === 'available'
                    ? 'When resources are available'
                    : 'Automatic'}
              </dd>
            </div>
            <div>
              <dt>Lending schedule</dt>
              <dd>
                {lending.background?.[0] === 'yes'
                  ? 'Now and at login'
                  : lending.background?.[0] === 'no'
                    ? 'This session only'
                    : 'Follow saved settings'}
              </dd>
            </div>
            {#each limits as [key, value]}
              <div>
                <dt>{fieldFor(command, key).label}</dt>
                <dd>{value.join(' · ')}</dd>
              </div>
            {:else}
              <div>
                <dt>Resources</dt>
                <dd>Automatic, within this computer’s limits</dd>
              </div>
            {/each}
          </dl>
        {/if}
        <div class="banner">
          <Icon name="workers" />
          <p>
            Lending gives no farm access. Closing this window keeps the worker running. Stop lending in <b>
              Workers
            </b>.
          </p>
        </div>
      {:else if command === 'phone'}
        <div class="banner">
          <Icon name="wave" />
          <p>
            Start a private session on the selected network. Share the link only with your phone. Approve
            lending only when both IDs match.
          </p>
        </div>
      {/if}
    {:else if task.phase === 'checking'}
      <p>The engine is checking this request. No plotting or order has started.</p>
    {:else if task.phase === 'ready'}
      <div class="banner good">
        <Icon name="shield" />
        <div>
          <strong>Approved for one operator start</strong>
          <p>Share this review with an operator. A change to the selected drives invalidates the start.</p>
        </div>
      </div>
    {:else if task.phase === 'running' && command === 'status'}
      <p>Watching saved progress. Stopping this view leaves the plotter running.</p>
    {:else if task.phase === 'running'}
      <p>Work continues when this window closes. Reopen Activity to check it.</p>
    {:else if task.phase === 'stopping'}
      <p>Waiting for a safe stopping point. Closing this window does not interrupt cleanup.</p>
    {:else if task.phase === 'incomplete' && command === 'status'}
      <p class="gold">
        The controller could only check part of this job. Check the drive details below, then refresh after
        reconnecting missing drives.
      </p>
    {:else if task.phase === 'incomplete'}
      <p class="gold">
        Available work finished. Check the remaining destinations and resume when the missing drives are back.
      </p>
    {/if}
    {#if app.reading}
      <Progress frame={app.reading} compact />
      <div>
        <button class="link" onclick={() => app.watchTask(task!)}>
          Full activity view <Icon name="arrow" />
        </button>
      </div>
    {/if}
    {#if task.error}<div class="banner error">
        <Icon name="alert" />
        <div><strong>{task.error}</strong></div>
      </div>{/if}
    {#if detail.limited}
      <p class="gold">
        {command.startsWith('market ')
          ? 'Some order details could not be shown. Check Orders against your node before paying or retrying.'
          : 'Only the latest output is available. For a complete report, narrow your selection.'}
      </p>
    {/if}
    {#if detail.messages.length}
      {#each command === 'status' ? detail.messages.slice(-1) : detail.messages as report}
        <Report data={report} />
      {/each}
    {/if}
    {#if form}
      <div class="tight">
        {#if task.phase === 'review' && form.values && Object.keys(form.values).length}
          <details open={!lending && (dangerous || Object.keys(form.values).length <= 5)}>
            <summary>Selected settings · {app.farmName}</summary>
            <dl class="params">
              {#each Object.entries(form.values) as [key, vals]}
                {#if !sensitive.has(key) || (key === 'pool' && command.startsWith('compute '))}<div>
                    <dt>{fieldFor(command, key).label || key}</dt>
                    <dd>{vals.join(' · ')}</dd>
                  </div>{/if}
              {/each}
            </dl>
          </details>
        {:else if task.phase === 'review'}<p>
            The engine will use the saved settings and defaults for this action.
          </p>{/if}
        {#if task.phase === 'review' && command === 'fill' && !replot}
          <p class="hint">
            No replot or paid work. The engine checks the drives again before writing and may adapt to
            available space. By default fill can start a broker for volunteer workers.
          </p>
        {/if}
        {#if detail.expires}<small>
            Review expires in {span(Math.max(0, detail.expires - app.time))}.
          </small>{/if}
      </div>
    {/if}
    {#if detail.output && command.startsWith('market ') && !task.error && !detail.limited && detail.messages.some((message) => message.market === true)}
      <details>
        <summary>Plotter output</summary>
        <pre>{detail.output}</pre>
      </details>
    {:else if detail.output}
      <div class="tight">
        <h3>{command.startsWith('market') ? 'Order and payment details' : 'Results'}</h3>
        <pre>{detail.output}</pre>
      </div>
    {/if}
    {#if detail.diagnostic}
      <details
        open={!!task.error ||
          command.startsWith('market') ||
          command === 'compute join' ||
          command === 'compute plotting add-pool'}
      >
        <summary>Plotter messages</summary>
        <pre>{detail.diagnostic}</pre>
      </details>
    {/if}
    {#if command !== 'phone' && printable.length}<details>
        <summary>Full report</summary>
        <pre>{JSON.stringify(command === 'status' ? printable.at(-1) : printable, null, 2)}</pre>
      </details>{/if}
    {#if app.alert}<div class="banner error" role="alert">{app.alert}</div>{/if}
    {#if task.phase === 'review'}
      {#if task.canOffer}
        <label class="check">
          <input type="checkbox" bind:checked={offer} /><span>
            Allow a paired operator to start this fill once<small>
              Prepare it here, then approve a device. There is no automatic start.
            </small>
          </span>
        </label>
      {/if}
      {#if incompleteQuote}
        <p class="banner caution">
          Estimate only. Edit the request to provide the order details and check the live network fee before
          reserving.
        </p>
      {:else if dangerous}
        <label class="check">
          <input type="checkbox" bind:checked={check} /><span>
            {migrationControl
              ? 'I checked the job and understand that it may retire original plots.'
              : replot
                ? 'I checked the selected sources and authorize these deletions.'
                : spending
                  ? 'I reviewed the test order and payment terms.'
                  : systemDrive
                    ? 'I want to use space on the system drive.'
                    : 'I checked what will change on this computer.'}
          </span>
        </label>
      {/if}
      <footer class="form-foot">
        <button class="flat" onclick={() => app.stop(task!.id)}>Discard</button>
        <button onclick={edit}>Edit</button>
        <button
          class={dangerous ? 'warning' : 'primary'}
          disabled={!app.available || app.sending || incompleteQuote || (dangerous && !check)}
          onclick={() => app.confirm(offer)}
        >
          {confirm}<Icon name="arrow" size={17} />
        </button>
      </footer>
    {:else}
      <footer class="form-foot">
        {#if task.phase === 'ready'}
          <button onclick={() => app.stop(task!.id)}>Withdraw</button>
          <button class="primary" onclick={() => app.share(task!.id, true)}>Connect operator</button>
        {:else if busy(task.phase) && app.snapshot.access.watch === task.id}
          <span class="hint">Watching for connected devices.</span>
          <button onclick={() => app.share()}>Manage sharing</button>
        {:else if busy(task.phase)}
          <button class="danger" disabled={task.phase === 'stopping'} onclick={() => app.stopDialog(task!)}>
            {command === 'status'
              ? 'Stop watching'
              : command === 'compute join'
                ? 'Stop lending'
                : 'Stop safely'}
          </button>
          {#if command === 'fill' && task.scope}
            <button onclick={() => app.run('status', task!.scope!.values, true)}>Watch status</button>
          {/if}
        {:else if task.phase === 'failed' && editForm}
          <button onclick={edit}>Edit request</button>
        {:else if task.phase === 'done' && command === 'fill' && task.scope}
          <button onclick={() => app.run('status', task!.scope!.values)}>Open job</button>
        {/if}
        <button class="primary" onclick={() => app.close()}>
          {busy(task.phase) ? 'Keep in background' : 'Close'}
        </button>
      </footer>
    {/if}
  </div>
{:else if !app.alert}<div class="line"><span class="wait"></span>Reading the latest result…</div>
{:else}<p class="hot" role="alert">{app.alert}</p>{/if}

<style>
  label small {
    display: block;
    margin-top: 5px;
  }
</style>
