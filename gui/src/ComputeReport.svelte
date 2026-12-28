<script lang="ts">
  import { app } from './model.svelte';
  import type { Reading } from './bridge';
  import { matches, type Fields } from './catalog';
  import { count, span, stamp } from './format';
  import ComputeStatus from './ComputeStatus.svelte';
  import PaidPools from './PaidPools.svelte';
  import Icon from './Icon.svelte';

  let { data }: { data: Reading } = $props();
  let task = $derived(app.detail?.task);
  let command = $derived(task?.command);
  // Reopened activity may no longer have the directory and relay used in the original query.
  let current = $derived(task && app.draftTask === task.id && command === app.draft.command);
  let directory = $derived<Fields>(
    current
      ? Object.fromEntries(
          Object.entries(app.draft.values).filter(([key]) => key === 'directory' || key === 'config')
        )
      : {}
  );
  let authority = $derived<Fields>(
    current && app.draft.values.broker ? { ...directory, broker: app.draft.values.broker } : directory
  );
  let disabled = $derived(!app.available || app.sending);
  let query = $state('');
  let limit = $state(12);
  let choices = $derived<Reading[]>(data.members || data.pools || data.pending || []);
  let rows = $derived(
    choices.filter((row) =>
      matches(
        [
          row.name,
          row.node_id,
          row.pool_id,
          row.request,
          row.purpose,
          ...(row.brokers || []).map((broker: Reading) => broker.name),
        ].join(' '),
        query
      )
    )
  );
  const policies: Record<string, string> = {
    open: 'Open',
    approve: 'Approval needed',
    code: 'Code needed',
    invite: 'Private invitation',
  };
</script>

{#if command === 'compute discover' || command === 'compute members' || command === 'compute approve' || command === 'compute deny'}
  <section class="inset stack">
    <div class="between">
      <h3>
        {command === 'compute discover'
          ? 'Saved and nearby pools'
          : command === 'compute members'
            ? 'Signed member list'
            : data.approved === true
              ? 'Request approved'
              : data.approved === false
                ? 'Request declined'
                : 'Pending requests'}
      </h3>
      <span class="hint">{stamp(task?.updated)}</span>
    </div>
    {#if data.pool_id}<div class="tight">
        <span class="label">Pool ID</span><code>{data.pool_id}</code>
      </div>{/if}
    {#if !current && (data.pending || data.members)}
      <p class="gold">
        Saved result. Check again in the original enrollment directory before changing membership.
      </p>
    {/if}
    {#if command === 'compute discover'}
      {#if data.discovery}<p class="hint">{data.discovery}</p>{/if}
      {#if data.broker_routes_partial}<p class="gold">
          Partial search. Select a network interface or enter a broker address directly.
        </p>{/if}
      <p>Match the full pool ID with its owner. Lend to one pool or use several for plotting.</p>
    {:else if command === 'compute members'}
      <details>
        <summary>Certificate dates and policy</summary>
        <div class="tight">
          {#if data.node_id}<p class="hint">This computer’s node ID · <code>{data.node_id}</code></p>{/if}
          <dl class="facts">
            <div>
              <dt>Policy revision</dt>
              <dd>{count(data.policy_generation)}</dd>
            </div>
            <div>
              <dt>Certificate expires</dt>
              <dd>{data.certificate_expires || '—'}</dd>
            </div>
            <div>
              <dt>Pool authority expires</dt>
              <dd>{data.authority_expires || '—'}</dd>
            </div>
          </dl>
        </div>
      </details>
      {#if data.authority_expired}
        <p class="gold">The authority has expired. Create a new pool and enroll each device again.</p>
      {:else if data.certificate_expired}
        <p class="gold">Renew this computer’s certificate and restart its services before reconnecting.</p>
      {/if}
      {#if data.policy_generation === 0}<p class="gold">
          For an older enrollment, export the signed policy on the pool creator’s computer to migrate the
          registry.
        </p>{/if}
      <p class="hint">
        {data.can_invite
          ? 'Confirm the node ID before revoking. Replacement certificates will also stop working.'
          : 'Only the pool creator can revoke a node.'} Older enrollments may appear only after renewal.
      </p>
    {:else if data.approved === true}
      <p>Check connections from the plotting computer to confirm it can reach the worker.</p>
    {:else if data.approved === false}
      <p>The machine must request access again to join.</p>
    {:else}
      <p>Match the pool ID and request ID with the joining device. Use the code on that device if asked.</p>
      {#if data.diagnostic}<p class="gold">{data.diagnostic}</p>{/if}
    {/if}

    {#if choices.length > 12}
      <input
        type="search"
        placeholder="Find by name or ID"
        aria-label="Find by name or ID"
        bind:value={query}
        oninput={() => (limit = 12)}
      />
    {/if}
    {#each rows.slice(0, limit) as row}
      <hr />
      <div class="tight">
        {#if command === 'compute discover'}
          <div class="cluster">
            <strong>{row.brokers?.[0]?.name || (row.enrolled ? 'Saved pool' : 'Pool')}</strong>
            {#if row.enrolled}<span class="tag mint">Enrolled</span>{/if}
            {#if row.worker_default}<span class="tag gold">Worker default</span>{/if}
            {#if row.plotting_source}<span class="tag mint">
                {row.plotting_scope === 'ordinary-fill' ? 'Fills only' : 'Used for plotting'}
              </span>{/if}
          </div>
          <code>{row.pool_id || 'Pool ID unavailable'}</code>
          {#each row.brokers || [] as broker}
            <p class="hint">
              {broker.name || 'Broker'} · {broker.endpoints?.join(', ') || 'No address reported'} · {policies[
                broker.join_policy
              ] || 'Policy unreported'}
            </p>
          {:else}
            <p class="hint">
              {row.endpoint || 'No advertised broker'}{row.enrolled
                ? '. A saved membership can reconnect when a broker returns.'
                : ''}
            </p>
          {/each}
          {#if row.selectable === false}<p class="gold">
              Request a private invitation file from the pool creator.
            </p>{/if}
          {#if row.pool_id}
            <div class="actions">
              <button
                class={['small', { primary: rows.length === 1 }]}
                {disabled}
                onclick={() => app.form('compute join', { ...directory, pool: [row.pool_id] })}
              >
                <Icon name="desktop" size={16} />Lend this device
              </button>
              {#if row.plotting_scope !== 'all'}
                <button
                  class="small"
                  {disabled}
                  onclick={() =>
                    app.form(
                      'compute plotting add-pool',
                      row.selectable === false ? directory : { ...directory, poolId: [row.pool_id] }
                    )}
                >
                  Use for plotting
                </button>
              {/if}
              {#if row.plotting_source}
                <button
                  class="small link"
                  {disabled}
                  onclick={() =>
                    app.form('compute plotting remove-pool', { ...directory, poolId: [row.pool_id] })}
                >
                  Remove from plotting
                </button>
              {/if}
              {#if row.enrolled}
                <button
                  class="small"
                  {disabled}
                  onclick={() => app.form('compute status', { ...directory, pool: [row.pool_id] })}
                >
                  Check pool
                </button>
              {/if}
            </div>
          {/if}
        {:else if command === 'compute members'}
          <div class="between">
            <div class="cluster">
              <b>{row.name || 'Unnamed machine'}</b>
              <span class={['tag', { hot: row.revoked, mint: row.revoked === false }]}>
                {row.revoked ? 'Revoked' : row.revoked === false ? 'Active' : 'Unknown'}
              </span>
              {#if row.node_id && row.node_id === data.node_id}<span class="tag">This node</span>{/if}
            </div>
            {#if current && data.can_invite && !data.authority_expired && data.node_id && row.node_id && row.node_id !== data.node_id && row.revoked === false}
              <button
                class="small danger"
                {disabled}
                onclick={() => app.form('compute revoke', { ...directory, nodeId: [row.node_id] })}
              >
                Review revocation
              </button>
            {/if}
          </div>
          <code>{row.node_id || 'Node ID unavailable'}</code>
        {:else}
          {const expired = $derived(row.expires != null && row.expires <= app.time)}
          <div class="between">
            <b>{row.name || 'Unnamed device'} · {row.purpose || 'Enrollment'}</b>
            <span class="tag gold">
              {expired
                ? 'Expired'
                : row.expires
                  ? 'Expires in ' + span(row.expires - app.time)
                  : 'Expiry unreported'}
            </span>
          </div>
          <p>
            {policies[row.policy] || 'Policy unreported'} · Request <code>{row.request || 'unreported'}</code>
          </p>
          {#if current && row.request && !expired}
            <div class="actions">
              {#if row.policy === 'code'}
                <button class="small" {disabled} onclick={() => app.form('compute approve', authority)}>
                  Enter pairing code
                </button>
              {:else if row.policy === 'approve' || row.policy === 'open'}
                <button
                  class="small"
                  {disabled}
                  onclick={() => app.form('compute approve', { ...authority, request: [row.request] })}
                >
                  Review approval
                </button>
              {/if}
              <button
                class="small danger"
                {disabled}
                onclick={() => app.form('compute deny', { ...authority, request: [row.request] })}
              >
                Decline request
              </button>
            </div>
          {/if}
        {/if}
      </div>
    {:else}
      {#if query}
        <p>No matching names or IDs.</p>
      {:else if data.pools?.length === 0}
        <p>No volunteer pools found. Start a fill on this network, or join by address.</p>
      {:else if data.members?.length === 0}
        <p>The registry contains no listed members.</p>
      {:else if data.pending?.length === 0}
        <p>No pending requests. Ask the other device to join, then check here again.</p>
      {:else if data.approved == null}
        <p class="gold">The list is unavailable. Check the plotter messages and retry.</p>
      {/if}
    {/each}
    {#if rows.length > limit}<div>
        <button class="small" onclick={() => (limit += 12)}>
          Show more · {count(rows.length - limit)} remaining
        </button>
      </div>{/if}
    <div class="actions">
      {#if command === 'compute discover'}
        <button {disabled} onclick={() => app.form('compute discover', current ? app.draft.values : {})}>
          Search options
        </button>
        <button {disabled} onclick={() => app.form('compute join', directory)}>
          Join by address or file
        </button>
      {:else if command === 'compute members'}
        <button {disabled} onclick={() => app.form('compute members', directory)}>
          Check membership again
        </button>
        {#if data.certificate_expired && !data.authority_expired}<button
            {disabled}
            onclick={() => app.form('compute renew-request', directory)}
          >
            Request renewal
          </button>{/if}
      {:else}
        <button
          {disabled}
          onclick={() => (current ? app.run('compute approve', authority) : app.form('compute approve'))}
        >
          Check requests again
        </button>
        {#if data.approved}<button {disabled} onclick={() => app.form('compute status', directory)}>
            Check connections
          </button>{/if}
      {/if}
    </div>
  </section>
  {#if command === 'compute discover'}<PaidPools />{/if}
{:else}
  <ComputeStatus {data} {directory} />
{/if}
