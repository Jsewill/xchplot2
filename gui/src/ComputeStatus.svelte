<script lang="ts">
  import { app } from './model.svelte';
  import type { Reading } from './bridge';
  import type { Fields } from './catalog';
  import { bytes, count, stamp, titleCase } from './format';
  import Icon from './Icon.svelte';

  let { data, directory }: { data: Reading; directory: Fields } = $props();
  let task = $derived(app.detail?.task);
  let control = $derived(task?.command !== 'compute status');
  let disabled = $derived(!app.available || app.sending);
  let routes = $derived(data.broker_routes_partial || data.worker_routes_partial);
  let limit = $state(8);
  let more = $derived(data.workers?.length > limit || data.brokers?.length > limit);
  const holds: Record<string, string> = {
    'operator-control': 'Paused or drained by the worker owner. Resume on that machine when ready.',
    'farming-pressure': 'Waiting for farm lookup times to recover.',
    'waiting-for-idle': 'Waiting for low activity. Missing usage readings also hold new tasks.',
    'resource-availability': 'Waiting for enough free resources.',
    'worker-leaving': 'Finishing accepted work before disconnecting.',
  };
</script>

{#snippet availability(worker: Reading)}
  <span
    class={[
      'tag',
      { mint: worker.admission === 'accepting', gold: worker.admission && worker.admission !== 'accepting' },
    ]}
  >
    {worker.admission ? titleCase(worker.admission) : 'Admission unreported'}
  </span>
  {#if worker.generation_compatible === false || worker.codec_compatible === false}
    <p class="gold">
      Check worker and plotter versions. {worker.generation_compatible === false ? 'Generation' : 'Encoding'} is
      incompatible.
    </p>
  {/if}
  {#if worker.gpu_recovery}<p class="gold">GPU recovery · {worker.gpu_recovery}</p>{/if}
{/snippet}

{#snippet resources(worker: Reading, used: Reading | undefined, kind: string)}
  <p class="hint">
    {kind} / offered · {count(used?.slots)} / {count(worker.capacity?.slots)} slots · {count(used?.cpus)} / {count(
      worker.capacity?.cpus
    )} CPU threads
  </p>
  <p class="hint">
    RAM {bytes(used?.host_bytes)} / {bytes(worker.capacity?.host_bytes)} · VRAM {bytes(used?.gpu_bytes)} / {bytes(
      worker.capacity?.gpu_bytes
    )}
  </p>
{/snippet}

<section class="inset stack">
  <div class="between">
    <h3>{control ? 'Worker control' : 'Connection check'}</h3>
    <span class="hint">{stamp(task?.updated)}</span>
  </div>
  {#if data.configured === false}
    <p>No saved pool on this computer. Join one to lend, or add one to use its workers.</p>
    <div class="actions">
      <button class="primary" {disabled} onclick={() => app.form('compute join', directory)}>
        Lend this device
      </button>
      <button {disabled} onclick={() => app.form('compute plotting add-pool', directory)}>
        Use a pool for plotting
      </button>
    </div>
  {:else}
    {#if control}
      <strong class={data.changed ? 'mint' : 'gold'}>
        {data.changed
          ? count(data.changed) + ' acknowledged'
          : 'No change confirmed. Check status before retrying.'}
      </strong>
    {/if}
    {#if data.configured}
      <div class="tight">
        <div class="cluster">
          <b>{data.name || 'This computer'}</b>
          {#if data.can_invite}<span class="tag mint">Pool creator</span>{/if}
          {#if data.defaults?.broker_policy}<span class="tag">
              Enrollment · {data.defaults.broker_policy}
            </span>{/if}
        </div>
        <details>
          <summary>Pool ID and saved settings</summary>
          <div class="tight">
            <p class="hint">Pool ID · <code>{data.pool_id || 'Unreported'}</code></p>
            {#if data.node_id}<p class="hint">This computer’s node ID · <code>{data.node_id}</code></p>{/if}
            {#if data.worker_pool_id}
              <p class="hint">Saved worker pool · <code>{data.worker_pool_id}</code></p>
              <p class="hint">
                Saved mode · {data.worker_lifetime || 'Unreported'}{data.worker_lend_when
                  ? ' · Lend when ' + data.worker_lend_when
                  : ''}
              </p>
            {/if}
          </div>
        </details>
        {#if data.authority_expired}
          <p class="gold">The pool authority expired. Create a new pool and enroll the machines again.</p>
        {:else if data.certificate_expired}
          <p class="gold">Renew the certificate for this computer before reconnecting.</p>
        {/if}
      </div>
    {/if}
    {#if routes || data.errors?.length}
      <div class="banner caution">
        <Icon name="alert" />
        <div class="tight">
          <strong>Some connections couldn’t be checked</strong>
          {#if routes}<p>
              Partial {data.worker_routes_partial && data.broker_routes_partial
                ? 'broker and worker'
                : data.worker_routes_partial
                  ? 'worker'
                  : 'broker'} list. Check a missing address directly.
            </p>{/if}
          {#each data.errors?.slice(0, 3) || [] as error}
            <p>{error.role || 'Connection'} {error.endpoint || ''} · {error.message || 'No response'}</p>
          {/each}
          {#if data.errors?.length > 3}<small>See the full report for all connection errors.</small>{/if}
        </div>
      </div>
    {/if}
    {#if data.discovery}<p class="hint">{data.discovery}</p>{/if}
    {#if !data.brokers?.length && !data.workers?.length}
      <p>
        No live connection was confirmed. Check the broker address, worker service and firewall before
        retrying.
      </p>
    {:else if !control}
      <p class="hint">Only published groups count on disk.</p>
    {/if}
  {/if}
  {#each data.brokers?.slice(0, limit) || [] as broker}
    <hr />
    <div class="tight">
      <span class="eyebrow">Broker · {broker.host || broker.endpoint || 'Address unavailable'}</span>
      {#if broker.host && broker.endpoint}<code>{broker.endpoint}</code>{/if}
      {#if broker.pool_id}<p class="hint">Pool · <code>{broker.pool_id}</code></p>{/if}
      <dl class="facts">
        <div>
          <dt>Registered workers</dt>
          <dd>{count(broker.summary?.workers)}</dd>
        </div>
        <div>
          <dt>Tasks running</dt>
          <dd>{count(broker.summary?.running)}</dd>
        </div>
        <div>
          <dt>Tasks queued</dt>
          <dd>{count(broker.summary?.queued)}</dd>
        </div>
      </dl>
      {#if broker.truncated}<p class="gold">
          Partial list. Increase the row limit when checking this broker.
        </p>{/if}
      {#if broker.workers?.length}
        <details>
          <summary>Registrations · {count(broker.workers.length)}</summary>
          {#each broker.workers.slice(0, limit) as worker}
            <div class="tight">
              <div class="cluster">
                <b>{worker.hardware?.host || 'Worker'}</b><code>
                  {worker.endpoint || 'Address unavailable'}
                </code>{@render availability(worker)}
              </div>
              {@render resources(worker, worker.reserved, 'Reserved here')}
              {#if broker.pool_id && worker.endpoint}
                <div>
                  <button
                    class="small"
                    {disabled}
                    onclick={() =>
                      app.form('compute status', {
                        ...directory,
                        pool: [broker.pool_id],
                        worker: [worker.endpoint],
                      })}
                  >
                    Check return path
                  </button>
                </div>
              {/if}
            </div>
          {/each}
          {#if broker.workers.length > limit}<button class="small" onclick={() => (limit += 8)}>
              More registrations
            </button>{/if}
        </details>
      {/if}
      {#if broker.summary?.workers > 0 && data.workers?.length === 0}
        <p class="gold">
          Registration alone doesn’t confirm a connection. Check the return path from the plotting computer.
        </p>
      {/if}
      <details>
        <summary>Capacity and verified deliveries</summary>
        <div class="tight">
          {#if broker.capacity}
            <p class="hint">
              {count(broker.capacity.ready_workers)} ready · {count(broker.capacity.booked_workers)} booked · {count(
                broker.capacity.held_workers
              )} held · {count(broker.capacity.open_slots)} open slots
            </p>
          {:else}<p class="hint">Complete broker capacity unavailable.</p>{/if}
          {#if broker.validated_deliveries}
            <b>Validated since broker start</b>
            <p>
              {count(broker.validated_deliveries.generation_members)} generation members · {count(
                broker.validated_deliveries.codec_chunks
              )} codec chunks · {bytes(broker.validated_deliveries.payload_bytes)}
            </p>
          {:else}<p class="hint">Validated delivery totals unreported.</p>{/if}
        </div>
      </details>
    </div>
  {/each}
  {#each data.workers?.slice(0, limit) || [] as worker}
    <hr />
    <div class="tight">
      <div class="cluster">
        <span class="eyebrow">
          Worker · {worker.hardware?.host || worker.endpoint || 'Address unavailable'}
        </span>{@render availability(worker)}
      </div>
      {#if worker.hardware?.host && worker.endpoint}<code>{worker.endpoint}</code>{/if}
      {#if worker.hold_reason}<p class="gold">
          {holds[worker.hold_reason] || titleCase(worker.hold_reason)}
        </p>{/if}
      {#if worker.registration_conflict}<p class="gold">
          Stop the previous worker using this identity or wait for its registration to expire.
        </p>{/if}
      <p>
        Connected brokers · {count(worker.healthy_brokers)} of {count(worker.known_brokers)} · {count(
          worker.deferred_brokers
        )} deferred
      </p>
      {#if worker.progress?.failed_tasks > 0}
        <p class="gold">Failed tasks since start · {count(worker.progress.failed_tasks)}</p>
      {/if}
      <details>
        <summary>Worker ID and resource use</summary>
        <div class="tight">
          {#if worker.pool_id}<p class="hint">Pool · <code>{worker.pool_id}</code></p>{/if}
          {#if worker.node_id}<p class="hint">Node ID · <code>{worker.node_id}</code></p>{/if}
          {@render resources(worker, worker.active, 'Active')}
        </div>
      </details>
      {#if worker.progress}
        <details>
          <summary>Sent since worker start · {bytes(worker.progress.payload_bytes)}</summary>
          <dl class="facts">
            <div>
              <dt>CPU members</dt>
              <dd>{count(worker.progress.sent_cpu_members)}</dd>
            </div>
            <div>
              <dt>GPU members</dt>
              <dd>{count(worker.progress.sent_gpu_members)}</dd>
            </div>
            <div>
              <dt>Codec chunks</dt>
              <dd>{count(worker.progress.sent_chunks)}</dd>
            </div>
          </dl>
          <p class="hint">
            In flight · {count(worker.progress.active_members)} members · {count(
              worker.progress.active_chunks
            )} chunks
            {#if !worker.progress.failed_tasks}
              · {count(worker.progress.failed_tasks)} failed tasks since start{/if}
          </p>
        </details>
      {:else if !control}<p class="hint">This worker didn’t report delivery totals.</p>{/if}
      {#if worker.durable_control != null}<small>
          {worker.durable_control
            ? 'Worker controls survive a restart.'
            : 'Worker controls apply only to this process.'}
        </small>{/if}
      {#if worker.node_id && worker.node_id === data.node_id && worker.pool_id && worker.pool_id === data.pool_id && worker.endpoint && task?.id === app.draftTask}
        {const target = $derived({ ...directory, pool: [worker.pool_id], worker: [worker.endpoint] })}
        <div class="actions">
          {#if worker.admission === 'accepting'}
            <button class="small" {disabled} onclick={() => app.form('compute pause', target)}>
              Pause new tasks
            </button>
            <button class="small" {disabled} onclick={() => app.form('compute drain', target)}>
              Drain worker
            </button>
          {:else if worker.hold_reason === 'operator-control'}
            <button class="small" {disabled} onclick={() => app.form('compute resume', target)}>
              Resume worker
            </button>
          {/if}
        </div>
      {/if}
    </div>
  {/each}
  {#if more}<div><button class="small" onclick={() => (limit += 8)}>Show more connections</button></div>{/if}
  <div class="actions">
    <button {disabled} onclick={() => app.form('compute status', directory)}>
      Check a specific connection
    </button>
    {#if data.configured === false}<button {disabled} onclick={() => app.form('compute discover', directory)}>
        Find pools
      </button>
    {:else if data.can_invite}<button {disabled} onclick={() => app.form('compute members', directory)}>
        View members
      </button>{/if}
  </div>
</section>
