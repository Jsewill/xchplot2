<script lang="ts">
  import { app } from './model.svelte';
  import type { Reading } from './bridge';
  import { age, bytes, count, memberTime, open, phaseName, ratio, span, tone } from './format';
  import Icon from './Icon.svelte';
  import TaskList from './TaskList.svelte';
  import Cards from './Cards.svelte';
  import Illustration from './Illustration.svelte';
  import Progress from './Progress.svelte';

  let poolPage = $state('Pools');
  let monitor = $derived(app.selectedMonitor);
  let plotting = $derived(monitor && ['fill', 'plot', 'batch', 'grow'].includes(monitor.command));
  let workers = $derived<Reading[]>(app.reading?.workers || []);
  let total = $derived(
    workers.every((w) => Number.isFinite(w.members))
      ? workers.reduce((sum, w) => sum + w.members, 0)
      : undefined
  );
  let live = $derived(app.freshReading && !app.reading?.stale);
  let tasks = $derived(
    app.snapshot.tasks.filter((t) => t.command.startsWith('compute ') || t.command === 'phone')
  );
  let pending = $derived(tasks.filter((t) => open(t.phase)));
  let lending = $derived(pending.filter((t) => t.command === 'compute join'));
  let phone = $derived(pending.find((t) => t.command === 'phone'));
  let unavailable = $derived(!app.available || app.sending);
  function pools(page: string) {
    app.go('pools');
    poolPage = page;
  }
</script>

{#snippet connections()}
  <button disabled={unavailable} onclick={() => app.run('compute status')}>
    <Icon name="activity" />Check connections
  </button>
{/snippet}

{#snippet requests()}
  <button disabled={unavailable} onclick={() => app.run('compute approve')}>
    <Icon name="shield" />Pending requests
  </button>
{/snippet}

{#if !app.grouped}
  <section class="hero">
    <div class="stack">
      <div class="eyebrow">Volunteer compute</div>
      <h2 class="display">Connect a phone<span class="mint">.</span></h2>
      <p>
        Use this Mac to serve a browser practice page or pair an Android phone with a running pool. Enter the
        broker’s private IPv4 address and port to pair.
      </p>
      <p class="hint">
        Use Linux or Windows to host a compute pool, lend from a computer or review memberships.
      </p>
      <div class="actions">
        {#if phone}<button onclick={() => app.viewTask(phone!.id)}>Open phone session</button>
        {:else}<button class="primary" disabled={unavailable} onclick={() => app.form('phone')}>
            <Icon name="phone" />Connect a phone
          </button>{/if}
      </div>
    </div>
    <div class="art">
      <Illustration name="network" alt="Several machines contributing to a shared farm" />
    </div>
  </section>
{:else if app.page === 'workers'}
  <div class="tabs" role="group" aria-label="Worker view">
    {#each ['Workers', 'Add worker', 'This device'] as tab}
      <button aria-pressed={app.workerTab === tab} onclick={() => (app.workerTab = tab)}>{tab}</button>
    {/each}
  </div>
  {#if app.workerTab !== 'Add worker'}
    {#each lending as task (task.id)}
      <section class="panel stack">
        <div class="between">
          <div class="line">
            <span class="tile gold"><Icon name="desktop" /></span>
            <h2>Lending this computer</h2>
            <span class={'tag ' + tone(task.phase)}>{phaseName[task.phase]}</span>
          </div>
          <div class="actions">
            <button onclick={() => app.viewTask(task.id)}>
              {task.phase === 'review' ? 'Review offer' : 'Worker details'}
            </button>
            {#if task.phase === 'running'}
              <button disabled={unavailable} onclick={() => app.form('compute status')}>
                Check by address
              </button>
              <button class="danger" disabled={unavailable} onclick={() => app.stopDialog(task)}>
                <Icon name="stop" />Stop this session
              </button>
            {/if}
          </div>
        </div>
        {#if task.id === monitor?.id && app.reading}
          <Progress frame={app.reading} compact />
        {:else if task.phase === 'running'}
          <p>Waiting for approval? Match the pool and request IDs in Worker details with the owner.</p>
        {:else if task.phase === 'stopping'}
          <p>Waiting for the worker to finish accepted assignments.</p>
        {/if}
        {#if task.phase === 'running'}
          <p class="hint">
            Closing this window keeps the worker running. Use Stop this session to finish lending.
          </p>
        {/if}
      </section>
    {/each}
  {/if}
  {#if app.workerTab === 'Workers'}
    {#if workers.length && monitor}
      <section class="panel stack">
        <div class="between">
          <div class="tight">
            <div class="cluster">
              <h2>Worker contributions</h2>
              <span class={['tag', { mint: live }]}>
                {live ? 'Live' : 'Last reading'} · {age(app.monitor?.time, app.time)}
              </span>
            </div>
            <p class="hint">
              {monitor.scope ? Object.values(monitor.scope.values).flat()[0] : monitor.title}
            </p>
          </div>
          <button onclick={() => (app.workerTab = 'Add worker')}><Icon name="add" />Add worker</button>
        </div>
        <div class="list">
          {#each workers as worker}
            {const share = $derived(ratio(worker.members, total))}
            <div class="row">
              <span class={['tile', { gold: worker.failures, mint: !worker.failures }]}>
                <Icon name="tower" />
              </span>
              <div class="stretch tight">
                <div class="between">
                  <strong>{worker.name || worker.device || 'Worker'}</strong>
                  <b>
                    {count(worker.members)}
                    {worker.members === 1 ? 'member' : 'members'}{total ? ' · ' + share + '%' : ''}
                  </b>
                </div>
                {#if total}<div class="meter mint" aria-hidden="true">
                    <i style:width={share + '%'}></i>
                  </div>{/if}
                <div class="cluster hint">
                  {#if worker.device && worker.name}<span>{worker.device} ·</span>{/if}
                  <span>{bytes(worker.bytes)} received</span>
                  {#if worker.rate != null}<span>· {memberTime(worker.rate)} s/member</span>{/if}
                  {#if worker.saved > 0}<span>· ~{span(worker.saved)} saved</span>{/if}
                  {#if worker.failures > 0}<b class="gold">
                      · {count(worker.failures)} failed {worker.failures === 1 ? 'assignment' : 'assignments'}
                    </b>{/if}
                </div>
              </div>
            </div>
          {/each}
        </div>
        <p class="hint">
          {total
            ? 'Shares cover members received from the workers shown.'
            : total === 0
              ? 'No members delivered in this reading.'
              : 'Some member counts are missing.'} Only published groups are on disk.
        </p>
      </section>
    {:else if plotting}
      <section class="panel stack">
        <div class="between">
          <h2>Worker contributions</h2>
          <button onclick={() => (app.workerTab = 'Add worker')}><Icon name="add" />Add worker</button>
        </div>
        <p>
          {live
            ? 'This job has yet to report individual worker contributions.'
            : 'No current worker breakdown for this job.'} Check the job for progress and the pool for registrations.
        </p>
        <div class="actions">
          <button onclick={() => app.viewTask(monitor!.id)}>Job details</button>
          {@render connections()}
        </div>
      </section>
    {:else if !lending.length}
      <section class="hero">
        <div class="stack">
          <div class="eyebrow">Volunteer compute</div>
          <h2 class="display">Put spare machines<br />to work<span class="mint">.</span></h2>
          <p>
            Add a computer or phone to help plot. This computer keeps control of the drives and saves the
            plots.
          </p>
          <div class="actions">
            <button class="primary" onclick={() => (app.workerTab = 'Add worker')}>
              <Icon name="add" />Add worker
            </button>
            {@render connections()}
          </div>
        </div>
        <div class="art">
          <Illustration name="network" alt="Several machines contributing to a shared farm" />
        </div>
      </section>
    {/if}
    <div class="actions">
      {#if workers.length || (lending.length && !plotting)}{@render connections()}{/if}
      {#if app.chosen}<button
          disabled={unavailable}
          onclick={() => app.run('status', { ...app.scope(), live: ['yes'] })}
        >
          Check {app.farmName}
        </button>{/if}
      <button class="link" onclick={() => pools('Pools')}>Manage pools <Icon name="arrow" /></button>
      <button class="link" onclick={() => (app.workerTab = 'This device')}>
        Manage lending <Icon name="arrow" />
      </button>
    </div>
  {:else if app.workerTab === 'Add worker'}
    <section class="panel stack">
      <div class="line">
        <span class="tile mint"><Icon name="tower" /></span>
        <h2>Add another computer</h2>
      </div>
      <div class="tight">
        <h3>1. Choose who can join</h3>
        <p>New pools are open by default. On a shared network, require approval before you start.</p>
        <div class="actions">
          <button
            disabled={unavailable}
            onclick={() => app.form('compute create', { 'broker-policy': ['approve'], start: ['no'] })}
          >
            Set up before first fill
          </button>
          <button
            disabled={unavailable}
            onclick={() => app.form('compute configure', { 'broker-policy': ['approve'] })}
          >
            Update existing pool
          </button>
        </div>
      </div>
      <div class="tight">
        <h3>2. Start a fill on the computer with the drives</h3>
        <p>A fill can start a pool automatically. Check connections for the pool ID and address.</p>
        <div class="actions">
          <button class="primary" disabled={unavailable} onclick={() => app.fill()}>Fill my farm</button>
          {@render connections()}
        </div>
      </div>
      <div class="tight">
        <h3>3. Join from the spare computer</h3>
        <p>
          Open <b>Workers → Lend this device</b> there. Match the pool ID and choose limits. Approve any request
          on the pool owner’s computer.
        </p>
        <div class="actions">
          {@render requests()}<button class="link" onclick={() => pools('Membership')}>
            Manage membership
          </button>
        </div>
      </div>
    </section>
    <section class="panel stack">
      <div class="between">
        <div class="line">
          <span class="tile gold"><Icon name="phone" /></span>
          <h2>Use a phone instead</h2>
        </div>
        {#if phone}<button onclick={() => app.viewTask(phone!.id)}>Open phone session</button>
        {:else}<button disabled={unavailable} onclick={() => app.form('phone')}>Connect a phone</button>{/if}
      </div>
      <p>
        Use the same trusted Wi-Fi. Enter the pool’s private IPv4 address and port to lend, or leave them
        blank to practice. Phones always need approval to lend.
      </p>
    </section>
    <details class="panel">
      <summary>Private invitations and connection problems</summary>
      <div class="tight">
        <p>
          For an invitation-only pool, send each worker its own private file. If the pool is missing, enter
          the broker address and port on the worker. The plotting computer must also be able to reach the
          worker.
        </p>
        <div class="actions">
          <button disabled={unavailable} onclick={() => app.form('compute invite')}>
            Private invitation
          </button>
          <button disabled={unavailable} onclick={() => app.form('compute firewall')}>Check ports</button>
        </div>
      </div>
    </details>
    <p class="hint">Workers cannot control a farm. For remote access, use My farms → Connect to a farm.</p>
  {:else}
    {#if !lending.length}
      <section class="panel stack">
        <div class="line">
          <span class="tile mint"><Icon name="desktop" /></span>
          <h2>Lend this computer</h2>
        </div>
        <p>
          Choose one pool and how much CPU, GPU and memory to share. You can also use an invitation or a pool
          address.
        </p>
        <div class="actions">
          <button class="primary" disabled={unavailable} onclick={() => app.form('compute join')}>
            <Icon name="sliders" />Choose limits &amp; join
          </button>
          {@render connections()}
        </div>
        <p class="hint">Closing the window keeps the worker running. You can stop it here.</p>
      </section>
    {/if}
    <details class="panel" open={lending.length > 0}>
      <summary>Pause, drain or resume a worker</summary>
      <div class="stack">
        <p>Pausing or draining lets accepted work finish. Resume clears either hold.</p>
        <Cards actions={['compute pause', 'compute drain', 'compute resume']} />
      </div>
    </details>
    <details class="panel">
      <summary>Lend at login or stop automatic lending</summary>
      <div class="stack">
        <p>Stop lending disables automatic reconnection and keeps your membership.</p>
        <div class="actions">
          <button disabled={unavailable} onclick={() => app.form('compute join', { background: ['yes'] })}>
            Lend at login
          </button>
          <button disabled={unavailable} onclick={() => app.form('compute leave')}>Stop lending</button>
          <button onclick={() => pools('Services')}>Manage services</button>
        </div>
      </div>
    </details>
    <details class="panel">
      <summary>Device limits and network settings</summary>
      <div class="stack">
        <p>Idle lending waits for low activity. If the worker can’t measure usage, it pauses new work.</p>
        <Cards actions={['compute configure', 'compute firewall']} />
      </div>
    </details>
  {/if}
{:else}
  <div class="tabs" role="group" aria-label="Pool settings">
    {#each ['Pools', 'Membership', 'Services'] as tab}
      <button aria-pressed={poolPage === tab} onclick={() => (poolPage = tab)}>{tab}</button>
    {/each}
  </div>
  {#if poolPage === 'Pools'}
    <section class="panel stack">
      <div class="line">
        <span class="tile mint"><Icon name="pools" /></span>
        <h2>Use a pool’s workers</h2>
      </div>
      <p>Add a pool on the computer with the drives. A running fill can pick up its workers automatically.</p>
      <div class="actions">
        <button class="primary" disabled={unavailable} onclick={() => app.form('compute plotting add-pool')}>
          Add a pool
        </button>
        {@render connections()}
      </div>
    </section>
    <details class="panel">
      <summary>Find, check or remove a pool</summary>
      <div class="stack">
        <p>Removing a pool lets accepted work finish and keeps your membership.</p>
        <Cards actions={['compute discover', 'compute status', 'compute plotting remove-pool']} />
      </div>
    </details>
    <details class="panel">
      <summary>Host a pool or change its settings</summary>
      <div class="stack">
        <p>New pools are open by default. On a shared network, require approval before inviting workers.</p>
        <Cards actions={['compute create', 'compute configure', 'compute broker', 'compute firewall']} />
        <div><button onclick={() => pools('Membership')}>Review memberships</button></div>
      </div>
    </details>
  {:else if poolPage === 'Membership'}
    <section class="panel stack">
      <h2>Who can lend</h2>
      <p>
        Match the request ID or code on the joining device before approving it. A private invitation admits
        one machine.
      </p>
      <div class="actions">
        {@render requests()}
        <button disabled={unavailable} onclick={() => app.run('compute members')}>View members</button>
        <button disabled={unavailable} onclick={() => app.form('compute invite')}>Private invitation</button>
      </div>
    </section>
    <details class="panel">
      <summary>Review requests by ID or code</summary>
      <Cards actions={['compute approve', 'compute deny']} />
    </details>
    <details class="panel">
      <summary>Manage members or revoke access</summary>
      <div class="stack">
        <p>
          Confirm the node ID on the pool creator’s computer before revoking it. Offline members learn of
          changes when they reconnect or import a signed policy.
        </p>
        <Cards actions={['compute members', 'compute revoke']} />
      </div>
    </details>
    <details class="panel">
      <summary>Share a signed policy</summary>
      <div class="stack">
        <p>
          The stricter policy applies when a device joins. Changes affect new admissions. Existing members
          keep access until revoked.
        </p>
        <Cards actions={['compute policy-export', 'compute policy-import']} />
      </div>
    </details>
    <details class="panel">
      <summary>Renew a certificate</summary>
      <div class="stack">
        <p>
          Request renewal from the original device. The pool creator signs the request. Import the replacement
          on the original device and restart its services to keep its node ID.
        </p>
        <Cards actions={['compute renew-request', 'compute renew-sign', 'compute renew-import']} />
      </div>
    </details>
  {:else}
    <section class="panel stack">
      <h2>Run at login</h2>
      <p>
        Preview the worker service, or choose broker to host a pool. Installing starts the service and enables
        it at login.
      </p>
      <div class="actions">
        <button class="primary" disabled={unavailable} onclick={() => app.form('compute service print')}>
          Preview service
        </button>
        <button disabled={unavailable} onclick={() => app.form('compute service install')}>
          Install service
        </button>
        <button disabled={unavailable} onclick={() => app.form('compute service status')}>
          Check service
        </button>
      </div>
    </section>
    <details class="panel">
      <summary>Start, stop, restart or remove a service</summary>
      <div class="stack">
        <p>
          To finish accepted work, drain the worker and wait for Drained before stopping it. After restarting,
          resume the worker.
        </p>
        <div class="actions">
          <button
            onclick={() => {
              app.workerTab = 'This device';
              app.go('workers');
            }}
          >
            Worker controls
          </button>
          {@render connections()}
        </div>
        <Cards
          actions={[
            'compute service start',
            'compute service stop',
            'compute service restart',
            'compute service remove',
          ]}
        />
      </div>
    </details>
  {/if}
{/if}
{#if tasks.length}
  <details class="panel" open={pending.length > 0}>
    <summary>Pool activity · {pending.length} open</summary>
    <TaskList {tasks} limit={6} />
  </details>
{/if}
