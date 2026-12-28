<script lang="ts">
  import { app } from './model.svelte';
  import type { Reading } from './bridge';
  import {
    age,
    bytes,
    count,
    memberTime,
    nameOf,
    phaseName,
    ratio,
    span,
    stamp,
    titleCase,
    tone,
  } from './format';
  import Icon from './Icon.svelte';
  import Progress from './Progress.svelte';
  import Readings from './Readings.svelte';
  import Chart from './Chart.svelte';
  import SharedMap from './SharedMap.svelte';
  import Illustration from './Illustration.svelte';

  let access = $derived(app.snapshot.access);
  let selected = $derived(app.peers.find((p) => p.id === app.remoteId));
  let live = $derived(app.remoteView);
  let summary = $derived(live?.summary);
  let offline = $derived(app.problems[app.remoteId]);
  let fresh = $derived(!offline && live?.fresh === true);
  let showPace = $state(false);
  function farmState(view?: Reading) {
    if (!view) return 'Connecting';
    if (view.ended) return 'Access ended';
    if (view.pending) return 'Approval pending';
    if (view.prepared) return titleCase(view.phase || 'unknown');
    if (!view.fresh) return 'Last reading';
    if (view.summary?.attention) return 'Needs attention';
    if (view.summary?.pending) return 'Pending checkpoint';
    return titleCase(view.summary?.state || 'unknown');
  }
  const name = (values: Record<string, string[]>) =>
    nameOf((values.job || values.manifest || values['from-plan'])?.[0]);
</script>

{#if app.page === 'connect' && app.features.local && app.grouped}
  <section class="panel stack">
    <div class="between">
      <div class="line">
        <span class="tile mint"><Icon name="lock" size={22} /></span>
        <div>
          <h2>{access.online ? access.name : 'Remote access is off'}</h2>
          <p class="hint">{access.online ? access.origin : 'No devices are paired with this controller.'}</p>
        </div>
      </div>
      {#if access.online}
        <button class="danger" onclick={() => app.manage({ kind: 'private' })}>Stop sharing</button>
      {/if}
    </div>
    {#if access.online}
      <p>
        {access.web ? 'Apps and trusted browsers' : 'Paired apps only'} · {access.prepared
          ? 'One reviewed start'
          : 'Progress for one saved job'}. New requests require approval. Turning access off removes all
        remote grants and leaves jobs running.
      </p>
      <div class="actions">
        <button class="primary" onclick={() => app.share(access.scope, access.prepared)}>
          <Icon name="connect" />Invite another device
        </button>
      </div>
      <div class="list">
        {#each access.devices || [] as device (device.id)}
          <div class="row device">
            <span class={'tile ' + (device.approved ? 'mint' : 'gold')}><Icon name="phone" /></span>
            <div class="stretch">
              <strong>{device.name}</strong><small class="mono">{device.id}</small>
              <small>
                {titleCase(device.role)} · {device.approved ? 'Approved' : 'Waiting for approval'} · Until {stamp(
                  device.expires
                )}
              </small>
            </div>
            <button
              aria-label={(device.approved ? 'Revoke access for ' : 'Review access for ') + device.name}
              onclick={() => {
                app.focusItem = device;
                app.show(device.approved ? 'remove' : 'access');
              }}
            >
              {device.approved ? 'Revoke' : 'Review'}
            </button>
          </div>
        {:else}<p class="hint">
            No devices paired. Create an invitation and check the matching ID here.
          </p>{/each}
      </div>
    {:else}
      <p>
        {#if app.selected && app.current?.sample}Invite a viewer or operator to <b>{app.farmName}</b>. You
          approve each device.
        {:else}Open the saved job you want to share. You approve each device and its role.{/if}
      </p>
      <div class="actions">
        {#if app.selected && app.current?.sample}<button class="primary" onclick={() => app.share()}>
            Connect another device
          </button>{/if}
        <button class={{ primary: !app.current?.sample }} onclick={() => app.openJob()}>
          <Icon name="folder" />Open job
        </button>
      </div>
      <p class="hint">Lending compute grants no farm access.</p>
    {/if}
  </section>
{:else if app.page === 'farms' || !selected}
  {#if app.features.local && !app.grouped}
    <section class="panel between">
      <div class="tight">
        <h2>This Mac</h2>
        <p class="hint">Use local plotting tools or connect to a farm through its owner’s invitation.</p>
      </div>
      <button onclick={() => app.selectFarm('')}>Local overview <Icon name="arrow" size={16} /></button>
    </section>
  {:else if app.features.local}
    <section class="panel stack">
      <div class="between">
        <h2 class="line"><span class="tile mint"><Icon name="desktop" /></span>This computer</h2>
        <div class="actions">
          <button class="link" onclick={() => app.selectFarm(app.selected)}>Overview</button>
          <button
            class="small"
            onclick={() => {
              app.remoteId = '';
              app.openJob();
            }}
          >
            <Icon name="folder" size={16} />Open job
          </button>
        </div>
      </div>
      <div class="list">
        {#each app.snapshot.farms as farm (farm.id)}
          <div class="row">
            <button class="bare stretch identity" onclick={() => app.selectFarm(farm.id)}>
              <span class="tight">
                <b>{name(farm.locator.values)}</b><small>
                  {count(farm.summary.files)} groups · {farm.summary.replot
                    ? count(farm.summary.retired) + ' retired'
                    : bytes(farm.summary.bytes)} · {age(farm.seen, app.time)}
                </small>
              </span>
            </button>
            <span class={['tag', { gold: farm.summary.attention }]}>
              {farm.fresh && !app.unavailable ? titleCase(farm.summary.state || 'unknown') : 'Last known'}
            </span>
            <button
              class="small flat"
              aria-label={'Forget ' + name(farm.locator.values)}
              onclick={() => {
                app.remoteId = '';
                app.focusItem = { id: farm.id, name: name(farm.locator.values), owner: true };
                app.show('remove');
              }}
            >
              <Icon name="close" />
            </button>
          </div>
        {:else}
          <p>Open a folder where you started a fill to follow it here.</p>
        {/each}
      </div>
      <div class="between">
        <button
          onclick={() => {
            app.remoteId = '';
            if (access.online || !app.current?.sample) app.go('connect');
            else app.share();
          }}
        >
          <Icon name="connect" />{access.online ? 'Manage paired devices' : 'Connect another device'}
        </button>
        <span class="hint">{access.online ? access.name + ' · Sharing is on' : 'Remote access is off'}</span>
      </div>
    </section>
  {/if}
  {#if app.peers.length}
    <h2>Connected farms</h2>
    <section class="tiles">
      {#each app.peers as device (device.id)}
        {const view = $derived(app.live[device.id])}
        {const problem = $derived(app.problems[device.id])}
        <div class="panel stack peer">
          <div class="tight">
            <div class="between">
              <h3>{view?.name || device.name}</h3>
              <span
                class={[
                  'tag',
                  {
                    hot: problem,
                    gold: !problem && (view?.pending || view?.summary?.attention || view?.summary?.pending),
                    mint: !problem && view?.fresh && !view?.summary?.attention && !view?.summary?.pending,
                  },
                ]}
              >
                {problem ? 'Offline' : farmState(view)}
              </span>
            </div>
            <p class="hint">{titleCase(view?.role || device.role || 'unknown')} · {device.origin}</p>
            {#if view?.seen}<small>Updated {age(view.seen, app.time)}</small>{/if}
          </div>
          {#if view?.summary}
            <dl class="facts">
              <div>
                <dt>{view.summary.replot ? 'Replacements' : 'Groups published'}</dt>
                <dd>
                  {count(view.summary.files)}{view.summary.groups ? ' / ' + count(view.summary.groups) : ''}
                </dd>
              </div>
              <div>
                <dt>{view.summary.replot ? 'Originals retired' : 'Space used'}</dt>
                <dd>{view.summary.replot ? count(view.summary.retired) : bytes(view.summary.bytes)}</dd>
              </div>
              {#if view.summary.replot}
                <div>
                  <dt>Awaiting confirmation</dt>
                  <dd>{count(view.summary.awaiting)}</dd>
                </div>
              {:else}
                <div>
                  <dt>Members on disk</dt>
                  <dd>{count(view.summary.members)}</dd>
                </div>
                <div>
                  <dt>Time left</dt>
                  <dd>{span(view.summary.secondsLeft)}</dd>
                </div>
              {/if}
            </dl>
          {/if}
          {#if problem}<p class="gold">
              {view?.summary ? 'Showing the last confirmed readings. ' : ''}Reconnecting automatically.
            </p>
          {:else if view?.ended}<p class="hint">Ask the owner for a new invitation to reconnect.</p>
          {:else if view?.pending}<p class="hint">
              Open the request to match its ID on the owner’s computer.
            </p>
          {:else if view?.summary?.attention}<p class="gold">
              Check {view.summary.missing === 1
                ? 'the unavailable drive'
                : view.summary.missing
                  ? count(view.summary.missing) + ' unavailable drives'
                  : 'the job'} on the owner’s computer.
            </p>{/if}
          <div class="between">
            <button
              aria-label={(view?.pending ? 'Open request for ' : 'Open farm ') + device.name}
              onclick={() => app.selectRemote(device.id)}
            >
              {view?.pending ? 'Open request' : 'Open farm'}
              <Icon name="arrow" size={16} />
            </button>
            <button
              class="flat"
              aria-label={'Forget ' + device.name}
              onclick={() => {
                app.focusItem = device;
                app.show('remove');
              }}
            >
              Forget
            </button>
          </div>
        </div>
      {/each}
    </section>
  {:else}
    <section class="hero">
      <div class="stack">
        <span class="eyebrow">Remote farms</span>
        <h2 class="display">Check your farm from here<span class="accent">.</span></h2>
        <p>On the farm computer, open a job and choose <b>My farms → Connect another device</b>.</p>
        <p>
          Here, choose <b>Connect to a farm</b> and {app.features.scanner ? 'scan the code or ' : ''}paste the
          invitation. Match the request ID before approval.
        </p>
        <span class="cluster hint"><Icon name="lock" size={16} />Lending compute grants no farm access.</span>
      </div>
      <div class="art"><Illustration name="farm" alt="Several machines helping one farm" /></div>
    </section>
  {/if}
{:else}
  <section class="hero remote">
    <div class="stack">
      <div class="between">
        <h2>{live?.name || selected.name}</h2>
        <span class="tag">{titleCase(live?.role || selected.role || 'unknown')}</span>
      </div>
      {#if app.checkingControl}
        <div class="banner caution" role="status">
          <Icon name="clock" />
          <div>
            <strong>Checking your last request</strong>
            <p>
              The reply was interrupted. Changes will be available again when the farm confirms what happened.
            </p>
          </div>
        </div>
      {/if}
      {#if offline}<div class="banner error" role="status">
          <Icon name="alert" />
          <div>
            <strong>{summary ? 'Offline · Last confirmed readings' : 'Offline'}</strong>
            <p>{offline} Retrying automatically.</p>
          </div>
        </div>
      {:else if !live}<p class="line" role="status"><span class="wait"></span>Contacting the farm…</p>
      {:else if live.ended}
        <div class="banner caution" role="status">
          <Icon name="shield" />
          <div>
            <strong>Access ended</strong>
            <p>
              This invitation expired or the owner removed this device. The farm continues running. Ask for a
              new invitation to reconnect.
            </p>
          </div>
        </div>
        <div>
          <button
            onclick={() => {
              app.link = '';
              app.show('pair');
            }}
          >
            Use a new invitation
          </button>
        </div>
      {:else if live.pending}
        <div class="tight" role="status">
          <h3 class="display">Match this request<span class="mint">.</span></h3>
          <span class="inset mono match">{selected.device}</span>
          <p>
            On the owner’s computer, open My farms → Manage paired devices. Approve only the matching ID and
            role.
          </p>
        </div>
      {:else if live.prepared}
        <h3 class="display">Approved fill</h3>
        <p>{phaseName[live.phase] || farmState(live)} · {age(live.seen, app.time)}</p>
        {#if live.canStart}<button
            class="primary"
            disabled={app.sending || app.checkingControl}
            onclick={() => app.changeRemote('start')}
          >
            Start approved fill
          </button>{/if}
      {/if}
      {#if summary}
        <div class="between">
          <span
            class={'tag ' +
              (!fresh ? 'muted' : summary.attention || summary.pending ? 'gold' : tone(summary.state))}
          >
            {fresh ? farmState(live) : 'Last reading · ' + titleCase(summary.state || 'unknown')}
          </span>
          <small>{age(live?.seen, app.time)}</small>
        </div>
        <div class="tight">
          <span class="label">{summary.replot ? 'Replacement groups' : 'Published groups'}</span>
          <strong class="display">
            {count(summary.files)}{summary.groups ? ' / ' + count(summary.groups) : ''}
          </strong>
          {#if summary.groups}
            <div class="meter mint bars" aria-hidden="true">
              <i style:width={ratio(summary.files, summary.groups) + '%'}></i>
            </div>
          {/if}
          <p>
            {summary.replot
              ? count(summary.retired) +
                ' originals retired · ' +
                count(summary.awaiting) +
                ' awaiting confirmation'
              : count(summary.members) + ' members · ' + bytes(summary.bytes)} · {count(summary.drives)}
            {summary.drives === 1 ? 'drive' : 'drives'}
          </p>
        </div>
        {#if !summary.replot && (summary.secondsPerMember != null || summary.secondsLeft != null)}
          <dl class="facts">
            {#if summary.secondsPerMember != null}<div>
                <dt>Seconds per member</dt>
                <dd>{memberTime(summary.secondsPerMember)}</dd>
              </div>{/if}
            {#if summary.secondsLeft != null}<div>
                <dt>Estimated time left</dt>
                <dd>{span(summary.secondsLeft)}</dd>
              </div>{/if}
          </dl>
        {/if}
      {/if}
    </div>
    {#if summary}
      {#key selected.id}<SharedMap {summary} progress={live?.progress} {fresh} />{/key}
    {:else}
      <div class="art"><Illustration name="farm" alt="Illustrated plotting network" /></div>
    {/if}
  </section>
  {#if summary}
    <section class="stack">
      <div class="panel stack remote-status">
        <h2 class={{ gold: summary.attention }}>{summary.attention ? 'Needs attention' : 'Farm status'}</h2>
        <dl class="facts">
          {#if !summary.replot}<div>
              <dt>Remaining allowance</dt>
              <dd>{bytes(summary.remaining)}</dd>
            </div>{/if}
          <div>
            <dt>Unavailable drives</dt>
            <dd>{count(summary.missing)}</dd>
          </div>
          <div>
            <dt>Control</dt>
            <dd>{summary.pending ? 'Pending checkpoint' : titleCase(summary.control || 'unknown')}</dd>
          </div>
        </dl>
        {#if summary.attention}<p class="gold">
            Check the owner’s computer for drive and recovery details.
          </p>{/if}
        {#if live?.lastChange}<p class="hint">
            Last change · {live.lastChange.command} · {phaseName[live.lastChange.phase] ||
              live.lastChange.phase} · {age(live.lastChange.time, app.time)}
          </p>{/if}
        {#if fresh && !summary.replot && live?.canControl}<div class="actions">
            {#each ['pause', 'drain', 'resume'] as action}
              <button
                disabled={summary.pending || app.sending || app.checkingControl}
                onclick={() => app.changeRemote(action)}
              >
                {titleCase(action)}
              </button>
            {/each}
          </div>{:else}
          <p class="hint">
            {live?.role === 'viewer'
              ? 'Viewing only. The farm owner can approve operator access separately.'
              : 'Changes need a fresh reading from an ordinary job. Replots stay on the owner’s computer.'}
          </p>
        {/if}
      </div>
      {#if !summary.replot}
        <details bind:open={showPace}>
          <summary>Plotting pace over time</summary>
          {#if showPace}<Chart data={live?.history || []} />{/if}
        </details>
      {/if}
    </section>
  {/if}
  {#if live?.progress}
    <Progress frame={live.progress} compact remote />
    {#if live.progress.resources?.length}
      <details>
        <summary>Resource readings · {age(live.progress.time, app.time)}</summary>
        <Readings series={live.progress.resources} privateNames={false} />
      </details>
    {/if}
  {/if}
  <div class="between">
    <span class="hint">
      Paired with {selected.origin}{live?.until ? ' · Until ' + stamp(live.until) : ''}
    </span>
    <button
      class="flat"
      onclick={() => {
        app.focusItem = selected;
        app.show('remove');
      }}
    >
      Forget this connection
    </button>
  </div>
{/if}

<style>
  .identity {
    justify-content: start;
    text-align: left;
  }
  .identity small {
    font-weight: 400;
  }
  .match {
    font-size: clamp(1.12rem, 5vw, 1.6rem);
    letter-spacing: 0.05em;
    color: var(--mint);
    user-select: text;
  }
  .peer {
    display: flex;
    flex-direction: column;
  }
  .peer > .between:last-child {
    margin-top: auto;
  }
  .peer .facts,
  .remote .facts,
  .remote-status .facts {
    grid-template-columns: repeat(auto-fit, minmax(min(103px, 100%), 1fr));
    gap: 12px;
  }
  @media (max-width: 690px) {
    .remote .art {
      display: none;
    }
  }
  @media (max-width: 490px) {
    .device .tile {
      display: none;
    }
    .remote-status .actions button {
      flex: 1;
      padding-inline: 10px;
    }
  }
</style>
