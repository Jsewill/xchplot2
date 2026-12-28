<script lang="ts">
  import { app } from './model.svelte';
  import { scan, cancelScan, selectPath, qr } from './bridge';
  import { onDestroy } from 'svelte';
  import { age, count, titleCase, stamp } from './format';
  import Icon from './Icon.svelte';
  import ConnectionHelp from './ConnectionHelp.svelte';
  import PrivateRoute from './PrivateRoute.svelte';

  let role = $state('viewer');
  let name = $state('');
  let title = $state(app.prepared ? 'New fill' : app.farmName === 'This computer' ? 'My farm' : app.farmName);
  let address = $state(app.snapshot.access.suggested || '127.0.0.1:18462');
  let showDownload = $state(false);
  const version = app.features.version;
  const apk = `https://github.com/Jsewill/xchplot2/releases/download/v${version}/xchplot2-${version}-android-arm64.apk`;
  function chooseAddress(ip: string) {
    const port = address.match(/:(\d+)$/)?.[1] || '18462';
    address = (ip || access.suggested?.split(':')[0] || '127.0.0.1') + ':' + port;
  }
  let web = $state(false);
  let certificate = $state('');
  let key = $state('');
  let item = $derived(app.focusItem);
  let access = $derived(app.snapshot.access);
  let invitation = $derived(app.invitation);
  let farm = $derived(app.remoteView);
  let canSubmit = $derived(
    item.id === app.remoteId &&
      !app.checkingControl &&
      !app.problems[item.id] &&
      item.revision &&
      item.revision === farm?.scope &&
      (item.action === 'start' ? farm?.canStart : farm?.canControl && farm.fresh && !farm.summary?.pending)
  );
  // Keep manual input local. Receiving a link by QR or URL hides its contents.
  let typedLink = $state('');
  let scanning = $state(false);
  let closed = false;
  let generation = 0;
  async function readCode() {
    if (scanning) return;
    app.alert = '';
    const attempt = ++generation;
    const active = () => !closed && scanning && generation === attempt;
    scanning = true;
    document.documentElement.classList.add('scanning');
    try {
      const link = await scan(active);
      if (active()) app.link = link;
    } catch {
      if (active())
        app.alert =
          'Could not scan the code. Allow camera access or paste the invitation from the farm owner.';
    } finally {
      if (active()) {
        scanning = false;
        document.documentElement.classList.remove('scanning');
      }
    }
  }
  function cancel() {
    if (!scanning) return;
    scanning = false;
    document.documentElement.classList.remove('scanning');
    void cancelScan().catch(() => {});
  }
  onDestroy(() => {
    closed = true;
    cancel();
  });
  function share(e: SubmitEvent) {
    e.preventDefault();
    void app.manage({
      kind: 'share',
      config: {
        name: title,
        id: app.shareJob,
        address,
        prepared: app.prepared,
        web,
        ...(web ? { certificate, key } : {}),
      },
    });
  }
  async function pick(target: 'certificate' | 'key') {
    try {
      const [path] = await selectPath('file');
      if (path && target === 'certificate') certificate = path;
      if (path && target === 'key') key = path;
    } catch (e) {
      app.alert = String(e);
    }
  }
  async function copy() {
    try {
      await navigator.clipboard.writeText(invitation!.link);
      app.message('Invitation copied. Share it privately.');
    } catch {
      app.alert = 'Select and copy the complete invitation below.';
    }
  }
</script>

{#if app.sheet === 'pair'}
  <form
    class="stack"
    onsubmit={(e) => {
      e.preventDefault();
      app.pair(app.link || typedLink, name, role);
    }}
  >
    {#if app.link}
      <div class="between inset">
        <span class="line"><Icon name="lock" />Private invitation received</span>
        <button
          type="button"
          class="link"
          onclick={() => {
            typedLink = app.link;
            app.link = '';
          }}>Review or change</button
        >
      </div>
    {:else}
      {#if app.features.scanner}
        <button type="button" disabled={app.sending || scanning} onclick={readCode}>
          <Icon name="grid" />Scan QR code
        </button>
        {#if scanning}
          <div class="scanner">
            <p>Point the camera at the farm invitation.</p>
            <button type="button" onclick={cancel}>Cancel scan</button>
          </div>
        {/if}
      {/if}
      <div class="tight">
        <label for="invitation">Farm invitation</label>
        <textarea
          id="invitation"
          required
          spellcheck="false"
          autocapitalize="none"
          autocorrect="off"
          autocomplete="off"
          bind:value={typedLink}
          placeholder="Paste the complete HTTPS invitation"></textarea>
        <details>
          <summary>Where do I get an invitation?</summary>
          <p>
            On the owner’s computer, open the saved job and choose <b>My farms → Connect another device</b>.
            The invitation expires in five minutes.
          </p>
        </details>
      </div>
    {/if}
    <p class="hint">Use only an invitation sent directly by the farm owner.</p>
    <div class="tight">
      <label for="name">Name this device</label>
      <input
        id="name"
        required
        maxlength="52"
        aria-describedby="name-hint"
        bind:value={name}
        placeholder="e.g. Kitchen tablet"
      />
      <small id="name-hint">Match the request ID with the owner before approval.</small>
    </div>
    <div class="tight" role="radiogroup" aria-labelledby="access-role">
      <strong id="access-role">Request access</strong>
      <label class="check inset">
        <input type="radio" name="access" value="viewer" bind:group={role} /><span>
          Viewer<small>See progress and alerts. No changes.</small>
        </span>
      </label>
      <label class="check inset">
        <input type="radio" name="access" value="operator" bind:group={role} /><span>
          Operator<small>
            Also pause, drain or resume approved work, or start one prepared fill. No deletion, payments or
            credentials.
          </small>
        </span>
      </label>
    </div>
    <footer class="form-foot">
      <button class="primary" disabled={app.sending || scanning}>Request access <Icon name="arrow" /></button>
    </footer>
  </form>
{:else if app.sheet === 'share'}
  {#if access.online}
    {#if invitation && invitation.expires > app.time && access.canInvite}
      <div class="grid">
        {#if invitation.qr}<img
            class="qr"
            alt="Scan in the xchplot2 app to request access to this farm"
            src={invitation.qr}
          />{/if}
        <div class="stack">
          <h3>Invite to {access.name}</h3>
          <p>
            In the xchplot2 app, choose <b>Connect to a farm</b>. Scan this code or paste the link. Match the
            request ID before approving.
          </p>
          <p class="hint">Private link · One request · Expires {stamp(invitation.expires)}</p>
          <button onclick={copy}><Icon name="copy" />Copy invitation</button>
        </div>
      </div>
      <details>
        <summary>Show private invitation</summary><textarea
          aria-label="Private invitation"
          readonly
          value={invitation.link}></textarea>
      </details>
    {:else}
      <p>Sharing <strong>{access.name}</strong>. Approve only a request ID that matches the other device.</p>
      <button onclick={() => app.manage({ kind: 'invite' })}>
        <Icon name="key" />New five-minute invitation
      </button>
    {/if}
    <ConnectionHelp listener={access.origin.replace('https://', '')} />
    {#each (access.devices || []).filter((d: { approved: boolean }) => !d.approved) as device}
      <div class="row">
        <span class="tile gold"><Icon name="phone" /></span>
        <div class="stretch"><b>{device.name}</b><small>{device.role} · {device.id}</small></div>
        <button
          aria-label={'Review access for ' + device.name}
          onclick={() => {
            app.focusItem = device;
            app.show('access');
          }}
        >
          Review
        </button>
      </div>
    {/each}
    <footer class="form-foot">
      <button onclick={() => app.go('connect')}>Manage devices</button><button
        class="primary"
        onclick={() => app.close()}
      >
        Done
      </button>
    </footer>
  {:else}
    <form class="stack" onsubmit={share}>
      <div class="banner">
        <Icon name="lock" />
        <div>
          <strong>{app.prepared ? 'One new fill' : 'One saved job'} · Owner approval required</strong>
          <p>
            {app.prepared
              ? 'An approved operator can start the reviewed fill once.'
              : 'Viewers see progress. Operators can also pause, drain or resume this fill.'}
            Compute workers get no access.
          </p>
        </div>
      </div>
      {#if /^\d+\.\d+\.\d+$/.test(version)}
        <details ontoggle={(e) => (showDownload = e.currentTarget.open)}>
          <summary>Need the Android app?</summary>
          {#if showDownload}
            <div class="grid">
              {#await qr(apk) then code}
                <img class="qr" alt="Download the Android farm app from GitHub" src={code} />
              {:catch}
                <p>Open the xchplot2 release on GitHub and choose the Android app.</p>
              {/await}
              <div class="stack">
                <strong>xchplot2 {version} · Android · Arm64</strong>
                <p>
                  Scan with your phone’s camera to get the farm app from GitHub. This code grants no access.
                </p>
                <p>
                  After installing, choose <b>Connect to a farm</b>. Create the invitation below, then scan it
                  in the app.
                </p>
                <small>
                  To lend processing power instead, choose Workers → Add worker → Connect a phone.
                </small>
              </div>
            </div>
          {/if}
        </details>
      {/if}
      <div class="tight">
        <label for="farm-title">Farm name on the other device</label><input
          id="farm-title"
          maxlength="50"
          bind:value={title}
          required
        />
      </div>
      <PrivateRoute selected={address.split(':')[0]} choose={chooseAddress} />
      <div class="tight">
        <label for="local-address">This computer’s private address and port</label>
        <input id="local-address" bind:value={address} required />
        <small>
          Use the same trusted LAN or private VPN on both devices. Closing the window keeps sharing active.
          {#if address.startsWith('127.') || address.startsWith('[::1]')}<strong>
              This address only works on this computer.
            </strong>{/if}
        </small>
      </div>
      {#if access.canWeb}
        <label class="check">
          <input type="checkbox" bind:checked={web} /><span>
            Also allow web browsers<small>
              Requires a certificate the browser trusts for this IP address.
            </small>
          </span>
        </label>
        {#if web}
          <div class="tight">
            <label for="cert">Certificate chain (PEM)</label>
            <div class="line">
              <input id="cert" bind:value={certificate} required /><button
                type="button"
                onclick={() => pick('certificate')}
              >
                Browse
              </button>
            </div>
          </div>
          <div class="tight">
            <label for="key">TLS key file (PEM)</label>
            <div class="line">
              <input id="key" bind:value={key} required /><button type="button" onclick={() => pick('key')}>
                Browse
              </button>
            </div>
          </div>
        {/if}
      {/if}
      <footer class="form-foot">
        <button class="primary" disabled={app.sending}>Create invitation <Icon name="arrow" /></button>
      </footer>
    </form>
  {/if}
{:else if app.sheet === 'access'}
  <div class="inset tight">
    <span class="eyebrow">{access.name}</span>
    <h3>{item.name}</h3>
    <p>Requested role · {titleCase(item.role)}</p>
    <strong class="mono code">{item.id}</strong>
    <p>Match this code on the device. Decline anything unexpected.</p>
  </div>
  <p class="hint">
    Viewers see progress only.
    {#if item.role === 'operator'}
      {access.prepared
        ? 'An operator can also start your prepared fill once.'
        : 'An operator can also pause, drain or resume this fill.'}
    {/if}
    Access ends when you revoke it, turn off sharing or restart the controller.
  </p>
  <footer class="form-foot">
    <button class="flat" onclick={() => app.manage({ kind: 'revoke', id: item.id })}>Decline</button>
    <button class="primary" onclick={() => app.manage({ kind: 'approve', id: item.id })}>
      Allow viewing
    </button>
    {#if item.role === 'operator'}<button
        onclick={() => app.manage({ kind: 'approve', id: item.id, operator: true })}
      >
        Allow operator
      </button>{/if}
  </footer>
{:else if app.sheet === 'control'}
  <div class="inset tight">
    <div class="between">
      <h3>{item.name}</h3>
      <span class="tag">{titleCase(farm?.role || 'unknown')}</span>
    </div>
    <p>
      {item.action === 'start'
        ? 'One owner-approved fill'
        : 'All destinations for this fill · ' +
          count(farm?.summary?.drives) +
          ' ' +
          (farm?.summary?.drives === 1 ? 'drive' : 'drives')}
    </p>
    {#if farm?.seen}<small>Last reading · {age(farm.seen, app.time)}</small>{/if}
  </div>
  {#if canSubmit}
    <div class="banner caution">
      <Icon name="alert" />
      <p>
        {item.action === 'start'
          ? 'This will start the fill that the farm owner reviewed.'
          : item.action === 'drain'
            ? 'The controller can finish started files before stopping.'
            : item.action === 'pause'
              ? 'The job will pause at a safe checkpoint.'
              : 'The writer can continue paused work. An idle farm still needs the owner to start a writer.'}
      </p>
    </div>
  {:else}
    <p role="status" class="gold">
      The job changed or its current status is unavailable. Close this review and check the farm again.
    </p>
  {/if}
  <footer class="form-foot">
    <button onclick={() => app.close()}>Cancel</button><button
      class="primary"
      disabled={app.sending || !canSubmit}
      onclick={() => app.applyRemote()}
    >
      {titleCase(item.action)} on {item.name}
    </button>
  </footer>
{:else if app.sheet === 'remove'}
  <p>
    {item.owner
      ? 'This removes the shortcut from recent farms. The saved job, controller and plot files remain.'
      : item.approved
        ? 'This device loses access immediately. Existing work and volunteer memberships continue.'
        : 'This removes the private grant from this device. Farm jobs continue.'}
  </p>
  <footer class="form-foot">
    <button onclick={() => app.close()}>Cancel</button>
    <button
      class="danger"
      onclick={() =>
        item.owner
          ? app.manage({ kind: 'forget', id: item.id })
          : item.approved
            ? app.manage({ kind: 'revoke', id: item.id })
            : app.removeConnection(item.id)}
    >
      Remove {item.name}
    </button>
  </footer>
{/if}

<style>
  /* The native scanner places its preview behind the WebView. */
  :global(html.scanning),
  :global(html.scanning body),
  :global(html.scanning dialog),
  :global(html.scanning dialog::backdrop) {
    background: transparent;
    backdrop-filter: none;
    box-shadow: none;
    border: 0;
  }
  :global(html.scanning body),
  :global(html.scanning dialog) {
    visibility: hidden;
  }
  .scanner {
    position: fixed;
    inset: 0;
    z-index: 20;
    visibility: visible;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: space-between;
    padding: max(30px, env(safe-area-inset-top)) 20px max(30px, env(safe-area-inset-bottom));
  }
  .scanner p {
    color: white;
    background: #0c1224eb;
    padding: 12px 20px;
    border-radius: 12px;
    text-align: center;
  }
  label small {
    display: block;
    font-weight: 400;
    margin-top: 5px;
  }
  label.inset:has(input:checked) {
    border-color: var(--mint);
  }
  label.inset:focus-within {
    outline: 2px solid var(--focus);
    outline-offset: 2px;
  }
  .code {
    font-size: 1.6rem;
    letter-spacing: 0.05em;
    color: var(--mint);
    margin: 12px 0;
  }
  .qr {
    width: min(100%, 356px);
    background: white;
    border-radius: 8px;
    margin: auto;
  }
  @media (max-width: 520px) {
    .form-foot button {
      flex-grow: 1;
    }
    .inset.check {
      padding: 12px;
    }
    .row .tile {
      display: none;
    }
  }
</style>
