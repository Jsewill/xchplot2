<script lang="ts">
  import Icon from './Icon.svelte';
  import Cards from './Cards.svelte';
  import TaskList from './TaskList.svelte';
  import { app } from './model.svelte';
  import { addLauncher, allowNotifications, native, phoneAccess, selectPath } from './bridge';
  import { tours } from './tours';
  import { operations } from './catalog';
  import mark from '../../site/assets/mark.svg';
  let lookup = $derived(
    app.page === 'verify'
      ? ['verify']
      : app.page === 'diagnostics'
        ? ['doctor', 'devices']
        : ['bench', 'test', 'parity-check', 'completions', 'practice']
  );
  let previous = $derived(app.snapshot.tasks.filter((t) => lookup.includes(t.command)));
  const themes = [
    ['dark', 'Dark', 'moon'],
    ['light', 'Light', 'sun'],
    ['contrast', 'High contrast', 'eye'],
  ] as const;
  function toggle(key: 'motion' | 'compact') {
    app.prefs[key] = !app.prefs[key];
    app.save();
  }
  async function verify(kind: 'file' | 'folder') {
    app.form(
      'verify',
      kind === 'file' ? { full: ['yes'], trials: ['100'] } : { recursive: ['yes'], full: ['yes'] }
    );
    if (!app.local || app.tour) return;
    const draft = app.draft;
    try {
      const [target] = await selectPath(kind);
      if (target && draft === app.draft) draft.values.target = [target];
    } catch (error) {
      if (draft === app.draft) app.alert = String(error);
    }
  }
  async function notify() {
    await app.act(async () => {
      if (app.prefs.notifications) app.prefs.notifications = false;
      else {
        app.prefs.notifications = await allowNotifications();
        if (!app.prefs.notifications)
          app.message('Allow notifications for xchplot2 in your system settings.');
      }
      app.save();
    });
  }
</script>

{#if app.page === 'settings'}
  <section class="panel stack">
    <h2>Appearance</h2>
    <div class="tiles">
      {#each themes as [theme, name, icon]}
        <button
          class={'theme ' + theme}
          aria-pressed={app.prefs.theme === theme}
          onclick={() => {
            app.prefs.theme = theme;
            app.save();
          }}
        >
          <span class="sketch"><span></span><i></i><i></i><i></i></span>
          <span class="line">
            <Icon name={icon} /><b class="stretch">{name}</b>
            {#if app.prefs.theme === theme}<Icon name="check" />{/if}
          </span>
        </button>
      {/each}
    </div>
    <div class="list">
      <label class="row">
        <Icon name="list" /><span class="stretch">
          <b>Compact spacing</b><small>Fit more drives and workers on screen.</small>
        </span>
        <input type="checkbox" checked={app.prefs.compact} onchange={() => toggle('compact')} />
      </label>
      <label class="row">
        <Icon name="wave" /><span class="stretch">
          <b>Reduce motion</b><small>Use still illustrations and limit transitions.</small>
        </span>
        <input type="checkbox" checked={!app.prefs.motion} onchange={() => toggle('motion')} />
      </label>
      {#if native && app.platform === 'linux'}
        <div class="row">
          <Icon name="overview" /><span class="stretch">
            <b>Application menu</b><small>
              Use a separate shortcut for each build. Keep the extracted folder in place and update the
              shortcut after upgrading.
            </small>
          </span>
          <button
            disabled={app.sending || !app.snapshot.build || !!app.unavailable}
            onclick={() =>
              app.act(async () => {
                await addLauncher();
                app.message(
                  'xchplot2 (' +
                    app.snapshot.build?.gpu_build.toUpperCase() +
                    ') is in your application menu.'
                );
              })}
          >
            Add or update shortcut
          </button>
        </div>
      {/if}
      {#if native && app.features.local}
        <label class="row">
          <Icon name="bell" /><span class="stretch">
            <b>Desktop notifications</b><small>
              Task results and changes to farm alerts while the app is open. Paths stay private.
            </small>
          </span>
          <input type="checkbox" disabled={app.sending} checked={app.prefs.notifications} onchange={notify} />
        </label>
      {/if}
    </div>
  </section>
  <section class="panel stack">
    <h2>Connections</h2>
    <p>
      Worker membership and farm access are separate. Removing a connection leaves running jobs and worker
      memberships alone.
    </p>
    <div class="actions">
      <button onclick={() => app.go('farms')}><Icon name="farm" />My farms</button>
      {#if app.features.platform === 'android'}
        <button
          onclick={() =>
            app.act(async () => {
              await phoneAccess();
              app.message('Local network allowed. Reconnecting to your farms.');
            })}
        >
          <Icon name="shield" />Local network
        </button>
        <button onclick={() => app.act(() => phoneAccess(true))}>
          <Icon name="phone" />Open Android worker
        </button>
      {/if}
      {#if app.local && app.grouped}
        <button onclick={() => app.go('connect')}><Icon name="shield" />Farm access</button>
        <button onclick={() => app.form('compute configure')}><Icon name="pools" />Compute defaults</button>
      {/if}
    </div>
  </section>
  <section class="panel stack">
    <div class="line">
      <img src={mark} alt="" width="42" height="42" />
      <div>
        <h2>xchplot2</h2>
        <span class="hint">{app.features.version} · {app.platform} · Interface v{app.features.protocol}</span>
      </div>
    </div>
    {#if app.features.local}
      <details>
        <summary>Controller and build details</summary>
        <dl class="facts">
          <div>
            <dt>Controller</dt>
            <dd>{app.snapshot.version || 'Disconnected'}</dd>
          </div>
          <div>
            <dt>Plotter</dt>
            <dd>{app.snapshot.engine || 'Not available'}</dd>
          </div>
          {#if app.snapshot.build}<div>
              <dt>Backend</dt>
              <dd>{app.platform === 'macos' ? 'Metal' : app.snapshot.build.gpu_build.toUpperCase()}</dd>
            </div>
            <div>
              <dt>Revision</dt>
              <dd class="mono">{app.snapshot.build.revision}</dd>
            </div>{/if}
        </dl>
      </details>
    {/if}
    <p class="hint">Testnet11 plot format. Plots made with this version cannot farm on mainnet.</p>
    <p class="hint">
      xchplot2 · MIT License. Barlow and Fira Mono are distributed under the SIL Open Font License.
    </p>
  </section>
{:else if app.page === 'guide'}
  <section class="panel stack">
    <div class="eyebrow">Start here</div>
    {#if app.local}
      <h2>Check this computer first</h2>
      <p>Check a small CPU plot without a wallet. The app removes the temporary files.</p>
      <div class="actions">
        <button class="primary" disabled={!app.available} onclick={() => app.run('practice')}>
          <Icon name="test" />Try a practice plot
        </button>
        <button onclick={() => app.showTour()}>Explore a fictional farm</button>
      </div>
      <details>
        <summary>Start a real job</summary>
        {#if app.grouped}<p>
            Choose Fill my farm and select the folder above your mounted drives. To use just that folder,
            select Directory only. Review the plan before starting.
          </p>
        {:else}<p>
            Use Plot jobs for single-member CPU or Metal plots. Connect from My farms to watch a fill on Linux
            or Windows.
          </p>{/if}
      </details>
    {:else}
      <h2>Connect to a farm</h2>
      <p>
        On the controller, open My farms and choose Connect another device. Match the request and role on both
        devices. A viewer can read progress. An operator can also request approved changes.
      </p>
      <div><button class="primary" onclick={() => app.show('pair')}>Connect a farm</button></div>
    {/if}
  </section>
  <div class="banner caution">
    <Icon name="alert" />
    <div>
      <strong>Use test drives and test coins</strong>
      <p>
        This plot format works on Testnet11. It will not farm on Chia mainnet. A future format will require a
        v2 Plot NFT, including for self-pooling. Never enter private keys or a seed phrase here.
      </p>
      <p>
        Replot can permanently delete original PoS1 plots. Review the rehearsal and protect your production
        drives.
      </p>
    </div>
  </div>
  <section class="stack">
    <div class="between">
      <h2>Guided examples</h2>
      <span class="hint">Fictional data · No changes</span>
    </div>
    <div class="grid">
      {#each tours as tour, i}
        <button class="card" onclick={() => app.showTour(i)}>
          <span class="tile mint"><Icon name={tour.icon} /></span>
          <span class="stretch">
            <strong>{tour.title}</strong><span class="hint">{tour.steps[0][0]}</span>
          </span><Icon name="next" size={16} />
        </button>
      {/each}
    </div>
  </section>
  {#if app.local}
    <div class="panel between">
      <span>
        Find any of {Object.keys(operations).filter((name) => app.supports(name)).length} tools by name, goal or
        command option.
      </span>
      <button onclick={() => app.show('search')}><Icon name="search" />Find a feature <kbd>/</kbd></button>
    </div>
  {/if}
{:else}
  {#if app.page === 'verify'}
    <section class="panel stack">
      <div class="line">
        <span class="tile mint big"><Icon name="verify" size={25} /></span>
        <div class="tight">
          <h2>Check a file or an entire farm</h2>
          <p>
            Choose a file or folder for a full proof check. The check samples each plot and can miss damage.
          </p>
        </div>
      </div>
      <div class="actions">
        <button class="primary" onclick={() => verify('file')}>
          <Icon name="file" />Check a plot
        </button>
        <button onclick={() => verify('folder')}>
          <Icon name="farm" />Check a farm
        </button>
      </div>
      <details>
        <summary>Other checks and idle scans</summary>
        <div class="tight">
          <p>
            Choose a faster quality check or scan folders while idle. Reuse saved results for unchanged files.
          </p>
          <div class="actions">
            <button onclick={() => app.form('verify')}><Icon name="sliders" />Choose checks</button>
            <button onclick={() => app.form('verify', { recursive: ['yes'], 'idle-only': ['yes'] })}>
              Choose scan and results folders
            </button>
          </div>
        </div>
      </details>
    </section>
    <details class="panel">
      <summary>Missing or damaged file?</summary>
      <div class="tight">
        {#if app.grouped}
          <p>
            Check that the right drive is mounted first. For a saved fill, review the affected destination and
            the job’s repair options.
          </p>
          <div><button onclick={() => app.go('drives')}>Review drives <Icon name="arrow" /></button></div>
        {:else}
          <p>Check that the drive is mounted and inspect the destination for storage issues.</p>
          <div>
            <button onclick={() => app.form('doctor')}>Check a destination <Icon name="arrow" /></button>
          </div>
        {/if}
      </div>
    </details>
  {:else if app.page === 'diagnostics'}
    <section class="panel stack">
      <div class="line">
        <span class="tile mint big"><Icon name="diagnostics" size={25} /></span>
        <div class="tight">
          <h2>Check this computer</h2>
          <p>
            Start with installation and resource checks. Include the destination to check storage or diagnose
            a job. Live checks can contact services and wake disks.
          </p>
        </div>
      </div>
      <div class="actions">
        <button class="primary" onclick={() => app.run('doctor')}><Icon name="activity" />Run doctor</button>
        <button onclick={() => app.form('doctor', app.scope().job ? { folders: app.scope().job } : {})}>
          <Icon name="drives" />Check a destination
        </button>
      </div>
    </section>
    <Cards actions={['devices', 'practice']} />
    <details class="panel">
      <summary>{app.grouped ? 'Pool, firewall and saved job checks' : 'Implementation checks'}</summary>
      <Cards
        rows
        actions={['compute status', 'compute firewall', 'status', 'parity-check'].filter((name) =>
          app.supports(name)
        )}
      />
    </details>
  {:else}
    <section class="panel stack">
      <h2>Compare performance</h2>
      <p>
        Time ten plots on one device. A compute-only benchmark excludes destination writes. Include assembly
        and publication when estimating how long a farm will take.
      </p>
      <div class="actions">
        <button class="primary" onclick={() => app.form('bench', { num: ['10'], 'compute-only': ['yes'] })}>
          Compute only
        </button>
        <button onclick={() => app.form('bench', { num: ['10'] })}>Include storage</button>
        <button class="link" onclick={() => app.form('bench')}>Custom benchmark</button>
      </div>
    </section>
    <Cards actions={['devices', 'practice']} />
    <details class="panel">
      <summary>Shell completion and developer tests</summary>
      <Cards rows actions={['completions', 'test', 'parity-check']} />
    </details>
  {/if}
  {#if previous.length}<section class="panel">
      <h2>Recent results</h2>
      <TaskList tasks={previous} limit={6} />
    </section>{/if}
{/if}

<style>
  .theme {
    display: grid;
    align-content: start;
    justify-content: stretch;
    gap: 14px;
    padding: 13px 16px;
    text-align: left;
  }
  .theme[aria-pressed='true'] {
    border-color: var(--mint);
    background: var(--greenbg);
  }
  .sketch {
    background: #0a1020;
    border: 1px solid var(--line);
    border-radius: 8px;
    display: grid;
    grid-template-columns: 22% auto auto;
    grid-template-rows: 30px 20px;
    gap: 6px;
    padding: 8px;
  }
  .sketch span,
  .sketch i {
    background: #1f2d49;
    border-radius: 4px;
  }
  .sketch span {
    grid-row: span 2;
  }
  .sketch i:first-of-type {
    grid-column: span 2;
    background: linear-gradient(75deg, #183d4b, #1f2d49);
    border-left: 4px solid #50e3cf;
  }
  .light .sketch {
    background: #f2f7fb;
  }
  .light .sketch * {
    background: #d1dbef;
  }
  .light .sketch i:first-of-type {
    background: #d1f3ee;
    border-color: #05766e;
  }
  .contrast .sketch {
    background: black;
  }
  .contrast .sketch * {
    border: 1px solid white;
    background: #10121b;
  }
</style>
