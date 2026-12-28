<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { app } from './model.svelte';
  import { commandIcon, findActions, operations } from './catalog';
  import { bytes, count, nameOf, titleCase, stamp, span, memberTime } from './format';
  import Icon from './Icon.svelte';
  import Editor from './Editor.svelte';
  import Access from './Access.svelte';
  import Tour from './Tour.svelte';
  import Cards from './Cards.svelte';
  import ModeCard from './ModeCard.svelte';
  let node = $state<HTMLDialogElement>();
  let editor = $state<ReturnType<typeof Editor>>();
  let matches = $derived(
    findActions(app.query)
      .map((action) => ({
        ...action,
        keys: action.keys.filter((key) => app.supportsOption(key, action.name)),
      }))
      .filter(({ name, primary, keys }) => (primary || keys.length) && (app.tour || app.supports(name)))
  );
  let item = $derived(app.focusItem);
  let primaryDriveAction = $derived(
    ['paused', 'drained', 'draining'].includes(item.control_status || item.control) ? 'resume' : 'pause'
  );
  function driveChange(command: string) {
    app.changeJob(command, {
      destination: [item.directory],
      ...(command === 'resume' ? { 'policy-only': ['yes'] } : {}),
    });
  }
  let heading = $derived.by(() => {
    switch (app.sheet) {
      case 'new':
        return 'New job';
      case 'form':
        return app.draft.command === 'fill' && app.draft.values.replot?.[0] === 'yes'
          ? 'Replot test drives'
          : app.preset === 'files'
            ? 'Buy complete files'
            : operations[app.draft.command]?.title;
      case 'detail':
        return app.detail?.task.title || 'Activity';
      case 'search':
        return 'Find a feature';
      case 'stop':
        return item.command === 'status'
          ? 'Stop watching?'
          : item.command === 'compute join'
            ? 'Stop lending?'
            : 'Stop safely?';
      case 'pair':
        return 'Connect to a farm';
      case 'share':
        return 'Connect another device';
      case 'remove':
        return 'Remove this connection?';
      case 'control':
        return titleCase(item.action || 'Change') + ' on ' + item.name + '?';
      case 'worker':
        return item.name || item.device || 'Worker details';
      case 'bay':
        return item.label || 'Destination';
      case 'drive':
        return nameOf(item.directory);
      case 'resource':
        return item.name || 'Device details';
      case 'tour':
        return 'Guided examples';
      case 'access':
        return 'Review access';
      default:
        return 'Details';
    }
  });
  onMount(() => {
    node?.showModal();
    const last = document.documentElement.style.overflow;
    document.documentElement.style.overflow = 'hidden';
    return () => {
      node?.close();
      document.documentElement.style.overflow = last;
    };
  });
  $effect(() => {
    const panel = app.sheet;
    // A pool action can replace one form with another in this dialog.
    if (panel === 'form') void app.draft.command;
    void tick().then(() => {
      if (!node) return;
      node.scrollTop = 0;
      if (panel === 'search') node.querySelector('input')?.focus();
      else node.querySelector('h2')?.focus({ preventScroll: true });
    });
  });
  function recover() {
    app.changeJob('fill', { resume: ['yes'], 'repair-only': ['yes'] }, 'recover');
  }
</script>

<dialog
  bind:this={node}
  aria-labelledby="dialog-title"
  oncancel={(e) => {
    e.preventDefault();
    if (app.sheet === 'form' && editor?.back()) return;
    if (!app.sending) app.close();
  }}
>
  <header class="between">
    <div class="tight stretch">
      <span class="eyebrow">
        {app.tour
          ? 'Example only'
          : app.remoteId
            ? app.farmName
            : app.features.local
              ? 'This computer'
              : 'xchplot2'}
      </span>
      <h2 id="dialog-title" tabindex="-1">{heading}</h2>
    </div>
    <button class="round flat" aria-label="Close dialog" disabled={app.sending} onclick={() => app.close()}>
      <Icon name="close" size={21} />
    </button>
  </header>
  <div class="contents stack">
    {#if app.sheet === 'form'}{#key app.draft.command}<Editor bind:this={editor} />{/key}
    {:else if app.sheet === 'detail'}
      {#await import('./Detail.svelte')}
        <p role="status">Opening details…</p>
      {:then detail}
        <detail.default />
      {:catch}
        <p role="alert">
          Could not load the task view. Reopen Activity or check the app files. Your work continues in the
          controller.
        </p>
      {/await}
    {:else if app.sheet === 'new'}
      {#if app.grouped}
        <div class="grid">
          <ModeCard
            label="Fill my farm"
            hint="Use free space and keep existing plots."
            icon="drives"
            onclick={() => app.fill()}
          />
          <ModeCard
            label="Replot test drives"
            hint="Review PoS1 replacements and deletion limits."
            icon="swap"
            caution
            onclick={() => app.fill(true)}
          />
        </div>
      {/if}
      <Cards actions={['plot', 'practice'].filter((name) => app.supports(name))} rows />
      <details>
        <summary>Plans, manifests and existing groups</summary>
        <Cards actions={['plan', 'batch', 'grow'].filter((name) => app.supports(name))} rows />
      </details>
    {:else if app.sheet === 'search'}
      <input
        type="search"
        bind:value={app.query}
        aria-label="Search features and flags"
        placeholder="Try “group size”, “lending” or --max-vram"
      />
      <p class="hint">{matches.length} actions · Search by goal, command or setting</p>
      <div class="list">
        {#each matches as { name, op, keys }}
          <button class="row" onclick={() => app.form(name, {}, '', keys.length === 1 ? keys[0] : '')}>
            <span class="tile mint"><Icon name={commandIcon(name)} /></span>
            <span class="stretch">
              <b>{op.title}</b><small>{op.detail}</small>
              {#if keys.length}<small class="mono mint">
                  {keys
                    .slice(0, 4)
                    .map((k) => (op.keys.includes(k) ? '--' + k : k))
                    .join(' · ')}
                </small>{/if}
            </span><code>{name}</code><Icon name="next" size={16} />
          </button>
        {:else}
          <div class="inset tight">
            <h3>No matching actions</h3>
            <p>Try a shorter term such as “drive”, “sell” or “GPU”.</p>
          </div>
        {/each}
      </div>
    {:else if app.sheet === 'tour'}
      <Tour />
    {:else if app.sheet === 'pair' || app.sheet === 'share' || app.sheet === 'access' || app.sheet === 'remove' || app.sheet === 'control'}
      <Access />
    {:else if app.sheet === 'stop'}
      {#if item.command === 'compute join'}
        <p>
          Stop this lending session after accepted work finishes. Your pool membership remains. To disable a
          worker that starts at login, use Stop lending in Workers → This device.
        </p>
      {:else if item.command === 'phone'}
        <p>Close the phone link and end this session. A separate fill or pool keeps running.</p>
      {:else}
        <p>
          {item.command === 'status'
            ? 'Only the progress monitor stops. The underlying job continues.'
            : 'The plotter will stop at the next safe checkpoint. Published files remain. For paid orders, check the invoice and saved state before restarting.'}
        </p>
      {/if}
      <div class="inset tight">
        <h3>{item.title}</h3>
        <span class="mono">{item.command}</span>
      </div>
      <footer class="form-foot">
        <button onclick={() => app.viewTask(item.id)}>Keep running</button><button
          class="danger"
          disabled={app.sending}
          onclick={() => app.stop(item.id)}
        >
          {item.command === 'status'
            ? 'Stop watching'
            : item.command === 'compute join'
              ? 'Stop lending'
              : 'Stop safely'}
        </button>
      </footer>
    {:else if app.sheet === 'worker'}
      <div class="tight">
        {#if item.device}<strong>{item.device}</strong>{/if}
        <p class="hint">
          Reported by the plotter · {stamp(item.observed)}. Past deliveries do not confirm a current
          connection.
        </p>
      </div>
      <dl class="facts">
        <div>
          <dt>Members delivered</dt>
          <dd>{count(item.members)}</dd>
        </div>
        <div>
          <dt>Data received</dt>
          <dd>{bytes(item.bytes)}</dd>
        </div>
        <div>
          <dt>Delivery pace</dt>
          <dd>{item.rate > 0 ? memberTime(item.rate) + ' s/member' : '—'}</dd>
        </div>
        <div>
          <dt>Failed attempts</dt>
          <dd>{count(item.failures)}</dd>
        </div>
        {#if item.saved > 0}<div>
            <dt>Estimated time saved</dt>
            <dd>{span(item.saved)}</dd>
          </div>{/if}
      </dl>
      <div class="actions">
        <button
          onclick={() => {
            app.workerTab = 'Workers';
            app.go('workers');
          }}
        >
          View workers <Icon name="next" />
        </button>
      </div>
    {:else if app.sheet === 'bay'}
      <div class="between">
        <h3>{titleCase(item.state || 'No status reported')}</h3>
        <span class="hint">{stamp(item.observed)}</span>
      </div>
      {#if item.action}<p class="banner caution">{item.action}</p>{/if}
      <dl class="facts">
        <div>
          <dt>Published groups</dt>
          <dd>{count(item.files)}</dd>
        </div>
        <div>
          <dt>Planned groups</dt>
          <dd>{count(item.plannedFiles)}</dd>
        </div>
        <div>
          <dt>Members on disk</dt>
          <dd>{count(item.members)}</dd>
        </div>
        <div>
          <dt>Planned members</dt>
          <dd>{count(item.plannedMembers)}</dd>
        </div>
      </dl>
      <p class="hint">This label is for monitoring. Use the saved job’s full drive list to make changes.</p>
      {#if item.jobId && item.jobId === app.chosen?.id}
        <div><button onclick={() => app.go('drives')}>View drives <Icon name="next" /></button></div>
      {/if}
    {:else if app.sheet === 'drive' && (!app.chosen?.id || item.jobId !== app.chosen.id || !app.current?.sample || app.current.sample.job_id !== item.jobId)}
      <div class="banner caution">
        <p>The saved job changed. Reopen the drive from its job before making changes.</p>
      </div>
      <div><button onclick={() => app.go('farms')}>My farms</button></div>
    {:else if app.sheet === 'drive'}
      <div class="inset tight">
        <strong>{item.directory}</strong>
        <p>{item.diagnosis?.condition || item.status}</p>
        <p>{item.diagnosis?.next_safe_action || item.next_action}</p>
      </div>
      <dl class="facts">
        <div>
          <dt>Published groups</dt>
          <dd>{count(item.completed_files)}</dd>
        </div>
        <div>
          <dt>Members on disk</dt>
          <dd>{count(item.completed_members)}</dd>
        </div>
        <div>
          <dt>Admitted members</dt>
          <dd>{count(item.admitted_members)}</dd>
        </div>
        {#if item.replot}
          <div>
            <dt>Space free</dt>
            <dd>{bytes(item.observed_free_bytes)}</dd>
          </div>
          <div>
            <dt>Planned groups</dt>
            <dd>{count(item.admitted_files)}</dd>
          </div>
        {:else}
          <div>
            <dt>Charged to this job</dt>
            <dd>{bytes(item.charged_bytes)}</dd>
          </div>
          <div>
            <dt>Remaining allowance</dt>
            <dd>{bytes(item.remaining_allowance_bytes)}</dd>
          </div>
        {/if}
        <div>
          <dt>Control</dt>
          <dd>{item.control_status || item.control}</dd>
        </div>
      </dl>
      <div class="actions">
        <button disabled={!app.available} onclick={() => driveChange(primaryDriveAction)}>
          {titleCase(primaryDriveAction)} drive
        </button>
        <button
          disabled={!app.available}
          onclick={() => app.form('verify', { target: [item.directory], recursive: ['yes'] })}
        >
          Verify drive
        </button>
      </div>
      <details>
        <summary>More drive controls</summary>
        <div class="actions">
          {#each (item.replot ? ['pause', 'drain', 'resume'] : ['pause', 'drain', 'resume', 'retire']).filter((k) => k !== primaryDriveAction) as command}
            <button disabled={!app.available} onclick={() => driveChange(command)}>
              {titleCase(command)}
            </button>
          {/each}
        </div>
      </details>
      <details open={item.diagnosis?.blocking || item.available === false}>
        <summary>Recovery</summary>
        {#if item.replot}
          <p class="hint">
            A replot keeps the reviewed destinations. Resume here releases the hold on this drive. Open Plot
            jobs to restart a stopped coordinator.
          </p>
        {:else}
          <p class="hint">
            Update saved location only after moving the existing copy yourself. This changes the recorded path
            and never moves your files.
          </p>
          <div class="actions">
            <button
              onclick={() =>
                app.changeJob('fill', { resume: ['yes'], relocate: [item.directory, ''] }, 'recover')}
            >
              Update saved location
            </button>
            <button onclick={recover}>Repair missing files</button>
          </div>
        {/if}
      </details>
      <details>
        <summary>All observations</summary>
        <pre>{JSON.stringify(item, null, 2)}</pre>
      </details>
    {:else if app.sheet === 'resource'}
      <div class="tight">
        <h3>{item.id} · {item.backend}</h3>
        <p>{item.physical || 'Physical location unavailable'}</p>
        {#if item.error}<p class="hot">{item.error}</p>{/if}
      </div>
      {#if item.kind === 'gpu'}
        <dl class="facts">
          <div>
            <dt>{item.unified ? 'Shared working set' : 'VRAM'}</dt>
            <dd>{bytes(item.vram_bytes)}</dd>
          </div>
          <div>
            <dt>Available</dt>
            <dd>{bytes(item.free_bytes)}</dd>
          </div>
          <div>
            <dt>Automatic selection</dt>
            <dd>{item.automatic ? 'Eligible' : 'Explicit only'}</dd>
          </div>
        </dl>
      {:else}<p>{item.threads} threads visible on node {item.node}.</p>{/if}
      <div class="actions">
        <button onclick={() => app.form('bench', { devices: [item.id], num: ['10'] })}>
          Benchmark device
        </button>
        <button onclick={() => app.form(app.grouped ? 'fill' : 'plot', { devices: [item.id] })}>
          {app.grouped ? 'Plan with device' : 'Plot with device'}
        </button>
      </div>
    {/if}
    {#if app.alert && app.sheet !== 'form' && app.sheet !== 'detail'}<p role="alert" class="banner error">
        {app.alert}
      </p>{/if}
    {#if app.toast}<p class="hint" role="status">{app.toast}</p>{/if}
  </div>
</dialog>

<style>
  dialog {
    margin: auto;
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--edge);
    border-radius: 18px;
    width: min(788px, calc(100% - 40px));
    max-height: min(94vh, 1100px);
    max-height: min(94dvh, 1100px);
    max-width: 100%;
    padding: 0;
    overscroll-behavior: contain;
    scroll-padding-block: 118px 94px;
    box-shadow: 0 40px 110px #0006;
  }
  dialog::backdrop {
    background: #030817ba;
    backdrop-filter: blur(3px);
  }
  header {
    padding: 22px var(--inner) 18px;
    background: var(--surface);
    position: sticky;
    top: 0;
    z-index: 2;
    border-bottom: 1px solid var(--line);
  }
  h2 {
    font-size: 1.8rem;
    letter-spacing: -0.035em;
    font-weight: 900;
    outline: none;
  }
  .contents {
    padding: var(--inner);
  }
  .contents :global(.form-foot) {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: end;
    gap: 10px;
    position: sticky;
    bottom: 0;
    padding: 15px var(--inner);
    margin: 0 calc(-1 * var(--inner)) calc(-1 * var(--inner));
    border-top: 1px solid var(--line);
    background: var(--surface);
    z-index: 1;
  }
  @media (max-height: 900px) {
    header {
      padding-block: 13px;
    }
    .contents {
      --gap: 12px;
      padding-block-start: 16px;
    }
    .contents :global(.facts) {
      gap: 12px 20px;
    }
    .contents :global(.form-foot) {
      padding-block: 12px;
    }
  }
  @media (max-width: 670px) {
    dialog {
      width: 100%;
      max-height: calc(100dvh - max(12px, env(safe-area-inset-top)));
      margin: auto 0 0;
      border-radius: 17px 17px 0 0;
      scroll-padding-block: 128px 150px;
    }
    header {
      padding: 14px 16px;
    }
    h2 {
      font-size: 1.55rem;
    }
    .contents {
      padding-bottom: max(var(--inner), env(safe-area-inset-bottom));
    }
    .contents :global(.form-foot) {
      padding: 13px 16px max(15px, env(safe-area-inset-bottom));
      gap: 8px;
    }
    .row code {
      display: none;
    }
  }
  @media (max-height: 530px) {
    dialog {
      scroll-padding-block: 12px;
    }
    header,
    .contents :global(.form-foot) {
      position: static;
    }
  }
</style>
