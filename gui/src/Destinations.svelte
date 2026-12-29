<script lang="ts">
  import { app } from './model.svelte';
  import { selectPath } from './bridge';
  import Icon from './Icon.svelte';
  import Input from './Input.svelte';

  let values = $derived(app.draft.values);
  let replot = $derived(values.replot?.[0] === 'yes');
  let inventory = $derived(values.inventory?.[0] === 'yes');
  let explicitConfigs = $derived(!!values['farm-config']?.some((p) => p.trim()));
  let configured = $derived(
    explicitConfigs ||
      values['discover-farm']?.[0] === 'yes' ||
      (!values['discover-farm'] && replot && !values['replot-inventory']?.length)
  );
  let paths = $derived(values.folders || []);
  let include = $derived(paths.filter((p) => p.trim()));
  let only = $derived(values['directory-only']?.[0] === 'yes');
  let paste = $state(false);
  let limit = $state(4);

  function update(next: string[]) {
    if (next.length) values.folders = next;
    else delete values.folders;
    app.alert = '';
  }
  async function add(kind: 'folder' | 'file') {
    const target = app.draft;
    try {
      const picked = await selectPath(kind, true);
      if (target === app.draft && picked.length) update([...new Set([...include, ...picked])]);
    } catch (e) {
      if (target === app.draft) app.alert = String(e);
    }
  }
</script>

<section class="inset tight" aria-label="Destinations">
  <div class="between">
    <h3>{replot || inventory ? 'Plot folders' : 'Destinations'}</h3>
    <div class="actions">
      <button type="button" class="small" onclick={() => add('folder')}>
        <Icon name="folder" size={17} />Add folder
      </button>
      {#if app.draft.command === 'plan' && !replot && !inventory}
        <button type="button" class="small" onclick={() => add('file')}>Add file</button>
      {/if}
    </div>
  </div>
  <p class="hint">
    {replot || inventory
      ? 'Add each plot folder or drive. The scan includes subfolders on the same filesystem.'
      : only
        ? 'Use each folder itself, even if it contains mounted drives.'
        : 'A parent folder selects the drives mounted beneath it. With no mounts, it selects the folder itself. Check the selected drives before starting.'}
  </p>
  {#if !paste && include.length}
    <div class="list">
      {#each include.slice(0, limit) as path, i}
        <div class="line path">
          <Icon name="folder" size={17} /><span class="stretch">{path}</span>
          <button
            type="button"
            class="round flat"
            aria-label={'Remove ' + path}
            title="Remove from selection"
            onclick={() => update(include.filter((_, j) => j !== i))}
          >
            <Icon name="close" size={16} />
          </button>
        </div>
      {/each}
      {#if include.length > limit}<button type="button" class="link" onclick={() => (limit += 12)}>
          Show more folders ({include.length - limit})
        </button>{/if}
    </div>
  {/if}
  <details bind:open={paste}>
    <summary>{include.length ? 'Edit paths' : 'Paste paths'}</summary>
    <label for="field-folders">One path per line</label>
    <textarea
      id="field-folders"
      spellcheck="false"
      autocomplete="off"
      rows={Math.min(6, Math.max(2, paths.length))}
      value={paths.join('\n')}
      oninput={(e) => update(e.currentTarget.value ? e.currentTarget.value.split(/\r?\n/) : [])}></textarea>
  </details>
  {#if replot && !inventory}
    <details open={!!values['discover-drives']}>
      <summary>Find drives under a parent folder</summary>
      <Input command={app.draft.command} name="discover-drives" simple />
    </details>
  {/if}
  <label class="check">
    <input
      id="field-discover-farm"
      type="checkbox"
      disabled={explicitConfigs}
      checked={configured}
      onchange={(e) => {
        values['discover-farm'] = [e.currentTarget.checked ? 'yes' : 'no'];
        app.alert = '';
      }}
    />
    <span>
      Include Chia’s plot folders
      {#if explicitConfigs}
        <small>Included by Farm config. Clear those entries to choose folders manually.</small>
      {:else if configured}
        <small>The review includes configured folders as well as any paths you add.</small>
      {/if}
    </span>
  </label>
</section>

<style>
  summary {
    font-size: 0.95rem;
    color: var(--mint);
  }
  .path {
    border-top: 1px solid var(--line);
  }
  .path span {
    overflow-wrap: anywhere;
  }
  .check {
    align-items: center;
  }
  .check small {
    display: block;
    font-weight: 400;
  }
</style>
