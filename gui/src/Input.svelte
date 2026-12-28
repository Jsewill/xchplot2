<script lang="ts">
  import { app } from './model.svelte';
  import { fieldFor, operations, marketSource } from './catalog';
  import { fillDestination } from './market';
  import { selectPath } from './bridge';
  import Icon from './Icon.svelte';

  let {
    name,
    command,
    required = false,
    simple = false,
  }: { name: string; command: string; required?: boolean; simple?: boolean } = $props();
  let field = $derived(fieldFor(command, name));
  let values = $derived(app.draft.values[name] ?? []);
  let selected = $derived(values[0] ?? '');
  let key = $derived('field-' + name);
  let deletion = $derived(
    !values.length ? '' : selected === 'off' || selected === 'auto' ? selected : 'limit'
  );
  let positional = $derived(operations[command].pos?.includes(name));
  let pair = $derived(field.type === 'pair');
  let pathType = $derived(
    field.type === 'folder' || field.type === 'file' || field.type === 'save'
      ? field.type
      : ['manifest', 'farm-config', 'config', 'temp-dir', 'key', 'chia-executable', 'chia-root'].includes(
            name
          )
        ? 'file'
        : ''
  );
  let multiple = $derived(!!field.multi || pair);
  let privateText = $state(false);
  let showHint = $state(false);
  const examples: Record<string, string> = {
    'farmer-pk': '96 hexadecimal characters',
    'pool-contract-address': 'txch1…',
    'pool-ph': '64 hexadecimal characters',
    k: '28',
    strength: '2',
    'group-members': 'Automatic',
    devices: 'Automatic',
    'max-host-ram': 'e.g. 8GiB',
    'max-vram': 'e.g. 6GiB',
    'leave-free': 'e.g. 10GiB',
    pace: 'unlimited, transition, 2TiB/day…',
    'scratch-write-limit': 'e.g. 2TiB/day',
    'offer-ram': 'e.g. 4GiB',
    'offer-vram': 'e.g. 5GiB',
    profile: 'default',
    members: 'e.g. 8',
    budget: 'e.g. 0.02',
    price: 'e.g. 0.001',
    asset: 'XCH or a full test CAT ID',
    payout: 'txch1…',
    refund: 'txch1…',
    folders: 'Choose a destination or paste a path',
    job: 'Saved destination or review',
    source: 'Saved name or private invitation',
    sources: 'One saved pool or invitation per line',
    target: 'File or folder',
    manifest: 'Path to a private job file',
    'max-groups': 'Stop after this many files',
    incremental: 'Private results folder',
    trials: 'Number of challenges',
  };
  const choices: Record<string, string> = {
    auto: 'Automatic',
    idle: 'Only when idle',
    available: 'When resources are available',
    open: 'Open',
    approve: 'Require approval',
    code: 'Require a code',
    invite: 'Invitation only',
    cpu: 'CPU',
    gpu: 'GPU',
    off: 'Off',
    on: 'On',
    wallet: 'Pay per file',
    escrow: 'Prepay the order',
    testnet11: 'Testnet11',
    simulator: 'Simulator',
  };
  let order = $derived(simple && (command === 'market hire' || command === 'market earn'));
  let recentFills = $derived.by(() => {
    if (name !== 'fill' || command !== 'market hire') return [];
    return app.snapshot.farms.flatMap((farm) => {
      const path = fillDestination(farm);
      return path && path !== selected ? [{ path, active: farm.fresh && farm.summary.active }] : [];
    });
  });
  let toggle = $derived.by(() => {
    if (!simple) return;
    if (name === 'background') return ['Follow saved settings', 'Now and at login', 'This session only'];
    if (name === 'continuous') return ['Stop at the limit', 'Accept new orders'];
    if (name === 'public') {
      if (command === 'market earn') return ['By link or saved pool', 'List in a public pool'];
      if (command === 'market pool') return ['Private pool', 'List publicly'];
      if (command === 'market check') return ['By name or invitation', 'Check an available public pool'];
      return ['By name or invitation', 'Compare all public pools'];
    }
    if (name === 'sample') return ['Use my own timing', 'Measure this computer'];
    if (name === 'check') return ['Prepare a listing', 'Check hardware only'];
    if (name === 'submit') return ['Preview first', 'Review for submission'];
  });
  let brief = $derived.by(() => {
    if (name === 'replot-delete-ahead') {
      if (app.draft.values['replot-objective']?.[0] === 'continuity')
        return deletion === 'limit' && selected.trim() !== '0'
          ? 'Continuity rules out early deletion. Choose Wait for replacements or change the migration priority.'
          : 'Continuity always waits for replacements, even with automatic deletion.';
      if (deletion === 'off')
        return 'Keep each old plot until its replacement is ready. You need space to start.';
      if (deletion === 'limit')
        return 'Limit how much can be deleted before replacement across all drives combined.';
      if (deletion === 'auto')
        return 'Old plots can be deleted first if a replacement needs the space or farming resources.';
      return 'Unless configured otherwise, old plots can be deleted first when needed.';
    }
    if (!simple) return field.info;
    if (order) {
      if (name === 'budget') return 'Plotting cost only. Fees are extra.';
      if (name === 'payout') return 'Use a test receive address.';
      if (name === 'max-members')
        return app.draft.values.continuous?.[0] === 'yes'
          ? 'This limit applies to each order.'
          : 'This limit applies to the whole run.';
      if (name === 'price')
        return app.draft.values.asset?.[0] && !/^t?xch$/i.test(app.draft.values.asset[0])
          ? 'In the chosen CAT.'
          : 'In TXCH.';
      if (name === 'continuous' && selected === 'yes') return 'Pays out automatically between orders.';
      if (name === 'public' && selected === 'yes' && command === 'market earn')
        return 'Your ID, rate and address will be public.';
      if (name === 'pool' && app.draft.values.pool?.[0]) return 'A saved pool can be public.';
      if (
        ['public', 'pool', 'sources', 'out', 'groups', 'continuous', 'refund', 'members', 'fill'].includes(
          name
        )
      )
        return '';
    }
    if (command === 'compute join') {
      if (name === 'pool') return 'Use the ID shown on the plotting computer.';
      if (name === 'broker') return 'One address per line, including the port.';
      if (name === 'invitation') return '';
      if (name === 'background') return '';
      if (name === 'lend-when')
        return selected === 'idle' ? 'Accepted tasks finish if you start using the computer.' : '';
    }
    if (name === 'folders' && command === 'fill') return '';
    if (name === 'farmer-pk' || name === 'pool-contract-address') return '';
    return field.info;
  });
  let placeholder = $derived.by(() => {
    if (simple) {
      if (command === 'market earn' && name === 'max-members')
        return app.draft.values.continuous?.[0] === 'yes' ? '1,024 per order' : '1 member';
      if (name === 'out') return 'Choose a folder';
      if (name === 'fill') return 'Folder of the running job';
      if (name === 'groups' || name === 'members') return '1';
      if (name === 'num') return command === 'plot' ? '1' : 'Default count';
      if (name === 'pool') return command === 'market earn' ? 'Private invitation' : 'Pool ID';
      if (name === 'broker') return 'e.g. 192.168.1.10:18444';
      if (name === 'invitation') return 'Choose an invitation file';
      if (name === 'group-members' && command !== 'fill' && command !== 'plan')
        return field.hint || 'Use default';
      if (examples[name]) return examples[name];
    }
    return field.hint || examples[name] || 'Use default';
  });
  function clearOldRoute(value: string) {
    const source = marketSource[command];
    if (!source || value === selected) return;
    const draft = app.draft.values;
    if ((name === 'profile' || name === 'network') && app.selectedPool) {
      delete draft[source];
      app.poolHint = undefined;
      app.alert = 'Select a source again for the new profile or network.';
    } else if (name === source && value) {
      delete draft.public;
      app.poolHint = undefined;
      app.alert = '';
    } else if (name === 'public' && value === 'yes') {
      delete draft[source];
      app.poolHint = undefined;
      app.alert = '';
    }
  }
  function update(next: string[]) {
    clearOldRoute(next[0] || '');
    const filtered = next.filter((v) => v.trim());
    if (filtered.length) app.draft.values[name] = filtered;
    else delete app.draft.values[name];
  }
  function type(text: string) {
    clearOldRoute(text);
    const normalized = multiple ? text.split(/\r?\n/) : [text];
    if (text) app.draft.values[name] = normalized;
    else delete app.draft.values[name];
  }
  async function pick(kind: string) {
    const target = app.draft;
    try {
      const paths = await selectPath(kind, !!field.multi);
      if (!paths.length || app.draft !== target) return;
      update(field.multi ? [...new Set([...values, ...paths])] : paths);
      if (name === 'target' && kind === 'folder') app.draft.values.recursive = ['yes'];
    } catch (e) {
      app.alert = String(e);
    }
  }
</script>

<div
  class={[
    'input-block',
    {
      full:
        !order &&
        (multiple ||
          pathType !== '' ||
          field.type === 'private' ||
          (!(simple && command === 'fill') &&
            ['farmer-pk', 'pool-contract-address', 'pool-ph'].includes(name))),
      order,
    },
  ]}
>
  <div class="between field-label">
    <label for={key}>
      {field.label}{#if required}<span class="gold" aria-label="required"> *</span>{/if}
    </label>
    {#if !positional && !simple}<code>--{name}</code>{/if}
  </div>
  {#if name === 'replot-delete-ahead'}
    <select
      id={key}
      value={deletion}
      aria-describedby={key + '-hint'}
      onchange={(e) => {
        const mode = e.currentTarget.value;
        app.alert = '';
        // An unfinished custom limit must not fall back to automatic deletion.
        if (mode === 'limit') app.draft.values[name] = [''];
        else update([mode]);
      }}
    >
      <option value="">Use job defaults</option>
      <option value="auto">Allow only when needed</option>
      <option value="off">Wait for replacements</option>
      <option value="limit">Set a size limit…</option>
    </select>
    {#if deletion === 'limit'}
      <input
        id={key + '-size'}
        aria-label="Early deletion limit across all drives"
        aria-describedby={key + '-hint'}
        placeholder="e.g. 200GiB"
        value={selected}
        required
        spellcheck="false"
        autocomplete="off"
        oninput={(e) => {
          app.draft.values[name] = [e.currentTarget.value];
          app.alert = '';
        }}
      />
    {/if}
  {:else if field.type === 'toggle' || field.type === 'switch'}
    <select
      id={key}
      value={selected}
      onchange={(e) => update([e.currentTarget.value])}
      aria-describedby={key + '-hint'}
    >
      <option value="">{toggle?.[0] || 'Use default'}</option>
      <option value="yes">
        {toggle?.[1] || (field.type === 'switch' ? 'Enable' : 'On')}
      </option>
      {#if field.type === 'toggle'}<option value="no">
          {toggle?.[2] || 'Off'}
        </option>{/if}
    </select>
  {:else if field.type === 'select'}
    <select
      id={key}
      value={selected}
      onchange={(e) => update([e.currentTarget.value])}
      {required}
      aria-describedby={key + '-hint'}
    >
      <option value="">
        {required ? 'Choose…' : simple && name === 'lend-when' ? 'Automatic' : 'Use default'}
      </option>
      {#each (field.choices || []).filter((choice) => name !== 'tier' || !app.tiers.length || app.tiers.includes(choice)) as choice}<option
          value={choice}
        >
          {simple ? choices[choice] || choice : choice}
        </option>{/each}
    </select>
  {:else}
    <div class={['picker', { multiline: multiple }]}>
      {#if multiple}
        <textarea
          id={key}
          class={{ masked: field.type === 'private' && !privateText }}
          spellcheck="false"
          autocomplete="off"
          rows={Math.min(6, Math.max(values.length, 2))}
          value={values.join('\n')}
          placeholder={simple && name === 'broker'
            ? placeholder
            : examples[name] || 'Enter one value per line'}
          {required}
          aria-describedby={key + '-hint'}
          oninput={(e) => type(e.currentTarget.value)}></textarea>
      {:else}
        <input
          type={field.type === 'private' && !privateText ? 'password' : 'text'}
          id={key}
          spellcheck="false"
          autocomplete="off"
          value={selected}
          {placeholder}
          {required}
          aria-describedby={key + '-hint'}
          oninput={(e) => type(e.currentTarget.value)}
        />
      {/if}
      {#if pathType}
        <button type="button" class="small" onclick={() => pick(pathType)}>
          <Icon name={pathType === 'file' ? 'file' : 'folder'} size={17} />{name === 'target'
            ? 'File'
            : 'Browse'}
        </button>
        {#if name === 'target' || name === 'farm-config'}<button
            type="button"
            class="small"
            onclick={() => pick('folder')}
          >
            Folder
          </button>
        {:else if name === 'job' || (name === 'folders' && command === 'plan')}<button
            type="button"
            class="small"
            onclick={() => pick('file')}
          >
            {name === 'job' ? 'Plan' : 'File'}
          </button>{/if}
      {:else if field.type === 'private'}
        <button
          type="button"
          class="small"
          onclick={() => (privateText = !privateText)}
          aria-pressed={privateText}
        >
          {privateText ? 'Hide' : 'Show'}
        </button>
      {/if}
    </div>
    {#if recentFills.length}
      <details>
        <summary>Recent fills</summary>
        <div class="list">
          {#each recentFills as job}
            <button
              type="button"
              class="row"
              onclick={(e) => {
                update([job.path]);
                e.currentTarget.closest('details')!.open = false;
                document.getElementById(key)?.focus();
              }}
            >
              <Icon name="drives" size={16} />
              <span class="stretch">
                {job.path}<small>
                  {job.active ? 'Running at last check' : 'Check that this fill is running'}
                </small>
              </span>
            </button>
          {/each}
        </div>
      </details>
    {/if}
    {#if name === 'devices' && app.devices.length}
      <div class="cluster">
        {#each app.devices as d}
          <button type="button" class="small" aria-pressed={selected === d.id} onclick={() => update([d.id])}>
            {d.name || d.id}
          </button>
        {/each}
      </div>
    {/if}
  {/if}
  <div id={key + '-hint'} class="smalltext">
    {#if pair}{name === 'relocate'
        ? 'Paste the previous folder and then its new location on separate lines. Nothing is moved.'
        : 'Enter a folder and the associated log on separate lines.'} Repeat for each pair.
    {:else if brief}
      {showHint || brief.length <= 155 ? brief : brief.slice(0, 132).replace(/\s+\S*$/, '') + '…'}
      {#if brief.length > 155}<button type="button" class="link" onclick={() => (showHint = !showHint)}>
          {showHint ? 'Less' : 'More'}
        </button>{/if}
    {:else if field.multi && !simple}One per line.{/if}
  </div>
</div>

<style>
  .row span {
    overflow-wrap: anywhere;
  }
  details {
    font-size: 0.91rem;
  }
  select {
    appearance: none;
    background-color: var(--field);
    padding-right: 34px;
    background-image:
      linear-gradient(45deg, transparent 50%, var(--sub) 50%),
      linear-gradient(135deg, var(--sub) 50%, transparent 50%);
    background-position:
      calc(100% - 19px) 50%,
      calc(100% - 14px) 50%;
    background-size: 5px 5px;
    background-repeat: no-repeat;
  }
  @media (forced-colors: active) {
    select {
      appearance: auto;
      background-image: none;
    }
  }
  .order textarea {
    min-height: var(--h);
    height: var(--h);
    resize: vertical;
  }
  .order textarea:focus {
    height: 86px;
  }
  textarea.masked {
    -webkit-text-security: disc;
  }
  .input-block {
    display: grid;
    gap: 7px;
    align-content: start;
    min-width: 0;
  }
  .field-label {
    gap: 5px;
  }
  .field-label code {
    color: var(--muted);
    font-size: 0.735rem;
  }
  .picker {
    display: flex;
    align-items: stretch;
    gap: 8px;
  }
  .picker .small {
    flex: none;
  }
  textarea {
    min-height: 58px;
  }
  .multiline {
    align-items: flex-start;
  }
  .multiline textarea {
    flex: 1;
  }
  .smalltext:empty {
    display: none;
  }
  .smalltext .link {
    font-size: 0.88rem;
    min-height: 0;
  }
  @media (max-width: 560px) {
    .picker {
      flex-wrap: wrap;
    }
    .picker input,
    .picker textarea {
      flex-basis: 100%;
    }
  }
</style>
