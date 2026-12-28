<script lang="ts">
  import { tick } from 'svelte';
  import PaidPools from './PaidPools.svelte';
  import PaidSource from './PaidSource.svelte';
  import PoolChoice from './PoolChoice.svelte';
  import PrivateRoute from './PrivateRoute.svelte';
  import { app } from './model.svelte';
  import {
    type Fields,
    fieldFor,
    marketSource,
    operations,
    optionsFor,
    matches,
    plots,
    payments,
  } from './catalog';
  import Icon from './Icon.svelte';
  import ModeCard from './ModeCard.svelte';
  import Destinations from './Destinations.svelte';
  import Input from './Input.svelte';

  let command = $derived(app.draft.command);
  let op = $derived(operations[command]);
  let values = $derived(app.draft.values);
  let fill = $derived(command === 'fill');
  let replot = $derived(values.replot?.[0] === 'yes');
  let checkOnly = $derived((fill || command === 'plan') && values.status?.[0] === 'yes');
  let html = $derived(command === 'status' && (values.web?.[0] === 'yes' || values['web-dir']?.[0]));
  let isPlan = $derived(fill && values['plan-only']?.[0] === 'yes');
  let market = $derived(command.startsWith('market '));
  let firewall = $derived(command === 'compute firewall');
  let exactPorts = $derived(firewall && (app.preset === 'live' || !!values.listen));
  const savedPorts = ['directory', 'discovery', 'role'];
  let hiredFiles = $derived(command === 'market hire' && app.preset === 'files');
  const fileOptions = [
    'out',
    'farmer-pk',
    'pool-contract-address',
    'groups',
    'group-members',
    'collection',
    'strength',
    'payment',
  ];
  const fillOptions = ['fill', 'members', 'temp-dir'];
  let hardwareOnly = $derived(command === 'market earn' && values.check?.[0] === 'yes');
  const listingOptions = [
    'public',
    'pool',
    'listen',
    'advertise',
    'auto-settle',
    'allow-wallet',
    'continuous',
    'relay-only',
  ];
  let options = $derived(
    optionsFor(op).filter(
      (k) =>
        app.supportsOption(k, command) &&
        !(hardwareOnly && listingOptions.includes(k)) &&
        !(firewall && (exactPorts ? savedPorts.includes(k) : k === 'listen')) &&
        (command !== 'market hire' || !(hiredFiles ? fillOptions : fileOptions).includes(k))
    )
  );
  // Keep the other delivery mode's fields for switching back, without
  // sending incompatible settings in the quote.
  const held: Fields = {};
  function portMode(exact: boolean) {
    if (exact === exactPorts) return;
    for (const key of exact ? savedPorts : ['listen']) {
      if (values[key]) held[key] = values[key];
      else delete held[key];
      delete values[key];
    }
    for (const key of exact ? ['listen'] : savedPorts) if (held[key]) values[key] = held[key];
    app.alert = '';
    app.preset = exact ? 'live' : '';
  }
  function hireMode(files: boolean) {
    if (files === hiredFiles) return;
    for (const option of files ? fillOptions : fileOptions) {
      if (values[option]) held[option] = values[option];
      else delete held[option];
      delete values[option];
    }
    for (const option of files ? fileOptions : fillOptions) {
      if (held[option]) values[option] = held[option];
    }
    app.alert = '';
    app.preset = files ? 'files' : 'help';
  }
  let browsing = $state(false);
  let route = $derived(hardwareOnly ? undefined : marketSource[command]);
  let picking = $derived(
    command === 'compute join' ||
      command === 'compute plotting add-pool' ||
      command === 'compute plotting remove-pool'
  );
  let lending = $derived(command === 'compute join');
  let allOpen = $state(false);
  let showSearch = $state(false);
  let searchInput = $state<HTMLInputElement>();
  let searching = $derived(showSearch || !!app.filter);
  let hash = $state(false);
  let poolHash = $derived(hash || !!values['pool-ph']?.length);
  let newTargets = $derived(
    (fill || command === 'plan') &&
      !app.draft.farm &&
      !['recover', 'extend', 'saved', 'migration'].includes(app.preset) &&
      !checkOnly &&
      !values['from-plan'] &&
      !values.manifest &&
      values.resume?.[0] !== 'yes'
  );
  let basics = $derived.by(() => {
    let list = [...(op.pos || []), ...(op.quick || [])];
    if (fill) {
      if (app.preset === 'recover')
        list = ['folders', 'resume', 'repair-only', ...(values.relocate ? ['relocate'] : [])];
      else if (app.preset === 'extend') list = ['folders', 'extend', 'leave-free'];
      else if (app.preset === 'saved' || app.preset === 'migration')
        list = ['from-plan', 'farmer-pk', 'pool-contract-address'];
      if (replot && !app.draft.farm && !['recover', 'extend', 'migration'].includes(app.preset))
        list.push('replot-delete-ahead');
    }
    if ((fill || command === 'plot') && poolHash)
      list = list.map((k) => (k === 'pool-contract-address' ? 'pool-ph' : k));
    if (command === 'market hire') {
      list = [
        ...(hiredFiles ? ['out', 'groups', 'farmer-pk', 'pool-contract-address'] : ['fill', 'members']),
        'budget',
        'refund',
      ];
    }
    if (firewall) {
      list = ['firewall', 'from', exactPorts ? 'listen' : 'role'];
      if (values.firewall?.[0] === 'firewalld') list.push('zone');
    }
    if (hardwareOnly) list = ['check', 'devices', 'temp-dir'];
    if (command === 'market estimate' && values.sample?.[0] === 'yes')
      list = list.filter((k) => k !== 'seconds-per-member');
    if (command === 'market estimate' && values['seconds-per-member']?.[0])
      list = list.filter((k) => k !== 'sample');
    return [...new Set([...list, ...(op.required || [])])].filter((k) => options.includes(k) && !inPicker(k));
  });
  function inPicker(name: string) {
    if (newTargets) {
      if (['folders', 'replot', 'discover-farm'].includes(name)) return true;
      if (name === 'discover-drives' && replot && values.inventory?.[0] !== 'yes') return true;
    }
    if (picking) return ['pool', 'poolId', 'invitation', 'broker'].includes(name);
    return !!route && (name === route || name === 'public');
  }
  let shortcuts = $derived.by(() => {
    if (lending)
      return {
        title: 'Resource limits',
        keys: ['offer-backend', 'offer-cpus', 'offer-ram', 'offer-vram', 'offer-slots', 'device'],
      };
    if (command === 'compute configure')
      return {
        title: 'Worker limits',
        keys: ['offer-backend', 'offer-cpus', 'offer-ram', 'offer-vram', 'offer-slots', 'join-policy'],
      };
    if ((fill || command === 'plan') && replot)
      return {
        title: 'Replacement rules',
        keys: [
          'replot-delete-ahead',
          'replot-objective',
          'replot-max-source-files',
          'replot-source-root',
          'replot-exclude-root',
          'chia-root',
          'chia-executable',
        ],
      };
    if (fill || command === 'plan')
      return {
        title: 'Drive and compute options',
        keys: [
          'directory-only',
          'leave-free',
          'max-groups',
          'group-members',
          'compute',
          'devices',
          'pace',
          'plan-only',
          'save-plan',
        ],
      };
    if (['plot', 'batch', 'grow', 'bench'].includes(command))
      return {
        title: 'Plot and device options',
        keys: ['strength', 'group-members', 'collection', 'devices', 'tier', 'temp-dir', 'out', 'warmup'],
      };
    if (command === 'status')
      return { title: 'Inspect this job', keys: ['inspect', 'live', 'web', 'web-dir'] };
    if (command === 'verify')
      return { title: 'Verification options', keys: ['trials', 'devices', 'idle', 'incremental'] };
    if (command === 'market earn')
      return {
        title: 'Pricing and hardware',
        keys: [
          'asset',
          'auto-settle',
          'allow-wallet',
          'devices',
          'max-host-ram',
          'max-vram',
          'temp-dir',
          'check',
        ],
      };
    if (command === 'market hire')
      return {
        title: 'Payment and delivery',
        keys: ['asset', 'max-price', 'max-fee', 'payment', 'deadline', 'provider', 'preview'],
      };
    if (command === 'market estimate')
      return {
        title: 'Costs and margin',
        keys: ['idle-watts', 'upload-mbps', 'cost-per-gb', 'cost-per-hour', 'margin', 'price'],
      };
    return { title: '', keys: [] };
  });
  let common = $derived(shortcuts.keys.filter((k) => options.includes(k) && !basics.includes(k)));
  let sections = $derived.by(() => {
    const groups: Record<string, string[]> = {};
    for (const name of options) {
      if ((fill || newTargets) && name === 'replot') continue;
      if (!searching && (basics.includes(name) || common.includes(name) || inPicker(name))) continue;
      const field = fieldFor(command, name);
      if (app.filter && !matches([name, field.label, field.info, field.section].join(' '), app.filter))
        continue;
      (groups[field.section] ??= []).push(name);
    }
    return Object.entries(groups);
  });
  function overrides(keys: string[]) {
    return keys.filter(
      (k) =>
        values[k]?.some((v) => v.trim()) &&
        !(
          market &&
          ((k === 'network' && values[k][0] === app.marketNetwork) ||
            (k === 'profile' && values[k][0] === app.profile))
        )
    );
  }
  let changed = $derived(overrides(sections.flatMap(([, keys]) => keys)));
  async function search(query = '') {
    app.filter = query;
    showSearch = true;
    await tick();
    searchInput?.focus();
    searchInput?.select();
  }
  let findButton = $state<HTMLButtonElement>();
  export function back() {
    if (browsing) {
      browsing = false;
      return true;
    }
    if (!searching) return false;
    clearSearch();
    return true;
  }
  function clearSearch() {
    app.filter = '';
    showSearch = false;
    allOpen = false;
    void tick().then(() => findButton?.focus({ preventScroll: true }));
  }
  let action = $derived(
    command === 'phone'
      ? 'Show QR code'
      : firewall
        ? 'Preview commands'
        : checkOnly
          ? 'Check status'
          : html
            ? 'Review private page'
            : (command === 'compute approve' || command === 'compute deny') && !values.request?.[0]
              ? 'List pending requests'
              : fill
                ? isPlan
                  ? 'Preview only'
                  : replot
                    ? 'Rehearse replot'
                    : 'Review fill'
                : command === 'market hire'
                  ? 'Review quote'
                  : command === 'market earn'
                    ? 'Check this device'
                    : payments.includes(command)
                      ? 'Review transaction'
                      : command === 'plan'
                        ? 'Build plan'
                        : command === 'status'
                          ? app.preset === 'watch'
                            ? 'Open job'
                            : 'Check status'
                          : command === 'verify'
                            ? 'Run verification'
                            : command === 'doctor'
                              ? 'Run checks'
                              : command === 'market estimate'
                                ? 'Estimate rate'
                                : command === 'market status'
                                  ? 'Read orders'
                                  : command === 'compute discover'
                                    ? 'Search for pools'
                                    : 'Continue'
  );
  function mode(next: boolean) {
    if (next === replot) return;
    values.replot = [next ? 'yes' : 'no'];
    app.alert = '';
    const source = next ? held : values;
    for (const key of Object.keys(source))
      if (key.startsWith('replot-')) {
        (next ? values : held)[key] = source[key];
        delete source[key];
      }
  }
  function submit(e: SubmitEvent) {
    if (browsing) {
      e.preventDefault();
      return;
    }
    if (searching) {
      e.preventDefault();
      clearSearch();
      return;
    }
    e.preventDefault();
    if (values['replot-delete-ahead'] && !values['replot-delete-ahead'][0]?.trim()) {
      app.alert = 'Enter an early deletion limit, such as 200GiB, or choose Wait for replacements.';
      document.getElementById('field-replot-delete-ahead-size')?.focus();
      return;
    }
    for (const [key, lines] of Object.entries(values)) {
      const cleaned = lines.filter((v) => v.trim());
      if (cleaned.length) values[key] = cleaned;
      else delete values[key];
    }
    if (
      fill &&
      (!replot || (values['discover-farm']?.[0] === 'no' && !values['replot-inventory'])) &&
      ![
        'folders',
        'manifest',
        'paths-from',
        'paths0-from',
        'discover-drives',
        'farm-config',
        'from-plan',
      ].some((k) => values[k]) &&
      values['discover-farm']?.[0] !== 'yes' &&
      values.resume?.[0] !== 'yes'
    ) {
      app.alert = 'Add a folder, include Chia’s plot folders or choose a saved job.';
      return;
    }
    if (command === 'status' && !values.job && !values.manifest && !values['from-plan']) {
      app.alert = 'Choose the folder containing the job, its manifest or its review.';
      return;
    }
    if (command === 'market hire' && !hiredFiles && !values.fill) {
      app.alert = 'Choose the folder of a running fill or switch to Buy complete files.';
      document.getElementById('field-fill')?.focus();
      return;
    }
    if (command === 'market save' && !!values.privateLink === !!values.directory) {
      app.alert = 'Choose a pool, paste an invitation or enter a directory. Save one at a time.';
      return;
    }
    if (hardwareOnly) {
      // Switching to a local check keeps the listing in the editor, but the
      // engine must never receive the offer or wallet switches alongside --check.
      const check = { ...values };
      for (const key of listingOptions) delete check[key];
      if (values.continuous?.[0] === 'yes') check['max-members'] ??= ['1024'];
      void app.submit(check);
      return;
    }
    if (market && values.public?.[0] === 'yes' && (values.pool || values.sources || values.source)) {
      app.alert = 'Choose public or use the saved pool or link. Clear one of the two to continue.';
      return;
    }
    if (
      route &&
      (route === 'sources' || command === 'market check') &&
      values.public?.[0] !== 'yes' &&
      !values[route]
    ) {
      app.alert = 'Find a paid pool, choose a saved name or enter a link to continue.';
      return;
    }
    if ((fill || command === 'plot') && values['pool-ph'] && values['pool-contract-address']) {
      app.alert = 'Use either your Plot NFT contract address or its puzzle hash. Clear one to continue.';
      return;
    }
    void app.submit();
  }
</script>

{#if op}
  <form class="stack" onsubmit={submit} autocomplete="off">
    {#if picking && !searching}
      <div hidden={browsing}><PoolChoice {command} /></div>
      {#if lending}<PaidPools bind:browsing />{/if}
    {/if}
    {#if browsing}
      <footer class="form-foot"><button type="button" onclick={back}>Back to volunteer setup</button></footer>
    {:else}
      {#if searching}
        <div class="line">
          <input
            aria-label="Find a setting"
            type="search"
            placeholder="Search by name or --flag"
            bind:this={searchInput}
            bind:value={app.filter}
          />
          <button type="button" class="small" onclick={clearSearch}>Back to setup</button>
        </div>
      {:else}
        {#if !lending && !fill && !['market hire', 'market earn', 'market estimate', 'phone', 'plot'].includes(command)}
          <p>{op.detail}</p>
        {/if}
        {#if fill || newTargets}
          {#if app.draft.farm}
            <div class="banner">
              <Icon name="shield" />
              <div>
                <strong>{replot ? 'Continue the reviewed replot' : 'Update this saved job'}</strong>
                <p>The controller checks the original job and drives again before making changes.</p>
              </div>
            </div>
          {:else}
            <div class="modes" role="group" aria-label="Plotting mode">
              <ModeCard
                icon="drives"
                label="Use free space"
                hint="Keep existing plots."
                active={!replot}
                onclick={() => mode(false)}
              />
              <ModeCard
                icon="swap"
                label="Replot"
                hint={fill ? 'Replace eligible PoS1 plots.' : 'Preview PoS1 replacements.'}
                active={replot}
                caution
                onclick={() => mode(true)}
              />
            </div>
          {/if}
          {#if replot && !fill}
            <p class="hint">This rehearsal shows possible deletions. It leaves your files in place.</p>
          {:else if replot && !app.draft.farm}
            <div class="banner caution">
              <Icon name="alert" />
              <div>
                <strong>Existing PoS1 files can be deleted.</strong>
                <p>Use test drives only. Check the source folders and deletion limits in the rehearsal.</p>
              </div>
            </div>
          {:else if app.preset === 'recover'}<div class="banner">
              <Icon name="shield" />
              <p>
                Open a saved destination to continue. To repair damaged plots, identify the affected files
                first with Verify plots.
              </p>
            </div>
          {:else if app.preset === 'extend'}<div class="banner">
              <Icon name="drives" />
              <p>
                Select one current job directory together with the new drives. Existing groups keep their
                identities.
              </p>
            </div>
          {/if}
        {:else if market}
          {#if command !== 'market demo'}
            <div class="between market-context">
              <span class="cluster">
                <Icon name="test" size={17} />{values.network?.[0] === 'simulator'
                  ? 'Simulator'
                  : 'Testnet11'} ·
                <strong>{values.profile?.[0] || 'default'}</strong> · Test funds only
              </span>
              <button type="button" class="link" onclick={() => search('Settings and presentation')}>
                Change profile
              </button>
            </div>
          {/if}
          {#if command === 'market hire'}
            {#if app.grouped}
              <div class="modes" role="group" aria-label="Delivery">
                <ModeCard
                  icon="workers"
                  label="Help a running fill"
                  hint="Prepay for extra workers."
                  active={!hiredFiles}
                  onclick={() => hireMode(false)}
                />
                <ModeCard
                  icon="drives"
                  label="Buy complete files"
                  hint="Save ready-to-use files."
                  active={hiredFiles}
                  onclick={() => hireMode(true)}
                />
              </div>
            {/if}
          {:else if command === 'market earn'}
            <p class="hint">
              {values.check?.[0] === 'yes'
                ? 'Test this computer without listing it for hire.'
                : 'Set a rate per accepted member. You review the offer before anyone can hire this computer.'}
            </p>
          {:else if command === 'market estimate'}<p>{op.detail}</p>{/if}
          {#if route}
            {#key JSON.stringify([values.profile, values.network])}
              <PaidSource {command} field={route} />
            {/key}
          {/if}
        {:else if command === 'phone'}
          <p>
            {app.grouped
              ? 'Try a practice plot or test lending with a temporary pool. To help your farm, enter its pool address below.'
              : 'Try plotting in the browser, or enter a running pool address to pair the Android worker.'}
          </p>
          <PrivateRoute
            selected={values.address?.[0] || ''}
            choose={(ip) => {
              if (ip) values.address = [ip];
              else delete values.address;
            }}
          />
          <p class="hint">To monitor or manage a job instead, choose My farms → Connect another device.</p>
        {:else if firewall}
          <div class="modes" role="group" aria-label="Which ports?">
            <ModeCard
              icon="connect"
              label="Saved pool"
              hint="Use the configured ports."
              active={!exactPorts}
              onclick={() => portMode(false)}
            />
            <ModeCard
              icon="phone"
              label="Specific ports"
              hint="For this session only."
              active={exactPorts}
              onclick={() => portMode(true)}
            />
          </div>
          <p>
            {exactPorts
              ? 'Enter the other device’s private IP under Allowed peers. Review the commands before running them. Remove the rules when finished.'
              : op.detail}
          </p>
        {/if}
        {#if newTargets}<Destinations />{/if}
        {#if plots.includes(command) || (!hardwareOnly && ['market hire', 'market earn'].includes(command) && values.network?.[0] !== 'simulator')}
          <p class="hint plot-notice">
            <strong class="gold">Testnet11 only.</strong> These plots won’t work on mainnet.
            {#if !market || hiredFiles}Use a v2 Plot NFT. Never enter a seed phrase.{/if}
          </p>
        {/if}
        {#if basics.length}
          <div class={['fields', { order: command === 'market hire' || command === 'market earn' }]}>
            {#each basics as name (name)}
              <Input
                {name}
                {command}
                simple
                required={!!op.required?.includes(name) ||
                  (firewall && (name === 'firewall' || name === 'zone' || name === 'listen'))}
              />
              {#if (name === 'pool-contract-address' || name === 'pool-ph') && options.includes('pool-ph') && !values[name]?.[0]}
                <button type="button" class="link full alternative" onclick={() => (hash = !poolHash)}>
                  {poolHash ? 'Use a contract address' : 'Use a puzzle hash instead'}
                </button>
              {/if}
            {/each}
          </div>
        {/if}
        {#if command === 'status' && !html}
          <label class="check">
            <input
              type="checkbox"
              checked={app.preset === 'watch'}
              onchange={(e) => (app.preset = e.currentTarget.checked ? 'watch' : '')}
            />
            <span>Watch progress<small>Keep this job up to date while it runs.</small></span>
          </label>
        {:else if lending}
          <p class="cluster hint">
            <Icon name="shield" size={16} />Your limits always apply. Lending gives no farm access. Stop
            anytime in Workers.
          </p>
        {:else if fill && !app.draft.farm && !['recover', 'extend'].includes(app.preset)}
          <p class="hint">
            You can review drives without keys. A new fill needs your farmer public key and Plot NFT details.
          </p>
        {/if}
      {/if}
      {#if common.length && !searching}
        <details class="shortcut">
          <summary>
            {shortcuts.title}
            {#if overrides(common).length}
              <span class="mint">
                {overrides(common)
                  .map((k) => fieldFor(command, k).label)
                  .join(' · ')}
              </span>
            {:else if lending}<span class="hint">Automatic · CPU, GPU and memory</span>{/if}
          </summary>
          <div class="fields">
            {#each common as name (name)}<Input {command} {name} simple />{/each}
          </div>
        </details>
      {/if}
      {#if changed.length && !searching}
        <div class="cluster changed">
          <span class="hint">Also set</span>
          {#each changed as k}
            <button type="button" class="small" onclick={() => search('--' + k)}>
              {fieldFor(command, k).label}
            </button>
          {/each}
        </div>
      {/if}
      {#if sections.length}
        <section class="advanced">
          {#snippet groups()}
            {#if sections.length > 1 && !app.filter}
              <button class="link" type="button" onclick={() => (allOpen = !allOpen)}>
                {allOpen ? 'Collapse all' : 'Expand all'}
              </button>
            {/if}
            {#each sections as [group, keys] (group)}
              <details open={allOpen || !!app.filter || sections.length === 1}>
                <summary>{group} <span class="count">{keys.length}</span></summary>
                <div class="fields">
                  {#each keys as name (name)}<Input
                      {name}
                      {command}
                      required={!!op.required?.includes(name)}
                    />{/each}
                </div>
              </details>
            {/each}
          {/snippet}
          {#if searching}
            {@render groups()}
          {:else}
            <details class="more">
              <summary>More settings</summary>
              <p class="hint">Leave optional fields blank to keep your usual settings.</p>
              {@render groups()}
            </details>
          {/if}
        </section>
      {:else if searching}<p>No matches. Try “memory” or an option name.</p>{/if}
      {#if app.alert}<div class="banner error" role="alert">{app.alert}</div>{/if}
      <footer class="form-foot">
        {#if searching}
          <button class="primary" type="button" onclick={clearSearch}>Done</button>
        {:else}
          {#if options.length > 2}<button
              type="button"
              class="link find"
              aria-label="Find a setting"
              title="Find a setting"
              bind:this={findButton}
              onclick={() => search()}
            >
              <Icon name="search" size={16} /><span>Find a setting</span>
            </button>{/if}
          <button type="button" class="flat" onclick={() => app.close()}>Cancel</button>
          <button class="primary" disabled={app.sending || !app.available}>
            {#if app.sending}<span class="wait"></span>{/if}{action}<Icon name="arrow" size={17} />
          </button>
        {/if}
      </footer>
    {/if}
  </form>
{/if}

<style>
  .plot-notice {
    text-wrap: pretty;
  }
  .modes {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 270px), 1fr));
    gap: 10px;
  }
  .fields {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 17px 20px;
  }
  .fields :global(.full) {
    grid-column: 1/-1;
  }
  .fields.order {
    row-gap: 12px;
  }
  .alternative {
    justify-self: start;
    margin-top: -10px;
  }
  .find {
    margin-right: auto;
  }
  .market-context {
    color: var(--gold);
    font-size: 0.95rem;
  }
  details {
    border-top: 1px solid var(--line);
    padding-block: 5px;
  }
  .shortcut + .advanced {
    margin-top: calc(-1 * var(--gap));
  }
  .shortcut summary,
  .more > summary {
    font-weight: 700;
  }
  .shortcut summary span {
    margin-left: 6px;
    font-size: 0.9rem;
    font-weight: 500;
  }
  details .fields {
    padding: 10px 0 16px;
  }
  summary .count {
    margin-left: 4px;
  }
  .changed button {
    white-space: normal;
  }
  @media (max-width: 475px) {
    .find {
      min-width: 44px;
    }
    .find span {
      display: none;
    }
    .form-foot .flat {
      padding-inline: 7px;
    }
    .market-context {
      gap: 4px;
      font-size: 0.88rem;
    }
    .market-context button {
      font-size: 0.88rem;
    }
  }
  @media (max-width: 620px) {
    .fields {
      grid-template-columns: 1fr;
    }
  }
</style>
