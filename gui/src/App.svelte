<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { app, now } from './model.svelte';
  import { nav, titles } from './catalog';
  import Icon from './Icon.svelte';
  import Overview from './Overview.svelte';
  import Farms from './Farms.svelte';
  import Work from './Work.svelte';
  import Dialog from './Dialog.svelte';
  import mark from '../../site/assets/mark.svg';

  const compactNav = [
    { id: 'overview', title: 'Overview', icon: 'overview', label: '' },
    { id: 'farms', title: 'My farms', icon: 'farm', label: '' },
    { id: 'settings', title: 'Settings', icon: 'settings', label: '' },
    { id: 'guide', title: 'Help', icon: 'help', label: '' },
  ];
  const examples: Record<string, number> = {
    jobs: 0,
    drives: 1,
    workers: 2,
    pools: 2,
    activity: 7,
    guide: 0,
  };
  const tourNav = nav.filter((item) => item.id === 'overview' || item.id === 'market' || item.id in examples);
  let localNav = $derived(app.tour || app.local);
  let farmTools = $derived(app.tour || app.grouped);
  let navigation = $derived(
    app.tour
      ? tourNav
      : !localNav
        ? compactNav
        : farmTools
          ? nav
          : nav.filter((item) => !['drives', 'pools'].includes(item.id))
  );
  let searchLabel = $derived(app.tour ? 'View examples' : 'Find a feature');
  let tourLabel = $derived(app.page === 'market' ? 'Testnet11 demo' : 'Fictional farm');
  let title = $derived(
    app.page === 'workers' && !farmTools ? 'Phone sessions' : titles[app.page] || 'xchplot2'
  );
  // Keep the same Workers instance when it opens a specific pool tab.
  let section = $derived(app.page === 'pools' ? 'workers' : app.page);
  function loadSection(page: string) {
    if (page === 'workers') return import('./Workers.svelte');
    if (page === 'market') return import('./Market.svelte');
    if (page === 'resources') return import('./Resources.svelte');
    return import('./Library.svelte');
  }
  let counts = $derived<Record<string, number>>({
    jobs: app.tour
      ? 1
      : app.active.filter((t) => ['fill', 'plot', 'batch', 'grow', 'resume'].includes(t.command)).length,
    drives: app.tour ? 12 : app.chosen?.summary.drives,
    workers: app.tour
      ? 4
      : app.active.filter((t) => t.command === (app.grouped ? 'compute join' : 'phone')).length,
    activity: app.tour ? 0 : app.active.length,
  });
  let pair = $derived(app.live[app.remoteId]);
  let menuButton: HTMLButtonElement;
  let closeButton: HTMLButtonElement;
  onMount(() => {
    void app.init();
    const timer = setInterval(() => {
      if (!document.hidden) app.time = now();
    }, 5000);
    const desktop = matchMedia('(min-width:1021px)');
    const resetMenu = () => (app.sidebar = false);
    desktop.addEventListener('change', resetMenu);
    return () => {
      desktop.removeEventListener('change', resetMenu);
      clearInterval(timer);
    };
  });
  $effect(() => {
    const node = document.documentElement;
    node.dataset.theme = app.prefs.theme;
    node.dataset.density = app.prefs.compact ? 'compact' : 'regular';
    node.dataset.motion = app.prefs.motion ? 'on' : 'off';
  });
  $effect(() => {
    const task = app.selectedMonitor;
    if (task) void app.fetchProgress(task);
  });
  async function toggleMenu(open: boolean) {
    app.sidebar = open;
    await tick();
    (open ? closeButton : menuButton).focus();
  }
  async function go(page: string) {
    // Remove inert before app.go moves focus and starts loading the next section.
    if (app.sidebar) await toggleMenu(false);
    if (app.tour && page in examples) app.showTour(examples[page]);
    else app.go(page);
  }
  async function search() {
    // The dialog needs a visible focus target when the drawer closes.
    if (app.sidebar) await toggleMenu(false);
    if (app.tour) app.showTour(0);
    else app.show('search');
  }
  function keyboard(e: KeyboardEvent) {
    if (e.defaultPrevented || e.isComposing) return;
    if (e.key === 'Escape' && app.sidebar) {
      void toggleMenu(false);
      return;
    }
    // WebKit consumes Escape even when a search field has nothing left to clear.
    if (
      e.key === 'Escape' &&
      app.sheet &&
      !app.sending &&
      e.target instanceof HTMLInputElement &&
      e.target.type === 'search' &&
      !e.target.value
    ) {
      e.preventDefault();
      app.close();
      return;
    }
    if (
      app.sheet ||
      !localNav ||
      e.target instanceof HTMLInputElement ||
      e.target instanceof HTMLTextAreaElement ||
      e.target instanceof HTMLSelectElement
    )
      return;
    if (e.key === '/' || ((e.metaKey || e.ctrlKey) && e.key === 'k')) {
      e.preventDefault();
      void search();
    }
    if (e.key === '?') {
      e.preventDefault();
      go('guide');
    }
  }
  async function focusFarm() {
    if (app.sidebar) await toggleMenu(false);
    if (app.tour) app.leaveTour();
    else app.go('farms');
  }
</script>

<svelte:window onkeydown={keyboard} onhashchange={() => app.invitationChanged()} />
<svelte:document
  onvisibilitychange={() => {
    app.visible = !document.hidden;
    if (!document.hidden && app.selected && app.local) void app.loadFarm(app.selected);
  }}
/>
<svelte:head><title>{title} · xchplot2</title></svelte:head>

<a class="skip" href="#content" inert={app.sidebar}>Skip to content</a>
{#snippet logo()}
  <button
    class="wordmark bare"
    onclick={() => go(localNav || app.remoteId ? 'overview' : 'farms')}
    aria-label="xchplot2 home"
  >
    <img src={mark} width="31" height="31" alt="" /><span>xchplot<span class="accent">2</span></span>
  </button>
{/snippet}
{#if app.sidebar}<button
    class="shade bare"
    type="button"
    aria-label="Close navigation"
    tabindex="-1"
    onclick={() => toggleMenu(false)}
  ></button>{/if}
<aside id="navigation" class={{ shown: app.sidebar }} aria-label="Application">
  <div class="rail-head between">
    {@render logo()}
    <button
      class="bare mobile"
      bind:this={closeButton}
      aria-label="Close menu"
      onclick={() => toggleMenu(false)}
    >
      <Icon name="close" />
    </button>
  </div>
  <button
    class="location"
    title={app.tour ? 'Cedar Farm' : app.farmName}
    onclick={focusFarm}
    aria-label={app.tour ? 'Return to the live app' : 'My farms · ' + app.farmName}
  >
    <span class="tile mint"><Icon name="farm" /></span>
    <span class="stretch truncate">
      <b>
        {app.tour
          ? 'Cedar Farm'
          : app.remoteId
            ? app.farmName
            : app.features.local
              ? app.farmName
              : 'My farms'}
      </b>
      <small>
        {app.tour
          ? 'Fictional farm'
          : app.remoteId
            ? pair?.pending
              ? 'Approval pending'
              : pair?.role || 'Remote'
            : app.local
              ? 'Local controller'
              : 'Paired devices'}
      </small>
    </span><Icon name="down" size={15} />
  </button>
  <nav aria-label="Main">
    {#each navigation as item}
      {#if item.label}<span class="label">{item.label}</span>{/if}
      {#if item.id !== 'overview' || localNav || app.remoteId}
        <button
          aria-current={app.page === item.id ? 'page' : undefined}
          class={{ market: item.id === 'market' }}
          onclick={() => go(item.id)}
        >
          <Icon name={item.id === 'workers' && !farmTools ? 'phone' : item.icon} size={18} /><span
            class="stretch"
          >
            {item.id === 'workers' && !farmTools ? 'Phone sessions' : item.title}
          </span>
          {#if localNav && counts[item.id] > 0}<span class="count">{counts[item.id]}</span>{/if}
        </button>
      {/if}
    {/each}
  </nav>
  {#if localNav}
    <div class="rail-foot">
      <button class="find" aria-label={searchLabel} aria-keyshortcuts="/" onclick={search}>
        <Icon name={app.tour ? 'book' : 'search'} size={18} /> <span class="stretch">{searchLabel}</span><kbd>
          /
        </kbd>
      </button>
      <div class="between">
        {#if app.tour}
          <button class="bare gold" onclick={focusFarm}><Icon name="back" size={16} />Exit tour</button>
        {:else}
          <button class="bare" onclick={() => go('farms')}><Icon name="farm" size={16} />My farms</button>
        {/if}
        <div class="line">
          <button class="bare" title="Help" aria-label="Help" onclick={() => go('guide')}>
            <Icon name="help" size={17} />
          </button>
          {#if !app.tour}<button
              class="bare"
              title="Settings"
              aria-label="Settings"
              onclick={() => go('settings')}
            >
              <Icon name="settings" size={17} />
            </button>{/if}
        </div>
      </div>
    </div>
  {/if}
</aside>
<div class="mobile top between" inert={app.sidebar}>
  <div class="line">
    <button
      class="round flat"
      bind:this={menuButton}
      aria-label="Open menu"
      aria-expanded={app.sidebar}
      aria-controls="navigation"
      onclick={() => toggleMenu(true)}
    >
      <Icon name="menu" size={23} />
    </button>{@render logo()}
  </div>
  {#if app.tour}
    <button class="bare gold" aria-label={'Exit tour · ' + tourLabel} onclick={() => app.leaveTour()}>
      <span class="truncate">{tourLabel}</span><Icon name="close" size={16} />
    </button>
  {:else if app.page === 'farms'}
    <button class="bare" onclick={() => go('guide')}><Icon name="help" />Help</button>
  {:else}
    <button class="bare" aria-label="My farms" onclick={focusFarm}>
      <Icon name="farm" /><span class="truncate">{app.remoteId ? app.farmName : 'My farms'}</span>
    </button>
  {/if}
</div>

<main id="content" tabindex="-1" inert={app.sidebar}>
  {#if !app.loaded}
    <div class="line muted"><span class="wait"></span>Opening xchplot2…</div>
  {:else}
    <header class="between">
      <div class="flow">
        <h1>{title}<span class="accent">.</span></h1>
        {#if app.tour}
          <button
            class="tag gold tour"
            aria-label={'Exit tour · ' + tourLabel}
            onclick={() => app.leaveTour()}
          >
            <Icon name="test" size={15} />{tourLabel}
            <Icon name="close" size={14} />
          </button>
        {:else if app.local && app.page === 'market'}
          <span class="tag gold"><Icon name="test" size={15} />Test funds only</span>
        {/if}
      </div>
      <div class="actions">
        {#if app.page === 'farms'}
          <button class="primary" onclick={() => app.show('pair')}>
            <Icon name="connect" />Connect to a farm
          </button>
        {:else if localNav}
          {#if app.page === 'market'}
            <button onclick={() => app.run('market demo')}>
              <Icon name="play" size={16} />Try both sides
            </button>
          {:else if app.page === 'workers' || app.page === 'pools'}
            {#if farmTools}
              <button disabled={!app.available && !app.tour} onclick={() => app.run('compute discover')}>
                <Icon name="wave" />Find pools
              </button>
              {#if app.page === 'pools' || app.workerTab !== 'This device'}
                <button
                  class="primary"
                  disabled={!app.available && !app.tour}
                  onclick={() =>
                    app.page === 'workers'
                      ? app.form('compute join', {}, 'nearby')
                      : app.form('compute create')}
                >
                  <Icon name="add" />{app.page === 'workers' ? 'Lend this device' : 'Create pool'}
                </button>{/if}
            {/if}
          {:else if app.page === 'connect'}
            <button onclick={() => app.go('farms')}><Icon name="back" />My farms</button>
          {:else if ['overview', 'jobs', 'drives', 'activity', 'resources'].includes(app.page)}
            {#if farmTools && app.page === 'overview'}
              <button
                onclick={() => {
                  if (app.tour) app.showTour(2);
                  else {
                    app.workerTab = 'Add worker';
                    app.go('workers');
                  }
                }}
              >
                <Icon name="connect" />Add worker
              </button>
            {:else if farmTools}
              <button onclick={() => app.openJob()}><Icon name="folder" />Open job</button>
            {/if}
            <button class="primary" onclick={() => (app.tour ? app.showTour(0) : app.show('new'))}>
              <Icon name="add" />New job
            </button>
          {:else if app.page !== 'settings'}
            <button onclick={search}><Icon name="search" />Find a feature</button>
          {/if}
        {:else if app.remoteId}
          <button onclick={() => app.go('farms')}><Icon name="farm" />My farms</button>
        {/if}
      </div>
    </header>
    {#if app.alert && !app.sheet}
      <div class="banner error" role="alert">
        <Icon name="alert" /><span class="stretch">{app.alert}</span><button
          class="bare"
          aria-label="Dismiss"
          onclick={() => (app.alert = '')}
        >
          <Icon name="close" />
        </button>
      </div>
    {/if}
    {#if !app.tour && app.local && (app.unavailable || app.snapshot.error || app.snapshot.warning)}
      <div class="banner error" role="status">
        <Icon name="alert" />
        <div class="stretch">
          <strong>
            {app.unavailable
              ? 'Controller disconnected'
              : app.snapshot.error
                ? 'Plotter unavailable'
                : 'Check app storage'}
          </strong>
          <p>{app.unavailable || app.snapshot.error || app.snapshot.warning}</p>
          {#if app.unavailable}<p>
              Showing last confirmed activity. Reconnecting automatically. Existing jobs may still be running.
            </p>{/if}
        </div>
      </div>
    {/if}
    {#if app.page === 'farms' || app.page === 'connect' || (!localNav && !['guide', 'settings'].includes(app.page))}
      <Farms />
    {:else if app.page === 'overview'}
      <Overview />
    {:else if app.page === 'jobs' || app.page === 'drives' || app.page === 'activity'}
      {#key app.page}<Work />{/key}
    {:else}
      {#await loadSection(section)}
        <div class="line muted" role="status"><span class="wait"></span>Opening {title}…</div>
      {:then page}
        <page.default />
      {:catch}
        <div class="banner error" role="alert">Could not load {title}. Reopen xchplot2 and try again.</div>
      {/await}
    {/if}
  {/if}
</main>
{#if app.sheet}<Dialog />{/if}
{#if app.toast && !app.sheet}<div class="toast" role="status">{app.toast}</div>{/if}

<style>
  .skip {
    position: fixed;
    z-index: 8;
    top: -100px;
    left: 12px;
    background: var(--surface);
    padding: 12px;
  }
  .skip:focus {
    top: 12px;
  }
  aside {
    width: var(--rail);
    background: var(--nav);
    border-right: 1px solid var(--line);
    padding: 27px 15px 19px;
    position: fixed;
    inset: 0 auto 0 0;
    display: flex;
    flex-direction: column;
    gap: 18px;
    overflow: auto;
    z-index: 4;
  }
  .rail-head {
    padding: 0 8px 7px;
  }
  .wordmark {
    font-weight: 900;
    letter-spacing: -0.035em;
    font-size: 1.91rem;
    line-height: 1;
    gap: 0.2em;
    white-space: nowrap;
  }
  .wordmark img {
    transform: translateY(0.046em);
  }
  .location,
  .find {
    justify-content: flex-start;
    text-align: left;
    min-height: 62px;
    border-radius: 11px;
    padding: 9px 10px;
    border-color: var(--line);
    background: var(--surface);
  }
  .location {
    gap: 8px;
    flex: none;
  }
  .location b {
    display: block;
    text-overflow: ellipsis;
    overflow: hidden;
    font-size: 0.95rem;
  }
  .location small {
    display: block;
    font-weight: 400;
    margin-top: 3px;
    font-size: 0.86rem;
    white-space: normal;
  }
  .location .tile {
    width: 34px;
    height: 34px;
    border-radius: 8px;
  }
  nav {
    display: flex;
    flex-direction: column;
    overflow: auto;
    min-height: 118px;
    gap: 3px;
    padding: 6px;
    margin: -6px;
    scroll-padding: 6px;
  }
  nav button {
    flex: none;
    border: 0;
    border-radius: 8px;
    background: none;
    color: var(--sub);
    justify-content: flex-start;
    text-align: left;
    padding: 11px 13px;
    min-height: 44px;
    font-size: 0.96rem;
    gap: 12px;
  }
  nav button[aria-current] {
    background: var(--greenbg);
    color: var(--mint);
  }
  nav .market :global(.icon) {
    color: var(--gold);
  }
  nav .market[aria-current] {
    background: var(--goldbg);
    color: var(--gold);
  }
  nav .label {
    padding: 17px 13px 7px;
    font-size: 0.69rem;
  }
  .rail-foot {
    margin-top: auto;
    padding-top: 10px;
    display: grid;
    gap: 12px;
  }
  .rail-foot > .between {
    padding: 17px 6px 3px;
    border-top: 1px solid var(--line);
    color: var(--sub);
    gap: 8px;
  }
  .rail-foot .bare {
    font-size: 0.93rem;
    font-weight: 400;
    min-width: 28px;
    min-height: 28px;
  }
  .rail-foot .line {
    gap: 6px;
  }
  .find {
    min-height: 39px;
    background: transparent;
    color: var(--sub);
    font-size: 0.9rem;
    font-weight: 400;
    gap: 8px;
    padding: 7px 10px;
    border-radius: 9px;
  }
  kbd {
    border: 1px solid var(--edge);
    padding: 2px 5px;
    border-radius: 5px;
  }
  main {
    margin-left: var(--rail);
    max-width: 1950px;
    display: grid;
    gap: var(--gap);
    padding: clamp(24px, 2vw, 38px) var(--pad) 42px;
    grid-template-columns: minmax(0, 1fr);
    outline: none;
  }
  header {
    margin-bottom: 6px;
  }
  button.tour {
    border-color: transparent;
    min-height: 32px;
  }
  button.tour:hover:not(:disabled) {
    background: var(--goldbg);
    border-color: var(--gold);
  }
  .toast {
    position: fixed;
    z-index: 8;
    inset: auto 24px max(24px, env(safe-area-inset-bottom)) auto;
    background: var(--ink);
    color: var(--ground);
    border-radius: 10px;
    padding: 15px 18px;
    font-weight: 700;
    max-width: min(420px, 88vw);
    box-shadow: 0 12px 32px #020a1b55;
  }
  .mobile,
  .shade {
    display: none;
  }
  @media (min-width: 2195px) {
    main {
      margin: auto;
      padding-left: calc(var(--rail) + var(--pad));
      max-width: 2200px;
    }
  }
  @media (min-width: 1021px) and (max-height: 945px) {
    aside {
      padding: 20px 12px 12px;
      gap: 12px;
    }
    nav button {
      min-height: clamp(34px, 4.3vh, 40px);
      padding: 6px 12px;
    }
    nav .label {
      padding: 11px 12px 4px;
    }
    .rail-head {
      padding-bottom: 3px;
    }
    .rail-foot {
      padding-top: 2px;
    }
    .rail-foot > .between {
      padding: 8px 4px 0;
    }
    main {
      padding-block: clamp(19px, 2.8vh, 26px);
    }
    header {
      margin-bottom: 2px;
    }
  }
  @media (min-width: 1021px) and (max-height: 780px) {
    aside {
      padding-block: 12px;
      gap: 8px;
    }
    nav {
      gap: 1px;
    }
    nav button {
      min-height: 32px;
      padding: 6px 12px;
    }
    nav .label {
      padding: 8px 12px 3px;
    }
    .rail-foot {
      gap: 7px;
    }
    .rail-foot > .between {
      padding: 6px;
    }
  }
  @media (max-width: 1020px) {
    aside {
      display: none;
      width: min(298px, 90vw);
      padding-top: max(12px, env(safe-area-inset-top));
      padding-bottom: max(12px, env(safe-area-inset-bottom));
      padding-left: max(15px, env(safe-area-inset-left));
      gap: 12px;
    }
    aside.shown {
      display: flex;
      overscroll-behavior: contain;
    }
    :global(html:has(aside.shown)) {
      overflow: hidden;
    }
    .rail-head {
      padding-bottom: 0;
    }
    .rail-foot {
      gap: 9px;
      padding-top: 0;
    }
    .rail-foot > .between {
      padding: 7px 0 0;
    }
    .rail-head .mobile,
    .rail-foot .bare {
      min-width: 44px;
      min-height: 44px;
    }
    .find,
    .top .bare {
      min-height: 44px;
    }
    .mobile {
      display: flex;
    }
    .top {
      padding: max(6px, env(safe-area-inset-top)) max(16px, env(safe-area-inset-right)) 6px
        max(8px, env(safe-area-inset-left));
      background: var(--nav);
      border-bottom: 1px solid var(--line);
      gap: 5px;
      flex-wrap: nowrap;
    }
    .top > .bare {
      min-width: 0;
      max-width: 38vw;
    }
    .top .line {
      gap: 5px;
      min-width: 0;
    }
    .top .wordmark {
      font-size: 1.57rem;
    }
    .top img {
      width: 26px;
      height: 26px;
    }
    button.tour {
      display: none;
    }
    .shade.bare {
      display: block;
      position: fixed;
      inset: 0;
      background: #060914bb;
      z-index: 3;
      border: 0;
      border-radius: 0;
    }
    main {
      margin: 0;
      padding: 18px max(var(--pad), env(safe-area-inset-right)) calc(28px + env(safe-area-inset-bottom))
        max(var(--pad), env(safe-area-inset-left));
    }
  }
  @media (max-width: 530px) {
    header {
      gap: 14px;
      margin-bottom: 1px;
    }
    header .actions:not(:empty) {
      width: 100%;
      flex-wrap: wrap;
    }
    header .actions button {
      flex: 1 0 auto;
      max-width: 100%;
    }
    header .flow {
      gap: 7px;
    }
  }
</style>
