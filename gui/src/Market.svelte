<script lang="ts">
  import { app } from './model.svelte';
  import type { Reading } from './bridge';
  import { count, age } from './format';
  import { fillDestination, byProfile } from './market';
  import Icon from './Icon.svelte';
  import ModeCard from './ModeCard.svelte';
  import Cards from './Cards.svelte';
  import TaskList from './TaskList.svelte';
  import Offers from './Offers.svelte';
  import Illustration from './Illustration.svelte';

  const views = [
    ['bag', 'Buy'],
    ['gpu', 'Sell'],
    ['calc', 'Price calculator'],
    ['receipt', 'Orders'],
    ['globe', 'Pools & rooms'],
  ];
  const example = [
    {
      name: 'Birch',
      device: 'RTX 4080',
      route: 'Switchboard',
      strength: 2,
      capacity: 12,
      price: '0.0008',
      asset: 'TXCH',
    },
    {
      name: 'Tide',
      device: 'RX 7900 XT',
      route: 'Coast',
      strength: 2,
      capacity: 8,
      price: '0.0008',
      asset: 'TXCH',
    },
    {
      name: 'Amber',
      device: 'Arc B580',
      route: 'Switchboard',
      strength: 2,
      capacity: 16,
      price: '0.0012',
      asset: 'TXCH',
    },
    {
      name: 'Fir',
      device: 'RTX 4090',
      route: 'North',
      strength: 3,
      capacity: 4,
      price: '0.0014',
      asset: 'TXCH',
    },
  ];
  let paid = $derived(app.snapshot.tasks.filter((t) => t.command.startsWith('market ')));
  let estimates = $derived(paid.filter((t) => t.command === 'market estimate'));
  let advanced = $state(false);
  let profile = $state('');
  let network = $state('');
  let strength = $state('');
  let asset = $state('');
  const commands: Record<string, string[]> = {
    Buy: ['market hire', 'market resume', 'market offers', 'market demo'],
    Sell: ['market earn', 'market settle'],
    Orders: [
      'market status',
      'market resume',
      'market settle',
      'market undo',
      'market refund',
      'market cancel',
      'market hire',
      'market earn',
    ],
    'Pools & rooms': [
      'market room',
      'market pool',
      'market save',
      'market find',
      'market forget',
      'market check',
    ],
  };
  let tasks = $derived(paid.filter((t) => commands[app.market]?.includes(t.command)));
  let destination = $derived(fillDestination());
  let preferFill = $derived(
    app.tour || (app.grouped && !!destination && app.chosen?.fresh && app.chosen.summary.active)
  );
  let listing = $derived(app.listings[app.profile + '@' + app.marketNetwork]);
  let offers = $derived<Reading[]>(app.tour ? example : listing?.offers || []);
  let visible = $derived(
    offers.filter(
      (row) =>
        (!strength || String(row.strength) === strength) &&
        (!asset || (row.asset === 'TXCH' ? 'TXCH' : 'CAT') === asset)
    )
  );
  function to(name: string) {
    app.market = name;
    advanced = false;
  }
  function hire(files = false) {
    if (app.tour) return app.showTour(4);
    app.form(
      'market hire',
      {
        ...(!files && destination ? { fill: [destination] } : {}),
      },
      files ? 'files' : 'help'
    );
  }
</script>

<div class="tabs" role="group" aria-label="Paid compute">
  {#each views as [icon, name]}
    <button aria-pressed={app.market === name} onclick={() => to(name)}>
      <Icon name={icon} size={17} />{name}
    </button>
  {/each}
</div>

{#if !app.tour}
  <div class="between">
    <div class="cluster hint">
      <Icon name="lock" size={16} /><strong>
        {app.marketNetwork === 'testnet11' ? 'Testnet11' : 'Simulator'}
      </strong>
      · Profile <b class="ink">{app.profile}</b> · TXCH or test CAT
    </div>
    <button
      class="link"
      aria-expanded={advanced}
      onclick={() => {
        advanced = !advanced;
        profile = app.profile;
        network = app.marketNetwork;
      }}
    >
      <Icon name="sliders" size={15} />Profile &amp; network
    </button>
  </div>
  {#if advanced}
    <form
      class="panel actions"
      onsubmit={(e) => {
        e.preventDefault();
        app.profile = profile;
        app.marketNetwork = network;
        strength = '';
        asset = '';
        advanced = false;
      }}
    >
      <label class="tight stretch">
        Profile name<input
          bind:value={profile}
          required
          maxlength="48"
          pattern="[a-z0-9][a-z0-9\-]*"
          placeholder="default"
          spellcheck="false"
        />
      </label>
      <label class="tight stretch">
        Test network<select bind:value={network}>
          <option value="testnet11">Testnet11</option><option value="simulator">Simulator</option>
        </select>
      </label>
      <button class="primary">Apply to new actions</button>
      <p class="hint">
        Use lowercase letters, digits and hyphens. Profiles keep separate orders and invitations. Running
        tasks keep their settings.
      </p>
      {#if network === 'simulator'}<p class="hint">
          You need a simulated node to trade. Choose Try both sides for a demo without a wallet.
        </p>{/if}
    </form>
  {/if}
{/if}
{#if app.market === 'Buy'}
  <section class="hero buyer">
    <div class="stack">
      <h2 class="display">Hire a plotter<span class="mint">.</span></h2>
      {#if !app.grouped && !app.tour}
        <p>
          Buy single-member files. To speed up a fill, open the app on the Linux or Windows computer running
          it.
        </p>
      {:else}
        <p>
          Buy complete plot files or speed up a running fill. You’ll see the price and fees before you
          reserve.
        </p>
        {#if destination && preferFill}<p class="hint">
            <strong>{app.farmName}</strong> can assign work for any of its drives.
          </p>{/if}
      {/if}
      <div class="actions">
        {#if preferFill}
          <button class="primary" onclick={() => hire()}>Help my fill <Icon name="arrow" /></button>
        {/if}
        <button class={{ primary: !preferFill }} onclick={() => hire(true)}>
          <Icon name="drives" />Buy plot files
        </button>
        {#if app.grouped && !preferFill}
          <button onclick={() => hire()}>Help my fill <Icon name="arrow" /></button>
        {/if}
      </div>
    </div>
    <div class="art">
      <Illustration
        name="exchange"
        alt="Remote work reaches the buyer. Payment for accepted work goes to the provider."
      />
      <div class="legend cluster hint">
        <span class="cluster mint"><i class="dot"></i>Verified work</span><span class="cluster gold">
          <i class="dot"></i>Payment to seller
        </span>
      </div>
    </div>
  </section>
  <section class="panel stack">
    <div class="between">
      <div class="cluster">
        <h2>Offers</h2>
        <span class="count">{count(visible.length)}</span>
        {#if listing && !app.tour}<span class="hint">Checked {age(listing.time, app.time)}</span>{/if}
      </div>
      <div class="cluster">
        {#if offers.length}
          <select aria-label="Filter by strength" bind:value={strength}>
            <option value="">All strengths</option>
            {#each [...new Set(offers.map((o) => o.strength))] as level}<option value={String(level)}>
                Strength {level}
              </option>{/each}
          </select>
          <div class="segment" role="group" aria-label="Asset">
            {#each ['', 'TXCH', 'CAT'] as value}<button
                aria-pressed={asset === value}
                onclick={() => (asset = value)}
              >
                {value || 'All'}
              </button>{/each}
          </div>
        {/if}
        {#if !app.tour}<button
            class="small"
            disabled={app.sending || !app.available}
            onclick={() => app.run('market offers', { ...byProfile(), public: ['yes'] })}
          >
            <Icon name="reload" size={16} />Public offers
          </button>{/if}
      </div>
    </div>
    {#if offers.length}
      <Offers rows={visible} network={app.marketNetwork} profile={app.profile} />
      {#if offers.length > 1}
        <details>
          <summary>Split work across sellers</summary>
          <p class="hint">
            Leave Provider blank to use the lowest prices first. Sellers with the same price share the work.
            Each seller gets a separate order.
          </p>
        </details>
      {/if}
    {:else}
      <p class="hint">
        {listing
          ? 'No sellers are available here. Try another pool or check again later.'
          : 'Compare public prices or use a saved name or invitation. Checking prices is free.'}
      </p>
    {/if}
    <div class="between">
      <button class="link" onclick={() => app.form('market offers')}>
        Compare offers <Icon name="quote" size={16} />
      </button>
      <button class="link" onclick={() => to('Pools & rooms')}>
        Pools &amp; invitations <Icon name="arrow" size={16} />
      </button>
    </div>
  </section>
{:else if app.market === 'Sell'}
  <section class="panel stack">
    <h2>Sell plotting time</h2>
    <p>Start with one member. Check your price, payout address and device before you publish.</p>
    <p class="hint">A public offer shows everyone your provider ID, price and payout address.</p>
    <div class="actions">
      <button class="primary" onclick={() => (app.tour ? app.showTour(5) : app.form('market earn'))}>
        <Icon name="gpu" />Offer this computer
      </button>
      <button onclick={() => to('Price calculator')}><Icon name="calc" />Estimate a price</button>
      <button onclick={() => app.form('market earn', { check: ['yes'] })}>Check hardware only</button>
    </div>
  </section>
  <details class="panel">
    <summary>Sell continuously</summary>
    <div class="stack">
      <p>
        After each prepaid order, the seller automatically submits the payout and waits for confirmation. The
        member limit resets for each order. Choose Stop safely on the running offer to pause.
      </p>
      <div>
        <button onclick={() => app.form('market earn', { continuous: ['yes'] })}>
          Set up continuous selling
        </button>
      </div>
    </div>
  </details>
  <details class="panel">
    <summary>Claim a payout or resume selling</summary>
    <div class="stack">
      <p>
        Review the buyer’s receipts and claim payment before the refund deadline. To continue an interrupted
        order, use the same profile, price, payout address and hardware limits.
      </p>
      <div><button onclick={() => to('Orders')}>Review orders <Icon name="arrow" /></button></div>
    </div>
  </details>
{:else if app.market === 'Price calculator'}
  <section class="panel stack">
    <div class="line">
      <span class="tile gold big"><Icon name="calc" size={24} /></span>
      <h2>What should I charge?</h2>
    </div>
    <p>
      Enter your time per member or time a temporary file here. Add upload speed and electricity costs to find
      your break-even price. You choose the value of the test coins.
    </p>
    <div class="grid">
      <ModeCard
        icon="calc"
        label="Calculate my rate"
        hint="Use a plotting time you already know."
        onclick={() => app.form('market estimate')}
      />
      <ModeCard
        icon="time"
        label="Time one file"
        hint="Measure this computer before pricing."
        onclick={() => app.form('market estimate', { sample: ['yes'] })}
      />
    </div>
  </section>
  {#if !app.tour && estimates.length}<section class="panel">
      <h2>Recent estimates</h2>
      <TaskList tasks={estimates} limit={5} />
    </section>{/if}
{:else if app.market === 'Orders'}
  <section class="panel stack">
    <div class="between">
      <div class="tight">
        <h2>Saved orders</h2>
        <p class="hint">Open an order to continue delivery, claim a payout or request a refund.</p>
      </div>
      <div class="actions">
        <button class="primary" onclick={() => app.run('market status', byProfile())}> Read orders </button>
        <button onclick={() => app.form('market status', { chain: ['yes'] })}> Check against node </button>
      </div>
    </div>
    <div class="banner caution">
      <Icon name="shield" />
      <div>
        <b>Already sent funds?</b>
        <p>Check your node before retrying. Do not pay twice.</p>
      </div>
    </div>
  </section>
  <details class="panel">
    <summary>Use an order ID to resume, cancel or review a payment</summary>
    <Cards
      rows
      actions={[
        'market status',
        'market resume',
        'market cancel',
        'market undo',
        'market settle',
        'market refund',
      ]}
    />
  </details>
  <details class="panel">
    <summary>Interrupted order or duplicate deposit?</summary>
    <div class="stack">
      <p>
        Check each coin ID and deadline against your node. Resume the original order to recover a receipt.
      </p>
      <p>
        Use Undo during the brief opening window. For a duplicate, incorrect or expired deposit, review a
        refund.
      </p>
      <p>
        For a fill, the seller can claim payment for an accepted member before the farm publishes the file.
      </p>
    </div>
  </details>
{:else}
  <section class="panel stack">
    <div class="between">
      <div class="line">
        <span class="tile gold"><Icon name="globe" /></span>
        <h2>Find a paid pool</h2>
      </div>
      <button class="primary" onclick={() => app.run('market find', { ...byProfile(), public: ['yes'] })}>
        Find pools <Icon name="wave" />
      </button>
    </div>
    <p>
      Search public pools or open a saved one. A public search uses your saved directories or the project
      list, which includes Switchboard.
    </p>
    <div class="actions">
      <button onclick={() => app.run('market find', { ...byProfile(), 'saved-only': ['yes'] })}>
        Saved names
      </button>
      {#if app.grouped || app.tour}
        <button onclick={() => app.form('market find', { discovery: ['on'] })}>Search nearby</button>
      {/if}
      <button onclick={() => app.form('market find')}>More search options</button>
    </div>
  </section>
  <section class="panel stack">
    <h2>Private invitations</h2>
    <p>Share a room with someone you know. Both of you can connect without opening a port.</p>
    <div class="actions">
      <button onclick={() => app.form('market room')}>Create a private room</button>
      <button onclick={() => app.form('market save')}>Save an invitation</button>
      <button class="link" onclick={() => app.form('market forget')}>Forget a saved name</button>
    </div>
  </section>
  <details class="panel">
    <summary>Test a relay</summary>
    <div class="stack">
      <p>Send an encrypted sample through a pool. This check is free and keeps your computer unlisted.</p>
      <div class="actions">
        <button onclick={() => app.form('market check', { public: ['yes'] })}>Test public relay</button>
        <button onclick={() => app.form('market check')}>Choose a relay</button>
      </div>
    </div>
  </details>
  <details class="panel">
    <summary>Host a relay</summary>
    <div class="stack">
      <p>
        The host needs an inbound port. Set a monthly limit for traffic in both directions. Hitting the limit
        can interrupt delivery. It resets at the start of each UTC month.
      </p>
      <div class="actions">
        <button onclick={() => app.form('market pool')}>Host privately</button>
        {#if app.grouped || app.tour}
          <button onclick={() => app.form('market pool', { public: ['yes'], discovery: ['on'] })}>
            Advertise on the LAN
          </button>
        {/if}
        <button onclick={() => app.run('market status', byProfile())}>Read relay usage</button>
      </div>
    </div>
  </details>
{/if}
{#if !app.tour && tasks.length}
  <section class="panel">
    <h2>Activity across profiles</h2>
    <TaskList {tasks} limit={6} />
  </section>
{/if}
<details class="panel">
  <summary>Before you buy or sell</summary>
  <div class="stack">
    <p>
      To trade on Testnet11 you need the Chia CLI, a synced test node and a test wallet. Check the full asset
      ID. Approve each deposit in your wallet. The pool never holds funds.
    </p>
    <p>
      Orders usually require a deposit. Some sellers let you pay after each verified file. A signed receipt
      authorizes payment. Start small. Proof samples can miss damage and a buyer can withhold a receipt.
    </p>
    <p>
      Direct transfers can reveal your IP address. When using a pool, choose Relay only to skip direct
      connections. These plots cannot farm on mainnet. An ordinary fill never hires a seller.
    </p>
  </div>
</details>

<style>
  .buyer {
    grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr);
  }
  .buyer h2 {
    font-size: clamp(2rem, 2.5vw, 3rem);
  }
  .legend {
    justify-content: center;
    column-gap: 24px;
    margin-top: 5px;
    font-size: 0.82rem;
  }
  .panel.actions {
    align-items: end;
  }
  .panel.actions p {
    width: 100%;
  }
  @media (max-width: 980px) {
    .buyer {
      grid-template-columns: minmax(0, 1fr);
    }
    .buyer .art {
      max-width: 480px;
      margin: auto;
    }
  }
  @media (max-width: 560px) {
    .tabs {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      overflow: visible;
      gap: 0 8px;
    }
    .tabs button {
      padding-block: 8px;
    }
    .tabs button:nth-child(n + 3) {
      grid-column: span 2;
    }
  }
</style>
