<script lang="ts">
  import { app } from './model.svelte';
  import { age, bytes, count, ratio } from './format';
  import type { Reading } from './bridge';
  import Icon from './Icon.svelte';
  import Readings from './Readings.svelte';
  import Chart from './Chart.svelte';

  let measuring = $derived(app.active.some((t) => t.command === 'devices'));
  let hw = $derived(app.hardware);
  let latest = $derived(app.telemetry.at(-1));
  let gpus = $derived(app.devices.filter((d) => d.kind === 'gpu'));
  let cpus = $derived(app.devices.filter((d) => d.kind === 'cpu'));
  let farm = $derived(app.current);
  let limits = $derived(farm?.sample?.limits);
  let data = $derived(farm?.history || []);
  let scratch = $derived(app.reading?.scratch);
  let showMemory = $state(false);
  function recentGiB(samples: (number | null | undefined)[]) {
    // Missing sensors and device changes break the series.
    const values: number[] = [];
    for (const n of samples) {
      if (n == null) values.length = 0;
      else values.push(n / 2 ** 30);
    }
    return values;
  }
  let scratchHistory = $derived(
    scratch ? recentGiB((app.monitor?.history || []).map((sample: Reading) => sample[2])) : []
  );
  let memory = $derived(
    [
      { label: 'Available RAM', values: recentGiB(app.telemetry.map((s) => s.free_host_bytes)) },
      ...gpus.map((device) => ({
        label: (device.unified ? 'Available shared memory' : 'Available VRAM') + ' · ' + device.id,
        values: recentGiB(
          app.telemetry.map(
            (sample) =>
              sample.devices.find(
                (d: Reading) =>
                  d.kind === 'gpu' &&
                  d.id === device.id &&
                  d.backend === device.backend &&
                  d.physical === device.physical &&
                  d.name === device.name
              )?.free_bytes
          )
        ),
      })),
    ].filter((item) => item.values.length > 1)
  );
  let traffic = $derived.by(() => {
    const rates: number[] = [];
    for (let i = 1; i < data.length; i++) {
      const [time, , size] = data[i];
      const [prev, , initial] = data[i - 1];
      if (time > prev && size >= initial) rates.push((size - initial) / (time - prev) / 1048576);
      else rates.length = 0;
    }
    return rates;
  });
  function show(device: Reading) {
    app.focusItem = device;
    app.show('resource');
  }
</script>

{#if app.reading?.resources?.length || scratch}
  <div class="between">
    <div class="tight">
      <h2>{app.selectedMonitor?.title}</h2>
      {#if app.reading?.resources?.length}<p class="hint">
          CPU covers this plotter. Drive, GPU and network readings can include other applications.
        </p>{/if}
    </div>
    <span class="tag">{app.freshReading ? 'Live' : 'Last reading'} · {age(app.monitor?.time, app.time)}</span>
  </div>
  {#if app.reading?.resources?.length}<Readings series={app.reading.resources} />{/if}
  {#if scratch}
    <section class="panel tiles">
      <div class="stack">
        <div class="line">
          <span class="tile mint"><Icon name="drives" /></span>
          <div>
            <h3>External scratch</h3>
            <p class="hint">{bytes(scratch.written)} written this run</p>
          </div>
        </div>
        {#if scratch.limit == null}
          <b>Unlimited writes</b>
        {:else if scratch.limit === 0}
          <b>External scratch writes disabled</b>
        {:else}
          <div class="tight">
            <div class="between">
              <b>{bytes(scratch.remaining)} of {bytes(scratch.limit)} left</b>
              <span class="hint">{scratch.daily ? 'Rolling 24 hours' : 'This run'}</span>
            </div>
            {#if scratch.remaining != null}
              <div class="meter mint">
                <i style:width={ratio(scratch.remaining, scratch.limit) + '%'}></i>
              </div>
            {/if}
          </div>
        {/if}
        <p class="hint">
          Counts temporary writes by this job. Destination writes are separate.{scratch.daily
            ? ' Earlier writes stop counting after 24 hours.'
            : ''}
        </p>
      </div>
      {#if scratchHistory.length > 1}
        <div class="tight">
          <h3>Scratch writes this run</h3>
          <Chart values={scratchHistory} label="Scratch writes this run" unit=" GiB" />
        </div>
      {/if}
    </section>
  {/if}
{/if}
<section class="panel stack">
  <div class="between">
    <div class="tight">
      <div class="cluster">
        <h2>On this computer</h2>
        {#if latest}<span class="tag">{age(latest.time, app.time)}</span>{/if}
      </div>
      <p class="hint">
        {hw
          ? 'Select a device for details. The planner checks memory again before plotting.'
          : 'Check the CPU, graphics devices and available memory. This briefly contacts the GPU driver.'}
      </p>
    </div>
    <button class="primary" disabled={!app.available || measuring} onclick={() => app.run('devices')}>
      <Icon name={hw ? 'reload' : 'cpu'} />{measuring
        ? 'Checking…'
        : hw
          ? 'Refresh devices'
          : 'Check devices'}
    </button>
  </div>
  {#if hw}
    <dl class="facts">
      <div>
        <dt>Available RAM</dt>
        <dd>
          {#if hw.free_host_bytes == null}Unmeasured{:else}{bytes(hw.free_host_bytes)}
            <small>of {bytes(hw.host_bytes)}</small>{/if}
        </dd>
      </div>
      <div>
        <dt>CPU threads</dt>
        <dd>{count(cpus.reduce((n, c) => n + c.threads, 0))}</dd>
      </div>
      <div>
        <dt>Graphics devices</dt>
        <dd>{gpus.length}</dd>
      </div>
      <div>
        <dt>Build</dt>
        <dd>{hw.gpu_build}</dd>
      </div>
    </dl>
    <div class="list">
      {#each [...gpus, ...cpus] as device}
        <button class="row" onclick={() => show(device)}>
          <span class={'tile ' + (device.error ? 'hot' : device.kind === 'gpu' ? 'mint' : 'gold')}>
            <Icon name={device.kind} />
          </span>
          <span class="stretch">
            <b>{device.name || 'CPU · Node ' + device.node}</b>
            <small>{device.id} · {device.backend}</small>
          </span>
          {#if device.error}
            <span class="tag hot">Check device</span>
          {:else if device.kind === 'cpu'}
            <span>{device.threads} threads</span>
          {:else if device.free_bytes == null}
            <span class="hint ram">Free memory unmeasured</span>
          {:else}
            <span class="tight ram">
              <span>{bytes(device.free_bytes)} free</span>
              {#if device.vram_bytes}<span class="meter mint">
                  <i style:width={ratio(device.free_bytes, device.vram_bytes) + '%'}></i>
                </span>{/if}
            </span>
          {/if}
          <Icon name="next" size={16} />
        </button>
      {/each}
    </div>
    {#if !gpus.length}
      <div class="banner">
        <Icon name="gpu" />
        <div>
          <b>No usable graphics device was reported</b>
          <p>CPU plotting can still work. Run Diagnostics to check the installed build and drivers.</p>
        </div>
      </div>
    {/if}
  {/if}
  {#if memory.length}
    <details bind:open={showMemory}>
      <summary>Memory at device checks</summary>
      {#if showMemory}
        <div class="tiles">
          {#each memory as { label, values }}
            <div class="tight">
              <h3>{label}</h3>
              <Chart {values} {label} unit=" GiB" />
            </div>
          {/each}
        </div>
      {/if}
    </details>
  {/if}
</section>
{#if farm}
  <div class="grid">
    <section class="panel stack">
      <div class="between">
        <h2>Published data</h2>
        <small>{app.farmName} · {age(farm.farm.seen, app.time)}</small>
      </div>
      <Chart values={traffic} unit=" MiB/s" label="Published data per second" />
      <p class="hint">Counts new groups when published. A flat line during assembly can be normal.</p>
    </section>
    <section class="panel stack">
      <h2>Time per member</h2>
      <Chart {data} />
    </section>
  </div>
{/if}
{#if limits}
  <section class="panel">
    <h2>Applied limits</h2>
    <dl class="facts">
      {#each Object.entries(limits) as [k, v]}<div>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>{/each}
    </dl>
  </section>
{/if}
<section class="panel">
  <details>
    <summary>Plotting limits and benchmarks</summary>
    <div class="tight">
      <p>
        {app.grouped
          ? 'Limit memory, temporary writes or plotting speed. Leave a limit blank for automatic planning.'
          : 'Choose a device and review memory limits before plotting on the CPU or Metal GPU.'}
      </p>
      <div class="actions">
        <button onclick={() => app.form(app.grouped ? 'fill' : 'plot', {}, '', 'max-host-ram')}>
          {app.grouped ? 'Plan a limited fill' : 'Review plot limits'}
        </button>
        <button class="link" onclick={() => app.form('bench')}>Benchmark <Icon name="arrow" /></button>
      </div>
    </div>
  </details>
  <details>
    <summary>{app.grouped ? 'Storage and network checks' : 'Hardware and storage checks'}</summary>
    <div class="tight">
      <p>
        {app.grouped
          ? 'Live checks can contact brokers or wake sleeping drives.'
          : 'Check hardware, storage and resource limits on this computer.'}
      </p>
      <div class="actions">
        <button onclick={() => app.form('doctor')}>Run diagnostics</button>
        {#if app.grouped && app.chosen}<button
            onclick={() => app.run('status', { ...app.scope(), live: ['yes'] })}
          >
            Check compute
          </button>{/if}
      </div>
    </div>
  </details>
</section>

<style>
  .ram {
    max-width: 35%;
    width: 165px;
    font-weight: 400;
    text-align: right;
  }
</style>
