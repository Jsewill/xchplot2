<script lang="ts">
  import type { Reading } from './bridge';
  import Chart from './Chart.svelte';
  import Icon from './Icon.svelte';
  import { ratio } from './format';

  let { series = [], privateNames = true }: { series?: Reading[]; privateNames?: boolean } = $props();
  // Use dashboard_reading's units for both the latest reading and its chart.
  const properties: Record<string, [string, string, string, number, number]> = {
    cpu: ['Plotter CPU', 'cpu', ' cores', 1, 1],
    ram: ['RAM available', 'memory', ' GiB', 1 / 2 ** 30, 1],
    write: ['Drive writes', 'drives', ' MiB/s', 1 / 2 ** 20, 1],
    receive: ['Network receive', 'wave', ' Gb/s', 8 / 1e9, 2],
    gpu: ['GPU activity', 'gpu', '%', 1, 0],
  };
  const display = (s: Reading, n: number) => {
    if (n == null) return 'Unmeasured';
    const [, , unit, scale, precision] = properties[s.kind];
    return (n * scale).toFixed(precision) + (s.kind === 'cpu' && n === 1 ? ' core' : unit);
  };
  const current = (s: Reading): number => s.points?.at(-1)?.[1] ?? s.value;
  const samples = (s: Reading): number[] => {
    const points = s.points || [];
    // Do not join the two sides of a gap with an invented line.
    const gap = points.findLastIndex((p: number[]) => p[1] == null);
    return points.slice(gap + 1).map((p: number[]) => p[1] * properties[s.kind][3]);
  };
</script>

<div class="tiles">
  {#each series.filter((s) => s.kind in properties) as item, i}
    {const meta = $derived(properties[item.kind])}
    {const value = $derived(current(item))}
    {const points = $derived(samples(item))}
    <section class="panel stack">
      <div class="line">
        <span class="tile mint"><Icon name={meta[1]} /></span>
        <div class="stretch">
          <h3>{meta[0]}</h3>
          {#if privateNames && item.name && item.name !== meta[0]}<small>{item.name}</small>
          {:else if series.filter((v) => v.kind === item.kind).length > 1}<small>
              Device {1 + series.slice(0, i).filter((v) => v.kind === item.kind).length}
            </small>{/if}
        </div>
      </div>
      <div class="tight">
        <div class="between">
          <b class="amount">{display(item, value)}</b>
          {#if item.scale && item.kind !== 'gpu'}<span class="hint">of {display(item, item.scale)}</span>{/if}
        </div>
        {#if item.scale && value != null}
          <div class="meter mint"><i style:width={ratio(value, item.scale) + '%'}></i></div>
        {/if}
      </div>
      {#if privateNames && points.length > 1}
        <Chart values={points} label={meta[0]} unit={meta[2]} />
      {/if}
    </section>
  {/each}
</div>

<style>
  .amount {
    font-size: 1.3rem;
  }
</style>
