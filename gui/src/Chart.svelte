<script lang="ts">
  import type { History } from './bridge';
  import Icon from './Icon.svelte';

  let {
    values,
    label = 'Seconds per completed member',
    unit = 's',
    data = [],
    empty,
  }: { values?: number[]; label?: string; unit?: string; data?: History; empty?: string } = $props();

  let canvas = $state<HTMLCanvasElement>();
  let series = $derived.by(() => {
    if (values) return values.filter(Number.isFinite).map((value, at) => ({ at, value }));
    const points: { at: number; value: number }[] = [];
    let previous = data[0];
    for (const sample of data.slice(1)) {
      // A drive going offline can drop the count. Do not measure across the gap.
      if (sample[1] < previous[1] || sample[0] <= previous[0]) points.length = 0;
      else if (sample[1] === previous[1]) continue;
      else points.push({ at: sample[0], value: (sample[0] - previous[0]) / (sample[1] - previous[1]) });
      previous = sample;
    }
    return points;
  });
  const fmt = (n: number) => (n > 0 && n < 0.01 ? '<0.01' : Number(n.toFixed(2))) + unit;
  const clock = (s: number) => new Date(s * 1000).toLocaleTimeString();
  let bounds = $derived.by(() => {
    const numbers = series.map((p) => p.value);
    const low = Math.min(...numbers),
      high = Math.max(...numbers),
      pad = Math.max((high - low) * 0.18, 0.025);
    return { low, high, lo: Math.max(0, low - pad), hi: high + pad };
  });
  let width = $state(0);
  let height = $state(0);
  let visible = $state(!document.hidden);
  let inView = $state(false);
  let expanded = $state(false);
  $effect(() => {
    if (!canvas) return;
    const observer = new IntersectionObserver(([entry]) => (inView = entry.isIntersecting));
    observer.observe(canvas);
    return () => observer.disconnect();
  });
  $effect(() => {
    if (!canvas || !width || !height || !visible || !inView || series.length < 2) return;
    const node = canvas;
    const sample = series;
    const { lo, hi } = bounds;
    const w = width,
      h = height;
    function draw() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      node.width = w * dpr;
      node.height = h * dpr;
      const c = node.getContext('2d');
      if (!c) return;
      const style = getComputedStyle(document.documentElement);
      const color = style.getPropertyValue('--mint').trim();
      const ticks = style.getPropertyValue('--graph').trim();
      c.scale(dpr, dpr);
      c.lineWidth = 1;
      c.setLineDash([3, 4]);
      c.strokeStyle = ticks;
      for (let i = 0; i <= 3; i++) {
        const y = 1 + ((h - 2) * i) / 3;
        c.beginPath();
        c.moveTo(0, y);
        c.lineTo(w, y);
        c.stroke();
      }
      c.setLineDash([]);
      c.lineWidth = 2.3;
      c.strokeStyle = color;
      c.lineJoin = 'round';
      c.lineCap = 'round';
      const first = sample[0],
        last = sample[sample.length - 1];
      const x = (at: number) => 3 + ((w - 11) * (at - first.at)) / (last.at - first.at);
      const y = (value: number) => h - 3 - ((h - 6) * (value - lo)) / (hi - lo);
      c.beginPath();
      c.moveTo(x(first.at), y(first.value));
      for (const point of sample) c.lineTo(x(point.at), y(point.value));
      c.stroke();
      c.lineTo(x(last.at), h);
      c.lineTo(x(first.at), h);
      c.closePath();
      const gradient = c.createLinearGradient(0, 0, 0, h);
      gradient.addColorStop(0, color + '45');
      gradient.addColorStop(1, color + '00');
      c.fillStyle = gradient;
      c.fill();
      c.beginPath();
      c.arc(x(last.at), y(last.value), 4, 0, Math.PI * 2);
      c.shadowBlur = 9;
      c.shadowColor = color;
      c.fillStyle = color;
      c.fill();
    }
    const observer = new MutationObserver(draw);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    const frame = requestAnimationFrame(draw);
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
    };
  });
</script>

<svelte:document onvisibilitychange={() => (visible = !document.hidden)} />
{#if series.length >= 2}
  <figure aria-label={label}>
    <div class="chart" aria-hidden="true">
      <div class="labels mono">
        {#each [3, 2, 1, 0] as n}<span>{fmt(bounds.lo + ((bounds.hi - bounds.lo) * n) / 3)}</span>{/each}
      </div>
      <div class="drawing" bind:clientWidth={width} bind:clientHeight={height}>
        <canvas bind:this={canvas}></canvas>
      </div>
    </div>
    <figcaption>
      <span class="sr-only">
        Low {fmt(bounds.low)}, high {fmt(bounds.high)}, latest {fmt(series[series.length - 1].value)}.
      </span>
      <details bind:open={expanded}>
        <summary class="between">
          <span class="mono">{values ? 'Earlier' : clock(series[0].at)}</span>
          <span class="cluster mint">Read values <Icon name={expanded ? 'up' : 'down'} size={13} /></span>
          <span class="mono">{values ? 'Latest' : clock(series[series.length - 1].at)}</span>
        </summary>
        {#if expanded}
          <p class="mono">
            {series.map((p) => (values ? '' : clock(p.at) + ' ') + fmt(p.value)).join(' · ')}
          </p>
        {/if}
      </details>
    </figcaption>
  </figure>
{:else}
  <p class="hint">
    {empty ||
      (values
        ? 'Waiting for another measurement.'
        : 'The trend starts after two measured intervals between publications.')}
  </p>
{/if}

<style>
  .chart {
    display: flex;
    gap: 9px;
    align-items: stretch;
  }
  .labels {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    align-items: end;
    font-size: 0.75rem;
    color: var(--muted);
  }
  canvas,
  .drawing {
    height: var(--chart-height, 128px);
    display: block;
    min-width: 0;
    width: 100%;
  }
  .drawing {
    flex: 1;
    margin: 7px 0;
  }
  summary.between {
    gap: 5px;
    padding: 4px 0 0;
    min-height: 28px;
    font-size: 0.85rem;
  }
  summary::-webkit-details-marker {
    display: none;
  }
  summary .mono {
    color: var(--muted);
    font-weight: 400;
  }
  summary .cluster {
    gap: 4px;
  }
  summary:hover .cluster {
    text-decoration: underline;
  }
  p.mono {
    font-size: 0.8rem;
    line-height: 1.65;
  }
  @media (max-width: 690px), (pointer: coarse) {
    summary.between {
      min-height: 44px;
    }
  }
</style>
