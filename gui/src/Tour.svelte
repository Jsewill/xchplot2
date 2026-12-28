<script lang="ts">
  import { app } from './model.svelte';
  import { tours } from './tours';
  import Icon from './Icon.svelte';
  let current = $derived(tours[app.tourIndex]);
  let step = $derived(current.steps[app.tourStep]);
  function next() {
    if (app.tourStep + 1 < current.steps.length) {
      app.tourStep++;
      return;
    }
    if (app.tourIndex >= 4 && app.tourIndex <= 6) {
      app.market = app.tourIndex === 6 ? 'Orders' : 'Buy';
      app.go('market');
    } else app.go('overview');
  }
</script>

<div class="stack">
  <label class="tight">
    Example
    <select value={app.tourIndex} onchange={(e) => app.showTour(+e.currentTarget.value)}>
      {#each tours as tour, i}<option value={i}>{i + 1}. {tour.title}</option>{/each}
    </select>
  </label>
  <div class="inset stack" aria-live="polite">
    <div class="between">
      <span class="tile mint"><Icon name={current.icon} /></span>
      <span class="eyebrow">Step {app.tourStep + 1} of {current.steps.length}</span>
    </div>
    <div class="meter mint">
      <i style:width={((app.tourStep + 1) * 100) / current.steps.length + '%'}></i>
    </div>
    <h3>{step[0]}</h3>
    <p>{step[1]}</p>
  </div>
  <div class="between">
    <button disabled={!app.tourStep} onclick={() => app.tourStep--}><Icon name="back" />Back</button>
    <button class="primary" onclick={next}>{step[2]} <Icon name="arrow" /></button>
  </div>
  <p class="hint">Fictional data only. No files, funds or settings change.</p>
  <button class="link" onclick={() => app.leaveTour()}>Exit tour</button>
</div>
