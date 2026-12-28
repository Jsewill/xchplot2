<script lang="ts">
  import type { Task } from './bridge';
  import { app } from './model.svelte';
  import { age, phaseName, span, tone, busy } from './format';
  import { commandIcon } from './catalog';
  import Icon from './Icon.svelte';
  let { tasks, limit = 48 }: { tasks: Task[]; limit?: number } = $props();
</script>

<div class="list">
  {#each tasks.slice(0, limit) as task (task.id)}
    <button class="row" onclick={() => app.viewTask(task.id)}>
      <span class={'tile ' + tone(task.phase)}><Icon name={commandIcon(task.command)} /></span>
      <span class="stretch">
        <strong>{task.title}</strong>
        <small>
          {task.command} · {busy(task.phase) ? span(app.time - task.started) : age(task.updated, app.time)}
        </small>
      </span>
      <span class={'tag ' + tone(task.phase)}>{phaseName[task.phase] || task.phase}</span><Icon
        name="next"
        size={16}
      />
    </button>
  {:else}
    <p class="hint">
      No activity in this session.{app.grouped ? ' Open a saved job to check earlier work.' : ''}
    </p>
  {/each}
</div>

<style>
  @media (max-width: 540px) {
    .row {
      display: grid;
      grid-template-columns: auto minmax(0, 1fr) auto;
      gap: 6px 11px;
    }
    .row .tile {
      grid-column: 1;
      grid-row: 1 / 3;
    }
    .row .stretch {
      grid-column: 2;
      grid-row: 1;
    }
    .row .tag {
      grid-column: 2;
      grid-row: 2;
      justify-self: start;
    }
    .row > :global(.icon) {
      grid-column: 3;
      grid-row: 1 / 3;
    }
  }
</style>
