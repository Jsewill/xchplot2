<script lang="ts">
  import { app } from './model.svelte';
  import { operations, commandIcon } from './catalog';
  import Icon from './Icon.svelte';
  let { actions, rows = false }: { actions: string[]; rows?: boolean } = $props();
</script>

<div class={rows ? 'list' : 'tiles'}>
  {#each actions as key}
    {const op = $derived(operations[key])}
    <button
      class={rows ? 'row' : 'card'}
      onclick={() => app.form(key)}
      disabled={!app.available && !app.tour}
    >
      <span class={key.startsWith('market') ? 'tile gold' : 'tile mint'}>
        <Icon name={commandIcon(key)} size={20} />
      </span>
      <span class="stretch"><strong>{op.title}</strong><span class="hint">{op.detail}</span></span>
      <Icon name="next" size={16} />
    </button>
  {/each}
</div>
