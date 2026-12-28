<script lang="ts">
  import Icon from './Icon.svelte';
  const description = $props.id();
  let {
    label,
    icon,
    hint,
    active,
    caution = false,
    onclick,
  }: {
    label: string;
    icon: string;
    hint: string;
    active?: boolean;
    caution?: boolean;
    onclick: () => void;
  } = $props();
</script>

<button
  type="button"
  class={['card', { caution }]}
  aria-pressed={active}
  aria-label={label}
  aria-describedby={description}
  {onclick}
>
  <span class={['tile', caution ? 'gold' : 'mint']}><Icon name={icon} size={22} /></span>
  <span class="stretch">
    <b>{label}</b>
    <span id={description} class="hint">{hint}</span>
  </span>
  {#if active !== undefined}
    <span class="mark">
      {#if active}<Icon name="check" size={14} />{/if}
    </span>
  {:else}
    <Icon name="next" size={17} />
  {/if}
</button>

<style>
  .card {
    --tint: var(--mint);
    align-items: center;
    gap: 12px;
    padding: 15px;
    width: 100%;
    background: color-mix(in srgb, var(--raised) 34%, var(--surface));
  }
  .card.caution {
    --tint: var(--gold);
  }
  .card[aria-pressed='true'],
  .card:hover:not(:disabled) {
    border-color: var(--tint);
    background: color-mix(in srgb, var(--tint) 7%, var(--surface));
  }
  .card .hint {
    margin-top: 4px;
    line-height: 1.3;
  }
  .mark {
    display: grid;
    place-items: center;
    flex: none;
    width: 18px;
    height: 18px;
    border: 1px solid var(--edge);
    border-radius: 50%;
  }
  .card[aria-pressed='true'] .mark {
    background: var(--tint);
    border-color: var(--tint);
    color: var(--onMint);
  }
  @media (max-width: 620px) {
    .card {
      padding: 11px;
      gap: 10px;
    }
  }
</style>
