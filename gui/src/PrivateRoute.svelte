<script lang="ts">
  import { app } from './model.svelte';
  import ModeCard from './ModeCard.svelte';

  let { selected, choose }: { selected: string; choose: (ip: string) => void } = $props();
  let vpn = $derived(app.snapshot.access.vpn);
</script>

{#if vpn}
  <div class="tight">
    <strong>How will the devices connect?</strong>
    <div class="grid" role="group" aria-label="Connection">
      <ModeCard
        label="Local network"
        icon="connect"
        hint="Use the same trusted LAN or Wi-Fi."
        active={!selected || selected === app.snapshot.access.suggested?.split(':')[0]}
        onclick={() => choose('')}
      />
      <ModeCard
        label="Private VPN"
        icon="shield"
        hint={`Connect through ${vpn}.`}
        active={selected === vpn}
        onclick={() => choose(vpn)}
      />
    </div>
    {#if selected === vpn}
      <small>
        Check this address in your VPN app. Both devices must be connected and allowed to reach each other.
      </small>
    {/if}
  </div>
{/if}
