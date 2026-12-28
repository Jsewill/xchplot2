<script lang="ts">
  import { app } from './model.svelte';
  import Icon from './Icon.svelte';

  let { listener, broker }: { listener: string; broker?: string } = $props();
  let local = $derived(listener.startsWith('127.') || listener.startsWith('[::1]'));
</script>

<details>
  <summary>Can’t connect?</summary>
  <div class="tight">
    {#if local}
      <p>Only this computer can reach that address. Restart sharing with its Wi-Fi or private VPN address.</p>
    {:else}
      <p>
        Check that both devices are on the same trusted network and allow local network access on the phone.
        Guest Wi-Fi can keep devices apart.
      </p>
      <p>
        If the network blocks incoming connections, join the same private VPN on both devices, then create a
        new link using this computer’s VPN address.
      </p>
      <p>
        For direct access, allow TCP from the phone to <b class="mono">{listener}</b>{#if broker}
          and to <b class="mono">{broker}</b> for the Android worker{/if}. Keep the firewall on.
      </p>
      {#if app.features.platform === 'macos'}
        <small>
          On the Mac, check incoming connections in System Settings → Network → Firewall → Options.
        </small>
      {:else if app.supports('compute firewall')}
        <div class="actions">
          <button
            type="button"
            onclick={() =>
              app.form('compute firewall', { listen: broker ? [listener, broker] : [listener] }, 'live')}
          >
            <Icon name="shield" />Show firewall steps
          </button>
        </div>
        <small>Enter the phone’s private IP. xchplot2 shows commands for review and never runs them.</small>
      {/if}
    {/if}
  </div>
</details>
