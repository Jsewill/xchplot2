<script lang="ts">
  import { qr, type Reading } from './bridge';
  import { app } from './model.svelte';
  import Icon from './Icon.svelte';

  let { data }: { data: Reading } = $props();
  let task = $derived(app.detail?.task);
  let active = $derived(task?.command === 'phone' && task.phase === 'running' && !app.unavailable);
  let port = $derived(
    Number.isInteger(data.port) && data.port > 0 && data.port <= 65535 ? data.port : undefined
  );
  let link = $derived(active && data.local === false && typeof data.url === 'string' ? data.url : '');
  let code = $derived(link ? qr(link) : undefined);
</script>

<div class="inset stack">
  {#if !active}
    <p>
      {app.unavailable
        ? 'Reconnect to the controller to check this phone session.'
        : 'This phone link is no longer available. Start a new session to connect again.'}
    </p>
  {:else}
    {#if data.local}
      <h3>This computer only</h3>
      <p>
        To connect over Wi-Fi, stop this session and leave the IP address blank when you start the next one.
      </p>
    {:else if link}
      <div class="tight">
        <div class="eyebrow">Private phone session</div>
        <h3>Scan with your phone’s camera</h3>
        <p>Use the same trusted Wi-Fi as this computer. Keep the link private.</p>
      </div>
      {#await code}
        <p>Preparing your code…</p>
      {:then image}
        {#if image}<img alt="Private link to this phone session" src={image} />{/if}
      {:catch}
        <p class="gold">The code couldn’t be displayed. Open the private link below on your phone.</p>
      {/await}
      <details>
        <summary>Private phone link</summary>
        <p class="mono">{link}</p>
      </details>
      {#if data.lending}
        <p>
          In the browser, select <b>Allow full-size k28 plots</b>, then <b>Start lending</b>. Keep the phone
          plugged in and the tab visible.
        </p>
      {/if}
      {#if data.android}
        <p>
          On Android, tap <b>Open the Android app</b> and <b>Pair phone</b>. After approval, select
          <b>Auto k28</b>
          and tap <b>Start lending</b>.
        </p>
      {/if}
      {#if data.lending || data.android}
        <div class="tight">
          <p>
            On the pool owner’s computer, match both the pool and request IDs before approving, even for an
            open pool.
          </p>
          {#if app.grouped}
            <div>
              <button
                class="small"
                disabled={!app.available || app.sending}
                onclick={() => app.run('compute approve')}
              >
                View requests on this computer
              </button>
            </div>
          {/if}
        </div>
      {:else if data.lending === false && data.android === false && !data.note}
        <p>Tap <b>Make a practice plot</b> and keep the page visible.</p>
      {/if}
      {#if data.note}<p class="gold">{data.note}</p>{/if}
      <p class="hint">
        If the page won’t load, check the Wi-Fi, VPN settings and LAN access{port ? ' to TCP ' + port : ''}.
      </p>
    {:else}
      <p class="gold">
        No phone link was reported. Check the plotter messages before restarting this session.
      </p>
    {/if}
    {#if port}
      <div class="tight">
        <strong>On this computer</strong>
        <p class="hint">
          Open the phone dashboard in a browser here to check the connection and any pairing code.
        </p>
        <span class="mono">http://127.0.0.1:{port}/</span>
      </div>
    {/if}
    <div class="cluster hint">
      <Icon name="lock" size={16} />This session grants no farm access. Stop this task to close the link.
    </div>
  {/if}
</div>

<style>
  img {
    width: min(100%, 280px);
    display: block;
    margin: auto;
    border-radius: 6px;
  }
  .mono {
    user-select: text;
    overflow-wrap: anywhere;
  }
</style>
