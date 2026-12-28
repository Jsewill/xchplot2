<script lang="ts">
  import { onMount } from 'svelte';
  import { local, type Reading } from './bridge';
  import { bytes, count, span } from './format';
  import Icon from './Icon.svelte';

  let { id }: { id: string } = $props();
  let session = $state.raw<Reading>();
  let waiting = $state('');
  let problem = $state('');
  let sending = $state(false);
  let starting = $state<number>();
  let result = $derived(session?.result);
  let running = $derived(result?.stage === 'working' || result?.stage === 'checking');
  let browser = $derived(session?.lender);
  let phase = $derived.by(() => {
    if (starting) return `Requesting k${starting} from the phone…`;
    if (!running) return '';
    if (result.stage === 'checking') return `Verifying the k${result.k} plot…`;
    if (result.members && result.accepted === result.members) return `Finishing the k${result.k} file…`;
    if (!session?.count) return 'Waiting for the phone to reconnect…';
    if (browser?.task?.bytes || browser?.sending) return `Receiving k${result.k} from the browser…`;
    if (result.active) return `Plotting k${result.k} on the phone…`;
    return `Requesting k${result.k} from the phone…`;
  });
  let timer: ReturnType<typeof setTimeout>;
  let revision = 0;
  let closed = false;

  async function refresh() {
    if (closed) return;
    const attempt = ++revision;
    try {
      const status = await local({ kind: 'phone', id, action: { kind: 'status' } });
      if (attempt !== revision) return;
      session = status;
      waiting = '';
    } catch (error) {
      if (attempt !== revision) return;
      session = undefined;
      waiting = String(error);
    } finally {
      if (attempt === revision) {
        const delay = running && result.elapsed < 5 ? 350 : running || session?.accepting ? 850 : 2000;
        timer = setTimeout(refresh, document.hidden ? 2000 : delay);
      }
    }
  }
  async function send(action: Reading) {
    if (sending || closed) return;
    sending = true;
    if (action.kind === 'test') starting = action.k;
    ++revision;
    clearTimeout(timer);
    problem = '';
    try {
      await local({ kind: 'phone', id, action });
    } catch (error) {
      problem = String(error);
    } finally {
      await refresh();
      starting = undefined;
      sending = false;
    }
  }
  onMount(() => {
    void refresh();
    return () => {
      closed = true;
      ++revision;
      clearTimeout(timer);
    };
  });
</script>

{#if problem}<p class="gold" role="alert">{problem}</p>{/if}
{#if waiting}<p class="gold">{waiting}</p>{/if}
{#if session}
  {#if session.browser}
    <div class="banner good" role="status">
      <Icon name="check" />
      <div>
        <strong>k{session.browser.k} practice plot verified</strong>
        <p>
          Every byte matched. Checked {count(session.browser.proofs)} full proofs and removed the test file.
        </p>
      </div>
    </div>
  {:else if session.browser_checking}
    <p>Checking the k{session.browser_checking} practice plot…</p>
  {:else if session.browser_error}
    <p class="gold">{session.browser_error}</p>
  {/if}
  {#if session.managed}
    <section class="tight" aria-label="Test pool">
      <div class="between">
        <strong>Test pool</strong><span class="mono">{session.pool}</span>
      </div>
      {#if session.note}
        <p class="gold">{session.note}</p>
      {:else if session.pending?.length && !running && !session.count}
        <p>Match the pool and request IDs on the phone before approving.</p>
        {#each session.pending as request (request)}
          <div class="between inset">
            <b class="mono">Request {request}</b>
            <div class="actions">
              <button disabled={sending} onclick={() => send({ kind: 'deny', request })}>Deny</button>
              <button disabled={sending} class="primary" onclick={() => send({ kind: 'approve', request })}>
                Approve
              </button>
            </div>
          </div>
        {/each}
      {:else if session.count > 1}
        <p>Stop lending on the other phones. This check uses one worker at a time.</p>
      {:else if session.incompatible}
        <p class="gold">Reload the phone page or install the matching worker app, then reconnect.</p>
      {:else if phase}
        <div class="banner good">
          <Icon name="wave" />
          <div>
            <strong role="status">{phase}</strong>
            {#if !starting && result.elapsed != null}
              <p>
                {#if result.accepted != null}
                  {result.accepted} of {result.members}
                  {result.members === 1 ? 'member' : 'members'} received ·
                {/if}
                {span(result.elapsed)} elapsed
              </p>
            {/if}
            <small>Keep the phone plugged in and the screen on.</small>
          </div>
        </div>
      {:else if session.accepting}
        <p class="mint">Phone ready · {count(session.delivered)} members accepted</p>
      {:else if session.busy}
        <p>Waiting for the phone to finish the previous task.</p>
      {:else if session.count}
        <p>
          {session.large_note ||
            browser?.waiting ||
            'Check your phone for a power, network or memory message.'}
        </p>
      {:else if session.approved && !browser?.active}
        <p>On the phone, select <b>512 MiB</b>, plug in and tap <b>Start lending</b>.</p>
      {:else}
        <p>Waiting for a request from the phone.</p>
      {/if}
      {#if !starting && result?.stage === 'verified'}
        <div class="banner good" role="status">
          <Icon name="check" />
          <div>
            <strong>k{result.k} plot verified</strong>
            <p>
              {count(result.members)}
              {result.members === 1 ? 'member' : 'members'} · {span(result.seconds)} to file · {bytes(
                result.size
              )} received
            </p>
            <small>
              Every byte matched. Checked {count(result.proofs)} full proofs and removed the test file.
            </small>
          </div>
        </div>
      {:else if !starting && result?.stage === 'failed'}<p class="gold" role="alert">{result.error}</p>{/if}
      {#if running}
        <div><button disabled={sending} onclick={() => send({ kind: 'cancel' })}>Cancel check</button></div>
      {:else if session.accepting && !session.note && !session.incompatible}
        <div class="actions">
          <button disabled={sending} class="primary" onclick={() => send({ kind: 'test', k: 18 })}>
            Run k18 check
          </button>
          <button disabled={sending} onclick={() => send({ kind: 'test', k: 22 })}>Try k22</button>
          {#if session.large}
            <button disabled={sending} onclick={() => send({ kind: 'test', k: 28 })}>
              Try k28 · over 1 GB
            </button>
          {/if}
        </div>
        {#if session.large_note}<small>{session.large_note}</small>
        {:else if session.checked && !session.large}
          <small>
            For k28, stop lending and reconnect with {session.browser_worker
              ? 'full-size plots allowed'
              : 'Auto k28'}. Repeat the small check first.
          </small>
        {/if}
      {/if}
    </section>
  {/if}
  {#if browser?.active}
    <div class="between">
      <p>
        {browser.task
          ? browser.task.bytes
            ? `Received ${bytes(browser.task.bytes)} of k${browser.task.k} from the browser`
            : `Plotting k${browser.task.k}`
          : browser.sending
            ? 'Sending to the pool…'
            : browser.request
              ? `Request ${browser.request}`
              : browser.connected
                ? `Browser connected · ${count(browser.sent)} sent`
                : 'Connecting browser…'}
        {#if browser.code}<span class="mono"> · Approval code {browser.code}</span>{/if}
      </p>
      <button class="small" disabled={sending || running} onclick={() => send({ kind: 'disconnect' })}>
        Disconnect browser
      </button>
    </div>
  {:else if browser?.error}<p class="gold">{browser.error}</p>{/if}
{/if}
