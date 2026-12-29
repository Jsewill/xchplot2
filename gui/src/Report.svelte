<script lang="ts">
  import { driveRows } from './drives';
  import { app } from './model.svelte';
  import { bytes, count, span, titleCase } from './format';
  import type { Reading } from './bridge';
  import MarketReport from './MarketReport.svelte';
  import PhoneReport from './PhoneReport.svelte';
  import ComputeReport from './ComputeReport.svelte';
  import Icon from './Icon.svelte';

  let { data }: { data: Reading } = $props();
  let page = $state(0);
  let query = $state('');
  let plan = $derived(data.farming_plan || data.replot_review);
  let status = $derived(data.farming_status || data.replot_status);
  let drives = $derived<Reading[]>(driveRows(data));
  let sources = $derived<Reading[]>(
    data.sources?.filter?.((s: Reading) => s.path?.toLowerCase().includes(query.toLowerCase())) ?? []
  );
  let forecast = $derived(data.completion_forecast);
  let projection = $derived(data.projection);
  let blockers = $derived([...new Set<string>(data.infeasibility_reasons ?? [])]);
  let ramLimit = $derived(
    data.resource_assessment?.resources?.find(
      (item: Reading) => item.kind === 'host_memory' && Number(item.occupied_units) > Number(item.capacity)
    )
  );
  let skipped = $derived<Reading[]>([
    ...(data.skipped_destinations || []),
    ...(data.skipped_full_destinations || []),
  ]);
  let list = $derived(sources.length || data.sources?.length ? sources : drives);
  const sum = (items: Reading[], key: string) => items.reduce((total, d) => total + Number(d[key] || 0), 0);
</script>

{#if data.phone}
  <PhoneReport {data} />
{:else if app.detail?.task.command.startsWith('compute ')}
  <ComputeReport {data} />
{:else if data.market === true || data.orders || data.estimate === true || data.quote || data.offers}
  <MarketReport {data} />
{:else if plan}
  <section class="inset stack">
    <div class="between">
      <h3>{data.replot_review ? 'Replacement rehearsal' : 'Destination review'}</h3>
      <span class={'tag ' + (data.feasible === true ? 'mint' : 'gold')}>
        {data.feasible === true ? 'Plan fits' : data.feasible === false ? 'Needs changes' : 'Saved plan'}
      </span>
    </div>
    {#if data.replot_review}
      {#if data.feasible === false && blockers.length}
        <div class="banner caution">
          <Icon name="shield" />
          <div>
            <strong>Before you can replot</strong>
            {#if ramLimit}
              <p>
                Plotting and farming together need up to {bytes(ramLimit.occupied_units)} of RAM.
                The budget is {bytes(ramLimit.capacity)}. Check the memory limits or reduce concurrent
                work, then rehearse again.
              </p>
            {:else}
              <p>{blockers[0]}</p>
            {/if}
            {#if ramLimit || blockers.length > 1}
              <details>
                <summary>Planner details</summary>
                {#each blockers.slice(ramLimit ? 0 : 1) as reason}<p>{reason}</p>{/each}
              </details>
            {/if}
          </div>
        </div>
      {/if}
      <dl class="facts">
        <div>
          <dt>Selected PoS1 files</dt>
          <dd>{count(data.selected_source_files)}</dd>
        </div>
        <div>
          <dt>Space to replace</dt>
          <dd>{bytes(data.selected_source_allocated_bytes)}</dd>
        </div>
        <div>
          <dt>Protected entries</dt>
          <dd>{count(data.protected_inventory_entries)}</dd>
        </div>
        <div>
          <dt>Network</dt>
          <dd>{data.network || 'Unknown'}</dd>
        </div>
        <div>
          <dt>Early deletion limit</dt>
          <dd>{bytes(data.reclaim_before_bytes)}</dd>
        </div>
        <div>
          <dt>Farm confirmation</dt>
          <dd>{data.farming_confirmation}</dd>
        </div>
      </dl>
      {#if projection}
        <div class={'banner ' + (projection.early_files ? 'caution' : 'good')}>
          <Icon name="shield" />
          <div>
            <strong>
              {projection.early_files
                ? count(projection.early_files) + ' files may be deleted ahead'
                : 'No planned early deletions'}
            </strong>
            <p>
              {count(projection.after_ready_files)} files wait for replacement. Peak early exposure is {bytes(
                projection.largest_group_early_bytes
              )}. At least {bytes(projection.minimum_retained_or_replaced_source_bytes)} of source space stays present
              or replaced.
            </p>
            <p>These are storage figures. They do not predict equivalent farming rewards.</p>
          </div>
        </div>
        <dl class="facts">
          <div>
            <dt>One-member RAM</dt>
            <dd>{bytes(projection.one_member_construction_ram_bytes)}</dd>
          </div>
          <div>
            <dt>Peak group scratch</dt>
            <dd>{bytes(projection.largest_group_scratch_grant_bytes)}</dd>
          </div>
          <div>
            <dt>Expected finish</dt>
            <dd>{projection.estimated_completion_local || 'Not measured'}</dd>
          </div>
        </dl>
        {#if projection.first_destination}<p class="hint">
            First destination · {projection.first_destination}
          </p>{/if}
        {#if projection.worker_loss?.description}<p class="hint">
            If a worker leaves · {projection.worker_loss.description}
          </p>{/if}
      {/if}
    {:else}
      {#if data.system_destinations?.length}
        <div class="banner caution">
          <Icon name="shield" />
          <div>
            <strong>These locations share space with your operating system</strong>
            {#each data.system_destinations as path}<p>{path}</p>{/each}
            <p>
              If you expected other drives, mount them and review again. To keep space for your system,
              set <strong>Leave free</strong> before starting.
            </p>
          </div>
        </div>
      {/if}
      <dl class="facts">
        <div>
          <dt>Selected</dt>
          <dd>
            {count(data.required_destinations ?? drives.length)}
            {(data.required_destinations ?? drives.length) === 1 ? 'drive' : 'drives'}
          </dd>
        </div>
        <div>
          <dt>Layout</dt>
          <dd>k{data.k} · Strength {data.strength}</dd>
        </div>
        <div>
          <dt>Planned members</dt>
          <dd>{count(forecast?.remaining_members ?? sum(drives, 'members'))}</dd>
        </div>
        <div>
          <dt>Capacity budget</dt>
          <dd>{bytes(sum(drives, 'capacity_bytes'))}</dd>
        </div>
        <div>
          <dt>Minimum RAM</dt>
          <dd>{bytes(data.construction_minimum_bytes)}</dd>
        </div>
        <div>
          <dt>RAM budget</dt>
          <dd>{bytes(data.construction_budget_bytes)}</dd>
        </div>
        <div>
          <dt>Expected duration</dt>
          <dd>{forecast?.seconds != null ? span(forecast.seconds) : 'Not measured'}</dd>
        </div>
        <div>
          <dt>Completion</dt>
          <dd>{forecast?.estimated_completion_local || 'Awaiting samples'}</dd>
        </div>
      </dl>
      {#if forecast?.unmeasured_costs}<p class="hint">Still unmeasured · {forecast.unmeasured_costs}</p>{/if}
      {#if data.existing_job}<p class="gold">
          A saved job was found. The engine will keep its plot identities.
        </p>{/if}
    {/if}
    {#if data.infeasibility_reason || data.next_action || data.construction_next}
      <p>{data.infeasibility_reason || data.next_action || data.construction_next}</p>
    {/if}
  </section>
{:else if status}
  <section class="inset stack">
    <div class="between">
      <h3>{data.replot_status ? 'Replacement progress' : 'Saved progress'}</h3>
      <span class={'tag ' + (data.inspection_complete ? 'mint' : 'gold')}>
        {data.inspection_complete ? 'Observed' : 'Partial observation'}
      </span>
    </div>
    <div class="tight">
      <b>{data.diagnosis?.condition || data.durable_phase || 'Waiting for the first update'}</b>
      <p>{data.diagnosis?.next_safe_action || data.next_action || ''}</p>
    </div>
    <dl class="facts">
      {#if data.replot_status}
        <div>
          <dt>Farmable groups</dt>
          <dd>{count(data.completed_farmable_replacements)} of {count(data.replacement_groups)}</dd>
        </div>
        <div>
          <dt>Awaiting confirmation</dt>
          <dd>{count(data.awaiting_farming_confirmation)}</dd>
        </div>
        <div>
          <dt>Ready to retire</dt>
          <dd>{count(data.confirmed_pending_retirement)}</dd>
        </div>
        <div>
          <dt>Retirements</dt>
          <dd>{count(data.completed_retirements)}</dd>
        </div>
        <div>
          <dt>Early exposure now</dt>
          <dd>{bytes(data.outstanding_predelete_bytes)}</dd>
        </div>
        <div>
          <dt>Early limit</dt>
          <dd>{bytes(data.predelete_limit_bytes)}</dd>
        </div>
      {:else}
        <div>
          <dt>Durable members</dt>
          <dd>{count(sum(drives, 'completed_members'))}</dd>
        </div>
        <div>
          <dt>Files published</dt>
          <dd>{count(sum(drives, 'completed_files'))}</dd>
        </div>
        <div>
          <dt>Charged to job</dt>
          <dd>{bytes(sum(drives, 'charged_bytes'))}</dd>
        </div>
        <div>
          <dt>Control</dt>
          <dd>
            {drives.some((d) => d.control_status === 'pending-boundary')
              ? 'Pending checkpoint'
              : data.control}
          </dd>
        </div>
      {/if}
    </dl>
    {#if data.compute?.diagnosis?.condition}<p class="hint">
        {data.compute.diagnosis.condition}
        {data.compute.diagnosis.next_safe_action}
      </p>{/if}
    {#if data.job_id && app.snapshot.farms.some((f) => f.id === data.job_id)}<div>
        <button class="small" onclick={() => app.selectFarm(data.job_id)}>
          Open overview <Icon name="arrow" size={16} />
        </button>
      </div>{/if}
  </section>
{:else if data.checks}
  {#each data.checks as check}
    <div class="row">
      <span class={'tile ' + (check.status === 'info' ? 'muted' : check.status === 'ok' ? 'mint' : 'gold')}>
        <Icon name={check.status === 'ok' ? 'check' : 'circle'} />
      </span>
      <div class="stretch">
        <strong>{check.name}</strong>
        <p class="hint">{check.detail}</p>
      </div>
      <span class="tag">{check.status}</span>
    </div>
  {/each}
{:else if data.devices && Array.isArray(data.devices)}
  <div class="tight">
    <p>Host RAM · {bytes(data.free_host_bytes)} available of {bytes(data.host_bytes)}</p>
    {#each data.devices as device}
      <div class="row">
        <span class="tile mint"><Icon name={device.kind} /></span>
        <div class="stretch">
          <strong>{device.name || 'Host CPU'}</strong>
          <p class="hint">
            {device.backend} · {device.kind === 'gpu'
              ? bytes(device.free_bytes) + ' free of ' + bytes(device.vram_bytes)
              : device.threads + ' threads'}
          </p>
          {#if device.error}<p class="gold">{device.error}</p>{/if}
        </div>
        <code>{device.id}</code>
      </div>
    {/each}
  </div>
{:else if Array.isArray(data.passes)}
  {#each data.passes as pass}
    <section class="tight inset">
      <h3>{titleCase(pass.label)}</h3>
      <dl class="facts">
        <div>
          <dt>Time per plot</dt>
          <dd>{pass.s_per_plot?.toFixed(3)} s</dd>
        </div>
        <div>
          <dt>Plots written</dt>
          <dd>{count(pass.plots_written)}</dd>
        </div>
        <div>
          <dt>Total time</dt>
          <dd>{span(pass.wall_seconds)}</dd>
        </div>
      </dl>
    </section>
  {/each}
{:else if data.mode && data.members != null}
  <dl class="facts inset">
    <div>
      <dt>Members</dt>
      <dd>{count(data.members)}</dd>
    </div>
    <div>
      <dt>File size</dt>
      <dd>{bytes(data.final_bytes)}</dd>
    </div>
    <div>
      <dt>Peak scratch</dt>
      <dd>{bytes(data.scratch_peak_bytes)}</dd>
    </div>
    <div>
      <dt>GPU tier</dt>
      <dd>{data.gpu_tier || '—'}</dd>
    </div>
    <div>
      <dt>Member storage</dt>
      <dd>{data.member_storage || '—'}</dd>
    </div>
  </dl>
{:else}
  <dl class="facts inset">
    {#each Object.entries(data)
      .filter(([, v]) => v != null && typeof v !== 'object')
      .slice(0, 16) as [k, v]}
      <div>
        <dt>{titleCase(k)}</dt>
        <dd>{typeof v === 'boolean' ? (v ? 'Yes' : 'No') : v}</dd>
      </div>
    {/each}
  </dl>
{/if}
{#if (plan || status) && (drives.length || data.sources?.length)}
  <div class="tight">
    <div class="between">
      <h3>
        {data.sources ? 'Files selected for replacement' : 'Selected destinations'}
        <span class="count">{list.length}</span>
      </h3>
      {#if list.length > 12}<div class="actions">
          <button class="small" disabled={page === 0} onclick={() => page--}>Previous</button>
          <span class="mono">{page + 1} / {Math.ceil(list.length / 12)}</span>
          <button class="small" disabled={(page + 1) * 12 >= list.length} onclick={() => page++}>Next</button>
        </div>{/if}
    </div>
    {#if data.sources?.length}<input
        type="search"
        placeholder="Find a source file"
        aria-label="Filter source files"
        bind:value={query}
        oninput={() => (page = 0)}
      />{/if}
    <div class="list">
      {#each list.slice(page * 12, page * 12 + 12) as drive}
        <div class="row">
          <Icon name={drive.path ? 'file' : 'drives'} />
          <div class="stretch">
            <span>{drive.directory || drive.path}</span>
            {#if drive.path}<small>k{drive.k} · {bytes(drive.allocated_bytes)} allocated</small>
            {:else if status}<small>
                {count(drive.completed_members)} members · {drive.diagnosis?.condition || drive.status}
              </small>
            {:else}<small>
                {bytes(drive.capacity_bytes)} · {count(drive.members)} members · up to {count(
                  drive.group_members
                )} per group
              </small>{/if}
          </div>
          {#if drive.available === false}<span class="tag hot">Unavailable</span>{:else if drive.status}<span
              class="tag"
            >
              {drive.status}
            </span>{/if}
        </div>
      {/each}
    </div>
  </div>
{/if}
{#if skipped.length}
  <details open>
    <summary>Skipped drives · {skipped.length}</summary>
    {#each skipped.slice(0, 30) as d}<p class="hint">{d.directory || d.path || d} {d.reason || ''}</p>{/each}
  </details>
{/if}
{#if data.model_alternatives?.length}<details>
    <summary>Compare estimates</summary>
    {#each data.model_alternatives as alt}<pre>{JSON.stringify(alt, null, 2)}</pre>{/each}
  </details>{/if}
