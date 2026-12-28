import type { Reading } from './bridge';

// Replots have a fixed layout. The global receipt cursor can lag individual
// drives, so use each drive's durable prefix even while a peer is offline.
export function driveRows(status?: Reading | null): Reading[] {
  if (!status?.replot_status) return Array.isArray(status?.destinations) ? status.destinations : [];
  const index = (list: Reading[] = []) => new Map(list.map((d) => [d.directory, d]));
  const owners = index(status.coordinator?.destinations);
  const completed = index(status.destination_completions);
  return (status.current_space_observations ?? []).map((d: Reading) => {
    const owner = owners.get(d.directory);
    const available = d.matches_reviewed_identity === true;
    const issue = !available
      ? 'Reconnect the reviewed drive at this location.'
      : completed.get(d.directory)?.issue;
    return {
      ...d,
      replot: true,
      available,
      owner,
      control: owner?.effective_control ?? status.effective_control,
      status: issue
        ? 'Check drive'
        : d.completed_files === d.admitted_files && d.completed_files != null
          ? 'complete'
          : owner?.activity || 'Awaiting replacement',
      pending_files: Math.max(0, d.admitted_files - d.completed_files),
      diagnosis: issue ? { blocking: true, condition: issue } : undefined,
    };
  });
}
