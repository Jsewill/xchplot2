export function count(x: unknown) {
  if (typeof x === 'string' && /^\d+$/.test(x)) return BigInt(x).toLocaleString();
  return typeof x === 'number' && Number.isFinite(x) ? x.toLocaleString() : '—';
}
export function bytes(x?: number | string | null) {
  if (x == null || !Number.isFinite(+x) || +x < 0) return '—';
  const n = Math.min(5, Math.max(0, Math.floor(Math.log(+x || 1) / Math.log(1024))));
  return `${+(+x / 1024 ** n).toFixed(n > 0 ? 1 : 0)} ${['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB'][n]}`;
}
export function span(seconds?: number | null) {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return '—';
  const n = Math.floor(seconds);
  if (n < 60) return `${+seconds.toFixed(1)}s`;
  if (n < 3600) return `${Math.floor(n / 60)}m ${n % 60}s`;
  if (n < 86400) return `${Math.floor(n / 3600)}h ${Math.floor(n / 60) % 60}m`;
  return `${Math.floor(n / 86400)}d ${Math.floor(n / 3600) % 24}h`;
}
// Match dashboard_pace, including very fast test plots.
export function memberTime(seconds?: number | null) {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return '—';
  return seconds < 0.01 ? '<0.01' : seconds.toFixed(seconds < 10 ? 2 : 1);
}
export function stamp(time?: number | null) {
  if (!time) return '—';
  return new Date(time * 1000).toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  });
}
export function age(s: number, time: number) {
  return !s ? 'Waiting' : Math.abs(time - s) < 5 ? 'Just now' : `${span(Math.max(0, time - s))} ago`;
}
export function titleCase(s: string) {
  return s.replace(/[_-]/g, ' ').replace(/^\w/, (c) => c.toUpperCase());
}
export function nameOf(path?: string) {
  return path?.split(/[\\/]/).filter(Boolean).at(-1) || path || 'This computer';
}
export function ratio(done?: number, total?: number): number {
  return done && total ? Math.min(100, Math.max(0, Math.round((1000 * done) / total) / 10)) : 0;
}
export const phaseName: Record<string, string> = {
  checking: 'Preparing review',
  review: 'Review needed',
  ready: 'Awaiting start',
  running: 'Running',
  stopping: 'Stopping safely',
  stopped: 'Stopped',
  done: 'Complete',
  incomplete: 'Partly complete',
  failed: 'Needs attention',
  expired: 'Review closed',
  inspect: 'Check saved work',
};
export const busy = (p: string) => ['checking', 'running', 'stopping'].includes(p);
export const open = (p: string) => busy(p) || p === 'review' || p === 'ready';
export const tone = (p: string) =>
  ['failed', 'incomplete', 'offline', 'inspect', 'blocked'].includes(p)
    ? 'hot'
    : ['review', 'ready', 'checking', 'waiting', 'stopping', 'pending'].includes(p)
      ? 'gold'
      : ['done', 'running', 'active', 'complete'].includes(p)
        ? 'mint'
        : 'muted';
