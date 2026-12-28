import { app } from './model.svelte';
import type { Farm, Reading } from './bridge';
import { marketSource, type Fields } from './catalog';
import { count } from './format';

export const byProfile = () => ({ network: [app.marketNetwork], profile: [app.profile] });

// Use the pinned link for a discovered public pool. The engine reports
// private routes by saved name only.
export function choosePool(pool: Reading, data: Reading) {
  const { command, values } = app.draft;
  const field = marketSource[command];
  if (
    !field ||
    (values.profile?.[0] || 'default') !== data.profile ||
    (values.network?.[0] || 'testnet11') !== data.network
  )
    return;
  values.network = [data.network];
  values.profile = [data.profile];
  const value = field === 'alias' ? pool.name : pool.link || pool.name;
  values[field] = [value];
  delete values.public;
  app.alert = '';
  app.poolHint = {
    name: pool.name,
    value,
    scope: pool.scope,
    public: pool.public,
    network: data.network,
    profile: data.profile,
  };
}

// A job opened by manifest can still report a usable member directory.
export function fillDestination(farm: Farm | undefined = app.chosen) {
  if (!app.tour && farm && !farm.summary.replot && farm.summary.control !== 'retired') {
    return (farm.target ?? farm.locator).values.job?.[0];
  }
}

// Only reuse input from the task whose result is open.
export function taskFields(...keys: string[]): Fields {
  const task = app.detail?.task;
  if (!task || app.draftTask !== task.id || app.draft.command !== task.command) return {};
  return Object.fromEntries(Object.entries(app.draft.values).filter(([key]) => keys.includes(key)));
}

// An older report can be reopened while another market profile is selected.
// Keep follow-up actions on the profile that owns the order.
export const marketScope = (data: Reading): Fields => ({
  ...taskFields('chia-executable', 'chia-root'),
  profile: [data.profile],
  network: [data.network],
});

export function orderForm(data: Reading, id: string, action: string, options: Fields = {}) {
  app.form('market ' + action, {
    ...options,
    ...marketScope(data),
    orderId: [id],
    ...(action === 'status' ? { chain: ['yes'] } : {}),
  });
}

export const deadline = (time: number) => new Date(time * 1000).toLocaleString();
export const units = (value: number, unit: string) => count(value) + ' ' + unit + (value === 1 ? '' : 's');
