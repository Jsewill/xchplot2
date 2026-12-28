import schema from '../catalog.json';

export type Fields = Record<string, string[]>;
export type Form = { command: string; values: Fields; farm?: string };
export type Field = {
  label: string;
  type: string;
  section: string;
  choices?: string[];
  hint?: string;
  info?: string;
  multi?: boolean;
};
export type Operation = {
  title: string;
  detail: string;
  area: string;
  keys: string[];
  quick?: string[];
  pos?: string[];
  fields?: Record<string, Partial<Field>>;
  required?: string[];
  json?: boolean;
};
export const groupCommand = (name: string) => schema.groupCommands.includes(name.split(' ')[0]);
export const groupOption = (name: string, key: string) => {
  if (key === 'group-members')
    return ['plot', 'market hire', 'market earn', 'market estimate'].includes(name);
  if (name === 'market find' || name === 'market pool')
    return key === 'interface' || key === 'discovery' || (name === 'market pool' && key === 'name');
  if (name === 'market hire') return key === 'fill' || key === 'members';
  return (
    (name === 'plot' || name === 'batch') &&
    (key.startsWith('compute-') || key.startsWith('offer-') || schema.groupOptions.includes(key))
  );
};
// Paid actions take a pool through different CLI arguments. A volunteer
// pool ID is never a paid route.
export const marketSource: Partial<Record<string, string>> = {
  'market hire': 'sources',
  'market offers': 'sources',
  'market earn': 'pool',
  'market check': 'source',
  'market room': 'source',
  'market save': 'privateLink',
  'market forget': 'alias',
};
export const operations: Record<string, Operation> = schema.operations;
export const fields: Record<string, Field> = schema.fields;
export function fieldFor(command: string, name: string): Field {
  return { ...fields[name], ...operations[command]?.fields?.[name] };
}
export const optionsFor = (op: Operation) => [...(op.pos || []), ...op.keys];
export const sensitive = new Set([
  'memo',
  'seed',
  'link',
  'sources',
  'source',
  'privateLink',
  'pool',
  'compute-key',
  'owner-share',
  'key',
]);
export const plots = ['fill', 'plot', 'batch', 'grow', 'resume'];
export const payments = ['market settle', 'market refund', 'market undo'];
export const ternary = (v?: string) => (v === 'yes' ? 'On' : v === 'no' ? 'Off' : 'Default');

export const nav = [
  { title: 'Overview', id: 'overview', heading: 'Farm overview', icon: 'overview' },
  { title: 'Plot jobs', id: 'jobs', icon: 'jobs' },
  { title: 'Drives', id: 'drives', icon: 'drives' },
  { title: 'Resources', id: 'resources', icon: 'resources' },
  { title: 'Activity', id: 'activity', icon: 'activity' },
  { title: 'Workers', id: 'workers', icon: 'workers', label: 'Compute' },
  { title: 'Compute pools', id: 'pools', icon: 'pools' },
  { title: 'Paid compute', id: 'market', icon: 'swap' },
  { title: 'Verify plots', id: 'verify', icon: 'verify', label: 'Maintenance' },
  { title: 'Diagnostics', id: 'diagnostics', icon: 'diagnostics' },
  { title: 'Tools', id: 'tools', icon: 'tools' },
];
export const titles: Record<string, string> = {
  ...Object.fromEntries(nav.map((item) => [item.id, item.heading || item.title])),
  settings: 'Settings',
  farms: 'My farms',
  guide: 'Getting started',
  connect: 'Farm access',
  tour: 'Guided examples',
};
export const commandIcon = (name: string) =>
  (
    ({
      practice: 'test',
      fill: 'drives',
      plot: 'file',
      plan: 'charts',
      grow: 'trend',
      status: 'eye',
      doctor: 'diagnostics',
      batch: 'jobs',
      resume: 'play',
      pause: 'pause',
      drain: 'download',
      retire: 'drives',
      verify: 'verify',
      phone: 'phone',
      devices: 'cpu',
      bench: 'activity',
      'market hire': 'bag',
      'market earn': 'gpu',
      'market status': 'receipt',
      'market estimate': 'calc',
      'market demo': 'play',
      'market undo': 'back',
      'market pool': 'cloud',
      'market offers': 'quote',
      'market check': 'verify',
      'market find': 'globe',
      'compute join': 'connect',
      'compute leave': 'stop',
      'compute status': 'activity',
      'compute discover': 'wave',
      'compute configure': 'sliders',
      'compute create': 'add',
      'compute invite': 'send',
      'compute broker': 'server',
      'compute firewall': 'shield',
    }) as Record<string, string>
  )[name] ?? (name.startsWith('market ') ? 'wallet' : name.startsWith('compute ') ? 'pools' : 'tools');

export function matches(text: string, query: string) {
  const normalize = (s: string) => s.toLowerCase().replace(/[_-]+/g, ' ').trim();
  const haystack = normalize(text);
  return normalize(query)
    .split(/\s+/)
    .every((word) => haystack.includes(word));
}
export function findActions(query: string) {
  return Object.entries(operations)
    .map(([name, op]) => {
      const primary = matches([name, op.title, op.area, op.detail].join(' '), query);
      const keys = query.trim()
        ? optionsFor(op).filter((k) => matches(`${k} ${fieldFor(name, k).label}`, query))
        : [];
      return { name, op, primary, keys };
    })
    .filter((item) => item.primary || item.keys.length)
    .sort((a, b) => Number(b.primary) - Number(a.primary));
}
