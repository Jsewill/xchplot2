import { invoke, isTauri } from '@tauri-apps/api/core';
import type { Form } from './catalog';

export type Reading = Record<string, any>;
export type Features = {
  platform: string;
  local: boolean;
  scanner: boolean;
  version: string;
  protocol: number;
};
export type Task = {
  id: string;
  command: string;
  title: string;
  phase: string;
  created: number;
  updated: number;
  started: number;
  version: number;
  code?: number;
  error?: string;
  scope?: Form;
  canOffer?: boolean;
  watch: boolean;
};
export type Detail = {
  task: Task;
  messages: Reading[];
  output: string;
  diagnostic: string;
  limited: boolean;
  form?: Form;
  expires?: number;
};
export type Farm = {
  id: string;
  seen: number;
  locator: Form;
  target?: Form;
  summary: Reading;
  fresh: boolean;
};
export type History = [number, number, number][];
export type FarmDetail = { farm: Farm; sample?: Reading; history: History };
export type Snapshot = {
  revision: string;
  version: string;
  time: number;
  engine?: string;
  warning?: string;
  error?: string;
  build?: { gpu_build: string; group_commands: boolean; revision: string; tiers: string };
  tasks: Task[];
  farms: Farm[];
  recent: Reading[];
  access: Reading;
  unchanged?: boolean;
};
export type Device = {
  id: string;
  origin: string;
  name: string;
  role: string;
  seen: number;
  ended?: boolean;
  device: string;
  last?: Reading;
};
export const native = isTauri();
export function id() {
  return [...crypto.getRandomValues(new Uint8Array(20))].map((v) => v.toString(16).padStart(2, '0')).join('');
}
export const local = <T = Reading>(request: Reading) => invoke<T>('local', { request });
export const peer = <T = Reading>(request: Reading) => invoke<T>('peer', { request });
export const selectPath = (kind: string, multiple = false) =>
  invoke<string[]>('select_path', { kind, multiple });
export const qr = (text: string) => invoke<string>('make_qr', { text });
export const about = () =>
  native
    ? invoke<Features>('about')
    : Promise.resolve({
        platform: 'browser',
        local: false,
        version: '',
        scanner: false,
        protocol: 1,
      });
export const phoneAccess = (worker = false) => invoke<void>('phone_access', { worker });
export const addLauncher = () => invoke<void>('add_launcher');
export async function scan(active: () => boolean) {
  const scanner = await import('@tauri-apps/plugin-barcode-scanner');
  if (!active()) return '';
  const permission = await scanner.checkPermissions();
  if (!active()) return '';
  if (permission !== 'granted' && (await scanner.requestPermissions()) !== 'granted') {
    throw Error('Camera access is off. Paste the invitation or allow the camera in system settings.');
  }
  if (!active()) return '';
  return (await scanner.scan({ windowed: true, formats: [scanner.Format.QRCode] })).content;
}
export async function cancelScan() {
  await (await import('@tauri-apps/plugin-barcode-scanner')).cancel();
}
export async function allowNotifications() {
  const plug = await import('@tauri-apps/plugin-notification');
  return (await plug.isPermissionGranted()) || (await plug.requestPermission()) === 'granted';
}
export async function notify(message: string) {
  const plug = await import('@tauri-apps/plugin-notification');
  if (await plug.isPermissionGranted()) plug.sendNotification({ title: 'xchplot2', body: message });
}

// A hosted view has no native bridge. This short-lived credential stays in the
// same HTTPS tab and can only reach the fixed, remote API on its own origin.
const sessionKey = 'xchplot2-pairing';
export function linked(): Device | undefined {
  try {
    return JSON.parse(sessionStorage.getItem(sessionKey) || 'null')?.device;
  } catch {
    return undefined;
  }
}
export function accessEnded(deviceId: string) {
  if (native) return;
  const device = linked();
  if (device?.id === deviceId)
    sessionStorage.setItem(sessionKey, JSON.stringify({ device: { ...device, ended: true } }));
}
export function unlink() {
  sessionStorage.removeItem(sessionKey);
}
async function webRequest(path: 'pair' | 'action', token: string, body: Reading): Promise<Reading> {
  const response = await fetch('/api/' + path, {
    method: 'POST',
    body: JSON.stringify(body),
    credentials: 'omit',
    cache: 'no-store',
    signal: AbortSignal.timeout(24000),
    redirect: 'error',
    headers: { 'content-type': 'application/json', authorization: 'Bearer ' + token },
  });
  if (path === 'action' && response.status === 401) {
    if (body.kind === 'summary' || body.kind === 'observe') return { ended: true };
    throw Error('Access ended. Check with the owner before trying again.');
  }
  if (!response.ok) throw Error('The controller could not read the request. Check the app version.');
  const reply = await response.json();
  if (reply.version !== 1 || reply.error || !reply.data)
    throw Error(reply.error || 'Use the matching controller version.');
  return reply.data;
}
export async function connect(link: string, name: string, role: string): Promise<Device> {
  if (native) return peer<Device>({ kind: 'pair', link, name, role });
  const url = new URL(link);
  if (url.origin !== location.origin || url.protocol !== 'https:' || !url.hash.startsWith('#pair=')) {
    throw Error('Open the complete HTTPS invitation from the farm owner in this tab.');
  }
  const data = await webRequest('pair', url.hash.slice(6).split('.')[0], { name, role });
  const device = {
    name: data.name,
    id: data.id,
    device: data.id,
    role: data.role,
    origin: url.origin,
    seen: Date.now() / 1000,
  };
  sessionStorage.setItem(sessionKey, JSON.stringify({ device, secret: data.token }));
  return device;
}
function browserToken(deviceId: string) {
  const data = JSON.parse(sessionStorage.getItem(sessionKey) || 'null');
  if (data?.device.id !== deviceId) throw Error('Pair this tab again to see the selected farm.');
  return data.secret as string;
}
export function remote(deviceId: string, action: Reading) {
  if (native) return peer({ kind: 'read', id: deviceId, action });
  return webRequest('action', browserToken(deviceId), action);
}
export async function webStream(deviceId: string, receive: (sample: Reading) => void, signal: AbortSignal) {
  if (signal.aborted) return;
  // The controller sends a fresh reading at least every 12 seconds. Don't
  // leave stale controls enabled if the network goes silent without closing.
  const stream = new AbortController();
  const cancel = () => stream.abort();
  signal.addEventListener('abort', cancel, { once: true });
  let timer = setTimeout(cancel, 30000);
  try {
    const response = await fetch('/api/events', {
      signal: stream.signal,
      cache: 'no-store',
      credentials: 'omit',
      redirect: 'error',
      headers: { authorization: 'Bearer ' + browserToken(deviceId) },
    });
    if (response.status === 401) {
      receive({ ended: true });
      return;
    }
    if (!response.ok || !response.body)
      throw Error('Access is no longer available. Ask the owner to check this device.');
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let lines = '';
    while (!stream.signal.aborted) {
      const { value, done } = await reader.read();
      if (done) break;
      lines += decoder.decode(value, { stream: true });
      if (lines.length > 262144) throw Error('Controller update too large.');
      const parts = lines.split('\n');
      lines = parts.pop() || '';
      for (const line of parts)
        if (line.startsWith('data:')) {
          clearTimeout(timer);
          timer = setTimeout(cancel, 30000);
          receive(JSON.parse(line.slice(5)));
        }
    }
  } catch (error) {
    if (stream.signal.aborted && !signal.aborted) throw Error('The farm stopped responding.');
    throw error;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener('abort', cancel);
    stream.abort();
  }
}
