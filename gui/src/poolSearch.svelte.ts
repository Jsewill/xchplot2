import { id, local, type Detail, type Reading } from './bridge';
import type { Fields } from './catalog';
import { busy } from './format';
import { app } from './model.svelte';

// Keep discovery and price checks in their own read-only tasks. Callers
// submit just the lookup arguments, never the parent form.
export function poolSearch(command: 'compute discover' | 'market find' | 'market offers') {
  let pending = $state('');
  let searching = $state(false);
  let result = $state.raw<Reading>();
  let message = $state('');

  async function search(values: Fields) {
    if (!app.local || app.tour || !app.available || searching) return;
    message = '';
    result = undefined;
    searching = true;
    try {
      const action = await local({
        kind: 'submit',
        request: id(),
        form: { command, values },
      });
      pending = action.id;
    } catch (error) {
      message = String(error);
      searching = false;
    }
  }

  $effect(() => {
    if (!pending) return;
    const task = app.snapshot.tasks.find((t) => t.id === pending);
    if (!task || busy(task.phase)) return;
    const request = pending;
    pending = '';
    void local<Detail>({ kind: 'detail', id: request })
      .then((detail) => {
        const key = command === 'market offers' ? 'offers' : 'pools';
        result = detail.messages.find((report) => Array.isArray(report[key]));
        if (!result) message = detail.task.error || `Could not list ${key}. Try again.`;
      })
      .catch((error) => (message = String(error)))
      .finally(() => (searching = false));
  });

  return {
    search,
    get searching() {
      return searching;
    },
    get result() {
      return result;
    },
    get message() {
      return message;
    },
  };
}
