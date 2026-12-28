<script lang="ts">
  import { app } from './model.svelte';
  import farm from './farm.svg?raw';
  import network from '../../site/assets/network.svg?raw';
  import exchange from '../../site/assets/exchange.svg?raw';

  const art = { farm, network, exchange };
  let { name, alt }: { name: keyof typeof art; alt: string } = $props();
  // SVG images isolate their IDs and styles. Apply the app preference inside
  // that document too. Each original also respects the system preference.
  let svg = $derived(
    app.prefs.motion
      ? art[name]
      : art[name].replace('</svg>', '<style>*{animation:none!important}</style></svg>')
  );
</script>

<img class={{ farm: name === 'farm' }} src={'data:image/svg+xml,' + encodeURIComponent(svg)} {alt} />
