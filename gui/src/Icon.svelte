<script lang="ts">
  import { paths } from './icons';
  let { name, size = 19 }: { name: string; size?: number } = $props();
</script>

<svg
  class="icon"
  aria-hidden="true"
  width={size}
  height={size}
  viewBox="0 0 24 24"
  stroke="currentColor"
  stroke-linecap="round"
  stroke-linejoin="round"
  stroke-width="1.75"
  fill="none"
>
  <path d={paths[name] ?? paths.jobs} />
</svg>
