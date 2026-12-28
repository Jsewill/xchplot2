import { defineConfig } from 'vite';
import { svelte } from '@sveltejs/vite-plugin-svelte';

export default defineConfig({
  plugins: [svelte()],
  clearScreen: false,
  server: { port: 5173, strictPort: true, fs: { allow: ['.', '../site/assets'] } },
  build: { target: ['safari15', 'chrome105', 'firefox105'], assetsInlineLimit: 0 },
});
