// Tauri regenerates gen/apple. Keep the brand assets and descriptions beside
// the application sources and verify the generated asset catalog before use.
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const root = fileURLToPath(new URL('../src-tauri/', import.meta.url));
const set = join(root, 'gen/apple/Assets.xcassets/AppIcon.appiconset');
const contents = JSON.parse(readFileSync(join(set, 'Contents.json'), 'utf8'));
for (const { filename, size, scale } of contents.images) {
  if (!filename) continue;
  const source = join(root, 'icons/ios', filename);
  if (!existsSync(source)) throw new Error(`Missing iOS app icon ${filename}.`);
  const icon = readFileSync(source);
  const [width, height] = size.split('x').map((points) => Number(points) * parseInt(scale, 10));
  // Check the PNG header against Xcode's point size and scale. Tauri's
  // generator can leave an alpha channel even on a solid background.
  if (icon.readUInt32BE(16) !== width || icon.readUInt32BE(20) !== height || icon[25] !== 2) {
    throw new Error(`Export ${filename} as a ${width} × ${height} RGB PNG without an alpha channel.`);
  }
  writeFileSync(join(set, filename), icon);
}
if (!contents.images.some((icon) => icon.filename && icon.size === '1024x1024')) {
  throw new Error('The generated Apple project needs a 1024 × 1024 app icon.');
}
