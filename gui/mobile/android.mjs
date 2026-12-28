// Keep Tauri's generated Gradle project disposable. Only the Android-specific
// permissions, icon and native commands belong in source control.
import { cpSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const native = fileURLToPath(new URL('../src-tauri/', import.meta.url));
const app = join(native, 'gen/android/app/src/main');
const manifest = join(app, 'AndroidManifest.xml');
let xml = readFileSync(manifest, 'utf8');
if (!xml.includes('android.permission.ACCESS_LOCAL_NETWORK')) {
  xml = xml.replace(
    '<application',
    `<uses-permission android:name="android.permission.ACCESS_LOCAL_NETWORK" />
    <queries>
        <package android:name="org.xchplot2.switchboard" />
    </queries>

    <application
        android:allowBackup="false"`
  );
}
// The scanner plugin requires a camera by default. Pasting an invitation
// works on any device, including tablets with no rear-facing camera.
if (!xml.includes('xmlns:tools=')) {
  xml = xml.replace('<manifest ', '<manifest xmlns:tools="http://schemas.android.com/tools" ');
}
for (const type of ['camera', 'camera.any', 'camera.autofocus']) {
  const name = `android.hardware.${type}`;
  const feature = `<uses-feature android:name="${name}" android:required="false" tools:node="replace" />`;
  const old = `<uses-feature android:name="${name}" android:required="false" />`;
  xml = xml.replace(old, feature);
  if (!xml.includes(feature)) xml = xml.replace('<queries>', `${feature}\n    <queries>`);
}
// Keep Tauri's configuration handling on the private farm window. Only
// the launcher that checks for a working WebView accepts external starts.
if (!xml.includes('android:name=".FarmActivity"')) {
  const changes = xml.match(/android:configChanges="[^"]+"/)?.[0];
  if (!changes) throw new Error('Missing Tauri activity configuration.');
  xml = xml.replace(
    '</application>',
    `    <activity
            android:name=".FarmActivity"
            ${changes}
            android:launchMode="singleTask"
            android:exported="false" />
    </application>`
  );
}
if (
  !xml.includes('android:allowBackup="false"') ||
  !xml.includes('android:name=".FarmActivity"') ||
  !xml.includes('android.permission.ACCESS_LOCAL_NETWORK')
) {
  throw new Error('Check the Android app manifest before building.');
}
writeFileSync(manifest, xml);
for (const file of ['MainActivity.kt', 'FarmAccessPlugin.kt']) {
  cpSync(new URL(`./${file}`, import.meta.url), join(app, 'java/io/github/jsewill/xchplot2', file));
}
cpSync(join(native, 'icons/android'), join(app, 'res'), { recursive: true });
