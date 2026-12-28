#!/usr/bin/env bash
# Package an installable APK from the arm64 release build. The worker has its
# own package and signing process in contrib/android/build.sh.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
gui=$(cd "$here/.." && pwd)
repo=$(cd "$gui/.." && pwd)
project=$gui/src-tauri/gen/android
out=$repo/build/android-gui/artifacts
key=
pass=
check=false
release=()
usage="Usage: bash mobile/package-android.sh --check | [--release] --keystore FILE [--password-file FILE] [--output DIR]"
while (( $# )); do
    case "$1" in
        --check) check=true; shift ;;
        --release) release=(--release); shift ;;
        --keystore) key=${2:?Specify a keystore file}; shift 2 ;;
        --password-file) pass=${2:?Specify a password file}; shift 2 ;;
        --output) out=$(realpath -m "${2:?Specify an output directory}"); shift 2 ;;
        --help) echo "$usage"; exit ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
done
if [[ $check == true && ( -n $key || -n $pass || ${#release[@]} != 0 ) ]] ||
   [[ $check == false && ( ! -f $key || ( -n $pass && ! -f $pass ) ) ]]; then
    echo "$usage" >&2
    exit 2
fi
: "${ANDROID_HOME:?Set ANDROID_HOME to the Android SDK}"
export PATH="$ANDROID_HOME/build-tools/37.0.0:$PATH"
apk=("$project"/app/build/outputs/apk/universal/release/*-unsigned.apk)
if [[ ${#apk[@]} != 1 || ! -f ${apk[0]} ]]; then
    echo "Build one unsigned arm64 release APK first. See gui/README.md." >&2
    exit 1
fi
version=$(node -p 'require(process.argv[1]).version' "$gui/src-tauri/tauri.conf.json")
# Match Tauri's default Android versionCode for the release version.
IFS=. read -r major minor patch <<< "$version"
code=$((major * 1000000 + minor * 1000 + patch))
if [[ $check == true ]]; then
    stage=$(mktemp -d)
else
    mkdir -p "$out"
    stage=$(mktemp -d "$out/pack.XXXXXXXX")
fi
trap 'rm -rf -- "$stage"' EXIT

aapt2 dump badging "${apk[0]}" > "$stage/badging"
aapt2 dump xmltree "${apk[0]}" --file AndroidManifest.xml > "$stage/manifest"
unzip -Z1 "${apk[0]}" > "$stage/files"
grep -Fx 'lib/arm64-v8a/libxchplot2_gui.so' "$stage/files"
grep -Fx "native-code: 'arm64-v8a'" "$stage/badging"
grep -F "package: name='io.github.jsewill.xchplot2' versionCode='$code' versionName='$version'" "$stage/badging"
grep -Fx "minSdkVersion:'24'" "$stage/badging"
grep -Fx "targetSdkVersion:'37'" "$stage/badging"
grep '^launchable-activity:' "$stage/badging" | grep -F "name='io.github.jsewill.xchplot2.MainActivity'"
grep -F '="io.github.jsewill.xchplot2.FarmActivity"' "$stage/manifest"
for permission in INTERNET ACCESS_LOCAL_NETWORK CAMERA POST_NOTIFICATIONS; do
    grep -Fx "uses-permission: name='android.permission.$permission'" "$stage/badging"
done
for camera in camera camera.any camera.autofocus; do
    grep -F "uses-feature-not-required: name='android.hardware.$camera'" "$stage/badging"
done
grep -E ':allowBackup\(.*\)=false$' "$stage/manifest"
grep -E ':usesCleartextTraffic\(.*\)=false$' "$stage/manifest"
if grep -Fxq application-debuggable "$stage/badging"; then
    echo "Use a release build for the installable APK." >&2
    exit 1
fi
if [[ $check == true ]]; then
    zipalign -c -P 16 4 "${apk[0]}"
    exit
fi

# Package the runtime notices with the APK so they stay with the app when
# someone transfers it to a phone. Leave Gradle's unsigned file intact.
licenses=$stage/assets/licenses
mkdir -p "$licenses"
cp "$repo"/{LICENSE,NOTICE} "$repo"/site/assets/{Barlow,FiraMono}-OFL.txt "$licenses/"
rust_docs="$(rustc --print sysroot)/share/doc/rust"
mkdir -p "$licenses/rust-standard-library"
cp "$rust_docs/COPYRIGHT-library.html" "$licenses/rust-standard-library/"
cp -r "$rust_docs/licenses" "$licenses/rust-standard-library/"
cp "$NDK_HOME/NOTICE.toolchain" "$licenses/NDK.txt"
cp "$gui/node_modules/svelte/LICENSE.md" "$licenses/svelte.txt"
cp "$gui/node_modules/esm-env/LICENSE" "$licenses/esm-env.txt"
cp "$gui/node_modules/@tauri-apps/api/LICENSE-MIT" "$licenses/tauri-js.txt"
for plugin in plugin-barcode-scanner plugin-notification; do
    cp "$gui/node_modules/@tauri-apps/$plugin/LICENSE.spdx" "$licenses/$plugin.spdx"
done
cargo about generate --locked --offline --fail --features custom-protocol --target aarch64-linux-android \
    --manifest-path "$gui/src-tauri/Cargo.toml" --output-file "$licenses/gui-rust.txt" "$repo/ci/release/licenses.hbs"
(cd "$project" && ./gradlew --offline --no-configuration-cache -q -I "$here/notices.gradle" \
    "-PnoticesDir=$licenses" :app:androidNotices)
test -s "$licenses/android.txt"
test -s "$licenses/gui-rust.txt"
cp "${apk[0]}" "$stage/unsigned.apk"
(cd "$stage" && zip -qr unsigned.apk assets/licenses)
zipalign -P 16 -f 4 "$stage/unsigned.apk" "$stage/aligned.apk"

file=xchplot2-$version-android-arm64-test.apk
if (( ${#release[@]} )); then file=xchplot2-$version-android-arm64.apk; fi
options=(--ks "$key")
if [[ -n $pass ]]; then options+=(--ks-pass "file:$pass"); fi
apksigner sign "${options[@]}" --v4-signing-enabled false --out "$stage/signed.apk" "$stage/aligned.apk"
bash "$repo/ci/release/check-android-apk.sh" "$stage/signed.apk" "${release[@]}"
mv "$stage/signed.apk" "$stage/$file"
(cd "$stage" && sha256sum "$file" > "$file.sha256")
mv "$stage/$file" "$stage/$file.sha256" "$out/"
echo "$out/$file"
