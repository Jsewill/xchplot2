#!/usr/bin/env bash
# Build the foreground worker with Android's command-line tools.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
out=$repo/build/android
endpoint=
archive=
key=
pass=
release=false
usage="Usage: bash contrib/android/build.sh [--output DIR] [--openssl-archive FILE]
    [--broker IP:PORT] [--arm64-only]
    or --release --keystore FILE --password-file FILE (arm64 only, no broker)"
abis=(arm64-v8a x86_64)
while (( $# )); do
    case "$1" in
        --output) out=$(realpath -m "$2"); shift 2 ;;
        --broker) endpoint=$2; shift 2 ;;
        --openssl-archive) archive=$(realpath "$2"); shift 2 ;;
        --arm64-only) abis=(arm64-v8a); shift ;;
        --release) release=true; shift ;;
        --keystore) key=$(realpath -m "${2:?Specify a keystore file}"); shift 2 ;;
        --password-file) pass=$(realpath -m "${2:?Specify a password file}"); shift 2 ;;
        --help) echo "$usage"; exit ;;
        *) echo "Unknown argument $1. Use --help." >&2; exit 2 ;;
    esac
done
if [[ $release == true ]]; then
    if [[ -n $endpoint || ! -f $key || ! -s $key || ! -f $pass || ! -s $pass ]]; then
        echo "$usage" >&2
        exit 2
    fi
    abis=(arm64-v8a)
elif [[ -n $key || -n $pass ]]; then
    echo "Supply signing credentials only with --release." >&2
    exit 2
fi
: "${ANDROID_HOME:?Set ANDROID_HOME to the Android SDK}"
export ANDROID_NDK_ROOT=${ANDROID_NDK_ROOT:-"$ANDROID_HOME/ndk/29.0.14206865"}
platform=$ANDROID_HOME/platforms/android-36/android.jar
export PATH="$ANDROID_HOME/build-tools/36.0.0:$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin:$PATH"
for tool in cmake ninja make perl cargo javac jar keytool aapt2 zipalign apksigner d8 zip llvm-strip openssl python3; do
    command -v "$tool" >/dev/null || { echo "Missing $tool. See contrib/android/README.md." >&2; exit 1; }
done
test -r "$platform" || { echo "Install the Android API 36 SDK platform." >&2; exit 1; }
if [[ -n $endpoint ]]; then
    python3 - "$endpoint" <<'PY'
import ipaddress, sys
try:
    address, port = sys.argv[1].split(':')
    ip = ipaddress.IPv4Address(address)
    # This only fills the address field. Shared addresses still require
    # an explicit VPN choice and a matching route on the phone.
    allowed = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.1/32", "100.64.0.0/10")
    if not any(ip in ipaddress.IPv4Network(net) for net in allowed) or not port.isdecimal() or not 0 < int(port) <= 65535:
        raise ValueError
except ValueError:
    sys.exit("The optional broker must be a LAN or private VPN IPv4 address and port.")
PY
fi
mkdir -p "$out/artifacts" "$out/logs"
stage=$(mktemp -d "$out/pack.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage"/{classes,dex,assets,java,lib}
if [[ $release == true ]]; then
    command -v cargo-about >/dev/null || { echo "Install cargo-about. See contrib/android/README.md." >&2; exit 1; }
    rust_docs="$(rustc --print sysroot)/share/doc/rust"
    mkdir -p "$stage/assets/rust-standard-library"
    cp "$rust_docs/COPYRIGHT-library.html" "$stage/assets/rust-standard-library/"
    cp -r "$rust_docs/licenses" "$stage/assets/rust-standard-library/"
else
    printf '%s\n' "$endpoint" > "$stage/assets/broker"
fi
cp "$repo"/{LICENSE,NOTICE} "$stage/assets/"
cp "$ANDROID_NDK_ROOT/NOTICE.toolchain" "$stage/assets/NDK.txt"

# Match ci/release/build-openssl-windows.ps1. Use a separate build per ABI.
version=3.5.9
sha=603f5602e2eef00d77fbd429d34dcd5822bb301757a1bc9cdb24c670f1eb859a
if [[ -z $archive ]]; then
    archive=$out/openssl-$version.tar.gz
    if [[ ! -f $archive ]]; then
        curl -fsSL --retry 2 "https://github.com/openssl/openssl/releases/download/openssl-$version/openssl-$version.tar.gz" -o "$stage/openssl.tar.gz"
        echo "$sha  $stage/openssl.tar.gz" | sha256sum -c -
        mv "$stage/openssl.tar.gz" "$archive"
    fi
fi
echo "$sha  $archive" | sha256sum -c -
source_options=()
for entry in pos2-chip:077c692b51a32cde748e6a8f1ccefe5354c81fa8:POS2_REFERENCE_DIR mdns:a569c4759bd47e0f2a7bfc4d4c19620445782806:XCHPLOT2_MDNS_DIR; do
    IFS=: read -r folder revision variable <<<"$entry"
    path=$repo/third_party/$folder
    if [[ -d "$path/.git" && $(git -C "$path" rev-parse HEAD) = "$revision" ]]; then
        source_options+=("-D$variable=$path")
    fi
done
for abi in "${abis[@]}"; do
    base=$out/$abi
    cpu=${abi/arm64-v8a/aarch64}
    target=$cpu-linux-android
    ssl=$base/ssl
    echo "Building $abi CPU worker"
    if [[ ! -f "$ssl/lib/libssl.a" || ! -f "$ssl/lib/libcrypto.a" || ! -f "$ssl/installed-$sha" ]]; then
        mkdir -p "$ssl/src"
        tar xzf "$archive" -C "$ssl/src" --strip-components=1
        (cd "$ssl/src" &&
         perl ./Configure "android-${abi%-v8a}" -D__ANDROID_API__=30 no-shared no-tests no-module no-engine no-apps --prefix=/ --libdir=lib &&
         make -j2 build_libs &&
         make DESTDIR="$ssl" install_dev) >"$out/logs/ssl-$abi" 2>&1 || { tail -20 "$out/logs/ssl-$abi"; exit 1; }
        touch "$ssl/installed-$sha"
    fi
    cp "$ssl/src/LICENSE.txt" "$stage/assets/OpenSSL.txt"
    CC="${target}30-clang" AR=llvm-ar cargo build --locked --release --target "$target" --target-dir "$out/cargo" \
        --manifest-path "$repo/keygen-rs/Cargo.toml" --jobs 2
    cmake -S "$here" -B "$base/native" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        "-DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK_ROOT/build/cmake/android.toolchain.cmake" \
        "-DANDROID_ABI=$abi" -DANDROID_PLATFORM=android-30 -DANDROID_STL=c++_static \
        "-DOPENSSL_ROOT_DIR=$ssl" "-DKEYGEN_LIBRARY=$out/cargo/$target/release/libpos2_keygen.a" \
        "${source_options[@]}"
    cmake --build "$base/native" --target switchboard --parallel 2
    mkdir "$stage/lib/$abi"
    llvm-strip --strip-unneeded -o "$stage/lib/$abi/libswitchboard.so" "$base/native/libswitchboard.so"
    cp "$base/native"/{PoS2,FSE,aes,mdns}.txt "$stage/assets/"
done

if [[ $release == true ]]; then
    cargo about generate --locked --offline --fail --manifest-path "$repo/keygen-rs/Cargo.toml" \
        --target aarch64-linux-android --output-file "$stage/assets/rust.txt" "$repo/ci/release/licenses.hbs"
    test -s "$stage/assets/rust.txt"
fi

cd "$stage"
aapt2 compile --dir "$here/res" -o res.zip
aapt2 link -o worker.apk -I "$platform" --java java --manifest "$here/AndroidManifest.xml" -A assets res.zip
javac -encoding UTF-8 --release 11 -classpath "$platform" -d classes java/org/xchplot2/switchboard/R.java "$here"/src/org/xchplot2/switchboard/*.java
jar cf app.jar -C classes .
d8 --release --min-api 30 --lib "$platform" --output dex app.jar
(cd dex && zip -q ../worker.apk classes.dex)
zip -q -0 worker.apk lib/*/libswitchboard.so
zipalign -P 16 -f 4 worker.apk aligned.apk

verify=()
if [[ $release == true ]]; then
    version=$(aapt2 dump badging aligned.apk | sed -n "s/^package: .*versionName='\\([^']*\\)'.*/\\1/p")
    [[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
    apk=xchplot2-$version-android-arm64-worker.apk
    verify+=(--release)
else
    # Keep the local test key across rebuilds so Android will allow an update.
    mkdir -p "$out/signing"
    key=$out/signing/debug.p12
    pass=$out/signing/password
    if [[ ! -f $key ]]; then
        openssl rand -hex 24 > "$pass"
        keytool -genkeypair -keystore "$key" -alias local -storetype PKCS12 -storepass:file "$pass" \
            -keyalg RSA -keysize 3072 -validity 3650 -dname "CN=xchplot2 local test"
    fi
    apk=xchplot2-android.apk
fi
apksigner sign --ks "$key" --ks-pass "file:$pass" --v4-signing-enabled false --out "$apk" aligned.apk
bash "$repo/ci/release/check-android-apk.sh" "$stage/$apk" "${verify[@]}"
sha256sum "$apk" | tee "$apk.sha256"
mv "$apk" "$apk.sha256" "$out/artifacts/"
echo "$out/artifacts/$apk"
