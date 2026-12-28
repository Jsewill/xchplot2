#!/usr/bin/env bash
# Both Android apps stage the signed APK before giving it a release name.
set -euo pipefail
if (( $# < 1 || $# > 2 )) || [[ $# == 2 && $2 != --release ]]; then
    echo "Usage: bash ci/release/check-android-apk.sh APK [--release]" >&2
    exit 2
fi

zipalign -c -P 16 4 "$1"
report=$(apksigner verify --verbose --print-certs "$1")
if ! grep -Fxq 'Number of signers: 1' <<< "$report"; then
    echo "Expected one Android signing identity." >&2
    exit 1
fi
if [[ ${2:-} == --release ]]; then
    # SDK 36 and 37 label the signer differently. Both print the subject
    # after "certificate DN:". Reject the SDK and project test identities.
    if ! grep -q 'certificate DN: .' <<< "$report" ||
        grep -Eiq 'certificate DN: .*[^[:alnum:]](android)?(debug|test|tester|testing)(key)?([^[:alnum:]]|$)' <<< "$report"; then
        echo "Use a dedicated release key. Debug and test keys are for local installs." >&2
        exit 1
    fi
fi
grep -F 'certificate SHA-256 digest:' <<< "$report"
