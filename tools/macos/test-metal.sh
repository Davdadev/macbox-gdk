#!/bin/sh
# Run the complete synthetic Metal suite and require hardware cases to execute.
set -eu
cd "$(dirname "$0")/../.."
root=$PWD
bridge="$root/target/metal"
stub="$bridge/x86_64-windows/macbox_metal.dll"
[ -f "$stub" ] && [ -f "$bridge/x86_64-unix/macbox_metal.so" ] || {
    echo "Build the Metal bridge first (see docs/macos.md)." >&2
    exit 1
}
if [ -z "${WINE:-}" ]; then
    for candidate in "$root/target/wine-cx/bin/wine" "$HOME/Library/Caches/macbox-gdk/target/wine-cx/bin/wine"; do
        [ -x "$candidate" ] && { WINE=$candidate; break; }
    done
fi
WINE=${WINE:-$(command -v wine || true)}
[ -x "$WINE" ] || { echo "Set WINE to a Wine executable." >&2; exit 1; }
# Wine runs each program as this loader; unsigned, MetalFX temporal cannot run.
loader="$(dirname "$WINE")/../lib/wine/x86_64-unix/wine"
if [ -f "$loader" ] && ! codesign --verify "$loader" 2> /dev/null; then
    echo "Wine's loader ($loader) has no valid code signature, so MetalFX temporal upscaling cannot run. Run ./setup.sh to sign it." >&2
    exit 1
fi
resources="$(dirname "$WINE")/../lib/external/D3DMetal.framework/Versions/A/Resources"
MACBOX_MSC_LIB=${MACBOX_MSC_LIB:-$resources/libmetalirconverter.dylib}
[ -f "$MACBOX_MSC_LIB" ] || { echo "Set MACBOX_MSC_LIB to the toolkit converter." >&2; exit 1; }
if [ -z "${MACBOX_HELPER_DXC:-}" ]; then
    DXC_LIB=${DXC_LIB:-$resources/libdxcompiler.dylib}
    [ -f "$DXC_LIB" ] || { echo "Set DXC_LIB to the toolkit shader compiler." >&2; exit 1; }
    MACBOX_HELPER_DXC="$root/target/dxc-d3dmetal"
    sh tools/macos/dxc-d3dmetal.sh "$MACBOX_HELPER_DXC"
    export DXC_LIB
fi
MACBOX_GPU=metal
MACBOX_METAL_DLL="Z:$(printf '%s' "$stub" | tr / '\\\\')"
WINEDLLPATH="$bridge${WINEDLLPATH:+:$WINEDLLPATH}"
export WINE MACBOX_GPU MACBOX_MSC_LIB MACBOX_METAL_DLL MACBOX_HELPER_DXC WINEDLLPATH

log=$(mktemp)
trap 'rm -f "$log"' EXIT
if ! tools/macos/test-wine.sh -p gdk-gpu --lib metal:: -- --test-threads=1 --nocapture >"$log" 2>&1; then
    cat "$log"
    exit 1
fi
cat "$log"
case "${MACBOX_METAL_TEX_HEAPS:-}" in
    small) texture_mode='MACBOX_METAL_TEX_HEAPS=small: using heaps for small private textures' ;;
    0) texture_mode='MACBOX_METAL_TEX_HEAPS=0: using standalone private textures' ;;
    *) texture_mode='' ;;
esac
if [ -n "$texture_mode" ] && ! grep -Fq "$texture_mode" "$log"; then
    echo "The selected private texture allocation mode did not run." >&2
    exit 1
fi
if grep -q 'SKIPPED' "$log" || ! grep -q '^test result: ok\. 94 passed; 0 failed; 0 ignored;' "$log"; then
    echo "The complete set of 94 Metal tests must run without skips." >&2
    exit 1
fi
# The temporal tests pass on spatial too, and two frames are too few to reach
# a GPU timeout, so check that the temporal scaler itself was made, that the
# bridge didn't turn temporal off, and that the Neural Engine accepted this
# process.
if ! grep -q 'MetalFX temporal scaler created' "$log" || grep -q -e 'com.apple.appleneuralengine' -e 'MetalFX temporal upscaling is off' "$log"; then
    echo "MetalFX temporal upscaling did not run cleanly: the temporal scaler was not made, the bridge turned temporal off, or the Neural Engine refused this process." >&2
    exit 1
fi
