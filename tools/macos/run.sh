#!/bin/sh
# Builds MacBox for Windows and runs it on macOS under CrossOver Wine.
# Defaults to the native Metal backend (MACBOX_GPU=metal) with Apple Silicon
# compatibility switches enabled; any environment variable you set wins.
#
# Usage:
#   tools/macos/run.sh config
#   tools/macos/run.sh inspect /path/to/your/title.exe
#   tools/macos/run.sh run --execute /path/to/your/title.exe
#   MACBOX_GPU=d3d12 tools/macos/run.sh run --execute /path/to/your/title.exe
#
# POSIX paths (/...) in arguments (before `--`) and MACBOX_* path variables
# are converted to Wine Z:\... paths automatically.
# MACBOX_DIAGNOSTICS=1 builds with the diagnostics Cargo feature.
set -e
cd "$(dirname "$0")/../.."
ROOT="$PWD"
TARGET=x86_64-pc-windows-gnullvm
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"

d() { eval "[ -n \"\${$1+x}\" ]" || export "$1=$2"; }
winpath() {
    case "$1" in
        /*) printf 'Z:%s' "$1" | tr '/' '\\' ;;
        *)  printf '%s' "$1" ;;
    esac
}

if [ -z "${WINE:-}" ]; then
    WINE="$ROOT/target/wine-cx/bin/wine"
    [ -x "$WINE" ] || WINE="$HOME/Library/Caches/macbox-gdk/target/wine-cx/bin/wine"
fi
[ -x "$WINE" ] || { echo "no Wine at $WINE: run ./setup.sh first" >&2; exit 1; }
WINE_LIB="$(dirname "$WINE")/../lib"
[ -d "$WINE_LIB/external/D3DMetal.framework" ] || [ -f "${MACBOX_MSC_LIB:-}" ] || {
    echo "D3DMetal is missing: run ./setup.sh (or set MACBOX_MSC_LIB to libmetalirconverter.dylib)" >&2
    exit 1
}

# Build the D3DMetal DXC helper if available so build-time shader probes work.
DXC_LIB="${DXC_LIB:-$WINE_LIB/external/D3DMetal.framework/Versions/A/Resources/libdxcompiler.dylib}"
if [ -z "${MACBOX_HELPER_DXC:-}" ] && [ -f "$DXC_LIB" ]; then
    helper="$ROOT/target/dxc-d3dmetal"
    mkdir -p "$ROOT/target"
    if [ ! -x "$helper" ] || [ tools/macos/dxc-d3dmetal.sh -nt "$helper" ]; then
        sh tools/macos/dxc-d3dmetal.sh "$helper" || helper=
    fi
    if [ -n "$helper" ]; then
        export DXC_LIB MACBOX_HELPER_DXC="$helper"
    fi
fi

# Default to the native Metal backend and auto-wire its Unix/PE bridge + MSC.
d MACBOX_GPU metal
if [ "$MACBOX_GPU" = metal ]; then
    BRIDGE="$ROOT/target/metal"
    STUB="$BRIDGE/x86_64-windows/macbox_metal.dll"
    UNIX_SO="$BRIDGE/x86_64-unix/macbox_metal.so"
    if [ ! -f "$STUB" ] || [ ! -f "$UNIX_SO" ] || [ tools/macos/metal-bridge.sh -nt "$UNIX_SO" ]; then
        CC_WIN="${CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER:-$ROOT/tools/macos/gnullvm-cc.sh}"
        sh tools/macos/metal-bridge.sh "$BRIDGE" "$CC_WIN"
    fi
    d MACBOX_METAL_DLL "$(winpath "$STUB")"
    d MACBOX_MSC_LIB "$WINE_LIB/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib"
    d MACBOX_METAL_CACHE "$HOME/Library/Caches/macbox-gdk/metal-cache"
    # The installed CrossOver loader shares Metal's archive scratch directory
    # with other titles. Keep reading warm shards without contributing writes.
    case "$(/bin/realpath "$WINE")" in
        *.app/Contents/SharedSupport/CrossOver/*) d MACBOX_METAL_ARCHIVE_WRITE 0 ;;
    esac
    d MACBOX_UNIX_WATCH 1
    d MACBOX_METAL_RETINA 0
    d MACBOX_METAL_RT_COMPRESS 0
    d MACBOX_METAL_LAZY_CPU_WRAPS 0
    d MACBOX_METAL_AMORTIZE_VIEW_PRUNE 1
    d MACBOX_METAL_CLEAN_VERIFY 1
    export WINEDLLPATH="$BRIDGE${WINEDLLPATH:+:$WINEDLLPATH}"
fi

# Auto-tune Metal memory defaults for <=16 GiB Apple Silicon Macs and enable
# hardware RayQuery RT by default on M3+ (Apple9+) Macs with >16 GiB RAM
# (explicit user environment variables always win via `d`).
HOST_RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
CPU_BRAND="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "")"
if [ "$MACBOX_GPU" = metal ] && [ "${HOST_RAM_BYTES:-0}" -gt 0 ] 2>/dev/null; then
    if [ "$HOST_RAM_BYTES" -le 17179869184 ]; then
        d MACBOX_METAL_MAX_TEX_DIM 128
        d MACBOX_WINDOW_MAX 1280x720
        d MACBOX_METALFX_FG 0
    fi
fi

# Generic Apple Silicon / RDNA2 wave64-to-SIMD32 / DirectStorage compatibility
# defaults (override any switch in your environment).
# macOS 26.x Rosetta cannot resume 32-byte AVX stores across write-guarded
# pages; default fault tracking off below macOS 27 unless explicitly set.
MACOS_MAJOR="$(sw_vers -productVersion 2>/dev/null | cut -d. -f1)"
if [ "${MACOS_MAJOR:-0}" -ge 27 ] 2>/dev/null; then
    d MACBOX_FAULT_TRACKING 1
else
    d MACBOX_FAULT_TRACKING 0
fi
# With fault tracking on (macOS 27+) and the Metal backend, default to the
# picture-safe staged-copy rules (`MACBOX_NMT_PAGES=1`: count, copies and
# views): full write-fault guarding of streaming memory stutters. Set
# MACBOX_NMT_PAGES=0 to guard everything as before.
if [ "$MACBOX_GPU" = metal ] && [ "$MACBOX_FAULT_TRACKING" = 1 ]; then
    d MACBOX_NMT_PAGES 1
fi
d MACBOX_VETTED_PAGES 1
d MACBOX_OPENED_FAULTS 1
d MACBOX_WATCH_RUNS 1
d MACBOX_NMT_COPIES locks
d MACBOX_ALIAS_BUFFERS 1
d MACBOX_COPY_ORDER split
d MACBOX_DSTORAGE_ORDER 1
d MACBOX_DSTORAGE_WORKERS 6
d MACBOX_DSTORAGE_OPTIONS 1
d MACBOX_SCREEN_PASS_WAIT 15
d MACBOX_PRESENT_COMPOSITE 1
d MACBOX_HALVES_LOCAL 1
d MACBOX_HALVES_SHARED_LDS 1
d MACBOX_PAIRED_WAVES 1
d MACBOX_HALVES_LDS_ORDER 1
d MACBOX_HALVES_ORDER 1
d MACBOX_HALVES_EXCHANGE 1
d MACBOX_HALVES_WALK 1
d MACBOX_HALVES_LDS_ROUNDS 1
d MACBOX_HALVES_WHOLE_WAVE 1
d MACBOX_HALVES_FAST_FIRST 1
d MACBOX_HALVES_ORDER 1
d MACBOX_UAV_SIZE_LEVEL0 1
d MACBOX_CODE_TABLE_LOADS 1
d MACBOX_SHADER_CLEAN 1
d MACBOX_FAST_MATH 1
d MACBOX_FAST_FLUSH 1
d MACBOX_F16_HOST 1
d MACBOX_DESCRIPTOR_AS_DATA 1
d MACBOX_SHADER_OPT 64
d MACBOX_QUAD_SWAP 1
d MACBOX_BVH_BUILDER 1
d MACBOX_DISPATCH_CLAMPS 1
d MACBOX_BATCH_CLAMPS 1
d MACBOX_METAL_BC_CASTS 1
d MACBOX_METAL_FAST_IR nan
d MACBOX_METAL_DIRECT_INDIRECT_COMPUTE 1
d MACBOX_NULL_PAGE 1
d MACBOX_PLACED_TWIN 1
d MACBOX_VIEW_INLINE all
d MACBOX_INPUT_LATCH 1
d MACBOX_INPUT_REFOCUS 1
d MACBOX_KEYMAP pc
d MACBOX_TEXTURE_BACK 1
# Decommit freed mimalloc arenas promptly under Wine so multi-thread bursts
# (shader translation, descriptor sync, streaming) do not retain gigabytes of
# cold swapped-out Untagged segments over long sessions.
d MIMALLOC_PURGE_DELAY 0
d MIMALLOC_PURGE_DECOMMITS 1
d MIMALLOC_ARENA_EAGER_COMMIT 0
# Pin deferred CPU-only XMem title commits in wired RAM via mlock (with a
# hard host headroom cap) so macOS cannot compress or swap active game memory.
d MACBOX_MLOCK_XMEM 1

# Convert POSIX /... path env vars to Wine Z:\... paths for gdk-run.exe.
for var in MACBOX_GAME_DIR MACBOX_CACHE_DIR MACBOX_DATA_DIR MACBOX_FIDELITYFX_DIR MACBOX_BCPACK_TABLES MACBOX_CONFIG MACBOX_METAL_TRIM_FILE; do
    eval "val=\${$var:-}"
    if [ -n "$val" ]; then
        export "$var=$(winpath "$val")"
    fi
done

if [ "${MACBOX_DIAGNOSTICS:-0}" = 1 ]; then
    cargo build --quiet --release -p gdk-run --features diagnostics --target "$TARGET"
else
    cargo build --quiet --release -p gdk-run --target "$TARGET"
fi
metadata=$(cargo metadata --format-version 1 --no-deps)
target_dir=$(printf '%s\n' "$metadata" | /usr/bin/plutil -extract target_directory raw -o - -)

# Keep the default Wine prefix outside the repository so default %LOCALAPPDATA%
# cache/data directories always satisfy MacBox's external-data policy.
export WINEPREFIX="${WINEPREFIX:-$HOME/Library/Caches/macbox-gdk/wineprefix}"
mkdir -p "$WINEPREFIX"
export WINEDEBUG="${WINEDEBUG:--all}"
d WINEMSYNC 1
export WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d;d3d12,d3d12core,dxgi=b${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"
export ROSETTA_ADVERTISE_AVX=1

# Convert leading POSIX path arguments (before `--`) to Wine Z:\... paths.
pass_raw=0
count=$#
i=0
while [ "$i" -lt "$count" ]; do
    arg="$1"
    shift
    i=$((i + 1))
    if [ "$pass_raw" -eq 0 ] && [ "$arg" = "--" ]; then
        pass_raw=1
        set -- "$@" "$arg"
    elif [ "$pass_raw" -eq 0 ]; then
        set -- "$@" "$(winpath "$arg")"
    else
        set -- "$@" "$arg"
    fi
done

exec "$WINE" "$target_dir/$TARGET/release/gdk-run.exe" "$@"
