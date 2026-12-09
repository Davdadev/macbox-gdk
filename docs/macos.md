# MacBox GDK on Apple Silicon macOS

MacBox GDK runs Xbox Series X|S (GDK) executables on Apple Silicon Macs under Rosetta 2 + patched x86_64 CrossOver Wine, translating D3D12.X directly to **Apple Metal** (`MACBOX_GPU=metal`) or via Apple's D3DMetal (`MACBOX_GPU=d3d12`).

## Setup

Run `./setup.sh` from the repository root on macOS 15+ (Apple Silicon):
1. Installs required build tools via Homebrew (`rustup`, `llvm`, `lld`, `mingw-w64`, `bison`, `flex`, `pkgconf`).
2. Installs the pinned Rust toolchain and `x86_64-pc-windows-gnullvm` target.
3. Builds x86_64 dependencies (`tools/macos/build-deps.sh`) and patched CrossOver Wine (`tools/macos/build-crossover-wine.sh`) with SDL2 controller support and the compatibility patches in `tools/macos/patches/` (virtual-memory fixes, `NtQueryDirectoryObject` restart-byte fix, skipping the WASAPI CoreAudio event timer for polling streams, and following the macOS default audio output device on live device switches).
4. Extracts `D3DMetal.framework` (and `libmetalirconverter.dylib`) from Apple's Game Porting Toolkit `.dmg`.
5. Signs Wine's loader (`bin/wine` and `lib/wine/x86_64-unix/wine`) ad hoc, because MetalFX temporal upscaling needs a process with a valid code signature.
6. Builds `gdk-run.exe`.

To verify the CoreAudio timer patch, run `tools/macos/tests/coreaudio-event-timer.sh`
with MinGW-w64 installed and a default audio output device available. Set
`WINE` to test a specific CrossOver executable. Pass `--expect-unpatched` to
check the original timer counts on an unpatched CrossOver 26.3.0 runtime.

## Running a GDK Executable

`tools/macos/run.sh` defaults to `MACBOX_GPU=metal`, builds `target/metal` automatically if missing or outdated, wires `MACBOX_METAL_DLL`, `MACBOX_MSC_LIB`, `WINEDLLPATH`, and `MACBOX_METAL_CACHE`, sets Apple Silicon RDNA2/D3D12.X compatibility defaults, keeps the default Wine prefix outside the repository (`~/Library/Caches/macbox-gdk/wineprefix`), and converts POSIX `/...` paths in arguments and `MACBOX_*` variables to Wine `Z:\...` paths:

```bash
# Default (Series S profile, native Metal)
tools/macos/run.sh run --execute /path/to/your/gdk-title/your_title.exe

# Series X profile
tools/macos/run.sh run --execute /path/to/your/gdk-title/your_title.exe --console series-x
```

To rebuild the native Metal bridge manually:

```bash
sh tools/macos/metal-bridge.sh target/metal tools/macos/gnullvm-cc.sh
```

This builds `target/metal/x86_64-unix/macbox_metal.so` and `target/metal/x86_64-windows/macbox_metal.dll`. If you invoke `gdk-run.exe` directly under Wine without `tools/macos/run.sh`, set `MACBOX_GPU=metal`, `WINEDLLPATH=/path/to/target/metal`, `MACBOX_METAL_DLL=Z:\path\to\target\metal\x86_64-windows\macbox_metal.dll`, and `MACBOX_MSC_LIB=/path/to/libmetalirconverter.dylib`.

## Key Environment Variables

| Variable | Effect |
|---|---|
| `MACBOX_GPU=metal` | Use the native Metal backend (`tools/macos/run.sh` default; set `d3d12` for D3DMetal) |
| `MACBOX_BCPACK_TABLES=<file>` | Optional override path for BCPack constant tables (defaults to bundled format tables) |
| `MACBOX_CACHE_DIR=<dir>` | Override shader/pipeline cache directory (must be outside this repository) |
| `MACBOX_SKIP_PIPELINES=<hash,...>` | Leave out pipelines that use these shaders (16-digit hashes), e.g. to drop an effect that renders wrongly. A workaround, not a fix |
| `MACBOX_DATA_DIR=<dir>` | Override persistent save-data directory (must be outside this repository) |
| `MACBOX_FAULT_TRACKING=0\|1` | Write-watch page tracking (`tools/macos/run.sh` defaults to `1` on macOS 27+ and `0` on macOS 26.x, where Rosetta cannot resume cross-page 32-byte AVX stores) |
| `MACBOX_NMT_PAGES=<rules>` | Fewer guarded pages via staged copy tracking: `count`, `copies`, `views`, `heaps` (picture risk), or `1` = `count,copies,views`. `tools/macos/run.sh` defaults to `1` with fault tracking on (macOS 27+) and the Metal backend; `0`/`off` guards everything as before |
| `MACBOX_FIDELITYFX_SPATIAL=0` | Disable the native MetalFX stand-in and run the title's own FidelityFX binaries (`DeserializeComputePipelineStateX` currently returns `E_NOTIMPL`; use `MACBOX_FIDELITYFX_METALFX` to choose the upscaler mode) |
| `MACBOX_FIDELITYFX_METALFX=temporal\|spatial\|bilinear` | Select the MetalFX upscaler backend (`temporal` default: `MTLFXTemporalScaler` with Halton jitter; `spatial`: `MTLFXSpatialScaler`; `bilinear`: compute fallback). Temporal needs Wine's loader to have a valid code signature, which `setup.sh` gives it. Without one the bridge uses the spatial scaler and says why, but the title still jitters its frames for temporal, so the image shimmers until `./setup.sh` is run or `spatial` is set |
| `MACBOX_METALFX_SHARPNESS=<0..1>` | Optional perceptual RCAS post-upscale sharpening strength (default `0`, or title-requested sharpness when non-zero) |
| `MACBOX_METAL_STRETCH=1` | Stretch presented frame to fill the drawable instead of aspect-preserving letterboxing |
| `MACBOX_METAL_RETINA=0` | Keep the Metal layer at scale 1 instead of the window's screen scale (by default the drawable matches the window's pixels on Retina displays, so the picture is not upscaled again by the system) |
| `MACBOX_COMPUTE_BUDGET_MS=<ms>` | Live-gameplay per-frame wait budget for newly compiled compute pipelines (adaptive default: `100` ms on first use when `<= 8` pipelines are queued, dropping to `20` ms during bursts or on repeat frames; setting this fixes an exact budget) |
| `MACBOX_GRAPHICS_BUDGET_MS=<ms>` | Live-gameplay per-frame wait budget for newly compiled graphics pipelines (adaptive default: `80` ms on first use when `<= 8` pipelines are queued, dropping to `12` ms during bursts or on repeat frames; setting this fixes an exact budget) |
| `MACBOX_WINDOW_MAX=<WxH>` | Maximum initial window size (e.g. `1280x720`) |
| `MACBOX_PRESENT_PLANE=<n>` | Override presented swapchain plane index (Series S multi-plane defaults to plane `0`) |
| `MACBOX_PRESENT_COMPOSITE=0\|1` | Force overlay plane compositing off or on (Series S defaults to `1`) |
| `MACBOX_SCREEN_PASS_WAIT=<sec>` | Wait budget in seconds for full-screen pipelines (default `15`, `0` disables) |
| `MACBOX_BVH_BUILDER=0\|1` | Toggle ray-tracing BVH builder execution (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_METAL_STATS=1\|2\|3` | Hardware Metal profiler (`1`: counters, `2`: GPU pass timings, `3`: per-pipeline compute timing) |
| `MACBOX_METAL_TEX_HEAPS=0\|small\|1` | Use standalone private textures (`0`), pool only small private textures (`small`, up to 512 KiB of aligned storage), or use the existing heap pools (`1`, default). The `small` mode reduces residency entries and lets large textures retire individually. All modes use the same texture formats and dimensions. |
| `MACBOX_METAL_TRIM_FILE=<path>` | Opt in to live cache cleanup. While the title runs, `touch` this file in another Terminal window. The background worker releases idle upload buffers and queues unused reloadable textures, depth planes and typed views for normal GPU-safe retirement. The `Metal idle cache cleanup` log reports what it found. |
| `MACBOX_METAL_AUTO_TRIM=1` | Opt in to automatic cleanup of old reloadable textures when device allocation approaches the recommended working set. The worker checks every two seconds and queues textures idle for at least five seconds in bounded batches. Active references and GPU-written textures stay in place. Look for `Metal automatic texture cleanup` in the info log. |
| `MACBOX_METAL_LAZY_GRAPHICS_WRAPS=1` | Experimental. Wait to create a Metal buffer for a new, 64 KiB-aligned graphics allocation of at least 128 MiB until a buffer or root binding needs it or its pages are named for GPU access. The first user gets a contiguous view of the entire allocation. MacBox logs each deferral and promotion at info level. Disabled by default. |
| `MACBOX_METAL_BUFFER_TRACE=1` | With `MACBOX_LOG=info`, trace physical-section aliases, pinned submissions, and retirement on the native Metal backend. Disabled by default. |
| `MACBOX_METAL_AMORTIZE_VIEW_PRUNE=1` | Sweep a large placed-texture descriptor cache shard again only after it grows. Frame summaries with Metal stats report the sweep count and combined CPU milliseconds spent sweeping per rendered frame. Off by default. |
| `MACBOX_METAL_CLEAN_VERIFY=1\|alternate` | Check previously zero texture pages against zero bytes before computing their hash, and skip upload planning after unchanged rechecks of fully initialized views. `alternate` repeats 30-second off/on/on/off blocks from the first presentation. A summary with `fast_verify_frames` between zero and `verify_frames` spans a transition. |
| `MACBOX_METAL_FPS_OVERLAY=0` | Disable the Metal present FPS HUD overlay |
| `MACBOX_METAL_CACHE=<dir>` | Override sharded `MTLBinaryArchive` cache directory |
| `MACBOX_METAL_ARCHIVE_WRITE=0\\|1` | Read existing pipeline archives without writing new ones (`0`), or allow writes (`1`). `tools/macos/run.sh` defaults to `0` with Wine from an installed CrossOver app bundle. Metal IR caching stays enabled. |
| `MACBOX_METAL_NO_CACHE=1` | Disable the MacBox Metal disk cache |
| `MACBOX_METAL_SERIAL_COMPUTE=pipeline\|1\|0` | Compute encoder sync mode (default `pipeline`: concurrent within same pipeline, barrier on pipeline switch; `1`: strict serial; `0`: concurrent) |
| `MACBOX_METAL_PER_CB_RESIDENCY=0` | Attach `MTLResidencySet` to `MTLCommandQueue` instead of per command buffer via `useResidencySet:` (default per-CB) |
| `MACBOX_METAL_RT_COMPRESS=1` | Omit speculative `MTLTextureUsageShaderWrite` on pure render targets so Apple7–9 GPUs retain lossless TBDR render-target compression |
| `MACBOX_METAL_FAST_IR=0\|1\|2` | Metal Shader Converter instrumentation level (`tools/macos/run.sh` defaults to `1`: drops loop-yield / redundant bounds checks while keeping LOD clamps, position invariance, and coherent views) |
| `MACBOX_TRANSLATE_CLZERO=0\|1` | Toggle PE load-time translation of AMD `clzero` clear loops on hosts without `CLZERO` (auto-enabled on Rosetta / non-AMD hosts) |
| `MACBOX_REWRITE_TRAPS=0` | Keep emulating trapped AMD-only instructions instead of rewriting each site at its first trap (`monitorx`, `mwaitx`, `rdpru`, single `clwb`, `insertq`; default on) |
| `MACBOX_FAST_MATH=0\|1` | Toggle fast-math lowering in `gdk-shader` (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_FAST_FLUSH=0\|1` | Skip redundant 32-bit denormal flushes in `gdk-shader` (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_SHADER_CLEAN=0\|1` | Toggle IR cleanup passes in `gdk-shader` (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_UAV_SIZE_LEVEL0=0\|1` | Query mip level 0 for writable image dimensions on Metal (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_AUDIO_FOLLOW_DEFAULT=0` | Pin CoreAudio render streams to the startup `AudioDeviceID` (`kAudioUnitSubType_HALOutput`) instead of following macOS default output changes (`kAudioUnitSubType_DefaultOutput`) |
| `MACBOX_TEXTURE_BACK=0\|1` | Copy GPU-written water height/displacement textures back to CPU memory so water physics works (`tools/macos/run.sh` defaults to `1`) |
| `MACBOX_MOUSE_PAD=0\|1` | Native AppKit mouse-to-gamepad look (`Click window` to capture & hide cursor, `LMB` = RT, `RMB` = LT, `Scroll` = LB/RB, `Esc` / `F8` releases; default `1`) |
| `MACBOX_MOUSE_SENS=<float>` | Mouse-to-right-stick sensitivity per delta unit (default `0.025`, range `0.001`–`1.0`) |
| `MACBOX_KEYS=<spec>` | Timed key presses (`<sec>:<Key>[:<hold_sec>],...`, e.g. `16:Enter:0.4`) |
| `MACBOX_LOG=<level>` | Log verbosity (`warn`, `info`, `debug`) |
| `MACBOX_DIAGNOSTICS=1` | Build `tools/macos/run.sh` with the `diagnostics` Cargo feature |

### Reading the Metal buffer trace

Search the log for `Metal buffer trace`. The trace takes a snapshot every five seconds and on the next diagnostic poll after an out-of-memory error. Native callbacks log each Metal command-buffer OOM with a count, source, available serial or frame, and Metal allocation totals sampled in the callback. Snapshots include the previous and current OOM counts so a burst can be matched to its individual errors.

Each physical section has a run-local ID and reports its backing size, allocation size, live alias count, and union of mapped backing bytes. Overlapping or repeated aliases count once in `unique_bytes`. `pooled` means the section shares a resident heap. Summing pooled sections does not measure the entire heap's residency. The snapshot also lists the eight largest bridge-created standalone and wrapped buffers. The wrapped rows include the allocation call site, the most recent pinned batch, and `named_bytes` sampled from the page-table bitmap. Named bytes measure exposure through the page table. Explicit buffer bindings and future shader accesses can use other bytes. When a no-copy wrap overlaps a known physical alias at creation, its `known_backings` entries pair the physical ID with the bytes covered in that section. Unknown aliases may still overlap, so treat native allocation totals as accounting totals.

`last_pinned_serial` is the most recent submitted batch observed through recorded or re-resolved pins. Indirect descriptor and page-table references may have no pin. An unmap's FIFO token covers submissions already queued when the alias was removed. Completion reports that the tracked work finished, which can include failed GPU work. The release message records when the bridge dropped its owned reference. Metal can still retain the resource or defer the residency commit beyond that point.

## Controllers & Keyboard/Mouse

Wine is built with SDL2 (`tools/macos/build-deps.sh`). Wireless Xbox controllers work out of the box. For DualShock 4 / DualSense controllers, if HID input conflicts with SDL2, disable hidraw in the Wine prefix registry (`HKLM\System\CurrentControlSet\Services\WineBus` → `DisableHidraw = 1`).

When no physical controller is connected, keyboard + mouse drive a virtual Xbox gamepad:
- **Left stick:** `W` / `A` / `S` / `D`
- **Right stick (camera/aim):** Click inside the game window to capture & hide the cursor for native relative mouse-look (`Esc`, `F8`, or losing focus releases), or `I` / `J` / `K` / `L`
- **Triggers:** `Right Click` / `Z` (LT), `Left Click` / `C` (RT)
- **Shoulders:** `Scroll Up` / `Q` (LB), `Scroll Down` / `E` (RB)
- **Buttons:** `Space` / `Enter` (A), `Esc` / `Backspace` (B), `X` (X), `Y` (Y), `F` / `H` (LS / RS), `Tab` (Menu), `V` (View), Arrow keys (D-pad)

## Running Tests Under Wine

```bash
# Host-native unit tests and static asset/compliance policy
cargo test --workspace
cargo xtask policy

# Synthetic Metal GPU backend tests under Wine
tools/macos/test-metal.sh
```

The Metal test runner requires the local bridge, Wine, a shader compiler and Apple's Metal Shader Converter. It checks the full test count and reports missing hardware cases as failures. Set `WINE` for a custom Wine build; its `lib/wine/x86_64-unix/wine` loader must have a valid code signature (an ad hoc one, `codesign -f -s -`, is enough), or the runner stops. For a separately installed toolkit, set `DXC_LIB` and `MACBOX_MSC_LIB` to its compiler and converter libraries.

To check Wine's NT object-directory enumeration under Rosetta, run the synthetic probe:

```bash
tools/macos/tests/query-directory.sh
```

The probe checks continuation, end-of-directory, and restart when the Windows x64 caller leaves a nonzero padding byte next to the restart flag.
