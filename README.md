# MacBox GDK

Clean-room Xbox Series X|S (GDK) compatibility layer for Apple Silicon Macs and Windows. Combines a PE32+ loader, console runtime libraries (`xgameruntime`, `d3d12_xs`, `dstorage`, `GameInput`, `XMem`, `XAudio2`/`XMA`), an RDNA2-to-DXIL shader recompiler, and a native Apple Metal backend (`MACBOX_GPU=metal`).

User-supplied, unencrypted executables only. This repository contains no game files, keys, screenshots, title-specific patches, or DRM bypasses.

## Quick Start (macOS Apple Silicon)

### Prerequisites
- Apple Silicon Mac (M1/M2/M3/M4, 16 GiB+ RAM recommended; 24 GiB+ ideal for heavy titles) on **macOS 15+**
- **Rosetta 2**: `softwareupdate --install-rosetta --agree-to-license`
- **Xcode Command Line Tools**: `xcode-select --install`
- **Homebrew**: https://brew.sh
- **Apple Game Porting Toolkit (GPTK)** `.dmg` downloaded from [Apple Developer](https://developer.apple.com/download/all/?q=game%20porting%20toolkit) (provides `D3DMetal.framework` and `libmetalirconverter.dylib`)

### 1. Clone and build everything (one command)

```bash
git clone https://github.com/srt54558/macbox-gdk.git
cd macbox-gdk
GPTK_DMG=/path/to/Game_Porting_Toolkit.dmg ./setup.sh
```

`./setup.sh` automatically installs Rust (`x86_64-pc-windows-gnullvm`), builds patched x86_64 CrossOver Wine, extracts `D3DMetal.framework` and `libmetalirconverter.dylib` (auto-detected from `~/Downloads` if `GPTK_DMG` is omitted), compiles the native Metal bridge (`target/metal`), and builds `gdk-run.exe`.

### 2. Run a title (one command — auto-tuned for your Mac)

`./macbox.sh` automatically detects your Mac's RAM and picks the best preset (`low-ram` for 16 GiB, `balanced` for 24 GiB, `quality` for 32+ GiB), enables native Apple Metal + PC keyboard/mouse controls, and keeps your shader cache cleanly pruned on your main SSD:

```bash
# Easiest: opens a macOS file picker (and remembers your last title next time!)
./macbox.sh

# Or pass the executable directly (auto-selects the best preset for your Mac)
./macbox.sh /path/to/your/title/executable.exe

# Optional: override preset or individual flags
./macbox.sh --preset low-ram /path/to/your/title/executable.exe
./macbox.sh --preset balanced --no-fg --data-dir /path/to/data /path/to/your/title/executable.exe

# Full flag reference
./macbox.sh --help
```

*(You can still invoke `tools/macos/run.sh` directly with `MACBOX_*` environment variables if you prefer.)*

> **Tip — Local SSD & pre-warming:** Keep title packages, caches, and save data outside this repository (the runtime rejects paths inside the source tree) and on a **local SSD** rather than a network share (streaming titles rely heavily on random DirectStorage IOPS). To avoid first-run shader compile stutters, you can pre-warm pipelines into your local cache beforehand:
> ```bash
> tools/macos/prewarm.sh /path/to/your/title/executable.exe
> ```
> (Add `MACBOX_KEYS='30:Enter:0.6'` if the title waits on a title screen.)
>
> **Tip — First launch / after updates:** On your first launch (or after a shader-compiler update), wait for shader translation and Metal binary-archive compilation to finish, then **restart the title once**. The restart loads all warm shaders and binary-archive shards up front for noticeably smoother frame pacing and fewer micro-stutters.

---

## Launch Arguments & Environment Variables

### CLI Arguments (`tools/macos/run.sh <subcommand> ...`)

| Argument | Default | Meaning |
|---|---|---|
| `run --execute <exe>` | — | Load and execute a PE32+ title executable. |
| `--console series-x` | **default** | Report an Xbox Series X profile (52 CUs, ~13.5 GiB title RAM budget, higher quality/internal resolution). Best stability for heavy titles on 24 GiB+ Macs. |
| `--console series-s` | off | Report an Xbox Series S profile (20 CUs, ~7.6 GiB title RAM budget, lighter GPU load & lower memory footprint). Recommended on 16 GiB Macs or when GPU-bound, though some heavy titles may run tighter on internal pools. |
| `inspect <exe>` | — | Inspect PE headers, imports, and metadata without executing. |
| `config` | — | Print resolved runtime configuration and paths. |

### Most Useful Environment Variables (Display, Memory, Upscaling, Storage)

| Variable | Values | Default (`run.sh`) | What it does / Recommendation |
|---|---|---|---|
| `MACBOX_GPU` | `metal`, `d3d12` | `metal` | GPU backend. **`metal`** is the native Apple Silicon backend (fastest & most complete); `d3d12` falls back to D3DMetal for A/B debugging. |
| `MACBOX_WINDOW_MAX` | `WxH` (e.g. `1280x720`, `1920x1080`) | unset | Caps the presentation window size. `1280x720` is a strong balance of clarity and GPU cost. |
| `MACBOX_METAL_RETINA` | `0`, `1` | `1` | `1` renders the present layer at 2× Retina scale (e.g. `2560x1440` for a `1280x720` window); **`0`** keeps 1× scale for lower presentation/memory cost. |
| `MACBOX_METAL_RT_COMPRESS` | `0`, `1` | `0` | **`1`** omits speculative `ShaderWrite` usage on pure render targets so Apple Silicon enables lossless GPU render-target bandwidth compression. Recommended. |
| `MACBOX_METAL_MAX_TEX_DIM` | `0`, `256`, `512`, `1024` | `512` | Caps maximum dimension of streamed compressed mipmapped textures (`0` = uncapped). Use **`256`** on 16–24 GiB Macs to save ~1–2 GiB VRAM and reduce memory pressure; `512`–`1024` on 32 GiB+ Macs. |
| `MACBOX_FIDELITYFX_METALFX` | `temporal`, `spatial`, `bilinear`, `0` | `temporal` | Replaces console FSR/FidelityFX upscaling with native Apple MetalFX (`temporal` = `MTLFXTemporalScaler`, best quality/speed; `spatial` = fallback if temporal shimmers; `0` = disabled). |
| `MACBOX_METALFX_FG` | `0`, `1` | `0` | Optional MetalFX Frame Interpolation (`MTLFXFrameInterpolator`, macOS 15+). Can double displayed FPS, but consumes extra GPU time and adds input latency — if your GPU is already at 95–100%, `0` often feels smoother. |
| `MACBOX_METAL_FPS_OVERLAY` | `0`, `1` | `1` | Shows the live FPS / frame-time / CPU / RAM HUD pill in the top-left corner (`0` hides it). |
| `MACBOX_CACHE_DIR` | path | `~/Library/Caches/macbox-gdk/cache` | Directory for translated DXIL/shader caches. Keep on a fast local SSD. |
| `MACBOX_METAL_CACHE` | path | `~/Library/Caches/macbox-gdk/metal-cache` | Directory for Metal IR and sharded `MTLBinaryArchive` pipeline caches. Keep on a fast local SSD. |
| `MACBOX_DATA_DIR` | path | external runtime dir | Directory for title save data and persistent storage (must be outside this repo). |

### Advanced Performance, Shader & Memory Switches

Most of these are **already set to their optimal values in `tools/macos/run.sh`** — you only need to override them when tuning or troubleshooting:

| Variable | Values | Default (`run.sh`) | What it does |
|---|---|---|---|
| `MACBOX_PAIRED_WAVES` | `0`, `1` | `1` | Exact paired wave64-to-SIMD32 compute lowering (pairs console lanes `n` and `n+32` in one 32-lane Apple SIMD group). Fixes wave64 artifacts with zero refused shaders. |
| `MACBOX_METAL_FAST_IR` | `nan`, `1`, `0` | `nan` | Metal IR converter optimization mode. **`nan`** sanitizes sampled NaNs to zero while keeping hardware bounds checks enabled (recommended). |
| `MACBOX_HOT_OPEN` | `0`, `2`..`64` | `2` (on Metal) | Pages written on `k` consecutive takes are left unguarded (for 180 takes) to avoid repeated write-fault overhead on hot descriptor heaps. |
| `MACBOX_FAULT_TRACKING` | `0`, `1` | `1` (macOS 27+), `0` (<27) | Page-guard write tracking for title memory. Auto-disabled below macOS 27 due to a Rosetta AVX fault-resume limitation. |
| `MACBOX_NMT_PAGES` | `0`, `1` | `1` (Metal + fault tracking) | Enables picture-safe staged-copy page-guarding rules to cut streaming write-fault stutters. |
| `MACBOX_METAL_SERIAL_COMPUTE` | `direct`, `pipeline`, `0`, `1` | `direct` | Compute encoder barrier mode: `direct` (concurrent + implicit barrier on direct compute pipeline switches), `pipeline` (also on indirect switches), `0` (explicit barriers only — fastest, experimental), `1` (strict serial — slowest, debugging). |
| `MACBOX_METAL_WAVE_PLAN` | `0`, `1` | `1` | Per-resource `ComputeWave` barrier planner that narrows and elides redundant compute barriers. |
| `MACBOX_METAL_TBDR_PIPELINE` | `0`, `1` | `1` | Pipelines TBDR render passes on Apple Silicon. |
| `MACBOX_METAL_MERGE_PASSES` | `0`, `1` | `1` | Merges consecutive compatible render passes to cut Metal encoder overhead. |
| `MACBOX_METAL_DIRECT_INDIRECT_COMPUTE` | `0`, `1`, `2` | `1` | Dispatches single-record uncounted indirect compute directly without GPU clamp/fence splits. |
| `MACBOX_DSTORAGE_WORKERS` | integer | `6` | Number of async DirectStorage I/O & decompression worker threads. |
| `MACBOX_DSTORAGE_ORDER` | `0`, `1` | `1` | Preserves enqueue order for held DirectStorage reads into physical pages. |
| `MACBOX_DSTORAGE_OPTIONS` | `0`, `1` | `1` | Honors DirectStorage queues created with auto-submit disabled. |
| `MACBOX_TEXTURE_BACK` | `0`, `1` | `1` | GPU-to-CPU tiled texture copy-back for titles that read back GPU-written textures. |
| `MACBOX_SHADER_CLEAN` / `MACBOX_FAST_MATH` / `MACBOX_FAST_FLUSH` / `MACBOX_F16_HOST` | `0`, `1` | `1` | Shader IR cleanup, fast-math, flush-to-zero, and native FP16 lowering optimizations. |

### Debugging & Profiling Switches

| Variable | Values | Default | What it does |
|---|---|---|---|
| `MACBOX_LOG` | `error`, `warn`, `info`, `debug` | `warn` | Rust tracing log verbosity. |
| `MACBOX_METAL_STATS` | `0`, `1`, `2` | `0` | `1`: prints per-frame Metal command/barrier/CPU/memory breakdowns every 5 s. **`2`**: also enables Apple Silicon hardware GPU pass timestamps (`gpu_ms/frame` and `gpu_hot/frame`). |
| `MACBOX_KEYS` | `'sec:Key:hold,...'` | unset | Scripted keypresses for automated pre-warming / testing (e.g. `MACBOX_KEYS='30:Enter:0.6'`). |

### Recommended Presets

```bash
# 16 GiB Apple Silicon Mac (lowest RAM footprint; run.sh also auto-applies these on <=16 GiB Macs)
MACBOX_GPU=metal MACBOX_METAL_RETINA=0 MACBOX_METAL_RT_COMPRESS=1 \
MACBOX_WINDOW_MAX=1280x720 MACBOX_METAL_MAX_TEX_DIM=128 MACBOX_METALFX_FG=0 \
  tools/macos/run.sh run --execute --console series-s /path/to/title.exe

# 24 GiB Apple Silicon Mac (best balance of stability, RAM, and FPS)
MACBOX_GPU=metal MACBOX_METAL_RETINA=0 MACBOX_METAL_RT_COMPRESS=1 \
MACBOX_WINDOW_MAX=1280x720 MACBOX_METAL_MAX_TEX_DIM=256 \
  tools/macos/run.sh run --execute /path/to/title.exe

# 32 GiB+ Apple Silicon Mac (higher visual fidelity)
MACBOX_GPU=metal MACBOX_METAL_RT_COMPRESS=1 \
MACBOX_WINDOW_MAX=1920x1080 MACBOX_METAL_MAX_TEX_DIM=1024 \
  tools/macos/run.sh run --execute /path/to/title.exe

# Profiling a slow scene (prints GPU pass timings + CPU/memory breakdown)
MACBOX_GPU=metal MACBOX_LOG=info MACBOX_METAL_STATS=2 \
MACBOX_METAL_RETINA=0 MACBOX_METAL_RT_COMPRESS=1 MACBOX_WINDOW_MAX=1280x720 \
  tools/macos/run.sh run --execute /path/to/title.exe
```

See [docs/macos.md](docs/macos.md) for keyboard/controller mappings and deeper backend details.

## Testing

```bash
cargo test --workspace        # host unit tests
cargo xtask policy            # clean-room asset and compliance checks
tools/macos/test-metal.sh     # 94 synthetic Metal GPU tests under Wine
```

## Changelog

### 2026-12-06
- `2b1c40c` — Propagated indirect compute write masks (`indirect_with_flags`) and refined `RootType::ResourceHeap` barrier tracking via `host.heap_writes` (`83/83` Metal tests).
- `6cb37af` — Refcounted and evicted unused typed buffer views (`Arc<TypedView>` + `evict_unused_typed`), eliminating unbounded `Malloc Tiny` (`MTLTexture` buffer view) growth over long sessions (`83/83` Metal tests).
- `8b0bbd2` — Saturated integer `MTLClearColor` channels in double precision, fixing x86_64 Rosetta `+inf -> 0` overflow on `R32Uint`/`R32Sint`/`R16Uint`/`R8Uint` render-target clears (`83/83` Metal tests).
- `9f6283e` — Lazily built `rectangle_gs` variants for no-input-layout `TRIANGLE` PSOs drawn as `RECTANGLE_LIST`, eliminating dropped indirect rectangle draws (`83/83` Metal tests).
- `5cdc696` — Stopped waterfall `per_lane_scalar` taint from propagating through `EXEC` and lane masks in paired wave64 mode (`refused=0` across all compute pipelines).
- `1e13414` — Used a constant `1.0` `R16Float` exposure texture for MetalFX temporal scaling to prevent `+Inf` HDR blackouts.
- `dcef1a6` — Added native macOS `GCController` gamepad bridge (DualShock 4, DualSense, Xbox) and kept hardware IR bounds checks in `MACBOX_METAL_FAST_IR=nan`.
- `5bc9f7e` / `976a74e` / `f4f1de4` — Added paired wave64-to-SIMD32 compute lowering (`MACBOX_PAIRED_WAVES=1`) with mask-op SCC phis, uniform joins, general f64 wave sums, and non-64-multiple groups.
- `f12ab26` — Reused thread-local `zlib-rs` deflate decoders per DirectStorage worker and merged consecutive single-slice clear-only Metal render passes (`83/83` Metal tests).
- `c6b97b8` — Native Metal optimization baseline: queue-attached 3-tier `MTLResidencySet`, `ComputeWave` per-resource compute barrier planner, render pass merging across barriers, paced texture detach (`PENDING_DETACH`) with tighter unified-memory eviction, and default-off read/write marks on Metal (`83/83` Metal tests).

### 2026-12-02
- `67beea2` — Isolated MetalFX temporal/spatial encoding in dedicated retained command buffers with synchronous initialization, input usage checks, and transient `MTLCompilerService` XPC retries (`66/66` Metal tests).
- `f816a81` — Defaulted `MACBOX_FAULT_TRACKING` off below macOS 27 in `tools/macos/run.sh` and fixed `docs/macos.md` env documentation.
- `6ec2754` — Refreshed `tools/macos/patches/wineserver-view-tree.patch` against CrossOver 26.3.0 so `./setup.sh` applies cleanly.
- `9aae538` — Aligned `tools/macos/run.sh` defaults (`WINEMSYNC=1`, `MACBOX_DSTORAGE_WORKERS=6`, `MACBOX_SCREEN_PASS_WAIT=15`, `MACBOX_PRESENT_COMPOSITE=1`).
- `60c3ac4` — Cut streaming write-watch, texture upload, descriptor-heap sync, and segment-resolution CPU overhead (`MACBOX_HOT_OPEN=4` Metal default, frame-windowed `take_many` streaks, `PAGE_SCRATCH` direct-reservation hashing, `WRAPS`-backed descriptor sync, `REMOVED_RING`/`GROW_RING` validation, `MACBOX_METAL_STATS=1` CPU breakdown; `65/65` Metal tests).
- `6a23247` — Defaulted `MACBOX_UAV_SIZE_LEVEL0` and `MACBOX_CODE_TABLE_LOADS` on native Metal.

### 2026-12-01
- `7a267fd` — Cut moving memory footprint, lock contention, and compile stalls (console-RAM-bounded texture eviction, lock-light wrapping, coalesced physical spans, `WrapCacheGuard`, live compute/graphics pipeline wait budgets; `64/64` Metal tests).
- `f1bae74` — Added native MetalFX temporal upscaling (`MTLFXTemporalScaler`), `RGB9E5` packing, linear aspect-preserving presentation, and exact client-ratio window sizing.
- `bf16169` — Enabled pipeline-ordered concurrent Metal compute (`MACBOX_METAL_SERIAL_COMPUTE=pipeline`) and `MACBOX_METAL_FAST_IR=1` (`60/60` Metal tests).
- `25076a8` — Sized Metal texture eviction to host working set and reduced write-watch contention.
- `42d0a52` — Translated AMD `clzero` clear loops on non-CLZERO / Rosetta hosts.
- `3dbfac8` — Enabled generic shader clarity and compute defaults in `tools/macos/run.sh`.
- `4a83a22` / `ca7d552` — Added GitHub Actions CI (`policy`, host tests, Windows non-GPU tests, Clippy correctness).
- `414e2db` — Bundled BCPack format constant tables by default.
- `1c39214` — Streamlined the native Metal macOS launcher, setup script, and docs (`59/59` Metal tests).
- `f59bbea` — Initial clean-room MacBox GDK repository with native Metal backend (`58/58` Metal tests).

## Roadmap

- [ ] Cut remaining CPU time spent scanning and mirroring large shader-visible descriptor heaps during heavy multi-zone streaming.
- [ ] Cap long-session Metal texture/heap/staging allocations so extended runs stay flat on unified memory.
- [ ] Expand exact wave64-to-SIMD32 cross-half LDS/UAV ordering (`MACBOX_HALVES_ORDER`, `MACBOX_HALVES_LDS_ORDER`, `MACBOX_HALVES_ACROSS`) with minimal barrier cost.
- [ ] Reduce per-frame `gpu_ms` through tighter encoder batching, IR lowering cleanup, and redundant barrier elimination.
- [ ] Grow synthetic test coverage in `tests/fixtures/hle-probe` and `tools/macos/test-metal.sh`.

## Docs & Contributing

- [docs/macos.md](docs/macos.md) — macOS Metal backend, environment switches, and controls
- [docs/architecture.md](docs/architecture.md) — crate layout and runtime data flow
- [docs/replay.md](docs/replay.md) — single-frame GPU capture and offline replay
- [docs/asset-policy.md](docs/asset-policy.md) — clean-room and static policy rules
- [CONTRIBUTING.md](CONTRIBUTING.md) / [DEVELOPING.md](DEVELOPING.md) — workflow and PR guidelines

Bug reports and PRs are welcome on [GitHub](https://github.com/0xjohnnydev/macbox-gdk/issues). Include your Apple Silicon model, commit hash, exact command, and relevant `MACBOX_LOG=info` / `MACBOX_METAL_STATS=1` output — keep everything clean-room (no proprietary binaries, assets, screenshots, or hashes).

## License

Declared GPL-3.0-or-later; see [LICENSE](LICENSE) and [docs/provenance.md](docs/provenance.md).

---

## Complete Environment Variable Reference (For Experimenting)

Most users should just run `./macbox.sh` (which auto-detects RAM and picks the best preset). For power users, testers, and benchmarking, every runtime variable below can be set before `./macbox.sh` or `tools/macos/run.sh`:

### Display, Presentation & Upscaling
| Variable | Values | Default | Description |
|---|---|---|---|
| `MACBOX_GPU` | `metal`, `d3d12` | `metal` | Select native Metal backend (`metal`) or D3DMetal (`d3d12`). |
| `MACBOX_WINDOW_MAX` | `WxH` | preset | Cap window dimensions (e.g. `1280x720`, `1920x1080`). |
| `MACBOX_METAL_RETINA` | `0`, `1` | preset | `1` uses 2× Retina backing scale; `0` uses 1× scale. |
| `MACBOX_METAL_STRETCH` | `0`, `1` | `0` | `1` stretches presentation to fill window instead of aspect-preserving letterboxing. |
| `MACBOX_FIDELITYFX_METALFX` | `temporal`, `spatial`, `bilinear`, `0` | `temporal` | Native MetalFX upscaler replacement for console FSR/FidelityFX. |
| `MACBOX_METALFX_FG` | `0`, `1` | preset | MetalFX Frame Interpolation (`MTLFXFrameInterpolator`, macOS 15+). |
| `MACBOX_METAL_FPS_OVERLAY` / `MACBOX_FPS_HUD` | `0`, `1` | `1` | Toggle top-left FPS / frame-time / CPU / RAM / `Compiling N` HUD overlay. |
| `MACBOX_PRESENT_COMPOSITE` | `0`, `1` | `1` | Composite UI overlay plane during presentation. |

### Memory, Textures, Caches & Streaming
| Variable | Values | Default | Description |
|---|---|---|---|
| `MACBOX_METAL_MAX_TEX_DIM` | `0`, `128`, `256`, `512`, `1024` | preset | Cap max dimension of streamed compressed mipmapped textures (`0` = uncapped). |
| `MACBOX_METAL_RT_COMPRESS` | `0`, `1` | `1` (preset) | Omit speculative `ShaderWrite` on pure render targets for lossless TBDR compression. |
| `MACBOX_METAL_LAZY_CPU_WRAPS` | `0`, `1` | `0` | `1` defers Metal wiring of CPU-only XMem commits until GPU access (can add traversal stutters). |
| `MACBOX_METAL_AMORTIZE_VIEW_PRUNE` | `0`, `1` | `1` | Space out placed-texture descriptor cache sweeps to reduce `sync_ms`. |
| `MACBOX_METAL_CLEAN_VERIFY` | `0`, `1`, `alternate` | `1` | Fast-path verification of unchanged zero pages during texture upload. |
| `MACBOX_UNIX_WATCH` | `0`, `1` | `1` | Unix-side `SIGSEGV` + direct `mprotect` write-watch fast path. |
| `MACBOX_FAULT_TRACKING` | `0`, `1` | `1` (macOS 27+) | Enable page-guard write tracking for title memory. |
| `MACBOX_HOT_OPEN` | `0`, `2`..`64` | `2` | Leave hot repeatedly-written pages unguarded temporarily to cut fault overhead. |
| `MACBOX_NMT_PAGES` | `0`, `1`, `copies,views` | `1` | Staged-copy page-guarding rules to reduce streaming write faults. |
| `MACBOX_TEXTURE_BACK` | `0`, `1`, `spec` | `1` | GPU-to-CPU tiled texture copy-back (includes `256x256 R32_FLOAT` `SW_64KB_R_X` heightmaps). |
| `MACBOX_DSTORAGE_WORKERS` | integer | `6` | Async DirectStorage I/O & decompression worker threads. |
| `MACBOX_DSTORAGE_ORDER` / `MACBOX_DSTORAGE_OPTIONS` | `0`, `1` | `1` | Preserve DirectStorage enqueue order and queue submission options. |
| `MACBOX_CACHE_DIR` | path | `~/Library/Caches/macbox-gdk/cache` | Translated shader cache root (stale hash folders auto-pruned on startup). |
| `MACBOX_METAL_CACHE` | path | `~/Library/Caches/macbox-gdk/metal-cache` | Sharded `MTLBinaryArchive` pipeline cache directory. |
| `MACBOX_DATA_DIR` / `MACBOX_GAME_DIR` / `MACBOX_CONFIG` | path | external | Override runtime save/data dir, game root, or config file (must be outside repo). |

### Metal Pipeline, Barriers, Compilation & Hardware RT
| Variable | Values | Default | Description |
|---|---|---|---|
| `MACBOX_COMPILE_ON_LOAD` | `0`, `1` | `1` | Wait up to 4 s per needed pipeline on cold start so early init dispatches are not dropped. |
| `MACBOX_PREWARM_ALL` | `0`, `1` | `0` | Queue every created pipeline for background compilation at creation time. |
| `MACBOX_SCREEN_PASS_WAIT` | seconds | `15` | Per-frame wait budget for full-screen passes. |
| `MACBOX_METAL_SERIAL_COMPUTE` | `0`, `direct`, `pipeline`, `1` | `direct` | Compute barrier strictness (`1` = full serial for debugging). |
| `MACBOX_METAL_WAVE_PLAN` | `0`, `1` | `1` | Per-resource `ComputeWave` compute barrier planner. |
| `MACBOX_METAL_RES_BARRIER` | `0`, `1` | `1` | Resource-scoped Metal barriers instead of global barriers where safe. |
| `MACBOX_METAL_TBDR_PIPELINE` | `0`, `1` | `1` | Pipeline TBDR render passes on Apple Silicon. |
| `MACBOX_METAL_MERGE_PASSES` | `0`, `1` | `1` | Merge consecutive compatible render passes. |
| `MACBOX_METAL_DIRECT_INDIRECT_COMPUTE` | `0`, `1`, `2` | `1` | Direct dispatch for single-record uncounted indirect compute. |
| `MACBOX_METAL_HW_RT` | `0`, `1` | `0` | Experimental Metal hardware BLAS/TLAS acceleration structure builder. |
| `MACBOX_METAL_HW_RT_SHADERS` | `0`, `1` | `0` | Route eligible RT shader sites to Metal hardware `RayQuery` (requires `MACBOX_METAL_HW_RT=1`). |
| `MACBOX_METAL_HW_RT_ALL` | `0`, `1` | `0` | Lower all RT sites to opaque hardware `RayQuery` (experimental; heavier GPU cost). |
| `MACBOX_METAL_FAST_IR` | `nan`, `0`, `1`, `2`, `3` | `nan` | `libmetalirconverter` optimization mode (`nan` sanitizes sampled NaNs with bounds checks). |

### Shader Translation & Wave64 Lowering
| Variable | Values | Default | Description |
|---|---|---|---|
| `MACBOX_PAIRED_WAVES` | `0`, `1` | `0` (presets) / `1` (`run.sh`) | Paired wave64-to-SIMD32 compute lowering (`0` = `--no-paired-waves`). |
| `MACBOX_HALVES_ORDER` | `0`, `1` | `1` | Order wave64 UAV loads across 32-lane halves (reduces 1-frame geometry popping). |
| `MACBOX_HALVES_EXCHANGE` / `MACBOX_HALVES_WALK` | `0`, `1` | `1` | Cross-half lane exchange through threadgroup memory and uniform skip walking. |
| `MACBOX_HALVES_LDS_ORDER` / `MACBOX_HALVES_SHARED_LDS` | `0`, `1` | `1` | Ordering barriers for shared LDS in 1-wave64 groups. |
| `MACBOX_HALVES_LOCAL` | `0`, `1` | `1` | Allow half-local wave reads when cross-half exchange is not applicable. |
| `MACBOX_FAST_MATH` / `MACBOX_FAST_FLUSH` / `MACBOX_F16_HOST` / `MACBOX_EARLY_DEPTH` / `MACBOX_SHADER_CLEAN` | `0`, `1` | `1` | Shader IR cleanup, fast-math, flush-to-zero, native FP16, and early depth-stencil flags. |
| `MACBOX_UAV_SIZE_LEVEL0` / `MACBOX_CODE_TABLE_LOADS` | `0`, `1` | `1` | Level-0 UAV size queries and code-table load handling. |
| `MACBOX_SHADER_LOOP_LIMIT` | integer | default | Override translated shader loop iteration guard limit. |
| `MACBOX_SKIP_PIPELINES` | comma-separated hashes | unset | Skip specific shader hashes for A/B debugging. |

### Input (Keyboard, Mouse & Gamepad)
| Variable | Values | Default | Description |
|---|---|---|---|
| `MACBOX_KEYMAP` | `pc`, `legacy` | `pc` | `pc` enables native PC gaming WASD/mouse binds; `legacy` uses raw gamepad mapping. |
| `MACBOX_MOUSE_PAD` | `0`, `1` | `1` | Enable mouse-to-right-stick look (click window to capture, `F8` or `Option+Esc` to release). |
| `MACBOX_MOUSE_SENS` | float | `1.0` | Mouse look sensitivity multiplier. |
| `MACBOX_MOUSE_DEADZONE` | float | `0.16` | Right-stick deadzone compensation for mouse look. |
| `MACBOX_STEER_RAMP` | `0`, `1` | `1` | Smooth analog steering ramp on `A`/`D` for driving. |
| `MACBOX_INPUT_LATCH` / `MACBOX_INPUT_REFOCUS` | `0`, `1` | `1` | Latch fast key taps between polls and clear held keys on window refocus. |

### Profiling & Debugging
| Variable | Values | Default | Description |
|---|---|---|---|
| `MACBOX_LOG` | `off`, `error`, `warn`, `info`, `debug`, `trace` | `warn` | Rust tracing log verbosity. |
| `MACBOX_METAL_STATS` | `0`, `1`, `2`, `3` | `0` | `1`: frame/memory/CPU breakdown every 5 s; `2`: adds Apple GPU hardware timestamps; `3`: per-shader timings. |
| `MACBOX_DIAGNOSTICS` | `0`, `1` | `0` | Build with Cargo `diagnostics` feature enabled. |
| `MACBOX_READ_WATCH` | `0`, `1` | `0` | CPU read-watch diagnostics for `texback`. |
| `MACBOX_KEYS` | `'sec:Key:hold,...'` | unset | Scripted keypresses for automated pre-warming or benchmarks. |
| `MTL_CAPTURE_ENABLED` | `0`, `1` | `0` | Enable Xcode Metal GPU Frame Capture attachment (`Debug -> Attach to Process`). |
