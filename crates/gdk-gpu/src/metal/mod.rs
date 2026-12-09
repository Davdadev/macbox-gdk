//! mac: the native Metal backend, `MACBOX_GPU=metal`.
//!
//! MacBox calls Metal directly through a Wine unix library ([`bridge`]),
//! bypassing D3D12/D3DMetal (`crate::host::host` is `None`). Translated
//! DXIL shaders carry serialized RTS0 root signatures converted by Apple's
//! Metal shader converter (`libmetalirconverter`), title memory is wrapped
//! zero-copy via `MTLResidencySet` / shared `MTLHeap`s, and command lists
//! stream directly into Metal command buffers and `CAMetalLayer`.

mod bridge;
pub(crate) mod buffer_trace;
pub mod bvh_builder;
pub(crate) mod format;
pub(crate) mod memory;
pub(crate) mod pages;
pub(crate) mod queue;
pub(crate) mod rt;
pub(crate) mod stream;
pub(crate) mod texture;
#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[cfg(all(test, macbox_dxc_metal))]
use bridge::ArchiveStatsArgs;
#[cfg(test)]
use bridge::RegionArgs;
use bridge::{
    Bridge, Call, InitArgs, LayerArgs, MlockOpArgs, NewBufferArgs, PipelineArgs, PresentArgs, ReleaseArgs, SubmitArgs,
    WaitArgs, WrapArgs,
};
pub(crate) use bridge::{DepthArgs, SamplerArgs, TextureArgs, VertexInput, ViewArgs, blend_word};
pub(crate) use stream::{Handle, Stream};

/// Whether `MACBOX_GPU=metal` asks for this backend (read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_GPU").is_ok_and(|v| v.eq_ignore_ascii_case("metal"));
        if on {
            tracing::info!("MACBOX_GPU=metal: native Metal backend enabled (D3D12 host disabled)");
        }
        on
    })
}

/// The Metal device behind the bridge.
pub(crate) struct Metal {
    bridge: Bridge,
    presenting: Mutex<Presenting>,
    pub(crate) temporal_upscaling: bool,
}

/// The Metal backend, made on first use; `None` when the bridge or the
/// device is missing (said once, with why).
pub(crate) fn metal() -> Option<&'static Metal> {
    static METAL: OnceLock<Option<Metal>> = OnceLock::new();
    METAL
        .get_or_init(|| match make() {
            Ok(metal) => Some(metal),
            Err(e) => {
                tracing::error!("MACBOX_GPU=metal: no Metal backend: {e}");
                None
            }
        })
        .as_ref()
}

/// Words the library writes: the last serial the GPU finished, and how many
/// command buffers ended in an error.
static COMPLETED: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);
/// The GPU's time running command buffers, summed (ns; the library adds).
static GPU_NS: AtomicU64 = AtomicU64::new(0);
/// `MTLDevice.recommendedMaxWorkingSetSize` reported at init (bytes, 0 if unknown).
static WORKING_SET: AtomicU64 = AtomicU64::new(0);
static ALLOCATED_BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn auto_trim_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MACBOX_METAL_AUTO_TRIM"))
}

pub(crate) fn allocated_bytes() -> u64 {
    ALLOCATED_BYTES.load(Ordering::Relaxed)
}

pub(crate) fn working_set() -> u64 {
    WORKING_SET.load(Ordering::Relaxed)
}

fn make() -> Result<Metal, String> {
    let bridge = Bridge::load()?;
    // The pipeline cache folder, from this process's environment (Wine's
    // unix side does not see variables a parent set for a child process).
    let mut cache = [0u8; 1024];
    let folder = if std::env::var_os("MACBOX_METAL_NO_CACHE").is_some() {
        None
    } else {
        ["MACBOX_METAL_CACHE", "MACBOX_CACHE_DIR"].iter().find_map(|v| std::env::var(v).ok().filter(|p| !p.is_empty()))
    };
    if let Some(folder) = folder.filter(|f| f.len() < cache.len()) {
        cache[..folder.len()].copy_from_slice(folder.as_bytes());
    }
    let mut init = InitArgs {
        abi: bridge::ABI,
        ok: 0,
        completion: COMPLETED.as_ptr() as u64,
        errors: ERRORS.as_ptr() as u64,
        gpu_ns: GPU_NS.as_ptr() as u64,
        max_buffer: 0,
        working_set: 0,
        unified: 0,
        max_samplers: 0,
        cache,
        name: [0; 64],
        err: [0; 128],
        archive_write: u64::from(std::env::var("MACBOX_METAL_ARCHIVE_WRITE").as_deref() != Ok("0")),
        temporal_upscaling: 0,
        allocated_bytes: if auto_trim_enabled() || buffer_trace::enabled() { ALLOCATED_BYTES.as_ptr() as u64 } else { 0 },
        oom_count: if buffer_trace::enabled() { buffer_trace::OOMS.as_ptr() as u64 } else { 0 },
    };
    // SAFETY: the entry's struct.
    unsafe { bridge.call(Call::Init, &mut init) };
    if init.ok == 0 {
        return Err(bridge::text(&init.err));
    }
    WORKING_SET.store(init.working_set, Ordering::Relaxed);
    crate::nmt_tex::init();
    // The cost of one call into the library, for the rule of one call per
    // submission, present or batch and never one per draw.
    let calls = 10_000u32;
    let start = Instant::now();
    for _ in 0..calls {
        bridge.nop();
    }
    let call_ns = start.elapsed().as_nanos() as u64 / u64::from(calls);
    tracing::info!(
        device = bridge::text(&init.name),
        max_buffer_gib = init.max_buffer as f64 / f64::from(1u32 << 30),
        working_set_gib = init.working_set as f64 / f64::from(1u32 << 30),
        unified = init.unified != 0,
        argument_buffer_samplers = init.max_samplers,
        call_ns,
        "Metal device ready through the bridge"
    );
    crate::pipeline::note_skips();
    crate::pipeline::no_depth_write::note();
    crate::texback::announce();
    let mut wargs = bridge::WatchOpArgs { op: 0, ..Default::default() };
    // SAFETY: `WatchOpArgs` op=0 initializes the Unix SIGSEGV/mprotect write-watch fast path.
    unsafe { bridge.call(Call::WatchOp, &mut wargs) };
    if wargs.ok != 0 && wargs.ring_ptr != 0 && wargs.tail_ptr != 0 && wargs.l1_ptr != 0 {
        let _ = UNIX_WATCH.set(UnixWatch {
            ring: wargs.ring_ptr as usize,
            tail: wargs.tail_ptr as usize,
            faults: wargs.faults_ptr as usize,
            l1: wargs.l1_ptr as usize,
        });
        tracing::info!("MACBOX_UNIX_WATCH: Unix-side SIGSEGV + direct mprotect fast-path active");
    }
    buffer_trace::start();
    Ok(Metal {
        bridge,
        presenting: Mutex::new(Presenting::default()),
        temporal_upscaling: init.temporal_upscaling != 0,
    })
}

struct UnixWatch {
    ring: usize,
    tail: usize,
    faults: usize,
    l1: usize,
}

static UNIX_WATCH: OnceLock<UnixWatch> = OnceLock::new();

/// Shared pointers `(ring_ptr, tail_ptr, faults_ptr)` for the Unix-side
/// `SIGSEGV` dirty ring when active on native Metal.
#[inline]
pub(crate) fn unix_watch_ptrs() -> Option<(*const AtomicU64, *const AtomicU64, *const AtomicU64)> {
    let w = UNIX_WATCH.get()?;
    Some((w.ring as *const AtomicU64, w.tail as *const AtomicU64, w.faults as *const AtomicU64))
}

/// Lock-free check of whether 64 KiB page `page` is currently armed (`PROT_READ`)
/// in `macbox_metal.so`'s 2-level atomic guard bitmap. Returns `None` if inactive.
#[inline]
pub(crate) fn unix_watch_is_guarded(page: usize) -> Option<bool> {
    let w = UNIX_WATCH.get()?;
    let p = page as u64;
    let l1_idx = (p >> 16) as usize;
    if l1_idx >= (1 << 16) {
        return Some(false);
    }
    // SAFETY: `w.l1` points to `watch_l1[65536]` of process-lifetime atomic L2 pointers.
    let l2_ptr = unsafe { (*(w.l1 as *const std::sync::atomic::AtomicUsize).add(l1_idx)).load(Ordering::Acquire) };
    if l2_ptr == 0 {
        return Some(false);
    }
    let widx = ((p >> 6) & 1023) as usize;
    let mask = 1u64 << (p & 63);
    // SAFETY: `l2_ptr` points to 1024 process-lifetime `atomic_uint_fast64_t` words.
    let word = unsafe { (*(l2_ptr as *const AtomicU64).add(widx)).load(Ordering::Acquire) };
    Some((word & mask) != 0)
}

/// Applies direct POSIX `mprotect` (`ro = true` → `PROT_READ`, `false` → `PROT_READ|PROT_WRITE`)
/// and updates the lock-free Unix guard bitmap via `macbox_metal.so`, bypassing Wine's
/// `VirtualProtect` / `virtual_mutex`. Returns `None` if the Unix watch fast-path is inactive.
#[inline]
pub(crate) fn unix_watch_protect(from: usize, to: usize, ro: bool) -> Option<bool> {
    UNIX_WATCH.get()?;
    let m = metal()?;
    let mut a = bridge::WatchOpArgs {
        op: if ro { 1 } else { 2 },
        from: from as u64,
        to: to as u64,
        ..Default::default()
    };
    // SAFETY: `WatchOpArgs` op=1/2 updates the guard bitmap and calls `mprotect`.
    unsafe { m.bridge.call(Call::WatchOp, &mut a) };
    Some(a.ok != 0)
}

/// A compute pipeline: its handle and thread-group size.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ComputePipeline {
    pub(crate) handle: Handle,
    pub(crate) threads: [u64; 3],
}

/// A render pipeline: its handle and, for a mesh pipeline, its programs'
/// thread-group size.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RenderPipeline {
    pub(crate) handle: Handle,
    pub(crate) threads: [u64; 3],
}

/// The programs before a render pipeline's fragment program.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Program<'a> {
    Vertex(&'a [u8]),
    Mesh(&'a [u8]),
    /// A vertex program feeding a geometry program (triangles in), through
    /// the shader converter's emulation; the pipeline's `threads` are its
    /// [`stream::GeometrySizes`].
    Geometry { vertex: &'a [u8], geometry: &'a [u8] },
}

/// What a render pipeline is made of besides its programs.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RenderTargets {
    /// `MTLPixelFormat` per target (0: none), depth and stencil formats.
    pub(crate) colors: [u64; 8],
    pub(crate) depth: u64,
    pub(crate) stencil: u64,
    pub(crate) samples: u64,
    pub(crate) alpha_to_coverage: bool,
    /// [`blend_word`] per target.
    pub(crate) blend: [u64; 8],
    /// A vertex pipeline's `MTLPrimitiveTopologyClass`.
    pub(crate) topology: u64,
}

/// Memory wrapped as a Metal buffer: its handle and GPU address.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Wrapped {
    pub(crate) handle: Handle,
    pub(crate) gpu: u64,
}

/// A shared, untracked Metal buffer allocated for backing physical pages.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SharedBuffer {
    pub(crate) handle: Handle,
    pub(crate) gpu: u64,
    pub(crate) cpu: usize,
}

/// A texture or sampler: its handle and the resource id heap entries hold.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Object {
    pub(crate) handle: Handle,
    pub(crate) resource_id: u64,
}

impl Metal {
    /// Wraps `len` bytes of our memory at `va` (both page-aligned) as a Metal
    /// buffer, with no copy; resident until released.
    #[track_caller]
    pub(crate) fn wrap(&self, va: *const u8, len: usize) -> Option<Wrapped> {
        let mut a = WrapArgs { va: va as u64, len: len as u64, ..Default::default() };
        // SAFETY: the entry's struct; the memory is the caller's to share.
        unsafe { self.bridge.call(Call::Wrap, &mut a) };
        if a.ok == 0 {
            return None;
        }
        buffer_trace::wrapped(
            a.handle,
            va as usize,
            len,
            a.allocated_bytes,
            std::panic::Location::caller(),
        );
        Some(Wrapped { handle: a.handle, gpu: a.gpu })
    }

    /// Pins `[va, va + len)` into wired physical RAM via `mlock`, respecting
    /// the bridge's host wired-memory headroom cap. Returns `true` when locked.
    pub(crate) fn mlock_range(&self, va: usize, len: usize) -> bool {
        let mut a = MlockOpArgs { op: 0, va: va as u64, len: len as u64, ..Default::default() };
        // SAFETY: the entry's struct; `[va, va + len)` is a committed range.
        unsafe { self.bridge.call(Call::MlockOp, &mut a) };
        a.ok != 0
    }

    /// Unpins `[va, va + len)` via `munlock`.
    pub(crate) fn munlock_range(&self, va: usize, len: usize) -> bool {
        let mut a = MlockOpArgs { op: 1, va: va as u64, len: len as u64, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::MlockOp, &mut a) };
        a.ok != 0
    }

    /// Queries `(locked_bytes, budget_bytes)` from the bridge's `mlock` tracker.
    #[cfg(test)]
    pub(crate) fn mlock_stats(&self) -> (u64, u64) {
        let mut a = MlockOpArgs { op: 2, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::MlockOp, &mut a) };
        (a.locked_bytes, a.budget_bytes)
    }

    /// Allocates a shared, untracked Metal buffer of `len` zeroed bytes,
    /// resident until released (directly or via its owning heap).
    pub(crate) fn new_buffer(&self, len: usize) -> Option<SharedBuffer> {
        self.new_buffer_with_flags(len, 0)
    }

    /// Allocates a shared, untracked Metal buffer of `len` bytes without
    /// zero-filling reused heap memory (for callers that overwrite all bytes).
    pub(crate) fn new_buffer_unzeroed(&self, len: usize) -> Option<SharedBuffer> {
        self.new_buffer_with_flags(len, 1)
    }

    fn new_buffer_with_flags(&self, len: usize, flags: u64) -> Option<SharedBuffer> {
        let mut a = NewBufferArgs { len: len as u64, flags, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::NewBuffer, &mut a) };
        if a.ok == 0 || a.cpu == 0 {
            return None;
        }
        buffer_trace::shared(a.handle, len, a.allocated_bytes, a.pooled != 0);
        Some(SharedBuffer {
            handle: a.handle,
            gpu: a.gpu,
            cpu: a.cpu as usize,
        })
    }

    /// Releases a handle the library handed out.
    pub(crate) fn release(&self, handle: Handle) {
        let section = buffer_trace::before_release(handle);
        let mut a = ReleaseArgs { handle };
        // SAFETY: the entry's struct; the handle is no longer used.
        unsafe { self.bridge.call(Call::Release, &mut a) };
        if let Some(section) = section {
            section.log(self.completed());
        }
    }

    /// Polls accumulated native AppKit relative mouse motion, scroll wheel, and
    /// latched button state (`LMB=bit0, RMB=bit1`), returning `None` until the
    /// Metal window's mouse monitor is installed.
    pub(crate) fn poll_mouse(&self) -> Option<(f64, f64, f64, u32, bool)> {
        let mut a = bridge::PollMouseArgs::default();
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::PollMouse, &mut a) };
        (a.ok != 0).then_some((a.dx, a.dy, a.scroll_y, a.buttons as u32, a.captured != 0))
    }

    /// Polls a native macOS GameController.framework controller (DualShock 4,
    /// DualSense, Xbox) at `slot`, returning `(buttons, lt, rt, lx, ly, rx, ry)`.
    pub(crate) fn poll_gamepad(&self, slot: usize) -> Option<(u32, f32, f32, f32, f32, f32, f32)> {
        let mut a = bridge::PollGamepadArgs {
            slot: slot as u64,
            ..Default::default()
        };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::PollGamepad, &mut a) };
        (a.connected != 0).then_some((
            a.buttons as u32,
            a.lt as f32,
            a.rt as f32,
            a.lx as f32,
            a.ly as f32,
            a.rx as f32,
            a.ry as f32,
        ))
    }

    /// A compute pipeline from a DXIL container that carries its root
    /// signature.
    pub(crate) fn compute_pipeline(&self, dxil: &[u8]) -> Result<ComputePipeline, String> {
        let mut a = PipelineArgs {
            kind: 0,
            dxil: dxil.as_ptr() as u64,
            len: dxil.len() as u64,
            ok: 0,
            handle: 0,
            threads: [0; 3],
            convert_us: 0,
            build_us: 0,
            err: [0; 256],
        };
        // SAFETY: the entry's struct; `dxil` outlives the call.
        unsafe { self.bridge.call(Call::Pipeline, &mut a) };
        if a.ok == 0 {
            return Err(bridge::text(&a.err));
        }
        tracing::debug!(convert_us = a.convert_us, build_us = a.build_us, "metal: compute pipeline");
        Ok(ComputePipeline { handle: a.handle, threads: a.threads })
    }

    /// A render pipeline from a vertex (or, with `mesh`, a mesh) program and
    /// an optional fragment program, each a DXIL container that carries its
    /// own root signature.
    pub(crate) fn render_pipeline(
        &self,
        first: Program<'_>,
        fragment: Option<&[u8]>,
        targets: &RenderTargets,
        inputs: &[VertexInput],
    ) -> Result<RenderPipeline, String> {
        let mut input = [VertexInput::default(); 16];
        for (to, from) in input.iter_mut().zip(inputs) {
            *to = *from;
        }
        let (kind, first, geometry) = match first {
            Program::Vertex(v) => (1, v, None),
            Program::Mesh(m) => (2, m, None),
            Program::Geometry { vertex, geometry } => (3, vertex, Some(geometry)),
        };
        let mesh = kind == 2;
        let mut a = bridge::GraphicsArgs {
            kind,
            first: first.as_ptr() as u64,
            first_len: first.len() as u64,
            geometry: geometry.map_or(0, |g| g.as_ptr() as u64),
            geometry_len: geometry.map_or(0, |g| g.len() as u64),
            fragment: fragment.map_or(0, |f| f.as_ptr() as u64),
            fragment_len: fragment.map_or(0, |f| f.len() as u64),
            colors: targets.colors,
            depth: targets.depth,
            stencil: targets.stencil,
            samples: targets.samples,
            alpha_to_coverage: u64::from(targets.alpha_to_coverage),
            topology: targets.topology,
            blend: targets.blend,
            inputs: inputs.len().min(16) as u64,
            input,
            ok: 0,
            handle: 0,
            threads: [0; 3],
            convert_us: 0,
            build_us: 0,
            err: [0; 256],
        };
        // SAFETY: the entry's struct; the containers outlive the call.
        unsafe { self.bridge.call(Call::Graphics, &mut a) };
        if a.ok == 0 {
            return Err(bridge::text(&a.err));
        }
        tracing::debug!(convert_us = a.convert_us, build_us = a.build_us, mesh, "metal: render pipeline");
        Ok(RenderPipeline { handle: a.handle, threads: a.threads })
    }

    /// A depth-stencil state.
    pub(crate) fn depth_state(&self, mut desc: DepthArgs) -> Option<Handle> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Depth, &mut desc) };
        (desc.ok != 0).then_some(desc.handle)
    }

    /// Encodes `stream` into one command buffer and commits it; the serial
    /// [`Metal::completed`] reaches when the GPU has finished it, or the
    /// word where decoding stopped.
    pub(crate) fn submit(&self, stream: &mut Stream) -> Result<u64, u64> {
        let words = stream.sealed();
        let mut a = SubmitArgs { stream: words.as_ptr() as u64, words: words.len() as u64, ..Default::default() };
        // SAFETY: the entry's struct; the stream and its argument bytes
        // outlive the call (the library copies arguments as it encodes).
        unsafe { self.bridge.call(Call::Submit, &mut a) };
        if a.ok == 0 { Err(a.bad) } else { Ok(a.serial) }
    }

    /// [`Metal::submit`] of a stream sealed already ([`Stream::sealed`]),
    /// which nothing recorded into since.
    pub(crate) fn submit_words(&self, words: &[u64]) -> Result<u64, u64> {
        let mut a = SubmitArgs { stream: words.as_ptr() as u64, words: words.len() as u64, ..Default::default() };
        // SAFETY: the entry's struct; the words and the argument bytes they
        // point at outlive the call.
        unsafe { self.bridge.call(Call::Submit, &mut a) };
        if a.ok == 0 { Err(a.bad) } else { Ok(a.serial) }
    }

    /// The last serial the GPU finished (one atomic load).
    pub(crate) fn completed(&self) -> u64 {
        COMPLETED.load(Ordering::Acquire)
    }

    /// Command buffers that ended in an error so far.
    pub(crate) fn errors(&self) -> u64 {
        ERRORS.load(Ordering::Relaxed)
    }

    /// Waits until the GPU has finished `serial` or `timeout` passed; the
    /// last serial finished.
    pub(crate) fn wait(&self, serial: u64, timeout: Duration) -> u64 {
        let mut a = WaitArgs { serial, timeout_ms: timeout.as_millis() as u64, done: 0 };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Wait, &mut a) };
        a.done
    }

    /// A texture, resident until released.
    pub(crate) fn texture(&self, mut desc: TextureArgs) -> Option<Object> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Texture, &mut desc) };
        (desc.ok != 0).then_some(Object { handle: desc.handle, resource_id: desc.resource_id })
    }

    /// A view of a texture (another format, type, levels, slices or
    /// channel order).
    /// A typed buffer view: `width` texels of Metal pixel format `format`
    /// (`bytes` each) over buffer `buffer` from byte `offset` (16-byte
    /// aligned).
    pub(crate) fn buffer_view(&self, buffer: Handle, offset: u64, width: u64, format: u64, bytes: u64) -> Option<Object> {
        let mut a = bridge::BufferViewArgs { buffer, offset, width, format, bytes_per_texel: bytes, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::BufferView, &mut a) };
        (a.ok != 0).then_some(Object { handle: a.handle, resource_id: a.resource_id })
    }

    pub(crate) fn texture_view(&self, mut desc: ViewArgs) -> Option<Object> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::View, &mut desc) };
        (desc.ok != 0).then_some(Object { handle: desc.handle, resource_id: desc.resource_id })
    }

    /// A sampler that heaps can hold.
    pub(crate) fn sampler(&self, mut desc: SamplerArgs) -> Option<Object> {
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Sampler, &mut desc) };
        (desc.ok != 0).then_some(Object { handle: desc.handle, resource_id: desc.resource_id })
    }

    /// The pipeline archive's counters; with `flush`, after queued
    /// registrations are in and the shard is written.
    #[cfg(all(test, macbox_dxc_metal))]
    pub(crate) fn archive_stats(&self, flush: bool) -> ArchiveStatsArgs {
        let mut a = ArchiveStatsArgs { flush: u64::from(flush), ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::ArchiveStats, &mut a) };
        a
    }

    /// Copies a 2D region of level 0, slice 0 of a shared texture from
    /// (`upload`) or into `memory`, rows `row_bytes` apart, on the CPU.
    #[cfg(test)]
    pub(crate) fn texture_region(&self, texture: Handle, upload: bool, size: (u32, u32), memory: *mut u8, row_bytes: usize) {
        let mut a = RegionArgs {
            texture,
            write: u64::from(upload),
            width: u64::from(size.0),
            height: u64::from(size.1),
            depth: 1,
            memory: memory as u64,
            row_bytes: row_bytes as u64,
            image_bytes: (row_bytes * size.1 as usize) as u64,
            ..Default::default()
        };
        // SAFETY: the entry's struct; `memory` holds the region's rows.
        unsafe { self.bridge.call(Call::Region, &mut a) };
    }
}

/// The window's layer and what presenting cost.
#[derive(Default)]
struct Presenting {
    /// The window, once it has a layer.
    window: Option<usize>,
    /// When the next try for a layer may come, after a failed one.
    retry: Option<Instant>,
    failures: u32,
    /// Since the last report: frames, CPU in our call, and the first frame's time.
    frames: u64,
    fast_verify_frames: u64,
    cpu_ns: u64,
    since: Option<Instant>,
    size: (u64, u64),
    /// The last present, the counters then, and the time the report after
    /// it took, for the long-frame line.
    last: Option<Instant>,
    sums: [u64; 9],
    report_ns: u64,
}

/// A frame longer than this is written on its own line (`MACBOX_METAL_STATS`).
const LONG_FRAME: Duration = Duration::from_millis(100);

fn frame_sums() -> [u64; 9] {
    let [a, b, c, d, e, f] = queue::phase_sums();
    let [g, h, i] = crate::watch::sums();
    [a, b, c, d, e, f, g, h, i]
}

/// How often the frame line is written.
const REPORT: Duration = Duration::from_secs(5);
/// Frames between checks that the drawable still has the window's size.
pub(crate) const REFIT: u64 = 30;
/// Tries for a layer before presenting stops for the run.
const TRIES: u32 = 20;

/// Every title frame's time (present to present), for the frame line.
static FRAME_NS: AtomicU64 = AtomicU64::new(0);
static HAS_LAYER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LAYER_HWND: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LAST_WINDOW_RECT: Mutex<Option<[i32; 4]>> = Mutex::new(None);

impl Metal {
    /// Whether the window's Metal layer has already been attached.
    pub(crate) fn has_layer(&self) -> bool {
        HAS_LAYER.load(Ordering::Acquire)
    }

    /// True when the attached window moved or resized since the last refit
    /// (cheap Win32 query; avoids periodic synchronous AppKit `on_main_thread`
    /// stalls every `REFIT` frames when the window is stationary).
    pub(crate) fn window_changed(&self) -> bool {
        let hwnd = LAYER_HWND.load(Ordering::Acquire);
        if hwnd == 0 {
            return true;
        }
        let mut rect = windows::Win32::Foundation::RECT::default();
        // SAFETY: `hwnd` is the live window handle recorded in `find_layer`.
        let ok = unsafe {
            windows::Win32::UI::WindowsAndMessaging::GetWindowRect(
                windows::Win32::Foundation::HWND(hwnd as *mut std::ffi::c_void),
                &mut rect,
            )
        }
        .is_ok();
        if !ok {
            return false;
        }
        let cur = [rect.left, rect.top, rect.right, rect.bottom];
        let mut last = LAST_WINDOW_RECT.lock().unwrap_or_else(|e| e.into_inner());
        if *last == Some(cur) {
            false
        } else {
            *last = Some(cur);
            true
        }
    }

    /// Shows title frame `frame`, whose shown plane is `size` (width,
    /// height) when known, in MacBox's window.
    pub(crate) fn present(&self, frame: u64, size: Option<(u32, u32)>, texture: Handle, overlay: Handle, refit: bool) {
        let mut p = self.presenting.lock().unwrap_or_else(|e| e.into_inner());
        if p.window.is_none() && !self.find_layer(&mut p, size) {
            return;
        }
        HAS_LAYER.store(true, Ordering::Release);
        let waiting = crate::pipeline::waiting();
        let refit_word = u64::from(refit) | (waiting << 1);
        let mut args = PresentArgs { frame, refit: refit_word, texture, overlay, ..Default::default() };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Present, &mut args) };
        let now = Instant::now();
        let sums = frame_sums();
        if let Some(last) = p.last.replace(now)
            && now - last > LONG_FRAME
            && queue::stats_timing_on()
        {
            let d = |i: usize| sums[i].saturating_sub(p.sums[i]) as f64;
            tracing::info!(
                frame,
                frame_ms = format_args!("{:.0}", (now - last).as_secs_f64() * 1e3),
                present_ms = format_args!("{:.1}", args.cpu_ns as f64 / 1e6),
                report_ms = format_args!("{:.1}", p.report_ns as f64 / 1e6),
                submit_idle_ms = format_args!("{:.1}", d(0) / 1e6),
                upload_ms = format_args!("{:.1}", d(1) / 1e6),
                sync_ms = format_args!("{:.1}", d(2) / 1e6),
                reap_ms = format_args!("{:.1}", d(3) / 1e6),
                resolve_ms = format_args!("{:.1}", d(4) / 1e6),
                complete_ms = format_args!("{:.1}", d(5) / 1e6),
                guard_waits_ms = format_args!("{:.1}", d(6) / 1e3),
                protection_ms = format_args!("{:.1}", d(7) / 1e3),
                exceptions = d(8),
                "metal long frame"
            );
        }
        (p.sums, p.report_ns) = (sums, 0);
        let since = *p.since.get_or_insert(now);
        p.frames += 1;
        p.fast_verify_frames += u64::from(texture::advance_verify_mode(now));
        p.cpu_ns += args.cpu_ns;
        if args.ok != 0 {
            p.size = (args.width, args.height);
        }
        let elapsed = now - since;
        if elapsed >= REPORT {
            let frames = p.frames.max(1) as f64;
            let seconds = elapsed.as_secs_f64();
            FRAME_NS.store((seconds * 1e9 / frames) as u64, Ordering::Relaxed);
            let gpu_ms = GPU_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
            let upload_ms = queue::take_upload_ns() as f64 / 1e6 / frames;
            let (placed_sweeps, placed_sweep_ns) = crate::descriptor::metal::take_placed_sweeps();
            let (zero_page_hits, clean_plan_skips) = texture::take_verify_hits();
            let (bytes, wraps, ..) = memory::counts();
            crate::descriptor::reports::log(frames);
            crate::texback::log(frames);
            crate::nmt_pages::log(frames);
            crate::hot_pages::log(frames);
            tracing::info!(
                frame,
                fps = format_args!("{:.2}", frames / seconds),
                frame_ms = format_args!("{:.1}", seconds * 1e3 / frames),
                gpu_ms = format_args!("{gpu_ms:.1}"),
                upload_ms = format_args!("{upload_ms:.1}"),
                present_ms = format_args!("{:.2}", p.cpu_ns as f64 / 1e6 / frames),
                drawable = format_args!("{}x{}", p.size.0, p.size.1),
                wrapped_mib = bytes >> 20,
                wraps,
                stale_binds = texture::take_stale_binds(),
                late_entries = crate::descriptor::metal::take_late_writes(),
                placed_sweeps,
                placed_sweep_ms = format_args!("{:.3}", placed_sweep_ns as f64 / 1e6 / frames),
                verify_frames = p.frames,
                fast_verify_frames = p.fast_verify_frames,
                zero_page_hits,
                clean_plan_skips,
                outside_wraps = crate::unwrapped_views::take(),
                pipelines = ?crate::pipeline::metal::made(),
                refused = ?crate::pipeline::metal::refused(),
                dropped = ?crate::list::metal::dropped(),
                skipped = crate::pipeline::take_pending_skips(),
                gpu_errors = self.errors(),
                completed = self.completed(),
                rt_as = ?bvh_builder::stats(),
                "metal frame summary"
            );
            if std::env::var_os("MACBOX_METAL_STATS").is_some_and(|v| v != "0") {
                tracing::info!(
                    frame,
                    cpu = %queue::take_phase_stats(frames),
                    tex = %texture::debug_stats(),
                    mem = %memory::debug_stats(),
                    "metal memory breakdown"
                );
                tracing::info!(
                    frame,
                    sync = %crate::descriptor::take_metal_sync_stats(frames),
                    up = %texture::take_upload_stats(frames),
                    watch = %crate::watch::frame_line(frames),
                    "metal cpu breakdown"
                );
            }
            (p.frames, p.cpu_ns, p.since) = (0, 0, Some(now));
            p.fast_verify_frames = 0;
            (p.sums, p.report_ns) = (frame_sums(), now.elapsed().as_nanos() as u64);
        }
    }

    /// Puts a Metal layer on the title's window, or on a window of ours
    /// (the plane's size, else 1280x720). False while there is none yet.
    fn find_layer(&self, p: &mut Presenting, size: Option<(u32, u32)>) -> bool {
        let now = Instant::now();
        if p.failures >= TRIES || p.retry.is_some_and(|at| now < at) {
            return false;
        }
        let (width, height) = size.unwrap_or((1280, 720));
        let hwnd = match crate::host::title_window() {
            Some(hwnd) => hwnd,
            None => match crate::host::window(width, height) {
                Ok(hwnd) => hwnd,
                Err(e) => {
                    p.failures = TRIES;
                    tracing::error!(error = %e, "metal: no window to present to");
                    return false;
                }
            },
        };
        let mut args = LayerArgs { hwnd: hwnd.0 as usize as u64, ok: 0, width: 0, height: 0, err: [0; 128] };
        // SAFETY: the entry's struct.
        unsafe { self.bridge.call(Call::Layer, &mut args) };
        if args.ok == 0 {
            p.failures += 1;
            p.retry = Some(now + Duration::from_millis(250));
            tracing::warn!(tries = p.failures, "metal: no layer on the window yet: {}", bridge::text(&args.err));
            return false;
        }
        tracing::info!(width = args.width, height = args.height, "metal: presenting through the window's Metal layer");
        p.window = Some(hwnd.0 as usize);
        LAYER_HWND.store(hwnd.0 as usize, Ordering::Release);
        let mut rect = windows::Win32::Foundation::RECT::default();
        // SAFETY: `hwnd` is the window we just attached to.
        if unsafe { windows::Win32::UI::WindowsAndMessaging::GetWindowRect(hwnd, &mut rect) }.is_ok() {
            *LAST_WINDOW_RECT.lock().unwrap_or_else(|e| e.into_inner()) =
                Some([rect.left, rect.top, rect.right, rect.bottom]);
        }
        true
    }
}
