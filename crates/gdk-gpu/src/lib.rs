//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees, `external` host
//! libraries recording into title lists. Planned:
//! `present` (swap chain).

// mac: `MACBOX_AB`, one switch flipped while running; plain std,
// so its tests run everywhere.
mod ab;
#[cfg(windows)]
mod fx;

/// Intercepts standard `XboxBvhBuilder.dll` C++ exports for Metal hardware RT
/// (`MACBOX_METAL_HW_RT=1`). Returns `None` when disabled or unrecognized.
#[cfg(windows)]
pub fn hook_bvh_builder_symbol(symbol: &str, original: usize) -> Option<usize> {
    metal::bvh_builder::hook_symbol(symbol, original)
}

#[cfg(not(windows))]
pub fn hook_bvh_builder_symbol(_symbol: &str, _original: usize) -> Option<usize> {
    None
}
#[cfg(windows)]
mod alias;
// mac: stage 2's GPU side (`MACBOX_ALIAS_PHYSICAL=gpu`).
#[cfg(windows)]
mod alias_physical;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod alias_plan;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod batch;
#[cfg(windows)]
mod bindless;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(any(windows, test))]
mod caption;
#[cfg(any(windows, test))]
mod census_fast;
#[cfg(any(windows, test))]
mod census_maps;
#[cfg(windows)]
mod composite;
#[cfg(windows)]
mod compute;
pub mod console;
// mac: `MACBOX_COPY_BACK_RACE_COUNT=1`, a count only; plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod copy_back_race;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
// mac: `MACBOX_DEPTH_TOUCH_LOG=1`, log only.
mod depth_touch;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
#[cfg(any(windows, test))]
mod discard_hints;
// mac: `MACBOX_MASK_COUNT=1`, log only.
mod mask_count;
// mac: typed views outside every GPU wrap; plain std, so its tests run everywhere.
mod unwrapped_views;
// mac: `MACBOX_RENDER_SIZE_LOG=1`, log only; plain std, so its tests run
// everywhere.
mod render_size;
#[cfg(windows)]
pub mod external;
pub mod fence;
// mac: plain std, so its tests run everywhere.
#[cfg(windows)]
mod heap_worker;
#[cfg(any(windows, test))]
mod flights;
// mac: `MACBOX_FLICKER_WATCH`; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod flicker;
// mac: `MACBOX_PLACED_AT_ONCE=read`; plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod placed_read;
pub mod frame;
#[cfg(any(windows, test))]
mod hold;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod indirect;
pub mod list;
#[cfg(all(windows, test))]
mod list_bench;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
pub(crate) mod metal;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod placement;
#[cfg(windows)]
mod primitive;
// mac: a sampling profile of the process's threads (`MACBOX_PROFILE`).
pub mod profile;
pub mod query;
pub mod queue;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod physical_runs;
// Plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod ranges;
#[cfg(any(windows, test))]
mod recent;
#[cfg(any(windows, test))]
mod reap_work;
// Its rules are plain std, so their tests run everywhere.
#[cfg(any(windows, test))]
mod release_copies;
// The capture format is plain std: read, and tested, everywhere.
pub mod replay;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod shadow;
#[cfg(any(windows, test))]
mod copy_back_spans;
#[cfg(any(windows, test))]
mod snapshot_spans;
pub mod signature;
// mac: the serial path's clocks, log only;
// plain std, so its tests run everywhere.
mod serial_clocks;
// mac: the lists' slot steps, counted, and `MACBOX_SLOT_STEPS`.
#[cfg(any(windows, test))]
mod slot_steps;
// from staged-copy: the copies into host copies, counted, and
// `MACBOX_NMT_COPIES`; plain std, so its tests
// run everywhere.
#[cfg(any(windows, test))]
mod nmt_copies;
// from staged-copy: the texture refreshes and the eviction pass, split and
// paced; plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod nmt_tex;
// from staged-copy: fewer guarded pages, and the title's write faults
// counted by what holds the page (`MACBOX_NMT_PAGES`,
// `internal notes`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod nmt_pages;
// mac: three cuts of the preparing at the cell (`MACBOX_PREP_FLUSH`,
// `MACBOX_PREP_NULLS`, `MACBOX_PREP_GATHER`, `internal notes`), and
// their line; plain std, so its tests run everywhere.
mod prep_cut;
mod mac_switches;
// mac (prep115): the read and write marks' switches (`MACBOX_READ_MARKS`,
// `MACBOX_WRITE_MARKS`) and the read marks the host sets; plain std, so
// its tests run everywhere.
#[cfg(any(windows, test))]
mod marks;
mod memory_kinds;
mod sync_census;
mod switch;
#[cfg(windows)]
mod tdr;
mod wait_probe;
mod whole_changed;
mod hot_pages;
// Its rules are plain std, so their tests run everywhere.
#[cfg(any(windows, test))]
mod texback;
#[cfg(windows)]
mod texture;
// mac: stage 2's tile plan (`MACBOX_ALIAS_PHYSICAL`); plain std, so its
// tests run everywhere.
#[cfg(any(windows, test))]
mod tile_plan;
#[cfg(windows)]
mod twin;
// mac: stage 2's verify mode (`MACBOX_ALIAS_PHYSICAL=verify`): the compare
// over the tile plan in plain std, so its tests run everywhere; the hooks on
// Windows.
#[cfg(any(windows, test))]
mod verify_plan;
// mac: title ranges carved out of aliasing for withheld writes
// (`MACBOX_WITHHELD_COPIES`); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod carve_set;
// mac: stage 2's one-range rule (one GPU range per physical page while views
// reach it); plain std, so its tests run everywhere.
#[cfg(any(windows, test))]
mod one_range;
#[cfg(windows)]
mod alias_verify;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod widened;
// Whether the host opens heaps over process memory (ignored by default).
#[cfg(all(windows, test))]
mod inplace_probe;
// mac: whether a reserved buffer tiled from CPU-visible memory is that
// memory, and the nearest alternatives (ignored by default).
#[cfg(all(windows, test))]
mod tile_probe;

/// mac: the title's descriptor stores report the slots they write
/// (`MACBOX_HEAP_REPORTS`, `descriptor::reports`): what the launcher and
/// the import resolver need of it.
#[cfg(windows)]
pub mod heap_reports {
    pub use crate::descriptor::reports::{MARKS_LEN, Mode, hooked, import, marks_address, mode, wanted};
}

#[cfg(all(windows, feature = "diagnostics"))]
pub use copystat::{Counting, CountingAlloc};
#[cfg(windows)]
pub use alias::{
    alias_region, committed as alias_committed, enabled as alias_buffers, unalias_region,
    uncommitted as alias_uncommitted,
};
// mac: in every build (`MACBOX_ALIAS_PHYSICAL=cpu`).
#[cfg(windows)]
pub use alias::{MetalPhysicalHeap, PhysicalHeap, metal_detach_view, metal_physical_heaps, physical_heap};

/// Registers a direct-mapped Metal physical-page reservation `[base, base + len)`
/// with the write watch so vetting needs no `VirtualQuery` syscalls.
#[cfg(windows)]
pub fn metal_physical_reserved(base: usize, len: usize) {
    watch::metal_physical_reserved(base, len);
}

/// Polls accumulated native AppKit relative mouse motion, scroll wheel, and
/// latched button state (`LMB=bit0, RMB=bit1`) when running on the Metal backend.
#[cfg(windows)]
pub fn metal_poll_mouse() -> Option<(f64, f64, f64, u32, bool)> {
    metal::metal()?.poll_mouse()
}

/// Polls a native macOS GameController.framework gamepad (DualShock 4,
/// DualSense, Xbox) at `slot` when running on the Metal backend.
#[cfg(windows)]
pub fn metal_poll_gamepad(slot: usize) -> Option<(u32, f32, f32, f32, f32, f32, f32)> {
    metal::metal()?.poll_gamepad(slot)
}

/// Removes the direct-mapped Metal physical-page reservation starting at `base`.
#[cfg(windows)]
pub fn metal_physical_released(base: usize) {
    watch::metal_physical_released(base);
}
#[cfg(windows)]
pub use host::{MeshSupport, host_mesh_support, on_failure};
#[cfg(windows)]
pub use physical_runs::{
    mapped as physical_mapped, mapped_metal as physical_mapped_metal, unmapped as physical_unmapped,
};

/// Wraps committed title memory `[at, at + len)` for Metal (`MACBOX_GPU=metal`).
#[cfg(windows)]
#[track_caller]
pub fn title_memory_committed(at: usize, len: usize) {
    title_memory_committed_with(at, len, true);
}

/// Wraps committed title memory `[at, at + len)` for Metal, deferring Metal
/// residency wiring for CPU-only allocations (`gpu_accessible == false`) until
/// GPU work actually references them.
#[cfg(windows)]
#[track_caller]
pub fn title_memory_committed_with(at: usize, len: usize, gpu_accessible: bool) {
    if metal::on() && at != 0 {
        if gpu_accessible {
            metal::memory::wrap(at, len);
        } else {
            metal::memory::defer_wrap(at, len);
        }
    }
}

/// Try to leave a new graphics reservation unwired until the native Metal
/// backend needs it. The caller keeps the host virtual allocation committed.
#[cfg(windows)]
pub fn defer_large_graphics_commit(at: usize, len: usize) -> bool {
    metal::on() && at != 0 && metal::memory::defer_large_graphics(at, len)
}

/// Unwraps title memory `[at, at + len)` before it is freed or unmapped under Metal.
#[cfg(windows)]
pub fn metal_memory_unmapping(at: usize, len: usize) {
    if metal::on() && at != 0 {
        metal::memory::unwrap(at, len);
    }
}

/// Defers the GPU wait when unmapping an XMem view backed by a `MetalPhysicalHeap`.
#[cfg(windows)]
pub fn metal_memory_unmapping_physical(at: usize, len: usize) -> Option<u64> {
    if metal::on() && at != 0 {
        metal::memory::unwrap_deferred(at, len)
    } else {
        None
    }
}

/// Batched version of [`metal_memory_unmapping_physical`] for multi-view unmaps.
#[cfg(windows)]
pub fn metal_memory_unmapping_physical_batch(ranges: &[(usize, usize)]) -> Option<u64> {
    if metal::on() && !ranges.is_empty() {
        metal::memory::unwrap_deferred_batch(ranges)
    } else {
        None
    }
}

/// Waits until the Metal GPU has finished `serial` (no-op when Metal is off).
#[cfg(windows)]
pub fn metal_wait_serial(serial: u64) {
    if metal::on() && serial != 0 {
        metal::memory::wait_for_serial(serial);
    }
}
// mac: stage 2's counts.
#[cfg(windows)]
pub use physical_runs::{
    counting as physical_counts, mapped_in as physical_mapped_in,
    pages_changed as physical_pages_changed, reserved as physical_reserved,
    section as physical_section, shown_changed as physical_shown_changed,
    shown_delta as physical_shown_delta, tally_call as physical_tally_call,
    view_remap_retried as physical_view_remap_retried,
};
// mac: stage 2's GPU side.
#[cfg(windows)]
pub use alias_physical::{
    flush_now as alias_physical_flush_now, mapped as alias_physical_mapped,
    reserved as alias_physical_reserved, tile_at as alias_physical_tile_at,
    unmapped as alias_physical_unmapped,
};
#[cfg(windows)]
pub use physical_runs::gpu_mode as physical_gpu_mode;
// mac: `MACBOX_MEMORY_KINDS`.
pub use memory_kinds::{on as memory_kinds, region as memory_kind_region};
#[cfg(windows)]
pub use watch::{
    Writing as KernelWrite, fault_tracking, rosetta, stores_need_patching, title_memory_aliased,
    title_memory_aliased_many, title_memory_remapped, title_memory_written_pages,
    writing as kernel_will_write,
};

/// [`shader_cache::under_wine`], asked once: it looks `wine_get_version` up
/// in ntdll, which takes Wine's loader lock, and draws ask it per descriptor,
/// barrier and heap write. Not in `shader_cache`, whose bytes key the
/// translation caches.
#[cfg(windows)]
pub(crate) fn under_wine() -> bool {
    static WINE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WINE.get_or_init(shader_cache::under_wine)
}

/// A whole file, read without asking for its size or other metadata.
/// `std::fs::read` and `read_to_end` call `File::metadata`, which Wine
/// answers with `NtQueryVolumeInformationFile`: an ioctl to its mount
/// manager whose completion runs as a system APC inside Wine's virtual
/// memory lock. Under Rosetta a thread was paused there by SIGUSR1 with
/// the lock held, and every other thread then waited on it for good .
/// The shader cache read files this way on the pipeline workers.
pub fn read_file(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut out = Vec::new();
    let mut chunk = vec![0u8; 1 << 16];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => return Ok(out),
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

#[cfg(windows)]
pub use gdk_pipeline::make_dir;

#[cfg(test)]
mod read_file_tests {
    #[test]
    fn whole_files_come_back_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        for len in [0usize, 1, 65_535, 65_536, 65_537, 300_000] {
            let path = dir.path().join(format!("f{len}"));
            let data: Vec<u8> = (0..len).map(|i| (i * 7) as u8).collect();
            std::fs::write(&path, &data).unwrap();
            assert_eq!(super::read_file(&path).unwrap(), data, "{len} bytes");
        }
        assert!(super::read_file(&dir.path().join("missing")).is_err());
    }
}
