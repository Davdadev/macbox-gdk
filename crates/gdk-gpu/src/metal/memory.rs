//! mac: title memory as Metal buffers, with no copy (`MACBOX_GPU=metal`).
//!
//! Each committed range of GPU-visible title memory is wrapped once as a
//! shared, untracked Metal buffer over the same pages
//! (`newBufferWithBytesNoCopy`), and stays resident. Metal refuses a wrap
//! over pages that are not committed (Wine maps them with no access), so a
//! wrap covers one commit: the title's `XMemVirtualAlloc` commits, our own
//! allocations the GPU reads, and mapped physical-page views. A wrap goes
//! before its memory is released or unmapped.
//!
//! The GPU address of title address `va` is its wrap's GPU address plus its
//! offset there ([`translate`]); a range that runs past its wrap's end has
//! no single GPU address, and is counted ([`crossings`]). Shaders that read
//! memory at addresses they compute find its wrap through the page table
//! (`super::pages`), which wraps enter as they come and go.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::Instant;

use crate::reap_work;
use super::Handle;

/// One wrapped range.
#[derive(Debug)]
pub(crate) struct Wrap {
    pub(crate) len: usize,
    pub(crate) handle: Handle,
    /// Byte offset of this wrap's start within `handle` (0 for standalone
    /// wraps, non-zero for mapped views backed by a physical-section buffer).
    pub(crate) base_offset: usize,
    pub(crate) gpu: u64,
    /// Its id in the page tables (none: they had no room).
    pub(crate) id: Option<u32>,
    /// Unique wrap instance id (used by `descriptor::metal::USES` and `TYPED`
    /// so unmapping one mapped view of a shared section invalidates only that
    /// view's heap slots and typed views).
    pub(crate) wrap_id: u64,
    /// True if this wrap owns `handle` and must bury it on unwrap; false for
    /// views/virtual spans sharing a `PhysicalHeap` backing buffer.
    pub(crate) owned: bool,
    /// True once `translate` or `span` handed out this wrap to GPU work.
    pub(crate) touched: AtomicBool,
    /// Frame when this wrap or span was last returned to GPU work (for cold span eviction).
    pub(crate) last_used: AtomicU64,
}

/// Monotonic unique id for every wrap and span instance.
static NEXT_WRAP_ID: AtomicU64 = AtomicU64::new(1);

fn next_wrap_id() -> u64 {
    NEXT_WRAP_ID.fetch_add(1, Ordering::Relaxed)
}

/// Wraps by their start.
static WRAPS: RwLock<BTreeMap<usize, Wrap>> = RwLock::new(BTreeMap::new());

/// Large, newly reserved and committed graphics allocations awaiting their
/// first Metal consumer. Modify under WRAPS.write so promotion, replacement
/// and guest unmapping cannot race a native wrap of the same committed pages.
static DEFERRED_GRAPHICS: RwLock<BTreeMap<usize, usize>> = RwLock::new(BTreeMap::new());
static DEFERRED_GRAPHICS_COUNT: AtomicU64 = AtomicU64::new(0);
const DEFER_GRAPHICS_MIN: usize = 128 << 20;
const TITLE_PAGE: usize = 1 << 16;

fn graphics_overlaps(
    ranges: &BTreeMap<usize, usize>, at: usize, len: usize,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    let end = at.saturating_add(len.max(1));
    let start = ranges
        .range(..at)
        .next_back()
        .filter(|&(&base, &bytes)| base.saturating_add(bytes) > at)
        .map_or(at, |(&base, _)| base);
    ranges.range(start..end).map(|(&base, &bytes)| (base, bytes))
}

fn graphics_pending_overlaps(at: usize, len: usize) -> bool {
    DEFERRED_GRAPHICS_COUNT.load(Ordering::Acquire) != 0
        && graphics_overlaps(&DEFERRED_GRAPHICS.read().unwrap_or_else(|e| e.into_inner()), at, len)
            .next()
            .is_some()
}

/// Try to leave a newly committed graphics range on the CPU until it is
/// translated or named in a GPU page table. Its Windows allocation is live
/// throughout. Only whole, aligned allocations take this path.
pub(crate) fn defer_large_graphics(at: usize, len: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if len < DEFER_GRAPHICS_MIN
        || !at.is_multiple_of(TITLE_PAGE)
        || !len.is_multiple_of(TITLE_PAGE)
        || at.checked_add(len).is_none()
        || !*ON.get_or_init(|| std::env::var("MACBOX_METAL_LAZY_GRAPHICS_WRAPS").as_deref() == Ok("1"))
    {
        return false;
    }
    register_graphics_wrap(at, len)
}

fn register_graphics_wrap(at: usize, len: usize) -> bool {
    let map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
    let mut pending = DEFERRED_GRAPHICS.write().unwrap_or_else(|e| e.into_inner());
    if has_overlap(&map, at, len)
        || graphics_overlaps(&pending, at, len).next().is_some()
        || super::pages::named_bytes(at as u64, len as u64) != 0
    {
        return false;
    }
    pending.insert(at, len);
    DEFERRED_GRAPHICS_COUNT.store(pending.len() as u64, Ordering::Release);
    drop(pending);
    drop(map);
    tracing::info!(bytes = len, "Metal graphics wrap deferred");
    true
}

/// Promote any deferred commit intersecting a GPU access. Recheck under the
/// wrap lock after the pending-map fast check. On refusal, leave the commit
/// pending for a later attempt. The existing wrapping path keeps contiguous
/// buffers, page ids and descriptor wakeups identical to an eager commit.
#[track_caller]
pub(super) fn ensure_graphics_wrapped(at: u64, len: u64) {
    let (at, len) = (at as usize, len as usize);
    if at == 0 || len == 0 || !graphics_pending_overlaps(at, len) {
        return;
    }
    let Some(m) = super::metal() else { return };
    let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
    let mut pending = DEFERRED_GRAPHICS.write().unwrap_or_else(|e| e.into_inner());
    let incoming: Vec<_> = graphics_overlaps(&pending, at, len).collect();
    let mut ready = Vec::new();
    for (base, bytes) in incoming {
        if insert_owned_wrap(m, &mut map, base, bytes) {
            pending.remove(&base);
            ready.push((base, bytes));
        }
    }
    DEFERRED_GRAPHICS_COUNT.store(pending.len() as u64, Ordering::Release);
    drop(pending);
    drop(map);
    for (base, bytes) in ready {
        crate::descriptor::metal::wraps_arrived(base as u64, bytes as u64);
        tracing::info!(bytes, "Metal deferred graphics wrap promoted");
    }
}

fn fully_covers_graphics_commit(base: usize, bytes: usize, at: usize, len: usize) -> bool {
    if len == 0 {
        at == base
    } else {
        at <= base && at.saturating_add(len) >= base.saturating_add(bytes)
    }
}

/// Re-enter the normal eager lifecycle if a pending allocation is partially
/// replaced or decommitted. A whole release can discard the pending record
/// directly. This runs before the wrap is removed and before host unmapping.
fn prepare_graphics_change(
    m: &super::Metal, map: &mut BTreeMap<usize, Wrap>, at: usize, len: usize,
) {
    if DEFERRED_GRAPHICS_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut pending = DEFERRED_GRAPHICS.write().unwrap_or_else(|e| e.into_inner());
    let affected: Vec<_> = graphics_overlaps(&pending, at, len).collect();
    for (base, bytes) in affected {
        if !fully_covers_graphics_commit(base, bytes, at, len) {
            insert_owned_wrap(m, map, base, bytes);
        }
        pending.remove(&base);
    }
    DEFERRED_GRAPHICS_COUNT.store(pending.len() as u64, Ordering::Release);
}

/// CPU-only committed title ranges (`flags & 3 == 1` or `PAGE_GRAPHICS_NOACCESS`)
/// held back from eager `newBufferWithBytesNoCopy` wiring until GPU work actually
/// touches them (`MACBOX_METAL_LAZY_CPU_WRAPS=1`, default on). Each entry stores
/// `(len, mlocked)`.
static DEFERRED_WRAPS: RwLock<BTreeMap<usize, (usize, bool)>> = RwLock::new(BTreeMap::new());
static DEFERRED_COUNT: AtomicU64 = AtomicU64::new(0);
static DEFERRED_PROMOTED: AtomicU64 = AtomicU64::new(0);

fn lazy_cpu_wraps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("MACBOX_METAL_LAZY_CPU_WRAPS")
            .is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false"));
        if on {
            tracing::info!("MACBOX_METAL_LAZY_CPU_WRAPS=1: deferring Metal wiring of CPU-only XMem commits until GPU access");
        }
        on
    })
}

fn mlock_xmem() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MACBOX_MLOCK_XMEM")
            .is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"));
        if on {
            tracing::info!(
                "MACBOX_MLOCK_XMEM=1: wiring deferred CPU-only XMem commits with mlock (headroom-capped)"
            );
        }
        on
    })
}

fn remove_deferred_in(map: &mut BTreeMap<usize, (usize, bool)>, at: usize, len: usize) -> Vec<(usize, usize)> {
    let end = at.saturating_add(len.max(1));
    let mut keys = Vec::new();
    if let Some((&s, &(l, _))) = map.range(..at).next_back()
        && s.saturating_add(l) > at
    {
        keys.push(s);
    }
    for (&s, _) in map.range(at..end) {
        keys.push(s);
    }
    let mut to_unlock = Vec::new();
    for k in keys {
        if let Some((l, true)) = map.remove(&k) {
            to_unlock.push((k, l));
        }
    }
    DEFERRED_COUNT.store(map.len() as u64, Ordering::Relaxed);
    to_unlock
}

fn take_deferred_covering(va: usize) -> Option<(usize, usize, bool)> {
    if DEFERRED_COUNT.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let mut map = DEFERRED_WRAPS.write().unwrap_or_else(|e| e.into_inner());
    let (&s, &(l, locked)) = map.range(..=va).next_back()?;
    if va < s.saturating_add(l) {
        map.remove(&s);
        DEFERRED_COUNT.store(map.len() as u64, Ordering::Relaxed);
        Some((s, l, locked))
    } else {
        None
    }
}

/// Records a CPU-only committed range `[at, at + len)` without wiring it into
/// Metal unless GPU work actually translates an address inside it. When
/// `MACBOX_MLOCK_XMEM=1`, pins the range in wired physical RAM via `mlock`
/// (subject to the bridge's host headroom cap) so macOS cannot compress or
/// swap it.
#[track_caller]
pub(crate) fn defer_wrap(at: usize, len: usize) {
    let Some(m) = super::metal() else {
        return;
    };
    if len == 0 {
        return;
    }
    if !lazy_cpu_wraps() || graphics_pending_overlaps(at, len) {
        wrap(at, len);
        return;
    }
    let to_unlock = {
        let mut map = DEFERRED_WRAPS.write().unwrap_or_else(|e| e.into_inner());
        let removed = remove_deferred_in(&mut map, at, len);
        map.insert(at, (len, false));
        DEFERRED_COUNT.store(map.len() as u64, Ordering::Relaxed);
        removed
    };
    for (s, l) in to_unlock {
        m.munlock_range(s, l);
    }
    if mlock_xmem() && m.mlock_range(at, len) {
        let still_present = {
            let mut map = DEFERRED_WRAPS.write().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = map.get_mut(&at)
                && entry.0 == len
            {
                entry.1 = true;
                true
            } else {
                false
            }
        };
        if !still_present {
            m.munlock_range(at, len);
        }
    }
}
/// Ranges asked for that ran past their wrap, and lookups that found none.
static CROSSINGS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
/// Bytes wrapped now, wraps Metal refused, and wrap-addition epoch (for
/// descriptor heaps to retry forgotten slots only after new memory arrives).
static WRAPPED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static WRAP_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Incremented whenever any touched wrap or span is removed/replaced; paired
/// with [`REMOVED_RING`] so `queue::pump` skips `stream.resolved` unless one
/// of the segment's own `wrap_id`s was removed.
static UNMAP_EPOCH: AtomicU64 = AtomicU64::new(1);
/// Incremented whenever a new wrap lands immediately adjacent to a touched wrap
/// (only segments with a clipped root view or miss care).
static GROW_EPOCH: AtomicU64 = AtomicU64::new(1);

const REMOVED_RING_LEN: usize = 8192;

struct RemovedRing {
    epoch: u64,
    entries: [(u64, u64); REMOVED_RING_LEN],
}

static REMOVED_RING: RwLock<RemovedRing> = RwLock::new(RemovedRing {
    epoch: 1,
    entries: [(0, 0); REMOVED_RING_LEN],
});

struct GrowRing {
    epoch: u64,
    entries: [(u64, usize); REMOVED_RING_LEN],
}

static GROW_RING: RwLock<GrowRing> = RwLock::new(GrowRing {
    epoch: 1,
    entries: [(0, 0); REMOVED_RING_LEN],
});

fn note_grown_wrap(at: usize) {
    let mut ring = GROW_RING.write().unwrap_or_else(|e| e.into_inner());
    ring.epoch = ring.epoch.wrapping_add(1);
    let slot = (ring.epoch as usize) & (REMOVED_RING_LEN - 1);
    ring.entries[slot] = (ring.epoch, at);
    GROW_EPOCH.store(ring.epoch, Ordering::Release);
}

fn note_removed_wraps(wrap_ids: &[u64]) {
    if wrap_ids.is_empty() {
        return;
    }
    let mut ring = REMOVED_RING.write().unwrap_or_else(|e| e.into_inner());
    for &wid in wrap_ids {
        ring.epoch = ring.epoch.wrapping_add(1);
        let slot = (ring.epoch as usize) & (REMOVED_RING_LEN - 1);
        ring.entries[slot] = (ring.epoch, wid);
    }
    UNMAP_EPOCH.store(ring.epoch, Ordering::Release);
}

/// Incremented each time a new wrap is added.
pub(crate) fn wrap_epoch() -> u64 {
    WRAP_EPOCH.load(Ordering::Acquire)
}

/// Current `(unmap_epoch, grow_epoch)` snapshot for segment validation and
/// recording caches.
pub(crate) fn epochs() -> (u64, u64) {
    (UNMAP_EPOCH.load(Ordering::Acquire), GROW_EPOCH.load(Ordering::Acquire))
}

/// Returns `true` if every wrap/span recorded in `pins` at `(unmap_epoch,
/// grow_epoch)` is still valid and unchanged so `queue::pump` can skip
/// re-resolving the segment's stream.
pub(crate) fn segment_valid(pins: &Pins, unmap_epoch: u64, grow_epoch: u64) -> bool {
    if unmap_epoch == 0 || pins.had_miss {
        return false;
    }
    if !pins.short_root_ends.is_empty() {
        let cur_grow = GROW_EPOCH.load(Ordering::Acquire);
        if cur_grow != grow_epoch {
            if cur_grow.saturating_sub(grow_epoch) > REMOVED_RING_LEN as u64 {
                return false;
            }
            let ring = GROW_RING.read().unwrap_or_else(|e| e.into_inner());
            if ring.epoch.saturating_sub(grow_epoch) > REMOVED_RING_LEN as u64 {
                return false;
            }
            for e in (grow_epoch + 1)..=ring.epoch {
                let (ep, at) = ring.entries[(e as usize) & (REMOVED_RING_LEN - 1)];
                if ep != e || pins.short_root_ends.contains(&at) {
                    return false;
                }
            }
        }
    }
    let cur = UNMAP_EPOCH.load(Ordering::Acquire);
    if cur == unmap_epoch {
        return true;
    }
    if cur.saturating_sub(unmap_epoch) > REMOVED_RING_LEN as u64 {
        return false;
    }
    let ring = REMOVED_RING.read().unwrap_or_else(|e| e.into_inner());
    if ring.epoch.saturating_sub(unmap_epoch) > REMOVED_RING_LEN as u64 {
        return false;
    }
    for e in (unmap_epoch + 1)..=ring.epoch {
        let (ep, wid) = ring.entries[(e as usize) & (REMOVED_RING_LEN - 1)];
        if ep != e || pins.wrap_ids.contains(&wid) {
            return false;
        }
    }
    true
}

/// Where `va` is: its wrap's handle, its offset in that buffer (`offset`), its
/// offset from the wrap's start (`wrap_offset`, matching `pages::Table` pairs),
/// its GPU address, and the bytes left in the wrap from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub(crate) handle: Handle,
    pub(crate) offset: u64,
    pub(crate) wrap_offset: u64,
    pub(crate) gpu: u64,
    pub(crate) left: usize,
    /// The wrap's page-table id (`super::pages`).
    pub(crate) id: Option<u32>,
    /// Unique instance id of the wrap or span that produced this place.
    pub(crate) wrap_id: u64,
}

#[inline]
fn touch_used(w: &Wrap) {
    let f = crate::frame::current();
    if w.last_used.load(Ordering::Relaxed) != f {
        w.last_used.store(f, Ordering::Relaxed);
    }
}

fn place_in(start: usize, w: &Wrap, va: usize) -> Place {
    let offset = va - start;
    if !w.touched.load(Ordering::Relaxed) {
        w.touched.store(true, Ordering::Release);
    }
    touch_used(w);
    Place {
        handle: w.handle,
        offset: (w.base_offset + offset) as u64,
        wrap_offset: offset as u64,
        gpu: w.gpu + offset as u64,
        left: w.len - offset,
        id: w.id,
        wrap_id: w.wrap_id,
    }
}

fn find(map: &BTreeMap<usize, Wrap>, va: usize) -> Option<Place> {
    let (&start, w) = map.range(..=va).next_back()?;
    (va - start < w.len).then(|| place_in(start, w, va))
}

/// Returns the exclusive end address of the live wrap containing `at`, if any.
/// Used by descriptor-heap sync to avoid per-page `VirtualQuery` syscalls when
/// write-watch page protections split an `XMemVirtualAlloc` region into 64 KiB
/// fragments.
pub(crate) fn wrapped_run_end(at: usize) -> Option<usize> {
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let (&start, w) = map.range(..=at).next_back()?;
    let end = start.saturating_add(w.len);
    (at < end).then_some(end)
}

/// A live wrap near an address no wrap holds: its start, its length, and the
/// gap in bytes between it and that address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Neighbour {
    pub(crate) base: usize,
    pub(crate) len: usize,
    pub(crate) distance: usize,
}

/// The nearest live wraps wholly below and wholly above `va` (diagnostics for
/// views refused outside any wrap).
pub(crate) fn wrap_neighbours(va: usize) -> (Option<Neighbour>, Option<Neighbour>) {
    neighbours_in(&WRAPS.read().unwrap_or_else(|e| e.into_inner()), va)
}

fn neighbours_in(map: &BTreeMap<usize, Wrap>, va: usize) -> (Option<Neighbour>, Option<Neighbour>) {
    let below = map.range(..=va).next_back().map(|(&base, w)| Neighbour {
        base,
        len: w.len,
        distance: va.saturating_sub(base.saturating_add(w.len)),
    });
    let above = va
        .checked_add(1)
        .and_then(|next| map.range(next..).next())
        .map(|(&base, w)| Neighbour { base, len: w.len, distance: base - va });
    (below, above)
}

/// Where title address `va` (`len` bytes from it) is now, for a recorded
/// command submitted again (`stream::Stream::resolved`): its buffer, the
/// offset in it, the GPU address, and its page-table id; memory no wrap
/// holds, our scratch. Pins the wrap if called inside [`collecting`].
pub(crate) fn resolve(va: u64, len: u64) -> (super::Handle, u64, u64, u64, Option<u32>) {
    match translate(va, len) {
        Some(p) => (p.handle, p.offset, p.wrap_offset, p.gpu, p.id),
        None => super::pages::scratch().map_or((0, 0, 0, 0, None), |(handle, gpu)| (handle, 0, 0, gpu, None)),
    }
}

/// Resolves a root SRV/UAV read through a heap pair slot (`ROOT_SRV_VIEW` /
/// `ROOT_UAV_VIEW` / `ROOT_VIEW_OFFSET`), spanning contiguous mapped wraps so
/// shaders reading past a single 64 KiB physical-page view stay in bounds.
pub(crate) fn resolve_root_view(va: u64) -> (super::Handle, u64, u64, u64, Option<u32>) {
    match translate_root_view(va) {
        Some(p) => (p.handle, p.offset, p.wrap_offset, p.gpu, p.id),
        None => super::pages::scratch().map_or((0, 0, 0, 0, None), |(handle, gpu)| (handle, 0, 0, gpu, None)),
    }
}

/// Translates `va` for a root SRV/UAV bound through a descriptor-heap pair:
/// if adjacent mapped wraps continue past `va`'s wrap (e.g. 64 KiB XMem
/// physical-page views of a larger vertex/compute buffer), spans the
/// contiguous mapped run (up to the enclosing title buffer or a 16–32 MiB
/// aligned window, stopping at any unmapped gap) and ensures the span has a
/// heap pair slot (`Place::id`).
pub(crate) fn translate_root_view(va: u64) -> Option<Place> {
    const CHUNK: u64 = 16 << 20;
    const MAX_BUF: u64 = 32 << 20;
    let buf = crate::shadow::buffer_holding(va, 1);
    let (lo_limit, hi_limit) = match buf {
        Some((start, len)) if len <= MAX_BUF => (start as usize, start.saturating_add(len) as usize),
        Some((start, len)) => {
            let end = start.saturating_add(len);
            let lo = (va & !(CHUNK - 1)).max(start);
            let hi = lo.saturating_add(2 * CHUNK).min(end);
            (lo as usize, hi as usize)
        }
        None => {
            let lo = va & !(CHUNK - 1);
            (lo as usize, lo.saturating_add(2 * CHUNK) as usize)
        }
    };
    ensure_graphics_wrapped(va, (hi_limit as u64).saturating_sub(va).max(1));
    let va_u = va as usize;
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let (&first, w) = match map.range(..=va_u).next_back() {
        Some((s, w)) if va_u - *s < w.len => (s, w),
        _ => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            note_miss();
            return None;
        }
    };
    let first_end = first + w.len;
    // Fast path: this single wrap already reaches `hi_limit`, or no adjacent
    // wrap follows it. Use its existing wrap + page-table pair directly.
    let (found, short_root_end) = if first_end >= hi_limit || !map.contains_key(&first_end) {
        (Some(place_in(first, w, va_u)), (first_end < hi_limit).then_some(first_end))
    } else {
        // Fast path for multi-wrap root views: if an existing span with a pair
        // id already covers `va` and reaches `hi_limit` (or ends at a gap),
        // use it directly without walking hundreds of 64 KiB wraps.
        let fast_span = {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
            let lowest = va_u.saturating_sub(max_len);
            spans
                .range((lowest, 0)..=(va_u, usize::MAX))
                .rev()
                .find(|&(&(s, l), w)| {
                    s + l > va_u && w.id.is_some() && (s + l >= hi_limit || !map.contains_key(&(s + l)))
                })
                .map(|(&(s, l), w)| {
                    touch_used(w);
                    let offset = va_u - s;
                    (
                        Place {
                            handle: w.handle,
                            offset: (w.base_offset + offset) as u64,
                            wrap_offset: offset as u64,
                            gpu: w.gpu + offset as u64,
                            left: w.len - offset,
                            id: w.id,
                            wrap_id: w.wrap_id,
                        },
                        (s + l < hi_limit).then_some(s + l),
                    )
                })
        };
        if let Some((p, short_end)) = fast_span {
            (Some(p), short_end)
        } else {
            // Walk forward over contiguous mapped wraps up to `hi_limit`, stopping
            // cleanly at the first unmapped gap rather than failing.
            let mut run_end = first_end;
            while run_end < hi_limit {
                let Some(next) = map.get(&run_end) else { break };
                run_end += next.len;
            }
            let short_end = (run_end < hi_limit).then_some(run_end);
            (span_for_root_view(&map, va_u, first, run_end, lo_limit).or_else(|| Some(place_in(first, w, va_u))), short_end)
        }
    };
    if let Some(end) = short_root_end {
        note_short_root(end);
    }
    if let Some(p) = found {
        collect(p.handle, p.wrap_id);
    }
    found
}

/// Finds or builds a span covering `[va, run_end)` with an allocated heap pair
/// id, extending backward to contiguous wraps down to `lo_limit` so all root
/// views in the same chunk share one span. When the required run crosses
/// physical-heap sections (`!same_section` on `!owned` slices), coalesces
/// across an aligned 8 MiB chunk so adjacent buffers share one `MTLBuffer`.
/// Under `WRAPS`' read lock (`map`).
fn span_for_root_view(map: &BTreeMap<usize, Wrap>, va: usize, first: usize, run_end: usize, lo_limit: usize) -> Option<Place> {
    const ROOT_COALESCE: usize = 8 << 20;
    let place_of = |start: usize, w: &Wrap| {
        touch_used(w);
        let offset = va - start;
        Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.id,
            wrap_id: w.wrap_id,
        }
    };
    let find_key = |spans: &BTreeMap<(usize, usize), Wrap>, end: usize| -> Option<(usize, usize)> {
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        if end.saturating_sub(va) > max_len {
            return None;
        }
        let lowest = end.saturating_sub(max_len);
        spans.range((lowest, 0)..=(va, usize::MAX)).rev().find(|&(&(s, l), _)| s + l >= end).map(|(&k, _)| k)
    };
    // Read fast path: existing span already covers `[va, run_end)`.
    let need_pair_upgrade = {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, run_end) {
            let w = &spans[&key];
            if w.id.is_some() {
                return Some(place_of(key.0, w));
            }
            true
        } else {
            false
        }
    };
    if need_pair_upgrade {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, run_end) {
            let w = spans.get_mut(&key).unwrap();
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            return Some(place_of(key.0, w));
        }
    }
    // Extend backward to contiguous wraps down to `lo_limit` so nearby meshes
    // share one span.
    let mut run_start = first;
    while run_start > lo_limit {
        let Some((&prev_start, prev)) = map.range(..run_start).next_back() else { break };
        if prev_start + prev.len != run_start || prev_start < lo_limit {
            break;
        }
        run_start = prev_start;
    }
    let first_wrap = map.get(&run_start)?;
    if !first_wrap.touched.load(Ordering::Relaxed) {
        first_wrap.touched.store(true, Ordering::Release);
    }
    let (first_handle, first_base, first_gpu) = (first_wrap.handle, first_wrap.base_offset, first_wrap.gpu);
    let mut same_section = true;
    let mut all_slices = !first_wrap.owned;
    let mut next_base = first_base + first_wrap.len;
    let mut cur = run_start + first_wrap.len;
    while cur < run_end {
        let Some(next) = map.get(&cur) else { break };
        if !next.touched.load(Ordering::Relaxed) {
            next.touched.store(true, Ordering::Release);
        }
        if next.owned {
            all_slices = false;
        }
        if next.handle != first_handle || next.base_offset != next_base {
            same_section = false;
        }
        next_base = next.base_offset + next.len;
        cur += next.len;
    }
    let orig_start = run_start;
    let orig_end = cur;
    // If we already must make an owned `MTLBuffer` wrap across physical-page
    // slices, coalesce across the aligned 8 MiB chunk (stopping at gaps or
    // non-slice wraps) so adjacent buffers share one residency allocation.
    if !same_section && all_slices && cur.saturating_sub(run_start) < ROOT_COALESCE {
        let chunk_lo = run_start & !(ROOT_COALESCE - 1);
        let chunk_hi = chunk_lo.saturating_add(ROOT_COALESCE).max(cur);
        while run_start > chunk_lo {
            let Some((&prev_start, prev)) = map.range(..run_start).next_back() else { break };
            if prev.owned || prev_start + prev.len != run_start || prev_start < chunk_lo {
                break;
            }
            if !prev.touched.load(Ordering::Relaxed) {
                prev.touched.store(true, Ordering::Release);
            }
            run_start = prev_start;
        }
        while cur < chunk_hi {
            let Some(next) = map.get(&cur) else { break };
            if next.owned || cur.saturating_add(next.len) > chunk_hi {
                break;
            }
            if !next.touched.load(Ordering::Relaxed) {
                next.touched.store(true, Ordering::Release);
            }
            cur += next.len;
        }
    }
    let mut run_len = cur - run_start;
    if cur <= va {
        return None;
    }
    let now = crate::frame::current();
    let (mut wrap, new_handle) = if same_section {
        (
            Wrap {
                len: run_len,
                handle: first_handle,
                base_offset: first_base,
                gpu: first_gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: false,
                touched: AtomicBool::new(true),
                last_used: AtomicU64::new(now),
            },
            None,
        )
    } else {
        let m = super::metal()?;
        let made = match wrap_writable(m, run_start, run_len) {
            Some(made) => made,
            None if (run_start, cur) != (orig_start, orig_end) => {
                // Coalescing crossed an incompatible VM region boundary; fall
                // back to the exact un-extended range `[orig_start, orig_end)`.
                run_start = orig_start;
                cur = orig_end;
                run_len = cur - run_start;
                wrap_writable(m, run_start, run_len)?
            }
            None => return None,
        };
        (
            Wrap {
                len: run_len,
                handle: made.handle,
                base_offset: 0,
                gpu: made.gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: true,
                touched: AtomicBool::new(true),
                last_used: AtomicU64::new(now),
            },
            Some((m, made.handle)),
        )
    };
    let existing = {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(key) = find_key(&spans, cur) {
            let w = spans.get_mut(&key).unwrap();
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            Some(place_of(key.0, w))
        } else if let Some(w) = spans.get_mut(&(run_start, run_len)) {
            if w.id.is_none() {
                w.id = super::pages::add_pair(w.gpu, w.len as u64);
            }
            Some(place_of(run_start, w))
        } else {
            wrap.id = super::pages::add_pair(wrap.gpu, run_len as u64);
            SPAN_MAX.fetch_max(run_len as u64, Ordering::Relaxed);
            let p = place_of(run_start, &wrap);
            spans.insert((run_start, run_len), wrap);
            return Some(p);
        }
    };
    if let Some((m, handle)) = new_handle {
        m.release(handle);
    }
    existing
}

/// Selects spans eligible for background eviction:
/// 1. Any span strictly contained inside another span in `entries` once unused
///    for at least 4 frames (owned) or 30 frames (virtual).
/// 2. Cold owned spans unused for at least `min_age` frames when total
///    remaining owned spans exceed `owned_bytes_limit` or `owned_count_limit`.
fn select_evictable_spans(
    entries: &[(usize, usize, bool, u64)],
    frame: u64,
    min_age: u64,
    owned_bytes_limit: u64,
    owned_count_limit: usize,
    max_evict: usize,
) -> Vec<(usize, usize)> {
    if entries.is_empty() || max_evict == 0 {
        return Vec::new();
    }
    let mut sorted: Vec<(usize, usize, bool, u64)> = entries.to_vec();
    sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut live_owned: Vec<(u64, usize, usize)> = Vec::new();
    let mut owned_bytes = 0u64;
    let mut max_end = 0usize;
    for &(s, l, owned, last_used) in &sorted {
        let end = s.saturating_add(l);
        let age = frame.saturating_sub(last_used);
        if end <= max_end && age >= if owned { 4 } else { 30 } {
            if out.len() < max_evict {
                out.push((s, l));
                continue;
            }
        } else if end > max_end {
            max_end = end;
        }
        if owned {
            owned_bytes = owned_bytes.saturating_add(l as u64);
            live_owned.push((last_used, s, l));
        }
    }
    if out.len() < max_evict && (owned_bytes > owned_bytes_limit || live_owned.len() > owned_count_limit) {
        live_owned.sort_unstable_by_key(|&(lu, _, _)| lu);
        let mut rem_count = live_owned.len();
        for (lu, s, l) in live_owned {
            if out.len() >= max_evict || (owned_bytes <= owned_bytes_limit && rem_count <= owned_count_limit) {
                break;
            }
            if frame.saturating_sub(lu) >= min_age {
                out.push((s, l));
                owned_bytes = owned_bytes.saturating_sub(l as u64);
                rem_count -= 1;
            }
        }
    }
    out
}

/// Evicts subsumed and cold owned spans that have no live descriptor-heap uses,
/// keeping `MTLResidencySet` bounded during long streaming / driving sessions
/// without ever invalidating active descriptor slots. Filters out
/// descriptor-heap-pinned spans before applying `MAX_EVICT` so long-lived
/// `spans_buf` cannot head-of-line block eviction of cold `spans_root`.
fn evict_cold_spans(frame: u64) {
    const OWNED_BYTES_LIMIT: u64 = 16 << 20;
    const OWNED_COUNT_LIMIT: usize = 24;
    // Cap per-pass evictions so `BUILDING.write()` never stalls descriptor sync
    // or submission threads for tens of milliseconds during fast streaming.
    const MAX_EVICT: usize = 32;
    let pressure = super::texture::under_memory_pressure();
    let ws = super::working_set();
    let low_mem = ws > 0 && ws <= (12 << 30);
    let raw_snap: Vec<(usize, usize, bool, u64, u64)> = {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if spans.is_empty() {
            return;
        }
        spans
            .iter()
            .map(|(&(s, l), w)| (s, l, w.owned, w.last_used.load(Ordering::Relaxed), w.wrap_id))
            .collect()
    };
    let mut unpinned: Vec<(usize, usize, bool, u64)> = Vec::with_capacity(raw_snap.len());
    for (s, l, owned, lu, wid) in raw_snap {
        if !crate::descriptor::metal::has_live_uses(wid) {
            unpinned.push((s, l, owned, lu));
        }
    }
    let owned_cnt = unpinned.iter().filter(|x| x.2).count();
    let min_age = if low_mem || pressure {
        15
    } else if owned_cnt > 128 {
        30
    } else {
        60
    };
    let candidates = select_evictable_spans(
        &unpinned,
        frame,
        min_age,
        OWNED_BYTES_LIMIT,
        OWNED_COUNT_LIMIT,
        MAX_EVICT,
    );
    if candidates.is_empty() {
        return;
    }
    let mut retired: Vec<Wrap> = Vec::new();
    let mut ids: Vec<u32> = Vec::new();
    let mut views: Vec<std::sync::Arc<crate::descriptor::metal::TypedView>> = Vec::new();
    let mut removed_wrap_ids: Vec<u64> = Vec::new();
    {
        // Lock order: `BUILDING.write` -> `SPANS.write` -> `descriptor::metal`.
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        for key in candidates {
            let Some(w) = spans.get(&key) else { continue };
            let req_age = if w.owned { 4 } else { 30 };
            if frame.saturating_sub(w.last_used.load(Ordering::Relaxed)) < req_age {
                continue;
            }
            if crate::descriptor::metal::has_live_uses(w.wrap_id) {
                continue;
            }
            if let Some(w) = spans.remove(&key) {
                views.extend(crate::descriptor::metal::wrap_gone(w.wrap_id));
                if let Some(id) = w.id {
                    ids.push(id);
                }
                removed_wrap_ids.push(w.wrap_id);
                if w.owned {
                    retired.push(w);
                }
            }
        }
        if !retired.is_empty() || !ids.is_empty() {
            let new_max = spans.keys().map(|&(_, l)| l as u64).max().unwrap_or(0);
            SPAN_MAX.store(new_max, Ordering::Relaxed);
        }
    }
    note_removed_wraps(&removed_wrap_ids);
    drop(views);
    for w in &retired {
        bury_wrap(w);
    }
    if !ids.is_empty() {
        let token = super::queue::pending_token();
        if super::queue::token_finished(token) {
            let live: Vec<u32> = ids.into_iter().filter(|&id| super::pages::unmap_pair(id)).collect();
            super::pages::free_ids(&live);
        } else {
            DEFERRED_UNMAP_PAIRS.lock().unwrap_or_else(|e| e.into_inner()).push_back((token, ids));
        }
    }
}

/// Spans: one wrap over a run of adjacent wraps, made for ranges that cross
/// wraps (the title's GPU heaps are physical pages the runtime maps one
/// 64 KiB view at a time, each its own wrap, so a buffer there spans many;
/// Metal takes one wrap over adjacent mapped views). Keyed by `(start, len)`
/// so a longer span from the same start never orphans a shorter one;
/// released with the first of their wraps that goes. Changed under `WRAPS`'
/// lock.
static SPANS: RwLock<BTreeMap<(usize, usize), Wrap>> = RwLock::new(BTreeMap::new());
/// The longest span made: one starting further below an address cannot hold it.
static SPAN_MAX: AtomicU64 = AtomicU64::new(0);

const WRAP_CACHE_SETS: usize = 32;

#[derive(Clone, Copy, Default)]
struct CachedWrap {
    stamp: u64,
    start: u64,
    end: u64,
    base_offset: u64,
    base_gpu: u64,
    handle: Handle,
    id: Option<u32>,
    wrap_id: u64,
    is_single: bool,
}

impl CachedWrap {
    const EMPTY: Self = Self {
        stamp: 0,
        start: 0,
        end: 0,
        base_offset: 0,
        base_gpu: 0,
        handle: 0,
        id: None,
        wrap_id: 0,
        is_single: false,
    };

    #[inline]
    fn lookup(&self, stamp: u64, va: u64, end_need: u64) -> Option<(Place, bool)> {
        if self.stamp == stamp && va >= self.start && end_need <= self.end {
            let d = va - self.start;
            Some((
                Place {
                    handle: self.handle,
                    offset: self.base_offset + d,
                    wrap_offset: d,
                    gpu: self.base_gpu + d,
                    left: (self.end - va) as usize,
                    id: self.id,
                    wrap_id: self.wrap_id,
                },
                self.is_single,
            ))
        } else {
            None
        }
    }
}

struct WrapCache {
    active: u32,
    stamp: u64,
    mru: CachedWrap,
    sets: [[CachedWrap; 2]; WRAP_CACHE_SETS],
}

impl WrapCache {
    const fn new() -> Self {
        Self {
            active: 0,
            stamp: 0,
            mru: CachedWrap::EMPTY,
            sets: [[CachedWrap::EMPTY; 2]; WRAP_CACHE_SETS],
        }
    }
}

thread_local! {
    static WRAP_CACHE: std::cell::RefCell<WrapCache> = const { std::cell::RefCell::new(WrapCache::new()) };
}

/// Scoped guard activating the thread-local wrap translation cache (1-entry MRU
/// + 64-entry 2-way set-associative, generation-stamped).
/// Caller MUST hold `BUILDING.read` for the entire lifetime of this guard
/// (drop this guard before dropping `BUILDING.read`).
pub(crate) struct WrapCacheGuard;

impl WrapCacheGuard {
    pub(crate) fn enter() -> Self {
        WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            if c.active == 0 {
                c.stamp = c.stamp.wrapping_add(1);
                if c.stamp == 0 {
                    c.stamp = 1;
                    c.mru.stamp = 0;
                    for set in &mut c.sets {
                        set[0].stamp = 0;
                        set[1].stamp = 0;
                    }
                }
            }
            c.active += 1;
        });
        Self
    }
}

impl Drop for WrapCacheGuard {
    fn drop(&mut self) {
        WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            c.active = c.active.saturating_sub(1);
        });
    }
}

/// The place of `va`, if it is in a wrap; `len` bytes from it lie in one
/// wrap, or in a span made over the run of adjacent wraps holding them
/// (else counted in [`crossings`], and the place in the first wrap given).
/// When called inside [`collecting`], pins the returned wrap while holding
/// `WRAPS`' read lock so a concurrent `unwrap` cannot bury it first.
pub(crate) fn translate(va: u64, len: u64) -> Option<Place> {
    translate_checked(va, len).map(|(p, _)| p)
}

/// Like [`translate`], also reporting whether the returned `Place` is a single
/// contiguous wrap (safe to range-cache for smaller sub-ranges while
/// `unmap_epoch` is unchanged) rather than a multi-wrap span.
pub(crate) fn translate_checked(va: u64, len: u64) -> Option<(Place, bool)> {
    if va == 0 {
        MISSES.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if let Some((hit, is_single)) = WRAP_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.active == 0 {
            return None;
        }
        let end_need = va.checked_add(len.max(1))?;
        let stamp = c.stamp;
        if let Some(p) = c.mru.lookup(stamp, va, end_need) {
            return Some(p);
        }
        let set_idx = ((va >> 16) as usize) & (WRAP_CACHE_SETS - 1);
        if let Some(p) = c.sets[set_idx][0].lookup(stamp, va, end_need) {
            c.mru = c.sets[set_idx][0];
            return Some(p);
        }
        if let Some(p) = c.sets[set_idx][1].lookup(stamp, va, end_need) {
            let e = c.sets[set_idx][1];
            c.sets[set_idx][1] = c.sets[set_idx][0];
            c.sets[set_idx][0] = e;
            c.mru = e;
            return Some(p);
        }
        None
    }) {
        collect(hit.handle, hit.wrap_id);
        return Some((hit, is_single));
    }
    ensure_graphics_wrapped(va, len.max(1));
    let mut map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut place = find(&map, va as usize);
    // If the address lies in a deferred CPU-only commit, promote and wrap it on demand.
    if place.is_none() && DEFERRED_COUNT.load(Ordering::Relaxed) > 0 {
        drop(map);
        if let Some((ds, dl, locked)) = take_deferred_covering(va as usize) {
            DEFERRED_PROMOTED.fetch_add(1, Ordering::Relaxed);
            wrap(ds, dl);
            if locked && let Some(m) = super::metal() {
                m.munlock_range(ds, dl);
            }
        }
        map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        place = find(&map, va as usize);
    }
    let mut is_single = true;
    let found = match place {
        Some(p) if (p.left as u64) < len => match span(&map, va as usize, len as usize) {
            Some(span) => {
                is_single = false;
                Some(span)
            }
            None if DEFERRED_COUNT.load(Ordering::Relaxed) > 0 => {
                let next_va = (va as usize).saturating_add(p.left);
                drop(map);
                if let Some((ds, dl, locked)) = take_deferred_covering(next_va) {
                    DEFERRED_PROMOTED.fetch_add(1, Ordering::Relaxed);
                    wrap(ds, dl);
                    if locked && let Some(m) = super::metal() {
                        m.munlock_range(ds, dl);
                    }
                    map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
                    match span(&map, va as usize, len as usize) {
                        Some(span) => {
                            is_single = false;
                            Some(span)
                        }
                        None => {
                            CROSSINGS.fetch_add(1, Ordering::Relaxed);
                            note_miss();
                            find(&map, va as usize)
                        }
                    }
                } else {
                    CROSSINGS.fetch_add(1, Ordering::Relaxed);
                    note_miss();
                    place
                }
            }
            None => {
                CROSSINGS.fetch_add(1, Ordering::Relaxed);
                note_miss();
                place
            }
        },
        None => {
            MISSES.fetch_add(1, Ordering::Relaxed);
            note_miss();
            None
        }
        other => other,
    };
    if let Some(p) = found {
        collect(p.handle, p.wrap_id);
        if (p.left as u64) >= len && p.wrap_offset <= va && p.wrap_offset <= p.offset && p.wrap_offset <= p.gpu {
            WRAP_CACHE.with(|c| {
                let mut c = c.borrow_mut();
                if c.active > 0 {
                    let start = va - p.wrap_offset;
                    let end = va.saturating_add(p.left as u64);
                    let entry = CachedWrap {
                        stamp: c.stamp,
                        start,
                        end,
                        base_offset: p.offset - p.wrap_offset,
                        base_gpu: p.gpu - p.wrap_offset,
                        handle: p.handle,
                        id: p.id,
                        wrap_id: p.wrap_id,
                        is_single,
                    };
                    let set_idx = ((va >> 16) as usize) & (WRAP_CACHE_SETS - 1);
                    if c.sets[set_idx][0].stamp == c.stamp && c.sets[set_idx][0].start == start {
                        c.sets[set_idx][0] = entry;
                    } else {
                        c.sets[set_idx][1] = c.sets[set_idx][0];
                        c.sets[set_idx][0] = entry;
                    }
                    c.mru = entry;
                }
            });
        }
    }
    found.map(|p| (p, is_single))
}

/// A span holding `[va, va + len)`: one made already, else one made now
/// over the run of adjacent wraps from the one holding `va` (`None` where a
/// gap breaks the run, or Metal refuses it). Under `WRAPS`' lock (`map`).
fn span(map: &BTreeMap<usize, Wrap>, va: usize, len: usize) -> Option<Place> {
    let end = va.checked_add(len)?;
    let find_span = |spans: &BTreeMap<(usize, usize), Wrap>| -> Option<Place> {
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        if len > max_len {
            return None;
        }
        let lowest = end.saturating_sub(max_len);
        let (&(start, _), w) = spans.range((lowest, 0)..=(va, usize::MAX)).rev().find(|&(&(s, l), _)| s + l >= end)?;
        touch_used(w);
        let offset = va - start;
        Some(Place {
            handle: w.handle,
            offset: (w.base_offset + offset) as u64,
            wrap_offset: offset as u64,
            gpu: w.gpu + offset as u64,
            left: w.len - offset,
            id: w.id,
            wrap_id: w.wrap_id,
        })
    };
    {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = find_span(&spans) {
            return Some(p);
        }
    }
    // The run: wraps each starting where the last ended, up to `end`.
    let (&first, w) = map.range(..=va).next_back()?;
    if !w.touched.load(Ordering::Relaxed) {
        w.touched.store(true, Ordering::Release);
    }
    let first_handle = w.handle;
    let first_base = w.base_offset;
    let first_gpu = w.gpu;
    let mut same_section = true;
    let mut all_slices = !w.owned;
    let mut next_base = w.base_offset + w.len;
    let mut run_end = first + w.len;
    while run_end < end {
        match map.get(&run_end) {
            Some(next) => {
                if !next.touched.load(Ordering::Relaxed) {
                    next.touched.store(true, Ordering::Release);
                }
                if next.owned {
                    all_slices = false;
                }
                if next.handle != first_handle || next.base_offset != next_base {
                    same_section = false;
                }
                next_base = next.base_offset + next.len;
                run_end += next.len;
            }
            None => return None,
        }
    }
    let mut run_start = first;
    let orig_start = first;
    let orig_end = run_end;
    // When a range crosses physical-page sections (`!same_section` on `!owned`
    // slices), coalesce across an aligned 4 MiB chunk so adjacent buffers in
    // the same streaming heap share one `MTLBuffer` instead of creating one
    // residency allocation per small buffer.
    const BUF_COALESCE: usize = 4 << 20;
    if !same_section && all_slices && run_end.saturating_sub(run_start) < BUF_COALESCE {
        let chunk_lo = run_start & !(BUF_COALESCE - 1);
        let chunk_hi = chunk_lo.saturating_add(BUF_COALESCE).max(run_end);
        while run_start > chunk_lo {
            let Some((&prev_start, prev)) = map.range(..run_start).next_back() else { break };
            if prev.owned || prev_start + prev.len != run_start || prev_start < chunk_lo {
                break;
            }
            if !prev.touched.load(Ordering::Relaxed) {
                prev.touched.store(true, Ordering::Release);
            }
            run_start = prev_start;
        }
        while run_end < chunk_hi {
            let Some(next) = map.get(&run_end) else { break };
            if next.owned || run_end.saturating_add(next.len) > chunk_hi {
                break;
            }
            if !next.touched.load(Ordering::Relaxed) {
                next.touched.store(true, Ordering::Release);
            }
            run_end += next.len;
        }
    }
    let mut run_len = run_end - run_start;
    let now = crate::frame::current();
    // Fast path: all views in the run are consecutive slices of the same
    // physical-section MTLBuffer. Record a virtual span (zero Metal wrap, zero
    // residency churn) so unmapping any constituent view still invalidates
    // slots/typed views made from it.
    let (wrap, new_handle) = if same_section {
        (
            Wrap {
                len: run_len,
                handle: first_handle,
                base_offset: first_base,
                gpu: first_gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: false,
                touched: AtomicBool::new(true),
                last_used: AtomicU64::new(now),
            },
            None,
        )
    } else {
        let m = super::metal()?;
        let made = match wrap_writable(m, run_start, run_len) {
            Some(made) => made,
            None if (run_start, run_end) != (orig_start, orig_end) => {
                // Coalescing crossed an incompatible VM region boundary; fall
                // back to the exact un-extended range `[orig_start, orig_end)`.
                run_start = orig_start;
                run_end = orig_end;
                run_len = run_end - run_start;
                wrap_writable(m, run_start, run_len)?
            }
            None => return None,
        };
        (
            Wrap {
                len: run_len,
                handle: made.handle,
                base_offset: 0,
                gpu: made.gpu,
                id: None,
                wrap_id: next_wrap_id(),
                owned: true,
                touched: AtomicBool::new(true),
                last_used: AtomicU64::new(now),
            },
            Some((m, made.handle)),
        )
    };
    let (w_handle, w_base, w_gpu, w_len, w_wrap_id) = (wrap.handle, wrap.base_offset, wrap.gpu, wrap.len, wrap.wrap_id);
    let existing = {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = find_span(&spans) {
            Some(p)
        } else if let Some(w) = spans.get(&(run_start, run_len)) {
            touch_used(w);
            let offset = va - run_start;
            Some(Place {
                handle: w.handle,
                offset: (w.base_offset + offset) as u64,
                wrap_offset: offset as u64,
                gpu: w.gpu + offset as u64,
                left: w.len - offset,
                id: None,
                wrap_id: w.wrap_id,
            })
        } else {
            SPAN_MAX.fetch_max(run_len as u64, Ordering::Relaxed);
            spans.insert((run_start, run_len), wrap);
            None
        }
    };
    if let Some(p) = existing {
        // Another thread raced and inserted a covering span first; nobody
        // has seen `made.handle` yet, so release it immediately.
        if let Some((m, handle)) = new_handle {
            m.release(handle);
        }
        return Some(p);
    }
    let offset = va - run_start;
    Some(Place {
        handle: w_handle,
        offset: (w_base + offset) as u64,
        wrap_offset: offset as u64,
        gpu: w_gpu + offset as u64,
        left: w_len - offset,
        id: None,
        wrap_id: w_wrap_id,
    })
}

/// Returns true if any existing wrap in `map` overlaps `[at, at + len)`.
/// Wraps in `map` are disjoint, so only the last wrap starting before `at + len`
/// can overlap `[at, at + len)`.
fn has_overlap(map: &BTreeMap<usize, Wrap>, at: usize, len: usize) -> bool {
    let end = at.saturating_add(len);
    map.range(..end).next_back().is_some_and(|(&start, w)| start.saturating_add(w.len) > at)
}

/// Registers a mapped physical-page view `[at, at + len)` backed by slice
/// `base_offset..base_offset + len` of an already-resident shared Metal buffer
/// `handle` (`gpu` is the slice's GPU address). No `newBufferWithBytesNoCopy`
/// call and no residency-set mutation occur.
pub(crate) fn wrap_slice(at: usize, len: usize, handle: Handle, base_offset: usize, gpu: u64) {
    let Some(m) = super::metal() else { return };
    if len == 0 || handle == 0 {
        return;
    }
    // Fast path: pure non-overlapping insert does not release or modify any
    // existing wrap, so it never needs `BUILDING.write()` (avoiding stalling
    // descriptor-heap sync and `queue::pump` during streaming bursts).
    {
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        prepare_graphics_change(m, &mut map, at, len);
        if map
            .get(&at)
            .is_some_and(|w| w.len == len && w.handle == handle && w.base_offset == base_offset && w.gpu == gpu)
        {
            return;
        }
        if !has_overlap(&map, at, len) {
            let adj_touched = map.range(..at).next_back().is_some_and(|(&s, w)| s + w.len == at && w.touched.load(Ordering::Acquire))
                || map.get(&at.saturating_add(len)).is_some_and(|w| w.touched.load(Ordering::Acquire));
            let id = super::pages::added(at as u64, len as u64, gpu);
            map.insert(
                at,
                Wrap {
                    len,
                    handle,
                    base_offset,
                    gpu,
                    id,
                    wrap_id: next_wrap_id(),
                    owned: false,
                    touched: AtomicBool::new(false),
                    last_used: AtomicU64::new(crate::frame::current()),
                },
            );
            super::buffer_trace::mapped(handle, at, base_offset, len);
            WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
            WRAP_EPOCH.fetch_add(1, Ordering::Release);
            if adj_touched {
                note_grown_wrap(at);
            }
            drop(map);
            crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
            return;
        }
    }
    loop {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        prepare_graphics_change(m, &mut map, at, len);
        if map
            .get(&at)
            .is_some_and(|w| w.len == len && w.handle == handle && w.base_offset == base_offset && w.gpu == gpu)
        {
            return;
        }
        let removed = remove_in(&mut map, at, len);
        if !removed.is_empty() {
            drop(map);
            drop(_building);
            finish_removed(removed);
            continue;
        }
        let adj_touched = map.range(..at).next_back().is_some_and(|(&s, w)| s + w.len == at && w.touched.load(Ordering::Acquire))
            || map.get(&at.saturating_add(len)).is_some_and(|w| w.touched.load(Ordering::Acquire));
        let id = super::pages::added(at as u64, len as u64, gpu);
        map.insert(
            at,
            Wrap {
                len,
                handle,
                base_offset,
                gpu,
                id,
                wrap_id: next_wrap_id(),
                owned: false,
                touched: AtomicBool::new(false),
                last_used: AtomicU64::new(crate::frame::current()),
            },
        );
        super::buffer_trace::mapped(handle, at, base_offset, len);
        WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
        WRAP_EPOCH.fetch_add(1, Ordering::Release);
        if adj_touched {
            note_grown_wrap(at);
        }
        drop(map);
        drop(_building);
        crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
        return;
    }
}

/// Wraps `len` bytes of committed memory at `at` (page-aligned), unless a
/// wrap already starts there with that length. Ranges overlapping older
/// wraps replace them (the memory was released and committed again).
#[track_caller]
pub(crate) fn wrap(at: usize, len: usize) {
    let Some(m) = super::metal() else { return };
    if len == 0 {
        return;
    }
    // A non-overlapping commit need not take BUILDING.write.
    {
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        prepare_graphics_change(m, &mut map, at, len);
        if map.get(&at).is_some_and(|w| w.len == len) {
            return;
        }
        if !has_overlap(&map, at, len) {
            let wrapped = insert_owned_wrap(m, &mut map, at, len);
            drop(map);
            if wrapped {
                crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
            }
            return;
        }
    }
    loop {
        let building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        prepare_graphics_change(m, &mut map, at, len);
        if map.get(&at).is_some_and(|w| w.len == len) {
            return;
        }
        let removed = remove_in(&mut map, at, len);
        if !removed.is_empty() {
            drop(map);
            drop(building);
            finish_removed(removed);
            continue;
        }
        let wrapped = insert_owned_wrap(m, &mut map, at, len);
        drop(map);
        drop(building);
        if wrapped {
            crate::descriptor::metal::wraps_arrived(at as u64, len as u64);
        }
        return;
    }
}

#[track_caller]
fn insert_owned_wrap(m: &super::Metal, map: &mut BTreeMap<usize, Wrap>, at: usize, len: usize) -> bool {
    debug_assert!(!has_overlap(map, at, len));
    let Some(w) = wrap_writable(m, at, len) else {
        if REFUSED.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(at = format_args!("{at:#x}"), len, "metal: title memory could not be wrapped");
        }
        return false;
    };
    let adj_touched = map.range(..at).next_back().is_some_and(|(&s, prev)| s + prev.len == at && prev.touched.load(Ordering::Acquire))
        || map.get(&at.saturating_add(len)).is_some_and(|next| next.touched.load(Ordering::Acquire));
    let id = super::pages::added(at as u64, len as u64, w.gpu);
    map.insert(
        at,
        Wrap {
            len,
            handle: w.handle,
            base_offset: 0,
            gpu: w.gpu,
            id,
            wrap_id: next_wrap_id(),
            owned: true,
            touched: AtomicBool::new(false),
            last_used: AtomicU64::new(crate::frame::current()),
        },
    );
    WRAPPED.fetch_add(len as u64, Ordering::Relaxed);
    WRAP_EPOCH.fetch_add(1, Ordering::Release);
    if adj_touched {
        note_grown_wrap(at);
    }
    true
}

/// Releases every wrap that overlaps `[at, at + len)` (`len` 0: the wrap
/// starting at `at`). Before the memory is released or unmapped.
///
/// The GPU runs behind the title: work submitted before the title unmaps
/// memory may not have run yet, and it reaches the memory's physical pages
/// through the wrap, which the title may map elsewhere next for its own
/// data. So everything submitted runs first. On the D3D12 path such writes
/// land in copies of title memory instead.
/// Wraps `[at, at + len)` of title memory for the GPU with every page
/// temporarily writable so Metal maps the pages read-write in the GPU MMU
/// even when the write watch currently guards them read-only.
#[track_caller]
fn wrap_writable(m: &super::Metal, at: usize, len: usize) -> Option<super::Wrapped> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualProtect, VirtualQuery,
    };
    let end = at.saturating_add(len);
    let mut changed = Vec::new();
    let mut here = at;
    while here < end {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space.
        if unsafe { VirtualQuery(here as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let region_end = (info.BaseAddress as usize + info.RegionSize).min(end);
        if info.State == MEM_COMMIT && info.Protect != PAGE_READWRITE && info.Protect != PAGE_EXECUTE_READWRITE {
            let mut old = 0;
            // SAFETY: committed title memory, given its protection back below.
            if unsafe { VirtualProtect(here as *const _, region_end - here, PAGE_READWRITE, &mut old) } != 0 {
                changed.push((here, region_end - here, old));
            }
        }
        here = region_end.max(here + 1);
    }
    let made = m.wrap(at as *const u8, len);
    for (from, bytes, old) in changed {
        let mut was = 0;
        // SAFETY: as above.
        unsafe { VirtualProtect(from as *const _, bytes, old, &mut was) };
        // Any CPU write that landed while the page was temporarily read-write
        // did not fault into `watch`; mark trackers over the range dirty.
        crate::watch::notify_written(from, bytes);
    }
    made
}

/// Taken shared while a heap slot is built from title memory (the wrap
/// found, its texture buffer made or reused, the slot noted as made from
/// it: `descriptor::metal`), and exclusively before wraps are released, so
/// that a release cannot fall between those steps. One did: it left a slot
/// with a texture buffer whose buffer had left the residency set, and the
/// GPU faulted on it (deterministic per run, never alone in a test).
pub(crate) static BUILDING: RwLock<()> = RwLock::new(());

/// Metal objects over title memory that went (wraps, spans, their texture
/// buffers), with the frame they went in: lists the title recorded before
/// and submits after may still name them (copies, root views, vertex and
/// index buffers, indirect arguments take their GPU addresses when
/// recorded), so they are released only a few frames on, once the GPU has
/// run everything submitted by then.
static GRAVE: Mutex<VecDeque<(u64, Gone)>> = Mutex::new(VecDeque::new());

/// What [`GRAVE`] keeps: a Metal object, or memory of ours to free.
enum Gone {
    Object(super::Handle),
    Memory(usize),
}

/// Frames a gone object waits before its release.
const GRAVE_FRAMES: u64 = 4;

/// Releases `handle` once no list may still name it ([`GRAVE`]).
pub(crate) fn bury(handle: super::Handle) {
    // Named by a recorded segment or in-flight submission: released once none does.
    {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        let waits_for_pins = state.counts.contains_key(&handle);
        super::buffer_trace::release_queued(handle, waits_for_pins);
        if waits_for_pins {
            state.buried.insert(handle);
            return;
        }
    }
    GRAVE.lock().unwrap_or_else(|e| e.into_inner()).push_back((crate::frame::current(), Gone::Object(handle)));
}

/// Releases a texture buffer view over title memory once no list may still name it.
pub(crate) fn bury_view(handle: super::Handle) {
    bury(handle);
}

/// Releases a wrap or span once no list may still name it.
fn bury_wrap(w: &Wrap) {
    bury(w.handle);
}

/// Frees memory of ours at `at` (a `VirtualAlloc`) once no list may still
/// read it, as [`bury`] releases objects.
pub(crate) fn bury_memory(at: *mut u8) {
    GRAVE.lock().unwrap_or_else(|e| e.into_inner()).push_back((crate::frame::current(), Gone::Memory(at as usize)));
}

/// Objects lists or in-flight submissions still name, under one lock so
/// `bury`, `Pins::drop` and `reap` cannot race between pin counts and the
/// buried set.
#[derive(Default)]
struct PinState {
    counts: std::collections::HashMap<super::Handle, u32>,
    buried: std::collections::HashSet<super::Handle>,
}

static PIN_STATE: Mutex<Option<PinState>> = Mutex::new(None);

/// The objects one recorded segment or in-flight submission names (wraps
/// and spans), each pinned once until dropped.
#[derive(Default)]
pub(crate) struct Pins {
    handles: std::collections::HashSet<super::Handle>,
    /// Unique `wrap_id`s of every wrap/span translated into this segment,
    /// checked against [`REMOVED_RING`] in [`segment_valid`].
    wrap_ids: std::collections::HashSet<u64>,
    /// True if any `translate` / `translate_root_view` missed or crossed a gap
    /// during this `collecting` scope.
    pub(crate) had_miss: bool,
    /// End addresses where a `translate_root_view` stopped early at an unmapped
    /// gap before its upper limit (so only a new wrap starting at one of these
    /// exact addresses can extend a root view in this segment).
    pub(crate) short_root_ends: std::collections::HashSet<usize>,
}

impl Pins {
    pub(super) fn handles(&self) -> impl Iterator<Item = Handle> + '_ {
        self.handles.iter().copied()
    }

    /// Returns `true` when no handles are currently pinned by this set.
    pub(crate) fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }

    /// Drops all pinned handles from an idle, non-in-flight segment and marks
    /// it `had_miss` so any future re-execution re-resolves from live memory.
    pub(crate) fn release_for_reresolve(&mut self) {
        self.had_miss = true;
        self.wrap_ids.clear();
        self.short_root_ends.clear();
        if !self.handles.is_empty() {
            unpin_handles(self.handles.drain());
        }
    }

    /// Merges pins already acquired in `other` into `self`, releasing
    /// duplicate pin counts.
    pub(crate) fn extend_from(&mut self, mut other: Pins) {
        self.had_miss |= other.had_miss;
        self.short_root_ends.extend(other.short_root_ends.drain());
        self.wrap_ids.extend(other.wrap_ids.drain());
        if other.handles.is_empty() {
            return;
        }
        let mut duplicates = Vec::new();
        for h in other.handles.drain() {
            if !self.handles.insert(h) {
                duplicates.push(h);
            }
        }
        if !duplicates.is_empty() {
            unpin_handles(duplicates);
        }
    }
}

fn unpin_handles(handles: impl IntoIterator<Item = super::Handle>) {
    let mut to_grave = Vec::new();
    {
        let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.get_or_insert_with(PinState::default);
        for h in handles {
            if let Some(n) = state.counts.get_mut(&h) {
                *n -= 1;
                if *n == 0 {
                    state.counts.remove(&h);
                    if state.buried.remove(&h) {
                        to_grave.push(h);
                    }
                }
            }
        }
    }
    if to_grave.is_empty() {
        return;
    }
    let frame = crate::frame::current();
    let mut grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner());
    for h in to_grave {
        grave.push_back((frame, Gone::Object(h)));
    }
}

/// Returns `true` when at least one already-buried handle is still held alive
/// by an active `Pins` refcount.
pub(crate) fn has_buried_pins() -> bool {
    let state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.as_ref().is_some_and(|s| !s.buried.is_empty())
}

/// Returns `true` if `pins` holds any handle that has already been buried.
pub(crate) fn pins_have_buried(pins: &Pins) -> bool {
    if pins.handles.is_empty() {
        return false;
    }
    let state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
    state.as_ref().is_some_and(|s| !s.buried.is_empty() && pins.handles.iter().any(|h| s.buried.contains(h)))
}

impl Drop for Pins {
    fn drop(&mut self) {
        if !self.handles.is_empty() {
            unpin_handles(self.handles.drain());
        }
    }
}

thread_local! {
    /// Wraps `translate` pinned while a list records or resolves (`collecting`).
    static SINK: std::cell::RefCell<Option<Pins>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f`, returning with its result the wraps and spans `translate`
/// found and pinned meanwhile on this thread.
pub(crate) fn collecting<R>(f: impl FnOnce() -> R) -> (R, Pins) {
    let mut pins = Pins::default();
    let r = collecting_into(&mut pins, f);
    (r, pins)
}

/// Runs `f`, pinning wraps and spans `translate` finds directly into `pins`
/// so handles already pinned by the current segment skip `PIN_STATE` entirely.
pub(crate) fn collecting_into<R>(pins: &mut Pins, f: impl FnOnce() -> R) -> R {
    struct Guard<'a> {
        dst: &'a mut Pins,
        outer: Option<Pins>,
    }
    impl Drop for Guard<'_> {
        fn drop(&mut self) {
            if let Some(p) = SINK.with(|s| std::mem::replace(&mut *s.borrow_mut(), self.outer.take())) {
                *self.dst = p;
            }
        }
    }
    let taken = std::mem::take(pins);
    let outer = SINK.with(|s| s.borrow_mut().replace(taken));
    let _guard = Guard { dst: pins, outer };
    f()
}

fn note_miss() {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            pins.had_miss = true;
        }
    });
}

fn note_short_root(end: usize) {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            pins.short_root_ends.insert(end);
        }
    });
}

fn collect(handle: super::Handle, wrap_id: u64) {
    SINK.with(|s| {
        if let Some(pins) = s.borrow_mut().as_mut() {
            if wrap_id != 0 {
                pins.wrap_ids.insert(wrap_id);
            }
            if pins.handles.insert(handle) {
                let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
                let state = state.get_or_insert_with(PinState::default);
                *state.counts.entry(handle).or_default() += 1;
            }
        }
    });
}

/// Each present's frame and the serial submitted by then, oldest first.
static PRESENTS: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());

/// Page-table ids removed from unmapped wraps whose GPU work has not yet
/// completed: freed once their submission token has finished on the GPU so no
/// in-flight shader can read a reused pair slot.
static DEFERRED_IDS: Mutex<VecDeque<(u64, Vec<u32>)>> = Mutex::new(VecDeque::new());

/// Page-table pair ids from subsumed spans whose GPU work has not yet finished:
/// kept live in the GPU page table until their token completes, then unmapped
/// and freed together so in-flight draws never read a zeroed pair slot.
static DEFERRED_UNMAP_PAIRS: Mutex<VecDeque<(u64, Vec<u32>)>> = Mutex::new(VecDeque::new());

fn drain_deferred_ids() {
    super::queue::advance_finished_tokens();
    let mut ready = Vec::new();
    {
        let mut q = DEFERRED_IDS.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|(token, _)| super::queue::token_finished(*token)) {
            if let Some((_, ids)) = q.pop_front() {
                ready.extend(ids);
            }
        }
    }
    let mut unmap_ready = Vec::new();
    {
        let mut q = DEFERRED_UNMAP_PAIRS.lock().unwrap_or_else(|e| e.into_inner());
        while q.front().is_some_and(|(token, _)| super::queue::token_finished(*token)) {
            if let Some((_, ids)) = q.pop_front() {
                unmap_ready.extend(ids);
            }
        }
    }
    for id in unmap_ready {
        if super::pages::unmap_pair(id) {
            ready.push(id);
        }
    }
    if !ready.is_empty() {
        super::pages::free_ids(&ready);
    }
}

/// Background maintenance worker (`macbox metal reap`) that runs periodic
/// texture/span/typed-view eviction off `macbox metal submit` so GPU command
/// buffer encoding never stalls on eviction or `BUILDING`/`TEXTURES` locks.
struct ReapRequest {
    frame: u64,
    work: u8,
    presents: Vec<(u64, u64)>,
}

static REAP_WORKER_STATE: Mutex<ReapRequest> = Mutex::new(ReapRequest {
    frame: 0,
    work: 0,
    presents: Vec::new(),
});
static REAP_WORKER_CV: std::sync::Condvar = std::sync::Condvar::new();

fn start_reap_worker() {
    static STARTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new().name("macbox metal reap".into()).spawn(|| {
            let mut pressure_trim = super::auto_trim_enabled().then(reap_work::PressureTrim::default);
            let mut trim_request = std::env::var_os("MACBOX_METAL_TRIM_FILE")
                .filter(|path| !path.is_empty())
                .map(|path| {
                    tracing::info!(path = %path.to_string_lossy(), "Metal cache cleanup trigger armed");
                    reap_work::TrimRequest::new(path.into(), Instant::now())
                });
            loop {
                let (frame, work, pending_presents) = {
                    let mut g = REAP_WORKER_STATE.lock().unwrap_or_else(|e| e.into_inner());
                    while g.work == 0 && g.presents.is_empty() {
                        if trim_request.is_some() {
                            let (next, wait) = REAP_WORKER_CV.wait_timeout(g, reap_work::TRIM_POLL)
                                .unwrap_or_else(|e| e.into_inner());
                            g = next;
                            if wait.timed_out() {
                                break;
                            }
                        } else {
                            g = REAP_WORKER_CV.wait(g).unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    (g.frame, std::mem::take(&mut g.work), std::mem::take(&mut g.presents))
                };
                let trim = trim_request.as_mut().is_some_and(|request| request.take(Instant::now()));
                if (!pending_presents.is_empty() || trim)
                    && let Some(m) = super::metal()
                {
                    let done = m.completed();
                    drain_deferred_ids();
                    let mut finished = None;
                    {
                        let mut presents = PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
                        presents.extend(pending_presents);
                        while presents.front().is_some_and(|&(_, serial)| serial <= done) {
                            finished = presents.pop_front().map(|(f, _)| f);
                        }
                    }
                    if let Some(finished) = finished {
                        let mut popped = Vec::new();
                        {
                            let mut grave = GRAVE.lock().unwrap_or_else(|e| e.into_inner());
                            while grave.front().is_some_and(|&(at, _)| at + GRAVE_FRAMES <= finished) {
                                if let Some((_, item)) = grave.pop_front() {
                                    popped.push(item);
                                }
                            }
                        }
                        if !popped.is_empty() {
                            let mut objects = Vec::new();
                            let mut memories = Vec::new();
                            for item in popped {
                                match item {
                                    Gone::Object(h) => objects.push(h),
                                    Gone::Memory(at) => memories.push(at),
                                }
                            }
                            if !objects.is_empty() {
                                let mut state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
                                let state = state.get_or_insert_with(PinState::default);
                                objects.retain(|&h| {
                                    if state.counts.contains_key(&h) {
                                        state.buried.insert(h);
                                        false
                                    } else {
                                        true
                                    }
                                });
                            }
                            for handle in objects {
                                m.release(handle);
                            }
                            for at in memories {
                                // SAFETY: memory of ours, no longer read.
                                unsafe {
                                    windows_sys::Win32::System::Memory::VirtualFree(
                                        at as *mut _,
                                        0,
                                        windows_sys::Win32::System::Memory::MEM_RELEASE,
                                    )
                                };
                            }
                        }
                    }
                }
                if work & reap_work::TEXTURES != 0 {
                    super::texture::evict_unused(frame);
                }
                if work & reap_work::SPANS != 0 {
                    evict_cold_spans(frame);
                }
                if work & reap_work::TYPED_VIEWS != 0 || trim {
                    let typed_views = crate::descriptor::metal::evict_unused_typed(frame, trim);
                    if trim {
                        let (textures, depth_planes, texture_bytes_queued) = super::texture::trim_idle_textures();
                        let upload_bytes_released = super::texture::trim_idle_uploads();
                        tracing::info!(
                            textures, depth_planes, typed_views, texture_bytes_queued, upload_bytes_released,
                            "Metal idle cache cleanup"
                        );
                    }
                }
                if work & reap_work::BURIED_PINS != 0 {
                    crate::list::metal::release_buried_segment_pins();
                }
                if !trim && let Some(policy) = &mut pressure_trim {
                    let allocated_bytes = super::allocated_bytes();
                    let working_set_bytes = super::working_set();
                    if let Some(last_frame) = policy.cutoff(Instant::now(), frame, allocated_bytes, working_set_bytes) {
                        let (textures, texture_bytes_queued) = super::texture::trim_cold_textures(last_frame);
                        if textures != 0 {
                            tracing::info!(
                                textures, texture_bytes_queued, allocated_bytes, working_set_bytes,
                                "Metal automatic texture cleanup"
                            );
                        }
                    }
                }
            }
        });
    });
}

/// Once a frame: schedules deferred releases and periodic eviction onto the
/// background `macbox metal reap` worker so `macbox metal submit` never stalls
/// on `PAGES`/`GRAVE`/`PIN_STATE` locks or `m.completed()` bridge calls.
pub(crate) fn reap(frame: u64, last_serial: u64) {
    if super::metal().is_none() {
        return;
    }
    start_reap_worker();
    let pressure = matches!(frame % 30, 15 | 25) && super::texture::under_memory_pressure();
    let buried_pins = frame > 0 && frame.is_multiple_of(4) && has_buried_pins();
    let work = reap_work::due(frame, pressure, buried_pins);
    let mut g = REAP_WORKER_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if frame > g.frame {
        g.frame = frame;
    }
    g.work |= work;
    g.presents.push((frame, last_serial));
    REAP_WORKER_CV.notify_one();
}

/// Waits for the GPU to finish the work submitted so far, however long it
/// takes: the title reuses unmapped pages for its own data, so work still
/// to run there would write over it. Stops early only once the GPU has failed
/// a command buffer since it began (a queue in an error state may not move).
fn wait_for_gpu() {
    wait_for_serial(super::queue::pending_token());
}

/// Waits until the GPU has finished submission token `token` (with the same
/// error-state bailout as [`wait_for_gpu`]).
pub(crate) fn wait_for_serial(token: u64) {
    let Some(serial) = super::queue::serial_for_token(token) else { return };
    let Some(m) = super::metal() else { return };
    if m.completed() >= serial {
        super::queue::advance_finished_tokens();
        return;
    }
    let (started, errors) = (std::time::Instant::now(), m.errors());
    while m.completed() < serial {
        if m.errors() > 0 {
            // Once Metal enters an error state, encodeSignalEvent does not fire
            // on ignored command buffers even though completion handlers still
            // advance `m.completed`. Avoid stalling 2 s per unmap.
            std::thread::sleep(std::time::Duration::from_millis(1));
            if m.errors() != errors || started.elapsed() > std::time::Duration::from_millis(200) {
                break;
            }
            continue;
        }
        if m.wait(serial, std::time::Duration::from_secs(2)) >= serial {
            break;
        }
        if m.errors() != errors {
            break;
        }
    }
    super::queue::advance_finished_tokens();
    let waited = started.elapsed();
    if waited > std::time::Duration::from_secs(2) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 10 {
            tracing::warn!(ms = waited.as_secs_f64() * 1e3, "metal: an unmapping waited over 2 s for the GPU");
        }
    }
}

#[derive(Default)]
struct Removed {
    any_unmapped: bool,
    /// True if any removed wrap or span was ever handed out via `translate`
    /// or exposed in a page table, so in-flight GPU work may still access its
    /// physical pages or page-table id.
    needs_wait: bool,
    wraps: Vec<Wrap>,
    ids: Vec<u32>,
    views: Vec<std::sync::Arc<crate::descriptor::metal::TypedView>>,
}

impl Removed {
    fn is_empty(&self) -> bool {
        !self.any_unmapped && self.wraps.is_empty() && self.ids.is_empty() && self.views.is_empty()
    }
}

fn finish_removed(removed: Removed) {
    // Wait for every command buffer submitted before removal only when a
    // removed wrap/span was ever exposed to GPU work (`translate` or page table).
    // Wraps that were never referenced by the GPU (e.g. CPU-detiled textures
    // and unused streaming pages) cannot be touched by in-flight commands.
    if removed.needs_wait {
        wait_for_gpu();
    }
    super::pages::free_ids(&removed.ids);
    drop(removed.views);
    for w in &removed.wraps {
        bury_wrap(w);
    }
}

pub(crate) fn unwrap(at: usize, len: usize) {
    let Some(m) = super::metal() else {
        return;
    };
    if DEFERRED_COUNT.load(Ordering::Relaxed) > 0 {
        let to_unlock = {
            let mut d = DEFERRED_WRAPS.write().unwrap_or_else(|e| e.into_inner());
            remove_deferred_in(&mut d, at, len)
        };
        for (s, l) in to_unlock {
            m.munlock_range(s, l);
        }
    }
    let removed = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        prepare_graphics_change(m, &mut map, at, len);
        let len = if len == 0 { map.get(&at).map_or(1, |w| w.len) } else { len };
        remove_in(&mut map, at, len)
    };
    if !removed.is_empty() {
        // The title gives the pages to other data once its unmapping returns:
        // remove first so no newly submitted work can resolve them, then drain
        // everything already submitted before returning.
        finish_removed(removed);
    }
}

/// Sorts and coalesces overlapping or adjacent `(start, len)` ranges into
/// minimal disjoint `[start, end)` intervals.
fn coalesce_ranges(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut intervals: Vec<(usize, usize)> = ranges
        .iter()
        .filter_map(|&(at, len)| {
            let end = at.saturating_add(len.max(1));
            (end > at).then_some((at, end))
        })
        .collect();
    if intervals.len() <= 1 {
        return intervals;
    }
    intervals.sort_unstable_by_key(|&(s, _)| s);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        match merged.last_mut() {
            Some((_, last_e)) if s <= *last_e => *last_e = (*last_e).max(e),
            _ => merged.push((s, e)),
        }
    }
    merged
}

fn finish_deferred_removed(removed: Removed) -> Option<u64> {
    if removed.is_empty() {
        return None;
    }
    let wait_token = if removed.needs_wait {
        // Lock-free FIFO token: never stalls the streaming thread on `flush_submits`.
        let token = super::queue::pending_token();
        if super::queue::token_finished(token) {
            super::pages::free_ids(&removed.ids);
            None
        } else {
            if !removed.ids.is_empty() {
                DEFERRED_IDS.lock().unwrap_or_else(|e| e.into_inner()).push_back((token, removed.ids));
            }
            Some(token)
        }
    } else {
        super::pages::free_ids(&removed.ids);
        None
    };
    drop(removed.views);
    for w in &removed.wraps {
        bury_wrap(w);
    }
    wait_token
}

/// Unmaps a physical-section-backed view without draining the GPU pipeline:
/// its backing `MetalPhysicalHeap` buffer stays live and resident until freed,
/// page-table ids are deferred until in-flight work finishes, and the caller
/// records the returned serial so any later reuse of the same physical page
/// waits only if that serial is still running.
pub(crate) fn unwrap_deferred(at: usize, len: usize) -> Option<u64> {
    let m = super::metal()?;
    let removed = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        prepare_graphics_change(m, &mut map, at, len);
        let len = if len == 0 { map.get(&at).map_or(1, |w| w.len) } else { len };
        remove_in(&mut map, at, len)
    };
    finish_deferred_removed(removed)
}

/// Batched version of [`unwrap_deferred`] for an `XMemUnmap` spanning many
/// physical-page views: acquires `BUILDING.write`, `WRAPS.write`, and
/// `SPANS.write` once across all coalesced intervals instead of once per page.
pub(crate) fn unwrap_deferred_batch(ranges: &[(usize, usize)]) -> Option<u64> {
    if ranges.is_empty() {
        return None;
    }
    if ranges.len() == 1 {
        let (at, len) = ranges[0];
        return unwrap_deferred(at, len);
    }
    let m = super::metal()?;
    let intervals = coalesce_ranges(ranges);
    if intervals.is_empty() {
        return None;
    }
    let removed = {
        let _building = BUILDING.write().unwrap_or_else(|e| e.into_inner());
        let mut map = WRAPS.write().unwrap_or_else(|e| e.into_inner());
        if DEFERRED_GRAPHICS_COUNT.load(Ordering::Acquire) != 0 {
            for &(at, end) in &intervals {
                prepare_graphics_change(m, &mut map, at, end - at);
            }
        }
        remove_intervals_in(&mut map, &intervals)
    };
    finish_deferred_removed(removed)
}

fn remove_in(map: &mut BTreeMap<usize, Wrap>, at: usize, len: usize) -> Removed {
    let end = at.saturating_add(len.max(1));
    remove_intervals_in(map, &[(at, end)])
}

fn remove_intervals_in(map: &mut BTreeMap<usize, Wrap>, intervals: &[(usize, usize)]) -> Removed {
    let mut removed = Removed::default();
    let mut removed_wrap_ids: Vec<u64> = Vec::new();
    let trace = super::buffer_trace::enabled();
    let mut unmapped = Vec::new();
    // Spans over any of the intervals go first (with their typed views).
    {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        let max_len = SPAN_MAX.load(Ordering::Relaxed) as usize;
        let mut gone: Vec<(usize, usize)> = Vec::new();
        for &(at, end) in intervals {
            let lo = at.saturating_sub(max_len);
            gone.extend(spans.range((lo, 0)..(end, 0)).filter(|&(&(s, l), _)| s + l > at).map(|(&k, _)| k));
        }
        gone.sort_unstable();
        gone.dedup();
        for key in gone {
            if let Some(w) = spans.remove(&key) {
                removed.any_unmapped = true;
                removed.needs_wait = true;
                removed_wrap_ids.push(w.wrap_id);
                if let Some(id) = w.id
                    && super::pages::unmap_pair(id)
                {
                    removed.ids.push(id);
                }
                removed.views.extend(crate::descriptor::metal::wrap_gone(w.wrap_id));
                if w.owned {
                    removed.wraps.push(w);
                }
            }
        }
    }
    // Wraps never overlap: collect all wraps overlapping any interval.
    let mut overlapping: Vec<usize> = Vec::new();
    for &(at, end) in intervals {
        overlapping.extend(
            map.range(..end)
                .rev()
                .take_while(|&(&start, w)| start + w.len > at)
                .map(|(&start, _)| start),
        );
    }
    overlapping.sort_unstable();
    overlapping.dedup();
    for start in overlapping {
        if let Some(w) = map.remove(&start) {
            removed.any_unmapped = true;
            let mut exposed = false;
            if let Some(id) = w.id {
                let left = &*map;
                let (live, was_exposed) =
                    super::pages::unmap(id, start as u64, w.len as u64, |lo, hi| most_of(left, lo as usize, hi as usize));
                if live {
                    removed.ids.push(id);
                }
                exposed = was_exposed;
            }
            let views = crate::descriptor::metal::wrap_gone(w.wrap_id);
            let touched = w.touched.load(Ordering::Acquire);
            if touched || exposed || !views.is_empty() {
                removed.needs_wait = true;
                removed_wrap_ids.push(w.wrap_id);
            }
            removed.views.extend(views);
            let w_len = w.len;
            if w.owned {
                removed.wraps.push(w);
            } else if trace {
                unmapped.push(start);
            }
            WRAPPED.fetch_sub(w_len as u64, Ordering::Relaxed);
        }
    }
    note_removed_wraps(&removed_wrap_ids);
    let retire_token = if removed.needs_wait && !unmapped.is_empty() { super::queue::pending_token() } else { 0 };
    super::buffer_trace::unmapped(&unmapped, retire_token);
    removed
}

/// The wrap holding most of `[lo, hi)`: its page-table id and the bytes it
/// holds there.
fn most_of(map: &BTreeMap<usize, Wrap>, lo: usize, hi: usize) -> Option<(u32, u32)> {
    map.range(..hi)
        .rev()
        .take_while(|&(&start, w)| start + w.len > lo)
        .filter_map(|(&start, w)| Some((w.id?, ((start + w.len).min(hi) - start.max(lo)) as u32)))
        .max_by_key(|&(_, bytes)| bytes)
}

/// (bytes wrapped now, wraps, wraps refused, ranges past their wrap,
/// lookups outside every wrap) so far.
pub(crate) fn counts() -> (u64, usize, u64, u64, u64) {
    let wraps = WRAPS.read().unwrap_or_else(|e| e.into_inner()).len();
    (
        WRAPPED.load(Ordering::Relaxed),
        wraps,
        REFUSED.load(Ordering::Relaxed),
        CROSSINGS.load(Ordering::Relaxed),
        MISSES.load(Ordering::Relaxed),
    )
}

/// Returns true if no wrap in `WRAPS` overlaps `[lo, hi)`.
pub(crate) fn range_unwrapped(lo: usize, hi: usize) -> bool {
    if lo >= hi {
        return true;
    }
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    !has_overlap(&map, lo, hi - lo)
}

/// Returns merged, sorted `[start, end)` intervals of live wraps overlapping
/// `[lo, hi)` under a single `WRAPS.read()` hold so texture refresh can test
/// many pages and subresources without repeated lock acquisitions.
pub(crate) fn wrapped_spans_in(lo: usize, hi: usize) -> Vec<(usize, usize)> {
    if lo >= hi {
        return Vec::new();
    }
    let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
    let mut out: Vec<(usize, usize)> = Vec::new();
    let start_key = map
        .range(..=lo)
        .next_back()
        .filter(|&(s, w)| s.saturating_add(w.len) > lo)
        .map_or(lo, |(&s, _)| s);
    for (&s, w) in map.range(start_key..hi) {
        let a = s.max(lo);
        let b = s.saturating_add(w.len).min(hi);
        if a >= b {
            continue;
        }
        match out.last_mut() {
            Some((_, end)) if a <= *end => *end = (*end).max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Diagnostic breakdown of `WRAPS` and `SPANS` (called only when `MACBOX_METAL_STATS` is set).
pub(crate) fn debug_stats() -> String {
    let (mut wo_c, mut wo_b, mut ws_c, mut ws_b) = (0u64, 0u64, 0u64, 0u64);
    {
        let map = WRAPS.read().unwrap_or_else(|e| e.into_inner());
        for w in map.values() {
            if w.owned {
                wo_c += 1;
                wo_b += w.len as u64;
            } else {
                ws_c += 1;
                ws_b += w.len as u64;
            }
        }
    }
    let (mut sr_c, mut sr_b, mut sr_hot, mut sb_c, mut sb_b, mut sv_c) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let now = crate::frame::current();
    {
        let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
        for w in spans.values() {
            if !w.owned {
                sv_c += 1;
            } else if w.id.is_some() {
                sr_c += 1;
                sr_b += w.len as u64;
                if now.saturating_sub(w.last_used.load(Ordering::Relaxed)) <= 10 {
                    sr_hot += 1;
                }
            } else {
                sb_c += 1;
                sb_b += w.len as u64;
            }
        }
    }
    let (pin_cnt, pin_buried) = {
        let state = PIN_STATE.lock().unwrap_or_else(|e| e.into_inner());
        state.as_ref().map_or((0, 0), |s| (s.counts.len(), s.buried.len()))
    };
    let grave_cnt = GRAVE.lock().unwrap_or_else(|e| e.into_inner()).len();
    format!(
        "wraps_own={wo_c}({}M) wraps_slice={ws_c}({}M) spans_root={sr_c}({}M hot10={sr_hot}) spans_buf={sb_c}({}M) spans_virt={sv_c} pin={pin_cnt}(buried={pin_buried}) grave={grave_cnt}",
        wo_b >> 20, ws_b >> 20, sr_b >> 20, sb_b >> 20
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deferred_graphics_overlap_and_full_release_follow_half_open_ranges() {
        let page = TITLE_PAGE;
        let pending = BTreeMap::from([(page, page * 2), (page * 4, page)]);
        assert_eq!(graphics_overlaps(&pending, page * 3, page).count(), 0);
        assert_eq!(
            graphics_overlaps(&pending, page * 2, page * 3).collect::<Vec<_>>(),
            [(page, page * 2), (page * 4, page)],
        );
        assert!(fully_covers_graphics_commit(page, page * 2, page, 0));
        assert!(fully_covers_graphics_commit(page, page * 2, page, page * 2));
        assert!(!fully_covers_graphics_commit(page, page * 2, page * 2, page));
    }

    #[test]
    fn deferred_graphics_promotes_on_lookup_or_page_naming_and_cancels_on_release() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };

        let name = "deferred_graphics_promotes_on_lookup_or_page_naming_and_cancels_on_release";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        let len = 2 * TITLE_PAGE;
        for consumer in ["buffer", "root", "page-table", "release"] {
            // SAFETY: a fresh allocation with no caller-controlled pointers.
            let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            assert!(!at.is_null());
            let base = at as usize;
            // SAFETY: bytes inside the live test allocation.
            unsafe { at.cast::<u8>().add(TITLE_PAGE).write(0x71) };
            assert!(register_graphics_wrap(base, len));
            assert!(range_unwrapped(base, base + len));

            if consumer == "release" {
                unwrap(base, 0);
                assert!(!graphics_pending_overlaps(base, len));
                assert!(range_unwrapped(base, base + len));
            } else {
                let address = (base + TITLE_PAGE) as u64;
                let place = match consumer {
                    "buffer" => std::thread::scope(|scope| {
                        let other = scope.spawn(move || translate(address, 1));
                        let this = translate(address, 1);
                        assert_eq!(this, other.join().expect("parallel GPU lookup completed"));
                        this
                    }),
                    "root" => translate_root_view(address),
                    "page-table" => {
                        super::super::pages::name_buffer(base as u64, len as u64);
                        assert_eq!(wrapped_run_end(base), Some(base + len));
                        translate(address, 1)
                    }
                    _ => unreachable!("unknown graphics consumer"),
                }
                .expect("the committed range was promoted");
                assert_eq!(place.offset, TITLE_PAGE as u64);
                // SAFETY: the original CPU view remains live after promotion.
                assert_eq!(unsafe { at.cast::<u8>().add(TITLE_PAGE).read() }, 0x71);
                assert!(!graphics_pending_overlaps(base, len));
                let mut stream = super::super::Stream::default();
                stream.fill(place.handle, place.offset, 4, 0xa4);
                let serial = m.submit(&mut stream).expect("submit a write to the promoted buffer");
                assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
                // SAFETY: the GPU write has completed and the memory remains live.
                assert_eq!(unsafe { at.cast::<u8>().add(TITLE_PAGE).read() }, 0xa4);
                if consumer == "page-table" {
                    super::super::pages::buffer_released(base as u64, len as u64);
                }
                unwrap(base, 0);
            }
            // SAFETY: the native wrap has been removed from the live map and
            // its GPU write was waited above.
            assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
        }
    }

    #[test]
    fn neighbours_of_an_unwrapped_address_are_the_closest_wraps_either_side() {
        let m = map(&[(0x1000, 0x1000, 0), (0x8000, 0x2000, 0), (0x20000, 0x1000, 0)]);
        let (below, above) = neighbours_in(&m, 0xc000);
        assert_eq!(below, Some(Neighbour { base: 0x8000, len: 0x2000, distance: 0x2000 }));
        assert_eq!(above, Some(Neighbour { base: 0x20000, len: 0x1000, distance: 0x14000 }));
        // Right past a wrap's end: distance 0 below.
        assert_eq!(neighbours_in(&m, 0x2000).0, Some(Neighbour { base: 0x1000, len: 0x1000, distance: 0 }));
        // Before every wrap and after every wrap.
        assert_eq!(neighbours_in(&m, 0x10), (None, Some(Neighbour { base: 0x1000, len: 0x1000, distance: 0xff0 })));
        assert_eq!(neighbours_in(&m, 0x30000), (Some(Neighbour { base: 0x20000, len: 0x1000, distance: 0xf000 }), None));
        assert_eq!(neighbours_in(&BTreeMap::new(), 0x1000), (None, None));
    }

    fn map(wraps: &[(usize, usize, u64)]) -> BTreeMap<usize, Wrap> {
        wraps
            .iter()
            .map(|&(at, len, gpu)| {
                (
                    at,
                    Wrap {
                        len,
                        handle: at as u64,
                        base_offset: 0,
                        gpu,
                        id: Some(at as u32 >> 16),
                        wrap_id: at as u64,
                        owned: true,
                        touched: AtomicBool::new(false),
                        last_used: AtomicU64::new(0),
                    },
                )
            })
            .collect()
    }

    #[test]
    fn an_address_finds_its_wrap_its_offset_and_what_is_left() {
        let m = map(&[(0x1_0000, 0x2_0000, 0x9000_0000), (0x5_0000, 0x1_0000, 0x7000_0000)]);
        assert_eq!(
            find(&m, 0x1_8000),
            Some(Place {
                handle: 0x1_0000,
                offset: 0x8000,
                wrap_offset: 0x8000,
                gpu: 0x9000_8000,
                left: 0x1_8000,
                id: Some(1),
                wrap_id: 0x1_0000,
            })
        );
        assert_eq!(find(&m, 0x5_0000).map(|p| p.gpu), Some(0x7000_0000));
        assert_eq!(find(&m, 0x3_0000), None, "past the first wrap's end");
        assert_eq!(find(&m, 0x8000), None, "before every wrap");
    }

    #[test]
    fn a_page_goes_to_the_wrap_holding_most_of_it() {
        let m = map(&[(0x1_0000, 0x1_8000, 0), (0x2_c000, 0x4000, 0), (0x3_0000, 0x1_0000, 0)]);
        assert_eq!(most_of(&m, 0x2_0000, 0x3_0000), Some((0x1, 0x8000)), "32 KiB of the page beats 16 KiB");
        assert_eq!(most_of(&m, 0x3_0000, 0x4_0000), Some((0x3, 0x1_0000)));
        assert_eq!(most_of(&m, 0x5_0000, 0x6_0000), None);
    }

    #[test]
    fn a_longer_span_from_the_same_start_does_not_orphan_the_shorter_one() {
        let name = "a_longer_span_from_the_same_start_does_not_orphan_the_shorter_one";
        if super::super::metal().is_none() {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: three contiguous 64 KiB pages we wrap separately.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        for k in 0..3 {
            wrap(base + (k << 16), 1 << 16);
        }
        let short = translate(base as u64, 2 << 16).expect("2-page span");
        let long = translate(base as u64, 3 << 16).expect("3-page span");
        assert_ne!(short.handle, long.handle, "longer range made a second span");
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            assert!(spans.contains_key(&(base, 2 << 16)), "shorter span stays tracked");
            assert!(spans.contains_key(&(base, 3 << 16)), "longer span is tracked");
        }
        unwrap(base, 3 << 16);
        {
            let spans = SPANS.read().unwrap_or_else(|e| e.into_inner());
            assert!(!spans.contains_key(&(base, 2 << 16)), "shorter span removed on unwrap");
            assert!(!spans.contains_key(&(base, 3 << 16)), "longer span removed on unwrap");
        }
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn metal_physical_heap_remaps_slices_coalesces_virtual_spans_and_isolates_unmaps() {
        let name = "metal_physical_heap_remaps_slices_coalesces_virtual_spans_and_isolates_unmaps";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        if !crate::watch::rosetta() {
            println!("SKIPPED {name}: requires Rosetta mach_vm_remap");
            return;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const PAGE: usize = 64 << 10;
        let heap = crate::alias::MetalPhysicalHeap::new(4 * PAGE).expect("MetalPhysicalHeap");
        // SAFETY: fresh 4-page VA range to remap onto `heap`.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // SAFETY: fresh output buffer to receive GPU blit.
        let dst = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(dst, 0);
        wrap(dst, 4 * PAGE);

        for k in 0..4 {
            // SAFETY: `base + k * PAGE` is our committed view, `heap` outlives it.
            assert!(unsafe { heap.alias_view(base + k * PAGE, k * PAGE, PAGE) }, "alias_view page {k}");
            let (handle, off, gpu) = heap.slice(k * PAGE);
            wrap_slice(base + k * PAGE, PAGE, handle, off, gpu);
            // Write distinct sentinel into each page through title VA.
            // SAFETY: inside `base`.
            unsafe { ((base + k * PAGE) as *mut u32).write_volatile(0xa500_0000 | k as u32) };
        }

        // Translating across all 4 contiguous slices of one section must coalesce
        // into a virtual span without creating a new Metal buffer wrap.
        let whole = translate(base as u64, (4 * PAGE) as u64).expect("coalesced virtual span");
        assert!(
            SPANS.read().unwrap().get(&(base, 4 * PAGE)).is_some_and(|w| !w.owned),
            "virtual span must not create an owned Metal span"
        );
        let (sec_handle, _, sec_gpu) = heap.slice(0);
        assert_eq!(whole.handle, sec_handle);
        assert_eq!(whole.offset, 0);
        assert_eq!(whole.gpu, sec_gpu);
        assert_eq!(whole.left, 4 * PAGE);

        // GPU blit from the coalesced virtual span must see CPU writes across all 4 pages.
        let dst_place = translate(dst as u64, (4 * PAGE) as u64).expect("dst wrap");
        let mut s = super::super::Stream::default();
        s.copy((whole.handle, whole.offset), (dst_place.handle, dst_place.offset), (4 * PAGE) as u64);
        let serial = m.submit(&mut s).expect("submit blit");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        for k in 0..4 {
            // SAFETY: inside `dst`, GPU finished.
            let got = unsafe { ((dst + k * PAGE) as *const u32).read_volatile() };
            assert_eq!(got, 0xa500_0000 | k as u32, "page {k} GPU readback mismatch");
        }

        // Unmapping page 0 must remove page 0 and the virtual span, while leaving
        // page 1..3 intact and still readable on the GPU.
        let p1_before = translate((base + PAGE) as u64, PAGE as u64).expect("page 1 before");
        unwrap(base, PAGE);
        assert!(translate(base as u64, PAGE as u64).is_none(), "page 0 unmapped");
        let p1_after = translate((base + PAGE) as u64, PAGE as u64).expect("page 1 stays mapped");
        assert_eq!(p1_after.wrap_id, p1_before.wrap_id, "page 1 wrap_id preserved");
        assert_eq!(p1_after.offset, PAGE as u64);
        assert_eq!(p1_after.wrap_offset, 0, "slice wrap_offset is relative to slice start, not section");

        // Detaching page 0 via `metal_detach_view` replaces it with zeroed private
        // pages without disturbing the backing Metal heap or sibling page 1.
        // SAFETY: `base..base + PAGE` is inside our committed allocation.
        assert!(unsafe { crate::alias::metal_detach_view(base, PAGE) }, "metal_detach_view");
        // SAFETY: `base`, `base + PAGE`, and `heap.cpu_address` are live readable memory.
        unsafe {
            assert_eq!((base as *const u32).read_volatile(), 0, "detached page is zeroed");
            (base as *mut u32).write_volatile(0xdead_beef);
            assert_eq!((heap.cpu_address() as *const u32).read_volatile(), 0xa500_0000, "heap isolated after detach");
            assert_eq!(((base + PAGE) as *const u32).read_volatile(), 0xa500_0001, "sibling page still aliased");
        }

        unwrap(base + PAGE, 3 * PAGE);
        unwrap(dst, 4 * PAGE);
        drop(heap);
        // SAFETY: ours, no longer used.
        unsafe {
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
            VirtualFree(dst as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn wrap_cache_guard_tracks_2way_sets_and_resets_stamp() {
        let g1 = WrapCacheGuard::enter();
        let stamp1 = WRAP_CACHE.with(|c| {
            let mut c = c.borrow_mut();
            let s = c.stamp;
            // Two distinct wraps hashing to the same 64 KiB set (2 MiB apart).
            let a = CachedWrap { stamp: s, start: 0x1000_0000, end: 0x1001_0000, base_offset: 0, base_gpu: 0x1000, handle: 1, id: Some(1), wrap_id: 1, is_single: true };
            let b = CachedWrap { stamp: s, start: 0x1020_0000, end: 0x1021_0000, base_offset: 0, base_gpu: 0x2000, handle: 2, id: Some(2), wrap_id: 2, is_single: false };
            let set_idx = ((a.start >> 16) as usize) & (WRAP_CACHE_SETS - 1);
            assert_eq!(set_idx, ((b.start >> 16) as usize) & (WRAP_CACHE_SETS - 1));
            c.sets[set_idx][0] = a;
            c.sets[set_idx][1] = b;
            assert_eq!(c.sets[set_idx][0].lookup(s, 0x1000_0400, 0x1000_0500).map(|(p, single)| (p.gpu, single)), Some((0x1400, true)));
            assert_eq!(c.sets[set_idx][1].lookup(s, 0x1020_0800, 0x1020_0900).map(|(p, single)| (p.gpu, single)), Some((0x2800, false)));
            s
        });
        drop(g1);
        let g2 = WrapCacheGuard::enter();
        WRAP_CACHE.with(|c| {
            let c = c.borrow();
            assert_ne!(c.stamp, stamp1, "re-entering guard bumps generation stamp");
            let set_idx = ((0x1000_0000u64 >> 16) as usize) & (WRAP_CACHE_SETS - 1);
            assert!(c.sets[set_idx][0].lookup(c.stamp, 0x1000_0400, 0x1000_0500).is_none());
            assert!(c.sets[set_idx][1].lookup(c.stamp, 0x1020_0800, 0x1020_0900).is_none());
        });
        drop(g2);
    }

    #[test]
    fn new_buffer_zeroed_and_unzeroed_work_on_metal_heap() {
        let name = "new_buffer_zeroed_and_unzeroed_work_on_metal_heap";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge");
            return;
        };
        const LEN: usize = 64 << 10;
        let dirty = m.new_buffer_unzeroed(LEN).expect("unzeroed buffer");
        // SAFETY: `dirty.cpu` points to `LEN` writable bytes owned until release.
        unsafe {
            std::ptr::write_bytes(dirty.cpu as *mut u8, 0x5a, LEN);
            assert_eq!((dirty.cpu as *const u8).read_volatile(), 0x5a);
        }
        m.release(dirty.handle);

        let zeroed = m.new_buffer(LEN).expect("zeroed buffer");
        // SAFETY: `zeroed.cpu` points to `LEN` readable bytes owned until release.
        let slice = unsafe { std::slice::from_raw_parts(zeroed.cpu as *const u8, LEN) };
        assert!(slice.iter().all(|&b| b == 0), "new_buffer must still zero reused heap buffers");
        m.release(zeroed.handle);
    }

    #[test]
    fn has_overlap_detects_partial_and_exact_overlaps_but_not_adjacent() {
        let m = map(&[(0x2_0000, 0x2_0000, 0), (0x6_0000, 0x1_0000, 0)]);
        assert!(!has_overlap(&m, 0x1_0000, 0x1_0000), "adjacent before");
        assert!(!has_overlap(&m, 0x4_0000, 0x2_0000), "exact gap between wraps");
        assert!(!has_overlap(&m, 0x7_0000, 0x1_0000), "adjacent after");
        assert!(has_overlap(&m, 0x1_0000, 0x2_0000), "overlaps start");
        assert!(has_overlap(&m, 0x3_0000, 0x2_0000), "overlaps end");
        assert!(has_overlap(&m, 0x2_0000, 0x1_0000), "inside wrap");
        assert!(has_overlap(&m, 0x1_0000, 0x8_0000), "covers all wraps");
    }

    #[test]
    fn coalesce_ranges_merges_adjacent_and_overlapping_views() {
        let out = coalesce_ranges(&[
            (0x3_0000, 0x1_0000),
            (0x1_0000, 0x1_0000),
            (0x2_0000, 0x1_0000),
            (0x8_0000, 0x2_0000),
            (0x9_0000, 0x2_0000),
        ]);
        assert_eq!(out, vec![(0x1_0000, 0x4_0000), (0x8_0000, 0xb_0000)]);
    }

    #[test]
    fn select_evictable_spans_picks_subsumed_and_oldest_cold_owned_spans() {
        let entries = [
            // Subsumed owned span (covered by 0x1000..+0x4000), age 10 >= 4 -> evict.
            (0x1000, 0x2000, true, 190),
            // Enclosing owned span (fresh), age 1 -> keep.
            (0x1000, 0x4000, true, 199),
            // Subsumed virtual span, age 10 < 30 -> keep; age 40 >= 30 -> evict.
            (0x2000, 0x1000, false, 190),
            (0x3000, 0x1000, false, 160),
            // Cold standalone owned spans exceeding byte limit (0x1000 each, limit 0x5000).
            (0x10_0000, 0x2000, true, 10),
            (0x20_0000, 0x2000, true, 15),
            (0x30_0000, 0x2000, true, 195), // fresh (< min_age 180) -> keep
        ];
        let picked = select_evictable_spans(&entries, 200, 180, 0x5000, 10, 64);
        assert_eq!(picked, vec![(0x1000, 0x2000), (0x3000, 0x1000), (0x10_0000, 0x2000), (0x20_0000, 0x2000)]);
    }

    #[test]
    fn segment_valid_skips_unrelated_unmaps_and_detects_pinned_unmap_or_short_root_grow() {
        let (u0, g0) = epochs();
        let mut pins = Pins::default();
        pins.wrap_ids.insert(101);
        pins.wrap_ids.insert(202);
        assert!(segment_valid(&pins, u0, g0), "fresh segment valid");

        // Unrelated wrap removal must NOT invalidate this segment.
        note_removed_wraps(&[999_001, 999_002]);
        assert!(segment_valid(&pins, u0, g0), "unrelated unmap keeps segment valid");

        // Adjacent wrap growth at an unrelated address must NOT invalidate this
        // segment, even when it has short roots.
        pins.short_root_ends.insert(0x4000_0000);
        note_grown_wrap(0x8000_0000);
        assert!(segment_valid(&pins, u0, g0), "unrelated grow keeps short-root segment valid");

        // Adjacent wrap growth starting right at a recorded short-root end DOES invalidate.
        note_grown_wrap(0x4000_0000);
        assert!(!segment_valid(&pins, u0, g0), "matching short-root grow invalidates segment");
        pins.short_root_ends.clear();

        // Removing one of this segment's own wraps MUST invalidate it.
        let (u1, g1) = epochs();
        assert!(segment_valid(&pins, u1, g1));
        note_removed_wraps(&[202]);
        assert!(!segment_valid(&pins, u1, g1), "removing a pinned wrap invalidates segment");
    }
}

#[cfg(test)]
pub(crate) fn test_pin_handle(handle: super::Handle) {
    collect(handle, 0);
}
