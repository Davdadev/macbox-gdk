//! mac: the title's queues on Metal (`MACBOX_GPU=metal`).
//!
//! What the title submits is held per queue in order, behind the memory
//! values its segments wait for (`crate::hold`, as on the D3D12 path).
//! What may run is submitted to the one Metal queue at once, a command
//! buffer per segment, with no CPU wait: the title's work runs while it
//! records the next. Each submission owes, once the GPU has run it, its
//! segments' bottom-of-pipe writes and query values, and the fence Signals
//! queued behind it; a thread of ours waits for each serial in turn and pays
//! what it owes, then runs what that let run ([`completion`]). Every
//! submission goes to the same Metal queue, so a serial is run after every
//! smaller one: a Signal behind anything submitted is owed at the last
//! serial submitted.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use crate::hold::{Held, Item, World};
use crate::list::metal::SubmittedSegment;
use crate::object::This;
use crate::queue::Written;

/// What a serial owes once the GPU has run it.
#[derive(Default)]
struct Owed {
    serial: u64,
    writes: Vec<(u64, Written, usize)>,
    signals: Vec<(usize, u64)>,
    /// IDs in [`PENDING`] cleared once `pay` has written `writes` and `signals`.
    pending_ids: Vec<u64>,
    /// The segments, kept until then (their streams' argument bytes and
    /// textures).
    segments: Vec<SubmittedSegment>,
    /// Wraps resolved anew at submission time, pinned until the GPU finishes.
    pins: super::memory::Pins,
    /// Recorded handles for streams used without re-resolution, for buffer tracing.
    trace_handles: Vec<super::Handle>,
    /// Staging memory of texture uploads.
    staging: Vec<super::texture::Staging>,
}

/// Bottom-of-pipe writes and fence signals already submitted to Metal's single
/// FIFO command queue but not yet paid to CPU memory / `crate::fence`.
/// Visible only to `pump`'s GPU-to-GPU dependency checks so dependent work
/// streams onto the GPU without waiting for a CPU completion round-trip.
struct PendingEntry {
    id: u64,
    writes: Vec<(u64, Written, usize)>,
    signals: Vec<(usize, u64)>,
}

static NEXT_PENDING_ID: AtomicU64 = AtomicU64::new(1);
static PENDING: Mutex<VecDeque<PendingEntry>> = Mutex::new(VecDeque::new());

fn record_pending(writes: Vec<(u64, Written, usize)>, signals: Vec<(usize, u64)>) -> u64 {
    let id = NEXT_PENDING_ID.fetch_add(1, Ordering::Relaxed);
    PENDING.lock().unwrap_or_else(|e| e.into_inner()).push_back(PendingEntry { id, writes, signals });
    id
}

fn finish_pending(ids: &[u64]) {
    if ids.is_empty() {
        return;
    }
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    p.retain(|e| !ids.contains(&e.id));
}

fn pending_leaves_check(wait: &crate::hold::ValueWait) -> Option<Option<bool>> {
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for e in p.iter().rev() {
        if let Some(&(at, what, bytes)) = e.writes.iter().rev().find(|&&(at, _, n)| wait.reads(at, n as u64)) {
            return Some(match what {
                Written::Value(v) if at == wait.address && bytes >= usize::from(wait.bytes) => wait.holds_for(v),
                _ => None,
            });
        }
    }
    None
}

fn pending_fence_value(f: usize) -> u64 {
    let mut v = crate::fence::value(f as This);
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    for e in p.iter() {
        for &(pf, pv) in &e.signals {
            if pf == f && pv > v {
                v = pv;
            }
        }
    }
    v
}

struct State {
    /// The frame whose viewed textures were brought up to date.
    refreshed: u64,
    held: Held<SubmittedSegment>,
}

/// Jobs handed from `execute` / `pump` / `upload_viewed` / `signal` to the
/// dedicated Metal submit worker in strict FIFO submission order.
enum SubmitJob {
    Batch {
        seq: u64,
        words: Vec<u64>,
        keep_bytes: Vec<Vec<u128>>,
        owed: Owed,
    },
    Uploads {
        seq: u64,
        stream: super::Stream,
        staging: Vec<super::texture::Staging>,
    },
    Signal {
        fence: usize,
        value: u64,
        pending_id: u64,
    },
    Present {
        frame: u64,
        size: Option<(u32, u32)>,
        texture: Option<Arc<super::texture::MetalTexture>>,
        overlay: Option<Arc<super::texture::MetalTexture>>,
    },
    Sync(Arc<(Mutex<bool>, Condvar)>),
}

/// Lock-free submission token tracking so deferred unmaps (`memory::unwrap_deferred`)
/// capture an exact FIFO ordering token without stalling on `flush_submits`.
static ENQUEUED_SEQ: AtomicU64 = AtomicU64::new(0);
static COMMITTED_SEQ: AtomicU64 = AtomicU64::new(0);
static FINISHED_SEQ: AtomicU64 = AtomicU64::new(0);
static COMMITTED_MAP: Mutex<VecDeque<(u64, u64)>> = Mutex::new(VecDeque::new());

fn record_committed_token(seq: u64, serial: u64) {
    if seq == 0 {
        return;
    }
    COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner()).push_back((seq, serial));
    COMMITTED_SEQ.fetch_max(seq, Ordering::Release);
}

/// Advances [`FINISHED_SEQ`] for all committed submission tokens whose Metal
/// command buffer serial has completed on the GPU.
pub(crate) fn advance_finished_tokens() {
    let Some(m) = super::metal() else { return };
    let done = m.completed();
    let mut advanced = 0u64;
    {
        let mut map = COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner());
        while map.front().is_some_and(|&(_, serial)| serial <= done) {
            if let Some((seq, _)) = map.pop_front() {
                advanced = advanced.max(seq);
            }
        }
    }
    if advanced != 0 {
        FINISHED_SEQ.fetch_max(advanced, Ordering::Release);
    }
}

/// Most recent FIFO token whose work has been observed to complete.
pub(super) fn finished_token() -> u64 {
    advance_finished_tokens();
    FINISHED_SEQ.load(Ordering::Acquire)
}

/// Monotonic token covering every GPU submission enqueued so far (zero locks/stalls).
pub(crate) fn pending_token() -> u64 {
    ENQUEUED_SEQ.load(Ordering::Acquire)
}

/// Whether all GPU work covered by `token` has completed on the GPU.
pub(crate) fn token_finished(token: u64) -> bool {
    if token == 0 || FINISHED_SEQ.load(Ordering::Acquire) >= token {
        return true;
    }
    advance_finished_tokens();
    FINISHED_SEQ.load(Ordering::Acquire) >= token
}

/// Resolves `token` to the Metal command-buffer serial that must complete before
/// all work up to `token` is done, flushing the submit queue only if `token` has
/// not yet been committed. Returns `None` if already finished.
pub(crate) fn serial_for_token(token: u64) -> Option<u64> {
    if token_finished(token) {
        return None;
    }
    if COMMITTED_SEQ.load(Ordering::Acquire) < token {
        flush_submits();
    }
    if token_finished(token) {
        return None;
    }
    let map = COMMITTED_MAP.lock().unwrap_or_else(|e| e.into_inner());
    map.iter().find(|&&(seq, _)| seq >= token).map(|&(_, serial)| serial)
}

struct CompletionState {
    /// By serial, in order.
    owed: VecDeque<(u64, Owed)>,
    last: u64,
}

static STATE: Mutex<State> = Mutex::new(State { refreshed: u64::MAX, held: Held::new() });
static SUBMIT: Mutex<VecDeque<SubmitJob>> = Mutex::new(VecDeque::new());
static SUBMIT_CV: Condvar = Condvar::new();
static PENDING_PRESENTS: Mutex<u64> = Mutex::new(0);
static PRESENT_CV: Condvar = Condvar::new();
static COMPLETION: Mutex<CompletionState> = Mutex::new(CompletionState { owed: VecDeque::new(), last: 0 });
/// Wakes the completion thread when something is owed, or work stays held.
static OWING: Condvar = Condvar::new();
static STREAM_ERRORS: AtomicU64 = AtomicU64::new(0);

/// While work stays held, the completion thread tests it again this often: a
/// title's CPU store may let it go with no call of ours (titles wait for the GPU
/// by reading a fence's memory), as the D3D12 path's 2 ms timer does.
const HELD_POLL: Duration = Duration::from_millis(1);
const IDLE_POLL: Duration = Duration::from_millis(50);
static HOLDING: AtomicBool = AtomicBool::new(false);
static POLL_RUNS: AtomicU64 = AtomicU64::new(0);

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn try_state() -> Option<std::sync::MutexGuard<'static, State>> {
    match STATE.try_lock() {
        Ok(s) => Some(s),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// At a present of frame `frame` (called on `macbox metal submit` or after
/// `flush_submits`, so all prior submissions are already committed): reaps
/// finished deferred frees.
fn note_present_on_submit(frame: u64) {
    if super::metal().is_none() {
        return;
    }
    let t0 = stats_timing_on().then(std::time::Instant::now);
    let last = COMPLETION.lock().unwrap_or_else(|e| e.into_inner()).last;
    super::memory::reap(frame, last);
    if let Some(t0) = t0 {
        REAP_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// Enqueues a present onto the async Metal submit worker so `PresentX` never
/// stalls the title's render thread waiting for command-buffer encoding or
/// drawable acquisition; runs synchronously only when attaching or refitting
/// the window layer (`macdrv->on_main_thread`) and caps async presents at 1.
pub(crate) fn present(
    frame: u64,
    size: Option<(u32, u32)>,
    texture: Option<Arc<super::texture::MetalTexture>>,
    overlay: Option<Arc<super::texture::MetalTexture>>,
) {
    let Some(m) = super::metal() else {
        return;
    };
    let needs_refit = !m.has_layer() || (frame.is_multiple_of(super::REFIT) && m.window_changed());
    if needs_refit {
        flush_submits();
        note_present_on_submit(frame);
        let tex_h = texture.as_ref().map_or(0, |t| t.handle);
        let ov_h = overlay.as_ref().map_or(0, |t| t.handle);
        m.present(frame, size, tex_h, ov_h, true);
        return;
    }
    {
        let mut pending = PENDING_PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
        while *pending >= 2 {
            pending = PRESENT_CV.wait(pending).unwrap_or_else(|e| e.into_inner());
        }
        *pending += 1;
    }
    enqueue_submit(SubmitJob::Present { frame, size, texture, overlay });
}

/// Diagnostic (`MACBOX_METAL_SYNC=1`, off by default): each submission
/// waits until the GPU ran it, so the GPU never lags the title.
fn sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MACBOX_METAL_SYNC"))
}

/// A memory value the title's waits read.
fn read(address: u64, bytes: u8) -> Option<u64> {
    let mut b = [0u8; 8];
    crate::host::read_into(address as *const u8, &mut b[..usize::from(bytes)]).then(|| u64::from_le_bytes(b))
}

fn enqueue_submit(mut job: SubmitJob) {
    workers();
    let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
    match &mut job {
        SubmitJob::Batch { seq, .. } | SubmitJob::Uploads { seq, .. } => {
            *seq = ENQUEUED_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
        }
        _ => {}
    }
    q.push_back(job);
    SUBMIT_CV.notify_one();
}

/// Waits until all queued submissions have been committed to the Metal command queue.
pub(crate) fn flush_submits() {
    if super::metal().is_none() {
        return;
    }
    workers();
    let pair = Arc::new((Mutex::new(false), Condvar::new()));
    {
        let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(SubmitJob::Sync(pair.clone()));
        SUBMIT_CV.notify_one();
    }
    let (lock, cv) = &*pair;
    let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
    while !*done {
        done = cv.wait(done).unwrap_or_else(|e| e.into_inner());
    }
}

/// Pays what every finished serial owes outside any queue lock; returns whether
/// anything was finished.
fn complete() -> bool {
    let Some(m) = super::metal() else { return false };
    advance_finished_tokens();
    let done = m.completed();
    let finished: Vec<Owed> = {
        let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        while c.owed.front().is_some_and(|(serial, _)| *serial <= done) {
            out.push(c.owed.pop_front().unwrap().1);
        }
        out
    };
    if finished.is_empty() {
        return false;
    }
    for owed in finished {
        pay(owed);
    }
    true
}

fn pay(owed: Owed) {
    let mut texbacks = Vec::new();
    for seg in &owed.segments {
        seg.finish_downloads();
        texbacks.extend_from_slice(&seg.texbacks);
    }
    if !texbacks.is_empty() {
        crate::texback::land_all_metal(&texbacks);
    }
    for (address, what, bytes) in owed.writes {
        what.write(address as *mut u8, bytes);
    }
    for (fence, value) in owed.signals {
        crate::fence::set(fence as This, value);
    }
    finish_pending(&owed.pending_ids);
}

/// Runs what may run, queueing ready batches to the async Metal submit worker:
/// the pieces it ran.
fn pump(s: &mut State) -> u32 {
    if super::metal().is_none() {
        return 0;
    }
    let State { held, .. } = s;
    let fence = |f: usize| pending_fence_value(f);
    let submit_chunk = |items: Vec<(SubmittedSegment, bool)>, word_count: usize| {
        let capacity = if word_count == 0 { 0 } else { word_count + items.len() - 1 };
        let mut batch_words: Vec<u64> = Vec::with_capacity(capacity);
        let mut keep_bytes: Vec<Vec<u128>> = Vec::new();
        let mut o = Owed::default();
        let mut any_commands = false;
        let mut pending_barrier = false;
        let trace = super::buffer_trace::enabled();
        // Hold `BUILDING.read` across `move_epoch` / address resolution AND
        // `enqueue_submit` so any concurrent `unwrap_deferred` (which takes
        // `BUILDING.write` before sampling `pending_token`) is guaranteed to
        // capture a token >= this batch's `seq`.
        let _building = super::memory::BUILDING.read().unwrap_or_else(|e| e.into_inner());
        let _wrap_cache = super::memory::WrapCacheGuard::enter();
        for (segment, need_barrier) in items {
            o.writes.extend_from_slice(&segment.after);
            let has_commands = !segment.stream.is_empty();
            if step_barrier(any_commands, &mut pending_barrier, need_barrier, has_commands) {
                batch_words.push(super::Stream::BARRIER_WORD);
            }
            if has_commands {
                // Depth/stencil textures with compute-writable twins: bring the side
                // this segment's first use needs up to date in submission order.
                let mut prelude = super::Stream::default();
                for u in &segment.twin_uses {
                    let Some(newer) = u.depth.twin_newer() else { continue };
                    let (to_depth, after) =
                        crate::list::metal::twin_submitted(u.first, u.late, u.last, newer.load(Ordering::Relaxed));
                    newer.store(after, Ordering::Relaxed);
                    if let Some(to_depth) = to_depth {
                        u.depth.record_twin_sync(to_depth, &mut prelude);
                    }
                }
                if !prelude.is_empty() {
                    batch_words.extend_from_slice(prelude.sealed());
                }
                // The title addresses it names, where they are mapped now;
                // skip re-resolution when none of this segment's pinned wraps
                // were unmapped since recording (and no clipped root view saw
                // an adjacent wrap arrive).
                let valid = {
                    let pins = segment.pins.lock().unwrap_or_else(|e| e.into_inner());
                    let valid = super::memory::segment_valid(&pins, segment.unmap_epoch, segment.grow_epoch);
                    if valid && trace {
                        o.trace_handles.extend(pins.handles());
                    }
                    valid
                };
                let resolved = if valid {
                    None
                } else {
                    let t0 = stats_timing_on().then(std::time::Instant::now);
                    let (res, resolved_pins) = super::memory::collecting(|| {
                        segment.stream.resolved(|va, len, root_view| {
                            if root_view { super::memory::resolve_root_view(va) } else { super::memory::resolve(va, len) }
                        })
                    });
                    if let Some(t0) = t0 {
                        RESOLVE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        RESOLVE_SEGS.fetch_add(1, Ordering::Relaxed);
                    }
                    o.pins.extend_from(resolved_pins);
                    if res.is_none() && trace {
                        let pins = segment.pins.lock().unwrap_or_else(|e| e.into_inner());
                        o.trace_handles.extend(pins.handles());
                    }
                    res
                };
                segment.expand_rects();
                if let Some((w, b)) = resolved {
                    batch_words.extend_from_slice(&w);
                    keep_bytes.push(b);
                } else {
                    batch_words.extend_from_slice(segment.stream.words());
                }
                any_commands = true;
            }
            o.segments.push(segment);
        }
        if !o.writes.is_empty() {
            let pid = record_pending(o.writes.clone(), Vec::new());
            o.pending_ids.push(pid);
        }
        enqueue_submit(SubmitJob::Batch { seq: 0, words: batch_words, keep_bytes, owed: o });
    };
    // Stream large batches as reasonably-sized command buffers: first chunk
    // smaller so the GPU wakes up in < 0.7 ms while `macbox metal submit`
    // encodes the rest in parallel, without over-splitting into tiny CBs.
    let submit_batch = |items: Vec<(SubmittedSegment, bool)>| {
        const FIRST_MAX_SEGS: usize = 16;
        const FIRST_MAX_WORDS: usize = 20_000;
        const NEXT_MAX_SEGS: usize = 48;
        const NEXT_MAX_WORDS: usize = 56_000;
        let mut chunk: Vec<(SubmittedSegment, bool)> = Vec::new();
        let mut non_empty = 0usize;
        let mut words = 0usize;
        let mut first = true;
        for (seg, barrier) in items {
            let w = seg.stream.words().len();
            let (max_segs, max_words) = if first { (FIRST_MAX_SEGS, FIRST_MAX_WORDS) } else { (NEXT_MAX_SEGS, NEXT_MAX_WORDS) };
            if w > 0 && non_empty > 0 && (non_empty >= max_segs || words + w > max_words) {
                submit_chunk(std::mem::take(&mut chunk), words);
                non_empty = 0;
                words = 0;
                first = false;
            }
            if w > 0 {
                non_empty += 1;
                words += w;
            }
            chunk.push((seg, barrier));
        }
        if !chunk.is_empty() {
            submit_chunk(chunk, words);
        }
    };
    let mut run = |_queue: usize, segments: Vec<SubmittedSegment>| {
        // Order separate command-list segments when concatenated into one
        // Metal command buffer (a no-op unless the previous segment ended in
        // dirty compute work, needed under concurrent compute encoders).
        submit_batch(segments.into_iter().map(|s| (s, true)).collect());
    };
    let mut run_joined = |_queue: Option<usize>, segments: Vec<(SubmittedSegment, bool)>| {
        submit_batch(segments.into_iter().map(|(s, _)| (s, true)).collect());
    };
    let leaves = |s: &SubmittedSegment, wait: &crate::hold::ValueWait| -> Option<Option<bool>> {
        let &(at, what, bytes) = s.after.iter().rev().find(|&&(at, _, n)| wait.reads(at, n as u64))?;
        Some(match what {
            Written::Value(v) if at == wait.address && bytes >= usize::from(wait.bytes) => wait.holds_for(v),
            _ => None,
        })
    };
    let cap = crate::hold::joined::cap();
    let can_join = |piece: &[(SubmittedSegment, bool)], _next: &SubmittedSegment| piece.len() < cap;
    let mut signal = |f: usize, value: u64| {
        let pending_id = record_pending(Vec::new(), vec![(f, value)]);
        enqueue_submit(SubmitJob::Signal { fence: f, value, pending_id });
    };
    // Bottom-of-pipe writes come only from finished serials: test again
    // after paying them.
    let mut finished = |_: &[crate::hold::ValueWait], _: &[&SubmittedSegment]| false;
    let pumped = held.pump(&mut World {
        read: &read,
        fence: &fence,
        run: &mut run,
        signal: &mut signal,
        owed: &mut finished,
        ahead: false,
        met_ahead: &|_| false,
        joining: Some(crate::hold::Joining {
            leaves: &leaves,
            pending_leaves: Some(&pending_leaves_check),
            can_join: &can_join,
            run: &mut run_joined,
        }),
    });
    let holding = !held.is_empty();
    if holding != HOLDING.swap(holding, Ordering::Relaxed) && holding {
        OWING.notify_one();
    }
    pumped.pieces
}

/// Adds `o` to what `serial` owes (after what it owes already).
fn owe(owed: &mut VecDeque<(u64, Owed)>, serial: u64, o: Owed) {
    match owed.back_mut() {
        Some((s, last)) if *s == serial => {
            last.writes.extend(o.writes);
            last.signals.extend(o.signals);
            last.pending_ids.extend(o.pending_ids);
            last.segments.extend(o.segments);
            last.pins.extend_from(o.pins);
            last.staging.extend(o.staging);
        }
        _ => owed.push_back((serial, o)),
    }
}

/// `ExecuteCommandLists` on queue `queue`: the lists' segments, held in
/// order behind their waits, then what may run.
pub(crate) fn execute(queue: This, lists: &[This]) {
    workers();
    let timed = stats_timing_on();
    if timed {
        EXEC_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    // Pay completed GPU work first so `finish_downloads` / `texback` writes
    // are visible to `sync_heaps` and `upload_viewed` on this same frame.
    let t0 = timed.then(std::time::Instant::now);
    complete();
    // Notify `watch` of any title-memory pages shaders wrote via the page table
    // so tracked descriptor heaps and textures refresh before this submission.
    super::pages::drain_bitmap();
    if let Some(t0) = t0 {
        COMPLETE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    // What the title wrote into its heaps as bytes, before the lists that
    // index them run (as the D3D12 path syncs before each submission).
    let t1 = timed.then(std::time::Instant::now);
    crate::descriptor::sync_heaps();
    if let Some(t1) = t1 {
        SYNC_HEAPS_NS.fetch_add(t1.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    upload_viewed();
    let mut s = state();
    for &list in lists {
        for segment in crate::list::metal::segments(list) {
            let waits = segment.waits.clone();
            s.held.push(queue as usize, Item::Segment(segment, waits));
        }
    }
    pump(&mut s);
}

/// CPU time in [`upload_viewed`] (ns).
static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);
static COMPLETE_NS: AtomicU64 = AtomicU64::new(0);
static SYNC_HEAPS_NS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_FULL_NS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_UNTRIED_NS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_UNTRIED_CALLS: AtomicU64 = AtomicU64::new(0);
static RESOLVE_NS: AtomicU64 = AtomicU64::new(0);
static RESOLVE_SEGS: AtomicU64 = AtomicU64::new(0);
static REAP_NS: AtomicU64 = AtomicU64::new(0);
static EXEC_CALLS: AtomicU64 = AtomicU64::new(0);
static SUBMIT_WAIT_NS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn stats_timing_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MACBOX_METAL_STATS").is_some_and(|v| v != "0"))
}

/// Takes per-frame CPU phase timings (only meaningful when `MACBOX_METAL_STATS` is set).
pub(crate) fn take_phase_stats(frames: f64) -> String {
    let f = frames.max(1.0);
    let comp = COMPLETE_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let sync = SYNC_HEAPS_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let up_full = UPLOAD_FULL_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let up_un = UPLOAD_UNTRIED_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let up_un_n = UPLOAD_UNTRIED_CALLS.swap(0, Ordering::Relaxed) as f64 / f;
    let res = RESOLVE_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let res_n = RESOLVE_SEGS.swap(0, Ordering::Relaxed) as f64 / f;
    let reap = REAP_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let exec_n = EXEC_CALLS.swap(0, Ordering::Relaxed) as f64 / f;
    let sub_wait = SUBMIT_WAIT_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let held_poll = POLL_RUNS.swap(0, Ordering::Relaxed) as f64 / f;
    format!(
        "exec={exec_n:.1} comp={comp:.2}ms sync={sync:.2}ms up_full={up_full:.2}ms up_un={up_un:.2}ms({up_un_n:.1}) resolve={res:.2}ms({res_n:.1}segs) reap={reap:.2}ms sub_wait={sub_wait:.2}ms held_poll={held_poll:.1}"
    )
}

/// The phase counters as they stand (ns): the submit worker's idle time,
/// full uploads, heap syncs, reaps, resolves and completions.
pub(crate) fn phase_sums() -> [u64; 6] {
    [&SUBMIT_WAIT_NS, &UPLOAD_FULL_NS, &SYNC_HEAPS_NS, &REAP_NS, &RESOLVE_NS, &COMPLETE_NS]
        .map(|c| c.load(Ordering::Relaxed))
}

/// The CPU time spent bringing viewed textures up to date since the last call.
pub(crate) fn take_upload_ns() -> u64 {
    UPLOAD_NS.swap(0, Ordering::Relaxed)
}

/// Once a frame, before the frame's first submission and outside the
/// queues' lock: the uploads the textures heaps view need, submitted first.
/// On later submissions in the same frame, also uploads any newly bound
/// untried CPU-fed textures so mid-frame `sync_heaps` does not leave them
/// blank for a frame.
/// Serializes `upload_viewed` so a concurrent `execute` thread waits until
/// the frame's `SubmitJob::Uploads` is enqueued before submitting its batch.
static UPLOAD_LOCK: Mutex<()> = Mutex::new(());

fn upload_viewed() {
    let _guard = UPLOAD_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let frame = crate::frame::current();
    let full = {
        let mut s = state();
        if s.refreshed == frame {
            false
        } else {
            s.refreshed = frame;
            true
        }
    };
    if !full && !super::texture::has_untried() && !crate::descriptor::metal::has_late() {
        return;
    }
    if super::metal().is_none() {
        return;
    }
    let started = std::time::Instant::now();
    let mut uploads = super::Stream::default();
    let mut staging = if full {
        super::texture::refresh_viewed(frame, &mut uploads)
    } else {
        super::texture::refresh_untried(frame, &mut uploads)
    };
    staging.extend(crate::descriptor::metal::take_late(&mut uploads));
    let elapsed = started.elapsed().as_nanos() as u64;
    UPLOAD_NS.fetch_add(elapsed, Ordering::Relaxed);
    if stats_timing_on() {
        if full {
            UPLOAD_FULL_NS.fetch_add(elapsed, Ordering::Relaxed);
        } else {
            UPLOAD_UNTRIED_NS.fetch_add(elapsed, Ordering::Relaxed);
            UPLOAD_UNTRIED_CALLS.fetch_add(1, Ordering::Relaxed);
        }
    }
    if uploads.is_empty() {
        return;
    }
    enqueue_submit(SubmitJob::Uploads { seq: 0, stream: uploads, staging });
}

/// A queue's `Signal`: behind what the queue holds, else once what was
/// submitted has run.
pub(crate) fn signal(queue: This, fence: This, value: u64) {
    workers();
    complete();
    let mut s = state();
    if s.held.holds_work(queue as usize) {
        crate::fence::keep(fence);
        s.held.push(queue as usize, Item::Signal(fence as usize, value));
        pump(&mut s);
    } else {
        let pending_id = record_pending(Vec::new(), vec![(fence as usize, value)]);
        enqueue_submit(SubmitJob::Signal { fence: fence as usize, value, pending_id });
    }
}

/// A queue's fence `Wait`: the queue's later work waits for the value.
pub(crate) fn wait(queue: This, fence: This, value: u64) {
    if crate::fence::value(fence) >= value {
        return;
    }
    complete();
    let mut s = state();
    s.held.push(queue as usize, Item::FenceWait(fence as usize, value));
    pump(&mut s);
}

/// Runs what may run now (PresentX, a fence's CPU Signal).
pub(crate) fn run_ready() {
    complete();
    let mut s = state();
    pump(&mut s);
}

/// [`run_ready`]'s pump unless another thread is at it (a title polling a fence).
pub(crate) fn run_ready_if_free() {
    if let Some(mut s) = try_state() {
        pump(&mut s);
    }
}

/// Tests: `segment` held on `queue` behind its waits, then a pump.
#[cfg(test)]
pub(crate) fn hold(queue: usize, segment: Arc<crate::list::metal::Segment>) {
    workers();
    let mut s = state();
    let waits = segment.waits.clone();
    s.held.push(queue, Item::Segment(SubmittedSegment::new(segment), waits));
    pump(&mut s);
}

/// Tests: whether `queue` holds work.
#[cfg(test)]
pub(crate) fn holds(queue: usize) -> bool {
    state().held.holds_work(queue)
}

/// Starts, once, the dedicated Metal submit worker and completion worker.
fn workers() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new().name("macbox metal submit".into()).spawn(|| {
            let Some(m) = super::metal() else { return };
            loop {
                let job = {
                    let mut q = SUBMIT.lock().unwrap_or_else(|e| e.into_inner());
                    if q.is_empty() {
                        let tw = stats_timing_on().then(std::time::Instant::now);
                        while q.is_empty() {
                            q = SUBMIT_CV.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        if let Some(tw) = tw {
                            SUBMIT_WAIT_NS.fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                    }
                    let first = q.pop_front().unwrap();
                    // `execute` enqueues its batch right after its uploads: wait
                    // for it rather than commit the uploads alone.
                    if matches!(first, SubmitJob::Uploads { .. }) && q.is_empty() {
                        q = SUBMIT_CV.wait_timeout(q, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner()).0;
                    }
                    // Coalesce an Uploads job with an immediately-following non-empty Batch,
                    // and coalesce back-to-back queued non-empty Batches up to 56k words so
                    // steady-state CB count stays low while an idle queue still commits immediately.
                    let mut job = match first {
                        SubmitJob::Uploads { seq: up_seq, mut stream, staging }
                            if matches!(q.front(), Some(SubmitJob::Batch { words, .. }) if !words.is_empty()) =>
                        {
                            let Some(SubmitJob::Batch { seq: b_seq, words, keep_bytes, mut owed }) = q.pop_front() else {
                                unreachable!()
                            };
                            let up = stream.sealed();
                            let mut combined = Vec::with_capacity(up.len() + 1 + words.len());
                            combined.extend_from_slice(up);
                            combined.push(super::Stream::BARRIER_WORD);
                            combined.extend_from_slice(&words);
                            owed.staging.extend(staging);
                            SubmitJob::Batch { seq: up_seq.max(b_seq), words: combined, keep_bytes, owed }
                        }
                        other => other,
                    };
                    if let SubmitJob::Batch { ref mut seq, ref mut words, ref mut keep_bytes, ref mut owed } = job
                        && !words.is_empty()
                    {
                        const MAX_MERGED_WORDS: usize = 96_000;
                        while matches!(
                            q.front(),
                            Some(SubmitJob::Batch { words: next, .. })
                                if !next.is_empty() && words.len() + next.len() <= MAX_MERGED_WORDS
                        ) {
                            let Some(SubmitJob::Batch { seq: next_seq, words: next_words, keep_bytes: next_keep, owed: next_owed }) =
                                q.pop_front()
                            else {
                                unreachable!()
                            };
                            *seq = (*seq).max(next_seq);
                            words.push(super::Stream::BARRIER_WORD);
                            words.extend_from_slice(&next_words);
                            keep_bytes.extend(next_keep);
                            owed.writes.extend(next_owed.writes);
                            owed.signals.extend(next_owed.signals);
                            owed.pending_ids.extend(next_owed.pending_ids);
                            owed.segments.extend(next_owed.segments);
                            owed.pins.extend_from(next_owed.pins);
                            owed.trace_handles.extend(next_owed.trace_handles);
                            owed.staging.extend(next_owed.staging);
                        }
                    }
                    job
                };
                match job {
                    SubmitJob::Batch { seq, words, keep_bytes, owed } => {
                        if words.is_empty() {
                            let (pay_now, last) = {
                                let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                                let last = c.last;
                                let p = if can_pay_immediately(&c.owed, m.completed(), last) {
                                    Some(owed)
                                } else {
                                    owe(&mut c.owed, last, owed);
                                    OWING.notify_one();
                                    None
                                };
                                (p, last)
                            };
                            record_committed_token(seq, last);
                            if let Some(owed) = pay_now {
                                pay(owed);
                                let mut s = state();
                                pump(&mut s);
                            }
                            continue;
                        }
                        let res = m.submit_words(&words);
                        let mut owed = owed;
                        drop(keep_bytes);
                        let serial = match res {
                            Ok(serial) => {
                                if super::buffer_trace::enabled() {
                                    let mut recorded = std::mem::take(&mut owed.trace_handles);
                                    recorded.sort_unstable();
                                    recorded.dedup();
                                    super::buffer_trace::submitted(
                                        recorded.into_iter().chain(owed.pins.handles()),
                                        serial,
                                    );
                                }
                                if sync() {
                                    m.wait(serial, Duration::from_secs(2));
                                }
                                Some(serial)
                            }
                            Err(bad) => {
                                if STREAM_ERRORS.fetch_add(1, Ordering::Relaxed) == 0 {
                                    tracing::error!(word = bad, "metal: a recorded stream did not decode");
                                }
                                None
                            }
                        };
                        let s = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            let s = match serial {
                                Some(s) => {
                                    c.last = c.last.max(s);
                                    s
                                }
                                None => c.last,
                            };
                            owed.serial = s;
                            owe(&mut c.owed, s, owed);
                            OWING.notify_one();
                            s
                        };
                        record_committed_token(seq, s);
                    }
                    SubmitJob::Uploads { seq, mut stream, staging } => {
                        let res = m.submit(&mut stream);
                        let s = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            match res {
                                Ok(serial) => {
                                    c.last = c.last.max(serial);
                                    owe(&mut c.owed, serial, Owed { staging, ..Default::default() });
                                    OWING.notify_one();
                                    serial
                                }
                                Err(_) => c.last,
                            }
                        };
                        record_committed_token(seq, s);
                    }
                    SubmitJob::Signal { fence, value, pending_id } => {
                        let immediate = {
                            let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                            if can_pay_immediately(&c.owed, m.completed(), c.last) {
                                true
                            } else {
                                let last = c.last;
                                owe(
                                    &mut c.owed,
                                    last,
                                    Owed {
                                        signals: vec![(fence, value)],
                                        pending_ids: vec![pending_id],
                                        ..Default::default()
                                    },
                                );
                                OWING.notify_one();
                                false
                            }
                        };
                        if immediate {
                            crate::fence::set(fence as This, value);
                            finish_pending(&[pending_id]);
                        }
                    }
                    SubmitJob::Present { frame, size, texture, overlay } => {
                        note_present_on_submit(frame);
                        let tex_h = texture.as_ref().map_or(0, |t| t.handle);
                        let ov_h = overlay.as_ref().map_or(0, |t| t.handle);
                        m.present(frame, size, tex_h, ov_h, false);
                        drop(texture);
                        drop(overlay);
                        let mut pending = PENDING_PRESENTS.lock().unwrap_or_else(|e| e.into_inner());
                        *pending = pending.saturating_sub(1);
                        PRESENT_CV.notify_all();
                    }
                    SubmitJob::Sync(pair) => {
                        let (lock, cv) = &*pair;
                        let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                        *done = true;
                        cv.notify_all();
                    }
                }
            }
        });
        let _ = std::thread::Builder::new().name("macbox metal completion".into()).spawn(|| {
            let Some(m) = super::metal() else { return };
            loop {
                let next = {
                    let mut c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                    while c.owed.is_empty() {
                        let poll = if HOLDING.load(Ordering::Relaxed) { HELD_POLL } else { IDLE_POLL };
                        c = OWING.wait_timeout(c, poll).unwrap_or_else(|e| e.into_inner()).0;
                        if c.owed.is_empty() && HOLDING.load(Ordering::Relaxed) {
                            drop(c);
                            // Held work whose waits a title store may meet.
                            if let Some(mut s) = try_state() {
                                POLL_RUNS.fetch_add(u64::from(pump(&mut s)), Ordering::Relaxed);
                            }
                            c = COMPLETION.lock().unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    c.owed.front().map_or(0, |(serial, _)| *serial)
                };
                m.wait(next, Duration::from_millis(100));
                if complete() {
                    let mut s = state();
                    pump(&mut s);
                }
            }
        });
    });
}

/// Carries a segment boundary's `need_barrier` across empty segments so a
/// barrier requested on an empty segment still fires before the next non-empty
/// segment in the same batch.
fn step_barrier(any_commands: bool, pending_barrier: &mut bool, need_barrier: bool, has_commands: bool) -> bool {
    if need_barrier {
        *pending_barrier = true;
    }
    if !has_commands {
        return false;
    }
    let emit = any_commands && *pending_barrier;
    *pending_barrier = false;
    emit
}

/// Empty batches and fence signals may pay immediately only once both the GPU
/// has reached `last` and no earlier serial's writes/signals are still queued
/// in `owed` waiting for the completion thread to pay them.
fn can_pay_immediately(owed: &VecDeque<(u64, Owed)>, completed: u64, last: u64) -> bool {
    owed.is_empty() && completed >= last
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_segment_carries_barrier_to_next_non_empty_segment() {
        let mut any_commands = false;
        let mut pending = false;

        // First non-empty segment: no prior commands -> no barrier emitted.
        assert!(!step_barrier(any_commands, &mut pending, true, true));
        any_commands = true;
        assert!(!pending);

        // Empty segment requests a barrier: nothing emitted yet, carried forward.
        assert!(!step_barrier(any_commands, &mut pending, true, false));
        assert!(pending);

        // Second empty segment without its own barrier keeps pending set.
        assert!(!step_barrier(any_commands, &mut pending, false, false));
        assert!(pending);

        // Next non-empty segment (even with need_barrier=false) emits the carried barrier.
        assert!(step_barrier(any_commands, &mut pending, false, true));
        assert!(!pending);

        // Following non-empty segment without a barrier emits none.
        assert!(!step_barrier(any_commands, &mut pending, false, true));
    }

    #[test]
    fn fifo_completion_waits_while_earlier_owed_entries_remain_unpaid() {
        let mut owed = VecDeque::new();
        assert!(can_pay_immediately(&owed, 5, 5));
        assert!(!can_pay_immediately(&owed, 4, 5));

        // Even once GPU completed >= last, queued unpaid writes/signals must go first.
        owe(&mut owed, 5, Owed { signals: vec![(1, 10)], ..Default::default() });
        assert!(!can_pay_immediately(&owed, 5, 5));
        assert!(!can_pay_immediately(&owed, 99, 5));

        owed.pop_front();
        assert!(can_pay_immediately(&owed, 5, 5));
    }
}
