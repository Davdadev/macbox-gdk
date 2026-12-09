//! Opt-in bookkeeping for Metal buffer lifetimes. This owns metadata only.

use std::collections::{BTreeMap, HashMap};
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::{Handle, Metal};
use crate::ranges::Ranges;

pub(super) static OOMS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| crate::switch::on("MACBOX_METAL_BUFFER_TRACE"))
}

#[derive(Default)]
struct State {
    next_id: u64,
    buffers: HashMap<Handle, Buffer>,
    section_handles: HashMap<u64, Handle>,
    aliases: BTreeMap<usize, Alias>,
}

struct Buffer {
    id: u64,
    backing_bytes: usize,
    allocated_bytes: u64,
    kind: Kind,
    last_pinned_serial: u64,
    release_queued: Option<(u64, Instant)>,
}

enum Kind {
    Shared {
        pooled: bool,
        section: Option<Section>,
    },
    Wrap(WrapInfo),
}

#[derive(Clone)]
struct WrapInfo {
    start: usize,
    source: &'static Location<'static>,
    sections: Vec<(u64, usize)>,
}

#[derive(Default)]
struct Section {
    unmapped_aliases: u64,
    last_unmap_frame: Option<u64>,
    last_unmap_token: u64,
    pending: Option<(u64, Instant)>,
}

struct Alias {
    handle: Handle,
    offset: usize,
    len: usize,
}

fn state() -> MutexGuard<'static, State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

impl State {
    fn insert(&mut self, handle: Handle, backing_bytes: usize, allocated_bytes: u64, kind: Kind) {
        self.next_id += 1;
        self.buffers.insert(
            handle,
            Buffer {
                id: self.next_id,
                backing_bytes,
                allocated_bytes,
                kind,
                last_pinned_serial: 0,
                release_queued: None,
            },
        );
    }
}

pub(super) fn shared(handle: Handle, bytes: usize, allocated_bytes: u64, pooled: bool) {
    if enabled() {
        state().insert(
            handle,
            bytes,
            allocated_bytes,
            Kind::Shared {
                pooled,
                section: None,
            },
        );
    }
}

pub(crate) fn physical_section(handle: Handle) {
    if !enabled() {
        return;
    }
    let mut state = state();
    if let Some(Buffer {
        id,
        kind: Kind::Shared { section, .. },
        ..
    }) = state.buffers.get_mut(&handle)
    {
        *section = Some(Section::default());
        let id = *id;
        state.section_handles.insert(id, handle);
    }
}

pub(super) fn mapped(handle: Handle, at: usize, offset: usize, len: usize) {
    if enabled() {
        state().aliases.insert(
            at,
            Alias {
                handle,
                offset,
                len,
            },
        );
    }
}

pub(super) fn wrapped(
    handle: Handle,
    at: usize,
    len: usize,
    allocated_bytes: u64,
    source: &'static Location<'static>,
) {
    if !enabled() {
        return;
    }
    let mut state = state();
    // Only known physical aliases overlapping this CPU range at creation
    // are attributed. Distinct untracked virtual addresses can alias too.
    let start = state
        .aliases
        .range(..=at)
        .next_back()
        .map_or(at, |(&base, _)| base);
    let end = at.saturating_add(len);
    let mut sections = BTreeMap::<u64, Ranges>::new();
    for (&base, alias) in state.aliases.range(start..end) {
        let lo = at.max(base);
        let hi = end.min(base.saturating_add(alias.len));
        if lo < hi
            && let Some(backing) = state.buffers.get(&alias.handle)
        {
            sections.entry(backing.id).or_default().insert(
                alias.offset + (lo - base),
                alias.offset + (hi - base),
                0,
            );
        }
    }
    let sections = sections
        .into_iter()
        .map(|(id, ranges)| (id, ranges.total_len()))
        .collect();
    state.insert(
        handle,
        len,
        allocated_bytes,
        Kind::Wrap(WrapInfo {
            start: at,
            source,
            sections,
        }),
    );
}

pub(super) fn unmapped(addresses: &[usize], token: u64) {
    if addresses.is_empty() {
        return;
    }
    let now = Instant::now();
    let frame = crate::frame::current();
    let mut state = state();
    for at in addresses {
        let Some(alias) = state.aliases.remove(at) else {
            continue;
        };
        let Some(Buffer {
            kind:
                Kind::Shared {
                    section: Some(section),
                    ..
                },
            ..
        }) = state.buffers.get_mut(&alias.handle)
        else {
            continue;
        };
        section.unmapped_aliases += 1;
        section.last_unmap_frame = Some(frame);
        section.last_unmap_token = token;
        if token != 0 {
            let (previous, queued) = section.pending.unwrap_or((0, now));
            section.pending = Some((previous.max(token), queued));
        }
    }
}

pub(super) fn submitted(handles: impl Iterator<Item = Handle>, serial: u64) {
    let mut state = state();
    let mut wrapped_sections = Vec::new();
    for handle in handles {
        if let Some(buffer) = state.buffers.get_mut(&handle) {
            buffer.last_pinned_serial = buffer.last_pinned_serial.max(serial);
            if let Kind::Wrap(WrapInfo { sections, .. }) = &buffer.kind {
                wrapped_sections.extend(sections.iter().map(|&(id, _)| id));
            }
        }
    }
    for id in wrapped_sections {
        if let Some(&handle) = state.section_handles.get(&id)
            && let Some(backing) = state.buffers.get_mut(&handle)
        {
            backing.last_pinned_serial = backing.last_pinned_serial.max(serial);
        }
    }
}

pub(super) fn release_queued(handle: Handle, waits_for_pins: bool) {
    if !enabled() {
        return;
    }
    let frame = crate::frame::current();
    let section = {
        let mut state = state();
        let Some(buffer) = state.buffers.get_mut(&handle) else {
            return;
        };
        buffer.release_queued = Some((frame, Instant::now()));
        matches!(
            buffer.kind,
            Kind::Shared {
                section: Some(_),
                ..
            }
        )
        .then_some(buffer.id)
    };
    if let Some(section) = section {
        tracing::info!(
            section,
            frame,
            waits_for_pins,
            "Metal buffer trace release queued"
        );
    }
}

/// Take the old handle's metadata before calling into the bridge, so pointer
/// reuse by a racing allocation cannot remove the new buffer's trace record.
pub(super) fn before_release(handle: Handle) -> Option<ReleasedSection> {
    if !enabled() {
        return None;
    }
    let mut state = state();
    let buffer = state.buffers.remove(&handle)?;
    if let Kind::Shared {
        section: Some(section),
        ..
    } = buffer.kind
    {
        state.section_handles.remove(&buffer.id);
        return Some(ReleasedSection {
            id: buffer.id,
            last_pinned_serial: buffer.last_pinned_serial,
            release_queued: buffer.release_queued,
            token: section.pending.map_or(0, |(token, _)| token),
        });
    }
    None
}

pub(super) struct ReleasedSection {
    id: u64,
    last_pinned_serial: u64,
    release_queued: Option<(u64, Instant)>,
    token: u64,
}

impl ReleasedSection {
    pub(super) fn log(self, completed_serial: u64) {
        let (queued_frame, queued_ms) = queue_age(self.release_queued);
        tracing::info!(
            section = self.id,
            last_pinned_serial = self.last_pinned_serial,
            queued_frame,
            queued_ms,
            token = self.token,
            completed_serial,
            frame = crate::frame::current(),
            "Metal buffer trace bridge reference released"
        );
    }
}

fn queue_age(queued: Option<(u64, Instant)>) -> (u64, u128) {
    queued.map_or((0, 0), |(frame, at)| (frame, at.elapsed().as_millis()))
}

struct SectionSample {
    backing_bytes: usize,
    id: u64,
    allocated_bytes: u64,
    pooled: bool,
    live_aliases: usize,
    unique_bytes: usize,
    unmapped_aliases: u64,
    last_unmap_frame: Option<u64>,
    last_unmap_token: u64,
    pending: Option<(u64, Instant)>,
    last_pinned_serial: u64,
    release_queued: Option<(u64, Instant)>,
}

impl SectionSample {
    fn log(self) {
        let (pending_token, pending_ms) = queue_age(self.pending);
        let (queued_frame, queued_ms) = queue_age(self.release_queued);
        tracing::info!(
            section = self.id, backing_bytes = self.backing_bytes, allocated_bytes = self.allocated_bytes,
            pooled = self.pooled, live_aliases = self.live_aliases, unique_bytes = self.unique_bytes,
            unmapped_aliases = self.unmapped_aliases, last_unmap_frame = ?self.last_unmap_frame,
            last_unmap_token = self.last_unmap_token, pending_token, pending_ms,
            last_pinned_serial = self.last_pinned_serial, queued_frame, queued_ms,
            "Metal buffer trace physical section"
        );
    }
}

struct WrapSample {
    id: u64,
    backing_bytes: usize,
    allocated_bytes: u64,
    last_pinned_serial: u64,
    info: WrapInfo,
}

impl WrapSample {
    fn log(self) {
        let named_bytes =
            super::pages::named_bytes(self.info.start as u64, self.backing_bytes as u64);
        tracing::info!(
            buffer = self.id, allocated_bytes = self.allocated_bytes, backing_bytes = self.backing_bytes,
            source = %self.info.source, named_bytes, last_pinned_serial = self.last_pinned_serial,
            known_backings = ?self.info.sections, "Metal buffer trace wrapped"
        );
    }
}

fn sample(metal: &Metal, previous_ooms: u64, ooms: u64) {
    let (sections, mut shared, mut wraps, wrap_count, wrap_bytes) = {
        let state = state();
        let mut mapped = HashMap::<Handle, Vec<(usize, usize)>>::new();
        for alias in state.aliases.values() {
            mapped
                .entry(alias.handle)
                .or_default()
                .push((alias.offset, alias.offset + alias.len));
        }
        let mut sections = Vec::new();
        let mut shared = Vec::new();
        let mut wraps = Vec::new();
        let mut wrap_count = 0;
        let mut wrap_bytes = 0;
        for (&handle, buffer) in &state.buffers {
            match &buffer.kind {
                Kind::Shared { pooled, section } => {
                    if !pooled {
                        shared.push((buffer.allocated_bytes, buffer.id, section.is_some()));
                    }
                    if let Some(section) = section {
                        let ranges = mapped.remove(&handle).unwrap_or_default();
                        sections.push((
                            ranges,
                            SectionSample {
                                backing_bytes: buffer.backing_bytes,
                                id: buffer.id,
                                allocated_bytes: buffer.allocated_bytes,
                                pooled: *pooled,
                                live_aliases: 0,
                                unique_bytes: 0,
                                unmapped_aliases: section.unmapped_aliases,
                                last_unmap_frame: section.last_unmap_frame,
                                last_unmap_token: section.last_unmap_token,
                                pending: section.pending,
                                last_pinned_serial: buffer.last_pinned_serial,
                                release_queued: buffer.release_queued,
                            },
                        ));
                    }
                }
                Kind::Wrap(info) => {
                    wrap_count += 1;
                    wrap_bytes += buffer.allocated_bytes;
                    wraps.push(WrapSample {
                        id: buffer.id,
                        backing_bytes: buffer.backing_bytes,
                        allocated_bytes: buffer.allocated_bytes,
                        last_pinned_serial: buffer.last_pinned_serial,
                        info: info.clone(),
                    });
                }
            }
        }
        (sections, shared, wraps, wrap_count, wrap_bytes)
    };

    shared.sort_unstable_by(|a, b| b.cmp(a));
    wraps.sort_unstable_by_key(|wrap| std::cmp::Reverse((wrap.allocated_bytes, wrap.id)));
    let completed_serial = metal.completed();
    let allocated_bytes = super::allocated_bytes();
    let working_set_bytes = super::working_set();
    let frame = crate::frame::current();
    let standalone_bytes: u64 = shared.iter().map(|entry| entry.0).sum();
    tracing::info!(
        frame,
        previous_ooms,
        ooms,
        completed_serial,
        allocated_bytes,
        working_set_bytes,
        physical_sections = sections.len(),
        standalone_buffers = shared.len(),
        standalone_bytes,
        wrap_count,
        wrap_bytes,
        "Metal buffer trace snapshot"
    );
    let mut sections = sections;
    sections.sort_unstable_by_key(|(_, section)| section.id);
    for (mut ranges, mut section) in sections {
        section.live_aliases = ranges.len();
        ranges.sort_unstable();
        let mut unique = Ranges::default();
        for (start, end) in ranges {
            unique.insert(start, end, 0);
        }
        section.unique_bytes = unique.total_len();
        section.log();
    }
    for (allocated_bytes, buffer, physical) in shared.into_iter().take(8) {
        tracing::info!(
            buffer,
            allocated_bytes,
            physical,
            "Metal buffer trace standalone"
        );
    }
    for wrap in wraps.into_iter().take(8) {
        wrap.log();
    }
}

fn report_drained(finished: u64, completed_serial: u64) {
    let mut drained = Vec::new();
    {
        let mut state = state();
        for buffer in state.buffers.values_mut() {
            if let Kind::Shared {
                section: Some(section),
                ..
            } = &mut buffer.kind
                && let Some((token, queued)) = section.pending
                && token <= finished
            {
                section.pending = None;
                drained.push((buffer.id, token, queued.elapsed().as_millis()));
            }
        }
    }
    for (section, token, elapsed_ms) in drained {
        tracing::info!(
            section,
            token,
            elapsed_ms,
            completed_serial,
            "Metal buffer trace unmap work completed"
        );
    }
}

pub(super) fn start() {
    if !enabled() {
        return;
    }
    if let Err(error) = std::thread::Builder::new()
        .name("macbox metal buffer trace".into())
        .spawn(|| {
            let Some(metal) = super::metal() else { return };
            let mut next_sample = Instant::now();
            let mut last_ooms = 0;
            loop {
                report_drained(super::queue::finished_token(), metal.completed());
                let now = Instant::now();
                let ooms = OOMS.load(Ordering::Acquire);
                if now >= next_sample || ooms != last_ooms {
                    sample(metal, last_ooms, ooms);
                    last_ooms = ooms;
                    next_sample = now + Duration::from_secs(5);
                }
                std::thread::sleep(Duration::from_millis(250));
            }
        })
    {
        tracing::warn!(%error, "could not start Metal buffer trace");
    }
}
