//! Work queued for the Metal cache reaper and its optional manual trigger.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

pub(crate) const TEXTURES: u8 = 1 << 0;
pub(crate) const SPANS: u8 = 1 << 1;
pub(crate) const TYPED_VIEWS: u8 = 1 << 2;
pub(crate) const BURIED_PINS: u8 = 1 << 3;

pub(crate) fn due(frame: u64, pressure: bool, buried_pins: bool) -> u8 {
    if frame == 0 {
        return 0;
    }
    let mut work = match frame % 30 {
        0 => TEXTURES,
        10 => SPANS,
        20 => TYPED_VIEWS,
        15 if pressure => TEXTURES,
        25 if pressure => SPANS,
        _ => 0,
    };
    if buried_pins && frame.is_multiple_of(4) {
        work |= BURIED_PINS;
    }
    work
}

pub(crate) fn may_trim_texture(pinned: bool, live_slots: usize, owners: usize) -> bool {
    !pinned && live_slots == 0 && owners == 1
}

const PRESSURE_INTERVAL: Duration = Duration::from_secs(2);
const IDLE_AGE: Duration = Duration::from_secs(5);

/// Map elapsed idle time back to frame IDs without putting a clock read on
/// every texture access. A low frame rate therefore cannot keep old entries
/// warm for minutes by itself.
#[derive(Default)]
pub(crate) struct PressureTrim {
    frames: VecDeque<(Instant, u64)>,
}

impl PressureTrim {
    pub(crate) fn cutoff(
        &mut self,
        now: Instant,
        frame: u64,
        allocated: u64,
        working_set: u64,
    ) -> Option<u64> {
        if self
            .frames
            .back()
            .is_some_and(|&(at, _)| now.saturating_duration_since(at) < PRESSURE_INTERVAL)
        {
            return None;
        }
        let mut old_frame = None;
        while self
            .frames
            .front()
            .is_some_and(|&(at, _)| now.saturating_duration_since(at) >= IDLE_AGE)
        {
            old_frame = self.frames.pop_front().map(|(_, frame)| frame);
        }
        self.frames.push_back((now, frame));
        if working_set == 0 || allocated < working_set - working_set / 12 {
            return None;
        }
        old_frame
            .map(|old| old.min(frame.saturating_sub(1)))
            .filter(|&old| old > 0)
    }
}

pub(crate) const TRIM_POLL: Duration = Duration::from_secs(1);

pub(crate) struct TrimRequest {
    path: PathBuf,
    modified: Option<SystemTime>,
    last_poll: Instant,
}

fn modified(path: &Path) -> Option<SystemTime> {
    let info = path.metadata().ok()?;
    if !info.is_file() {
        return None;
    }
    info.modified().ok()
}

impl TrimRequest {
    pub(crate) fn new(path: PathBuf, now: Instant) -> Self {
        Self {
            modified: modified(&path),
            path,
            last_poll: now,
        }
    }

    /// Observe a new or touched file once. A file left by a previous run
    /// supplies the baseline timestamp, and stays where it is.
    pub(crate) fn take(&mut self, now: Instant) -> bool {
        if now.saturating_duration_since(self.last_poll) < TRIM_POLL {
            return false;
        }
        self.last_poll = now;
        let current = modified(&self.path);
        let previous = std::mem::replace(&mut self.modified, current);
        current.is_some() && current != previous
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{File, FileTimes};

    #[test]
    fn a_newer_frame_does_not_erase_queued_cleanup() {
        let mut work = due(30, false, false);
        work |= due(31, false, false);
        work |= due(40, false, true);
        work |= due(50, false, false);
        assert_eq!(work, TEXTURES | SPANS | TYPED_VIEWS | BURIED_PINS);
        assert_eq!(due(0, true, true), 0);
        assert_eq!(due(15, false, false), 0);
        assert_eq!(due(15, true, false), TEXTURES);
        assert_eq!(due(25, true, false), SPANS);
    }

    #[test]
    fn a_trim_only_takes_reloadable_textures_owned_by_the_cache() {
        assert!(may_trim_texture(false, 0, 1));
        assert!(!may_trim_texture(true, 0, 1));
        assert!(!may_trim_texture(false, 1, 1));
        assert!(!may_trim_texture(false, 0, 2));
    }

    #[test]
    fn pressure_trims_old_frames_even_when_play_is_slow() {
        let start = Instant::now();
        let mut trim = PressureTrim::default();
        let mut sample = |seconds, frame, allocated, capacity| {
            trim.cutoff(
                start + Duration::from_secs(seconds),
                frame,
                allocated,
                capacity,
            )
        };
        assert_eq!(sample(0, 1, 50, 120), None);
        assert_eq!(sample(2, 5, 115, 120), None);
        assert_eq!(sample(4, 9, 115, 120), None);
        assert_eq!(sample(6, 13, 115, 120), Some(1));
        assert_eq!(sample(7, 14, 115, 120), None);
        assert_eq!(sample(8, 16, 109, 120), None);
        assert_eq!(sample(10, 20, 110, 120), Some(9));
        assert_eq!(sample(12, 24, 115, 0), None);
    }

    #[test]
    fn pressure_does_not_trim_the_current_frame_after_a_pause() {
        let start = Instant::now();
        let mut trim = PressureTrim::default();
        assert_eq!(trim.cutoff(start, 42, 115, 120), None);
        assert_eq!(
            trim.cutoff(start + Duration::from_secs(10), 42, 115, 120),
            Some(41)
        );
    }

    #[test]
    fn touching_the_file_requests_one_cleanup_without_removing_it() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("trim");
        let file = File::create(&path).unwrap();
        let first = SystemTime::UNIX_EPOCH + Duration::from_secs(60);
        file.set_times(FileTimes::new().set_modified(first))
            .unwrap();
        drop(file);

        let start = Instant::now();
        let mut trigger = TrimRequest::new(path.clone(), start);
        assert!(!trigger.take(start + TRIM_POLL));
        let file = File::options().write(true).open(&path).unwrap();
        file.set_times(FileTimes::new().set_modified(first + TRIM_POLL))
            .unwrap();
        assert!(!trigger.take(start + TRIM_POLL + Duration::from_millis(1)));
        assert!(trigger.take(start + TRIM_POLL * 2));
        assert!(!trigger.take(start + TRIM_POLL * 3));
        assert!(path.is_file());
    }
}
