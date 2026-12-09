//! Short-lived attachment load hints for already-created textures.

use std::sync::{Arc, Weak};

pub(crate) struct DiscardHints<T> {
    position: usize,
    textures: Vec<Weak<T>>,
}

impl<T> Default for DiscardHints<T> {
    fn default() -> Self {
        Self { position: 0, textures: Vec::new() }
    }
}

impl<T> DiscardHints<T> {
    pub(crate) fn record(&mut self, position: usize, texture: &Arc<T>) {
        if self.position != position {
            self.clear();
            self.position = position;
        }
        let identity = Arc::as_ptr(texture);
        if !self.textures.iter().any(|hint| hint.as_ptr() == identity) {
            self.textures.push(Arc::downgrade(texture));
        }
    }

    pub(crate) fn clear(&mut self) {
        self.textures.clear();
    }

    /// A later command could have repopulated the texture through a copy,
    /// compute dispatch or alias. Use hints only at the same stream position.
    pub(crate) fn take_at(&mut self, position: usize) -> Vec<Weak<T>> {
        if self.position != position {
            self.clear();
        }
        std::mem::take(&mut self.textures)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_intervening_gpu_command_invalidates_the_hint() {
        let texture = Arc::new(1);
        let mut hints = DiscardHints::default();
        hints.record(12, &texture);
        assert!(hints.take_at(20).is_empty());
    }

    #[test]
    fn recording_a_discard_does_not_keep_the_texture_alive() {
        let texture = Arc::new(1);
        let mut hints = DiscardHints::default();
        hints.record(12, &texture);
        hints.record(12, &texture);
        let hints = hints.take_at(12);
        assert_eq!(hints.len(), 1);
        assert_eq!(Arc::strong_count(&texture), 1);
        drop(texture);
        assert!(hints[0].upgrade().is_none());
    }

    #[test]
    fn a_new_discard_replaces_hints_from_an_earlier_command_position() {
        let a = Arc::new(1);
        let b = Arc::new(2);
        let mut hints = DiscardHints::default();
        hints.record(12, &a);
        hints.record(20, &b);
        let hints = hints.take_at(20);
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].as_ptr(), Arc::as_ptr(&b));
    }
}
