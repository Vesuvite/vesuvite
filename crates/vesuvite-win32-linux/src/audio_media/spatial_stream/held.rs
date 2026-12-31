//! Whole silent blocks the title hands over in the middle of its sound.
//!
//! The title mixes ahead in blocks of its own size, and we wake it for one of 480 frames as soon as the
//! device's queue has room. Whenever its mix is not ready at that moment it answers with a block of zeros
//! and goes on with the next one exactly where its sound stopped: nothing is missing, 10 ms of silence are
//! put in between (29 Dec 2026: 200 a minute on a quiet PC, heard as stutter). So such a block is held
//! back while enough sound is queued: when the sound goes on, it is left out; when the silence stays, it
//! is real and every block held back is played after all.
//!
//! The idea is PengVIn's (`crates/pengvin-hle/src/modules/audio/sink.rs`, `spatial_periods`, GPL-3.0),
//! which holds back one block; here it is as many as the queue allows.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// How long after its last sound a silent block still counts as one the title had nothing ready for.
const STILL_SOUNDING: Duration = Duration::from_millis(150);

/// Silent blocks left out since the start.
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Default)]
pub(in crate::audio_media) struct HeldSilence {
    /// When the title last handed over a block with sound.
    sounded: Option<Instant>,
}

impl HeldSilence {
    /// Whether this block is to be handed on: false for a silent one in the middle of sound while enough is queued.
    pub(super) fn hand_on(&mut self, silent: bool, queued_frames: u64, block_frames: u64, now: Instant) -> bool {
        if !silent {
            self.sounded = Some(now);
            return true;
        }
        let sounding = self.sounded.is_some_and(|at| now.saturating_duration_since(at) < STILL_SOUNDING);
        if sounding && queued_frames >= 2 * block_frames {
            note_left_out(1);
            return false;
        }
        true
    }
}

fn note_left_out(blocks: u32) {
    let before = LEFT_OUT.fetch_add(u64::from(blocks), Ordering::Relaxed);
    let now = before + u64::from(blocks);
    // At the first and at each count that doubles.
    if before == 0 || before.ilog2() != now.ilog2() {
        tracing::info!(count = now, "spatial audio: silent blocks the title put between its sound are left out");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: u64 = 480;
    const PLENTY: u64 = 3120;

    fn at(ms: u64) -> Instant {
        static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        *START.get_or_init(Instant::now) + Duration::from_millis(ms)
    }

    #[test]
    fn silent_blocks_between_sound_are_left_out_while_enough_is_queued() {
        let mut held = HeldSilence::default();
        assert!(held.hand_on(false, PLENTY, BLOCK, at(0)));
        assert!(!held.hand_on(true, PLENTY, BLOCK, at(3)));
        assert!(!held.hand_on(true, 2 * BLOCK, BLOCK, at(5)));
        assert!(held.hand_on(true, 2 * BLOCK - 1, BLOCK, at(8)), "the queue would run dry");
        assert!(held.hand_on(false, PLENTY, BLOCK, at(10)));
    }

    #[test]
    fn silence_that_stays_is_played() {
        let mut held = HeldSilence::default();
        held.hand_on(false, PLENTY, BLOCK, at(0));
        assert!(!held.hand_on(true, PLENTY, BLOCK, at(149)));
        assert!(held.hand_on(true, PLENTY, BLOCK, at(150)));
    }

    #[test]
    fn silence_from_the_start_passes() {
        let mut held = HeldSilence::default();
        assert!((0..5).all(|i| held.hand_on(true, PLENTY, BLOCK, at(i))));
    }
}
