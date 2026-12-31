use crate::interner::Interner;
use crate::v1::{FrameSample, SlowFrameRecord};

pub const SLOW_RING_CAPACITY: usize = 256;
pub const DEFAULT_SLOW_THRESHOLD_US: u64 = 50_000;

/// Bounded ring retaining top outlier frames by `frame_us` above a threshold.
#[derive(Debug, Clone)]
pub struct SlowRing {
    threshold_us: u64,
    capacity: usize,
    frames: Vec<FrameSample>,
}

impl Default for SlowRing {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_SLOW_THRESHOLD_US, SLOW_RING_CAPACITY)
    }
}

impl SlowRing {
    pub fn new(threshold_us: u64) -> Self {
        Self::with_capacity(threshold_us, SLOW_RING_CAPACITY)
    }

    pub fn with_capacity(threshold_us: u64, capacity: usize) -> Self {
        Self {
            threshold_us,
            capacity,
            frames: Vec::with_capacity(capacity.min(SLOW_RING_CAPACITY)),
        }
    }

    pub fn threshold_us(&self) -> u64 {
        self.threshold_us
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn clear(&mut self) {
        self.frames.clear();
    }

    pub fn offer(&mut self, sample: &FrameSample) -> bool {
        if self.capacity == 0 || sample.frame_us <= self.threshold_us {
            return false;
        }
        if self.frames.len() < self.capacity {
            self.frames.push(*sample);
            return true;
        }
        let Some((min_idx, min_sample)) = self
            .frames
            .iter()
            .enumerate()
            .min_by_key(|(_, f)| (f.frame_us, f.frame_index))
        else {
            return false;
        };
        if sample.frame_us > min_sample.frame_us {
            self.frames[min_idx] = *sample;
            true
        } else {
            false
        }
    }

    pub fn record_for(&self, sample: &FrameSample, interner: &mut Interner) -> SlowFrameRecord {
        let reason = dominant_trigger_reason(sample);
        let trigger_reason_id = interner.intern(reason);
        SlowFrameRecord {
            frame_index: sample.frame_index,
            timestamp_ns: sample.timestamp_ns,
            phase: sample.phase,
            frame_us: sample.frame_us,
            threshold_us: self.threshold_us,
            trigger_sync_us: sample.sync_us,
            trigger_present_wait_us: sample.present_wait_us,
            trigger_prep_us: sample.prep_us,
            trigger_desc_writes: sample.desc_writes,
            trigger_reason_id,
            sample: Some(*sample),
        }
    }

    pub fn snapshot(&self, interner: &mut Interner) -> Vec<SlowFrameRecord> {
        let mut sorted = self.frames.clone();
        sorted.sort_by(|a, b| {
            b.frame_us
                .cmp(&a.frame_us)
                .then_with(|| a.frame_index.cmp(&b.frame_index))
        });
        sorted
            .into_iter()
            .map(|sample| self.record_for(&sample, interner))
            .collect()
    }
}

pub fn dominant_trigger_reason(sample: &FrameSample) -> &'static str {
    let accounted = sample
        .prep_us
        .saturating_add(sample.sync_us)
        .saturating_add(sample.present_wait_us)
        .saturating_add(sample.submit_us)
        .saturating_add(sample.reap_us);
    let unattributed = sample.frame_us.saturating_sub(accounted);
    let candidates = [
        (sample.prep_us, "prep"),
        (sample.sync_us, "sync"),
        (sample.present_wait_us, "present_wait"),
        (sample.submit_us, "submit"),
        (sample.reap_us, "reap"),
        (unattributed, "frame"),
    ];
    let mut best = (0u64, "frame");
    for (dur, name) in candidates {
        if dur > best.0 {
            best = (dur, name);
        }
    }
    best.1
}
