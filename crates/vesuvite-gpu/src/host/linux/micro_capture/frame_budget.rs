pub(crate) const DEFAULT_MAX_CAPTURES_PER_FRAME: u32 = 6;
pub(crate) const DEFAULT_MAX_DIRTY_BYTES_PER_FRAME: u64 = 32 * 1024 * 1024;

pub(crate) const MAX_PER_FRAME_ENV: &str = "VSV_MCAP_MAX_PER_FRAME";
pub(crate) const MAX_DIRTY_MIB_PER_FRAME_ENV: &str = "VSV_MCAP_MAX_DIRTY_MIB_PER_FRAME";

pub(crate) fn parse_max_per_frame_str(raw: &str) -> Option<u32> {
    raw.trim().parse::<u32>().ok().filter(|&n| n > 0)
}

pub(crate) fn parse_max_dirty_bytes_str(raw: &str) -> Option<u64> {
    raw.trim()
        .parse::<u64>()
        .ok()
        .filter(|&n| n > 0)
        .map(|n| n.saturating_mul(1024 * 1024))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FrameBudget {
    pub(crate) frame_index: u64,
    pub(crate) frame_captures: u32,
    pub(crate) frame_dirty_bytes: u64,
    pub(crate) max_captures_per_frame: u32,
    pub(crate) max_dirty_bytes_per_frame: u64,
    pub(crate) dirty_budget_spent: bool,
}

impl FrameBudget {
    pub(crate) const fn new(max_captures_per_frame: u32, max_dirty_bytes_per_frame: u64) -> Self {
        Self {
            frame_index: u64::MAX,
            frame_captures: 0,
            frame_dirty_bytes: 0,
            max_captures_per_frame,
            max_dirty_bytes_per_frame,
            dirty_budget_spent: false,
        }
    }

    pub(crate) fn from_env() -> Self {
        let max_captures = std::env::var(MAX_PER_FRAME_ENV)
            .ok()
            .as_deref()
            .and_then(parse_max_per_frame_str)
            .unwrap_or(DEFAULT_MAX_CAPTURES_PER_FRAME);
        let max_dirty = std::env::var(MAX_DIRTY_MIB_PER_FRAME_ENV)
            .ok()
            .as_deref()
            .and_then(parse_max_dirty_bytes_str)
            .unwrap_or(DEFAULT_MAX_DIRTY_BYTES_PER_FRAME);
        Self::new(max_captures, max_dirty)
    }

    pub(crate) fn sync_frame(&mut self, now: u64) {
        if self.frame_index != now {
            self.frame_index = now;
            self.frame_captures = 0;
            self.frame_dirty_bytes = 0;
            self.dirty_budget_spent = false;
        }
    }

    pub(crate) fn can_capture_more(&mut self, now: u64) -> bool {
        self.sync_frame(now);
        self.frame_captures < self.max_captures_per_frame && !self.dirty_budget_spent
    }

    /// Never starves heavy passes: when `frame_captures == 0`, allows one unseen pass even over `max_dirty_bytes_per_frame`.
    pub(crate) fn admit_dirty(&mut self, now: u64, dirty_bytes: u64) -> bool {
        self.sync_frame(now);
        if self.frame_captures >= self.max_captures_per_frame || self.dirty_budget_spent {
            return false;
        }
        if self.frame_captures == 0 {
            return true;
        }
        self.frame_dirty_bytes.saturating_add(dirty_bytes) <= self.max_dirty_bytes_per_frame
    }

    pub(crate) fn record_capture(&mut self, now: u64, dirty_bytes: u64) {
        self.sync_frame(now);
        self.frame_captures = self.frame_captures.saturating_add(1);
        self.frame_dirty_bytes = self.frame_dirty_bytes.saturating_add(dirty_bytes);
        self.dirty_budget_spent = self.frame_captures >= self.max_captures_per_frame
            || self.frame_dirty_bytes >= self.max_dirty_bytes_per_frame;
    }

    pub(crate) fn release_capture(&mut self, capture_frame: u64, dirty_bytes: u64) {
        if self.frame_index == capture_frame {
            self.frame_captures = self.frame_captures.saturating_sub(1);
            self.frame_dirty_bytes = self.frame_dirty_bytes.saturating_sub(dirty_bytes);
            self.dirty_budget_spent = self.frame_captures >= self.max_captures_per_frame
                || self.frame_dirty_bytes >= self.max_dirty_bytes_per_frame;
        }
    }
}
