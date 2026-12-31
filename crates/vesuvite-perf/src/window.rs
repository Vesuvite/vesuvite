use std::fmt;
use std::str::FromStr;

use anyhow::{Context, bail};
use vesuvite_perf_format::v1::{FramePhase, FrameSample, ShaderTimingBlock, SlowFrameRecord};

use crate::window3d::frame_start_ns;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrameWindow {
    Range {
        start: Option<u64>,
        end: Option<u64>,
    },
    Tail(usize),
}

impl FrameWindow {
    pub fn filter_frames<'a>(&self, frames: &'a [FrameSample]) -> Vec<&'a FrameSample> {
        match *self {
            FrameWindow::Range { start, end } => frames
                .iter()
                .filter(|f| {
                    start.is_none_or(|s| f.frame_index >= s)
                        && end.is_none_or(|e| f.frame_index <= e)
                })
                .collect(),
            FrameWindow::Tail(n) => {
                let mut three_d: Vec<&FrameSample> = frames
                    .iter()
                    .filter(|f| f.phase() == FramePhase::FramePhase3d)
                    .collect();
                if three_d.is_empty() {
                    three_d = frames.iter().collect();
                }
                let start_idx = three_d.len().saturating_sub(n);
                three_d[start_idx..].to_vec()
            }
        }
    }

    pub fn resolved_frame_bounds(&self, frames: &[FrameSample]) -> Option<(u64, u64)> {
        match *self {
            FrameWindow::Range { start, end } => {
                let matched = self.filter_frames(frames);
                let lo = start
                    .or_else(|| matched.iter().map(|f| f.frame_index).min())
                    .unwrap_or(0);
                let hi = end
                    .or_else(|| matched.iter().map(|f| f.frame_index).max())
                    .unwrap_or(u64::MAX);
                if lo <= hi { Some((lo, hi)) } else { None }
            }
            FrameWindow::Tail(_) => {
                let matched = self.filter_frames(frames);
                let lo = matched.iter().map(|f| f.frame_index).min()?;
                let hi = matched.iter().map(|f| f.frame_index).max()?;
                Some((lo, hi))
            }
        }
    }

    pub fn resolved_time_bounds(&self, frames: &[FrameSample]) -> Option<(u64, u64)> {
        let matched = self.filter_frames(frames);
        let mut lo = u64::MAX;
        let mut hi = 0u64;
        for f in matched {
            if f.timestamp_ns > 0 {
                lo = lo.min(f.timestamp_ns);
                hi = hi.max(f.timestamp_ns);
            }
        }
        if lo <= hi { Some((lo, hi)) } else { None }
    }

    /// Wall-clock span of the window's frames, from the start of the first to the end of the last.
    pub fn resolved_time_span(&self, frames: &[FrameSample]) -> Option<(u64, u64)> {
        let mut span: Option<(u64, u64)> = None;
        for f in self.filter_frames(frames) {
            if f.timestamp_ns > 0 {
                let (lo, hi) = span.unwrap_or((u64::MAX, 0));
                span = Some((lo.min(frame_start_ns(f)), hi.max(f.timestamp_ns)));
            }
        }
        span
    }

    pub fn matches_shader_block(&self, block: &ShaderTimingBlock, frames: &[FrameSample]) -> bool {
        let Some((lo, hi)) = self.resolved_frame_bounds(frames) else {
            return false;
        };
        if block.frame_start == 0 && block.frame_end == 0 {
            if let Some((t_lo, t_hi)) = self.resolved_time_bounds(frames)
                && block.timestamp_ns > 0
            {
                return block.timestamp_ns >= t_lo && block.timestamp_ns <= t_hi;
            }
            return true;
        }
        block.frame_end >= lo && block.frame_start <= hi
    }

    pub fn matches_slow_frame(&self, slow: &SlowFrameRecord, frames: &[FrameSample]) -> bool {
        let Some((lo, hi)) = self.resolved_frame_bounds(frames) else {
            return false;
        };
        slow.frame_index >= lo && slow.frame_index <= hi
    }
}

impl FromStr for FrameWindow {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let s = raw.trim();
        if s.is_empty() {
            bail!("empty --window specification; expected A..B, A..=B, A.., ..B, or tail:N");
        }
        if let Some(rest) = s.strip_prefix("tail:") {
            let n: usize = rest
                .trim()
                .parse()
                .with_context(|| format!("invalid tail count in --window '{raw}'"))?;
            if n == 0 {
                bail!("--window tail:N requires N >= 1");
            }
            return Ok(FrameWindow::Tail(n));
        }
        let (left, right) = if let Some((a, b)) = s.split_once("..=") {
            (a.trim(), b.trim())
        } else if let Some((a, b)) = s.split_once("..") {
            (a.trim(), b.trim())
        } else {
            bail!("invalid --window '{raw}'; expected A..B, A..=B, A.., ..B, or tail:N");
        };
        if left.is_empty() && right.is_empty() {
            bail!("invalid --window '{raw}'; at least one bound must be specified");
        }
        let start = if left.is_empty() {
            None
        } else {
            Some(
                left.parse::<u64>()
                    .with_context(|| format!("invalid start frame '{left}' in --window '{raw}'"))?,
            )
        };
        let end = if right.is_empty() {
            None
        } else {
            Some(
                right
                    .parse::<u64>()
                    .with_context(|| format!("invalid end frame '{right}' in --window '{raw}'"))?,
            )
        };
        if let (Some(a), Some(b)) = (start, end)
            && a > b
        {
            bail!("invalid --window '{raw}': start frame {a} exceeds end frame {b}");
        }
        Ok(FrameWindow::Range { start, end })
    }
}

impl fmt::Display for FrameWindow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            FrameWindow::Range {
                start: Some(a),
                end: Some(b),
            } => write!(f, "{a}..{b}"),
            FrameWindow::Range {
                start: Some(a),
                end: None,
            } => write!(f, "{a}.."),
            FrameWindow::Range {
                start: None,
                end: Some(b),
            } => write!(f, "..{b}"),
            FrameWindow::Range {
                start: None,
                end: None,
            } => write!(f, ".."),
            FrameWindow::Tail(n) => write!(f, "tail:{n}"),
        }
    }
}

pub fn filter_by_time_or_all<'a, T, F>(
    items: &'a [T],
    window: Option<&FrameWindow>,
    frames: &[FrameSample],
    ts_of: F,
) -> Vec<&'a T>
where
    F: Fn(&T) -> u64,
{
    let Some(w) = window else {
        return items.iter().collect();
    };
    let Some((lo, hi)) = w.resolved_time_bounds(frames) else {
        return items.iter().collect();
    };
    let filtered: Vec<&T> = items
        .iter()
        .filter(|item| {
            let ts = ts_of(item);
            ts > 0 && ts >= lo && ts <= hi
        })
        .collect();
    if filtered.is_empty() && items.iter().all(|item| ts_of(item) == 0) {
        return items.iter().collect();
    }
    filtered
}

pub fn last_before_window<'a, T, F>(
    items: &'a [T],
    window: Option<&FrameWindow>,
    frames: &[FrameSample],
    ts_of: F,
) -> Option<&'a T>
where
    F: Fn(&T) -> u64,
{
    let w = window?;
    let (lo, _) = w.resolved_time_bounds(frames)?;
    items
        .iter()
        .filter(|item| {
            let ts = ts_of(item);
            ts > 0 && ts < lo
        })
        .max_by_key(|item| ts_of(item))
}
