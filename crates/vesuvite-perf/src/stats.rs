use serde::Serialize;

#[derive(Debug, Clone, Default, Serialize)]
pub struct DistStats {
    pub count: usize,
    pub min: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
    pub mean: f64,
    pub last: f64,
}

impl DistStats {
    pub fn from_samples(samples: &[f64]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let last = *samples.last().unwrap_or(&0.0);
        let mut sorted: Vec<f64> = samples.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted.is_empty() {
            return Self::default();
        }
        sorted.sort_by(|a, b| a.total_cmp(b));
        let sum: f64 = sorted.iter().sum();
        let count = sorted.len();
        Self {
            count,
            min: sorted[0],
            p50: percentile_sorted(&sorted, 50.0),
            p95: percentile_sorted(&sorted, 95.0),
            p99: percentile_sorted(&sorted, 99.0),
            max: sorted[count - 1],
            mean: sum / count as f64,
            last,
        }
    }
}

pub fn percentile_sorted(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let rank = (pct / 100.0).clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = rank - lo as f64;
        sorted[lo] + (sorted[hi] - sorted[lo]) * frac
    }
}

pub fn low_fps_from_frame_us(frame_us: &[u64], tail_fraction: f64) -> f64 {
    if frame_us.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<u64> = frame_us.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let take = ((sorted.len() as f64) * tail_fraction).ceil().max(1.0) as usize;
    let take = take.min(sorted.len());
    let mean_us = sorted[..take].iter().map(|&v| v as f64).sum::<f64>() / take as f64;
    if mean_us > 0.0 {
        1_000_000.0 / mean_us
    } else {
        0.0
    }
}

pub fn us_to_ms(us: u64) -> f64 {
    us as f64 / 1_000.0
}

pub fn unix_ms_to_ymd(unix_ms: u64) -> String {
    if unix_ms == 0 {
        return "—".to_string();
    }
    let days = (unix_ms / 86_400_000) as i64;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}")
}

pub fn fmt_u64_commas(v: u64) -> String {
    let s = v.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

pub fn fmt_signed_f64(delta: f64, decimals: usize) -> String {
    if delta.abs() < 10f64.powi(-(decimals as i32)) * 0.5 {
        format!("{:.*}", decimals, 0.0)
    } else if delta > 0.0 {
        format!("+{:.*}", decimals, delta)
    } else {
        format!("−{:.*}", decimals, delta.abs())
    }
}

pub fn fmt_pct_change(base: f64, cand: f64) -> String {
    if base.abs() < 1e-9 {
        if cand.abs() < 1e-9 {
            return "0.0%".to_string();
        }
        return "n/a".to_string();
    }
    let pct = (cand - base) / base * 100.0;
    if pct.abs() < 0.05 {
        "0.0%".to_string()
    } else if pct > 0.0 {
        format!("+{pct:.1}%")
    } else {
        format!("−{:.1}%", pct.abs())
    }
}
