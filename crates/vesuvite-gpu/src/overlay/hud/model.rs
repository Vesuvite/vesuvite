//! HUD telemetry snapshot, exhaustive VRAM PoolGroup mapping, and runtime profile/upscaler labels.

use std::sync::Mutex;

use crate::hostmem::Pool;
pub use crate::overlay::frame_split::CpuTime;

/// Five stacked VRAM meter buckets shown in the Detailed HUD card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum PoolGroup {
    Streamed = 0,
    Textures = 1,
    Geometry = 2,
    RayTracing = 3,
    Other = 4,
}

pub const POOL_GROUPS: [PoolGroup; 5] = [
    PoolGroup::Streamed,
    PoolGroup::Textures,
    PoolGroup::Geometry,
    PoolGroup::RayTracing,
    PoolGroup::Other,
];

/// Exhaustive mapping from hostmem::Pool into the 5 HUD PoolGroup buckets.
#[allow(dead_code)]
pub(crate) fn group_of(pool: Pool) -> PoolGroup {
    match pool {
        Pool::Streamed => PoolGroup::Streamed,
        Pool::Textures | Pool::Copies | Pool::FedHeap | Pool::AliasPool | Pool::Sharpen => PoolGroup::Textures,
        Pool::Geometry => PoolGroup::Geometry,
        Pool::RayTracing => PoolGroup::RayTracing,
        Pool::Bind | Pool::FrameGen | Pool::Upload | Pool::ReadBack | Pool::Diagnostics => PoolGroup::Other,
    }
}

/// Immutable telemetry snapshot consumed by the Compact, Detailed, Badge, and Hint painters.
#[derive(Debug, Clone, PartialEq)]
pub struct HudSnapshot {
    pub fps: f32,
    pub frame_ms: f32,
    pub screen_fps: Option<f32>,
    pub fg_times: u32,
    pub bars: [f32; 120],
    pub bar_count: u16,
    pub median_ms: f32,
    pub lows: Option<[f32; 3]>,
    pub gpu_busy_pct: Option<f32>,
    pub gpu_measured_ms: Option<f32>,
    pub cpu: Option<CpuTime>,
    pub vram_used: u64,
    pub vram_target: u64,
    pub vram_budget: u64,
    pub pools: [u64; 5],
    pub commit_bytes: u64,
    pub pipelines_ready: u64,
    pub compiling: (u32, u32),
    pub recording_ms: Option<u64>,
    pub small_detail: bool,
}

impl Default for HudSnapshot {
    fn default() -> Self {
        Self {
            fps: 0.0,
            frame_ms: 0.0,
            screen_fps: None,
            fg_times: 0,
            bars: [0.0; 120],
            bar_count: 0,
            median_ms: 0.0,
            lows: None,
            gpu_busy_pct: None,
            gpu_measured_ms: None,
            cpu: None,
            vram_used: 0,
            vram_target: 0,
            vram_budget: 0,
            pools: [0; 5],
            commit_bytes: 0,
            pipelines_ready: 0,
            compiling: (0, 0),
            recording_ms: None,
            small_detail: true,
        }
    }
}

/// Console profile and upscaler labels pushed from HLE settings for the Detailed HUD header pill.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HudLabels {
    pub profile: String,
    pub upscaler: String,
}

static LABELS: Mutex<Option<HudLabels>> = Mutex::new(None);

pub fn set_labels(labels: HudLabels) {
    *LABELS.lock().unwrap_or_else(|e| e.into_inner()) = Some(labels);
}

#[allow(dead_code)]
pub(crate) fn labels() -> HudLabels {
    LABELS.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_group_covers_every_hostmem_pool() {
        for pool in crate::hostmem::POOLS {
            let idx = group_of(pool) as usize;
            assert!(idx < POOL_GROUPS.len());
        }
        assert_eq!(group_of(Pool::Streamed), PoolGroup::Streamed);
        assert_eq!(group_of(Pool::Textures), PoolGroup::Textures);
        assert_eq!(group_of(Pool::AliasPool), PoolGroup::Textures);
        assert_eq!(group_of(Pool::Geometry), PoolGroup::Geometry);
        assert_eq!(group_of(Pool::RayTracing), PoolGroup::RayTracing);
        assert_eq!(group_of(Pool::Diagnostics), PoolGroup::Other);
    }

    #[test]
    fn hud_labels_round_trip() {
        let want = HudLabels { profile: "Series X".into(), upscaler: "DLSS Quality".into() };
        set_labels(want.clone());
        assert_eq!(labels(), want);
    }
}
