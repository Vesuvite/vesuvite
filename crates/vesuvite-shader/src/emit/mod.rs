mod sampler;
pub mod sites;

use crate::native::{HwStage, RootType};

pub use sampler::StaticSampler;

pub const USER_DATA_SPACE: u32 = 0;
pub const SAMPLER_SPACE: u32 = 0;
pub const ROOT_CBV_SPACE: u32 = 1;

pub const SLOT_STRIDES: u8 = 255;
pub const SLOT_STRIDES_COUNT: u32 = 1 << 21;

pub const SLOT_SHIFTS: u8 = 253;
pub const SHIFT_STRUCTURE: u32 = 0x80;
pub const SLOT_TABLES: u8 = 252;
pub const CONSTANTS_REACH: u64 = 0x7fff_0000;

pub const LOOP_REPORT_ENTRIES: u32 = 1 << 16;
const LOOP_REPORT_MARK: u32 = 0x4c4f_4f50;

pub const SLOT_MEMORY: u8 = 254;
pub const SLOT_FAULTS: u8 = 253;
pub const MEMORY_PAGES: u32 = 1 << 21;
pub const MEMORY_FAULTS: u32 = 4096;

pub const USER_MEMORY_BASE: u32 = 0x100;
pub const USER_VIEW_ADDRESS: u32 = 0x101;
pub const USER_VIEW_BIAS: u32 = 0x103;
pub const USER_GROUP_BASE: u32 = 0x104;
pub const USER_QUAD_MASK: u32 = 0x109;

pub const LOOP_REPORT_REASON_SHIFT: u32 = 28;
pub const LOOP_REPORT_OFFSET_MASK: u32 = (1u32 << LOOP_REPORT_REASON_SHIFT) - 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoopReportReason {
    LoopBody = 1,
    DispatchStep = 2,
}

impl LoopReportReason {
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            2 => Self::DispatchStep,
            _ => Self::LoopBody,
        }
    }
}

pub fn loop_report_entry(hash: u64, offset: u32) -> (u32, [u32; 4]) {
    let (hi, lo) = ((hash >> 32) as u32, hash as u32);
    let entry = (lo ^ offset.wrapping_mul(0x9e37_79b1)) & (LOOP_REPORT_ENTRIES - 1);
    (entry, [hi, lo, offset, hi ^ lo ^ offset ^ LOOP_REPORT_MARK])
}

pub fn loop_report_read_with_reason(d: [u32; 4]) -> Option<(u64, LoopReportReason, u32)> {
    (d[3] == d[0] ^ d[1] ^ d[2] ^ LOOP_REPORT_MARK).then(|| {
        let hash = u64::from(d[0]) << 32 | u64::from(d[1]);
        let reason = LoopReportReason::from_raw(d[2] >> LOOP_REPORT_REASON_SHIFT);
        let offset = d[2] & LOOP_REPORT_OFFSET_MASK;
        (hash, reason, offset)
    })
}

pub fn loop_report_read(d: [u32; 4]) -> Option<(u64, u32)> {
    loop_report_read_with_reason(d).map(|(hash, _, offset)| (hash, offset))
}

pub const DEFAULT_LOOP_LIMIT: u32 = 1 << 20;

pub fn loop_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        if cfg!(feature = "diagnostics") {
            parse_loop_limit(std::env::var("VSV_SHADER_LOOP_LIMIT").ok().as_deref())
        } else {
            DEFAULT_LOOP_LIMIT
        }
    })
}

pub fn loop_report() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VSV_LOOP_REPORT").is_some_and(|v| v != "0")
    })
}

fn parse_loop_limit(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ => DEFAULT_LOOP_LIMIT,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    pub user_data: Vec<UserData>,
    pub samplers: Vec<[u32; 4]>,
    pub static_samplers: Vec<StaticSampler>,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
    pub root_indexed_views: Vec<crate::emit_spirv::RootIndexedView>,
    pub half_views: Vec<(u8, u32)>,
    pub half_accesses: u32,
    pub lds_meetings: [u32; 2],
    pub constant_reads: Vec<(u8, u32, u32, u32)>,
    pub slot_views: Vec<(u8, u32)>,
}

pub const EVERY_ENTRY: u32 = u32::MAX;

impl HostShader {
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    pub index: u32,
    pub slot: u8,
    pub root: RootType,
    pub dword: u32,
}
