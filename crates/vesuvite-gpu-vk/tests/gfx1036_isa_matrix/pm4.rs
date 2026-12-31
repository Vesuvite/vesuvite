use super::drm_bo::DeviceIdentity;
use super::drm_ffi::raw_failure;
use super::types::*;

pub const PKT3_NOP_PAD: u32 = 0xffff_1000;
pub const SET_SH_REG: u8 = 0x76;
pub const DISPATCH_DIRECT: u8 = 0x15;
pub const NOP: u8 = 0x10;
pub const ACQUIRE_MEM: u8 = 0x58;
pub const RELEASE_MEM: u8 = 0x49;
pub const EVENT_WRITE: u8 = 0x46;
pub const WRITE_DATA: u8 = 0x37;
/// `DST_SEL` memory with `WR_CONFIRM`.
const WRITE_MEMORY_CONFIRMED: u32 = 5 << 8 | 1 << 20;
/// `EVENT_TYPE` 7 with the partial-flush `EVENT_INDEX` 4.
const CS_PARTIAL_FLUSH: u32 = 7 | 4 << 8;
/// `GCR_CNTL`: invalidate GLI, GLM, GLK, GLV, GL1 and GL2, and write back GLM, GLK and GL2.
const GCR_FLUSH_ALL: u32 = 0xc3f1;
pub const SH_BASE: u32 = 0x2c00;

fn invalid_pm4(detail: impl Into<String>) -> Failure {
    raw_failure(FailurePhase::Submit, detail)
}

pub fn pkt3(op: u8, payload_dwords: u32) -> Result<u32, Failure> {
    if !(1..=0x4000).contains(&payload_dwords) || (op == NOP && payload_dwords == 0x4000) {
        return Err(invalid_pm4(format!(
            "invalid PKT3 payload length {payload_dwords}"
        )));
    }
    Ok(0xc000_0000 | ((payload_dwords - 1) << 16) | (u32::from(op) << 8) | 2)
}

fn set_sh(words: &mut Vec<u32>, offset: u32, values: &[u32]) -> Result<(), Failure> {
    words.extend([pkt3(SET_SH_REG, values.len() as u32 + 1)?, offset]);
    words.extend_from_slice(values);
    Ok(())
}

pub fn resource_registers(launch: &Launch) -> Result<[u32; 2], Failure> {
    let (block, max_blocks) = match launch.guest_wave {
        Wave::W32 => (8, 32),
        Wave::W64 => (4, 64),
    };
    let blocks = u32::from(launch.vgpr_count).div_ceil(block);
    if !(1..=max_blocks).contains(&blocks)
        || launch.user_sgpr_count > 16
        || launch.lds_bytes > 65536
    {
        return Err(invalid_pm4(format!(
            "invalid compute resource counts {launch:?}"
        )));
    }
    let rsrc1 = (blocks - 1)
        | (u32::from(launch.float_mode) << 12)
        | (u32::from(launch.dx10_clamp) << 21)
        | (u32::from(launch.ieee_mode) << 23)
        | (1 << 29)
        | (1 << 30)
        | (1 << 31);
    let rsrc2 = (u32::from(launch.user_sgpr_count) << 1) | (launch.lds_bytes.div_ceil(512) << 15);
    Ok([rsrc1, rsrc2])
}

pub(super) fn cu_masks(device: &DeviceIdentity) -> Result<[u32; 4], Failure> {
    if !(1..=4).contains(&device.num_se) || !(1..=2).contains(&device.num_sa_per_se) {
        return Err(invalid_pm4(format!(
            "unsupported compute topology {}x{}",
            device.num_se, device.num_sa_per_se
        )));
    }
    let mut masks = [0; 4];
    for (se, mask) in masks.iter_mut().enumerate().take(device.num_se as usize) {
        for sa in 0..device.num_sa_per_se as usize {
            let bits = device.cu_bitmap[se][sa];
            if bits > 0xffff {
                return Err(invalid_pm4(format!(
                    "CU mask overflow SE{se} SA{sa}: {bits:#x}"
                )));
            }
            *mask |= bits << (sa * 16);
        }
    }
    if masks == [0; 4] {
        return Err(invalid_pm4("no enabled compute units"));
    }
    Ok(masks)
}

pub fn pad_ib(words: &mut Vec<u32>, alignment_dw: u32) -> Result<(), Failure> {
    if !alignment_dw.is_power_of_two() {
        return Err(invalid_pm4(format!("invalid IB alignment {alignment_dw}")));
    }
    let padded = words.len().next_multiple_of(alignment_dw as usize);
    words.resize(padded, PKT3_NOP_PAD);
    Ok(())
}

/// The registers one compute dispatch starts its waves from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeState {
    pub code_va: u64,
    pub wave: Wave,
    pub threads: [u32; 3],
    pub rsrc1: u32,
    pub rsrc2: u32,
}

/// Appends the register writes and `DISPATCH_DIRECT` of one dispatch.
pub fn append_dispatch(
    words: &mut Vec<u32>,
    device: &DeviceIdentity,
    state: &ComputeState,
    groups: [u32; 3],
    user_data: &[u32; 16],
) -> Result<(), Failure> {
    let ComputeState {
        code_va,
        wave,
        threads,
        rsrc1,
        rsrc2,
    } = *state;
    if code_va & 0xff != 0 || code_va >> 48 != 0 {
        return Err(invalid_pm4(format!("invalid compute code VA {code_va:#x}")));
    }
    let [x, y, z] = threads;
    if groups.contains(&0)
        || threads.contains(&0)
        || x.saturating_mul(y).saturating_mul(z) > 1024
    {
        return Err(invalid_pm4(format!(
            "invalid dispatch dimensions {groups:?} of {threads:?}"
        )));
    }
    let [se0, se1, se2, se3] = cu_masks(device)?;
    set_sh(words, 0x204, &[0, 0, 0, x, y, z])?;
    set_sh(
        words,
        0x20c,
        &[(code_va >> 8) as u32, ((code_va >> 40) & 0xff) as u32],
    )?;
    set_sh(words, 0x212, &[rsrc1, rsrc2])?;
    set_sh(words, 0x215, &[0, se0, se1, 0, se2, se3])?;
    set_sh(words, 0x228, &[0])?;
    set_sh(words, 0x240, user_data)?;
    words.push(pkt3(DISPATCH_DIRECT, 4)?);
    words.extend(groups);
    words.push(match wave {
        Wave::W32 => 0x8045,
        Wave::W64 => 0x0045,
    });
    Ok(())
}

/// Appends a full compute barrier: waits for the waves before it, then writes back and invalidates every shader cache.
pub fn append_compute_barrier(words: &mut Vec<u32>) -> Result<(), Failure> {
    words.extend([pkt3(EVENT_WRITE, 1)?, CS_PARTIAL_FLUSH]);
    words.push(pkt3(ACQUIRE_MEM, 7)?);
    words.extend([0, u32::MAX, 0x00ff_ffff, 0, 0, 10, GCR_FLUSH_ALL]);
    Ok(())
}

/// Appends a write of one dword to memory by the command processor.
pub fn append_write_data(words: &mut Vec<u32>, va: u64, value: u32) -> Result<(), Failure> {
    words.push(pkt3(WRITE_DATA, 4)?);
    words.extend([
        WRITE_MEMORY_CONFIRMED,
        va as u32,
        (va >> 32) as u32,
        value,
    ]);
    Ok(())
}

pub fn encode_dispatch(
    device: &DeviceIdentity,
    code_va: u64,
    launch: &Launch,
    user_data: [u32; 16],
) -> Result<Vec<u32>, Failure> {
    let [rsrc1, rsrc2] = resource_registers(launch)?;
    let state = ComputeState {
        code_va,
        wave: launch.guest_wave,
        threads: launch.threads,
        rsrc1,
        rsrc2,
    };
    let mut words = Vec::with_capacity(64);
    append_dispatch(&mut words, device, &state, launch.groups, &user_data)?;
    pad_ib(&mut words, device.ib_size_alignment)?;
    Ok(words)
}
