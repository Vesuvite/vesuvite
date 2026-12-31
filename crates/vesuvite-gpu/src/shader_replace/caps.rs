//! What a replacement's module needs of the card. One source for the layer and the corpus gate, which includes this file by path.
use vesuvite_shader::emit_spirv::types::{cap as spv_cap, op as spv_op};

const SPIRV_MAGIC: u32 = 0x0723_0203;

#[inline]
fn read_spirv_word(bytes: &[u8], word_idx: usize) -> u32 {
    let off = word_idx * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

const SPV_CAP_RAY_TRACING_POSITION_FETCH_KHR: u32 = 5336;
const SPV_CAP_RAY_QUERY_POSITION_FETCH_KHR: u32 = 5391;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SpirvCapRequirements {
    pub storage_read: bool,
    pub storage_write: bool,
    pub rt_position_fetch: bool,
}

pub(super) fn spirv_cap_requirements(bytes: &[u8]) -> Result<SpirvCapRequirements, &'static str> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return Err("malformed SPIR-V header");
    }
    if read_spirv_word(bytes, 0) != SPIRV_MAGIC {
        return Err("invalid SPIR-V magic");
    }
    let word_count = bytes.len() / 4;
    let mut reqs = SpirvCapRequirements::default();
    let mut i = 5;
    while i < word_count {
        let inst = read_spirv_word(bytes, i);
        let wc = (inst >> 16) as usize;
        let op = (inst & 0xffff) as u16;
        if wc == 0 || wc > word_count - i {
            return Err("malformed SPIR-V capability");
        }
        if op != spv_op::CAPABILITY {
            break;
        }
        if wc != 2 {
            return Err("malformed SPIR-V capability");
        }
        match read_spirv_word(bytes, i + 1) {
            spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT => reqs.storage_read = true,
            spv_cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT => reqs.storage_write = true,
            SPV_CAP_RAY_TRACING_POSITION_FETCH_KHR | SPV_CAP_RAY_QUERY_POSITION_FETCH_KHR => {
                reqs.rt_position_fetch = true;
            }
            _ => {}
        }
        i += wc;
    }
    Ok(reqs)
}

pub(super) fn check_formatless_reqs(
    reqs: SpirvCapRequirements,
    caps: Option<vesuvite_gpu_abi::DeviceCapabilities>,
) -> Result<(), &'static str> {
    if !reqs.storage_read && !reqs.storage_write {
        return Ok(());
    }
    let Some(caps) = caps else {
        return Err("missing active device capabilities for formatless storage image");
    };
    if reqs.storage_read && !caps.storage_image_read_without_format {
        return Err("device lacks shaderStorageImageReadWithoutFormat");
    }
    if reqs.storage_write && !caps.storage_image_write_without_format {
        return Err("device lacks shaderStorageImageWriteWithoutFormat");
    }
    Ok(())
}

pub(super) fn check_replacement_caps(
    bytes: &[u8],
    caps: Option<vesuvite_gpu_abi::DeviceCapabilities>,
) -> Result<(), &'static str> {
    let reqs = spirv_cap_requirements(bytes)?;
    check_formatless_reqs(reqs, caps)?;
    if reqs.rt_position_fetch {
        let Some(caps) = caps else {
            return Err("missing active device capabilities for ray tracing position fetch");
        };
        if !caps.rt_position_fetch {
            return Err("device lacks rayTracingPositionFetch");
        }
    }
    Ok(())
}
