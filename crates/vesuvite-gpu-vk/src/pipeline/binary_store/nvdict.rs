use std::num::NonZeroU32;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use zstd::bulk::Compressor;
use zstd::dict::DecoderDictionary;
use zstd::zstd_safe::{DCtx, is_error_kind, zstd_sys::ZSTD_ErrorCode};

use super::{CapturedBinary, MAX_BINARY_BYTES};

pub(super) const ZSTD_DICT_MAGIC: [u8; 4] = 0xEC30A437u32.to_le_bytes();
const ZSTD_FRAME_MAGIC: [u8; 4] = 0xFD2FB528u32.to_le_bytes();
const MAX_CACHED_DICTS: usize = 4;
const MAX_IDLE_DECODERS: usize = 8;
const MAX_IDLE_ENCODERS: usize = 8;
/// The driver keeps the frame it is given for the pipeline's life, so it is packed; the fastest level already halves it.
const RESTORE_LEVEL: i32 = 1;

pub(super) fn is_dict_blob(data: &[u8]) -> bool {
    data.len() >= 8 && data[0..4] == ZSTD_DICT_MAGIC
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum NvDictMode {
    Keep,
    Strip,
}

fn parse_mode(raw: &str) -> Option<NvDictMode> {
    let raw = raw.trim();
    let is_any = |names: &[&str]| names.iter().any(|n| raw.eq_ignore_ascii_case(n));
    if is_any(&["keep", "0", "off"]) {
        Some(NvDictMode::Keep)
    } else if is_any(&["strip", "1", "on"]) {
        Some(NvDictMode::Strip)
    } else {
        None
    }
}

fn env_mode() -> Option<NvDictMode> {
    static MODE: OnceLock<Option<NvDictMode>> = OnceLock::new();
    *MODE.get_or_init(|| std::env::var("VSV_VK_PBIN_NVDICT").ok().and_then(|v| parse_mode(&v)))
}

pub(super) fn should_strip_on_restore(
    is_nv: bool,
    validation_enabled: bool,
    env_override: Option<NvDictMode>,
) -> bool {
    if !is_nv {
        return false;
    }
    match env_override {
        Some(NvDictMode::Keep) => false,
        Some(NvDictMode::Strip) => true,
        None => !validation_enabled,
    }
}

pub(super) fn strip_on_restore(is_nv: bool, validation_enabled: bool) -> bool {
    should_strip_on_restore(is_nv, validation_enabled, env_mode())
}

struct CachedDict {
    dict_id: u32,
    raw: Box<[u8]>,
    ddict: DecoderDictionary<'static>,
}

impl CachedDict {
    fn matches(&self, dict_id: u32, dict_raw: &[u8]) -> bool {
        self.dict_id == dict_id && *self.raw == *dict_raw
    }
}

// DecoderDictionary is immutable and thread-safe; DCtx instances are pooled separately to avoid per-frame allocations.
#[derive(Default)]
pub(super) struct DictCache {
    dicts: RwLock<Vec<Arc<CachedDict>>>,
    idle_dctx: Mutex<Vec<DCtx<'static>>>,
    idle_encoders: Mutex<Vec<Compressor<'static>>>,
}

impl DictCache {
    fn decode(
        &self,
        dict_id: u32,
        dict_raw: &[u8],
        frame: &[u8],
        ulen: usize,
    ) -> Result<Vec<u8>, &'static str> {
        let entry = self.get_or_insert(dict_id, dict_raw)?;
        let pooled = self.idle_dctx.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let mut dctx = match pooled {
            Some(dctx) => dctx,
            None => new_dctx()?,
        };
        let decoded = decode_frame(&mut dctx, &entry.ddict, frame, ulen)?;
        let mut idle = self.idle_dctx.lock().unwrap_or_else(|e| e.into_inner());
        if idle.len() < MAX_IDLE_DECODERS {
            idle.push(dctx);
        }
        Ok(decoded)
    }

    /// `plain` as a frame that needs no dictionary.
    fn encode(&self, plain: &[u8]) -> Result<Vec<u8>, &'static str> {
        const FAILED: &str = "zstd encode failed";
        let pooled = self.idle_encoders.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let mut encoder = match pooled {
            Some(encoder) => encoder,
            None => Compressor::new(RESTORE_LEVEL).map_err(|_| FAILED)?,
        };
        let frame = encoder.compress(plain).map_err(|_| FAILED)?;
        let mut idle = self.idle_encoders.lock().unwrap_or_else(|e| e.into_inner());
        if idle.len() < MAX_IDLE_ENCODERS {
            idle.push(encoder);
        }
        Ok(frame)
    }

    fn get_or_insert(
        &self,
        dict_id: u32,
        dict_raw: &[u8],
    ) -> Result<Arc<CachedDict>, &'static str> {
        if let Some(entry) = self
            .dicts
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|entry| entry.matches(dict_id, dict_raw))
            .cloned()
        {
            return Ok(entry);
        }
        let fresh = Arc::new(CachedDict {
            dict_id,
            raw: dict_raw.into(),
            ddict: build_ddict(dict_id, dict_raw)?,
        });
        let mut dicts = self.dicts.write().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = dicts.iter().find(|entry| entry.matches(dict_id, dict_raw)) {
            return Ok(Arc::clone(existing));
        }
        if dicts.len() < MAX_CACHED_DICTS {
            dicts.push(Arc::clone(&fresh));
        }
        Ok(fresh)
    }

    #[cfg(test)]
    fn cached_dicts(&self) -> usize {
        self.dicts.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    #[cfg(test)]
    fn idle_decoders(&self) -> usize {
        self.idle_dctx.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

fn build_ddict(dict_id: u32, dict_raw: &[u8]) -> Result<DecoderDictionary<'static>, &'static str> {
    if !is_dict_blob(dict_raw) {
        return Err("invalid nvdict");
    }
    let ddict = DecoderDictionary::try_copy(dict_raw).map_err(|_| "invalid nvdict")?;
    if ddict.as_ddict().get_dict_id().map(NonZeroU32::get) != Some(dict_id) {
        return Err("invalid nvdict");
    }
    Ok(ddict)
}

fn new_dctx() -> Result<DCtx<'static>, &'static str> {
    DCtx::try_create().ok_or("zstd decode failed")
}

fn decode_frame(
    dctx: &mut DCtx<'static>,
    ddict: &DecoderDictionary<'static>,
    frame: &[u8],
    ulen: usize,
) -> Result<Vec<u8>, &'static str> {
    let mut decoded = Vec::new();
    decoded.try_reserve_exact(ulen).map_err(|_| "zstd decode failed")?;
    match dctx.decompress_using_ddict(&mut decoded, frame, ddict.as_ddict()) {
        Ok(written) if written == ulen && decoded.len() == ulen => Ok(decoded),
        Ok(_) => Err("ulen mismatch"),
        Err(code) if is_error_kind(code, ZSTD_ErrorCode::ZSTD_error_dstSize_tooSmall) => {
            Err("ulen mismatch")
        }
        Err(_) => Err("zstd decode failed"),
    }
}

fn parse_zstd_dict_id(frame: &[u8]) -> Result<u32, &'static str> {
    if frame.len() < 5 {
        return Err("truncated zstd frame header");
    }
    let fhd = frame[4];
    let did_len = [0usize, 1, 2, 4][(fhd & 0x03) as usize];
    let single_segment = (fhd & 0x20) != 0;
    let did_offset = 5 + usize::from(!single_segment);
    let Some(did) = frame.get(did_offset..did_offset + did_len) else {
        return Err("truncated zstd frame header");
    };
    Ok(match did_len {
        1 => u32::from(did[0]),
        2 => u32::from(u16::from_le_bytes([did[0], did[1]])),
        4 => u32::from_le_bytes([did[0], did[1], did[2], did[3]]),
        _ => 0,
    })
}

enum Blob {
    Dict(u32),
    DictFrame { dict_id: u32, ulen: usize },
    Plain,
}

fn classify(data: &[u8]) -> Result<Blob, &'static str> {
    if is_dict_blob(data) {
        return Ok(Blob::Dict(u32::from_le_bytes([data[4], data[5], data[6], data[7]])));
    }
    if data.len() < 12 || data[4..8] != ZSTD_FRAME_MAGIC {
        return Ok(Blob::Plain);
    }
    match parse_zstd_dict_id(&data[4..])? {
        0 => Ok(Blob::Plain),
        dict_id => {
            let ulen = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
            Ok(Blob::DictFrame { dict_id, ulen })
        }
    }
}

enum Slot {
    Drop,
    Keep,
    Replace(Vec<u8>),
}

fn transcode_frame(
    bins: &[CapturedBinary],
    cache: &DictCache,
    data: &[u8],
    dict_id: u32,
    ulen: usize,
) -> Result<Vec<u8>, &'static str> {
    let dict_raw = bins
        .iter()
        .map(|b| b.data.as_slice())
        .find(|d| matches!(classify(d), Ok(Blob::Dict(id)) if id == dict_id))
        .ok_or("missing nvdict")?;
    if ulen as u64 > MAX_BINARY_BYTES {
        return Err("uncompressed size exceeds limit");
    }
    let decoded = cache.decode(dict_id, dict_raw, &data[4..], ulen)?;
    let compressed = cache.encode(&decoded)?;
    if compressed.get(0..4) != Some(&ZSTD_FRAME_MAGIC[..]) || parse_zstd_dict_id(&compressed) != Ok(0) {
        return Err("zstd encode produced an invalid frame");
    }
    let mut payload = Vec::with_capacity(4 + compressed.len());
    payload.extend_from_slice(&data[0..4]);
    payload.extend_from_slice(&compressed);
    if payload.len() as u64 > MAX_BINARY_BYTES {
        return Err("transcoded binary exceeds limit");
    }
    Ok(payload)
}

fn plan(bins: &[CapturedBinary], cache: &DictCache) -> Result<Option<Vec<Slot>>, &'static str> {
    let mut any = false;
    for bin in bins {
        any |= !matches!(classify(&bin.data)?, Blob::Plain);
    }
    if !any {
        return Ok(None);
    }
    let mut slots = Vec::with_capacity(bins.len());
    for bin in bins {
        slots.push(match classify(&bin.data)? {
            Blob::Dict(_) => Slot::Drop,
            Blob::Plain => Slot::Keep,
            Blob::DictFrame { dict_id, ulen } => {
                Slot::Replace(transcode_frame(bins, cache, &bin.data, dict_id, ulen)?)
            }
        });
    }
    if slots.iter().all(|s| matches!(s, Slot::Drop)) {
        return Err("no binaries left after nvdict strip");
    }
    Ok(Some(slots))
}

pub(super) fn transcode_for_restore(
    bins: &[CapturedBinary],
    cache: &DictCache,
) -> Result<Option<Vec<CapturedBinary>>, &'static str> {
    let Some(slots) = plan(bins, cache)? else {
        return Ok(None);
    };
    Ok(Some(
        bins.iter()
            .zip(slots)
            .filter_map(|(bin, slot)| match slot {
                Slot::Drop => None,
                Slot::Keep => Some(bin.clone()),
                Slot::Replace(data) => Some(CapturedBinary {
                    key: bin.key,
                    key_size: bin.key_size,
                    data,
                }),
            })
            .collect(),
    ))
}

#[cfg(test)]
pub(super) mod tests {
    use std::hint::black_box;
    use std::time::Instant;

    use ruzstd::decoding::{Dictionary, FrameDecoder};
    use ruzstd::encoding::{CompressionLevel, compress_to_vec};

    use super::*;
    use crate::device::pipeline_binary::MAX_PIPELINE_BINARY_KEY_SIZE_KHR;

    const TEST_DICT_ID: u32 = 0x1234_5678;

    const TEST_PLAINTEXT: &[u8] = concat!(
        "pipeline_stage_07_spirv_op_constant_binding_set_descriptor_layout_uniform_buffer_shader_entry_main_vertex_fragment_compute_0119\n",
        "pipeline_stage_12_spirv_op_constant_binding_set_descriptor_layout_uniform_buffer_shader_entry_main_vertex_fragment_compute_0204\n",
        "pipeline_stage_29_spirv_op_constant_binding_set_descriptor_layout_uniform_buffer_shader_entry_main_vertex_fragment_compute_0493\n",
    ).as_bytes();

    const TEST_DICT: &[u8] = &[
        0x37, 0xa4, 0x30, 0xec, 0x78, 0x56, 0x34, 0x12, 0x28, 0x10, 0xb8, 0x1c, 0x3a, 0xfc, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x3f, 0x79, 0x28, 0xec, 0x5b, 0x29, 0xe5, 0x96,
        0x52, 0xa6, 0x45, 0x49, 0x1e, 0x76, 0x79, 0xd8, 0xe5, 0x61, 0x97, 0x87, 0x7d, 0x7b, 0x28, 0xec,
        0xdb, 0x93, 0x45, 0x20, 0x10, 0x08, 0x04, 0x02, 0x81, 0x2d, 0x12, 0x11, 0x11, 0x79, 0x64, 0xc0,
        0x80, 0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0x81, 0x01, 0x18, 0x17, 0x03, 0x03, 0x03,
        0x03, 0x03, 0x05, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x83, 0xc1, 0x60, 0x30, 0x18, 0x0c,
        0x06, 0x83, 0xc1, 0x60, 0x30, 0x18, 0x14, 0x73, 0xc6, 0x18, 0x63, 0x8c, 0x99, 0x1d, 0xe4, 0x0c,
        0x08, 0xca, 0x60, 0x30, 0x18, 0x0c, 0x06, 0x83, 0xc1, 0x60, 0x30, 0x0c, 0xc3, 0x30, 0x0c, 0xc3,
        0x30, 0x0c, 0xc3, 0x30, 0xc6, 0x18, 0x63, 0x8c, 0x99, 0x1d, 0x01, 0x00, 0x00, 0x00, 0x04, 0x00,
        0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x0a, 0x70, 0x69, 0x70, 0x65, 0x6c, 0x69, 0x6e, 0x65, 0x5f,
        0x73, 0x74, 0x61, 0x67, 0x65, 0x5f, 0x32, 0x33, 0x5f, 0x73, 0x70, 0x69, 0x72, 0x76, 0x5f, 0x6f,
        0x70, 0x5f, 0x63, 0x6f, 0x6e, 0x73, 0x74, 0x61, 0x6e, 0x74, 0x5f, 0x62, 0x69, 0x6e, 0x64, 0x69,
        0x6e, 0x67, 0x5f, 0x73, 0x65, 0x74, 0x5f, 0x64, 0x65, 0x73, 0x63, 0x72, 0x69, 0x70, 0x74, 0x6f,
        0x72, 0x5f, 0x6c, 0x61, 0x79, 0x6f, 0x75, 0x74, 0x5f, 0x75, 0x6e, 0x69, 0x66, 0x6f, 0x72, 0x6d,
        0x5f, 0x62, 0x75, 0x66, 0x66, 0x65, 0x72, 0x5f, 0x73, 0x68, 0x61, 0x64, 0x65, 0x72, 0x5f, 0x65,
        0x6e, 0x74, 0x72, 0x79, 0x5f, 0x6d, 0x61, 0x69, 0x6e, 0x5f, 0x76, 0x65, 0x72, 0x74, 0x65, 0x78,
        0x5f, 0x66, 0x72, 0x61, 0x67, 0x6d, 0x65, 0x6e, 0x74, 0x5f, 0x63, 0x6f, 0x6d, 0x70, 0x75, 0x74,
        0x65, 0x5f, 0x30, 0x33, 0x39, 0x31, 0x0a, 0x70, 0x69, 0x70, 0x65, 0x6c, 0x69, 0x6e, 0x65, 0x5f,
        0x73, 0x74, 0x61, 0x67, 0x65, 0x5f, 0x32, 0x34, 0x5f, 0x73, 0x70, 0x69, 0x72, 0x76, 0x5f, 0x6f,
        0x70, 0x5f, 0x63, 0x6f, 0x6e, 0x73, 0x74, 0x61, 0x6e, 0x74, 0x5f, 0x62, 0x69, 0x6e, 0x64, 0x69,
        0x6e, 0x67, 0x5f, 0x73, 0x65, 0x74, 0x5f, 0x64, 0x65, 0x73, 0x63, 0x72, 0x69, 0x70, 0x74, 0x6f,
        0x72, 0x5f, 0x6c, 0x61, 0x79, 0x6f, 0x75, 0x74, 0x5f, 0x75, 0x6e, 0x69, 0x66, 0x6f, 0x72, 0x6d,
        0x5f, 0x62, 0x75, 0x66, 0x66, 0x65, 0x72, 0x5f, 0x73, 0x68, 0x61, 0x64, 0x65, 0x72, 0x5f, 0x65,
        0x6e, 0x74, 0x72, 0x79, 0x5f, 0x6d, 0x61, 0x69, 0x6e, 0x5f, 0x76, 0x65, 0x72, 0x74, 0x65, 0x78,
        0x5f, 0x66, 0x72, 0x61, 0x67, 0x6d, 0x65, 0x6e, 0x74, 0x5f, 0x63, 0x6f, 0x6d, 0x70, 0x75, 0x74,
        0x65, 0x5f, 0x30, 0x34, 0x30, 0x38, 0x0a, 0x70, 0x69, 0x70, 0x65, 0x6c, 0x69, 0x6e, 0x65, 0x5f,
        0x73, 0x74, 0x61, 0x67, 0x65, 0x5f, 0x32, 0x35, 0x5f, 0x73, 0x70, 0x69, 0x72, 0x76, 0x5f, 0x6f,
        0x70, 0x5f, 0x63, 0x6f, 0x6e, 0x73, 0x74, 0x61, 0x6e, 0x74, 0x5f, 0x62, 0x69, 0x6e, 0x64, 0x69,
        0x6e, 0x67, 0x5f, 0x73, 0x65, 0x74, 0x5f, 0x64, 0x65, 0x73, 0x63, 0x72, 0x69, 0x70, 0x74, 0x6f,
        0x72, 0x5f, 0x6c, 0x61, 0x79, 0x6f, 0x75, 0x74, 0x5f, 0x75, 0x6e, 0x69, 0x66, 0x6f, 0x72, 0x6d,
        0x5f, 0x62, 0x75, 0x66, 0x66, 0x65, 0x72, 0x5f, 0x73, 0x68, 0x61, 0x64, 0x65, 0x72, 0x5f, 0x65,
        0x6e, 0x74, 0x72, 0x79, 0x5f, 0x6d, 0x61, 0x69, 0x6e, 0x5f, 0x76, 0x65, 0x72, 0x74, 0x65, 0x78,
        0x5f, 0x66, 0x72, 0x61, 0x67, 0x6d, 0x65, 0x6e, 0x74, 0x5f, 0x63, 0x6f, 0x6d, 0x70, 0x75, 0x74,
        0x65, 0x5f, 0x30, 0x34, 0x32, 0x35, 0x0a, 0x70, 0x69, 0x70, 0x65, 0x6c, 0x69, 0x6e, 0x65, 0x5f,
        0x73, 0x74, 0x61, 0x67, 0x65, 0x5f, 0x32, 0x36, 0x5f, 0x73, 0x70, 0x69, 0x72, 0x76, 0x5f, 0x6f,
        0x70, 0x5f, 0x63, 0x6f, 0x6e, 0x73, 0x74, 0x61, 0x6e, 0x74, 0x5f, 0x62, 0x69, 0x6e, 0x64, 0x69,
        0x6e, 0x67, 0x5f, 0x73, 0x65, 0x74, 0x5f, 0x64, 0x65, 0x73, 0x63, 0x72, 0x69, 0x70, 0x74, 0x6f,
        0x72, 0x5f, 0x6c, 0x61, 0x79, 0x6f, 0x75, 0x74, 0x5f, 0x75, 0x6e, 0x69, 0x66, 0x6f, 0x72, 0x6d,
        0x5f, 0x62, 0x75, 0x66, 0x66, 0x65, 0x72, 0x5f, 0x73, 0x68, 0x61, 0x64, 0x65, 0x72, 0x5f, 0x65,
        0x6e, 0x74, 0x72, 0x79, 0x5f, 0x6d, 0x61, 0x69, 0x6e, 0x5f, 0x76, 0x65, 0x72, 0x0a, 0x70, 0x69,
        0x70, 0x65, 0x6c, 0x69, 0x6e, 0x65, 0x5f, 0x73, 0x74, 0x61, 0x67, 0x65, 0x5f, 0x30, 0x39, 0x5f,
        0x73, 0x70, 0x69, 0x72, 0x76, 0x5f, 0x6f, 0x70, 0x5f, 0x63, 0x6f, 0x6e, 0x73, 0x74, 0x61, 0x6e,
        0x74, 0x5f, 0x62, 0x69, 0x6e, 0x64, 0x69, 0x6e, 0x67, 0x5f, 0x73, 0x65, 0x74, 0x5f, 0x64, 0x65,
        0x73, 0x63, 0x72, 0x69, 0x70, 0x74, 0x6f, 0x72, 0x5f, 0x6c, 0x61, 0x79, 0x6f, 0x75, 0x74, 0x5f,
        0x75, 0x6e, 0x69, 0x66, 0x6f, 0x72, 0x6d, 0x5f, 0x62, 0x75, 0x66, 0x66, 0x65, 0x72, 0x5f, 0x73,
        0x68, 0x61, 0x64, 0x65, 0x72, 0x5f, 0x65, 0x6e, 0x74, 0x72, 0x79, 0x5f, 0x6d, 0x61, 0x69, 0x6e,
        0x5f, 0x76, 0x65, 0x72, 0x74, 0x65, 0x78, 0x5f, 0x66, 0x72, 0x61, 0x67, 0x6d, 0x65, 0x6e, 0x74,
        0x5f, 0x63, 0x6f, 0x6d, 0x70, 0x75, 0x74, 0x65, 0x5f, 0x30, 0x31, 0x35, 0x33, 0x0a, 0x70, 0x69,
        0x70, 0x65, 0x6c, 0x69, 0x6e, 0x65, 0x5f, 0x73, 0x74, 0x61, 0x67, 0x65, 0x5f, 0x31, 0x30, 0x5f,
        0x73, 0x70, 0x69, 0x72, 0x76, 0x5f, 0x6f, 0x70, 0x5f, 0x63, 0x6f, 0x6e, 0x73, 0x74, 0x61, 0x6e,
        0x74, 0x5f, 0x62, 0x69, 0x6e, 0x64, 0x69, 0x6e, 0x67, 0x5f, 0x73, 0x65, 0x74, 0x5f, 0x64, 0x65,
        0x73, 0x63, 0x72, 0x69, 0x70, 0x74, 0x6f, 0x72, 0x5f, 0x6c, 0x61, 0x79, 0x6f, 0x75, 0x74, 0x5f,
        0x75, 0x6e, 0x69, 0x66, 0x6f, 0x72, 0x6d, 0x5f, 0x62, 0x75, 0x66, 0x66, 0x65, 0x72, 0x5f, 0x73,
        0x68, 0x61, 0x64, 0x65, 0x72, 0x5f, 0x65, 0x6e, 0x74, 0x72, 0x79, 0x5f, 0x6d, 0x61, 0x69, 0x6e,
        0x5f, 0x76, 0x65, 0x72, 0x74, 0x65, 0x78, 0x5f, 0x66, 0x72, 0x61, 0x67, 0x6d, 0x65, 0x6e, 0x74,
        0x5f, 0x63, 0x6f, 0x6d, 0x70, 0x75, 0x74, 0x65, 0x5f, 0x30, 0x31, 0x37, 0x30, 0x0a, 0x70, 0x69,
        0x70, 0x65, 0x6c, 0x69, 0x6e, 0x65, 0x5f, 0x73, 0x74, 0x61, 0x67, 0x65, 0x5f, 0x31, 0x31, 0x5f,
        0x73, 0x70, 0x69, 0x72, 0x76, 0x5f, 0x6f, 0x70, 0x5f, 0x63, 0x6f, 0x6e, 0x73, 0x74, 0x61, 0x6e,
        0x74, 0x5f, 0x62, 0x69, 0x6e, 0x64, 0x69, 0x6e, 0x67, 0x5f, 0x73, 0x65, 0x74, 0x5f, 0x64, 0x65,
        0x73, 0x63, 0x72, 0x69, 0x70, 0x74, 0x6f, 0x72, 0x5f, 0x6c, 0x61, 0x79, 0x6f, 0x75, 0x74, 0x5f,
        0x75, 0x6e, 0x69, 0x66, 0x6f, 0x72, 0x6d, 0x5f, 0x62, 0x75, 0x66, 0x66, 0x65, 0x72, 0x5f, 0x73,
        0x68, 0x61, 0x64, 0x65, 0x72, 0x5f, 0x65, 0x6e, 0x74, 0x72, 0x79, 0x5f, 0x6d, 0x61, 0x69, 0x6e,
        0x5f, 0x76, 0x65, 0x72, 0x74, 0x65, 0x78, 0x5f, 0x66, 0x72, 0x61, 0x67, 0x6d, 0x65, 0x6e, 0x74,
        0x5f, 0x63, 0x6f, 0x6d, 0x70, 0x75, 0x74, 0x65, 0x5f, 0x30, 0x31, 0x38, 0x37, 0x0a, 0x70, 0x69,
    ];

    const TEST_DICT_FRAME: &[u8] = &[
        0x28, 0xb5, 0x2f, 0xfd, 0x63, 0x78, 0x56, 0x34, 0x12, 0x80, 0x00, 0xdd, 0x00, 0x00, 0xe3, 0x40,
        0x02, 0x4d, 0x73, 0xcd, 0x5f, 0xfd, 0x3f, 0x9b, 0xd7, 0x03, 0x06, 0xfc, 0x48, 0x8a, 0x12, 0x0a,
        0x64, 0x61, 0x92, 0x82, 0x2a, 0x38, 0x0e, 0x41, 0x18,
    ];

    fn make_bin(tag: u8, data: Vec<u8>) -> CapturedBinary {
        CapturedBinary {
            key: [tag; MAX_PIPELINE_BINARY_KEY_SIZE_KHR],
            key_size: 16,
            data,
        }
    }

    fn framed(ulen: u32, frame: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + frame.len());
        out.extend_from_slice(&ulen.to_le_bytes());
        out.extend_from_slice(frame);
        out
    }

    fn ulen() -> u32 {
        TEST_PLAINTEXT.len() as u32
    }

    fn dict_entry(shader_tag: u8) -> Vec<CapturedBinary> {
        vec![make_bin(0xaa, TEST_DICT.to_vec()), make_bin(shader_tag, framed(ulen(), TEST_DICT_FRAME))]
    }

    fn assert_dictless_roundtrip(bin: &CapturedBinary) {
        let out = &bin.data;
        assert!(out.len() >= 12);
        assert_eq!(&out[0..4], &ulen().to_le_bytes());
        assert_eq!(&out[4..8], &ZSTD_FRAME_MAGIC);
        assert_eq!(parse_zstd_dict_id(&out[4..]), Ok(0));
        let mut dec = FrameDecoder::new();
        let mut decoded = Vec::with_capacity(TEST_PLAINTEXT.len());
        dec.decode_all_to_vec(&out[4..], &mut decoded)
            .expect("dictless frame must decode without a dictionary");
        assert_eq!(decoded, TEST_PLAINTEXT);
    }

    #[test]
    fn fixture_frame_references_fixture_dict() {
        assert!(is_dict_blob(TEST_DICT));
        assert_eq!(parse_zstd_dict_id(TEST_DICT_FRAME), Ok(TEST_DICT_ID));
        assert!(matches!(classify(TEST_DICT), Ok(Blob::Dict(TEST_DICT_ID))));
    }

    #[test]
    fn restore_preserves_order_and_keys_of_remaining_binaries() {
        let cache = DictCache::default();
        let plain = make_bin(0x22, b"uncompressed-non-zstd-blob".to_vec());
        let bins = vec![
            make_bin(0x11, framed(ulen(), TEST_DICT_FRAME)),
            make_bin(0xaa, TEST_DICT.to_vec()),
            plain.clone(),
        ];
        let out = transcode_for_restore(&bins, &cache).expect("restore").expect("transcoded");
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].key, [0x11; MAX_PIPELINE_BINARY_KEY_SIZE_KHR]);
        assert_eq!(out[0].key_size, 16);
        assert_dictless_roundtrip(&out[0]);
        assert_eq!(out[1], plain);
        assert_eq!(bins[1].data, TEST_DICT);
    }

    #[test]
    fn restore_strips_dict_and_reuses_cached_dictionary() {
        let cache = DictCache::default();
        let first = dict_entry(0xb1);
        let second = dict_entry(0xb2);

        let out = transcode_for_restore(&first, &cache).expect("restore").expect("transcoded");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].key, [0xb1; MAX_PIPELINE_BINARY_KEY_SIZE_KHR]);
        assert_dictless_roundtrip(&out[0]);
        assert!(out[0].data.len() < TEST_PLAINTEXT.len(), "packed, not stored");
        assert_eq!(cache.cached_dicts(), 1);
        assert_eq!(cache.idle_decoders(), 1);

        let out = transcode_for_restore(&second, &cache).expect("restore").expect("transcoded");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].key, [0xb2; MAX_PIPELINE_BINARY_KEY_SIZE_KHR]);
        assert_dictless_roundtrip(&out[0]);
        assert_eq!(cache.cached_dicts(), 1);
        assert_eq!(cache.idle_decoders(), 1);
        assert_eq!(first, dict_entry(0xb1));
    }

    #[test]
    fn dictless_binaries_are_untouched() {
        let cache = DictCache::default();
        let plain = b"already-dictless-pipeline-binary-payload-0123456789";
        let frame = compress_to_vec(plain.as_slice(), CompressionLevel::Fastest);
        assert_eq!(parse_zstd_dict_id(&frame), Ok(0));
        let orig = vec![
            make_bin(0x11, framed(plain.len() as u32, &frame)),
            make_bin(0x12, b"raw".to_vec()),
        ];
        assert_eq!(transcode_for_restore(&orig, &cache), Ok(None));
        assert_eq!(cache.cached_dicts(), 0);
    }

    #[test]
    fn missing_dict_fails_closed() {
        let cache = DictCache::default();
        let orig = vec![make_bin(0xbb, framed(ulen(), TEST_DICT_FRAME))];
        assert_eq!(transcode_for_restore(&orig, &cache), Err("missing nvdict"));

        let mut wrong_id = TEST_DICT.to_vec();
        wrong_id[4..8].copy_from_slice(&0x0bad_f00du32.to_le_bytes());
        let orig = vec![make_bin(0xaa, wrong_id), make_bin(0xbb, framed(ulen(), TEST_DICT_FRAME))];
        assert_eq!(transcode_for_restore(&orig, &cache), Err("missing nvdict"));
    }

    #[test]
    fn corrupt_frame_fails_closed() {
        let cache = DictCache::default();
        let mut frame = TEST_DICT_FRAME.to_vec();
        let last = frame.len() - 1;
        frame.truncate(last - 8);
        let orig = vec![make_bin(0xaa, TEST_DICT.to_vec()), make_bin(0xbb, framed(ulen(), &frame))];
        assert!(transcode_for_restore(&orig, &cache).is_err());

        let mut header_only = Vec::from(ZSTD_FRAME_MAGIC);
        header_only.extend_from_slice(&[0x03, 0x00, 0x78, 0x56]);
        let orig = vec![make_bin(0xcc, framed(ulen(), &header_only))];
        assert_eq!(transcode_for_restore(&orig, &cache), Err("truncated zstd frame header"));
    }

    #[test]
    fn corrupt_dict_fails_closed() {
        let cache = DictCache::default();
        let orig = vec![
            make_bin(0xaa, TEST_DICT[..12].to_vec()),
            make_bin(0xbb, framed(ulen(), TEST_DICT_FRAME)),
        ];
        assert_eq!(transcode_for_restore(&orig, &cache), Err("invalid nvdict"));
        assert_eq!(cache.cached_dicts(), 0);
    }

    #[test]
    fn ulen_mismatch_fails_closed() {
        let cache = DictCache::default();
        for bad_ulen in [ulen() - 1, ulen() + 1] {
            let orig = vec![
                make_bin(0xaa, TEST_DICT.to_vec()),
                make_bin(0xbb, framed(bad_ulen, TEST_DICT_FRAME)),
            ];
            assert_eq!(transcode_for_restore(&orig, &cache), Err("ulen mismatch"));
        }
        assert!(transcode_for_restore(&dict_entry(0xbb), &cache).expect("restore").is_some());
    }

    #[test]
    fn dict_only_entry_fails_closed() {
        let cache = DictCache::default();
        let orig = vec![make_bin(0xaa, TEST_DICT.to_vec())];
        assert_eq!(transcode_for_restore(&orig, &cache), Err("no binaries left after nvdict strip"));
    }

    #[test]
    fn dict_blob_removed_from_mixed_entry() {
        let cache = DictCache::default();
        let plain = make_bin(0x22, b"uncompressed-non-zstd-blob".to_vec());
        let bins = vec![make_bin(0xaa, TEST_DICT.to_vec()), plain.clone()];
        assert_eq!(transcode_for_restore(&bins, &cache), Ok(Some(vec![plain])));
    }

    #[test]
    fn parse_mode_accepts_keep_and_strip_aliases() {
        for v in ["keep", "KEEP", " 0 ", "off", "Off"] {
            assert_eq!(parse_mode(v), Some(NvDictMode::Keep), "{v}");
        }
        for v in ["strip", "Strip", "1", " on "] {
            assert_eq!(parse_mode(v), Some(NvDictMode::Strip), "{v}");
        }
        for v in ["", "maybe", "2"] {
            assert_eq!(parse_mode(v), None, "{v}");
        }
    }

    #[test]
    fn non_nv_never_strips() {
        for validation in [false, true] {
            for mode in [None, Some(NvDictMode::Keep), Some(NvDictMode::Strip)] {
                assert!(!should_strip_on_restore(false, validation, mode));
            }
        }
    }

    #[test]
    fn nv_strips_by_default_without_validation() {
        assert!(should_strip_on_restore(true, false, None));
    }

    #[test]
    fn nv_auto_disables_under_validation() {
        assert!(!should_strip_on_restore(true, true, None));
    }

    #[test]
    fn nv_keep_override_never_strips() {
        assert!(!should_strip_on_restore(true, false, Some(NvDictMode::Keep)));
        assert!(!should_strip_on_restore(true, true, Some(NvDictMode::Keep)));
    }

    #[test]
    fn nv_strip_override_wins_over_validation() {
        assert!(should_strip_on_restore(true, true, Some(NvDictMode::Strip)));
        assert!(should_strip_on_restore(true, false, Some(NvDictMode::Strip)));
    }

    #[test]
    fn parse_dict_id_variants() {
        let mut f_single_1 = Vec::from(ZSTD_FRAME_MAGIC);
        f_single_1.extend_from_slice(&[0x21, 0x42]);
        assert_eq!(parse_zstd_dict_id(&f_single_1), Ok(0x42));

        let mut f_win_2 = Vec::from(ZSTD_FRAME_MAGIC);
        f_win_2.extend_from_slice(&[0x02, 0x00, 0x34, 0x12]);
        assert_eq!(parse_zstd_dict_id(&f_win_2), Ok(0x1234));

        let mut f_win_4_trunc = Vec::from(ZSTD_FRAME_MAGIC);
        f_win_4_trunc.extend_from_slice(&[0x03, 0x00, 0x78, 0x56]);
        assert_eq!(parse_zstd_dict_id(&f_win_4_trunc), Err("truncated zstd frame header"));
    }

    fn make_variant_dict(tag: &[u8; 15]) -> Vec<u8> {
        let mut dict = TEST_DICT.to_vec();
        let needle = b"pipeline_stage_";
        let mut i = 150;
        while i + needle.len() <= dict.len() {
            if &dict[i..i + needle.len()] == needle {
                dict[i..i + needle.len()].copy_from_slice(tag);
                i += needle.len();
            } else {
                i += 1;
            }
        }
        dict
    }

    fn compress_with_dict(dict: &[u8], plaintext: &[u8]) -> Vec<u8> {
        let mut comp = zstd::bulk::Compressor::with_dictionary(3, dict).expect("zstd compressor");
        comp.compress(plaintext).expect("zstd compress")
    }

    /// `bin`, a frame without a dictionary, as the driver stores one with a dictionary.
    pub(in super::super) fn with_dictionary(bin: &CapturedBinary) -> Vec<CapturedBinary> {
        let ulen = u32::from_le_bytes(bin.data[..4].try_into().unwrap());
        let plain = decode_dictless_payload(bin, ulen as usize);
        let data = framed(ulen, &compress_with_dict(TEST_DICT, &plain));
        assert_eq!(parse_zstd_dict_id(&data[4..]), Ok(TEST_DICT_ID));
        vec![make_bin(0xaa, TEST_DICT.to_vec()), CapturedBinary { data, ..bin.clone() }]
    }

    pub(in super::super) fn decode_dictless_payload(bin: &CapturedBinary, expected_len: usize) -> Vec<u8> {
        let out = &bin.data;
        assert!(out.len() >= 12);
        assert_eq!(&out[0..4], &(expected_len as u32).to_le_bytes());
        assert_eq!(&out[4..8], &ZSTD_FRAME_MAGIC);
        assert_eq!(parse_zstd_dict_id(&out[4..]), Ok(0));
        let mut dec = FrameDecoder::new();
        let mut decoded = Vec::with_capacity(expected_len);
        dec.decode_all_to_vec(&out[4..], &mut decoded).expect("decode dictless frame");
        decoded
    }

    /// The restore's binaries by the other library, each frame unpacked: key, declared length and content.
    fn unpacked_by_ruzstd(bins: &[CapturedBinary]) -> Vec<(Vec<u8>, u32, Vec<u8>)> {
        bins.iter()
            .filter_map(|bin| {
                let key = bin.key[..bin.key_size as usize].to_vec();
                let mut dec = FrameDecoder::new();
                let ulen = match classify(&bin.data).expect("classify") {
                    Blob::Dict(_) => return None,
                    Blob::Plain if bin.data.get(4..8) != Some(&ZSTD_FRAME_MAGIC[..]) => return Some((key, 0, bin.data.clone())),
                    Blob::Plain => u32::from_le_bytes(bin.data[..4].try_into().unwrap()),
                    Blob::DictFrame { dict_id, ulen } => {
                        let dict_raw = bins
                            .iter()
                            .map(|b| b.data.as_slice())
                            .find(|d| matches!(classify(d), Ok(Blob::Dict(id)) if id == dict_id))
                            .expect("dict present");
                        dec.add_dict(Dictionary::decode_dict(dict_raw).expect("ruzstd dict")).expect("ruzstd add_dict");
                        ulen as u32
                    }
                };
                let mut decoded = Vec::with_capacity(ulen as usize);
                dec.decode_all_to_vec(&bin.data[4..], &mut decoded).expect("ruzstd decode");
                assert_eq!(decoded.len(), ulen as usize);
                Some((key, ulen, decoded))
            })
            .collect()
    }

    fn make_shader_like_payload(target_bytes: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(target_bytes + 256);
        let mut seq = 0u32;
        while out.len() < target_bytes {
            let line = format!(
                "pipeline_stage_{:02}_spirv_op_constant_binding_set_descriptor_layout_uniform_buffer_shader_entry_main_vertex_fragment_compute_{:04}_{:08x}\n",
                seq % 32,
                (seq.wrapping_mul(17)) % 10000,
                seq.wrapping_mul(0x9e37_79b1) ^ (seq >> 3),
            );
            out.extend_from_slice(line.as_bytes());
            seq = seq.wrapping_add(1);
        }
        out.truncate(target_bytes);
        out
    }

    #[test]
    fn distinct_dicts_sharing_id_do_not_collide() {
        let dict_b = make_variant_dict(b"compute_kernel_");
        assert_ne!(dict_b.as_slice(), TEST_DICT);
        assert!(matches!(classify(&dict_b), Ok(Blob::Dict(TEST_DICT_ID))));

        let plaintext_b = concat!(
            "compute_kernel_23_spirv_op_constant_binding_set_descriptor_layout_uniform_buffer_shader_entry_main_vertex_fragment_compute_0391\n",
            "compute_kernel_24_spirv_op_constant_binding_set_descriptor_layout_uniform_buffer_shader_entry_main_vertex_fragment_compute_0408\n",
            "compute_kernel_25_spirv_op_constant_binding_set_descriptor_layout_uniform_buffer_shader_entry_main_vertex_fragment_compute_0425\n",
        ).as_bytes();
        let frame_b = compress_with_dict(&dict_b, plaintext_b);
        assert_eq!(parse_zstd_dict_id(&frame_b), Ok(TEST_DICT_ID));

        let wrong_cache = DictCache::default();
        let wrong_decode = wrong_cache.decode(TEST_DICT_ID, TEST_DICT, &frame_b, plaintext_b.len());
        assert_ne!(wrong_decode.as_deref(), Ok(plaintext_b));

        let entry_a = dict_entry(0xa1);
        let entry_b = vec![
            make_bin(0xaa, dict_b.clone()),
            make_bin(0xb1, framed(plaintext_b.len() as u32, &frame_b)),
        ];

        let cache = DictCache::default();
        let out_a1 = transcode_for_restore(&entry_a, &cache).expect("a1").expect("transcoded");
        assert_eq!(decode_dictless_payload(&out_a1[0], TEST_PLAINTEXT.len()), TEST_PLAINTEXT);
        assert_eq!(cache.cached_dicts(), 1);

        let out_b1 = transcode_for_restore(&entry_b, &cache).expect("b1").expect("transcoded");
        assert_eq!(decode_dictless_payload(&out_b1[0], plaintext_b.len()), plaintext_b);
        assert_eq!(cache.cached_dicts(), 2);

        let out_a2 = transcode_for_restore(&entry_a, &cache).expect("a2").expect("transcoded");
        assert_eq!(decode_dictless_payload(&out_a2[0], TEST_PLAINTEXT.len()), TEST_PLAINTEXT);
        let out_b2 = transcode_for_restore(&entry_b, &cache).expect("b2").expect("transcoded");
        assert_eq!(decode_dictless_payload(&out_b2[0], plaintext_b.len()), plaintext_b);
        assert_eq!(cache.cached_dicts(), 2);

        let extra_tags: [&[u8; 15]; 3] = [b"raytrace_stage_", b"mesh_shader_01_", b"tess_domain_02_"];
        for (idx, tag) in extra_tags.iter().enumerate() {
            let extra_dict = make_variant_dict(tag);
            let extra_plain = format!(
                "{}23_spirv_op_constant_binding_set_descriptor_layout_uniform_buffer_shader_entry_main_vertex_fragment_compute_0391\n",
                std::str::from_utf8(*tag).unwrap(),
            );
            let extra_frame = compress_with_dict(&extra_dict, extra_plain.as_bytes());
            let entry = vec![
                make_bin(0xaa, extra_dict),
                make_bin(0xc0 + idx as u8, framed(extra_plain.len() as u32, &extra_frame)),
            ];
            let out = transcode_for_restore(&entry, &cache).expect("extra").expect("transcoded");
            assert_eq!(decode_dictless_payload(&out[0], extra_plain.len()), extra_plain.as_bytes());
        }
        assert_eq!(cache.cached_dicts(), MAX_CACHED_DICTS);
    }

    #[test]
    fn a_restore_holds_the_stored_content_in_order_and_packed() {
        let cache = DictCache::default();
        let plain = make_bin(0x22, b"uncompressed-non-zstd-blob".to_vec());
        let large_plaintext = make_shader_like_payload(32 * 1024);
        let large_frame = compress_with_dict(TEST_DICT, &large_plaintext);
        assert_eq!(parse_zstd_dict_id(&large_frame), Ok(TEST_DICT_ID));

        let bins = vec![
            make_bin(0x11, framed(ulen(), TEST_DICT_FRAME)),
            make_bin(0xaa, TEST_DICT.to_vec()),
            make_bin(0x33, framed(large_plaintext.len() as u32, &large_frame)),
            plain,
        ];

        let actual = transcode_for_restore(&bins, &cache).expect("restore").expect("transcoded");
        assert_eq!(unpacked_by_ruzstd(&actual), unpacked_by_ruzstd(&bins));
        assert!(actual[1].data.len() * 2 < large_plaintext.len(), "{} of {}", actual[1].data.len(), large_plaintext.len());
        assert_eq!(cache.idle_encoders.lock().unwrap().len(), 1, "one encoder serves every frame");
    }

    #[test]
    fn libzstd_cached_ddict_decode_is_at_least_2x_faster_than_ruzstd() {
        let plaintext = make_shader_like_payload(64 * 1024);
        let frame = compress_with_dict(TEST_DICT, &plaintext);
        assert_eq!(parse_zstd_dict_id(&frame), Ok(TEST_DICT_ID));

        let cache = DictCache::default();
        let warm_lib = cache
            .decode(TEST_DICT_ID, TEST_DICT, &frame, plaintext.len())
            .expect("libzstd warmup");
        assert_eq!(warm_lib, plaintext);

        let ruz_dict = Dictionary::decode_dict(TEST_DICT).expect("ruzstd dict");
        let mut ruz_dec = FrameDecoder::new();
        ruz_dec.add_dict(ruz_dict).expect("ruzstd add_dict");
        let mut warm_ruz = Vec::with_capacity(plaintext.len());
        ruz_dec.decode_all_to_vec(&frame, &mut warm_ruz).expect("ruzstd warmup");
        assert_eq!(warm_ruz, plaintext);

        const ITERS: usize = 32;
        let t_ruz = Instant::now();
        for _ in 0..ITERS {
            let mut out = Vec::with_capacity(plaintext.len());
            ruz_dec.decode_all_to_vec(black_box(&frame), &mut out).expect("ruzstd decode");
            black_box(out);
        }
        let ruz_elapsed = t_ruz.elapsed();

        let t_lib = Instant::now();
        for _ in 0..ITERS {
            let out = cache
                .decode(TEST_DICT_ID, black_box(TEST_DICT), black_box(&frame), plaintext.len())
                .expect("libzstd decode");
            black_box(out);
        }
        let lib_elapsed = t_lib.elapsed();

        let speedup = ruz_elapsed.as_secs_f64() / lib_elapsed.as_secs_f64().max(1e-9);
        println!(
            "nvdict decode speedup: {speedup:.2}x (ruzstd={ruz_elapsed:?}, libzstd={lib_elapsed:?})",
        );
        assert!(
            speedup >= 2.0,
            "expected >=2.0x decode speedup, got {speedup:.2}x (ruzstd={ruz_elapsed:?}, libzstd={lib_elapsed:?})",
        );
    }
}
