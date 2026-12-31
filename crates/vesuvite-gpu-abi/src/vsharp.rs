//! The console's buffer descriptor (GFX10.3 `V#`), to hold a view's numbers against.
//!
//! Field positions are `src/amd/registers/gfx10-rsrc.json` of Mesa, as `gfx1036_isa_matrix/descriptors.rs` proved them on that GPU.

const RESOURCE_LEVEL: u32 = 1 << 24;
const FORMAT_32_UINT: u32 = 20;
const MAX_STRIDE: u32 = 0x3fff;
/// Format numbers from here on do not fit a `V#`: only images have them.
pub const FIRST_IMAGE_ONLY: u32 = 128;
/// `DST_SEL` of the four channels in their own order.
pub const XYZW: u32 = 4 | 5 << 3 | 6 << 6 | 7 << 9;
/// A constant buffer is an array of `float4` rows, which console code indexes with `idxen`.
pub const CBV_ROW_BYTES: u32 = 16;
/// Checks the index against `NUM_RECORDS` and the offset against the stride.
const OOB_INDEX_AND_OFFSET: u32 = 0;
const OOB_INDEX_ONLY: u32 = 1;
const OOB_RAW: u32 = 3;

/// The D3D view a `V#` stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferKind {
    Raw,
    Structured,
    Typed,
    Cbv,
}

/// The format of a typed view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VsharpFormat {
    /// Unified `FORMAT` number.
    pub hw: u32,
    /// `DST_SEL_X..W`, the low 12 bits of word 3.
    pub dst_sel: u32,
    /// Bytes of one texel, or of one 4x4 block.
    pub bytes: u32,
    /// Texels per element side: 1, or 4 for block compression.
    pub block: u32,
}

/// A `V#` at address 0 over `len_bytes` bytes, as AMD's PAL writes it (`CreateTypedBufferViewSrds`, `CreateUntypedBufferViewSrds`):
/// raw views count bytes and check the whole access, the others count elements and check only the index. A constant buffer
/// counts rows and checks the offset too, so that an access the binder failed to refuse reads 0 and not its neighbour.
/// Swizzle and `ADD_TID_ENABLE` are always clear.
pub fn encode_vsharp(len_bytes: u64, stride: u32, format: Option<VsharpFormat>, kind: BufferKind) -> Result<[u32; 4], String> {
    let bad = |why: String| format!("{kind:?} view of {len_bytes} bytes, stride {stride}: {why}");
    let elements = |size: u32| {
        if len_bytes.is_multiple_of(u64::from(size)) {
            Ok(len_bytes / u64::from(size))
        } else {
            Err(bad(format!("not a whole number of {size}-byte elements")))
        }
    };
    let (stride, records, hw, dst_sel, oob) = match (kind, format) {
        (BufferKind::Raw, None) if stride <= 1 => (0, len_bytes, FORMAT_32_UINT, XYZW, OOB_RAW),
        (BufferKind::Cbv, None) if stride == CBV_ROW_BYTES => {
            (stride, elements(stride)?, FORMAT_32_UINT, XYZW, OOB_INDEX_AND_OFFSET)
        }
        (BufferKind::Structured, None) if (2..=MAX_STRIDE).contains(&stride) => {
            (stride, elements(stride)?, FORMAT_32_UINT, XYZW, OOB_INDEX_ONLY)
        }
        (BufferKind::Typed, Some(f)) if stride == f.bytes && stride > 0 && f.block == 1 && f.hw < FIRST_IMAGE_ONLY => {
            (stride, elements(stride)?, f.hw, f.dst_sel, OOB_INDEX_ONLY)
        }
        _ => return Err(bad(format!("no V# for format {format:?}"))),
    };
    let records = u32::try_from(records).map_err(|_| bad("NUM_RECORDS exceeds 32 bits".into()))?;
    Ok([0, stride << 16, records, dst_sel | hw << 12 | RESOURCE_LEVEL | oob << 28])
}

/// `STRIDE`: bytes from one element to the next, 0 in a raw view.
pub const fn vsharp_stride(words: [u32; 4]) -> u32 {
    words[1] >> 16 & MAX_STRIDE
}

/// `NUM_RECORDS`: elements, or bytes in a raw view.
pub const fn vsharp_records(words: [u32; 4]) -> u32 {
    words[2]
}
