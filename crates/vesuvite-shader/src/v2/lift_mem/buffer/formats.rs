use super::super::super::contracts::{Phase, V2Error};
use super::super::super::ir::{
    Args, CompType, CvtOp, FpMode, IntOp, MemOp, NanPolicy, Op, Precision, Rounding,
    Scalar, Scale, Ty, ValueId,
};
use super::super::super::lift_cfg::SiteCx;
use super::super::{Facts, fill_result, vec_ty};
use super::{Shape, extract, int};

/// Numeric kind of a unified buffer format's channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Num {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// One GFX10 unified buffer format: channel widths from the least significant bit, and their numeric kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UnifiedFormat {
    pub widths: &'static [u8],
    pub num: Num,
}

impl UnifiedFormat {
    pub fn comp(self) -> CompType {
        match self.num {
            Num::Unorm => CompType::Unorm,
            Num::Snorm => CompType::Snorm,
            Num::Uint => CompType::Uint,
            Num::Sint => CompType::Sint,
            Num::Uscaled | Num::Sscaled | Num::Float => CompType::Float,
        }
    }

    pub fn bytes(self) -> u32 {
        self.widths.iter().map(|&w| u32::from(w)).sum::<u32>() / 8
    }

    /// Dword pieces of a per-dword split; never above `FORMAT_PIECES`.
    pub fn pieces(self) -> u8 {
        (self.bytes() / 4) as u8
    }
}

/// Effect slots a formatted access may split into: a unified format spans at most 16 bytes.
pub(in crate::v2::lift_mem) const FORMAT_PIECES: usize = 4;

/// The GFX10 unified format `format` (`BUF_FMT_*` numbering); names list channels from the most significant bit.
pub(crate) fn unified_format(format: u8) -> Option<UnifiedFormat> {
    use Num::*;
    const SIX: &[Num] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const SEVEN: &[Num] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WIDE: &[Num] = &[Uint, Sint, Float];
    const GROUPS: [(u8, &[u8], &[Num]); 14] = [
        (1, &[8], SIX),
        (7, &[16], SEVEN),
        (14, &[8, 8], SIX),
        (20, &[32], WIDE),
        (23, &[16, 16], SEVEN),
        (30, &[11, 11, 10], SEVEN),
        (37, &[10, 11, 11], SEVEN),
        (44, &[2, 10, 10, 10], SIX),
        (50, &[10, 10, 10, 2], SIX),
        (56, &[8, 8, 8, 8], SIX),
        (62, &[32, 32], WIDE),
        (65, &[16, 16, 16, 16], SEVEN),
        (72, &[32, 32, 32], WIDE),
        (75, &[32, 32, 32, 32], WIDE),
    ];
    GROUPS.iter().find_map(|&(first, widths, nums)| {
        let k = format.checked_sub(first)?;
        nums.get(usize::from(k)).map(|&num| UnifiedFormat { widths, num })
    })
}

/// Conversions that neither flush nor saturate: every unpacked value is exact or correctly rounded.
fn exact_mode() -> FpMode {
    FpMode {
        precision: Precision::Single,
        rounding: Rounding::NearestEven,
        nan: NanPolicy::PreservePayload,
        flush_input: false,
        flush_output: false,
        absolute: [false; 3],
        negate: [false; 3],
        negate_hi: [false; 3],
        scale: Scale::One,
        clamp: false,
        legacy: false,
        ieee: true,
        dx10_clamp: true,
    }
}

fn k32(cx: &mut SiteCx<'_>, x: u32) -> ValueId {
    cx.konst(Ty::U32, u64::from(x))
}

pub(super) fn int_k(cx: &mut SiteCx<'_>, op: IntOp, a: ValueId, k: u32) -> ValueId {
    let k = k32(cx, k);
    int(cx, Ty::U32, op, &[a, k])
}

fn select32(cx: &mut SiteCx<'_>, condition: ValueId, yes: ValueId, no: ValueId) -> ValueId {
    cx.push(Ty::U32, Op::Select { condition, yes, no })
}

/// `U32` bits of the `F32` conversion of `x` (unsigned or signed `U32`).
fn from_int(cx: &mut SiteCx<'_>, x: ValueId, signed: bool) -> ValueId {
    let f = cx.push(Ty::F32, Op::Cvt(CvtOp::FromInt { signed }, Args::new(&[x]), exact_mode()));
    cx.push(Ty::U32, Op::Bitcast(f))
}

/// `U32` bits of the `F32` value of the binary16 in the low half of `x`, NaN payloads kept.
fn half_to_f32(cx: &mut SiteCx<'_>, x: ValueId) -> ValueId {
    let f = cx.push(Ty::F32, Op::Cvt(CvtOp::FromHalfBits, Args::new(&[x]), exact_mode()));
    cx.push(Ty::U32, Op::Bitcast(f))
}

/// `U32` bits of the `F32` nearest `a / (2^m - 1)`, for a `U32` integer `a` no larger in magnitude.
fn norm(cx: &mut SiteCx<'_>, a: ValueId, m: u8, signed: bool) -> ValueId {
    if m == 1 {
        return from_int(cx, a, signed);
    }
    let op = CvtOp::FromNorm { den: ((1u32 << m) - 1) as u16, signed };
    let f = cx.push(Ty::F32, Op::Cvt(op, Args::new(&[a]), exact_mode()));
    cx.push(Ty::U32, Op::Bitcast(f))
}

/// One channel of `width` bits at bit `shift` of `word`, unpacked per `num` into its 32-bit register value.
fn unpack_channel(cx: &mut SiteCx<'_>, num: Num, word: ValueId, shift: u8, width: u8) -> ValueId {
    let field = if width == 32 {
        word
    } else {
        let at = int_k(cx, IntOp::Lshr, word, u32::from(shift));
        int_k(cx, IntOp::And, at, (1 << width) - 1)
    };
    let sext = |cx: &mut SiteCx<'_>| {
        if width == 32 {
            field
        } else {
            int(cx, Ty::U32, IntOp::SignExtend { from: width }, &[field])
        }
    };
    match (num, width) {
        (Num::Uint, _) => field,
        (Num::Sint, _) => sext(cx),
        (Num::Uscaled, _) => from_int(cx, field, false),
        (Num::Sscaled, _) => {
            let s = sext(cx);
            from_int(cx, s, true)
        }
        (Num::Float, 32) => field,
        (Num::Float, _) => {
            let half = match width {
                11 => int_k(cx, IntOp::Shl, field, 4),
                10 => int_k(cx, IntOp::Shl, field, 5),
                _ => field,
            };
            half_to_f32(cx, half)
        }
        (Num::Unorm, _) => norm(cx, field, width, false),
        (Num::Snorm, _) => {
            let s = sext(cx);
            let least = k32(cx, 1u32.wrapping_sub(1 << (width - 1)));
            let a = int(cx, Ty::U32, IntOp::Max { signed: true }, &[s, least]);
            norm(cx, a, width - 1, true)
        }
    }
}

/// What a formatted load reads for the channels past its format (RDNA2 Table 31).
#[derive(Clone, Copy, Debug)]
pub(in crate::v2::lift_mem) enum Missing {
    /// MTBUF: DST_SEL is the identity `X000`/`XY00`/`XYZ0`, so every missing channel is 0, in range or not.
    Zero,
    /// MUBUF `buffer_load_format_*`: the resource's DST_SEL reads `(0, 0, 0, 1)`, all zero when the element (this predicate) is out of range.
    One(ValueId),
}

/// The first `count` channels of the element in little-endian dwords `words`, as `U32` registers; missing channels per `missing`.
pub(in crate::v2::lift_mem) fn unpack(
    cx: &mut SiteCx<'_>,
    fmt: UnifiedFormat,
    words: &[ValueId],
    count: u8,
    missing: Missing,
) -> Vec<ValueId> {
    let mut out = Vec::new();
    let mut at = 0u32;
    for &width in fmt.widths.iter().take(usize::from(count)) {
        let word = words[(at / 32) as usize];
        out.push(unpack_channel(cx, fmt.num, word, (at % 32) as u8, width));
        at += u32::from(width);
    }
    for c in out.len()..usize::from(count) {
        let one = match fmt.num {
            Num::Uint | Num::Sint => 1,
            _ => 0x3f80_0000,
        };
        let zero = k32(cx, 0);
        out.push(match (c, missing) {
            (3, Missing::One(ok)) => {
                let one = k32(cx, one);
                select32(cx, ok, one, zero)
            }
            _ => zero,
        });
    }
    out
}

macro_rules! raw_view_stores {
    ($($n:literal)*) => { &[$(($n, concat!($n, " through a raw buffer view"))),*] };
}

/// Every formatted store mnemonic with its refusal through a raw buffer view, naming the instruction as v1 does.
pub(super) const RAW_VIEW_STORES: &[(&str, &str)] = raw_view_stores!(
    "buffer_store_format_x" "buffer_store_format_xy" "buffer_store_format_xyz" "buffer_store_format_xyzw"
    "buffer_store_format_d16_x" "buffer_store_format_d16_xy" "buffer_store_format_d16_xyz" "buffer_store_format_d16_xyzw"
    "buffer_store_format_d16_hi_x"
    "tbuffer_store_format_x" "tbuffer_store_format_xy" "tbuffer_store_format_xyz" "tbuffer_store_format_xyzw"
    "tbuffer_store_format_d16_x" "tbuffer_store_format_d16_xy" "tbuffer_store_format_d16_xyz" "tbuffer_store_format_d16_xyzw"
);

/// Why formatted store `name` cannot go through a raw buffer view.
pub(super) fn raw_view_store_refusal(name: &str) -> &'static str {
    (RAW_VIEW_STORES.iter())
        .find(|(n, _)| *n == name)
        .map_or("formatted store through a raw buffer view", |(_, why)| why)
}

/// The unified format of formatted access `name` lowered as raw loads, refusing what that lowering cannot read.
pub(super) fn raw_format(cx: &mut SiteCx<'_>, name: &str, s: Shape, format: Option<u8>) -> Result<UnifiedFormat, V2Error> {
    if s.op != MemOp::Load {
        return Err(cx.refuse(Phase::Lift, raw_view_store_refusal(name)));
    }
    if s.d16 {
        return Err(cx.refuse(Phase::Lift, "d16 formatted load through a raw buffer view"));
    }
    let fmt = format
        .and_then(unified_format)
        .ok_or_else(|| cx.refuse(Phase::Lift, "formatted load of an unknown buffer format"))?;
    if fmt.bytes() < 2 {
        return Err(cx.refuse(Phase::Lift, "byte-wide formatted load through a raw buffer view"));
    }
    Ok(fmt)
}

/// The loaded type of a raw formatted element: one `U16`, or its dwords.
pub(super) fn raw_ty(fmt: UnifiedFormat) -> Ty {
    match fmt.bytes() {
        2 => Ty::U16,
        b => vec_ty(Scalar::U32, (b / 4) as u8),
    }
}

/// Fill the result registers from the raw element `loaded` of `raw_ty(fmt)`, its missing channels per `missing`.
pub(super) fn finish_raw(
    cx: &mut SiteCx<'_>,
    f: &Facts,
    fmt: UnifiedFormat,
    s: Shape,
    loaded: &[ValueId],
    missing: Missing,
) -> Result<(), V2Error> {
    let words: Vec<ValueId> = match (raw_ty(fmt), loaded) {
        (Ty::U16, [h]) => {
            let zero = cx.konst(Ty::U16, 0);
            let pair = cx.push(Ty::U16X2, Op::Compose(vec![*h, zero]));
            vec![cx.push(Ty::U32, Op::Bitcast(pair))]
        }
        (Ty::S(_), [w]) => vec![*w],
        (_, [v]) => (0..fmt.bytes() / 4).map(|k| extract(cx, Ty::U32, *v, k as u8)).collect(),
        (_, ws) => ws.to_vec(),
    };
    if f.defs.is_empty() {
        return Ok(());
    }
    let channels = unpack(cx, fmt, &words, s.count, missing);
    match channels.as_slice() {
        [c] => fill_result(cx, f, Ty::U32, Op::Bitcast(*c)),
        cs => fill_result(cx, f, Ty::V(Scalar::U32, s.count), Op::Compose(cs.to_vec())),
    }
}

pub(super) fn elide_rest(cx: &mut SiteCx<'_>, f: &Facts, used: usize) -> Result<(), V2Error> {
    for _ in used..f.effects {
        cx.elide_effect()?;
    }
    Ok(())
}
