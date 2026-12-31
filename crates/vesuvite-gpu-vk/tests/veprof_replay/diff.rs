//! Type-aware comparison of typed readbacks: `NvObservation` vs attested `Exact` on one device, and one case across targets for the diff sweep.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fmt::Write as _;

use ash::vk;
use serde::{Deserialize, Serialize};

use super::capture::UnsupportedReadSplit;
use super::records::judge::{DO_THEY_FIT, JUDGED, verdicts};
use super::types::{
    AdmissionSummaryManifest, CaseExecutionResult, CaseId, ExclusionReason, GoldenManifest, REQUIRED_TARGETS,
    StageCombo, TargetId,
};

pub mod budget;
mod coverage;
pub mod filter;
pub mod turns;

use budget::ExclusionBudget;

/// Absolute float tolerance; an element also passes within `FLOAT_REL_TOL` relative error.
pub const FLOAT_ABS_TOL: f64 = 1e-4;
pub const FLOAT_REL_TOL: f64 = 1e-3;
/// One step of the storage encoding always passes: a 1-ULP R11/G11/B10 step alone is ~1.6% relative.
pub const FLOAT_MAX_ULP: f64 = 1.0;
/// Normalized formats may differ by at most this many integer codes per channel.
pub const NORM_MAX_LSB: u64 = 1;
const MAX_FAILURES_PER_OUTPUT: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputClass {
    Buffer,
    StorageImage,
    ColorAttachment,
    DepthAttachment,
}

/// One canonical readback, in hash order, with the format it was read back as (`UNDEFINED` for buffers).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypedOutput {
    pub key: String,
    pub class: OutputClass,
    pub format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub bytes: Vec<u8>,
}

/// How one output's bytes are decoded for comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    /// Bit-exact: integers, stencil, untyped SSBO words, and every unclassified format.
    Raw,
    F32,
    F16,
    /// `B10G11R11_UFLOAT_PACK32`: R 11 bits @0, G 11 bits @11, B 10 bits @22.
    Ufloat11_11_10,
    /// `E5B9G9R9_UFLOAT_PACK32`: 9-bit mantissas @0/@9/@18, shared exponent @27.
    SharedExp9995,
    /// Per-field `(bits, shift)` integer codes inside a little-endian word of `word_bytes`.
    Norm { signed: bool, word_bytes: usize, fields: &'static [(u32, u32)] },
}

const NORM8: &[(u32, u32)] = &[(8, 0)];
const NORM16: &[(u32, u32)] = &[(16, 0)];
const NORM24: &[(u32, u32)] = &[(24, 0)];
const NORM_10_10_10_2: &[(u32, u32)] = &[(10, 0), (10, 10), (10, 20), (2, 30)];

impl Codec {
    /// Buffers are always `Raw`: v2 SSBOs are untyped words whose float-ness no binding metadata proves.
    pub fn of(class: OutputClass, format: vk::Format, aspect: vk::ImageAspectFlags) -> Self {
        use vk::Format as F;
        if class == OutputClass::Buffer {
            return Codec::Raw;
        }
        let color = aspect == vk::ImageAspectFlags::COLOR;
        let depth = aspect == vk::ImageAspectFlags::DEPTH;
        match format {
            F::R32_SFLOAT | F::R32G32_SFLOAT | F::R32G32B32_SFLOAT | F::R32G32B32A32_SFLOAT if color => Codec::F32,
            F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT if depth => Codec::F32,
            F::R16_SFLOAT | F::R16G16_SFLOAT | F::R16G16B16A16_SFLOAT if color => Codec::F16,
            F::B10G11R11_UFLOAT_PACK32 if color => Codec::Ufloat11_11_10,
            F::E5B9G9R9_UFLOAT_PACK32 if color => Codec::SharedExp9995,
            F::R8_UNORM
            | F::R8G8_UNORM
            | F::R8G8B8A8_UNORM
            | F::B8G8R8A8_UNORM
            | F::A8B8G8R8_UNORM_PACK32
            | F::R8_SRGB
            | F::R8G8_SRGB
            | F::R8G8B8A8_SRGB
            | F::B8G8R8A8_SRGB
            | F::A8B8G8R8_SRGB_PACK32
                if color =>
            {
                Codec::Norm { signed: false, word_bytes: 1, fields: NORM8 }
            }
            F::R8_SNORM | F::R8G8_SNORM | F::R8G8B8A8_SNORM | F::B8G8R8A8_SNORM | F::A8B8G8R8_SNORM_PACK32 if color => {
                Codec::Norm { signed: true, word_bytes: 1, fields: NORM8 }
            }
            F::R16_UNORM | F::R16G16_UNORM | F::R16G16B16A16_UNORM if color => {
                Codec::Norm { signed: false, word_bytes: 2, fields: NORM16 }
            }
            F::D16_UNORM | F::D16_UNORM_S8_UINT if depth => Codec::Norm { signed: false, word_bytes: 2, fields: NORM16 },
            F::R16_SNORM | F::R16G16_SNORM | F::R16G16B16A16_SNORM if color => {
                Codec::Norm { signed: true, word_bytes: 2, fields: NORM16 }
            }
            F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32 if color => {
                Codec::Norm { signed: false, word_bytes: 4, fields: NORM_10_10_10_2 }
            }
            F::D24_UNORM_S8_UINT | F::X8_D24_UNORM_PACK32 if depth => Codec::Norm { signed: false, word_bytes: 4, fields: NORM24 },
            _ => Codec::Raw,
        }
    }

    fn word_bytes(self) -> usize {
        match self {
            Codec::Raw | Codec::F32 | Codec::Ufloat11_11_10 | Codec::SharedExp9995 => 4,
            Codec::F16 => 2,
            Codec::Norm { word_bytes, .. } => word_bytes,
        }
    }

    fn channels(self) -> usize {
        match self {
            Codec::Ufloat11_11_10 | Codec::SharedExp9995 => 3,
            Codec::Norm { fields, .. } => fields.len(),
            Codec::Raw | Codec::F32 | Codec::F16 => 1,
        }
    }
}

/// The outcome of one exact-vs-NvObservation comparison; it passes only when `failures` is empty.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TypedDiffSummary {
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub max_lsb_err: u64,
    pub differing_elements: u64,
    pub total_elements: u64,
    pub exact_bytes_match: bool,
    pub failures: Vec<String>,
}

impl TypedDiffSummary {
    pub fn passed(&self) -> bool {
        self.failures.is_empty()
    }
}

impl fmt::Display for TypedDiffSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} differing={}/{} max_abs_err={:.3e} max_rel_err={:.3e} max_lsb_err={} exact_bytes_match={}",
            if self.passed() { "PASS" } else { "FAIL" },
            self.differing_elements,
            self.total_elements,
            self.max_abs_err,
            self.max_rel_err,
            self.max_lsb_err,
            self.exact_bytes_match
        )?;
        for failure in &self.failures {
            write!(f, "\n    {failure}")?;
        }
        Ok(())
    }
}

fn word(bytes: &[u8]) -> u32 {
    bytes.iter().rev().fold(0u32, |acc, &b| (acc << 8) | u32::from(b))
}

fn half_to_f64(h: u32) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    small_float(h & 0x7fff, 10) * sign
}

/// An unsigned float with a 5-bit exponent (bias 15) above `mant_bits` of mantissa.
fn small_float(bits: u32, mant_bits: u32) -> f64 {
    let exp = (bits >> mant_bits) & 0x1f;
    let mant = f64::from(bits & ((1 << mant_bits) - 1));
    let scale = f64::from(1u32 << mant_bits);
    match exp {
        0 => mant / scale * 2f64.powi(-14),
        0x1f if mant == 0.0 => f64::INFINITY,
        0x1f => f64::NAN,
        e => (1.0 + mant / scale) * 2f64.powi(e as i32 - 15),
    }
}

/// Distance in representable steps of the storage encoding between channel `c` of words `a` and `b`.
fn ulp_distance(codec: Codec, a: &[u8], b: &[u8], c: usize) -> f64 {
    let ordered = |v: u32, sign: u32| -> i64 { if v & sign != 0 { -i64::from(v & (sign - 1)) } else { i64::from(v) } };
    let (x, y) = (word(a), word(b));
    match codec {
        Codec::F32 => ordered(x, 1 << 31).abs_diff(ordered(y, 1 << 31)) as f64,
        Codec::F16 => ordered(x, 1 << 15).abs_diff(ordered(y, 1 << 15)) as f64,
        Codec::Ufloat11_11_10 => {
            let field = |v: u32| [v & 0x7ff, (v >> 11) & 0x7ff, v >> 22][c];
            f64::from(field(x).abs_diff(field(y)))
        }
        Codec::SharedExp9995 => {
            let step = 2f64.powi((x >> 27).max(y >> 27) as i32 - 15 - 9);
            (decode_floats(codec, a)[c] - decode_floats(codec, b)[c]).abs() / step
        }
        Codec::Raw | Codec::Norm { .. } => unreachable!("not a float codec"),
    }
}

fn decode_floats(codec: Codec, w: &[u8]) -> Vec<f64> {
    let v = word(w);
    match codec {
        Codec::F32 => vec![f64::from(f32::from_bits(v))],
        Codec::F16 => vec![half_to_f64(v)],
        Codec::Ufloat11_11_10 => vec![small_float(v & 0x7ff, 6), small_float((v >> 11) & 0x7ff, 6), small_float(v >> 22, 5)],
        Codec::SharedExp9995 => {
            let scale = 2f64.powi((v >> 27) as i32 - 15 - 9);
            (0..3).map(|i| f64::from((v >> (9 * i)) & 0x1ff) * scale).collect()
        }
        Codec::Raw | Codec::Norm { .. } => unreachable!("not a float codec"),
    }
}

fn norm_codes(signed: bool, fields: &[(u32, u32)], w: &[u8]) -> Vec<i64> {
    let v = u64::from(word(w));
    fields
        .iter()
        .map(|&(bits, shift)| {
            let raw = (v >> shift) & ((1u64 << bits) - 1);
            if signed && raw >> (bits - 1) != 0 { raw as i64 - (1i64 << bits) } else { raw as i64 }
        })
        .collect()
}

/// Why `got` is not an acceptable `NvObservation` rendering of `want`, with the finite errors it measured.
fn float_violation(want: f64, got: f64, ulps: f64) -> (Option<&'static str>, f64, f64) {
    if want.is_nan() {
        return (if got.is_nan() { None } else { Some("exact NaN lost") }, 0.0, 0.0);
    }
    if want.is_infinite() {
        return (if got == want { None } else { Some("exact Inf changed") }, 0.0, 0.0);
    }
    if !got.is_finite() {
        return (Some(if got.is_nan() { "new NaN" } else { "new Inf" }), 0.0, 0.0);
    }
    let abs = (want - got).abs();
    let mag = want.abs().max(got.abs());
    let rel = if mag == 0.0 { 0.0 } else { abs / mag };
    let ok = abs <= FLOAT_ABS_TOL || rel <= FLOAT_REL_TOL || ulps <= FLOAT_MAX_ULP;
    (if ok { None } else { Some("float drift beyond 1e-4 abs / 1e-3 rel / 1 ULP") }, abs, rel)
}

struct OutputTally<'a> {
    key: &'a str,
    sum: &'a mut TypedDiffSummary,
    violations: usize,
    shown: Vec<String>,
}

impl OutputTally<'_> {
    fn violate(&mut self, detail: impl FnOnce() -> String) {
        self.violations += 1;
        if self.shown.len() < MAX_FAILURES_PER_OUTPUT {
            self.shown.push(detail());
        }
    }

    fn finish(self, codec: Codec) {
        if self.violations > 0 {
            self.sum.failures.push(format!(
                "{}: {} violating element(s) under {codec:?}: {}",
                self.key,
                self.violations,
                self.shown.join("; ")
            ));
        }
    }
}

fn compare_output(want: &TypedOutput, got: &TypedOutput, sum: &mut TypedDiffSummary) {
    let codec = Codec::of(want.class, want.format, want.aspect);
    let size = codec.word_bytes();
    sum.total_elements += (want.bytes.len().div_ceil(size) * codec.channels()) as u64;
    // Raw is bit-exact per byte, so a ragged tail word is compared like any other.
    if codec != Codec::Raw && !want.bytes.len().is_multiple_of(size) {
        sum.failures.push(format!(
            "{}: {} bytes is not a whole number of {size}-byte {codec:?} elements",
            want.key,
            want.bytes.len()
        ));
        return;
    }
    if want.bytes == got.bytes {
        return;
    }
    let mut t = OutputTally { key: &want.key, sum, violations: 0, shown: Vec::new() };
    for (i, (a, b)) in want.bytes.chunks(size).zip(got.bytes.chunks(size)).enumerate() {
        if a == b {
            continue;
        }
        match codec {
            Codec::Raw => {
                t.sum.differing_elements += 1;
                t.violate(|| format!("word {i}: {:#010x} != exact {:#010x} (bit-exact required)", word(b), word(a)));
            }
            Codec::Norm { signed, fields, .. } => {
                for (c, (x, y)) in norm_codes(signed, fields, a).into_iter().zip(norm_codes(signed, fields, b)).enumerate() {
                    let lsb = x.abs_diff(y);
                    if lsb == 0 {
                        continue;
                    }
                    t.sum.differing_elements += 1;
                    t.sum.max_lsb_err = t.sum.max_lsb_err.max(lsb);
                    if lsb > NORM_MAX_LSB {
                        t.violate(|| format!("element {i}.{c}: code {y} vs exact {x} ({lsb} LSB > {NORM_MAX_LSB})"));
                    }
                }
            }
            _ => {
                for (c, (x, y)) in decode_floats(codec, a).into_iter().zip(decode_floats(codec, b)).enumerate() {
                    if x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()) {
                        continue;
                    }
                    t.sum.differing_elements += 1;
                    let (why, abs, rel) = float_violation(x, y, ulp_distance(codec, a, b, c));
                    t.sum.max_abs_err = t.sum.max_abs_err.max(abs);
                    t.sum.max_rel_err = t.sum.max_rel_err.max(rel);
                    if let Some(why) = why {
                        t.violate(|| format!("element {i}.{c}: {y:e} vs exact {x:e} ({why})"));
                    }
                }
            }
        }
    }
    t.finish(codec);
}

/// Compares the `NvObservation` readback `nvobs` against the attested `Exact` readback `exact` of the same case and target.
pub fn compare_outputs(exact: &[TypedOutput], nvobs: &[TypedOutput]) -> TypedDiffSummary {
    compare_readbacks(exact, nvobs, ["exact", "nvobs"], false)
}

/// Compares the readbacks of one case on two different targets; a D24S8 vs D32S8 depth pair is compared as normalized depth.
pub fn compare_cross_target_outputs(lhs: &[TypedOutput], rhs: &[TypedOutput]) -> TypedDiffSummary {
    compare_readbacks(lhs, rhs, ["lhs", "rhs"], true)
}

const D24_STEP: f64 = 1.0 / 16_777_215.0;

/// RADV promotes D24S8 to D32S8 where RTX keeps it native, so only this pair of depth-stencil formats is cross-target comparable.
fn is_cross_depth_stencil_pair(want: &TypedOutput, got: &TypedOutput) -> bool {
    let ds = |f| matches!(f, vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT);
    want.class == OutputClass::DepthAttachment
        && got.class == OutputClass::DepthAttachment
        && want.aspect == got.aspect
        && want.format != got.format
        && ds(want.format)
        && ds(got.format)
}

fn depth_texels(o: &TypedOutput) -> Vec<f64> {
    o.bytes
        .chunks_exact(4)
        .map(|w| match o.format {
            vk::Format::D24_UNORM_S8_UINT => f64::from(word(w) & 0x00ff_ffff) * D24_STEP,
            _ => f64::from(f32::from_bits(word(w))),
        })
        .collect()
}

fn compare_cross_depth(want: &TypedOutput, got: &TypedOutput, sum: &mut TypedDiffSummary) {
    let len = want.bytes.len();
    sum.total_elements += len.div_ceil(4) as u64;
    if len != got.bytes.len() || !len.is_multiple_of(4) {
        sum.failures.push(format!(
            "{}: cross-format depth {:?} {} bytes vs {:?} {} bytes is not one 4-byte texel per texel",
            want.key,
            want.format,
            len,
            got.format,
            got.bytes.len()
        ));
        return;
    }
    let mut t = OutputTally { key: &want.key, sum, violations: 0, shown: Vec::new() };
    for (i, (x, y)) in depth_texels(want).into_iter().zip(depth_texels(got)).enumerate() {
        if x.to_bits() == y.to_bits() {
            continue;
        }
        t.sum.differing_elements += 1;
        if !x.is_finite() || !y.is_finite() {
            t.violate(|| format!("texel {i}: depth {y:e} vs {x:e} (non-finite depth)"));
            continue;
        }
        let abs = (x - y).abs();
        let mag = x.abs().max(y.abs());
        let rel = if mag == 0.0 { 0.0 } else { abs / mag };
        t.sum.max_abs_err = t.sum.max_abs_err.max(abs);
        t.sum.max_rel_err = t.sum.max_rel_err.max(rel);
        if !(abs <= FLOAT_ABS_TOL || rel <= FLOAT_REL_TOL || abs <= D24_STEP) {
            t.violate(|| format!("texel {i}: depth {y:e} vs {x:e} (beyond 1e-4 abs / 1e-3 rel / 1 D24 step)"));
        }
    }
    if t.violations > 0 {
        t.sum.failures.push(format!(
            "{}: {} violating texel(s) under normalized {:?} vs {:?} depth: {}",
            t.key,
            t.violations,
            want.format,
            got.format,
            t.shown.join("; ")
        ));
    }
}

fn compare_readbacks(want_all: &[TypedOutput], got_all: &[TypedOutput], names: [&str; 2], cross: bool) -> TypedDiffSummary {
    let [want_name, got_name] = names;
    let mut sum = TypedDiffSummary::default();
    let keys = |outs: &[TypedOutput]| outs.iter().map(|o| o.key.clone()).collect::<Vec<_>>();
    let (want_keys, got_keys) = (keys(want_all), keys(got_all));
    if want_keys != got_keys {
        sum.failures.push(format!("output resource keys differ: {want_name} {want_keys:?} vs {got_name} {got_keys:?}"));
    }
    for (name, list) in [(want_name, &want_keys), (got_name, &got_keys)] {
        if list.iter().collect::<BTreeSet<_>>().len() != list.len() {
            sum.failures.push(format!("{name} readback repeats an output key: {list:?}"));
        }
    }
    if want_all.is_empty() {
        sum.failures.push(format!("{want_name} readback has no outputs"));
    }
    if !sum.failures.is_empty() {
        return sum;
    }
    let mut normalized = false;
    for (want, got) in want_all.iter().zip(got_all) {
        if cross && is_cross_depth_stencil_pair(want, got) {
            if want.aspect == vk::ImageAspectFlags::DEPTH {
                normalized = true;
                compare_cross_depth(want, got, &mut sum);
                continue;
            }
            if want.bytes.len() == got.bytes.len() && Codec::of(want.class, want.format, want.aspect) == Codec::Raw {
                compare_output(want, got, &mut sum);
                continue;
            }
        }
        let shape = |o: &TypedOutput| (o.class, o.format, o.aspect, o.bytes.len());
        if shape(want) != shape(got) {
            sum.failures.push(format!(
                "{}: shape (class, format, aspect, bytes) {:?} != {want_name} {:?}",
                want.key,
                shape(got),
                shape(want)
            ));
            continue;
        }
        compare_output(want, got, &mut sum);
    }
    sum.exact_bytes_match =
        !normalized && sum.failures.is_empty() && want_all.iter().zip(got_all).all(|(a, b)| a.bytes == b.bytes);
    sum
}

pub const DIFF_REPORT_SCHEMA_VERSION: u32 = 2;

/// The target pairs every diff case is compared on: cross-vendor wave32, cross-vendor + cross-wave, and same-GPU wave32 vs wave64.
pub const DIFF_PAIRS: [(TargetId, TargetId); 3] = [
    (TargetId::Rtx4090W32, TargetId::RadvW32),
    (TargetId::Rtx4090W32, TargetId::RadvW64),
    (TargetId::RadvW32, TargetId::RadvW64),
];

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepCaptureInfo {
    pub tag: String,
    pub path: String,
    pub byte_len: u64,
    pub sha256: String,
    pub samples: usize,
    pub blobs: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetRunSummary {
    pub output_blake3: Option<String>,
    pub total_output_bytes: Option<u64>,
    pub changed_from_baseline: Option<bool>,
    pub repeats_matched: Option<bool>,
    pub loop_report_zero: Option<bool>,
    /// Whether a loop cut off at its limit would have shown; `loop_report_zero` says nothing without it.
    #[serde(default)]
    pub loops_watched: Option<bool>,
    pub faults_zero: Option<bool>,
    pub pre_exec_error: Option<String>,
    pub exec_error: Option<String>,
    /// What of the game's own words was compared, and what could not be.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recorded: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairwiseDiffEntry {
    pub lhs: TargetId,
    pub rhs: TargetId,
    pub exact_blake3_match: bool,
    pub passed: bool,
    pub summary: Option<TypedDiffSummary>,
    pub skipped_reason: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaseDiffVerdict {
    ExactMatch,
    WithinTolerance,
    /// Every target ran cleanly and agreed, but none changed any output.
    Inert,
    /// The outputs agree, but the program has a loop and no report of its limit: one cut off alike on every target would not show.
    LoopsNotWatched,
    Divergent,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CaseDiffEntry {
    pub case_id: CaseId,
    pub stage_combo: StageCombo,
    pub dispatch_kind: String,
    pub verdict: CaseDiffVerdict,
    pub targets: BTreeMap<TargetId, TargetRunSummary>,
    pub pairs: Vec<PairwiseDiffEntry>,
}

/// One target's run of a diff case: its typed readback, or why it never produced one.
pub enum TargetRun {
    Executed { result: CaseExecutionResult, outputs: Vec<TypedOutput> },
    PreExecFailed(String),
    ExecFailed(String),
}

impl TargetRun {
    fn summary(&self) -> TargetRunSummary {
        match self {
            TargetRun::Executed { result: r, .. } => TargetRunSummary {
                output_blake3: Some(r.output_blake3.clone()),
                total_output_bytes: Some(r.total_output_bytes),
                changed_from_baseline: Some(r.changed_from_baseline),
                repeats_matched: Some(r.repeats_matched),
                loop_report_zero: Some(r.loop_report_zero),
                loops_watched: Some(r.loop_report_instrumented),
                faults_zero: Some(r.faults_zero),
                recorded: r.recorded.clone(),
                ..TargetRunSummary::default()
            },
            TargetRun::PreExecFailed(e) => TargetRunSummary { pre_exec_error: Some(e.clone()), ..TargetRunSummary::default() },
            TargetRun::ExecFailed(e) => TargetRunSummary { exec_error: Some(e.clone()), ..TargetRunSummary::default() },
        }
    }

    fn clean(&self) -> bool {
        matches!(self, TargetRun::Executed { result: r, .. } if r.repeats_matched && r.loop_report_zero && r.faults_zero)
    }

    fn loops_watched(&self) -> bool {
        matches!(self, TargetRun::Executed { result: r, .. } if r.loop_report_instrumented)
    }
}

/// Diffs one case across `DIFF_PAIRS`: `Failed` if any target did not run cleanly, else `Divergent` if any pair fails, else `LoopsNotWatched` if a target ran a loop without its report, else `Inert` if no target changed anything, else `ExactMatch` only when every pair is byte-identical.
pub fn build_case_diff_entry(
    case_id: CaseId,
    stage_combo: StageCombo,
    dispatch_kind: String,
    runs: &BTreeMap<TargetId, TargetRun>,
) -> CaseDiffEntry {
    let pairs: Vec<PairwiseDiffEntry> = DIFF_PAIRS
        .iter()
        .map(|&(lhs, rhs)| match (runs.get(&lhs), runs.get(&rhs)) {
            (Some(TargetRun::Executed { result: a, outputs: x }), Some(TargetRun::Executed { result: b, outputs: y })) => {
                let summary = compare_cross_target_outputs(x, y);
                PairwiseDiffEntry {
                    lhs,
                    rhs,
                    exact_blake3_match: a.output_blake3 == b.output_blake3,
                    passed: summary.passed(),
                    summary: Some(summary),
                    skipped_reason: None,
                }
            }
            (l, r) => {
                let why = |t: TargetId, run: Option<&TargetRun>| match run {
                    None => Some(format!("{t} did not run")),
                    Some(TargetRun::PreExecFailed(_)) => Some(format!("{t} failed before execution")),
                    Some(TargetRun::ExecFailed(_)) => Some(format!("{t} failed during execution")),
                    Some(TargetRun::Executed { .. }) => None,
                };
                let reasons: Vec<String> = [why(lhs, l), why(rhs, r)].into_iter().flatten().collect();
                PairwiseDiffEntry {
                    lhs,
                    rhs,
                    exact_blake3_match: false,
                    passed: false,
                    summary: None,
                    skipped_reason: Some(reasons.join("; ")),
                }
            }
        })
        .collect();
    let all_clean = REQUIRED_TARGETS.iter().all(|t| runs.get(t).is_some_and(TargetRun::clean));
    let verdict = if !all_clean || pairs.iter().any(|p| p.summary.is_none()) {
        CaseDiffVerdict::Failed
    } else if pairs.iter().any(|p| !p.passed) {
        CaseDiffVerdict::Divergent
    } else if !runs.values().all(TargetRun::loops_watched) {
        CaseDiffVerdict::LoopsNotWatched
    } else if runs.values().all(|r| matches!(r, TargetRun::Executed { result, .. } if !result.changed_from_baseline)) {
        CaseDiffVerdict::Inert
    } else if pairs.iter().all(|p| p.exact_blake3_match && p.summary.as_ref().is_some_and(|s| s.exact_bytes_match)) {
        CaseDiffVerdict::ExactMatch
    } else {
        CaseDiffVerdict::WithinTolerance
    };
    CaseDiffEntry {
        case_id,
        stage_combo,
        dispatch_kind,
        verdict,
        targets: runs.iter().map(|(&t, run)| (t, run.summary())).collect(),
        pairs,
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinnedCaptureDigest {
    pub byte_len: u64,
    pub sha256: String,
}

/// Independent pinned per-kind case set for cert-grade diff sweeps.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinnedDiffExpectation {
    pub pinned_captures: BTreeMap<String, PinnedCaptureDigest>,
    pub expected_shader_catalog_sha256: String,
    pub expected_pipeline_catalog_sha256: String,
    pub expected_total_samples: usize,
    pub required_cases_by_kind: BTreeMap<StageCombo, BTreeSet<CaseId>>,
}

impl PinnedDiffExpectation {
    /// Builds independent pinned diff expectations from the checked-in `GoldenManifest`.
    pub fn from_golden_manifest(
        manifest: &GoldenManifest,
        capture_tags: &[(&str, &str)],
    ) -> Result<Self, String> {
        if capture_tags.is_empty() {
            return Err("pinned diff expectation requires at least one capture tag".to_owned());
        }
        if manifest.pinned_inputs.captures.len() != capture_tags.len() {
            return Err(format!(
                "golden manifest lists {} pinned capture(s), expected {}",
                manifest.pinned_inputs.captures.len(),
                capture_tags.len()
            ));
        }
        let mut pinned_captures = BTreeMap::new();
        for &(tag, name) in capture_tags {
            let pin = manifest
                .pinned_inputs
                .captures
                .get(name)
                .ok_or_else(|| format!("golden manifest missing pinned capture {name:?} for tag {tag:?}"))?;
            let digest = PinnedCaptureDigest { byte_len: pin.byte_len, sha256: pin.sha256.clone() };
            if pinned_captures.insert(tag.to_owned(), digest).is_some() {
                return Err(format!("duplicate canonical capture tag {tag:?}"));
            }
        }
        let mut required_cases_by_kind: BTreeMap<StageCombo, BTreeSet<CaseId>> = BTreeMap::new();
        for (id, entry) in &manifest.cases {
            required_cases_by_kind.entry(entry.stage_combo).or_default().insert(id.clone());
        }
        if required_cases_by_kind.is_empty() {
            return Err("golden manifest has zero required cases".to_owned());
        }
        for (&combo, ids) in &required_cases_by_kind {
            let summary_n = manifest.admission_summary.admitted_by_stage_combo.get(&combo).copied().unwrap_or(0);
            if summary_n != ids.len() {
                return Err(format!(
                    "golden manifest stage combo {} has {} cases but admission_summary lists {}",
                    combo.as_str(),
                    ids.len(),
                    summary_n
                ));
            }
        }
        Ok(Self {
            pinned_captures,
            expected_shader_catalog_sha256: manifest.pinned_inputs.shader_catalog.sha256.clone(),
            expected_pipeline_catalog_sha256: manifest.pinned_inputs.pipeline_catalog.sha256.clone(),
            expected_total_samples: manifest.admission_summary.total_samples,
            required_cases_by_kind,
        })
    }

    /// Verifies captures and catalogs against the pins; returns `report_tag -> canonical_tag` on exact match.
    pub fn matches_inputs(
        &self,
        captures: &[SweepCaptureInfo],
        shader_sha256: &str,
        pipeline_sha256: &str,
    ) -> Result<BTreeMap<String, String>, Vec<String>> {
        let mut errors = Vec::new();
        if self.pinned_captures.is_empty() {
            errors.push("pinned expectation has no pinned captures".to_owned());
        }
        if shader_sha256 != self.expected_shader_catalog_sha256 {
            errors.push(format!(
                "unpinned shader catalog sha256 {shader_sha256} != expected {}",
                self.expected_shader_catalog_sha256
            ));
        }
        if pipeline_sha256 != self.expected_pipeline_catalog_sha256 {
            errors.push(format!(
                "unpinned pipeline catalog sha256 {pipeline_sha256} != expected {}",
                self.expected_pipeline_catalog_sha256
            ));
        }
        let mut by_digest: BTreeMap<(u64, &str), &str> = BTreeMap::new();
        for (canon_tag, pin) in &self.pinned_captures {
            if by_digest.insert((pin.byte_len, pin.sha256.as_str()), canon_tag.as_str()).is_some() {
                errors.push(format!("pinned expectation repeats capture digest sha256={}", pin.sha256));
            }
        }
        let mut tag_map = BTreeMap::new();
        let mut matched_canon: BTreeSet<&str> = BTreeSet::new();
        for cap in captures {
            match by_digest.get(&(cap.byte_len, cap.sha256.as_str())).copied() {
                Some(canon) => {
                    if !matched_canon.insert(canon) {
                        errors.push(format!(
                            "duplicate pinned capture {canon} supplied as {} ({})",
                            cap.tag, cap.path
                        ));
                    } else {
                        tag_map.insert(cap.tag.clone(), canon.to_owned());
                    }
                }
                None => errors.push(format!(
                    "unpinned capture {} = {} ({} bytes, sha256={})",
                    cap.tag, cap.path, cap.byte_len, cap.sha256
                )),
            }
        }
        for canon in self.pinned_captures.keys() {
            if !matched_canon.contains(canon.as_str()) {
                errors.push(format!("missing required pinned capture {canon}"));
            }
        }
        if errors.is_empty() { Ok(tag_map) } else { Err(errors) }
    }
}

fn canonicalize_case_id(id: &CaseId, tag_map: &BTreeMap<String, String>) -> CaseId {
    match id.0.split_once(':') {
        Some((tag, rest)) => match tag_map.get(tag) {
            Some(canon) => CaseId(format!("{canon}:{rest}")),
            None => id.clone(),
        },
        None => id.clone(),
    }
}

pub const DIFF_REPORT_KIND: &str = "diff";
pub const CENSUS_REPORT_KIND: &str = "census";

fn default_diff_report_kind() -> String {
    DIFF_REPORT_KIND.to_owned()
}

fn default_census_report_kind() -> String {
    CENSUS_REPORT_KIND.to_owned()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiffSweepReport {
    pub schema_version: u32,
    #[serde(default = "default_diff_report_kind")]
    pub report_kind: String,
    pub captures: Vec<SweepCaptureInfo>,
    pub shader_catalog_sha256: String,
    pub pipeline_catalog_sha256: String,
    pub float_contracts: BTreeMap<TargetId, String>,
    pub admission_summary: AdmissionSummaryManifest,
    pub translation_hard_failures: Vec<String>,
    pub executed_cases: usize,
    pub exact_match_cases: usize,
    pub within_tolerance_cases: usize,
    pub inert_cases: usize,
    #[serde(default)]
    pub loops_not_watched_cases: usize,
    /// The run translated with the loop report whatever its recording says (`turns::ENV_WATCH_LOOPS`).
    #[serde(default)]
    pub watches_loops: bool,
    pub divergent_cases: usize,
    pub failed_cases: usize,
    #[serde(default)]
    pub pinned_inputs: bool,
    #[serde(default)]
    pub only_filters: Vec<String>,
    pub exclusion_budget: ExclusionBudget,
    /// The excluded samples `only_filters` names; `None` unless the run was filtered and checked.
    pub only_excluded_matches: Option<BTreeMap<ExclusionReason, Vec<CaseId>>>,
    #[serde(default)]
    pub cert_verdict_failures: Vec<String>,
    pub cases: Vec<CaseDiffEntry>,
}

const MAX_SUMMARY_CASES: usize = 50;

impl DiffSweepReport {
    /// Builds the report with its verdict tallies counted from `cases`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        captures: Vec<SweepCaptureInfo>,
        shader_catalog_sha256: String,
        pipeline_catalog_sha256: String,
        float_contracts: BTreeMap<TargetId, String>,
        admission_summary: AdmissionSummaryManifest,
        translation_hard_failures: Vec<String>,
        cases: Vec<CaseDiffEntry>,
    ) -> Self {
        let count = |v: CaseDiffVerdict| cases.iter().filter(|c| c.verdict == v).count();
        Self {
            schema_version: DIFF_REPORT_SCHEMA_VERSION,
            report_kind: DIFF_REPORT_KIND.to_owned(),
            captures,
            shader_catalog_sha256,
            pipeline_catalog_sha256,
            float_contracts,
            admission_summary,
            translation_hard_failures,
            executed_cases: cases.len(),
            exact_match_cases: count(CaseDiffVerdict::ExactMatch),
            within_tolerance_cases: count(CaseDiffVerdict::WithinTolerance),
            inert_cases: count(CaseDiffVerdict::Inert),
            loops_not_watched_cases: count(CaseDiffVerdict::LoopsNotWatched),
            watches_loops: false,
            divergent_cases: count(CaseDiffVerdict::Divergent),
            failed_cases: count(CaseDiffVerdict::Failed),
            pinned_inputs: false,
            only_filters: Vec::new(),
            exclusion_budget: ExclusionBudget::default(),
            only_excluded_matches: None,
            cert_verdict_failures: Vec::new(),
            cases,
        }
    }

    pub fn with_run_context(mut self, pinned_inputs: bool, only_filters: Vec<String>) -> Self {
        self.pinned_inputs = pinned_inputs;
        self.only_filters = only_filters;
        self
    }

    pub fn with_watched_loops(mut self, watches: bool) -> Self {
        self.watches_loops = watches;
        self
    }

    fn loops_not_watched_failure(&self) -> Option<String> {
        let cases = self.loops_not_watched_cases;
        (cases > 0).then(|| format!("loops not watched in {cases} case(s): their outputs agree, and a loop cut off alike on every target would not show; a second turn with {}=1 watches them", turns::ENV_WATCH_LOOPS))
    }

    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("serialize diff sweep report: {e}"))
    }

    /// Evaluates the full cert failure predicate against an independent pinned expectation, failing closed on any gap.
    pub fn failure_reasons(&self, expected: Option<&PinnedDiffExpectation>) -> Vec<String> {
        let mut errors = Vec::new();
        if self.report_kind != DIFF_REPORT_KIND {
            errors.push(format!("report_kind {:?} != expected {:?}", self.report_kind, DIFF_REPORT_KIND));
        }
        if !self.translation_hard_failures.is_empty() {
            errors.push(format!("{} translation hard failure(s)", self.translation_hard_failures.len()));
        }
        if self.divergent_cases > 0 {
            errors.push(format!("{} divergent case(s)", self.divergent_cases));
        }
        if self.failed_cases > 0 {
            errors.push(format!("{} failed case(s)", self.failed_cases));
        }
        errors.extend(self.loops_not_watched_failure());
        if self.executed_cases != self.cases.len() {
            errors.push(format!(
                "executed_cases ({}) != cases.len() ({})",
                self.executed_cases,
                self.cases.len()
            ));
        }
        let count = |v: CaseDiffVerdict| self.cases.iter().filter(|c| c.verdict == v).count();
        if self.exact_match_cases != count(CaseDiffVerdict::ExactMatch)
            || self.within_tolerance_cases != count(CaseDiffVerdict::WithinTolerance)
            || self.inert_cases != count(CaseDiffVerdict::Inert)
            || self.loops_not_watched_cases != count(CaseDiffVerdict::LoopsNotWatched)
            || self.divergent_cases != count(CaseDiffVerdict::Divergent)
            || self.failed_cases != count(CaseDiffVerdict::Failed)
        {
            errors.push("case verdict tallies do not match recorded cases".to_owned());
        }
        let admitted_total: usize = self.admission_summary.admitted_by_stage_combo.values().sum();
        let excluded_total: usize = self.admission_summary.excluded_by_reason.values().sum();
        if admitted_total == 0 {
            errors.push("zero admitted cases; empty admission fails closed".to_owned());
        }
        if admitted_total + excluded_total != self.admission_summary.total_samples {
            errors.push(format!(
                "admission summary inconsistent: admitted ({admitted_total}) + excluded ({excluded_total}) != total_samples ({})",
                self.admission_summary.total_samples
            ));
        }
        if self.cases.is_empty() {
            errors.push("zero cases executed; empty sweep cannot satisfy a verdict".to_owned());
        }
        errors.extend(self.all_inert_failure());
        errors.extend(self.exclusion_failures());
        let Some(exp) = expected else {
            if self.only_filters.is_empty() && self.executed_cases != admitted_total {
                errors.push(format!(
                    "executed {} case(s) != admitted {} case(s) (dropped or unexecuted cases)",
                    self.executed_cases, admitted_total
                ));
            }
            return errors;
        };
        if !self.only_filters.is_empty() {
            errors.push(format!(
                "filtered VSV_VEPROF_ONLY={:?} diagnostic run cannot satisfy a cert verdict",
                self.only_filters
            ));
        }
        if !self.pinned_inputs {
            errors.push("unpinned sweep inputs cannot satisfy a cert verdict".to_owned());
        }
        let required_total: usize = exp.required_cases_by_kind.values().map(BTreeSet::len).sum();
        if required_total == 0 {
            errors.push("pinned expectation lists zero required cases".to_owned());
        }
        let tag_map = match exp.matches_inputs(&self.captures, &self.shader_catalog_sha256, &self.pipeline_catalog_sha256) {
            Ok(map) => map,
            Err(input_errors) => {
                errors.extend(input_errors);
                BTreeMap::new()
            }
        };
        if self.admission_summary.total_samples != exp.expected_total_samples {
            errors.push(format!(
                "total_samples {} != pinned expected {}",
                self.admission_summary.total_samples, exp.expected_total_samples
            ));
        }
        if self.executed_cases != admitted_total {
            errors.push(format!(
                "executed {} case(s) != admitted {} case(s) (dropped or unexecuted cases)",
                self.executed_cases, admitted_total
            ));
        }
        let mut executed_by_combo: BTreeMap<StageCombo, usize> = BTreeMap::new();
        let mut executed_by_canon_id: BTreeMap<CaseId, &CaseDiffEntry> = BTreeMap::new();
        for c in &self.cases {
            *executed_by_combo.entry(c.stage_combo).or_insert(0) += 1;
            let canon_id = canonicalize_case_id(&c.case_id, &tag_map);
            if executed_by_canon_id.insert(canon_id.clone(), c).is_some() {
                errors.push(format!("duplicate executed case {canon_id}"));
            }
        }
        for combo in StageCombo::ALL {
            let adm = self.admission_summary.admitted_by_stage_combo.get(&combo).copied().unwrap_or(0);
            let exec = executed_by_combo.get(&combo).copied().unwrap_or(0);
            if exec != adm {
                errors.push(format!(
                    "stage combo {} executed {} case(s) != admitted {} case(s)",
                    combo.as_str(),
                    exec,
                    adm
                ));
            }
        }
        for (&combo, req_ids) in &exp.required_cases_by_kind {
            let adm = self.admission_summary.admitted_by_stage_combo.get(&combo).copied().unwrap_or(0);
            if adm < req_ids.len() {
                errors.push(format!(
                    "stage combo {} admitted {} case(s) < pinned required {}",
                    combo.as_str(),
                    adm,
                    req_ids.len()
                ));
            }
            for req_id in req_ids {
                match executed_by_canon_id.get(req_id) {
                    None => errors.push(format!(
                        "required {} case {req_id} was dropped, excluded, or unexecuted",
                        combo.as_str()
                    )),
                    Some(c) if c.stage_combo != combo => errors.push(format!(
                        "required case {req_id} executed as {}, expected {}",
                        c.stage_combo.as_str(),
                        combo.as_str()
                    )),
                    Some(c) if !matches!(c.verdict, CaseDiffVerdict::ExactMatch | CaseDiffVerdict::WithinTolerance) => {
                        errors.push(format!(
                            "required {} case {req_id} did not pass (verdict {:?})",
                            combo.as_str(),
                            c.verdict
                        ));
                    }
                    Some(_) => {}
                }
            }
        }
        errors
    }

    pub fn apply_cert_verdict(&mut self, expected: Option<&PinnedDiffExpectation>) -> &[String] {
        self.cert_verdict_failures = self.failure_reasons(expected);
        &self.cert_verdict_failures
    }

    pub fn has_failures(&self, expected: Option<&PinnedDiffExpectation>) -> bool {
        !self.failure_reasons(expected).is_empty()
    }

    /// The verdict on what the game wrote, apart from the one on the outputs.
    fn write_recorded(&self, out: &mut String) {
        let of = |c: &'_ CaseDiffEntry| c.targets.values().find_map(|t| t.recorded.clone().or_else(|| t.pre_exec_error.clone().filter(|e| e.contains(JUDGED))));
        let said: Vec<(&str, String)> = self.cases.iter().filter_map(|c| Some((c.case_id.0.as_str(), of(c)?))).collect();
        *out += &verdicts(said.iter().map(|(case, said)| (*case, said.as_str())));
    }

    pub fn format_summary(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "=== veprof diff sweep (schema v{}) ===", self.schema_version);
        let _ = writeln!(out, "pinned_inputs={} only_filters={:?} watches_loops={}", self.pinned_inputs, self.only_filters, self.watches_loops);
        for c in &self.captures {
            let _ = writeln!(out, "capture {} = {} ({} bytes, sha256={}, {} samples, {} blobs)", c.tag, c.path, c.byte_len, c.sha256, c.samples, c.blobs);
        }
        let _ = writeln!(out, "catalogs: shaders sha256={} pipelines sha256={}", self.shader_catalog_sha256, self.pipeline_catalog_sha256);
        let _ = writeln!(out, "float contracts: {:?}", self.float_contracts);
        self.write_admission(&mut out);
        self.write_recorded(&mut out);
        let _ = writeln!(out, "{DO_THEY_FIT}");
        let _ = writeln!(
            out,
            "cases: executed={} exact_match={} within_tolerance={} inert={} loops_not_watched={} divergent={} failed={} translation_hard_failures={} cert_verdict_failures={}",
            self.executed_cases,
            self.exact_match_cases,
            self.within_tolerance_cases,
            self.inert_cases,
            self.loops_not_watched_cases,
            self.divergent_cases,
            self.failed_cases,
            self.translation_hard_failures.len(),
            self.cert_verdict_failures.len()
        );
        for e in self.cert_verdict_failures.iter().take(MAX_SUMMARY_CASES) {
            let _ = writeln!(out, "  cert failure: {e}");
        }
        for e in self.translation_hard_failures.iter().take(MAX_SUMMARY_CASES) {
            let _ = writeln!(out, "  hard failure: {e}");
        }
        self.write_inert(&mut out);
        let bad = self.cases.iter().filter(|c| matches!(c.verdict, CaseDiffVerdict::Divergent | CaseDiffVerdict::Failed));
        for c in bad.take(MAX_SUMMARY_CASES) {
            let _ = writeln!(out, "  {:?} {} ({}, {})", c.verdict, c.case_id, c.stage_combo.as_str(), c.dispatch_kind);
            for p in &c.pairs {
                match (&p.summary, &p.skipped_reason) {
                    (Some(s), _) if !s.passed() => {
                        let _ = writeln!(out, "    {} vs {}: {s}", p.lhs, p.rhs);
                    }
                    (None, Some(why)) => {
                        let _ = writeln!(out, "    {} vs {}: skipped: {why}", p.lhs, p.rhs);
                    }
                    _ => {}
                }
            }
            for (t, s) in &c.targets {
                if let Some(e) = s.pre_exec_error.as_ref().or(s.exec_error.as_ref()) {
                    let _ = writeln!(out, "    {t}: {e}");
                }
            }
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CensusSweepReport {
    pub schema_version: u32,
    #[serde(default = "default_census_report_kind")]
    pub report_kind: String,
    pub captures: Vec<SweepCaptureInfo>,
    pub shader_catalog_sha256: String,
    pub pipeline_catalog_sha256: String,
    pub acceptance_summary: AdmissionSummaryManifest,
    /// Why Acceptance stage 2 failed closed on these captures; `acceptance_summary` is empty exactly when this is non-empty.
    pub acceptance_errors: Vec<String>,
    pub diff_summary: AdmissionSummaryManifest,
    pub diff_hard_failures: Vec<String>,
    pub unsupported_read_split: UnsupportedReadSplit,
}

impl CensusSweepReport {
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| format!("serialize census sweep report: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn out(key: &str, class: OutputClass, format: vk::Format, aspect: vk::ImageAspectFlags, bytes: Vec<u8>) -> TypedOutput {
        TypedOutput { key: key.into(), class, format, aspect, bytes }
    }

    fn color(format: vk::Format, bytes: Vec<u8>) -> TypedOutput {
        out("rt0", OutputClass::ColorAttachment, format, vk::ImageAspectFlags::COLOR, bytes)
    }

    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn f16s(v: &[u16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn one(want: TypedOutput, got: TypedOutput) -> TypedDiffSummary {
        compare_outputs(&[want], &[got])
    }

    fn assert_fails(sum: &TypedDiffSummary, needle: &str) {
        assert!(!sum.passed() && sum.failures.iter().any(|f| f.contains(needle)), "{needle}: {sum}");
    }

    #[test]
    fn identical_outputs_pass_with_exact_bytes_match() {
        let a = color(vk::Format::R32_SFLOAT, f32s(&[1.0, 2.0]));
        let sum = one(a.clone(), a);
        assert!(sum.passed() && sum.exact_bytes_match, "{sum}");
        assert_eq!((sum.total_elements, sum.differing_elements), (2, 0));
    }

    #[test]
    fn integer_stencil_and_unknown_formats_require_every_bit() {
        let fmt_cases = [
            (OutputClass::ColorAttachment, vk::Format::R32_UINT, vk::ImageAspectFlags::COLOR),
            (OutputClass::StorageImage, vk::Format::R16G16B16A16_SINT, vk::ImageAspectFlags::COLOR),
            (OutputClass::DepthAttachment, vk::Format::D32_SFLOAT_S8_UINT, vk::ImageAspectFlags::STENCIL),
            (OutputClass::ColorAttachment, vk::Format::B5G6R5_UNORM_PACK16, vk::ImageAspectFlags::COLOR),
            (OutputClass::StorageImage, vk::Format::BC1_RGB_UNORM_BLOCK, vk::ImageAspectFlags::COLOR),
        ];
        for (class, format, aspect) in fmt_cases {
            assert_eq!(Codec::of(class, format, aspect), Codec::Raw, "{format:?}");
            let want = out("o", class, format, aspect, vec![0x10, 0, 0, 0, 7, 7, 7, 7]);
            let mut got = want.clone();
            got.bytes[0] ^= 1;
            assert_fails(&one(want, got), "bit-exact required");
        }
    }

    #[test]
    fn untyped_ssbo_words_are_bit_exact_even_when_they_look_like_floats() {
        for format in [vk::Format::UNDEFINED, vk::Format::R32_SFLOAT] {
            assert_eq!(Codec::of(OutputClass::Buffer, format, vk::ImageAspectFlags::empty()), Codec::Raw);
        }
        let want = out("buf0", OutputClass::Buffer, vk::Format::UNDEFINED, vk::ImageAspectFlags::empty(), f32s(&[1.0]));
        let got = TypedOutput { bytes: f32s(&[f32::from_bits(1.0f32.to_bits() + 1)]), ..want.clone() };
        let sum = one(want, got);
        assert_fails(&sum, "buf0: 1 violating");
        assert_eq!(sum.differing_elements, 1);
    }

    #[test]
    fn new_nan_or_inf_in_float_output_fails() {
        for (want, got, needle) in [
            (1.0f32, f32::NAN, "new NaN"),
            (1.0, f32::INFINITY, "new Inf"),
            (f32::MAX, f32::NEG_INFINITY, "new Inf"),
            (f32::NAN, 0.0, "exact NaN lost"),
            (f32::INFINITY, f32::NEG_INFINITY, "exact Inf changed"),
            (f32::INFINITY, f32::MAX, "exact Inf changed"),
        ] {
            let sum = one(color(vk::Format::R32G32_SFLOAT, f32s(&[want, 0.5])), color(vk::Format::R32G32_SFLOAT, f32s(&[got, 0.5])));
            assert_fails(&sum, needle);
        }
        let nan_payloads = one(
            color(vk::Format::R32_SFLOAT, f32s(&[f32::from_bits(0x7fc0_0001)])),
            color(vk::Format::R32_SFLOAT, f32s(&[f32::from_bits(0x7fff_ffff)])),
        );
        assert!(nan_payloads.passed(), "NaN stays NaN: {nan_payloads}");
        let nan16 = one(color(vk::Format::R16_SFLOAT, f16s(&[0x3c00])), color(vk::Format::R16_SFLOAT, f16s(&[0x7e00])));
        assert_fails(&nan16, "new NaN");
    }

    #[test]
    fn one_ulp_and_tiny_float_drift_pass_across_float_formats() {
        let ulp = |x: f32| f32::from_bits(x.to_bits() + 1);
        let r32 = one(color(vk::Format::R32_SFLOAT, f32s(&[1.0e6, 0.25])), color(vk::Format::R32_SFLOAT, f32s(&[ulp(1.0e6), 0.25 + 1e-5])));
        assert!(r32.passed(), "{r32}");
        assert_eq!(r32.differing_elements, 2);
        assert!(r32.max_abs_err > 0.0 && r32.max_abs_err <= 0.07 && r32.max_rel_err < 1e-3, "{r32}");

        let rgba16f = one(
            color(vk::Format::R16G16B16A16_SFLOAT, f16s(&[0x3c00, 0x4000, 0x0000, 0x3800])),
            color(vk::Format::R16G16B16A16_SFLOAT, f16s(&[0x3c01, 0x4000, 0x8000, 0x3800])),
        );
        assert!(rgba16f.passed(), "{rgba16f}");
        assert_eq!(rgba16f.total_elements, 4);

        let pack = |r: u32, g: u32, b: u32| (r | (g << 11) | (b << 22)).to_le_bytes().to_vec();
        let one_r = 15 << 6;
        let one_b = 15 << 5;
        let r11 = one(color(vk::Format::B10G11R11_UFLOAT_PACK32, pack(one_r, one_r, one_b)), color(vk::Format::B10G11R11_UFLOAT_PACK32, pack(one_r + 1, one_r, one_b)));
        assert!(r11.passed(), "{r11}");
        assert_eq!((r11.total_elements, r11.differing_elements), (3, 1));
        assert!((small_float(one_r, 6) - 1.0).abs() < 1e-12 && (small_float(one_b, 5) - 1.0).abs() < 1e-12);
        let r11_two = one(color(vk::Format::B10G11R11_UFLOAT_PACK32, pack(one_r, one_r, one_b)), color(vk::Format::B10G11R11_UFLOAT_PACK32, pack(one_r, one_r, one_b + 2)));
        assert_fails(&r11_two, "element 0.2");
        let r11_inf = one(color(vk::Format::B10G11R11_UFLOAT_PACK32, pack(0x7be, 0, 0)), color(vk::Format::B10G11R11_UFLOAT_PACK32, pack(0x7c0, 0, 0)));
        assert_fails(&r11_inf, "new Inf");

        let e5 = |r: u32, e: u32| (r | (e << 27)).to_le_bytes().to_vec();
        let sum = one(color(vk::Format::E5B9G9R9_UFLOAT_PACK32, e5(256, 16)), color(vk::Format::E5B9G9R9_UFLOAT_PACK32, e5(256, 15)));
        assert_fails(&sum, "float drift");
        let d32 = out("ds", OutputClass::DepthAttachment, vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH, f32s(&[0.5]));
        let d32_ulp = TypedOutput { bytes: f32s(&[ulp(0.5)]), ..d32.clone() };
        assert!(one(d32, d32_ulp).passed());
    }

    #[test]
    fn visible_float_drift_beyond_tolerance_fails() {
        let sum = one(color(vk::Format::R32_SFLOAT, f32s(&[1.0])), color(vk::Format::R32_SFLOAT, f32s(&[1.05])));
        assert_fails(&sum, "float drift");
        assert!((sum.max_abs_err - 0.05).abs() < 1e-6 && sum.max_rel_err > FLOAT_REL_TOL, "{sum}");
        let at_zero = one(color(vk::Format::R32_SFLOAT, f32s(&[0.0])), color(vk::Format::R32_SFLOAT, f32s(&[2e-3])));
        assert_fails(&at_zero, "float drift");
        let rgba16f = one(
            color(vk::Format::R16G16B16A16_SFLOAT, f16s(&[0x3c00, 0, 0, 0])),
            color(vk::Format::R16G16B16A16_SFLOAT, f16s(&[0x3c66, 0, 0, 0])),
        );
        assert_fails(&rgba16f, "float drift");
    }

    #[test]
    fn normalized_formats_allow_one_lsb_and_reject_two() {
        let rgba8 = |b: [u8; 4]| color(vk::Format::R8G8B8A8_UNORM, b.to_vec());
        let sum = one(rgba8([10, 20, 30, 255]), rgba8([11, 19, 30, 255]));
        assert!(sum.passed() && sum.max_lsb_err == 1 && sum.differing_elements == 2, "{sum}");
        assert_fails(&one(rgba8([10, 20, 30, 255]), rgba8([12, 20, 30, 255])), "2 LSB > 1");

        let snorm = |b: [u8; 2]| color(vk::Format::R8G8_SNORM, b.to_vec());
        assert!(one(snorm([0x80, 0]), snorm([0x81, 0])).passed(), "-128 vs -127 is one code");
        assert_fails(&one(snorm([0x7f, 0]), snorm([0x80, 0])), "LSB > 1");

        let a2 = |v: u32| color(vk::Format::A2B10G10R10_UNORM_PACK32, v.to_le_bytes().to_vec());
        assert!(one(a2(0x3ff), a2(0x3fe)).passed());
        assert_fails(&one(a2(3 << 30), a2(1 << 30)), "element 0.3");

        let d24 = |v: u32| out("ds", OutputClass::DepthAttachment, vk::Format::D24_UNORM_S8_UINT, vk::ImageAspectFlags::DEPTH, v.to_le_bytes().to_vec());
        assert!(one(d24(0x80_0000), d24(0x80_0001)).passed());
        assert_fails(&one(d24(0x80_0000), d24(0x80_0002)), "2 LSB");
        let d16 = |v: u16| out("ds", OutputClass::DepthAttachment, vk::Format::D16_UNORM, vk::ImageAspectFlags::DEPTH, v.to_le_bytes().to_vec());
        assert!(one(d16(100), d16(101)).passed());
        assert_fails(&one(d16(100), d16(98)), "2 LSB");
    }

    #[test]
    fn resource_key_length_format_and_aspect_mismatches_fail_before_any_byte_compare() {
        let a = color(vk::Format::R32_SFLOAT, f32s(&[1.0]));
        let renamed = TypedOutput { key: "rt1".into(), ..a.clone() };
        assert_fails(&one(a.clone(), renamed), "output resource keys differ");
        assert_fails(&compare_outputs(&[a.clone()], &[]), "output resource keys differ");
        assert_fails(&compare_outputs(&[a.clone()], &[a.clone(), a.clone()]), "output resource keys differ");
        assert_fails(&compare_outputs(&[a.clone(), a.clone()], &[a.clone(), a.clone()]), "repeats an output key");
        assert_fails(&compare_outputs(&[], &[]), "no outputs");
        let longer = TypedOutput { bytes: f32s(&[1.0, 1.0]), ..a.clone() };
        assert_fails(&one(a.clone(), longer), "shape");
        let reformatted = TypedOutput { format: vk::Format::R32_UINT, ..a.clone() };
        assert_fails(&one(a.clone(), reformatted), "shape");
        let reaspected = TypedOutput { aspect: vk::ImageAspectFlags::DEPTH, ..a.clone() };
        assert_fails(&one(a.clone(), reaspected), "shape");
        let reclassed = TypedOutput { class: OutputClass::StorageImage, ..a.clone() };
        assert_fails(&one(a.clone(), reclassed), "shape");
        let ragged = color(vk::Format::R32_SFLOAT, vec![0; 6]);
        assert_fails(&one(ragged.clone(), ragged), "not a whole number");
    }

    #[test]
    fn ragged_raw_readbacks_compare_every_byte() {
        let buf = |bytes: Vec<u8>| out("buf0", OutputClass::Buffer, vk::Format::UNDEFINED, vk::ImageAspectFlags::empty(), bytes);
        let want = buf(vec![1, 2, 3, 4, 5, 6]);
        let same = one(want.clone(), want.clone());
        assert!(same.passed() && same.exact_bytes_match && same.total_elements == 2, "{same}");
        let mut tail = want.clone();
        tail.bytes[5] ^= 1;
        assert_fails(&one(want, tail), "word 1");
        let r8 = color(vk::Format::R8_UINT, vec![9, 9, 9]);
        assert!(one(r8.clone(), r8).passed(), "a 3-texel R8_UINT readback is whole bytes");
    }

    fn ds(format: vk::Format, aspect: vk::ImageAspectFlags, bytes: Vec<u8>) -> TypedOutput {
        out("ds", OutputClass::DepthAttachment, format, aspect, bytes)
    }

    fn d24(v: &[u32]) -> TypedOutput {
        ds(vk::Format::D24_UNORM_S8_UINT, vk::ImageAspectFlags::DEPTH, v.iter().flat_map(|x| x.to_le_bytes()).collect())
    }

    fn d32s8(v: &[f32]) -> TypedOutput {
        ds(vk::Format::D32_SFLOAT_S8_UINT, vk::ImageAspectFlags::DEPTH, f32s(v))
    }

    #[test]
    fn cross_target_d24_vs_d32s8_depth_compares_normalized_values() {
        let half = 0x80_0000u32;
        let want = d24(&[0, 0x00ff_ffff, half | 0xab00_0000]);
        let got = d32s8(&[0.0, 1.0, half as f32 / 16_777_215.0]);
        for sum in [compare_cross_target_outputs(&[want.clone()], &[got.clone()]), compare_cross_target_outputs(&[got.clone()], &[want.clone()])] {
            assert!(sum.passed() && !sum.exact_bytes_match, "{sum}");
            assert_eq!(sum.total_elements, 3);
            assert!(sum.max_abs_err < 1e-7, "{sum}");
        }
        assert_fails(&compare_outputs(&[want.clone()], &[got.clone()]), "shape");

        let far = compare_cross_target_outputs(&[want.clone()], &[d32s8(&[0.0, 1.0, 0.6])]);
        assert_fails(&far, "1 violating texel(s)");
        assert!((far.max_abs_err - 0.1).abs() < 1e-6, "{far}");

        for bad in [f32::NAN, f32::INFINITY] {
            assert_fails(&compare_cross_target_outputs(&[want.clone()], &[d32s8(&[bad, 1.0, 0.5])]), "non-finite depth");
        }
        let ragged = ds(vk::Format::D32_SFLOAT_S8_UINT, vk::ImageAspectFlags::DEPTH, vec![0; 8]);
        assert_fails(&compare_cross_target_outputs(&[want], &[ragged]), "not one 4-byte texel");
    }

    #[test]
    fn cross_target_stencil_aspect_stays_bit_exact_and_same_format_uses_typed_codecs() {
        let stencil = |format, bytes: Vec<u8>| ds(format, vk::ImageAspectFlags::STENCIL, bytes);
        let a = stencil(vk::Format::D24_UNORM_S8_UINT, vec![1, 2, 3, 4]);
        let b = stencil(vk::Format::D32_SFLOAT_S8_UINT, vec![1, 2, 3, 4]);
        let same = compare_cross_target_outputs(&[a.clone()], &[b]);
        assert!(same.passed() && same.exact_bytes_match, "{same}");
        let c = stencil(vk::Format::D32_SFLOAT_S8_UINT, vec![1, 2, 3, 5]);
        assert_fails(&compare_cross_target_outputs(&[a.clone()], &[c]), "bit-exact required");
        let short = stencil(vk::Format::D32_SFLOAT_S8_UINT, vec![1, 2, 3]);
        assert_fails(&compare_cross_target_outputs(&[a], &[short]), "shape");

        let d32 = ds(vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH, f32s(&[0.5]));
        assert_fails(&compare_cross_target_outputs(&[d24(&[0x80_0000])], &[d32]), "shape");
        let rt = color(vk::Format::R32_SFLOAT, f32s(&[1.0]));
        assert!(compare_cross_target_outputs(&[rt.clone()], &[rt]).exact_bytes_match);
        assert_fails(&compare_cross_target_outputs(&[], &[]), "lhs readback has no outputs");
    }

    fn run(blake3: &str, clean: bool, outputs: Vec<TypedOutput>) -> TargetRun {
        TargetRun::Executed {
            result: CaseExecutionResult {
                case_id: CaseId("cap0:cs.0000000000000010#0".into()),
                target: TargetId::Rtx4090W32,
                stage_waves: BTreeMap::new(),
                output_blake3: blake3.into(),
                total_output_bytes: 4,
                changed_from_baseline: true,
                repeats_matched: true,
                loop_report_zero: true,
                faults_zero: clean,
                loop_report_instrumented: true,
                recorded: None,
            },
            outputs,
        }
    }

    fn entry(runs: [TargetRun; 3]) -> CaseDiffEntry {
        let order = [TargetId::Rtx4090W32, TargetId::RadvW32, TargetId::RadvW64];
        let runs: BTreeMap<TargetId, TargetRun> = order.into_iter().zip(runs).collect();
        build_case_diff_entry(CaseId("cap0:cs.0000000000000010#0".into()), StageCombo::Compute, "Dispatch".into(), &runs)
    }

    #[test]
    fn case_diff_entry_classifies_exact_tolerance_divergent_and_failed() {
        let rt = |v: f32| vec![color(vk::Format::R32_SFLOAT, f32s(&[v]))];
        let exact = entry([run("aa", true, rt(1.0)), run("aa", true, rt(1.0)), run("aa", true, rt(1.0))]);
        assert_eq!(exact.verdict, CaseDiffVerdict::ExactMatch);
        assert_eq!((exact.pairs.len(), exact.targets.len()), (3, 3));
        assert!(exact.pairs.iter().all(|p| p.passed && p.exact_blake3_match));

        let near = entry([run("aa", true, rt(1.0)), run("bb", true, rt(1.00001)), run("aa", true, rt(1.0))]);
        assert_eq!(near.verdict, CaseDiffVerdict::WithinTolerance);

        let far = entry([run("aa", true, rt(1.0)), run("bb", true, rt(1.5)), run("aa", true, rt(1.0))]);
        assert_eq!(far.verdict, CaseDiffVerdict::Divergent);
        assert_eq!(far.pairs.iter().filter(|p| !p.passed).count(), 2);

        let unstable = entry([run("aa", false, rt(1.0)), run("aa", true, rt(1.0)), run("aa", true, rt(1.0))]);
        assert_eq!(unstable.verdict, CaseDiffVerdict::Failed);

        let crashed = entry([run("aa", true, rt(1.0)), TargetRun::ExecFailed("device lost".into()), run("aa", true, rt(1.0))]);
        assert_eq!(crashed.verdict, CaseDiffVerdict::Failed);
        let skipped: Vec<&PairwiseDiffEntry> = crashed.pairs.iter().filter(|p| p.summary.is_none()).collect();
        assert_eq!(skipped.len(), 2);
        assert!(skipped.iter().all(|p| !p.passed && p.skipped_reason.as_deref().is_some_and(|r| r.contains("radv_w32"))));
        assert_eq!(crashed.targets[&TargetId::RadvW32].exec_error.as_deref(), Some("device lost"));

        let pre = entry([TargetRun::PreExecFailed("no plan".into()), run("aa", true, rt(1.0)), run("aa", true, rt(1.0))]);
        assert_eq!(pre.verdict, CaseDiffVerdict::Failed);
        assert_eq!(pre.targets[&TargetId::Rtx4090W32].pre_exec_error.as_deref(), Some("no plan"));
    }

    fn case_entry(id: &str, combo: StageCombo, runs: [TargetRun; 3]) -> CaseDiffEntry {
        let order = [TargetId::Rtx4090W32, TargetId::RadvW32, TargetId::RadvW64];
        let runs: BTreeMap<TargetId, TargetRun> = order.into_iter().zip(runs).collect();
        build_case_diff_entry(CaseId(id.into()), combo, "Dispatch".into(), &runs)
    }

    #[test]
    fn diff_sweep_report_round_trips_and_flags_failures() {
        let rt = |v: f32| vec![color(vk::Format::R32_SFLOAT, f32s(&[v]))];
        let exact = case_entry(
            "sweep0:cs.0000000000000010#0",
            StageCombo::Compute,
            [run("aa", true, rt(1.0)), run("aa", true, rt(1.0)), run("aa", true, rt(1.0))],
        );
        let near = case_entry(
            "sweep0:vs.0000000000000020+ps.0000000000000021#0",
            StageCombo::VertexPixel,
            [run("aa", true, vec![d32s8(&[0.0])]), run("bb", true, vec![d24(&[0])]), run("bb", true, vec![d24(&[0])])],
        );
        assert_eq!(near.verdict, CaseDiffVerdict::WithinTolerance);
        let capture = SweepCaptureInfo {
            tag: "sweep0".into(),
            path: "/tmp/a.veprof".into(),
            byte_len: 10,
            sha256: "00".repeat(32),
            samples: 5,
            blobs: 1,
        };
        let expected = PinnedDiffExpectation {
            pinned_captures: BTreeMap::from([(
                "cap0".into(),
                PinnedCaptureDigest { byte_len: 10, sha256: "00".repeat(32) },
            )]),
            expected_shader_catalog_sha256: "11".repeat(32),
            expected_pipeline_catalog_sha256: "22".repeat(32),
            expected_total_samples: 5,
            required_cases_by_kind: BTreeMap::from([
                (StageCombo::Compute, BTreeSet::from([CaseId("cap0:cs.0000000000000010#0".into())])),
                (
                    StageCombo::VertexPixel,
                    BTreeSet::from([CaseId("cap0:vs.0000000000000020+ps.0000000000000021#0".into())]),
                ),
            ]),
        };
        let budget = ExclusionBudget::parse("has_unsupported_bindings=3").unwrap();
        let summary_ok = AdmissionSummaryManifest {
            total_samples: 5,
            admitted_by_stage_combo: BTreeMap::from([(StageCombo::Compute, 1), (StageCombo::VertexPixel, 1)]),
            excluded_by_reason: BTreeMap::from([(ExclusionReason::HasUnsupportedBindings, 3)]),
        };
        let build = |cases: Vec<CaseDiffEntry>, hard: Vec<String>| {
            DiffSweepReport::new(
                vec![capture.clone()],
                "11".repeat(32),
                "22".repeat(32),
                BTreeMap::from([(TargetId::Rtx4090W32, "NvObservation".to_owned())]),
                summary_ok.clone(),
                hard,
                cases,
            )
            .with_run_context(true, Vec::new())
            .with_exclusion_budget(budget.clone())
        };
        let ok = build(vec![exact.clone(), near.clone()], Vec::new());
        assert_eq!(
            (ok.schema_version, ok.executed_cases, ok.exact_match_cases, ok.within_tolerance_cases, ok.divergent_cases, ok.failed_cases),
            (DIFF_REPORT_SCHEMA_VERSION, 2, 1, 1, 0, 0)
        );
        assert!(!ok.has_failures(Some(&expected)), "{:?}", ok.failure_reasons(Some(&expected)));
        assert!(!ok.has_failures(None), "{:?}", ok.failure_reasons(None));
        let grown_unpinned = DiffSweepReport::new(
            vec![capture.clone()],
            "99".repeat(32),
            "88".repeat(32),
            BTreeMap::from([(TargetId::Rtx4090W32, "NvObservation".to_owned())]),
            summary_ok.clone(),
            Vec::new(),
            vec![exact.clone(), near.clone()],
        )
        .with_run_context(false, Vec::new())
        .with_exclusion_budget(budget.clone());
        assert!(!grown_unpinned.has_failures(None), "{:?}", grown_unpinned.failure_reasons(None));
        assert!(grown_unpinned.has_failures(Some(&expected)));
        let empty_unpinned = DiffSweepReport::new(
            vec![capture.clone()],
            "99".repeat(32),
            "88".repeat(32),
            BTreeMap::new(),
            AdmissionSummaryManifest {
                total_samples: 3,
                admitted_by_stage_combo: BTreeMap::new(),
                excluded_by_reason: BTreeMap::from([(ExclusionReason::HasUnsupportedBindings, 3)]),
            },
            Vec::new(),
            Vec::new(),
        )
        .with_run_context(false, Vec::new());
        assert!(empty_unpinned.has_failures(None));
        let json = ok.to_json().unwrap();
        assert!(json.contains("\"within_tolerance\"") && json.contains("\"rtx4090_w32\""), "{json}");
        assert_eq!(serde_json::from_str::<DiffSweepReport>(&json).unwrap(), ok);

        assert!(build(vec![exact.clone(), near.clone()], vec!["case x on radv_w64: boom".into()]).has_failures(Some(&expected)));
        let far = case_entry(
            "sweep0:vs.0000000000000020+ps.0000000000000021#0",
            StageCombo::VertexPixel,
            [run("aa", true, rt(1.0)), run("bb", true, rt(2.0)), run("aa", true, rt(1.0))],
        );
        let divergent = build(vec![exact.clone(), far], Vec::new());
        assert!(divergent.has_failures(Some(&expected)) && divergent.divergent_cases == 1);
        assert!(divergent.format_summary().contains("Divergent"), "{}", divergent.format_summary());
        let failed = build(
            vec![
                case_entry(
                    "sweep0:cs.0000000000000010#0",
                    StageCombo::Compute,
                    [TargetRun::PreExecFailed("x".into()), run("aa", true, rt(1.0)), run("aa", true, rt(1.0))],
                ),
                near,
            ],
            Vec::new(),
        );
        assert!(failed.has_failures(Some(&expected)) && failed.failed_cases == 1);

        let census = CensusSweepReport {
            schema_version: DIFF_REPORT_SCHEMA_VERSION,
            report_kind: CENSUS_REPORT_KIND.to_owned(),
            captures: vec![capture],
            shader_catalog_sha256: "11".repeat(32),
            pipeline_catalog_sha256: "22".repeat(32),
            acceptance_summary: AdmissionSummaryManifest::default(),
            acceptance_errors: vec!["case y on rtx4090_w32: boom".into()],
            diff_summary: AdmissionSummaryManifest { total_samples: 3, ..AdmissionSummaryManifest::default() },
            diff_hard_failures: vec!["x".into()],
            unsupported_read_split: UnsupportedReadSplit { total_unsupported_entries: 1, unread_entries: 1, ..UnsupportedReadSplit::default() },
        };
        let census_json = census.to_json().unwrap();
        assert!(census_json.contains("\"report_kind\": \"census\""), "{census_json}");
        assert_eq!(serde_json::from_str::<CensusSweepReport>(&census_json).unwrap(), census);
    }

    #[test]
    fn cert_verdict_fails_closed_on_dropped_excluded_unexecuted_filtered_and_unpinned_runs() {
        let rt = |v: f32| vec![color(vk::Format::R32_SFLOAT, f32s(&[v]))];
        let ok_runs = || [run("aa", true, rt(1.0)), run("aa", true, rt(1.0)), run("aa", true, rt(1.0))];
        let cs0 = case_entry("sweep1:cs.0000000000000010#0", StageCombo::Compute, ok_runs());
        let vp0 = case_entry("sweep0:vs.0000000000000020+ps.0000000000000021#0", StageCombo::VertexPixel, ok_runs());
        let captures = vec![
            SweepCaptureInfo {
                tag: "sweep0".into(),
                path: "/tmp/b.veprof".into(),
                byte_len: 20,
                sha256: "bb".repeat(32),
                samples: 3,
                blobs: 1,
            },
            SweepCaptureInfo {
                tag: "sweep1".into(),
                path: "/tmp/a.veprof".into(),
                byte_len: 10,
                sha256: "aa".repeat(32),
                samples: 3,
                blobs: 1,
            },
        ];
        let expected = PinnedDiffExpectation {
            pinned_captures: BTreeMap::from([
                ("cap0".into(), PinnedCaptureDigest { byte_len: 10, sha256: "aa".repeat(32) }),
                ("cap1".into(), PinnedCaptureDigest { byte_len: 20, sha256: "bb".repeat(32) }),
            ]),
            expected_shader_catalog_sha256: "11".repeat(32),
            expected_pipeline_catalog_sha256: "22".repeat(32),
            expected_total_samples: 6,
            required_cases_by_kind: BTreeMap::from([
                (StageCombo::Compute, BTreeSet::from([CaseId("cap0:cs.0000000000000010#0".into())])),
                (
                    StageCombo::VertexPixel,
                    BTreeSet::from([CaseId("cap1:vs.0000000000000020+ps.0000000000000021#0".into())]),
                ),
            ]),
        };
        let budget = ExclusionBudget::parse("has_unsupported_bindings=3,unproven_buffer_shift=1").unwrap();
        let clean_summary = AdmissionSummaryManifest {
            total_samples: 6,
            admitted_by_stage_combo: BTreeMap::from([(StageCombo::Compute, 1), (StageCombo::VertexPixel, 1)]),
            excluded_by_reason: BTreeMap::from([
                (ExclusionReason::HasUnsupportedBindings, 3),
                (ExclusionReason::UnprovenBufferShift, 1),
            ]),
        };

        // Reversed capture order matches by (byte_len, sha256) and passes when all invariants hold.
        let baseline = DiffSweepReport::new(
            captures.clone(),
            "11".repeat(32),
            "22".repeat(32),
            BTreeMap::new(),
            clean_summary.clone(),
            Vec::new(),
            vec![cs0.clone(), vp0.clone()],
        )
        .with_run_context(true, Vec::new())
        .with_exclusion_budget(budget.clone());
        assert!(!baseline.has_failures(Some(&expected)), "{:?}", baseline.failure_reasons(Some(&expected)));

        // 1. Dropped required compute case (excluded into unproven_buffer_shift) fails closed on 3 invariants.
        let dropped = DiffSweepReport::new(
            captures.clone(),
            "11".repeat(32),
            "22".repeat(32),
            BTreeMap::new(),
            AdmissionSummaryManifest {
                total_samples: 6,
                admitted_by_stage_combo: BTreeMap::from([(StageCombo::VertexPixel, 1)]),
                excluded_by_reason: BTreeMap::from([
                    (ExclusionReason::HasUnsupportedBindings, 3),
                    (ExclusionReason::UnprovenBufferShift, 2),
                ]),
            },
            Vec::new(),
            vec![vp0.clone()],
        )
        .with_run_context(true, Vec::new())
        .with_exclusion_budget(budget.clone());
        let dropped_errs = dropped.failure_reasons(Some(&expected));
        assert!(dropped_errs.iter().any(|e| e.contains("required compute case cap0:cs.0000000000000010#0")), "{dropped_errs:?}");
        assert!(dropped_errs.iter().any(|e| e.contains("stage combo compute admitted 0")), "{dropped_errs:?}");
        assert!(dropped_errs.iter().any(|e| e.contains("unproven_buffer_shift: 2 > budget 1")), "{dropped_errs:?}");

        // 2. Unexpected new exclusion reason fails closed even when all required cases still executed.
        let unexpected_excl = DiffSweepReport::new(
            captures.clone(),
            "11".repeat(32),
            "22".repeat(32),
            BTreeMap::new(),
            AdmissionSummaryManifest {
                total_samples: 6,
                admitted_by_stage_combo: BTreeMap::from([(StageCombo::Compute, 1), (StageCombo::VertexPixel, 1)]),
                excluded_by_reason: BTreeMap::from([
                    (ExclusionReason::HasUnsupportedBindings, 2),
                    (ExclusionReason::UnprovenBufferShift, 1),
                    (ExclusionReason::ShaderTranslationUnsupported, 1),
                ]),
            },
            Vec::new(),
            vec![cs0.clone(), vp0.clone()],
        )
        .with_run_context(true, Vec::new())
        .with_exclusion_budget(budget.clone());
        let excl_errs = unexpected_excl.failure_reasons(Some(&expected));
        assert!(excl_errs.iter().any(|e| e.contains("shader_translation_unsupported: 1 > budget 0")), "{excl_errs:?}");

        // 3. Admitted case left unexecuted fails closed.
        let unexecuted = DiffSweepReport::new(
            captures.clone(),
            "11".repeat(32),
            "22".repeat(32),
            BTreeMap::new(),
            clean_summary.clone(),
            Vec::new(),
            vec![vp0.clone()],
        )
        .with_run_context(true, Vec::new())
        .with_exclusion_budget(budget.clone());
        let unexec_errs = unexecuted.failure_reasons(Some(&expected));
        assert!(unexec_errs.iter().any(|e| e.contains("executed 1 case(s) != admitted 2")), "{unexec_errs:?}");
        assert!(unexec_errs.iter().any(|e| e.contains("required compute case cap0:cs.0000000000000010#0")), "{unexec_errs:?}");

        // 4. Filtered VSV_VEPROF_ONLY run fails closed even when all required cases ran.
        let filtered = baseline.clone().with_run_context(true, vec!["compute".into(), "vertex_pixel".into()]);
        let filt_errs = filtered.failure_reasons(Some(&expected));
        assert!(filt_errs.iter().any(|e| e.contains("VSV_VEPROF_ONLY") && e.contains("cannot satisfy a cert verdict")), "{filt_errs:?}");

        // 5. Unpinned sweep (pinned_inputs=false, missing capture, or catalog mismatch) fails closed.
        let unpinned_flag = baseline.clone().with_run_context(false, Vec::new());
        assert!(unpinned_flag.failure_reasons(Some(&expected)).iter().any(|e| e.contains("unpinned sweep inputs")));

        let mut bad_cap = captures.clone();
        bad_cap[0].sha256 = "ff".repeat(32);
        let unpinned_cap = DiffSweepReport::new(
            bad_cap,
            "11".repeat(32),
            "22".repeat(32),
            BTreeMap::new(),
            clean_summary.clone(),
            Vec::new(),
            vec![cs0.clone(), vp0.clone()],
        )
        .with_run_context(true, Vec::new())
        .with_exclusion_budget(budget.clone());
        let cap_errs = unpinned_cap.failure_reasons(Some(&expected));
        assert!(cap_errs.iter().any(|e| e.contains("unpinned capture")), "{cap_errs:?}");
        assert!(cap_errs.iter().any(|e| e.contains("missing required pinned capture cap1")), "{cap_errs:?}");

        let unpinned_cat = DiffSweepReport::new(
            captures,
            "99".repeat(32),
            "22".repeat(32),
            BTreeMap::new(),
            clean_summary,
            Vec::new(),
            vec![cs0, vp0],
        )
        .with_run_context(true, Vec::new())
        .with_exclusion_budget(budget.clone());
        assert!(unpinned_cat.failure_reasons(Some(&expected)).iter().any(|e| e.contains("unpinned shader catalog")));
    }

    #[test]
    fn failures_are_capped_per_output_but_counted_in_full() {
        let want = color(vk::Format::R32_UINT, vec![0; 64]);
        let got = color(vk::Format::R32_UINT, vec![1; 64]);
        let sum = one(want, got);
        assert_eq!(sum.differing_elements, 16);
        assert_eq!(sum.failures.len(), 1);
        assert!(sum.failures[0].contains("16 violating") && sum.failures[0].matches("word ").count() == MAX_FAILURES_PER_OUTPUT, "{sum}");
    }
}
