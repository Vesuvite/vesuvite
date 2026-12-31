//! Compares two readbacks output by output: images by their format, buffers by the formats of the guest views over them.

use std::collections::{BTreeMap, BTreeSet};
use std::slice::from_ref;

use ash::vk;
use serde::{Deserialize, Serialize};

use super::super::diff::{
    FLOAT_ABS_TOL, FLOAT_MAX_ULP, FLOAT_REL_TOL, OutputClass, TypedDiffSummary, TypedOutput, compare_cross_target_outputs,
};
use super::super::types::{ObservableOutputKind, ReplayPlan};

pub const MAX_WORDS_SHOWN: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FloatReading {
    F32,
    F16Pair,
}

/// Triage label of a divergent word; none of these is ever accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DivergentKind {
    /// `0x00000000` vs `0x80000000`.
    SignedZeroBits,
    /// Both words are NaN bit patterns, which small negative integers also are.
    NanBits,
    /// Exactly one word is an Inf or NaN pattern and the other is a plausible float.
    NonFiniteVsFloat,
    /// Plausible floats within `FLOAT_ABS_TOL` only, which image outputs accept and untyped words do not.
    AbsToleranceOnly,
    /// Plausible floats beyond every bound.
    FloatDrift,
    /// At least one word does not look like a float.
    Untyped,
}

/// Heuristic class of one pair of untyped buffer words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WordClass {
    Exact,
    FloatPlausible { reading: FloatReading, ulp: u64 },
    Divergent(DivergentKind),
}

/// Finite normal `f32` with magnitude in `2^-24 .. 2^25`; small integers are denormals and never qualify.
const fn plausible_f32(w: u32) -> bool {
    let exp = (w >> 23) & 0xff;
    exp >= 103 && exp <= 151
}

/// Finite normal `f16` of at least `2^-7`; smaller codes (below 8192) are as likely packed `u16` coordinates.
const fn plausible_f16(h: u32) -> bool {
    let exp = (h >> 10) & 0x1f;
    exp >= 8 && exp <= 30
}

/// Distance in representable steps between two sign-magnitude floats whose sign bit is `sign`.
fn ulp_distance(a: u32, b: u32, sign: u32) -> u64 {
    let ordered = |v: u32| if v & sign != 0 { -i64::from(v & (sign - 1)) } else { i64::from(v) };
    ordered(a).abs_diff(ordered(b))
}

fn normal_f16_to_f64(h: u32) -> f64 {
    let magnitude = f64::from(0x400 | (h & 0x3ff)) * 2f64.powi(((h >> 10) & 0x1f) as i32 - 25);
    if h & 0x8000 != 0 { -magnitude } else { magnitude }
}

/// The relative and ULP bounds of `diff`; the absolute bound is left out because it would accept unrelated small words.
fn float_bounds_accept(a: f64, b: f64, ulp: u64) -> bool {
    ulp as f64 <= FLOAT_MAX_ULP || (a - b).abs() <= FLOAT_REL_TOL * a.abs().max(b.abs())
}

fn f16_pair_ulp(a: u32, b: u32) -> Option<u64> {
    let mut worst = 0;
    for shift in [0, 16] {
        let (x, y) = ((a >> shift) & 0xffff, (b >> shift) & 0xffff);
        if !plausible_f16(x) || !plausible_f16(y) {
            return None;
        }
        let ulp = ulp_distance(x, y, 1 << 15);
        if !float_bounds_accept(normal_f16_to_f64(x), normal_f16_to_f64(y), ulp) {
            return None;
        }
        worst = worst.max(ulp);
    }
    Some(worst)
}

pub fn classify_word(a: u32, b: u32) -> WordClass {
    if a == b {
        return WordClass::Exact;
    }
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    let floats = [plausible_f32(a), plausible_f32(b)];
    if floats == [true; 2] {
        let ulp = ulp_distance(a, b, 1 << 31);
        if float_bounds_accept(f64::from(x), f64::from(y), ulp) {
            return WordClass::FloatPlausible { reading: FloatReading::F32, ulp };
        }
    }
    if let Some(ulp) = f16_pair_ulp(a, b) {
        return WordClass::FloatPlausible { reading: FloatReading::F16Pair, ulp };
    }
    WordClass::Divergent(if (a | b) == 1 << 31 && a & b == 0 {
        DivergentKind::SignedZeroBits
    } else if x.is_nan() && y.is_nan() {
        DivergentKind::NanBits
    } else if (floats[0] && !y.is_finite()) || (floats[1] && !x.is_finite()) {
        DivergentKind::NonFiniteVsFloat
    } else if floats == [true; 2] {
        if (f64::from(x) - f64::from(y)).abs() <= FLOAT_ABS_TOL { DivergentKind::AbsToleranceOnly } else { DivergentKind::FloatDrift }
    } else {
        DivergentKind::Untyped
    })
}

/// One differing little-endian word of a readback; a ragged tail is zero-extended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WordDifference {
    pub byte_offset: u64,
    pub lhs: u32,
    pub rhs: u32,
}

/// Heuristic word classes of one buffer output; `exact + float_plausible + divergent` is every word of it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BufferWordClasses {
    pub exact: u64,
    pub float_plausible: u64,
    pub divergent: u64,
    /// Subset of `float_plausible` accepted by the relative bound alone.
    pub float_plausible_beyond_max_ulp: u64,
    /// Subset of `float_plausible` that only reads as an `f16` pair.
    pub float_plausible_f16_pair: u64,
    pub worst_float_plausible_ulp: u64,
    /// Worst `f32` distance among divergent words that both read as plausible `f32`.
    pub worst_divergent_f32_ulp: Option<u64>,
    pub divergent_by_kind: BTreeMap<DivergentKind, u64>,
    pub first_float_plausible: Vec<WordDifference>,
    pub first_divergent: Vec<WordDifference>,
}

fn word(bytes: &[u8]) -> u32 {
    bytes.iter().rev().fold(0, |acc, &b| (acc << 8) | u32::from(b))
}

fn differing_words<'a>(lhs: &'a [u8], rhs: &'a [u8]) -> impl Iterator<Item = (WordDifference, bool)> + 'a {
    lhs.chunks(4).zip(rhs.chunks(4)).enumerate().filter(|(_, (a, b))| a != b).map(|(i, (a, b))| {
        (WordDifference { byte_offset: 4 * i as u64, lhs: word(a), rhs: word(b) }, a.len() == 4 && b.len() == 4)
    })
}

impl BufferWordClasses {
    /// Classifies the words from byte `at` of a buffer on.
    fn add(&mut self, at: usize, lhs: &[u8], rhs: &[u8]) {
        let before = self.float_plausible + self.divergent;
        for (d, whole) in differing_words(lhs, rhs) {
            let d = WordDifference { byte_offset: at as u64 + d.byte_offset, ..d };
            let class = if whole { classify_word(d.lhs, d.rhs) } else { WordClass::Divergent(DivergentKind::Untyped) };
            match class {
                WordClass::Exact => unreachable!("only differing words are classified"),
                WordClass::FloatPlausible { reading, ulp } => {
                    self.float_plausible += 1;
                    self.float_plausible_beyond_max_ulp += u64::from(ulp as f64 > FLOAT_MAX_ULP);
                    self.float_plausible_f16_pair += u64::from(reading == FloatReading::F16Pair);
                    self.worst_float_plausible_ulp = self.worst_float_plausible_ulp.max(ulp);
                    if self.first_float_plausible.len() < MAX_WORDS_SHOWN {
                        self.first_float_plausible.push(d);
                    }
                }
                WordClass::Divergent(kind) => {
                    self.divergent += 1;
                    *self.divergent_by_kind.entry(kind).or_default() += 1;
                    if whole && plausible_f32(d.lhs) && plausible_f32(d.rhs) {
                        self.worst_divergent_f32_ulp = self.worst_divergent_f32_ulp.max(Some(ulp_distance(d.lhs, d.rhs, 1 << 31)));
                    }
                    if self.first_divergent.len() < MAX_WORDS_SHOWN {
                        self.first_divergent.push(d);
                    }
                }
            }
        }
        self.exact += lhs.len().div_ceil(4) as u64 + before - self.float_plausible - self.divergent;
    }
}

/// One guest view of an output buffer. Raw, structured and constant-buffer views and root descriptors carry no format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BufferView {
    pub format: Option<vk::Format>,
    pub start: usize,
    pub end: usize,
}

/// The guest views over every output of a case, by output key.
pub type OutputViews = BTreeMap<String, Vec<BufferView>>;

/// Every view the capture binds over each buffer output of `plan`, read-only ones included: they name the element type too.
/// A view starts past its shift, the bytes the capture holds only for alignment and the guest cannot address through it.
pub fn output_views(plan: &ReplayPlan) -> OutputViews {
    let bound = plan.set0_slots.iter().filter_map(|s| {
        let slice = s.storage_buf_slice()?;
        let (format, at, len) = match s.uniform_texel_view {
            Some(t) => (Some(vk::Format::from_raw(t.vk_format_raw)), t.byte_offset, t.byte_len),
            None => {
                let shift = u64::from(plan.shifts.get(s.slot as usize).copied().unwrap_or_else(|| panic!("set-0 slot {} has no shift", s.slot)));
                (None, slice.byte_offset + shift, slice.byte_len.saturating_sub(shift))
            }
        };
        Some((slice.buf_idx, format, at, len))
    });
    let roots = plan.guest.root_descs.values().map(|&(s, shift)| {
        let shift = u64::from(shift);
        (s.buf_idx, None, s.byte_offset + shift, s.byte_len.saturating_sub(shift))
    });
    let mut by_buffer: BTreeMap<usize, BTreeSet<BufferView>> = BTreeMap::new();
    for (buf_idx, format, at, len) in bound.chain(roots) {
        by_buffer.entry(buf_idx).or_default().insert(BufferView { format, start: at as usize, end: (at + len) as usize });
    }
    let of = |kind| match kind {
        ObservableOutputKind::Buffer { buf_idx } => by_buffer.get(&buf_idx),
        _ => None,
    };
    let list = |views: &BTreeSet<BufferView>| views.iter().copied().collect();
    plan.observable_outputs.iter().filter_map(|o| Some((o.key.clone(), of(o.kind).map(list)?))).collect()
}

/// The bytes `views` cover, as disjoint ranges in order.
fn covered<'v>(views: impl Iterator<Item = &'v BufferView>) -> Vec<(usize, usize)> {
    let mut ranges: Vec<_> = views.map(|v| (v.start, v.end)).collect();
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (start, end) in ranges {
        match out.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => out.push((start, end)),
        }
    }
    out
}

/// A typed view whose texels differ.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TypedViewComparison {
    /// The `VkFormat` name.
    pub format: String,
    pub byte_offset: u64,
    pub byte_len: u64,
    /// By the format's codec, which is bit-exact for integers and for every format it does not know.
    pub summary: TypedDiffSummary,
}

/// A buffer judged by every view over it, so that views that disagree leave the strictest reading.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BufferComparison {
    /// The words under views without a format; the heuristic alone can accept a difference there.
    pub untyped_words: BufferWordClasses,
    pub differing_typed_views: Vec<TypedViewComparison>,
    /// Differing bytes under no view at all, which nothing but a stray write explains.
    pub unviewed_differences: u64,
}

impl BufferComparison {
    fn of(lhs: &TypedOutput, rhs: &TypedOutput, views: &[BufferView]) -> Self {
        let len = lhs.bytes.len();
        let views: Vec<_> = views.iter().map(|v| BufferView { start: v.start.min(len), end: v.end.min(len), ..*v }).collect();
        let mut untyped_words = BufferWordClasses::default();
        for (start, end) in covered(views.iter().filter(|v| v.format.is_none())) {
            untyped_words.add(start, &lhs.bytes[start..end], &rhs.bytes[start..end]);
        }
        let typed = |v: &BufferView| {
            let format = v.format?;
            let texels = |o: &TypedOutput| TypedOutput {
                key: format!("{} from {:#x}", o.key, v.start),
                class: OutputClass::StorageImage,
                format,
                aspect: vk::ImageAspectFlags::COLOR,
                bytes: o.bytes[v.start..v.end].to_vec(),
            };
            let summary = compare_cross_target_outputs(from_ref(&texels(lhs)), from_ref(&texels(rhs)));
            (!summary.exact_bytes_match).then(|| TypedViewComparison {
                format: format!("{format:?}"),
                byte_offset: v.start as u64,
                byte_len: (v.end - v.start) as u64,
                summary,
            })
        };
        let differing_typed_views = views.iter().filter_map(typed).collect();
        let mut unviewed_differences = 0;
        let mut at = 0;
        for (start, end) in covered(views.iter()).into_iter().chain([(len, len)]) {
            unviewed_differences += lhs.bytes[at..start].iter().zip(&rhs.bytes[at..start]).filter(|(a, b)| a != b).count() as u64;
            at = end;
        }
        Self { untyped_words, differing_typed_views, unviewed_differences }
    }

    pub fn accepted(&self) -> bool {
        self.untyped_words.divergent == 0
            && self.unviewed_differences == 0
            && self.differing_typed_views.iter().all(|v| v.summary.passed())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Agreement {
    Exact,
    WithinTolerance,
    Divergent,
}

/// One side left an output at its initial bytes and the other did not: a missing write, however small the difference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OneSidedWrite {
    pub written_by_lhs: bool,
    /// The difference alone would have passed.
    pub within_tolerance: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputComparison {
    pub key: String,
    pub agreement: Agreement,
    /// The harness comparison, which is bit-exact for buffers.
    pub strict: TypedDiffSummary,
    /// Present for buffers of equal shape.
    pub buffer: Option<BufferComparison>,
    pub one_sided_write: Option<OneSidedWrite>,
    /// First differing raw words, whatever their class.
    pub first_differences: Vec<WordDifference>,
}

impl OutputComparison {
    /// Whether the agreement rests on untyped words the heuristic accepted.
    pub fn relies_on_float_plausible_words(&self) -> bool {
        self.agreement == Agreement::WithinTolerance && self.buffer.as_ref().is_some_and(|b| b.untyped_words.float_plausible > 0)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadbackComparison {
    pub agreement: Agreement,
    /// Missing, repeated or empty output lists; no per-output comparison exists then.
    pub structural_failures: Vec<String>,
    pub outputs: Vec<OutputComparison>,
}

/// `initial` is `None` for an output native never reported, which already diverges by its key.
fn compare_output(lhs: &TypedOutput, rhs: &TypedOutput, initial: Option<&Vec<u8>>, views: &[BufferView]) -> OutputComparison {
    let strict = compare_cross_target_outputs(from_ref(lhs), from_ref(rhs));
    let shape = |o: &TypedOutput| (o.class, o.format, o.aspect, o.bytes.len());
    let same_shape = shape(lhs) == shape(rhs);
    let buffer = (same_shape && lhs.class == OutputClass::Buffer).then(|| BufferComparison::of(lhs, rhs, views));
    let within_tolerance = strict.passed() || buffer.as_ref().is_some_and(BufferComparison::accepted);
    let one_sided_write = initial.and_then(|before| {
        let written_by_lhs = lhs.bytes != *before;
        (written_by_lhs != (rhs.bytes != *before)).then_some(OneSidedWrite { written_by_lhs, within_tolerance })
    });
    let agreement = if strict.exact_bytes_match {
        Agreement::Exact
    } else if within_tolerance && one_sided_write.is_none() {
        Agreement::WithinTolerance
    } else {
        Agreement::Divergent
    };
    let first_differences = if same_shape {
        differing_words(&lhs.bytes, &rhs.bytes).take(MAX_WORDS_SHOWN).map(|(d, _)| d).collect()
    } else {
        Vec::new()
    };
    OutputComparison { key: lhs.key.clone(), agreement, strict, buffer, one_sided_write, first_differences }
}

/// Compares two readbacks output by output; tolerances and structural rules are those of `compare_cross_target_outputs`.
/// `initial` holds the bytes of every output before the dispatch, by key.
pub fn compare_readbacks(
    lhs: &[TypedOutput],
    rhs: &[TypedOutput],
    initial: &BTreeMap<String, Vec<u8>>,
    views: &OutputViews,
) -> ReadbackComparison {
    let distinct: BTreeSet<&str> = lhs.iter().map(|o| o.key.as_str()).collect();
    let same_keys = lhs.len() == rhs.len() && lhs.iter().zip(rhs).all(|(a, b)| a.key == b.key);
    if lhs.is_empty() || !same_keys || distinct.len() != lhs.len() {
        let structural_failures = compare_cross_target_outputs(lhs, rhs).failures;
        assert!(!structural_failures.is_empty(), "the harness comparison accepted a malformed output list");
        return ReadbackComparison { agreement: Agreement::Divergent, structural_failures, outputs: Vec::new() };
    }
    let one = |(a, b): (&TypedOutput, &TypedOutput)| {
        compare_output(a, b, initial.get(&a.key), views.get(&a.key).map_or(&[], Vec::as_slice))
    };
    let outputs: Vec<OutputComparison> = lhs.iter().zip(rhs).map(one).collect();
    let agreement = outputs.iter().map(|o| o.agreement).max().expect("at least one output");
    ReadbackComparison { agreement, structural_failures: Vec::new(), outputs }
}

#[cfg(test)]
#[path = "compare_tests.rs"]
mod tests;
