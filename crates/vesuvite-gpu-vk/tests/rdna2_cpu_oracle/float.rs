use super::*;
use crate::common::corpus_diff::VENDOR_FP_MAX_ULP;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    #[default]
    Exact,
    F32,
    Halves(u8),
}

impl Precision {
    pub(super) fn single(inexact: bool) -> Self {
        if inexact { Self::F32 } else { Self::Exact }
    }

    pub(super) fn half(self, part: usize) -> bool {
        matches!(self, Self::Halves(bits) if bits & (1 << part) != 0)
    }

    pub(super) fn low_half(inexact: bool) -> Self {
        if inexact {
            Self::Halves(1)
        } else {
            Self::Exact
        }
    }

    pub(super) fn load(tags: &[Self], offset: usize, bytes: usize) -> Self {
        let tag = tags.get(offset / 4).copied().unwrap_or_default();
        match (bytes, offset % 4) {
            (4, 0) => tag,
            (2, part @ (0 | 2)) => Self::low_half(tag.half(part / 2)),
            _ => Self::Exact,
        }
    }

    pub(super) fn store(self, tags: &mut [Self], offset: usize, bytes: usize) {
        if bytes == 4 && offset % 4 == 0 {
            tags[offset / 4] = self;
            return;
        }
        let half = bytes == 2 && offset % 2 == 0 && self.half(0);
        for part in offset / 2..(offset + bytes).div_ceil(2) {
            tags[part / 2].set_half(part % 2, half);
        }
    }

    pub(super) fn set_half(&mut self, part: usize, inexact: bool) {
        let bits = match *self {
            Self::Halves(b) => b,
            _ => 0,
        };
        let bits = (bits & !(1 << part)) | (u8::from(inexact) << part);
        *self = if bits == 0 {
            Self::Exact
        } else {
            Self::Halves(bits)
        };
    }

    pub fn accepts(self, expected: u32, actual: u32) -> bool {
        if expected == actual {
            return true;
        }
        match self {
            Self::Exact => false,
            Self::F32 => close(expected, actual, 0x8000_0000, 0x7f80_0000),
            Self::Halves(_) => (0..2).all(|j| {
                let a = expected >> (16 * j) & 65535;
                let b = actual >> (16 * j) & 65535;
                a == b || self.half(j) && close(a, b, 0x8000, 0x7c00)
            }),
        }
    }
}

fn close(a: u32, b: u32, sign: u32, inf: u32) -> bool {
    if (a ^ b) & sign != 0 {
        return false;
    }
    let (x, y) = (a & !sign, b & !sign);
    x < inf && y < inf && x.abs_diff(y) <= VENDOR_FP_MAX_ULP
}

#[derive(Clone, Copy)]
pub(super) struct FloatMode(pub u32);

impl FloatMode {
    // NativeProgram omits RSRC1. Start in RNE with FP32 flush and FP16 preserve.
    pub const ENTRY: Self = Self(0xc0);

    pub fn write(&mut self, bits: u32) -> R<()> {
        if bits & 15 != 0 {
            return unsupported("round mode", bits & 15);
        }
        self.0 = bits;
        Ok(())
    }

    fn denorm(self, half: bool) -> u32 {
        (self.0 >> if half { 6 } else { 4 }) & 3
    }

    pub fn modifiers(self, half: bool) -> bool {
        self.denorm(half) & 2 == 0 && self.0 & 0x200 == 0
    }

    pub fn adjust(
        self,
        value: u32,
        half: bool,
        output: bool,
        forced: bool,
        inexact: &mut bool,
    ) -> u32 {
        let (sign, min) = if half {
            (0x8000, 0x400)
        } else {
            (0x8000_0000, 0x0080_0000)
        };
        if (1..min).contains(&(value & !sign)) {
            *inexact = true;
            if forced || self.denorm(half) & (1 << u32::from(output)) == 0 {
                return value & sign;
            }
        }
        value
    }
}

#[derive(Debug)]
pub struct Output {
    pub arena: Vec<u8>,
    pub precision: Vec<Precision>,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct Comparison {
    pub exact: usize,
    pub tolerated: usize,
    pub mismatches: Vec<WordMismatch>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct WordMismatch {
    pub word: usize,
    pub tag: Precision,
    pub expected: u32,
    pub actual: u32,
}

impl Comparison {
    pub fn report(&self, label: &str) -> usize {
        for WordMismatch {
            word,
            tag,
            expected,
            actual,
        } in &self.mismatches
        {
            eprintln!("{label} word {word} {tag:?}: expected {expected:#010x}, got {actual:#010x}");
        }
        self.mismatches.len()
    }
}

pub fn compare_words(
    label: &str,
    expected: &[u8],
    actual: &[u8],
    precision: Option<&[Precision]>,
) -> Comparison {
    assert_eq!(actual.len(), expected.len(), "{label}");
    assert_eq!(actual.len() % 4, 0, "{label}");
    if let Some(tags) = precision {
        assert_eq!(tags.len() * 4, actual.len(), "{label}");
    }
    let mut result = Comparison::default();
    for (i, (x, y)) in expected
        .chunks_exact(4)
        .zip(actual.chunks_exact(4))
        .enumerate()
    {
        if x == y {
            result.exact += 1;
            continue;
        }
        let a = u32::from_le_bytes(x.try_into().unwrap());
        let b = u32::from_le_bytes(y.try_into().unwrap());
        let tag = precision.map_or(Precision::Exact, |tags| tags[i]);
        if tag.accepts(a, b) {
            result.tolerated += 1;
        } else {
            result.mismatches.push(WordMismatch {
                word: i,
                tag,
                expected: a,
                actual: b,
            });
        }
    }
    result
}
