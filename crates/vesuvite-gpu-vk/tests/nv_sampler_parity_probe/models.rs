//! CPU reference values and the summaries the probe prints.

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }

    /// A finite normal f32 with an unbiased exponent in `lo..=hi`; positive when `sign` is false.
    pub fn float(&mut self, lo: i32, hi: i32, sign: bool) -> f32 {
        let e = lo + (self.next() % (hi - lo + 1) as u32) as i32;
        let s = if sign { self.next() & 0x8000_0000 } else { 0 };
        f32::from_bits(s | ((e + 127) as u32) << 23 | self.next() & 0x007f_ffff)
    }
}

/// Steps between two f32 bit patterns; `-0` and `+0` are one step apart and all NaNs are one value.
pub fn ulps(a: u32, b: u32) -> u64 {
    if a & 0x7fff_ffff > 0x7f80_0000 && b & 0x7fff_ffff > 0x7f80_0000 {
        return 0;
    }
    let ord = |x: u32| if x >> 31 != 0 { -1 - i64::from(x & 0x7fff_ffff) } else { i64::from(x) };
    ord(a).abs_diff(ord(b))
}

/// The offsets `k` for which `floor(position + k) == code` explains every observation; empty when `lo >= hi`.
#[derive(Clone, Copy, Debug)]
pub struct Offset {
    pub lo: f64,
    pub hi: f64,
}

impl Offset {
    pub const ANY: Offset = Offset { lo: f64::NEG_INFINITY, hi: f64::INFINITY };

    pub fn observe(&mut self, position: f64, code: f64) {
        self.lo = self.lo.max(code - position);
        self.hi = self.hi.min(code + 1.0 - position);
    }

    pub fn consistent(&self) -> bool {
        self.lo < self.hi
    }
}

impl std::fmt::Display for Offset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{:+.4}, {:+.4}){}", self.lo, self.hi, if self.consistent() { "" } else { " no single offset" })
    }
}

/// How often two result columns differ, and by how much.
#[derive(Default)]
pub struct Delta {
    pub differing: usize,
    pub total: usize,
    pub max_ulp: u64,
    pub max_abs: f64,
    pub max_rel: f64,
    pub first: Option<(usize, u32, u32)>,
}

impl Delta {
    pub fn of(a: &[u32], b: &[u32]) -> Delta {
        assert_eq!(a.len(), b.len());
        let mut d = Delta { total: a.len(), ..Delta::default() };
        for (k, (&x, &y)) in a.iter().zip(b).enumerate() {
            let u = ulps(x, y);
            if u != 0 {
                d.differing += 1;
                d.max_ulp = d.max_ulp.max(u);
                let e = (f64::from(f32::from_bits(x)) - f64::from(f32::from_bits(y))).abs();
                if e.is_finite() {
                    d.max_abs = d.max_abs.max(e);
                    let size = f64::from(f32::from_bits(y)).abs();
                    d.max_rel = d.max_rel.max(if size > 0.0 { e / size } else { 0.0 });
                }
                d.first.get_or_insert((k, x, y));
            }
        }
        d
    }
}

impl std::fmt::Display for Delta {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{} differ, max {} ulp, max abs {:.3e}, max rel {:.3e}", self.differing, self.total, self.max_ulp, self.max_abs, self.max_rel)?;
        if let Some((k, x, y)) = self.first {
            write!(f, ", first at {k}: {x:#010x} vs {y:#010x}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offset_recovers_the_rounding_a_model_used() {
        for (k, inside) in [(0.0, [0.0, 0.0001]), (0.5, [0.5, 0.5001])] {
            let mut o = Offset::ANY;
            for j in 0..4096 {
                let p = f64::from(j) / 16.0;
                o.observe(p, (p + k).floor());
            }
            assert!(o.consistent() && o.lo <= inside[0] && inside[1] < o.hi, "{k}: {o}");
        }
    }

    #[test]
    fn delta_counts_signed_zero_apart_and_nan_payloads_together() {
        let d = Delta::of(&[0x8000_0000, 0x7fc0_0000, 0x3f80_0001], &[0, 0x7fc0_0001, 0x3f80_0000]);
        assert_eq!((d.differing, d.max_ulp, d.max_abs), (2, 1, f64::from(f32::EPSILON)));
    }
}
