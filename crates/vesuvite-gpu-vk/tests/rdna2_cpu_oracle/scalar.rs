use super::*;

fn relation<T: Ord>(op: u32, a: T, b: T) -> bool {
    match op % 6 {
        0 => a == b,
        1 => a != b,
        2 => a > b,
        3 => a >= b,
        4 => a < b,
        _ => a <= b,
    }
}

fn logic(op: u32, a: u64, b: u64) -> u64 {
    match op {
        0 => a & b,
        1 => a | b,
        2 => a ^ b,
        3 => a & !b,
        4 => a | !b,
        5 => !(a & b),
        6 => !(a | b),
        7 => !(a ^ b),
        _ => unreachable!(),
    }
}

impl Wave {
    pub(super) fn scalar_tag(&self, r: u32) -> Precision {
        if r <= 107 {
            self.sp[r as usize]
        } else {
            Precision::Exact
        }
    }

    pub(super) fn src(&self, r: u32, lit: Option<u32>) -> R<u32> {
        Ok(match r {
            0..=107 | 124 | 126 | 127 => self.s[r as usize],
            125 => 0,
            128..=192 => r - 128,
            193..=208 => 192u32.wrapping_sub(r),
            240..=248 => [
                0.5f32,
                -0.5,
                1.,
                -1.,
                2.,
                -2.,
                4.,
                -4.,
                1. / std::f32::consts::TAU,
            ][r as usize - 240]
                .to_bits(),
            251 => (self.get64(VCC) == 0) as u32,
            252 => (self.exec() == 0) as u32,
            253 => self.scc as u32,
            255 => lit.ok_or(Fault::Truncated)?,
            _ => return unsupported("scalar source", r),
        })
    }
    pub(super) fn wide(&self, r: u32, lit: Option<u32>) -> R<u64> {
        match r {
            0..=106 | 126 => Ok(self.get64(r as usize)),
            193..=208 => Ok((192 - r as i64) as u64),
            240..=248 => Ok((f32::from_bits(self.src(r, lit)?) as f64).to_bits()),
            _ => Ok(u64::from(self.src(r, lit)?)),
        }
    }
    pub(super) fn scalar(&mut self, w: u32, lit: Option<u32>) -> R<Option<Stop>> {
        let dst = (w >> 16 & 127) as usize;
        let (x, y) = (w & 255, w >> 8 & 255);
        let imm = w as i16 as i32 as u32;
        match w >> 23 {
            0x17f => {
                let take = match dst {
                    0 | 12 | 14 | 15 | 32 | 33 | 35 => false,
                    1 => return Ok(Some(Stop::End)),
                    2 => true,
                    4 => !self.scc,
                    5 => self.scc,
                    6 => self.get64(VCC) == 0,
                    7 => self.get64(VCC) != 0,
                    8 => self.exec() == 0,
                    9 => self.exec() != 0,
                    10 => return Ok(Some(Stop::Barrier)),
                    36 | 37 => {
                        let shift = 4 * (dst - 36);
                        self.mode
                            .write((self.mode.0 & !(15 << shift)) | (imm & 15) << shift)?;
                        false
                    }
                    _ => return unsupported("SOPP", dst as u32),
                };
                if take {
                    self.pc = self.pc.wrapping_add_signed(imm as i32 as isize);
                }
            }
            0x17d => {
                self.pc += usize::from(x == 255);
                self.sop1(y, dst, x, lit)?;
            }
            0x17e => {
                self.pc += usize::from(x == 255 || y == 255);
                let a = self.src(x, lit)?;
                let b = self.src(y, lit)?;
                self.scc = match dst {
                    0..=5 => relation(dst as u32, a as i32, b as i32),
                    6..=11 => relation(dst as u32, a, b),
                    12 | 13 => ((a >> (b & 31)) & 1) == dst as u32 & 1,
                    14 | 15 => ((self.wide(x, lit)? >> (b & 63)) & 1) == dst as u64 & 1,
                    18 | 19 => (self.wide(x, lit)? == self.wide(y, lit)?) == (dst == 18),
                    _ => return unsupported("SOPC", dst as u32),
                };
            }
            _ if w >> 28 == 11 => {
                let op = w >> 23 & 31;
                let a = self.s[dst];
                if matches!(op, 0 | 15 | 16) || op == 2 && self.scc {
                    self.sp[dst] = Precision::Exact;
                }
                match op {
                    0 => self.s[dst] = imm,
                    1 | 23..=26 => {}
                    2 => {
                        if self.scc {
                            self.s[dst] = imm
                        }
                    }
                    3..=8 => self.scc = relation(op - 3, a as i32, imm as i32),
                    9..=14 => self.scc = relation(op - 9, a, w & 65535),
                    15 => {
                        let (v, c) = (a as i32).overflowing_add(imm as i32);
                        self.s[dst] = v as u32;
                        self.scc = c
                    }
                    16 => self.s[dst] = a.wrapping_mul(imm),
                    19 | 21 if w & 63 == 1 => {
                        let offset = w >> 6 & 31;
                        let width = (w >> 11 & 31) + 1;
                        if offset + width > 32 {
                            return unsupported("MODE field", w);
                        }
                        let value = if op == 19 {
                            a
                        } else {
                            self.pc += 1;
                            lit.ok_or(Fault::Truncated)?
                        };
                        let field = mask(width) << offset;
                        self.mode
                            .write((self.mode.0 & !field) | ((value << offset) & field))?;
                    }
                    21 if matches!(w & 65535, 0xf814 | 0xf815) => {
                        self.flat_scratch[(w & 1) as usize] = lit.ok_or(Fault::Truncated)?;
                        self.pc += 1;
                    }
                    _ => return unsupported("SOPK", op),
                }
            }
            op => {
                self.pc += usize::from(x == 255 || y == 255);
                self.sop2(op & 127, dst, x, y, lit)?;
            }
        }
        if self.width == 32 {
            self.s[EXEC + 1] = 0;
            self.s[VCC + 1] = 0
        }
        Ok(None)
    }
    fn sop1(&mut self, op: u32, d: usize, x: u32, lit: Option<u32>) -> R<()> {
        if op == 31 {
            self.put64(d, CODE + self.pc as u64 * 4);
            return Ok(());
        }
        let wide = matches!(op,4|6|8|10|12|14|16|18|20|22|24|28|30|36..=43|55..=58);
        let bits = if wide { 64 } else { 32 };
        let all = u64::MAX >> (64 - bits);
        let a = if wide {
            self.wide(x, lit)?
        } else {
            u64::from(self.src(x, lit)?)
        };
        let out = match op {
            3..=6 => {
                if op >= 5 && !self.scc {
                    return Ok(());
                }
                a
            }
            7 | 8 => !a & all,
            9 | 10 => (0..bits / 4).fold(0, |m, i| {
                if a & (15 << (4 * i)) != 0 {
                    m | (15 << (4 * i))
                } else {
                    m
                }
            }),
            11 | 12 => a.reverse_bits() >> (64 - bits),
            13 | 14 => u64::from(bits - a.count_ones()),
            15 | 16 => u64::from(a.count_ones()),
            17..=24 => {
                let v = if op <= 18 || (op >= 23 && a >> (bits - 1) != 0) {
                    !a & all
                } else {
                    a
                };
                if v == 0 {
                    0xffff_ffff
                } else if op <= 20 {
                    u64::from(v.trailing_zeros())
                } else {
                    u64::from(v.leading_zeros() - (64 - bits))
                }
            }
            25 | 26 => u64::from(sext(a as u32, if op == 25 { 8 } else { 16 })),
            27..=30 => {
                let old = if wide {
                    self.get64(d)
                } else {
                    self.s[d] as u64
                };
                let bit = 1 << (a & (bits - 1) as u64);
                if op < 29 { old & !bit } else { old | bit }
            }
            36..=43 | 55..=58 | 60..=71 => {
                let prev = self.exec() & all;
                let next = match op {
                    36..=43 => logic(op - 36, a, prev),
                    60..=67 => logic(op - 60, a, prev),
                    55 | 57 | 68 | 70 => !a & prev,
                    56 | 69 => !a | prev,
                    _ => a & !prev,
                } & all;
                if wide {
                    self.put64(EXEC, next)
                } else {
                    self.s[EXEC] = next as u32
                }
                self.scc = next != 0;
                if matches!(op, 57 | 58 | 70 | 71) {
                    next
                } else {
                    prev
                }
            }
            52 => u64::from((a as i32).unsigned_abs()),
            _ => return unsupported("SOP1", op),
        };
        if matches!(op,7..=10|13..=16|52) {
            self.scc = out != 0
        }
        let tags = if matches!(op, 3..=6) {
            [self.scalar_tag(x), self.scalar_tag(x + 1)]
        } else {
            [Precision::Exact; 2]
        };
        if wide && !matches!(op, 13..=24) {
            self.put64(d, out)
        } else if d != 125 {
            self.s[d] = out as u32
        }
        if d <= 107 {
            self.sp[d] = tags[0];
            if wide && !matches!(op, 13..=24) {
                self.sp[d + 1] = tags[1];
            }
        }
        Ok(())
    }
    fn sop2(&mut self, op: u32, d: usize, x: u32, y: u32, lit: Option<u32>) -> R<()> {
        let wide = matches!(
            op,
            11 | 15 | 17 | 19 | 21 | 23 | 25 | 27 | 29 | 31 | 33 | 35 | 37 | 41 | 42
        );
        let a = self.src(x, lit)?;
        let b = self.src(y, lit)?;
        let l = if wide { self.wide(x, lit)? } else { a as u64 };
        let r = if wide && op <= 29 {
            self.wide(y, lit)?
        } else {
            b as u64
        };
        let bits = if wide { 64 } else { 32 };
        let out = match op {
            0 | 1 | 4 | 5 => {
                let rhs = r + u64::from(op >= 4 && self.scc);
                self.scc = if op & 1 == 0 {
                    l + rhs > u32::MAX as u64
                } else {
                    l < rhs
                };
                if op & 1 == 0 {
                    l + rhs
                } else {
                    l.wrapping_sub(rhs)
                }
            }
            2 | 3 => {
                let (v, c) = if op == 2 {
                    (a as i32).overflowing_add(b as i32)
                } else {
                    (a as i32).overflowing_sub(b as i32)
                };
                self.scc = c;
                v as u64
            }
            6..=9 => {
                self.scc = match op {
                    6 => (a as i32) < (b as i32),
                    7 => a < b,
                    8 => (a as i32) > (b as i32),
                    _ => a > b,
                };
                if self.scc { l } else { r }
            }
            10 | 11 => {
                if self.scc {
                    l
                } else {
                    r
                }
            }
            14..=29 => logic((op - 14) / 2, l, r),
            30 | 31 => l << (b & (bits - 1)),
            32 | 33 => l >> (b & (bits - 1)),
            34 => ((a as i32) >> (b & 31)) as u64,
            35 => ((l as i64) >> (b & 63)) as u64,
            36 | 37 => ((1u64 << (a & (bits - 1))) - 1) << (b & (bits - 1)),
            38 => l * r,
            39..=42 => {
                let start = b & (bits - 1);
                let n = (b >> 16 & 127).min(bits - start);
                if n == 0 {
                    0
                } else {
                    let v = l << (64 - start - n);
                    if op == 40 || op == 42 {
                        ((v as i64) >> (64 - n)) as u64
                    } else {
                        v >> (64 - n)
                    }
                }
            }
            44 => i64::from(a as i32).abs_diff(i64::from(b as i32)),
            46..=49 => (l << (op - 45)) + r,
            50 => l & 65535 | r << 16,
            51 => l & 65535 | r & 0xffff0000,
            52 => l >> 16 | r & 0xffff0000,
            53 => l * r >> 32,
            54 => ((a as i32 as i64 * b as i32 as i64) >> 32) as u64,
            _ => return unsupported("SOP2", op),
        };
        let result = if wide { out } else { out & 0xffff_ffff };
        if matches!(op,14..=35|39..=42|44) {
            self.scc = result != 0
        }
        if (46..=49).contains(&op) {
            self.scc = out > u32::MAX as u64
        }
        let src = if self.scc { x } else { y };
        let tags = if matches!(op, 10 | 11) {
            [self.scalar_tag(src), self.scalar_tag(src + 1)]
        } else {
            [Precision::Exact; 2]
        };
        if wide {
            self.put64(d, result)
        } else if d != 125 {
            self.s[d] = result as u32
        }
        if d <= 107 {
            self.sp[d] = tags[0];
            if wide {
                self.sp[d + 1] = tags[1];
            }
        }
        Ok(())
    }
}
