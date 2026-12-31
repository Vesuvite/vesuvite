use super::*;

fn select(code: u32) -> R<(u32, u32)> {
    match code & 7 {
        n @ 0..=3 => Ok((n * 8, 8)),
        4 => Ok((0, 16)),
        5 => Ok((16, 16)),
        6 => Ok((0, 32)),
        _ => unsupported("SDWA selection", code & 7),
    }
}

fn subword(v: u32, info: u32) -> R<u32> {
    let (start, width) = select(info)?;
    let value = (v >> start) & mask(width);
    Ok(if info & 8 != 0 {
        sext(value, width)
    } else {
        value
    })
}

fn dpp(i: usize, word: u32) -> R<Option<usize>> {
    let ctrl = (word >> 8 & 511) as usize;
    let k = ctrl & 15;
    let row = i & !15;
    let pos = i & 15;
    Ok(match ctrl {
        0..=255 => Some((i & !3) | (ctrl >> (2 * (i & 3)) & 3)),
        0x101..=0x10f => (pos + k < 16).then_some(i + k),
        0x111..=0x11f => pos.checked_sub(k).map(|x| row + x),
        0x121..=0x12f => Some(row + (pos + 16 - k) % 16),
        0x140 => Some(i ^ 15),
        0x141 => Some(i ^ 7),
        _ => return unsupported("DPP", ctrl as u32),
    })
}

fn cmp(op: u32, a: u32, b: u32) -> R<bool> {
    let rel = match op {
        0..=15 => f32::from_bits(a).partial_cmp(&f32::from_bits(b)),
        128..=135 => Some((a as i32).cmp(&(b as i32))),
        137..=142 => Some((a as i16).cmp(&(b as i16))),
        169..=174 => Some((a as u16).cmp(&(b as u16))),
        192..=199 => Some(a.cmp(&b)),
        200..=207 | 232..=239 => half(a).partial_cmp(&half(b)),
        136 | 143 => {
            let (bits, frac) = if op == 136 { (32, 23) } else { (16, 10) };
            let neg = a >> (bits - 1) & 1 != 0;
            let e = a >> frac & mask(bits - frac - 1);
            let f = a & mask(frac);
            let class = if e == mask(bits - frac - 1) {
                if f == 0 {
                    if neg { 2 } else { 9 }
                } else {
                    f >> (frac - 1)
                }
            } else {
                let n = if e != 0 {
                    3
                } else if f != 0 {
                    4
                } else {
                    5
                };
                if neg { n } else { 11 - n }
            };
            return Ok(b & (1 << class) != 0);
        }
        _ => return unsupported("VOPC", op),
    };
    let flag = match rel {
        Some(std::cmp::Ordering::Less) => 1,
        Some(std::cmp::Ordering::Equal) => 2,
        Some(std::cmp::Ordering::Greater) => 4,
        None => 8,
    };
    let cond = if op < 16 {
        op
    } else if op >= 232 {
        8 | (op & 7)
    } else {
        op & 7
    };
    Ok(cond & flag != 0)
}

impl Wave {
    fn operand_tags(&self, r: u32) -> [Precision; 64] {
        if r >= 256 {
            self.vp[(r - 256) as usize]
        } else {
            [self.scalar_tag(r); 64]
        }
    }
    fn lanes(&self, r: u32, lit: Option<u32>) -> R<[u32; 64]> {
        if r >= 256 {
            Ok(self.v[r as usize - 256])
        } else {
            Ok([self.src(r, lit)?; 64])
        }
    }
    pub(super) fn vector(&mut self, a: u32, extra: Option<u32>, third: Option<u32>) -> R<()> {
        let e64 = a >> 31 != 0;
        let packed = a >> 26 == 0x33;
        let mut ctrl = 0;
        let mut mods = 0;
        let mut ext = 0;
        let (op, mut d, mut r) = if e64 {
            ctrl = a;
            ext = extra.ok_or(Fault::Truncated)?;
            self.pc += 1;
            (
                a >> 16 & if packed { 127 } else { 1023 },
                (a & 255) as usize,
                [ext & 511, ext >> 9 & 511, ext >> 18 & 511],
            )
        } else {
            let dst = (a >> 17 & 255) as usize;
            let x = a & 511;
            let y = 256 + (a >> 9 & 255);
            match a >> 25 {
                63 => (384 + (a >> 9 & 255), dst, [x, 128, 128]),
                62 => (dst as u32, VCC, [x, y, 128]),
                n => (256 + n, dst, [x, y, 106]),
            }
        };
        if op == 384 {
            if r.contains(&255) {
                if e64 { third } else { extra }.ok_or(Fault::Truncated)?;
                self.pc += 1;
            }
            return Ok(());
        }
        let mut sdwa = None;
        if !e64 && r[0] == 249 {
            let w = extra.ok_or(Fault::Truncated)?;
            self.pc += 1;
            sdwa = Some(w);
            r[0] = w & 255 | if w & (1 << 23) == 0 { 256 } else { 0 };
            if w >> 31 != 0 {
                r[1] &= 255
            }
            if op < 256 {
                if w & 0x8000 != 0 {
                    d = (w >> 8 & 127) as usize
                }
            } else {
                ctrl |= (w & 0x2000) << 2;
                ext |= (w >> 14 & 3) << 27;
            }
            mods = (w >> 20 & 3) | (w >> 26 & 12);
        }
        if !packed && op < 256 && op & 16 == 0 && d > 126 {
            return unsupported("VOPC destination", d as u32);
        }
        let mut lit = extra;
        let mut enable = self.exec();
        let mut xt = self.operand_tags(r[0]);
        let x = if !e64 && matches!(r[0], 233 | 234 | 250) {
            let info = extra.ok_or(Fault::Truncated)?;
            self.pc += 1;
            let src = self.v[(info & 255) as usize];
            let tags = self.vp[(info & 255) as usize];
            xt.fill(Precision::Exact);
            let mut out = [0; 64];
            for i in 0..self.width {
                if r[0] != 250 {
                    let j = (i & !7) | (info as usize >> (8 + 3 * (i & 7)) & 7);
                    if r[0] == 234 || enable >> j & 1 != 0 {
                        xt[i] = tags[j];
                        out[i] = src[j]
                    }
                } else {
                    if info >> (28 + i / 16) & 1 == 0 || info >> (24 + (i / 4) % 4) & 1 == 0 {
                        enable &= !(1 << i);
                        continue;
                    }
                    let j = dpp(i, info)?;
                    if let Some(j) =
                        j.filter(|&j| info & (1 << 18) != 0 || self.exec() >> j & 1 != 0)
                    {
                        xt[i] = tags[j];
                        out[i] = src[j]
                    } else if info & (1 << 19) == 0 {
                        enable &= !(1 << i)
                    }
                    mods = info >> 20 & 15;
                }
            }
            out
        } else {
            if r.contains(&255) || !e64 && matches!(op, 288 | 289 | 300 | 301 | 311 | 312) {
                if e64 {
                    lit = third
                }
                self.pc += 1;
            } else {
                lit = None
            }
            self.lanes(r[0], lit)?
        };
        let mut y = self.lanes(r[1], lit)?;
        let mut yt = self.operand_tags(r[1]);
        let mut zt = self.operand_tags(r[2]);
        let mut z = if matches!(op, 262 | 287 | 299 | 310 | 316) {
            zt = self.vp[d];
            self.v[d]
        } else {
            self.lanes(r[2], lit)?
        };
        if !e64 && matches!(op, 288 | 289 | 300 | 301 | 311 | 312) {
            z = [lit.ok_or(Fault::Truncated)?; 64];
            zt.fill(Precision::Exact);
            if op == 288 || op == 300 || op == 311 {
                std::mem::swap(&mut yt, &mut zt);
                std::mem::swap(&mut y, &mut z)
            }
        }
        if op == 386 || op == 864 {
            let i = if op == 386 {
                self.exec().trailing_zeros() as usize % self.width
            } else {
                y[0] as usize % self.width
            };
            self.sp[d] = xt[i];
            self.s[d] = x[i];
            return Ok(());
        }
        if op == 865 {
            self.vp[d][y[0] as usize % self.width] = xt[0];
            self.v[d][y[0] as usize % self.width] = x[0];
            return Ok(());
        }
        let carry = matches!(op, 296..=298 | 783 | 784 | 793);
        let cond = if matches!(op, 257 | 296..=298) {
            self.wide(r[2], lit)?
        } else {
            0
        };
        let mut ballot = 0u64;
        let mut tags = self.vp[d];
        let mut out = if op >= 256 || packed {
            self.v[d]
        } else {
            [0; 64]
        };
        for i in 0..self.width {
            if enable >> i & 1 == 0 {
                continue;
            }
            let inputs = [xt[i], yt[i], zt[i]];
            if packed {
                if matches!(op, 32..=34) {
                    let mut v = [0f32; 3];
                    let mut inexact = false;
                    let modes = (ext >> 27 & 3) | (ctrl >> 12 & 4);
                    for (k, bits) in [x[i], y[i], z[i]].into_iter().enumerate() {
                        let mut f = if modes >> k & 1 != 0 {
                            let part = ctrl >> (11 + k) & 1;
                            inexact |= inputs[k].half(part as usize);
                            half(self.mode.adjust(
                                bits >> (16 * part) & 65535,
                                true,
                                false,
                                false,
                                &mut inexact,
                            ))
                        } else {
                            inexact |= inputs[k] == Precision::F32;
                            f32::from_bits(self.mode.adjust(
                                bits,
                                false,
                                false,
                                false,
                                &mut inexact,
                            ))
                        };
                        if ctrl >> (8 + k) & 1 != 0 {
                            f = f.abs()
                        }
                        if ext >> (29 + k) & 1 != 0 {
                            f = -f
                        }
                        v[k] = f;
                    }
                    let mut f = v[0].mul_add(v[1], v[2]);
                    if ctrl & 0x8000 != 0 {
                        f = f.max(0.).min(1.)
                    }
                    if op == 32 {
                        out[i] = self
                            .mode
                            .adjust(f.to_bits(), false, true, false, &mut inexact);
                        tags[i] = Precision::single(inexact);
                    } else {
                        let part = (op - 33) as usize;
                        let bits = self
                            .mode
                            .adjust(to_half(f), true, true, false, &mut inexact);
                        out[i] = (out[i] & !(65535 << (16 * part))) | bits << (16 * part);
                        tags[i].set_half(part, inexact);
                    }
                } else {
                    (out[i], tags[i]) =
                        packed_op(op, [x[i], y[i], z[i]], ctrl, ext, inputs, self.mode)?
                }
                continue;
            }
            if matches!(op, 887 | 888) {
                let lane = ((pair(y[i], z[i]) >> (4 * (i & 15))) & 15) as usize;
                let j = ((i & !15) ^ if op == 888 { 16 } else { 0 }) + lane;
                if ctrl & 0x800 != 0 || self.exec() >> j & 1 != 0 {
                    tags[i] = xt[j];
                    out[i] = x[j]
                } else if ctrl & 0x1000 != 0 {
                    tags[i] = Precision::Exact;
                    out[i] = 0
                }
                continue;
            }
            let half_cmp = matches!(op & !16, 200..=207 | 232..=239);
            let h = half_cmp || matches!(op,143|159|306..=314|395|468..=481|843|849|852|855);
            let mut args = [x[i], y[i], z[i]];
            let mut inexact = matches!(
                op,
                421 | 423 | 426 | 427 | 430 | 435 | 437 | 438 | 468..=472 | 480 | 481
            );
            let forced = matches!(op, 421 | 423 | 426 | 427 | 430 | 435);
            let float_inputs = match op {
                262
                | 287..=289
                | 299..=301
                | 310..=312
                | 320
                | 321
                | 331
                | 337
                | 340
                | 343
                | 843
                | 849
                | 852
                | 855 => 3,
                _ if half_cmp => 2,
                0..=31 | 259..=261 | 263 | 264 | 271 | 272 | 303 | 306..=309 | 313 | 314 => 2,
                391
                | 392
                | 394
                | 395
                | 416..=421
                | 423
                | 426
                | 427
                | 430
                | 435
                | 437
                | 438
                | 468..=481 => 1,
                _ => 0,
            };
            if let Some(info) = sdwa {
                args[0] = subword(args[0], info >> 16)?;
                args[1] = subword(args[1], info >> 24)?;
            }
            for (k, v) in args.iter_mut().enumerate() {
                let is_half = h && !(matches!(op, 143 | 159) && k == 1);
                if is_half {
                    *v = if (240..=248).contains(&r[k]) {
                        to_half(f32::from_bits(*v))
                    } else {
                        (*v >> (16 * (ctrl >> (11 + k) & 1))) & 65535
                    }
                }
                if !carry {
                    let sign = if is_half { 0x8000 } else { 0x8000_0000 };
                    if ctrl >> (8 + k) & 1 != 0 || mods >> (2 * k + 1) & 1 != 0 {
                        *v &= !sign
                    }
                    if ext >> (29 + k) & 1 != 0 || mods >> (2 * k) & 1 != 0 {
                        *v ^= sign
                    }
                }
                if k < float_inputs {
                    inexact |= if is_half {
                        inputs[k].half((ctrl >> (11 + k) & 1) as usize)
                    } else {
                        inputs[k] == Precision::F32
                    };
                    *v = self.mode.adjust(*v, is_half, false, forced, &mut inexact);
                }
            }
            let [a, b, c] = args;
            let previous = tags[i];
            tags[i] = Precision::Exact;
            let bit = (cond >> i & 1) as u32;
            if op < 256 {
                if cmp(op & !16, a, b)? {
                    ballot |= 1 << i
                }
            } else if carry {
                let ci = if op < 300 { bit as u64 } else { 0 };
                let (v, co) = match op {
                    296 | 783 => (
                        a as u64 + b as u64 + ci,
                        a as u64 + b as u64 + ci > u32::MAX as u64,
                    ),
                    297 | 784 => (
                        (a as u64).wrapping_sub(b as u64 + ci),
                        (a as u64) < b as u64 + ci,
                    ),
                    _ => (
                        (b as u64).wrapping_sub(a as u64 + ci),
                        (b as u64) < a as u64 + ci,
                    ),
                };
                if co {
                    ballot |= 1 << i
                }
                out[i] = if co && ctrl & 0x8000 != 0 {
                    if op == 296 || op == 783 { u32::MAX } else { 0 }
                } else {
                    v as u32
                };
            } else if matches!(op, 767..=769) {
                let value = if r[1] >= 256 {
                    pair(b, self.v[r[1] as usize - 255][i])
                } else {
                    self.wide(r[1], lit)?
                };
                let shifted = match op {
                    767 => value << (a & 63),
                    768 => value >> (a & 63),
                    _ => ((value as i64) >> (a & 63)) as u64,
                };
                out[i] = shifted as u32;
                self.v[d + 1][i] = (shifted >> 32) as u32;
                self.vp[d + 1][i] = Precision::Exact;
            } else if op == 257 {
                tags[i] = inputs[bit as usize];
                out[i] = if bit == 0 { a } else { b }
            } else {
                let half_result = matches!(op,306..=314|394|468..=481|843|849|852|855);
                let omod = if self.mode.modifiers(half_result) {
                    ext
                } else {
                    0
                };
                let mut value = alu(op, a, b, c, i, ctrl, omod)?;
                if half_result {
                    value = self.mode.adjust(value, true, true, false, &mut inexact);
                    let shift = 16 * (ctrl >> 14 & 1);
                    tags[i] = previous;
                    tags[i].set_half((shift / 16) as usize, inexact);
                    out[i] = (out[i] & !(65535 << shift)) | (value & 65535) << shift;
                } else {
                    if op == 385 {
                        tags[i] = xt[i];
                    } else if matches!(op, 283..=285 | 330) {
                        tags[i] = sign_payload(op, a, b, inputs);
                    } else if op == 303 {
                        for part in 0..2 {
                            let mut dirty = inputs[part] == Precision::F32
                                || f32::from_bits([x[i], y[i]][part]).is_subnormal();
                            let shift = part * 16;
                            let bits = self.mode.adjust(
                                value >> shift & 65535,
                                true,
                                true,
                                false,
                                &mut dirty,
                            );
                            value = value & !(65535 << shift) | bits << shift;
                            tags[i].set_half(part, dirty);
                        }
                    } else if float_inputs != 0 && !matches!(op, 391 | 392) {
                        value = self.mode.adjust(value, false, true, forced, &mut inexact);
                        tags[i] = Precision::single(inexact);
                    }
                    out[i] = value
                }
            }
            if let Some(info) = sdwa.filter(|_| op >= 256) {
                tags[i] = Precision::Exact;
                let (shift, n) = select(info >> 8)?;
                let value = out[i] & mask(n);
                out[i] = match info >> 11 & 3 {
                    0 => value << shift,
                    1 => sext(value, n) << shift,
                    2 => (self.v[d][i] & !(mask(n) << shift)) | (value << shift),
                    _ => return unsupported("SDWA destination", info),
                };
            }
        }
        if !packed && op < 256 {
            if op & 16 != 0 {
                self.put64(EXEC, ballot)
            } else if self.width == 64 {
                self.put64(d, ballot)
            } else {
                self.sp[d] = Precision::Exact;
                self.s[d] = ballot as u32
            }
        } else {
            self.v[d] = out;
            self.vp[d] = tags;
            if carry {
                let dest = if e64 { (ctrl >> 8 & 127) as usize } else { VCC };
                if self.width == 64 {
                    self.put64(dest, ballot)
                } else if dest != 125 {
                    self.sp[dest] = Precision::Exact;
                    self.s[dest] = ballot as u32
                }
            }
        }
        Ok(())
    }
}

fn sign_payload(op: u32, a: u32, b: u32, inputs: [Precision; 3]) -> Precision {
    const SIGN: u32 = 0x8000_0000;
    const MAGNITUDE: u32 = !SIGN;
    let payload = match (op, a, b) {
        (283, MAGNITUDE, _) | (284 | 285, SIGN, _) | (330, MAGNITUDE, _) => inputs[1],
        (283, _, MAGNITUDE) | (284 | 285, _, SIGN) => inputs[0],
        (330, SIGN, _) => inputs[2],
        _ => Precision::Exact,
    };
    Precision::single(payload == Precision::F32)
}

fn trig(turns: f32, cosine: bool) -> f32 {
    if turns.is_infinite() {
        return f32::from_bits(0xffc0_0000);
    }
    if turns == 0.0 && !cosine {
        return turns;
    }
    let part = f64::from(turns).fract();
    let angle = part * std::f64::consts::TAU;
    match (cosine, part.abs()) {
        (false, 0.0 | 0.5) | (true, 0.25 | 0.75) => 0.0,
        (true, _) => angle.cos() as f32,
        (false, _) => angle.sin() as f32,
    }
}

fn alu(op: u32, a: u32, b: u32, c: u32, i: usize, ctrl: u32, ext: u32) -> R<u32> {
    let [x, y, z] = [a, b, c].map(f32::from_bits);
    let clamp = ctrl & 0x8000 != 0;
    let fp = |mut v: f32| {
        v = match ext >> 27 & 3 {
            1 => v * 2.,
            2 => v * 4.,
            3 => v * 0.5,
            _ => v,
        };
        if clamp {
            v = v.max(0.).min(1.)
        }
        v.to_bits()
    };
    let u24 = 0xffffff;
    let signed = |v| sext(v, 24) as i32 as i64;
    Ok(match op {
        259 => fp(x + y),
        260 => fp(x - y),
        261 => fp(y - x),
        262 | 320 => fp(if x == 0. || y == 0. {
            z
        } else {
            x.mul_add(y, z)
        }),
        263 => fp(if x == 0. || y == 0. { 0. } else { x * y }),
        264 => fp(x * y),
        265 => (signed(a) * signed(b)) as u32,
        266 => (signed(a) * signed(b) >> 32) as u32,
        267 => (a & u24).wrapping_mul(b & u24),
        268 => ((a & u24) as u64 * (b & u24) as u64 >> 32) as u32,
        271 => fp(x.min(y)),
        272 => fp(x.max(y)),
        273 => (a as i32).min(b as i32) as u32,
        274 => (a as i32).max(b as i32) as u32,
        275 => a.min(b),
        276 => a.max(b),
        278 => b >> (a & 31),
        280 => ((b as i32) >> (a & 31)) as u32,
        282 => b << (a & 31),
        283 => a & b,
        284 => a | b,
        285 => a ^ b,
        286 => !(a ^ b),
        287..=289 | 321 => fp(x * y + z),
        293 => {
            if clamp {
                a.saturating_add(b)
            } else {
                a.wrapping_add(b)
            }
        }
        294 => {
            if clamp {
                a.saturating_sub(b)
            } else {
                a.wrapping_sub(b)
            }
        }
        295 => {
            if clamp {
                b.saturating_sub(a)
            } else {
                b.wrapping_sub(a)
            }
        }
        299..=301 | 331 => fp(x.mul_add(y, z)),
        303 => {
            let trunc = |v: f32| {
                let h = to_half(v);
                if half(h).abs() > v.abs() { h - 1 } else { h }
            };
            trunc(x) | trunc(y) << 16
        }
        306..=314 | 468..=472 | 479..=481 | 843 | 849 | 852 | 855 => {
            let [x, y, z] = [a, b, c].map(half);
            let f = match op {
                306 => x + y,
                307 => x - y,
                308 => y - x,
                309 => x * y,
                310..=312 | 843 => x.mul_add(y, z),
                313 => x.max(y),
                314 => x.min(y),
                468 => x.recip(),
                469 => x.sqrt(),
                470 => x.sqrt().recip(),
                471 => x.log2(),
                472 => x.exp2(),
                479 => {
                    let f = x - x.floor();
                    if to_half(f) == 0x3c00 {
                        half(0x3bff)
                    } else {
                        f
                    }
                }
                480 | 481 => trig(x, op == 481),
                849 => x.min(y).min(z),
                852 => x.max(y).max(z),
                _ => median(x, y, z),
            };
            to_half(f32::from_bits(fp(f)))
        }
        322 => (signed(a) * signed(b) as i64 + c as i64) as u32,
        323 => (a & u24).wrapping_mul(b & u24).wrapping_add(c),
        328 | 329 => {
            let n = (c & 31).min(32 - (b & 31));
            if n == 0 {
                0
            } else if op == 328 {
                a >> (b & 31) & mask(n)
            } else {
                sext(a >> (b & 31), n)
            }
        }
        330 => (a & b) | (!a & c),
        334 => (pair(b, a) >> (c & 31)) as u32,
        335 => (pair(b, a) >> (8 * (c & 3))) as u32,
        337 => fp(x.min(y).min(z)),
        340 => fp(x.max(y).max(z)),
        343 => fp(median(x, y, z)),
        338 | 339 | 341 | 342 | 344 | 345 => {
            let sign = if op % 3 == 2 { 0x80000000 } else { 0 };
            let mut s = [a ^ sign, b ^ sign, c ^ sign];
            s.sort_unstable();
            s[match op {
                338 | 339 => 0,
                341 | 342 => 2,
                _ => 1,
            }] ^ sign
        }
        346 | 347 | 348 | 349 => {
            let n = match op {
                348 => 16,
                349 => 32,
                _ => 8,
            };
            let sum = (0..32 / n)
                .map(|k| ((a >> (n * k)) & mask(n)).abs_diff(b >> (n * k) & mask(n)))
                .sum::<u32>();
            c.wrapping_add(if op == 347 { sum << 16 } else { sum })
        }
        361 => a.wrapping_mul(b),
        362 => (a as u64 * b as u64 >> 32) as u32,
        364 => (a as i32 as i64 * b as i32 as i64 >> 32) as u32,
        376 => a ^ b ^ c,
        385 => a,
        389 => fp(a as i32 as f32),
        390 => fp(a as f32),
        391 => x as u32,
        392 => x as i32 as u32,
        394 => to_half(f32::from_bits(fp(x))),
        395 => fp(half(a)),
        401..=404 => fp((a >> (8 * (op - 401)) & 255) as f32),
        416 => {
            let f = x - x.floor();
            fp(if f == 1. {
                f32::from_bits(0x3f7f_ffff)
            } else {
                f
            })
        }
        417 => fp(x.trunc()),
        418 => fp(x.ceil()),
        419 => fp(x.round_ties_even()),
        420 => fp(x.floor()),
        421 => fp(x.exp2()),
        423 => fp(x.log2()),
        426 | 427 => fp(x.recip()),
        430 => fp(x.sqrt().recip()),
        435 => fp(x.sqrt()),
        437 | 438 => fp(trig(x, op == 438)),
        439 => !a,
        440 => a.reverse_bits(),
        441 | 442 | 443 => {
            let v = if op == 443 && (a as i32) < 0 { !a } else { a };
            if v == 0 {
                u32::MAX
            } else if op == 442 {
                v.trailing_zeros()
            } else {
                v.leading_zeros()
            }
        }
        785 => (a & 65535) | (b << 16),
        836 => {
            let bytes = pair(b, a).to_le_bytes();
            u32::from_le_bytes(c.to_le_bytes().map(|s| match s {
                0..=7 => bytes[s as usize],
                8..=11 => (bytes[(s as usize - 8) * 2 + 1] as i8 >> 7) as u8,
                12 => 0,
                _ => 255,
            }))
        }
        837 => (a ^ b).wrapping_add(c),
        838 => (a << (b & 31)).wrapping_add(c),
        839 => a.wrapping_add(b) << (c & 31),
        867 => mask(a & 31) << (b & 31),
        868 => a.count_ones().wrapping_add(b),
        869 | 870 => b.wrapping_add(
            (a & mask((i as u32).saturating_sub(if op == 869 { 0 } else { 32 }))).count_ones(),
        ),
        877 => a.wrapping_add(b).wrapping_add(c),
        879 => a << (b & 31) | c,
        881 => a & b | c,
        882 => a | b | c,
        _ => return unsupported("VALU", op),
    })
}

fn median(a: f32, b: f32, c: f32) -> f32 {
    if a.is_nan() {
        b.min(c)
    } else if b.is_nan() || c.is_nan() {
        a.min(b).min(c)
    } else {
        a.min(b).max(a.max(b).min(c))
    }
}

fn packed_op(
    op: u32,
    src: [u32; 3],
    lo: u32,
    hi: u32,
    inputs: [Precision; 3],
    mode: FloatMode,
) -> R<(u32, Precision)> {
    let mut result = 0;
    let mut tag = Precision::Exact;
    for part in 0..2 {
        let select = if part == 0 {
            lo >> 11 & 7
        } else {
            hi >> 27 & 3 | (lo >> 12 & 4)
        };
        let neg = if part == 0 { hi >> 29 } else { lo >> 8 & 7 };
        let mut v = src;
        let mut inexact = false;
        for (i, x) in v.iter_mut().enumerate() {
            *x = (*x >> (16 * (select >> i & 1))) & 65535;
            if op >= 14 && (i < 2 || op == 14) {
                inexact |= inputs[i].half((select as usize >> i) & 1);
                *x = mode.adjust(*x, true, false, false, &mut inexact);
            }
            if neg >> i & 1 != 0 {
                *x = if op >= 14 {
                    *x ^ 32768
                } else {
                    x.wrapping_neg() & 65535
                }
            }
        }
        let [a, b, c] = v;
        let clamp = lo & 0x8000 != 0;
        let value = match op {
            0..=13 => {
                let signed = matches!(op, 0 | 2 | 3 | 6..=8);
                let [a, b, c] = v.map(|x| if signed { x as i16 as i64 } else { x as i64 });
                let r = match op {
                    0 | 9 => a * b + c,
                    1 => a * b,
                    2 | 10 => a + b,
                    3 | 11 => a - b,
                    4 => b << (a & 15),
                    5 | 6 => b >> (a & 15),
                    7 | 12 => a.max(b),
                    _ => a.min(b),
                };
                if !clamp {
                    r as u32
                } else if signed {
                    r.clamp(-32768, 32767) as u32
                } else {
                    r.clamp(0, 65535) as u32
                }
            }
            14..=18 => {
                let [x, y, z] = [a, b, c].map(half);
                let f = match op {
                    14 => x.mul_add(y, z),
                    15 => x + y,
                    16 => x * y,
                    17 => x.min(y),
                    _ => x.max(y),
                };
                let value = mode.adjust(
                    to_half(if clamp { f.max(0.).min(1.) } else { f }),
                    true,
                    true,
                    false,
                    &mut inexact,
                );
                tag.set_half(part, inexact);
                value
            }
            _ => return unsupported("VOP3P", op),
        };
        result |= (value & 65535) << (16 * part);
    }
    Ok((result, tag))
}
