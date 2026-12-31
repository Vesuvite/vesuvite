use super::*;

fn atomic(op: u32, old: u32, x: u32, y: u32) -> R<u32> {
    Ok(match op {
        48 => x,
        49 => {
            if old == y {
                x
            } else {
                old
            }
        }
        50 => old.wrapping_add(x),
        51 => old.wrapping_sub(x),
        53 => (old as i32).min(x as i32) as u32,
        54 => old.min(x),
        55 => (old as i32).max(x as i32) as u32,
        56 => old.max(x),
        57 => old & x,
        58 => old | x,
        59 => old ^ x,
        60 => {
            if old >= x {
                0
            } else {
                old + 1
            }
        }
        61 => {
            if old == 0 || old > x {
                x
            } else {
                old - 1
            }
        }
        _ => return unsupported("atomic", op),
    })
}

fn shape(op: u32) -> R<(usize, usize)> {
    Ok(match op {
        8 | 9 | 24 => (1, 1),
        10 | 11 | 26 => (2, 1),
        12 | 28 | 48..=51 | 53..=61 => (4, 1),
        13 | 29 => (4, 2),
        14 | 30 => (4, 4),
        15 | 31 => (4, 3),
        _ => return unsupported("VMEM", op),
    })
}

impl Wave {
    pub(super) fn smem(&mut self, m: &Memory, a: u32, b: u32) -> R<()> {
        let op = a >> 18 & 255;
        let dst = (a >> 6 & 127) as usize;
        let src = (a & 63) as usize * 2;
        if !matches!(op,0..=4|8..=12) {
            return unsupported("SMEM", op);
        }
        let so = self.src(b >> 25, None)? as u64;
        let buf = op >= 8;
        let mut addr = self.get64(src);
        let offset = if buf {
            addr &= 0xffff_ffff_ffff;
            u64::from(b & 0x1f_ffff)
        } else {
            sext(b, 21) as i32 as u64
        };
        let limit = if buf {
            u64::from(self.s[src + 2]) * u64::from((self.s[src + 1] >> 16 & 0x3fff).max(1))
        } else {
            u64::MAX
        };
        for i in 0..(1usize << (op & 7)) {
            let at = so.wrapping_add(offset).wrapping_add(4 * i as u64);
            let ptr = addr.wrapping_add(at) & !3;
            let valid = !buf || (at & !3) < limit;
            self.sp[dst + i] = if valid {
                m.tag(ptr, 4)
            } else {
                Precision::Exact
            };
            self.s[dst + i] = if !valid { 0 } else { m.read(ptr, 4)? };
        }
        Ok(())
    }

    pub(super) fn flat(&mut self, m: &mut Memory, a: u32, b: u32) -> R<()> {
        let seg = a >> 14 & 3;
        if !matches!(seg, 0 | 2) || a & 0x2000 != 0 {
            return unsupported("FLAT segment/LDS", a);
        }
        let op = a >> 18 & 127;
        let reg = (b >> 16 & 127) as usize;
        let va = (b & 255) as usize;
        let data = (b >> 8 & 255) as usize;
        let dst = (b >> 24) as usize;
        let off = if seg == 2 {
            sext(a, 12) as i32 as u64
        } else {
            u64::from(a & 0x7ff)
        };
        let (bytes, n) = shape(op)?;
        for i in 0..self.width {
            if self.exec() >> i & 1 == 0 {
                continue;
            }
            let addr = if seg == 0 || reg == 125 || reg == 127 {
                pair(self.v[va][i], self.v[va + 1][i])
            } else {
                self.get64(reg).wrapping_add(self.v[va][i] as u64)
            };
            for j in 0..n {
                let at = addr.wrapping_add(off).wrapping_add(4 * j as u64);
                self.transfer(
                    m,
                    i,
                    op,
                    at,
                    data + j,
                    dst + j,
                    bytes,
                    true,
                    a & 0x10000 != 0,
                )?;
            }
        }
        Ok(())
    }

    fn transfer(
        &mut self,
        m: &mut Memory,
        i: usize,
        op: u32,
        at: u64,
        data: usize,
        dst: usize,
        bytes: usize,
        valid: bool,
        glc: bool,
    ) -> R<()> {
        if (24..=31).contains(&op) {
            if valid {
                m.store(at, bytes, self.v[data][i], self.vp[data][i])?
            }
        } else {
            let old = if valid { m.read(at, bytes)? } else { 0 };
            if op >= 48 {
                let y = if op == 49 { self.v[data + 1][i] } else { 0 };
                let result = atomic(op, old, self.v[data][i], y)?;
                if valid {
                    m.write(at, 4, result)?
                }
                if glc {
                    self.vp[dst][i] = Precision::Exact;
                    self.v[dst][i] = old
                }
            } else {
                self.vp[dst][i] = if valid {
                    m.tag(at, bytes)
                } else {
                    Precision::Exact
                };
                self.v[dst][i] = if op == 9 || op == 11 {
                    sext(old, bytes as u32 * 8)
                } else {
                    old
                };
            }
        }
        Ok(())
    }

    pub(super) fn buffer(&mut self, m: &mut Memory, a: u32, b: u32) -> R<()> {
        let typed = a >> 26 == 0x3a;
        let raw = if typed { a >> 16 & 7 } else { a >> 18 & 255 };
        let d16 = if typed {
            b & (1 << 21) != 0
        } else {
            matches!(raw, 128..=135)
        };
        let op = if d16 { raw & 7 } else { raw };
        if b & (1 << 23) != 0 || !typed && a & (1 << 16) != 0 {
            return unsupported("buffer TFE/LDS", op);
        }
        let reg = (b >> 16 & 31) as usize * 4;
        let va = (b & 255) as usize;
        let data = (b >> 8 & 255) as usize;
        let desc = &self.s[reg..reg + 4];
        let addr = self.get64(reg) & 0xffff_ffff_ffff;
        let stride = u64::from(desc[1] >> 16 & 0x3fff);
        let limit = u64::from(desc[2]);
        let flags = desc[3];
        let mode = flags >> 28 & 3;
        if desc[1] >> 30 != 0 || flags >> 30 != 0 {
            return unsupported("swizzled/non-buffer descriptor", flags);
        }
        let so = self.src(b >> 24, None)? as u64;
        let idx = a & 0x2000 != 0;
        let offen = a & 0x1000 != 0;
        let fmt = if typed {
            a >> 19 & 127
        } else {
            flags >> 12 & 127
        };
        let (bytes, n) = if op < 8 {
            (4, 1 + (op & 3) as usize)
        } else {
            shape(op)?
        };
        for i in 0..self.width {
            if self.exec() >> i & 1 == 0 {
                continue;
            }
            let mut index = if idx { self.v[va][i] as u64 } else { 0 };
            if flags & (1 << 23) != 0 {
                index += i as u64
            }
            let field = u64::from(a & 4095)
                + if offen {
                    self.v[va + idx as usize][i] as u64
                } else {
                    0
                };
            let at = addr + so + index * stride + field;
            let fits = |pos: u64, size: usize| match mode {
                0 => index < limit && field + pos < stride,
                1 => index < limit,
                2 => limit != 0,
                _ => so + field + pos + size as u64 <= limit,
            };
            if op < 8 {
                if flags == 0 && addr == 0 && limit == 0 {
                    if op < 4 {
                        for j in 0..if d16 { n.div_ceil(2) } else { n } {
                            self.vp[data + j][i] = Precision::Exact;
                            self.v[data + j][i] = 0
                        }
                    }
                    continue;
                }
                let (width, channels) = match fmt {
                    20..=22 => (4, 1),
                    62..=64 => (4, 2),
                    72..=74 => (4, 3),
                    75..=77 => (4, 4),
                    56..=61 => (1, 4),
                    65..=71 => (2, 4),
                    23..=29 => (2, 2),
                    7..=13 => (2, 1),
                    _ => return unsupported("buffer format", fmt),
                };
                let valid = fits(0, width * channels);
                for j in 0..n {
                    let component = if typed {
                        4 + j
                    } else {
                        (flags as usize >> (j * 3)) & 7
                    };
                    let float = matches!(fmt, 13 | 22 | 29 | 56 | 57 | 64 | 65 | 66 | 71 | 74 | 77);
                    let one = if float { 1f32.to_bits() } else { 1 };
                    if op < 4 {
                        let tag = if valid
                            && float
                            && !matches!(fmt, 56 | 57 | 65 | 66)
                            && (4..4 + channels).contains(&component)
                        {
                            let stored = m.tag(at + ((component - 4) * width) as u64, width);
                            Precision::single(if width == 2 {
                                stored.half(0)
                            } else {
                                stored == Precision::F32
                            })
                        } else {
                            Precision::Exact
                        };
                        let value = if component == 1 {
                            one
                        } else if !valid || component == 0 {
                            0
                        } else if component < 4 {
                            return unsupported("channel select", component as u32);
                        } else if component - 4 >= channels {
                            if !typed && component == 7 { one } else { 0 }
                        } else {
                            unpack(
                                fmt,
                                m.read(at + ((component - 4) * width) as u64, width)?,
                                width,
                            )?
                        };
                        if d16 {
                            let bits = if float {
                                to_half(f32::from_bits(value))
                            } else {
                                value & 65535
                            };
                            let prec = &mut self.vp[data + j / 2][i];
                            if j % 2 == 0 {
                                *prec = Precision::Exact;
                            }
                            prec.set_half(j % 2, tag != Precision::Exact);
                            let dst = &mut self.v[data + j / 2][i];
                            if j % 2 == 0 {
                                *dst = bits
                            } else {
                                *dst |= bits << 16
                            }
                        } else {
                            self.vp[data + j][i] = tag;
                            self.v[data + j][i] = value
                        }
                    } else if valid && j < channels {
                        let value = if d16 {
                            let bits = self.v[data + j / 2][i] >> (16 * (j % 2)) & 65535;
                            if float {
                                half(bits).to_bits()
                            } else if matches!(fmt, 12 | 21 | 28 | 61 | 63 | 70 | 73 | 76) {
                                sext(bits, 16)
                            } else {
                                bits
                            }
                        } else {
                            self.v[data + j][i]
                        };
                        let inexact = if d16 {
                            self.vp[data + j / 2][i].half(j % 2)
                        } else {
                            self.vp[data + j][i] == Precision::F32
                        };
                        let ieee = float && !matches!(fmt, 56 | 57 | 65 | 66) && inexact;
                        m.store(
                            at + (j * width) as u64,
                            width,
                            pack(fmt, value, width)?,
                            if width == 2 {
                                Precision::low_half(ieee)
                            } else {
                                Precision::single(ieee)
                            },
                        )?;
                    }
                }
            } else {
                let at = if bytes == 4 { at & !3 } else { at };
                for j in 0..n {
                    let pos = (4 * j) as u64;
                    self.transfer(
                        m,
                        i,
                        op,
                        at + pos,
                        data + j,
                        data + j,
                        bytes,
                        fits(pos, bytes),
                        a & 0x4000 != 0,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn ds(&mut self, m: &mut Memory, a: u32, b: u32) -> R<()> {
        if a & (1 << 17) != 0 {
            return unsupported("GDS", a);
        }
        let op = a >> 18 & 255;
        let offset = (a & 65535) as usize;
        let [addr, d0, d1, dst] = b.to_le_bytes().map(usize::from);
        let exec = self.exec();
        if op == 20 {
            return Ok(());
        }
        if matches!(op, 53 | 178 | 179) {
            let source = if op == 53 { addr } else { d0 };
            let src = self.v[source];
            let mut tags = [Precision::Exact; 64];
            let mut out = [0; 64];
            for i in 0..self.width {
                if exec >> i & 1 == 0 {
                    continue;
                }
                let j = if op == 53 {
                    if offset & 0x8000 != 0 {
                        (i & !3) | (offset >> (2 * (i & 3)) & 3)
                    } else {
                        (i & 32) | ((((i & offset) | (offset >> 5)) ^ (offset >> 10)) & 31)
                    }
                } else {
                    (i & 32) | (((self.v[addr][i] as usize + offset) >> 2) & 31)
                };
                if op == 178 {
                    tags[j] = self.vp[source][i];
                    out[j] = src[i]
                } else if exec >> j & 1 != 0 {
                    tags[i] = self.vp[source][j];
                    out[i] = src[j]
                }
            }
            for i in 0..self.width {
                if exec >> i & 1 != 0 {
                    self.vp[dst][i] = tags[i];
                    self.v[dst][i] = out[i]
                }
            }
            return Ok(());
        }
        for i in 0..self.width {
            if exec >> i & 1 == 0 {
                continue;
            }
            let base = self.v[addr][i] as usize;
            let dual = matches!(op, 14 | 15 | 55 | 56 | 78 | 79 | 119 | 120);
            let words = match op {
                77..=79 | 118..=120 => 2,
                222 | 254 => 3,
                223 | 255 => 4,
                _ => 1,
            };
            let bytes = match op {
                30 | 57 | 58 => 1,
                31 | 59 | 60 => 2,
                _ => 4,
            };
            for k in 0..if dual { 2 } else { 1 } {
                let disp = if dual {
                    ((offset >> (8 * k)) & 255)
                        * 4
                        * words
                        * if matches!(op, 15 | 56 | 79 | 120) {
                            64
                        } else {
                            1
                        }
                } else {
                    offset
                };
                let start = (base as u32).wrapping_add(disp as u32);
                for j in 0..words {
                    let Some(at_u32) = start.checked_add((4 * j) as u32) else {
                        return Err(Fault::Unmapped(u64::from(start) + (4 * j) as u64));
                    };
                    let at = at_u32 as usize;
                    let Some(slot) = m.lds.get_mut(at..at + bytes) else {
                        return Err(Fault::Unmapped(at as u64));
                    };
                    let mut raw = [0u8; 4];
                    raw[..bytes].copy_from_slice(slot);
                    let old = u32::from_le_bytes(raw);
                    if matches!(op,54..=60|118..=120|254|255) {
                        self.vp[dst + k * words + j][i] = Precision::load(&m.lp, at, bytes);
                        self.v[dst + k * words + j][i] = if op == 57 || op == 59 {
                            sext(old, bytes as u32 * 8)
                        } else {
                            old
                        };
                        continue;
                    }
                    let x = self.v[if k == 0 { d0 } else { d1 } + j][i];
                    let y = self.v[d1][i];
                    let new = match op {
                        13..=15 | 30 | 31 | 45 | 77..=79 | 222 | 223 => x,
                        0 | 32 => old.wrapping_add(x),
                        1 | 33 => old.wrapping_sub(x),
                        2 | 34 => x.wrapping_sub(old),
                        3 | 35 => atomic(60, old, x, y)?,
                        4 | 36 => atomic(61, old, x, y)?,
                        5 | 37 => atomic(53, old, x, y)?,
                        6 | 38 => atomic(55, old, x, y)?,
                        7 | 39 => old.min(x),
                        8 | 40 => old.max(x),
                        9 | 41 => old & x,
                        10 | 42 => old | x,
                        11 | 43 => old ^ x,
                        12 | 44 => (old & !x) | y,
                        16 | 48 => {
                            if old == x {
                                y
                            } else {
                                old
                            }
                        }
                        _ => return unsupported("DS", op),
                    };
                    if (32..=48).contains(&op) {
                        self.vp[dst][i] = Precision::Exact;
                        self.v[dst][i] = old
                    }
                    let tag = if matches!(op,13..=15|31|77..=79|222|223) {
                        self.vp[if k == 0 { d0 } else { d1 } + j][i]
                    } else {
                        Precision::Exact
                    };
                    tag.store(&mut m.lp, at, bytes);
                    slot.copy_from_slice(&new.to_le_bytes()[..bytes]);
                }
            }
        }
        Ok(())
    }
}

fn unpack(fmt: u32, x: u32, width: usize) -> R<u32> {
    let bits = width as u32 * 8;
    Ok(match fmt {
        13 | 29 | 71 => half(x).to_bits(),
        7 | 23 | 56 | 65 => (x as f32 / mask(bits) as f32).to_bits(),
        8 | 24 | 57 | 66 => (sext(x, bits) as i32 as f32 / mask(bits - 1) as f32)
            .max(-1.)
            .to_bits(),
        11 | 27 | 60 | 69 => x,
        12 | 28 | 61 | 70 => sext(x, bits),
        _ if width == 4 => x,
        _ => return unsupported("load format", fmt),
    })
}

fn pack(fmt: u32, x: u32, width: usize) -> R<u32> {
    let bits = width as u32 * 8;
    let v = f32::from_bits(x);
    Ok(match fmt {
        13 | 29 | 71 => to_half(v),
        7 | 23 | 56 | 65 => (v.clamp(0., 1.) * mask(bits) as f32).round_ties_even() as u32,
        8 | 24 | 57 | 66 => {
            (v.clamp(-1., 1.) * mask(bits - 1) as f32).round_ties_even() as i32 as u32
        }
        11 | 27 | 60 | 69 => x.min(mask(bits)),
        12 | 28 | 61 | 70 => (x as i32).clamp(-(1 << (bits - 1)), mask(bits - 1) as i32) as u32,
        _ if width == 4 => x,
        _ => return unsupported("store format", fmt),
    })
}
