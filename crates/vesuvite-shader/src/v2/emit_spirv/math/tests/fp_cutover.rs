use super::super::super::helpers::GLSL_N_CLAMP;
use super::build::Build;
use super::*;

#[derive(Clone, Debug)]
enum Val {
    S(u64),
    V(Vec<u64>),
}

#[derive(Clone, Copy, Debug)]
enum TyInfo {
    Bool,
    Int(u32),
    Float(u32),
    Vec(u32, u32),
}

struct SpvEval {
    insts: Vec<(u16, Vec<u32>)>,
    types: HashMap<u32, TyInfo>,
    /// The type of each result.
    of: HashMap<u32, u32>,
    consts: HashMap<u32, Val>,
    funcs: HashMap<u32, usize>,
    entry: u32,
    ftz32: bool,
    /// Merge clamps and flush as the 4090 does (driver 620.85.2, measured).
    nvidia: bool,
}

pub(super) fn half_to_f32_bits(h: u16) -> u32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            sign | ((mant as f32) * f32::from_bits((127 - 24) << 23)).to_bits()
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    }
}

pub(super) fn f32_to_half_rne(b: u32) -> u16 {
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = (b >> 23) & 0xff;
    let mant = b & 0x007f_ffff;
    if exp == 0xff {
        return if mant != 0 { sign | 0x7e00 | ((mant >> 13) as u16) } else { sign | 0x7c00 };
    }
    if exp >= 143 {
        return sign | 0x7c00;
    }
    if exp < 113 {
        let a = f32::from_bits(b & 0x7fff_ffff);
        let dm = (a * 16_777_216.0f32).round_ties_even() as u16;
        return sign | dm;
    }
    let base = sign | (((exp - 112) as u16) << 10) | ((mant >> 13) as u16);
    let rem = mant & 0x1fff;
    let up = u16::from(rem > 0x1000 || (rem == 0x1000 && ((mant >> 13) & 1) != 0));
    base.wrapping_add(up)
}

fn mask_bits(v: u64, bits: u32) -> u64 {
    if bits >= 64 { v } else { v & ((1u64 << bits) - 1) }
}

fn ftz32_word(w: u32) -> u32 {
    if w & 0x7f80_0000 == 0 { w & 0x8000_0000 } else { w }
}

impl SpvEval {
    fn parse(words: &[u32]) -> Self {
        let all = insts(&words[5..]);
        let mut types = HashMap::new();
        let mut consts = HashMap::new();
        let mut funcs = HashMap::new();
        let mut entry = 0;
        let mut ftz32 = false;
        for (i, (o, a)) in all.iter().enumerate() {
            match *o {
                op::ENTRY_POINT => entry = a[1],
                op::EXECUTION_MODE if a.len() >= 3 && a[1] == spv_mode::DENORM_FLUSH_TO_ZERO && a[2] == 32 => {
                    ftz32 = true;
                }
                op::TYPE_BOOL => {
                    types.insert(a[0], TyInfo::Bool);
                }
                op::TYPE_INT => {
                    types.insert(a[0], TyInfo::Int(a[1]));
                }
                op::TYPE_FLOAT => {
                    types.insert(a[0], TyInfo::Float(a[1]));
                }
                op::TYPE_VECTOR => {
                    types.insert(a[0], TyInfo::Vec(a[1], a[2]));
                }
                op::CONSTANT => {
                    let hi = a.get(3).map_or(0u64, |&h| u64::from(h) << 32);
                    consts.insert(a[1], Val::S(u64::from(a[2]) | hi));
                }
                op::CONSTANT_TRUE => {
                    consts.insert(a[1], Val::S(1));
                }
                op::CONSTANT_FALSE | op::CONSTANT_NULL => {
                    let v = match types.get(&a[0]) {
                        Some(&TyInfo::Vec(_, n)) => Val::V(vec![0; n as usize]),
                        _ => Val::S(0),
                    };
                    consts.insert(a[1], v);
                }
                op::CONSTANT_COMPOSITE => {
                    let elems = a[2..]
                        .iter()
                        .map(|id| match consts[id] {
                            Val::S(x) => x,
                            Val::V(_) => panic!("nested composite constant"),
                        })
                        .collect();
                    consts.insert(a[1], Val::V(elems));
                }
                op::FUNCTION => {
                    funcs.insert(a[1], i);
                }
                _ => {}
            }
        }
        let typed = all.iter().filter(|(_, a)| a.len() > 1 && types.contains_key(&a[0]));
        let of = typed.map(|(_, a)| (a[1], a[0])).collect();
        Self { insts: all, types, of, consts, funcs, entry, ftz32, nvidia: false }
    }

    /// `NMin` or `NMax`: a number wins over a NaN, -0 lies below +0, and the 4090 passes a denormal on.
    fn pick(&self, ty: u32, x: u64, y: u64, max: bool) -> u64 {
        let wide = |v| if self.width(ty) == 16 { half_to_f32_bits(v as u16) } else { v as u32 };
        let (a, b) = (f32::from_bits(wide(x)), f32::from_bits(wide(y)));
        let first = match () {
            () if a.is_nan() => false,
            () if b.is_nan() => true,
            () if a == b => a.is_sign_negative() != max,
            () => (a < b) != max,
        };
        let r = if first { x } else { y };
        if self.nvidia || self.width(ty) == 16 { r } else { self.out32(self.fl32(r)) }
    }

    fn saturate(&self, ty: u32, x: u64) -> u64 {
        let (zero, one) = (0, if self.width(ty) == 16 { 0x3c00 } else { u64::from(1.0f32.to_bits()) });
        let low = self.pick(ty, x, zero, true);
        if self.fl(ty, low) == 0.0 { zero } else { self.pick(ty, low, one, false) }
    }

    /// The other operand of `id` if that is an `f` with a constant holding `bits`; casts between do not matter to the driver.
    fn bounded(&self, mut id: u32, f: u32, bits: &[u64]) -> Option<u32> {
        let def = |id: u32| self.insts.iter().find(|(o, a)| matches!(*o, op::BITCAST | op::EXT_INST) && a[1] == id);
        while let Some((op::BITCAST, a)) = def(id) {
            id = a[2];
        }
        let (op::EXT_INST, a) = def(id)? else { return None };
        let is = |id: u32| matches!(self.consts.get(&id), Some(Val::S(v)) if bits.contains(v));
        (a[3] == f).then(|| [(a[4], a[5]), (a[5], a[4])].into_iter().find(|&(k, _)| is(k)).map(|(_, x)| x)).flatten()
    }

    /// The value the 4090 saturates in one step where `outer` bounds what `inner` bounded.
    fn merged(&self, id: u32) -> Option<u32> {
        let (zeros, ones) = ([0, 0x8000_0000, 0x8000], [u64::from(1.0f32.to_bits()), 0x3c00]);
        let last = |f, k: &[u64], g, l: &[u64]| self.bounded(id, f, k).and_then(|x| self.bounded(x, g, l));
        last(glsl::N_MAX, &zeros, glsl::N_MIN, &ones).or_else(|| last(glsl::N_MIN, &ones, glsl::N_MAX, &zeros))
    }

    /// A product merged with a saturate of two steps is not flushed.
    fn unflushed(&self, id: u32, env: &HashMap<u32, Val>) -> Option<u64> {
        let (_, a) = self.insts.iter().find(|(o, a)| *o == op::F_MUL && a[1] == id && self.width(a[0]) == 32)?;
        let [Val::S(x), Val::S(y)] = [&env[&a[2]], &env[&a[3]]] else { return None };
        Some(u64::from((f32::from_bits(*x as u32) * f32::from_bits(*y as u32)).to_bits()))
    }

    fn width(&self, ty: u32) -> u32 {
        match self.types.get(&ty) {
            Some(&TyInfo::Bool) => 1,
            Some(&TyInfo::Int(w) | &TyInfo::Float(w)) => w,
            _ => 32,
        }
    }

    fn fl32(&self, v: u64) -> f32 {
        let w = v as u32;
        f32::from_bits(if self.ftz32 { ftz32_word(w) } else { w })
    }

    fn out32(&self, f: f32) -> u64 {
        let w = f.to_bits();
        u64::from(if self.ftz32 { ftz32_word(w) } else { w })
    }

    fn fl(&self, ty: u32, v: u64) -> f32 {
        if self.width(ty) == 16 { f32::from_bits(half_to_f32_bits(v as u16)) } else { self.fl32(v) }
    }

    fn out(&self, ty: u32, f: f32) -> u64 {
        if self.width(ty) == 16 { u64::from(f32_to_half_rne(f.to_bits())) } else { self.out32(f) }
    }

    fn run_fn(&self, fid: u32, args: &[Val], mem: &mut HashMap<u64, u32>, depth: u32) -> Option<Val> {
        assert!(depth < 16, "helper call depth exceeded");
        let start = self.funcs[&fid];
        let mut labels = HashMap::new();
        let mut end = start;
        for (idx, (o, a)) in self.insts.iter().enumerate().skip(start + 1) {
            if *o == op::LABEL {
                labels.insert(a[0], idx);
            } else if *o == op::FUNCTION_END {
                end = idx;
                break;
            }
        }
        let mut env = self.consts.clone();
        let mut pc = start + 1;
        let mut arg_i = 0usize;
        while pc < end && self.insts[pc].0 == op::FUNCTION_PARAMETER {
            let pid = self.insts[pc].1[1];
            env.insert(pid, args[arg_i].clone());
            arg_i += 1;
            pc += 1;
        }
        let mut cur_label = 0u32;
        let mut prev_label = 0u32;
        let mut steps = 0usize;
        let sc = |env: &HashMap<u32, Val>, id: u32| -> u64 {
            match env.get(&id) {
                Some(&Val::S(v)) => v,
                other => panic!("expected scalar for %{id}, got {other:?}"),
            }
        };
        while pc < end {
            steps += 1;
            assert!(steps < 50_000, "evaluation step limit exceeded");
            let (o, a) = &self.insts[pc];
            match *o {
                op::LABEL => {
                    cur_label = a[0];
                    pc += 1;
                }
                op::SELECTION_MERGE | op::LOOP_MERGE => pc += 1,
                op::BRANCH => {
                    prev_label = cur_label;
                    pc = labels[&a[0]];
                }
                op::BRANCH_CONDITIONAL => {
                    prev_label = cur_label;
                    let tgt = if sc(&env, a[0]) != 0 { a[1] } else { a[2] };
                    pc = labels[&tgt];
                }
                op::PHI => {
                    let val = a[2..]
                        .chunks_exact(2)
                        .find(|c| c[1] == prev_label)
                        .map(|c| env[&c[0]].clone())
                        .unwrap_or_else(|| panic!("phi missing pred %{prev_label}"));
                    env.insert(a[1], val);
                    pc += 1;
                }
                op::RETURN => return None,
                op::RETURN_VALUE => return Some(env[&a[0]].clone()),
                op::STORE => {
                    let addr = sc(&env, a[0]);
                    let val = sc(&env, a[1]) as u32;
                    mem.insert(addr, val);
                    pc += 1;
                }
                op::LOAD => {
                    let addr = sc(&env, a[2]);
                    let word = *mem.get(&addr).unwrap_or(&0);
                    env.insert(a[1], Val::S(u64::from(word)));
                    pc += 1;
                }
                // A buffer's dword lies at the address its byte has, and a push word reads as memory nobody wrote: 0.
                op::ACCESS_CHAIN => {
                    env.insert(a[1], Val::S(4 * sc(&env, *a.last().unwrap())));
                    pc += 1;
                }
                op::ARRAY_LENGTH => {
                    env.insert(a[1], Val::S(1 << 20));
                    pc += 1;
                }
                op::CONVERT_U_TO_PTR | op::COPY_OBJECT => {
                    env.insert(a[1], env[&a[2]].clone());
                    pc += 1;
                }
                op::U_CONVERT => {
                    let w = self.width(a[0]);
                    env.insert(a[1], Val::S(mask_bits(sc(&env, a[2]), w)));
                    pc += 1;
                }
                op::BITCAST => {
                    let dst = self.types.get(&a[0]).copied();
                    let val = match (&env[&a[2]], dst) {
                        (&Val::S(w), Some(TyInfo::Vec(et, 2))) if self.width(et) == 16 => {
                            Val::V(vec![w & 0xffff, (w >> 16) & 0xffff])
                        }
                        (Val::V(v), Some(TyInfo::Int(32) | TyInfo::Float(32))) if v.len() == 2 => {
                            Val::S((v[0] & 0xffff) | ((v[1] & 0xffff) << 16))
                        }
                        (&Val::S(w), Some(TyInfo::Int(b) | TyInfo::Float(b))) => Val::S(mask_bits(w, b)),
                        (v, _) => v.clone(),
                    };
                    env.insert(a[1], val);
                    pc += 1;
                }
                op::COMPOSITE_CONSTRUCT => {
                    let elems = a[2..].iter().map(|&id| sc(&env, id)).collect();
                    env.insert(a[1], Val::V(elems));
                    pc += 1;
                }
                op::COMPOSITE_EXTRACT => {
                    let idx = a[3] as usize;
                    let Val::V(elems) = &env[&a[2]] else { panic!("extract on non-vector") };
                    env.insert(a[1], Val::S(elems[idx]));
                    pc += 1;
                }
                op::FUNCTION_CALL => {
                    let callee = a[2];
                    let call_args: Vec<Val> = a[3..].iter().map(|&id| env[&id].clone()).collect();
                    let ret = self.run_fn(callee, &call_args, mem, depth + 1).expect("void helper");
                    env.insert(a[1], ret);
                    pc += 1;
                }
                op::SELECT => {
                    let r = if sc(&env, a[2]) != 0 { env[&a[3]].clone() } else { env[&a[4]].clone() };
                    env.insert(a[1], r);
                    pc += 1;
                }
                op::BITWISE_AND => {
                    env.insert(a[1], Val::S(sc(&env, a[2]) & sc(&env, a[3])));
                    pc += 1;
                }
                op::BITWISE_OR => {
                    env.insert(a[1], Val::S(sc(&env, a[2]) | sc(&env, a[3])));
                    pc += 1;
                }
                op::BITWISE_XOR => {
                    env.insert(a[1], Val::S(sc(&env, a[2]) ^ sc(&env, a[3])));
                    pc += 1;
                }
                op::NOT => {
                    let w = self.width(a[0]);
                    env.insert(a[1], Val::S(mask_bits(!sc(&env, a[2]), w)));
                    pc += 1;
                }
                op::SHIFT_LEFT_LOGICAL => {
                    let w = self.width(a[0]);
                    env.insert(a[1], Val::S(mask_bits(sc(&env, a[2]) << (sc(&env, a[3]) as u32), w)));
                    pc += 1;
                }
                op::SHIFT_RIGHT_LOGICAL => {
                    env.insert(a[1], Val::S(sc(&env, a[2]) >> (sc(&env, a[3]) as u32)));
                    pc += 1;
                }
                op::I_ADD => {
                    let w = self.width(a[0]);
                    env.insert(a[1], Val::S(mask_bits(sc(&env, a[2]).wrapping_add(sc(&env, a[3])), w)));
                    pc += 1;
                }
                op::I_SUB => {
                    let w = self.width(a[0]);
                    env.insert(a[1], Val::S(mask_bits(sc(&env, a[2]).wrapping_sub(sc(&env, a[3])), w)));
                    pc += 1;
                }
                op::I_EQUAL => {
                    env.insert(a[1], Val::S(u64::from(sc(&env, a[2]) == sc(&env, a[3]))));
                    pc += 1;
                }
                op::I_NOT_EQUAL => {
                    env.insert(a[1], Val::S(u64::from(sc(&env, a[2]) != sc(&env, a[3]))));
                    pc += 1;
                }
                op::U_LESS_THAN => {
                    env.insert(a[1], Val::S(u64::from(sc(&env, a[2]) < sc(&env, a[3]))));
                    pc += 1;
                }
                op::U_LESS_THAN_EQUAL => {
                    env.insert(a[1], Val::S(u64::from(sc(&env, a[2]) <= sc(&env, a[3]))));
                    pc += 1;
                }
                op::U_GREATER_THAN => {
                    env.insert(a[1], Val::S(u64::from(sc(&env, a[2]) > sc(&env, a[3]))));
                    pc += 1;
                }
                op::U_GREATER_THAN_EQUAL => {
                    env.insert(a[1], Val::S(u64::from(sc(&env, a[2]) >= sc(&env, a[3]))));
                    pc += 1;
                }
                op::LOGICAL_AND => {
                    env.insert(a[1], Val::S(u64::from(sc(&env, a[2]) != 0 && sc(&env, a[3]) != 0)));
                    pc += 1;
                }
                op::LOGICAL_OR => {
                    env.insert(a[1], Val::S(u64::from(sc(&env, a[2]) != 0 || sc(&env, a[3]) != 0)));
                    pc += 1;
                }
                op::LOGICAL_NOT => {
                    env.insert(a[1], Val::S(u64::from(sc(&env, a[2]) == 0)));
                    pc += 1;
                }
                op::LOGICAL_EQUAL => {
                    env.insert(a[1], Val::S(u64::from((sc(&env, a[2]) != 0) == (sc(&env, a[3]) != 0))));
                    pc += 1;
                }
                op::CONVERT_U_TO_F => {
                    env.insert(a[1], Val::S(u64::from((sc(&env, a[2]) as u32 as f32).to_bits())));
                    pc += 1;
                }
                op::CONVERT_F_TO_U => {
                    env.insert(a[1], Val::S(u64::from(self.fl32(sc(&env, a[2])) as u32)));
                    pc += 1;
                }
                op::F_CONVERT => {
                    let dst_w = self.width(a[0]);
                    let r = if dst_w == 16 {
                        u64::from(f32_to_half_rne(sc(&env, a[2]) as u32))
                    } else {
                        u64::from(half_to_f32_bits(sc(&env, a[2]) as u16))
                    };
                    env.insert(a[1], Val::S(r));
                    pc += 1;
                }
                op::F_ADD | op::F_SUB | op::F_MUL | op::F_DIV => {
                    let (x, y) = (self.fl(a[0], sc(&env, a[2])), self.fl(a[0], sc(&env, a[3])));
                    let r = match *o {
                        op::F_ADD => x + y,
                        op::F_SUB => x - y,
                        op::F_MUL => x * y,
                        _ => x / y,
                    };
                    env.insert(a[1], Val::S(self.out(a[0], r)));
                    pc += 1;
                }
                op::F_NEGATE => {
                    env.insert(a[1], Val::S(u64::from((sc(&env, a[2]) as u32) ^ 0x8000_0000)));
                    pc += 1;
                }
                op::F_ORD_EQUAL
                | op::F_ORD_NOT_EQUAL
                | op::F_ORD_LESS_THAN
                | op::F_ORD_GREATER_THAN
                | op::F_ORD_LESS_THAN_EQUAL
                | op::F_ORD_GREATER_THAN_EQUAL
                | op::F_UNORD_EQUAL
                | op::F_UNORD_NOT_EQUAL
                | op::F_UNORD_LESS_THAN
                | op::F_UNORD_GREATER_THAN
                | op::F_UNORD_LESS_THAN_EQUAL
                | op::F_UNORD_GREATER_THAN_EQUAL => {
                    let ty = self.of[&a[2]];
                    let (x, y) = (self.fl(ty, sc(&env, a[2])), self.fl(ty, sc(&env, a[3])));
                    let ord = !x.is_nan() && !y.is_nan();
                    let ok = match *o {
                        op::F_ORD_EQUAL => ord && x == y,
                        op::F_ORD_NOT_EQUAL => ord && x != y,
                        op::F_ORD_LESS_THAN => ord && x < y,
                        op::F_ORD_GREATER_THAN => ord && x > y,
                        op::F_ORD_LESS_THAN_EQUAL => ord && x <= y,
                        op::F_ORD_GREATER_THAN_EQUAL => ord && x >= y,
                        op::F_UNORD_EQUAL => !ord || x == y,
                        op::F_UNORD_NOT_EQUAL => !ord || x != y,
                        op::F_UNORD_LESS_THAN => !ord || x < y,
                        op::F_UNORD_GREATER_THAN => !ord || x > y,
                        op::F_UNORD_LESS_THAN_EQUAL => !ord || x <= y,
                        _ => !ord || x >= y,
                    };
                    env.insert(a[1], Val::S(u64::from(ok)));
                    pc += 1;
                }
                op::IS_NAN => {
                    let w = sc(&env, a[2]) as u32;
                    env.insert(a[1], Val::S(u64::from(f32::from_bits(w).is_nan())));
                    pc += 1;
                }
                op::IS_INF => {
                    let w = sc(&env, a[2]) as u32;
                    env.insert(a[1], Val::S(u64::from(f32::from_bits(w).is_infinite())));
                    pc += 1;
                }
                op::EXT_INST => {
                    let merged = self.nvidia.then(|| self.merged(a[1])).flatten();
                    let r = match a[3] {
                        _ if let Some(x) = merged => self.saturate(a[0], self.unflushed(x, &env).unwrap_or_else(|| sc(&env, x))),
                        glsl::F_ABS => u64::from((sc(&env, a[4]) as u32) & 0x7fff_ffff),
                        glsl::ROUND_EVEN => self.out32(self.fl32(sc(&env, a[4])).round_ties_even()),
                        glsl::FLOOR => self.out32(self.fl32(sc(&env, a[4])).floor()),
                        glsl::SIN => self.out(a[0], self.fl(a[0], sc(&env, a[4])).sin()),
                        glsl::COS => self.out(a[0], self.fl(a[0], sc(&env, a[4])).cos()),
                        glsl::FMA => {
                            let (x, y, z) = (
                                self.fl32(sc(&env, a[4])),
                                self.fl32(sc(&env, a[5])),
                                self.fl32(sc(&env, a[6])),
                            );
                            self.out32(x.mul_add(y, z))
                        }
                        glsl::U_MIN => (sc(&env, a[4]) as u32).min(sc(&env, a[5]) as u32) as u64,
                        glsl::U_MAX => (sc(&env, a[4]) as u32).max(sc(&env, a[5]) as u32) as u64,
                        f @ (glsl::N_MIN | glsl::N_MAX) => self.pick(a[0], sc(&env, a[4]), sc(&env, a[5]), f == glsl::N_MAX),
                        GLSL_N_CLAMP => {
                            assert_eq!([a[5], a[6]].map(|k| self.fl(a[0], sc(&env, k))), [0.0, 1.0], "a clamp to 0..1");
                            self.saturate(a[0], sc(&env, a[4]))
                        }
                        other => panic!("unsupported GLSL.std.450 op {other}"),
                    };
                    env.insert(a[1], Val::S(r));
                    pc += 1;
                }
                other => panic!("unsupported SPIR-V opcode {other}"),
            }
        }
        None
    }
}

pub(super) fn eval_spv(words: &[u32], inputs: &[u32]) -> u32 {
    run(SpvEval::parse(words), inputs)
}

/// [`eval_spv`] with the flushes and merged clamps of the 4090.
pub(super) fn eval_spv_nvidia(words: &[u32], inputs: &[u32]) -> u32 {
    run(SpvEval { ftz32: true, nvidia: true, ..SpvEval::parse(words) }, inputs)
}

fn run(ev: SpvEval, inputs: &[u32]) -> u32 {
    let mut mem = HashMap::new();
    for (i, &w) in inputs.iter().enumerate() {
        mem.insert(0x1000 + 4 * i as u64, w);
    }
    ev.run_fn(ev.entry, &[], &mut mem, 0);
    *mem.get(&0x2000).expect("shader did not store result at 0x2000")
}

fn build_f16_fma(scale: Scale) -> Module {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let a = load_f16(&mut b, 0x1000);
    let c = load_f16(&mut b, 0x1004);
    let d = load_f16(&mut b, 0x1008);
    let mut m = mode(false, false);
    m.precision = Precision::Half;
    m.scale = scale;
    let r = b.value(0, Ty::F16, Op::Fp(FpOp::Fma, Args::new(&[a, c, d]), m));
    store_f16(&mut b, 0x2000, r);
    b.m.verify().unwrap();
    b.m
}

fn build_f32_add(scale: Scale, flush_in: bool, flush_out: bool) -> Module {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let a = load_f32(&mut b, 0x1000);
    let c = load_f32(&mut b, 0x1004);
    let mut m = mode(flush_in, flush_out);
    m.scale = scale;
    let r = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[a, c]), m));
    store_f32(&mut b, 0x2000, r);
    b.m.verify().unwrap();
    b.m
}

#[test]
fn b2a_exact_f16_fma_double_rounding_boundaries_end_to_end() {
    let cases = [
        ("boundary #1 (0x27fe, 0x2401, 0x3c01)", [0x27feu32, 0x2401, 0x3c01], 0x3c01u32),
        ("boundary #2 (0x27fe, 0xa401, 0x3c01)", [0x27feu32, 0xa401, 0x3c01], 0x3c01u32),
    ];
    for native_half in [false, true] {
        for disable_opt in [false, true] {
            let words = compile_module(
                build_f16_fma(Scale::One),
                EmitCfg {
                    fp32: EntryFp32Mode::Preserve,
                    float: FloatContract::Exact,
                    native_half,
                    radv: false,
                    disable_opt,
                },
            )
            .unwrap();
            assert!(!has_float64(&words), "native_half={native_half} disable_opt={disable_opt}: Float64 emitted");
            for (name, inputs, want) in cases {
                let got = eval_spv(&words, &inputs) & 0xffff;
                assert_eq!(
                    got, want,
                    "{name} native_half={native_half} disable_opt={disable_opt}: got {got:#06x}, want {want:#06x}"
                );
            }
        }
    }
}

#[test]
fn b2a_non_default_scale_omod_f16_fma_and_f32_end_to_end() {
    for (scale, inputs, want) in [
        (Scale::Two, [0x27feu32, 0x2401, 0x3c01], 0x4001u32),
        (Scale::Half, [0x27feu32, 0x2401, 0x3c01], 0x3801u32),
        (Scale::Two, [0x8000u32, 0x3c00, 0x8000], 0x0000u32),
    ] {
        for native_half in [false, true] {
            for disable_opt in [false, true] {
                let words = compile_module(
                    build_f16_fma(scale),
                    EmitCfg {
                        fp32: EntryFp32Mode::Preserve,
                        float: FloatContract::Exact,
                        native_half,
                        radv: false,
                        disable_opt,
                    },
                )
                .unwrap();
                assert!(!has_float64(&words), "f16 {scale:?} native_half={native_half}: Float64 emitted");
                let got = eval_spv(&words, &inputs) & 0xffff;
                assert_eq!(
                    got, want,
                    "f16 FMA {scale:?} native_half={native_half} disable_opt={disable_opt}: got {got:#06x}, want {want:#06x}"
                );
            }
        }
    }

    for fp32 in [EntryFp32Mode::Preserve, EntryFp32Mode::FlushToZero] {
        let fl_in = fp32 == EntryFp32Mode::FlushToZero;
        for disable_opt in [false, true] {
            for (scale, flush_out, inputs, want) in [
                (Scale::Two, fl_in, [0x8000_0000u32, 0x8000_0000], 0x0000_0000u32),
                (Scale::Two, fl_in, [1.5f32.to_bits(), 0.5f32.to_bits()], 4.0f32.to_bits()),
                (Scale::Half, fl_in, [1.5f32.to_bits(), 0.5f32.to_bits()], 1.0f32.to_bits()),
                (Scale::Two, true, [0x8000_0001u32, 0x8000_0000], 0x0000_0000u32),
            ] {
                let words = compile_module(
                    build_f32_add(scale, fl_in, flush_out),
                    EmitCfg {
                        fp32,
                        float: FloatContract::Exact,
                        native_half: false,
                        radv: false,
                        disable_opt,
                    },
                )
                .unwrap();
                assert!(!has_float64(&words), "f32 {fp32:?} {scale:?}: Float64 emitted");
                let got = eval_spv(&words, &inputs);
                assert_eq!(
                    got, want,
                    "f32 Add {fp32:?} {scale:?} flush_out={flush_out} disable_opt={disable_opt}: got {got:#010x}, want {want:#010x}"
                );
            }
        }
    }
}

#[test]
fn fp_home_promoted_select_feeds_dpp_or_reduction_on_ps() {
    use super::super::super::super::ir::{HostOp, MaskOp, SysValue};
    let mut b = Build::ps(Width::W32);
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let xf = b.value(0, Ty::F32, Op::Bitcast(x));
    let fsum = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[xf, xf]), mode(false, false)));
    let usum = b.value(0, Ty::U32, Op::Bitcast(fsum));
    let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(0)])));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let base = b.value(0, Ty::U32, Op::Select { condition: bit, yes: usum, no: zero });
    // F32 user so fp_home promotes `base` to Select<F32> wrapped in Bitcast<U32>.
    let f_use = b.value(0, Ty::F32, Op::Bitcast(base));
    store_f32(&mut b, 0x2004, f_use);
    let mut acc = base;
    for ctrl in [
        DppCtrl::Quad(crate::v2::ir::QuadPerm([1, 0, 3, 2])),
        DppCtrl::Quad(crate::v2::ir::QuadPerm([2, 3, 0, 1])),
        DppCtrl::RowHalfMirror,
        DppCtrl::RowMirror,
    ] {
        let dpp = LaneOp::Dpp {
            ctrl,
            row_mask: 15,
            bank_mask: 15,
            bound_ctrl: true,
            fetch_inactive: true,
        };
        let moved = b.value(0, Ty::U32, Op::Lane(dpp, Args::new(&[acc, zero])));
        acc = b.value(0, Ty::U32, Op::Int(IntOp::Or, Args::new(&[acc, moved])));
    }
    store_u32(&mut b, 0x2000, acc);
    b.m.verify().unwrap();

    let mut target = build::caps(Width::W32, true);
    target.profile = SpirvProfile::new(true, false, true, false, false, true);
    let opts = build::options(target);
    b.m = crate::v2::records_fixture::on_records(b.m);
    let mut req = select(&b.m, &opts).unwrap().request();
    req.fp32_mode = EntryFp32Mode::Preserve;
    let plan = WavePlan::seal(CertifiedRoute::certify(b.m, opts, req).unwrap());
    let hm = &plan.host().module;
    let promoted = hm.values.iter().enumerate().find(|(_, v)| {
        v.ty == Ty::U32
            && matches!(v.op, Op::Bitcast(inner) if hm.values[inner.index()].ty == Ty::F32
                && matches!(hm.values[inner.index()].op, Op::Select { .. }))
    });
    let (promoted_id, _) = promoted.expect("fp_home should promote launch-gated Select<U32> to Bitcast(Select<F32>)");
    assert!(
        dependence::zero_where_unlaunched(hm, ValueId(promoted_id as u32)),
        "zero_where_unlaunched must peel same-width Bitcast over fp_home Select<F32>"
    );
    assert!(
        hm.values
            .iter()
            .any(|v| matches!(v.op, Op::Host(HostOp::SubgroupReduce { op: IntOp::Or, .. }))),
        "post-seal wave lowering must lower the fp_home-promoted Int(Or) chain to SubgroupReduce"
    );
    let enc = plan.emit(&Emitter).expect("Ps DPP Or reduction after fp_home must emit cleanly");
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.view().words, "vulkan1.3").unwrap();
    }
}

#[test]
fn fp_home_and_fp_lower_preserve_pinned_lane_read_in_w64_ps() {
    use super::super::super::super::ir::{HostOp, MaskOp, SysValue};
    let mut b = Build::ps(Width::W64);
    let u_in = load_u32(&mut b, 0x1000);
    let f_in = b.value(0, Ty::F32, Op::Bitcast(u_in));
    let f_add = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[f_in, f_in]), mode(true, true)));
    let u_add = b.value(0, Ty::U32, Op::Bitcast(f_add));
    let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(0)])));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let sel = b.value(0, Ty::U32, Op::Select { condition: bit, yes: u_add, no: zero });
    // F32 user triggers fp_home Select<F32> promotion; flush=true under Preserve triggers fp_lower HostOp::Ftz32.
    let f_sel = b.value(0, Ty::F32, Op::Bitcast(sel));
    let f_post = b.value(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[f_sel, f_sel]), mode(true, true)));
    let u_post = b.value(0, Ty::U32, Op::Bitcast(f_post));
    let lsb = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, Args::new(&[ValueId(0)])));
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[u_post, lsb])));
    let fc = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let out = b.value(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[read, fc])));
    store_u32(&mut b, 0x2000, out);
    b.m.verify().unwrap();

    let mut target = build::caps(Width::W32, true);
    target.profile = SpirvProfile::new(true, false, true, false, false, true);
    let opts = build::options(target);
    b.m = crate::v2::records_fixture::on_records(b.m);
    let mut req = select(&b.m, &opts).unwrap().request();
    req.fp32_mode = EntryFp32Mode::Preserve;
    let plan = WavePlan::seal(CertifiedRoute::certify(b.m, opts, req).unwrap());
    let hm = &plan.host().module;
    assert!(
        hm.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::Ftz32 { .. }))),
        "fp_lower should emit HostOp::Ftz32 under Preserve mode"
    );
    assert!(
        hm.values.iter().any(|v| v.ty == Ty::F32 && matches!(v.op, Op::Select { .. })),
        "fp_home should promote Select<U32> to Select<F32>"
    );
    let enc = plan.emit(&Emitter).expect("pinned lane read after fp_home + fp_lower must emit cleanly");
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.view().words, "vulkan1.3").unwrap();
    }
}

#[test]
fn nv_obs_ftz_pos_zero_sign_mod_and_native_trig_verify_emit_and_fail_closed() {
    use super::super::super::super::ir::{HostOp, NanPolicy};
    const CANON_F32: FpMode = FpMode {
        precision: Precision::Single,
        rounding: Rounding::NearestEven,
        nan: NanPolicy::Canonical,
        flush_input: false,
        flush_output: false,
        absolute: [false; 3],
        negate: [false; 3],
        negate_hi: [false; 3],
        scale: Scale::One,
        clamp: false,
        legacy: false,
        ieee: true,
        dx10_clamp: false,
    };
    let make_plan = |float: FloatContract| {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let x = load_f32(&mut b, 0x1000);
        let y = b.value(0, Ty::F32, Op::Fp(FpOp::Floor, Args::new(&[x]), CANON_F32));
        store_f32(&mut b, 0x2000, y);
        b.m.verify().unwrap();
        let mut target = build::caps(Width::W32, true);
        target.profile = SpirvProfile::new(true, false, true, false, false, true);
        let mut opts = build::options(target);
        opts.float = float;
        b.m = crate::v2::records_fixture::on_records(b.m);
        let mut req = select(&b.m, &opts).unwrap().request();
        req.fp32_mode = EntryFp32Mode::Preserve;
        WavePlan::seal(CertifiedRoute::certify(b.m, opts, req).unwrap())
    };
    let rewrite = |plan: WavePlan, make_op: fn(ValueId) -> Op| {
        plan.rewrite_host_for_test(|host| {
            let idx = host
                .module
                .values
                .iter()
                .position(|v| matches!(v.op, Op::Fp(FpOp::Floor, _, _)))
                .expect("placeholder Floor");
            let Op::Fp(FpOp::Floor, args, _) = host.module.values[idx].op else { unreachable!() };
            host.module.values[idx].op = make_op(args.as_slice()[0]);
        })
    };
    let cases: &[(&str, fn(ValueId) -> Op, &[(u32, u32)])] = &[
        (
            "ftz32_pos_zero",
            |x| Op::Host(HostOp::Ftz32 { value: x, inline: true, pos_zero: true, nonneg: false }),
            &[
                (0x8000_0000, 0x0000_0000),
                (0x8000_0001, 0x0000_0000),
                (0x0000_0001, 0x0000_0000),
                ((-1.5f32).to_bits(), (-1.5f32).to_bits()),
                (0x7fc0_0001, 0x7fc0_0001),
            ],
        ),
        (
            "ftz32_nonneg_signed",
            |x| Op::Host(HostOp::Ftz32 { value: x, inline: true, pos_zero: false, nonneg: true }),
            &[
                (0x8000_0000, 0x8000_0000),
                (0x0000_0000, 0x0000_0000),
                (0x0000_0001, 0x0000_0000),
                (0x007f_ffff, 0x0000_0000),
                (f32::MIN_POSITIVE.to_bits(), f32::MIN_POSITIVE.to_bits()),
                ((1.5f32).to_bits(), (1.5f32).to_bits()),
                (f32::INFINITY.to_bits(), f32::INFINITY.to_bits()),
                (0x7fc0_0001, 0x7fc0_0001),
            ],
        ),
        (
            "ftz32_nonneg_pos_zero",
            |x| Op::Host(HostOp::Ftz32 { value: x, inline: true, pos_zero: true, nonneg: true }),
            &[
                (0x8000_0000, 0x0000_0000),
                (0x0000_0001, 0x0000_0000),
                (f32::MIN_POSITIVE.to_bits(), f32::MIN_POSITIVE.to_bits()),
                (f32::INFINITY.to_bits(), f32::INFINITY.to_bits()),
                (0x7fc0_0001, 0x7fc0_0001),
            ],
        ),
        (
            "sign_mod_abs",
            |x| Op::Host(HostOp::FpSignMod { value: x, abs: true, neg: false }),
            &[((-1.5f32).to_bits(), (1.5f32).to_bits()), ((1.5f32).to_bits(), (1.5f32).to_bits())],
        ),
        (
            "sign_mod_neg",
            |x| Op::Host(HostOp::FpSignMod { value: x, abs: false, neg: true }),
            &[((-1.5f32).to_bits(), (1.5f32).to_bits()), ((1.5f32).to_bits(), (-1.5f32).to_bits())],
        ),
        (
            "sign_mod_abs_neg",
            |x| Op::Host(HostOp::FpSignMod { value: x, abs: true, neg: true }),
            &[((-1.5f32).to_bits(), (-1.5f32).to_bits()), ((1.5f32).to_bits(), (-1.5f32).to_bits())],
        ),
        (
            "native_sin",
            |x| Op::Fp(FpOp::Sin, Args::new(&[x]), CANON_F32),
            &[((0.5f32).to_bits(), (0.5f32).sin().to_bits())],
        ),
        (
            "native_cos",
            |x| Op::Fp(FpOp::Cos, Args::new(&[x]), CANON_F32),
            &[((0.5f32).to_bits(), (0.5f32).cos().to_bits())],
        ),
    ];
    for &(name, make_op, vectors) in cases {
        let nv_plan = rewrite(make_plan(FloatContract::NvObservation), make_op)
            .unwrap_or_else(|e| panic!("{name}: NvObservation verify failed: {e:?}"));
        let enc = nv_plan.emit(&Emitter).unwrap_or_else(|e| panic!("{name}: NvObservation emit failed: {e:?}"));
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.view().words, "vulkan1.3")
                .unwrap_or_else(|e| panic!("{name}: spirv-val failed: {e}"));
        }
        for &(inp, want) in vectors {
            assert_eq!(eval_spv(&enc.view().words, &[inp]), want, "{name} input={inp:#010x}");
        }
        assert!(
            rewrite(make_plan(FloatContract::Exact), make_op).is_err(),
            "{name}: Exact must fail closed in verify"
        );
    }

    let signed_plan = rewrite(
        make_plan(FloatContract::NvObservation),
        |x| Op::Host(HostOp::Ftz32 { value: x, inline: true, pos_zero: false, nonneg: false }),
    )
    .expect("ftz32_signed_nv verify");
    let signed_enc = signed_plan.emit(&Emitter).expect("ftz32_signed_nv emit");
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&signed_enc.view().words, "vulkan1.3")
            .expect("ftz32_signed_nv spirv-val");
    }
    for (inp, want) in [
        (0x8000_0001u32, 0x8000_0000u32),
        (0x807f_ffff, 0x8000_0000),
        (0x0000_0001, 0x0000_0000),
        (0x007f_ffff, 0x0000_0000),
        (0x8000_0000, 0x8000_0000),
        (0x0000_0000, 0x0000_0000),
        (f32::MIN_POSITIVE.to_bits(), f32::MIN_POSITIVE.to_bits()),
        ((-f32::MIN_POSITIVE).to_bits(), (-f32::MIN_POSITIVE).to_bits()),
        ((-1.5f32).to_bits(), (-1.5f32).to_bits()),
        (f32::INFINITY.to_bits(), f32::INFINITY.to_bits()),
        (f32::NEG_INFINITY.to_bits(), f32::NEG_INFINITY.to_bits()),
        (0x7fc0_0001, 0x7fc0_0001),
        (0xffc0_1234, 0xffc0_1234),
    ] {
        assert_eq!(eval_spv(&signed_enc.view().words, &[inp]), want, "ftz32_signed_nv input={inp:#010x}");
    }

    let exact_plan = super::super::super::helpers::fixture::plan_float(
        EntryFp32Mode::Preserve,
        FloatContract::Exact,
        false,
    );
    let mut c = ctx(&exact_plan);
    let x = c.s.fc(0.5);
    assert!(c.fp(FpOp::Sin, &[(x, Ty::F32)], CANON_F32, Ty::F32).is_err(), "Exact Sin must fail emit");
    assert!(c.fp(FpOp::Cos, &[(x, Ty::F32)], CANON_F32, Ty::F32).is_err(), "Exact Cos must fail emit");
    assert!(
        c.pure_host_op(
            ValueId(0),
            HostOp::Ftz32 { value: ValueId(0), inline: true, pos_zero: true, nonneg: false },
            &mut |_, _| Ok(x),
        )
        .is_err(),
        "Exact pos_zero Ftz32 must fail emit"
    );
    assert!(
        c.pure_host_op(
            ValueId(0),
            HostOp::Ftz32 { value: ValueId(0), inline: true, pos_zero: false, nonneg: true },
            &mut |_, _| Ok(x),
        )
        .is_err(),
        "Exact nonneg Ftz32 must fail emit"
    );
    assert!(
        c.pure_host_op(
            ValueId(0),
            HostOp::FpSignMod { value: ValueId(0), abs: true, neg: false },
            &mut |_, _| Ok(x),
        )
        .is_err(),
        "Exact FpSignMod must fail emit"
    );
    let nv_plan = super::super::super::helpers::fixture::plan_float(
        EntryFp32Mode::Preserve,
        FloatContract::NvObservation,
        false,
    );
    let mut c_nv = ctx(&nv_plan);
    let x_nv = c_nv.s.fc(0.5);
    assert!(
        c_nv.pure_host_op(
            ValueId(0),
            HostOp::FpSignMod { value: ValueId(0), abs: false, neg: false },
            &mut |_, _| Ok(x_nv),
        )
        .is_err(),
        "empty FpSignMod must fail emit"
    );
}
