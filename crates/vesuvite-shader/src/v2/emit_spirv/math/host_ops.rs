use super::super::super::ir::{BoolOp, FpHelperKind, FpOp, HalfHelperOp, HostOp, IntOp, Scalar, ShuffleKind, Ty, ValueId};
use super::super::helpers::{FpSite, HelperKey};
use super::super::types::{GROUP_OPERATION_EXCLUSIVE_SCAN, GROUP_OPERATION_REDUCE, SCOPE_SUBGROUP, builtin, cap, glsl, op};
use super::super::{Ctx, R, no, refuse_at};

fn half_helper_to_fpop(op: HalfHelperOp) -> FpOp {
    match op {
        HalfHelperOp::Add => FpOp::Add,
        HalfHelperOp::Sub => FpOp::Sub,
        HalfHelperOp::Mul => FpOp::Mul,
        HalfHelperOp::Fma => FpOp::Fma,
        HalfHelperOp::Mad => FpOp::Mad,
        HalfHelperOp::Min => FpOp::Min,
        HalfHelperOp::Max => FpOp::Max,
        HalfHelperOp::Rcp => FpOp::Rcp,
        HalfHelperOp::Rsq => FpOp::Rsq,
        HalfHelperOp::Sqrt => FpOp::Sqrt,
        HalfHelperOp::Exp2 => FpOp::Exp2,
        HalfHelperOp::Log2 => FpOp::Log2,
        HalfHelperOp::Sin => FpOp::Sin,
        HalfHelperOp::Cos => FpOp::Cos,
        HalfHelperOp::Floor => FpOp::Floor,
        HalfHelperOp::Ceil => FpOp::Ceil,
        HalfHelperOp::Trunc => FpOp::Trunc,
        HalfHelperOp::RoundEven => FpOp::RoundEven,
        HalfHelperOp::Fract => FpOp::Fract,
    }
}

/// `OpGroupNonUniformShuffle{,Xor,Up,Down}` and the capability each needs (`GroupNonUniformShuffle{,Relative}`).
pub(in crate::v2::emit_spirv) const fn shuffle_op(kind: ShuffleKind) -> (u16, u32) {
    const SHUFFLE_RELATIVE: u32 = 66;
    match kind {
        ShuffleKind::Idx => (op::GROUP_NON_UNIFORM_SHUFFLE, super::super::types::cap::GROUP_NON_UNIFORM_SHUFFLE),
        ShuffleKind::Xor => (346, super::super::types::cap::GROUP_NON_UNIFORM_SHUFFLE),
        ShuffleKind::Up => (347, SHUFFLE_RELATIVE),
        ShuffleKind::Down => (348, SHUFFLE_RELATIVE),
    }
}

impl Ctx<'_> {
    /// 1:1 SPIR-V emission for host-lowered operations.
    pub(super) fn host_op(&mut self, v: ValueId, host: HostOp) -> R<u32> {
        match host {
            HostOp::SubgroupAny { exec } => {
                let m = self.val(exec);
                let bit = self.lane_bit_half(m, 0)?;
                self.s.cap(cap::GROUP_NON_UNIFORM_VOTE);
                let scope = self.uc(SCOPE_SUBGROUP);
                let bt = self.s.bool();
                Ok(self.o(op::GROUP_NON_UNIFORM_ANY, bt, &[scope, bit]))
            }
            HostOp::SubgroupAnyBool { pred } => {
                self.s.cap(cap::GROUP_NON_UNIFORM_VOTE);
                let scope = self.uc(SCOPE_SUBGROUP);
                let bt = self.s.bool();
                let p = self.val(pred);
                Ok(self.o(op::GROUP_NON_UNIFORM_ANY, bt, &[scope, p]))
            }
            HostOp::SubgroupBallot { pred } => {
                self.s.cap(cap::GROUP_NON_UNIFORM_BALLOT);
                let scope = self.uc(SCOPE_SUBGROUP);
                let u4 = self.s.uvec(4);
                let p = self.val(pred);
                Ok(self.o(op::GROUP_NON_UNIFORM_BALLOT, u4, &[scope, p]))
            }
            HostOp::Elect => {
                self.s.cap(cap::GROUP_NON_UNIFORM);
                let scope = self.uc(SCOPE_SUBGROUP);
                let bt = self.s.bool();
                Ok(self.o(op::GROUP_NON_UNIFORM_ELECT, bt, &[scope]))
            }
            HostOp::BallotFindLsb { ballot } => {
                self.s.cap(cap::GROUP_NON_UNIFORM_BALLOT);
                let scope = self.uc(SCOPE_SUBGROUP);
                let u = self.s.u32();
                let b = self.val(ballot);
                Ok(self.o(op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB, u, &[scope, b]))
            }
            HostOp::BallotFindMsb { ballot } => {
                self.s.cap(cap::GROUP_NON_UNIFORM_BALLOT);
                let scope = self.uc(SCOPE_SUBGROUP);
                let u = self.s.u32();
                let b = self.val(ballot);
                Ok(self.o(op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB, u, &[scope, b]))
            }
            HostOp::SubgroupBroadcast { value, lane } => {
                self.s.cap(cap::GROUP_NON_UNIFORM_BALLOT);
                let scope = self.uc(SCOPE_SUBGROUP);
                let x = self.val(value);
                let l = self.val(lane);
                let ty = self.value(value).ty;
                if matches!(ty, Ty::U32 | Ty::F32 | Ty::BOOL) {
                    let t = self.repr(ty)?;
                    Ok(self.o(op::GROUP_NON_UNIFORM_BROADCAST, t, &[scope, x, l]))
                } else {
                    let u = self.s.u32();
                    let words = self.mem_to_words(x, ty)?;
                    let bcast: Vec<u32> = words
                        .into_iter()
                        .map(|w| self.o(op::GROUP_NON_UNIFORM_BROADCAST, u, &[scope, w, l]))
                        .collect();
                    self.from_words(&bcast, ty)
                }
            }
            HostOp::SubgroupBroadcastFirst { value } => {
                self.s.cap(cap::GROUP_NON_UNIFORM_BALLOT);
                let scope = self.uc(SCOPE_SUBGROUP);
                let x = self.val(value);
                let ty = self.value(value).ty;
                if matches!(ty, Ty::U32 | Ty::F32 | Ty::BOOL) {
                    let t = self.repr(ty)?;
                    Ok(self.o(op::GROUP_NON_UNIFORM_BROADCAST_FIRST, t, &[scope, x]))
                } else {
                    let u = self.s.u32();
                    let words = self.mem_to_words(x, ty)?;
                    let bcast: Vec<u32> = words
                        .into_iter()
                        .map(|w| self.o(op::GROUP_NON_UNIFORM_BROADCAST_FIRST, u, &[scope, w]))
                        .collect();
                    self.from_words(&bcast, ty)
                }
            }
            HostOp::Shuffle { kind, value, lane } => {
                let (opc, capability) = shuffle_op(kind);
                self.s.cap(capability);
                let scope = self.uc(SCOPE_SUBGROUP);
                let x = self.val(value);
                let l = self.val(lane);
                let ty = self.value(value).ty;
                if matches!(ty, Ty::U32 | Ty::F32 | Ty::BOOL) {
                    let t = self.repr(ty)?;
                    Ok(self.o(opc, t, &[scope, x, l]))
                } else {
                    let u = self.s.u32();
                    let words = self.mem_to_words(x, ty)?;
                    let moved: Vec<u32> = words.into_iter().map(|w| self.o(opc, u, &[scope, w, l])).collect();
                    self.from_words(&moved, ty)
                }
            }
            HostOp::LaneZero => Ok(self.lane_zero()),
            HostOp::SubgroupLocalId => Ok(self.builtin_u32(builtin::SUBGROUP_LOCAL_INVOCATION_ID)),
            HostOp::BoolLogic { .. }
            | HostOp::Ftz32 { .. }
            | HostOp::FpSignMod { .. }
            | HostOp::Clamp01 { .. }
            | HostOp::Dot2Helper { .. }
            | HostOp::FpHelper { .. } => self.pure_host_op(v, host, &mut |c, x| Ok(c.val(x))),
            HostOp::LaneExists { .. } | HostOp::PairBallot { .. } => Err(no("unlowered lane-pair host op")),
            HostOp::PairRead { lo, hi, lane, exec } => {
                let l = match (lane, exec) {
                    (Some(idx), None) => self.val(idx),
                    (None, Some(e)) => {
                        let em = self.lane_mask(v, e)?;
                        self.first_lane(em)
                    }
                    _ => return Err(no("malformed PairRead")),
                };
                self.read_lane_pair(lo, hi, l, true)
            }
            HostOp::ScratchStore { slot, kind, .. } => self.host_scratch_store(v, slot, kind),
            HostOp::ScratchLoad { slot, kind, .. } => self.host_scratch_load(v, slot, kind),
            HostOp::WorkgroupBarrier { .. } => Err(no("effect as value")),
            HostOp::VoteClear => self.host_vote_clear(),
            HostOp::VotePublish { clear, take_yes, take_no } => self.host_vote_publish(clear, take_yes, take_no),
            HostOp::VoteRead { clear, publish } => self.host_vote_read(clear, publish),
            HostOp::LeaderBroadcastStore { .. } | HostOp::LoopReport { .. } => Err(no("effect as value")),
            HostOp::SamplerHeapSlot { .. }
            | HostOp::BufferLen { .. }
            | HostOp::BindHandle { .. }
            | HostOp::ImageExtent { .. }
            | HostOp::ImageLevels { .. }
            | HostOp::RecordCount { .. }
            | HostOp::SlotDesc { .. }
            | HostOp::PushWord { .. }
            | HostOp::HostBlockAddress { .. }
            | HostOp::TableWord { .. }
            | HostOp::HeapWord { .. } => self.mem_host_op(v, host),
            HostOp::LaneBit { mask, half } => {
                let m = self.val(mask);
                self.lane_bit_half(m, half)
            }
            HostOp::SubgroupIAdd { scan, value } => {
                self.s.cap(cap::GROUP_NON_UNIFORM_ARITHMETIC);
                let x = self.val(value);
                let ty = self.value_ty(v)?;
                let scope = self.uc(SCOPE_SUBGROUP);
                let gop = if scan {
                    GROUP_OPERATION_EXCLUSIVE_SCAN
                } else {
                    GROUP_OPERATION_REDUCE
                };
                Ok(self.o(op::GROUP_NON_UNIFORM_I_ADD, ty, &[scope, gop, x]))
            }
            HostOp::SubgroupReduce { op: iop, value } => {
                let opcode = match iop {
                    IntOp::Min { signed: false } => op::GROUP_NON_UNIFORM_U_MIN,
                    IntOp::Min { signed: true } => op::GROUP_NON_UNIFORM_S_MIN,
                    IntOp::Max { signed: false } => op::GROUP_NON_UNIFORM_U_MAX,
                    IntOp::Max { signed: true } => op::GROUP_NON_UNIFORM_S_MAX,
                    IntOp::And => op::GROUP_NON_UNIFORM_BITWISE_AND,
                    IntOp::Or => op::GROUP_NON_UNIFORM_BITWISE_OR,
                    IntOp::Xor => op::GROUP_NON_UNIFORM_BITWISE_XOR,
                    IntOp::Add => op::GROUP_NON_UNIFORM_I_ADD,
                    _ => return Err(refuse_at(self.offset(v), "subgroup reduce of an op without one")),
                };
                self.s.cap(cap::GROUP_NON_UNIFORM_ARITHMETIC);
                let x = self.val(value);
                let ty = self.value_ty(v)?;
                let scope = self.uc(SCOPE_SUBGROUP);
                Ok(self.o(opcode, ty, &[scope, GROUP_OPERATION_REDUCE, x]))
            }
            HostOp::LeaderBroadcastLoad { slot, .. } => self.leader_broadcast_load(v, slot),
            HostOp::LogicalIndex { half } => Ok(self.logical_index_half(half)),
            HostOp::GuestLaneId { half } => Ok(self.lane_id_half(half)),
            HostOp::LaneFetch { op, args, gate } => self.lane_fetch(v, op, args.as_slice(), gate),
        }
    }

    /// Pure host-lowered op over operands resolved by `arg`, shared by `host_op` and pinned lane reads.
    pub(super) fn pure_host_op(
        &mut self,
        v: ValueId,
        host: HostOp,
        arg: &mut dyn FnMut(&mut Self, ValueId) -> R<u32>,
    ) -> R<u32> {
        match host {
            HostOp::BoolLogic { op: bop, lhs, rhs } => {
                let a = arg(self, lhs)?;
                Ok(match bop {
                    BoolOp::And => {
                        let b = arg(self, rhs.ok_or_else(|| no("BoolLogic And missing rhs"))?)?;
                        self.band(a, b)
                    }
                    BoolOp::Or => {
                        let b = arg(self, rhs.ok_or_else(|| no("BoolLogic Or missing rhs"))?)?;
                        self.bor(a, b)
                    }
                    BoolOp::Not => self.bnot(a),
                })
            }
            HostOp::Ftz32 { value, inline, pos_zero, nonneg } => {
                let x = arg(self, value)?;
                if nonneg && !self.f.contract_freely {
                    return Err(no("nonneg Ftz32 requires NvObservation"));
                }
                if pos_zero {
                    if !self.f.contract_freely {
                        return Err(no("pos_zero Ftz32 requires NvObservation"));
                    }
                    let (f, bt) = (self.s.f32(), self.s.bool());
                    let mag = if nonneg { x } else { self.g(glsl::F_ABS, f, &[x]) };
                    let min_pos = self.s.fc(f32::MIN_POSITIVE);
                    let ok = self.bin(op::F_UNORD_GREATER_THAN_EQUAL, bt, mag, min_pos);
                    let zero = self.s.fc(0.0);
                    Ok(self.sel(f, ok, x, zero))
                } else if inline && self.f.contract_freely {
                    let (f, bt) = (self.s.f32(), self.s.bool());
                    let mag = if nonneg { x } else { self.g(glsl::F_ABS, f, &[x]) };
                    let min_pos = self.s.fc(f32::MIN_POSITIVE);
                    let ok = self.bin(op::F_UNORD_GREATER_THAN_EQUAL, bt, mag, min_pos);
                    let zero = self.s.fc(0.0);
                    let signed_zero = self.bin(op::F_MUL, f, x, zero);
                    Ok(self.sel(f, ok, x, signed_zero))
                } else if inline {
                    let (u, f) = (self.s.u32(), self.s.f32());
                    let b = self.bitcast(u, x);
                    let r = self.ftz_bits(b);
                    Ok(self.bitcast(f, r))
                } else {
                    self.call_outlined(HelperKey::Ftz32F, &[x])
                }
            }
            HostOp::FpSignMod { value, abs, neg } => {
                if !self.f.contract_freely {
                    return Err(no("FpSignMod requires NvObservation"));
                }
                if !(abs || neg) {
                    return Err(no("empty FpSignMod"));
                }
                let f = self.s.f32();
                let mut r = arg(self, value)?;
                if abs {
                    r = self.g(glsl::F_ABS, f, &[r]);
                }
                if neg {
                    r = self.o(op::F_NEGATE, f, &[r]);
                }
                Ok(r)
            }
            HostOp::Clamp01 { value, dx10, flush_subnorm } => {
                let x = arg(self, value)?;
                let ty = self.value_ty(v)?;
                Ok(self.clamp01_inner(x, ty, dx10, flush_subnorm))
            }
            HostOp::Dot2Helper { site, flush_half, a, b, acc } => {
                let et = self.scalar(Scalar::F16);
                let mut args = Vec::with_capacity(5);
                for pair in [a, b] {
                    let x = arg(self, pair)?;
                    for l in 0..2u32 {
                        let e = self
                            .composite_elem(x, et, l as usize)
                            .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, et, &[x, l]));
                        args.push(self.bits32(e, Ty::F16)?);
                    }
                }
                let acc_id = arg(self, acc)?;
                args.push(self.bits32(acc_id, Ty::F32)?);
                let r = self.call(HelperKey::Dot2(FpSite::from_host(site), flush_half), &args)?;
                self.from_bits32(r, Ty::F32)
            }
            HostOp::FpHelper { kind, args } => {
                let out = self.value(v).ty;
                let vals: Vec<(u32, Ty)> = args
                    .as_slice()
                    .iter()
                    .map(|&a| Ok((arg(self, a)?, self.value(a).ty)))
                    .collect::<R<_>>()?;
                self.fp_helper(kind, &vals, out)
            }
            _ => Err(refuse_at(self.offset(v), "pure lowering of an impure host op")),
        }
    }

    pub(super) fn fp_helper(&mut self, kind: FpHelperKind, vals: &[(u32, Ty)], out: Ty) -> R<u32> {
        match kind {
            FpHelperKind::LegacyMul(site) => {
                self.call(HelperKey::LegacyMul(FpSite::from_host(site)), &[vals[0].0, vals[1].0])
            }
            FpHelperKind::LegacyMad { site, fused } => self.call(
                HelperKey::LegacyMad(FpSite::from_host(site), fused),
                &[vals[0].0, vals[1].0, vals[2].0],
            ),
            FpHelperKind::CubeId | FpHelperKind::CubeSc | FpHelperKind::CubeTc | FpHelperKind::CubeMa => {
                let fop = match kind {
                    FpHelperKind::CubeId => FpOp::CubeId,
                    FpHelperKind::CubeSc => FpOp::CubeSc,
                    FpHelperKind::CubeTc => FpOp::CubeTc,
                    FpHelperKind::CubeMa => FpOp::CubeMa,
                    _ => unreachable!(),
                };
                let bits: Vec<u32> = vals.iter().map(|&(x, t)| self.bits32(x, t)).collect::<R<_>>()?;
                let r = self.call(HelperKey::Cube(fop, false), &bits)?;
                if out == Ty::U32 { Ok(r) } else { self.from_bits32(r, out) }
            }
            FpHelperKind::Class32 => {
                let b = self.bits32(vals[0].0, vals[0].1)?;
                self.call(HelperKey::Class32, &[b])
            }
            FpHelperKind::Class16 => {
                let b = self.bits32(vals[0].0, vals[0].1)?;
                self.call(HelperKey::Class16, &[b])
            }
            FpHelperKind::FmaMix { sel, site } => {
                let bits: Vec<u32> = vals.iter().map(|&(x, t)| self.bits32(x, t)).collect::<R<_>>()?;
                let r = self.call(HelperKey::FmaMix(sel, FpSite::from_host(site)), &bits)?;
                if out == Ty::U32 { Ok(r) } else { self.from_bits32(r, out) }
            }
            FpHelperKind::Rcp32 => self.call(HelperKey::Rcp32, &[vals[0].0]),
            FpHelperKind::Rsq32 => self.call(HelperKey::Rsq32, &[vals[0].0]),
            FpHelperKind::Sqrt32 => self.call(HelperKey::Sqrt32, &[vals[0].0]),
            FpHelperKind::Log2_32 => self.call(HelperKey::Log2_32, &[vals[0].0]),
            FpHelperKind::Trig32 { cos } => self.call(HelperKey::Trig32 { cos }, &[vals[0].0]),
            FpHelperKind::TrigTurns { cos } => {
                let ty = if out == Ty::F16 { self.scalar(Scalar::F16) } else { self.s.f32() };
                let tau = if out == Ty::F16 { 0x4648 } else { 0x40c9_0fdb };
                let tau = self.s.constant(ty, &[tau]);
                self.f.pin_mul(vals[0].0);
                let turns = self.bin(op::F_MUL, ty, vals[0].0, tau);
                Ok(self.g(if cos { glsl::COS } else { glsl::SIN }, ty, &[turns]))
            }
            FpHelperKind::H2F => {
                let b = self.bits32(vals[0].0, vals[0].1)?;
                self.call(HelperKey::H2F, &[b])
            }
            FpHelperKind::HalfBitsToF32 => {
                let b = self.bits32(vals[0].0, vals[0].1)?;
                self.call(HelperKey::HalfBitsToF32, &[b])
            }
            FpHelperKind::UnpackRounded => {
                let b = self.bits32(vals[0].0, vals[0].1)?;
                Ok(self.unpack_rounded(b))
            }
            FpHelperKind::NormToF32 { den, signed } => self.call(HelperKey::NormToF32 { den, signed }, &[vals[0].0]),
            FpHelperKind::F2H { rtz } => {
                let r = self.call(HelperKey::F2H { rtz }, &[vals[0].0])?;
                if out == Ty::U32 { Ok(r) } else { self.from_bits32(r, out) }
            }
            FpHelperKind::F64ToF32 { odd } => {
                let key = if odd { HelperKey::F64ToF32Odd } else { HelperKey::F64ToF32 };
                let r = self.call(key, &[vals[0].0])?;
                if out == Ty::U32 { Ok(r) } else { self.from_bits32(r, out) }
            }
            FpHelperKind::Half { op, site } => {
                let bits: Vec<u32> = vals.iter().map(|&(x, t)| self.bits32(x, t)).collect::<R<_>>()?;
                let r = self.call(HelperKey::Half(half_helper_to_fpop(op), FpSite::from_host(site)), &bits)?;
                if out == Ty::U32 { Ok(r) } else { self.from_bits32(r, out) }
            }
        }
    }
}
