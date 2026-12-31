use super::super::super::host::SliceOwner;
use super::super::super::ir::{DppCtrl, FetchGate, LaneOp, QuadPerm, Ty, UnlaunchedGate, ValueId};
use super::super::types::{SCOPE_SUBGROUP, glsl, op};
use super::super::{Ctx, R, no, refuse_at};

const QUAD_SEL_BITS: u32 = 2;

fn quad_packed(p: QuadPerm) -> u32 {
    p.0.iter()
        .enumerate()
        .fold(0, |acc, (q, &s)| acc | (u32::from(s & 3) << (QUAD_SEL_BITS * q as u32)))
}

fn quad_local(ctrl: DppCtrl) -> bool {
    ctrl.quad_perm().is_some()
}

impl Ctx<'_> {
    fn value_half(&self, v: ValueId) -> u8 {
        match self.plan.host().origin_of(v).map(|o| o.owner) {
            Some(SliceOwner::Slice(h)) => h,
            _ => 0,
        }
    }

    pub(super) fn read_lane_pair(&mut self, lo_v: ValueId, hi_v: ValueId, lane: u32, uniform_lane: bool) -> R<u32> {
        let ty = self.value_ty(lo_v)?;
        let scope = self.uc(SCOPE_SUBGROUP);
        let opc = if uniform_lane {
            op::GROUP_NON_UNIFORM_BROADCAST
        } else {
            op::GROUP_NON_UNIFORM_SHUFFLE
        };
        self.s.cap(if uniform_lane {
            super::super::types::cap::GROUP_NON_UNIFORM_BALLOT
        } else {
            super::super::types::cap::GROUP_NON_UNIFORM_SHUFFLE
        });
        let wide = match self.value(lo_v).ty {
            Ty::V(s, n) if n > 4 => Some((self.scalar(s), u32::from(n))),
            _ => None,
        };
        let group = |c: &mut Self, x: u32, l: u32| match wide {
            Some((et, n)) => {
                let parts: Vec<u32> = (0..n)
                    .map(|i| {
                        let e = c.o(op::COMPOSITE_EXTRACT, et, &[x, i]);
                        c.o(opc, et, &[scope, e, l])
                    })
                    .collect();
                c.o(op::COMPOSITE_CONSTRUCT, ty, &parts)
            }
            None => c.o(opc, ty, &[scope, x, l]),
        };
        let (lo, hi) = (self.val(lo_v), self.val(hi_v));
        let m = self.uc(31);
        let l = self.uop(op::BITWISE_AND, lane, m);
        let a = group(self, lo, l);
        let b = group(self, hi, l);
        let k = self.uc(32);
        let bit = self.uop(op::BITWISE_AND, lane, k);
        let zero = self.uc(0);
        let high = self.icmp(op::I_NOT_EQUAL, bit, zero);
        Ok(self.sel(ty, high, b, a))
    }

    /// Read `value` from a guest lane (uniform or per-invocation) of the guest wave.
    fn read_lane(&mut self, v: ValueId, lane: u32, uniform_lane: bool) -> R<u32> {
        let host = self.plan.host();
        if host.model == super::super::WaveModel::LanePairs && (uniform_lane || host.half_origin.is_empty()) {
            let hi = match host.high_twin.get(&v).copied() {
                Some(hi) => hi,
                None if host.origin_of(v).is_some_and(|o| o.owner == SliceOwner::Slice(0)) => {
                    return Err(refuse_at(self.offset(v), "Slice(0) value missing high_twin"));
                }
                None => v,
            };
            return self.read_lane_pair(v, hi, lane, uniform_lane);
        }
        let ty = self.value_ty(v)?;
        let scope = self.uc(SCOPE_SUBGROUP);
        let opc = if uniform_lane {
            op::GROUP_NON_UNIFORM_BROADCAST
        } else {
            op::GROUP_NON_UNIFORM_SHUFFLE
        };
        self.s.cap(if uniform_lane {
            super::super::types::cap::GROUP_NON_UNIFORM_BALLOT
        } else {
            super::super::types::cap::GROUP_NON_UNIFORM_SHUFFLE
        });
        let wide = match self.value(v).ty {
            Ty::V(s, n) if n > 4 => Some((self.scalar(s), u32::from(n))),
            _ => None,
        };
        let group = |c: &mut Self, x: u32, l: u32| match wide {
            Some((et, n)) => {
                let parts: Vec<u32> = (0..n)
                    .map(|i| {
                        let e = c.o(op::COMPOSITE_EXTRACT, et, &[x, i]);
                        c.o(opc, et, &[scope, e, l])
                    })
                    .collect();
                c.o(op::COMPOSITE_CONSTRUCT, ty, &parts)
            }
            None => c.o(opc, ty, &[scope, x, l]),
        };
        let x = self.val(v);
        let host = match self.plan.host().model {
            super::super::WaveModel::IndependentHalves
            | super::super::WaveModel::SplitExchange
            | super::super::WaveModel::LanePairs => 32,
            super::super::WaveModel::Native(_)
            | super::super::WaveModel::WidthIndependent
            | super::super::WaveModel::LowHalfLaunched => self.m.guest.lanes(),
            super::super::WaveModel::Threads => return Err(refuse_at(self.offset(v), "lane read under the thread route")),
        };
        let m = self.uc(host - 1);
        let l = self.uop(op::BITWISE_AND, lane, m);
        Ok(group(self, x, l))
    }

    pub(in crate::v2::emit_spirv) fn block_exec(&mut self, v: ValueId) -> R<u32> {
        let (_, e) = self.lane_block(v)?;
        self.lane_mask(v, e)
    }

    /// Mask `e` that lane op `v` reads, refused when it was never emitted.
    pub(in crate::v2::emit_spirv) fn lane_mask(&mut self, v: ValueId, e: ValueId) -> R<u32> {
        if !self.live[e.index()] && !self.vals.is_defined(e) {
            return Err(refuse_at(self.offset(v), "lane op exec mask not emitted"));
        }
        Ok(self.val(e))
    }

    /// `Any(x)` of an emitted mask.
    pub(super) fn mask_any(&mut self, x: u32) -> u32 {
        let words = self.mask_words(x);
        let mut acc = words[0];
        for &w in &words[1..] {
            acc = self.uop(op::BITWISE_OR, acc, w);
        }
        let zero = self.uc(0);
        self.icmp(op::I_NOT_EQUAL, acc, zero)
    }

    /// The lowest lane of an emitted mask, or 0 when it is empty.
    pub(super) fn first_lane(&mut self, x: u32) -> u32 {
        let u = self.s.u32();
        let words = self.mask_words(x);
        let i = self.s.i32();
        let lo = self.g(glsl::FIND_I_LSB, i, &[words[0]]);
        let mut l = self.bitcast(u, lo);
        if words.len() > 1 {
            let hi = self.g(glsl::FIND_I_LSB, i, &[words[1]]);
            let hi = self.bitcast(u, hi);
            let k = self.uc(32);
            let hi = self.uop(op::I_ADD, hi, k);
            let zero = self.uc(0);
            let lo_empty = self.icmp(op::I_EQUAL, words[0], zero);
            l = self.sel(u, lo_empty, hi, l);
        }
        let zero = self.uc(0);
        let m1 = self.uc(u32::MAX);
        let none = self.icmp(op::I_EQUAL, l, m1);
        self.sel(u, none, zero, l)
    }

    pub(in crate::v2::emit_spirv) fn lane(&mut self, v: ValueId, lop: LaneOp, a: &[ValueId]) -> R<u32> {
        self.require_native_masks()?;
        match lop {
            LaneOp::ReadFirst => {
                let exec = self.block_exec(v)?;
                let l = self.first_lane(exec);
                self.read_lane(a[0], l, true)
            }
            LaneOp::Read => {
                let l = self.val(a[1]);
                self.read_lane(a[0], l, true)
            }
            LaneOp::Write => {
                let ty = self.value_ty(v)?;
                let (x, l, old) = (self.val(a[0]), self.val(a[1]), self.val(a[2]));
                let me = self.lane_id_half(self.value_half(v));
                let m = self.uc(self.m.guest.lanes() - 1);
                let l = self.uop(op::BITWISE_AND, l, m);
                let hit = self.icmp(op::I_EQUAL, me, l);
                Ok(self.sel(ty, hit, x, old))
            }
            LaneOp::Permute => Err(no("ds_permute push exchange is not lowered")),
            LaneOp::Bpermute | LaneOp::Dpp { .. } | LaneOp::Swizzle(_) | LaneOp::Permlane16 { .. } => {
                Err(refuse_at(self.offset(v), "unsealed lane fetch op"))
            }
        }
    }

    pub(in crate::v2::emit_spirv) fn lane_fetch(
        &mut self,
        v: ValueId,
        lop: LaneOp,
        a: &[ValueId],
        gate: FetchGate,
    ) -> R<u32> {
        let needs_exec = lop.fetch_needs_exec();
        if gate.exec.is_some() != needs_exec {
            let obligation = if needs_exec {
                "lane fetch missing exec mask"
            } else {
                "lane fetch has spurious exec mask"
            };
            return Err(refuse_at(self.offset(v), obligation));
        }
        self.require_native_masks()?;
        let ty = self.value_ty(v)?;
        let u = self.s.u32();
        Ok(match lop {
            LaneOp::Bpermute => {
                // RDNA Wave64 runs `ds_bpermute` per 32-lane half (address bit 7 ignored); the lifter zeroes inactive sources under the live EXEC.
                let addr = self.val(a[0]);
                let me = self.lane_id_half(self.value_half(v));
                let (two, m31, half) = (self.uc(2), self.uc(31), self.uc(!31));
                let l = self.uop(op::SHIFT_RIGHT_LOGICAL, addr, two);
                let l = self.uop(op::BITWISE_AND, l, m31);
                let base = self.uop(op::BITWISE_AND, me, half);
                let s = self.uop(op::BITWISE_OR, base, l);
                let zero = self.s.null(ty);
                let t = self.s.bc(true);
                self.exchange(v, a[1], zero, s, t, true, gate)?
            }
            LaneOp::Dpp {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                ..
            } => {
                let (src, old) = (a[0], self.val(a[1]));
                let me = self.lane_id_half(self.value_half(v));
                let m15 = self.uc(15);
                let row_lane = self.uop(op::BITWISE_AND, me, m15);
                let row_base = self.uop(op::I_SUB, me, row_lane);
                let (s, valid) = self.dpp_source(ctrl, me, row_lane, row_base)?;
                let r = if self.m.stage == crate::HwStage::Ps && quad_local(ctrl) {
                    self.quad_exchange(v, src, old, ctrl, me, s, bound_ctrl, gate)?
                } else {
                    self.exchange(v, src, old, s, valid, bound_ctrl, gate)?
                };
                if row_mask == 0xf && bank_mask == 0xf {
                    r
                } else {
                    let (m3, four, two) = (self.uc(3), self.uc(4), self.uc(2));
                    let row = self.uop(op::SHIFT_RIGHT_LOGICAL, me, four);
                    let bank = self.uop(op::SHIFT_RIGHT_LOGICAL, me, two);
                    let bank = self.uop(op::BITWISE_AND, bank, m3);
                    let row = self.uop(op::BITWISE_AND, row, m3);
                    let rm = self.uc(u32::from(row_mask));
                    let bm = self.uc(u32::from(bank_mask));
                    let one = self.uc(1);
                    let rb = self.uop(op::SHIFT_RIGHT_LOGICAL, rm, row);
                    let rb = self.uop(op::BITWISE_AND, rb, one);
                    let bb = self.uop(op::SHIFT_RIGHT_LOGICAL, bm, bank);
                    let bb = self.uop(op::BITWISE_AND, bb, one);
                    let en = self.uop(op::BITWISE_AND, rb, bb);
                    let zero = self.uc(0);
                    let write = self.icmp(op::I_NOT_EQUAL, en, zero);
                    self.sel(ty, write, r, old)
                }
            }
            LaneOp::Swizzle(pattern) => {
                let src = a[0];
                let me = self.lane_id_half(self.value_half(v));
                let s = if pattern & 0x8000 != 0 {
                    self.quad_source(me, u32::from(pattern & 0xff))
                } else {
                    let p = u32::from(pattern);
                    let (and, or, xor) = (p & 31, (p >> 5) & 31, (p >> 10) & 31);
                    let m31 = self.uc(31);
                    let l = self.uop(op::BITWISE_AND, me, m31);
                    let base = self.uop(op::I_SUB, me, l);
                    let (ka, ko, kx) = (self.uc(and), self.uc(or), self.uc(xor));
                    let t = self.uop(op::BITWISE_AND, l, ka);
                    let t = self.uop(op::BITWISE_OR, t, ko);
                    let t = self.uop(op::BITWISE_XOR, t, kx);
                    self.uop(op::I_ADD, base, t)
                };
                let zero = self.s.null(ty);
                match LaneOp::swizzle_quad_perm(pattern) {
                    Some(p) if self.m.stage == crate::HwStage::Ps => {
                        self.quad_exchange(v, src, zero, DppCtrl::Quad(p), me, s, true, gate)?
                    }
                    _ => {
                        let t = self.s.bc(true);
                        self.exchange(v, src, zero, s, t, true, gate)?
                    }
                }
            }
            LaneOp::Permlane16 {
                cross,
                fetch_inactive,
                bound_ctrl,
            } => {
                // The op names no `vdst`: B lifts FI=0/BC=0 as FI=1 plus a write enable that keeps the old destination.
                if !fetch_inactive && !bound_ctrl {
                    return Err(no("permlane that keeps its old destination"));
                }
                let (src, sel_lo, sel_hi) = (a[0], self.val(a[1]), self.val(a[2]));
                let me = self.lane_id_half(self.value_half(v));
                let (m15, m7, two, eight, sixteen) =
                    (self.uc(15), self.uc(7), self.uc(2), self.uc(8), self.uc(16));
                let rl = self.uop(op::BITWISE_AND, me, m15);
                let base = self.uop(op::I_SUB, me, rl);
                let hi_half = self.icmp(op::U_GREATER_THAN_EQUAL, rl, eight);
                let sel = self.sel(u, hi_half, sel_hi, sel_lo);
                let k = self.uop(op::BITWISE_AND, rl, m7);
                let k = self.uop(op::SHIFT_LEFT_LOGICAL, k, two);
                let nib = self.uop(op::SHIFT_RIGHT_LOGICAL, sel, k);
                let nib = self.uop(op::BITWISE_AND, nib, m15);
                let base = if cross {
                    self.uop(op::BITWISE_XOR, base, sixteen)
                } else {
                    base
                };
                let s = self.uop(op::I_ADD, base, nib);
                let zero = self.s.null(ty);
                let t = self.s.bc(true);
                self.exchange(v, src, zero, s, t, true, gate)?
            }
            _ => return Err(refuse_at(self.offset(v), "lane fetch of a non-exchange lane op")),
        })
    }

    /// `(me & !3) + quad_select(packed, me & 3)`: the lane a packed quad permutation reads for `me`.
    pub(super) fn quad_source(&mut self, me: u32, packed: u32) -> u32 {
        let (m3, bits, k) = (self.uc(3), self.uc(QUAD_SEL_BITS), self.uc(packed));
        let q = self.uop(op::BITWISE_AND, me, m3);
        let base = self.uop(op::I_SUB, me, q);
        let sh = self.uop(op::I_MUL, q, bits);
        let s = self.uop(op::SHIFT_RIGHT_LOGICAL, k, sh);
        let s = self.uop(op::BITWISE_AND, s, m3);
        self.uop(op::I_ADD, base, s)
    }

    /// Source lane and validity of a DPP control within its row of 16.
    pub(super) fn dpp_source(&mut self, ctrl: DppCtrl, me: u32, rl: u32, base: u32) -> R<(u32, u32)> {
        let t = self.s.bc(true);
        let m15 = self.uc(15);
        Ok(match ctrl {
            DppCtrl::Quad(p) => (self.quad_source(me, quad_packed(p)), t),
            DppCtrl::RowShl(n) | DppCtrl::RowShr(n) => {
                let k = self.uc(u32::from(n));
                let s = if matches!(ctrl, DppCtrl::RowShl(_)) {
                    self.uop(op::I_ADD, rl, k)
                } else {
                    self.uop(op::I_SUB, rl, k)
                };
                let valid = self.icmp(op::U_LESS_THAN_EQUAL, s, m15);
                let sm = self.uop(op::BITWISE_AND, s, m15);
                (self.uop(op::I_ADD, base, sm), valid)
            }
            DppCtrl::RowRor(n) => {
                let k = self.uc(16 - u32::from(n));
                let s = self.uop(op::I_ADD, rl, k);
                let s = self.uop(op::BITWISE_AND, s, m15);
                (self.uop(op::I_ADD, base, s), t)
            }
            DppCtrl::RowMirror => {
                let s = self.uop(op::I_SUB, m15, rl);
                (self.uop(op::I_ADD, base, s), t)
            }
            DppCtrl::RowHalfMirror => {
                let m7 = self.uc(7);
                let h = self.uop(op::BITWISE_AND, rl, m7);
                let hb = self.uop(op::I_SUB, me, h);
                let s = self.uop(op::I_SUB, m7, h);
                (self.uop(op::I_ADD, hb, s), t)
            }
            DppCtrl::RowShare(n) => {
                let k = self.uc(u32::from(n) & 15);
                (self.uop(op::I_ADD, base, k), t)
            }
            DppCtrl::RowXmask(n) => {
                let k = self.uc(u32::from(n) & 15);
                let s = self.uop(op::BITWISE_XOR, rl, k);
                (self.uop(op::I_ADD, base, s), t)
            }
            DppCtrl::Lanes8(sel) => {
                let packed = sel.iter().rev().fold(0u32, |a, &s| (a << 3) | u32::from(s & 7));
                let (m7, n7, three, k) = (self.uc(7), self.uc(!7), self.uc(3), self.uc(packed));
                let p = self.uop(op::BITWISE_AND, me, m7);
                let sh = self.uop(op::I_MUL, p, three);
                let pick = self.uop(op::SHIFT_RIGHT_LOGICAL, k, sh);
                let pick = self.uop(op::BITWISE_AND, pick, m7);
                let group = self.uop(op::BITWISE_AND, me, n7);
                (self.uop(op::I_ADD, group, pick), t)
            }
        })
    }

    fn apply_unlaunched_gate(
        &mut self,
        src: ValueId,
        ty: u32,
        s: u32,
        r: u32,
        gate: UnlaunchedGate,
    ) -> R<u32> {
        match gate {
            UnlaunchedGate::Run => Ok(r),
            UnlaunchedGate::Launched(k) => {
                let launch = self.launch_mask()?;
                let on = self.lane_bit_of(launch, s)?;
                let kv = if k == 0 {
                    self.s.null(ty)
                } else {
                    self.constant(self.value(src).ty, k)?
                };
                Ok(self.sel(ty, on, r, kv))
            }
        }
    }

    /// Quad-scope pixel exchange (`OpGroupNonUniformQuadSwap`/`Broadcast`), whose helper sources participate even without maximal reconvergence.
    #[allow(clippy::too_many_arguments)]
    fn quad_exchange(
        &mut self,
        v: ValueId,
        src: ValueId,
        old: u32,
        ctrl: DppCtrl,
        me: u32,
        s: u32,
        bound_ctrl: bool,
        gate: FetchGate,
    ) -> R<u32> {
        let ty = self.value_ty(src)?;
        let x = self.val(src);
        let scope = self.uc(SCOPE_SUBGROUP);
        let p = ctrl.quad_perm().ok_or_else(|| no("quad exchange of a DPP control that leaves its quad"))?;
        let xor = (0..4u8).find(|&n| p == QuadPerm(std::array::from_fn(|q| q as u8 ^ n)));
        let r = match xor {
            Some(0) => x,
            Some(n) => {
                self.s.cap(super::super::types::cap::GROUP_NON_UNIFORM_QUAD);
                let dir = self.uc(u32::from(n - 1));
                self.o(op::GROUP_NON_UNIFORM_QUAD_SWAP, ty, &[scope, x, dir])
            }
            None => {
                self.s.cap(super::super::types::cap::GROUP_NON_UNIFORM_QUAD);
                let mut lanes_val = [0u32; 4];
                for q in 0..4 {
                    let target = p.0[q] & 3;
                    if let Some(prev) = (0..q).find(|&k| (p.0[k] & 3) == target) {
                        lanes_val[q] = lanes_val[prev];
                    } else {
                        let k = self.uc(u32::from(target));
                        lanes_val[q] = self.o(op::GROUP_NON_UNIFORM_QUAD_BROADCAST, ty, &[scope, x, k]);
                    }
                }
                if lanes_val.iter().all(|&v| v == lanes_val[0]) {
                    lanes_val[0]
                } else {
                    let m3 = self.uc(3);
                    let q = self.uop(op::BITWISE_AND, me, m3);
                    let mut acc = lanes_val[3];
                    for idx in [2u32, 1, 0] {
                        let k = self.uc(idx);
                        let eq = self.icmp(op::I_EQUAL, q, k);
                        acc = self.sel(ty, eq, lanes_val[idx as usize], acc);
                    }
                    acc
                }
            }
        };
        let r = self.apply_unlaunched_gate(src, ty, s, r, gate.unlaunched)?;
        let Some(e) = gate.exec else {
            return Ok(r);
        };
        let exec = self.lane_mask(v, e)?;
        let active = self.lane_bit_of(exec, s)?;
        let fallback = if bound_ctrl { self.s.null(ty) } else { old };
        Ok(self.sel(ty, active, r, fallback))
    }

    /// Read `src` from guest lane `s` when `valid` and the source is active (or fetched inactive).
    #[allow(clippy::too_many_arguments)]
    fn exchange(
        &mut self,
        v: ValueId,
        src: ValueId,
        old: u32,
        s: u32,
        valid: u32,
        bound_ctrl: bool,
        gate: FetchGate,
    ) -> R<u32> {
        let ty = self.value_ty(src)?;
        let r = self.read_lane(src, s, false)?;
        let r = self.apply_unlaunched_gate(src, ty, s, r, gate.unlaunched)?;
        let ok = match gate.exec {
            Some(exec) => {
                let exec = self.lane_mask(v, exec)?;
                let active = self.lane_bit_of(exec, s)?;
                self.band(valid, active)
            }
            None => valid,
        };
        let fallback = if bound_ctrl { self.s.null(ty) } else { old };
        Ok(self.sel(ty, ok, r, fallback))
    }

    /// The block holding lane op `v`, and its EXEC.
    fn lane_block(&self, v: ValueId) -> R<(usize, ValueId)> {
        let b = self.value_block(v).ok_or_else(|| no("lane op outside a block"))?.0;
        Ok((b, self.m.blocks[b].exec.0))
    }

    /// Bit `lane` of a mask value (lane is a guest lane number).
    fn lane_bit_of(&mut self, mask: u32, lane: u32) -> R<u32> {
        let u = self.s.u32();
        let words = self.mask_words(mask);
        let word = if words.len() == 1 {
            words[0]
        } else {
            let k = self.uc(32);
            let hi = self.icmp(op::U_GREATER_THAN_EQUAL, lane, k);
            self.sel(u, hi, words[1], words[0])
        };
        let m31 = self.uc(31);
        let sh = self.uop(op::BITWISE_AND, lane, m31);
        let b = self.uop(op::SHIFT_RIGHT_LOGICAL, word, sh);
        let one = self.uc(1);
        let b = self.uop(op::BITWISE_AND, b, one);
        let zero = self.uc(0);
        Ok(self.icmp(op::I_NOT_EQUAL, b, zero))
    }
}
