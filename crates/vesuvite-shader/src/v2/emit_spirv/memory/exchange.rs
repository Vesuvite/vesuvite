use super::super::super::host::VOTE_RING_SLOTS;
use super::super::super::ir::MaskOp;
use super::*;

#[derive(Clone, Copy)]
struct ScratchLanes {
    source: ValueId,
    region: u32,
    dwords: u32,
    mask_words: u32,
    guest_lane_mask: u32,
}

impl Ctx<'_> {
    /// The `Workgroup` `u32[bytes / 4]` scratch (ping-pong slots, then private words), its `Function` slot toggle, and the rendezvous vote ring.
    pub(in crate::v2::emit_spirv) fn declare_exchange_scratch(&mut self) {
        let Some(ex) = self.plan.route().exchange.as_ref() else {
            return;
        };
        let words = ex.bytes / 4;
        if words > 0 {
            let u = self.s.u32();
            let n = self.uc(words);
            let arr = self.s.ty(TypeKey::Array(u, n, None));
            let var = self.s.global(storage::WORKGROUP, arr);
            self.mem.exchange.scratch = Some(var);
            self.layout.exchange_scratch = Some(var);
            let ptr = self.s.ptr(storage::FUNCTION, u);
            let (slot_var, zero) = (self.s.id(), self.s.uc(0));
            super::super::types::inst(&mut self.vars, op::VARIABLE, &[ptr, slot_var, storage::FUNCTION, zero]);
            self.mem.exchange.slot_var = Some(slot_var);
            self.layout.exchange_slot = Some(slot_var);
        }
        if !ex.rendezvous.is_empty() || !ex.rendezvous_loops.is_empty() {
            let u = self.s.u32();
            let n = self.uc(VOTE_RING_SLOTS);
            let ring = self.s.ty(TypeKey::Array(u, n, None));
            let vote = if self.plan.host().vote_one_barrier() {
                // `shaderZeroInitializeWorkgroupMemory` zeroes slot 0 before the first vote publishes into it.
                self.s.global_null(storage::WORKGROUP, ring)
            } else {
                self.s.global(storage::WORKGROUP, ring)
            };
            self.mem.exchange.vote_var = Some(vote);
            self.layout.exchange_vote = Some(vote);
            let ptr = self.s.ptr(storage::FUNCTION, u);
            let (vote_slot, zero) = (self.s.id(), self.s.uc(0));
            super::super::types::inst(&mut self.vars, op::VARIABLE, &[ptr, vote_slot, storage::FUNCTION, zero]);
            self.mem.exchange.vote_slot_var = Some(vote_slot);
        }
    }

    fn exchange_geometry(&self) -> R<super::super::super::host::ChunkGeometry> {
        self.plan
            .route()
            .exchange
            .as_ref()
            .map(|x| x.geometry)
            .ok_or_else(|| no("split exchange without geometry"))
    }

    /// First dword of ping-pong `slot_id` in this invocation's guest wave plus optional word offset.
    fn exchange_region_slot(&mut self, slot_id: u32, byte_offset: u32) -> R<u32> {
        let (per_wave, slot_bytes, guest_shift, guest_waves) = self
            .plan
            .route()
            .exchange
            .as_ref()
            .map_or((0, 0, 6, 1), |x| (x.per_wave, x.slot_bytes, x.geometry.guest_shift(), x.geometry.guest_waves()));
        let slot_words = self.uc(slot_bytes / 4);
        let slot_off = self.uop(op::I_MUL, slot_id, slot_words);
        let base = if guest_waves <= 1 {
            slot_off
        } else {
            let wb = self.exchange_wave_base(per_wave, guest_shift);
            self.uop(op::I_ADD, wb, slot_off)
        };
        if byte_offset == 0 {
            Ok(base)
        } else {
            let off = self.uc(byte_offset / 4);
            Ok(self.uop(op::I_ADD, base, off))
        }
    }

    /// First dword of this invocation's guest wave in the scratch, computed once in the entry prologue.
    fn exchange_wave_base(&mut self, per_wave: u32, guest_shift: u32) -> u32 {
        if let Some(wb) = self.mem.exchange.wave_base {
            return wb;
        }
        // Builtins load into `pre` directly, so they are fetched before `mem_in_pre` swaps it in as the body.
        let (sg_id, lane) = if self.subgroup_logical() {
            (Some(self.builtin_u32(builtin::SUBGROUP_ID)), self.builtin_u32(builtin::SUBGROUP_LOCAL_INVOCATION_ID))
        } else {
            (None, self.builtin_u32(builtin::LOCAL_INVOCATION_INDEX))
        };
        let wb = self.mem_in_pre(|c| {
            let idx = match sg_id {
                Some(sg_id) => {
                    let shift_sg = c.uc(if c.plan.host().model == WaveModel::LanePairs { 6 } else { 5 });
                    let hi = c.uop(op::SHIFT_LEFT_LOGICAL, sg_id, shift_sg);
                    c.uop(op::BITWISE_OR, hi, lane)
                }
                None => lane,
            };
            let shift = c.uc(guest_shift);
            let wave = c.uop(op::SHIFT_RIGHT_LOGICAL, idx, shift);
            let stride = c.uc(per_wave / 4);
            c.uop(op::I_MUL, wave, stride)
        });
        self.mem.exchange.wave_base = Some(wb);
        wb
    }

    fn load_exchange_slot(&mut self) -> R<u32> {
        let var = self.mem.exchange.slot_var.ok_or_else(|| no("exchange site without ping-pong slot"))?;
        let u = self.s.u32();
        Ok(self.o(op::LOAD, u, &[var]))
    }

    fn toggle_exchange_slot(&mut self, slot_id: u32) -> R<()> {
        let var = self.mem.exchange.slot_var.ok_or_else(|| no("exchange site without ping-pong slot"))?;
        let one = self.uc(1);
        let next = self.uop(op::BITWISE_XOR, slot_id, one);
        self.f.raw(op::STORE, &[var, next]);
        Ok(())
    }

    fn scratch_word(&mut self, word: u32) -> R<u32> {
        let var = self.mem.exchange.scratch.ok_or_else(|| no("exchange site without scratch"))?;
        let u = self.s.u32();
        let p = self.s.ptr(storage::WORKGROUP, u);
        Ok(self.o(op::ACCESS_CHAIN, p, &[var, word]))
    }

    fn scratch_store(&mut self, word: u32, value: u32) -> R<()> {
        let p = self.scratch_word(word)?;
        self.f.raw(op::STORE, &[p, value]);
        Ok(())
    }

    /// This lane's private scratch dword, unique in the workgroup, computed once in the entry prologue.
    fn exchange_private_word(&mut self) -> R<u32> {
        if let Some(id) = self.mem.exchange.private_word {
            return Ok(id);
        }
        let base = self
            .plan
            .route()
            .exchange
            .as_ref()
            .and_then(|x| x.geometry.private_word_base(x.bytes))
            .ok_or_else(|| no("exchange scratch without private words"))?;
        let lane = self.logical_index_half(0);
        let (u, base) = (self.s.u32(), self.uc(base));
        let id = self.pre_op(op::I_ADD, |_| u, &[base, lane]);
        self.mem.exchange.private_word = Some(id);
        Ok(id)
    }

    /// Stores `values` from dword `first` on if `elected`, else into the private word; under a branch NVIDIA can sink a subgroup op into it and deadlock (Xid 109).
    fn publish_elected(&mut self, elected: u32, first: u32, values: &[u32]) -> R<()> {
        let private = self.exchange_private_word()?;
        let u = self.s.u32();
        for (i, &value) in values.iter().enumerate() {
            let at = self.scratch_offset(first, i as u32);
            let at = self.sel(u, elected, at, private);
            self.scratch_store(at, value)?;
        }
        Ok(())
    }

    fn scratch_load(&mut self, word: u32) -> R<u32> {
        let p = self.scratch_word(word)?;
        let u = self.s.u32();
        Ok(self.o(op::LOAD, u, &[p]))
    }

    fn scratch_offset(&mut self, base: u32, i: u32) -> u32 {
        if i == 0 {
            base
        } else {
            let ki = self.uc(i);
            self.uop(op::I_ADD, base, ki)
        }
    }

    /// Reconstruct the guest wave's whole mask from the `N` per-chunk words published at `word`.
    fn scratch_mask(
        &mut self,
        word: u32,
        geom: super::super::super::host::ChunkGeometry,
        skip_construct: bool,
    ) -> R<u32> {
        let mw = geom.mask_words();
        let mut loaded = Vec::with_capacity(mw as usize);
        for c in 0..mw {
            let at = self.scratch_offset(word, c);
            loaded.push(self.scratch_load(at)?);
        }
        if geom.guest_lanes == 32 {
            let chunks_per_u32 = geom.chunks;
            let mut acc = loaded[0];
            for c in 1..chunks_per_u32 {
                let sh = self.uc(c * geom.host_lanes);
                let shifted = self.uop(op::SHIFT_LEFT_LOGICAL, loaded[c as usize], sh);
                acc = self.uop(op::BITWISE_OR, acc, shifted);
            }
            return Ok(acc);
        }
        let per_u32 = (32 / geom.host_lanes).max(1);
        let pack_u32 = |c_this: &mut Self, slice: &[u32]| -> u32 {
            let mut acc = slice[0];
            for (i, &w) in slice.iter().enumerate().skip(1) {
                let sh = c_this.uc(i as u32 * geom.host_lanes);
                let shifted = c_this.uop(op::SHIFT_LEFT_LOGICAL, w, sh);
                acc = c_this.uop(op::BITWISE_OR, acc, shifted);
            }
            acc
        };
        let (lo, hi) = if per_u32 == 1 {
            (loaded[0], loaded[1])
        } else {
            let half = per_u32 as usize;
            (pack_u32(self, &loaded[..half]), pack_u32(self, &loaded[half..2 * half]))
        };
        let u2 = self.s.uvec(2);
        Ok(self.composite_construct_opt(u2, vec![lo, hi], skip_construct))
    }

    /// This subgroup's chunk index in `0..N` within its guest wave, cached in the entry prologue.
    fn exchange_chunk(&mut self, geom: super::super::super::host::ChunkGeometry) -> R<u32> {
        if geom.chunks == 2 && geom.host_lanes == 32 {
            return self.guest_half().ok_or_else(|| no("split exchange outside a compute half"));
        }
        if let Some(id) = self.mem.exchange.chunk {
            return Ok(id);
        }
        let p = self.logical_index_half(0);
        let u = self.s.u32();
        let sh = self.uc(geom.host_shift());
        let mask = self.uc(geom.chunk_mask());
        let w = self.pre_op(op::SHIFT_RIGHT_LOGICAL, |_| u, &[p, sh]);
        let id = self.pre_op(op::BITWISE_AND, |_| u, &[w, mask]);
        self.mem.exchange.chunk = Some(id);
        Ok(id)
    }

    /// Whether this invocation is lane 0 of its host subgroup, cached in the entry prologue.
    fn exchange_lane_is_zero(&mut self) -> u32 {
        if let Some(id) = self.mem.exchange.lane_is_zero {
            return id;
        }
        let lane = self.builtin_u32(builtin::SUBGROUP_LOCAL_INVOCATION_ID);
        let zero = self.uc(0);
        let b = self.s.bool();
        let id = self.pre_op(op::I_EQUAL, |_| b, &[lane, zero]);
        self.mem.exchange.lane_is_zero = Some(id);
        id
    }

    /// This chunk's own `host_lanes`-bit slice of an emitted guest mask.
    fn own_mask_word_chunk(
        &mut self,
        mask: u32,
        chunk: u32,
        geom: super::super::super::host::ChunkGeometry,
    ) -> u32 {
        let u = self.s.u32();
        if geom.guest_lanes == 32 {
            if geom.chunks == 1 {
                return mask;
            }
            let sh_bits = self.uc(geom.host_shift());
            let bit_off = self.uop(op::SHIFT_LEFT_LOGICAL, chunk, sh_bits);
            let shifted = self.uop(op::SHIFT_RIGHT_LOGICAL, mask, bit_off);
            let lane_bits = self.uc((1u32 << geom.host_lanes) - 1);
            return self.uop(op::BITWISE_AND, shifted, lane_bits);
        }
        if geom.chunks == 2
            && geom.host_lanes == 32
            && let Some(&raw) = self.io.ballot_word.get(&mask)
        {
            return raw;
        }
        let lo = self
            .composite_elem(mask, u, 0)
            .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, u, &[mask, 0]));
        let hi = self
            .composite_elem(mask, u, 1)
            .unwrap_or_else(|| self.o(op::COMPOSITE_EXTRACT, u, &[mask, 1]));
        if geom.chunks == 2 {
            let high = if geom.host_lanes == 32
                && let Some(high) = self.guest_half_high()
            {
                high
            } else {
                let zero = self.uc(0);
                self.icmp(op::I_NOT_EQUAL, chunk, zero)
            };
            return self.sel(u, high, hi, lo);
        }
        let per_u32 = 32 / geom.host_lanes;
        let half_thresh = self.uc(per_u32);
        let in_hi = self.icmp(op::U_GREATER_THAN_EQUAL, chunk, half_thresh);
        let word = self.sel(u, in_hi, hi, lo);
        let sub_mask = self.uc(per_u32 - 1);
        let sub = self.uop(op::BITWISE_AND, chunk, sub_mask);
        let sh_bits = self.uc(geom.host_shift());
        let bit_off = self.uop(op::SHIFT_LEFT_LOGICAL, sub, sh_bits);
        let shifted = self.uop(op::SHIFT_RIGHT_LOGICAL, word, bit_off);
        let lane_bits = self.uc((1u32 << geom.host_lanes) - 1);
        self.uop(op::BITWISE_AND, shifted, lane_bits)
    }

    /// 1:1 SPIR-V emission for `HostOp::WorkgroupBarrier`, toggling the ping-pong slot when its epoch emitted a store.
    pub(in crate::v2::emit_spirv) fn host_barrier(
        &mut self,
        v: ValueId,
        slot: Option<ValueId>,
        scope: HostScope,
        semantics: u32,
    ) -> R<()> {
        let at = self.offset(v);
        let routed = slot.is_some() || scope != HostScope::Workgroup;
        let route_ok = match self.plan.host().model {
            WaveModel::SplitExchange | WaveModel::LanePairs => true,
            WaveModel::Native(_) => slot.is_none() && scope == HostScope::Subgroup,
            WaveModel::WidthIndependent | WaveModel::IndependentHalves | WaveModel::LowHalfLaunched | WaveModel::Threads => false,
        };
        if !matches!(self.m.stage, crate::HwStage::Cs | crate::HwStage::Ms) || (routed && !route_ok) {
            return Err(refuse_at(at, "exchange outside a split compute entry"));
        }
        let exec_scope = if scope == HostScope::Subgroup {
            self.uc(SCOPE_SUBGROUP)
        } else {
            self.uc(SCOPE_WORKGROUP)
        };
        let mem_scope = match self.plan.schedule().device_order.reach(v) {
            Reach::Group if scope == HostScope::Device => SCOPE_WORKGROUP,
            _ => scope.spirv(),
        };
        let (mem_scope, sem) = (self.uc(mem_scope), self.uc(semantics));
        self.f.raw(op::CONTROL_BARRIER, &[exec_scope, mem_scope, sem]);
        if let Some(store_v) = slot {
            match self.mem.exchange.unpublished.take() {
                Some(slot_id) => self.toggle_exchange_slot(slot_id).map_err(|e| located(e, at))?,
                None if self.live[store_v.index()] => {
                    return Err(refuse_at(at, "publish barrier after its scratch epoch was published"));
                }
                // The whole epoch is dead to the emitter: nothing was written, so nothing toggles.
                None => {}
            }
        } else if scope != HostScope::Subgroup && self.mem.exchange.unpublished.is_some() {
            return Err(refuse_at(at, "workgroup barrier before unpublished scratch store"));
        }
        Ok(())
    }

    /// The ring slot after `slot`.
    fn next_vote_slot(&mut self, slot: u32) -> R<u32> {
        if self.plan.host().vote_one_barrier() && !self.plan.route().zero_init_workgroup_memory {
            return Err(no("1-barrier vote without zero-initialized workgroup memory"));
        }
        let (one, mask) = (self.uc(1), self.uc(VOTE_RING_SLOTS - 1));
        let next = self.uop(op::I_ADD, slot, one);
        Ok(self.uop(op::BITWISE_AND, next, mask))
    }

    /// Pointer to the vote dword of ring `slot`.
    fn vote_word(&mut self, slot: u32) -> R<u32> {
        let vote = self.mem.exchange.vote_var.ok_or_else(|| no("rendezvous without vote variable"))?;
        let u = self.s.u32();
        let p = self.s.ptr(storage::WORKGROUP, u);
        Ok(self.o(op::ACCESS_CHAIN, p, &[vote, slot]))
    }

    /// 1:1 SPIR-V emission for `HostOp::VoteClear`: loads the ring slot and, on every lane, zeroes it (2-barrier) or the next one (1-barrier).
    /// A slot is a dword of its own so that this is a store: NVIDIA 620.85.02 can crash compiling a mesh shader with a shared atomic whose result nothing reads.
    pub(in crate::v2::emit_spirv) fn host_vote_clear(&mut self) -> R<u32> {
        let vote_slot = self.mem.exchange.vote_slot_var.ok_or_else(|| no("rendezvous without vote slot"))?;
        let u = self.s.u32();
        let slot = self.o(op::LOAD, u, &[vote_slot]);
        let cleared = if self.plan.host().vote_one_barrier() { self.next_vote_slot(slot)? } else { slot };
        let word = self.vote_word(cleared)?;
        let (scope, relaxed, zero) = (self.uc(SCOPE_WORKGROUP), self.uc(0), self.uc(0));
        self.f.raw(op::ATOMIC_STORE, &[word, scope, relaxed, zero]);
        Ok(slot)
    }

    /// 1:1 SPIR-V emission for `HostOp::VotePublish`: every lane ORs its subgroup's agreed vote bits into its ring slot (idempotent, never under a branch: see `publish_elected`); the value is the slot before it, which the read consumes.
    pub(in crate::v2::emit_spirv) fn host_vote_publish(&mut self, clear: ValueId, take_yes: ValueId, take_no: ValueId) -> R<u32> {
        let slot = self.val(clear);
        let take_yes_id = self.val(take_yes);
        let take_no_id = self.val(take_no);
        let (u, zero, one) = (self.s.u32(), self.uc(0), self.uc(1));
        let (yes_mask, no_mask) = if self.plan.host().vote_per_wave() {
            let geom = self.exchange_geometry()?;
            if geom.guest_waves() > 4 {
                return Err(no("per-wave vote exceeds 4 guest waves"));
            }
            let wave = if self.subgroup_logical() {
                let sg_id = self.builtin_u32(builtin::SUBGROUP_ID);
                let cs = self.uc(geom.chunk_shift());
                self.uop(op::SHIFT_RIGHT_LOGICAL, sg_id, cs)
            } else {
                let idx = self.builtin_u32(builtin::LOCAL_INVOCATION_INDEX);
                let gs = self.uc(geom.guest_shift());
                self.uop(op::SHIFT_RIGHT_LOGICAL, idx, gs)
            };
            let sixteen = self.uc(16);
            (
                self.uop(op::SHIFT_LEFT_LOGICAL, one, wave),
                self.uop(op::SHIFT_LEFT_LOGICAL, sixteen, wave),
            )
        } else {
            (one, self.uc(2))
        };
        let b_yes = self.sel(u, take_yes_id, yes_mask, zero);
        let b_no = self.sel(u, take_no_id, no_mask, zero);
        let bits = self.uop(op::BITWISE_OR, b_yes, b_no);
        let word = self.vote_word(slot)?;
        let (scope, relaxed) = (self.uc(SCOPE_WORKGROUP), self.uc(0));
        Ok(self.o(op::ATOMIC_OR, u, &[word, scope, relaxed, bits]))
    }

    /// 1:1 SPIR-V emission for `HostOp::VoteRead`: atomically reads the ring slot and advances `vote_slot_var`. The bits the publish found are in the slot already; ORing them in only keeps its result read (see `host_vote_clear`).
    pub(in crate::v2::emit_spirv) fn host_vote_read(&mut self, clear: ValueId, publish: ValueId) -> R<u32> {
        let vote_slot = self.mem.exchange.vote_slot_var.ok_or_else(|| no("rendezvous without vote slot"))?;
        let (slot, found) = (self.val(clear), self.val(publish));
        let u = self.s.u32();
        let (scope, relaxed) = (self.uc(SCOPE_WORKGROUP), self.uc(0));
        let word = self.vote_word(slot)?;
        let all = self.o(op::ATOMIC_LOAD, u, &[word, scope, relaxed]);
        let voted = self.uop(op::BITWISE_OR, all, found);
        let next = self.next_vote_slot(slot)?;
        self.f.raw(op::STORE, &[vote_slot, next]);
        Ok(voted)
    }

    /// 1:1 SPIR-V emission for `HostOp::ScratchStore`, returning the dynamic ping-pong `slot_id`.
    pub(in crate::v2::emit_spirv) fn host_scratch_store(&mut self, v: ValueId, offset: u32, kind: ScratchStoreKind) -> R<u32> {
        if !matches!(self.m.stage, crate::HwStage::Cs | crate::HwStage::Ms) || self.plan.host().model != WaveModel::SplitExchange {
            return Err(no("exchange outside a split compute entry"));
        }
        let geom = self.exchange_geometry()?;
        let slot_id = self.load_exchange_slot()?;
        self.mem.exchange.unpublished.get_or_insert(slot_id);
        let region = self.exchange_region_slot(slot_id, offset)?;
        let chunk = self.exchange_chunk(geom)?;
        let lane = self.builtin_u32(builtin::SUBGROUP_LOCAL_INVOCATION_ID);
        let zero = self.uc(0);
        match kind {
            ScratchStoreKind::MaskWords { mask } => {
                let mask_val = self.val(mask);
                let own = self.own_mask_word_chunk(mask_val, chunk, geom);
                let leader = self.exchange_lane_is_zero();
                let word = self.uop(op::I_ADD, region, chunk);
                self.publish_elected(leader, word, &[own])?;
            }
            ScratchStoreKind::LaneScalar { src, lane: k_val, dwords } => {
                let ty = self.value(src).ty;
                let x = self.val(src);
                let words = self.lane_words(x, ty)?;
                if words.len() != dwords as usize {
                    return Err(no("exchanged value width"));
                }
                let k = self.val(k_val);
                let (target_chunk, same_lane) = if let Some(lit) = self.literal(k) {
                    let tc = self.uc((lit >> geom.host_shift()) & geom.chunk_mask());
                    let tl = lit & geom.host_lane_mask();
                    let sl = if tl == 0 {
                        self.exchange_lane_is_zero()
                    } else {
                        let target_lane = self.uc(tl);
                        self.icmp(op::I_EQUAL, lane, target_lane)
                    };
                    (tc, sl)
                } else {
                    let (hshift, cmask, lmask) = (
                        self.uc(geom.host_shift()),
                        self.uc(geom.chunk_mask()),
                        self.uc(geom.host_lane_mask()),
                    );
                    let target_chunk_raw = self.uop(op::SHIFT_RIGHT_LOGICAL, k, hshift);
                    let tc = self.uop(op::BITWISE_AND, target_chunk_raw, cmask);
                    let target_lane = self.uop(op::BITWISE_AND, k, lmask);
                    (tc, self.icmp(op::I_EQUAL, lane, target_lane))
                };
                let same_chunk = self.icmp(op::I_EQUAL, chunk, target_chunk);
                let is_target = self.band(same_chunk, same_lane);
                self.publish_elected(is_target, region, &words)?;
            }
            ScratchStoreKind::FirstLane { src, exec, dwords } => {
                let ty = self.value(src).ty;
                let x = self.val(src);
                let words = self.lane_words(x, ty)?;
                if words.len() != dwords as usize {
                    return Err(no("exchanged value width"));
                }
                let exec_val = self.lane_mask(v, exec)?;
                let own_exec = self.own_mask_word_chunk(exec_val, chunk, geom);
                let (u, i32_ty) = (self.s.u32(), self.s.i32());
                let lsb_i = self.g(glsl::FIND_I_LSB, i32_ty, &[own_exec]);
                let lsb = self.bitcast(u, lsb_i);
                let empty = self.icmp(op::I_EQUAL, own_exec, zero);
                let pick = self.sel(u, empty, zero, lsb);
                let is_pick = self.icmp(op::I_EQUAL, lane, pick);
                let exec_word = self.uop(op::I_ADD, region, chunk);
                let k = self.uc(dwords);
                let chunk_off = self.uop(op::I_MUL, chunk, k);
                let mw = self.uc(geom.mask_words());
                let val_off = self.uop(op::I_ADD, chunk_off, mw);
                let val_base = self.uop(op::I_ADD, region, val_off);
                self.publish_elected(is_pick, exec_word, &[own_exec])?;
                self.publish_elected(is_pick, val_base, &words)?;
            }
            ScratchStoreKind::Lanes { src, exec, dwords } => {
                let ty = self.value(src).ty;
                let x = self.val(src);
                let words = self.lane_words(x, ty)?;
                if words.len() != dwords as usize {
                    return Err(no("exchanged value width"));
                }
                let me = self.lane_id_half(0);
                let k = self.uc(dwords);
                let at = self.uop(op::I_MUL, me, k);
                let mw = self.uc(geom.mask_words());
                let at = self.uop(op::I_ADD, at, mw);
                let at = self.uop(op::I_ADD, region, at);
                for (i, w) in words.into_iter().enumerate() {
                    let p = self.scratch_offset(at, i as u32);
                    self.scratch_store(p, w)?;
                }
                let exec_val = self.lane_mask(v, exec)?;
                let own = self.own_mask_word_chunk(exec_val, chunk, geom);
                let leader = self.exchange_lane_is_zero();
                let word = self.uop(op::I_ADD, region, chunk);
                self.publish_elected(leader, word, &[own])?;
            }
        }
        Ok(slot_id)
    }

    /// The dwords a lane publishes of a value of `ty`.
    fn lane_words(&mut self, x: u32, ty: Ty) -> R<Vec<u32>> {
        if ty == Ty::BOOL {
            return Ok(vec![self.bits32(x, ty)?]);
        }
        let chunks = self.chunks(x, ty)?;
        self.words(&chunks)
    }

    /// 1:1 SPIR-V emission for `HostOp::ScratchLoad`, reading from the ping-pong slot published by `slot`.
    pub(in crate::v2::emit_spirv) fn host_scratch_load(
        &mut self,
        v: ValueId,
        slot: ValueId,
        kind: ScratchLoadKind,
    ) -> R<u32> {
        let byte_offset = match self.value(slot).op {
            Op::Host(HostOp::ScratchStore { slot: off, .. }) => off,
            _ => return Err(no("scratch load without matching scratch store")),
        };
        let geom = self.exchange_geometry()?;
        let slot_id = self.val(slot);
        let region = self.exchange_region_slot(slot_id, byte_offset)?;
        match kind {
            ScratchLoadKind::MaskWords { op, extra } => {
                if let MaskOp::Half { high } = op
                    && geom.guest_lanes == 64
                    && geom.host_lanes == 32
                {
                    let at = self.scratch_offset(region, u32::from(high));
                    return self.scratch_load(at);
                }
                let mask = self.scratch_mask(region, geom, !matches!(op, MaskOp::ToBits))?;
                let args = match extra {
                    Some(e) => [v, e],
                    None => [v, v],
                };
                let n = if extra.is_some() { 2 } else { 1 };
                self.mask_with_override(op, &args[..n], Some((v, mask)))
            }
            ScratchLoadKind::LaneScalar { dwords } => {
                let mut words = Vec::with_capacity(dwords as usize);
                for i in 0..dwords {
                    let p = self.scratch_offset(region, i);
                    words.push(self.scratch_load(p)?);
                }
                let ty = self.value(v).ty;
                if ty == Ty::BOOL {
                    self.from_bits32(words[0], ty)
                } else {
                    self.from_words(&words, ty)
                }
            }
            ScratchLoadKind::FirstLane { dwords } => {
                let (u, zero) = (self.s.u32(), self.uc(0));
                let n = geom.chunks;
                let mut exec_words = Vec::with_capacity(n as usize);
                for c in 0..n {
                    let at = if c == 0 {
                        region
                    } else {
                        let kc = self.uc(c);
                        self.uop(op::I_ADD, region, kc)
                    };
                    exec_words.push(self.scratch_load(at)?);
                }
                let mw = self.uc(geom.mask_words());
                let vals_base = self.uop(op::I_ADD, region, mw);
                let mut per_chunk_words: Vec<Vec<u32>> = Vec::with_capacity(n as usize);
                for c in 0..n {
                    let c_base = if c == 0 {
                        vals_base
                    } else {
                        let off = self.uc(c * dwords);
                        self.uop(op::I_ADD, vals_base, off)
                    };
                    let mut cw = Vec::with_capacity(dwords as usize);
                    for i in 0..dwords {
                        let p = self.scratch_offset(c_base, i);
                        cw.push(self.scratch_load(p)?);
                    }
                    per_chunk_words.push(cw);
                }
                let mut words = per_chunk_words[0].clone();
                if n == 2 {
                    let lo_empty = self.icmp(op::I_EQUAL, exec_words[0], zero);
                    let hi_any = self.icmp(op::I_NOT_EQUAL, exec_words[1], zero);
                    let use_hi = self.band(lo_empty, hi_any);
                    for i in 0..dwords as usize {
                        words[i] = self.sel(u, use_hi, per_chunk_words[1][i], per_chunk_words[0][i]);
                    }
                } else if n > 2 {
                    words = per_chunk_words[(n - 1) as usize].clone();
                    for c in (0..n - 1).rev() {
                        let active = self.icmp(op::I_NOT_EQUAL, exec_words[c as usize], zero);
                        for i in 0..dwords as usize {
                            words[i] = self.sel(u, active, per_chunk_words[c as usize][i], words[i]);
                        }
                    }
                }
                let ty = self.value(v).ty;
                if ty == Ty::BOOL {
                    self.from_bits32(words[0], ty)
                } else {
                    self.from_words(&words, ty)
                }
            }
            ScratchLoadKind::Lanes { op, src, index, dwords } => {
                let lanes = ScratchLanes {
                    source: src,
                    region,
                    dwords,
                    mask_words: geom.mask_words(),
                    guest_lane_mask: geom.guest_lane_mask(),
                };
                match op {
                    LaneOp::Read => {
                        self.require_native_masks()?;
                        let l = self.val(index);
                        self.scratch_lane(lanes, l)
                    }
                    LaneOp::Bpermute => {
                        self.require_native_masks()?;
                        let addr = self.val(index);
                        let me = self.lane_id_half(0);
                        let (two, m31, half) = (self.uc(2), self.uc(31), self.uc(!31));
                        let l = self.uop(op::SHIFT_RIGHT_LOGICAL, addr, two);
                        let l = self.uop(op::BITWISE_AND, l, m31);
                        let base = self.uop(op::BITWISE_AND, me, half);
                        let s = self.uop(op::BITWISE_OR, base, l);
                        self.scratch_lane(lanes, s)
                    }
                    _ => Err(no("exchanged lane op")),
                }
            }
        }
    }

    /// Guest lane `lane & guest_lane_mask` of a `Lanes` site's source, from scratch.
    fn scratch_lane(&mut self, x: ScratchLanes, lane: u32) -> R<u32> {
        let mask = self.uc(x.guest_lane_mask);
        let l = self.uop(op::BITWISE_AND, lane, mask);
        let k = self.uc(x.dwords);
        let at = self.uop(op::I_MUL, l, k);
        let mw = self.uc(x.mask_words);
        let at = self.uop(op::I_ADD, at, mw);
        let at = self.uop(op::I_ADD, x.region, at);
        let mut words = Vec::new();
        for i in 0..x.dwords {
            let p = self.scratch_offset(at, i);
            words.push(self.scratch_load(p)?);
        }
        let ty = self.value(x.source).ty;
        if ty == Ty::BOOL {
            return self.from_bits32(words[0], ty);
        }
        self.from_words(&words, ty)
    }

    fn broadcast_slot_ty(&mut self, dwords: u32) -> u32 {
        let u = self.s.u32();
        if dwords == 1 {
            u
        } else {
            let n = self.uc(dwords);
            self.s.ty(TypeKey::Array(u, n, None))
        }
    }

    fn broadcast_slot_var(&mut self, slot: u32, dwords: u32) -> R<u32> {
        if dwords == 0 {
            return Err(no("broadcast slot without a width"));
        }
        if let Some(&(var, existing)) = self.mem.broadcast_slots.get(&slot) {
            if existing != dwords {
                return Err(no("broadcast slot width mismatch"));
            }
            return Ok(var);
        }
        let slot_ty = self.broadcast_slot_ty(dwords);
        let var = self.s.global(storage::WORKGROUP, slot_ty);
        self.mem.broadcast_slots.insert(slot, (var, dwords));
        Ok(var)
    }

    fn broadcast_words(&mut self, x: u32, ty: Ty) -> R<Vec<u32>> {
        if matches!(ty, Ty::S(_)) && ty.bits().is_some_and(|b| b <= 32) {
            return Ok(vec![self.bits32(x, ty)?]);
        }
        let chunks = self.chunks(x, ty)?;
        self.words(&chunks)
    }

    fn from_broadcast_words(&mut self, words: &[u32], ty: Ty) -> R<u32> {
        if matches!(ty, Ty::S(_)) && ty.bits().is_some_and(|b| b <= 32) {
            return self.from_bits32(words[0], ty);
        }
        self.from_words(words, ty)
    }

    pub(in crate::v2::emit_spirv) fn leader_broadcast_store(
        &mut self,
        after: EffectId,
        slot: u32,
        value: ValueId,
    ) -> R<()> {
        let ty = self.value(value).ty;
        let dwords = u32::from(ty.dwords().ok_or_else(|| no("broadcast slot without a width"))?);
        let var = self.broadcast_slot_var(slot, dwords)?;
        let val = self.val(value);
        let words = self.broadcast_words(val, ty)?;
        if words.len() != dwords as usize {
            return Err(no("broadcast slot width mismatch"));
        }
        let stored = if dwords == 1 {
            words[0]
        } else {
            let slot_ty = self.broadcast_slot_ty(dwords);
            self.o(op::COMPOSITE_CONSTRUCT, slot_ty, &words)
        };
        self.f.raw(op::STORE, &[var, stored]);
        self.layout.broadcasts.push((after.0, var));
        Ok(())
    }

    pub(in crate::v2::emit_spirv) fn leader_broadcast_load(&mut self, v: ValueId, slot: u32) -> R<u32> {
        let ty = self.value(v).ty;
        let dwords = u32::from(ty.dwords().ok_or_else(|| no("broadcast slot without a width"))?);
        let var = self.broadcast_slot_var(slot, dwords)?;
        let u = self.s.u32();
        if dwords == 1 {
            let word = self.o(op::LOAD, u, &[var]);
            return self.from_broadcast_words(&[word], ty);
        }
        let slot_ty = self.broadcast_slot_ty(dwords);
        let loaded = self.o(op::LOAD, slot_ty, &[var]);
        let mut words = Vec::with_capacity(dwords as usize);
        for i in 0..dwords {
            words.push(self.o(op::COMPOSITE_EXTRACT, u, &[loaded, i]));
        }
        self.from_broadcast_words(&words, ty)
    }
}
