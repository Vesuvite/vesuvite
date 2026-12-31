use super::*;
use super::d3_buffer::{SSBO_KINDS, ssbo_copy_module, read_by_index, ssbo_copy_module_at, ssbo_copy_module_with};
use super::super::super::super::cfg::{BlockId, StructuredNode, Terminator};
use super::super::super::Emitter;
use crate::ResourceType;
use vesuvite_gpu_abi::view_record::STRIDE_MASK;

/// LCA hoist fixtures: table slot 0 at user data 0; `LocalId.x` and entries 0 and 1 in the entry block.
pub(super) struct TableCfg {
    pub(super) b: super::super::super::super::wave::build::Build,
    pub(super) lid: ValueId,
    pub(super) zero: ValueId,
    pub(super) one: ValueId,
}

impl TableCfg {
    pub(super) fn new(pairs: bool) -> Self {
        use super::super::super::super::wave::build::Build;
        let mut b = if pairs { Build::cs(Width::W64, [128, 1, 1]) } else { Build::cs(Width::W32, [32, 1, 1]) };
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        Self { b, lid, zero, one }
    }

    /// New blocks, each with its own effect chain.
    pub(super) fn blocks<const N: usize>(&mut self) -> [usize; N] {
        [(); N].map(|_| {
            let k = self.b.block();
            self.b.effect_phi(k);
            k
        })
    }

    /// Copy byte `LocalId.x` of entry `src_index` (SRC) to byte `LocalId.x + 256 k` of entry `dst_index` (DST), masked by `lanes`.
    pub(super) fn copy_to(&mut self, block: usize, src_index: ValueId, dst_index: ValueId, k: i32, lanes: Option<ValueId>) {
        let desc = |index, kind| Op::Descriptor(ResourceProvenance::Table { slot: 0, index, bounds: TableBounds::Header, kind });
        let src = self.b.value(block, Ty::Desc(DescKind::Buffer), desc(src_index, ResourceType::Srv));
        let lid = self.lid;
        let at = |op: Op, d: ValueId, constant: i32| {
            let Op::Mem(mut a) = op else { unreachable!() };
            a.descriptor = Some(d);
            a.address = Address::Offset { index: None, offset: Some(lid), soffset: None, constant };
            if let Some(l) = lanes {
                a.lanes = ExecMask(l);
            }
            Op::Mem(a)
        };
        let load = self.b.effect(block, |after| at(access(MemOp::Load, after.0.0, 0, &[], Some(Ty::U32)), src, 0));
        let x = self.b.value(block, Ty::U32, Op::Loaded(EffectId(load)));
        let dst = self.b.value(block, Ty::Desc(DescKind::Buffer), desc(dst_index, ResourceType::Uav));
        self.b.effect(block, |after| at(access(MemOp::Store, after.0.0, 0, &[x.0], None), dst, 256 * k));
    }

    /// Copy byte `LocalId.x` of entry `index` (SRC) to byte `LocalId.x + 256 k` of entry 1 (DST), masked by `lanes`.
    pub(super) fn copy(&mut self, block: usize, index: ValueId, k: i32, lanes: Option<ValueId>) {
        let one = self.one;
        self.copy_to(block, index, one, k, lanes);
    }

    pub(super) fn seal_with(
        mut self,
        regions: Vec<StructuredNode>,
        pairs: bool,
        convergence: Option<Convergence>,
        opts: impl FnOnce(&mut V2Options),
    ) -> WavePlan {
        self.b.close_effect_phis();
        self.b.m.regions = regions;
        self.b.m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
        self.b.m.verify().unwrap_or_else(|e| panic!("{e:?}"));
        let values = self.b.m.values.clone();
        let m = self.b.m;
        let edit = move |into: &mut Module, o: &mut V2Options, r: &mut RouteRequest| {
            *into = m;
            opts(o);
            r.convergence = convergence.unwrap_or(r.convergence);
        };
        if pairs { lane_pairs_routed(values, edit) } else { compute_with(values, edit) }
    }

    pub(super) fn seal(self, regions: Vec<StructuredNode>, pairs: bool, convergence: Option<Convergence>) -> WavePlan {
        self.seal_with(regions, pairs, convergence, |_| {})
    }
}

/// Encode, check and validate; verify every guest lane executes exactly the copies `copies` names.
fn hoisted_copies(p: &WavePlan, copies: &[u64]) -> Encoded {
    let out = Emitter.encode(p).unwrap_or_else(|e| panic!("{e:?}"));
    checked_and_valid(p, &out);
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&out.words, "vulkan1.3").unwrap_or_else(|e| panic!("{e}"));
    }
    for lane in [0u64, 5, 30] {
        let lens = |_: u64| 1 << 20;
        let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: false };
        let t = spv_eval::run(&out.words, &host);
        let guests = if p.module().guest == Width::W64 { vec![lane, lane + 32] } else { vec![lane] };
        let mut want: Vec<(u64, u64, u32)> = guests
            .iter()
            .flat_map(|&g| copies.iter().map(move |&k| (ssbo_host::DST, (g + 256 * k) / 4, ssbo_host::word(ssbo_host::SRC, g / 4))))
            .collect();
        let mut got = t.writes.clone();
        want.sort_unstable();
        want.dedup();
        got.sort_unstable();
        got.dedup();
        assert_eq!(got, want, "lane {lane}");
    }
    out
}

/// `if (c) copy 1 else copy 2; copy 3` reading entry 0 in each arm and the merge, never in the header.
pub(super) fn hoist_diamond(pairs: bool, c: u64) -> WavePlan {
    let mut t = TableCfg::new(pairs);
    let cond = t.b.value(0, Ty::BOOL, Op::Bits(c));
    let [yes, no, merge] = t.blocks();
    t.b.branch(0, cond, yes, no);
    t.b.jump(yes, merge);
    t.b.jump(no, merge);
    let zero = t.zero;
    t.copy(yes, zero, 1, None);
    t.copy(no, zero, 2, None);
    t.copy(merge, zero, 3, None);
    let n = |b| StructuredNode::Block(BlockId(b));
    t.seal(vec![StructuredNode::If { header: BlockId(0), yes: vec![n(yes)], no: vec![n(no)], merge: BlockId(merge) }, StructuredNode::Return(BlockId(merge))], pairs, None)
}

/// Sibling arms and their merge execute the selected table reads and copies accurately.
#[test]
fn sibling_table_and_meta_reads_hoist_once_to_their_lowest_common_dominator() {
    for (c, copies) in [(1, [1, 3]), (0, [2, 3])] {
        hoisted_copies(&hoist_diamond(false, c), &copies);
    }
}

/// Under lane pairs, sibling arms and their merge copy both guest halves accurately.
#[test]
fn lane_pair_halves_hoist_apart() {
    for (c, copies) in [(1, [1, 3]), (0, [2, 3])] {
        hoisted_copies(&hoist_diamond(true, c), &copies);
    }
}

/// An index joined by a phi at a merge resolves and copies accurately in subsequent sibling arms.
#[test]
fn phi_defined_indices_hoist_no_higher_than_their_definition() {
    let mut t = TableCfg::new(false);
    let cond = t.b.value(0, Ty::BOOL, Op::Bits(1));
    let [a, b, join, yes, no, merge] = t.blocks();
    t.b.branch(0, cond, a, b);
    t.b.jump(a, join);
    t.b.jump(b, join);
    let (za, zb) = (t.b.value(a, Ty::U32, Op::Bits(0)), t.b.value(b, Ty::U32, Op::Bits(0)));
    let index = t.b.phi(join, Ty::U32);
    t.b.set_phi(index, vec![(super::super::super::super::wave::build::edge_id(a, 0), za), (super::super::super::super::wave::build::edge_id(b, 0), zb)]);
    t.b.branch(join, cond, yes, no);
    t.b.jump(yes, merge);
    t.b.jump(no, merge);
    t.copy(yes, index, 1, None);
    t.copy(no, index, 2, None);
    let n = |x| StructuredNode::Block(BlockId(x));
    let p = t.seal(
        vec![
            StructuredNode::If { header: BlockId(0), yes: vec![n(a)], no: vec![n(b)], merge: BlockId(join) },
            StructuredNode::If { header: BlockId(join), yes: vec![n(yes)], no: vec![n(no)], merge: BlockId(merge) },
            StructuredNode::Return(BlockId(merge)),
        ],
        false,
        None,
    );
    hoisted_copies(&p, &[1]);
}

/// `if (c) { do { if (1) copy 1 else copy 2 } while (++i < 2) } else copy 3`: table copies in loops and sibling branches execute accurately.
#[test]
fn loop_reads_hoist_inside_the_loop_only() {
    use super::super::super::super::wave::build::{args, cmp_lt, edge_id};
    for (c, copies) in [(1, [1]), (0, [3])] {
        let mut t = TableCfg::new(false);
        let outer = t.b.value(0, Ty::BOOL, Op::Bits(c));
        let cond = t.b.value(0, Ty::BOOL, Op::Bits(1));
        let bound = t.b.value(0, Ty::U32, Op::Bits(2));
        let [pre, head, body, yes, no, test, latch, brk, cont, after, other, last] = t.blocks();
        t.b.branch(0, outer, pre, other);
        t.b.jump(pre, head);
        let i = t.b.phi(head, Ty::U32);
        t.b.jump(head, body);
        t.b.branch(body, cond, yes, no);
        t.b.jump(yes, test);
        t.b.jump(no, test);
        let next = t.b.value(test, Ty::U32, Op::Int(IntOp::Add, args(&[i, t.one])));
        let stay = t.b.value(test, Ty::BOOL, cmp_lt(next, bound));
        t.b.branch(test, stay, latch, brk);
        t.b.jump(latch, cont);
        let to = |x: usize| super::super::super::super::cfg::Edge { to: BlockId(x), exec: ExecMask(ValueId(0)) };
        t.b.m.blocks[brk].terminator = Terminator::Break(to(after));
        t.b.m.blocks[cont].terminator = Terminator::Continue(to(head));
        t.b.set_phi(i, vec![(edge_id(pre, 0), t.zero), (edge_id(cont, 0), next)]);
        t.b.jump(after, last);
        t.b.jump(other, last);
        let zero = t.zero;
        t.copy(yes, zero, 1, None);
        t.copy(no, zero, 2, None);
        t.copy(other, zero, 3, None);
        let n = |x| StructuredNode::Block(BlockId(x));
        let looped = StructuredNode::Loop {
            header: BlockId(head),
            body: vec![
                StructuredNode::If { header: BlockId(body), yes: vec![n(yes)], no: vec![n(no)], merge: BlockId(test) },
                StructuredNode::If { header: BlockId(test), yes: vec![], no: vec![StructuredNode::Break(BlockId(brk))], merge: BlockId(latch) },
                n(latch),
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: vec![],
            continuing: BlockId(cont),
            merge: BlockId(after),
        };
        let regions = vec![
            StructuredNode::If { header: BlockId(0), yes: vec![n(pre), looped, n(after)], no: vec![n(other)], merge: BlockId(last) },
            StructuredNode::Return(BlockId(last)),
        ];
        let p = t.seal(regions, false, None);
        hoisted_copies(&p, &copies);
    }
}

/// `copy 1; do { copy 2 } while (++i < 2); copy 3`: pre-loop, loop-body, and post-loop table copies execute accurately natively and under lane pairs.
fn pre_loop_reuse(pairs: bool) {
    use super::super::super::super::wave::build::{args, cmp_lt, edge_id};
    let mut t = TableCfg::new(pairs);
    let bound = t.b.value(0, Ty::U32, Op::Bits(2));
    let [head, body, latch, brk, cont, after] = t.blocks();
    t.b.jump(0, head);
    let i = t.b.phi(head, Ty::U32);
    t.b.jump(head, body);
    let next = t.b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[i, t.one])));
    let stay = t.b.value(body, Ty::BOOL, cmp_lt(next, bound));
    t.b.branch(body, stay, latch, brk);
    t.b.jump(latch, cont);
    let to = |x: usize| super::super::super::super::cfg::Edge { to: BlockId(x), exec: ExecMask(ValueId(0)) };
    t.b.m.blocks[brk].terminator = Terminator::Break(to(after));
    t.b.m.blocks[cont].terminator = Terminator::Continue(to(head));
    t.b.set_phi(i, vec![(edge_id(0, 0), t.zero), (edge_id(cont, 0), next)]);
    let zero = t.zero;
    t.copy(0, zero, 1, None);
    t.copy(body, zero, 2, None);
    t.copy(after, zero, 3, None);
    let n = |x| StructuredNode::Block(BlockId(x));
    let looped = StructuredNode::Loop {
        header: BlockId(head),
        body: vec![
            StructuredNode::If { header: BlockId(body), yes: vec![], no: vec![StructuredNode::Break(BlockId(brk))], merge: BlockId(latch) },
            n(latch),
            StructuredNode::Continue(BlockId(cont)),
        ],
        exit: vec![],
        continuing: BlockId(cont),
        merge: BlockId(after),
    };
    let p = t.seal(vec![n(0), looped, StructuredNode::Return(BlockId(after))], pairs, None);
    hoisted_copies(&p, &[1, 2, 3]);
}

/// Pre-loop, loop-body, and post-loop table copies work both natively and under lane pairs.
#[test]
fn lane_pairs_never_reuse_pre_loop_descriptor_reads_inside_the_loop() {
    pre_loop_reuse(false);
    pre_loop_reuse(true);
}

/// Two masked copies in one block guard every access and copy only on active lanes.
#[test]
fn guarded_readers_in_one_block_share_lookups_and_meta() {
    let mut t = TableCfg::new(false);
    let (lid, zero) = (t.lid, t.zero);
    let bound = t.b.value(0, Ty::U32, Op::Bits(16));
    let small = t.b.value(0, Ty::BOOL, super::super::super::super::wave::build::cmp_lt(lid, bound));
    let mask = t.b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[small])));
    t.copy(0, zero, 1, Some(mask));
    t.copy(0, zero, 2, Some(mask));
    let p = t.seal(vec![StructuredNode::Return(BlockId(0))], false, Some(Convergence::Maximal));
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    checked_and_valid(&p, &out);
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&out.words, "vulkan1.3").unwrap_or_else(|e| panic!("{e}"));
    }
    assert!(out.layout.guards.len() >= 4, "every copy access is guarded: {:?}", out.layout.guards.len());
    for lane in [0u64, 5, 30] {
        let lens = |_: u64| 1 << 20;
        let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: false };
        let tr = spv_eval::run(&out.words, &host);
        let mut want: Vec<(u64, u64, u32)> = if lane < 16 {
            [1u64, 2].into_iter().map(|k| (ssbo_host::DST, (lane + 256 * k) / 4, ssbo_host::word(ssbo_host::SRC, lane / 4))).collect()
        } else {
            Vec::new()
        };
        let mut got = tr.writes.clone();
        want.sort_unstable();
        got.sort_unstable();
        assert_eq!(got, want, "lane {lane}");
    }
}

/// Distinct block-local `Op::Bits` indices in sibling arms and their merge copy accurately.
#[test]
fn distinct_block_local_const_indices_hoist_once_to_lca() {
    for (c, copies) in [(1, [1, 3]), (0, [2, 3])] {
        let mut t = TableCfg::new(false);
        let cond = t.b.value(0, Ty::BOOL, Op::Bits(c));
        let [yes, no, merge] = t.blocks();
        t.b.branch(0, cond, yes, no);
        t.b.jump(yes, merge);
        t.b.jump(no, merge);
        for (b, k) in [(yes, 1), (no, 2), (merge, 3)] {
            let k0 = t.b.value(b, Ty::U32, Op::Bits(0));
            let k1 = t.b.value(b, Ty::U32, Op::Bits(1));
            t.copy_to(b, k0, k1, k, None);
        }
        let n = |b| StructuredNode::Block(BlockId(b));
        let p = t.seal(
            vec![
                StructuredNode::If { header: BlockId(0), yes: vec![n(yes)], no: vec![n(no)], merge: BlockId(merge) },
                StructuredNode::Return(BlockId(merge)),
            ],
            false,
            None,
        );
        hoisted_copies(&p, &copies);
    }
}

/// `ResourceProvenance::Heap` raw buffer slot-meta reads hoist to their same-loop LCA across siblings and guards.
#[test]
fn heap_buffer_meta_reads_hoist_to_lca_across_siblings_and_guards() {
    let heap_copy = |t: &mut TableCfg, block: usize, k: i32, lanes: Option<ValueId>| {
        let idx = t.b.value(block, Ty::U32, Op::Bits(ssbo_host::SRC));
        let desc = t.b.value(block, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Heap { index: idx, kind: ResourceType::Uav }));
        let lid = t.lid;
        let at = |op: Op, constant: i32| {
            let Op::Mem(mut a) = op else { unreachable!() };
            a.descriptor = Some(desc);
            a.address = Address::Offset { index: None, offset: Some(lid), soffset: None, constant };
            if let Some(l) = lanes {
                a.lanes = ExecMask(l);
            }
            Op::Mem(a)
        };
        let load = t.b.effect(block, |after| at(access(MemOp::Load, after.0.0, 0, &[], Some(Ty::U32)), 0));
        let x = t.b.value(block, Ty::U32, Op::Loaded(EffectId(load)));
        t.b.effect(block, |after| at(access(MemOp::Store, after.0.0, 0, &[x.0], None), 256 * k));
    };
    for (c, copies) in [(1u64, [1u64, 3]), (0, [2, 3])] {
        let mut t = TableCfg::new(false);
        let cond = t.b.value(0, Ty::BOOL, Op::Bits(c));
        let [yes, no, merge] = t.blocks();
        t.b.branch(0, cond, yes, no);
        t.b.jump(yes, merge);
        t.b.jump(no, merge);
        heap_copy(&mut t, yes, 1, None);
        heap_copy(&mut t, no, 2, None);
        heap_copy(&mut t, merge, 3, None);
        let n = |b| StructuredNode::Block(BlockId(b));
        let p = t.seal(
            vec![
                StructuredNode::If { header: BlockId(0), yes: vec![n(yes)], no: vec![n(no)], merge: BlockId(merge) },
                StructuredNode::Return(BlockId(merge)),
            ],
            false,
            None,
        );
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
        checked_and_valid(&p, &out);
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&out.words, "vulkan1.3").unwrap_or_else(|e| panic!("{e}"));
        }
        for lane in [0u64, 5, 30] {
            let lens = |_: u64| 1 << 20;
            let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: false };
            let tr = spv_eval::run(&out.words, &host);
            let mut want: Vec<(u64, u64, u32)> = copies.iter().map(|&k| (ssbo_host::SRC, (lane + 256 * k) / 4, ssbo_host::word(ssbo_host::SRC, lane / 4))).collect();
            let mut got = tr.writes.clone();
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(got, want, "c={c} lane={lane}");
        }
    }
    let mut t = TableCfg::new(false);
    let lid = t.lid;
    let bound = t.b.value(0, Ty::U32, Op::Bits(16));
    let small = t.b.value(0, Ty::BOOL, super::super::super::super::wave::build::cmp_lt(lid, bound));
    let mask = t.b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[small])));
    heap_copy(&mut t, 0, 1, Some(mask));
    heap_copy(&mut t, 0, 2, Some(mask));
    let p = t.seal(vec![StructuredNode::Return(BlockId(0))], false, Some(Convergence::Maximal));
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    checked_and_valid(&p, &out);
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&out.words, "vulkan1.3").unwrap_or_else(|e| panic!("{e}"));
    }
    assert!(out.layout.guards.len() >= 4, "every guarded Heap access is guarded: {}", out.layout.guards.len());
}

/// Cross-module-block dominance reuses a view's record without CSE'ing word `OpAccessChain`.
#[test]
fn cross_module_block_reuses_desc_meta_without_cse_access_chain() {
    let mut t = TableCfg::new(false);
    let [next] = t.blocks();
    t.b.jump(0, next);
    let desc = |t: &mut TableCfg, b: usize, idx: u64, kind: ResourceType| {
        let k = t.b.value(b, Ty::U32, Op::Bits(idx));
        t.b.value(b, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: k, bounds: TableBounds::Header, kind }))
    };
    let lid = t.lid;
    let at = |op: Op, d: ValueId| {
        let Op::Mem(mut a) = op else { unreachable!() };
        a.descriptor = Some(d);
        a.address = Address::Offset { index: None, offset: Some(lid), soffset: None, constant: 0 };
        Op::Mem(a)
    };
    let src0 = desc(&mut t, 0, 0, ResourceType::Srv);
    let load0 = t.b.effect(0, |after| at(access(MemOp::Load, after.0.0, 0, &[], Some(Ty::U32)), src0));
    let x0 = t.b.value(0, Ty::U32, Op::Loaded(EffectId(load0)));
    let src1 = desc(&mut t, next, 0, ResourceType::Srv);
    let load1 = t.b.effect(next, |after| at(access(MemOp::Load, after.0.0, 0, &[], Some(Ty::U32)), src1));
    let x1 = t.b.value(next, Ty::U32, Op::Loaded(EffectId(load1)));
    let sum = t.b.value(next, Ty::U32, Op::Int(IntOp::Add, Args::new(&[x0, x1])));
    let dst = desc(&mut t, next, 1, ResourceType::Uav);
    t.b.effect(next, |after| at(access(MemOp::Store, after.0.0, 0, &[sum.0], None), dst));
    let p = t.seal_with(
        vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(next))],
        false,
        None,
        |o| o.robust_ssbo_loads = true,
    );
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    checked_and_valid(&p, &out);
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&out.words, "vulkan1.3").unwrap_or_else(|e| panic!("{e}"));
    }
    for lane in [0u64, 5, 30] {
        let lens = |_: u64| 1 << 20;
        let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: true };
        let tr = spv_eval::run(&out.words, &host);
        assert_eq!(tr.writes, vec![(ssbo_host::DST, lane / 4, ssbo_host::word(ssbo_host::SRC, lane / 4).wrapping_mul(2))], "lane={lane}");
    }
}

/// A structured index whose `index * stride` or `+ byte` overflows u32 reads zero instead of a wrapped dword.
#[test]
fn structured_loads_whose_stride_product_overflows_read_zero() {
    for kind in SSBO_KINDS {
        for pairs in [false, true] {
            let copy = ssbo_copy_module(kind, MemSpace::Buffer, 1, 0, pairs, FloatContract::Exact);
            let p = read_by_index(&copy);
            let out = Emitter.encode(&p).unwrap();
            let guests = |lane: u64| if pairs { vec![lane, lane + 32] } else { vec![lane] };
            for (lane, stride, len) in [(1u64, 0x1000u32, 8u64), (3, 0x1800, 1 << 30), (31, STRIDE_MASK - 7, 8), (2, 4, 1 << 22), (1, 0x7c, 1 << 30), (1, 8, 8), (0, STRIDE_MASK - 7, 4)] {
                let lens = move |s: u64| if s == ssbo_host::SRC { len } else { 1 << 20 };
                let host = spv_eval::Host {
                    lane,
                    push: &ssbo_host::push,
                    psb: &|a| ssbo_host::psb(a, 0, stride),
                    null: ssbo_host::NULL,
                    len: &lens,
                    word: &ssbo_host::word,
                    rba2: false,
                };
                let t = spv_eval::run(&out.words, &host);
                let mut own = Vec::new();
                for g in guests(lane) {
                    let product = u64::from(stride) * (g << 20);
                    let d = product / 4;
                    let readable = product >> 32 == 0 && d < len;
                    if readable {
                        own.push(d);
                    }
                    let want = if readable { ssbo_host::word(ssbo_host::SRC, d) } else { 0 };
                    assert!(t.writes.contains(&(ssbo_host::DST, g / 4, want)), "{kind:?} guest={g} stride={stride:#x}: {:?}", t.writes);
                }
                for &(s, i) in &t.reads {
                    let fine = match s {
                        ssbo_host::NULL => i == 0,
                        ssbo_host::SRC if kind == ResourceType::Uav => own.contains(&i),
                        ssbo_host::SRC => i < len,
                        _ => false,
                    };
                    assert!(fine, "{kind:?} lane={lane} stride={stride:#x}: read ({s}, {i}) outside {own:?}");
                }
            }
        }
    }
}

#[test]
fn w6c_d3_constant_offset_elides_per_load_bounds() {
    let p_const = ssbo_copy_module_with(ResourceType::Srv, MemSpace::Scalar, 4, 16, false, FloatContract::Exact, true);
    let p_dyn = ssbo_copy_module_with(ResourceType::Srv, MemSpace::Buffer, 4, 16, false, FloatContract::Exact, true);
    let p_unbounded = ssbo_copy_module_at(ResourceType::Srv, MemSpace::Buffer, 4, 16, Some(u64::from(u32::MAX) - 8), false, FloatContract::Exact, true);
    let out_const = Emitter.encode(&p_const).unwrap();
    let out_dyn = Emitter.encode(&p_dyn).unwrap();
    let out_unbounded = Emitter.encode(&p_unbounded).unwrap();
    checked_and_valid(&p_const, &out_const);
    checked_and_valid(&p_dyn, &out_dyn);
    checked_and_valid(&p_unbounded, &out_unbounded);
    for shift in [0u32, 4, 8, 12] {
        let lens = |_: u64| 1 << 20;
        let host = spv_eval::Host { lane: 0, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, shift, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: true };
        let t = spv_eval::run(&out_const.words, &host);
        let base = (16 + u64::from(shift)) / 4;
        let want_reads: Vec<(u64, u64)> = (0..4).map(|k| (ssbo_host::SRC, base + k)).collect();
        assert_eq!(t.reads, want_reads, "shift={shift}");
    }
    // Sentinel boundary: `4 * D3_OOB_SENTINEL_DWORD - 16` with shift 12 stays in-bounds; `- 12` with shift 12 hits sentinel.
    let sentinel = u64::from(D3_OOB_SENTINEL_DWORD);
    for (base_byte, shift, expect_sentinel) in [
        (4 * sentinel - 16, 12u32, false),
        (4 * sentinel - 12, 12u32, true),
        (4 * sentinel - 12, 8u32, false),
    ] {
        let p = ssbo_copy_module_at(ResourceType::Srv, MemSpace::Scalar, 1, 0, Some(base_byte), false, FloatContract::Exact, true);
        let out = Emitter.encode(&p).unwrap();
        let lens = |_: u64| 1 << 20;
        let host = spv_eval::Host { lane: 0, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, shift, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: true };
        let t = spv_eval::run(&out.words, &host);
        let want = if expect_sentinel { sentinel } else { (base_byte + u64::from(shift)) / 4 };
        assert_eq!(t.reads, vec![(ssbo_host::SRC, want)], "base={base_byte:#x} shift={shift}");
    }
}
