use super::*;

fn dead_twin_serial_store() -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let dead = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k4])));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |a| lds_store(a, zero, lid));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();
    (b.m, dead)
}


#[test]
fn f541_stale_pre_opt_schedule_is_refused_and_the_fresh_one_passes() {
    let (m, dead) = dead_twin_serial_store();
    let (plan, enc) = emit_and_validate_lane_pairs(m);
    assert!(!plan.host().lowered_serial_stores.is_empty(), "the store at one address serializes");
    let pre = relower(&plan);
    assert_ne!(pre.high_of(dead), dead, "lowering duplicated the dead varying value");
    assert_eq!(plan.host().high_of(dead), dead, "opt::post swept its unread high twin");
    assert_eq!(pre.module.values.len(), plan.module().values.len() + 1);
    let (barriers, pairs) = (&plan.route().barriers, plan.route().pairs.as_ref());
    let stale = WaveSchedule::lower_host(&pre, barriers, pairs);
    let fresh = WaveSchedule::lower_host(plan.host(), barriers, pairs);
    assert_eq!(plan.schedule(), &fresh, "sealing derives the schedule from the post-opt host module");
    assert_ne!(stale, fresh, "the pre-opt schedule names pre-opt ids");
    let stale_plan = plan.with_schedule_for_test(stale);
    assert_eq!(
        obligation(stale_plan.check_emission(&enc)),
        "emitted instructions disagree with the certified effect trace",
        "stale schedule evidence against the post-opt module is refused"
    );
}

#[test]
fn disable_opt_skips_post_passes_but_still_verifies_and_reschedules() {
    let (m, dead) = dead_twin_serial_store();
    let mut o = paired(caps(Width::W32, true));
    o.disable_opt = true;
    let plan = WavePlan::seal(Wave.lower(on_records(m), o).unwrap());
    let pre = relower(&plan);
    assert_ne!(plan.host().high_of(dead), dead, "no post pass ran");
    assert_eq!(plan.module().values, pre.module.values);
    plan.host().verify().unwrap();
    let fresh = WaveSchedule::lower_host(plan.host(), &plan.route().barriers, plan.route().pairs.as_ref());
    assert_eq!(plan.schedule(), &fresh);
    let enc = Emitter.encode(&plan).unwrap();
    plan.check_emission(&enc).unwrap();
}

#[test]
fn w12_apply_remap_rekeys_host_ids_and_keeps_guest_space_ids() {
    let (m, dead) = dead_twin_serial_store();
    let mut o = paired(caps(Width::W32, true));
    o.disable_opt = true;
    let plan = WavePlan::seal(Wave.lower(on_records(m), o).unwrap());
    let mut host = relower(&plan);
    let old_origin = host.half_origin.clone();
    let old_stores = host.lowered_serial_stores.clone();
    let old_twins = host.high_twin.clone();
    let dead_hi = host.high_of(dead);
    let mut doomed = vec![false; host.module.values.len()];
    doomed[dead_hi.index()] = true;
    let index = crate::v2::opt::remove_mapped(&mut host.module, &doomed).unwrap().unwrap();
    let remap = PostRemap::from_compaction(&index, &[]);
    assert_eq!(obligation(relower(&plan).apply_remap(&remap)), "post remap disagrees with the host arena");
    host.apply_remap(&remap).unwrap();
    host.verify().unwrap();
    assert_eq!(host.half_origin.len(), host.module.values.len());
    for (i, o) in old_origin.iter().enumerate() {
        if let Some(n) = remap.kept(ValueId(i as u32)) {
            assert_eq!(host.half_origin[n.index()], *o, "HalfOrigin (and its guest id) moves with its value");
        }
    }
    for (s, old) in host.lowered_serial_stores.iter().zip(&old_stores) {
        assert_eq!(s.guest_stores, old.guest_stores, "guest-space ids stay unremapped");
        let moved: Vec<ValueId> = old.host_stores.iter().map(|&v| remap.kept(v).unwrap()).collect();
        assert_eq!(s.host_stores, moved);
        assert_eq!(s.elect_pred, remap.kept(old.elect_pred).unwrap());
        assert_eq!(s.remaining, old.remaining.map(|v| remap.kept(v).unwrap()));
    }
    assert!(!host.high_twin.contains_key(&dead), "the swept twin leaves high_twin");
    assert_eq!(host.high_twin.len(), old_twins.len() - 1);
    for (lo, hi) in old_twins.into_iter().filter(|&(lo, _)| lo != dead) {
        assert_eq!(host.high_twin[&remap.kept(lo).unwrap()], remap.kept(hi).unwrap());
    }
    let mut anchored = relower(&plan);
    let anchor = anchored.lowered_serial_stores[0].elect_pred.0;
    let index: Vec<u32> = (0..anchored.module.values.len() as u32)
        .map(|i| match i.cmp(&anchor) {
            std::cmp::Ordering::Less => i,
            std::cmp::Ordering::Equal => u32::MAX,
            std::cmp::Ordering::Greater => i - 1,
        })
        .collect();
    anchored.module.values.pop();
    let drop_anchor = PostRemap::from_compaction(&index, &[]);
    assert_eq!(obligation(anchored.apply_remap(&drop_anchor)), "post remap dropped a lowering anchor");
}

fn shuffle_fixture() -> (Module, ValueId, ValueId) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let data = b.value(0, Ty::U32, Op::Int(IntOp::Or, args(&[lid, k1])));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k2])));
    b.effect(0, |a| lds_store(a, addr, data));
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();
    (b.m, data, lid)
}

/// The native wave32 shuffle fixture sealed, with `data` rewritten to `Shuffle { kind, lid, lane }`.
fn shuffled(kind: crate::v2::ir::ShuffleKind, maximal: bool, lane_bits: u64) -> Result<WavePlan, V2Error> {
    let (m, data, lid) = shuffle_fixture();
    let plan = WavePlan::seal(Wave.lower(on_records(m), options(caps(Width::W32, maximal))).unwrap());
    assert_eq!(plan.model(), WaveModel::Native(Width::W32));
    plan.rewrite_host_for_test(|h| {
        let k = h.module.values.iter().position(|v| v.op == Op::Bits(lane_bits)).map(|i| ValueId(i as u32));
        let lane = k.unwrap_or_else(|| {
            let at = h.module.blocks[0].instructions.iter().position(|&i| i == data).unwrap();
            h.push_value(BlockId(0), at, Value { offset: 0, ty: Ty::U32, op: Op::Bits(lane_bits), guard: None }, SliceOwner::Shared)
        });
        h.module.values[data.index()].op = Op::Host(HostOp::Shuffle { kind, value: lid, lane });
    })
}

#[test]
fn w12_shuffle_verifies_host_width_lanes_convergence_and_slices() {
    use crate::v2::ir::ShuffleKind;
    for kind in [ShuffleKind::Idx, ShuffleKind::Up, ShuffleKind::Down, ShuffleKind::Xor] {
        let plan = shuffled(kind, true, 1).unwrap();
        assert!(plan.module().has_host_ops(), "H2: a shuffle is host-width on a native route");
        assert_eq!(obligation(shuffled(kind, true, 32)), "shuffle lane outside the host subgroup", "H8 {kind:?}");
        assert_eq!(obligation(shuffled(kind, false, 1)), "shuffle without a certified reconvergence mode", "H9 {kind:?}");
    }

    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let gid = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, gid])));
    let first = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[sum])));
    let out = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sum, first])));
    let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k4])));
    b.effect(0, |a| lds_store(a, addr, out));
    b.m.lds_bytes = 2048;
    b.m.verify().unwrap();
    let pairs = || WavePlan::seal(Wave.lower(on_records(clone_module(&b.m)), paired(caps(Width::W32, true))).unwrap());
    let probe = pairs();
    assert_eq!(probe.model(), WaveModel::LanePairs);
    let owner = |v: ValueId| probe.host().origin_of(v).map(|o| o.owner);
    assert_eq!((owner(out), owner(probe.host().high_of(lid)), owner(gid)), (Some(SliceOwner::Slice(0)), Some(SliceOwner::Slice(1)), Some(SliceOwner::Shared)));
    let own_slice = pairs().rewrite_host_for_test(|h| {
        h.module.values[out.index()].op = Op::Host(HostOp::Shuffle { kind: ShuffleKind::Idx, value: lid, lane: gid });
    });
    assert!(own_slice.is_ok(), "a low-slice shuffle of a low-slice value at a shared lane");
    let crossed = pairs().rewrite_host_for_test(|h| {
        let hi = h.high_of(lid);
        h.module.values[out.index()].op = Op::Host(HostOp::Shuffle { kind: ShuffleKind::Idx, value: hi, lane: gid });
    });
    assert_eq!(obligation(crossed), "lane pairs shuffle crosses slices");
}

#[test]
fn w12_shuffle_emits_one_group_non_uniform_shuffle_and_validates() {
    use crate::v2::ir::ShuffleKind;
    for (kind, opcode, capability) in [
        (ShuffleKind::Idx, 345, 65),
        (ShuffleKind::Xor, 346, 65),
        (ShuffleKind::Up, 347, 66),
        (ShuffleKind::Down, 348, 66),
    ] {
        let plan = shuffled(kind, true, 1).unwrap();
        let enc = Emitter.encode(&plan).unwrap();
        plan.check_emission(&enc).unwrap();
        let ops = opcodes(&enc.words);
        let shuffles: Vec<&Vec<u32>> = ops.iter().filter(|(o, _)| (345..=348).contains(o)).map(|(_, a)| a).collect();
        assert_eq!(shuffles.len(), 1, "{kind:?}: one shuffle, nothing synthesized around it");
        assert!(ops.iter().any(|(o, _)| *o == opcode), "{kind:?}");
        assert!(ops.iter().any(|(o, a)| *o == 17 && a == &[capability]), "{kind:?}: capability {capability}");
        assert!(!ops.iter().any(|(o, a)| *o == 17 && a == &[10]), "{kind:?}: no Float64");
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
        }
    }
}

#[test]
fn w12_h4_scratch_stores_fit_their_site_region_and_the_certified_budget() {
    let (m, _) = sparse_first_lane();
    let plan = WavePlan::seal(Wave.lower(on_records(m), options(split_target())).unwrap());
    assert_eq!(plan.model(), WaveModel::SplitExchange);
    let bounds = relower(&plan).scratch.expect("a split route carries its certified scratch");
    assert_eq!(bounds.cap, plan.route().exchange.as_ref().unwrap().bytes);
    assert!(relower(&plan).verify().is_ok());
    let mut tight = relower(&plan);
    tight.scratch = Some(ScratchBounds { cap: bounds.cap - 4, ..bounds });
    assert_eq!(obligation(tight.verify()), "exchange scratch exceeds the certified budget");
    let mut uncertified = relower(&plan);
    uncertified.scratch = None;
    assert_eq!(obligation(uncertified.verify()), "scratch store without certified scratch");
    let mut overlap = relower(&plan);
    let store = overlap.module.values.iter().position(|v| matches!(v.op, Op::Host(HostOp::ScratchStore { .. }))).unwrap();
    let Op::Host(HostOp::ScratchStore { site, kind, .. }) = overlap.module.values[store].op else { unreachable!() };
    let (blk, at) = overlap.module.blocks.iter().enumerate().find_map(|(b, blk)| Some((b, blk.instructions.iter().position(|&i| i.index() == store)?))).unwrap();
    let twin = Value { offset: 0, ty: Ty::U32, op: Op::Host(HostOp::ScratchStore { site, slot: 4, kind }), guard: None };
    overlap.push_value(BlockId(blk), at + 1, twin, SliceOwner::Shared);
    assert_eq!(obligation(overlap.verify()), "scratch site regions overlap");
}

#[test]
fn w12_exchange_scratch_is_recomputed_from_surviving_stores() {
    use crate::v2::certify::resize_exchange;
    let (m, _) = sparse_first_lane();
    let plan = WavePlan::seal(Wave.lower(on_records(m), options(split_target())).unwrap());
    let certified = plan.route().exchange.clone().unwrap();
    let shared = split_target().compute.stage_shared_bytes(crate::HwStage::Cs);
    let remap = plan.execution().remap;
    let mut same = certified.clone();
    resize_exchange(&mut same, plan.module(), remap, shared).unwrap();
    assert_eq!((same.slot_bytes, same.per_wave, same.bytes), (certified.slot_bytes, certified.per_wave, certified.bytes));
    assert!(certified.bytes > 0);
    let is_store = |v: &Value| matches!(v.op, Op::Host(HostOp::ScratchStore { .. }));
    let mut swept = clone_module(plan.module());
    swept.values.iter_mut().filter(|v| is_store(v)).for_each(|v| v.op = Op::Bits(0));
    let mut shrunk = certified.clone();
    resize_exchange(&mut shrunk, &swept, remap, shared).unwrap();
    assert_eq!((shrunk.slot_bytes, shrunk.per_wave, shrunk.bytes), (0, 0, 0), "no surviving publish, no scratch");
    let mut grown = clone_module(plan.module());
    for v in grown.values.iter_mut().filter(|v| is_store(v)) {
        if let Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::FirstLane { src, exec, .. }, site, slot }) = v.op {
            v.op = Op::Host(HostOp::ScratchStore { site, slot, kind: ScratchStoreKind::Lanes { src, exec, dwords: 16 } });
        }
    }
    let mut over = certified.clone();
    assert_eq!(obligation(resize_exchange(&mut over, &grown, remap, shared)), "exchange scratch exceeds shared memory");
}

/// Two `ReadFirst` sites in one sparse block: lowering gives each its own scratch store and publish barrier.
fn sparse_first_lane_pair() -> Module {
    sparse_first_lane_sites(2)
}

/// `sites` summed `ReadFirst` sites of distinct sources in one sparse block, each lowered to its own store and publish.
fn sparse_first_lane_sites(sites: usize) -> Module {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let from = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let above = b.value(0, Ty::BOOL, cmp_lt(from, lane));
    let bits = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[above])));
    let sparse = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bits])));
    let body = b.block();
    b.m.blocks[body].exec = ExecMask(sparse);
    b.jump(0, body);
    b.effect_phi(body);
    let mut sources = vec![lane];
    while sources.len() < sites {
        let prev = *sources.last().unwrap();
        sources.push(b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[prev, from]))));
    }
    let reads: Vec<ValueId> =
        sources.iter().map(|&s| b.value(body, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[s])))).collect();
    let sum = reads[1..].iter().fold(reads[0], |acc, &r| b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[acc, r]))));
    let two = b.value(body, Ty::U32, Op::Bits(2));
    let slot = b.value(body, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(body, |after| lds_store(after, slot, sum));
    b.close_effect_phis();
    b.m.regions = vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(body))];
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();
    b.m
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Batch {
    /// The second publish barrier stays as a plain workgroup barrier.
    Disjoint,
    /// The second publish barrier goes, forwarded to its effect predecessor, as `Coalesce::join` does.
    Joined,
    Overlapping,
    SecondPublishBeforeLoad,
}

/// Batches the block's second store into the first one's publish epoch, as `scratch_coalesce` would.
fn batch_second_publish(h: &mut HostModule, batch: Batch) {
    let geometry = h.scratch.expect("a split route carries its certified scratch").geometry;
    let store_of = |h: &HostModule, v: ValueId| match h.module.values[v.index()].op {
        Op::Host(HostOp::ScratchStore { slot, kind, .. }) => Some((slot, kind)),
        _ => None,
    };
    let (blk, stores) = h
        .module
        .blocks
        .iter()
        .enumerate()
        .map(|(bi, b)| (bi, b.instructions.iter().copied().filter(|&i| store_of(h, i).is_some()).collect::<Vec<_>>()))
        .find(|(_, s)| !s.is_empty())
        .unwrap();
    let [s1, s2, ..] = stores[..] else { panic!("two scratch stores, got {stores:?}") };
    let (slot1, kind1) = store_of(h, s1).unwrap();
    let bar2 = h.module.values.iter().position(|v| matches!(v.op, Op::Host(HostOp::WorkgroupBarrier { slot: Some(s), .. }) if s == s2));
    let bar2 = bar2.expect("the second store's publish barrier");
    let insts = &mut h.module.blocks[blk].instructions;
    insts.retain(|&i| i != s2);
    let at = insts.iter().position(|&i| i == s1).unwrap() + 1;
    insts.insert(at, s2);
    let slot2 = match batch {
        Batch::Overlapping => slot1,
        _ => slot1 + scratch_store_bytes(geometry, kind1).next_multiple_of(4),
    };
    if let Op::Host(HostOp::ScratchStore { slot, .. }) = &mut h.module.values[s2.index()].op {
        *slot = slot2;
    }
    if batch != Batch::SecondPublishBeforeLoad
        && let Op::Host(HostOp::WorkgroupBarrier { slot, .. }) = &mut h.module.values[bar2].op
    {
        *slot = None;
    }
    if batch == Batch::Joined {
        let Op::Host(HostOp::WorkgroupBarrier { after, .. }) = h.module.values[bar2].op else { unreachable!() };
        let b2 = ValueId(bar2 as u32);
        h.module.replace_all_uses(b2, after.0);
        h.module.values[bar2].ty = Ty::U32;
        h.module.values[bar2].op = Op::Bits(0);
    }
    let slot_bytes = scratch_slot_bytes(&h.module, geometry).unwrap();
    h.scratch = Some(ScratchBounds { geometry, cap: geometry.total_scratch_bytes(slot_bytes).unwrap() });
}

#[test]
fn w14_batched_scratch_epoch_verifies_reseals_and_validates() {
    let opts = crate::v2::contracts::V2Options { disable_opt: true, ..options(split_target()) };
    let lowered = || WavePlan::seal(Wave.lower(on_records(sparse_first_lane_pair()), opts).unwrap_or_else(|e| panic!("{e:?}")));
    let plan = lowered();
    assert_eq!(plan.model(), WaveModel::SplitExchange);
    let publishes = |p: &WavePlan| {
        p.module().values.iter().filter(|v| matches!(v.op, Op::Host(HostOp::WorkgroupBarrier { slot: Some(_), .. }))).count()
    };
    assert_eq!(publishes(&plan), 2, "one publish per site before batching");
    let unbatched = plan.route().exchange.as_ref().unwrap().slot_bytes;
    encode_and_validate(&plan, "unbatched");

    let batched = lowered().reseal_host_for_test(|h| batch_second_publish(h, Batch::Disjoint)).unwrap_or_else(|e| panic!("{e:?}"));
    batched.host().verify().unwrap();
    assert_eq!(publishes(&batched), 1, "both stores share one publication");
    let x = batched.route().exchange.as_ref().unwrap();
    assert_eq!(x.slot_bytes, 2 * unbatched, "the slot grows to hold both regions");
    assert_eq!(batched.execution().remap, Remap::SplitScratch { bytes: x.bytes });
    assert_eq!(batched.route().remap, Remap::SplitScratch { bytes: x.bytes });
    assert_eq!(batched.host().scratch.map(|b| b.cap), Some(x.bytes));
    encode_and_validate(&batched, "batched");

    let overlap = lowered().reseal_host_for_test(|h| batch_second_publish(h, Batch::Overlapping));
    assert_eq!(obligation(overlap), "scratch site regions overlap");
    let stale = lowered().reseal_host_for_test(|h| batch_second_publish(h, Batch::SecondPublishBeforeLoad));
    assert_eq!(obligation(stale), "scratch load after its publish epoch retired");
}

/// Redirects every reader of the block's first scratch load to the second, so the first store is dead to the emitter.
fn kill_first_read(h: &mut HostModule) {
    let load_of = |h: &HostModule, store: ValueId| {
        let at = h.module.values.iter().position(|v| matches!(v.op, Op::Host(HostOp::ScratchLoad { slot, .. }) if slot == store));
        ValueId(at.expect("the store's scratch load") as u32)
    };
    let is_store = |h: &HostModule, i: ValueId| matches!(h.module.values[i.index()].op, Op::Host(HostOp::ScratchStore { .. }));
    let stores: Vec<ValueId> =
        h.module.blocks.iter().flat_map(|b| b.instructions.iter().copied()).filter(|&i| is_store(h, i)).collect();
    let (l1, l2) = (load_of(h, stores[0]), load_of(h, stores[1]));
    h.module.replace_all_uses(l1, l2);
}

/// Regression 1: a batched epoch whose first store is dead to the emitter toggles from the live store's slot load.
#[test]
fn w14_batched_epoch_dead_first_store_toggles_from_live_store() {
    let opts = crate::v2::contracts::V2Options { disable_opt: true, ..options(split_target()) };
    let lowered = || WavePlan::seal(Wave.lower(on_records(sparse_first_lane_sites(3)), opts).unwrap_or_else(|e| panic!("{e:?}")));
    let plan = lowered();
    assert_eq!(plan.model(), WaveModel::SplitExchange);
    let stores = plan.module().values.iter().filter(|v| matches!(v.op, Op::Host(HostOp::ScratchStore { .. }))).count();
    assert_eq!(stores, 3, "one store per site before batching");
    // Disjoint: a plain workgroup barrier follows the epoch (opcode-224 refusal); Joined: the third site's store does (OpStore refusal).
    for batch in [Batch::Disjoint, Batch::Joined] {
        for dead_first in [false, true] {
            let name = format!("{batch:?} dead_first={dead_first}");
            let batched = lowered()
                .reseal_host_for_test(|h| {
                    batch_second_publish(h, batch);
                    if dead_first {
                        kill_first_read(h);
                    }
                })
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            batched.host().verify().unwrap_or_else(|e| panic!("{name}: {e:?}"));
            encode_and_validate(&batched, &name);
        }
    }
    let stale = lowered().reseal_host_for_test(|h| batch_second_publish(h, Batch::SecondPublishBeforeLoad));
    assert_eq!(obligation(stale), "scratch load after its publish epoch retired");
}

#[test]
fn p1_9_plain_block_split_remaps_dead_edge_in_lower_and_certify() {
    use crate::ResourceType;
    use crate::v2::host::BlockImage;
    use crate::v2::wave::guards::Witness;

    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |after| lds_store(after, zero, lid));
    let cond = b.value(0, Ty::BOOL, Op::Bits(0));
    let bound = b.block();
    let join = b.block();
    b.branch(0, cond, join, bound);
    b.effect_phi(bound);
    let d = b.value(
        bound,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: ResourceType::Srv }),
    );
    b.jump(bound, join);
    b.effect_phi(join);
    let phi = b.phi(join, Ty::Desc(DescKind::Buffer));
    b.m.values[phi.index()].op = Op::DescriptorPhi(vec![
        (edge_id(0, 0), DescriptorArm::Pending("unbound")),
        (edge_id(bound, 0), DescriptorArm::Bound(d)),
    ]);
    let load = b.effect(join, |after| buffer_load(after, phi, zero, ValueId(0), false));
    b.value(join, Ty::U32, Op::Loaded(EffectId(load)));
    b.close_effect_phis();
    b.m.lds_bytes = 256;
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: Vec::new(),
            no: vec![StructuredNode::Block(BlockId(bound))],
            merge: BlockId(join),
        },
        StructuredNode::Return(BlockId(join)),
    ];
    b.m.verify().unwrap();

    let mut o = paired(caps(Width::W32, true));
    o.disable_opt = true;
    let plan = WavePlan::seal(Wave.lower(on_records(b.m), o).unwrap());
    assert_eq!(plan.model(), WaveModel::LanePairs);
    assert_eq!(
        plan.guest_route().dead,
        vec![Witness::Constant { edge: edge_id(0, 0), condition: cond }]
    );

    let (host, remap) = lower_with_remap(
        clone_module(plan.guest()),
        plan.guest_execution(),
        plan.guest_route(),
    )
    .unwrap();
    assert!(!remap.is_identity());
    assert_eq!((remap.old_len(), remap.new_len()), (plan.guest().blocks.len(), host.module.blocks.len()));
    let tail = host.lowered_serial_stores[0].merge;
    assert_ne!(tail, BlockId(0));
    assert_eq!(remap.image(BlockId(0)), BlockImage::Split { entry: BlockId(0), exit: tail });
    assert_eq!(remap.loop_header(BlockId(0)), Some(BlockId(0)));
    assert!(matches!(plan.module().blocks[tail.0].terminator, Terminator::If { .. }));
    assert!(
        matches!(
            plan.route().dead.as_slice(),
            [Witness::Constant { edge, .. }] if *edge == EdgeId { from: tail, successor: 0 }
        ),
        "certify must rekey route.dead from BlockId(0) to post-split tail {tail:?}, got {:?}",
        plan.route().dead
    );
    plan.host().verify().unwrap();
}

#[test]
fn p1_9_loop_header_split_preserves_loop_header_and_remaps_route() {
    use crate::v2::host::BlockImage;
    use crate::v2::wave::barriers::Visit;

    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let limit = b.value(0, Ty::U32, Op::Bits(4));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, one])));
    let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[slot, two])));
    let (head, cont, exit) = (b.block(), b.block(), b.block());
    b.jump(0, head);
    b.effect_phi(head);
    let i = b.phi(head, Ty::U32);
    let bar = b.effect(head, barrier);
    let rf = b.value(head, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
    let data = b.value(head, Ty::U32, Op::Int(IntOp::Add, args(&[lane, rf])));
    b.effect(head, |after| lds_store(after, addr, data));
    let next = b.value(head, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    let stay = b.value(head, Ty::BOOL, cmp_lt(next, limit));
    b.branch(head, stay, cont, exit);
    b.effect_phi(cont);
    b.m.blocks[cont].terminator = Terminator::Continue(Edge { to: BlockId(head), exec: ExecMask(ValueId(0)) });
    b.effect_phi(exit);
    b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
    b.close_effect_phis();
    b.m.lds_bytes = 256;
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![StructuredNode::Continue(BlockId(cont))],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(exit),
        },
        StructuredNode::Return(BlockId(exit)),
    ];
    b.m.verify().unwrap();

    let opts = crate::v2::contracts::V2Options { disable_opt: true, ..options(split_target()) };
    let plan = WavePlan::seal(Wave.lower(on_records(b.m), opts).unwrap());
    assert_eq!(plan.model(), WaveModel::SplitExchange);

    let (host, remap) = lower_with_remap(
        clone_module(plan.guest()),
        plan.guest_execution(),
        plan.guest_route(),
    )
    .unwrap();
    assert!(!remap.is_identity());
    assert_eq!((remap.old_len(), remap.new_len()), (plan.guest().blocks.len(), host.module.blocks.len()));
    let BlockImage::Split { entry, exit: tail } = remap.image(BlockId(head)) else {
        panic!("expected loop header BlockId({head}) to be split, got {:?}", remap.image(BlockId(head)));
    };
    assert_eq!(entry, BlockId(head));
    assert_ne!(tail, BlockId(head));
    assert_eq!(remap.loop_header(BlockId(head)), Some(BlockId(head)));
    assert!(matches!(host.module.blocks[tail.0].terminator, Terminator::If { .. }));
    assert!(
        plan.route().barriers.visits.iter().any(|&(id, v)| {
            id == bar && matches!(v, Visit::Loop { header, .. } if header == BlockId(head))
        }),
        "loop barrier visit must retain loop header {head:?}: {:?}",
        plan.route().barriers.visits
    );
    let ex = plan.route().exchange.as_ref().expect("split exchange plan");
    assert!(
        ex.sites.iter().any(|s| {
            s.block == BlockId(head) && matches!(s.visit, Visit::Loop { header, .. } if header == BlockId(head))
        }),
        "exchange site must map cleanly under loop header split: {:?}",
        ex.sites
    );
    plan.host().verify().unwrap();
    encode_and_validate(&plan, "p1_9_loop_header_ordered_lds");
}

#[test]
fn p1_9_block_remap_tracker_composes_splits_and_loop_header_moves() {
    use super::super::cfg_split::BlockRemapTracker;
    use crate::v2::host::{BlockImage, BlockRemap};

    assert_eq!(BlockRemapTracker::new(3).finish(3), BlockRemap::identity(3));

    let mut grown = BlockRemapTracker::new(3);
    grown.grow_to(5);
    assert_eq!(grown.finish(5), BlockRemap::grown(3, 5));

    let mut chained = BlockRemapTracker::new(3);
    chained.record_split(BlockId(1), BlockId(3), 4);
    chained.record_split(BlockId(3), BlockId(5), 6);
    let got_chained = chained.finish(6);
    let step1 = BlockRemap::from_images(
        vec![BlockImage::Kept(BlockId(0)), BlockImage::Split { entry: BlockId(1), exit: BlockId(3) }, BlockImage::Kept(BlockId(2))],
        4,
    );
    let step2 = BlockRemap::from_images(
        vec![
            BlockImage::Kept(BlockId(0)),
            BlockImage::Kept(BlockId(1)),
            BlockImage::Kept(BlockId(2)),
            BlockImage::Split { entry: BlockId(3), exit: BlockId(5) },
        ],
        6,
    );
    assert_eq!(got_chained, step1.compose(&step2).unwrap());
    assert_eq!(got_chained.loop_header(BlockId(1)), Some(BlockId(1)));

    let mut moved = BlockRemapTracker::new(3);
    moved.record_split_moving_loop_header(BlockId(1), BlockId(3), 4);
    moved.record_split(BlockId(3), BlockId(5), 6);
    let got_moved = moved.finish(6);
    let expected = step1.with_loop_header(BlockId(1), BlockId(3)).compose(&step2).unwrap();
    assert_eq!(got_moved, expected);
    assert_eq!(got_moved.entry(BlockId(1)), Some(BlockId(1)));
    assert_eq!(got_moved.exit(BlockId(1)), Some(BlockId(5)));
    assert_eq!(got_moved.loop_header(BlockId(1)), Some(BlockId(3)));
}

#[test]
fn loop_header_split_keeps_the_self_loop_backedge_in_the_continuing_block() {
    use super::super::cfg_split::{BlockRemapTracker, ensure_not_loop_header_with_break};

    for (conditional, direct_exit) in [(false, false), (true, false), (true, true)] {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        if !conditional {
            // The unreachable merge block has no incoming effect token.
            b.m.blocks[0].instructions.pop();
            b.m.values.pop();
        }
        let condition = b.value(0, Ty::BOOL, Op::Bits(1));
        let head = b.block();
        let merge = b.block();
        b.jump(0, head);
        if conditional {
            b.effect_phi(head);
            b.effect_phi(merge);
        }
        let mut exit = Vec::new();
        if direct_exit {
            b.branch(head, condition, head, merge);
        } else if conditional {
            let exit_block = b.block();
            b.branch(head, condition, head, exit_block);
            b.effect_phi(exit_block);
            b.jump(exit_block, merge);
            exit.push(StructuredNode::Block(BlockId(exit_block)));
        } else {
            b.jump(head, head);
        }
        b.close_effect_phis();
        b.m.regions = vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop {
                header: BlockId(head),
                body: Vec::new(),
                exit,
                continuing: BlockId(head),
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        b.m.verify().unwrap();

        let mut tracker = BlockRemapTracker::new(b.m.blocks.len());
        let (bridge, added) =
            ensure_not_loop_header_with_break(&mut b.m, BlockId(head), Some(&mut tracker)).unwrap();
        b.m.verify().unwrap();
        let StructuredNode::Loop { continuing, .. } = b.m.regions[1] else {
            panic!("expected a loop");
        };
        let backedge = if direct_exit { added[2] } else { bridge };
        assert_eq!(continuing, backedge);
        assert!(b.m.blocks[continuing.0].terminator.edges().any(|e| e.to == BlockId(head)));

        let final_len = if direct_exit {
            let moved_break = BlockId(b.m.blocks.len());
            tracker.record_split(added[1], moved_break, moved_break.0 + 1);
            moved_break.0 + 1
        } else {
            b.m.blocks.len()
        };
        let remap = tracker.finish(final_len);
        assert_eq!(remap.edge(edge_id(head, 0)), Some(edge_id(backedge.0, 0)));
        if direct_exit {
            assert_eq!(remap.edge(edge_id(head, 1)), Some(edge_id(final_len - 1, 0)));
        }
    }
}

#[test]
fn direct_exit_split_tracks_the_stay_edge_when_it_stays_on_the_bridge() {
    use super::super::cfg_split::{BlockRemapTracker, ensure_not_loop_header_with_break};

    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let condition = b.value(0, Ty::BOOL, Op::Bits(0));
    let (head, stay, cont, merge) = (b.block(), b.block(), b.block(), b.block());
    b.jump(0, head);
    b.branch(head, condition, merge, stay);
    b.jump(stay, cont);
    b.jump(cont, head);
    for block in [head, stay, cont, merge] {
        b.effect_phi(block);
    }
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![StructuredNode::Block(BlockId(stay)), StructuredNode::Continue(BlockId(cont))],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.verify().unwrap();
    let mut tracker = BlockRemapTracker::new(b.m.blocks.len());
    let (bridge, added) = ensure_not_loop_header_with_break(&mut b.m, BlockId(head), Some(&mut tracker)).unwrap();
    b.m.verify().unwrap();
    let remap = tracker.finish(b.m.blocks.len());
    assert_eq!(remap.edge(edge_id(head, 0)), Some(edge_id(added[1].0, 0)));
    assert_eq!(remap.edge(edge_id(head, 1)), Some(edge_id(bridge.0, 1)));
}

#[test]
fn splitting_an_exec_select_merge_preserves_the_break_target_entry() {
    use super::super::cfg_split::BlockRemapTracker;
    use super::super::preserve_mask::split_merge_for_exec_select;
    use super::super::region_edits::LoopSnapshot;
    use crate::v2::wave::exchange::RendezvousLoop;

    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    b.m.blocks[0].instructions.pop();
    b.m.values.pop();
    let condition = b.value(0, Ty::BOOL, Op::Bits(1));
    let (head, brk, merge, done) = (b.block(), b.block(), b.block(), b.block());
    b.jump(0, head);
    b.branch(head, condition, brk, done);
    b.m.blocks[brk].terminator = Terminator::Break(Edge { to: BlockId(merge), exec: ExecMask(ValueId(0)) });
    b.jump(merge, head);
    let (head, brk, merge) = (BlockId(head), BlockId(brk), BlockId(merge));
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: head,
            body: vec![StructuredNode::Break(brk), StructuredNode::Block(merge)],
            exit: Vec::new(),
            continuing: merge,
            merge: BlockId(done),
        },
        StructuredNode::Return(BlockId(done)),
    ];
    b.m.verify().unwrap();
    let blocks = vec![head, brk, merge];
    let mut snapshots = [LoopSnapshot {
        loop_set: blocks.iter().copied().collect(),
        merge_phis: Vec::new(),
        escaped: Vec::new(),
    }];
    let mut planned_loops = [RendezvousLoop {
        header: head,
        continuing: merge,
        merge: BlockId(done),
        blocks,
        breaks: vec![(brk, merge)],
        merge_overrides: Vec::new(),
    }];
    let mut tracker = BlockRemapTracker::new(b.m.blocks.len());
    split_merge_for_exec_select(
        &mut b.m, head, merge, 0, &mut [], &mut FxMap::default(), &mut planned_loops,
        &mut snapshots, None, &mut tracker,
    );
    b.m.verify().unwrap();
    assert_eq!(planned_loops[0].breaks, [(brk, merge)]);
    assert_eq!(b.m.blocks[brk.0].terminator.edges().next().unwrap().to, merge);
}
