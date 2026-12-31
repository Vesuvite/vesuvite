use super::entry_modes::{EXT_DERIVATIVES, EXT_QUAD};
use super::*;
use crate::HwStage;
use crate::v2::cfg::{Block, BlockId, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, SpirvProfile, TargetCaps, V2Error, WaveModel};
use crate::v2::ir::{DescriptorArm, ExecMask, Interface, MemOp, MemSpace, Module, Op, Ty, Value, ValueId, Width};
use crate::v2::opt::post::PostRemap;
use crate::v2::wave::barriers::Visit;
use crate::v2::wave::dependence::{LaneSet, PinnedRead, PinnedReads};
use crate::v2::wave::guards::{self, Witness};
use crate::v2::wave::lower;
use crate::v2::wave::pairs::PairPlan;

#[test]
fn w13_selected_exchange_plan_is_reused_and_matches_a_direct_certify() {
    use crate::v2::wave::build::{caps, colliding_lds_store, options};
    let (m, _) = colliding_lds_store(64, false, false);
    let opts = options(caps(Width::W32, true));
    let selected = WavePlan::seal(CertifiedRoute::certify_selected(lower::clone_module(&m), opts).unwrap());
    assert_eq!(selected.model(), WaveModel::SplitExchange);
    let ordered = &selected.route().exchange.as_ref().expect("exchange plan").ordered_lds;
    assert_eq!(ordered.len(), 1);
    assert!(matches!(
        &selected.module().values[ordered[0].index()].op,
        Op::Mem(a) if a.space == MemSpace::Lds && a.op == MemOp::Store
    ));
    let direct = WavePlan::seal(CertifiedRoute::certify(m, opts, selected.route().request()).unwrap());
    assert_eq!(selected.route().exchange, direct.route().exchange, "the reused plan is the one certify recomputes");
    assert_eq!(selected.module().blocks, direct.module().blocks);
}

fn cs(local: [u32; 3]) -> Module {
    Module {
        stage: HwStage::Cs,
        guest: Width::W64,
        entry: BlockId(0),
        workgroup_size: Some(local),
        blocks: vec![Block::new(ExecMask(ValueId(0)), vec![ValueId(0)], Terminator::Return)],
        values: vec![Value { offset: 0, ty: Ty::Mask, op: Op::EntryExec, guard: None }],
        regions: vec![StructuredNode::Return(BlockId(0))],
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    }
}

fn linear_target() -> TargetCaps {
    TargetCaps {
        pin32_stages: 1 << 7,
        profile: SpirvProfile::new(true, false, true, false, false, false),
        compute_derivative_group_linear: true,
        ..TargetCaps::for_tests(Width::W32)
    }
}

#[test]
fn f392_compute_derivatives_need_whole_logical_quads() {
    let t = linear_target();
    let half = Some([64, 1, 1]);
    assert!(quad_mode_supported(&cs([128, 1, 1]), &t, WaveModel::LanePairs, half));
    assert!(quad_mode_supported(&cs([124, 1, 1]), &t, WaveModel::LanePairs, half));
    for logical in [[65, 1, 1], [66, 1, 1], [127, 1, 1]] {
        assert!(
            !quad_mode_supported(&cs(logical), &t, WaveModel::LanePairs, half),
            "{logical:?} leaves a partial quad behind 64 physical lanes"
        );
    }
    assert!(quad_mode_supported(&cs([8, 2, 1]), &t, WaveModel::Native(Width::W64), Some([8, 2, 1])));
    assert!(!quad_mode_supported(&cs([3, 3, 1]), &t, WaveModel::Native(Width::W64), Some([3, 3, 1])));
    assert!(!quad_mode_supported(&cs([0, 1, 1]), &t, WaveModel::Native(Width::W64), Some([0, 1, 1])));
    let off = TargetCaps { compute_derivative_group_linear: false, ..t };
    assert!(!quad_mode_supported(&cs([128, 1, 1]), &off, WaveModel::LanePairs, half));
}

fn string_words(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.resize((bytes.len() / 4 + 1) * 4, 0);
    bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// The CS fixture with extra capabilities and extensions before its memory model and extra modes after its LocalSize.
fn module(model: u32, local: Option<[u32; 3]>, caps: &[u32], exts: &[&str], modes: &[&[u32]]) -> Vec<u32> {
    let mut words = crate::v2::fixture_cs_words(local.unwrap_or([1, 1, 1]));
    words[11] = model;
    let mut tail = Vec::new();
    for m in modes {
        tail.push(((2 + m.len() as u32) << 16) | 16);
        tail.push(1);
        tail.extend_from_slice(m);
    }
    let at = if local.is_some() { 21 } else { 15 };
    if local.is_none() {
        words.drain(15..21);
    }
    words.splice(at..at, tail);
    let mut head = Vec::new();
    for c in caps {
        head.extend([(2 << 16) | 17, *c]);
    }
    for e in exts {
        let s = string_words(e);
        head.push(((1 + s.len() as u32) << 16) | 10);
        head.extend(s);
    }
    words.splice(7..7, head);
    words
}

#[test]
fn f365_entry_modes_are_stage_aware() {
    let linear = |local: [u32; 3]| module(5, Some(local), &[5350], &[EXT_DERIVATIVES], &[&[5290]]);
    let m = scan_entry_modes(&linear([64, 1, 1])).unwrap();
    assert!(m.linear && !m.quad && m.quad_derivatives(), "{m:?}");
    assert_eq!((m.model, m.local, m.name.as_slice()), (5, Some([64, 1, 1]), &b"main"[..]));
    assert_eq!(
        scan_entry_modes(&linear([65, 1, 1])),
        Err("DerivativeGroupLinearKHR over an incomplete group of four")
    );
    assert!(scan_entry_modes(&module(5, Some([64, 1, 1]), &[], &[EXT_DERIVATIVES], &[&[5290]])).is_err());
    assert!(scan_entry_modes(&module(5, Some([64, 1, 1]), &[5350], &[], &[&[5290]])).is_err());
    assert!(scan_entry_modes(&module(4, None, &[5350], &[EXT_DERIVATIVES], &[&[5290]])).is_err(), "linear in PS");
    assert!(scan_entry_modes(&module(5, Some([64, 1, 1]), &[5087], &[EXT_QUAD], &[&[5088]])).is_err(), "pixel quads in CS");
    let ps = scan_entry_modes(&module(4, None, &[5087], &[EXT_QUAD], &[&[5088]])).unwrap();
    assert!(ps.quad && !ps.linear && ps.quad_derivatives());
    assert!(scan_entry_modes(&module(5, Some([64, 1, 1]), &[5288], &[EXT_DERIVATIVES], &[&[5289]])).is_err());
    assert_eq!(scan_entry_modes(&module(4, None, &[5087], &[EXT_QUAD], &[&[5088], &[5089]])), Err("RequireFullQuadsKHR"));
    assert_eq!(
        scan_entry_modes(&module(5, Some([64, 1, 1]), &[5350], &[EXT_DERIVATIVES], &[&[5290], &[5290]])),
        Err("repeated execution mode")
    );
    assert_eq!(scan_entry_modes(&module(4, Some([64, 1, 1]), &[], &[], &[])), Err("LocalSize"));
    assert_eq!(scan_entry_modes(&module(5, None, &[], &[], &[])), Err("LocalSize"));
    assert_eq!(scan_entry_modes(&module(5, Some([4, 1, 1]), &[], &[], &[&[4460, 32]])), Err("denorm mode without its capability"));
    let ftz = scan_entry_modes(&module(5, Some([4, 1, 1]), &[4465], &[], &[&[4460, 32]])).unwrap();
    assert_eq!(ftz.fp32, EntryFp32Mode::FlushToZero);
    assert!(ftz.capabilities.contains(&1) && ftz.capabilities.contains(&4465));
}

#[test]
fn w14_width64_denorm_preserve_only_mirrors_width16() {
    let scan = |caps: &[u32], modes: &[&[u32]]| scan_entry_modes(&module(5, Some([4, 1, 1]), caps, &[], modes));
    let both = scan(&[4464], &[&[4459, 16], &[4459, 64]]).unwrap();
    assert!(both.half_modes && both.denorm64_preserve, "{both:?}");
    let half = scan(&[4464], &[&[4459, 16]]).unwrap();
    assert!(half.half_modes && !half.denorm64_preserve);
    assert_eq!(scan(&[4464], &[&[4459, 64]]), Err("denorm mode of another width"), "64 without 16");
    assert_eq!(
        scan(&[4464, 4465], &[&[4459, 16], &[4460, 64]]),
        Err("denorm mode of another width"),
        "width-64 FTZ"
    );
    assert_eq!(scan(&[4465], &[&[4460, 16]]), Err("denorm mode of another width"), "width-16 FTZ");
    assert_eq!(scan(&[], &[&[4459, 16], &[4459, 64]]), Err("denorm mode without its capability"));
    assert_eq!(scan(&[4464], &[&[4459, 64], &[4459, 64]]), Err("two denorm modes for one width"));
}

fn request(model: WaveModel, edges: &[EdgeId]) -> RouteRequest {
    RouteRequest {
        model,
        pin: None,
        remap: Remap::Identity,
        physical: None,
        barriers: BarrierTrace(Vec::new()),
        convergence: Convergence::Independent,
        quad_derivatives: false,
        dead: edges.iter().map(|&edge| DeadEdge { model, edge }).collect(),
        fp32_mode: EntryFp32Mode::Unconstrained,
    }
}

/// The arms `project_descriptors` leaves dead, by phi and edge.
fn dead_arms(m: &Module) -> Vec<(ValueId, EdgeId)> {
    let mut out = Vec::new();
    for (i, v) in m.values.iter().enumerate() {
        if let Op::DescriptorPhi(arms) = &v.op {
            out.extend(arms.iter().filter(|(_, a)| matches!(a, DescriptorArm::Dead(_))).map(|(e, _)| (ValueId(i as u32), *e)));
        }
    }
    out
}

#[test]
fn certify_discharges_exactly_the_witnesses_select_finds_on_each_requested_edge() {
    use crate::v2::wave::guards::tests::{Flag, Leaf, dispatch, exec, flag_set_before_the_arm, one_hot_dispatch, shape};
    let constant = |b: &mut crate::v2::wave::build::Build| b.value(0, Ty::BOOL, Op::Bits(0));
    let fixtures: [&dyn Fn() -> Module; 5] = [
        &|| flag_set_before_the_arm(Leaf::OneHot).0,
        &|| one_hot_dispatch(5, Leaf::OneHot).0,
        &|| shape(64, constant, exec, false).0,
        &|| dispatch(Flag::Skips, false, false).0,
        &|| dispatch(Flag::Skips, true, false).0,
    ];
    let model = WaveModel::LanePairs;
    for fixture in fixtures {
        let m = fixture();
        let found = guards::witnesses(&m);
        let edges: Vec<EdgeId> = guards::dead_edges(model, &found).into_iter().map(|d| d.edge).collect();
        assert!(!edges.is_empty());
        let other = (0..m.blocks.len())
            .flat_map(|b| (0..m.blocks[b].terminator.edges().count()).map(move |s| EdgeId { from: BlockId(b), successor: s }))
            .find(|e| !edges.contains(e))
            .unwrap();
        let asked: Vec<EdgeId> = edges.iter().copied().chain([other, edges[0]]).collect();
        assert_eq!(guards::witnesses_among(&found, &asked), prove_again(&m, &asked), "select's witnesses are certify's, edge by edge");
        let among = |_: &Module, e: &[EdgeId]| guards::witnesses_among(&found, e);
        let provers: [&dyn Fn(&Module, &[EdgeId]) -> Vec<Vec<Witness>>; 2] = [&prove_again, &among];
        for prove in provers {
            let mut projected = fixture();
            let mut want = found.clone();
            want.dedup();
            assert_eq!(project_descriptors(&mut projected, &request(model, &edges), prove).unwrap(), want);
            assert!(!dead_arms(&projected).is_empty() && projected.verify().is_ok());
            let wrong = request(WaveModel::IndependentHalves, &edges);
            assert!(project_descriptors(&mut fixture(), &RouteRequest { model, ..wrong }, prove).is_err(), "a request for another route");
            assert!(project_descriptors(&mut fixture(), &request(model, &[edges[0], other]), prove).is_err(), "{other:?} is no dead edge");
        }
    }
    let refused: [(&dyn Fn() -> Module, &str); 2] =
        [(&|| one_hot_dispatch(5, Leaf::Zero).0, "a leaf clears every flag"), (&|| dispatch(Flag::Reads, false, false).0, "the flag reads")];
    for (fixture, why) in refused {
        let found = guards::witnesses(&fixture());
        assert!(found.is_empty(), "{why}");
        let pending = EdgeId { from: BlockId(2), successor: 0 };
        assert!(project_descriptors(&mut fixture(), &request(model, &[pending]), prove_again).is_err(), "{why}");
        let among = |_: &Module, e: &[EdgeId]| guards::witnesses_among(&found, e);
        assert!(project_descriptors(&mut fixture(), &request(model, &[pending]), among).is_err(), "{why}");
    }
}

#[test]
fn f3_barrier_trace_refuses_a_dropped_or_merged_barrier() {
    let trace = BarrierTrace(vec![ValueId(1), ValueId(3)]);
    let kept = PostRemap::from_compaction(&[0, 1, u32::MAX, 2], &[None, None, Some(ValueId(0)), None]);
    assert_eq!(rekey_barriers(&trace, &kept).unwrap(), BarrierTrace(vec![ValueId(1), ValueId(2)]));
    let refused = |r: Result<BarrierTrace, V2Error>| {
        matches!(r, Err(V2Error::Refused(x)) if x.phase == Phase::Wave && x.obligation == "barrier order or participation")
    };
    let dropped = PostRemap::from_compaction(&[0, u32::MAX, 1, 2], &[None; 4]);
    assert!(refused(rekey_barriers(&trace, &dropped)), "a dropped barrier");
    let merged = PostRemap::from_compaction(&[0, 1, 2, u32::MAX], &[None, None, None, Some(ValueId(1))]);
    assert!(refused(rekey_barriers(&trace, &merged)), "a barrier merged into another");
    let dup = BarrierTrace(vec![ValueId(1), ValueId(1)]);
    assert!(refused(rekey_barriers(&dup, &PostRemap::identity(4))), "a barrier with two trace positions");
}

#[test]
fn f3_route_tables_rekey_host_ids_and_keep_guest_keyed_pairs() {
    use super::super::wave::barriers::BarrierPlan;
    use super::super::wave::{Fp32Plan, NativeLds, RoutePlan};
    let edge = EdgeId { from: BlockId(0), successor: 0 };
    let route = |pairs: Option<PairPlan>| {
        let mut pinned = PinnedReads::default();
        pinned.constants.extend([(ValueId(1), 7), (ValueId(3), 9)]);
        pinned.reads.insert(ValueId(3), PinnedRead { source: ValueId(4), lanes: LaneSet::First(ValueId(0)), empty: None });
        pinned.settled = vec![true, false, false, true, false];
        RoutePlan {
            model: WaveModel::LanePairs,
            pin: None,
            remap: Remap::PairBy32,
            physical: None,
            convergence: Convergence::Maximal,
            quad_derivatives: false,
            barriers: BarrierPlan {
                visits: vec![(ValueId(2), Visit::Loop { header: BlockId(0), trip: ValueId(4) })],
                elided: vec![ValueId(3)],
            },
            dead: vec![Witness::DeadAccess { phi: ValueId(1), edge }, Witness::Constant { edge, condition: ValueId(4) }],
            fp32: Fp32Plan { mode: EntryFp32Mode::Unconstrained, sites: Vec::new(), software: vec![ValueId(1), ValueId(3)] },
            pairs,
            exchange: None,
            native_lds: NativeLds { fences: vec![ValueId(3), ValueId(1)], placed: vec![(Some(ValueId(1)), ValueId(3))], unordered: vec![ValueId(3)] },
            refused_first: None,
            choice: None,
            zero_init_workgroup_memory: false,
            pinned,
            threads: Default::default(),
        }
    };
    let pairs = PairPlan {
        logical: [64, 1, 1],
        physical: [64, 1, 1],
        shared: vec![true, false, true, false, true],
        ordered: vec![ValueId(3)],
        coalesced: Vec::new(),
        serial: Vec::new(),
        stores: vec![ValueId(3)],
        lane_proofs: Vec::new(),
    };
    // v1 is dropped, v4 is forwarded to v3 (new id 2).
    let remap = PostRemap::from_compaction(&[0, u32::MAX, 1, 2, u32::MAX], &[None, None, None, None, Some(ValueId(3))]);
    let mut guest_keyed = route(Some(pairs.clone()));
    rekey_route(&mut guest_keyed, &remap, true).unwrap();
    assert_eq!(guest_keyed.barriers.visits, vec![(ValueId(1), Visit::Loop { header: BlockId(0), trip: ValueId(2) })]);
    assert_eq!(guest_keyed.barriers.elided, vec![ValueId(2)]);
    assert_eq!(guest_keyed.dead, vec![Witness::Constant { edge, condition: ValueId(2) }], "a dropped phi's witness goes");
    assert_eq!(guest_keyed.fp32.software, vec![ValueId(2)]);
    let lds = NativeLds { fences: vec![ValueId(2)], placed: vec![(None, ValueId(2))], unordered: vec![ValueId(2)] };
    assert_eq!(guest_keyed.native_lds, lds);
    assert_eq!(guest_keyed.pinned.constants, [(ValueId(2), 9)].into_iter().collect());
    assert_eq!(guest_keyed.pinned.settled, vec![true, false, true]);
    let read = guest_keyed.pinned.reads[&ValueId(2)];
    assert_eq!((read.source, read.lanes), (ValueId(2), LaneSet::First(ValueId(0))));
    assert_eq!(guest_keyed.pairs.as_ref(), Some(&pairs), "lowered pairs stay guest-keyed (read via HalfOrigin.guest)");
    let mut host_keyed = route(Some(pairs));
    rekey_route(&mut host_keyed, &remap, false).unwrap();
    let p = host_keyed.pairs.unwrap();
    assert_eq!((p.shared, p.ordered, p.stores), (vec![true, true, false], vec![ValueId(2)], vec![ValueId(2)]));
    let mut lost = route(None);
    lost.barriers.visits = vec![(ValueId(1), Visit::Once)];
    assert!(rekey_route(&mut lost, &remap, true).is_err(), "a certified barrier visit without an image refuses");
}

#[test]
fn rekey_route_blocks_remaps_splits_loop_headers_and_refuses_dropped_header() {
    use crate::v2::host::{BlockImage, BlockRemap, ChunkGeometry};
    use crate::v2::wave::barriers::BarrierPlan;
    use crate::v2::wave::exchange::{Exchange, ExchangePlan, ExchangeSite, RendezvousIf, RendezvousLoop};
    use crate::v2::wave::{Fp32Plan, RoutePlan};

    let make_route = |barrier_visit: Visit, site_visit: Visit| RoutePlan {
        model: WaveModel::SplitExchange,
        pin: Some(Width::W32),
        remap: Remap::SplitScratch { bytes: 16 },
        physical: Some([64, 1, 1]),
        convergence: Convergence::Maximal,
        quad_derivatives: false,
        barriers: BarrierPlan {
            visits: vec![(ValueId(2), barrier_visit), (ValueId(3), Visit::Once)],
            elided: Vec::new(),
        },
        dead: vec![
            Witness::Constant { edge: EdgeId { from: BlockId(1), successor: 0 }, condition: ValueId(4) },
            Witness::DeadAccess { phi: ValueId(1), edge: EdgeId { from: BlockId(2), successor: 0 } },
        ],
        fp32: Fp32Plan { mode: EntryFp32Mode::Unconstrained, sites: Vec::new(), software: Vec::new() },
        pairs: None,
        exchange: Some(ExchangePlan {
            physical: [64, 1, 1],
            geometry: ChunkGeometry::new(64, 32, 64).unwrap(),
            base: 0,
            slot_bytes: 8,
            bytes: 16,
            per_wave: 16,
            vote_bytes: 0,
            sites: vec![ExchangeSite {
                value: ValueId(2),
                block: BlockId(1),
                exchange: Exchange::MaskWords,
                exec: ExecMask(ValueId(0)),
                offset: 0,
                bytes: 8,
                visit: site_visit,
                trailing: false,
            }],
            rendezvous: vec![RendezvousIf {
                header: BlockId(1),
                yes_entry: BlockId(0),
                no_entry: BlockId(1),
                merge: BlockId(0),
                yes_blocks: vec![BlockId(0)],
                no_blocks: vec![BlockId(1)],
            }],
            rendezvous_loops: vec![RendezvousLoop {
                header: BlockId(1),
                continuing: BlockId(1),
                merge: BlockId(0),
                blocks: vec![BlockId(1)],
                breaks: vec![(BlockId(1), BlockId(0))],
                merge_overrides: vec![(BlockId(1), BlockId(0))],
            }],
            ordered_lds: Vec::new(),
            lane_proofs: Vec::new(),
        }),
        native_lds: Default::default(),
        refused_first: None,
        choice: None,
        zero_init_workgroup_memory: false,
        pinned: PinnedReads::default(), threads: Default::default(),
    };

    let loop_visit = Visit::Loop { header: BlockId(1), trip: ValueId(4) };
    let remap = BlockRemap::from_images(
        vec![
            BlockImage::Kept(BlockId(0)),
            BlockImage::Split { entry: BlockId(1), exit: BlockId(3) },
            BlockImage::Dropped,
        ],
        7,
    )
    .with_loop_header(BlockId(1), BlockId(4));
    let mut route = make_route(loop_visit, loop_visit);
    rekey_route_blocks(&mut route, &remap).unwrap();
    assert_eq!(
        route.barriers.visits,
        vec![(ValueId(2), Visit::Loop { header: BlockId(4), trip: ValueId(4) }), (ValueId(3), Visit::Once)]
    );
    let ex = route.exchange.as_ref().unwrap();
    let site = ex.sites[0];
    assert_eq!(site.block, BlockId(1));
    assert_eq!(site.visit, Visit::Loop { header: BlockId(4), trip: ValueId(4) });
    assert_eq!(ex.rendezvous[0].header, BlockId(3));
    assert_eq!(ex.rendezvous[0].no_entry, BlockId(1));
    assert_eq!(ex.rendezvous[0].no_blocks, vec![BlockId(1), BlockId(3)]);
    assert_eq!(ex.rendezvous_loops[0].header, BlockId(4));
    assert_eq!(ex.rendezvous_loops[0].continuing, BlockId(3));
    assert_eq!(ex.rendezvous_loops[0].blocks, vec![BlockId(1), BlockId(3)]);
    assert_eq!(ex.rendezvous_loops[0].breaks, vec![(BlockId(3), BlockId(0))]);
    assert_eq!(ex.rendezvous_loops[0].merge_overrides, vec![(BlockId(3), BlockId(0))]);
    assert_eq!(
        route.dead,
        vec![Witness::Constant { edge: EdgeId { from: BlockId(3), successor: 0 }, condition: ValueId(4) }]
    );

    let exit_succ = EdgeId { from: BlockId(1), successor: 0 };
    let stay_succ = EdgeId { from: BlockId(1), successor: 1 };
    let brk = EdgeId { from: BlockId(5), successor: 0 };
    let stay_merge = EdgeId { from: BlockId(6), successor: 0 };
    let split_edges = remap.with_edge(exit_succ, brk).with_edge(stay_succ, stay_merge);
    let mut split_route = make_route(loop_visit, loop_visit);
    split_route.dead = vec![
        Witness::Constant { edge: exit_succ, condition: ValueId(4) },
        Witness::EmptyAny { edge: stay_succ, mask: ValueId(0) },
    ];
    rekey_route_blocks(&mut split_route, &split_edges).unwrap();
    assert_eq!(
        split_route.dead,
        vec![
            Witness::Constant { edge: brk, condition: ValueId(4) },
            Witness::EmptyAny { edge: stay_merge, mask: ValueId(0) },
        ]
    );

    let drop_header = BlockRemap::from_images(
        vec![BlockImage::Kept(BlockId(0)), BlockImage::Dropped, BlockImage::Kept(BlockId(1))],
        2,
    );
    let mut dropped_loop = make_route(loop_visit, Visit::Once);
    assert!(matches!(
        rekey_route_blocks(&mut dropped_loop, &drop_header),
        Err(V2Error::Refused(r)) if r.phase == Phase::Wave && r.obligation == "block remap dropped a loop header"
    ));

    let mut dropped_site = make_route(Visit::Once, Visit::Once);
    assert!(matches!(
        rekey_route_blocks(&mut dropped_site, &drop_header),
        Err(V2Error::Refused(r)) if r.phase == Phase::Wave && r.obligation == "block remap dropped an exchange site block"
    ));
}
