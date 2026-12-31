use super::*;
use crate::v2::cfg::{BlockId, StructuredNode};
use crate::v2::contracts::{Phase, WaveLowering, WaveModel, WavePlan};
use crate::v2::driver::Observer;
use crate::v2::host::MemEmitPlan;
use crate::v2::ir::{BARRIER_WORKGROUP_SEMANTICS, DppCtrl, HostScope, LaneOp, QuadPerm, ScratchStoreKind, Width};
use crate::v2::pass::{PassRunner, PassSpec};
use crate::v2::wave::Wave;
use crate::v2::wave::build::*;

pub(super) fn conservative_mem_plans(module: &Module) -> FxMap<ValueId, MemEmitPlan> {
    module
        .values
        .iter()
        .enumerate()
        .filter(|(_, v)| matches!(v.op, Op::Mem(_)))
        .map(|(i, _)| (ValueId(i as u32), MemEmitPlan::default()))
        .collect()
}

pub(super) fn diamond_regions(yes: usize, no: usize, merge: usize) -> Vec<StructuredNode> {
    vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(yes))],
            no: vec![StructuredNode::Block(BlockId(no))],
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ]
}

#[test]
fn post_remap_compaction_replacement_and_composition() {
    let id = PostRemap::identity(3);
    assert!(id.is_identity() && id.old_len() == 3 && id.new_len() == 3);
    // v1 forwarded to v3, which is itself forwarded to v0; v2 dropped; v3 removed.
    let first = PostRemap::from_compaction(
        &[0, u32::MAX, u32::MAX, u32::MAX, 1],
        &[None, Some(ValueId(3)), None, Some(ValueId(0)), None],
    );
    assert_eq!(first.new_len(), 2);
    assert_eq!(first.image(ValueId(0)), Image::Kept(ValueId(0)));
    assert_eq!(first.image(ValueId(1)), Image::Replaced(ValueId(0)), "a replacement chain resolves to its survivor");
    assert_eq!(first.image(ValueId(2)), Image::Dropped);
    assert_eq!(first.image(ValueId(4)), Image::Kept(ValueId(1)));
    assert_eq!((first.get(ValueId(1)), first.kept(ValueId(1))), (Some(ValueId(0)), None));
    assert!(!first.is_identity());
    let second = PostRemap::from_compaction(&[u32::MAX, 0], &[Some(ValueId(1)), None]);
    let both = first.compose(&second).unwrap();
    assert_eq!(both.old_len(), 5);
    assert_eq!(both.image(ValueId(0)), Image::Replaced(ValueId(0)));
    assert_eq!(both.image(ValueId(1)), Image::Replaced(ValueId(0)), "replaced then replaced stays replaced");
    assert_eq!(both.image(ValueId(4)), Image::Kept(ValueId(0)));
    assert_eq!(both.image(ValueId(2)), Image::Dropped);
    assert!(first.compose(&PostRemap::identity(3)).is_err(), "a remap over another module");
    assert_eq!(id.compose(&id).unwrap(), id);
}

#[test]
fn post_remap_identity_and_growth_are_canonical() {
    let id = PostRemap::identity(4);
    assert_eq!(id, PostRemap::from_compaction(&[0, 1, 2, 3], &[]), "an untouched compaction is the identity");
    assert_eq!(id, PostRemap::grown(4, 4));
    assert!(id.is_identity() && id.images.is_empty());
    assert_eq!((id.image(ValueId(3)), id.image(ValueId(4))), (Image::Kept(ValueId(3)), Image::Dropped));
    let grown = PostRemap::grown(4, 6);
    assert!(!grown.is_identity() && grown.images.is_empty());
    assert_eq!((grown.old_len(), grown.new_len()), (4, 6));
    assert_eq!((grown.kept(ValueId(2)), grown.image(ValueId(4))), (Some(ValueId(2)), Image::Dropped), "appended ids are outside the domain");
    let regrown = grown.compose(&PostRemap::grown(6, 7)).unwrap();
    assert_eq!(regrown, PostRemap::grown(4, 7), "growth composes without materializing images");
    assert_eq!(id.compose(&grown).unwrap(), grown);
    assert_eq!(grown.compose(&PostRemap::identity(6)).unwrap(), grown);
    let swept = PostRemap::from_compaction(&[0, 1, 2, 3, u32::MAX, 4], &[None, None, None, None, Some(ValueId(1)), None]);
    let both = grown.compose(&swept).unwrap();
    assert_eq!((both.old_len(), both.new_len()), (4, 5));
    assert_eq!(both, PostRemap::grown(4, 5), "a sweep of appended values only leaves pure growth");
    let moved = PostRemap::from_compaction(&[1, 0], &[]);
    assert!(!moved.is_identity() && !moved.images.is_empty(), "a permutation keeps explicit images");
    assert_eq!(moved.compose(&moved).unwrap(), PostRemap::identity(2), "composition re-canonicalizes");
    assert!(grown.compose(&PostRemap::identity(4)).is_err());
}

#[test]
fn run_returns_the_identity_untouched_on_a_guest_only_native_module() {
    use crate::v2::pass::PassEvent;

    #[derive(Default)]
    struct Seen(Vec<&'static str>);
    impl Observer for Seen {
        const RECORDS_PASSES: bool = true;
        fn pass_event(&mut self, event: &PassEvent) {
            self.0.push(event.pass);
        }
    }

    let Fixture { mut b, guest_values, .. } = fixture();
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();
    let mut host = host_of(b, Vec::new());
    assert!(!host.module.has_host_ops());
    let before = format!("{:?}", host.module);
    let (e, plan) = certified(false);
    let asked = plan.options();
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, guest_values).with_options(&asked);
    assert!(untouched(&host, &ctx));
    let mut seen = Seen::default();
    let mut runner = PassRunner::new(&mut seen, 0, host.module.stage);
    let r = run_observed(&mut host, &ctx, &mut runner, true).unwrap().values;
    assert_eq!(r, PostRemap::identity(guest_values));
    assert!(r.images.is_empty(), "the fast path allocates no images");
    assert_eq!(format!("{:?}", host.module), before, "required passes keep the guest module unchanged");
    assert!(host.mem_meta.sealed, "required seal_mem_meta ran");
    assert!(host.lowering_meta.predicates_lowered, "required lower_predicates ran");
    assert!(host.lowering_meta.loop_caps_lowered, "required loop_caps ran");
    for skipped in [SPEC_CORE.name, SPEC_SHFL_LICM.name, SPEC_SCRATCH_COALESCE.name] {
        assert!(!seen.0.contains(&skipped), "host-only pass {skipped} skips on untouched guest module");
    }
    for req in [
        seal_mem_meta::SPEC.name,
        fp_facts::SPEC.name,
        fp_lower::SPEC.name,
        lower_desc::SPEC.name,
        lower_predicates::SPEC.name,
        loop_caps::SPEC.name,
    ] {
        assert!(seen.0.contains(&req), "required pass {req} runs on every module");
    }
    let mut grown = host_of(fixture().b, Vec::new());
    let extra = grown.module.values.len();
    let dup = crate::v2::ir::Value { offset: 0, ty: Ty::U32, op: Op::Bits(2), guard: None };
    let id = grown.push_value(crate::v2::cfg::BlockId(0), 0, dup, SliceOwner::Shared);
    assert_eq!(id.index(), extra);
    assert!(!untouched(&grown, &ctx), "a value past the guest ids still runs the pass list");
}

/// A native wave32 entry: `p = lid < k2` (guest) and an LDS store; host values are appended past `guest_values`.
struct Fixture {
    b: Build,
    lid: ValueId,
    k2: ValueId,
    p: ValueId,
    guest_values: usize,
}

fn fixture() -> Fixture {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0)));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let p = b.value(0, Ty::BOOL, cmp_lt(lid, k2));
    b.effect(0, |a| lds_store(a, k2, lid));
    let guest_values = b.m.values.len();
    Fixture { b, lid, k2, p, guest_values }
}

pub(super) fn host_of(b: Build, half_origin: Vec<HalfOrigin>) -> HostModule {
    HostModule {
        module: b.m,
        width: Width::W32,
        model: WaveModel::Native(Width::W32),
        physical: Some([32, 1, 1]),
        chunks: 1,
        converges: true,
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin,
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    }
}

/// The certificate of a plain native wave32 store, for `PostCtx`; `quad` overrides its quad proof.
fn certified(quad: bool) -> (Execution, WavePlan) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0)));
    b.effect(0, |a| lds_store(a, lid, lid));
    b.m.lds_bytes = 128;
    let plan = WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap());
    let mut e = plan.execution().clone();
    e.quad_derivatives = quad;
    (e, plan)
}

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

fn effect_ops(m: &crate::v2::ir::Module) -> Vec<Op> {
    m.blocks[0].instructions.iter().map(|&i| m.values[i.index()].op.clone()).filter(|op| op.traits().effect.is_some()).collect()
}

#[test]
fn core_folds_and_gvns_host_values_only_and_keeps_barrier_order() {
    let Fixture { mut b, lid, k2, p, guest_values } = fixture();
    let t = b.value(0, Ty::BOOL, Op::Bits(1));
    let f = b.value(0, Ty::BOOL, Op::Bits(0));
    let and_true = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs: p, rhs: Some(t) }));
    let or_false = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs: f, rhs: Some(and_true) }));
    let not = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: or_false, rhs: None }));
    let not_not = b.value(0, Ty::BOOL, Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs: not, rhs: None }));
    let picked = b.value(0, Ty::U32, Op::Select { condition: t, yes: lid, no: k2 });
    let k2_again = b.value(0, Ty::U32, Op::Bits(2));
    let any1 = b.value(0, Ty::BOOL, Op::Host(HostOp::SubgroupAnyBool { pred: not_not }));
    let s1 = b.value(0, Ty::U32, Op::Select { condition: any1, yes: picked, no: k2_again });
    b.effect(0, |a| lds_store(a, k2, s1));
    b.effect(0, |a| {
        Op::Host(HostOp::WorkgroupBarrier { after: a, slot: None, scope: HostScope::Workgroup, semantics: BARRIER_WORKGROUP_SEMANTICS })
    });
    let any2 = b.value(0, Ty::BOOL, Op::Host(HostOp::SubgroupAnyBool { pred: p }));
    let any3 = b.value(0, Ty::BOOL, Op::Host(HostOp::SubgroupAnyBool { pred: p }));
    let s2 = b.value(0, Ty::U32, Op::Select { condition: any2, yes: lid, no: k2 });
    let s3 = b.value(0, Ty::U32, Op::Select { condition: any3, yes: lid, no: k2 });
    b.effect(0, |a| lds_store(a, s2, s3));
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();
    let mut host = host_of(b, Vec::new());
    let effects = effect_ops(&host.module);
    let (e, plan) = certified(false);
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let r = core(&mut host, &ctx).unwrap();
    host.module.verify().unwrap();
    for g in 0..guest_values as u32 {
        assert_eq!(r.image(ValueId(g)), Image::Kept(ValueId(g)), "guest values keep their identity");
    }
    let to_p = Image::Replaced(r.kept(p).unwrap());
    assert_eq!((r.image(and_true), r.image(or_false), r.image(not_not)), (to_p, to_p, to_p), "boolean identities fold");
    assert_eq!(r.image(picked), Image::Replaced(r.kept(lid).unwrap()), "a constant select folds");
    assert_eq!(r.image(k2_again), Image::Replaced(r.kept(k2).unwrap()), "a duplicate constant merges into the guest one");
    assert_eq!(r.image(not), Image::Dropped, "a dead host op is swept");
    assert!(r.kept(any1).is_some() && r.kept(any2).is_some(), "no collective merges across the barrier");
    assert_eq!(r.image(any3), Image::Replaced(r.kept(any2).unwrap()), "one block, one active-lane set, no barrier between");
    let kept_effects = effect_ops(&host.module);
    let barrier_at = |ops: &[Op]| ops.iter().position(|o| matches!(o, Op::Host(HostOp::WorkgroupBarrier { .. })));
    assert_eq!(kept_effects.len(), effects.len(), "no effect or barrier removed");
    assert!(barrier_at(&effects).is_some());
    assert_eq!(barrier_at(&kept_effects), barrier_at(&effects), "barrier order unchanged");
}

#[test]
fn gvn_never_merges_across_slice_owners_and_dead_halves_are_swept() {
    let Fixture { mut b, guest_values, .. } = fixture();
    let low = b.value(0, Ty::U32, Op::Bits(5));
    let high = b.value(0, Ty::U32, Op::Bits(5));
    let low_again = b.value(0, Ty::U32, Op::Bits(5));
    let user = b.value(0, Ty::U32, Op::Bitcast(low_again));
    b.m.lds_bytes = 128;
    b.effect(0, |a| lds_store(a, user, user));
    let mut origin: Vec<HalfOrigin> = (0..b.m.values.len() as u32)
        .map(|i| HalfOrigin { guest: (i < guest_values as u32).then_some(ValueId(i)), owner: SliceOwner::Shared })
        .collect();
    origin[low.index()] = HalfOrigin { guest: Some(ValueId(0)), owner: SliceOwner::Slice(0) };
    origin[high.index()] = HalfOrigin { guest: Some(ValueId(0)), owner: SliceOwner::Slice(1) };
    origin[low_again.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(0) };
    origin[user.index()] = HalfOrigin { guest: None, owner: SliceOwner::Slice(0) };
    let mut host = host_of(b, origin);
    let (e, plan) = certified(false);
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let r = core(&mut host, &ctx).unwrap();
    assert_eq!(r.image(low_again), Image::Replaced(r.kept(low).unwrap()), "same owner merges");
    assert_eq!(r.image(high), Image::Dropped, "the unread high half is swept, never merged into the low one");
    assert_eq!(host.half_origin.len(), host.module.values.len());
    assert_eq!(host.origin_of(r.kept(low).unwrap()).map(|o| o.owner), Some(SliceOwner::Slice(0)));
}

#[test]
fn dce_roots_quad_derivatives_votes_and_core_scratch_stores() {
    let build = || {
        let Fixture { mut b, lid, p, guest_values, .. } = fixture();
        let dpp = LaneOp::Dpp { ctrl: DppCtrl::Quad(QuadPerm([1, 0, 3, 2])), row_mask: 0xf, bank_mask: 0xf, bound_ctrl: false, fetch_inactive: false };
        let quad = b.value(0, Ty::U32, Op::Lane(dpp, args(&[lid, lid])));
        let vote = b.value(0, Ty::U32, Op::Host(HostOp::VoteClear));
        let kind = ScratchStoreKind::FirstLane { src: lid, exec: ValueId(0), dwords: 1 };
        let store = b.value(0, Ty::U32, Op::Host(HostOp::ScratchStore { site: 0, slot: 0, kind }));
        let any = b.value(0, Ty::BOOL, Op::Host(HostOp::SubgroupAnyBool { pred: p }));
        (host_of(b, Vec::new()), guest_values, quad, vote, store, any)
    };
    for quad_proof in [false, true] {
        let (e, plan) = certified(quad_proof);
        let (mut host, guest_values, quad, vote, store, any) = build();
        let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, guest_values);
        let r = dce(&mut host, &ctx, Roots::Core).unwrap();
        assert_eq!(r.kept(quad).is_some(), quad_proof, "a quad-derivative op is rooted iff the quad proof stands");
        assert!(r.kept(vote).is_some() && r.kept(store).is_some(), "votes and (in core) scratch stores are rooted");
        assert_eq!(r.image(any), Image::Dropped, "an unread collective is swept");
        let (mut host, guest_values, _, vote, store, _) = build();
        let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, guest_values);
        let r = dce(&mut host, &ctx, Roots::Final).unwrap();
        assert!(r.kept(vote).is_some(), "votes stay rooted in the final sweep");
        assert_eq!(r.image(store), Image::Dropped, "the final sweep drops a scratch store nothing reads");
    }
}

#[test]
fn run_pipeline_always_runs_required_passes_even_when_optional_disabled_or_untouched() {
    use crate::v2::pass::PassEvent;

    #[derive(Default)]
    struct RecordingObs {
        passes: Vec<&'static str>,
    }

    impl Observer for RecordingObs {
        const RECORDS_PASSES: bool = true;
        fn pass_event(&mut self, event: &PassEvent) {
            self.passes.push(event.pass);
        }
    }

    fn append_const(host: &mut HostModule, bits: u64) -> Result<HostRemap, V2Error> {
        let old_v = host.module.values.len();
        let blocks = host.module.blocks.len();
        let id = alloc_value(
            host,
            Value { offset: 0, ty: Ty::U32, op: Op::Bits(bits), guard: None },
            SliceOwner::Shared,
        );
        host.module.blocks[0].instructions.push(id);
        Ok(HostRemap::grown(old_v, host.module.values.len(), blocks, blocks))
    }

    fn req_pass(host: &mut HostModule, _ctx: &PostCtx<'_>, _cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
        append_const(host, 0x11)
    }

    fn opt_pass(host: &mut HostModule, _ctx: &PostCtx<'_>, _cache: &mut PostDomCache) -> Result<HostRemap, V2Error> {
        append_const(host, 0x22)
    }

    const SPEC_REQ: PassSpec = PassSpec::required("post::test_required", Phase::Wave);
    const SPEC_OPT: PassSpec = PassSpec::optional("post::test_optional", Phase::Wave);
    const PIPELINE: &[PostPass] = &[
        PostPass { spec: SPEC_REQ, run: req_pass },
        PostPass { spec: SPEC_OPT, run: opt_pass },
    ];

    let (e, plan) = certified(false);

    let Fixture { mut b, guest_values, .. } = fixture();
    b.m.lds_bytes = 128;
    let mut host_both = host_of(b, Vec::new());
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    assert!(untouched(&host_both, &ctx));
    let mut obs_both = RecordingObs::default();
    let mut runner_both = PassRunner::new(&mut obs_both, 0, host_both.module.stage);
    let remap_both = run_pipeline(&mut host_both, &ctx, &mut runner_both, PIPELINE, true).unwrap();
    assert_eq!(obs_both.passes, vec!["post::test_required", "post::test_optional"]);
    assert_eq!((remap_both.values.old_len(), remap_both.values.new_len()), (guest_values, guest_values + 2));

    let Fixture { mut b, guest_values, .. } = fixture();
    b.m.lds_bytes = 128;
    let mut host_req_only = host_of(b, Vec::new());
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let mut obs_req_only = RecordingObs::default();
    let mut runner_req_only = PassRunner::new(&mut obs_req_only, 0, host_req_only.module.stage);
    let remap_req_only = run_pipeline(&mut host_req_only, &ctx, &mut runner_req_only, PIPELINE, false).unwrap();
    assert_eq!(obs_req_only.passes, vec!["post::test_required"]);
    assert_eq!((remap_req_only.values.old_len(), remap_req_only.values.new_len()), (guest_values, guest_values + 1));

    let Fixture { mut b, guest_values, .. } = fixture();
    b.m.lds_bytes = 128;
    let mut host_untouched = host_of(b, Vec::new());
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let mut obs_untouched = RecordingObs::default();
    let mut runner_untouched = PassRunner::new(&mut obs_untouched, 0, host_untouched.module.stage);
    let remap_untouched = run_pipeline(&mut host_untouched, &ctx, &mut runner_untouched, &PIPELINE[1..], true).unwrap();
    assert!(obs_untouched.passes.is_empty());
    assert!(remap_untouched.is_identity());
}

#[test]
fn core_fold_gvn_respects_desc_meta_for_fold_pure_and_collective() {
    let Fixture { mut b, lid, k2, guest_values, .. } = fixture();
    let t = b.value(0, Ty::BOOL, Op::Bits(1));
    let sel_same = b.value(0, Ty::U32, Op::Select { condition: t, yes: lid, no: k2 });
    let sel_diff_repr = b.value(0, Ty::U32, Op::Select { condition: t, yes: lid, no: k2 });
    let sel_diff_flags = b.value(0, Ty::U32, Op::Select { condition: t, yes: lid, no: k2 });
    let c1 = b.value(0, Ty::U32, Op::Bits(77));
    let c2_same = b.value(0, Ty::U32, Op::Bits(77));
    let c3_diff_repr = b.value(0, Ty::U32, Op::Bits(77));
    let c4_diff_flags = b.value(0, Ty::U32, Op::Bits(77));
    let b1 = b.value(0, Ty::U32, Op::Host(HostOp::SubgroupBroadcastFirst { value: lid }));
    let b2_same = b.value(0, Ty::U32, Op::Host(HostOp::SubgroupBroadcastFirst { value: lid }));
    let b3_diff_repr = b.value(0, Ty::U32, Op::Host(HostOp::SubgroupBroadcastFirst { value: lid }));
    let b4_diff_flags = b.value(0, Ty::U32, Op::Host(HostOp::SubgroupBroadcastFirst { value: lid }));
    for v in [
        sel_same, sel_diff_repr, sel_diff_flags,
        c1, c2_same, c3_diff_repr, c4_diff_flags,
        b1, b2_same, b3_diff_repr, b4_diff_flags,
    ] {
        b.effect(0, |a| lds_store(a, k2, v));
    }
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();
    let mut host = host_of(b, Vec::new());
    let n = host.module.values.len();
    host.mem_meta.mem_plan = conservative_mem_plans(&host.module);
    host.mem_meta.desc_repr = vec![None; n];
    host.mem_meta.desc_flags = vec![DescFlags::NONE; n];
    host.mem_meta.desc_repr[lid.index()] = Some(DescRepr::Bda);
    host.mem_meta.desc_repr[sel_same.index()] = Some(DescRepr::Bda);
    host.mem_meta.desc_repr[sel_diff_repr.index()] = Some(DescRepr::Slot);
    host.mem_meta.desc_repr[sel_diff_flags.index()] = Some(DescRepr::Bda);
    host.mem_meta.desc_flags[sel_diff_flags.index()] = DescFlags::IMMUTABLE_CBV;
    host.mem_meta.desc_repr[c1.index()] = Some(DescRepr::Bda);
    host.mem_meta.desc_repr[c2_same.index()] = Some(DescRepr::Bda);
    host.mem_meta.desc_repr[c3_diff_repr.index()] = Some(DescRepr::Slot);
    host.mem_meta.desc_repr[c4_diff_flags.index()] = Some(DescRepr::Bda);
    host.mem_meta.desc_flags[c4_diff_flags.index()] = DescFlags::READ_ONLY;
    host.mem_meta.desc_repr[b1.index()] = Some(DescRepr::Slot);
    host.mem_meta.desc_flags[b1.index()] = DescFlags::UNIFORM_SLOT;
    host.mem_meta.desc_repr[b2_same.index()] = Some(DescRepr::Slot);
    host.mem_meta.desc_flags[b2_same.index()] = DescFlags::UNIFORM_SLOT;
    host.mem_meta.desc_repr[b3_diff_repr.index()] = Some(DescRepr::Bda);
    host.mem_meta.desc_flags[b3_diff_repr.index()] = DescFlags::UNIFORM_SLOT;
    host.mem_meta.desc_repr[b4_diff_flags.index()] = Some(DescRepr::Slot);
    host.mem_meta.sealed = true;

    assert!(desc_meta_compatible(&host, lid, sel_same));
    assert!(!desc_meta_compatible(&host, lid, sel_diff_repr));
    assert!(!desc_meta_compatible(&host, lid, sel_diff_flags));
    assert!(desc_meta_compatible(&host, c1, c2_same));
    assert!(!desc_meta_compatible(&host, c1, c3_diff_repr));
    assert!(!desc_meta_compatible(&host, c1, c4_diff_flags));
    assert!(desc_meta_compatible(&host, b1, b2_same));
    assert!(!desc_meta_compatible(&host, b1, b3_diff_repr));
    assert!(!desc_meta_compatible(&host, b1, b4_diff_flags));

    let (e, plan) = certified(false);
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let r = core(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    assert_eq!(r.image(sel_same), Image::Replaced(r.kept(lid).unwrap()), "matching desc_meta folds");
    assert!(r.kept(sel_diff_repr).is_some(), "mismatched desc_repr blocks fold");
    assert!(r.kept(sel_diff_flags).is_some(), "mismatched desc_flags blocks fold");
    assert_eq!(r.image(c2_same), Image::Replaced(r.kept(c1).unwrap()), "matching desc_meta pure GVN merges");
    assert!(r.kept(c3_diff_repr).is_some(), "mismatched desc_repr blocks pure GVN");
    assert!(r.kept(c4_diff_flags).is_some(), "mismatched desc_flags blocks pure GVN");
    assert_eq!(r.image(b2_same), Image::Replaced(r.kept(b1).unwrap()), "matching desc_meta collective GVN merges");
    assert!(r.kept(b3_diff_repr).is_some(), "mismatched desc_repr blocks collective GVN");
    assert!(r.kept(b4_diff_flags).is_some(), "mismatched desc_flags blocks collective GVN");
}

#[test]
fn post_pinned_compute_covers_route_cones_exchange_twins_and_lane_pair_shuffles() {
    use crate::v2::ir::{ExecMask, IntOp, Rounding, ShuffleKind};
    use crate::v2::wave::Fp32Site;
    use crate::v2::wave::dependence::PinnedRead;
    use crate::v2::wave::exchange::{ChunkGeometry, Exchange, ExchangeSite};

    let Fixture { mut b, lid, k2, guest_values, .. } = fixture();
    let cone_leaf = b.value(0, Ty::U32, Op::Bits(9));
    let cone_mid = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, cone_leaf])));
    let pinned_src = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[cone_mid, k2])));
    let pinned_key = b.value(0, Ty::U32, Op::Bits(11));
    let pinned_lanes = b.value(0, Ty::Mask, Op::Bits(12));
    let pinned_const = b.value(0, Ty::U32, Op::Bits(13));
    let dead_cond = b.value(0, Ty::BOOL, Op::Bits(1));
    let dead_mask = b.value(0, Ty::Mask, Op::Bits(0));
    let dead_phi = b.value(0, Ty::U32, Op::Bits(14));
    let fp_site = b.value(0, Ty::F32, Op::Bits(15));
    let fp_sw = b.value(0, Ty::F32, Op::Bits(16));
    let ex_val = b.value(0, Ty::U32, Op::Bits(17));
    let ex_exec = b.value(0, Ty::Mask, Op::Bits(18));
    let ex_trip = b.value(0, Ty::U32, Op::Bits(19));
    let ex_lds = b.value(0, Ty::U32, Op::Bits(20));
    let shfl_val = b.value(0, Ty::U32, Op::Bits(21));
    let shfl_op = b.value(0, Ty::U32, Op::Host(HostOp::Shuffle { kind: ShuffleKind::Xor, value: shfl_val, lane: k2 }));
    let twin_lo = b.value(0, Ty::U32, Op::Bits(22));
    let twin_hi = b.value(0, Ty::U32, Op::Bits(23));
    let unpinned = b.value(0, Ty::U32, Op::Bits(99));

    let origin: Vec<HalfOrigin> = (0..b.m.values.len())
        .map(|_| HalfOrigin { guest: None, owner: SliceOwner::Slice(0) })
        .collect();
    let mut host = host_of(b, origin);
    host.model = WaveModel::LanePairs;
    host.high_twin.insert(twin_lo, twin_hi);

    let (e, plan) = certified(false);
    let mut route = plan.route().clone();
    route.pinned.reads.insert(
        pinned_key,
        PinnedRead { source: pinned_src, lanes: LaneSet::First(pinned_lanes), empty: None },
    );
    route.pinned.constants.insert(pinned_const, 42);
    route.dead.push(Witness::Constant { edge: edge_id(0, 0), condition: dead_cond });
    route.dead.push(Witness::EmptyAny { edge: edge_id(0, 0), mask: dead_mask });
    route.dead.push(Witness::DeadAccess { phi: dead_phi, edge: edge_id(0, 0) });
    route.fp32.sites.push(Fp32Site {
        value: fp_site,
        flush_input: None,
        flush_output: None,
        rounding: Rounding::NearestEven,
    });
    route.fp32.software.push(fp_sw);
    route.exchange = Some(ExchangePlan {
        physical: [64, 1, 1],
        geometry: ChunkGeometry::new(64, 32, 64).unwrap(),
        base: 0,
        slot_bytes: 4,
        bytes: 8,
        per_wave: 8,
        vote_bytes: 0,
        sites: vec![ExchangeSite {
            value: ex_val,
            block: BlockId(0),
            exchange: Exchange::FirstLane { dwords: 1 },
            exec: ExecMask(ex_exec),
            offset: 0,
            bytes: 4,
            visit: Visit::Loop { header: BlockId(0), trip: ex_trip },
            trailing: false,
        }],
        rendezvous: Vec::new(),
        rendezvous_loops: Vec::new(),
        ordered_lds: vec![ex_lds],
        lane_proofs: Vec::new(),
    });

    let ctx = PostCtx::new(&e, &route, 16384, &NO_UNIFORMITY, guest_values);
    let anc = anchors(&host, &ctx);
    for v in [
        pinned_key, pinned_src, pinned_lanes, pinned_const,
        dead_cond, dead_mask, dead_phi, fp_site, fp_sw,
        ex_exec, ex_trip, ex_lds,
    ] {
        assert!(anc.contains(&v), "anchors must include {v:?}");
    }
    assert!(!anc.contains(&ex_val), "anchors excludes exchange site value so shfl_licm can fold in place");
    assert!(!anc.contains(&unpinned), "anchors must not include unpinned values");

    let p = PostPinned::compute(&host, &ctx);
    assert_eq!(p.kept_slice().len(), host.module.values.len());
    for v in [
        pinned_key, pinned_src, cone_mid, cone_leaf, lid, k2, pinned_lanes, pinned_const,
        dead_cond, dead_mask, dead_phi, fp_site, fp_sw,
        ex_val, ex_exec, ex_trip, ex_lds,
        shfl_val, twin_lo, twin_hi,
    ] {
        assert!(p.is_kept(v), "PostPinned must keep {v:?}");
    }
    assert!(p.is_twin(twin_lo) && p.is_twin(twin_hi), "high_twin endpoints are marked as twins");
    assert!(!p.is_twin(unpinned));
    assert!(!p.is_kept(unpinned), "unreferenced host value stays unpinned");
    assert!(!p.is_kept(shfl_op), "only Shuffle.value is pinned, not the Shuffle result");
    assert!(!p.is_block(0));
}
