use super::eval_tests::{EvalEnv, assert_kept_only_inside};
use super::{SPEC, run};
use crate::ResourceType;
use crate::v2::cfg::EdgeId;
use crate::v2::contracts::{Execution, V2Options, WaveLowering, WaveModel, WavePlan};
use crate::v2::driver::Observer;
use crate::v2::host::{DescFlags, DescRepr, HostMemMeta, HostModule, HostRemap, MemEmitPlan};
use crate::v2::ir::{
    AccessRole, Address, AtomicOp, CompType, DescKind, DescWord, DescriptorArm, EffectId,
    ExecMask, FxMap, HandleKey, HostField, HostOp, HostTexel, ImageDim, ImageOp, ImageShape, IntOp,
    LodMode, MemAccess, MemFlags, MemOp, MemSpace, Module, Op, OriginKey, PushKey, ResourceProvenance,
    SampleKind, SysValue, TableBounds, Ty, UserDataEntry, Value, ValueId,
    ViewKey, Width,
};
use crate::v2::opt::post::{PostCtx, PostDomCache, PostPass, run_pipeline, seal_mem_meta};
use crate::v2::opt::post::tests::conservative_mem_plans;
use crate::v2::pass::{PassEvent, PassRunner};
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::{Build, args, caps, lds_store, options};
use vesuvite_gpu_abi::push_plan::Kind;
use std::sync::LazyLock;
use vesuvite_gpu_abi::view_record::{NULL_SLOT, START_SHIFT, WORD_SHAPE, WORD_SLOT};

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

pub(super) const IMG2D: ImageShape = ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false };

pub(super) fn certified() -> (Execution, WavePlan) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    b.effect(0, |a| lds_store(a, lid, lid));
    b.m.lds_bytes = 128;
    let plan = WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap());
    (plan.execution().clone(), plan)
}

pub(super) fn native_host(b: Build) -> HostModule {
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
        half_origin: Vec::new(),
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: HostMemMeta::default(),
        lowering_meta: Default::default(),
    }
}

pub(super) fn seal_meta(host: &mut HostModule) {
    let n = host.module.values.len();
    let mut desc_repr = vec![None; n];
    for (i, v) in host.module.values.iter().enumerate() {
        if !matches!(v.ty, Ty::Desc(_)) {
            continue;
        }
        desc_repr[i] = match &v.op {
            Op::Descriptor(ResourceProvenance::Root { .. }) => Some(DescRepr::Bda),
            Op::Descriptor(_) => Some(DescRepr::Slot),
            _ => None,
        };
    }
    loop {
        let mut changed = false;
        for (i, v) in host.module.values.iter().enumerate() {
            if desc_repr[i].is_some() || !matches!(v.ty, Ty::Desc(_)) {
                continue;
            }
            let found = match &v.op {
                Op::Select { yes, no, .. } => desc_repr[yes.index()].or(desc_repr[no.index()]),
                Op::DescriptorPhi(arms) => arms.iter().find_map(|(_, a)| match a {
                    DescriptorArm::Bound(b) => desc_repr[b.index()],
                    _ => None,
                }),
                _ => None,
            };
            if found.is_some() {
                desc_repr[i] = found;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for (i, v) in host.module.values.iter().enumerate() {
        if desc_repr[i].is_none() && matches!(v.ty, Ty::Desc(_)) {
            desc_repr[i] = Some(DescRepr::Slot);
        }
    }
    host.mem_meta.desc_repr = desc_repr;
    host.mem_meta.desc_flags = vec![DescFlags::NONE; n];
    host.mem_meta.mem_plan = conservative_mem_plans(&host.module);
    host.mem_meta.sealed = true;
}

pub(super) fn root_desc(b: &mut Build, blk: usize, ty: Ty, slot: u8, kind: ResourceType) -> ValueId {
    b.value(blk, ty, Op::Descriptor(ResourceProvenance::Root { slot, kind }))
}

pub(super) fn table_desc(
    b: &mut Build,
    blk: usize,
    ty: Ty,
    slot: u8,
    index: ValueId,
    kind: ResourceType,
    bounds: TableBounds,
) -> ValueId {
    b.value(blk, ty, Op::Descriptor(ResourceProvenance::Table { slot, index, kind, bounds }))
}

pub(super) fn heap_desc(b: &mut Build, blk: usize, ty: Ty, index: ValueId, kind: ResourceType) -> ValueId {
    b.value(blk, ty, Op::Descriptor(ResourceProvenance::Heap { index, kind }))
}

pub(super) fn desc_phi(
    b: &mut Build,
    block: usize,
    ty: Ty,
    arms: Vec<(EdgeId, DescriptorArm)>,
) -> ValueId {
    let id = ValueId(b.m.values.len() as u32);
    b.m.values.push(Value { offset: id.index(), ty, op: Op::DescriptorPhi(arms), guard: None });
    let list = &mut b.m.blocks[block].instructions;
    let at = list
        .iter()
        .take_while(|x| matches!(b.m.values[x.index()].op, Op::Phi(_) | Op::DescriptorPhi(_)))
        .count();
    list.insert(at, id);
    id
}

pub(super) fn raw_buf_load(
    after: EffectId,
    desc: ValueId,
    index: Option<ValueId>,
    offset: ValueId,
) -> Op {
    raw_buf_load_at(after, desc, index, Some(offset), 0)
}

pub(super) fn raw_buf_load_at(
    after: EffectId,
    desc: ValueId,
    index: Option<ValueId>,
    offset: Option<ValueId>,
    constant: i32,
) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Load,
        space: MemSpace::Buffer,
        descriptor: Some(desc),
        sampler: None,
        address: Address::Offset { index, offset, soffset: None, constant },
        data: args(&[]),
        result: Some(Ty::U32),
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

pub(super) fn reaches_host_op(
    m: &Module,
    start: ValueId,
    pred: impl Fn(&HostOp) -> bool,
) -> bool {
    let mut seen = vec![false; m.values.len()];
    let mut work = vec![start];
    while let Some(v) = work.pop() {
        if seen[v.index()] {
            continue;
        }
        seen[v.index()] = true;
        let op = &m.values[v.index()].op;
        if matches!(op, Op::Host(h) if pred(h)) {
            return true;
        }
        op.for_each_operand(|u| work.push(u));
    }
    false
}

pub(super) fn typed_buf_load(
    after: EffectId,
    desc: ValueId,
    index: ValueId,
    view: Option<ViewKey>,
    non_uniform: bool,
) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Load,
        space: MemSpace::Buffer,
        descriptor: Some(desc),
        sampler: None,
        address: Address::Offset { index: Some(index), offset: None, soffset: None, constant: 0 },
        data: args(&[]),
        result: Some(Ty::F32),
        format: Some(1),
        dmask: 1,
        flags: MemFlags { non_uniform, ..MemFlags::default() },
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn img_mem(
    after: EffectId,
    op: MemOp,
    desc: ValueId,
    sampler: Option<ValueId>,
    coords: Vec<ValueId>,
    compare: Option<ValueId>,
    data: &[ValueId],
    result: Option<Ty>,
    view: Option<ViewKey>,
    non_uniform: bool,
) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op,
        space: MemSpace::Image,
        descriptor: Some(desc),
        sampler,
        address: Address::Image {
            coords,
            offset: None,
            bias: None,
            compare,
            lod: None,
            gradients: Vec::new(),
        },
        data: args(data),
        result,
        format: None,
        dmask: 1,
        flags: MemFlags { non_uniform, ..MemFlags::default() },
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view,
    }))
}

pub(super) fn count_host_ops(host: &HostModule, pred: impl Fn(&HostOp) -> bool) -> usize {
    host.module.values.iter().filter(|v| matches!(&v.op, Op::Host(h) if pred(h))).count()
}

/// What `kind` says of entry `entry` of the table at root `slot`, pushed.
pub(super) const fn pushed(slot: u8, entry: u16, kind: Kind, half: u8) -> HostOp {
    HostOp::PushWord { key: PushKey::Plan { slot, entry, kind, half } }
}

/// The read of a picked record's slot and start.
pub(super) fn picked_word(h: &HostOp) -> bool {
    matches!(h, HostOp::HeapWord { word, .. } if usize::from(*word) == WORD_SLOT)
}

/// The read of a picked record's stride.
pub(super) fn picked_shape(h: &HostOp) -> bool {
    matches!(h, HostOp::HeapWord { word, .. } if usize::from(*word) == WORD_SHAPE)
}

/// The starts cut from record words that `pred` knows.
pub(super) fn starts_of(host: &HostModule, pred: impl Fn(&HostOp) -> bool) -> Vec<ValueId> {
    let values = &host.module.values;
    let is_start = |op: &Op| match op {
        Op::Int(IntOp::Lshr, a) => {
            let &[word, by] = a.as_slice() else { return false };
            values[by.index()].op == Op::Bits(START_SHIFT.into()) && matches!(&values[word.index()].op, Op::Host(h) if pred(h))
        }
        _ => false,
    };
    (0..values.len() as u32).map(ValueId).filter(|v| is_start(&values[v.index()].op)).collect()
}

/// The slot of a record an access reads by: `slot`, or what it is where the access is inside its view.
pub(super) fn slot_of_record(host: &HostModule, slot: ValueId) -> ValueId {
    let is_null = |v: ValueId| host.module.values[v.index()].op == Op::Bits(NULL_SLOT.into());
    match host.module.values[slot.index()].op {
        Op::Select { yes, no, .. } if is_null(yes) => no,
        Op::Select { yes, no, .. } if is_null(no) => yes,
        _ => slot,
    }
}

/// The record word the slot `slot` is cut from.
pub(super) fn word_of_slot(host: &HostModule, slot: ValueId) -> ValueId {
    match &host.module.values[slot_of_record(host, slot).index()].op {
        Op::Int(IntOp::And, a) => a.as_slice()[0],
        other => panic!("no slot of a record: {other:?}"),
    }
}

/// The root parameters of a program: tables, and views given by their address.
pub(super) fn declare(b: &mut Build, tables: &[u8], views: &[u8]) {
    let tables = tables.iter().map(|&slot| (slot, crate::RootType::Table, 0));
    let views = views.iter().flat_map(|&slot| [0, 1].map(|dword| (slot, crate::RootType::Descriptor, dword)));
    b.m.interface.user_data = (0..).zip(tables.chain(views)).map(|(index, (slot, root, dword))| UserDataEntry { index, slot, root, dword }).collect();
}

/// The options of every program here.
static OPTIONS: LazyLock<V2Options> = LazyLock::new(|| options(caps(Width::W32, true)));

pub(super) fn ctx_of<'a>(execution: &'a Execution, plan: &'a WavePlan, guest_values: usize) -> PostCtx<'a> {
    PostCtx::new(execution, plan.route(), 16384, &NO_UNIFORMITY, guest_values).with_options(&OPTIONS)
}

fn pass_seal(
    host: &mut HostModule,
    ctx: &PostCtx<'_>,
    _cache: &mut PostDomCache,
) -> Result<HostRemap, crate::v2::contracts::V2Error> {
    seal_mem_meta::run(host, ctx)
}

fn pass_lower(
    host: &mut HostModule,
    ctx: &PostCtx<'_>,
    _cache: &mut PostDomCache,
) -> Result<HostRemap, crate::v2::contracts::V2Error> {
    run(host, ctx)
}

#[test]
fn chained_seal_mem_meta_and_lower_desc_via_pass_runner() {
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

    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let f0 = b.value(0, Ty::F32, Op::Bits(0));
    let d_root = root_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, ResourceType::Srv);
    let root_eff = b.effect(0, |a| raw_buf_load(a, d_root, None, lid));
    let root_val = b.value(0, Ty::U32, Op::Loaded(EffectId(root_eff)));
    let d_tbl = table_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 1, k0, ResourceType::Srv, TableBounds::Header);
    let dw_lo = b.value(0, Ty::U32, Op::DescWord { desc: d_tbl, word: DescWord::BufferAddress(0) });
    let dw_len = b.value(0, Ty::U32, Op::DescWord { desc: d_tbl, word: DescWord::BufferRecords });
    let buf_eff = b.effect(0, |a| raw_buf_load(a, d_tbl, Some(lid), k0));
    let buf_val = b.value(0, Ty::U32, Op::Loaded(EffectId(buf_eff)));
    let d_img = heap_desc(&mut b, 0, Ty::Desc(DescKind::Image(IMG2D)), k0, ResourceType::Srv);
    let d_samp = heap_desc(&mut b, 0, Ty::Desc(DescKind::Sampler), k0, ResourceType::Sampler);
    let sample = MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Zero, clamp: false });
    let img_eff = b.effect(0, |a| {
        img_mem(a, sample, d_img, Some(d_samp), vec![f0, f0], None, &[], Some(Ty::F32), None, false)
    });
    let img_val = b.value(0, Ty::F32, Op::Loaded(EffectId(img_eff)));
    let img_u = b.value(0, Ty::U32, Op::Bitcast(img_val));
    for v in [root_val, dw_lo, dw_len, buf_val, img_u] {
        b.effect(0, |a| lds_store(a, k0, v));
    }
    b.m.lds_bytes = 64;
    b.m.verify().unwrap();

    let old_v = b.m.values.len();
    let mut host = native_host(b);
    let (e, plan) = certified();
    let ctx = ctx_of(&e, &plan, old_v);
    let pipeline = [
        PostPass { spec: seal_mem_meta::SPEC, run: pass_seal },
        PostPass { spec: SPEC, run: pass_lower },
    ];
    let mut obs = RecordingObs::default();
    let mut runner = PassRunner::new(&mut obs, 0, host.module.stage);
    let remap = run_pipeline(&mut host, &ctx, &mut runner, &pipeline, false).unwrap();

    assert_eq!(obs.passes, vec!["post::seal_mem_meta", "post::lower_desc"]);
    assert!(host.mem_meta.sealed);
    assert!(remap.values.new_len() > old_v);
    host.verify().unwrap();
    let root = |dword| HostOp::PushWord { key: PushKey::Root { slot: 0, dword } };
    let (records, address) = (pushed(1, 0, Kind::Records, 0), pushed(1, 0, Kind::TitleAddress, 0));
    // A stride is no word of the plan.
    let stride = HostOp::TableWord { slot: 1, entry: 0, word: WORD_SHAPE as u8 };
    for op in [root(0), root(1), pushed(1, 0, Kind::Slot, 0), records, address, stride] {
        assert_eq!(count_host_ops(&host, |h| *h == op), 1, "{op:?}");
    }
    assert_eq!(count_host_ops(&host, picked_word), 1);
    assert_eq!(count_host_ops(&host, |h| matches!(h, HostOp::SamplerHeapSlot { .. })), 1);
    for (fact, op) in [(dw_lo, address), (dw_len, records)] {
        let Op::Bitcast(word) = host.module.values[fact.index()].op else { panic!("no copy of a push word") };
        assert_eq!(host.module.values[word.index()].op, Op::Host(op));
    }
    let Op::Mem(a) = &host.module.values[img_eff.index()].op else { panic!("expected Op::Mem") };
    assert!(matches!(host.module.values[a.descriptor.unwrap().index()].op, Op::Host(HostOp::BindHandle { key: HandleKey::Image { .. }, .. })));
    assert!(matches!(host.module.values[a.sampler.unwrap().index()].op, Op::Host(HostOp::BindHandle { key: HandleKey::Sampler, .. })));
}

#[test]
fn a_root_view_is_one_address_at_entry() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let descs = [(); 2].map(|()| root_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 2, ResourceType::Srv));
    let loads = descs.map(|d| b.effect(0, |a| raw_buf_load(a, d, None, lid)));
    for load in loads {
        let v = b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
        b.effect(0, |a| lds_store(a, lid, v));
    }
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();

    let mut host = native_host(b);
    seal_meta(&mut host);
    let (e, plan) = certified();
    let ctx = ctx_of(&e, &plan, host.module.values.len());
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let halves = [0, 1].map(|dword| Op::Host(HostOp::PushWord { key: PushKey::Root { slot: 2, dword } }));
    assert_eq!(count_host_ops(&host, |h| matches!(h, HostOp::PushWord { .. })), 2);
    let at_entry = &host.module.blocks[0].instructions;
    assert_eq!([2, 3].map(|at| host.module.values[at_entry[at].index()].op.clone()), halves);
    let base = at_entry[5];
    assert_eq!(host.module.values[base.index()].ty, Ty::U64);
    for load in loads {
        let Op::Mem(a) = &host.module.values[load.index()].op else { panic!("expected Op::Mem") };
        assert!(matches!(a.address, Address::Pointer { address, offset: Some(offset), constant: 0 } if (address, offset) == (base, lid)), "{:?}", a.address);
    }
}

#[test]
fn entry_and_pick_carry_their_flags_starts_and_lengths() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let d_const = table_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k2, ResourceType::Cbv, TableBounds::Static(8));
    let d_dyn = heap_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), lid, ResourceType::Srv);
    let m_const = b.effect(0, |a| raw_buf_load(a, d_const, None, k0));
    let m_dyn = b.effect(0, |a| raw_buf_load(a, d_dyn, Some(lid), k0));
    let m_dyn_dup = b.effect(0, |a| raw_buf_load(a, d_dyn, None, k0));
    let m_d3 = b.effect(0, |a| raw_buf_load(a, d_const, None, k0));
    let dw_addr = b.value(0, Ty::U32, Op::DescWord { desc: d_const, word: DescWord::BufferAddress(0) });
    let dw_rec = b.value(0, Ty::U32, Op::DescWord { desc: d_const, word: DescWord::BufferRecords });
    for eff in [m_const, m_dyn, m_dyn_dup, m_d3] {
        let v = b.value(0, Ty::U32, Op::Loaded(EffectId(eff)));
        b.effect(0, |a| lds_store(a, k0, v));
    }
    b.effect(0, |a| lds_store(a, k0, dw_addr));
    b.effect(0, |a| lds_store(a, k0, dw_rec));
    b.m.lds_bytes = 64;
    b.m.verify().unwrap();

    let mut host = native_host(b);
    seal_meta(&mut host);
    host.mem_meta.desc_flags[d_const.index()] = DescFlags::UNIFORM_SLOT
        .union(DescFlags::SHIFT_ZERO)
        .union(DescFlags::IMMUTABLE_CBV)
        .union(DescFlags::READ_ONLY);
    host.mem_meta.mem_plan.insert(m_d3, MemEmitPlan { branchless_d3: true, ..Default::default() });
    let (e, plan) = certified();
    let ctx = ctx_of(&e, &plan, host.module.values.len());
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let slot_of = |m: ValueId| match &host.module.values[m.index()].op {
        Op::Mem(a) => match a.address {
            Address::BufferSlot { slot, .. } => slot_of_record(&host, slot),
            _ => panic!("expected BufferSlot, got {:?}", a.address),
        },
        _ => panic!("expected Op::Mem"),
    };
    let (const_slot, dyn_slot) = (slot_of(m_const), slot_of(m_dyn));
    assert_eq!((slot_of(m_d3), slot_of(m_dyn_dup)), (const_slot, dyn_slot));
    let const_word = word_of_slot(&host, const_slot);
    let entry = pushed(0, 2, Kind::Slot, 0);
    assert_eq!(host.module.values[const_word.index()].op, Op::Host(entry));
    assert!(matches!(&host.module.values[word_of_slot(&host, dyn_slot).index()].op, Op::Host(h) if picked_word(h)));
    assert_eq!((count_host_ops(&host, |h| *h == entry), count_host_ops(&host, picked_word)), (1, 1));
    let all = DescFlags::UNIFORM_SLOT.union(DescFlags::SHIFT_ZERO).union(DescFlags::IMMUTABLE_CBV).union(DescFlags::READ_ONLY);
    for v in [const_word, const_slot] {
        assert!(host.mem_meta.desc_flags[v.index()].contains(all));
    }
    assert!(!host.mem_meta.desc_flags[dyn_slot.index()].contains(DescFlags::UNIFORM_SLOT));
    assert_eq!((starts_of(&host, |h| *h == entry).len(), starts_of(&host, picked_word).len()), (0, 1));
    assert_eq!((count_host_ops(&host, picked_shape), count_host_ops(&host, |h| matches!(h, HostOp::TableWord { .. }))), (1, 0));
    assert_eq!(count_host_ops(&host, |h| matches!(h, HostOp::BufferLen { slot, ro: true } if *slot == const_slot)), 1);
    assert_eq!(count_host_ops(&host, |h| matches!(h, HostOp::BufferLen { slot, ro: false } if *slot == dyn_slot)), 1);
    for (fact, kind) in [(dw_addr, Kind::TitleAddress), (dw_rec, Kind::Records)] {
        let Op::Bitcast(word) = host.module.values[fact.index()].op else { panic!("no copy of a push word") };
        assert_eq!(host.module.values[word.index()].op, Op::Host(pushed(0, 2, kind, 0)));
    }

    // Verify read_only_buffers => ro: true, and branchless_d3 => no BufferLen.
    for (ro_bufs, d3, want_len, want_ro) in [(true, false, 1, true), (false, true, 0, false)] {
        let mut bx = Build::cs(Width::W32, [32, 1, 1]);
        let k0 = bx.value(0, Ty::U32, Op::Bits(0));
        let d = table_desc(&mut bx, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Srv, TableBounds::Header);
        let m = bx.effect(0, |a| raw_buf_load(a, d, None, k0));
        let l = bx.value(0, Ty::U32, Op::Loaded(EffectId(m)));
        bx.effect(0, |a| lds_store(a, k0, l));
        bx.m.lds_bytes = 64;
        bx.m.verify().unwrap();
        let mut h = native_host(bx);
        seal_meta(&mut h);
        h.mem_meta.read_only_buffers = ro_bufs;
        if d3 {
            h.mem_meta.mem_plan.insert(m, MemEmitPlan { branchless_d3: true, ..Default::default() });
        }
        let c = ctx_of(&e, &plan, h.module.values.len());
        run(&mut h, &c).unwrap();
        h.verify().unwrap();
        assert_eq!(count_host_ops(&h, |op| matches!(op, HostOp::BufferLen { .. })), want_len);
        if want_ro {
            assert_eq!(count_host_ops(&h, |op| matches!(op, HostOp::BufferLen { ro: true, .. })), 1);
        }
    }
}

#[test]
fn heap_view_and_sampler_lowering_and_immediate_sampler_preserved() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let f0 = b.value(0, Ty::F32, Op::Bits(0));
    let d_img = heap_desc(&mut b, 0, Ty::Desc(DescKind::Image(IMG2D)), k0, ResourceType::Srv);
    let s_heap = heap_desc(&mut b, 0, Ty::Desc(DescKind::Sampler), k1, ResourceType::Sampler);
    let s_imm = b.value(0, Ty::Desc(DescKind::Sampler), Op::Descriptor(ResourceProvenance::ImmediateSampler([1, 2, 3, 4])));
    let sample = MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Zero, clamp: false });
    let m_heap = b.effect(0, |a| img_mem(a, sample, d_img, Some(s_heap), vec![f0, f0], None, &[], Some(Ty::F32), None, false));
    let m_imm = b.effect(0, |a| img_mem(a, sample, d_img, Some(s_imm), vec![f0, f0], None, &[], Some(Ty::F32), None, false));
    for m in [m_heap, m_imm] {
        let f = b.value(0, Ty::F32, Op::Loaded(EffectId(m)));
        let u = b.value(0, Ty::U32, Op::Bitcast(f));
        b.effect(0, |a| lds_store(a, k0, u));
    }
    b.m.lds_bytes = 64;
    b.m.verify().unwrap();

    let mut host = native_host(b);
    seal_meta(&mut host);
    let (e, plan) = certified();
    let ctx = ctx_of(&e, &plan, host.module.values.len());
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let place = |h: &HostOp| matches!(h, HostOp::HeapWord { index, .. } if host.module.values[index.index()].op == Op::Bits(0));
    assert_eq!((count_host_ops(&host, picked_word), count_host_ops(&host, place)), (1, 1));
    assert_eq!(count_host_ops(&host, |h| matches!(h, HostOp::SamplerHeapSlot { index } if *index == k1)), 1);
    assert_eq!(count_host_ops(&host, |h| matches!(h, HostOp::BindHandle { key: HandleKey::Sampler, .. })), 1);
    let Op::Mem(a) = &host.module.values[m_heap.index()].op else { panic!("expected Op::Mem") };
    assert!(matches!(host.module.values[a.sampler.unwrap().index()].op, Op::Host(HostOp::BindHandle { key: HandleKey::Sampler, .. })));
    let Op::Mem(a_imm) = &host.module.values[m_imm.index()].op else { panic!("expected Op::Mem") };
    assert_eq!(a_imm.sampler, Some(s_imm));
}

#[test]
fn a_sampler_in_a_table_is_refused() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let f0 = b.value(0, Ty::F32, Op::Bits(0));
    let d_img = heap_desc(&mut b, 0, Ty::Desc(DescKind::Image(IMG2D)), k0, ResourceType::Srv);
    let sampler = table_desc(&mut b, 0, Ty::Desc(DescKind::Sampler), 3, k0, ResourceType::Sampler, TableBounds::Static(4));
    let sample = MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Zero, clamp: false });
    b.effect(0, |a| img_mem(a, sample, d_img, Some(sampler), vec![f0, f0], None, &[], Some(Ty::F32), None, false));
    let mut host = native_host(b);
    seal_meta(&mut host);
    let (e, plan) = certified();
    let ctx = ctx_of(&e, &plan, host.module.values.len());
    let err = format!("{:?}", run(&mut host, &ctx).unwrap_err());
    assert!(err.contains("records: sampler in a table"), "{err}");
}

#[test]
fn image_typed_buffer_desc_word_bind_handle_and_skips() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let f0 = b.value(0, Ty::F32, Op::Bits(0));
    let d_img = table_desc(&mut b, 0, Ty::Desc(DescKind::Image(IMG2D)), 0, k0, ResourceType::Srv, TableBounds::Static(4));
    let d_uav = table_desc(&mut b, 0, Ty::Desc(DescKind::Image(IMG2D)), 0, k1, ResourceType::Uav, TableBounds::Static(4));
    let d_a64 = heap_desc(&mut b, 0, Ty::Desc(DescKind::Image(IMG2D)), k1, ResourceType::Uav);
    let d_tbuf = table_desc(&mut b, 0, Ty::Desc(DescKind::TypedBuffer), 1, k0, ResourceType::Srv, TableBounds::Static(4));
    let d_nu = heap_desc(&mut b, 0, Ty::Desc(DescKind::Image(IMG2D)), k0, ResourceType::Srv);
    let s_heap = heap_desc(&mut b, 0, Ty::Desc(DescKind::Sampler), k0, ResourceType::Sampler);
    let tb_view = ViewKey {
        origin: OriginKey::Table { slot: 1 },
        kind: DescKind::TypedBuffer,
        comp: CompType::Float,
        role: AccessRole::Read,
    };
    let m_load = b.effect(0, |a| img_mem(a, MemOp::Image(ImageOp::Load { mip: false }), d_img, None, vec![k0, k0], None, &[], Some(Ty::F32), None, false));
    let m_store = b.effect(0, |a| img_mem(a, MemOp::Image(ImageOp::Store { mip: false }), d_uav, None, vec![k0, k0], None, &[k0], None, None, false));
    let m_resinfo = b.effect(0, |a| img_mem(a, MemOp::Image(ImageOp::GetResinfo), d_img, None, Vec::new(), None, &[], Some(Ty::U32), None, false));
    let m_tbuf = b.effect(0, |a| typed_buf_load(a, d_tbuf, k0, Some(tb_view), false));
    let m_nu = b.effect(0, |a| img_mem(a, MemOp::Image(ImageOp::Load { mip: false }), d_nu, None, vec![k0, k0], None, &[], Some(Ty::F32), None, true));
    let m_atomic = b.effect(0, |a| img_mem(a, MemOp::Atomic { op: AtomicOp::Add, returns: true }, d_uav, None, vec![k0, k0], None, &[k1], Some(Ty::U32), None, false));
    let m_a64 = b.effect(0, |a| img_mem(a, MemOp::Image(ImageOp::Store { mip: false }), d_a64, None, vec![k0, k0], None, &[k0], None, None, false));
    let cmp_op = MemOp::Image(ImageOp::Sample { kind: SampleKind::Compare, lod: LodMode::Zero, clamp: false });
    let m_cmp = b.effect(0, |a| img_mem(a, cmp_op, d_img, Some(s_heap), vec![f0, f0], Some(f0), &[], Some(Ty::F32), None, false));
    let dw_img = b.value(0, Ty::U32, Op::DescWord { desc: d_img, word: DescWord::Image(1) });
    let dw_tb = b.value(0, Ty::U32, Op::DescWord { desc: d_tbuf, word: DescWord::BufferRecords });
    b.effect(0, |a| lds_store(a, k0, dw_img));
    b.effect(0, |a| lds_store(a, k0, dw_tb));
    b.m.lds_bytes = 64;
    b.m.verify().unwrap();

    let mut host = native_host(b);
    seal_meta(&mut host);
    host.mem_meta.desc_flags[d_a64.index()].insert(DescFlags::ATOMIC64_IMG);
    host.mem_meta.half_views.insert((OriginKey::Table { slot: 1 }, Some(0)));
    let (e, plan) = certified();
    let ctx = ctx_of(&e, &plan, host.module.values.len());
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    for m in [m_load, m_store, m_resinfo, m_tbuf] {
        let Op::Mem(a) = &host.module.values[m.index()].op else { panic!("expected Op::Mem") };
        let bh = a.descriptor.unwrap();
        assert!(matches!(host.module.values[bh.index()].op, Op::Host(HostOp::BindHandle { .. })));
        assert_eq!(host.mem_meta.desc_repr[bh.index()], Some(DescRepr::Slot));
    }
    if let Op::Mem(a) = &host.module.values[m_load.index()].op {
        assert!(matches!(
            host.module.values[a.descriptor.unwrap().index()].op,
            Op::Host(HostOp::BindHandle { key: HandleKey::Image { depth: false, storage: false, .. }, .. })
        ));
    }
    if let Op::Mem(a) = &host.module.values[m_tbuf.index()].op {
        assert!(matches!(
            host.module.values[a.descriptor.unwrap().index()].op,
            Op::Host(HostOp::BindHandle { key: HandleKey::TypedBuffer { texel: HostTexel::Uint, storage: false }, .. })
        ));
    }
    if let Op::Mem(a) = &host.module.values[m_nu.index()].op {
        assert!(matches!(
            host.module.values[a.descriptor.unwrap().index()].op,
            Op::Host(HostOp::BindHandle { key: HandleKey::Image { depth: false, storage: false, .. }, .. })
        ));
    }
    assert_eq!(
        count_host_ops(&host, |h| matches!(h, HostOp::BindHandle { key: HandleKey::Image { .. }, .. })),
        4,
        "atomic/a64 image accesses must not emit BindHandles"
    );
    for (m, want_a64) in [(m_atomic, false), (m_a64, true)] {
        let Op::Mem(a) = &host.module.values[m.index()].op else { panic!("expected Op::Mem") };
        let sd = a.descriptor.unwrap();
        assert!(matches!(host.module.values[sd.index()].op, Op::Host(HostOp::SlotDesc { kind: DescKind::Image(IMG2D), .. })));
        assert_eq!(host.mem_meta.desc_flags[sd.index()].contains(DescFlags::ATOMIC64_IMG), want_a64);
    }
    if let Op::Mem(a) = &host.module.values[m_cmp.index()].op {
        assert!(matches!(
            host.module.values[a.descriptor.unwrap().index()].op,
            Op::Host(HostOp::BindHandle { key: HandleKey::Image { depth: true, storage: false, .. }, .. })
        ));
        assert!(matches!(host.module.values[a.sampler.unwrap().index()].op, Op::Host(HostOp::BindHandle { key: HandleKey::Sampler, .. })));
    }
    for dw in [dw_img, dw_tb] {
        let Op::DescWord { desc, .. } = &host.module.values[dw.index()].op else { panic!("expected DescWord") };
        assert!(matches!(host.module.values[desc.index()].op, Op::Host(HostOp::BindHandle { .. })));
    }
}

#[test]
fn indexed_raw_load_retains_carrier_and_metadata_across_post_dce() {
    let (e, plan) = certified();

    // 1. Indexed raw load of a pick + root view load survive full opt::post fold/GVN/DCE.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let d_tbl = heap_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), lid, ResourceType::Srv);
    let d_root = root_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, ResourceType::Srv);
    let m_tbl = b.effect(0, |a| raw_buf_load_at(a, d_tbl, Some(lid), Some(k4), 16));
    let v_tbl = b.value(0, Ty::U32, Op::Loaded(EffectId(m_tbl)));
    let m_bda = b.effect(0, |a| raw_buf_load_at(a, d_root, None, Some(lid), 8));
    let v_bda = b.value(0, Ty::U32, Op::Loaded(EffectId(m_bda)));
    b.effect(0, |a| lds_store(a, k0, v_tbl));
    b.effect(0, |a| lds_store(a, k4, v_bda));
    b.m.lds_bytes = 64;
    declare(&mut b, &[], &[0]);
    b.m.verify().unwrap();

    let old_v = b.m.values.len();
    let mut host = native_host(b);
    let ctx = ctx_of(&e, &plan, old_v);
    let remap = crate::v2::opt::post::run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let root = |dword| HostOp::PushWord { key: PushKey::Root { slot: 0, dword } };
    for op in [root(0), root(1), HostOp::HostBlockAddress { field: HostField::ViewHeap }] {
        assert_eq!(count_host_ops(&host, |h| *h == op), 1, "{op:?}");
    }
    assert_eq!((count_host_ops(&host, picked_word), count_host_ops(&host, picked_shape)), (1, 1));
    assert_eq!(count_host_ops(&host, |h| matches!(h, HostOp::BufferLen { .. })), 1);

    let m_tbl_post = remap.kept(m_tbl).expect("table load kept");
    let Op::Mem(a_tbl) = &host.module.values[m_tbl_post.index()].op else { panic!("expected Op::Mem") };
    assert!(a_tbl.descriptor.is_none(), "lowered raw slot load must drop original descriptor");
    let Address::BufferSlot { slot: tbl_slot, byte: tbl_byte } = a_tbl.address else {
        panic!("expected lowered raw slot Address::BufferSlot, got {:?}", a_tbl.address);
    };
    assert!(a_tbl.guard.is_none(), "a shader that writes no buffer reads without a branch");
    // Lane 2 reads dword (2 * 8 + 4 + 16 + 4) / 4.
    let lane = |len| EvalEnv { lid: 2, stride: 8, shift: 4, len, ..Default::default() };
    assert_kept_only_inside(&host, m_tbl_post, lane(11), lane(10));
    assert!(reaches_host_op(&host.module, tbl_slot, picked_word));
    for pred in [picked_word, picked_shape, |h: &HostOp| matches!(h, HostOp::BufferLen { .. })] {
        assert!(reaches_host_op(&host.module, tbl_byte, pred));
    }

    let m_bda_post = remap.kept(m_bda).expect("bda load kept");
    let Op::Mem(a_bda) = &host.module.values[m_bda_post.index()].op else { panic!("expected Op::Mem") };
    assert!(a_bda.descriptor.is_none(), "lowered raw BDA load must drop original descriptor");
    let Address::Pointer { address: bda_base, offset: Some(_), constant: 0 } = a_bda.address else {
        panic!("expected lowered BDA Address::Pointer, got {:?}", a_bda.address);
    };
    assert!(a_bda.guard.is_none(), "nothing is compared with a root view");
    assert!([0, 1].into_iter().all(|dword| reaches_host_op(&host.module, bda_base, |h| *h == root(dword))));

    // 2. branchless_d3 indexed raw load retains carrier + Shift/Stride with zero BufferLen and guard: None.
    let mut bd = Build::cs(Width::W32, [32, 1, 1]);
    let lid = bd.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = bd.value(0, Ty::U32, Op::Bits(0));
    let k4 = bd.value(0, Ty::U32, Op::Bits(4));
    let d_d3 = table_desc(&mut bd, 0, Ty::Desc(DescKind::Buffer), 2, k0, ResourceType::Srv, TableBounds::Header);
    let m_d3 = bd.effect(0, |a| raw_buf_load_at(a, d_d3, Some(lid), Some(k4), 16));
    let v_d3 = bd.value(0, Ty::U32, Op::Loaded(EffectId(m_d3)));
    bd.effect(0, |a| lds_store(a, k0, v_d3));
    bd.m.lds_bytes = 64;
    declare(&mut bd, &[2], &[]);
    bd.m.verify().unwrap();

    let old_vd = bd.m.values.len();
    let mut host_d3 = native_host(bd);
    let robust = V2Options { robust_ssbo_loads: true, ..*OPTIONS };
    let ctx_d3 = ctx_of(&e, &plan, old_vd).with_options(&robust);
    let d3_remap = crate::v2::opt::post::run(&mut host_d3, &ctx_d3).unwrap();
    host_d3.verify().unwrap();

    let (word, shape) = (pushed(2, 0, Kind::Slot, 0), HostOp::TableWord { slot: 2, entry: 0, word: WORD_SHAPE as u8 });
    assert_eq!([word, shape].map(|op| count_host_ops(&host_d3, |h| *h == op)), [1, 1]);
    assert_eq!(count_host_ops(&host_d3, |h| matches!(h, HostOp::BufferLen { .. })), 0);

    let m_d3_post = d3_remap.kept(m_d3).expect("d3 load kept");
    let Op::Mem(a_d3) = &host_d3.module.values[m_d3_post.index()].op else { panic!("expected Op::Mem") };
    assert!(a_d3.descriptor.is_none(), "lowered D3 load must drop original descriptor");
    assert!(a_d3.guard.is_none(), "branchless D3 must keep guard None");
    let Address::BufferSlot { slot: d3_slot, byte: d3_byte } = a_d3.address else {
        panic!("expected clamped D3 Address::BufferSlot, got {:?}", a_d3.address);
    };
    assert!(reaches_host_op(&host_d3.module, d3_slot, |h| *h == word));
    assert!([word, shape].into_iter().all(|op| reaches_host_op(&host_d3.module, d3_byte, |h| *h == op)));

    // 3. Raw Slot Atomic and subword Root BDA load also survive opt::post::run cleanly.
    let mut ba = Build::cs(Width::W32, [32, 1, 1]);
    let lid = ba.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = ba.value(0, Ty::U32, Op::Bits(0));
    let k1 = ba.value(0, Ty::U32, Op::Bits(1));
    let d_uav = table_desc(&mut ba, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Uav, TableBounds::Static(4));
    let d_sub = root_desc(&mut ba, 0, Ty::Desc(DescKind::Buffer), 1, ResourceType::Srv);
    let m_atom = ba.effect(0, |a| {
        Op::Mem(Box::new(MemAccess {
            after: a,
            op: MemOp::Atomic { op: AtomicOp::Add, returns: true },
            space: MemSpace::Buffer,
            descriptor: Some(d_uav),
            sampler: None,
            address: Address::Offset { index: Some(lid), offset: None, soffset: None, constant: 0 },
            data: args(&[k1]),
            result: Some(Ty::U32),
            format: None,
            dmask: 0,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    });
    let v_atom = ba.value(0, Ty::U32, Op::Loaded(EffectId(m_atom)));
    let m_sub = ba.effect(0, |a| {
        Op::Mem(Box::new(MemAccess {
            after: a,
            op: MemOp::Load,
            space: MemSpace::Buffer,
            descriptor: Some(d_sub),
            sampler: None,
            address: Address::Offset { index: None, offset: Some(lid), soffset: None, constant: -4 },
            data: args(&[]),
            result: Some(Ty::U32),
            format: None,
            dmask: 0,
            flags: MemFlags { byte: true, ..MemFlags::default() },
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    });
    let v_sub = ba.value(0, Ty::U32, Op::Loaded(EffectId(m_sub)));
    ba.effect(0, |a| lds_store(a, k0, v_atom));
    ba.effect(0, |a| lds_store(a, k0, v_sub));
    ba.m.lds_bytes = 64;
    declare(&mut ba, &[0], &[1]);
    ba.m.verify().unwrap();

    let old_va = ba.m.values.len();
    let mut host_a = native_host(ba);
    let ctx_a = ctx_of(&e, &plan, old_va);
    let remap_a = crate::v2::opt::post::run(&mut host_a, &ctx_a).unwrap();
    host_a.verify().unwrap();

    let m_atom_post = remap_a.kept(m_atom).expect("atomic kept");
    let Op::Mem(a_atom) = &host_a.module.values[m_atom_post.index()].op else { panic!("expected Op::Mem") };
    assert!(a_atom.descriptor.is_none());
    assert!(matches!(a_atom.address, Address::BufferSlot { .. }));
    assert!(reaches_host_op(&host_a.module, a_atom.guard.expect("atomic guard"), |h| matches!(h, HostOp::BufferLen { ro: false, .. })));
    let m_sub_post = remap_a.kept(m_sub).expect("subword bda kept");
    let Op::Mem(a_sub) = &host_a.module.values[m_sub_post.index()].op else { panic!("expected Op::Mem") };
    assert!(a_sub.descriptor.is_none());
    assert!(matches!(a_sub.address, Address::Pointer { offset: Some(_), constant: 0, .. }));
    assert!(a_sub.guard.is_none());

    // 4. Constants at a fixed offset are read by address through final DCE, beside a UAV store that keeps its slot and start.
    let mut bc = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = bc.value(0, Ty::U32, Op::Bits(0));
    let k1 = bc.value(0, Ty::U32, Op::Bits(1));
    let d_cbv = table_desc(&mut bc, 0, Ty::Desc(DescKind::Buffer), 3, k0, ResourceType::Cbv, TableBounds::Static(4));
    let d_uav_w = table_desc(&mut bc, 0, Ty::Desc(DescKind::Buffer), 4, k0, ResourceType::Uav, TableBounds::Static(4));
    let m_cbv = bc.effect(0, |a| raw_buf_load_at(a, d_cbv, None, None, 16));
    let v_cbv = bc.value(0, Ty::U32, Op::Loaded(EffectId(m_cbv)));
    bc.effect(0, |a| {
        Op::Mem(Box::new(MemAccess {
            after: a,
            op: MemOp::Store,
            space: MemSpace::Buffer,
            descriptor: Some(d_uav_w),
            sampler: None,
            address: Address::Offset { index: None, offset: Some(k1), soffset: None, constant: 0 },
            data: args(&[v_cbv]),
            result: None,
            format: None,
            dmask: 0,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    });
    declare(&mut bc, &[3, 4], &[]);
    bc.m.verify().unwrap();

    let old_vc = bc.m.values.len();
    let mut host_c = native_host(bc);
    let ctx_c = ctx_of(&e, &plan, old_vc);
    let remap_c = crate::v2::opt::post::run(&mut host_c, &ctx_c).unwrap();
    host_c.verify().unwrap();

    let m_cbv_post = remap_c.kept(m_cbv).expect("static CBV D3 load kept");
    let Op::Mem(a_cbv) = &host_c.module.values[m_cbv_post.index()].op else { panic!("expected Op::Mem") };
    assert!(a_cbv.descriptor.is_none() && a_cbv.guard.is_none());
    let Address::Pointer { address, offset: None, constant: 16 } = a_cbv.address else {
        panic!("expected constants by address, got {:?}", a_cbv.address);
    };
    assert!([0, 1].into_iter().all(|half| reaches_host_op(&host_c.module, address, |h| *h == pushed(3, 0, Kind::Constant, half))));
    let stored = host_c.module.values.iter().find_map(|v| match &v.op {
        Op::Mem(a) if a.op == MemOp::Store && a.space == MemSpace::Buffer => Some(a.address.clone()),
        _ => None,
    });
    let Some(Address::BufferSlot { slot, byte }) = stored else { panic!("the UAV store is not lowered: {stored:?}") };
    assert!([slot, byte].into_iter().all(|v| reaches_host_op(&host_c.module, v, |h| *h == pushed(4, 0, Kind::Slot, 0))));
    assert_eq!(count_host_ops(&host_c, |h| *h == pushed(3, 0, Kind::Slot, 0) || matches!(h, HostOp::TableWord { .. })), 0);
}
