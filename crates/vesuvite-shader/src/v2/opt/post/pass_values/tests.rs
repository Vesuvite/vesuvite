//! The pass changes no value: a small interpreter runs a mesh program before and after for all four lane groups. And what it kept per lane no longer crosses as one value.
use super::*;
use crate::HwStage;
use crate::v2::contracts::{ComputeLimits, TargetCaps, V2Options, WaveLowering, WavePlan};
use crate::v2::host::{ChunkGeometry, HalfOrigin, MemEmitPlan, ScratchBounds};
use crate::v2::ir::{DescKind, ExecMask, MemAccess, MemFlags, ResourceProvenance, Width};
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::*;

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };
const LANES: u32 = 128;

/// How a load is addressed once descriptors are lowered.
#[derive(Clone, Copy, Debug, PartialEq)]
enum By {
    /// A byte of the storage buffer in a slot.
    Slot,
    /// A card address and an offset; `None` where the offset is 0.
    Pointer,
    /// An element of a typed view; without an index, element 0.
    Element,
}

struct Kit {
    b: Build,
    view: ValueId,
    by: By,
    lane: ValueId,
    /// One number for a 32-lane group, another in the next guest wave.
    wave: ValueId,
}

impl Kit {
    fn new(by: By) -> Self {
        let mut b = Build::new(HwStage::Ms, Width::W64, Some([LANES, 1, 1]));
        b.m.lds_bytes = 4096;
        let view = match by {
            By::Slot => b.value(0, Ty::U32, Op::Bits(9)),
            By::Pointer => b.value(0, Ty::U64, Op::Bits(0x7000)),
            By::Element => b.value(0, Ty::Desc(DescKind::TypedBuffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv })),
        };
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let wave = b.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
        Self { b, view, by, lane, wave }
    }

    fn k(&mut self, x: u32) -> ValueId {
        self.b.value(0, Ty::U32, Op::Bits(x.into()))
    }

    fn int(&mut self, at: usize, op: IntOp, x: ValueId, y: ValueId) -> ValueId {
        self.b.value(at, Ty::U32, Op::Int(op, args(&[x, y])))
    }

    fn odd(&mut self, at: usize, x: ValueId) -> ValueId {
        let (one, zero) = (self.k(1), self.k(0));
        let bit = self.int(at, IntOp::And, x, one);
        self.b.value(at, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, args(&[bit, zero])))
    }

    fn read(&mut self, at: usize, offset: ValueId) -> ValueId {
        self.load(at, Some(offset), None)
    }

    /// The word at `offset`, or at the very start of the view.
    fn load(&mut self, at: usize, offset: Option<ValueId>, guard: Option<ValueId>) -> ValueId {
        let (view, by) = (self.view, self.by);
        let zero = self.k(0);
        let e = self.b.effect(at, |after| {
            let (descriptor, address) = match by {
                By::Slot => (None, Address::BufferSlot { slot: view, byte: offset.unwrap_or(zero) }),
                By::Pointer => (None, Address::Pointer { address: view, offset, constant: 0 }),
                By::Element => (Some(view), Address::Offset { index: offset, offset: None, soffset: None, constant: 0 }),
            };
            let space = if by == By::Pointer { MemSpace::Global } else { MemSpace::Buffer };
            let (data, flags, lanes) = (args(&[]), MemFlags::default(), ExecMask(ValueId(0)));
            Op::Mem(Box::new(MemAccess { after, op: MemOp::Load, space, descriptor, sampler: None, address, data, result: Some(Ty::U32), format: None, dmask: 0, flags, lanes, guard, view: None }))
        });
        self.b.value(at, Ty::U32, Op::Loaded(EffectId(e)))
    }

    fn block(&mut self) -> usize {
        let at = self.b.block();
        self.b.effect_phi(at);
        at
    }

    /// `if condition { yes } else { no }`: the blocks of both sides and where they meet.
    fn sides(&mut self, at: usize, condition: ValueId) -> [usize; 3] {
        let [yes, no, join] = [(); 3].map(|()| self.block());
        self.b.branch(at, condition, yes, no);
        self.b.jump(yes, join);
        self.b.jump(no, join);
        [yes, no, join]
    }

    fn join(&mut self, at: usize, arms: [(usize, ValueId); 2]) -> ValueId {
        let ty = self.b.m.values[arms[0].1.index()].ty;
        let phi = self.b.phi(at, ty);
        self.b.set_phi(phi, arms.into_iter().map(|(from, v)| (edge_id(from, 0), v)).collect());
        phi
    }

    /// Each lane keeps `data` in a word of its own in row `row`.
    fn keep(&mut self, at: usize, row: u32, data: ValueId) {
        let (four, base) = (self.k(4), self.k(row * 4 * LANES));
        let own = self.int(at, IntOp::Mul, self.lane, four);
        let address = self.int(at, IntOp::Add, own, base);
        self.b.effect(at, |after| lds_store(after, address, data));
    }

    fn host(mut self) -> HostModule {
        let m = &mut self.b.m;
        let (mut front, rest): (Vec<_>, Vec<_>) = m.blocks[0].instructions.iter().copied().partition(|v| matches!(m.values[v.index()].op, Op::EntryExec | Op::EntryEffect | Op::Bits(_)));
        front.extend(rest);
        m.blocks[0].instructions = front;
        self.b.close_effect_phis();
        let host = HostModule {
            module: self.b.m,
            width: Width::W32,
            model: WaveModel::SplitExchange,
            physical: Some([LANES, 1, 1]),
            chunks: 2,
            converges: true,
            scratch: Some(ScratchBounds { geometry: ChunkGeometry::new(64, 32, LANES).unwrap(), cap: 1024 }),
            lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(),
            half_origin: Vec::<HalfOrigin>::new(),
            high_twin: FxMap::default(),
            lowered_serial_stores: Vec::new(),
            lowered_serial_atomics: Vec::new(),
            mem_meta: Default::default(),
            lowering_meta: Default::default(),
        };
        host.verify().unwrap();
        host
    }
}

/// The word at byte `at` of the view.
fn word(at: u32) -> u32 {
    (at ^ 0x5bd1).wrapping_mul(0x9e37_79b1).rotate_left(at % 31)
}

/// What one lane stores, `(address, word)`; `zero` stands for `LaneZero`.
fn lane(m: &Module, lane: u32, zero: u32) -> Vec<(u32, u32)> {
    let mut v = vec![0u32; m.values.len()];
    let (mut at, mut from, mut out) = (m.entry.0, None, Vec::new());
    loop {
        let joined: Vec<(ValueId, u32)> = m.blocks[at].instructions.iter().filter_map(|&id| match &m.values[id.index()].op {
            Op::Phi(arms) if m.values[id.index()].ty != Ty::Effect => arms.iter().find(|(e, _)| Some(*e) == from).map(|(_, a)| (id, v[a.index()])),
            _ => None,
        }).collect();
        joined.into_iter().for_each(|(id, x)| v[id.index()] = x);
        for &id in &m.blocks[at].instructions {
            let get = |x: &ValueId| v[x.index()];
            let made = match &m.values[id.index()].op {
                Op::Bits(k) => *k as u32,
                Op::Sys(SysValue::LocalId(0)) => lane,
                Op::Sys(SysValue::WaveInGroup) => lane / 64,
                Op::Host(HostOp::LaneZero) => zero,
                Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs, rhs: Some(rhs) }) => get(lhs) | get(rhs),
                Op::Select { condition, yes, no } => if get(condition) != 0 { get(yes) } else { get(no) },
                Op::Int(op, a) => {
                    let (x, y) = (get(&a.as_slice()[0]), get(&a.as_slice()[1]));
                    match op {
                        IntOp::Add => x.wrapping_add(y),
                        IntOp::Mul => x.wrapping_mul(y),
                        IntOp::And => x & y,
                        IntOp::Or => x | y,
                        IntOp::Cmp { op: CmpOp::Lg, .. } => u32::from(x != y),
                        op => panic!("{op:?}"),
                    }
                }
                Op::Loaded(e) => get(&e.0),
                Op::Mem(a) => match (&a.address, a.op) {
                    (_, MemOp::Load) if a.guard.is_some_and(|g| get(&g) == 0) => 0,
                    (Address::BufferSlot { slot, byte }, MemOp::Load) => word(get(byte).wrapping_add(get(slot))),
                    (Address::Pointer { address, offset, constant }, MemOp::Load) => word(get(address).wrapping_add(offset.as_ref().map_or(0, get)).wrapping_add(*constant as u32)),
                    (Address::Offset { index, offset: None, soffset: None, constant: 0 }, MemOp::Load) => word(index.as_ref().map_or(0, get)),
                    (Address::Lds { address, .. }, MemOp::Store) => {
                        out.push((get(address), get(&a.data.as_slice()[0])));
                        0
                    }
                    other => panic!("{other:?}"),
                },
                Op::Phi(_) | Op::EntryExec | Op::EntryEffect | Op::Descriptor(_) => continue,
                op => panic!("{op:?}"),
            };
            v[id.index()] = made;
        }
        let successor = match &m.blocks[at].terminator {
            Terminator::Return => return out,
            Terminator::If { condition, .. } => usize::from(v[condition.index()] == 0),
            _ => 0,
        };
        let edge = edge_id(at, successor);
        at = m.blocks[at].terminator.edges().nth(successor).unwrap().to.0;
        from = Some(edge);
    }
}

fn group(m: &Module, zero: impl Fn(u32) -> u32) -> Vec<Vec<(u32, u32)>> {
    (0..LANES).map(|l| lane(m, l, zero(l))).collect()
}

fn split_plan() -> (WavePlan, V2Options) {
    let (m, _) = colliding_lds_store(64, false, false);
    let compute = ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128);
    let options = options(TargetCaps { compute, ..caps(Width::W32, true) });
    (WavePlan::seal(Wave.lower(m, options).unwrap()), options)
}

fn kept_per_lane(host: &mut HostModule) {
    let (plan, asked) = split_plan();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, 0).with_options(&asked);
    let remap = run(host, &ctx).unwrap();
    assert_eq!(remap.values.new_len(), host.module.values.len());
    host.verify().unwrap();
}

/// Two layers of a print: an entry number of the wave, a branch on whether there is an entry, two words of it or none, and both read behind the next branch.
fn print_layers(by: By) -> (Kit, [ValueId; 2]) {
    let mut k = Kit::new(by);
    let (hundred, four, none) = (k.k(100), k.k(4), k.k(0xff));
    let table = k.int(0, IntOp::Mul, k.wave, four);
    let number = k.read(0, table);
    let there = k.odd(0, number);
    let [yes, no, join] = k.sides(0, there);
    let at = k.int(yes, IntOp::Mul, number, hundred);
    let flag = k.read(yes, at);
    let next = k.int(yes, IntOp::Add, at, four);
    let layout = k.read(yes, next);
    let flag = k.join(join, [(yes, flag), (no, none)]);
    let layout = k.join(join, [(yes, layout), (no, number)]);
    let own = k.odd(join, k.lane);
    let [a, b, end] = k.sides(join, own);
    let x = k.int(a, IntOp::Add, flag, k.lane);
    let y = k.int(b, IntOp::Mul, layout, k.lane);
    let both = k.join(end, [(a, x), (b, y)]);
    k.keep(end, 0, both);
    k.keep(end, 1, layout);
    (k, [flag, layout])
}

const EVERY: [By; 3] = [By::Slot, By::Pointer, By::Element];

#[test]
fn every_lane_of_the_four_groups_stores_the_same_words() {
    for by in EVERY {
        let mut host = print_layers(by).0.host();
        let before = group(&host.module, |_| 0);
        assert_eq!(Plan::of(&host).joined, 2);
        assert!(before[0] != before[64], "the two guest waves read different entries");
        kept_per_lane(&mut host);
        assert_eq!(group(&host.module, |_| 0), before, "{by:?}");
    }
}

#[test]
fn a_joined_value_is_one_of_each_lane_afterwards() {
    for by in EVERY {
        let (k, joined) = print_layers(by);
        let mut host = k.host();
        let class = |m: &Module| shared(m, &joins(m));
        joined.iter().for_each(|v| assert_eq!(class(&host.module)[v.index()], Shared::ByGroup));
        kept_per_lane(&mut host);
        joined.iter().for_each(|v| assert_eq!(class(&host.module)[v.index()], Shared::No, "{by:?}"));
        assert_eq!(Plan::of(&host).joined, 0, "a second run finds nothing");
        // A zero that is none is seen in every joined word: the reads do go through it.
        let lanes = group(&host.module, |l| 4 * l + 4);
        let right = group(&host.module, |_| 0);
        assert!(lanes.iter().zip(&right).all(|(x, y)| x != y), "{by:?}");
    }
}

/// `x = if asked { the first word of the view, for the lanes `asked` names } else { 7 }`, read behind the next branch.
fn first_word(by: By) -> Kit {
    let mut k = Kit::new(by);
    let there = k.odd(0, k.wave);
    let [yes, no, join] = k.sides(0, there);
    let (x, none) = (k.load(yes, None, Some(there)), k.k(7));
    let x = k.join(join, [(yes, x), (no, none)]);
    let own = k.odd(join, k.lane);
    let [a, _, end] = k.sides(join, own);
    let y = k.int(a, IntOp::Add, x, k.lane);
    k.keep(a, 0, y);
    k.keep(end, 1, x);
    k
}

/// The emitter knows no byte offset in a typed view, so a read of its first element gets the zero as its index.
#[test]
fn a_read_of_the_first_word_takes_the_zero_where_its_view_can() {
    for by in EVERY {
        let mut host = first_word(by).host();
        let before = group(&host.module, |_| 0);
        kept_per_lane(&mut host);
        assert_eq!(group(&host.module, |_| 0), before, "{by:?}");
        assert_ne!(group(&host.module, |l| l + 1), before, "{by:?}");
        let typed = |v: &Value| matches!(&v.op, Op::Mem(a) if matches!(a.address, Address::Offset { offset: Some(_), .. } | Address::Offset { soffset: Some(_), .. }));
        assert!(!host.module.values.iter().any(typed), "a typed read with a byte offset is refused by the emitter");
    }
}

/// Constants by address have their place compiled in: such a read is named, not changed, or the emitter would refuse the program.
#[test]
fn a_constant_read_by_address_is_named_and_left() {
    let mut host = first_word(By::Pointer).host();
    let load = host.module.values.iter().position(|v| matches!(&v.op, Op::Mem(a) if a.op == MemOp::Load)).unwrap();
    host.mem_meta.mem_plan.insert(ValueId(load as u32), MemEmitPlan { by_address: true, ..MemEmitPlan::default() });
    let plan = Plan::of(&host);
    assert_eq!((plan.joined, plan.loads.len(), plan.open.len()), (1, 0, 1));
    kept_per_lane(&mut host);
    assert_eq!(host.lowering_meta.uniform_left.len(), 1, "the gate reads what is left");
}

/// `k` before descriptors are lowered: its words are those of entry 5 of table 0.
fn through_a_table(mut k: Kit) -> Kit {
    let index = k.k(5);
    let buffer = Ty::Desc(DescKind::Buffer);
    let entry = ResourceProvenance::Table { slot: 0, index, kind: crate::ResourceType::Srv, bounds: crate::v2::ir::TableBounds::Header };
    let m = &mut k.b.m;
    (m.values[k.view.index()].ty, m.values[k.view.index()].op) = (buffer, Op::Descriptor(entry));
    for v in &mut m.values {
        if let Op::Mem(a) = &mut v.op
            && let Address::BufferSlot { byte, .. } = a.address
        {
            a.descriptor = Some(k.view);
            a.address = Address::Offset { index: None, offset: Some(byte), soffset: None, constant: 0 };
        }
    }
    m.interface.user_data = vec![crate::v2::ir::UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
    k
}

/// Whether the whole list of passes, asked with `options`, leaves a lane's zero in the module.
fn wired(options: impl Fn(&mut V2Options)) -> bool {
    let (plan, mut asked) = split_plan();
    options(&mut asked);
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, 0).with_options(&asked);
    let mut host = through_a_table(print_layers(By::Slot).0).host();
    super::super::run(&mut host, &ctx).unwrap();
    host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::LaneZero)))
}

#[test]
fn the_pass_runs_for_nvidia_and_only_there() {
    assert!(wired(|_| {}));
    assert!(!wired(|o| o.pass_values = PassValues::Joined));
    assert!(!wired(|o| o.target.host_isa_rdna2_aco = true));
}

/// What the whole group shares is computed once and never brought back, and what each lane has is safe: neither pays.
#[test]
fn values_of_the_whole_group_or_of_one_lane_are_left_alone() {
    for of_lane in [false, true] {
        let mut k = Kit::new(By::Slot);
        let base = if of_lane { k.lane } else { k.k(16) };
        let there = k.odd(0, base);
        let [yes, no, join] = k.sides(0, there);
        let (x, none) = (k.read(yes, base), k.k(7));
        let x = k.join(join, [(yes, x), (no, none)]);
        let own = k.odd(join, k.lane);
        let [a, b, end] = k.sides(join, own);
        let (p, q) = (k.int(a, IntOp::Add, x, k.lane), k.int(b, IntOp::Mul, x, k.lane));
        let out = k.join(end, [(a, p), (b, q)]);
        k.keep(end, 0, out);
        let mut host = k.host();
        let values = host.module.values.len();
        kept_per_lane(&mut host);
        assert_eq!(host.module.values.len(), values);
    }
}

/// Read only where it is joined, a value never crosses to the next lane-group loop.
#[test]
fn a_joined_value_read_at_once_is_left_alone() {
    let mut k = Kit::new(By::Slot);
    let there = k.odd(0, k.wave);
    let [yes, no, join] = k.sides(0, there);
    let (x, none) = (k.read(yes, k.wave), k.k(7));
    let x = k.join(join, [(yes, x), (no, none)]);
    k.keep(join, 0, x);
    let mut host = k.host();
    assert_eq!(Plan::of(&host).joined, 0);
    let values = host.module.values.len();
    kept_per_lane(&mut host);
    assert_eq!(host.module.values.len(), values);
}

/// A plant on fire: "no entry, or its word is odd" is joined, made into a condition where it is joined, and asked by the very next branch. No other block reads it.
fn plant_on_fire(by: By) -> (Kit, ValueId) {
    let mut k = Kit::new(by);
    let (four, none) = (k.k(4), k.k(0));
    let table = k.int(0, IntOp::Mul, k.wave, four);
    let there = k.odd(0, k.wave);
    let [yes, no, join] = k.sides(0, there);
    let word = k.read(yes, table);
    let joined = k.join(join, [(yes, word), (no, none)]);
    let asked = k.odd(join, joined);
    let [a, b, end] = k.sides(join, asked);
    let (one, two) = (k.k(1), k.k(2));
    k.keep(a, 0, one);
    k.keep(b, 0, two);
    k.keep(end, 1, k.lane);
    (k, joined)
}

#[test]
fn a_joined_value_its_own_blocks_branch_asks_is_kept_per_lane() {
    for by in EVERY {
        let (k, joined) = plant_on_fire(by);
        let mut host = k.host();
        let class = |m: &Module| shared(m, &joins(m))[joined.index()];
        let before = group(&host.module, |_| 0);
        assert_eq!(class(&host.module), Shared::ByGroup);
        kept_per_lane(&mut host);
        assert_eq!((class(&host.module), host.lowering_meta.uniform_left.len()), (Shared::No, 0));
        assert_eq!(group(&host.module, |_| 0), before);
        assert_ne!(group(&host.module, |l| 4 * l + 5), before, "a zero that is none is seen: the read does go through it");
    }
}

/// Two constants joined behind the wave's own branch have no load to change: the pass says so instead of passing over it.
#[test]
fn a_joined_value_without_a_load_is_named() {
    let mut k = Kit::new(By::Slot);
    let there = k.odd(0, k.wave);
    let [yes, no, join] = k.sides(0, there);
    let (one, two) = (k.k(1), k.k(2));
    let x = k.join(join, [(yes, one), (no, two)]);
    let own = k.odd(join, k.lane);
    let [a, _, end] = k.sides(join, own);
    let y = k.int(a, IntOp::Add, x, k.lane);
    k.keep(a, 0, y);
    k.keep(end, 1, x);
    let host = k.host();
    let plan = Plan::of(&host);
    assert_eq!((plan.joined, plan.open.len()), (1, 1), "{:?}", plan.open);
    assert_eq!(plan.open[0].0, x);
}

#[test]
fn a_value_only_its_own_blocks_branch_asks_counts() {
    let (k, _) = plant_on_fire(By::Slot);
    assert_eq!(Plan::of(&k.host()).joined, 1);
}

/// What the pass does not look at is counted: a value computed where two sides meet, and one a loop carries.
#[test]
fn values_the_pass_does_not_treat_are_counted() {
    let mut k = Kit::new(By::Slot);
    let there = k.odd(0, k.lane);
    let [_, _, join] = k.sides(0, there);
    let x = k.read(join, k.wave);
    let own = k.odd(join, k.lane);
    let [a, _, end] = k.sides(join, own);
    let y = k.int(a, IntOp::Add, x, k.lane);
    k.keep(a, 0, y);
    k.keep(end, 1, x);
    let host = k.host();
    assert_eq!(Left::of(&host.module), Left { computed: 1, looped: 0, exchange_slot: false });
}
