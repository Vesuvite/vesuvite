use super::*;

#[test]
fn homogeneous_phi_one_access_origins_a0_c0_both_widths_opt_on_off() {
    for guest in [Width::W32, Width::W64] {
        let mut m = diamond(guest, [table(2, 3), table(2, 4)], false);
        m.verify().unwrap();
        bind(&mut m, &native()).unwrap();
        assert_eq!(desc_phis(&m), 0);
        assert_eq!(index_phis(&m), 1);
        let key = ViewKey {
            origin: OriginKey::Table { slot: 2 },
            kind: DescKind::Buffer,
            comp: CompType::Uint,
            role: AccessRole::Write,
        };
        assert_eq!(views(&m), [Some(key), Some(key)]);
    }
}

#[test]
fn float_and_uint_views_equal_shape_never_merge() {
    let mut m = diamond(Width::W32, [table(2, 3), table(2, 4)], true);
    bind(&mut m, &native()).unwrap();
    let keys = views(&m);
    assert_eq!(keys[0].unwrap().comp, CompType::Uint);
    assert_eq!(keys[1].unwrap().comp, CompType::Float);
    assert_ne!(keys[0], keys[1]);
    assert_eq!(keys[0].unwrap().origin, keys[1].unwrap().origin);
}

fn mem_as(desc: u32, data: &[u32], op: MemOp, space: MemSpace) -> Op {
    let Op::Mem(mut a) = store(1, desc, 0) else { unreachable!() };
    a.op = op;
    a.space = space;
    a.data = Args::new(&data.iter().map(|&d| ValueId(d)).collect::<Vec<_>>());
    Op::Mem(a)
}

fn comp_of(m: &Module, effect: u32) -> CompType {
    view_comps(m, &DataFlow::of(m))[&ValueId(effect)]
}

fn fp(op: super::super::super::super::ir::FpOp, args: &[u32]) -> Op {
    use super::super::super::super::ir::{FpMode, NanPolicy, Precision, Rounding, Scale};
    let mode = FpMode {
        precision: Precision::Single,
        rounding: Rounding::NearestEven,
        nan: NanPolicy::PreservePayload,
        flush_input: true,
        flush_output: true,
        absolute: [false; 3],
        negate: [false; 3],
        negate_hi: [false; 3],
        scale: Scale::One,
        clamp: false,
        legacy: false,
        ieee: true,
        dx10_clamp: false,
    };
    Op::Fp(op, Args::new(&args.iter().map(|&a| ValueId(a)).collect::<Vec<_>>()), mode)
}

/// `diamond` with `extra` appended from value 16 and placed in the join block, as `seal` places live values.
fn placed_diamond(extra: Vec<Value>) -> Module {
    let mut m = diamond(Width::W64, [table(1, 3), table(1, 4)], false);
    let n = extra.len() as u32;
    m.values.extend(extra);
    m.blocks[3].instructions.extend((16..16 + n).map(ValueId));
    m
}

/// F113 (2561af9577c47289 @0x6ff8): storage-image store data reaches its float producer only through a phi and a select.
#[test]
fn store_data_float_through_phi_and_select_types_the_view_float() {
    let image_store = MemOp::Image(ImageOp::Store { mip: false });
    let m = placed_diamond(vec![
        v(Ty::F32, Op::Bits(0x3f80_0000)),
        v(Ty::U32, Op::Bitcast(ValueId(16))),
        v(Ty::U32, Op::Bits(0)),
        v(Ty::U32, Op::Select { condition: ValueId(2), yes: ValueId(17), no: ValueId(18) }),
        v(Ty::U32, Op::Phi(vec![(from(1), ValueId(18)), (from(2), ValueId(19))])),
        v(Ty::V(Scalar::U32, 4), Op::Compose(vec![ValueId(20); 4])),
        v(Ty::Effect, mem_as(5, &[21], image_store, MemSpace::Image)),
        v(Ty::U32, Op::Phi(vec![(from(1), ValueId(18)), (from(2), ValueId(23))])),
        v(Ty::V(Scalar::U32, 2), Op::Compose(vec![ValueId(23), ValueId(18)])),
        v(Ty::Effect, mem_as(6, &[24], image_store, MemSpace::Image)),
    ]);
    assert_eq!(comp_of(&m, 22), CompType::Float);
    assert_eq!(comp_of(&m, 25), CompType::Uint, "evidence-free image stores default to Uint (avoids float-on-R32_UINT RADV UB)");
}

/// F113 (2561af9577c47289 @0x3518): a typed load read as a half (`Extract` typed F16) or bitcast to float past a
/// phi feeds float ALU; an integer reader votes `Uint`.
#[test]
fn load_consumed_as_float_through_half_extract_or_phi_types_the_view_float() {
    use super::super::super::super::ir::FpOp;
    let load = |d: u32| mem_as(d, &[], MemOp::Load, MemSpace::Buffer);
    let loaded = |e: u32| Op::Loaded(EffectId(ValueId(e)));
    let m = placed_diamond(vec![
        v(Ty::Effect, load(5)),
        v(Ty::U32, loaded(16)),
        v(Ty::F16, Op::Extract { value: ValueId(17), index: 0 }),
        v(Ty::F16, fp(FpOp::Mul, &[18, 18])),
        v(Ty::Effect, load(6)),
        v(Ty::U32, loaded(20)),
        v(Ty::U32, Op::Phi(vec![(from(1), ValueId(21)), (from(2), ValueId(4))])),
        v(Ty::F32, Op::Bitcast(ValueId(22))),
        v(Ty::F32, fp(FpOp::Add, &[23, 23])),
        v(Ty::Effect, mem_as(7, &[], MemOp::Load, MemSpace::Buffer)),
        v(Ty::U32, loaded(25)),
        v(Ty::U32, Op::Select { condition: ValueId(2), yes: ValueId(26), no: ValueId(4) }),
        v(Ty::U32, Op::Int(IntOp::And, Args::new(&[ValueId(27), ValueId(4)]))),
    ]);
    assert_eq!(comp_of(&m, 16), CompType::Float);
    assert_eq!(comp_of(&m, 20), CompType::Float);
    assert_eq!(comp_of(&m, 25), CompType::Uint, "integer consumption stays Uint");
}

/// F113 (c4183d3cbee28e8e @0x34c): a float overwrite under the block EXEC is no float use of the load; a data select is.
#[test]
fn float_overwrite_of_a_loaded_register_leaves_the_view_uint() {
    use super::super::super::super::ir::FpOp;
    let lane = |x: u32| Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(x)]));
    let mut m = diamond(Width::W64, [table(1, 3), table(1, 4)], false);
    m.values.extend([
        v(Ty::Effect, mem_as(5, &[], MemOp::Load, MemSpace::Buffer)),
        v(Ty::U32, Op::Loaded(EffectId(ValueId(16)))),
        v(Ty::BOOL, lane(0)),
        v(Ty::U32, Op::Select { condition: ValueId(18), yes: ValueId(10), no: ValueId(17) }),
        v(Ty::F32, Op::Bitcast(ValueId(19))),
        v(Ty::Effect, mem_as(6, &[], MemOp::Load, MemSpace::Buffer)),
        v(Ty::U32, Op::Loaded(EffectId(ValueId(21)))),
        v(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[ValueId(2)]))),
        v(Ty::BOOL, lane(23)),
        v(Ty::U32, Op::Select { condition: ValueId(24), yes: ValueId(10), no: ValueId(22) }),
        v(Ty::F32, Op::Bitcast(ValueId(25))),
        v(Ty::F32, fp(FpOp::Add, &[20, 26])),
        v(Ty::U32, Op::Int(IntOp::Or, Args::new(&[ValueId(17), ValueId(22)]))),
    ]);
    m.blocks[3].instructions.extend((16..29).map(ValueId));
    assert_eq!(comp_of(&m, 16), CompType::Uint, "the EXEC write's stale arm is no float use");
    assert_eq!(comp_of(&m, 21), CompType::Float, "a per-lane data select passes the load on");
}

/// L4 (02737aba b3): full-width loads of one view, read by integer ALU, with one channel only retyped as float
/// on its way to a store: a float retype is no float use, and a dead float reader reads nothing.
#[test]
fn integer_uses_outvote_a_float_retype_and_dead_readers_of_a_load() {
    let load = || mem_as(5, &[], MemOp::Load, MemSpace::Buffer);
    let loaded = |e: u32| Op::Loaded(EffectId(ValueId(e)));
    let mut m = placed_diamond(vec![
        v(Ty::Effect, load()),
        v(Ty::U32, loaded(16)),
        v(Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[ValueId(17), ValueId(3)]))),
        v(Ty::Effect, load()),
        v(Ty::U32, loaded(19)),
        v(Ty::U32, Op::Int(IntOp::And, Args::new(&[ValueId(20), ValueId(4)]))),
        v(Ty::F32, Op::Bitcast(ValueId(20))),
        v(Ty::Effect, mem_as(6, &[22], MemOp::Store, MemSpace::Buffer)),
    ]);
    m.values.push(v(Ty::F32, Op::Loaded(EffectId(ValueId(16)))));
    assert_eq!(comp_of(&m, 16), CompType::Uint, "a float-typed dead Loaded is no reader");
    assert_eq!(comp_of(&m, 19), CompType::Uint, "an asfloat retype to a store is no float use");
}

/// L4 (02737aba @0x274): opt hoists a register write under a branch's EXEC into the dominating block; the write
/// merge's stale arm still reaches no reader of the new value.
#[test]
fn a_hoisted_write_merge_under_another_blocks_exec_is_no_use_of_its_stale_arm() {
    use super::super::super::super::ir::FpOp;
    let mut m = placed_diamond(vec![
        v(Ty::Effect, mem_as(5, &[], MemOp::Load, MemSpace::Buffer)),
        v(Ty::U32, Op::Loaded(EffectId(ValueId(16)))),
        v(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[ValueId(2)]))),
        v(Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(18)]))),
        v(Ty::U32, Op::Select { condition: ValueId(19), yes: ValueId(10), no: ValueId(17) }),
        v(Ty::F32, Op::Bitcast(ValueId(20))),
        v(Ty::F32, fp(FpOp::Add, &[21, 21])),
        v(Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[ValueId(17), ValueId(3)]))),
    ]);
    assert_eq!(comp_of(&m, 16), CompType::Float, "a data select on a non-EXEC mask passes the load on");
    m.blocks[1].exec = ExecMask(ValueId(18));
    assert_eq!(comp_of(&m, 16), CompType::Uint, "b1's EXEC write merge, placed in b3");
}

/// L4 (3592426e b3): a loaded texel read by a signed compare, signed min or `i32 -> f32` takes a signed view.
#[test]
fn signed_consumers_of_a_loaded_texel_vote_sint() {
    let load = |d: u32| mem_as(d, &[], MemOp::Load, MemSpace::Buffer);
    let loaded = |e: u32| Op::Loaded(EffectId(ValueId(e)));
    let cmp = |op, signed| Op::Int(IntOp::Cmp { op, signed }, Args::new(&[ValueId(17), ValueId(3)]));
    for (reader, want) in [
        (cmp(CmpOp::Lt, true), CompType::Sint),
        (Op::Int(IntOp::Min { signed: true }, Args::new(&[ValueId(17), ValueId(3)])), CompType::Sint),
        (Op::Int(IntOp::Ashr, Args::new(&[ValueId(17), ValueId(3)])), CompType::Sint),
        (cmp(CmpOp::Eq, true), CompType::Uint),
        (cmp(CmpOp::Lt, false), CompType::Uint),
    ] {
        let ty = if matches!(reader, Op::Int(IntOp::Cmp { .. }, _)) { Ty::BOOL } else { Ty::U32 };
        let m = placed_diamond(vec![v(Ty::Effect, load(5)), v(Ty::U32, loaded(16)), v(ty, reader.clone())]);
        assert_eq!(comp_of(&m, 16), want, "{reader:?}");
    }
}

/// L4 (5f13c955 b6): a store of raw bits and a load nothing reads carry no numeric evidence: v1's float default.
#[test]
fn raw_bits_without_numeric_evidence_take_the_float_view() {
    let m = placed_diamond(vec![
        v(Ty::Effect, mem_as(5, &[], MemOp::Load, MemSpace::Buffer)),
        v(Ty::U32, Op::Loaded(EffectId(ValueId(16)))),
        v(Ty::Effect, mem_as(6, &[17], MemOp::Store, MemSpace::Buffer)),
    ]);
    assert_eq!(comp_of(&m, 16), CompType::Float, "copied on only");
    assert_eq!(comp_of(&m, 18), CompType::Float, "stores loaded bits");
}

/// Strong evidence (a sample, a d16 image texel, a float atomic) is never outvoted, and a texel group pools votes.
#[test]
fn strong_float_evidence_wins_over_weak_integer_votes() {
    let loaded = |e: u32| Op::Loaded(EffectId(ValueId(e)));
    let int_use = |x: u32| Op::Int(IntOp::Xor, Args::new(&[ValueId(x), ValueId(3)]));
    let image_load = MemOp::Image(ImageOp::Load { mip: false });
    let sample = MemOp::Image(ImageOp::Sample {
        kind: super::super::super::super::ir::SampleKind::Plain,
        lod: super::super::super::super::ir::LodMode::Zero,
        clamp: false,
    });
    let mut d16 = mem_as(5, &[], image_load, MemSpace::Image);
    if let Op::Mem(a) = &mut d16 {
        a.flags.d16 = true;
    }
    let fadd = mem_as(5, &[3], MemOp::Atomic { op: AtomicOp::FAdd, returns: true }, MemSpace::Buffer);
    let sampled = mem_as(5, &[], sample, MemSpace::Image);
    for (strong, what, group) in [(sampled, "sample", CompType::Float), (d16, "d16", CompType::Float), (fadd, "float atomic", CompType::Uint)] {
        let m = placed_diamond(vec![
            v(Ty::Effect, strong),
            v(Ty::U32, loaded(16)),
            v(Ty::U32, int_use(17)),
            v(Ty::Effect, mem_as(5, &[], image_load, MemSpace::Image)),
            v(Ty::U32, loaded(19)),
            v(Ty::U32, int_use(20)),
        ]);
        assert_eq!((comp_of(&m, 16), comp_of(&m, 19)), (CompType::Float, group), "{what}: atomics join no texel group");
    }
    let m = placed_diamond(vec![
        v(Ty::Effect, mem_as(5, &[], image_load, MemSpace::Image)),
        v(Ty::U32, loaded(16)),
        v(Ty::U32, int_use(17)),
        v(Ty::Effect, mem_as(5, &[], image_load, MemSpace::Image)),
        v(Ty::U32, loaded(19)),
    ]);
    assert_eq!((comp_of(&m, 16), comp_of(&m, 19)), (CompType::Uint, CompType::Uint), "one group votes as one place");
}

fn lds(op: MemOp, data: &[u32]) -> Op {
    let Op::Mem(mut a) = mem_as(5, data, op, MemSpace::Lds) else { unreachable!() };
    a.descriptor = None;
    if op == MemOp::Load {
        a.result = Some(Ty::U32);
    }
    Op::Mem(a)
}

/// F113 (07fb4c723c4241ed / d72397c79be4bd1a b1): an image store of a `ds_read_b32` with no numeric evidence of
/// its own takes the class of the program's LDS writes (`ds_or_b32`: `Uint`), as v1's LDS tier does.
#[test]
fn image_store_of_an_lds_read_takes_the_lds_writes_class() {
    let image_store = MemOp::Image(ImageOp::Store { mip: false });
    let atomic = |op| lds(MemOp::Atomic { op, returns: false }, &[8]);
    let mut byte_read = lds(MemOp::Load, &[]);
    if let Op::Mem(a) = &mut byte_read {
        a.flags.byte = true;
    }
    for (write, read, want, what) in [
        (atomic(AtomicOp::Or), lds(MemOp::Load, &[]), CompType::Uint, "ds_or_b32"),
        (atomic(AtomicOp::SMax), lds(MemOp::Load, &[]), CompType::Sint, "ds_max_i32"),
        (atomic(AtomicOp::FAdd), lds(MemOp::Load, &[]), CompType::Float, "ds_add_f32"),
        (lds(MemOp::Store, &[3]), lds(MemOp::Load, &[]), CompType::Uint, "ds_write_b32 of an integer literal"),
        (Op::Bits(0), lds(MemOp::Load, &[]), CompType::Uint, "no LDS write: a store without votes writes bits"),
        (atomic(AtomicOp::Or), byte_read, CompType::Uint, "a ds_read_u8 is no untyped read: no votes"),
    ] {
        let ty = if matches!(write, Op::Mem(_)) { Ty::Effect } else { Ty::U32 };
        let m = placed_diamond(vec![
            v(ty, write),
            v(Ty::Effect, read),
            v(Ty::U32, Op::Loaded(EffectId(ValueId(17)))),
            v(Ty::V(Scalar::U32, 4), Op::Compose(vec![ValueId(18); 4])),
            v(Ty::Effect, mem_as(5, &[19], image_store, MemSpace::Image)),
        ]);
        assert_eq!(comp_of(&m, 20), want, "{what}");
    }
}

/// 6daa342503914b24 `ResetWorkingTexture`: `v_mov_b32 v0..v3, 1.0` then `image_store` to an `R32_UINT` image. A
/// float view would let RADV narrow the texels to `d16`; a store without any evidence writes its bits unchanged.
#[test]
fn image_store_without_any_evidence_writes_through_a_uint_view() {
    use super::super::super::super::ir::FpOp;
    let image_store = MemOp::Image(ImageOp::Store { mip: false });
    let one = || v(Ty::U32, Op::Bits(0x3f80_0000));
    let m = placed_diamond(vec![
        one(),
        v(Ty::V(Scalar::U32, 4), Op::Compose(vec![ValueId(16); 4])),
        v(Ty::Effect, mem_as(5, &[17], image_store, MemSpace::Image)),
    ]);
    assert_eq!(comp_of(&m, 18), CompType::Uint, "a float-looking literal is no float evidence");
    let m = placed_diamond(vec![
        one(),
        v(Ty::F32, Op::Bitcast(ValueId(16))),
        v(Ty::F32, fp(FpOp::Add, &[17, 17])),
        v(Ty::V(Scalar::F32, 4), Op::Compose(vec![ValueId(18); 4])),
        v(Ty::Effect, mem_as(5, &[19], image_store, MemSpace::Image)),
    ]);
    assert_eq!(comp_of(&m, 20), CompType::Float, "an FP result stored keeps its float vote");
    let m = placed_diamond(vec![
        one(),
        v(Ty::F32, Op::Bitcast(ValueId(16))),
        v(Ty::F32, fp(FpOp::Add, &[17, 17])),
        v(Ty::Effect, lds(MemOp::Store, &[18])),
        v(Ty::Effect, lds(MemOp::Load, &[])),
        v(Ty::U32, Op::Loaded(EffectId(ValueId(20)))),
        v(Ty::V(Scalar::U32, 4), Op::Compose(vec![ValueId(21); 4])),
        v(Ty::Effect, mem_as(5, &[22], image_store, MemSpace::Image)),
    ]);
    assert_eq!(comp_of(&m, 23), CompType::Float, "an LDS copy takes the float class of the LDS writes");
    let m = placed_diamond(vec![
        v(Ty::Effect, mem_as(5, &[], MemOp::Image(ImageOp::Load { mip: false }), MemSpace::Image)),
        v(Ty::U32, Op::Loaded(EffectId(ValueId(16)))),
    ]);
    assert_eq!(comp_of(&m, 16), CompType::Float, "an image load without evidence keeps v1's float default");
}

/// F113 (922e1d0ee1e19a85 entry 25): a register write under a region's EXEC stays no use of the old value once
/// opt flattens the region away (opt=ON), as while the region's block still carries that EXEC (opt=OFF).
#[test]
fn write_merge_stale_arm_votes_alike_with_and_without_flattening() {
    use super::super::super::super::ir::FpOp;
    let build = |flattened: bool| {
        let mut store = mem_as(6, &[8], MemOp::Store, MemSpace::Buffer);
        if let Op::Mem(a) = &mut store {
            a.lanes = ExecMask(ValueId(19));
        }
        let mut m = placed_diamond(vec![
            v(Ty::Effect, mem_as(5, &[], MemOp::Load, MemSpace::Buffer)),
            v(Ty::U32, Op::Loaded(EffectId(ValueId(16)))),
            v(Ty::U32, Op::Int(IntOp::And, Args::new(&[ValueId(17), ValueId(4)]))),
            v(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[ValueId(2)]))),
            v(Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(19)]))),
            v(Ty::U32, Op::Select { condition: ValueId(20), yes: ValueId(10), no: ValueId(17) }),
            v(Ty::F32, Op::Bitcast(ValueId(21))),
            v(Ty::F32, fp(FpOp::Add, &[22, 22])),
            v(Ty::Effect, store),
        ]);
        if !flattened {
            m.blocks[1].exec = ExecMask(ValueId(19));
        }
        m
    };
    assert_eq!(comp_of(&build(false), 16), CompType::Uint, "opt=OFF: the region block's EXEC");
    assert_eq!(comp_of(&build(true), 16), CompType::Uint, "opt=ON: the region's access lanes keep its EXEC");
}

#[test]
fn mixed_alternatives_keep_typed_dispatch() {
    let other = Op::Descriptor(ResourceProvenance::Table {
        slot: 2,
        index: ValueId(4),
        kind: ResourceType::Srv,
        bounds: TableBounds::Header,
    });
    let mut m = diamond(Width::W64, [table(2, 3), other], false);
    bind(&mut m, &native()).unwrap();
    assert_eq!(desc_phis(&m), 1);
    assert_eq!(views(&m), [None, None]);
}

#[test]
fn read_write_atomic_roles_never_merge() {
    let mut m = diamond(Width::W32, [table(2, 3), table(2, 3)], false);
    if let Op::Mem(a) = &mut m.values[12].op {
        a.op = MemOp::Atomic {
            op: AtomicOp::Add,
            returns: false,
        };
    }
    bind(&mut m, &native()).unwrap();
    assert_eq!(index_phis(&m), 0, "equal indices need no phi");
    let keys = views(&m);
    assert_eq!(keys[0].unwrap().role, AccessRole::Write);
    assert_eq!(keys[1].unwrap().role, AccessRole::Atomic);
    assert_ne!(keys[0], keys[1]);
}

#[test]
fn pending_arm_is_never_killed_by_bind() {
    let mut m = diamond(Width::W32, [table(2, 3), table(2, 4)], false);
    if let Op::DescriptorPhi(arms) = &mut m.values[7].op {
        arms[1].1 = DescriptorArm::Pending("descriptor register holds data");
    }
    bind(&mut m, &native()).unwrap();
    let Op::DescriptorPhi(arms) = &m.values[7].op else {
        panic!("phi merged across a pending arm")
    };
    assert_eq!(
        arms[1].1,
        DescriptorArm::Pending("descriptor register holds data")
    );
    assert_eq!(
        arms[0].0,
        EdgeId {
            from: BlockId(1),
            successor: 0
        }
    );
}

#[test]
fn homogeneous_select_becomes_one_indexed_descriptor() {
    let mut m = diamond(Width::W32, [table(2, 3), table(2, 4)], false);
    let desc = Ty::Desc(DescKind::Buffer);
    m.values[7] = v(
        desc,
        Op::Select {
            condition: ValueId(2),
            yes: ValueId(5),
            no: ValueId(6),
        },
    );
    m.blocks[0].instructions.extend([ValueId(5), ValueId(6)]);
    m.blocks[1].instructions.retain(|&x| x != ValueId(5));
    m.blocks[2].instructions.retain(|&x| x != ValueId(6));
    m.blocks[3].instructions.swap(0, 1);
    m.verify().unwrap();
    bind(&mut m, &native()).unwrap();
    let Op::Descriptor(ResourceProvenance::Table { index, .. }) = m.values[7].op else {
        panic!("select not merged")
    };
    assert!(matches!(m.values[index.index()].op, Op::Select { .. }));
    assert_eq!(m.values[index.index()].ty, Ty::U32);
}

/// b0: load A, (load or store), load B of the same word; the arms are heap views indexed by A and B.
fn reload(write_between: bool) -> Module {
    let mut m = diamond(Width::W32, [table(2, 3), table(2, 4)], false);
    let load = |after: u32| {
        let Op::Mem(mut a) = store(after, 16, 3) else {
            unreachable!()
        };
        a.op = MemOp::Load;
        a.space = MemSpace::Scalar;
        a.data = Args::new(&[]);
        a.result = Some(Ty::U32);
        Op::Mem(a)
    };
    assert_eq!(m.values.len(), 16);
    m.values.push(v(
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Root {
            slot: 0,
            kind: ResourceType::Cbv,
        }),
    ));
    m.values.push(v(Ty::Effect, load(1)));
    m.values.push(v(Ty::U32, Op::Loaded(EffectId(ValueId(17)))));
    let mid = if write_between {
        store(17, 16, 3)
    } else {
        load(17)
    };
    m.values.push(v(Ty::Effect, mid));
    m.values.push(v(Ty::Effect, load(19)));
    m.values.push(v(Ty::U32, Op::Loaded(EffectId(ValueId(20)))));
    m.blocks[0].instructions.extend((16..22).map(ValueId));
    let heap = |i: u32| {
        Op::Descriptor(ResourceProvenance::Heap {
            index: ValueId(i),
            kind: ResourceType::Uav,
        })
    };
    m.values[5].op = heap(18);
    m.values[6].op = heap(21);
    for phi in [13, 14] {
        if let Op::Phi(args) = &mut m.values[phi].op {
            args[0].1 = ValueId(20);
        }
    }
    m.verify().unwrap();
    m
}

#[test]
fn immutable_reload_discharges_index_phi_only_without_intervening_write() {
    let mut clean = reload(false);
    bind(&mut clean, &native()).unwrap();
    assert!(matches!(
        clean.values[7].op,
        Op::Descriptor(ResourceProvenance::Heap {
            index: ValueId(18),
            ..
        })
    ));
    let mut dirty = reload(true);
    bind(&mut dirty, &native()).unwrap();
    let Op::Descriptor(ResourceProvenance::Heap { index, .. }) = dirty.values[7].op else {
        panic!("homogeneous heap phi not merged")
    };
    assert!(matches!(dirty.values[index.index()].op, Op::Phi(_)));
}

#[test]
fn descriptor_arms_survive_every_e_pass() {
    let mut m = diamond(Width::W32, [table(2, 3), table(3, 4)], false);
    let before: Vec<_> = match &m.values[7].op {
        Op::DescriptorPhi(arms) => arms.iter().map(|(e, _)| *e).collect(),
        _ => unreachable!(),
    };
    bind(&mut m, &native()).unwrap();
    let Op::DescriptorPhi(after) = &m.values[7].op else {
        panic!("heterogeneous arms merged")
    };
    assert_eq!(after.iter().map(|(e, _)| *e).collect::<Vec<_>>(), before);
}

#[test]
fn unified_format_component_types() {
    assert_eq!(format_comp(20), Some(CompType::Uint));
    assert_eq!(format_comp(22), Some(CompType::Float));
    assert_eq!(format_comp(50), Some(CompType::Unorm));
    assert_eq!(format_comp(57), Some(CompType::Snorm));
    assert_eq!(format_comp(71), Some(CompType::Float));
    assert_eq!(format_comp(76), Some(CompType::Sint));
    assert_eq!(format_comp(0), None);
    assert_eq!(format_comp(78), None);
}

