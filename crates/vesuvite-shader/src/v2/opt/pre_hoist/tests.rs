use super::super::super::cfg::{BlockId, StructuredNode, Terminator};
use super::super::super::contracts::{
    D3_OOB_SENTINEL_DWORD, FloatContract, SpirvEmitter, SpirvProfile, TargetCaps,
    V2Options, WavePlan,
};
use super::super::super::emit_spirv::Emitter;
use super::super::super::ir::*;
use super::super::super::wave::Wave;
use super::super::testkit::*;
use crate::{ResourceType, RootType};

fn table_desc(b: &mut Build, blk: usize, slot: u8, entry: u64, kind: ResourceType) -> ValueId {
    let k = b.bits(blk, Ty::U32, entry);
    b.add(
        blk,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Table { slot, index: k, kind, bounds: TableBounds::Header }),
    )
}

fn ro_load(
    b: &mut Build,
    blk: usize,
    eff: &mut ValueId,
    space: MemSpace,
    desc: Option<ValueId>,
    constant: i32,
    ty: Ty,
    lanes: ValueId,
) -> (ValueId, ValueId) {
    let mut a = access(MemOp::Load, space, *eff, lanes);
    a.descriptor = desc;
    a.address = Address::Offset { index: None, offset: None, soffset: None, constant };
    a.result = Some(ty);
    if desc.is_some() {
        a.view = Some(ViewKey {
            origin: OriginKey::Table { slot: 0 },
            kind: DescKind::Buffer,
            comp: CompType::Uint,
            role: AccessRole::Read,
        });
    }
    let m = b.add(blk, Ty::Effect, Op::Mem(Box::new(a)));
    *eff = m;
    let l = b.add(blk, ty, Op::Loaded(EffectId(m)));
    (m, l)
}

/// Writes `val` (scalar or vector) to LDS offset 0 so DCE keeps it without adding any global/buffer write.
fn lds_sink(b: &mut Build, blk: usize, eff: &mut ValueId, val: ValueId) {
    b.m.lds_bytes = 256;
    let addr = b.bits(blk, Ty::U32, 0);
    let word = match b.m.values[val.index()].ty {
        Ty::U32 => val,
        Ty::V(Scalar::U32, _) => b.add(blk, Ty::U32, Op::Extract { value: val, index: 0 }),
        _ => val,
    };
    let mut st = access(MemOp::Store, MemSpace::Lds, *eff, EXEC);
    st.address = Address::Lds { address: addr, offsets: [0, 0] };
    st.data = Args::new(&[word]);
    *eff = b.add(blk, Ty::Effect, Op::Mem(Box::new(st)));
}

fn flag(b: &mut Build, blk: usize, sgpr: u8, cmp_val: u64) -> ValueId {
    let u = b.add(blk, Ty::U32, Op::Input(Input::UserSgpr(sgpr)));
    let k = b.bits(blk, Ty::U32, cmp_val);
    b.add(blk, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[u, k])))
}

/// Sibling-branch RO CBV/SRV Scalar + Descriptor hoist (`count >= 2`) merges at LCA and passes `verify()`.
#[test]
fn sibling_branch_ro_cbv_srv_scalar_and_descriptor_hoist_to_lca() {
    for guest in [Width::W32, Width::W64] {
        for kind in [ResourceType::Cbv, ResourceType::Srv] {
            let mut b = Build::new(guest);
            let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
            let cond = flag(&mut b, 0, 1, 0);
            let (yes, no, join) = (b.block(), b.block(), b.block());
            b.term(0, Terminator::If { condition: cond, yes: edge(yes), no: edge(no) });
            let mut ey = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
            let dy = table_desc(&mut b, yes, 0, 5, kind);
            let (_, ly) = ro_load(&mut b, yes, &mut ey, MemSpace::Scalar, Some(dy), 16, Ty::V(Scalar::U32, 4), EXEC);
            let wy = b.add(yes, Ty::U32, Op::Extract { value: ly, index: 0 });
            let k1 = b.bits(yes, Ty::U32, 1);
            let ry = b.add(yes, Ty::U32, Op::Int(IntOp::Add, Args::new(&[wy, k1])));
            b.term(yes, Terminator::Jump(edge(join)));
            let mut en = b.add(no, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
            let dn = table_desc(&mut b, no, 0, 5, kind);
            let (_, ln) = ro_load(&mut b, no, &mut en, MemSpace::Scalar, Some(dn), 16, Ty::V(Scalar::U32, 4), EXEC);
            let wn = b.add(no, Ty::U32, Op::Extract { value: ln, index: 0 });
            let k2 = b.bits(no, Ty::U32, 2);
            let rn = b.add(no, Ty::U32, Op::Int(IntOp::Add, Args::new(&[wn, k2])));
            b.term(no, Terminator::Jump(edge(join)));
            let mut ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(yes, 0), ey), (from(no, 0), en)]));
            let res = b.add(join, Ty::U32, Op::Phi(vec![(from(yes, 0), ry), (from(no, 0), rn)]));
            lds_sink(&mut b, join, &mut ej, res);
            b.run(false);
            assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 1, "{guest:?} {kind:?}");
            assert_eq!(b.count(|op| matches!(op, Op::Descriptor(_))), 1, "{guest:?} {kind:?}");
            let in_lca = b.m.blocks[0]
                .instructions
                .iter()
                .filter(|id| matches!(b.op(**id), Op::Mem(a) if a.op == MemOp::Load))
                .count();
            assert_eq!(in_lca, 1, "hoisted load must reside in LCA block 0");
            b.m.verify().expect("ir verify");
        }
    }
}

/// Sibling `MemSpace::Buffer` and `MemSpace::CodeConst` hoist under matching dominating lanes, never under divergent EXEC.
#[test]
fn sibling_buffer_and_code_const_hoist_only_with_matching_dominating_lanes() {
    for (space, divergent) in [
        (MemSpace::Buffer, false),
        (MemSpace::Buffer, true),
        (MemSpace::CodeConst, false),
    ] {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let cond = flag(&mut b, 0, 1, 0);
        let my = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[cond])));
        let mn = b.add(0, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[EXEC, my])));
        let (ly_mask, ln_mask) = if divergent { (my, mn) } else { (EXEC, EXEC) };
        let (yes, no, join) = (b.block(), b.block(), b.block());
        b.term(0, Terminator::If { condition: cond, yes: edge(yes), no: edge(no) });
        let mut ey = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        let dy = (space == MemSpace::Buffer).then(|| table_desc(&mut b, yes, 0, 2, ResourceType::Srv));
        let (_, ly) = ro_load(&mut b, yes, &mut ey, space, dy, 32, Ty::U32, ly_mask);
        b.term(yes, Terminator::Jump(edge(join)));
        let mut en = b.add(no, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
        let dn = (space == MemSpace::Buffer).then(|| table_desc(&mut b, no, 0, 2, ResourceType::Srv));
        let (_, ln) = ro_load(&mut b, no, &mut en, space, dn, 32, Ty::U32, ln_mask);
        b.term(no, Terminator::Jump(edge(join)));
        let mut ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(yes, 0), ey), (from(no, 0), en)]));
        let res = b.add(join, Ty::U32, Op::Phi(vec![(from(yes, 0), ly), (from(no, 0), ln)]));
        lds_sink(&mut b, join, &mut ej, res);
        b.run(false);
        let want = if divergent { 2 } else { 1 };
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), want, "{space:?} div={divergent}");
    }
}

/// Pure LICM hoists a constant-offset RO `Scalar` load out of a loop to its preheader; `Buffer` stays inside.
#[test]
fn scalar_licm_hoists_invariant_load_out_of_loop_while_buffer_stays() {
    for space in [MemSpace::Scalar, MemSpace::Buffer] {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let cond = flag(&mut b, 0, 1, 0);
        let (header, body, exit) = (b.block(), b.block(), b.block());
        b.term(0, Terminator::Jump(edge(header)));
        let h_phi = b.add(header, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        b.term(header, Terminator::Jump(edge(body)));
        let mut eb = b.add(body, Ty::Effect, Op::Phi(vec![(from(header, 0), h_phi)]));
        let d = table_desc(&mut b, body, 0, 3, ResourceType::Cbv);
        let (_, lv) = ro_load(&mut b, body, &mut eb, space, Some(d), 64, Ty::U32, EXEC);
        b.term(body, Terminator::If { condition: cond, yes: edge(header), no: edge(exit) });
        if let Op::Phi(arms) = &mut b.m.values[h_phi.index()].op {
            arms.push((from(body, 0), eb));
        }
        let mut ee = b.add(exit, Ty::Effect, Op::Phi(vec![(from(body, 1), eb)]));
        lds_sink(&mut b, exit, &mut ee, lv);
        b.run(false);
        let in_preheader = b.m.blocks[0]
            .instructions
            .iter()
            .filter(|id| matches!(b.op(**id), Op::Mem(a) if a.op == MemOp::Load))
            .count();
        let want_preheader = usize::from(space == MemSpace::Scalar);
        assert_eq!(in_preheader, want_preheader, "{space:?}");
        b.m.verify().expect("ir verify");
    }
}

/// D3-off & D3-on untaken-arm regression through full `CertifiedRoute` + `Emitter` + `spirv-val` (Exact/NvObservation, W32/W64).
#[test]
fn d3_on_and_off_untaken_arm_hoisted_shader_validates_through_emitter() {
    for guest in [Width::W32, Width::W64] {
        for float in [FloatContract::Exact, FloatContract::NvObservation] {
            for robust_ssbo_loads in [false, true] {
                let mut b = Build::new(guest);
                b.m.workgroup_size = Some([guest.lanes(), 1, 1]);
                b.m.interface.user_data = vec![
                    UserDataEntry { index: 0, slot: 0, root: RootType::Table, dword: 0 },
                    UserDataEntry { index: 1, slot: 1, root: RootType::Constants, dword: 0 },
                ];
                let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
                let c0 = flag(&mut b, 0, 1, 0);
                let c1 = flag(&mut b, 0, 1, 1);
                let (arm_a, else_hdr, arm_b, arm_c, join_inner, join_outer) =
                    (b.block(), b.block(), b.block(), b.block(), b.block(), b.block());
                b.term(0, Terminator::If { condition: c0, yes: edge(arm_a), no: edge(else_hdr) });
                let mut ea = b.add(arm_a, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
                let da = table_desc(&mut b, arm_a, 0, 4, ResourceType::Cbv);
                let (_, la) = ro_load(&mut b, arm_a, &mut ea, MemSpace::Scalar, Some(da), 16, Ty::U32, EXEC);
                let k1 = b.bits(arm_a, Ty::U32, 1);
                let ra = b.add(arm_a, Ty::U32, Op::Int(IntOp::Add, Args::new(&[la, k1])));
                b.term(arm_a, Terminator::Jump(edge(join_outer)));
                let e_else = b.add(else_hdr, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
                b.term(else_hdr, Terminator::If { condition: c1, yes: edge(arm_b), no: edge(arm_c) });
                let mut eb = b.add(arm_b, Ty::Effect, Op::Phi(vec![(from(else_hdr, 0), e_else)]));
                let db = table_desc(&mut b, arm_b, 0, 4, ResourceType::Cbv);
                let (_, lb) = ro_load(&mut b, arm_b, &mut eb, MemSpace::Scalar, Some(db), 16, Ty::U32, EXEC);
                let k2 = b.bits(arm_b, Ty::U32, 2);
                let rb = b.add(arm_b, Ty::U32, Op::Int(IntOp::Add, Args::new(&[lb, k2])));
                b.term(arm_b, Terminator::Jump(edge(join_inner)));
                let ec = b.add(arm_c, Ty::Effect, Op::Phi(vec![(from(else_hdr, 1), e_else)]));
                let rc = b.bits(arm_c, Ty::U32, 0);
                b.term(arm_c, Terminator::Jump(edge(join_inner)));
                let e_in = b.add(join_inner, Ty::Effect, Op::Phi(vec![(from(arm_b, 0), eb), (from(arm_c, 0), ec)]));
                let r_in = b.add(join_inner, Ty::U32, Op::Phi(vec![(from(arm_b, 0), rb), (from(arm_c, 0), rc)]));
                b.term(join_inner, Terminator::Jump(edge(join_outer)));
                let mut e_out = b.add(join_outer, Ty::Effect, Op::Phi(vec![(from(arm_a, 0), ea), (from(join_inner, 0), e_in)]));
                let r_out = b.add(join_outer, Ty::U32, Op::Phi(vec![(from(arm_a, 0), ra), (from(join_inner, 0), r_in)]));
                lds_sink(&mut b, join_outer, &mut e_out, r_out);
                b.m.regions = vec![
                    StructuredNode::If {
                        header: BlockId(0),
                        yes: vec![StructuredNode::Block(BlockId(arm_a))],
                        no: vec![
                            StructuredNode::If {
                                header: BlockId(else_hdr),
                                yes: vec![StructuredNode::Block(BlockId(arm_b))],
                                no: vec![StructuredNode::Block(BlockId(arm_c))],
                                merge: BlockId(join_inner),
                            },
                            StructuredNode::Block(BlockId(join_inner)),
                        ],
                        merge: BlockId(join_outer),
                    },
                    StructuredNode::Return(BlockId(join_outer)),
                ];
                b.run(false);
                assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 1);
                let in_lca = b.m.blocks[0]
                    .instructions
                    .iter()
                    .filter(|id| matches!(b.op(**id), Op::Mem(a) if a.op == MemOp::Load))
                    .count();
                assert_eq!(in_lca, 1, "load hoisted to block 0 above untaken arm_c");
                validate_emission(b, guest, float, robust_ssbo_loads);
            }
        }
    }
}

/// Lower the optimized module through `CertifiedRoute` + `Emitter`, checking emission and `spirv-val` when present.
fn validate_emission(b: Build, guest: Width, float: FloatContract, robust_ssbo_loads: bool) {
    let options = V2Options {
        float,
        robust_ssbo_loads,
        ..V2Options::for_tests(TargetCaps { profile: SpirvProfile::new(true, false, true, false, false, false), ..TargetCaps::for_tests(guest) })
    };
    let tag = format!("{guest:?} {float:?} rba2={robust_ssbo_loads}");
    let plan = WavePlan::lower(&Wave, b.m, options).unwrap_or_else(|e| panic!("lower {tag}: {e:?}"));
    let encoded = Emitter.encode(&plan).unwrap_or_else(|e| panic!("encode {tag}: {e:?}"));
    plan.check_emission(&encoded).unwrap_or_else(|e| panic!("check_emission {tag}: {e:?}"));
    if crate::spirv_val::is_available_for("vulkan1.3") {
        plan.emit(&Emitter).unwrap_or_else(|e| panic!("spirv-val {tag}: {e:?}"));
    }
}

/// Point load `mem`'s buffer-relative address at the dynamic byte offset `soffset`.
fn set_soffset(b: &mut Build, mem: ValueId, soffset: ValueId) {
    if let Op::Mem(a) = &mut b.m.values[mem.index()].op
        && let Address::Offset { soffset: s, .. } = &mut a.address
    {
        *s = Some(soffset);
    }
}

fn loads_in(b: &Build, blk: usize) -> usize {
    b.m.blocks[blk].instructions.iter().filter(|id| matches!(b.op(**id), Op::Mem(a) if a.op == MemOp::Load)).count()
}

/// Sibling RO `Scalar` loads at one uniform dominating `soffset` hoist to the LCA and still emit under D3 off and on.
#[test]
fn sibling_scalar_loads_with_a_dominating_soffset_hoist_and_validate() {
    for guest in [Width::W32, Width::W64] {
        for robust_ssbo_loads in [false, true] {
            let mut b = Build::new(guest);
            b.m.workgroup_size = Some([guest.lanes(), 1, 1]);
            b.m.interface.user_data = vec![
                UserDataEntry { index: 0, slot: 0, root: RootType::Table, dword: 0 },
                UserDataEntry { index: 1, slot: 1, root: RootType::Constants, dword: 0 },
            ];
            let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
            let c0 = flag(&mut b, 0, 1, 0);
            let soffset = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
            let (arm_a, arm_b, join) = (b.block(), b.block(), b.block());
            b.term(0, Terminator::If { condition: c0, yes: edge(arm_a), no: edge(arm_b) });
            let arm = |b: &mut Build, blk: usize, succ: usize, k: u64| {
                let mut e = b.add(blk, Ty::Effect, Op::Phi(vec![(from(0, succ), e0)]));
                let d = table_desc(b, blk, 0, 4, ResourceType::Cbv);
                let (mem, l) = ro_load(b, blk, &mut e, MemSpace::Scalar, Some(d), 16, Ty::U32, EXEC);
                set_soffset(b, mem, soffset);
                let k = b.bits(blk, Ty::U32, k);
                let r = b.add(blk, Ty::U32, Op::Int(IntOp::Add, Args::new(&[l, k])));
                b.term(blk, Terminator::Jump(edge(join)));
                (e, r)
            };
            let (ea, ra) = arm(&mut b, arm_a, 0, 1);
            let (eb, rb) = arm(&mut b, arm_b, 1, 2);
            let mut ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(arm_a, 0), ea), (from(arm_b, 0), eb)]));
            let r = b.add(join, Ty::U32, Op::Phi(vec![(from(arm_a, 0), ra), (from(arm_b, 0), rb)]));
            lds_sink(&mut b, join, &mut ej, r);
            b.m.regions = vec![
                StructuredNode::If {
                    header: BlockId(0),
                    yes: vec![StructuredNode::Block(BlockId(arm_a))],
                    no: vec![StructuredNode::Block(BlockId(arm_b))],
                    merge: BlockId(join),
                },
                StructuredNode::Return(BlockId(join)),
            ];
            b.run(false);
            assert_eq!((loads_in(&b, 0), b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load))), (1, 1));
            let hoisted = b.m.blocks[0].instructions.iter().find_map(|&id| match b.op(id) {
                Op::Mem(a) if a.op == MemOp::Load => Some(a.address.clone()),
                _ => None,
            });
            assert!(matches!(hoisted, Some(Address::Offset { soffset: Some(_), constant: 16, .. })), "{hoisted:?}");
            validate_emission(b, guest, FloatContract::Exact, robust_ssbo_loads);
        }
    }
}

/// LICM moves a `Scalar` load at a preheader `soffset` to the preheader; one defined in the loop keeps it inside.
#[test]
fn scalar_licm_with_soffset_hoists_only_when_the_offset_dominates_the_preheader() {
    for invariant in [true, false] {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let cond = flag(&mut b, 0, 1, 0);
        let outside = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
        let (header, body, exit) = (b.block(), b.block(), b.block());
        b.term(0, Terminator::Jump(edge(header)));
        let h_phi = b.add(header, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        b.term(header, Terminator::Jump(edge(body)));
        let mut eb = b.add(body, Ty::Effect, Op::Phi(vec![(from(header, 0), h_phi)]));
        let soffset = if invariant { outside } else { b.add(body, Ty::U32, Op::Input(Input::UserSgpr(3))) };
        let d = table_desc(&mut b, body, 0, 3, ResourceType::Cbv);
        let (mem, lv) = ro_load(&mut b, body, &mut eb, MemSpace::Scalar, Some(d), 64, Ty::U32, EXEC);
        set_soffset(&mut b, mem, soffset);
        b.term(body, Terminator::If { condition: cond, yes: edge(header), no: edge(exit) });
        if let Op::Phi(arms) = &mut b.m.values[h_phi.index()].op {
            arms.push((from(body, 0), eb));
        }
        let mut ee = b.add(exit, Ty::Effect, Op::Phi(vec![(from(body, 1), eb)]));
        lds_sink(&mut b, exit, &mut ee, lv);
        b.run(false);
        assert_eq!(loads_in(&b, 0), usize::from(invariant), "invariant={invariant}");
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 1);
        b.m.verify().expect("ir verify");
    }
}

/// Negative controls: descriptorless BDA/Global/Flat/Scalar, guarded loads, F533 UAV write, and D3 sentinel boundary never hoist.
#[test]
fn negative_controls_block_unsafe_hoisting() {
    // 1. Descriptorless BDA/Global/Flat/Scalar loads must NEVER hoist even with zero writes in the module.
    for space in [MemSpace::Global, MemSpace::Flat, MemSpace::Scalar] {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let ptr = b.add(0, Ty::U64, Op::Input(Input::UserSgpr(2)));
        let cond = flag(&mut b, 0, 1, 0);
        let (yes, no, join) = (b.block(), b.block(), b.block());
        b.term(0, Terminator::If { condition: cond, yes: edge(yes), no: edge(no) });
        let mut ey = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        let mut ay = access(MemOp::Load, space, ey, EXEC);
        ay.address = Address::Pointer { address: ptr, offset: None, constant: 0 };
        ay.result = Some(Ty::U32);
        ey = b.add(yes, Ty::Effect, Op::Mem(Box::new(ay)));
        let ly = b.add(yes, Ty::U32, Op::Loaded(EffectId(ey)));
        b.term(yes, Terminator::Jump(edge(join)));
        let mut en = b.add(no, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
        let mut an = access(MemOp::Load, space, en, EXEC);
        an.address = Address::Pointer { address: ptr, offset: None, constant: 0 };
        an.result = Some(Ty::U32);
        en = b.add(no, Ty::Effect, Op::Mem(Box::new(an)));
        let ln = b.add(no, Ty::U32, Op::Loaded(EffectId(en)));
        b.term(no, Terminator::Jump(edge(join)));
        let mut ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(yes, 0), ey), (from(no, 0), en)]));
        let res = b.add(join, Ty::U32, Op::Phi(vec![(from(yes, 0), ly), (from(no, 0), ln)]));
        lds_sink(&mut b, join, &mut ej, res);
        b.run(false);
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2, "descriptorless {space:?} must not hoist");
    }

    // 2. Guarded loads (`v.guard.is_some()` and `a.guard.is_some()`) must NEVER hoist.
    for access_guard in [false, true] {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let cond = flag(&mut b, 0, 1, 0);
        let gbool = flag(&mut b, 0, 2, 1);
        let gmask = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[gbool])));
        let (yes, no, join) = (b.block(), b.block(), b.block());
        b.term(0, Terminator::If { condition: cond, yes: edge(yes), no: edge(no) });
        let mut ey = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        let dy = table_desc(&mut b, yes, 0, 1, ResourceType::Cbv);
        let (my, ly) = ro_load(&mut b, yes, &mut ey, MemSpace::Scalar, Some(dy), 16, Ty::U32, EXEC);
        if access_guard {
            if let Op::Mem(a) = &mut b.m.values[my.index()].op {
                a.guard = Some(gbool);
            }
        } else {
            b.m.values[my.index()].guard = Some(ExecMask(gmask));
        }
        b.term(yes, Terminator::Jump(edge(join)));
        let mut en = b.add(no, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
        let dn = table_desc(&mut b, no, 0, 1, ResourceType::Cbv);
        let (mn, ln) = ro_load(&mut b, no, &mut en, MemSpace::Scalar, Some(dn), 16, Ty::U32, EXEC);
        if access_guard {
            if let Op::Mem(a) = &mut b.m.values[mn.index()].op {
                a.guard = Some(gbool);
            }
        } else {
            b.m.values[mn.index()].guard = Some(ExecMask(gmask));
        }
        b.term(no, Terminator::Jump(edge(join)));
        let mut ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(yes, 0), ey), (from(no, 0), en)]));
        let res = b.add(join, Ty::U32, Op::Phi(vec![(from(yes, 0), ly), (from(no, 0), ln)]));
        lds_sink(&mut b, join, &mut ej, res);
        b.run(false);
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2, "guarded access_guard={access_guard}");
    }

    // 3. F533: distinct-binding UAV buffer write anywhere in the module blocks RO CBV/SRV hoisting.
    {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let cond = flag(&mut b, 0, 1, 0);
        let (yes, no, join) = (b.block(), b.block(), b.block());
        b.term(0, Terminator::If { condition: cond, yes: edge(yes), no: edge(no) });
        let mut ey = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        let dy = table_desc(&mut b, yes, 0, 1, ResourceType::Cbv);
        let (_, ly) = ro_load(&mut b, yes, &mut ey, MemSpace::Scalar, Some(dy), 16, Ty::U32, EXEC);
        b.term(yes, Terminator::Jump(edge(join)));
        let mut en = b.add(no, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
        let dn = table_desc(&mut b, no, 0, 1, ResourceType::Cbv);
        let (_, ln) = ro_load(&mut b, no, &mut en, MemSpace::Scalar, Some(dn), 16, Ty::U32, EXEC);
        b.term(no, Terminator::Jump(edge(join)));
        let ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(yes, 0), ey), (from(no, 0), en)]));
        let res = b.add(join, Ty::U32, Op::Phi(vec![(from(yes, 0), ly), (from(no, 0), ln)]));
        let uav = table_desc(&mut b, join, 0, 9, ResourceType::Uav);
        let mut st = access(MemOp::Store, MemSpace::Buffer, ej, EXEC);
        st.descriptor = Some(uav);
        st.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
        st.data = Args::new(&[res]);
        b.add(join, Ty::Effect, Op::Mem(Box::new(st)));
        b.run(false);
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2, "F533 distinct UAV store must block hoist");
    }

    // 4. Offset near `D3_OOB_SENTINEL_DWORD` (wrapping/overflowing shifted width) must NEVER hoist.
    let sentinel_bytes = D3_OOB_SENTINEL_DWORD << 2;
    for (constant, ty) in [
        ((sentinel_bytes - 12) as i32, Ty::U32),
        ((sentinel_bytes - 16) as i32, Ty::V(Scalar::U32, 4)),
        (-4i32, Ty::U32),
    ] {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let cond = flag(&mut b, 0, 1, 0);
        let (yes, no, join) = (b.block(), b.block(), b.block());
        b.term(0, Terminator::If { condition: cond, yes: edge(yes), no: edge(no) });
        let mut ey = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        let dy = table_desc(&mut b, yes, 0, 1, ResourceType::Srv);
        let (_, ly) = ro_load(&mut b, yes, &mut ey, MemSpace::Scalar, Some(dy), constant, ty, EXEC);
        b.term(yes, Terminator::Jump(edge(join)));
        let mut en = b.add(no, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
        let dn = table_desc(&mut b, no, 0, 1, ResourceType::Srv);
        let (_, ln) = ro_load(&mut b, no, &mut en, MemSpace::Scalar, Some(dn), constant, ty, EXEC);
        b.term(no, Terminator::Jump(edge(join)));
        let mut ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(yes, 0), ey), (from(no, 0), en)]));
        let res = b.add(join, ty, Op::Phi(vec![(from(yes, 0), ly), (from(no, 0), ln)]));
        lds_sink(&mut b, join, &mut ej, res);
        b.run(false);
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2, "sentinel boundary {constant:#x} {ty:?}");
    }
}

/// Register-pressure caps: Buffer VGPR width/live cap (<=4 dwords, <=8 live) and Scalar UR cap (<=12/LCA, <=16 live).
#[test]
fn register_pressure_caps_are_respected_for_buffer_and_scalar() {
    // 1. Buffer: 3 sibling V(U32, 4) loads in one diamond -> at most 2 hoist (8 VGPR dwords cap), 3rd stays (2 copies).
    {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let cond = flag(&mut b, 0, 1, 0);
        let d = table_desc(&mut b, 0, 0, 1, ResourceType::Srv);
        let (yes, no, join) = (b.block(), b.block(), b.block());
        b.term(0, Terminator::If { condition: cond, yes: edge(yes), no: edge(no) });
        let mut ey = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        let mut en = b.add(no, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
        let mut acc_y = b.bits(yes, Ty::U32, 0);
        let mut acc_n = b.bits(no, Ty::U32, 0);
        for k in 0..3i32 {
            let (_, ly) = ro_load(&mut b, yes, &mut ey, MemSpace::Buffer, Some(d), k * 16, Ty::V(Scalar::U32, 4), EXEC);
            let xy = b.add(yes, Ty::U32, Op::Extract { value: ly, index: 0 });
            acc_y = b.add(yes, Ty::U32, Op::Int(IntOp::Xor, Args::new(&[acc_y, xy])));
            let (_, ln) = ro_load(&mut b, no, &mut en, MemSpace::Buffer, Some(d), k * 16, Ty::V(Scalar::U32, 4), EXEC);
            let xn = b.add(no, Ty::U32, Op::Extract { value: ln, index: 0 });
            acc_n = b.add(no, Ty::U32, Op::Int(IntOp::Xor, Args::new(&[acc_n, xn])));
        }
        b.term(yes, Terminator::Jump(edge(join)));
        b.term(no, Terminator::Jump(edge(join)));
        let mut ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(yes, 0), ey), (from(no, 0), en)]));
        let res = b.add(join, Ty::U32, Op::Phi(vec![(from(yes, 0), acc_y), (from(no, 0), acc_n)]));
        lds_sink(&mut b, join, &mut ej, res);
        b.run(false);
        let in_lca = b.m.blocks[0]
            .instructions
            .iter()
            .filter(|id| matches!(b.op(**id), Op::Mem(a) if a.op == MemOp::Load))
            .count();
        assert_eq!(in_lca, 1, "Buffer cap allows at most 4 live hoisted VGPR dwords (1 x vec4)");
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 5, "1 hoisted + 2 unhoisted pairs");
    }

    // 2. Scalar: 10 sibling V(U32, 4) loads (40 dwords) at one LCA -> at most 2 hoist (8 dwords per-LCA cap).
    {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let cond = flag(&mut b, 0, 1, 0);
        let d = table_desc(&mut b, 0, 0, 1, ResourceType::Cbv);
        let (yes, no, join) = (b.block(), b.block(), b.block());
        b.term(0, Terminator::If { condition: cond, yes: edge(yes), no: edge(no) });
        let mut ey = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        let mut en = b.add(no, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
        let mut acc_y = b.bits(yes, Ty::U32, 0);
        let mut acc_n = b.bits(no, Ty::U32, 0);
        for k in 0..10i32 {
            let (_, ly) = ro_load(&mut b, yes, &mut ey, MemSpace::Scalar, Some(d), k * 16, Ty::V(Scalar::U32, 4), EXEC);
            let xy = b.add(yes, Ty::U32, Op::Extract { value: ly, index: 0 });
            acc_y = b.add(yes, Ty::U32, Op::Int(IntOp::Xor, Args::new(&[acc_y, xy])));
            let (_, ln) = ro_load(&mut b, no, &mut en, MemSpace::Scalar, Some(d), k * 16, Ty::V(Scalar::U32, 4), EXEC);
            let xn = b.add(no, Ty::U32, Op::Extract { value: ln, index: 0 });
            acc_n = b.add(no, Ty::U32, Op::Int(IntOp::Xor, Args::new(&[acc_n, xn])));
        }
        b.term(yes, Terminator::Jump(edge(join)));
        b.term(no, Terminator::Jump(edge(join)));
        let mut ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(yes, 0), ey), (from(no, 0), en)]));
        let res = b.add(join, Ty::U32, Op::Phi(vec![(from(yes, 0), acc_y), (from(no, 0), acc_n)]));
        lds_sink(&mut b, join, &mut ej, res);
        b.run(false);
        let in_lca = b.m.blocks[0]
            .instructions
            .iter()
            .filter(|id| matches!(b.op(**id), Op::Mem(a) if a.op == MemOp::Load))
            .count();
        assert_eq!(in_lca, 2, "Scalar per-LCA cap allows at most 8 dwords (2 x vec4)");
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 18, "2 hoisted + 8 unhoisted pairs");
    }

    // 3. Buffer width > 4 dwords (`V(U32, 8)`) is never hoisted.
    {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let cond = flag(&mut b, 0, 1, 0);
        let d = table_desc(&mut b, 0, 0, 1, ResourceType::Srv);
        let (yes, no, join) = (b.block(), b.block(), b.block());
        b.term(0, Terminator::If { condition: cond, yes: edge(yes), no: edge(no) });
        let mut ey = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        let (_, ly) = ro_load(&mut b, yes, &mut ey, MemSpace::Buffer, Some(d), 0, Ty::V(Scalar::U32, 8), EXEC);
        b.term(yes, Terminator::Jump(edge(join)));
        let mut en = b.add(no, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
        let (_, ln) = ro_load(&mut b, no, &mut en, MemSpace::Buffer, Some(d), 0, Ty::V(Scalar::U32, 8), EXEC);
        b.term(no, Terminator::Jump(edge(join)));
        let mut ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(yes, 0), ey), (from(no, 0), en)]));
        let res = b.add(join, Ty::V(Scalar::U32, 8), Op::Phi(vec![(from(yes, 0), ly), (from(no, 0), ln)]));
        lds_sink(&mut b, join, &mut ej, res);
        b.run(false);
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2, "wide Buffer load must stay unhoisted");
    }

    // 3b. Scalar width > 8 dwords (`V(U32, 16)`) does not hoist because 16 > SCALAR_MAX_PER_LCA_DWORDS.
    {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let cond = flag(&mut b, 0, 1, 0);
        let d = table_desc(&mut b, 0, 0, 1, ResourceType::Cbv);
        let (yes, no, join) = (b.block(), b.block(), b.block());
        b.term(0, Terminator::If { condition: cond, yes: edge(yes), no: edge(no) });
        let mut ey = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        let (_, ly) = ro_load(&mut b, yes, &mut ey, MemSpace::Scalar, Some(d), 0, Ty::V(Scalar::U32, 16), EXEC);
        b.term(yes, Terminator::Jump(edge(join)));
        let mut en = b.add(no, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
        let (_, ln) = ro_load(&mut b, no, &mut en, MemSpace::Scalar, Some(d), 0, Ty::V(Scalar::U32, 16), EXEC);
        b.term(no, Terminator::Jump(edge(join)));
        let mut ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(yes, 0), ey), (from(no, 0), en)]));
        let res = b.add(join, Ty::V(Scalar::U32, 16), Op::Phi(vec![(from(yes, 0), ly), (from(no, 0), ln)]));
        lds_sink(&mut b, join, &mut ej, res);
        b.run(false);
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2, "16-dword Scalar load exceeds per-LCA cap");
    }

    // 4. Live-UR: two sequential diamonds' hoists are never live together, so 2 x vec4 (8) and 2 x vec4 (8) all hoist.
    {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let c1 = flag(&mut b, 0, 1, 0);
        let c2 = flag(&mut b, 0, 2, 0);
        let d = table_desc(&mut b, 0, 0, 1, ResourceType::Cbv);
        let (y1, n1, j1) = (b.block(), b.block(), b.block());
        b.term(0, Terminator::If { condition: c1, yes: edge(y1), no: edge(n1) });
        let mut ey1 = b.add(y1, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        let mut en1 = b.add(n1, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
        let mut acc_y1 = b.bits(y1, Ty::U32, 0);
        let mut acc_n1 = b.bits(n1, Ty::U32, 0);
        for k in 0..2i32 {
            let (_, ly) = ro_load(&mut b, y1, &mut ey1, MemSpace::Scalar, Some(d), k * 16, Ty::V(Scalar::U32, 4), EXEC);
            let xy = b.add(y1, Ty::U32, Op::Extract { value: ly, index: 0 });
            acc_y1 = b.add(y1, Ty::U32, Op::Int(IntOp::Xor, Args::new(&[acc_y1, xy])));
            let (_, ln) = ro_load(&mut b, n1, &mut en1, MemSpace::Scalar, Some(d), k * 16, Ty::V(Scalar::U32, 4), EXEC);
            let xn = b.add(n1, Ty::U32, Op::Extract { value: ln, index: 0 });
            acc_n1 = b.add(n1, Ty::U32, Op::Int(IntOp::Xor, Args::new(&[acc_n1, xn])));
        }
        b.term(y1, Terminator::Jump(edge(j1)));
        b.term(n1, Terminator::Jump(edge(j1)));
        let ej1 = b.add(j1, Ty::Effect, Op::Phi(vec![(from(y1, 0), ey1), (from(n1, 0), en1)]));
        let r1 = b.add(j1, Ty::U32, Op::Phi(vec![(from(y1, 0), acc_y1), (from(n1, 0), acc_n1)]));
        let (y2, n2, j2) = (b.block(), b.block(), b.block());
        b.term(j1, Terminator::If { condition: c2, yes: edge(y2), no: edge(n2) });
        let mut ey2 = b.add(y2, Ty::Effect, Op::Phi(vec![(from(j1, 0), ej1)]));
        let mut en2 = b.add(n2, Ty::Effect, Op::Phi(vec![(from(j1, 1), ej1)]));
        let mut acc_y2 = r1;
        let mut acc_n2 = r1;
        for k in 2..4i32 {
            let (_, ly) = ro_load(&mut b, y2, &mut ey2, MemSpace::Scalar, Some(d), k * 16, Ty::V(Scalar::U32, 4), EXEC);
            let xy = b.add(y2, Ty::U32, Op::Extract { value: ly, index: 0 });
            acc_y2 = b.add(y2, Ty::U32, Op::Int(IntOp::Xor, Args::new(&[acc_y2, xy])));
            let (_, ln) = ro_load(&mut b, n2, &mut en2, MemSpace::Scalar, Some(d), k * 16, Ty::V(Scalar::U32, 4), EXEC);
            let xn = b.add(n2, Ty::U32, Op::Extract { value: ln, index: 0 });
            acc_n2 = b.add(n2, Ty::U32, Op::Int(IntOp::Xor, Args::new(&[acc_n2, xn])));
        }
        b.term(y2, Terminator::Jump(edge(j2)));
        b.term(n2, Terminator::Jump(edge(j2)));
        let mut ej2 = b.add(j2, Ty::Effect, Op::Phi(vec![(from(y2, 0), ey2), (from(n2, 0), en2)]));
        let r2 = b.add(j2, Ty::U32, Op::Phi(vec![(from(y2, 0), acc_y2), (from(n2, 0), acc_n2)]));
        lds_sink(&mut b, j2, &mut ej2, r2);
        b.run(false);
        let in_lca0 = b.m.blocks[0]
            .instructions
            .iter()
            .filter(|id| matches!(b.op(**id), Op::Mem(a) if a.op == MemOp::Load))
            .count();
        let in_lca1 = b.m.blocks[j1]
            .instructions
            .iter()
            .filter(|id| matches!(b.op(**id), Op::Mem(a) if a.op == MemOp::Load))
            .count();
        assert_eq!((in_lca0, in_lca1), (2, 2), "disjoint spans do not starve each other");
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 4, "every load hoisted");
    }

    // 4b. Live-UR: a nested diamond's hoists overlap the outer hoists' span, so at most 16 dwords are live there.
    {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let c1 = flag(&mut b, 0, 1, 0);
        let c2 = flag(&mut b, 0, 2, 0);
        let d = table_desc(&mut b, 0, 0, 1, ResourceType::Cbv);
        let (y1, a, bb, jin, n1, j1) = (b.block(), b.block(), b.block(), b.block(), b.block(), b.block());
        b.term(0, Terminator::If { condition: c1, yes: edge(y1), no: edge(n1) });
        let ey1 = b.add(y1, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        b.term(y1, Terminator::If { condition: c2, yes: edge(a), no: edge(bb) });
        let loads = |b: &mut Build, blk: usize, e: &mut ValueId, acc: &mut ValueId, ks: std::ops::Range<i32>| {
            for k in ks {
                let (_, l) = ro_load(b, blk, e, MemSpace::Scalar, Some(d), k * 16, Ty::V(Scalar::U32, 4), EXEC);
                let x = b.add(blk, Ty::U32, Op::Extract { value: l, index: 0 });
                *acc = b.add(blk, Ty::U32, Op::Int(IntOp::Xor, Args::new(&[*acc, x])));
            }
        };
        let mut ea = b.add(a, Ty::Effect, Op::Phi(vec![(from(y1, 0), ey1)]));
        let mut acc_a = b.bits(a, Ty::U32, 0);
        loads(&mut b, a, &mut ea, &mut acc_a, 0..6);
        b.term(a, Terminator::Jump(edge(jin)));
        let mut eb = b.add(bb, Ty::Effect, Op::Phi(vec![(from(y1, 1), ey1)]));
        let mut acc_b = b.bits(bb, Ty::U32, 0);
        loads(&mut b, bb, &mut eb, &mut acc_b, 4..6);
        b.term(bb, Terminator::Jump(edge(jin)));
        let ein = b.add(jin, Ty::Effect, Op::Phi(vec![(from(a, 0), ea), (from(bb, 0), eb)]));
        let rin = b.add(jin, Ty::U32, Op::Phi(vec![(from(a, 0), acc_a), (from(bb, 0), acc_b)]));
        b.term(jin, Terminator::Jump(edge(j1)));
        let mut en = b.add(n1, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
        let mut acc_n = b.bits(n1, Ty::U32, 0);
        loads(&mut b, n1, &mut en, &mut acc_n, 0..4);
        b.term(n1, Terminator::Jump(edge(j1)));
        let mut ej = b.add(j1, Ty::Effect, Op::Phi(vec![(from(jin, 0), ein), (from(n1, 0), en)]));
        let r = b.add(j1, Ty::U32, Op::Phi(vec![(from(jin, 0), rin), (from(n1, 0), acc_n)]));
        lds_sink(&mut b, j1, &mut ej, r);
        b.run(false);
        assert_eq!((loads_in(&b, 0), loads_in(&b, y1)), (2, 1), "8 outer dwords live through y1 leave room for 1 x vec4");
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 9, "3 hoisted + 3 unhoisted pairs");
    }

    // 5. Never hoist into a deeper loop: two exits outside the natural loop share the loop header as their LCA.
    {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let exit_now = flag(&mut b, 0, 3, 0);
        let exit_later = flag(&mut b, 0, 4, 0);
        let d = table_desc(&mut b, 0, 0, 1, ResourceType::Srv);
        let [header, dispatch, latch, arm_a, arm_b, join] = std::array::from_fn(|_| b.block());
        b.term(0, Terminator::Jump(edge(header)));
        let h_phi = b.add(header, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        b.term(
            header,
            Terminator::If { condition: exit_now, yes: edge(arm_a), no: edge(dispatch) },
        );
        let ed = b.add(dispatch, Ty::Effect, Op::Phi(vec![(from(header, 1), h_phi)]));
        b.term(
            dispatch,
            Terminator::If { condition: exit_later, yes: edge(arm_b), no: edge(latch) },
        );
        let el = b.add(latch, Ty::Effect, Op::Phi(vec![(from(dispatch, 1), ed)]));
        b.term(latch, Terminator::Continue(edge(header)));
        if let Op::Phi(arms) = &mut b.m.values[h_phi.index()].op {
            arms.push((from(latch, 0), el));
        }
        let mut ea = b.add(arm_a, Ty::Effect, Op::Phi(vec![(from(header, 0), h_phi)]));
        let (_, la) = ro_load(&mut b, arm_a, &mut ea, MemSpace::Buffer, Some(d), 16, Ty::U32, EXEC);
        b.term(arm_a, Terminator::Break(edge(join)));
        let mut eb = b.add(arm_b, Ty::Effect, Op::Phi(vec![(from(dispatch, 0), ed)]));
        let (_, lb) = ro_load(&mut b, arm_b, &mut eb, MemSpace::Buffer, Some(d), 16, Ty::U32, EXEC);
        b.term(arm_b, Terminator::Break(edge(join)));
        let mut ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(arm_a, 0), ea), (from(arm_b, 0), eb)]));
        let res = b.add(join, Ty::U32, Op::Phi(vec![(from(arm_a, 0), la), (from(arm_b, 0), lb)]));
        lds_sink(&mut b, join, &mut ej, res);
        b.m.regions = vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop {
                header: BlockId(header),
                body: vec![
                    StructuredNode::If {
                        header: BlockId(dispatch),
                        yes: vec![StructuredNode::Break(BlockId(arm_b))],
                        no: vec![],
                        merge: BlockId(latch),
                    },
                    StructuredNode::Continue(BlockId(latch)),
                ],
                exit: vec![StructuredNode::Break(BlockId(arm_a))],
                continuing: BlockId(latch),
                merge: BlockId(join),
            },
            StructuredNode::Return(BlockId(join)),
        ];
        b.m.verify().unwrap();
        b.run(false);
        assert_eq!(loads_in(&b, header), 0, "loads outside a loop must never hoist into the deeper loop header");
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2);
    }
}

/// Loads that differ only in the `unsynced` claim still share one hoisted load, which claims it only for all of them.
#[test]
fn a_hoisted_load_keeps_only_the_claims_every_arm_makes() {
    for claims in [[true, true], [true, false], [false, true]] {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let cond = flag(&mut b, 0, 1, 0);
        let arms = [b.block(), b.block()];
        let join = b.block();
        b.term(0, Terminator::If { condition: cond, yes: edge(arms[0]), no: edge(arms[1]) });
        let mut tails = Vec::new();
        for (k, (&arm, unsynced)) in arms.iter().zip(claims).enumerate() {
            let mut e = b.add(arm, Ty::Effect, Op::Phi(vec![(from(0, k), e0)]));
            let d = table_desc(&mut b, arm, 0, 5, ResourceType::Srv);
            let (mem, word) = ro_load(&mut b, arm, &mut e, MemSpace::Scalar, Some(d), 16, Ty::U32, EXEC);
            let Op::Mem(a) = &mut b.m.values[mem.index()].op else { unreachable!() };
            a.flags.unsynced = unsynced;
            let k = b.bits(arm, Ty::U32, k as u64 + 1);
            let sum = b.add(arm, Ty::U32, Op::Int(IntOp::Add, Args::new(&[word, k])));
            b.term(arm, Terminator::Jump(edge(join)));
            tails.push((from(arm, 0), e, sum));
        }
        let mut e = b.add(join, Ty::Effect, Op::Phi(tails.iter().map(|&(at, e, _)| (at, e)).collect()));
        let sum = b.add(join, Ty::U32, Op::Phi(tails.iter().map(|&(at, _, sum)| (at, sum)).collect()));
        lds_sink(&mut b, join, &mut e, sum);
        b.run(false);
        let kept: Vec<bool> = (b.m.values.iter())
            .filter_map(|v| match &v.op {
                Op::Mem(a) if a.op == MemOp::Load => Some(a.flags.unsynced),
                _ => None,
            })
            .collect();
        assert_eq!(kept, [claims[0] && claims[1]], "{claims:?}");
        b.m.verify().expect("ir verify");
    }
}
