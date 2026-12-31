use super::broadcast::{store_at, table_with_kind};
use crate::ResourceType;
use crate::v2::contracts::V2Error;
use crate::v2::ir::{DescKind, EffectId, FxSet, HostOp, IntOp, MaskOp, MemOp, Op, Scalar, SysValue, Ty, ValueId, Width};
use crate::v2::wave::barriers::fences::{aliasing_write_before, broadcast_load};
use crate::v2::wave::barriers::{BarrierPlan, NON_UNIFORM_CONTROL, Uniformity, positions};
use crate::v2::wave::build::*;

fn store_at_offset(b: &mut Build, block: usize, descriptor: ValueId, offset: ValueId, data: ValueId) -> ValueId {
    b.effect(block, |after| {
        let Op::Mem(mut a) = buffer_load(after, descriptor, offset, ValueId(0), false) else { unreachable!() };
        a.op = MemOp::Store;
        a.data = args(&[data]);
        a.result = None;
        Op::Mem(a)
    })
}

fn typed_buffer_load(
    after: EffectId,
    descriptor: ValueId,
    offset: ValueId,
    lanes: ValueId,
    scalar: bool,
    result: Ty,
) -> Op {
    let Op::Mem(mut a) = buffer_load(after, descriptor, offset, lanes, scalar) else {
        unreachable!()
    };
    a.result = Some(result);
    Op::Mem(a)
}

#[test]
fn wide_header_table_cbv_srv_broadcast_observes_all_v4_lanes_and_u64_upper_bits() {
    use crate::v2::cfg::{BlockId, StructuredNode};
    use crate::v2::contracts::{WaveLowering, WavePlan};
    use crate::v2::wave::Wave;
    use crate::v2::wave::exchange::broadcast_bytes;

    let build = || {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let off16 = b.value(0, Ty::U32, Op::Bits(16));
        let off24 = b.value(0, Ty::U32, Op::Bits(24));
        let sh32 = b.value(0, Ty::U32, Op::Bits(32));
        let cbv = table_with_kind(&mut b, 1, ResourceType::Cbv, DescKind::Buffer);
        let srv = table_with_kind(&mut b, 2, ResourceType::Srv, DescKind::Buffer);
        let uav = table_with_kind(&mut b, 3, ResourceType::Uav, DescKind::Buffer);

        let load_v4 = b.effect(0, |a| typed_buffer_load(a, cbv, zero, ValueId(0), true, Ty::V(Scalar::U32, 4)));
        let v4 = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(load_v4)));
        let c0 = b.value(0, Ty::U32, Op::Extract { value: v4, index: 0 });
        let c1 = b.value(0, Ty::U32, Op::Extract { value: v4, index: 1 });
        let c2 = b.value(0, Ty::U32, Op::Extract { value: v4, index: 2 });
        let c3 = b.value(0, Ty::U32, Op::Extract { value: v4, index: 3 });

        let load_u64 = b.effect(0, |a| typed_buffer_load(a, srv, off16, ValueId(0), false, Ty::U64));
        let s64 = b.value(0, Ty::U64, Op::Loaded(EffectId(load_u64)));
        let s_lo = b.value(0, Ty::U32, Op::Extract { value: s64, index: 0 });
        let s_shifted = b.value(0, Ty::U64, Op::Int(IntOp::Lshr, args(&[s64, sh32])));
        let s_hi = b.value(0, Ty::U32, Op::Extract { value: s_shifted, index: 0 });

        let load_u16x4 = b.effect(0, |a| typed_buffer_load(a, srv, off24, ValueId(0), false, Ty::V(Scalar::U16, 4)));
        let h4 = b.value(0, Ty::V(Scalar::U16, 4), Op::Loaded(EffectId(load_u16x4)));
        let h0 = b.value(0, Ty::U16, Op::Extract { value: h4, index: 0 });
        let h1 = b.value(0, Ty::U16, Op::Extract { value: h4, index: 1 });
        let h2 = b.value(0, Ty::U16, Op::Extract { value: h4, index: 2 });
        let h3 = b.value(0, Ty::U16, Op::Extract { value: h4, index: 3 });
        let h_lo = b.value(0, Ty::V(Scalar::U16, 2), Op::Compose(vec![h0, h1]));
        let h_hi = b.value(0, Ty::V(Scalar::U16, 2), Op::Compose(vec![h2, h3]));
        let mh_lo = b.value(0, Ty::U32, Op::Bitcast(h_lo));
        let mh_hi = b.value(0, Ty::U32, Op::Bitcast(h_hi));

        let m01 = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[c0, c1])));
        let m23 = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[c2, c3])));
        let mv = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[m01, m23])));
        let ms = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[s_lo, s_hi])));
        let mvs = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[mv, ms])));
        let mh = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[mh_lo, mh_hi])));
        let mix = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[mvs, mh])));

        let eq = b.value(0, Ty::BOOL, cmp_eq(mix, zero));
        let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
        let masked = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
        let cond = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[masked])));
        let then = b.block();
        let join = b.block();
        b.branch(0, cond, then, join);
        b.effect_phi(then);
        b.effect(then, barrier);
        b.jump(then, join);
        b.effect_phi(join);
        let stride = b.value(join, Ty::U32, Op::Bits(32));
        let lane_base = b.value(join, Ty::U32, Op::Int(IntOp::Mul, args(&[lane, stride])));
        let ordered = [c0, c1, c2, c3, s_lo, s_hi, mh_lo, mh_hi];
        for (idx, val) in ordered.into_iter().enumerate() {
            let idx_bytes = b.value(join, Ty::U32, Op::Bits((idx as u64) * 4));
            let off = b.value(join, Ty::U32, Op::Int(IntOp::Add, args(&[lane_base, idx_bytes])));
            let out_val = b.value(join, Ty::U32, Op::Int(IntOp::Add, args(&[val, lane])));
            store_at_offset(&mut b, join, uav, off, out_val);
        }
        b.close_effect_phis();
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(then))],
                no: Vec::new(),
                merge: BlockId(join),
            },
            StructuredNode::Return(BlockId(join)),
        ];
        b.m.verify().unwrap();
        (b.m, load_v4, load_u64, load_u16x4)
    };

    let (m, load_v4, load_u64, load_u16x4) = build();
    let (_, bplan) = BarrierPlan::plan(&m).unwrap();
    assert_eq!(bplan.broadcast_loads(&m), FxSet::from_iter([load_v4, load_u64, load_u16x4]));
    assert_eq!(broadcast_bytes(&m, &bplan), Some(16 + 8 + 8));

    for (width, pair_lanes) in [(Width::W64, false), (Width::W32, false), (Width::W32, true)] {
        let (m, _, _, _) = build();
        let mut target = caps(width, true);
        target.zero_init_workgroup_memory = true;
        let mut opts = options(target);
        opts.pair_lanes = pair_lanes;
        let route = Wave.lower(on_records(m), opts).unwrap_or_else(|e| panic!("{width:?} pair={pair_lanes}: {e:?}"));
        let plan = WavePlan::seal(route);
        plan.host().verify().unwrap();
        assert_eq!(plan.schedule().broadcast_loads.len(), 3, "{width:?} pair={pair_lanes}");
        let mut store_tys: Vec<Ty> = plan
            .module()
            .values
            .iter()
            .filter_map(|v| match v.op {
                Op::Host(HostOp::LeaderBroadcastStore { value, .. }) => Some(plan.module().values[value.index()].ty),
                _ => None,
            })
            .collect();
        store_tys.sort_by_key(|t| (t.dwords().unwrap_or(0), matches!(t, Ty::V(Scalar::U16, _))));
        assert_eq!(
            store_tys,
            vec![Ty::U64, Ty::V(Scalar::U16, 4), Ty::V(Scalar::U32, 4)],
            "{width:?} pair={pair_lanes}"
        );
        let out = plan
            .emit(&crate::v2::emit_spirv::Emitter)
            .unwrap_or_else(|e| panic!("{width:?} pair={pair_lanes}: {e:?}"));
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&out.view().words, "vulkan1.3")
                .unwrap_or_else(|e| panic!("{width:?} pair={pair_lanes}: {e}"));
        }
        verify_wide_broadcast_spirv_roundtrip(&out.view().words, pair_lanes, &format!("{width:?} pair={pair_lanes}"));
    }
}

/// The dword of its view the store through access chain `pointer` writes for invocation `lane` of the first subgroup, in group 0; a view starts at
/// byte 0 of its descriptor, so every word read from memory is 0.
fn stored_dword(insts: &[(u16, Vec<u32>)], pointer: u32, lane: u32) -> u32 {
    mod op {
        pub const CONSTANT: u16 = 43;
        pub const CONSTANT_NULL: u16 = 46;
        pub const VARIABLE: u16 = 59;
        pub const LOAD: u16 = 61;
        pub const ACCESS_CHAIN: u16 = 65;
        pub const DECORATE: u16 = 71;
        pub const COMPOSITE_CONSTRUCT: u16 = 80;
        pub const COMPOSITE_EXTRACT: u16 = 81;
        pub const COPY_OBJECT: u16 = 83;
        pub const CONVERT_U_TO_PTR: u16 = 120;
        pub const BITCAST: u16 = 124;
        pub const I_ADD: u16 = 128;
        pub const I_MUL: u16 = 132;
        pub const U_DIV: u16 = 134;
        pub const U_MOD: u16 = 137;
        pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
        pub const SHIFT_LEFT_LOGICAL: u16 = 196;
        pub const BITWISE_OR: u16 = 197;
        pub const BITWISE_AND: u16 = 199;
        pub const PHI: u16 = 245;
        /// Those with a type and a result in front, among which a value is looked for.
        pub const VALUES: std::ops::RangeInclusive<u16> = CONSTANT..=PHI;
    }
    let def = |id: u32| {
        let holds = |o: u16| op::VALUES.contains(&o) && !matches!(o, 54 | 56 | 62 | 63 | 71 | 72 | 224 | 225);
        insts.iter().find(|(o, a)| holds(*o) && a.get(1) == Some(&id)).unwrap_or_else(|| panic!("%{id} is not defined"))
    };
    fn word<'i>(def: &impl Fn(u32) -> &'i (u16, Vec<u32>), insts: &[(u16, Vec<u32>)], id: u32, lane: u32) -> u32 {
        let (o, a) = def(id);
        let of = |k: usize| word(def, insts, a[k], lane);
        match *o {
            op::CONSTANT => a[2],
            op::CONSTANT_NULL => 0,
            op::I_ADD => of(2).wrapping_add(of(3)),
            op::I_MUL => of(2).wrapping_mul(of(3)),
            op::U_DIV => of(2) / of(3),
            op::U_MOD => of(2) % of(3),
            op::SHIFT_LEFT_LOGICAL => of(2) << of(3),
            op::SHIFT_RIGHT_LOGICAL => of(2) >> of(3),
            op::BITWISE_AND => of(2) & of(3),
            op::BITWISE_OR => of(2) | of(3),
            op::BITCAST | op::COPY_OBJECT => of(2),
            op::COMPOSITE_EXTRACT => match def(a[2]) {
                (op::COMPOSITE_CONSTRUCT, parts) => word(def, insts, parts[2 + a[3] as usize], lane),
                _ if a[3] == 0 => of(2),
                _ => 0,
            },
            op::LOAD => {
                let (mut from, mut first) = (a[2], true);
                while let (op::ACCESS_CHAIN, chain) = def(from) {
                    first = def(chain[2]).0 == op::VARIABLE && word(def, insts, chain[3], lane) == 0;
                    from = chain[2];
                }
                if matches!(def(from).0, op::CONVERT_U_TO_PTR) {
                    return 0;
                }
                // LocalInvocationId, LocalInvocationIndex and SubgroupLocalInvocationId.
                let numbers = insts.iter().any(|(o, d)| *o == op::DECORATE && d[0] == from && d[1] == 11 && matches!(d[2], 27 | 29 | 41));
                if numbers && first { lane } else { 0 }
            }
            other => panic!("opcode {other} in the index of a store"),
        }
    }
    let (op::ACCESS_CHAIN, chain) = def(pointer) else { panic!("a store through no access chain") };
    word(&def, insts, chain[chain.len() - 1], lane)
}

/// Evaluates the emitted SPIR-V `Workgroup` broadcast store -> load -> unpack dataflow on distinct
/// non-symmetric inputs for `V(U32, 4)`, `U64` (lo + hi words), and `V(U16, 4)` so any dword swap,
/// component permutation, or zeroed upper 32 bits fails.
fn verify_wide_broadcast_spirv_roundtrip(words: &[u32], pair_lanes: bool, label: &str) {
    mod op {
        pub const TYPE_INT: u16 = 21;
        pub const TYPE_VECTOR: u16 = 23;
        pub const TYPE_ARRAY: u16 = 28;
        pub const TYPE_POINTER: u16 = 32;
        pub const CONSTANT: u16 = 43;
        pub const VARIABLE: u16 = 59;
        pub const LOAD: u16 = 61;
        pub const STORE: u16 = 62;
        pub const ACCESS_CHAIN: u16 = 65;
        pub const IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
        pub const VECTOR_SHUFFLE: u16 = 79;
        pub const COMPOSITE_CONSTRUCT: u16 = 80;
        pub const COMPOSITE_EXTRACT: u16 = 81;
        pub const U_CONVERT: u16 = 113;
        pub const BITCAST: u16 = 124;
        pub const I_ADD: u16 = 128;
        pub const SELECT: u16 = 169;
        pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
        pub const SHIFT_LEFT_LOGICAL: u16 = 196;
        pub const BITWISE_OR: u16 = 197;
        pub const BITWISE_AND: u16 = 199;
        pub const PHI: u16 = 245;
    }
    mod storage {
        pub const WORKGROUP: u32 = 4;
    }
    use std::collections::HashMap;

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Val {
        U32(u32),
        U16(u16),
        U64(u64),
        Vec(Vec<Val>),
    }

    let mut ty_int: HashMap<u32, u32> = HashMap::new();
    let mut ty_vec: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut ty_arr: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut ty_ptr: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut const_u32: HashMap<u32, u32> = HashMap::new();
    let mut const_u64: HashMap<u32, u64> = HashMap::new();
    let mut wg_vars: HashMap<u32, u32> = HashMap::new();
    let mut insts: Vec<(u16, Vec<u32>)> = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        let opcode = (words[i] & 0xffff) as u16;
        let ops = words[i + 1..i + len].to_vec();
        match opcode {
            op::TYPE_INT => { ty_int.insert(ops[0], ops[1]); }
            op::TYPE_VECTOR => { ty_vec.insert(ops[0], (ops[1], ops[2])); }
            op::TYPE_ARRAY => { ty_arr.insert(ops[0], (ops[1], ops[2])); }
            op::TYPE_POINTER => { ty_ptr.insert(ops[0], (ops[1], ops[2])); }
            op::CONSTANT if ty_int.get(&ops[0]) == Some(&32) => { const_u32.insert(ops[1], ops[2]); }
            op::CONSTANT if ty_int.get(&ops[0]) == Some(&64) => {
                let lo = u64::from(ops[2]);
                let hi = u64::from(*ops.get(3).unwrap_or(&0));
                const_u64.insert(ops[1], (hi << 32) | lo);
            }
            op::VARIABLE if ops.len() >= 3 && ops[2] == storage::WORKGROUP => {
                if let Some(&(_, pointee)) = ty_ptr.get(&ops[0]) {
                    wg_vars.insert(ops[1], pointee);
                }
            }
            _ => {}
        }
        insts.push((opcode, ops));
        i += len;
    }

    // Find the 3 source values fed into the Workgroup broadcast stores (V(U32,4), U64, V(U16,4)).
    let mut def_op: HashMap<u32, (u16, Vec<u32>)> = HashMap::new();
    for (opcode, ops) in &insts {
        if matches!(
            *opcode,
            op::COMPOSITE_CONSTRUCT | op::COMPOSITE_EXTRACT | op::BITCAST | op::VECTOR_SHUFFLE
                | op::U_CONVERT | op::SHIFT_RIGHT_LOGICAL | op::SHIFT_LEFT_LOGICAL | op::BITWISE_OR
        ) {
            def_op.insert(ops[1], (*opcode, ops.clone()));
        }
    }
    let mut env: HashMap<u32, Val> = HashMap::new();
    for (&id, &v) in &const_u32 { env.insert(id, Val::U32(v)); }
    for (&id, &v) in &const_u64 { env.insert(id, Val::U64(v)); }
    fn seed_source(
        id: u32,
        depth: u8,
        packed16: bool,
        def_op: &HashMap<u32, (u16, Vec<u32>)>,
        insts: &[(u16, Vec<u32>)],
        ty_int: &HashMap<u32, u32>,
        ty_vec: &HashMap<u32, (u32, u32)>,
        env: &mut HashMap<u32, Val>,
    ) {
        if depth == 0 || env.contains_key(&id) {
            return;
        }
        if let Some((opcode, ops)) = def_op.get(&id) {
            match *opcode {
                op::COMPOSITE_EXTRACT | op::BITCAST | op::VECTOR_SHUFFLE | op::U_CONVERT | op::SHIFT_RIGHT_LOGICAL | op::SHIFT_LEFT_LOGICAL => {
                    seed_source(ops[2], depth - 1, packed16, def_op, insts, ty_int, ty_vec, env);
                    return;
                }
                op::BITWISE_OR => {
                    seed_source(ops[2], depth - 1, true, def_op, insts, ty_int, ty_vec, env);
                    seed_source(ops[3], depth - 1, true, def_op, insts, ty_int, ty_vec, env);
                    return;
                }
                _ => {}
            }
        }
        let ty = insts.iter().find_map(|(oc, ops)| {
            if matches!(*oc, op::LOAD | op::PHI | op::SELECT | op::COMPOSITE_CONSTRUCT | op::BITCAST | op::VECTOR_SHUFFLE)
                && ops.get(1) == Some(&id)
            {
                Some(ops[0])
            } else {
                None
            }
        });
        if let Some(ty) = ty {
            if ty_vec.get(&ty).is_some_and(|&(et, n)| ty_int.get(&et) == Some(&32) && n == 4) {
                let vals = if packed16 {
                    vec![Val::U32(0x1111), Val::U32(0x2222), Val::U32(0x3333), Val::U32(0x4444)]
                } else {
                    vec![Val::U32(0x1122_3344), Val::U32(0x5566_7788), Val::U32(0x99AA_BBCC), Val::U32(0xDDEE_FF00)]
                };
                env.insert(id, Val::Vec(vals));
            } else if ty_int.get(&ty) == Some(&64) {
                env.insert(id, Val::U64(0xFEDC_BA98_7654_3210));
            } else if ty_vec.get(&ty).is_some_and(|&(et, n)| ty_int.get(&et) == Some(&16) && n == 4) {
                env.insert(id, Val::Vec(vec![
                    Val::U16(0x1111), Val::U16(0x2222), Val::U16(0x3333), Val::U16(0x4444),
                ]));
            }
        }
    }
    for (opcode, ops) in &insts {
        if *opcode == op::STORE && wg_vars.contains_key(&ops[0]) {
            if let Some((op::COMPOSITE_CONSTRUCT, cc_ops)) = def_op.get(&ops[1]) {
                for &word_id in &cc_ops[2..] {
                    seed_source(word_id, 8, false, &def_op, &insts, &ty_int, &ty_vec, &mut env);
                }
            } else {
                seed_source(ops[1], 8, false, &def_op, &insts, &ty_int, &ty_vec, &mut env);
            }
        }
    }
    let mut wg_mem: HashMap<u32, Val> = HashMap::new();
    let mut out_stores: Vec<(u32, u32)> = Vec::new();
    let mut out_seq: Vec<u32> = Vec::new();
    let mut observed_v4_list: Vec<Val> = Vec::new();
    let mut observed_u64 = None;
    let mut observed_u16x4 = None;

    for (opcode, ops) in &insts {
        match *opcode {
            op::I_ADD => {
                let (res, a, b) = (ops[1], ops[2], ops[3]);
                match (env.get(&a), env.get(&b)) {
                    (Some(Val::U32(x)), Some(Val::U32(y))) => { env.insert(res, Val::U32(x.wrapping_add(*y))); }
                    (Some(Val::U64(x)), Some(Val::U64(y))) => { env.insert(res, Val::U64(x.wrapping_add(*y))); }
                    (None, Some(v @ (Val::U32(_) | Val::U64(_)))) | (Some(v @ (Val::U32(_) | Val::U64(_))), None) => {
                        env.insert(res, v.clone());
                    }
                    _ => {}
                }
            }
            op::SELECT => {
                let (res, yes, no) = (ops[1], ops[3], ops[4]);
                if let Some(v) = env.get(&yes).or_else(|| env.get(&no)).cloned() {
                    env.insert(res, v);
                }
            }
            op::LOAD => {
                let (res, ptr) = (ops[1], ops[2]);
                if let Some(v) = wg_mem.get(&ptr).cloned() {
                    env.insert(res, v);
                }
            }
            op::STORE => {
                let (ptr, val) = (ops[0], ops[1]);
                if wg_vars.contains_key(&ptr) {
                    if let Some(v) = env.get(&val).cloned() {
                        wg_mem.insert(ptr, v);
                    }
                } else if !wg_mem.is_empty()
                    && let Some(Val::U32(word)) = env.get(&val)
                {
                    out_seq.push(*word);
                    out_stores.push((ptr, *word));
                }
            }
            op::COMPOSITE_CONSTRUCT => {
                let (ty, res) = (ops[0], ops[1]);
                if ops[2..].iter().all(|id| env.contains_key(id)) {
                    let elems: Vec<Val> = ops[2..].iter().map(|id| env[id].clone()).collect();
                    let val = Val::Vec(elems);
                    if ty_vec.get(&ty).is_some_and(|&(et, n)| ty_int.get(&et) == Some(&32) && n == 4) && !wg_mem.is_empty() {
                        observed_v4_list.push(val.clone());
                    } else if ty_vec.get(&ty).is_some_and(|&(et, n)| ty_int.get(&et) == Some(&16) && n == 4) && !wg_mem.is_empty() {
                        observed_u16x4 = Some(val.clone());
                    }
                    env.insert(res, val);
                }
            }
            op::COMPOSITE_EXTRACT => {
                let (res, comp, idx) = (ops[1], ops[2], ops[3] as usize);
                if let Some(Val::Vec(v)) = env.get(&comp)
                    && let Some(e) = v.get(idx).cloned()
                {
                    env.insert(res, e);
                }
            }
            op::BITCAST => {
                let (ty, res, src) = (ops[0], ops[1], ops[2]);
                let out = match env.get(&src) {
                    Some(Val::U64(x)) if ty_vec.get(&ty).is_some_and(|&(et, n)| ty_int.get(&et) == Some(&32) && n == 2) => {
                        Some(Val::Vec(vec![Val::U32(*x as u32), Val::U32((*x >> 32) as u32)]))
                    }
                    Some(Val::Vec(v)) if v.len() == 2 && ty_int.get(&ty) == Some(&64) => {
                        if let (Val::U32(lo), Val::U32(hi)) = (&v[0], &v[1]) {
                            let val = Val::U64((u64::from(*hi) << 32) | u64::from(*lo));
                            if !wg_mem.is_empty() {
                                observed_u64 = Some(val.clone());
                            }
                            Some(val)
                        } else { None }
                    }
                    Some(Val::Vec(v)) if v.len() == 2 && ty_int.get(&ty) == Some(&32) => {
                        if let (Val::U16(lo), Val::U16(hi)) = (&v[0], &v[1]) {
                            Some(Val::U32((u32::from(*hi) << 16) | u32::from(*lo)))
                        } else { None }
                    }
                    Some(Val::U32(x)) if ty_vec.get(&ty).is_some_and(|&(et, n)| ty_int.get(&et) == Some(&16) && n == 2) => {
                        Some(Val::Vec(vec![Val::U16(*x as u16), Val::U16((*x >> 16) as u16)]))
                    }
                    _ => None,
                };
                if let Some(v) = out {
                    env.insert(res, v);
                }
            }
            op::VECTOR_SHUFFLE => {
                let (ty, res, v1, v2) = (ops[0], ops[1], ops[2], ops[3]);
                if let (Some(Val::Vec(a)), Some(Val::Vec(b))) = (env.get(&v1), env.get(&v2)) {
                    let mut out = Vec::with_capacity(ops.len() - 4);
                    for &idx in &ops[4..] {
                        let i = idx as usize;
                        if i < a.len() { out.push(a[i].clone()); } else { out.push(b[i - a.len()].clone()); }
                    }
                    let val = Val::Vec(out);
                    if ty_vec.get(&ty).is_some_and(|&(et, n)| ty_int.get(&et) == Some(&16) && n == 4) && !wg_mem.is_empty() {
                        observed_u16x4 = Some(val.clone());
                    }
                    env.insert(res, val);
                }
            }
            op::U_CONVERT => {
                let (ty, res, src) = (ops[0], ops[1], ops[2]);
                let out = match (env.get(&src), ty_int.get(&ty)) {
                    (Some(Val::U64(x)), Some(&32)) => Some(Val::U32(*x as u32)),
                    (Some(Val::U32(x)), Some(&64)) => Some(Val::U64(u64::from(*x))),
                    (Some(Val::U16(x)), Some(&32)) => Some(Val::U32(u32::from(*x))),
                    (Some(Val::U32(x)), Some(&16)) => Some(Val::U16(*x as u16)),
                    _ => None,
                };
                if let Some(v) = out { env.insert(res, v); }
            }
            op::SHIFT_RIGHT_LOGICAL => {
                let (res, a, b) = (ops[1], ops[2], ops[3]);
                match (env.get(&a), env.get(&b)) {
                    (Some(Val::U64(x)), Some(Val::U32(s))) => { env.insert(res, Val::U64(x.wrapping_shr(*s))); }
                    (Some(Val::U64(x)), Some(Val::U64(s))) => { env.insert(res, Val::U64(x.wrapping_shr(*s as u32))); }
                    (Some(Val::U32(x)), Some(Val::U32(s))) => { env.insert(res, Val::U32(x.wrapping_shr(*s))); }
                    _ => {}
                }
            }
            op::SHIFT_LEFT_LOGICAL => {
                let (res, a, b) = (ops[1], ops[2], ops[3]);
                match (env.get(&a), env.get(&b)) {
                    (Some(Val::U64(x)), Some(Val::U32(s))) => { env.insert(res, Val::U64(x.wrapping_shl(*s))); }
                    (Some(Val::U64(x)), Some(Val::U64(s))) => { env.insert(res, Val::U64(x.wrapping_shl(*s as u32))); }
                    (Some(Val::U32(x)), Some(Val::U32(s))) => { env.insert(res, Val::U32(x.wrapping_shl(*s))); }
                    _ => {}
                }
            }
            op::BITWISE_AND => {
                let (res, a, b) = (ops[1], ops[2], ops[3]);
                if let (Some(Val::U32(x)), Some(Val::U32(y))) = (env.get(&a), env.get(&b)) {
                    env.insert(res, Val::U32(*x & *y));
                }
            }
            op::BITWISE_OR => {
                let (res, a, b) = (ops[1], ops[2], ops[3]);
                match (env.get(&a), env.get(&b)) {
                    (Some(Val::U64(x)), Some(Val::U64(y))) => {
                        let v = Val::U64(*x | *y);
                        if !wg_mem.is_empty() { observed_u64 = Some(v.clone()); }
                        env.insert(res, v);
                    }
                    (Some(Val::U32(x)), Some(Val::U32(y))) => { env.insert(res, Val::U32(*x | *y)); }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    assert_eq!(wg_mem.len(), 3, "{label}: all 3 wide broadcast Workgroup slots must be written");
    let want_v4 = Val::Vec(vec![Val::U32(0x1122_3344), Val::U32(0x5566_7788), Val::U32(0x99AA_BBCC), Val::U32(0xDDEE_FF00)]);
    let want_u16_as_u32 = Val::Vec(vec![Val::U32(0x1111), Val::U32(0x2222), Val::U32(0x3333), Val::U32(0x4444)]);
    let want_u16 = Val::Vec(vec![Val::U16(0x1111), Val::U16(0x2222), Val::U16(0x3333), Val::U16(0x4444)]);
    assert!(observed_v4_list.contains(&want_v4), "{label}: V(U32,4) missing ordered result, got {observed_v4_list:?}");
    assert_eq!(observed_u64, Some(Val::U64(0xFEDC_BA98_7654_3210)), "{label}: U64 lo+hi");
    assert!(
        observed_u16x4.as_ref() == Some(&want_u16) || observed_v4_list.contains(&want_u16_as_u32),
        "{label}: V(U16,4) missing ordered result, got u16={observed_u16x4:?} v4={observed_v4_list:?}"
    );
    let want_out = [
        0x1122_3344u32, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00,
        0x7654_3210, 0xFEDC_BA98,
        0x2222_1111, 0x4444_3333,
    ];
    let want_seq: Vec<u32> = if pair_lanes {
        want_out.iter().flat_map(|&w| [w, w]).collect()
    } else {
        want_out.to_vec()
    };
    assert_eq!(
        out_seq, want_seq,
        "{label}: output buffer stores must carry ordered V(U32,4), U64 lo+hi, and V(U16,4) words"
    );
    for lane in [0u32, 1] {
        let mut got: Vec<(u32, u32)> = out_stores.iter().map(|&(ptr, word)| (stored_dword(&insts, ptr, lane), word)).collect();
        got.sort_unstable();
        let halves = if pair_lanes { vec![lane, lane + 32] } else { vec![lane] };
        let want: Vec<(u32, u32)> = halves.iter().flat_map(|half| (0u32..).zip(want_out).map(move |(k, word)| (8 * half + k, word))).collect();
        assert_eq!(got, want, "{label}: (output buffer dword, word) of invocation {lane}");
    }
    let _ = &ty_arr;
}

#[test]
fn f533_wide_broadcast_stays_refused_after_aliasing_write_across_lds_barrier_or_loop_back_edge() {
    use crate::v2::contracts::Phase;

    for ty in [Ty::V(Scalar::U32, 2), Ty::V(Scalar::U32, 4), Ty::V(Scalar::U16, 4), Ty::U64] {
        let extract_word0 = |b: &mut Build, blk: usize, loaded: ValueId| -> ValueId {
            match ty {
                Ty::V(Scalar::U16, _) => {
                    let h0 = b.value(blk, Ty::U16, Op::Extract { value: loaded, index: 0 });
                    let h1 = b.value(blk, Ty::U16, Op::Extract { value: loaded, index: 1 });
                    let p = b.value(blk, Ty::V(Scalar::U16, 2), Op::Compose(vec![h0, h1]));
                    b.value(blk, Ty::U32, Op::Bitcast(p))
                }
                _ => b.value(blk, Ty::U32, Op::Extract { value: loaded, index: 0 }),
            }
        };
        // Aliasing UAV write separated from the wide SRV load only by an LDS/workgroup barrier.
        {
            let mut b = Build::cs(Width::W64, [128, 1, 1]);
            let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            let srv = table_with_kind(&mut b, 1, ResourceType::Srv, DescKind::Buffer);
            let uav = table_with_kind(&mut b, 2, ResourceType::Uav, DescKind::Buffer);
            store_at(&mut b, 0, uav, lane);
            b.effect(0, barrier);
            let load = b.effect(0, |a| typed_buffer_load(a, srv, zero, ValueId(0), false, ty));
            let loaded = b.value(0, ty, Op::Loaded(EffectId(load)));
            let word0 = extract_word0(&mut b, 0, loaded);
            let eq = b.value(0, Ty::BOOL, cmp_eq(word0, zero));
            let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
            let masked = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
            let cond = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[masked])));
            let then = b.block();
            let join = b.block();
            b.branch(0, cond, then, join);
            b.effect_phi(then);
            b.effect(then, barrier);
            b.jump(then, join);
            b.effect_phi(join);
            b.close_effect_phis();
            b.m.verify().unwrap();

            let at = positions(&b.m);
            let u = Uniformity::analyze(&b.m);
            assert!(aliasing_write_before(&b.m, &at, load), "{ty:?} lds-barrier");
            assert!(!broadcast_load(&b.m, &at, &u, load), "{ty:?} lds-barrier");
            let Err(V2Error::Refused(r)) = BarrierPlan::plan(&b.m) else {
                panic!("{ty:?} lds-barrier: must remain refused");
            };
            assert_eq!((r.phase, r.obligation), (Phase::Wave, NON_UNIFORM_CONTROL), "{ty:?} lds-barrier");
            assert!(BarrierPlan::certify_with(&b.m, &u, &[load]).is_err(), "{ty:?} lds-barrier");
        }

        // Aliasing UAV write after the wide SRV load in a uniform loop reaches it on the back edge.
        {
            let mut b = Build::cs(Width::W64, [128, 1, 1]);
            let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            let one = b.value(0, Ty::U32, Op::Bits(1));
            let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
            let srv = table_with_kind(&mut b, 1, ResourceType::Srv, DescKind::Buffer);
            let uav = table_with_kind(&mut b, 2, ResourceType::Uav, DescKind::Buffer);
            let header = b.block();
            let then = b.block();
            let join = b.block();
            let exit = b.block();
            b.jump(0, header);
            b.effect_phi(header);
            let iv = b.phi(header, Ty::U32);
            let load = b.effect(header, |a| typed_buffer_load(a, srv, zero, ValueId(0), false, ty));
            let loaded = b.value(header, ty, Op::Loaded(EffectId(load)));
            let word0 = extract_word0(&mut b, header, loaded);
            let eq = b.value(header, Ty::BOOL, cmp_eq(word0, zero));
            let ballot = b.value(header, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
            let masked = b.value(header, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
            let cond = b.value(header, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[masked])));
            b.branch(header, cond, then, join);
            b.effect_phi(then);
            b.effect(then, barrier);
            b.jump(then, join);
            b.effect_phi(join);
            store_at(&mut b, join, uav, lane);
            let next = b.value(join, Ty::U32, Op::Int(IntOp::Add, args(&[iv, one])));
            let more = b.value(join, Ty::BOOL, cmp_lt(next, user));
            b.branch(join, more, header, exit);
            b.set_phi(iv, vec![(edge_id(0, 0), zero), (edge_id(join, 0), next)]);
            b.effect_phi(exit);
            b.close_effect_phis();
            b.m.verify().unwrap();

            let at = positions(&b.m);
            let u = Uniformity::analyze(&b.m);
            assert!(aliasing_write_before(&b.m, &at, load), "{ty:?} loop-back-edge");
            assert!(!broadcast_load(&b.m, &at, &u, load), "{ty:?} loop-back-edge");
            let Err(V2Error::Refused(r)) = BarrierPlan::plan(&b.m) else {
                panic!("{ty:?} loop-back-edge: must remain refused");
            };
            assert_eq!((r.phase, r.obligation), (Phase::Wave, NON_UNIFORM_CONTROL), "{ty:?} loop-back-edge");
            assert!(BarrierPlan::certify_with(&b.m, &u, &[load]).is_err(), "{ty:?} loop-back-edge");
        }
    }
}

#[test]
fn native_route_enforces_shared_memory_budget_for_guest_lds_plus_broadcast_slots() {
    use crate::v2::cfg::{BlockId, StructuredNode};
    use crate::v2::contracts::{ComputeLimits, Phase, WaveLowering, WaveModel, WavePlan};
    use crate::v2::wave::Wave;

    let build = |lds_bytes: u32| {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        b.m.lds_bytes = lds_bytes;
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let cbv = table_with_kind(&mut b, 1, ResourceType::Cbv, DescKind::Buffer);
        let uav = table_with_kind(&mut b, 2, ResourceType::Uav, DescKind::Buffer);
        b.effect(0, |a| lds_store(a, zero, zero));
        let load = b.effect(0, |a| typed_buffer_load(a, cbv, zero, ValueId(0), true, Ty::V(Scalar::U32, 4)));
        let v4 = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(load)));
        let c0 = b.value(0, Ty::U32, Op::Extract { value: v4, index: 0 });
        let c3 = b.value(0, Ty::U32, Op::Extract { value: v4, index: 3 });
        let mix = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[c0, c3])));
        let eq = b.value(0, Ty::BOOL, cmp_eq(mix, zero));
        let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
        let masked = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), ballot])));
        let cond = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[masked])));
        let then = b.block();
        let join = b.block();
        b.branch(0, cond, then, join);
        b.effect_phi(then);
        b.effect(then, barrier);
        b.jump(then, join);
        b.effect_phi(join);
        let out_val = b.value(join, Ty::U32, Op::Int(IntOp::Xor, args(&[mix, lane])));
        store_at(&mut b, join, uav, out_val);
        b.close_effect_phis();
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(then))],
                no: Vec::new(),
                merge: BlockId(join),
            },
            StructuredNode::Return(BlockId(join)),
        ];
        b.m.verify().unwrap();
        b.m
    };

    let mut target = caps(Width::W64, true);
    target.zero_init_workgroup_memory = true;
    target.compute = ComputeLimits::device(true, ComputeLimits::CORE_SHARED_BYTES);

    // Exact boundary: guest_lds (16368) + broadcast_lds (16) == stage_shared_bytes (16384).
    let exact = build(ComputeLimits::CORE_SHARED_BYTES - 16);
    let plan = WavePlan::seal(Wave.lower(on_records(exact), options(target)).unwrap());
    assert_eq!(plan.model(), WaveModel::Native(Width::W64));
    assert!(plan.route().exchange.is_none());
    let out = plan.emit(&crate::v2::emit_spirv::Emitter).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&out.view().words, "vulkan1.3").unwrap();
    }

    // Over budget by 4 bytes: guest_lds (16372) + broadcast_lds (16) == 16388 > 16384.
    let over = build(ComputeLimits::CORE_SHARED_BYTES - 12);
    let Err(V2Error::Refused(r)) = Wave.lower(on_records(over), options(target)) else {
        panic!("Native route with guest_lds + broadcast_lds > stage_shared_bytes must refuse");
    };
    assert_eq!((r.phase, r.obligation), (Phase::Wave, "workgroup shared memory exceeds limit"));

    // LDS-only Native route (zero broadcast, zero mesh_frame): exact 16 KiB passes, 16,896 B refuses.
    let build_lds_only = |lds_bytes: u32| {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        b.m.lds_bytes = lds_bytes;
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let uav = table_with_kind(&mut b, 2, ResourceType::Uav, DescKind::Buffer);
        b.effect(0, |a| lds_store(a, zero, zero));
        let load = b.effect(0, |a| lds_load(a, zero));
        let val = b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
        store_at(&mut b, 0, uav, val);
        b.close_effect_phis();
        b.m.verify().unwrap();
        b.m
    };
    let lds_exact = build_lds_only(ComputeLimits::CORE_SHARED_BYTES);
    let lds_plan = WavePlan::seal(Wave.lower(on_records(lds_exact), options(target)).unwrap());
    assert_eq!(lds_plan.model(), WaveModel::Native(Width::W64));
    assert!(lds_plan.route().exchange.is_none());
    let lds_over = build_lds_only(ComputeLimits::CORE_SHARED_BYTES + 512);
    let Err(V2Error::Refused(r)) = Wave.lower(on_records(lds_over), options(target)) else {
        panic!("Native route with guest_lds alone > stage_shared_bytes must refuse");
    };
    assert_eq!((r.phase, r.obligation), (Phase::Wave, "workgroup shared memory exceeds limit"));
}
