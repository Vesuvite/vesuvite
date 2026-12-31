use super::*;

#[test]
fn irreducible_cfg_lifts_with_an_entry_dispatch() {
    let s = lift(&cs(false, &[sopp(5, 1), NOP, sopp(4, -2), END])).unwrap();
    assert!(
        s.module
            .regions
            .iter()
            .any(|n| matches!(n, StructuredNode::Loop { .. }))
    );
    sealed(s).verify().unwrap();
}

// Evaluate the actual SSA branch conditions on each path and compare with the decoded guest CFG.

/// Lift, seal and verify, then the full v2 pipeline through emission and spirv-val, at both
/// widths; returns the layout's flag dispatch blocks.
fn structures_end_to_end(words: &[u32]) -> usize {
    let mut dispatch = Vec::new();
    for w64 in [false, true] {
        let n = cs(w64, words);
        let code = gfx10::decode(&n.code).unwrap();
        let (guest, _, _) = Lifter::blank(&n, &code).unwrap().guest_blocks().unwrap();
        let l = Lifter::new(&n, &code).unwrap();
        check_dispatch_routes(&l, &guest);
        dispatch.push(
            l.layout
                .blocks
                .iter()
                .filter(|b| matches!(b.kind, Kind::Dispatch(_)))
                .count(),
        );
        let s = lift(&n).unwrap_or_else(|e| panic!("w64={w64} {e:?}"));
        sealed(s).verify().unwrap();
        let o = options();
        super::super::super::driver::compile(&LiftInput {
            container: &[],
            native: &n,
            instructions: &code,
            options: &o,
        })
        .unwrap_or_else(|e| panic!("w64={w64} {e:?}"));
    }
    assert_eq!(dispatch[0], dispatch[1]);
    dispatch[0]
}

const CMP_EQ: u32 = 6;
const CMP_LG: u32 = 7;
const ADD_I32: u32 = 2;
const MOV: u32 = 3;

#[test]
fn two_exit_loop_with_live_counter_end_to_end() {
    let d = structures_end_to_end(&[
        sop1(MOV, 2, 128),
        sop2(ADD_I32, 2, 2, 129),
        sopc(CMP_EQ, 2, 3),
        sopp(5, 3),
        sopc(CMP_LG, 2, 4),
        sopp(5, -5),
        sopp(2, 2),
        sop1(MOV, 5, 2),
        sopp(2, 1),
        sop1(MOV, 5, 129),
        END,
    ]);
    assert_eq!(d, 2);
}

#[test]
fn three_exit_loop_end_to_end() {
    let d = structures_end_to_end(&[
        sop1(MOV, 2, 128),
        sop2(ADD_I32, 2, 2, 129),
        sopc(CMP_EQ, 2, 3),
        sopp(5, 5),
        sopc(CMP_EQ, 2, 4),
        sopp(5, 5),
        sopc(CMP_LG, 2, 6),
        sopp(5, -7),
        sopp(2, 4),
        sop1(MOV, 5, 2),
        sopp(2, 3),
        sop1(MOV, 5, 129),
        sopp(2, 1),
        sop1(MOV, 5, 130),
        END,
    ]);
    assert_eq!(d, 3);
}

#[test]
fn irreducible_two_entry_loop_end_to_end() {
    let d = structures_end_to_end(&[
        sopc(CMP_EQ, 2, 3),
        sopp(5, 2),
        sop2(ADD_I32, 2, 2, 129),
        sopc(CMP_LG, 2, 4),
        sop2(ADD_I32, 3, 3, 129),
        sopc(CMP_LG, 3, 5),
        sopp(5, -5),
        END,
    ]);
    assert_eq!(d, 1);
}

#[test]
fn branch_into_the_sibling_arm_end_to_end() {
    let d = structures_end_to_end(&[
        sopc(CMP_EQ, 2, 3),
        sopp(5, 4),
        sopc(CMP_EQ, 2, 4),
        sopp(5, 3),
        sop1(MOV, 5, 129),
        sopp(2, 2),
        sop1(MOV, 5, 130),
        sop1(MOV, 6, 131),
        sop1(MOV, 7, 5),
        END,
    ]);
    assert_eq!(d, 1);
}

#[test]
fn early_return_inside_an_if_end_to_end() {
    let d = structures_end_to_end(&[
        sopc(CMP_EQ, 2, 3),
        sopp(4, 3),
        sopc(CMP_EQ, 2, 4),
        sopp(5, 4),
        sop1(MOV, 5, 129),
        sop1(MOV, 6, 129),
        sop1(MOV, 7, 5),
        END,
        END,
    ]);
    assert_eq!(d, 0);
}

#[test]
fn exit_out_of_two_loops_end_to_end() {
    let d = structures_end_to_end(&[
        sop1(MOV, 2, 128),
        sop2(ADD_I32, 2, 2, 129),
        sop2(ADD_I32, 3, 3, 129),
        sopc(CMP_EQ, 3, 4),
        sopp(5, 3),
        sopc(CMP_LG, 3, 5),
        sopp(5, -5),
        sopp(2, 2),
        sop1(MOV, 6, 3),
        END,
        sopc(CMP_LG, 2, 7),
        sopp(5, -11),
        sop1(MOV, 6, 2),
        END,
    ]);
    eprintln!("{d}");
}

#[test]
fn far_jump_forward_and_backward_resolve() {
    let forward = [
        sop1(0x1f, 0, 0),
        sop2(0, 0, 0, 255),
        20,
        sop2(4, 1, 1, 128),
        sop1(0x20, 0, 0),
        0xDEAD_BEEF,
        END,
    ];
    let s = lift(&cs(false, &forward)).unwrap();
    let offsets: Vec<usize> = s.sites.iter().map(|x| x.offset).collect();
    assert_eq!(offsets, [4, 12], "the PC arithmetic lifts as data");
    assert!(matches!(
        s.module.regions[..],
        [StructuredNode::Block(_), StructuredNode::Return(_)]
    ));
    sealed(s);
    let mut read_pc = forward.to_vec();
    read_pc.pop();
    read_pc.extend([vop1(1, 0, 0), END]);
    let s = lift(&cs(false, &read_pc)).unwrap();
    let pcs: Vec<&Op> = (s.module.values.iter())
        .map(|v| &v.op)
        .filter(|op| matches!(op, Op::Sys(SysValue::Pc(_))))
        .collect();
    assert_eq!(pcs, [&Op::Sys(SysValue::Pc(4))], "the jump's PC is a value, not a poison");
    sealed(s);
    let backward = [
        sopc(6, 2, 3),
        sopp(5, 6),
        sop1(0x1f, 0, 0),
        sop2(0, 0, 0, 255),
        (-12i32) as u32,
        sop2(4, 1, 1, 193),
        sop1(0x20, 0, 0),
        0xDEAD_BEEF,
        END,
    ];
    let s = lift(&cs(false, &backward)).unwrap();
    assert!(
        s.module
            .regions
            .iter()
            .any(|n| matches!(n, StructuredNode::Loop { .. }))
    );
    sealed(s);
}

#[test]
fn non_far_setpc_refuses_with_offset() {
    let r = refusal(lift(&cs(false, &[NOP, sop1(0x20, 0, 0)])));
    assert_eq!(
        (r.offset, r.obligation),
        (Some(4), "s_setpc_b64 without a far-jump target")
    );
}

#[test]
fn s_call_b64_refuses() {
    let r = refusal(lift(&cs(false, &[sopk(0x16, 0, 0), END])));
    assert_eq!((r.offset, r.obligation), (Some(0), "s_call_b64"));
}

#[test]
fn fetch_swappc_accepts_only_v1_shape() {
    let input = vec![VsInput {
        usage: Usage::Generic,
        row: 0,
        mask: 0b0101,
        vgpr: 4,
    }];
    let vs =
        |fetch: Option<u8>, inputs: &Vec<VsInput>, layout: Vec<RootParam>, words: &[u32]| {
            let io = StageIo::Vs {
                inputs: inputs.clone(),
                outputs: Vec::new(),
                fetch_sgpr: fetch,
            };
            let mut n = program(HwStage::Vs, true, io, words);
            n.layout = layout;
            n
        };
    let swap = |d: u32, s: u32| sop1(0x21, d, s);
    let s = lift(&vs(
        Some(4),
        &input,
        vec![],
        &[swap(4, 4), vop1(1, 0, V + 6), END],
    ))
    .unwrap();
    let fetch = site_at(&s, 0);
    assert_eq!(fetch.effects.len(), 1);
    let defs: Vec<_> = fetch.defs.iter().map(|d| (d.operand, d.owner)).collect();
    assert_eq!(
        defs,
        [(Operand::Dst(0), Owner::D), (Operand::Dst(1), Owner::D)]
    );
    let read = use_of(site_at(&s, 4), Operand::Src(0));
    assert_eq!(strip(&s, read), def_of(fetch, Operand::Dst(1)));
    sealed(s);
    let header = [
        0xd580_4acb,
        0x03ff_899a,
        0x4474_4604,
        0xd580_f1b9,
        0x03fe_0169,
        0x8d9d_5435,
    ];
    let with_header = |tail: &[u32]| [&header[..], tail].concat();
    let s = lift(&vs(
        Some(4),
        &input,
        vec![],
        &with_header(&[swap(4, 4), vop1(1, 0, V + 6), END]),
    ))
    .unwrap();
    let fetch = site_at(&s, 0x18);
    assert_eq!(fetch.effects.len(), 1);
    let read = use_of(site_at(&s, 0x1c), Operand::Src(0));
    assert_eq!(strip(&s, read), def_of(fetch, Operand::Dst(1)));
    sealed(s);
    let outside = "s_swappc_b64 outside the fetch prologue";
    let root = RootParam {
        root: RootType::Constants,
        table_offset_dwords: 0,
        sgprs: 2,
        base_register: 0,
        user_data: 4,
        slot: 0,
    };
    let mut ps_stage = vs(Some(4), &input, vec![], &[swap(4, 4), END]);
    ps_stage.stage = HwStage::Ps;
    for (n, at, why) in [
        (vs(None, &input, vec![], &[swap(4, 4), END]), 0, outside),
        (vs(Some(4), &input, vec![], &[swap(6, 6), END]), 0, outside),
        (vs(Some(4), &vec![], vec![], &[swap(4, 4), END]), 0, outside),
        (
            vs(Some(4), &input, vec![root], &[swap(4, 4), END]),
            0,
            outside,
        ),
        (
            vs(Some(4), &input, vec![], &[NOP, swap(4, 4), END]),
            4,
            outside,
        ),
        (
            vs(Some(4), &input, vec![], &with_header(&[swap(6, 6), END])),
            0x18,
            outside,
        ),
        (
            vs(
                Some(4),
                &input,
                vec![],
                &with_header(&[sop1(3, 6, 128), swap(4, 4), END]),
            ),
            0x1c,
            outside,
        ),
        (
            vs(
                Some(4),
                &input,
                vec![],
                &with_header(&[swap(4, 4), sop1(3, 6, 4), END]),
            ),
            0x1c,
            "read of the fetch return address",
        ),
        (
            vs(
                Some(4),
                &input,
                vec![],
                &with_header(&[swap(4, 4), sopp(4, -2), END]),
            ),
            0x18,
            outside,
        ),
        (ps_stage, 0, outside),
        (
            vs(Some(4), &input, vec![], &[swap(4, 4), sop1(3, 6, 4), END]),
            4,
            "read of the fetch return address",
        ),
    ] {
        let r = refusal(lift(&n));
        assert_eq!((r.offset, r.obligation), (Some(at), why));
    }
}

