use super::*;

#[test]
fn saveexec_restore_and_masked_write_track_exec_ssa() {
    let s = lift(&cs(
        true,
        &[
            vopc(0xc4, V, 1),
            sop1(0x24, 0, 106),
            vop1(1, 2, V + 3),
            sop2(0x11, 126, 126, 0),
            vop1(1, 4, V + 2),
            END,
        ],
    ))
    .unwrap();
    let vcc = def_of(site_at(&s, 0), Operand::Dst(0));
    let save = site_at(&s, 4);
    assert!(save.defs.iter().all(|d| d.owner == Owner::A));
    let exec = def_of(save, Operand::Implicit(Implicit::Exec));
    assert!(matches!(op(&s, exec), Op::Mask(MaskOp::And, _)));
    assert_eq!(arg(&s, exec, 0), vcc);
    assert!(matches!(op(&s, arg(&s, exec, 1)), Op::EntryExec));
    let scc = def_of(save, Operand::Implicit(Implicit::Scc));
    assert!(matches!(op(&s, scc), Op::Mask(MaskOp::Any, a) if a.as_slice() == [exec]));
    let mov = site_at(&s, 8);
    assert_eq!(mov.exec.0, exec);
    let (lane, yes, _) = lane_select(&s, mov).expect("old-value select");
    assert!(matches!(op(&s, lane), Op::Mask(MaskOp::LaneBit, a) if a.as_slice() == [exec]));
    assert_eq!(strip(&s, yes), def_of(mov, Operand::Dst(0)));
    let or = site_at(&s, 12);
    assert_eq!(
        (or.defs[0].owner, or.defs[0].class),
        (Owner::B, DefClass::Mask)
    );
    assert_eq!(use_of(or, Operand::Src(0)), exec);
    assert!(matches!(op(&s, use_of(or, Operand::Src(1))), Op::EntryExec));
    let after = site_at(&s, 16);
    assert!(matches!(
        op(&s, use_of(after, Operand::Src(0))),
        Op::Select { .. }
    ));
    assert_eq!(strip(&s, after.exec.0), def_of(or, Operand::Dst(0)));
    sealed(s);
}

#[test]
fn wrexec_writes_the_new_exec_to_its_destination() {
    let mut words = vec![vopc(0xc4, V, 1), sop1(0x3a, 2, 106)];
    words.extend(vop3(0x101, 0, [V + 1, V + 2, 2]));
    words.push(END);
    let s = lift(&cs(true, &words)).unwrap();
    let exec = def_of(site_at(&s, 4), Operand::Implicit(Implicit::Exec));
    assert!(matches!(op(&s, exec), Op::Mask(MaskOp::AndN2, _)));
    assert!(matches!(op(&s, arg(&s, exec, 1)), Op::EntryExec));
    assert_eq!(use_of(site_at(&s, 8), Operand::Src(2)), exec);
    sealed(s);
}

#[test]
fn wave64_b32_exec_ops_write_exec_lo_and_keep_exec_hi() {
    // s_and_saveexec_b32, s_or_saveexec_b32, s_andn2_wrexec_b32 into s0 from vcc_lo.
    for (opcode, mask) in [(0x3c, MaskOp::And), (0x3d, MaskOp::Or), (0x47, MaskOp::AndN2)] {
        let words = [vopc(0xc4, V, 1), sop1(opcode, 0, 106), vop1(1, 2, V + 3), END];
        let s = lift(&cs(true, &words)).unwrap_or_else(|e| panic!("{opcode:#x}: {e:?}"));
        let site = site_at(&s, 4);
        let exec = def_of(site, Operand::Implicit(Implicit::Exec));
        assert!(matches!(op(&s, exec), Op::Mask(m, _) if *m == mask), "{opcode:#x}");
        let scc = def_of(site, Operand::Implicit(Implicit::Scc));
        assert!(matches!(op(&s, scc), Op::Mask(MaskOp::Any, a) if a.as_slice() == [exec]));
        let merged = strip(&s, site_at(&s, 8).exec.0);
        assert_ne!(merged, exec, "{opcode:#x}: EXEC_HI must come from the old EXEC");
        assert!(matches!(op(&s, merged), Op::Mask(MaskOp::FromBits, _)), "{opcode:#x}");
        sealed(s);
    }
}

#[test]
fn wave32_b64_exec_ops_fold_the_upper_dword_into_scc() {
    // s[4:5] = {vcc_lo, 1}; s_and_saveexec_b64, s_or_saveexec_b64, s_andn2_wrexec_b64 into s[0:1] from it.
    for (opcode, mask, upper) in [(0x24, MaskOp::And, false), (0x25, MaskOp::Or, true), (0x3a, MaskOp::AndN2, true)] {
        let words = [vopc(0xc4, V, 1), sop1(0x3, 4, 106), sop1(0x3, 5, 129), sop1(opcode, 0, 4), vop1(1, 2, V + 3), END];
        let s = lift(&cs(false, &words)).unwrap_or_else(|e| panic!("{opcode:#x}: {e:?}"));
        let site = site_at(&s, 12);
        let exec = def_of(site, Operand::Implicit(Implicit::Exec));
        assert!(matches!(op(&s, exec), Op::Mask(m, _) if *m == mask), "{opcode:#x}");
        assert_eq!(strip(&s, site_at(&s, 16).exec.0), exec, "{opcode:#x}: Wave32 EXEC is the low dword");
        let scc = def_of(site, Operand::Implicit(Implicit::Scc));
        match op(&s, scc) {
            Op::Select { condition, .. } if upper => {
                assert!(matches!(op(&s, *condition), Op::Mask(MaskOp::Any, a) if a.as_slice() == [exec]));
            }
            Op::Mask(MaskOp::Any, a) if !upper => assert_eq!(a.as_slice(), [exec]),
            other => panic!("{opcode:#x}: SCC {other:?}"),
        }
        sealed(s);
    }
}

#[test]
fn vop3_cmpx_ignores_vdst_and_writes_exec_with_two_owners() {
    for cmpx in [
        vop3(0x0d4, 10, [V, V + 1, 0]).to_vec(),
        vec![vopc(0xd4, V, 1)],
    ] {
        let at = 4 * cmpx.len();
        let mut words = cmpx;
        words.extend([vop1(1, 0, 10), END]);
        let s = lift(&cs(true, &words)).unwrap();
        let site = site_at(&s, 0);
        let defs: Vec<_> = site.defs.iter().map(|d| (d.operand, d.owner)).collect();
        assert_eq!(
            defs,
            [
                (Operand::Implicit(Implicit::CmpResult), Owner::B),
                (Operand::Implicit(Implicit::Exec), Owner::A)
            ]
        );
        let exec = def_of(site, Operand::Implicit(Implicit::Exec));
        let cmp = def_of(site, Operand::Implicit(Implicit::CmpResult));
        assert!(matches!(op(&s, exec), Op::Mask(MaskOp::And, a) if a.as_slice()[1] == cmp));
        let next = site_at(&s, at);
        assert_eq!(next.exec.0, exec);
        assert!(matches!(op(&s, use_of(next, Operand::Src(0))), Op::Bits(0)));
        sealed(s);
    }
}

#[test]
fn masked_writes_disjoint_masks_then_restore_exact() {
    let s = lift(&cs(
        false,
        &[
            vopc(0xc4, V, 1),
            sop1(0x3c, 0, 106),
            vop1(1, 2, 129),
            sop1(3, 126, 0),
            vopc(0xd4, V + 1, 0),
            vop1(1, 2, 130),
            sop1(3, 126, 0),
            vop1(1, 3, V + 2),
            END,
        ],
    ))
    .unwrap();
    let e1 = def_of(site_at(&s, 4), Operand::Implicit(Implicit::Exec));
    let e2 = def_of(site_at(&s, 16), Operand::Implicit(Implicit::Exec));
    let read = use_of(site_at(&s, 28), Operand::Src(0));
    let Op::Select { condition, no, .. } = op(&s, read) else {
        panic!("{:?}", op(&s, read))
    };
    assert!(matches!(op(&s, *condition), Op::Mask(MaskOp::LaneBit, a) if a.as_slice() == [e2]));
    let Op::Select { condition, no, .. } = op(&s, *no) else {
        panic!()
    };
    assert!(matches!(op(&s, *condition), Op::Mask(MaskOp::LaneBit, a) if a.as_slice() == [e1]));
    assert!(matches!(op(&s, *no), Op::Bits(0)));
    sealed(s);
}

#[test]
fn ps_wqm_entry_exec_is_full_launch() {
    let s = lift(&ps(
        Vec::new(),
        &[
            sop1(0x0a, 126, 126),
            vop1(1, 1, V + 2),
            vop1(1, 3, V + 1),
            END,
        ],
    ))
    .unwrap();
    let wqm = def_of(site_at(&s, 0), Operand::Dst(0));
    let mov = site_at(&s, 4);
    assert_eq!(strip(&s, mov.exec.0), wqm);
    assert!(lane_select(&s, mov).is_none(), "Wqm(EntryExec) covers every invocation");
    let read = use_of(site_at(&s, 8), Operand::Src(0));
    assert_eq!(strip(&s, read), def_of(mov, Operand::Dst(0)));
    sealed(s);
}

#[test]
fn ps_wqm_of_other_masks_keeps_old_values() {
    let code = [sop1(0x0a, 0, 106), sop1(4, 126, 0), vop1(1, 1, V + 2), END];
    let s = lift(&ps(Vec::new(), &code)).unwrap();
    let mov = site_at(&s, 8);
    let (lane, _, _) = lane_select(&s, mov).expect("PS writes keep inactive lanes");
    assert_eq!(arg(&s, lane, 0), strip(&s, mov.exec.0));
    sealed(s);
}

#[test]
fn ps_entry_exec_writes_cover_helper_lanes() {
    let s = lift(&ps(Vec::new(), &[vop1(1, 1, V + 2), vop1(1, 3, V + 1), END])).unwrap();
    let mov = site_at(&s, 0);
    assert!(matches!(op(&s, strip(&s, mov.exec.0)), Op::EntryExec), "EXEC stays the helper-free entry mask");
    assert!(lane_select(&s, mov).is_none(), "helper lanes compute the value a quad derivative reads");
    let read = use_of(site_at(&s, 4), Operand::Src(0));
    assert_eq!(strip(&s, read), def_of(mov, Operand::Dst(0)));
    let narrowed = lift(&ps(Vec::new(), &[vopc(0xc4, V, 2), sop1(0x24, 0, 106), vop1(1, 1, V + 2), END])).unwrap();
    assert!(lane_select(&narrowed, site_at(&narrowed, 8)).is_some(), "a narrowed PS mask keeps old lanes");
    sealed(s);
    sealed(narrowed);
}

#[test]
fn full_launch_exec_elides_select() {
    let s = lift(&cs(true, &[vop1(1, 1, V + 2), vop1(1, 3, V + 1), END])).unwrap();
    let first = site_at(&s, 0);
    assert!(lane_select(&s, first).is_none());
    let read = use_of(site_at(&s, 4), Operand::Src(0));
    assert_eq!(strip(&s, read), def_of(first, Operand::Dst(0)));
    sealed(s);
}

/// `s_and_saveexec` into `s[0:1]`, a masked `v1` write, then `exec = src` and `v1` rewritten at offset 16.
fn narrowed_then(w64: bool, exec_src: u32) -> NativeProgram {
    let (saveexec, mov) = if w64 { (0x24, 4) } else { (0x3c, 3) };
    cs(
        w64,
        &[
            vopc(0xc4, V, 2),
            sop1(saveexec, 0, 106),
            vop1(1, 1, V + 2),
            sop1(mov, 126, exec_src),
            vop1(1, 1, V + 3),
            vop1(1, 4, V + 1),
            END,
        ],
    )
}

#[test]
fn all_ones_and_restored_exec_are_full_launch() {
    for w64 in [true, false] {
        for (src, full) in [(193, true), (0, true), (129, false)] {
            let s = lift(&narrowed_then(w64, src)).unwrap();
            assert!(lane_select(&s, site_at(&s, 8)).is_some(), "narrowed write keeps old lanes");
            let write = site_at(&s, 16);
            assert_eq!(lane_select(&s, write).is_none(), full, "w64={w64} exec src {src}");
            if full {
                let read = use_of(site_at(&s, 20), Operand::Src(0));
                assert_eq!(strip(&s, read), def_of(write, Operand::Dst(0)));
            }
            sealed(s);
        }
    }
}

#[test]
fn ps_all_ones_exec_covers_helpers() {
    let s = lift(&ps(Vec::new(), &[sop1(4, 126, 193), vop1(1, 1, V + 2), END])).unwrap();
    assert!(lane_select(&s, site_at(&s, 4)).is_none());
    sealed(s);
}

#[test]
fn unread_merge_over_a_refused_entry_value_does_not_refuse() {
    let s = lift_entry(&narrowed_then(true, 0), &RefuseV1).unwrap();
    let read = use_of(site_at(&s, 20), Operand::Src(0));
    assert_eq!(strip(&s, read), def_of(site_at(&s, 16), Operand::Dst(0)));
    sealed(s);
}

/// A narrowed merge over a refused entry keeps the refusal as the select's old arm for opt to elide or re-raise; a direct read still refuses.
#[test]
fn observed_lane_of_a_refused_entry_value_still_refuses() {
    let (saveexec, restore) = (sop1(0x24, 0, 106), sop1(4, 126, 0));
    for (code, read_at) in [
        (vec![vopc(0xc4, V, 2), saveexec, vop1(1, 1, V + 2), restore, vop1(1, 4, V + 1), END], 16),
        (vec![vopc(0xc4, V, 2), saveexec, vop1(1, 1, V + 2), vop1(1, 4, V + 1), END], 12),
    ] {
        let s = lift_entry(&cs(true, &code), &RefuseV1).unwrap();
        let read = strip(&s, use_of(site_at(&s, read_at), Operand::Src(0)));
        let Op::Select { no, .. } = op(&s, read) else {
            panic!("{:?}", op(&s, read));
        };
        assert_eq!(op(&s, strip(&s, *no)), &Op::Refused("test v1 system value"));
        sealed(s);
    }
    let r = refusal(lift_entry(&cs(true, &[vop1(1, 4, V + 1), END]), &RefuseV1));
    assert_eq!(r.obligation, "test v1 system value");
}

#[test]
fn scalar_def_under_narrowed_exec_executes_wave_level() {
    let s = lift(&cs(
        true,
        &[
            vopc(0xc4, V, 1),
            sop1(0x24, 0, 106),
            sop1(3, 5, 135),
            sop1(4, 126, 0),
            vop1(1, 0, 5),
            END,
        ],
    ))
    .unwrap();
    let mov = site_at(&s, 8);
    assert!(mov.defs.iter().all(|d| !d.lane_masked));
    assert!(lane_select(&s, mov).is_none());
    let read = use_of(site_at(&s, 16), Operand::Src(0));
    assert_eq!(strip(&s, read), def_of(mov, Operand::Dst(0)));
    sealed(s);
}

#[test]
fn barrier_never_gated_on_exec() {
    let s = lift(&cs(
        true,
        &[vopc(0xc4, V, 1), sop1(0x24, 0, 106), sopp(0x0a, 0), END],
    ))
    .unwrap();
    let barrier = site_at(&s, 8);
    assert_eq!(barrier.effects.len(), 1);
    assert_eq!(barrier.effects[0].owner, Owner::D);
    let m = sealed(s);
    assert_eq!(m.blocks.len(), 1);
    assert_eq!(m.blocks[0].terminator, Terminator::Return);
}

