use super::*;

fn legacy() -> FpMode {
    FpMode {
        legacy: true,
        ..mode()
    }
}

#[test]
fn legacy_mul_never_constant_rewritten() {
    for optional in [false, true] {
        let mut b = Build::new(Width::W32);
        let effect = b.add(0, Ty::Effect, Op::EntryEffect);
        let a = b.bits(0, Ty::F32, 0x8080_0000);
        let c = b.bits(0, Ty::F32, 0x0080_0000);
        let mul = b.add(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[a, c]), legacy()));
        let export = IoAccess {
            after: EffectId(effect),
            op: IoOp::Export {
                target: ExportTarget::Mrt(0),
                format: ExportFormat::Full32,
                data: vec![mul],
                channels: 1,
                done: true,
                valid_mask: true,
                slot: None,
            },
            lanes: ExecMask(EXEC),
            guard: None,
        };
        b.add(0, Ty::Effect, Op::Io(Box::new(export)));
        b.run(optional);
        let muls: Vec<_> =
            b.m.values
                .iter()
                .filter_map(|v| match &v.op {
                    Op::Fp(FpOp::Mul, args, mode) => Some((args.as_slice().to_vec(), *mode)),
                    _ => None,
                })
                .collect();
        assert_eq!(muls.len(), 1, "the legacy multiply must survive");
        let (args, mode) = &muls[0];
        assert!(mode.legacy);
        let operands: Vec<_> = args.iter().map(|&x| b.op(x).clone()).collect();
        assert_eq!(operands, [Op::Bits(0x8080_0000), Op::Bits(0x0080_0000)]);
        assert!(
            !b.m.values
                .iter()
                .any(|v| v.ty == Ty::F32 && v.op == Op::Bits(0)),
            "no +0.0 rewrite of (0x80800000 * 0x00800000)"
        );
    }
}

#[test]
fn equal_width_bitcasts_fold() {
    let mut b = Build::new(Width::W32);
    let x = b.add(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let as_u = b.add(0, Ty::U32, Op::Bitcast(x));
    let back = b.add(0, Ty::F32, Op::Bitcast(as_u));
    let pair = b.add(0, Ty::F16X2, Op::Bitcast(as_u));
    let same = b.add(0, Ty::F32, Op::Bitcast(back));
    let k = b.bits(0, Ty::U32, 0x3f80_0000);
    let kf = b.add(0, Ty::F32, Op::Bitcast(k));
    let sum = b.add(
        0,
        Ty::F32,
        Op::Fp(FpOp::Add, Args::new(&[same, kf]), mode()),
    );
    let lo = b.add(
        0,
        Ty::F16X2,
        Op::Fp(
            FpOp::Add,
            Args::new(&[pair, pair]),
            FpMode {
                precision: Precision::PackedHalf,
                ..mode()
            },
        ),
    );
    let out = b.add(0, Ty::U32, Op::Bitcast(lo));
    let s2 = b.add(0, Ty::U32, Op::Bitcast(sum));
    let tie = b.add(
        0,
        Ty::BOOL,
        Op::Int(
            IntOp::Cmp {
                op: CmpOp::Eq,
                signed: false,
            },
            Args::new(&[out, s2]),
        ),
    );
    let (t, f) = (b.block(), b.block());
    b.term(
        0,
        Terminator::If {
            condition: tie,
            yes: edge(t),
            no: edge(f),
        },
    );
    b.run(false);
    let casts: Vec<_> =
        b.m.values
            .iter()
            .filter_map(|v| match v.op {
                Op::Bitcast(a) => Some((b.m.values[a.index()].ty, v.ty)),
                _ => None,
            })
            .collect();
    // x→F16X2 collapses to one cast; the two result casts stay; F32 round trip and constant fold.
    assert_eq!(casts.len(), 3, "{casts:?}");
    assert!(casts.contains(&(Ty::F32, Ty::F16X2)));
    let sum = b
        .m
        .values
        .iter()
        .find(|v| matches!(v.op, Op::Fp(FpOp::Add, _, m) if m.precision == Precision::Single))
        .unwrap();
    let Op::Fp(_, args, _) = &sum.op else {
        unreachable!()
    };
    assert!(matches!(b.op(args.as_slice()[0]), Op::Input(_)));
    assert_eq!(b.op(args.as_slice()[1]), &Op::Bits(0x3f80_0000));
}

#[test]
fn redundant_selects_collapse() {
    let mut b = Build::new(Width::W64);
    let c = b.add(0, Ty::BOOL, Op::Input(Input::UserSgpr(0)));
    let d = b.add(0, Ty::BOOL, Op::Input(Input::UserSgpr(1)));
    let x = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(3)));
    let z = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(4)));
    let t = b.bits(0, Ty::BOOL, 1);
    let f = b.bits(0, Ty::BOOL, 0);
    let same = b.add(
        0,
        Ty::U32,
        Op::Select {
            condition: c,
            yes: x,
            no: x,
        },
    );
    let yes = b.add(
        0,
        Ty::U32,
        Op::Select {
            condition: t,
            yes: same,
            no: y,
        },
    );
    let no = b.add(
        0,
        Ty::U32,
        Op::Select {
            condition: f,
            yes: y,
            no: yes,
        },
    );
    let inner = b.add(
        0,
        Ty::U32,
        Op::Select {
            condition: d,
            yes: no,
            no: z,
        },
    );
    let nested = b.add(
        0,
        Ty::U32,
        Op::Select {
            condition: d,
            yes: inner,
            no: y,
        },
    );
    let zero = b.bits(0, Ty::Mask, 0);
    let dead = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[zero])));
    let masked = b.add(
        0,
        Ty::U32,
        Op::Select {
            condition: dead,
            yes: z,
            no: nested,
        },
    );
    let k = b.add(
        0,
        Ty::BOOL,
        Op::Int(
            IntOp::Cmp {
                op: CmpOp::Eq,
                signed: false,
            },
            Args::new(&[masked, y]),
        ),
    );
    let (p, q) = (b.block(), b.block());
    b.term(
        0,
        Terminator::If {
            condition: k,
            yes: edge(p),
            no: edge(q),
        },
    );
    b.run(false);
    let selects: Vec<_> =
        b.m.values
            .iter()
            .filter_map(|v| match v.op {
                Op::Select { condition, yes, no } => Some((condition, yes, no)),
                _ => None,
            })
            .collect();
    assert_eq!(selects.len(), 1, "{selects:?}");
    let (cond, yes, no) = selects[0];
    assert!(matches!(b.op(cond), Op::Input(Input::UserSgpr(1))));
    assert!(matches!(b.op(yes), Op::Input(Input::UserSgpr(2))));
    assert!(matches!(b.op(no), Op::Input(Input::UserSgpr(3))));
}

/// v_cmpx narrows EXEC; a temporary written and re-read under it, then exported under it.
fn narrowed(export_wide: bool) -> Build {
    let mut b = Build::new(Width::W64);
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let x = b.add(0, Ty::F32, Op::Sys(SysValue::LocalId(0)));
    let old = b.bits(0, Ty::F32, 0);
    let cmp = b.add(
        0,
        Ty::BOOL,
        Op::Fp(FpOp::Cmp(CmpOp::Lt), Args::new(&[x, old]), mode()),
    );
    let vcc = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[cmp])));
    let exec = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[exec])));
    let n1 = b.add(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, x]), mode()));
    let r1 = b.add(
        0,
        Ty::F32,
        Op::Select {
            condition: bit,
            yes: n1,
            no: old,
        },
    );
    let n2 = b.add(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[r1, x]), mode()));
    let r2 = b.add(
        0,
        Ty::F32,
        Op::Select {
            condition: bit,
            yes: n2,
            no: old,
        },
    );
    let lanes = if export_wide { EXEC } else { exec };
    let export = IoAccess {
        after: EffectId(effect),
        op: IoOp::Export {
            target: ExportTarget::Mrt(0),
            format: ExportFormat::Full32,
            data: vec![r2],
            channels: 1,
            done: true,
            valid_mask: true,
            slot: None,
        },
        lanes: ExecMask(lanes),
        guard: None,
    };
    b.add(0, Ty::Effect, Op::Io(Box::new(export)));
    b
}

#[test]
fn masked_select_elided_when_all_readers_implied() {
    let mut b = narrowed(false);
    b.run(false);
    assert_eq!(b.count(|op| matches!(op, Op::Select { .. })), 0);
}

#[test]
fn masked_select_kept_when_wider_reader_exists() {
    let mut b = narrowed(true);
    b.run(false);
    // r1 is read only under the narrowed mask; r2 escapes to an export under the wider EXEC.
    assert_eq!(b.count(|op| matches!(op, Op::Select { .. })), 1);
    let add =
        b.m.values
            .iter()
            .find(|v| matches!(v.op, Op::Fp(FpOp::Add, ..)))
            .unwrap();
    let Op::Fp(_, args, _) = &add.op else {
        unreachable!()
    };
    assert!(matches!(b.op(args.as_slice()[0]), Op::Fp(FpOp::Mul, ..)));
}

/// `narrowed` with the old value a refused entry register, as `lift_cfg` emits for a merge over one.
fn refused_narrowed(export_wide: bool) -> Build {
    let mut b = narrowed(export_wide);
    let refused = b.add(0, Ty::F32, Op::Refused(MERGED));
    let entry = &mut b.m.blocks[0].instructions;
    entry.pop();
    entry.insert(1, refused);
    for v in &mut b.m.values {
        if let Op::Select { no, .. } = &mut v.op {
            *no = refused;
        }
    }
    b
}

#[test]
fn refused_merge_read_only_under_narrowed_exec_is_elided() {
    for optional in [false, true] {
        let mut b = refused_narrowed(false);
        optimize(&mut b, optional).unwrap_or_else(|e| panic!("optional {optional}: {e:?}"));
        assert_eq!(b.count(|op| matches!(op, Op::Refused(_) | Op::Select { .. })), 0);
    }
}

#[test]
fn refused_merge_read_by_a_wider_lane_refuses_with_its_obligation() {
    for optional in [false, true] {
        let mut b = refused_narrowed(true);
        assert_eq!(obligation(optimize(&mut b, optional)), MERGED, "optional {optional}");
    }
}

/// `0: x = EXEC & vcc; if Any(x) -> 1 else 2; 1: n -> 2; 2: p = phi(0.1 refused, 1.0 Select(LaneBit(x), n, refused)); export p under `lanes`.
fn execz_skip(wide: bool) -> Build {
    let mut b = Build::new(Width::W64);
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let refused = b.add(0, Ty::U32, Op::Refused(MERGED));
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k = b.bits(0, Ty::U32, 3);
    let cmp = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[id, k])));
    let vcc = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[cmp])));
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x])));
    let (then, join) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: any, yes: edge(then), no: edge(join) });
    b.term(then, Terminator::Jump(edge(join)));
    let then_effect = b.add(then, Ty::Effect, Op::Phi(vec![(from(0, 0), effect)]));
    let join_effect = b.add(join, Ty::Effect, Op::Phi(vec![(from(0, 1), effect), (from(then, 0), then_effect)]));
    let n = b.add(then, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k])));
    let bit = b.add(then, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    let sel = b.add(then, Ty::U32, Op::Select { condition: bit, yes: n, no: refused });
    let p = b.add(join, Ty::U32, Op::Phi(vec![(from(0, 1), refused), (from(then, 0), sel)]));
    let f = b.add(join, Ty::F32, Op::Bitcast(p));
    let export = IoAccess {
        after: EffectId(join_effect),
        op: IoOp::Export {
            target: ExportTarget::Mrt(0),
            format: ExportFormat::Full32,
            data: vec![f],
            channels: 1,
            done: true,
            valid_mask: true,
            slot: None,
        },
        lanes: ExecMask(if wide { EXEC } else { x }),
        guard: None,
    };
    b.add(join, Ty::Effect, Op::Io(Box::new(export)));
    b
}

#[test]
fn refused_execz_skip_arm_is_unread_under_the_narrowed_exec() {
    for optional in [false, true] {
        let mut b = execz_skip(false);
        optimize(&mut b, optional).unwrap_or_else(|e| panic!("optional {optional}: {e:?}"));
        assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0);
    }
    let mut b = execz_skip(true);
    assert_eq!(obligation(optimize(&mut b, false)), MERGED);
}

/// 3a087a87f2a2ad3c @0xbd4: `0: if u == 0 -> 1 else 2; 1: n = uniform (or id + 3) -> 3; 2: n = id + 3 -> 3;
/// 3: p = phi(1 refused, 2 k), n = phi; s = Select(LaneBit(Ballot(id < n)), new, p); export s under
/// `EXEC & Ballot(r > id)`, `r` being `Read(n, FindLsb(-1))` or `ReadFirst(n)`.
fn path_uniform_bound(uniform_on_refused_path: bool, first: bool) -> Build {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let refused = b.add(0, Ty::U32, Op::Refused(MERGED));
    let u = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (zero, three) = (b.bits(0, Ty::U32, 0), b.bits(0, Ty::U32, 3));
    let c = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[u, zero])));
    let (one, two, join) = (b.block(), b.block(), b.block());
    b.term(0, Terminator::If { condition: c, yes: edge(one), no: edge(two) });
    let e1 = b.add(one, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let n1 = match uniform_on_refused_path {
        true => b.add(one, Ty::U32, Op::Input(Input::UserSgpr(1))),
        false => b.add(one, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, three]))),
    };
    b.term(one, Terminator::Jump(edge(join)));
    let e2 = b.add(two, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
    let n2 = b.add(two, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, three])));
    let k = b.add(two, Ty::U32, Op::Input(Input::UserSgpr(2)));
    b.term(two, Terminator::Jump(edge(join)));
    let ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(one, 0), e1), (from(two, 0), e2)]));
    let p = b.add(join, Ty::U32, Op::Phi(vec![(from(one, 0), refused), (from(two, 0), k)]));
    let n = b.add(join, Ty::U32, Op::Phi(vec![(from(one, 0), n1), (from(two, 0), n2)]));
    let lt = b.add(join, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[id, n])));
    let body = b.add(join, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[lt])));
    let bit = b.add(join, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[body])));
    let new = b.add(join, Ty::U32, Op::Input(Input::UserSgpr(3)));
    let s = b.add(join, Ty::U32, Op::Select { condition: bit, yes: new, no: p });
    let r = match first {
        true => b.add(join, Ty::U32, Op::Lane(LaneOp::ReadFirst, Args::new(&[n]))),
        false => {
            let all = b.bits(join, Ty::Mask, u64::MAX);
            let lane = b.add(join, Ty::U32, Op::Mask(MaskOp::FindLsb, Args::new(&[all])));
            b.add(join, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[n, lane])))
        }
    };
    let gt = b.add(join, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Gt, signed: false }, Args::new(&[r, id])));
    let out = b.add(join, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[gt])));
    let lanes = b.add(join, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, out])));
    export_u32(&mut b, join, ej, s, lanes);
    b
}

#[test]
fn refused_arm_unread_where_its_path_makes_the_bound_uniform() {
    for first in [false, true] {
        for optional in [false, true] {
            let mut b = path_uniform_bound(true, first);
            optimize(&mut b, optional).unwrap_or_else(|e| panic!("first {first}, optional {optional}: {e:?}"));
            assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0, "first {first}, optional {optional}");
        }
        let mut b = path_uniform_bound(false, first);
        assert_eq!(obligation(optimize(&mut b, false)), MERGED, "first {first}: a lane-varying n lets export lanes leave the body");
    }
}

