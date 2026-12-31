use super::*;

#[test]
fn f227_wave32_arithmetic_is_width_independent() {
    let mut b = Build::cs(Width::W32, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lane, user])));
    store_lane(&mut b, sum);
    b.m.verify().unwrap();
    let dep = Dependence::analyze(&b.m, Mode::Agnostic);
    assert!(dep.independent(), "{:?}", dep.obstacles);
    assert_eq!(dep.reach[sum.index()], Reach::Lane);
    assert_eq!(dep.reach[user.index()], Reach::Uniform);
    assert!(dep.varying[sum.index()] && !dep.varying[user.index()]);
}

#[test]
fn f227_wave32_reduction_is_not_width_independent() {
    let mut b = Build::cs(Width::W32, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lt = b.value(0, Ty::BOOL, cmp_lt(lane, user));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    let bits = b.value(0, Ty::U32, Op::Mask(MaskOp::ToBits, args(&[ballot])));
    store_lane(&mut b, bits);
    b.m.verify().unwrap();
    let dep = Dependence::analyze(&b.m, Mode::Agnostic);
    assert_eq!(dep.reach[bits.index()], Reach::Half);
    assert!(!dep.varying[bits.index()]);
    assert_eq!(
        dep.obstacles,
        vec![Obstacle {
            site: Site::Value(bits),
            kind: Cross::MaskAsData
        }]
    );
}

#[test]
fn lane_keys_need_a_stride_covering_the_access() {
    for (shift, private) in [(2, true), (0, false)] {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k = b.value(0, Ty::U32, Op::Bits(shift));
        let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, k])));
        let w = b.effect(0, |after| lds_store(after, slot, lane));
        b.m.verify().unwrap();
        let Op::Mem(a) = &b.m.values[w.index()].op else {
            unreachable!()
        };
        assert_eq!(lane_private(&b.m, a), private);
        assert_eq!(
            Dependence::analyze(&b.m, Mode::Halves).independent(),
            private
        );
    }
}

/// `global[user] = data` once, or inside a `while i < user` loop.
fn uniform_address_store(lane_data: bool, looped: bool) -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let data = if lane_data { lane } else { user };
    if !looped {
        let w = b.effect(0, |after| global_store(after, user, data));
        b.m.verify().unwrap();
        return (b.m, w);
    }
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let header = b.block();
    let exit = b.block();
    b.jump(0, header);
    b.effect_phi(header);
    let i = b.phi(header, Ty::U32);
    let w = b.effect(header, |after| global_store(after, user, i));
    let next = b.value(header, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    let more = b.value(header, Ty::BOOL, cmp_lt(next, user));
    b.branch(header, more, header, exit);
    b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(header, 0), next)]);
    b.effect_phi(exit);
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, w)
}

#[test]
fn a_once_run_uniform_store_needs_no_cross_half_order() {
    for (lane_data, looped, independent) in
        [(false, false, true), (true, false, true), (false, true, false)]
    {
        let (m, w) = uniform_address_store(lane_data, looped);
        let dep = Dependence::analyze(&m, Mode::Halves);
        assert_eq!(dep.independent(), independent, "{lane_data} {looped}: {:?}", dep.obstacles);
        if !independent {
            assert!(dep.obstacles.contains(&Obstacle {
                site: Site::Value(w),
                kind: Cross::Alias
            }));
        }
    }
    let (mut flat_m, flat_w) = uniform_address_store(true, false);
    if let Op::Mem(a) = &mut flat_m.values[flat_w.index()].op {
        a.space = MemSpace::Flat;
    }
    let flat_dep = Dependence::analyze(&flat_m, Mode::Halves);
    assert!(!flat_dep.independent(), "Flat colliding store must keep lane order");
    assert!(flat_dep.obstacles.contains(&Obstacle { site: Site::Value(flat_w), kind: Cross::Alias }));
}

#[test]
fn each_cross_half_origin_is_reported() {
    let cases: Vec<(Cross, Box<dyn Fn(&mut Build, ValueId, ValueId) -> ValueId>)> = vec![
        (
            Cross::MaskAsData,
            Box::new(|b, lane, user| {
                let lt = b.value(0, Ty::BOOL, cmp_lt(lane, user));
                let m = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
                b.value(
                    0,
                    Ty::U32,
                    Op::Mask(MaskOp::Half { high: true }, args(&[m])),
                )
            }),
        ),
        (
            Cross::Reduction,
            Box::new(|b, lane, user| {
                let lt = b.value(0, Ty::BOOL, cmp_lt(lane, user));
                let m = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
                b.value(0, Ty::U32, Op::Mask(MaskOp::Count, args(&[m])))
            }),
        ),
        (
            Cross::Mbcnt,
            Box::new(|b, lane, user| {
                let lt = b.value(0, Ty::BOOL, cmp_lt(lane, user));
                let m = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
                b.value(
                    0,
                    Ty::U32,
                    Op::Mask(MaskOp::Mbcnt { high: false }, args(&[m, user])),
                )
            }),
        ),
        (
            Cross::ReadFirstLane,
            Box::new(|b, lane, _| {
                b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])))
            }),
        ),
        (
            Cross::ReadLane,
            Box::new(|b, lane, user| {
                b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lane, user])))
            }),
        ),
        (
            Cross::Permute,
            Box::new(|b, lane, _| {
                b.value(0, Ty::U32, Op::Lane(LaneOp::Bpermute, args(&[lane, lane])))
            }),
        ),
    ];
    for (kind, make) in cases {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let v = make(&mut b, lane, user);
        store_lane(&mut b, v);
        b.m.verify().unwrap();
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        assert_eq!(
            dep.obstacles,
            vec![Obstacle {
                site: Site::Value(v),
                kind
            }],
            "{kind:?}"
        );
    }
}

#[test]
fn graphics_halves_keep_mask_reads_local_and_refuse_lane_exchanges() {
    let ps = |make: &dyn Fn(&mut Build, ValueId, ValueId) -> ValueId| {
        let mut b = Build::ps(Width::W64);
        let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let v = make(&mut b, x, user);
        b.effect(0, |after| export(after, v));
        b.m.verify().unwrap();
        (Dependence::analyze(&b.m, Mode::Halves), v)
    };
    let ballot = |b: &mut Build, x, user| {
        let lt = b.value(0, Ty::BOOL, cmp_lt(x, user));
        b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])))
    };
    for op in [
        MaskOp::Count,
        MaskOp::FindLsb,
        MaskOp::ToBits,
        MaskOp::Half { high: false },
        MaskOp::Half { high: true },
    ] {
        let ty = if matches!(op, MaskOp::ToBits) { Ty::U64 } else { Ty::U32 };
        let (dep, v) = ps(&|b, x, user| {
            let m = ballot(b, x, user);
            b.value(0, ty, Op::Mask(op, args(&[m])))
        });
        assert!(dep.independent(), "{op:?}: {:?}", dep.obstacles);
        assert_eq!(dep.reach[v.index()], Reach::Uniform, "{op:?}");
    }
    for high in [false, true] {
        let (dep, v) = ps(&|b, x, user| {
            let m = ballot(b, x, user);
            b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high }, args(&[m, user])))
        });
        assert!(dep.independent(), "mbcnt high {high}: {:?}", dep.obstacles);
        assert_eq!(dep.reach[v.index()], Reach::Lane);
    }
    let (dep, v) = ps(&|b, x, _| b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[x]))));
    assert!(dep.independent(), "{:?}", dep.obstacles);
    assert_eq!(dep.reach[v.index()], Reach::Uniform);
    for exec in [false, true] {
        let (dep, _) = ps(&|b, x, user| {
            let m = if exec { ValueId(0) } else { ballot(b, x, user) };
            let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[m])));
            let (one, zero) = (
                b.value(0, Ty::U32, Op::Bits(1)),
                b.value(0, Ty::U32, Op::Bits(0)),
            );
            let select = Op::Select {
                condition: any,
                yes: one,
                no: zero,
            };
            b.value(0, Ty::U32, select)
        });
        assert!(dep.independent(), "any (exec {exec}): {:?}", dep.obstacles);
    }
    let refused: Vec<(Cross, Box<dyn Fn(&mut Build, ValueId, ValueId) -> ValueId>)> = vec![
        (
            Cross::ReadLane,
            Box::new(|b, x, user| {
                b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, user])))
            }),
        ),
        (
            Cross::Permute,
            Box::new(|b, x, _| b.value(0, Ty::U32, Op::Lane(LaneOp::Bpermute, args(&[x, x])))),
        ),
    ];
    for (kind, make) in refused {
        let (dep, v) = ps(&*make);
        assert_eq!(
            dep.obstacles,
            vec![Obstacle {
                site: Site::Value(v),
                kind
            }],
            "{kind:?}"
        );
    }
    for mbcnt in [false, true] {
        let swizzle = std::cell::Cell::new(ValueId(0));
        let (dep, v) = ps(&|b, x, user| {
            let s = b.value(0, Ty::U32, Op::Lane(LaneOp::Swizzle(0x041F), args(&[x])));
            swizzle.set(s);
            let m = ballot(b, s, user);
            if mbcnt {
                b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, args(&[m, user])))
            } else {
                b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[m])))
            }
        });
        assert!(dep.independent(), "mbcnt {mbcnt}: {:?}", dep.obstacles);
        assert_eq!(dep.reach[swizzle.get().index()], Reach::Half, "a xor-1 swizzle stays in its half");
        let want = if mbcnt { Reach::Lane } else { Reach::Uniform };
        assert_eq!(dep.reach[v.index()], want, "mbcnt {mbcnt} of a half-local ballot");
    }
    let mut b = Build::ps(Width::W64);
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let first = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[x])));
    b.effect(0, |after| export(after, first));
    b.m.verify().unwrap();
    assert!(
        !Dependence::analyze(&b.m, Mode::Agnostic).independent(),
        "width independence still sees a guest-wide readfirstlane"
    );
}

/// `ReadLane(FragCoord.x, index(b, exec, ballot))` exported from a graphics Wave64.
fn graphics_read(stage_ps: bool, index: &dyn Fn(&mut Build, ValueId, ValueId) -> ValueId) -> (Dependence, ValueId) {
    let mut b = if stage_ps { Build::ps(Width::W64) } else { Build::cs(Width::W64, [128, 1, 1]) };
    let sys = if stage_ps { SysValue::FragCoord(0) } else { SysValue::LocalId(0) };
    let x = b.value(0, Ty::U32, Op::Sys(sys));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lt = b.value(0, Ty::BOOL, cmp_lt(x, user));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    let exec = b.m.blocks[0].exec.0;
    let lane = index(&mut b, exec, ballot);
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, lane])));
    if stage_ps {
        b.effect(0, |after| export(after, read));
    } else {
        store_lane(&mut b, read);
    }
    b.m.verify().unwrap();
    (Dependence::analyze(&b.m, Mode::Halves), read)
}

#[test]
fn graphics_halves_admit_first_lane_reads_of_exec_subsets_only() {
    let admitted: Vec<(&str, Box<dyn Fn(&mut Build, ValueId, ValueId) -> ValueId>)> = vec![
        ("readfirstlane", Box::new(|b, exec, _| first_or(b, exec, exec, 0))),
        ("bare first lane", Box::new(|b, exec, _| lsb(b, exec))),
        ("constant lane 31", Box::new(|b, exec, _| first_or(b, exec, exec, 31))),
        // The first live lane is covered; an empty EXEC names lane 32, which a half never launches.
        ("cross-half fallback lane", Box::new(|b, exec, _| first_or(b, exec, exec, 32))),
        // Empty, it names never-launched lane 32, whose `FragCoord` is unspecified.
        (
            "ballot within exec",
            Box::new(|b, exec, ballot| {
                let s = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ballot, exec])));
                first_or(b, s, s, 32)
            }),
        ),
        (
            "exec minus done lanes",
            Box::new(|b, exec, ballot| {
                let s = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[exec, ballot])));
                lsb(b, s)
            }),
        ),
    ];
    for (name, index) in admitted {
        let (dep, read) = graphics_read(true, &*index);
        assert!(dep.independent(), "{name}: {:?}", dep.obstacles);
        assert_eq!(dep.reach[read.index()], Reach::Uniform, "{name}");
    }
    let refused: Vec<(&str, Box<dyn Fn(&mut Build, ValueId, ValueId) -> ValueId>)> = vec![
        ("uniform lane", Box::new(|b, _, _| b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0))))),
        ("ballot not within exec", Box::new(|b, _, ballot| first_or(b, ballot, ballot, 0))),
        (
            "exec removed from a ballot",
            Box::new(|b, exec, ballot| {
                let s = b.value(0, Ty::Mask, Op::Mask(MaskOp::AndN2, args(&[ballot, exec])));
                lsb(b, s)
            }),
        ),
        ("Any of another mask", Box::new(|b, exec, ballot| first_or(b, ballot, exec, 0))),
        // F384: an empty subset reads fallback lane 0, which nothing proves runs.
        (
            "ballot within exec, fallback lane 0",
            Box::new(|b, exec, ballot| {
                let s = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ballot, exec])));
                first_or(b, s, s, 0)
            }),
        ),
    ];
    for (name, index) in refused {
        let (dep, read) = graphics_read(true, &*index);
        assert_eq!(
            dep.obstacles,
            vec![Obstacle { site: Site::Value(read), kind: Cross::ReadLane }],
            "{name}"
        );
    }
    let (dep, read) = graphics_read(false, &|b, exec, _| first_or(b, exec, exec, 0));
    assert!(!dep.independent(), "compute Wave64 halves keep the guest-wide first lane");
    assert_eq!(dep.reach[read.index()], Reach::Wave);
}

#[test]
fn half_local_lane_ops_stay_inside_compute_halves() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let swz = b.value(0, Ty::U32, Op::Lane(LaneOp::Swizzle(0x041F), args(&[lane])));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let x16 = b.value(
        0,
        Ty::U32,
        Op::Lane(
            LaneOp::Permlane16 {
                cross: true,
                fetch_inactive: false,
                bound_ctrl: false,
            },
            args(&[swz, user, user]),
        ),
    );
    let lt = b.value(0, Ty::BOOL, cmp_lt(lane, user));
    let m = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
    let hi = b.value(
        0,
        Ty::U32,
        Op::Mask(MaskOp::Mbcnt { high: true }, args(&[m, x16])),
    );
    store_lane(&mut b, hi);
    b.m.verify().unwrap();
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    assert!(dep.independent(), "{:?}", dep.obstacles);
    assert_eq!(dep.reach[hi.index()], Reach::Half);
}

#[test]
fn unobserved_cross_half_values_are_ignored_and_branches_are_control() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
    b.m.verify().unwrap();
    assert!(Dependence::analyze(&b.m, Mode::Halves).independent());
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[ValueId(0)])));
    let next = b.block();
    b.branch(0, any, next, next);
    b.effect_phi(next);
    b.close_effect_phis();
    b.m.verify().unwrap();
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    assert!(dep.obstacles.contains(&Obstacle {
        site: Site::Branch(BlockId(0)),
        kind: Cross::Control
    }));
    let exchanged: FxSet<_> = [any].into_iter().collect();
    assert!(Dependence::analyze_with(&b.m, Mode::Halves, &exchanged).independent());
}

#[test]
fn wave_in_group_is_uniform_only_under_the_halves_remap() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let w = b.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let c = b.value(0, Ty::BOOL, cmp_lt(zero, w));
    let next = b.block();
    b.branch(0, c, next, next);
    b.effect_phi(next);
    b.close_effect_phis();
    b.m.verify().unwrap();
    assert!(Dependence::analyze(&b.m, Mode::Halves).independent());
    assert!(!Dependence::analyze(&b.m, Mode::Agnostic).independent());
}

/// `mem[user] = user; global[user] = mem[user]` with `mem` in LDS or global memory: the store and load pair across lanes.
fn shared_slot(stage: HwStage, space: MemSpace) -> Dependence {
    let mut b = Build::new(stage, Width::W64, (stage == HwStage::Cs).then_some([128, 1, 1]));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lds = space == MemSpace::Lds;
    b.effect(0, |e| if lds { lds_store(e, user, user) } else { global_store(e, user, user) });
    let read = b.effect(0, |e| {
        if lds {
            return lds_load(e, user);
        }
        let Op::Mem(mut a) = global_store(e, user, user) else { unreachable!() };
        a.op = MemOp::Load;
        a.data = args(&[]);
        a.result = Some(Ty::U32);
        Op::Mem(a)
    });
    let v = b.value(0, Ty::U32, Op::Loaded(EffectId(read)));
    b.effect(0, |e| global_store(e, user, v));
    b.m.lds_bytes = 512;
    b.m.verify().unwrap();
    Dependence::analyze(&b.m, Mode::Halves)
}

#[test]
fn pixel_and_vertex_halves_need_no_global_order_but_keep_lds_and_compute_order() {
    let alias = |d: &Dependence| d.obstacles.iter().any(|o| o.kind == Cross::Alias);
    for stage in [HwStage::Ps, HwStage::Vs] {
        let dep = shared_slot(stage, MemSpace::Global);
        assert!(dep.independent(), "{stage:?}: {:?}", dep.obstacles);
        assert!(alias(&shared_slot(stage, MemSpace::Lds)), "{stage:?} LDS still orders the halves");
    }
    for stage in [HwStage::Hs, HwStage::Gs, HwStage::Cs] {
        assert!(alias(&shared_slot(stage, MemSpace::Global)), "{stage:?} waves are not packed items");
    }
}

#[test]
fn decided_compares_need_bounds_on_both_sides() {
    let mut b = Build::cs(Width::W64, [512, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k = |b: &mut Build, c: u64| b.value(0, Ty::U32, Op::Bits(c));
    let (k512, k1024, k100, k600, big) = (k(&mut b, 512), k(&mut b, 1024), k(&mut b, 100), k(&mut b, 600), k(&mut b, 0xFFFF_FFFF));
    let mut cmp = |op: CmpOp, signed: bool, x: ValueId, y: ValueId| {
        let id = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op, signed }, args(&[x, y])));
        (id, op)
    };
    let cases = [
        (cmp(CmpOp::Lt, false, lane, k1024), Some(true)),
        (cmp(CmpOp::Lt, false, lane, k512), Some(true)),
        (cmp(CmpOp::Lt, false, lane, k100), None),
        (cmp(CmpOp::Ge, false, lane, k512), Some(false)),
        (cmp(CmpOp::Gt, false, k1024, lane), Some(true)),
        (cmp(CmpOp::Le, false, k600, lane), Some(false)),
        (cmp(CmpOp::Eq, false, lane, k600), Some(false)),
        (cmp(CmpOp::Lg, false, lane, k600), Some(true)),
        (cmp(CmpOp::Lg, false, k600, k600), Some(false)),
        (cmp(CmpOp::Lt, true, lane, k1024), Some(true)),
        (cmp(CmpOp::Lt, true, lane, big), None),
        (cmp(CmpOp::Lt, false, lane, user), None),
    ];
    b.m.verify().unwrap();
    for ((id, op), want) in cases {
        assert_eq!(decided_compare(&b.m, id), want, "{op:?} {id:?}");
    }
}
