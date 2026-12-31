mod wide_vec_tests {
    use super::super::super::cfg::{Block, BlockId, StructuredNode, Terminator};
    use super::super::super::contracts::*;
    use super::super::super::host::SliceOwner;
    use super::super::super::ir::*;
    use super::super::super::schedule::Lanes;
    use super::super::helpers::fixture::insts;
    use super::super::{Ctx, op};
    use crate::HwStage;

    fn value(ty: Ty, op: Op) -> Value {
        Value {
            offset: 0,
            ty,
            op,
            guard: None,
        }
    }

    fn store(after: u32, desc: u32, offset: u32, data: u32) -> Op {
        Op::Mem(Box::new(MemAccess {
            after: EffectId(ValueId(after)),
            op: MemOp::Store,
            space: MemSpace::Buffer,
            descriptor: Some(ValueId(desc)),
            sampler: None,
            address: Address::Offset {
                index: None,
                offset: Some(ValueId(offset)),
                soffset: None,
                constant: 0,
            },
            data: Args::new(&[ValueId(data)]),
            result: None,
            format: None,
            dmask: 0,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    }

    /// The one paired store no bound guards: an image write, `data` at `(x, x)` of the view `desc`.
    fn image_store(after: u32, desc: u32, x: u32, data: u32) -> Op {
        let Op::Mem(mut a) = store(after, desc, x, data) else { unreachable!() };
        (a.op, a.space, a.dmask) = (MemOp::Image(ImageOp::Store { mip: false }), MemSpace::Image, 0xf);
        a.address = Address::Image { coords: vec![ValueId(x); 2], offset: None, bias: None, compare: None, lod: None, gradients: Vec::new() };
        Op::Mem(a)
    }

    /// Entry `index` of table 0, a 2D image the guest writes.
    fn written_image(index: u32) -> Value {
        let ty = Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }));
        value(ty, Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(index), kind: crate::ResourceType::Uav, bounds: TableBounds::Header }))
    }

    /// One block building, selecting, recasting and broadcasting `uvec8`/`uvec16` values under `model`.
    fn wide_plan(model: WaveModel) -> WavePlan {
        let (u8v, u16v, f8v) = (Ty::V(Scalar::U32, 8), Ty::V(Scalar::U32, 16), Ty::V(Scalar::F32, 8));
        let v = ValueId;
        let values = vec![
            value(Ty::Mask, Op::EntryExec),
            value(u16v, Op::Bits(0x0000_0007_0000_0003)),
            value(u8v, Op::Bits(0)),
            value(Ty::U32, Op::Extract { value: v(1), index: 15 }),
            value(Ty::U32, Op::Extract { value: v(1), index: 1 }),
            value(u8v, Op::Compose(vec![v(3), v(4), v(3), v(4), v(3), v(4), v(3), v(4)])),
            value(Ty::S(Scalar::Bool), Op::Bits(1)),
            value(u8v, Op::Select { condition: v(6), yes: v(5), no: v(2) }),
            value(f8v, Op::Bitcast(v(7))),
            value(Ty::F32, Op::Extract { value: v(8), index: 7 }),
            value(Ty::U32, Op::Bits(5)),
            value(u8v, Op::Lane(LaneOp::Read, Args::new(&[v(7), v(10)]))),
            value(u16v, Op::Compose(vec![v(11), v(5)])),
            value(Ty::U32, Op::Extract { value: v(12), index: 9 }),
            value(
                Ty::Desc(DescKind::Buffer),
                Op::Descriptor(ResourceProvenance::Root {
                    slot: 1,
                    kind: crate::ResourceType::Uav,
                }),
            ),
            value(Ty::Effect, Op::EntryEffect),
            value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
            value(Ty::Effect, store(15, 14, 16, 13)),
            value(Ty::Effect, store(17, 14, 16, 9)),
        ];
        plan_of(values, model)
    }

    /// One straight-line compute block over `values`, sealed under `model`.
    fn plan_of(values: Vec<Value>, model: WaveModel) -> WavePlan {
        plan_sized(values, model, 128)
    }

    /// `plan_of` for a group of `lanes` guest lanes; lane pairs launch `lanes.div_ceil(64) * 32` invocations.
    fn plan_sized(values: Vec<Value>, model: WaveModel, lanes: u32) -> WavePlan {
        let lds_bytes = if values.iter().any(|v| matches!(&v.op, Op::Mem(a) if a.space == MemSpace::Lds)) { 1024 } else { 0 };
        let m = Module {
            stage: HwStage::Cs,
            guest: Width::W64,
            entry: BlockId(0),
            workgroup_size: Some([lanes, 1, 1]),
            blocks: vec![Block::new(
                ExecMask(ValueId(0)),
                (0..values.len() as u32).map(ValueId).collect(),
                Terminator::Return,
            )],
            values,
            regions: vec![StructuredNode::Return(BlockId(0))],
            lds_bytes,
            private_words: 0,
            code_consts: None,
            interface: Interface::default(),
        };
        let options = V2Options::for_tests(TargetCaps {
            pin32_stages: 1 << 7,
            profile: SpirvProfile::new(true, false, true, false, true, true),
            ..TargetCaps::for_tests(Width::W32)
        });
        let (pin, remap, physical, convergence) = match model {
            WaveModel::LanePairs => (Some(Width::W32), Remap::PairBy32, [lanes.div_ceil(64) * 32, 1, 1], Convergence::Maximal),
            _ => (None, Remap::IndependentHalves, [lanes, 1, 1], Convergence::Independent),
        };
        let req = RouteRequest {
            model,
            pin,
            remap,
            physical: Some(physical),
            barriers: BarrierTrace(vec![]),
            convergence,
            quad_derivatives: false,
            dead: vec![],
            fp32_mode: EntryFp32Mode::Preserve,
        };
        WavePlan::seal(CertifiedRoute::certify(crate::v2::records_fixture::on_records(m), options, req).unwrap())
    }

    #[test]
    fn wide_vectors_lower_to_arrays_and_validate() {
        for model in [WaveModel::LanePairs] {
            let p = wide_plan(model);
            let enc = Ctx::new(&p).unwrap().run().unwrap_or_else(|e| panic!("{model:?}: {e:?}"));
            let i = insts(&enc.words[5..]);
            let arrays = i.iter().filter(|(o, _)| *o == op::TYPE_ARRAY).count();
            assert!(arrays >= 2, "{model:?}: uvec8 and uvec16 arrays");
            assert!(
                !i.iter().any(|(o, a)| *o == op::TYPE_VECTOR && a[2] > 4),
                "{model:?}: no vector wider than 4"
            );
            if crate::spirv_val::is_available_for("vulkan1.3") {
                crate::spirv_val::validate_words(&enc.words, "vulkan1.3")
                    .unwrap_or_else(|e| panic!("{model:?}: {e}"));
            }
        }
    }

    #[test]
    fn exact_contract_keeps_no_contraction_in_the_entry_body() {
        let p = wide_plan(WaveModel::LanePairs);
        assert_eq!(p.options().float, FloatContract::Exact);
        let c = Ctx::new(&p).unwrap();
        assert!(!c.relaxed() && !c.f.contract_freely && !c.pre.contract_freely);
    }

    #[test]
    fn read_first_keeps_its_block_exec_live_and_emits() {
        let v = ValueId;
        let values = vec![
            value(Ty::Mask, Op::EntryExec),
            value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
            value(Ty::U32, Op::Lane(LaneOp::ReadFirst, Args::new(&[v(1)]))),
            value(
                Ty::Desc(DescKind::Buffer),
                Op::Descriptor(ResourceProvenance::Root {
                    slot: 1,
                    kind: crate::ResourceType::Uav,
                }),
            ),
            value(Ty::Effect, Op::EntryEffect),
            value(Ty::Effect, store(4, 3, 1, 2)),
        ];
        let p = plan_of(values, WaveModel::LanePairs);
        let c = Ctx::new(&p).unwrap();
        assert!(c.live[0], "the store's launch-mask exemption must not hide ReadFirst's exec read");
        let enc = c.run().unwrap_or_else(|e| panic!("{e:?}"));
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
        }
    }

    /// Every lane stores `Count(Ballot(true))` at its `LocalId`: the store's own-lane mask needs no test, the ballot crosses halves.
    fn partial_pair_values() -> Vec<Value> {
        let v = ValueId;
        vec![
            value(Ty::Mask, Op::EntryExec),
            value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
            value(Ty::BOOL, Op::Bits(1)),
            value(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[v(2)]))),
            value(Ty::U32, Op::Mask(MaskOp::Count, Args::new(&[v(3)]))),
            value(Ty::U32, Op::Bits(0)),
            written_image(5),
            value(Ty::Effect, Op::EntryEffect),
            value(Ty::V(Scalar::U32, 4), Op::Compose(vec![v(4); 4])),
            value(Ty::Effect, image_store(7, 6, 1, 8)),
        ]
    }

    #[test]
    fn partial_pairs_gate_absent_halves_and_ballot_only_existing_lanes() {
        for (lanes, low, high) in [(128, false, false), (48, false, true), (80, true, true)] {
            let p = plan_sized(partial_pair_values(), WaveModel::LanePairs, lanes);
            let pairs = p.route().pairs.as_ref().unwrap();
            assert_eq!((pairs.may_be_absent(false), pairs.may_be_absent(true)), (low, high), "{lanes}");
            let enc = Ctx::new(&p).unwrap().run().unwrap_or_else(|e| panic!("{lanes}: {e:?}"));
            let owner = |v| p.host().origin_of(v).map(|o| o.owner);
            let gated = |half: u8| {
                enc.layout.guards.iter().any(|g| {
                    g.step.action == super::super::super::schedule::Action::Store
                        && g.step.lanes == Lanes::Native
                        && owner(g.step.value) == Some(SliceOwner::Slice(half))
                })
            };
            assert_eq!((gated(0), gated(1)), (low, high), "{lanes}: absent halves store under a guard");
            p.check_emission(&enc).unwrap_or_else(|e| panic!("{lanes}: {e:?}"));
            if crate::spirv_val::is_available_for("vulkan1.3") {
                crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap_or_else(|e| panic!("{lanes}: {e}"));
            }
            if high {
                let mut bare = Ctx::new(&p).unwrap().run().unwrap();
                bare.layout.guards.retain(|g| owner(g.step.value) != Some(SliceOwner::Slice(1)));
                assert!(p.check_emission(&bare).is_err(), "{lanes}: the trace must demand the absent half's guard");
            }
        }
    }

    #[test]
    fn lane_pair_coordinates_derive_from_the_full_subgroup_ids() {
        use super::super::types::builtin;
        let p = plan_sized(partial_pair_values(), WaveModel::LanePairs, 80);
        let enc = Ctx::new(&p).unwrap().run().unwrap_or_else(|e| panic!("{e:?}"));
        let i = insts(&enc.words[5..]);
        let has_builtin = |b: u32| {
            i.iter()
                .any(|(o, a)| *o == op::DECORATE && a.get(1) == Some(&super::super::types::dec::BUILT_IN) && a.get(2) == Some(&b))
        };
        assert!(has_builtin(builtin::SUBGROUP_ID), "lane pairs number waves via SubgroupId");
        assert!(
            has_builtin(builtin::SUBGROUP_LOCAL_INVOCATION_ID),
            "lane pairs number lanes via SubgroupLocalInvocationId"
        );
        assert!(
            !has_builtin(builtin::LOCAL_INVOCATION_ID),
            "F508: lane pairs derive LocalId from subgroup ids instead of LocalInvocationId"
        );
        p.check_emission(&enc).unwrap();
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
        }
    }

    /// A fetch-inactive pixel butterfly refuses on a 32-lane host: its subgroup may lack the quads the steps read.
    #[test]
    fn fetch_inactive_pixel_butterflies_refuse_on_32_lane_hosts() {
        use crate::v2::wave::{Wave, build::*};
        let mut b = Build::ps(Width::W64);
        let mut r = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let dpp = |ctrl| LaneOp::Dpp { ctrl, row_mask: 15, bank_mask: 15, bound_ctrl: true, fetch_inactive: true };
        for step in [
            dpp(DppCtrl::Quad(QuadPerm([1, 0, 3, 2]))),
            dpp(DppCtrl::Quad(QuadPerm([2, 3, 0, 1]))),
            dpp(DppCtrl::RowHalfMirror),
            dpp(DppCtrl::RowMirror),
            LaneOp::Permlane16 { cross: true, fetch_inactive: true, bound_ctrl: true },
        ] {
            let a = if matches!(step, LaneOp::Permlane16 { .. }) { Args::new(&[r, zero, zero]) } else { Args::new(&[r, zero]) };
            let moved = b.value(0, Ty::U32, Op::Lane(step, a));
            r = b.value(0, Ty::U32, Op::Int(IntOp::Min { signed: false }, Args::new(&[r, moved])));
        }
        let five = b.value(0, Ty::U32, Op::Bits(5));
        let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[r, five])));
        b.effect(0, |after| export(after, read));
        b.m.verify().unwrap();
        let plan = WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap());
        assert_eq!(plan.model(), WaveModel::LowHalfLaunched);
        let Err(V2Error::Refused(r)) = plan.emit(&crate::v2::emit_spirv::Emitter) else {
            panic!("a host pixel subgroup without guaranteed quads must not lower the butterfly");
        };
        assert!(r.obligation.contains("the host"), "{}", r.obligation);
    }

    #[test]
    fn permlane_without_a_destination_operand_refuses_to_keep_old() {
        let v = ValueId;
        for (fetch_inactive, bound_ctrl) in [(true, true), (true, false), (false, true), (false, false)] {
            let values = vec![
                value(Ty::Mask, Op::EntryExec),
                value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
                value(Ty::U32, Op::Bits(0x7654_3210)),
                value(Ty::U32, Op::Bits(0xfedc_ba98)),
                value(
                    Ty::U32,
                    Op::Lane(
                        LaneOp::Permlane16 { cross: true, fetch_inactive, bound_ctrl },
                        Args::new(&[v(1), v(2), v(3)]),
                    ),
                ),
                value(
                    Ty::Desc(DescKind::Buffer),
                    Op::Descriptor(ResourceProvenance::Root { slot: 1, kind: crate::ResourceType::Uav }),
                ),
                value(Ty::Effect, Op::EntryEffect),
                value(Ty::Effect, store(6, 5, 1, 4)),
            ];
            let p = plan_of(values, WaveModel::LanePairs);
            let r = Ctx::new(&p).and_then(|c| c.run());
            if fetch_inactive || bound_ctrl {
                let enc = r.unwrap_or_else(|e| panic!("fi={fetch_inactive} bc={bound_ctrl}: {e:?}"));
                if crate::spirv_val::is_available_for("vulkan1.3") {
                    crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
                }
            } else {
                let Err(V2Error::Refused(e)) = r else { panic!("keep-old permlane must refuse") };
                assert_eq!(e.obligation, "permlane that keeps its old destination");
            }
        }
    }

    #[test]
    fn wide_vector_constants_keep_high_elements_zero() {
        let p = wide_plan(WaveModel::LanePairs);
        let mut c = Ctx::new(&p).unwrap();
        let k = c.constant(Ty::V(Scalar::U32, 16), 0x0000_0007_0000_0003).unwrap();
        let zero = c.s.uc(0);
        let (three, seven) = (c.s.uc(3), c.s.uc(7));
        let comp = insts(&c.s.globals)
            .into_iter()
            .find(|(o, a)| *o == op::CONSTANT_COMPOSITE && a[1] == k)
            .unwrap();
        assert_eq!(comp.1[2..4], [three, seven]);
        assert!(comp.1[4..].iter().all(|&e| e == zero));
        assert_eq!(comp.1.len(), 2 + 16);
    }

    fn load(space: MemSpace, after: u32, offset: u32) -> Op {
        let Op::Mem(mut a) = store(after, 0, offset, offset) else { unreachable!() };
        a.op = MemOp::Load;
        a.space = space;
        a.descriptor = None;
        a.data = Args::new(&[]);
        a.result = Some(Ty::U32);
        Op::Mem(a)
    }

    #[test]
    fn paired_code_constant_reads_at_uniform_addresses_are_pair_uniform() {
        let v = ValueId;
        let values = vec![
            value(Ty::Mask, Op::EntryExec),
            value(Ty::Effect, Op::EntryEffect),
            value(Ty::U32, Op::Bits(16)),
            value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
            value(Ty::Effect, load(MemSpace::CodeConst, 1, 2)),
            value(Ty::U32, Op::Loaded(EffectId(v(4)))),
            value(Ty::Effect, load(MemSpace::CodeConst, 4, 3)),
            value(Ty::U32, Op::Loaded(EffectId(v(6)))),
            value(Ty::Effect, load(MemSpace::Buffer, 6, 2)),
            value(Ty::U32, Op::Loaded(EffectId(v(8)))),
        ];
        let p = plan_of(values, WaveModel::LanePairs);
        let is_shared = |g: u32| {
            p.host()
                .half_origin
                .iter()
                .find(|o| o.guest == Some(ValueId(g)))
                .is_some_and(|o| o.owner == SliceOwner::Shared)
        };
        assert!(is_shared(5), "an immutable word at a pair-uniform address");
        assert!(!is_shared(7), "a lane-indexed code constant differs between halves");
        assert!(!is_shared(9), "a buffer may change between the halves' loads");
    }

    /// Replay `enc` through the sealed plan's trace as `check_emission` does: the first mismatch.
    fn replay(p: &WavePlan, enc: &Encoded) -> Result<(), super::super::super::schedule::TraceMismatch> {
        let mut trace = super::super::super::schedule::EmissionTrace::new(p, &enc.paired_effects, &enc.layout, enc.words[3]).unwrap();
        let mut scanner = super::super::super::certify::EntryScanner::default();
        let mut words = &enc.words[5..];
        while let Some(&w) = words.first() {
            let (inst, rest) = words.split_at((w >> 16) as usize);
            words = rest;
            trace.observe(inst, scanner.entry())?;
            scanner.observe(inst).unwrap();
        }
        Ok(())
    }

    /// The trace names the rule and instruction an emission breaks; the refusal keeps its ledger obligation.
    #[test]
    fn trace_mismatches_name_the_broken_rule_and_instruction() {
        use super::super::super::schedule::{TraceMismatch, TraceRule};
        let p = wide_plan(WaveModel::LanePairs);
        let enc = Ctx::new(&p).unwrap().run().unwrap();
        replay(&p, &enc).unwrap();
        // B3's failure class: the emitter shares a lane-varying stored value (v3) that F keeps per half.
        let lane_store = plan_of(
            vec![
                value(Ty::Mask, Op::EntryExec),
                value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 1, kind: crate::ResourceType::Uav })),
                value(Ty::Effect, Op::EntryEffect),
                value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
                value(Ty::Effect, store(2, 1, 3, 3)),
            ],
            WaveModel::LanePairs,
        );
        let mut unshared = Ctx::new(&lane_store).unwrap().run().unwrap();
        replay(&lane_store, &unshared).unwrap();
        let low_val = unshared.paired_effects[0].words[0].1;
        let (high_ptr, high_val) = unshared.paired_effects[1].words[0];
        let mut patched = false;
        let mut i = 5;
        while i < unshared.words.len() {
            let wc = (unshared.words[i] >> 16) as usize;
            let opc = (unshared.words[i] & 0xffff) as u16;
            if opc == op::STORE && wc >= 3 && unshared.words[i + 1] == high_ptr && unshared.words[i + 2] == high_val {
                unshared.words[i + 2] = low_val;
                patched = true;
                break;
            }
            i += wc;
        }
        assert!(patched, "high-half OpStore found and rewritten to share low-half value");
        unshared.paired_effects[1].words[0].1 = low_val;
        let Err(mismatch) = replay(&lane_store, &unshared) else { panic!("both halves stored one per-half value") };
        assert_eq!(mismatch.rule, TraceRule::OperandBinding, "{mismatch}");
        let Err(V2Error::Refused(r)) = lane_store.check_emission(&unshared) else { panic!("a shared per-half root certified") };
        assert_eq!(r.obligation, "emitted instructions disagree with the certified effect trace");
        let ungated = plan_of(
            vec![
                value(Ty::Mask, Op::EntryExec),
                value(Ty::Effect, Op::EntryEffect),
                value(Ty::U32, Op::Bits(0)),
                written_image(2),
                value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
                value(Ty::V(Scalar::U32, 4), Op::Compose(vec![ValueId(4); 4])),
                value(Ty::Effect, image_store(1, 3, 4, 5)),
            ],
            WaveModel::LanePairs,
        );
        let mut crossed = Ctx::new(&ungated).unwrap().run().unwrap();
        crossed.paired_effects[1].kind = crossed.paired_effects[0].kind;
        let Err(mismatch) = replay(&ungated, &crossed) else { panic!("the high half bound the low half's image write") };
        let end = insts(&crossed.words[5..]).len() - 1;
        assert_eq!((mismatch.rule, mismatch.instruction), (TraceRule::FunctionEnd, end), "a binding no instruction matched");
        let mut redefined = Ctx::new(&p).unwrap().run().unwrap();
        let body = &insts(&redefined.words[5..]);
        let (at, start) = {
            let (mut at, mut start, mut found) = (0, 5, None);
            for (o, a) in body {
                if *o == op::I_ADD || *o == op::SELECT {
                    found = Some((at, start, a.len() + 1));
                    break;
                }
                at += 1;
                start += a.len() + 1;
            }
            let (at, start, len) = found.expect("an entry arithmetic result");
            let copy = redefined.words[start..start + len].to_vec();
            redefined.words.splice(start + len..start + len, copy);
            (at + 1, start)
        };
        assert!(start > 5);
        assert_eq!(replay(&p, &redefined), Err(TraceMismatch { instruction: at, opcode: body[at - 1].0, rule: TraceRule::Definition }));
    }

    /// Every lane reaches its own place with `access` (value 5): of a table's buffer (view 1), a root view (view 4) or LDS. What is read is
    /// stored. The plan, what is emitted, and the pointers of both halves.
    fn own_places_by(access: Op) -> (WavePlan, Encoded, [u32; 2]) {
        let Op::Mem(a) = &access else { unreachable!() };
        let read = a.result;
        let mut values = vec![
            value(Ty::Mask, Op::EntryExec),
            value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 1, kind: crate::ResourceType::Uav })),
            value(Ty::Effect, Op::EntryEffect),
            value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
            value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv })),
            value(Ty::Effect, access),
        ];
        if let Some(ty) = read {
            values.push(value(ty, Op::Loaded(EffectId(ValueId(5)))));
            values.push(value(Ty::Effect, store(5, 1, 3, 6)));
        }
        let p = plan_of(values, WaveModel::LanePairs);
        let enc = Ctx::new(&p).unwrap().run().unwrap();
        replay(&p, &enc).unwrap();
        let pointers = [0, 1].map(|half: usize| enc.paired_effects[half].words[0].0);
        assert_ne!(pointers[0], pointers[1]);
        (p, enc, pointers)
    }

    fn own_places() -> (WavePlan, Encoded, [u32; 2]) {
        own_places_by(store(2, 1, 3, 3))
    }

    /// Where the instruction `opcode` starts whose operand `at` is `id`.
    fn instruction(words: &[u32], opcode: u16, at: usize, id: u32) -> usize {
        let mut i = 5;
        while words[i] as u16 != opcode || words[i + at] != id {
            i += (words[i] >> 16) as usize;
        }
        i
    }

    #[test]
    fn a_high_half_that_stores_through_the_low_halfs_pointer_is_refused() {
        use super::super::super::schedule::TraceRule;
        let (p, mut enc, [low, high]) = own_places();
        let at = instruction(&enc.words, op::STORE, 1, high);
        enc.words[at + 1] = low;
        enc.paired_effects[1].words[0].0 = low;
        assert_eq!(replay(&p, &enc).unwrap_err().rule, TraceRule::OperandBinding);
        assert!(p.check_emission(&enc).is_err());
    }

    /// Replaces the last operand of the high half's pointer, which stays its own, by that of the low half's: refused for that operand.
    fn crossed_address_is_refused(opcode: u16, access: Op) {
        use super::super::super::schedule::TraceRule;
        let (p, mut enc, pointers) = own_places_by(access);
        let [low, high] = pointers.map(|pointer| {
            let at = instruction(&enc.words, opcode, 2, pointer);
            at + (enc.words[at] >> 16) as usize - 1
        });
        assert_ne!(enc.words[low], enc.words[high]);
        enc.words[high] = enc.words[low];
        assert_eq!(replay(&p, &enc).unwrap_err().rule, TraceRule::OperandBinding, "both halves reach the low half's place");
        assert!(p.check_emission(&enc).is_err());
    }

    /// `op` at the lane's own place of the view `desc`.
    fn at_own_place(op: MemOp, desc: u32, result: Option<Ty>) -> Op {
        let Op::Mem(mut a) = store(2, desc, 3, 3) else { unreachable!() };
        (a.op, a.result) = (op, result);
        if op == MemOp::Load {
            a.data = Args::new(&[]);
        }
        Op::Mem(a)
    }

    #[test]
    fn a_high_half_that_indexes_with_the_low_halfs_dword_is_refused() {
        crossed_address_is_refused(op::ACCESS_CHAIN, at_own_place(MemOp::Store, 1, None));
        crossed_address_is_refused(op::ACCESS_CHAIN, at_own_place(MemOp::Load, 1, Some(Ty::U32)));
        crossed_address_is_refused(op::ACCESS_CHAIN, at_own_place(MemOp::Atomic { op: AtomicOp::Add, returns: false }, 1, None));
    }

    #[test]
    fn a_high_half_that_reads_lds_at_the_low_halfs_dword_is_refused() {
        let Op::Mem(mut a) = at_own_place(MemOp::Load, 1, Some(Ty::U32)) else { unreachable!() };
        (a.space, a.descriptor) = (MemSpace::Lds, None);
        a.address = Address::Lds { address: ValueId(3), offsets: [0, 0] };
        crossed_address_is_refused(op::ACCESS_CHAIN, Op::Mem(a));
    }

    #[test]
    fn a_high_half_that_reads_at_the_low_halfs_card_address_is_refused() {
        crossed_address_is_refused(op::CONVERT_U_TO_PTR, at_own_place(MemOp::Load, 4, Some(Ty::U32)));
    }

    /// The coordinate vector is the high half's own, but is made of the low half's `x`.
    #[test]
    fn a_high_half_whose_coordinate_is_made_of_the_low_halfs_is_refused() {
        use super::super::super::schedule::{EffectKind, TraceRule};
        let p = plan_of(partial_pair_values(), WaveModel::LanePairs);
        let mut enc = Ctx::new(&p).unwrap().run().unwrap();
        replay(&p, &enc).unwrap();
        let coordinates = [0, 1].map(|half: usize| match enc.paired_effects[half].kind {
            EffectKind::Image { coord, .. } => instruction(&enc.words, op::COMPOSITE_CONSTRUCT, 2, coord) + 3,
            kind => panic!("{kind:?}"),
        });
        assert_ne!(enc.words[coordinates[0]], enc.words[coordinates[1]]);
        enc.words[coordinates[1]] = enc.words[coordinates[0]];
        assert_eq!(replay(&p, &enc).unwrap_err().rule, TraceRule::OperandBinding);
    }

    /// B3: lane-pair emission shares exactly F's `PairPlan::shared` data values, so the trace's operand roots never disagree.
    #[test]
    fn paired_uniformity_is_f_pair_sharing() {
        let v = ValueId;
        let mut scalar = load(MemSpace::Scalar, 7, 3);
        if let Op::Mem(a) = &mut scalar {
            a.descriptor = None;
        }
        let values = vec![
            value(Ty::Mask, Op::EntryExec),
            value(Ty::Effect, Op::EntryEffect),
            value(Ty::U32, Op::Bits(16)),
            value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
            value(Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[v(3), v(2)]))),
            value(Ty::Effect, load(MemSpace::CodeConst, 1, 4)),
            value(Ty::U32, Op::Loaded(EffectId(v(5)))),
            value(Ty::Effect, load(MemSpace::CodeConst, 5, 3)),
            value(Ty::U32, Op::Loaded(EffectId(v(7)))),
            value(Ty::Effect, scalar),
            value(Ty::U32, Op::Loaded(EffectId(v(9)))),
            value(Ty::U32, Op::Int(IntOp::Add, Args::new(&[v(6), v(2)]))),
            value(Ty::U32, Op::Int(IntOp::Add, Args::new(&[v(10), v(6)]))),
        ];
        let p = plan_of(values, WaveModel::LanePairs);
        let shared = &p.route().pairs.as_ref().unwrap().shared;
        let host = p.host();
        let is_shared = |g: usize| {
            host.half_origin
                .iter()
                .find(|o| o.guest == Some(ValueId(g as u32)))
                .is_some_and(|o| o.owner == SliceOwner::Shared)
        };
        for (i, x) in p.guest().values.iter().enumerate() {
            match x.ty {
                Ty::Mask => assert!(is_shared(i), "v{i}: masks are whole-wave words in both halves"),
                Ty::Effect => assert!(!is_shared(i) || shared[i], "v{i}: {:?} emitted once but not pair-shared", x.op),
                _ => assert_eq!(is_shared(i), shared[i], "v{i}: {:?}", x.op),
            }
        }
        assert!(is_shared(6) && is_shared(11), "a code constant at a lane-read address");
        assert!(!is_shared(10) && !is_shared(12), "a scalar load at a lane-varying address is per half");
    }

    #[test]
    fn lazy_composite_construct_omits_pack_unpack_when_only_extracted_and_keeps_vector_when_needed() {
        let v = ValueId;
        let u4v = Ty::V(Scalar::U32, 4);
        let root_load = |after: u32, view: u32| {
            Op::Mem(Box::new(MemAccess {
                after: EffectId(v(after)),
                op: MemOp::Load,
                space: MemSpace::Buffer,
                descriptor: Some(v(view)),
                sampler: None,
                address: Address::Offset { index: None, offset: None, soffset: None, constant: 0x1000 },
                data: Args::new(&[]),
                result: Some(u4v),
                format: None,
                dmask: 0,
                flags: MemFlags::default(),
                lanes: ExecMask(v(0)),
                guard: None,
                view: None,
            }))
        };
        let extract_only = plan_of(
            vec![
                value(Ty::Mask, Op::EntryExec),
                value(Ty::Effect, Op::EntryEffect),
                value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 1, kind: crate::ResourceType::Uav })),
                value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
                value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv })),
                value(Ty::Effect, root_load(1, 4)),
                value(u4v, Op::Loaded(EffectId(v(5)))),
                value(Ty::U32, Op::Extract { value: v(6), index: 0 }),
                value(Ty::U32, Op::Extract { value: v(6), index: 2 }),
                value(Ty::U32, Op::Int(IntOp::Add, Args::new(&[v(7), v(8)]))),
                value(Ty::Effect, store(5, 2, 3, 9)),
            ],
            WaveModel::LanePairs,
        );
        let enc1 = Ctx::new(&extract_only).unwrap().run().unwrap();
        let all1 = insts(&enc1.words[5..]);
        let u32_ty1 = all1.iter().find(|(o, a)| *o == op::TYPE_INT && a[1] == 32 && a[2] == 0).map(|(_, a)| a[0]).unwrap();
        let v4u_ty1 = all1.iter().find(|(o, a)| *o == op::TYPE_VECTOR && a[1] == u32_ty1 && a[2] == 4).map(|(_, a)| a[0]);
        if let Some(vt) = v4u_ty1 {
            assert!(
                !all1.iter().any(|(o, a)| *o == op::COMPOSITE_CONSTRUCT && a[0] == vt),
                "extract-only load emits no v4uint OpCompositeConstruct"
            );
            let v4u_ids: Vec<u32> = all1.iter().filter(|(o, a)| a.first() == Some(&vt) && *o != op::TYPE_VECTOR).map(|(_, a)| a[1]).collect();
            assert!(
                !all1.iter().any(|(o, a)| *o == op::COMPOSITE_EXTRACT && v4u_ids.contains(&a[2])),
                "extract-only load emits no v4uint OpCompositeExtract"
            );
        }
        extract_only.check_emission(&enc1).unwrap();
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc1.words, "vulkan1.3").unwrap();
        }

        let vector_used = plan_of(
            vec![
                value(Ty::Mask, Op::EntryExec),
                value(Ty::Effect, Op::EntryEffect),
                value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 1, kind: crate::ResourceType::Uav })),
                value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
                value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv })),
                value(Ty::Effect, root_load(1, 4)),
                value(u4v, Op::Loaded(EffectId(v(5)))),
                value(Ty::U32, Op::Extract { value: v(6), index: 0 }),
                value(Ty::BOOL, Op::Bits(1)),
                value(u4v, Op::Bits(0)),
                value(u4v, Op::Select { condition: v(8), yes: v(6), no: v(9) }),
                value(Ty::Effect, store(5, 2, 3, 7)),
                value(Ty::Effect, store(11, 2, 3, 10)),
            ],
            WaveModel::LanePairs,
        );
        let enc2 = Ctx::new(&vector_used).unwrap().run().unwrap();
        let all2 = insts(&enc2.words[5..]);
        let u32_ty2 = all2.iter().find(|(o, a)| *o == op::TYPE_INT && a[1] == 32 && a[2] == 0).map(|(_, a)| a[0]).unwrap();
        let v4u_ty2 = all2.iter().find(|(o, a)| *o == op::TYPE_VECTOR && a[1] == u32_ty2 && a[2] == 4).map(|(_, a)| a[0]).unwrap();
        let constructs: Vec<u32> = all2
            .iter()
            .filter(|(o, a)| *o == op::COMPOSITE_CONSTRUCT && a[0] == v4u_ty2)
            .map(|(_, a)| a[1])
            .collect();
        assert!(!constructs.is_empty(), "vector Select keeps its v4uint OpCompositeConstruct");
        assert!(
            !all2.iter().any(|(o, a)| *o == op::COMPOSITE_EXTRACT && constructs.contains(&a[2])),
            "Extract still bypasses OpCompositeExtract on the constructed load"
        );
        vector_used.check_emission(&enc2).unwrap();
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc2.words, "vulkan1.3").unwrap();
        }
    }

    #[test]
    fn lane_pairs_mixed_shared_and_varying_compose_store_keeps_per_half_roots() {
        let u2v = Ty::V(Scalar::U32, 2);
        let plan = plan_of(
            vec![
                value(Ty::Mask, Op::EntryExec),
                value(Ty::Effect, Op::EntryEffect),
                value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 1, kind: crate::ResourceType::Uav })),
                value(Ty::U32, Op::Sys(SysValue::LocalId(0))),
                value(Ty::U32, Op::Sys(SysValue::WorkgroupId(0))),
                value(u2v, Op::Compose(vec![ValueId(4), ValueId(3)])),
                value(Ty::Effect, store(1, 2, 3, 5)),
            ],
            WaveModel::LanePairs,
        );
        let enc = Ctx::new(&plan).unwrap().run().unwrap();
        plan.check_emission(&enc).unwrap();
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
        }
    }
}
