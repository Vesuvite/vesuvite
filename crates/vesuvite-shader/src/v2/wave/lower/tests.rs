mod ballot_add;
mod enclose;
mod exchange;
mod lane_pairs;
mod native_lds;
mod ordered_lds;
mod preserve_mask;
mod remap_and_scratch;
mod threads;
mod uniform_votes;
mod verify;
#[allow(dead_code, reason = "shared with the ordered LDS tests")]
mod workgroup_oracle;

use super::*;
use crate::HwStage;
use crate::v2::cfg::{BlockId, Dominance, Edge, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{
    CertifiedRoute, ComputeLimits, Phase, SpirvEmitter, TargetCaps, V2Error, WaveLowering,
    WaveModel, WavePlan,
};
use crate::v2::driver::Observer;
use crate::v2::emit_spirv::Emitter;
use crate::v2::ir::{ExecMask, HostOp, Input, IntOp, LaneOp, MaskOp, Op, SysValue, Ty, ValueId};
use crate::v2::schedule::WaveSchedule;
use crate::v2::wave::Wave;
use crate::v2::wave::build::*;
use crate::v2::wave::exchange::ExchangePlan;

fn opcodes(words: &[u32]) -> Vec<(u16, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let n = ((words[i] >> 16) as usize).max(1);
        out.push((words[i] as u16, words[i + 1..i + n].to_vec()));
        i += n;
    }
    out
}

fn barrier_triples(words: &[u32]) -> Vec<(u32, u32, u32)> {
    let mut consts = std::collections::HashMap::new();
    let mut out = Vec::new();
    for (o, args) in opcodes(words) {
        if o == 43 && args.len() == 3 {
            consts.insert(args[1], args[2]);
        } else if o == 224 && args.len() == 3 {
            out.push((
                consts[&args[0]],
                consts[&args[1]],
                consts[&args[2]],
            ));
        }
    }
    out
}

fn split_target() -> TargetCaps {
    TargetCaps {
        compute: ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128),
        ..caps(Width::W32, true)
    }
}

fn sparse_first_lane() -> (Module, ValueId) {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let from = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let above = b.value(0, Ty::BOOL, cmp_lt(from, lane));
    let bits = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[above])));
    let sparse = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bits])));
    let body = b.block();
    b.m.blocks[body].exec = ExecMask(sparse);
    b.jump(0, body);
    b.effect_phi(body);
    let first = b.value(body, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
    let two = b.value(body, Ty::U32, Op::Bits(2));
    let slot = b.value(body, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(body, |after| lds_store(after, slot, first));
    b.close_effect_phis();
    b.m.regions = vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(body))];
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();
    (b.m, first)
}

fn emit_and_validate_lane_pairs(m: Module) -> (WavePlan, crate::v2::contracts::Encoded) {
    let mut target = caps(Width::W32, true);
    target.zero_init_workgroup_memory = true;
    let mut o = options(target);
    o.pair_lanes = true;
    let plan = WavePlan::seal(Wave.lower(on_records(m), o).unwrap());
    assert_eq!(plan.model(), WaveModel::LanePairs);
    plan.host().verify().unwrap();
    let enc = Emitter.encode(&plan).unwrap();
    plan.check_emission(&enc).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        plan.emit(&Emitter).unwrap();
    }
    (plan, enc)
}

fn obligation<T>(r: Result<T, V2Error>) -> &'static str {
    match r {
        Err(V2Error::Refused(x)) => x.obligation,
        Err(e) => panic!("not a refusal: {e:?}"),
        Ok(_) => "accepted",
    }
}


fn relower(plan: &WavePlan) -> HostModule {
    lower(clone_module(plan.guest()), plan.guest_execution(), plan.guest_route()).unwrap()
}

fn encode_and_validate(plan: &WavePlan, name: &str) -> Vec<u32> {
    let enc = Emitter.encode(plan).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    plan.check_emission(&enc).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }
    enc.words.to_vec()
}

#[test]
fn w21_one_sided_yes_rendezvous_elides_dead_take_no_not() {
    for wg_x in [128u32, 512u32] {
        let mut b = Build::cs(Width::W64, [wg_x, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let u0 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let pred = b.value(0, Ty::BOOL, cmp_lt(lid, u0));
        let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred])));
        let exec_in = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bal])));
        let cond = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[exec_in])));
        let (yes_b, merge_b) = (b.block(), b.block());
        b.branch(0, cond, yes_b, merge_b);

        b.effect_phi(yes_b);
        let rf = b.value(yes_b, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
        b.jump(yes_b, merge_b);

        b.effect_phi(merge_b);
        let merged = b.phi(merge_b, Ty::U32);
        b.set_phi(merged, vec![(edge_id(0, 1), lid), (edge_id(yes_b, 0), rf)]);
        let off = b.value(merge_b, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
        b.effect(merge_b, |a| lds_store(a, off, merged));
        b.m.lds_bytes = wg_x * 4;
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(yes_b))],
                no: Vec::new(),
                merge: BlockId(merge_b),
            },
            StructuredNode::Return(BlockId(merge_b)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap();

        let opts = crate::v2::contracts::V2Options { disable_opt: true, ..options(split_target()) };
        let plan = WavePlan::seal(Wave.lower(on_records(b.m), opts).unwrap());
        assert_eq!(plan.host().lowered_rendezvous.len(), 1);
        let rv = &plan.host().lowered_rendezvous[0];
        assert!(rv.after_yes.is_none());
        assert_eq!(plan.module().values[rv.take_no.index()].op, Op::Bits(0));
        assert!(
            !plan.module().blocks[0].instructions.iter().any(|&id| matches!(
                plan.module().values[id.index()].op,
                Op::Host(HostOp::BoolLogic { op: BoolOp::Not, .. })
            )),
            "wg_x={wg_x}: 1-sided yes-only rendezvous must not emit dead BoolLogic(Not)"
        );
        assert!(plan.host().verify().is_ok());
        encode_and_validate(&plan, "w21_one_sided_yes_rendezvous_elides_dead_take_no_not");
    }
}

#[test]
fn w21_per_wave_vote_elides_exclusive_mask_any_scratch_store_and_load() {
    let make = |two_sided: bool, extra_cond_use: bool| {
        let mut b = Build::cs(Width::W64, [256, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let u0 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let lid_p1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, one])));
        let pred = b.value(0, Ty::BOOL, cmp_lt(lid, u0));
        let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred])));
        let exec_in = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bal])));
        let cond = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[exec_in])));
        let yes_b = b.block();
        let no_b = two_sided.then(|| b.block());
        let merge_b = b.block();
        b.branch(0, cond, yes_b, no_b.unwrap_or(merge_b));

        b.effect_phi(yes_b);
        let rf_y = b.value(yes_b, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid_p1])));
        b.jump(yes_b, merge_b);

        let no_val = if let Some(nb) = no_b {
            b.effect_phi(nb);
            let rf_n = b.value(nb, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
            b.jump(nb, merge_b);
            rf_n
        } else {
            lid
        };

        b.effect_phi(merge_b);
        let merged = b.phi(merge_b, Ty::U32);
        let other_edge = no_b.map_or_else(|| edge_id(0, 1), |nb| edge_id(nb, 0));
        b.set_phi(merged, vec![(edge_id(yes_b, 0), rf_y), (other_edge, no_val)]);
        let out_val = if extra_cond_use {
            b.value(merge_b, Ty::U32, Op::Select { condition: cond, yes: merged, no: one })
        } else {
            merged
        };
        let off = b.value(merge_b, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
        b.effect(merge_b, |a| lds_store(a, off, out_val));
        b.m.lds_bytes = 1024;
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(yes_b))],
                no: no_b.map_or_else(Vec::new, |nb| vec![StructuredNode::Block(BlockId(nb))]),
                merge: BlockId(merge_b),
            },
            StructuredNode::Return(BlockId(merge_b)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap();
        b.m
    };

    for zero_init in [false, true] {
        let mut target = split_target();
        target.zero_init_workgroup_memory = zero_init;
        for two_sided in [false, true] {
            for disable_opt in [true, false] {
                let opts = crate::v2::contracts::V2Options { disable_opt, ..options(target) };
                let plan = WavePlan::seal(Wave.lower(on_records(make(two_sided, false)), opts).unwrap());
                assert!(plan.host().vote_per_wave());
                assert!(
                    !plan.module().values.iter().any(|v| matches!(
                        v.op,
                        Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { .. }, .. })
                            | Op::Host(HostOp::ScratchLoad { kind: ScratchLoadKind::MaskWords { op: MaskOp::Any, .. }, .. })
                    )),
                    "zero_init={zero_init} two_sided={two_sided} disable_opt={disable_opt}: exclusive MaskWords(Any) scratch must elide"
                );
                assert!(plan.host().verify().is_ok());
                encode_and_validate(&plan, "w21_per_wave_vote_elides_exclusive_mask_any");
            }
        }
        let non_excl = WavePlan::seal(
            Wave.lower(
                on_records(make(false, true)),
                crate::v2::contracts::V2Options { disable_opt: true, ..options(target) },
            )
            .unwrap(),
        );
        assert!(non_excl.host().vote_per_wave());
        assert!(
            non_excl.module().values.iter().any(|v| matches!(
                v.op,
                Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { .. }, .. })
            )),
            "zero_init={zero_init}: non-exclusive MaskWords(Any) must retain ScratchStore"
        );
        assert!(non_excl.host().verify().is_ok());
        encode_and_validate(&non_excl, "w21_per_wave_vote_keeps_non_exclusive_mask_any");
    }
}

#[test]
fn w21_one_sided_rendezvous_elides_preserving_descriptor_phi_select() {
    use crate::ResourceType;
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let u0 = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let hdr_uav = b.value(
        0,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Table {
            slot: 0,
            index: zero,
            bounds: TableBounds::Header,
            kind: ResourceType::Uav,
        }),
    );
    let alt_uav = b.value(
        0,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Table {
            slot: 0,
            index: one,
            bounds: TableBounds::Header,
            kind: ResourceType::Uav,
        }),
    );
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, u0));
    let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred])));
    let exec_in = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bal])));
    let cond = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[exec_in])));
    let (yes_b, merge_b) = (b.block(), b.block());
    b.branch(0, cond, yes_b, merge_b);

    b.effect_phi(yes_b);
    let rf = b.value(yes_b, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
    let lb = b.value(yes_b, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[exec_in])));
    let guarded_uav = b.value(
        yes_b,
        Ty::Desc(DescKind::Buffer),
        Op::Select { condition: lb, yes: alt_uav, no: hdr_uav },
    );
    b.jump(yes_b, merge_b);

    b.effect_phi(merge_b);
    let d_elide = b.value(
        merge_b,
        Ty::Desc(DescKind::Buffer),
        Op::DescriptorPhi(vec![
            (edge_id(0, 1), DescriptorArm::Bound(hdr_uav)),
            (edge_id(yes_b, 0), DescriptorArm::Bound(guarded_uav)),
        ]),
    );
    let d_keep = b.value(
        merge_b,
        Ty::Desc(DescKind::Buffer),
        Op::DescriptorPhi(vec![
            (edge_id(0, 1), DescriptorArm::Bound(hdr_uav)),
            (edge_id(yes_b, 0), DescriptorArm::Bound(alt_uav)),
        ]),
    );
    let merged_rf = b.phi(merge_b, Ty::U32);
    b.set_phi(merged_rf, vec![(edge_id(0, 1), lid), (edge_id(yes_b, 0), rf)]);
    let off = b.value(merge_b, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
    let store_buf = |after, desc, val| {
        Op::Mem(Box::new(MemAccess {
            after,
            op: MemOp::Store,
            space: MemSpace::Buffer,
            descriptor: Some(desc),
            sampler: None,
            address: Address::Offset { index: None, offset: Some(off), soffset: None, constant: 0 },
            data: args(&[val]),
            result: None,
            format: None,
            dmask: 0,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    };
    b.effect(merge_b, |a| store_buf(a, d_elide, merged_rf));
    b.effect(merge_b, |a| store_buf(a, d_keep, lid));
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(yes_b))],
            no: Vec::new(),
            merge: BlockId(merge_b),
        },
        StructuredNode::Return(BlockId(merge_b)),
    ];
    b.close_effect_phis();
    b.m.verify().unwrap();

    let opts = crate::v2::contracts::V2Options { disable_opt: true, ..options(split_target()) };
    let plan = WavePlan::seal(Wave.lower(on_records(b.m), opts).unwrap());
    assert_eq!(plan.host().lowered_rendezvous.len(), 1);
    let take_yes = plan.host().lowered_rendezvous[0].take_yes;
    assert!(
        matches!(plan.module().values[d_elide.index()].op, Op::DescriptorPhi(_)),
        "preserving DescriptorPhi must elide Select(take_yes, raw_phi, hdr_val)"
    );
    assert!(
        matches!(
            plan.module().values[d_keep.index()].op,
            Op::Select { condition, no, .. } if condition == take_yes && no == hdr_uav
        ),
        "non-preserving DescriptorPhi must keep Select(take_yes, raw_phi, hdr_val)"
    );
    assert!(plan.host().verify().is_ok());
    encode_and_validate(&plan, "w21_one_sided_rendezvous_elides_preserving_descriptor_phi_select");
}
