use super::emission::divergent_multi_wave;
use super::*;
use crate::v2::contracts::{Encoded, SpirvEmitter, WavePlan};

/// Words of each instruction: its offset, opcode and operands.
fn located(words: &[u32]) -> Vec<(usize, u16, Vec<u32>)> {
    let mut at = 5;
    opcodes(words)
        .into_iter()
        .map(|(op, args)| {
            let start = at;
            at += args.len() + 1;
            (start, op, args)
        })
        .collect()
}

/// The first elected publication of `out`: offsets of its index select, access chain and store.
fn elected(out: &Encoded) -> (usize, usize, usize) {
    let scratch = out.layout.exchange_scratch.expect("scratch");
    let insts = located(&out.words);
    insts
        .iter()
        .find_map(|(chain, op, a)| {
            let (65, &[_, pointer, base, index]) = (*op, a.as_slice()) else { return None };
            let select = insts.iter().find(|(_, op, a)| *op == 169 && a[1] == index).filter(|_| base == scratch)?;
            let store = insts.iter().find(|(_, op, a)| *op == 62 && a[0] == pointer)?;
            Some((select.0, *chain, store.0))
        })
        .expect("an elected publication selects its index")
}

/// Words `guard` puts ahead of the guarded instruction.
const GUARD: usize = 9;

/// Any constant of `ty`.
fn any_constant(insts: &[(usize, u16, Vec<u32>)], ty: u32) -> u32 {
    insts.iter().find(|(_, op, a)| *op == 43 && a[0] == ty).expect("a constant").2[1]
}

/// Puts the instruction at word `at` under `if (condition)`.
fn guard(words: &mut Vec<u32>, at: usize, condition: u32) {
    let (then, merge) = (words[3], words[3] + 1);
    words[3] += 2;
    let insts = located(words);
    let split = insts.iter().take_while(|(i, ..)| *i < at).filter(|(_, op, _)| *op == 248).last().expect("a block").2[0];
    for (i, _, args) in insts.iter().filter(|(_, op, _)| *op == 245) {
        for parent in (3..args.len()).step_by(2).filter(|&k| args[k] == split) {
            words[i + 1 + parent] = merge;
        }
    }
    let after = at + (words[at] >> 16) as usize;
    words.splice(after..after, [2 << 16 | 249, merge, 2 << 16 | 248, merge]);
    words.splice(at..at, [3 << 16 | 247, merge, 0, 4 << 16 | 250, condition, then, merge, 2 << 16 | 248, then]);
}

fn plan_with(m: Module, kind: fn(Exchange) -> bool) -> WavePlan {
    let (plan, _) = emitted(m);
    let sites = &plan.route().exchange.as_ref().unwrap().sites;
    assert!(sites.iter().any(|s| kind(s.exchange)), "{sites:?}");
    plan
}

fn every_kind() -> [(&'static str, WavePlan); 4] {
    [
        ("mask words", plan_with(waterfall(64).0, |e| e == Exchange::MaskWords)),
        ("first lane", plan_with(waterfall(64).0, |e| matches!(e, Exchange::FirstLane { .. }))),
        ("lane scalar", plan_with(read_lane(true).0, |e| matches!(e, Exchange::LaneScalar { .. }))),
        ("lanes", plan_with(read_lane(false).0, |e| matches!(e, Exchange::Lanes { .. }))),
    ]
}

/// Xid 109: NVIDIA can hang at the workgroup barrier after a shared-memory write under `if (elected)`.
#[test]
fn a_scratch_store_under_a_branch_is_refused_for_every_publish_kind() {
    for (name, plan) in every_kind() {
        for select_index in [true, false] {
            let mut out = crate::v2::emit_spirv::Emitter.encode(&plan).unwrap();
            plan.check_emission(&out).unwrap();
            let (select, chain, store) = elected(&out);
            let [condition, word] = [out.words[select + 3], out.words[select + 4]];
            if !select_index {
                out.words[chain + 4] = word;
            }
            guard(&mut out.words, store, condition);
            if crate::spirv_val::is_available_for("vulkan1.3") {
                crate::spirv_val::validate_words(&out.words, "vulkan1.3").unwrap_or_else(|e| panic!("{name}: {e}"));
            }
            assert!(plan.check_emission(&out).is_err(), "{name}, selected index {select_index}: a guarded publish");
        }
    }
}

#[test]
fn a_rendezvous_vote_under_a_branch_is_refused() {
    let (plan, _) = emitted_with(divergent_multi_wave(true), stage_target(1024, 1024, 32768, false, 16384, 128, 128));
    for (name, atomic) in [("clear", 228), ("publish", 241)] {
        let mut out = crate::v2::emit_spirv::Emitter.encode(&plan).unwrap();
        plan.check_emission(&out).unwrap();
        let vote = out.layout.exchange_vote.expect("a divergent multi-wave branch votes");
        let insts = located(&out.words);
        let words: Vec<u32> = insts.iter().filter(|(_, op, a)| *op == 65 && a[2] == vote).map(|(.., a)| a[1]).collect();
        let at = insts.iter().find(|(_, op, a)| *op == atomic && words.contains(&a[if atomic == 228 { 0 } else { 2 }])).expect(name).0;
        let condition = insts.iter().find(|(_, op, _)| *op == 170).expect("a comparison of the entry prologue").2[1];
        let split = insts.iter().take_while(|(i, ..)| *i < at).filter(|(_, op, _)| *op == 248).last().expect("a block").2[0];
        guard(&mut out.words, at, condition);
        if atomic == 241 {
            // The read consumes the publish, so it takes the guarded result through a phi of the merge block.
            let (ty, found, inner, merge) = (out.words[at + 1 + GUARD], out.words[at + 2 + GUARD], out.words[3], out.words[3] - 1);
            let then = merge - 1;
            out.words[3] += 1;
            out.words[at + 2 + GUARD] = inner;
            let head = at + GUARD + 7 + 4;
            assert_eq!(out.words[head - 1], merge, "the merge label ends the guard");
            out.words.splice(head..head, [7 << 16 | 245, ty, found, inner, then, any_constant(&insts, ty), split]);
        }
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&out.words, "vulkan1.3").unwrap_or_else(|e| panic!("{name}: {e}"));
        }
        assert!(plan.check_emission(&out).is_err(), "vote {name}");
    }
}

/// NVIDIA 620.85.02 can crash compiling a mesh shader with a shared atomic whose result nothing reads: a clear is a store of zero, and the read consumes the publish.
#[test]
fn an_unread_vote_atomic_or_a_clear_to_another_value_is_refused() {
    for one_barrier in [false, true] {
        let mut target = stage_target(1024, 1024, 32768, false, 16384, 128, 128);
        target.zero_init_workgroup_memory = one_barrier;
        let (plan, _) = emitted_with(divergent_multi_wave(true), target);
        assert_eq!(plan.host().vote_one_barrier(), one_barrier);
        let out = crate::v2::emit_spirv::Emitter.encode(&plan).unwrap();
        plan.check_emission(&out).unwrap();
        let vote = out.layout.exchange_vote.expect("a divergent multi-wave branch votes");
        let insts = located(&out.words);
        let word = |id: u32| insts.iter().any(|(_, op, a)| *op == 65 && a[1] == id && a[2] == vote);
        let (at, _, clear) = insts.iter().find(|(_, op, a)| *op == 228 && word(a[0])).expect("a vote clear").clone();
        let publish = insts.iter().find(|(_, op, a)| *op == 241 && word(a[2])).expect("a vote publish").2.clone();

        let mut bits = crate::v2::emit_spirv::Emitter.encode(&plan).unwrap();
        bits.words[at + 4] = publish[5];
        assert!(plan.check_emission(&bits).is_err(), "one_barrier={one_barrier}: a slot is cleared to zero");

        let mut rmw = crate::v2::emit_spirv::Emitter.encode(&plan).unwrap();
        let id = rmw.words[3];
        rmw.words[3] += 1;
        rmw.words.splice(at..at + 5, [7 << 16 | 240, publish[0], id, clear[0], clear[1], clear[2], clear[3]]);
        assert!(plan.check_emission(&rmw).is_err(), "one_barrier={one_barrier}: a clear reads nothing back");

        let mut unread = crate::v2::emit_spirv::Emitter.encode(&plan).unwrap();
        let (read, _, args) = insts.iter().find(|(_, op, a)| *op == 197 && a[2..].contains(&publish[1])).expect("the vote read consumes the publish");
        let other = args[2..].iter().position(|&x| x != publish[1]).unwrap();
        unread.words[read + 3 + (1 - other)] = args[2 + other];
        assert!(plan.check_emission(&unread).is_err(), "one_barrier={one_barrier}: a publish whose result nothing reads");
    }
}

#[test]
fn lanes_not_elected_store_to_a_word_of_their_own() {
    for (name, plan) in every_kind() {
        let mut out = crate::v2::emit_spirv::Emitter.encode(&plan).unwrap();
        let (select, ..) = elected(&out);
        let private = out.words[select + 5];
        let (add, _, args) = located(&out.words).into_iter().find(|(_, op, a)| *op == 128 && a[1] == private).unwrap();
        out.words[select + 5] = args[2];
        assert!(plan.check_emission(&out).is_err(), "{name}: one word shared by every lane not elected is a data race");
        out.words[select + 5] = private;
        plan.check_emission(&out).unwrap();
        out.words[add + 4] = args[2];
        assert!(plan.check_emission(&out).is_err(), "{name}: the private word must differ on every invocation");
    }
}

#[test]
fn the_shared_memory_budget_holds_a_private_word_per_invocation() {
    for size in [64, 128, 256] {
        let geometry = ChunkGeometry::new(64, 32, size).unwrap();
        let slot = geometry.scratch_bytes(Exchange::FirstLane { dwords: 1 });
        let total = geometry.total_scratch_bytes(slot).unwrap();
        let slots = geometry.per_wave_bytes(slot).unwrap() * geometry.guest_waves();
        let base = geometry.private_word_base(total).unwrap();
        assert_eq!(base * 4, slots, "private words start past every published slot");
        assert_eq!((base + size) * 4, total, "the last invocation's word is the scratch's last");
    }
}
