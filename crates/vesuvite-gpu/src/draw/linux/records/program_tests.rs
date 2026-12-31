//! Binds of real programs by the plans the compiler made for them, from the title's creation of the pipeline to the push data. The words expected are read off the plan and the tables here, not with the walk.

use std::sync::atomic::Ordering::Relaxed;

use vesuvite_gpu_abi::push_plan::{PlanWord, PushPlan, QUAD_MASK_AT, RootKind, StagePlan, What};
use vesuvite_gpu_abi::view_record::{Content, null, pack};

use super::super::Root;
use super::super::draw::micro_capture_tests::{RecordingMicroCaptureBackend, SimRecordsBind, real_graphics_pipeline_from, title_compute_pipeline};
use super::super::mixed_stage_tests::{ConsoleStage, table_container};
use super::facts;
use super::late::Words;
use super::live_tests::{Bench, address_at};
use super::report::{F, N, counted, faulted};
use crate::descriptor::cardrec::{TableNote, versions};
use crate::pipeline::host::HostPipeline;
use crate::pipeline::interface::Choice;
use crate::pipeline::interface::tests::refuse;
use crate::pipeline::host::captured_shader_tests::{corpus_containers, rtx4090};

const SIZE: u32 = 64 << 10;
const STRIDE: u32 = 16;

fn alone(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_PROGRAM", &format!("draw::linux::records::program_tests::{name}"), |_| ())
}

fn alone_ignored(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_PROGRAM", &format!("draw::linux::records::program_tests::{name}"), |command| {
        command.arg("--ignored");
    })
}

/// A run on the 4090's answers in which records are asked for and run. It begins with the first pipeline, as in the game.
pub(in crate::draw::linux) fn bench() -> Bench {
    let backend = RecordingMicroCaptureBackend::with_caps(rtx4090());
    backend.runs_records.store(true, Relaxed);
    let bench = Bench::over(backend);
    bench.has_the_heap(Some(vesuvite_gpu_abi::BufferId::from_parts(9, 1)));
    bench
}

/// The title has structured views that begin 4, 8 or 12 bytes into their descriptor: three of four here do.
fn address_of(slot: u8, entry: u16) -> u64 {
    0x4_0000_0000 + (u64::from(slot) << 28) + (u64::from(entry) << 16) + 4 * u64::from((entry + 1) % 4)
}

fn slot_of(slot: u8, entry: u16) -> u32 {
    64 + (u32::from(slot) << 8 | u32::from(entry)) % 900
}

/// What a shader is given of such a view: its slot, and from bit 20 on the bytes to its first.
fn slot_word(slot: u8, entry: u16) -> u32 {
    slot_of(slot, entry) | [4, 8, 12, 0][usize::from(entry % 4)] << 20
}

/// Memory whose address and slot say which entry it is of.
fn record(slot: u8, entry: u16) -> Words {
    pack(Content::Memory { address: address_of(slot, entry), size: SIZE.into(), stride: STRIDE, slot: slot_of(slot, entry) }, 1).unwrap()
}

/// Gives every root parameter of `plan` a value: tables of [`record`]s, and views and constants that say their place.
fn set_roots(b: &mut Bench, p: &HostPipeline, plan: &PushPlan) -> Vec<Root> {
    let facts = facts::of(p, plan);
    let stage = plan.first.as_ref().unwrap();
    let mut roots = Vec::new();
    for root in &stage.roots {
        let slot = usize::from(root.slot);
        roots.resize(roots.len().max(slot + 1), Root::None);
        match root.kind {
            RootKind::Table => {
                let count = facts.lens.get(slot).copied().unwrap_or(0).max(1);
                let records: Vec<Words> = (0..count).map(|entry| record(root.slot, entry)).collect();
                let at = b.table(&records);
                let persistent = [&plan.first, &plan.pixel].into_iter().flatten().any(|stage| stage.persistent == Some(root.slot));
                let note = if persistent { TableNote::Version(versions::for_a_bind(records).expect("room")) } else { TableNote::Nothing };
                roots[slot] = Root::Table(if let TableNote::Version(version) = &note { version.card().into() } else { at });
                b.state.set_table(p.compute, root.slot.into(), at, note);
            }
            RootKind::View => {
                // Nothing of the title's is at its own address here, so the bind finds a copy.
                let at = b.buffer(4096, root.slot);
                b.state.set_view(p.compute, root.slot.into(), at, 0);
                roots[slot] = Root::View(crate::shadow::find(at, 1).expect("a copy").gpu(at), 0);
            }
            RootKind::Constants(count) => {
                let words: Vec<u32> = (0..count).map(|k| u32::from(root.slot) << 8 | u32::from(k)).collect();
                b.state.set_constants(p.compute, root.slot.into(), &words, 0);
                roots[slot] = Root::Constants(words);
            }
        }
    }
    roots
}

/// Holds each word the card gets against the plan and the tables of [`set_roots`]; how many words that were.
fn check(bind: &SimRecordsBind, plan: &PushPlan, roots: &[Root]) -> usize {
    let push = &bind.push;
    let mut said = vec![0, 1, 2, 3];
    let mut two = |at: u8, want: u64, what: &dyn std::fmt::Debug| {
        assert_eq!(address_at(push, at.into()), want, "{what:?}");
        said.extend([usize::from(at), usize::from(at) + 1]);
    };
    let mut one = Vec::new();
    for root in &plan.first.as_ref().unwrap().roots {
        match &roots[usize::from(root.slot)] {
            Root::Table(at) => one.push((root.at, *at as u32)),
            Root::View(at, _) => two(root.at, *at, root),
            Root::Constants(words) => one.extend(words.iter().enumerate().map(|(k, &word)| (root.at + k as u8, word))),
            Root::None => unreachable!("every root is set"),
        }
    }
    for word in [&plan.first, &plan.pixel].into_iter().flatten().flat_map(|stage: &StagePlan| &stage.words) {
        let &PlanWord { slot, entry, what, at } = word;
        match what {
            What::Slot => one.push((at, slot_word(slot, entry))),
            What::Records => one.push((at, SIZE / STRIDE)),
            What::Constant { .. } | What::CardAddress => two(at, address_of(slot, entry), word),
            // No view of the title's stands behind these records.
            What::TitleAddress => two(at, address_of(slot, entry), word),
            What::Check { .. } => {}
        }
    }
    for (at, want) in one {
        assert_eq!(push[usize::from(at)], want, "word {at}");
        said.push(at.into());
    }
    said.sort_unstable();
    let sent: Vec<usize> = bind.words.iter().cloned().flatten().map(usize::from).collect();
    assert_eq!(said, sent, "the card gets every word the plan has, and no other");
    said.len()
}

/// Binds `p` with all its roots set and holds the push data against its plan; the words.
fn bind_and_check(b: &mut Bench, p: &HostPipeline) -> usize {
    let plan = p.layout.plan().clone();
    let roots = set_roots(b, p, &plan);
    let list = b.list();
    assert!(b.state.bind(&list, p, p.compute));
    let binds = b.backend.take_records_binds();
    assert_eq!((binds.len(), binds[0].pipeline, binds[0].compute), (1, Some(p.id), p.compute));
    assert_eq!(binds[0].push[usize::from(QUAD_MASK_AT)], if p.compute { 0 } else { 0xf }, "every pixel of a quad");
    assert!(b.state.bind(&list, p, p.compute) && b.backend.take_records_binds().is_empty(), "nothing changed");
    for fault in [F::Walk, F::BadTag, F::Absent, F::NotMemory, F::Structure, F::ShortUncopied, F::Nowhere, F::NoSlot, F::NoOwnTable, F::Table, F::NoVersion, F::ImageUnused] {
        assert_eq!(faulted(fault), 0, "{}: {fault:?}", p.name);
    }
    check(&binds[0], &plan, &roots)
}

#[test]
fn a_program_that_reads_a_table_is_bound_by_the_plan_the_compiler_made() {
    if !alone("a_program_that_reads_a_table_is_bound_by_the_plan_the_compiler_made") {
        return;
    }
    let code = table_container(ConsoleStage::Compute);
    let mut b = bench();
    let title = title_compute_pipeline(&code);
    let p = crate::pipeline::host_pipeline(title).expect("made");
    let words = bind_and_check(&mut b, p);
    assert!(words > 5, "a table and at least one view: {words}");
    assert_eq!((counted(N::Dispatches), counted(N::ListDispatches)), (2, 0));

    // A table bound anew with an empty place: null, and no other view.
    let table = b.table(&[null(0)]);
    b.state.set_table(true, 0, table, TableNote::Nothing);
    let list = b.list();
    let push = b.bind(&list, p)[0].push;
    let slot = p.layout.plan().first.as_ref().unwrap().words.iter().find(|word| word.what == What::Slot).expect("an image");
    assert_eq!(push[usize::from(slot.at)], 0);
}

#[test]
fn a_draw_of_two_stages_is_bound_by_the_joined_plan_of_both() {
    if !alone("a_draw_of_two_stages_is_bound_by_the_joined_plan_of_both") {
        return;
    }
    let code = [ConsoleStage::Vertex, ConsoleStage::Pixel].map(table_container);
    let mut b = bench();
    let part = |kind: u64, code: &[u8]| [kind, code.as_ptr() as u64, code.len() as u64];
    let (_, p) = real_graphics_pipeline_from(&[part(1, &code[0]), part(2, &code[1])]);
    bind_and_check(&mut b, p);
    let plan = p.layout.plan();
    assert!([&plan.first, &plan.pixel].into_iter().all(|stage| stage.as_ref().is_some_and(|stage| !stage.words.is_empty())), "each stage has an image: {plan:?}");
    assert_eq!((counted(N::Draws), counted(N::ListDraws)), (2, 0));
}

#[test]
fn a_run_that_begins_as_the_games_does_gives_records_to_programs_nobody_ever_saw() {
    use crate::pipeline::interface::tests::choice_of;
    if !alone("a_run_that_begins_as_the_games_does_gives_records_to_programs_nobody_ever_saw") {
        return;
    }
    let mut b = bench();
    // By the title's own call.
    let p = crate::pipeline::host_pipeline(title_compute_pipeline(&table_container(ConsoleStage::Compute))).expect("made");
    bind_and_check(&mut b, p);
    assert_eq!((counted(N::Dispatches), counted(N::ListDispatches)), (2, 0));
    // By hash: the first run's first pair; one with a partner nobody ever saw; one that stood on lists until 25 December.
    let first = [("mesh", "8f690b0f5dbbce02"), ("pixel", "271a87c54ac648a5")];
    assert_eq!([false, true].map(|quad| choice_of(&first, quad)), [Choice::Records; 2]);
    assert_eq!(choice_of(&[first[0], ("pixel", "0000000000000000")], false), Choice::Records);
    assert_eq!(choice_of(&[("compute", "970c4fbb3b017c0e")], false), Choice::Records);
}

#[test]
fn a_dispatch_whose_pipeline_its_plan_refused_is_left_out_counted_and_shown() {
    if !alone("a_dispatch_whose_pipeline_its_plan_refused_is_left_out_counted_and_shown") {
        return;
    }
    let container = table_container(ConsoleStage::Compute);
    let mut b = bench();
    // Another digest in the container, so another program.
    let mut refused = container.clone();
    refused[4] ^= 1;
    refuse("compute", &refused);
    let not_made = title_compute_pipeline(&refused);
    assert!(crate::pipeline::host_pipeline(not_made).is_none());
    let list = b.list();
    assert_eq!(crate::pipeline::interface::notice(), None, "nothing is missing yet");
    b.state.set_pipeline(not_made);
    (0..2).for_each(|_| b.state.dispatch(&list, 1, 1, 1, false));
    assert_eq!(counted(N::ListDispatches), 2);
    let left_out = vesuvite_core::faults::snapshot().iter().find(|row| row.name == "on_lists_while_off").map(|row| row.count);
    assert_eq!(left_out, Some(2));
    let missing = ["overlay.left_out_run", "overlay.left_out_why"].map(vesuvite_core::i18n::text);
    assert_eq!(crate::pipeline::interface::notice(), Some(missing), "and the player is told");
    // One on records draws as ever.
    let p = crate::pipeline::host_pipeline(title_compute_pipeline(&container)).expect("made");
    bind_and_check(&mut b, p);
}

/// Other programs hold the card memory the set would lie in: the start ends, and the player is told why.
#[test]
fn a_run_whose_set_has_no_room_on_the_card_does_not_start() {
    use crate::shader_interface::{RefusalKind, stands_with};
    let name = "draw::linux::records::program_tests::a_run_whose_set_has_no_room_on_the_card_does_not_start";
    let asks = |command: &mut std::process::Command| {
        command.env_remove("VSV_LISTS");
    };
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_REFUSED", name, asks) {
        return;
    }
    crate::test_log::listen();
    crate::shader_interface::read_at_start().unwrap();
    let _b = Bench::over(RecordingMicroCaptureBackend::with_caps(rtx4090()));
    let refused = stands_with(None).unwrap_err();
    assert!(refused.kind == RefusalKind::Memory && refused.detail.contains("only RAM has room"), "{refused:?}");
    assert_eq!(refused.player_message(), vesuvite_core::i18n::text("start.no_records_memory"));
    let said = crate::test_log::lines_with("start refused: cannot run records");
    assert!(said.len() == 1 && said[0].contains("only RAM has room"), "{said:?}");
}

/// The start as the game has it, up to the backend's answer: the engine asks for the set by its own number, and a backend by the real one's rules refuses any other than its layout's.
#[test]
fn the_set_the_engine_asks_for_is_the_one_its_pipelines_read() {
    if !alone("the_set_the_engine_asks_for_is_the_one_its_pipelines_read") {
        return;
    }
    let b = bench();
    assert_eq!(crate::pipeline::interface::as_asked(), Ok(()));
    assert_eq!(b.backend.final_slots.load(Relaxed), vesuvite_gpu_abi::FINAL_VIEW_SLOTS);
}

/// `VSV_CORPUS_PATH=<created-shaders.bin> ... -- --ignored draw::linux::records::program_tests`
#[test]
#[ignore = "needs VSV_CORPUS_PATH"]
fn a_gbuffer_pair_and_a_ray_dispatch_of_the_title_are_bound_by_their_own_plans() {
    if !alone_ignored("a_gbuffer_pair_and_a_ray_dispatch_of_the_title_are_bound_by_their_own_plans") {
        return;
    }
    // All three are on the list of the compared ones.
    let mut b = bench();
    let code = corpus_containers(&["8f690b0f5dbbce02", "271a87c54ac648a5", "565cc0b38920b229"]);
    let part = |kind: u64, code: &[u8]| [kind, code.as_ptr() as u64, code.len() as u64];
    let (_, pair) = real_graphics_pipeline_from(&[part(24, &code[0]), part(2, &code[1])]);
    let compute = crate::pipeline::host_pipeline(title_compute_pipeline(&code[2])).expect("made");
    assert!(pair.mesh && pair.stages.len() == 2);
    for p in [pair, compute] {
        let words = bind_and_check(&mut b, p);
        let plan = p.layout.plan();
        let facts = facts::of(p, plan);
        let persistent = [&plan.first, &plan.pixel].into_iter().flatten().any(|stage| stage.persistent.is_some());
        println!("{}: {words} words, {} entries read in memory, picks {:?}, stores {:?}", p.name, facts.in_memory.len(), facts.picks, facts.stores);
        assert!(words <= 64 && facts.in_memory.is_empty() != persistent, "a persistent table is read in memory, and no other");
        assert!(std::ptr::eq(facts, facts::of(p, plan)), "worked out once");
    }
}
