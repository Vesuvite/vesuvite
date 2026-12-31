use vesuvite_gpu_abi::view_record::pack;
use vesuvite_shader::RootType;
use vesuvite_perf_format::v1::BindingSourceKind::{ResourceHeap, TableCbv, TableSrv};
use vesuvite_perf_format::v1::{PickedRecord, PipelineInputSample, RecordsBindSnapshot, RecordsNull, RootParameterSnapshot, StageModuleSnapshot};

use super::super::super::types::StageRole;
use super::super::fixture::{Case, reads, set, stage, stage_plan};
use super::super::plan::{Word, under_records};
use super::*;
use crate::veprof_replay::types::ReplayPlan;

pub(super) const CS: StageRole = StageRole::Compute;
/// In the title's graphics heap, whose memory the card has at the same address.
pub(super) const HEAP: u64 = 0x2100_0000;
/// Memory the title places itself, which the card has in a copy.
const ELSEWHERE: u64 = 0x1_2000_0000;
pub(super) const IMAGE: u64 = 0x4000_0000_0500_6821;

pub(super) fn compared(judged: &Judged, kind: &str) -> usize {
    Judged::times(&judged.compared, kind)
}

pub(super) fn open(judged: &Judged, kind: &str) -> usize {
    Judged::times(&judged.open, kind)
}

pub(super) struct Draw {
    pub(super) lists: ReplayPlan,
    pub(super) set: RecordsSet,
    pub(super) sample: PipelineInputSample,
}

fn root(slot: u32, kind: RootParameterKind, title_address: u64, constants: Vec<u32>) -> RootParameterSnapshot {
    RootParameterSnapshot { slot, kind: kind as i32, title_address, constants }
}

pub(super) fn memory(address: u64, size: u64, stride: u32, slot: u32) -> Vec<u32> {
    pack(Content::Memory { address, size, stride, slot }, 1).unwrap().to_vec()
}

pub(super) fn image(number: u32, slot: u32, title: u64) -> Vec<u32> {
    pack(Content::Numbered { number, slot }, 3 << KEY_KIND | title & low(40)).unwrap().to_vec()
}

impl Draw {
    /// A draw that takes every kind of word and picks memory, an image and an empty place, as the game writes it.
    pub(super) fn right() -> Self {
        let mut case = Case::compute();
        let idx = case.buffer(HEAP, vec![0; 256]);
        let (view, block, off) = (case.bytes(idx, 0, 64, 0, 4), case.bytes(idx, 64, 64, 0, 0), case.bytes(idx, 128, 72, 8, 4));
        let shown = case.image(2, 2, &[[0.0; 4]; 4]);
        case.at(CS, TableSrv, 1, 0, view);
        case.at(CS, TableCbv, 1, 1, block);
        case.null(CS, 1, 2);
        case.at(CS, TableSrv, 1, 3, off);
        case.at(CS, TableSrv, 0, 0, view);
        case.at(CS, ResourceHeap, 0, 9, off);
        case.at(CS, ResourceHeap, 0, 10, shown);
        case.root_view(CS, 2, idx, 32, 0);
        case.user_data(CS, &[(3, RootType::Constants, 0, 5), (3, RootType::Constants, 1, 77)]);
        let wanted = [(1, 0, What::Slot), (1, 0, What::Records), (1, 0, What::TitleAddress), (1, 1, What::Constant { end: 16 }), (1, 2, What::Slot), (1, 3, What::Slot)];
        let set = set(vec![stage(CS, stage_plan(Side::Compute, Some(0), &wanted), reads(&[]))]);
        let roots = vec![
            root(0, RootParameterKind::Table, 0x2001_0000, vec![]),
            root(1, RootParameterKind::Table, HEAP + 0x1_0000, vec![]),
            root(2, RootParameterKind::View, HEAP + 32, vec![]),
            root(3, RootParameterKind::Constants, 0, vec![5, 77]),
        ];
        let picked = [(9, memory(HEAP + 136, 64, 4, 703)), (10, image(1, 704, IMAGE)), (11, vec![0; 8])];
        let shown = v1::BoundResourceInput { source: ResourceHeap as i32, resource_kind: ResourceKind::Texture2d as i32, table_slot_offset: 10, title_gpu_va: IMAGE, ..Default::default() };
        let raw = |source, root_slot, table_slot_offset| v1::BoundResourceInput { source: source as i32, resource_kind: ResourceKind::Buffer as i32, root_slot, table_slot_offset, title_gpu_va: HEAP + 136, ..Default::default() };
        let mut draw = Self { lists: case.0, set, sample: PipelineInputSample { bindings: vec![shown, raw(TableSrv, 1, 3), raw(ResourceHeap, 0, 9)], ..Default::default() } };
        draw.sample.records = Some(draw.as_the_game(roots, &[(0, 700), (3, 703)]));
        let records = draw.records();
        records.picked = picked.map(|(place, words)| PickedRecord { place, words }).to_vec();
        records.nulls = vec![RecordsNull { stage: role_proto(CS) as i32, source: ResourceHeap as i32, root_slot: 0, entry: 11 }];
        draw
    }

    /// What the game records of a bind that does what the replay's own form says, at the title's addresses and with `slots` by entry of table 1.
    pub(super) fn as_the_game(&self, roots: Vec<RootParameterSnapshot>, slots: &[(u16, u32)]) -> RecordsBindSnapshot {
        let form = *under_records(&self.lists, &self.set).expect("a form").records.expect("records");
        let title = |place: Place| match place {
            Place::Zeros => ZEROS.at,
            Place::Buffer { idx, at } => self.lists.buffers[idx].title_gpu_va + at,
        };
        let mut push = vec![0; 64];
        push[0] = 0x978_0000;
        for (&at, &word) in &form.push {
            push[usize::from(at)] = match word {
                Word::Plain(value) => value,
                Word::Slot(View::Memory { title, .. }) => {
                    let entry = self.set.stages[0].plan.words.iter().find(|w| w.at == at).expect("a word of the plan").entry;
                    slots.iter().find(|(of, _)| *of == entry).expect("a slot").1 | start_in_descriptor(title) << START_SHIFT
                }
                Word::Slot(_) => 0,
                Word::Low(place) => title(place) as u32,
                Word::High(place) => (title(place) >> 32) as u32,
                Word::Table(slot) => roots.iter().find(|r| r.slot == u32::from(slot)).expect("the table's root").title_address as u32,
            };
        }
        let module = |s: &super::super::plan::RecordsStage| {
            let (mut plan, bytes) = (Vec::new(), s.spirv_words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
            s.plan.encode(&mut plan);
            StageModuleSnapshot { stage: role_proto(s.role) as i32, module_sha256: content_hash(&bytes).to_vec(), push_plan_sha256: content_hash(&plan).to_vec(), push_plan: plan, ..Default::default() }
        };
        RecordsBindSnapshot {
            revision: INTERFACE_REVISION,
            roots,
            push,
            first_end: form.first.end.into(),
            pixel_start: if form.pixel.is_empty() { 64 } else { form.pixel.start.into() },
            modules: self.set.stages.iter().map(module).collect(),
            ..Default::default()
        }
    }

    pub(super) fn records(&mut self) -> &mut RecordsBindSnapshot {
        self.sample.records.as_mut().expect("a draw on records")
    }

    pub(super) fn judged(&self) -> Judged {
        judge(&self.sample, &self.lists, Some(&self.set)).expect("a draw on records")
    }

    /// The place in push data of what the plan takes from entry `entry` of table 1.
    pub(super) fn at(&self, entry: u16, kind: Kind) -> usize {
        self.set.stages[0].plan.place(1, entry, kind).expect("a word").into()
    }

    /// The one fault found in the draw after `change`.
    #[track_caller]
    fn fault(change: impl FnOnce(&mut Self)) -> String {
        let mut draw = Self::right();
        change(&mut draw);
        let judged = draw.judged();
        assert_eq!(judged.wrong.len(), 1, "{:#?}", judged.wrong);
        assert!(judged.verdict().unwrap_err().contains("WRONG 1: "));
        judged.wrong[0].clone()
    }
}

#[test]
fn what_the_game_writes_for_the_titles_bind_is_right() {
    let judged = Draw::right().judged();
    assert_eq!(judged.wrong, Vec::<String>::new());
    assert_eq!(judged.modules, ["module Compute: the game's"]);
    for kind in ["addresses of constants", "root views", "root constants", "tables", "starts", "counts", "title addresses", "slots", "addresses in picked records", "strides in picked records", "keys", "push plans"] {
        assert!(compared(&judged, kind) > 0, "{kind}: {:?}", judged.compared);
    }
    assert_eq!(compared(&judged, "slots by the view they name"), 2, "entry 3 of table 1 and place 9 show one view");
    assert_eq!((open(&judged, "slot numbers no second place names"), open(&judged, "records read in a table's memory")), (2, 1));
    assert!(judge(&PipelineInputSample::default(), &Case::compute().0, None).is_none(), "a recording of the lists has no such words");
}

/// The tester's case: the replay lays its own bind, so before this both were replayed right and equal.
#[test]
fn a_word_the_game_wrote_16_bytes_off_is_named() {
    let constant = Draw::fault(|d| {
        let at = d.at(1, Kind::Constant);
        d.records().push[at] += 16;
    });
    assert!(constant.contains("entry 1 of table 1") && constant.ends_with("the game has 0x21000050, the title's side 0x21000040"), "{constant}");
    let record = Draw::fault(|d| d.records().picked[0].words = memory(HEAP + 136 + 16, 64, 4, 703));
    assert_eq!(record, "place 9 of the view heap, address: the game has 0x21000098, the title's side 0x21000088");
    let view = Draw::fault(|d| {
        let at = d.set.stages[0].plan.roots[2].at;
        d.records().push[usize::from(at)] += 16;
    });
    assert!(view.contains("root parameter 2") && view.ends_with("the game has 0x21000030, the title's side 0x21000020"), "{view}");
}

#[test]
fn every_other_wrong_word_is_named_with_its_place_and_both_values() {
    let push = |entry: u16, kind: Kind, value: u32| {
        Draw::fault(|d| {
            let at = d.at(entry, kind);
            d.records().push[at] = value;
        })
    };
    for (said, says) in [
        (push(0, Kind::Slot, 0), "slot 0, which no view gets"),
        (push(0, Kind::Slot, UNMADE_SLOT), "slot 1, which no view gets"),
        (push(2, Kind::Slot, 9), "the game has 0x9, the title's side 0x0"),
        (push(3, Kind::Slot, 703), "start: the game has 0x0, the title's side 0x8"),
        (push(0, Kind::Slot, 704), "the same slot"),
        (push(3, Kind::Slot, 704 | 8 << START_SHIFT), "the same slot"),
        (push(0, Kind::Records, 15), "the game has 0xf, the title's side 0x10"),
        (push(0, Kind::TitleAddress, HEAP as u32 + 4), "the game has 0x21000004, the title's side 0x21000000"),
    ] {
        assert!(said.contains(says), "{said}");
    }
    let root = |slot: usize, value: u32| {
        Draw::fault(|d| {
            let at = d.set.stages[0].plan.roots[slot].at;
            d.records().push[usize::from(at)] = value;
        })
    };
    assert!(root(3, 6).contains("constant 0 of root parameter 3): the game has 0x6, the title's side 0x5"));
    assert!(root(1, HEAP as u32).contains("(root parameter 1, Table): the game has 0x21000000, the title's side 0x21010000"));
    assert!(Draw::fault(|d| d.records().first_end -= 1).starts_with("the first stage's end"));
    assert!(Draw::fault(|d| d.records().push[3] = 1).starts_with("word 3"));
}

#[test]
fn a_picked_record_is_the_captured_view_word_by_word() {
    let picked = |n: usize, words: Vec<u32>| Draw::fault(|d| d.records().picked[n].words = words);
    let at = HEAP + 136;
    for (said, says) in [
        (picked(0, memory(at, 32, 4, 703)), "bytes: the game has 0x20, the title's side 0x40"),
        (picked(0, memory(at, 64, 8, 703)), "stride: the game has 0x8, the title's side 0x4"),
        (picked(0, memory(at, 64, 4, 700)), "the same slot"),
        (picked(0, memory(at, 64, 4, 0)), "slot 0, which no view gets"),
        (picked(0, vec![0; 8]), "NoTag"),
        (picked(0, vec![0; 3]), "the game has 3 words"),
        (picked(1, image(1, 704, IMAGE + 1)), "key: the game has 0x5006822, the title's side 0x5006821"),
        (picked(1, image(1, 0, IMAGE)), "slot 0, which no view gets"),
        (picked(1, memory(at, 64, 4, 705)), "Memory"),
        (picked(2, memory(at, 64, 4, 705)), "Null"),
    ] {
        assert!(said.starts_with("place ") && said.contains(says), "{said}");
    }
    assert!(Draw::fault(|d| d.records().nulls.clear()).contains("nor names the place empty"));
    for word in 0..8 {
        let mut words = vec![0; 8];
        words[word] = 703;
        assert!(picked(2, words).contains("an empty place, all of whose words are 0"), "word {word}: a shader reads it without looking for the tag");
    }
}

#[test]
fn what_a_copy_or_a_room_of_the_layers_holds_is_counted_and_not_called_right() {
    let mut draw = Draw::right();
    draw.lists.buffers[0].title_gpu_va = ELSEWHERE;
    let (constant, address) = (draw.at(1, Kind::Constant), draw.at(0, Kind::TitleAddress));
    let records = draw.records();
    records.roots[2].title_address = ELSEWHERE + 32;
    (records.push[address], records.push[address + 1]) = (ELSEWHERE as u32, (ELSEWHERE >> 32) as u32);
    records.push[constant] = 0x4000_0040;
    let root_view = usize::from(stage_plan(Side::Compute, None, &[]).roots[2].at);
    records.push[root_view] = 0x4000_0020;
    records.picked[0].words = memory(0x4000_0088, 64, 4, 703);
    records.push[4] = LAYERS_ROOMS.at as u32 + 32;
    let judged = draw.judged();
    assert_eq!(judged.wrong, Vec::<String>::new());
    assert_eq!((open(&judged, "addresses in a copy of the layer's"), open(&judged, "tables in a room of the layer's")), (3, 1));
    assert!(compared(&judged, "addresses of constants") == 0);
    assert!(judged.unread.len() == 1 && judged.line().contains("word 4 (root parameter 0, Table) is a copy at 0x2b950020 of the title's table at 0x20010000"), "{}", judged.line());
    // Next to the title's own address, and among its windows, no copy lies.
    for wrong in [ELSEWHERE + 64 + 16, HEAP] {
        let records = draw.records();
        (records.push[constant], records.push[constant + 1]) = (wrong as u32, (wrong >> 32) as u32);
        assert_eq!(draw.judged().wrong.len(), 1, "{wrong:#x}");
    }
}

#[test]
fn a_recording_that_cannot_be_read_is_no_right_one() {
    for (change, says) in [
        ((|r| r.revision += 1) as fn(&mut RecordsBindSnapshot), "revision"),
        (|r| r.modules.clear(), "names no module"),
        (|r| drop(r.push.pop()), "63 words"),
        (|r| drop(r.roots.remove(1)), "nothing recorded of the parameter"),
        (|r| r.modules[0].push_plan_sha256[0] ^= 1, "another hash"),
    ] {
        assert!(Draw::fault(|d| change(d.records())).contains(says), "{says}");
    }
    let mut other = Draw::right();
    other.set.stages[0].spirv_words.push(1);
    let judged = other.judged();
    assert!(judged.wrong.is_empty() && open(&judged, "modules") == 1 && judged.modules[0].contains("ANOTHER than the game ran"));
    let ends = Draw::fault(|d| d.set.stages[0].plan = stage_plan(Side::Compute, Some(0), &[(1, 1, What::Constant { end: 32 })]));
    assert!(ends.starts_with("the push plan of Compute"), "{ends}");
}

#[test]
fn the_verdict_on_the_records_stands_apart_from_the_one_on_the_outputs() {
    let partly = Draw::right().judged();
    let all = Judged { open: Tally::new(), ..partly.clone() }.line();
    let mut draw = Draw::right();
    draw.records().push[3] = 1;
    let wrong = format!("case on card: {}", draw.judged().verdict().unwrap_err());
    let said = verdicts([("a", all.as_str()), ("p", partly.line().as_str()), ("b", wrong.as_str()), ("c", "padded constants")].into_iter());
    assert!(said.starts_with(ARE_THEY_RIGHT) && said.contains("1 draws right in every part, 1 with nothing wrong but parts that are not comparable, 1 wrong"), "{said}");
    for line in ["\n  right a: ", "\n  not all comparable p: ", "\n  WRONG b: "] {
        assert!(said.contains(line), "{line:?} in {said}");
    }
    assert_eq!(verdicts([("c", "padded constants")].into_iter()), "");
}

#[test]
fn words_records_slots_and_modules_are_counted_apart() {
    let line = Draw::right().judged().line();
    for part in [": words: ", "; records: ", "; slot numbers: ", "; modules: 1 right [1 push plans]"] {
        assert!(line.contains(part), "{part:?} in {line}");
    }
    assert!(line.contains(" right [") && line.contains(" not comparable [") && line.ends_with("; WRONG none, NOT ALL COMPARABLE"), "{line}");
}

#[test]
fn a_turn_that_watches_the_loops_compares_no_module() {
    let draw = Draw::right();
    let judged = judge_run(&draw.sample, &draw.lists, Some(&draw.set), true).unwrap();
    assert_eq!((judged.wrong.len(), judged.compared.get(&Part::Modules), open(&judged, WATCHED)), (0, None, 1), "even a module of the same hash");
    assert_eq!(judged.modules, ["module Compute: not compared: translated with the loop report"]);
    assert!(judged.line().ends_with("NOT ALL COMPARABLE"));
}

/// Two places that name one slot show nothing unless both say which view they mean.
#[test]
fn a_slot_is_compared_only_by_what_both_places_know() {
    let of = |change: &dyn Fn(&mut Vec<v1::BoundResourceInput>)| {
        let mut draw = Draw::right();
        change(&mut draw.sample.bindings);
        let judged = draw.judged();
        assert_eq!(judged.wrong, Vec::<String>::new());
        (compared(&judged, "slots by the view they name"), open(&judged, NAMED_BLINDLY))
    };
    assert_eq!(of(&|_| {}), (2, 0));
    assert_eq!(of(&|b| b[1].dxgi_format = DXGI_R32_TYPELESS), (2, 0), "both are without a format");
    assert_eq!(of(&|b| drop(b.remove(1))), (0, 2), "one place has no binding, so no format");

    let draw = Draw::right();
    let twice = |bounds: [Option<(u64, u32)>; 2]| {
        let judged = with_the_titles_side(&draw.lists, |title| {
            let mut judge = Judge::new(draw.sample.records.as_ref().unwrap(), &draw.sample, &draw.lists, title, false);
            judge.part = Part::Slots;
            for (place, bound) in ["one", "other"].into_iter().zip(bounds) {
                judge.slot(place, None, 704, View::Image { slot: 0 }, bound);
            }
            judge.slots_as_a_whole();
            Ok(judge.out)
        });
        let judged = judged.unwrap();
        assert_eq!(judged.wrong, Vec::<String>::new());
        (compared(&judged, "slots by the view they name"), open(&judged, NAMED_BLINDLY))
    };
    assert_eq!(twice([Some((IMAGE, 28)), Some((IMAGE, 28))]), (2, 0));
    for less in [None, Some((0, 28)), Some((IMAGE, 29)), Some((IMAGE, 0))] {
        assert_eq!(twice([Some((IMAGE, 28)), less]), (0, 2), "{less:?}");
        assert_eq!(twice([less, Some((IMAGE, 28))]), (0, 2), "{less:?}");
    }
    assert_eq!(twice([Some((0, 28)); 2]), (0, 2), "nobody knows the address");
}

type Kinds = &'static [&'static str];

const OF_A_SLOT: Kinds = &["slot numbers no second place names", NAMED_BLINDLY, "slots nobody made for constants", "starts in a copy of the layer's", "starts of memory whose title address is not recorded"];
const OF_AN_ADDRESS: Kinds = &["addresses in a copy of the layer's", "addresses of memory whose title address is not recorded"];

/// What word `at` of the push data is: the begin of the judge's name for its place, its field, and why a wrong one may stay unseen. `None` for a word no stage reads.
fn push_field(plans: &[StagePlan], at: u8) -> Option<(String, &'static str, Kinds)> {
    let has = |from: u8, words: u8| (from..from + words).contains(&at);
    let named = |from: u8| format!("word {from} (");
    if let Some(root) = plans.first().and_then(|plan| plan.roots.iter().find(|r| has(r.at, r.kind.words()))) {
        let (field, kinds): (_, Kinds) = match root.kind {
            RootKind::Table => ("root table", &["tables in a room of the layer's", tables::UNNAMED]),
            RootKind::View => ("root view", OF_AN_ADDRESS),
            RootKind::Constants(_) => ("root constant", &[]),
        };
        return Some((named(root.at), field, kinds));
    }
    let word = plans.iter().flat_map(|plan| &plan.words).find(|w| has(w.at, w.what.kind().words()))?;
    let (field, kinds): (_, Kinds) = match word.what {
        What::Slot => ("slot word", OF_A_SLOT),
        What::Constant { .. } => ("address of constants", &["addresses in a copy of the layer's", "addresses of memory whose title address is not recorded", "constants shorter than the shader reads, in a copy with zeros behind"]),
        What::Records => ("count", &[]),
        What::TitleAddress => ("title address", &["addresses of memory whose title address is not recorded"]),
        What::CardAddress => ("card address", OF_AN_ADDRESS),
        What::Check { .. } => return None,
    };
    Some((named(word.at), field, kinds))
}

/// The same of word `word` of a picked record.
fn record_field(words: &[u32], word: usize) -> (&'static str, Kinds) {
    let content = <[u32; 8]>::try_from(words).map(unpack);
    match (content, word) {
        (Ok(Ok((Content::Memory { .. }, _))), 0 | 1) => ("address in a record", OF_AN_ADDRESS),
        (Ok(Ok((Content::Memory { .. }, _))), 2) => ("bytes in a record", &[]),
        (Ok(Ok((Content::Memory { .. }, _))), 3) => ("shape of a record of memory", &[]),
        (Ok(Ok((Content::Numbered { .. }, _))), 0 | 1 | 3) => ("address and shape of an image's record", &[]),
        (Ok(Ok((Content::Numbered { .. }, _))), 2) => ("number of an image", &["numbers of images"]),
        (Ok(Ok((Content::Memory { .. } | Content::Numbered { .. }, _))), 4) => ("slot in a record", OF_A_SLOT),
        (Ok(Ok((Content::Memory { .. } | Content::Numbered { .. }, _))), 6 | 7) => ("key", &["keys"]),
        (Ok(Ok((Content::Memory { .. } | Content::Numbered { .. }, _))), _) => ("tag", &[]),
        // The key of a null record names no view that a shader reads.
        (Ok(Ok((Content::Null, _))), 6 | 7) => ("key of a null record", &["keys"]),
        _ => ("empty place", &[]),
    }
}

/// Word `word` of a record in a table: as in a picked one, and further reasons where no shader reads the record itself.
fn table_field(words: &[u32], word: usize) -> (&'static str, Vec<&'static str>) {
    let (field, kinds) = record_field(words, word);
    let more = [tables::NO_VIEW, tables::LEFTOVERS, tables::PLACELESS, tables::PADDED, tables::STRIDE_UNKNOWN];
    (field, kinds.iter().copied().chain(more).collect())
}

#[test]
fn every_field_has_its_own_reason_to_stay_unseen() {
    let draw = Draw::right();
    let plans = [draw.set.stages[0].plan.clone()];
    let field = |at: usize| push_field(&plans, at as u8).expect("a word of the plan");
    assert_eq!((field(draw.at(3, Kind::Slot)).1, field(draw.at(1, Kind::Constant) + 1).1, field(draw.at(0, Kind::Records)).2.len()), ("slot word", "address of constants", 0));
    assert_eq!(field(4), ("word 4 (".into(), "root table", &["tables in a room of the layer's", tables::UNNAMED] as Kinds));
    assert!(push_field(&plans, 63).is_none());
    let records = draw.sample.records.as_ref().unwrap();
    let of = |n: usize, word: usize| record_field(&records.picked[n].words, word);
    assert_eq!((of(0, 2).0, of(1, 2).0, of(2, 4)), ("bytes in a record", "number of an image", ("empty place", &[] as Kinds)));
}

/// Every word of a real recording with one bit turned is a fault, or its own field says there why it is not comparable; as recorded there is no fault.
#[test]
#[ignore = "reads the captures in VSV_VEPROF_SWEEP and the catalogs; opens no GPU"]
fn a_real_recording_is_right_and_every_turned_word_of_it_is_not() {
    use crate::veprof_replay::translate::run_float_contracts;
    use crate::veprof_replay::types::{ReplayEnvConfig, ReplayMode, TargetId};
    use crate::{Coverage, LiveInputs, select_dev_cases, synthetic_census_profiles};

    assert!(!crate::gpu::records_host::on_records(), "it asks for the lists' plans: VSV_SHADER_INTERFACE must not say records");
    let cfg = ReplayEnvConfig::from_process_env(ReplayMode::Diff).unwrap_or_else(|e| panic!("{e}"));
    let inputs = LiveInputs::load_unpinned(&cfg.sweep_paths, cfg.unpinned_max_gib).unwrap_or_else(|e| panic!("{e}"));
    let profiles = synthetic_census_profiles();
    let cov = Coverage::freeze_diff(&inputs, &profiles, run_float_contracts(&profiles));
    let (validated, strings) = (inputs.validated(), inputs.string_tables());
    // By field: words turned, found wrong, and not comparable for a reason of that field's own at that very place.
    let (mut draws, mut fields, mut blind, mut unread, mut wrong) = (0, BTreeMap::<&str, [usize; 3]>::new(), Vec::new(), 0, Vec::new());
    for admitted in select_dev_cases(&cov.plan, &cfg.only_filters).unwrap_or_else(|e| panic!("{e}")) {
        let from = &admitted.candidate;
        let sample = &validated[from.capture_index].samples[from.capture_sample_ordinal];
        let Some(records) = &sample.records else { continue };
        draws += 1;
        let lists = match cov.replay_plan(admitted, TargetId::Rtx4090W32, &validated, &strings, &profiles) {
            Ok(plan) => {
                println!("{}: {}", from.case_id, plan.recorded.as_ref().expect("a verdict on the recording"));
                plan
            }
            Err(why) => {
                wrong.push(why);
                continue;
            }
        };
        let mut turn = |place: &str, field: &'static str, kinds: &[&'static str], name: String, change: &dyn Fn(&mut RecordsBindSnapshot)| {
            let mut other = sample.clone();
            change(other.records.as_mut().expect("records"));
            let judged = judge(&other, &lists, None).expect("records");
            let count = fields.entry(field).or_default();
            count[0] += 1;
            if !judged.wrong.is_empty() {
                count[1] += 1;
            } else if judged.open_at.iter().any(|(at, kind)| at.starts_with(place) && kinds.contains(kind)) {
                count[2] += 1;
            } else {
                blind.push(format!("{field}: {name}"));
            }
        };
        let plans: Vec<StagePlan> = records.modules.iter().map(|m| StagePlan::decode(&m.push_plan).expect("a push plan")).collect();
        for at in (usize::from(ROOTS_AT)..records.first_end as usize).chain(records.pixel_start as usize..records.push.len()) {
            let Some((place, field, kinds)) = push_field(&plans, at as u8) else {
                unread += 1;
                continue;
            };
            for bit in [0, 4, 31] {
                turn(&place, field, kinds, format!("{} word {at} bit {bit}", from.case_id), &move |r| r.push[at] ^= 1 << bit);
            }
        }
        for (n, picked) in records.picked.iter().enumerate() {
            for word in 0..8 {
                let (field, kinds) = record_field(&picked.words, word);
                let place = format!("place {} of the view heap", picked.place);
                turn(&place, field, kinds, format!("{} {place} word {word}", from.case_id), &move |r| r.picked[n].words[word] ^= 1 << 4);
            }
        }
        for (n, table) in records.tables.iter().enumerate() {
            for (i, record) in table.entries.iter().enumerate() {
                for word in 0..8 {
                    let (field, kinds) = table_field(&record.words, word);
                    let place = format!("entry {} of table {} in memory", record.entry, table.root_slot);
                    turn(&place, field, &kinds, format!("{} {place} word {word}", from.case_id), &move |r| r.tables[n].entries[i].words[word] ^= 1 << 4);
                }
            }
        }
    }
    println!("{draws} draws on records; {unread} push words no stage reads were not turned; by field: turned, found wrong, not comparable");
    for (field, [turned, found, open]) in &fields {
        println!("  {field}: {turned}, {found}, {open}");
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(draws > 0 && !fields.is_empty(), "no draw on records was admitted");
    assert!(blind.is_empty(), "turned words that were neither found nor counted as not comparable for their field's own reason: {blind:#?}");
}
