//! A draw whose recording holds its tables: table 0 a version the shader reads in memory, table 1 the title's own, of which it has push words.

use vesuvite_gpu_abi::view_record::null;
use vesuvite_perf_format::v1::BindingSourceKind::{TableCbv, TableSrv};
use vesuvite_perf_format::v1::{BoundRecord, BoundTable, PickedRecord};

use super::super::super::fixture::{Case, reads, set, stage, stage_plan};
use super::super::tests::{CS, Draw, HEAP, IMAGE, compared, image, memory, open};
use super::*;

const VERSION: u32 = LAYERS_ROOMS.at as u32 + 64;
const AT_ROOT_0: usize = ROOTS_AT as usize;

fn table(root_slot: u32, kind: BoundTableKind, card: u32, entries: Vec<(u32, Vec<u32>)>) -> BoundTable {
    BoundTable { root_slot, kind: kind as i32, card, entries: entries.into_iter().map(|(entry, words)| BoundRecord { entry, words }).collect() }
}

fn with_tables() -> Draw {
    let mut draw = Draw::right();
    let records = draw.records();
    records.push[AT_ROOT_0] = VERSION;
    records.own_tables = vec![0];
    records.tables = vec![
        table(0, BoundTableKind::Version, VERSION, vec![(0, memory(HEAP, 64, 4, 700))]),
        table(1, BoundTableKind::Title, HEAP as u32 + 0x1_0000, vec![(0, memory(HEAP, 64, 4, 700)), (1, memory(HEAP + 64, 64, CONSTANT_STRIDE, UNMADE_SLOT)), (2, vec![0; 8]), (3, memory(HEAP + 136, 64, 4, 703))]),
    ];
    draw
}

fn judged(change: impl FnOnce(&mut Draw)) -> Judged {
    let mut draw = with_tables();
    change(&mut draw);
    draw.judged()
}

#[track_caller]
fn fault(change: impl FnOnce(&mut Draw)) -> String {
    let judged = judged(change);
    assert_eq!(judged.wrong.len(), 1, "{:#?}", judged.wrong);
    judged.wrong[0].clone()
}

/// The fault after entry `i` of the list of table `slot` got other words.
#[track_caller]
fn planted(slot: usize, i: usize, words: Vec<u32>) -> String {
    fault(|d| d.records().tables[slot].entries[i].words = words)
}

#[test]
fn the_tables_make_comparable_what_an_older_recording_leaves_open() {
    let (old, new) = (Draw::right().judged(), judged(|_| {}));
    assert_eq!(new.wrong, Vec::<String>::new());
    let kinds = |of: &Judged| [open(of, NOT_HELD), open(of, "tables in a room of the layer's"), open(of, "slot numbers no second place names")];
    assert_eq!((kinds(&old), kinds(&new)), ([1, 0, 2], [0, 0, 1]), "only the picked image's slot stands alone");
    assert_eq!((compared(&new, BY_RECORD), compared(&new, BY_VIEW), open(&new, NAMED_BLINDLY)), (2, 3, 1), "no binding says the format of entry 0 of table 0");
    assert_eq!((compared(&new, "kinds of records in tables"), compared(&new, "tables of the layer's, by their records")), (5, 1));
    assert!(old.without_tables && old.line().contains("an OLDER recording") && !new.without_tables && !new.line().contains("OLDER"));
}

#[test]
fn an_older_recording_of_a_version_is_judged_as_before_and_says_so() {
    let mut draw = with_tables();
    draw.records().tables.clear();
    let judged = draw.judged();
    assert_eq!((judged.wrong.len(), open(&judged, "tables in a room of the layer's"), open(&judged, NOT_HELD)), (0, 1, 1));
    assert!(judged.verdict().unwrap().contains(WITHOUT_TABLES), "{}", judged.line());
}

#[test]
fn a_wrong_word_of_a_record_in_a_table_is_named() {
    for (said, says) in [
        (planted(0, 0, memory(HEAP + 16, 64, 4, 700)), "entry 0 of table 0 in memory, address: the game has 0x21000010, the title's side 0x21000000"),
        (planted(0, 0, memory(HEAP, 32, 4, 700)), "bytes: the game has 0x20"),
        (planted(0, 0, memory(HEAP, 64, 8, 700)), "stride: the game has 0x8"),
        (planted(0, 0, memory(HEAP, 64, 4, 703)), "the same slot"),
        (planted(0, 0, memory(HEAP, 64, 4, 0)), "slot 0, which no view gets"),
        (planted(0, 0, null(0).to_vec()), "Null"),
        (planted(0, 0, vec![0; 8]), "NoTag"),
        (planted(0, 0, vec![0; 3]), "3 words"),
        (planted(1, 3, memory(HEAP + 136, 64, 4, 900)), "by the push word of the entry"),
        (planted(1, 1, memory(HEAP + 80, 64, CONSTANT_STRIDE, UNMADE_SLOT)), "by the push words of the entry"),
        (planted(1, 3, image(1, 703, IMAGE)), "Numbered"),
    ] {
        assert!(said.starts_with("entry ") && said.contains(says), "{says:?} in {said}");
    }
}

/// A shader that reads the record itself needs its slot; the bind makes one.
#[test]
fn constants_a_shader_reads_in_a_table_have_a_slot() {
    let mut draw = with_tables();
    let mut case = Case(draw.lists.clone());
    let block = case.bytes(0, 64, 64, 0, 0);
    case.at(CS, TableCbv, 0, 5, block);
    draw.lists = case.0;
    draw.records().tables[0].entries.push(BoundRecord { entry: 5, words: memory(HEAP + 64, 64, CONSTANT_STRIDE, 706) });
    assert_eq!(draw.judged().wrong, Vec::<String>::new());
    draw.records().tables[0].entries[1].words = memory(HEAP + 64, 64, CONSTANT_STRIDE, UNMADE_SLOT);
    let judged = draw.judged();
    assert!(judged.wrong.len() == 1 && judged.wrong[0].contains("slot 1, which no view gets"), "{:?}", judged.wrong);
}

#[test]
fn a_table_that_is_not_where_or_what_the_recording_says_is_named() {
    let kind = |slot: usize, kind: BoundTableKind| fault(|d| d.records().tables[slot].kind = kind as i32);
    for (said, says) in [
        (fault(|d| d.records().push[AT_ROOT_0] += 32), "where the recording has its records from"),
        (fault(|d| d.records().own_tables.clear()), "none, by the list of the layer's tables"),
        (fault(|d| d.records().own_tables.push(1)), "the title's own table"),
        (kind(0, BoundTableKind::Title), "the title's own table"),
        (
            fault(|d| {
                d.records().push[AT_ROOT_0] = HELD.at as u32 + 64;
                d.records().tables[0].card = HELD.at as u32 + 64;
            }),
            "in no memory of the title's",
        ),
        (
            fault(|d| {
                d.records().push[AT_ROOT_0 + 1] += 32;
                d.records().tables[1].card += 32;
            }),
            "(root parameter 1, Table): the game has 0x21010020, the title's side 0x21010000",
        ),
        (fault(|d| drop(d.records().tables.remove(1))), "no table recorded of it"),
        (fault(|d| d.records().tables.push(table(3, BoundTableKind::Title, 0, vec![]))), "no table there in the push plans"),
        (fault(|d| drop(d.records().tables[1].entries.pop())), "the table ends before it"),
        (
            fault(|d| {
                let nulls = table(0, BoundTableKind::Nulls, NULL_TABLE.at as u32, vec![]);
                d.records().push[AT_ROOT_0] = nulls.card;
                d.records().tables[0] = nulls;
            }),
            "the table of nulls",
        ),
    ] {
        assert!(said.contains(says), "{says:?} in {said}");
    }
}

#[test]
fn what_no_shader_reads_in_a_table_is_counted_and_not_called_wrong() {
    let of = |entry: usize, words: Vec<u32>, kind: &str| {
        let judged = judged(|d| d.records().tables[1].entries[entry].words = words);
        assert_eq!((judged.wrong.clone(), open(&judged, kind)), (vec![], 1), "{kind}");
    };
    of(0, memory(HEAP, 64, 4, 0), PLACELESS);
    of(2, memory(HEAP, 64, 4, 710), LEFTOVERS);
    let mut draw = with_tables();
    draw.lists.guest.null_views.insert((CS, 0, 1), NullViewEvidence::NamedEmpty);
    draw.records().tables[0].entries.push(BoundRecord { entry: 1, words: null(9).to_vec() });
    assert_eq!(draw.judged().wrong, Vec::<String>::new());
    draw.records().tables[0].entries[1].words = memory(HEAP, 64, 4, 710);
    assert_eq!(draw.judged().wrong.len(), 1, "a leftover the shader does read");
    // An image without a slot is null only where the recording says the draw found null.
    draw.records().tables[0].entries[1].words = image(7, 0, IMAGE);
    assert_eq!(draw.judged().wrong.len(), 1);
    draw.lists.guest.null_views.insert((CS, 0, 1), NullViewEvidence::GuestViewNotNull);
    assert_eq!(draw.judged().wrong, Vec::<String>::new());
}

/// The slot is pushed and the stride is not: the module loads it from the record.
#[test]
fn a_stride_the_module_reads_in_the_table_is_judged_though_the_slot_is_pushed() {
    let module = super::super::super::hand_made::compile("strides.comp");
    let of = |reads: bool, entry: usize, words: Vec<u32>| {
        judged(|d| {
            if reads {
                d.set.stages[0].spirv_words = module.clone();
            }
            d.records().tables[1].entries[entry].words = words;
        })
    };
    let placeless = |stride: u32| memory(HEAP, 64, stride, 0);
    let right = of(true, 0, placeless(4));
    assert_eq!((right.wrong.clone(), open(&right, PLACELESS), open(&right, COMPUTED), open(&right, UNFOLLOWED)), (vec![], 1, 0, 0));
    let wrong = of(true, 0, placeless(8)).wrong;
    assert!(wrong.len() == 1 && wrong[0].contains("stride: the game has 0x8, the title's side 0x4"), "{wrong:?}");
    // An entry the title left empty has no stride to read.
    let leftover = || memory(HEAP, 64, 4, 710);
    assert_eq!((of(false, 2, leftover()).wrong.len(), of(true, 2, leftover()).wrong.len()), (0, 1));
    // The slot of such a record is nobody's but the push word's.
    assert_eq!(of(true, 1, memory(HEAP + 64, 64, CONSTANT_STRIDE, UNMADE_SLOT)).wrong, Vec::<String>::new());
}

#[test]
fn touched_places_without_a_record_or_a_word_are_counted() {
    let judged = judged(|d| d.sample.touched_heap_slots = Some(5));
    let kinds = [open(&judged, "places the draw touched without their record"), open(&judged, "places the draw touched of which the recording says nothing")];
    assert_eq!((judged.wrong.clone(), kinds), (vec![], [2, 2]), "3 are picked, 2 of them captured and 1 empty by name");
}

#[test]
fn a_table_the_game_could_not_name_leaves_its_records_open() {
    let judged = judged(|d| d.records().tables[0] = table(0, BoundTableKind::Unknown, VERSION, vec![]));
    assert_eq!((judged.wrong.clone(), open(&judged, UNNAMED), open(&judged, OF_UNNAMED)), (vec![], 1, 1));
    assert!(judged.line().ends_with("NOT ALL COMPARABLE"));
}

#[test]
fn short_constants_need_a_table_of_the_binds_own_with_a_copy() {
    let of = |kind: BoundTableKind, address: u64| {
        let mut draw = Draw::right();
        let mut case = Case(draw.lists.clone());
        let block = case.bytes(0, 64, 64, 0, 0);
        case.at(CS, TableCbv, 0, 5, block);
        draw.lists = case.0;
        let wanted = [(0, 5, What::Check { end: 128 }), (1, 1, What::Constant { end: 16 })];
        draw.set = set(vec![stage(CS, stage_plan(Side::Compute, Some(0), &wanted), reads(&[]))]);
        let before = draw.records().clone();
        let mut records = draw.as_the_game(before.roots, &[]);
        (records.picked, records.nulls) = (before.picked, before.nulls);
        records.push[AT_ROOT_0] = VERSION;
        records.own_tables = vec![0];
        records.tables = vec![
            table(0, kind, VERSION, vec![(5, memory(address, 64, CONSTANT_STRIDE, 706))]),
            table(1, BoundTableKind::Title, HEAP as u32 + 0x1_0000, vec![(1, memory(HEAP + 64, 64, CONSTANT_STRIDE, UNMADE_SLOT))]),
        ];
        draw.sample.records = Some(records);
        draw.judged()
    };
    let right = of(BoundTableKind::OfTheBind, LAYERS_ROOMS.at + 0x1000);
    assert_eq!((right.wrong.clone(), open(&right, PADDED)), (vec![], 1));
    let own_place = of(BoundTableKind::OfTheBind, HEAP + 64);
    assert!(own_place.wrong.len() == 1 && own_place.wrong[0].contains("a copy with zeros behind"), "{:?}", own_place.wrong);
    let version = of(BoundTableKind::Version, HEAP + 64);
    assert!(version.wrong.len() == 1 && version.wrong[0].contains("a table of the bind's own"), "{:?}", version.wrong);
}

#[test]
fn a_picked_place_the_draw_found_null_may_say_slot_0_and_no_other_may() {
    let of = |named: &[u32], place: u32, words: Vec<u32>| {
        judged(|d| {
            d.sample.null_heap_slots = named.to_vec();
            let picked = &mut d.records().picked;
            picked.retain(|p| p.place != place);
            picked.push(PickedRecord { place, words });
        })
        .wrong
    };
    for words in [image(0, 0, IMAGE), image(5, 0, IMAGE), null(3).to_vec(), vec![0; 8]] {
        assert_eq!(of(&[12], 12, words), Vec::<String>::new());
    }
    let one = |wrong: Vec<String>, says: &str| assert!(wrong.len() == 1 && wrong[0].contains(says), "{says:?} in {wrong:?}");
    one(of(&[], 12, image(5, 0, IMAGE)), "nor names the place empty");
    one(of(&[12], 12, image(5, 705, IMAGE)), "Null");
    one(of(&[12], 12, memory(HEAP, 64, 4, 0)), "Null");
    one(of(&[], 10, image(1, 0, IMAGE)), "slot 0, which no view gets");
    one(of(&[10], 10, image(1, 0, IMAGE)), "a view captured");
    assert_eq!(open(&judged(|d| d.sample.null_heap_slots = vec![12]), "places the draw found null without their record"), 1);
}
