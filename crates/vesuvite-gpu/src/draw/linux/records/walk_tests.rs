use std::sync::atomic::AtomicU64;

use vesuvite_gpu_abi::push_plan::{Kind, Side, Wanted, place_roots};
use vesuvite_gpu_abi::view_record::{Content, RAW_STRIDE, START_SHIFT, VIEW_WORDS, null, pack};

use super::super::{NULL_TABLE, Shorts};
use super::*;

#[path = "walk_tests/slow.rs"]
mod slow;
#[path = "walk_tests/time.rs"]
mod time;

type Words = [u32; VIEW_WORDS];

const GIB: u64 = 1 << 30;
/// The root slot of the pushed table, and of the one the shader reads in memory.
const PUSHED: u8 = 0;
const IN_MEMORY: u8 = 1;
const END: u32 = 64;

fn memory(address: u64, size: u64, stride: u32) -> Words {
    pack(Content::Memory { address, size, stride, slot: 7 }, 1).unwrap()
}

fn numbered(number: u32) -> Words {
    pack(Content::Numbered { number, slot: 9 }, 2).unwrap()
}

fn with(mut record: Words, word: usize, value: u32) -> Words {
    record[word] = value;
    record
}

fn naming(record: Words, address: u64) -> Words {
    with(with(record, 0, address as u32), 1, (address >> 32) as u32)
}

fn want(slot: u8, entry: u16, what: What) -> Wanted {
    Wanted { slot, entry, what }
}

fn two_tables() -> Vec<RootWord> {
    place_roots([(PUSHED, RootKind::Table), (IN_MEMORY, RootKind::Table)]).unwrap()
}

fn compute(roots: Vec<RootWord>, wanted: Vec<Wanted>, persistent: Option<u8>) -> PushPlan {
    PushPlan::join(Some(StagePlan::seal(Side::Compute, roots, wanted, persistent, 0).unwrap()), None).unwrap()
}

/// The words where a record may lie.
fn aligned(words: &[Words]) -> Vec<Record> {
    words.iter().copied().map(Record).collect()
}

fn address_at(push: &[u32], at: u8) -> u64 {
    u64::from(push[usize::from(at) + 1]) << 32 | u64::from(push[usize::from(at)])
}

/// Everything a shader can ask of one entry.
#[derive(Debug, PartialEq, Clone, Copy)]
struct Asked {
    slot: u32,
    constants: u64,
    records: u32,
    title: u64,
    card: u64,
}

const NOTHING: Asked = Asked { slot: 0, constants: ZEROS.at, records: 0, title: 0, card: 0 };

struct Rig {
    k_high: u32,
    views: Vec<u64>,
    structures: Vec<AtomicU64>,
}

impl Rig {
    fn new() -> Self {
        Self { k_high: 0, views: vec![], structures: (0..16).map(|_| AtomicU64::new(0)).collect() }
    }

    fn walk(&self, plan: &PushPlan, roots: &[Root], tables: &[&[Words]], checked: bool) -> Result<Walked, WalkFault> {
        let tables: Vec<Vec<Record>> = tables.iter().copied().map(aligned).collect();
        let tables: Vec<Table> = tables.iter().map(|t| if t.is_empty() { Table::ABSENT } else { Table { records: t, card: 0x2c00_0000 } }).collect();
        let mut out = Walked::new();
        gather(plan, roots, &TableBytes { tables: &tables, views: &self.views, structures: &self.structures, k_high: self.k_high }, checked, &mut out)?;
        Ok(out)
    }

    /// The answers for `record`, pushed and read in memory.
    fn ask(&self, record: Words) -> (Asked, Walked) {
        let all = [What::Slot, What::Constant { end: END }, What::Records, What::TitleAddress, What::CardAddress];
        let mut wanted: Vec<_> = all.map(|what| want(PUSHED, 0, what)).to_vec();
        wanted.push(want(IN_MEMORY, 0, What::Check { end: END }));
        let plan = compute(two_tables(), wanted, None);
        let out = self.walk(&plan, &[Root::Table(1), Root::Table(2)], &[&[record], &[record]], false).unwrap();
        let at = |kind| plan.first.as_ref().unwrap().place(PUSHED, 0, kind).unwrap();
        let asked = Asked {
            slot: out.push[usize::from(at(Kind::Slot))],
            constants: address_at(&out.push, at(Kind::Constant)),
            records: out.push[usize::from(at(Kind::Records))],
            title: address_at(&out.push, at(Kind::TitleAddress)),
            card: address_at(&out.push, at(Kind::CardAddress)),
        };
        (asked, out)
    }
}

fn counts(out: &Walked) -> [u16; 5] {
    [out.bad_tags, out.not_final, out.absent, out.not_memory, out.unset]
}

/// The bind needs its own table, in which this entry reads as zeros.
fn zeros_in_a_table_of_its_own(address: u64) -> Short {
    Short { at: None, slot: IN_MEMORY, entry: 0, address, size: 0, end: END }
}

#[test]
fn memory_is_pushed_as_its_record_says_wherever_it_lies() {
    for address in [0x2134_5670, 0x2134_567c, 60 * GIB, 116 * GIB + 16] {
        let (asked, out) = Rig::new().ask(memory(address, 480, 48));
        let start = (address % 16) as u32;
        assert_eq!(asked, Asked { slot: start << START_SHIFT | 7, constants: address, records: 10, title: address, card: address });
        assert_eq!((&*out.short, counts(&out)), (&[][..], [0; 5]));
    }
    assert_eq!(Rig::new().ask(memory(0x2100_0000, 480, 0)).0.records, 480, "no stride counts as 1");
    assert_eq!(Rig::new().ask(memory(0x2100_0000, 479, 48)).0.records, 9, "whole records only");
}

#[test]
fn constants_are_short_from_the_first_byte_that_is_missing() {
    let at = 60 * GIB;
    let exact = Rig::new().ask(memory(at, u64::from(END), RAW_STRIDE));
    assert_eq!((exact.0.constants, exact.1.short.len()), (at, 0));
    let (asked, out) = Rig::new().ask(memory(at, u64::from(END) - 1, RAW_STRIDE));
    let short = |place, slot| Short { at: place, slot, entry: 0, address: at, size: END - 1, end: END };
    let place = out.short[0].at;
    assert_eq!(*out.short, [short(place, PUSHED), short(None, IN_MEMORY)]);
    assert_eq!(address_at(&out.push, place.unwrap()), ZEROS.at, "until the copy is made nothing past the view is read");
    assert_eq!(asked, Asked { slot: 7, constants: ZEROS.at, records: END - 1, title: at, card: at });
    assert_eq!(counts(&out), [0; 5], "a short view is no fault");
}

#[test]
fn a_null_view_reads_as_nothing_and_passes() {
    let (asked, out) = Rig::new().ask(null(3));
    assert_eq!((asked, out.short.len(), counts(&out)), (NOTHING, 0, [0; 5]));
    let (asked, out) = Rig::new().ask(naming(null(3), 0));
    assert_eq!(asked, NOTHING, "the walk does not take the address of a null view");
    assert_eq!(*out.short, [zeros_in_a_table_of_its_own(ZEROS.at)], "but the shader would");
}

#[test]
fn a_record_without_its_tag_is_the_null_record_and_counted() {
    let good = memory(0x2100_0000, 480, 48);
    for bad in [with(good, WORD_TAG, 0), with(good, WORD_SHAPE, 48), with(numbered(5), WORD_TAG, 1), [0; VIEW_WORDS]] {
        let (asked, out) = Rig::new().ask(bad);
        assert_eq!((asked, counts(&out)), (NOTHING, [2, 0, 0, 0, 0]), "{bad:x?}");
        assert_eq!(*out.short, [zeros_in_a_table_of_its_own(ZEROS.at)]);
    }
}

#[test]
fn memory_without_a_slot_is_not_final_and_its_address_stays_off_the_card() {
    for address in [0x2100_0000, 0x2100_0004] {
        let (asked, out) = Rig::new().ask(pack(Content::Memory { address, size: 480, stride: 4, slot: 0 }, 1).unwrap());
        assert_eq!((asked, counts(&out)), (NOTHING, [0, 2, 0, 0, 0]));
        assert_eq!(*out.short, [zeros_in_a_table_of_its_own(ZEROS.at)]);
        let asked = [What::Slot, What::Constant { end: END }, What::Records, What::TitleAddress, What::CardAddress, What::Check { end: END }];
        assert_eq!(out.late.iter().map(|late| (late.slot, late.what)).collect::<Vec<_>>(), asked.map(|what| (u8::from(matches!(what, What::Check { .. })), what)));
    }
}

#[test]
fn constants_nobody_made_a_slot_for_are_late_only_for_their_slot() {
    let (asked, out) = Rig::new().ask(pack(Content::Memory { address: 0x2100_0000, size: 480, stride: RAW_STRIDE, slot: UNMADE_SLOT }, 1).unwrap());
    assert_eq!((asked, counts(&out)), (Asked { slot: 0, constants: 0x2100_0000, records: 480, title: 0x2100_0000, card: 0x2100_0000 }, [0; 5]));
    assert_eq!(out.late.iter().map(|late| (late.slot, late.entry, late.what)).collect::<Vec<_>>(), [(PUSHED, 0, What::Slot)]);
    assert!(out.short.is_empty());
}

#[test]
fn a_root_view_stands_where_the_card_has_it_and_constants_alone_are_written_anew() {
    let plan = compute(place_roots([(0, RootKind::View), (1, RootKind::Constants(2)), (2, RootKind::View)]).unwrap(), vec![], None);
    let mut rig = Rig::new();
    rig.views = vec![0x5_0000_1000, 0, 0];
    let mut out = rig.walk(&plan, &[Root::View(60 * GIB, 0), Root::Constants(vec![1, 2]), Root::View(61 * GIB, 0)], &[], false).unwrap();
    assert_eq!(out.push[4..10], [0x1000, 5, 1, 2, 0x4000_0000, 15]);
    root_constants(&plan, &[Root::View(0, 0), Root::Constants(vec![3])], &mut out.push);
    assert_eq!(out.push[4..10], [0x1000, 5, 3, 0, 0x4000_0000, 15]);
}

#[test]
fn an_image_has_a_slot_and_reads_as_zeros_whatever_its_number_and_address() {
    for number in [5, 100_000, u32::MAX] {
        let (asked, out) = Rig::new().ask(numbered(number));
        assert_eq!((asked, counts(&out)), (Asked { slot: 9, ..NOTHING }, [0, 0, 0, 3, 0]), "constants, records and the check are counted");
        assert!(out.short.is_empty());
        let (asked, out) = Rig::new().ask(naming(numbered(number), 0));
        assert_eq!(asked, Asked { slot: 9, ..NOTHING });
        assert_eq!(*out.short, [zeros_in_a_table_of_its_own(ZEROS.at)]);
    }
    let waiting = pack(Content::Numbered { number: 5, slot: 0 }, 2).unwrap();
    assert_eq!(counts(&Rig::new().ask(waiting).1)[..2], [0, 0], "an image that is not made yet is no fault");
}

#[test]
fn a_ray_structure_has_its_own_address_and_no_instance_table() {
    let rig = Rig::new();
    rig.structures[5].store(0x7_0000_1000, std::sync::atomic::Ordering::Relaxed);
    let (asked, out) = rig.ask(numbered(5));
    assert_eq!(asked, Asked { slot: 9, title: 0x7_0000_1000, ..NOTHING });
    assert!(out.short.is_empty(), "read as constants its record names the zeros");
    assert_eq!(counts(&out), [0, 1, 0, 3, 0], "the shader that asks for its instance table is counted");
    let (asked, out) = rig.ask(numbered(6));
    assert_eq!((asked, out.not_final), (Asked { slot: 9, ..NOTHING }, 0), "an image has neither");
}

#[test]
fn only_the_title_address_is_without_k() {
    let mut rig = Rig::new();
    rig.k_high = 8;
    let k = 8 << 32;
    let zeros = ZEROS.at + k;
    let nothing = Asked { constants: zeros, ..NOTHING };
    let (asked, out) = rig.ask(memory(0x2100_0000 + k, 480, 48));
    assert_eq!(asked, Asked { slot: 7, constants: 0x2100_0000 + k, records: 10, title: 0x2100_0000, card: 0x2100_0000 + k });
    assert!(out.short.is_empty());
    let (asked, out) = rig.ask(naming(null(1), zeros));
    assert_eq!((asked, out.short.len()), (nothing, 0));
    let (asked, out) = rig.ask(null(1));
    assert_eq!((asked, &*out.short), (nothing, &[zeros_in_a_table_of_its_own(zeros)][..]), "a record made without K names no zeros");
    rig.structures[5].store(0x7_0000_1000, std::sync::atomic::Ordering::Relaxed);
    let asked = rig.ask(naming(numbered(5), zeros)).0;
    assert_eq!(asked, Asked { slot: 9, title: 0x7_0000_1000, ..nothing });
    let (asked, out) = rig.ask(memory(0x2100_0000, 480, 48));
    assert_eq!((asked.title, out.bad_tags), (0, 1), "an address below K is none of the card's");

    let plan = compute(place_roots([(0, RootKind::Table), (1, RootKind::View), (2, RootKind::View)]).unwrap(), vec![], None);
    let out = rig.walk(&plan, &[Root::Table(1), Root::View(0x2200_0010, 0), Root::View(0, 0)], &[&[null(0)]], false).unwrap();
    assert_eq!(out.push[4..9], [0x2c00_0000, 0x2200_0010, 8, ZEROS.at as u32, 8]);
}

#[test]
fn roots_stand_as_the_title_set_them() {
    let roots = place_roots([(0, RootKind::Table), (1, RootKind::View), (2, RootKind::Constants(4)), (3, RootKind::View), (4, RootKind::Constants(1))]).unwrap();
    let plan = compute(roots, vec![], None);
    let one = [null(0)];
    let rig = Rig::new();
    let set = [Root::Table(1), Root::View(60 * GIB + 4, 16), Root::Constants(vec![11, 12]), Root::View(0xffff, 0), Root::Constants(vec![13])];
    let out = rig.walk(&plan, &set, &[&one], false).unwrap();
    let zeros = ZEROS.at as u32;
    assert_eq!(out.push[4..14], [0x2c00_0000, 4, 15, 11, 12, 0, 0, zeros, 0, 13]);
    assert_eq!((out.first.clone(), out.pixel.clone(), counts(&out)), (0..14, 64..64, [0; 5]));

    let other_kinds = [Root::None, Root::Constants(vec![1]), Root::Table(3), Root::View(0, 0)];
    let out = rig.walk(&plan, &other_kinds, &[&one], false).unwrap();
    assert_eq!(out.push[4..14], [NULL_TABLE.at as u32, zeros, 0, 0, 0, 0, 0, zeros, 0, 0]);
    assert_eq!(counts(&out), [0, 0, 0, 0, 4]);
}

#[test]
fn a_table_that_is_not_there_or_ends_early_gives_null_records() {
    let wanted = vec![want(PUSHED, 0, What::Slot), want(PUSHED, 1, What::Slot), want(PUSHED, 1, What::Constant { end: END }), want(IN_MEMORY, 1, What::Check { end: END })];
    let plan = compute(two_tables(), wanted, None);
    let one = [memory(0x2100_0000, 480, 48)];
    let roots = [Root::Table(1), Root::Table(2)];
    let past = Rig::new().walk(&plan, &roots, &[&one, &one], false).unwrap();
    assert_eq!(past.push[4..10], [0x2c00_0000, 0x2c00_0000, 7, 0, ZEROS.at as u32, 0]);
    assert_eq!((past.absent, &*past.short), (2, &[Short { entry: 1, ..zeros_in_a_table_of_its_own(ZEROS.at) }][..]));
    let none = Rig::new().walk(&plan, &roots, &[], false).unwrap();
    assert_eq!(none.push[4..10], [NULL_TABLE.at as u32, NULL_TABLE.at as u32, 0, 0, ZEROS.at as u32, 0]);
    assert_eq!(none.absent, 3, "the entries read, and no table nobody reads");
}

#[test]
fn a_table_the_title_did_not_set_reads_null() {
    let pushed = compute(two_tables(), vec![want(PUSHED, 0, What::Slot)], None);
    let by_address = compute(two_tables(), vec![], Some(IN_MEMORY));
    let one = [null(0)];
    for (plan, roots, unset, absent) in [
        (&pushed, vec![], 2, 1),
        (&pushed, vec![Root::View(1 << 20, 0), Root::Table(1)], 1, 1),
        (&by_address, vec![Root::Table(1), Root::None], 1, 0),
    ] {
        let out = Rig::new().walk(plan, &roots, &[&one, &one], false).unwrap();
        assert_eq!((out.unset, out.absent, out.late.len()), (unset, absent, 0));
        let slot = usize::from(if absent == 1 { PUSHED } else { IN_MEMORY });
        assert_eq!(out.push[4 + slot], NULL_TABLE.at as u32);
        assert!(absent == 0 || out.push[6] == 0, "no view");
    }
    assert_eq!(Rig::new().walk(&PushPlan { first: None, pixel: None }, &[], &[], false).unwrap_err(), WalkFault::NoStage);
}

#[test]
fn a_table_the_card_cannot_name_is_refused() {
    let records = aligned(&[memory(0x2100_0000, 480, 48); 3]);
    for word in 0..VIEW_WORDS {
        // SAFETY: of the three records, two are left from any word of the first.
        let words = unsafe { std::slice::from_raw_parts(records.as_ptr().cast::<u32>().add(word).cast::<Words>(), 2) };
        assert_eq!(Table::of_version(words, 0).is_ok(), word % 4 == 0, "word {word}");
    }
    for address in [0, 0x2100_0008, 1 << 32] {
        // SAFETY: refused before anything is read.
        assert!(unsafe { Table::of_title(address, 0) }.is_err_and(|fault| fault == WalkFault::TablePlace { address }));
    }
}

#[test]
fn both_stages_get_their_own_words_of_one_entry() {
    let wanted = vec![want(PUSHED, 1, What::Slot), want(PUSHED, 1, What::Constant { end: END })];
    let seal = |side, wanted| Some(StagePlan::seal(side, two_tables(), wanted, None, 0).unwrap());
    let plan = PushPlan::join(seal(Side::First, wanted.clone()), seal(Side::Pixel, wanted.clone())).unwrap();
    let (long, less) = (memory(60 * GIB, 4096, RAW_STRIDE), memory(60 * GIB, 48, RAW_STRIDE));
    let roots = [Root::Table(1), Root::Table(2)];
    let out = Rig::new().walk(&plan, &roots, &[&[null(0), long], &[null(0)]], false).unwrap();
    assert_eq!((out.first.clone(), out.pixel.clone()), (0..9, 61..64));
    assert_eq!((&out.push[6..9], &out.push[61..]), (&[7, 0, 15][..], &[7, 0, 15][..]));
    let out = Rig::new().walk(&plan, &roots, &[&[null(0), less], &[null(0)]], false).unwrap();
    assert_eq!(out.short.iter().map(|short| short.at).collect::<Vec<_>>(), [Some(7), Some(62)]);

    let alone = PushPlan::join(None, seal(Side::Pixel, wanted)).unwrap();
    let out = Rig::new().walk(&alone, &roots, &[&[null(0), long], &[null(0)]], false).unwrap();
    assert_eq!((out.first.clone(), out.pixel.clone(), out.push[4]), (0..6, 61..64, 0x2c00_0000), "the roots go out without a first stage");
}

#[test]
fn as_many_short_constants_as_a_stage_can_push_fit_and_too_many_are_a_fault() {
    let one_root = || place_roots([(0, RootKind::Table)]).unwrap();
    let less = [memory(60 * GIB, 16, RAW_STRIDE); 40];
    let pushed = compute(one_root(), (0..29).map(|entry| want(0, entry, What::Constant { end: END })).collect(), None);
    let out = Rig::new().walk(&pushed, &[Root::Table(1)], &[&less], false).unwrap();
    assert_eq!(out.short.len(), 29);
    assert!(out.short.iter().all(|short| address_at(&out.push, short.at.unwrap()) == ZEROS.at));
    let checks = |count| compute(one_root(), (0..count).map(|entry| want(0, entry, What::Check { end: END })).collect(), None);
    let most = Shorts::MOST as u16;
    assert_eq!(Rig::new().walk(&checks(most), &[Root::Table(1)], &[&less], false).unwrap().short.len(), 32);

    let records = aligned(&less);
    let tables = [Table { records: &records, card: 0 }];
    let bytes = TableBytes { tables: &tables, views: &[], structures: &[], k_high: 0 };
    let mut out = Walked::new();
    gather(&checks(most), &[Root::Table(1)], &bytes, false, &mut out).unwrap();
    assert_eq!(gather(&checks(most + 1), &[Root::Table(1)], &bytes, false, &mut out), Err(WalkFault::TooManyShort));
    assert!(out.first.is_empty() && out.pixel.is_empty(), "nothing of a faulty walk is pushed");
    gather(&checks(1), &[Root::Table(1)], &bytes, false, &mut out).unwrap();
    assert_eq!((out.short.len(), out.first), (1, 0..5), "the walk after it starts anew");
}

#[test]
fn a_checked_version_is_not_checked_again_and_everything_else_is() {
    let check = What::Check { end: END };
    let wanted = vec![want(0, 0, check), want(1, 0, check), want(2, 0, What::Constant { end: END })];
    let roots = place_roots([(0, RootKind::Table), (1, RootKind::Table), (2, RootKind::Table)]).unwrap();
    let plan = compute(roots.clone(), wanted, Some(0));
    let set = [Root::Table(1), Root::Table(2), Root::Table(3)];
    let less = [memory(60 * GIB, 16, RAW_STRIDE)];
    let slots = |checked| Rig::new().walk(&plan, &set, &[&less[..]; 3], checked).unwrap().short.iter().map(|short| short.slot).collect::<Vec<_>>();
    assert_eq!((slots(false), slots(true)), (vec![0, 1, 2], vec![1, 2]));

    let pushed = compute(roots, vec![want(0, 0, What::Slot)], None);
    assert_eq!(Rig::new().walk(&pushed, &set, &[&less[..]; 3], true).unwrap().push[7], 7, "pushed words are always written");
}

#[test]
fn the_root_words_begin_where_the_plan_says() {
    let out = Rig::new().walk(&compute(vec![], vec![], None), &[], &[], false).unwrap();
    assert_eq!((out.first, out.pixel), (0..ROOTS_AT, PUSH_WORDS..PUSH_WORDS));
}
