use super::*;
use crate::tablefill::{Filled, test_tables::layout};

/// Of a table filled by its layout now, if it is no persistent one.
fn at(slot: u8, described: Described) -> At {
    let says = if let Described::Transient(layout) = described { Filled::by(layout).says } else { 0 };
    At::of(slot, described, says).unwrap()
}

fn words(whole: &Whole) -> [u64; MOST_WHOLE] {
    whole.0.each_ref().map(|word| word.load(Relaxed))
}

#[test]
fn a_whole_layout_is_known_for_its_root_slot_and_what_it_says() {
    let whole = Whole::default();
    let [one, longer, other] = [layout(4, [&[1], &[], &[2]]), layout(5, [&[1], &[], &[2]]), layout(4, [&[1], &[2], &[]])].map(Described::Transient);
    assert!(!whole.has(at(0, one)));
    assert!(whole.note(at(0, one)) && whole.note(at(0, one)));
    assert!(whole.has(at(0, one)));
    assert_eq!(words(&whole).iter().filter(|&&word| word != 0).count(), 1);
    for (slot, described) in [(1, one), (0, longer), (0, other)] {
        assert!(!whole.has(at(slot, described)), "{slot} {described:?}");
    }
    assert_eq!(At::of(0, Described::None, 0), None);
}

/// The title frees a layout, and the next one lies at its address.
#[test]
fn a_layout_made_anew_where_another_lay_gets_none_of_its_answers() {
    let whole = Whole::default();
    let [old, new] = [layout(4, [&[1], &[], &[2]]), layout(4, [&[1], &[], &[3]])];
    let place = Box::leak(Box::new([0u64; 4])).as_mut_ptr();
    let described = Described::Transient(place as u64);
    // SAFETY: both layouts have 6 words and one for each of their 2 entries.
    let put = |from: u64| unsafe { std::ptr::copy_nonoverlapping(from as *const u8, place.cast(), 32) };
    put(old);
    assert!(whole.note(at(0, described)) && whole.has(at(0, described)));
    put(new);
    assert!(!whole.has(at(0, described)));
}

#[test]
fn a_full_memory_is_read_and_never_written_and_never_says_yes_for_one_too_many() {
    let whole = Whole::default();
    let made: Vec<At> = (0..=MOST_WHOLE as u32).map(|n| at(3, Described::Transient(layout(64, [&[n], &[], &[]])))).collect();
    let (more, fit) = made.split_last().unwrap();
    assert!(fit.iter().all(|&at| whole.note(at)));
    let before = words(&whole);
    // On memory nobody may write, a write ends the test.
    let page = crate::test_pages::map(0, 4096, crate::test_pages::Access::Write);
    // SAFETY: a page of its own, read-only once it is filled.
    let only_read: &Whole = unsafe {
        (page as *mut Whole).write(Whole(before.map(AtomicU64::new)));
        crate::test_pages::protect(page, 4096, crate::test_pages::Access::Read);
        &*(page as *const Whole)
    };
    assert!(!only_read.note(*more) && !only_read.has(*more));
    assert!(fit.iter().all(|&at| only_read.has(at) && only_read.note(at)), "those before it stay, and are told again without a write");
}

/// One layout for many blocks' tables, as the title has them.
#[test]
fn many_persistent_tables_of_one_layout_take_one_place() {
    let name = "draw::linux::records::of_pipeline::tests::many_persistent_tables_of_one_layout_take_one_place";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_OF_PIPELINE", name, |_| ()) {
        return;
    }
    let one = layout(4, [&[1], &[], &[2]]);
    let mut tables: Vec<(u64, u64)> = (0..20).map(|n| (one, 0x1000 + 0x100 * n)).collect();
    tables.push((layout(4, [&[1], &[], &[2]]), 0x9000));
    tables.push((layout(4, [&[1], &[], &[3]]), 0xa000));
    crate::tablefill::test_tables::persistent_tables(&tables);
    let whole = Whole::default();
    assert!((0..21).all(|index| whole.note(at(2, Described::Persistent(index)))));
    assert_eq!(words(&whole).iter().filter(|&&word| word != 0).count(), 1);
    assert!(!whole.has(at(2, Described::Persistent(21))), "another layout");
    // The two kinds read other bytes of a layout for the lengths of its runs.
    assert!(!whole.has(at(2, Described::Transient(one))));
}

#[test]
fn threads_that_note_at_once_lose_nothing_and_leave_no_layout_twice() {
    let whole = Whole::default();
    let wanted: Vec<At> = (0..MOST_WHOLE as u8).map(|slot| at(slot, Described::Transient(layout(4, [&[1], &[], &[]])))).collect();
    std::thread::scope(|scope| {
        for thread in 0..8 {
            let (whole, wanted) = (&whole, &wanted);
            scope.spawn(move || (0..1000).for_each(|n| assert!(whole.note(wanted[(n + thread) % MOST_WHOLE]))));
        }
    });
    let (mut has, mut wanted): (Vec<u64>, Vec<u64>) = (words(&whole).into(), wanted.iter().map(|at| at.0).collect());
    has.sort_unstable();
    wanted.sort_unstable();
    assert_eq!(has, wanted);
    // All of one: who comes second at a free place finds that it is the same.
    let one = at(0, Described::Transient(layout(4, [&[1], &[], &[]])));
    const ROUNDS: usize = 20_000;
    let rounds: Vec<Whole> = (0..ROUNDS).map(|_| Whole::default()).collect();
    let turn = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for (n, whole) in rounds.iter().enumerate() {
                    // The four come to it together.
                    turn.fetch_add(1, Relaxed);
                    while turn.load(Relaxed) < 4 * (n as u64 + 1) {
                        std::hint::spin_loop();
                    }
                    assert!(whole.note(one));
                }
            });
        }
    });
    let twice = rounds.iter().filter(|whole| words(whole)[1] != 0).count();
    assert_eq!(twice, 0, "of {ROUNDS} rounds");
}

#[test]
fn few_values_are_the_same_here_and_there() {
    for n in [0, 1, 4, 5, 40] {
        let values: Vec<u16> = (0..n).collect();
        let few = Few::<u16, 4>::from(values.clone());
        assert_eq!((&*few, matches!(few, Few::There(_))), (&values[..], n > 4));
    }
    assert_eq!(Few::<u16, 4>::default().len(), 0);
}

/// A pipeline made anew where another one lay, in the middle of a list: nothing of the old one's is left there, and the bind kept for the old one stands for it no more.
#[test]
fn a_pipeline_made_anew_in_the_same_place_has_nothing_of_the_one_before_it() {
    use super::super::facts;
    use super::super::live_tests::{Bench, TABLE, memory, pipeline, want};
    use vesuvite_gpu_abi::push_plan::What;
    let name = "draw::linux::records::of_pipeline::tests::a_pipeline_made_anew_in_the_same_place_has_nothing_of_the_one_before_it";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_BIND", name, |_| ()) {
        return;
    }
    let mut b = Bench::new();
    let list = b.list();
    b.set(TABLE, &[memory(7), memory(8), memory(9)]);
    let mut place = Box::new(pipeline(1, vec![want(TABLE, 0, What::Slot)], None));
    let lies = std::ptr::from_ref(&*place);
    let slot = |push: [u32; 64]| push[usize::from(vesuvite_gpu_abi::push_plan::ROOTS_AT) + 4];
    assert_eq!(slot(b.bind(&list, &place)[0].push), 7);
    let filled = Filled::by(layout(1, [&[0], &[], &[]]));
    let (described, says) = (Described::Transient(filled.layout), filled.says);
    let facts_of = |p: &crate::pipeline::host::HostPipeline| facts::of(p, p.layout.plan()).read.clone();
    assert_eq!(facts_of(&place), [(TABLE, 0)]);
    assert_eq!(facts::names(&place, facts::of(&place, place.layout.plan()), TABLE, described, says), facts::Names::All);
    let at_slot = at(TABLE, described);
    assert!(place.of_binds.whole.has(at_slot));
    let old = place.of_binds.name.get().copied();
    assert_eq!(old, Some("records_1"));

    *place = pipeline(2, vec![want(TABLE, 2, What::Slot)], None);
    assert_eq!(std::ptr::from_ref(&*place), lies);
    assert!(place.of_binds.facts.get().is_none() && place.of_binds.name.get().is_none() && !place.of_binds.whole.has(at_slot));
    assert_eq!(slot(b.bind(&list, &place)[0].push), 9, "its own entry");
    assert_eq!(facts_of(&place), [(TABLE, 2)]);
    assert_eq!(facts::names(&place, facts::of(&place, place.layout.plan()), TABLE, described, says), facts::Names::AllBut(vec![2]), "the layout of the old one's table does not name entry 2");
    assert_eq!(list.pipeline_names(), ["records_1", "records_2"]);
}
