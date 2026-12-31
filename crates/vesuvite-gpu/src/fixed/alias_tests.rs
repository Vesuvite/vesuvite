use super::*;
use super::super::past_end::{Said, key};

const AT: u64 = ALIAS_POOL.at;
const G: u64 = GRANULE;

#[test]
fn a_new_title_buffer_is_zeroed_but_for_the_bytes_of_one_that_is_there() {
    let mut book = Book::default();
    let mut add = |resource, from, to| {
        let met = book.registered(resource, AT + from, AT + to, None).0;
        (met, std::mem::take(&mut book.zeros))
    };
    assert_eq!(add(1, 0, 3 * G), (None, vec![(AT, AT + 3 * G)]));
    assert_eq!(add(2, 4 * G, 5 * G - 7), (None, vec![(AT + 4 * G, AT + 5 * G)]), "to the end of its last 64 KiB");
    assert_eq!(add(3, 2 * G, 7 * G), (Some((AT, AT + 3 * G)), vec![(AT + 3 * G, AT + 4 * G), (AT + 5 * G, AT + 7 * G)]));
    assert_eq!(add(2, 4 * G, 5 * G), (Some((AT + 2 * G, AT + 7 * G)), vec![]), "the same resource again is not over itself");
    assert_eq!((book.made, book.peak), (4, 3));
}

#[test]
fn a_view_finds_its_title_buffer_and_the_next_one() {
    let mut book = Book::default();
    for (resource, from, to) in [(1, 0, 4), (2, 1, 2), (3, 6, 7)] {
        book.registered(resource, AT + from * G, AT + to * G, None);
    }
    let live = book.alive();
    assert_eq!(around(&live, AT + G + 8), (Some((AT + G, AT + 2 * G)), Some(AT + 6 * G)), "the innermost");
    assert_eq!(around(&live, AT + 2 * G), (Some((AT, AT + 4 * G)), Some(AT + 6 * G)));
    assert_eq!(around(&live, AT + 5 * G), (None, None), "between two");
    assert_eq!(around(&live, AT + 6 * G), (Some((AT + 6 * G, AT + 7 * G)), None));
}

#[test]
fn each_root_view_is_new_once_whoever_asks() {
    let said = Said::new();
    let new: usize = std::thread::scope(|scope| {
        let askers: Vec<_> = (0..4).map(|_| scope.spawn(|| (0..1000u64).filter(|n| said.first(key(&format!("{n:064x}"), [1, 0], 3))).count())).collect();
        askers.into_iter().map(|a| a.join().unwrap()).sum()
    });
    assert_eq!(new, 1000);
    assert_eq!(said.left_out.load(Relaxed), 0);
}
