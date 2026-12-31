use super::*;

const AT: u64 = 0x71_0000_0000;

fn maker() -> Maker {
    Maker { bind: 4, mem_flags: 5, ring: None, data: false }
}

fn book(homes: &[Home]) -> Book {
    let mut book = Book::new();
    for &home in homes {
        book.add(book.end(AT, u64::MAX), UNIT, home);
    }
    behind(&mut book);
    book
}

/// What must lie behind the last area buffers may be in.
fn behind(book: &mut Book) {
    book.add(book.end(AT, u64::MAX), UNIT, Home::Ram);
}

fn give(book: &mut Book, kind: Kind, size: u64) -> Option<u64> {
    book.give(kind, size, 16, maker()).map(|g| g.at)
}

#[test]
fn a_freed_range_is_handed_out_only_after_its_rest_whatever_the_order() {
    let mut book = book(&[Home::Mapped]);
    let [a, b, c] = [(); 3].map(|()| give(&mut book, Kind::Written, 768).unwrap());
    assert_eq!([a, b, c], [AT, AT + 768, AT + 1536]);
    let (second, ..) = book.free(b).unwrap();
    let (first, ..) = book.free(a).unwrap();
    assert!(book.free(a).is_none(), "freed twice");
    assert_eq!(give(&mut book, Kind::Written, 256), Some(AT + 2304), "both still wait");
    book.rested(first);
    assert_eq!(give(&mut book, Kind::Written, 1024), Some(AT + 3072), "the first alone has no room for it");
    book.rested(second);
    assert_eq!(give(&mut book, Kind::Written, 1536), Some(AT), "joined");
}

#[test]
fn both_ends_of_an_area_are_used_and_nothing_crosses_or_enters_the_tail() {
    let mut book = book(&[Home::Mapped, Home::Mapped]);
    let whole = UNIT - TAIL;
    assert_eq!(give(&mut book, Kind::Written, whole - 768), Some(AT), "the front");
    assert_eq!(give(&mut book, Kind::Written, 1024), Some(AT + UNIT), "768 bytes are left before the tail: the next area");
    let last = give(&mut book, Kind::Written, 256).unwrap();
    assert!(last < AT + UNIT && last + 256 <= AT + whole, "{last:#x}");
    assert_eq!(give(&mut book, Kind::Written, whole + 1), None, "no area holds it");
}

#[test]
fn one_area_holds_one_kind_and_an_empty_one_takes_any_of_its_home() {
    let mut book = book(&[Home::Mapped, Home::Mapped, Home::Card]);
    let written = give(&mut book, Kind::Written, 100).unwrap();
    assert_eq!(give(&mut book, Kind::Both, 100), Some(AT + UNIT));
    assert_eq!(give(&mut book, Kind::Card, 100), Some(AT + 2 * UNIT));
    let (rest, ..) = book.free(written).unwrap();
    assert_eq!(give(&mut book, Kind::Both, UNIT / 2 + 1), Some(AT + UNIT + 768), "the first is not empty while a range waits");
    book.rested(rest);
    assert_eq!(give(&mut book, Kind::Both, UNIT / 2 + 1), Some(AT));
}

#[test]
fn ram_is_used_only_while_mapped_memory_has_no_room() {
    let mut book = book(&[Home::Mapped, Home::Ram]);
    let big = give(&mut book, Kind::Written, UNIT - TAIL).unwrap();
    assert_eq!(give(&mut book, Kind::Written, 256), Some(AT + UNIT));
    let (rest, ..) = book.free(big).unwrap();
    book.rested(rest);
    assert_eq!(give(&mut book, Kind::Written, 256), Some(AT));
    let (by, _) = book.figures();
    assert_eq!((by[0].areas, by[0].in_ram, by[0].buffers, by[0].asked), (2, 1, 2, 512));
}

#[test]
fn a_buffer_of_32_mib_shares_an_area_and_a_larger_one_gets_its_own_size() {
    assert_eq!(Book::area_for(32 << 20, UNIT), UNIT);
    assert_eq!(Book::area_for(UNIT - TAIL, UNIT), UNIT);
    assert_eq!(Book::area_for(UNIT - TAIL + 1, UNIT), 2 * UNIT);
    let mut book = Book::new();
    book.add(AT, Book::area_for(100 << 20, UNIT), Home::Ram);
    assert_eq!(book.end(AT, u64::MAX), AT + 2 * UNIT);
    assert_eq!((book.end(AT + 4 * UNIT, u64::MAX), book.end(AT, AT + UNIT)), (AT + 4 * UNIT, AT + 2 * UNIT), "none there yet, and the one there goes past its end");
    behind(&mut book);
    assert_eq!(give(&mut book, Kind::Written, 100 << 20), Some(AT));
}

#[test]
fn starts_are_on_the_alignment_and_on_the_grid_of_12_byte_elements() {
    let mut book = book(&[Home::Mapped, Home::Card]);
    for (kind, alignment, least) in [(Kind::Written, 16, 256), (Kind::Written, 128, 256), (Kind::Both, 4096, 4096), (Kind::Card, 128, 4096), (Kind::Card, 1 << 16, 1 << 16)] {
        for _ in 0..3 {
            let mut book = std::mem::take(&mut book);
            for home in [Home::Mapped, Home::Mapped, Home::Card, Home::Ram] {
                book.add(book.end(AT, u64::MAX), UNIT, home);
            }
            let given = book.give(kind, 1000, alignment, maker()).unwrap();
            let again = book.give(kind, 1000, alignment, maker()).unwrap();
            for at in [given.at, again.at] {
                assert!(at.is_multiple_of(least) && (at % UNIT).is_multiple_of(12), "{at:#x} {kind:?} {alignment}");
            }
        }
    }
}

#[test]
fn a_reused_range_says_what_an_earlier_buffer_may_have_left() {
    let mut book = book(&[Home::Card]);
    let first = book.give(Kind::Card, 8192, 16, maker()).unwrap();
    assert_eq!(first.used, 0, "the area is zero as it was made");
    let (rest, ..) = book.free(first.at).unwrap();
    book.rested(rest);
    let second = book.give(Kind::Card, 3 * 4096, 16, maker()).unwrap();
    assert_eq!((second.at, second.used, second.taken), (first.at, 8192, 3 * 4096));
}

#[test]
fn an_address_inside_a_buffer_finds_it_and_one_between_two_does_not() {
    let mut book = book(&[Home::Mapped]);
    let a = give(&mut book, Kind::Written, 300).unwrap();
    let b = give(&mut book, Kind::Written, 300).unwrap();
    assert_eq!(book.holding(a + 299).map(|(at, buffer, _)| (at, buffer.asked)), Some((a, 300)));
    assert_eq!(book.holding(b).map(|(at, ..)| at), Some(b));
    assert!(book.holding(a + 512).is_none() && book.holding(b + 4096).is_none() && book.holding(AT - 1).is_none() && book.holding(AT + UNIT).is_none());
}

#[test]
fn nothing_is_handed_out_that_has_too_little_memory_behind_it() {
    const { assert!(3 * STEP >= ROOT_VIEW_TAIL && 2 * STEP < ROOT_VIEW_TAIL && UNIT >= ROOT_VIEW_TAIL) };
    let mut large = Book::new();
    large.add(AT, UNIT, Home::Card);
    assert_eq!((give(&mut large, Kind::Card, 64), large.room(Kind::Card, Home::Card)), (None, 0));
    assert_eq!(large.behind(Kind::Card, Home::Card, 64, 16, UNIT), Some(UNIT));
    large.add(AT + UNIT, UNIT, Home::Card);
    assert_eq!((give(&mut large, Kind::Card, 64), large.behind(Kind::Written, Home::Mapped, 64, 16, UNIT)), (Some(AT), None));
    assert_eq!(give(&mut large, Kind::Card, UNIT - TAIL), None, "the last is never handed out");

    let mut small = Book::new();
    for (i, lacks) in [ROOT_VIEW_TAIL, ROOT_VIEW_TAIL - STEP, ROOT_VIEW_TAIL - 2 * STEP].into_iter().enumerate() {
        small.add(AT + i as u64 * STEP, STEP, Home::Mapped);
        assert_eq!(give(&mut small, Kind::Written, 64), None);
        assert_eq!(small.behind(Kind::Written, Home::Mapped, 64, 16, STEP), Some(lacks.next_multiple_of(STEP)));
    }
    // Memory past a gap is not behind it.
    small.add(AT + 4 * STEP, UNIT, Home::Mapped);
    assert_eq!(give(&mut small, Kind::Written, 64), None);
    small.add(AT + 3 * STEP, STEP, Home::Mapped);
    let given: Vec<_> = std::iter::from_fn(|| give(&mut small, Kind::Written, STEP - TAIL)).collect();
    assert_eq!(given, [0, 1, 2, 3].map(|i| AT + i * STEP), "all but the last");
}

/// What only the card reads and writes lies in areas of its own, which are made as well where the CPU got none.
#[test]
fn memory_of_the_card_alone_is_none_the_cpu_writes() {
    let mut book = Book::new();
    assert!(!book.has_written());
    book.add(AT, UNIT, Home::Card);
    assert!(!book.has_written());
    for home in [Home::Mapped, Home::Ram] {
        let mut book = Book::new();
        book.add(AT, UNIT, home);
        assert!(book.has_written());
    }
}
