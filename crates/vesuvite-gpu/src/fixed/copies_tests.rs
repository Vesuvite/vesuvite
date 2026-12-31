use super::*;

/// A buffer whose copy has a name at once.
fn named(key: Key, end: u64, card: u64) {
    registered(key, end);
    let _changing = CHANGING.lock().unwrap();
    name(key.0, end, |b| b.key == key, Some((card, 0)));
}

#[test]
fn a_copy_answers_for_ranges_it_holds_whole_and_for_no_others() {
    // Over a border of two blocks, with a neighbour.
    let start = 0x9_0000_0000 + BLOCK - 0x300;
    let (one, next) = ((start, 1), (start + 0x1000, 2));
    named(one, start + 0x1000, 0xab_0000_0000);
    named(next, start + 0x1040, 0xcd_0000_0000);
    for (from, len, card) in [(0, 0x1000, Some(0xab_0000_0000)), (0x2f0, 0x20, Some(0xab_0000_02f0)), (0xfff, 0, Some(0xab_0000_0fff)), (0x1010, 0x30, Some(0xcd_0000_0010)), (0xff0, 0x20, None), (0x1010, 0x31, None)] {
        assert_eq!(at(start + from, len), card, "{from:#x}+{len:#x}");
    }
    assert_eq!((at(start - 1, 1), at(start, u64::MAX), at(u64::MAX, 4), at(SHADERS_REACH, 4)), (None, None, None, None));
    unregistered(one, start + 0x1000);
    unregistered(next, start + 0x1040);
    assert!(blocks(start, start + 0x1040).iter().all(|b| b.load().is_none()));
}

/// As a bind finds them: the inner one for what lies in it, the outer one for the rest, and for all once the inner one is gone.
#[test]
fn a_buffer_inside_another_answers_for_its_own_bytes_while_it_is_there() {
    let start = 0x9_1000_0000 + BLOCK - 0x800;
    named((start, 7), start + 0x1000, 0xab_0000_0000);
    let inner = (start + 0x400, 8);
    let ask = |from: u64, len| at(start + from, len);
    let outer = |from: u64| Some(0xab_0000_0000 + from);
    // Not named, then named, then registered again with no copy.
    registered(inner, start + 0x900);
    assert_eq!((ask(0x400, 16), ask(0x3f0, 16), ask(0x3f0, 32), ask(0x8f0, 32), ask(0x900, 4)), (None, outer(0x3f0), outer(0x3f0), outer(0x8f0), outer(0x900)));
    named(inner, start + 0x900, 0xcd_0000_0000);
    assert_eq!((ask(0x410, 16), ask(0x3f0, 32)), (Some(0xcd_0000_0010), outer(0x3f0)));
    registered(inner, start + 0x600);
    assert_eq!((ask(0x410, 16), ask(0x700, 16)), (None, outer(0x700)), "shorter now, and its copy is another's");
    unregistered(inner, start + 0x600);
    assert_eq!((ask(0x410, 16), ask(0x700, 16)), (outer(0x410), outer(0x700)), "the outer one has its name still");
    // Two at one address: the later resource, as in the table.
    named((start, 9), start + 0x100, 0xef_0000_0000);
    assert_eq!((ask(0, 4), ask(0, 0x200)), (Some(0xef_0000_0000), outer(0)));
    unregistered((start, 9), start + 0x100);
    unregistered((start, 7), start + 0x1000);
}
