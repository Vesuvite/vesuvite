//! The title's release of a mip handle while a list that binds a table with a view of its texture holds packets: that list shows the texture all the same, and one recorded after it shows the handle's that came then.

use vesuvite_gpu_abi::ImageId;

use super::packet_check_tests::Title;
use crate::descriptor::View;
use crate::list::releases::tests::emptied;
use crate::list::releases::{empty, waits_at};
use crate::mips::{self, Kind, Loaded, Range};

const RGBA8: u32 = 28;

/// A 64x64 texture of one level.
fn words() -> [u32; 14] {
    let mut words = [0u32; 14];
    (words[0], words[4], words[6], words[7], words[8], words[9]) = (3, 64, 64, 1 << 16 | 1, RGBA8, 1);
    words
}

fn bytes() -> usize {
    crate::texevents::handle_shape(&crate::resource::placed_desc_key(&words()), 0).expect("a console layout").layout().size as usize
}

fn view(handle: u64) -> View {
    let mut desc = [0u32; 16];
    (desc[0], desc[1], desc[5], desc[10], desc[11]) = (RGBA8, 4, 1, handle as u32, (handle >> 32) as u32);
    View::Placed(false, words(), desc)
}

/// A streamed texture whose read has landed, sent to the card.
fn streamed() -> u64 {
    let size = bytes() as u64;
    let handle = mips::hand_out(&Range { kind: Kind::Whole, texinfo: 0x1000, class: 0, desc: words(), first: 0, size, cpu_read: false, shifted: false, content: None });
    let at = mips::read_into(handle, 0, size) as usize;
    mips::issued(handle);
    mips::landed(mips::destination(at, size as usize), true);
    sent();
    handle
}

/// A loaded texture that the title's field names, sent to the card.
fn loaded() -> u64 {
    let memory = Box::leak(vec![0x5Au8; bytes()].into_boxed_slice()).as_ptr() as usize;
    let handle = mips::hand_out_loaded(&Loaded { texture: 0x2000, desc: words(), memory, size: bytes() as u64, row_prefix_len: 0 });
    mips::field_names(handle, true);
    sent();
    handle
}

fn sent() {
    crate::host::host().expect("a host").mips_send(1);
}

/// The image the title's list `list` has just shown in its table.
fn shown(title: &Title) -> Option<ImageId> {
    title.shown()
}

/// The table's entry 0 in the `n`th of the heap's tables.
fn table(title: &Title, n: u64) -> u64 {
    title.table() + n * 4 * 32
}

fn shows(title: &Title, table: u64, handle: u64) {
    crate::descriptor::copy_simple(std::ptr::null(), 1, table + 32, title.table() + 32, 0);
    crate::descriptor::write_mip_view(table, view(handle));
}

fn a_released_texture_is_shown(make: fn() -> u64, release: fn(u64)) {
    let mut title = Title::made();
    let old = make();
    let first = table(&title, 1);
    shows(&title, first, old);
    title.reads(first);
    title.closes();
    title.sends();
    let image = shown(&title).expect("the texture is shown");

    for n in 0..3 {
        let handle = make();
        let bound = table(&title, 2 + 2 * n);
        shows(&title, bound, handle);
        title.reads(bound);
        let late = title.list;
        release(handle);
        assert!(!mips::is_loaded(handle) && mips::handle_seen(handle).is_none(), "the title's no longer");
        let next = make();
        let kept = mips::index_of(next) != mips::index_of(handle) && waits_at(handle);
        let after = table(&title, 3 + 2 * n);
        shows(&title, after, next);
        title.closes();
        title.sends();
        let old = shown(&title).expect("the released texture is shown");
        assert!(old != image, "one of its own");
        assert!(kept, "its number is no other's until its list has run");
        empty();
        emptied();
        assert!(!waits_at(handle), "its list has run");

        title.reads(after);
        assert_ne!(title.list, late);
        title.closes();
        title.sends();
        let new = shown(&title).expect("the next texture is shown");
        assert!(new != old && new != image);
        assert_eq!(mips::index_of(make()), mips::index_of(handle), "its number is free again");
        release(next);
        assert!(!waits_at(next), "no list holds packets");
    }
}

fn alone(name: &str) -> bool {
    let test = format!("draw::linux::released_handle_tests::{name}");
    ["0", "8"].iter().any(|workers| {
        crate::test_child::run_in_isolated_child_with("VSV_TEST_RELEASED_HANDLE", &test, |child| {
            child.env("VSV_LIST_WORKERS", workers);
        })
    })
}

#[test]
fn a_list_shows_a_streamed_texture_released_before_it_ran() {
    if alone("a_list_shows_a_streamed_texture_released_before_it_ran") {
        a_released_texture_is_shown(streamed, mips::release);
    }
}

#[test]
fn a_list_shows_a_loaded_texture_released_before_it_ran() {
    if alone("a_list_shows_a_loaded_texture_released_before_it_ran") {
        a_released_texture_is_shown(loaded, |handle| mips::field_names(handle, false));
    }
}
