//! A palette of the title's released while a list that shows it holds packets, its memory freed and given out again, and another made and written there before that list runs, as the title does at noon some twice a frame: each list shows its own, with its own bytes, and none runs early.

use vesuvite_gpu_abi::ImageId;

use super::held_release_tests::{ALLOCATOR, told_heap};
use super::packet_check_tests::Title;
use crate::descriptor::{View, test_write};
use crate::list::releases::{holds, tests::emptied};
use crate::object::This;
use crate::packets::check;
use crate::resource::{host_copy_made, host_waits, test_texture_at, textures_at};
use crate::texevents::{object_mapped, object_unmapped, take_objects, unlocking};

/// A palette as the title makes one: 256 texels of four floats in a row.
fn palette() -> [u32; 14] {
    let mut words = [0u32; 14];
    (words[0], words[4], words[6], words[7], words[8], words[9]) = (3, 256, 1, 1 << 16 | 1, 2, 1);
    (words[11], words[12]) = (256, 0x30_0000);
    words
}

const BYTES: usize = 4096;

/// The title locks `texture`, writes `byte` all over its memory at `address` and unlocks it.
fn writes(texture: This, address: u64, byte: u8) {
    object_mapped(texture);
    // SAFETY: the test's memory, committed as the heap gave it out.
    unsafe { std::ptr::write_bytes(address as *mut u8, byte, BYTES) };
    unlocking(Some(2));
    object_unmapped(texture);
    unlocking(None);
}

/// What goes up with the next submission: the image and the byte its texels are made of.
fn uploads() -> Vec<(ImageId, u8)> {
    let backend = crate::backend::backend().expect("a backend");
    let first = |upload: &crate::texevents::ObjectUpload| {
        let at = upload.copies[0].1.offset as usize;
        // SAFETY: upload memory the backend keeps mapped, the first level's texels at `at`.
        let bytes = unsafe { std::slice::from_raw_parts(backend.buffer_mapped_ptr(upload.buffer.id()).expect("mapped").add(at), BYTES) };
        assert!(bytes.iter().all(|&b| b == bytes[0]));
        (upload.host.image, bytes[0])
    };
    take_objects().iter().map(first).collect()
}

fn image(texture: This) -> ImageId {
    host_copy_made(texture).expect("its first use made it").image
}

fn release(this: This) {
    // SAFETY: an object of ours; slot 2 of its table is its release.
    let release: extern "win64" fn(This) -> u32 = unsafe { std::mem::transmute(*(*this).table().add(2)) };
    assert_eq!(release(this), 0);
}

fn shows(table: u64, texture: This) {
    assert!(test_write(table, View::Shader(texture as usize, None)));
}

/// `list` is sent, and what waited for it has ended.
fn send(list: This) {
    crate::list::settle_submitted(&[list]);
    emptied();
}

/// The image of the last view a program was shown.
fn shown(title: &Title) -> Option<ImageId> {
    title.shown()
}

/// In a child of the test `name` for each of `ways`: how many list workers, and whether packets are checked.
fn alone(name: &str, ways: &[(&str, &str)]) -> bool {
    let test = format!("draw::linux::left_address_tests::{name}");
    ways.iter().any(|(workers, checks)| {
        crate::test_child::run_in_isolated_child_with("VSV_TEST_LEFT_ADDRESS", &test, |child| {
            // The bytes that go up are then those the CPU laid out.
            child.env("VSV_LIST_WORKERS", workers).env("VSV_PACKET_CHECK", checks).env("VSV_GPU_RETILE", "0");
        })
    })
}

const WAYS: [(&str, &str); 4] = [("0", "0"), ("8", "0"), ("0", "1"), ("8", "1")];

/// A title whose heap gave out the memory at the address, and two tables of its.
fn started() -> (Title, u64, [u64; 2]) {
    let title = Title::made();
    *title.backend.described.lock().unwrap() = Some(Default::default());
    let address = told_heap(1 << 20) as u64 + 0x1_0000;
    allocates(address);
    let table = title.table();
    (title, address, [table + 4 * 32, table + 8 * 32])
}

fn allocates(address: u64) {
    crate::wcdemand::allocated(ALLOCATOR, address as usize, BYTES);
}

/// Its memory at `address` freed and given out again, the next palette there, written with `byte`: behind its view in `table`, or before the title writes one.
fn follows(address: u64, byte: u8, table: Option<u64>) -> This {
    crate::wcdemand::freeing(ALLOCATOR, address as usize);
    allocates(address);
    let new = test_texture_at(address, &palette());
    if let Some(table) = table {
        shows(table, new);
    }
    writes(new, address, byte);
    new
}

#[test]
fn a_list_shows_the_released_palette_and_not_the_one_written_in_its_place() {
    if !alone("a_list_shows_the_released_palette_and_not_the_one_written_in_its_place", &WAYS) {
        return;
    }
    let (mut title, address, [first, second]) = started();
    let mut old = test_texture_at(address, &palette());
    writes(old, address, 0x10);
    shows(second, old);
    title.reads(second);
    title.closes();
    send(title.list);
    assert_eq!((shown(&title), uploads()), (Some(image(old)), vec![(image(old), 0x10)]));

    for byte in 0x11..0x15 {
        // Recorded and open, as the title's lists are when it lets go of a palette of before.
        shows(first, old);
        title.reads(first);
        let late = title.list;
        let was = image(old);
        release(old);
        assert!(crate::list::pending().is_some() && holds(old as usize), "it waits");

        // The second table showed the old one until now.
        let view_first = byte % 2 == 0;
        let new = follows(address, byte, view_first.then_some(second));
        assert!(crate::list::pending().is_some() && holds(old as usize), "no list ran for the allocation or the new one");
        let mut up = uploads();
        assert!(up.iter().all(|&(image, _)| image != was), "the old one keeps its bytes");
        assert_eq!(textures_at(address).iter().map(|t| t.resource).collect::<Vec<_>>(), [new]);

        if !view_first {
            shows(second, new);
        }
        title.reads(second);
        let after = title.list;
        title.closes();
        send(after);
        let is = image(new);
        assert!(is != was);
        up.extend(uploads());
        assert_eq!((shown(&title), up), (Some(is), vec![(is, byte)]));

        // Unlocked once more, before the list of the old one runs.
        writes(new, address, byte | 0x80);
        assert_eq!(uploads(), [(is, byte | 0x80)]);
        title.list = late;
        title.closes();
        send(late);
        assert_eq!(shown(&title), Some(was), "the texture of its calls");
        crate::list::releases::empty();
        assert!(!holds(old as usize));
        // The end of the old one took nothing of the new one's.
        writes(new, address, byte);
        assert_eq!(uploads(), [(is, byte)]);
        old = new;
    }
    no_wait_no_difference();
}

/// No list ran early for memory given out again, and no packet found another answer than at its call.
fn no_wait_no_difference() {
    let text = crate::list::releases::take_text(|n| n as f64);
    assert!(text.contains("created=0,") && text.contains("release_queue_met=[]"), "{text}");
    if check::on() {
        check::late::no_difference();
    }
}

#[test]
fn a_list_run_while_the_next_palette_is_made_and_written_shows_the_released_one() {
    if !alone("a_list_run_while_the_next_palette_is_made_and_written_shows_the_released_one", &WAYS) {
        return;
    }
    let (mut title, address, [first, second]) = started();
    let mut old = test_texture_at(address, &palette());
    writes(old, address, 0xff);
    shows(second, old);
    title.reads(second);
    title.closes();
    send(title.list);
    assert_eq!((shown(&title), uploads()), (Some(image(old)), vec![(image(old), 0xff)]));

    for byte in 0..128 {
        shows(first, old);
        title.reads(first);
        let was = image(old);
        release(old);
        let late = title.list as usize;
        let start = std::sync::Barrier::new(2);
        let view_first = byte % 2 == 0;
        let new = std::thread::scope(|scope| {
            scope.spawn(|| {
                start.wait();
                crate::list::settle_submitted(&[late as This]);
            });
            // From its Close on a worker may run it.
            title.closes();
            start.wait();
            follows(address, byte, view_first.then_some(second)) as usize
        }) as This;
        emptied();
        assert_eq!(shown(&title), Some(was), "{byte}: the texture of its calls");
        let mut up = uploads();
        assert!(up.iter().all(|&(image, _)| image != was), "{byte}: the old one keeps its bytes");

        if !view_first {
            shows(second, new);
        }
        title.reads(second);
        title.closes();
        send(title.list);
        let is = image(new);
        up.extend(uploads());
        assert_eq!((shown(&title), up), (Some(is), vec![(is, byte)]));
        old = new;
    }
    no_wait_no_difference();
}

#[test]
fn a_released_texture_with_memory_of_its_own_is_shown_with_its_bytes() {
    if !alone("a_released_texture_with_memory_of_its_own_is_shown_with_its_bytes", &WAYS[2..]) {
        return;
    }
    let (mut title, _, [table, _]) = started();
    let texture = crate::resource::test_committed_texture(&palette());
    let (memory, _) = crate::resource::texture_memory(texture).expect("its own");
    writes(texture, memory as u64, 0x21);
    shows(table, texture);
    assert!(host_waits(texture), "nothing has used it");
    title.reads(table);
    assert!(!host_waits(texture), "the title's fill of the table made its image, ahead of the bind");
    // SAFETY: the texture's own memory.
    unsafe { memory.cast_mut().cast::<u8>().write_bytes(0x22, BYTES) };
    release(texture);
    assert!(holds(texture as usize), "it waits");
    title.closes();
    send(title.list);
    let image = shown(&title).expect("it is shown");
    assert_eq!(uploads(), [(image, 0x21)]);
    check::late::no_difference();
}

#[test]
fn a_fill_of_a_texture_kept_for_older_lists_is_told() {
    if !check::late::checking("draw::linux::left_address_tests::a_fill_of_a_texture_kept_for_older_lists_is_told") {
        return;
    }
    let _list = crate::test_child::WaitingList::new();
    let memory = Box::leak(vec![0u8; 3 << 16].into_boxed_slice()).as_ptr() as u64;
    let address = memory.next_multiple_of(1 << 16);
    let mut target = palette();
    target[12] = 4;
    let [kept, stands] = [0, 1 << 16].map(|offset| test_texture_at(address + offset, &target));
    check::fed(stands, address);
    release(kept);
    check::fed(stands, address);
    check::fed(kept, address);
    check::late::one_difference("event_into_a_released_texture", &["released and kept for older lists"]);
}
