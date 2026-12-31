use vesuvite_gpu_abi::CONSTANT_STRIDE;
use vesuvite_gpu_abi::view_record::{Content, RAW_STRIDE, SAMPLER_WORDS, VIEW_WORDS, WORD_TAG, ZEROS, unpack, unpack_sampler};

use crate::descriptor::*;

const STEP: usize = 4 * VIEW_WORDS;

#[repr(align(32))]
#[derive(Clone, Copy)]
struct Slot(#[allow(dead_code)] [u32; VIEW_WORDS]);

struct Heap(Box<[Slot]>);

impl Heap {
    fn new() -> Self {
        Self(vec![Slot([0; VIEW_WORDS]); 8].into_boxed_slice())
    }

    fn view(&self, n: usize) -> u64 {
        self.0.as_ptr() as u64 + (n * STEP) as u64
    }

    fn sampler(&self, n: usize) -> u64 {
        self.0.as_ptr() as u64 + (n * 4 * SAMPLER_WORDS) as u64
    }
}

fn words_at<const N: usize>(handle: u64) -> [u32; N] {
    unsafe { (handle as *const [u32; N]).read_volatile() }
}

/// What the record at `handle` says to the card, with today's key, after today's readers found `view` there and its old place held no tag.
fn said(handle: u64, view: &View) -> Content {
    let record = words_at::<VIEW_WORDS>(handle);
    assert_ne!(record[0], VIEW_TAG, "a reader of the old place finds no record");
    let key = key_for(view);
    assert_eq!(view_with_key(handle, false), (key, Some(view.clone())));
    let (content, read) = unpack(record).expect("a record");
    assert_eq!(read, key);
    content
}

fn buffer_words(asked: [u32; 5]) -> [u32; 10] {
    let [format, first, count, stride, flags] = asked;
    [format, 1, 0x1688, 0, first, 0, count, stride, flags, 0]
}

/// The texture description of a placed view at `at`.
fn placed_texture(at: u64) -> ([u32; 14], [u32; 16]) {
    let mut resource = [0; 14];
    (resource[0], resource[4], resource[6], resource[7], resource[8]) = (3, 64, 64, 1 << 16 | 1, 28);
    let mut desc = [0; 16];
    (desc[0], desc[1], desc[2], desc[5]) = (28, 4, 0x1688, 1);
    (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
    (resource, desc)
}

#[test]
fn every_view_call_stores_what_its_view_shows_and_todays_readers_find_the_view() {
    let heap = Heap::new();
    let null: This = std::ptr::null();
    let image = Content::Numbered { number: 0, slot: 0 };
    // These places are nobody's: the card's shaders must not find the title's address.
    let memory = |size, stride| Content::Memory { address: ZEROS.at, size, stride, slot: 0 };

    create_cbv(null, &[0x2100_0100, 0, 80, 0], heap.view(0));
    assert_eq!(said(heap.view(0), &View::Constant(0x2100_0100, 80)), memory(80, CONSTANT_STRIDE));
    create_cbv(null, &[0x2100_0100, 0, 20, 0], heap.view(0));
    assert_eq!(said(heap.view(0), &View::Constant(0x2100_0100, 20)), memory(32, CONSTANT_STRIDE), "whole rows, as its host view");
    create_cbv(null, &[0x2100_0100, 0, 1 << 20, 0], heap.view(0));
    assert_eq!(said(heap.view(0), &View::Constant(0x2100_0100, 1 << 20)), memory(64 << 10, CONSTANT_STRIDE));
    create_cbv(null, &[0; 4], heap.view(0));
    assert_eq!(said(heap.view(0), &View::Constant(0, 0)), Content::Null);

    let buffer = crate::resource::test_buffer_at(0x5_5000_0000, 4096);
    let texture = crate::resource::test_committed_texture(&placed_texture(0).0);
    let structured = buffer_words([0, 2, 4, 32, 0]);
    create_srv(null, buffer, &structured, heap.view(1));
    assert_eq!(said(heap.view(1), &View::Shader(buffer as usize, Some(structured))), memory(128, 32));
    create_srv(null, texture, std::ptr::null(), heap.view(1));
    assert_eq!(said(heap.view(1), &View::Shader(texture as usize, None)), image);
    create_uav(null, texture, null, std::ptr::null(), heap.view(1));
    assert_eq!(said(heap.view(1), &View::Unordered(texture as usize, 0, None)), image);
    create_srv(null, null, std::ptr::null(), heap.view(1));
    assert_eq!(said(heap.view(1), &View::Shader(0, None)), Content::Null);
    let mut structure = [0; 10];
    (structure[1], structure[4]) = (11, 0x4000_0000);
    create_srv(null, null, &structure, heap.view(1));
    assert_eq!(said(heap.view(1), &View::Shader(0, Some(structure))), image);

    let mut placed = [0; 14];
    (placed[0], placed[4]) = (1, 4096);
    let mut raw = [0; 16];
    raw[..10].copy_from_slice(&buffer_words([39, 1, 16, 0, 1]));
    raw[10] = 0x2200_0000;
    create_placed_srv(null, &placed, &raw, heap.view(2));
    let view = View::Placed(false, crate::resource::placed_desc_key(&placed), normalize_placed_desc(false, &raw));
    assert_eq!(said(heap.view(2), &view), memory(64, RAW_STRIDE));
    let mut raw = [0; 16];
    raw[..10].copy_from_slice(&[39, 1, 1, 0, 16, 0, 0, 0, 1, 0]);
    raw[10] = 0x2200_0000;
    create_placed_uav(null, &placed, &raw, heap.view(2));
    let view = View::Placed(true, crate::resource::placed_desc_key(&placed), normalize_placed_desc(true, &raw));
    assert_eq!(said(heap.view(2), &view), memory(64, RAW_STRIDE));
    let (resource, desc) = placed_texture(0x5_5100_0000);
    let view = View::Placed(false, resource, desc);
    write_mip_view(heap.view(3), view.clone());
    assert_eq!(said(heap.view(3), &view), image);

    for (n, view) in [View::Sampler([3; 13]), View::ConsoleSampler([4; 27])].iter().enumerate() {
        let at = heap.sampler(9 + n);
        match view {
            View::Sampler(desc) => create_sampler(null, desc, at),
            View::ConsoleSampler(desc) => create_sampler_x(null, desc, at),
            _ => unreachable!(),
        }
        assert_eq!(view_with_key(at, true), (key_for(view), Some(view.clone())));
        assert_eq!(unpack_sampler(words_at(at)), Some((0, key_for(view))));
    }
    assert_eq!(words_at::<4>(heap.sampler(8)), [0; 4], "a sampler is 16 bytes");
    assert_eq!(words_at::<4>(heap.sampler(11)), [0; 4]);
}

#[test]
fn copies_take_a_record_whole_in_both_heap_kinds() {
    let heap = Heap::new();
    let null: This = std::ptr::null();
    for n in 0..3 {
        create_cbv(null, &[0x2100_0000 + 0x100 * n, 0, 256, 0], heap.view(n as usize));
    }
    let before: [[u32; VIEW_WORDS]; 3] = [0, 1, 2].map(|n| words_at(heap.view(n)));
    copy_simple(null, 3, heap.view(1), heap.view(0), 0);
    assert_eq!([1, 2, 3].map(|n| words_at::<VIEW_WORDS>(heap.view(n))), before, "over itself, from the last one back");
    for n in 0..2 {
        create_sampler(null, &[7 + n; 13], heap.sampler(10 + n as usize));
    }
    copy_simple(null, 2, heap.sampler(12), heap.sampler(10), 1);
    for n in 0..2 {
        assert_eq!(view_with_key(heap.sampler(12 + n as usize), true).1, Some(View::Sampler([7 + n; 13])));
    }
}

#[test]
fn a_freed_slot_names_no_view_whatever_the_title_links_there_and_takes_the_next_one() {
    let heap: &'static Heap = Box::leak(Box::new(Heap::new()));
    let (at, neighbour) = (heap.view(1), heap.view(2));
    for handle in [at, neighbour] {
        create_cbv(std::ptr::null(), &[0x2100_0100, 0, 256, 0], handle);
    }
    let was = words_at::<VIEW_WORDS>(at);
    crate::slotfree::defer(at);
    assert_eq!(view_with_key(at, false), (0, None));
    assert_eq!(words_at::<4>(at), was[..4], "what a list on the card may still read");
    unsafe { (at as *mut u32).write_volatile(neighbour as u32) };
    assert_eq!(view_with_key(at, false), (0, None), "the title's link");
    assert!(!holds_other_form(words_at(at), false), "and an empty place is no wrong form");
    assert!(view(neighbour).is_some());
    create_cbv(std::ptr::null(), &[0x2100_0100, 0, 256, 0], at);
    assert_eq!(words_at::<VIEW_WORDS>(at), was);
}

#[test]
fn a_place_read_in_another_form_is_counted_and_an_empty_one_is_not() {
    let heap = Heap::new();
    let null: This = std::ptr::null();
    create_cbv(null, &[0x2100_0100, 0, 256, 0], heap.view(0));
    create_srv(null, null, std::ptr::null(), heap.view(1));
    create_sampler(null, &[7; 13], heap.sampler(4));
    for (handle, sampler) in [(heap.view(0), true), (heap.view(1), true), (heap.sampler(4), false)] {
        let before = WRONG_FORM.get();
        assert_eq!(view_with_key(handle, sampler), (0, None));
        assert!(WRONG_FORM.get() > before, "a view read as a sampler, or a sampler as a view");
        assert!(view_with_key(handle, !sampler).1.is_some());
    }
    let key = key_for(&View::Constant(0x2100_0100, 256));
    let before_the_change = [VIEW_TAG, key as u32, (key >> 32) as u32, 0];
    for sampler in [false, true] {
        assert!(holds_other_form(before_the_change, sampler), "a writer that was missed");
        for empty in [[0; 4], [0x2001_0040, 0, 0, 0]] {
            assert!(!holds_other_form(empty, sampler));
        }
        let [.., shape] = words_at::<4>(heap.view(0));
        assert_eq!(holds_other_form([ZEROS.at as u32, 0, 0, shape], sampler), sampler, "a freed view place");
    }
    assert_eq!(WORD_TAG, 5);
}

#[cfg(debug_assertions)]
#[test]
fn a_registered_heap_read_in_the_wrong_form_stops_a_test() {
    let slots: &'static Heap = Box::leak(Box::new(Heap::new()));
    let heap: &'static crate::descriptor::Heap = Box::leak(test_view_heap_at(slots.view(0), 8));
    test_register(heap);
    assert_eq!(read_key(slots.view(1), false), [0; 3]);
    assert!(std::panic::catch_unwind(|| read_key(slots.view(1), true)).is_err());
}

/// Runs `test` of this file alone in its process, started as a run is; `false` in the parent, once that passed.
fn started(test: &str) -> bool {
    let name = format!("{}::{test}", module_path!().split_once("::").unwrap().1);
    let child = crate::test_child::run_in_isolated_child_with("VSV_TEST_CARDREC_START", &name, |_| ());
    if child {
        assert_eq!(crate::shader_interface::read_at_start(), Ok(()));
    }
    child
}

#[test]
fn the_devices_calls_store_the_same_for_todays_readers_with_final_records_on() {
    if !started("the_devices_calls_store_the_same_for_todays_readers_with_final_records_on") {
        return;
    }
    every_view_call_stores_what_its_view_shows_and_todays_readers_find_the_view();
    copies_take_a_record_whole_in_both_heap_kinds();
    a_freed_slot_names_no_view_whatever_the_title_links_there_and_takes_the_next_one();
    a_place_read_in_another_form_is_counted_and_an_empty_one_is_not();
    super::slot_write_tests::a_sampler_goes_to_its_place_in_the_set_wherever_it_comes_from();
    assert_ne!(super::report::view_calls_for_test(), 0);
}
