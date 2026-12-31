//! The title's release of a buffer its creation hooks registered (`crate::wcheap`), told through a hook and by no object's release, while a list holds packets that name it: where the heap's allocations are told to us the copy stands until the list has run, elsewhere the list runs first.

use std::sync::atomic::Ordering::Relaxed;

use super::draw::micro_capture_tests::{BackendAdapter, RecordingMicroCaptureBackend};
use crate::bufobj;
use crate::regions::{REFUSED, Refused, reserved, taken_at};
use crate::test_child::WaitingList;
use crate::wcheap::{self, Resource};

const LEN: usize = 0x1000;
/// Bits of the title's mem_flags: the creation allocated the memory; a readback buffer.
const ALLOCATED: u16 = 4;
const READBACK: u16 = 2 << 3;
const UNORDERED: u16 = 0x80;

/// A buffer as the hooks see the title create it at `memory`.
fn create(bind: u16, mem_flags: u16, memory: usize) -> Resource {
    let resource = Resource { mem_flags, bind, memory, len: LEN };
    let allocates = mem_flags & ALLOCATED != 0;
    wcheap::creating(bind, mem_flags, allocates, false);
    if allocates {
        crate::shadow::register(memory, memory as u64, LEN as u64);
        wcheap::created(resource, false);
    } else {
        wcheap::created_borrowed(resource);
    }
    wcheap::create_ended(true);
    resource
}

#[test]
fn a_buffer_released_through_a_hook_goes_after_the_lists_that_hold_packets() {
    const NAME: &str = "draw::linux::held_release_tests::a_buffer_released_through_a_hook_goes_after_the_lists_that_hold_packets";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_HELD_RELEASE", NAME, |_| ()) {
        return;
    }
    crate::backend::install_backend(Box::new(BackendAdapter(RecordingMicroCaptureBackend::new(65535))));
    crate::host::host().expect("a host");
    const HEAP: usize = 1 << 20;
    let heap = (Box::leak(vec![0u64; HEAP / 4].into_boxed_slice()).as_ptr() as usize).next_multiple_of(1 << 16);
    reserved(heap, HEAP, 0x2000_3000, 0x283, 0x2404, true);
    assert!(crate::regions::in_wc_heap(heap, HEAP));
    wcheap::borrowed_releases_seen();
    let at = |n: usize| heap + n * 0x1_0000;
    let list = std::thread::spawn(WaitingList::new).join().unwrap();
    // Another thread's packet, whose run says what stands at its address then.
    let names = |buffer: &Resource| std::thread::scope(|s| s.spawn(|| list.writes(buffer.memory as u64 + 16)).join().unwrap());
    let refused = || REFUSED[Refused::Write as usize].load(Relaxed);

    let owned = create(0, ALLOCATED, at(0));
    let object = bufobj::at(owned.memory).expect("an object");
    names(&owned);
    wcheap::released(at(1), 0);
    wcheap::buffer_releasing(owned);
    assert!(list.waits() && !object.gone(), "nothing goes: no buffer there, or told by its parts' release");
    assert!(object.in_class());
    wcheap::released(owned.memory, 0);
    assert!(!list.waits() && object.gone());
    assert!(!object.in_class(), "the packet's write found the object");
    list.records();
    wcheap::released(owned.memory, 0);
    assert!(list.waits(), "it has gone already");

    let borrowed = create(0, 0, at(2));
    let object = bufobj::at(borrowed.memory).expect("an object on borrowed memory");
    names(&borrowed);
    wcheap::released(borrowed.memory, 0);
    assert!(list.waits() && !object.gone(), "its own release names it");
    wcheap::buffer_releasing(borrowed);
    assert!(!list.waits() && object.gone() && !object.in_class());

    for (what, flags, kind) in [("taken", ALLOCATED, 0), ("readback", ALLOCATED | READBACK, 0)] {
        let buffer = create(UNORDERED, flags, at(3));
        assert!(taken_at(buffer.memory) && bufobj::at(buffer.memory).is_none(), "{what}");
        names(&buffer);
        let before = refused();
        wcheap::released(buffer.memory, kind);
        assert!(!list.waits() && !taken_at(buffer.memory), "{what}");
        assert_eq!(refused(), before + 1, "{what}: the packet's write found the card's buffer");
    }
}

/// The allocator of the title's heap, as its detours name it.
pub(super) const ALLOCATOR: usize = 0x77_0000;

/// The heap, whose allocations are told to us.
pub(super) fn told_heap(len: usize) -> usize {
    let memory = crate::test_pages::map(0, len + (1 << 16), crate::test_pages::Access::Write);
    let heap = (memory as usize).next_multiple_of(1 << 16);
    reserved(heap, len, 0x2000_3000, 0x283, 0x2404, true);
    crate::wcdemand::arm(ALLOCATOR);
    crate::wcdemand::reserved(heap, len, 4);
    assert!(crate::regions::in_wc_heap(heap, len) && crate::wcdemand::in_span(heap, len));
    heap
}

#[test]
fn a_buffer_of_the_told_heap_stands_until_its_lists_have_run_or_its_memory_is_given_out() {
    const NAME: &str = "draw::linux::held_release_tests::a_buffer_of_the_told_heap_stands_until_its_lists_have_run_or_its_memory_is_given_out";
    let child = |workers| crate::test_child::run_in_isolated_child_with("VSV_TEST_TOLD_RELEASE", NAME, |child| _ = child.env("VSV_LIST_WORKERS", workers));
    if !["0", "8"].into_iter().any(child) {
        return;
    }
    crate::backend::install_backend(Box::new(BackendAdapter(RecordingMicroCaptureBackend::new(65535))));
    crate::host::host().expect("a host");
    let heap = told_heap(1 << 20);
    wcheap::borrowed_releases_seen();
    let list = std::thread::spawn(WaitingList::new).join().unwrap();
    let copy = |buffer: &Resource| crate::shadow::find(buffer.memory as u64, LEN as u64);
    let made = |n: usize, bind, flags| {
        let at = heap + n * 0x1_0000;
        crate::wcdemand::allocated(ALLOCATOR, at, LEN);
        create(bind, flags, at)
    };
    let freed = |buffer: &Resource| {
        wcheap::released(buffer.memory, 0);
        crate::wcdemand::freeing(ALLOCATOR, buffer.memory);
    };
    if !list.waits() {
        list.records();
    }

    let first = made(0, 0, ALLOCATED);
    let (object, old) = (bufobj::at(first.memory).expect("an object"), copy(&first).expect("its copy"));
    freed(&first);
    assert!(list.waits() && object.gone() && bufobj::at(first.memory).is_none(), "the title's no longer: nothing uploads for it");
    assert!(copy(&first).is_some_and(|copy| std::sync::Arc::ptr_eq(&copy, &old)), "a packet that runs now finds its copy");
    list.sent();
    assert!(copy(&first).is_none_or(|copy| !std::sync::Arc::ptr_eq(&copy, &old)));

    list.records();
    let second = made(1, 0, ALLOCATED);
    let old = copy(&second).expect("its copy");
    freed(&second);
    assert!(list.waits());
    let again = made(1, 0, ALLOCATED);
    assert!(!list.waits(), "the heap gives its memory out again: the lists run first");
    assert!(copy(&again).is_some_and(|copy| !std::sync::Arc::ptr_eq(&copy, &old)), "and the new buffer has a copy of its own");

    list.records();
    let taken = made(2, UNORDERED, ALLOCATED);
    freed(&taken);
    assert!(list.waits() && taken_at(taken.memory), "still the card's for a packet's write");
    list.sent();
    assert!(!taken_at(taken.memory));

    list.records();
    let unused = made(3, 0, ALLOCATED);
    freed(&unused);
    assert!(!list.waits(), "its first use would read memory given back");
    list.records();
    let readback = made(4, UNORDERED, ALLOCATED | READBACK);
    freed(&readback);
    assert!(!list.waits() && !taken_at(readback.memory), "its bytes would go into memory given back");
}
