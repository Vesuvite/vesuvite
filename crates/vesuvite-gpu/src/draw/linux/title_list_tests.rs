//! List memory the way the title gets it: the method in its list's table, over a real address range, until the list is reset or gone.

use vesuvite_gpu_abi::address_map::LIST_MEMORY;

use super::tests::MockDrawBackend;
use crate::object::This;

/// The list's own method in `slot`.
unsafe fn method<F: Copy>(list: This, slot: usize) -> F {
    // SAFETY: the object starts with its table; the caller names the method's type.
    unsafe { std::mem::transmute_copy(&*(*list.cast::<*const *const ()>()).add(slot)) }
}

#[test]
fn a_title_list_gets_memory_through_its_table_and_gives_it_back_at_its_reset_and_release() {
    if !crate::test_child::run_in_isolated_child_with(
        "VSV_TEST_LIST_MEMORY",
        "draw::linux::title_list_tests::a_title_list_gets_memory_through_its_table_and_gives_it_back_at_its_reset_and_release",
        |_| (),
    ) {
        return;
    }
    // The mock's card memory at the window's addresses.
    let at = crate::test_pages::map(LIST_MEMORY.at, LIST_MEMORY.len as usize, crate::test_pages::Access::Write);
    let mut backend = MockDrawBackend::new();
    backend.makes_fixed = true;
    crate::backend::install_backend(Box::new(backend));
    crate::listmem::open(at as usize).unwrap();
    let (allocator, list) = crate::list::test_newer_list();
    // SAFETY: the types of the methods in the table (`tables`).
    let (allocate, reset, close): (extern "win64" fn(This, u32, u32) -> *mut u8, extern "win64" fn(This, This, This) -> i32, extern "win64" fn(This) -> i32) =
        unsafe { (method(list, 148), method(list, 10), method(list, 9)) };
    let [first, second] = [100, 256 << 10].map(|bytes| allocate(list, bytes, 64));
    assert_eq!((first as u64, second as u64 % 256), (LIST_MEMORY.at, 0));
    // SAFETY: memory the list was given.
    unsafe {
        first.write(7);
        assert_eq!(second.add((256 << 10) - 1).read(), 0);
    }
    let copy = crate::shadow::find(first as u64 + 8, 4).expect("a root view there is answered");
    assert_eq!(copy.offset(first as u64 + 8), 8);
    assert_eq!(close(list), 0);
    assert_eq!(crate::listmem::taken_for_test(), 8, "four granules for each of the two hand-outs");
    assert_eq!(reset(list, allocator, std::ptr::null()), 0);
    crate::frame::reap();
    assert_eq!(crate::listmem::taken_for_test(), 0, "a list never sent gives it back at its reset");
    let again = allocate(list, 100, 64);
    // SAFETY: as above.
    assert_eq!((again, unsafe { again.read() }), (first, 0), "the same memory, zero again");
    // SAFETY: the release of an object no one else holds.
    let release: extern "win64" fn(This) -> u32 = unsafe { method(list, 2) };
    assert_eq!(release(list), 0);
    crate::frame::reap();
    assert_eq!(crate::listmem::taken_for_test(), 0);
}
