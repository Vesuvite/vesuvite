//! The view pool and the heap in one memory, with stand-ins for the driver and for libdrm.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;

use ash::vk::{self, Handle};
use vesuvite_gpu_abi::graphics_heap::{CARD, CARD_BYTES, HELD, LEAD};
use vesuvite_gpu_abi::{BackendError, BackendResult, MemoryKind};

use super::super::{Call, ROUNDING, UPPER_HALF, hand_on};
use super::fixed_memory::{ASKED, DRIVERS_OWN, LIBDRM, STUBBORN, alive, alloc, free};
use crate::memory::address_class::Way;
use crate::memory::graphics_heap::one_memory::{HEAP_IN_ONE, ONE, PARTS, Steps, make};
use crate::memory::graphics_heap::owner::Ends;
use crate::memory::placed::way_l::Allocated;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Buffer(usize),
    TooLarge(usize),
    OffItsGrain(usize),
    NoCommonType,
    Memory,
    Bind(usize),
    Elsewhere(usize),
}

/// What the stand-in driver has made and not taken back.
#[derive(Default)]
struct Book {
    /// By handle: the length, and the memory and offset it is bound to.
    buffers: BTreeMap<u64, (u64, Option<(u64, u64)>)>,
    made: u64,
    /// What went, in order.
    ended: Vec<&'static str>,
    faults: Vec<String>,
}

#[derive(Clone, Default)]
struct Books(Rc<RefCell<Book>>);

impl Ends for Books {
    fn destroy(&self, buffer: vk::Buffer) {
        let mut book = self.0.borrow_mut();
        book.ended.push("buffer");
        if book.buffers.remove(&buffer.as_raw()).is_none() {
            book.faults.push(format!("{buffer:?} ended twice"));
        }
    }

    fn free(&self, memory: vk::DeviceMemory) {
        let mut book = self.0.borrow_mut();
        book.ended.push("memory");
        if !book.buffers.is_empty() {
            let left = book.buffers.len();
            book.faults.push(format!("the memory went before {left} of its buffers"));
        }
        unsafe { free(memory.as_raw() as *mut _) };
    }
}

struct Card {
    books: Books,
    fails: Option<Step>,
    /// It takes its addresses from us; else from libdrm behind our back.
    asks: bool,
    /// It asks for this much more than the memory, as with `RADV_DEBUG=vm`.
    gap: u64,
    allocations: Cell<u32>,
}

fn card(fails: Option<Step>) -> Card {
    Card { books: Books::default(), fails, asks: true, gap: 0, allocations: Cell::new(0) }
}

impl Card {
    /// Which of the two `buffer` is.
    fn which(&self, buffer: vk::Buffer) -> usize {
        let len = self.books.0.borrow().buffers[&buffer.as_raw()].0;
        PARTS.iter().position(|part| part.len == len).expect("one of the two")
    }

    fn made(&self) -> BackendResult<([u64; 2], impl Drop + use<>)> {
        make(&Way::L, self, MemoryKind::CardMapped).map(|pair| (pair.buffers.map(|buffer| self.address(buffer)), pair.owner))
    }

    fn nothing_is_left(&self, what: &str) {
        let book = self.books.0.borrow();
        assert!(book.faults.is_empty(), "{what}: {:?}", book.faults);
        assert!(book.buffers.is_empty() && alive().is_empty(), "{what}: {:x?}, ranges {:x?}", book.buffers, alive());
    }
}

fn no(what: &str) -> BackendError {
    BackendError::Unsupported(what.into())
}

impl Steps for Card {
    type Ends = Books;

    fn ends(&self) -> Books {
        self.books.clone()
    }

    fn buffer(&self, len: u64) -> BackendResult<vk::Buffer> {
        let mut book = self.books.0.borrow_mut();
        if self.fails == Some(Step::Buffer(book.buffers.len())) {
            return Err(no("no buffer"));
        }
        // Memory of the driver's own meanwhile, as large as ours: no wish may stand yet.
        let (mut at, mut handle) = (0, std::ptr::null_mut());
        let call = Call { size: ONE.len, align: 2 << 20, required: 0, flags: UPPER_HALF };
        assert_eq!(unsafe { hand_on(Some(LIBDRM), std::ptr::null_mut(), 0, call, &mut at, &mut handle) }, 0);
        assert_eq!(ASKED.with_borrow(|a| a.last().unwrap().required), 0, "a wish around a buffer's creation");
        unsafe { free(handle) };
        book.made += 1;
        let raw = book.made;
        book.buffers.insert(raw, (len, None));
        Ok(vk::Buffer::from_raw(raw))
    }

    fn needs(&self, buffer: vk::Buffer) -> vk::MemoryRequirements {
        let i = self.which(buffer);
        let one_more = u64::from(self.fails == Some(Step::TooLarge(i)));
        // The two offsets are on 64 KiB and no more.
        let alignment = if self.fails == Some(Step::OffItsGrain(i)) { 128 << 10 } else { 64 << 10 };
        let memory_type_bits = if self.fails == Some(Step::NoCommonType) { 1 << i } else { 0b110 | 1 << (3 + i) };
        vk::MemoryRequirements { size: PARTS[i].len + one_more, alignment, memory_type_bits }
    }

    fn memory_type(&self, bits: u32) -> BackendResult<u32> {
        if bits == 0 { Err(no("no type for both")) } else { assert_eq!(bits, 0b110, "the types of both"); Ok(bits.trailing_zeros()) }
    }

    fn allocate(&self, memory_type: u32) -> Allocated {
        assert_eq!(memory_type, 1);
        self.allocations.set(self.allocations.get() + 1);
        if self.fails == Some(Step::Memory) {
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        }
        let (mut at, mut handle) = (0, std::ptr::null_mut());
        let call = Call { size: ONE.len + self.gap, align: 2 << 20, required: 0, flags: UPPER_HALF };
        let error = unsafe {
            if self.asks {
                hand_on(Some(LIBDRM), std::ptr::null_mut(), 0, call, &mut at, &mut handle)
            } else {
                alloc(std::ptr::null_mut(), 0, call.size, call.align, call.required, &mut at, &mut handle, call.flags)
            }
        };
        if error == 0 { Ok(vk::DeviceMemory::from_raw(at)) } else { Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) }
    }

    fn bind(&self, buffer: vk::Buffer, memory: vk::DeviceMemory, offset: u64) -> BackendResult<()> {
        if self.fails == Some(Step::Bind(self.which(buffer))) {
            return Err(no("not bound"));
        }
        self.books.0.borrow_mut().buffers.get_mut(&buffer.as_raw()).expect("alive").1 = Some((memory.as_raw(), offset));
        Ok(())
    }

    fn address(&self, buffer: vk::Buffer) -> u64 {
        let (memory, offset) = self.books.0.borrow().buffers[&buffer.as_raw()].1.expect("bound");
        let beside = if self.fails == Some(Step::Elsewhere(self.which(buffer))) { 0x1_0000 } else { 0 };
        memory + offset + beside
    }
}

#[test]
fn the_memory_is_whole_blocks_of_two_mib_around_both() {
    assert_eq!((ONE.at, ONE.len, ONE.at % (2 << 20)), (0x2000_0000, 230 << 20, 0));
    assert_eq!(PARTS.map(|part| part.at - ONE.at), [0x1_0000, 0xb1_0000]);
    assert_eq!((HEAP_IN_ONE, PARTS[1].len), (0xb1_0000, CARD_BYTES));
    assert!(PARTS.iter().all(|part| ONE.holds(part.at, part.len)) && HEAP_IN_ONE != LEAD);
}

#[test]
fn both_lie_at_the_titles_addresses_in_one_memory_and_again_after_it_went() {
    for round in 0..3 {
        let card = card(None);
        let (cards, owner) = card.made().expect("made");
        assert_eq!((cards, alive()), ([HELD.at, CARD.at], vec![ONE.at]), "round {round}");
        assert_eq!(card.allocations.get(), 1);
        let sent = ASKED.with_borrow(|a| *a.last().unwrap());
        assert_eq!((sent.required, sent.size, sent.align), (ONE.at, ONE.len, 2 << 20), "no alignment is lowered");
        drop(owner);
        assert_eq!(card.books.0.borrow().ended, ["buffer", "buffer", "memory"], "round {round}");
        card.nothing_is_left("let go");
    }
}

#[test]
fn a_step_that_fails_leaves_nothing_and_gives_nothing() {
    let steps = [
        (Step::Buffer(0), "no buffer", 0),
        (Step::Buffer(1), "no buffer", 0),
        (Step::TooLarge(0), "wants 11534337 bytes", 0),
        (Step::TooLarge(1), "for 0x20b10000 wants", 0),
        (Step::OffItsGrain(0), "at 0x10000 of one memory", 0),
        (Step::OffItsGrain(1), "at 0xb10000 of one memory", 0),
        (Step::NoCommonType, "no type for both", 0),
        (Step::Memory, "ERROR_OUT_OF_DEVICE_MEMORY", 1),
        (Step::Bind(0), "not bound", 1),
        (Step::Bind(1), "not bound", 1),
        (Step::Elsewhere(0), "for 0x20010000 at 0x20020000", 1),
        (Step::Elsewhere(1), "for 0x20b10000 at 0x20b20000", 1),
    ];
    for (step, says, allocations) in steps {
        let card = card(Some(step));
        let error = card.made().map(|(cards, _)| cards).expect_err("it was let through").to_string();
        assert!(error.contains(says) && error.contains("0x20000000"), "{step:?}: {error}");
        assert_eq!(card.allocations.get(), allocations, "{step:?}");
        card.nothing_is_left(&format!("{step:?}"));
    }
}

#[test]
fn an_address_libdrm_does_not_give_is_no_heap() {
    // Another part of the process has the middle of it.
    let (mut at, mut handle) = (0, std::ptr::null_mut());
    assert_eq!(unsafe { alloc(std::ptr::null_mut(), 0, 4096, 4096, CARD.at + (64 << 20), &mut at, &mut handle, 0) }, 0);
    let taken = card(None);
    let error = taken.made().map(|(cards, _)| cards).expect_err("taken").to_string();
    assert!(error.contains("libdrm refused with -12"), "{error}");
    assert_eq!(alive(), [at], "theirs stays");
    unsafe { free(handle) };
    taken.nothing_is_left("taken");

    let elsewhere = card(None);
    STUBBORN.set(Some(0x7000_0000));
    let made = elsewhere.made().map(|(cards, _)| cards);
    STUBBORN.set(None);
    let error = made.expect_err("a range elsewhere").to_string();
    assert!(error.contains("libdrm gave 0x70000000, which was refused"), "{error}");
    elsewhere.nothing_is_left("elsewhere");
}

#[test]
fn a_wish_nobody_took_up_is_no_heap() {
    for (asks, gap, says) in [(false, 0, "did not call our function"), (true, ROUNDING, "asked for no range like this memory's")] {
        let card = Card { asks, gap, ..card(None) };
        let error = card.made().map(|(cards, _)| cards).expect_err("the driver's own address").to_string();
        assert!(error.contains(says) && error.contains(&format!("{:#x}", DRIVERS_OWN + (HELD.at - ONE.at))), "{error}");
        card.nothing_is_left(says);
    }
}

#[test]
fn no_other_way_makes_it() {
    for way in [Way::Normal { tried: false }, Way::Normal { tried: true }, Way::Neither("both reasons".into())] {
        let card = card(None);
        assert!(make(&way, &card, MemoryKind::Card).is_err(), "{way:?}");
        assert_eq!((card.allocations.get(), card.books.0.borrow().made), (0, 0), "{way:?}");
    }
}
