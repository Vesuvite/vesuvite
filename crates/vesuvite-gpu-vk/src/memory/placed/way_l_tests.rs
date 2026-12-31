//! Fixed memory by way L, with stand-ins for drivers and for libdrm.

use std::cell::{Cell, RefCell};
use std::ffi::{c_int, c_void};

use ash::vk::{self, Handle};
use vesuvite_gpu_abi::{BackendError, BackendResult, MemoryKind, MemoryPool};

use super::super::{Call, IN_32_BITS, Libdrm, ROUNDING, UPPER_HALF, hand_on};
use crate::memory::address_class::{AddressClass, Way};
use crate::memory::placed::FixedParts;
use crate::memory::placed::way_l::{Allocated, Driver, at_title_address, find};

const AREA: u64 = 0x1d_9000_0000;
const LIST: u64 = 0x1f_c000_0000;
const LEN: u64 = 64 << 20;
pub(super) const DRIVERS_OWN: u64 = 0xffff_8001_0020_0000;

thread_local! {
    /// The stand-in for libdrm's book: where the ranges lie that are not freed; a handle is its range's address.
    static BOOK: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
    pub(super) static ASKED: RefCell<Vec<Call>> = const { RefCell::new(Vec::new()) };
    /// How often the drivers of the process have called us.
    static CALLED: Cell<u64> = const { Cell::new(0) };
    /// An address libdrm gives whatever is asked of it.
    pub(super) static STUBBORN: Cell<Option<u64>> = const { Cell::new(None) };
}

pub(super) unsafe extern "C" fn alloc(
    _: *mut c_void,
    _: u32,
    size: u64,
    align: u64,
    required: u64,
    at: *mut u64,
    handle: *mut *mut c_void,
    flags: u64,
) -> c_int {
    ASKED.with_borrow_mut(|a| a.push(Call { size, align, required, flags }));
    BOOK.with_borrow_mut(|book| {
        let lies = STUBBORN.get().unwrap_or(match required {
            0 => DRIVERS_OWN + ((book.len() as u64) << 32),
            required => required,
        });
        if book.iter().any(|&(start, len)| lies < start + len && start < lies + size) {
            return -libc::ENOMEM;
        }
        book.push((lies, size));
        unsafe { (*at, *handle) = (lies, lies as *mut c_void) };
        0
    })
}

pub(super) unsafe extern "C" fn free(handle: *mut c_void) -> c_int {
    BOOK.with_borrow_mut(|book| {
        let i = book.iter().position(|&(at, _)| at == handle as u64).expect("a range that is not freed");
        book.remove(i);
    });
    0
}

pub(super) const LIBDRM: Libdrm = Libdrm { alloc, free };

/// What the driver does with a buffer that asks for an address.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Normal {
    Refuses,
    PutsElsewhere,
    Gives,
}

struct StandIn {
    normal: Normal,
    /// It takes its addresses from us; else from libdrm behind our back.
    asks: bool,
    /// The buffer lies this much beside its memory.
    beside: u64,
    /// It asks for this much more than the memory, as with `RADV_DEBUG=vm`.
    gap: u64,
    at: u64,
    /// `make` by the wish on the buffer, and without.
    made: Cell<[u32; 2]>,
}

fn driver(normal: Normal, asks: bool, at: u64) -> StandIn {
    StandIn { normal, asks, beside: 0, gap: 0, at, made: Cell::new([0; 2]) }
}

impl StandIn {
    fn range(&self, size: u64, flags: u64, required: u64) -> Result<u64, vk::Result> {
        let call = Call { size, align: 2 << 20, required, flags };
        let (mut at, mut handle) = (0, std::ptr::null_mut());
        let error = if self.asks {
            CALLED.set(CALLED.get() + 1);
            unsafe { hand_on(Some(LIBDRM), std::ptr::null_mut(), 0, call, &mut at, &mut handle) }
        } else {
            unsafe { alloc(std::ptr::null_mut(), 0, call.size, call.align, call.required, &mut at, &mut handle, call.flags) }
        };
        if error == 0 { Ok(at) } else { Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) }
    }
}

impl Driver for StandIn {
    fn make(
        &self,
        wish_on_buffer: bool,
        around: impl FnOnce(u64, &dyn Fn() -> Allocated) -> Allocated,
    ) -> BackendResult<FixedParts> {
        let mut made = self.made.get();
        made[usize::from(!wish_on_buffer)] += 1;
        self.made.set(made);
        // Memory of the driver's own while it makes the buffer, as large as ours: no wish may stand yet.
        let own = self.range(LEN, UPPER_HALF, 0).expect("the driver's own");
        assert_eq!(ASKED.with_borrow(|a| a.last().unwrap().required), 0, "a wish around the buffer's creation");
        unsafe { free(own as *mut c_void) };
        let required = if wish_on_buffer && self.normal == Normal::Gives { self.at } else { 0 };
        let memory = around(LEN, &|| {
            if wish_on_buffer && self.normal == Normal::Refuses {
                return Err(vk::Result::ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS);
            }
            self.range(LEN + self.gap, UPPER_HALF, required).map(vk::DeviceMemory::from_raw)
        })
        .map_err(|error| BackendError::Unsupported(error.to_string()))?;
        Ok(FixedParts { buffer: vk::Buffer::null(), memory, memory_type: 0, kind: MemoryKind::Card, card: memory.as_raw() + self.beside })
    }

    fn give_back(&self, parts: FixedParts) {
        unsafe { free(parts.memory.as_raw() as *mut c_void) };
    }
}

fn found(driver: &StandIn) -> Way {
    let alive_before = alive();
    let way = find(CALLED.get(), driver, driver.at);
    assert_eq!(alive(), alive_before, "a try leaves nothing");
    driver.made.set([0; 2]);
    way
}

fn lie(way: &Way, driver: &StandIn) -> Result<u64, String> {
    at_title_address(way, driver, driver.at).map(|parts| parts.card).map_err(|e| e.to_string())
}

pub(super) fn alive() -> Vec<u64> {
    BOOK.with_borrow(|book| book.iter().map(|&(at, _)| at).collect())
}

/// Another card's driver in this process has taken an address from us.
fn another_has_called() {
    let other = driver(Normal::PutsElsewhere, true, LIST);
    let own = other.range(LEN, UPPER_HALF, 0).unwrap();
    unsafe { free(own as *mut c_void) };
    assert!(CALLED.get() > 0);
}

#[test]
fn where_nobody_ever_asked_us_nothing_is_tried_and_a_refusal_says_both() {
    for normal in [Normal::Gives, Normal::PutsElsewhere, Normal::Refuses] {
        let driver = driver(normal, false, AREA);
        let way = find(0, &driver, AREA);
        assert_eq!((&way, driver.made.get()), (&Way::Normal { tried: false }, [0, 0]), "no allocation more than today");
        let says = way.beside_a_refusal();
        assert!(says.contains("does not give the address") && says.contains("never asked our function"), "{says}");
    }
}

#[test]
fn a_driver_that_gives_the_address_is_never_wished_anything() {
    another_has_called();
    for asks in [false, true] {
        let driver = driver(Normal::Gives, asks, AREA);
        assert_eq!(find(CALLED.get(), &driver, AREA), Way::Normal { tried: true });
        assert_eq!((driver.made.get(), alive()), ([1, 0], vec![]), "one normal try, no wish");
    }
}

#[test]
fn a_driver_that_asks_us_has_way_l_after_a_real_try() {
    another_has_called();
    for normal in [Normal::Refuses, Normal::PutsElsewhere] {
        let driver = driver(normal, true, AREA);
        assert_eq!(find(CALLED.get(), &driver, AREA), Way::L, "{normal:?}");
        assert_eq!((driver.made.get(), alive()), ([1, 1], vec![]), "{normal:?}");
        let sent = ASKED.with_borrow(|a| *a.last().unwrap());
        assert_eq!((sent.required, sent.flags & (UPPER_HALF | IN_32_BITS)), (AREA, 0));
    }
}

#[test]
fn a_device_with_neither_way_says_why() {
    another_has_called();
    let why = |driver: &StandIn| match found(driver) {
        Way::Neither(why) => why,
        way => panic!("{way:?}"),
    };
    let silent = why(&driver(Normal::Refuses, false, AREA));
    assert!(silent.contains("0x1d90000000") && silent.contains("did not call our function"), "{silent}");

    let mut gap = driver(Normal::PutsElsewhere, true, AREA);
    gap.gap = ROUNDING;
    let gap = why(&gap);
    assert!(gap.contains(&LEN.to_string()) && gap.contains(&(LEN + ROUNDING).to_string()), "the size to be made and the size asked for: {gap}");

    let mut beside = driver(Normal::Refuses, true, AREA);
    beside.beside = 0x1_0000;
    assert!(why(&beside).contains("0x1d90010000"));

    BOOK.with_borrow_mut(|book| book.push((AREA, 4096)));
    let refused = why(&driver(Normal::Refuses, true, AREA));
    assert!(refused.contains("libdrm refused with -12"), "{refused}");
}

/// Every device of a process beside every other: the title's ranges and the classes of our own memory go by the one answer.
#[test]
fn of_two_devices_in_a_process_each_has_one_answer_for_everybody() {
    another_has_called();
    for round in 0..2 {
        for (normal, asks, gap) in [
            (Normal::PutsElsewhere, true, 0),
            (Normal::Gives, false, 0),
            (Normal::PutsElsewhere, true, ROUNDING),
            (Normal::Gives, true, 0),
            (Normal::PutsElsewhere, false, 0),
        ] {
            BOOK.with_borrow_mut(Vec::clear);
            let what = format!("round {round}: {normal:?}, asks {asks}, gap {gap}");
            let mut driver = driver(normal, asks, AREA);
            driver.gap = gap;
            let way = found(&driver);
            let fixed = lie(&way, &driver);
            let class = AddressClass::of(&way, MemoryPool::Copies, true);
            match way {
                Way::L => assert_eq!((fixed, class, driver.made.get()), (Ok(AREA), AddressClass::Below64GiB, [0, 1]), "{what}"),
                Way::Normal { .. } => assert_eq!((fixed, class, driver.made.get()), (Ok(AREA), AddressClass::Drivers, [1, 0]), "{what}"),
                Way::Neither(_) => {
                    assert!(fixed.is_err(), "{what}: published elsewhere");
                    assert_eq!((class, driver.made.get(), alive()), (AddressClass::Drivers, [0, 0], vec![]), "{what}");
                }
            }
        }
    }
}

#[test]
fn the_normal_way_leaves_the_comparison_to_its_caller() {
    another_has_called();
    for tried in [false, true] {
        BOOK.with_borrow_mut(Vec::clear);
        let elsewhere = driver(Normal::PutsElsewhere, false, AREA);
        assert_eq!(lie(&Way::Normal { tried }, &elsewhere), Ok(DRIVERS_OWN), "as before");
        assert!(lie(&Way::Normal { tried }, &driver(Normal::Refuses, true, AREA)).is_err_and(|e| !e.contains("way L")));
        assert_eq!(elsewhere.made.get(), [1, 0]);
    }
}

#[test]
fn a_wish_nobody_took_up_publishes_nothing() {
    for (normal, asks, gap) in [(Normal::PutsElsewhere, false, 0), (Normal::Gives, false, 0), (Normal::PutsElsewhere, true, ROUNDING)] {
        let mut driver = driver(normal, asks, AREA);
        driver.gap = gap;
        let error = lie(&Way::L, &driver).expect_err("a wrong address was published");
        assert!(error.contains("0x1d90000000") && error.contains("0xffff800100200000"), "both addresses: {error}");
        assert_eq!((driver.made.get(), alive()), ([0, 1], vec![]), "freed, and no other way tried");
    }
}

#[test]
fn a_range_is_had_again_after_it_was_freed_and_not_before() {
    let driver = driver(Normal::PutsElsewhere, true, AREA);
    for round in 0..3 {
        let parts = at_title_address(&Way::L, &driver, AREA).unwrap();
        assert_eq!(parts.card, AREA, "round {round}");
        assert!(lie(&Way::L, &driver).unwrap_err().contains("0x1d90000000"), "round {round}");
        assert_eq!(alive(), [AREA], "round {round}: the first is untouched");
        driver.give_back(parts);
        assert!(alive().is_empty());
    }
}

#[test]
fn a_wrong_address_is_freed_and_named_beside_the_right_one() {
    let names_both = |error: &str, wrong: &str| assert!(error.contains("0x1d90000000") && error.contains(wrong), "{error}");
    let mut wrong = driver(Normal::Refuses, true, AREA);
    wrong.beside = 0x1_0000;
    names_both(&lie(&Way::L, &wrong).expect_err("a buffer beside its memory was let through"), "0x1d90010000");
    assert!(alive().is_empty());

    STUBBORN.set(Some(0x7000_0000));
    let made = lie(&Way::L, &driver(Normal::Refuses, true, AREA));
    STUBBORN.set(None);
    names_both(&made.expect_err("a range elsewhere was let through"), "0x70000000");
    assert!(alive().is_empty());
}
