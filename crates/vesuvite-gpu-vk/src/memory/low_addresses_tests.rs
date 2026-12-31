use super::*;
use std::cell::RefCell;

/// Here, as they put their own stand-in in libdrm's place.
#[path = "placed/way_l_tests.rs"]
mod fixed_memory;
#[path = "graphics_heap/one_memory_tests.rs"]
mod graphics_heap;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
/// As RADV asks: 2 MiB on 2 MiB, anywhere in the upper half.
const RADV: Call = Call {
    size: 2 * MIB,
    align: 2 * MIB,
    required: 0,
    flags: UPPER_HALF,
};
/// As RADV asks for a descriptor buffer.
const RADV_32: Call = Call {
    flags: UPPER_HALF | IN_32_BITS,
    ..RADV
};
const HEAP: u64 = 0x2001_0000;

thread_local! {
    /// What the stand-in was asked, and what it freed.
    static ASKED: RefCell<Vec<Call>> = const { RefCell::new(Vec::new()) };
    static FREED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    static KINDS: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    /// A call that comes while the next one is in libdrm.
    static MEANWHILE: Cell<Option<Call>> = const { Cell::new(None) };
    /// The stand-in's answer: its error, and where the range lies if none was required.
    static SAYS: Cell<(c_int, u64)> = const { Cell::new((0, 4 * GIB)) };
}

unsafe extern "C" fn stand_in(
    device: *mut c_void,
    kind: u32,
    size: u64,
    align: u64,
    required: u64,
    at: *mut u64,
    handle: *mut *mut c_void,
    flags: u64,
) -> c_int {
    assert_eq!(device as usize, 0xd, "the driver's own argument");
    KINDS.with_borrow_mut(|k| k.push(kind));
    if let Some(call) = MEANWHILE.take() {
        drive(call);
    }
    ASKED.with_borrow_mut(|a| {
        a.push(Call {
            size,
            align,
            required,
            flags,
        })
    });
    let (error, lies) = SAYS.get();
    if error == 0 {
        unsafe {
            *at = if required != 0 { required } else { lies };
            *handle = 0xbeef_usize as *mut c_void;
        }
    }
    error
}

unsafe extern "C" fn stand_in_free(handle: *mut c_void) -> c_int {
    FREED.with_borrow_mut(|f| f.push(handle as usize));
    0
}

/// The driver's call: the error, the address, the handle and what libdrm was asked.
fn drive(call: Call) -> (c_int, u64, usize, Call) {
    drive_kind(GENERAL, call)
}

fn drive_kind(kind: u32, call: Call) -> (c_int, u64, usize, Call) {
    let (mut at, mut handle) = (0, std::ptr::null_mut());
    let libdrm = Libdrm {
        alloc: stand_in,
        free: stand_in_free,
    };
    let error = unsafe {
        hand_on(
            Some(libdrm),
            0xd_usize as *mut c_void,
            kind,
            call,
            &mut at,
            &mut handle,
        )
    };
    (
        error,
        at,
        handle as usize,
        ASKED.with_borrow(|a| *a.last().unwrap()),
    )
}

fn sent(call: Call) -> Call {
    drive(call).3
}

#[test]
fn an_exact_wish_changes_the_address_the_half_and_an_alignment_that_does_not_fit() {
    let sent_at = |at, call: Call| wishing(Wish::At(at), call.size, || sent(call)).0;
    assert_eq!(
        sent_at(HEAP, RADV),
        Call {
            align: 0x1_0000,
            required: HEAP,
            flags: IN_32_BITS,
            ..RADV
        }
    );
    assert_eq!(
        sent_at(88 * GIB, RADV),
        Call {
            required: 88 * GIB,
            flags: 0,
            ..RADV
        }
    );
    let other = Call {
        flags: UPPER_HALF | FROM_THE_TOP | 8,
        ..RADV
    };
    assert_eq!(
        sent_at(88 * GIB, other).flags,
        FROM_THE_TOP | 8,
        "other flags stay"
    );
    let to_4_gib = Call {
        size: 4 * GIB - HEAP,
        ..RADV
    };
    assert_eq!(sent_at(HEAP, to_4_gib).flags, IN_32_BITS);
    assert_eq!(
        sent_at(
            HEAP,
            Call {
                size: to_4_gib.size + 4096,
                ..RADV
            }
        )
        .flags,
        0,
        "one page beyond 4 GiB"
    );
}

#[test]
fn an_exact_wish_tells_what_came_of_it() {
    let yes = wishing(Wish::At(HEAP), 2 * MIB, || drive(RADV).0);
    assert_eq!(
        yes,
        (
            0,
            Ok(Taken {
                error: 0,
                at: HEAP,
                lowered: Some(2 * MIB)
            })
        )
    );
    SAYS.set((-22, 0));
    let no = wishing(Wish::At(88 * GIB), 2 * MIB, || drive(RADV).0);
    assert_eq!(
        no,
        (
            -22,
            Ok(Taken {
                error: -22,
                at: 0,
                lowered: None
            })
        )
    );
    assert_eq!(
        wishing(Wish::At(88 * GIB), 2 * MIB, || 7),
        (7, Err(NotTaken::default())),
        "nothing was asked"
    );
}

#[test]
fn below_64_gib_leaves_the_upper_half_and_the_search_from_the_top() {
    let asked = Call {
        flags: UPPER_HALF | FROM_THE_TOP | 8,
        ..RADV
    };
    let (sent, taken) = wishing(Wish::Below64GiB, 2 * MIB, || sent(asked));
    assert_eq!(sent, Call { flags: 8, ..RADV });
    assert_eq!(
        taken,
        Ok(Taken {
            error: 0,
            at: 4 * GIB,
            lowered: None
        })
    );
}

#[test]
fn a_range_that_ends_beyond_64_gib_is_given_back_and_refused() {
    SAYS.set((0, 64 * GIB - 2 * MIB));
    assert_eq!(
        wishing(Wish::Below64GiB, 2 * MIB, || drive(RADV).0).0,
        0,
        "the last that fits"
    );
    assert!(FREED.with_borrow(Vec::is_empty));
    for lies in [
        64 * GIB - 2 * MIB + 4096,
        64 * GIB,
        0xffff_8001_0020_0000,
        u64::MAX - 4095,
    ] {
        let before = counts().refused;
        SAYS.set((0, lies));
        let ((error, at, handle, _), taken) = wishing(Wish::Below64GiB, 2 * MIB, || drive(RADV));
        assert_eq!((error, at, handle), (-libc::ENOMEM, 0, 0), "{lies:#x}");
        assert_eq!(
            taken,
            Ok(Taken {
                error: -libc::ENOMEM,
                at: lies,
                lowered: None
            })
        );
        assert_eq!(FREED.with_borrow_mut(std::mem::take), [0xbeef]);
        assert!(counts().refused > before);
    }
}

#[test]
fn a_call_for_32_bits_is_never_changed() {
    for wish in [Wish::At(HEAP), Wish::Below64GiB] {
        let ((first, second), taken) = wishing(wish, 2 * MIB, || {
            let first = sent(RADV_32);
            (first, sent(RADV))
        });
        assert_eq!(first, RADV_32, "{wish:?}");
        assert_ne!(
            second, RADV,
            "{wish:?}: the wish still stands for its own allocation"
        );
        assert_eq!(taken.unwrap().error, 0);
        let (only, taken) = wishing(wish, 2 * MIB, || sent(RADV_32));
        let seen = NotTaken { calls: 1, size: 2 * MIB };
        assert_eq!((only, taken), (RADV_32, Err(seen)));
    }
}

#[test]
fn a_wish_ends_with_the_one_allocation_it_was_made_for() {
    assert_eq!(sent(RADV), RADV, "nobody wishes");
    let zeros = Call {
        size: 8 * MIB,
        ..RADV
    };
    let small = Call { size: 4096, ..RADV };
    wishing(Wish::At(HEAP), 2 * MIB, || {
        assert_eq!(sent(small), small, "too small to be ours");
        assert_eq!(sent(zeros), zeros, "the driver's own block of zeros");
        assert_eq!(sent(RADV).required, HEAP);
        assert_eq!(sent(RADV), RADV, "the second of the same size");
        assert_eq!(sent(zeros), zeros);
    })
    .1
    .unwrap();
    assert_eq!(sent(RADV), RADV, "afterwards");
    let rounded = wishing(Wish::At(HEAP), 2 * MIB - 100, || sent(RADV)).0;
    assert_eq!(rounded.required, HEAP, "rounded up to a page by the driver");
}

#[test]
fn a_refused_wish_is_over_too() {
    SAYS.set((-12, 0));
    wishing(Wish::Below64GiB, 2 * MIB, || {
        assert_eq!(drive(RADV).0, -12);
        assert_eq!(sent(RADV), RADV);
    })
    .1
    .unwrap();
}

#[test]
fn a_wish_ends_with_a_panic() {
    assert!(
        std::panic::catch_unwind(|| wishing(Wish::At(HEAP), 2 * MIB, || panic!("allocate")))
            .is_err()
    );
    assert_eq!(sent(RADV), RADV);
}

#[test]
fn another_threads_calls_stay_untouched() {
    wishing(Wish::At(HEAP), 2 * MIB, || {
        assert_eq!(std::thread::spawn(|| sent(RADV)).join().unwrap(), RADV);
        assert_eq!(sent(RADV).required, HEAP);
    })
    .1
    .unwrap();
}

#[test]
fn without_libdrm_the_call_fails_and_is_counted() {
    assert!(Libdrm::look_up(c"libno-such-library-of-vesuvite.so.1").is_none());
    let before = counts();
    let (mut at, mut handle) = (0, std::ptr::null_mut());
    let error = unsafe { hand_on(None, std::ptr::null_mut(), 0, RADV, &mut at, &mut handle) };
    assert_eq!((error, at), (-libc::ENOSYS, 0));
    let after = counts();
    assert!(after.lost > before.lost);
}

#[test]
fn a_call_that_comes_while_the_first_is_in_libdrm_does_not_get_its_wish() {
    MEANWHILE.set(Some(RADV));
    let (error, taken) = wishing(Wish::At(HEAP), 2 * MIB, || drive(RADV).0);
    assert_eq!((error, taken.unwrap().at), (0, HEAP));
    let required = ASKED.with_borrow(|a| a.iter().map(|c| c.required).collect::<Vec<_>>());
    assert_eq!(required, [0, HEAP], "the inner one arrives first, as the driver sent it");
}

#[test]
fn another_sort_of_range_never_takes_the_wish() {
    let (first, taken) = wishing(Wish::At(HEAP), 2 * MIB, || {
        let first = drive_kind(1, RADV).3;
        drive(RADV);
        first
    });
    assert_eq!(first, RADV);
    assert_eq!(taken.unwrap().at, HEAP);
    assert_eq!(KINDS.with_borrow(Vec::clone), [1, GENERAL], "handed on as it came");
}

#[test]
fn a_wish_not_taken_up_tells_what_was_asked_instead() {
    let with_a_gap = Call { size: 2 * MIB + ROUNDING, ..RADV };
    let (_, taken) = wishing(Wish::At(HEAP), 2 * MIB, || {
        drive(RADV_32);
        drive(with_a_gap);
    });
    assert_eq!(taken, Err(NotTaken { calls: 2, size: with_a_gap.size }));
}

/// A driver finds the function by name in the running program.
#[test]
fn this_program_exports_the_function() {
    let found = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"amdgpu_va_range_alloc".as_ptr()) };
    assert_eq!(found, amdgpu_va_range_alloc as Alloc as *mut c_void);
}

/// libdrm's own book of addresses, which needs no card.
#[test]
#[ignore = "needs libdrm_amdgpu.so.1 of 2.4.12x or newer; no card"]
fn libdrm_itself_grants_both_wishes() {
    type Init = unsafe extern "C" fn(*mut c_void, u64, u64, u64, u64, u32);
    let library = unsafe { libc::dlopen(c"libdrm_amdgpu.so.1".as_ptr(), libc::RTLD_NOW) };
    assert!(!library.is_null());
    let found = libdrm().expect("the library already loaded");
    let find = |name: &CStr| {
        let found = unsafe { libc::dlsym(library, name.as_ptr()) };
        assert!(!found.is_null(), "{name:?}");
        found
    };
    unsafe {
        let new: unsafe extern "C" fn() -> *mut c_void =
            std::mem::transmute(find(c"amdgpu_va_manager_alloc"));
        let init: Init = std::mem::transmute(find(c"amdgpu_va_manager_init"));
        // The same function, on a book of our own in place of a card's.
        let alloc: Alloc = std::mem::transmute(find(c"amdgpu_va_range_alloc2"));
        let book = new();
        // The two halves as the kernel states them for RDNA 2.
        init(
            book,
            0x20_0000,
            0x8000_0000_0000,
            0xffff_8000_0000_0000,
            0xffff_ffff_ffff_0000,
            4096,
        );
        let libdrm = Libdrm {
            alloc,
            free: found.free,
        };
        let ask = |call| {
            let (mut at, mut handle) = (0, std::ptr::null_mut());
            (
                hand_on(Some(libdrm), book, 0, call, &mut at, &mut handle),
                at,
                handle,
            )
        };
        assert!(
            ask(RADV).1 >> 47 == 0x1ffff,
            "without a wish: the upper half"
        );
        for at in [
            HEAP,
            0x20b1_0000,
            0x16_0000_0000,
            0x1a_0000_0000,
            0x1d_9000_0000,
            0x1f_c000_0000,
        ] {
            for _ in 0..2 {
                let ((error, lies, handle), _) = wishing(Wish::At(at), 2 * MIB, || ask(RADV));
                assert_eq!((error, lies), (0, at));
                assert_ne!(wishing(Wish::At(at), 2 * MIB, || ask(RADV)).0.0, 0, "taken");
                assert_eq!((libdrm.free)(handle), 0);
            }
        }
        // With the title's ranges taken, and as RADV asks for replayable memory.
        assert_eq!(
            wishing(Wish::At(88 * GIB), 40 * GIB, || ask(Call {
                size: 40 * GIB,
                ..RADV
            }))
            .0
            .0,
            0
        );
        let replayable = Call {
            size: GIB,
            flags: UPPER_HALF | FROM_THE_TOP,
            ..RADV
        };
        let mut given = 0;
        while wishing(Wish::Below64GiB, GIB, || ask(replayable)).0.0 == 0 {
            given += 1;
            assert!(given <= 60);
        }
        assert_eq!(given, 60, "from 4 to 64 GiB, then refused");
    }
}

mod class {
    use super::*;
    use crate::memory::AddressClass;
    use crate::memory::address_class::{in_class, really_in_class};
    use ash::vk;
    use ash::vk::Handle;

    /// `vkAllocateMemory` of a device whose driver takes its addresses from us.
    fn asking() -> Result<vk::DeviceMemory, vk::Result> {
        match drive(RADV).0 {
            0 => Ok(vk::DeviceMemory::from_raw(1)),
            _ => Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
        }
    }

    /// The same of a driver with addresses of its own.
    fn silent() -> Result<vk::DeviceMemory, vk::Result> {
        Ok(vk::DeviceMemory::from_raw(2))
    }

    #[test]
    fn only_the_low_class_changes_what_libdrm_is_asked() {
        let none_back = |_| panic!("nothing to give back");
        in_class(AddressClass::Drivers, RADV.size, "test", asking, none_back).unwrap();
        assert_eq!(ASKED.with_borrow(|a| *a.last().unwrap()), RADV);
        in_class(AddressClass::Below64GiB, RADV.size, "test", asking, none_back).unwrap();
        assert_eq!(ASKED.with_borrow(|a| a.last().unwrap().flags), 0);
    }

    #[test]
    fn memory_whose_wish_nobody_took_up_is_given_back_and_an_error() {
        let mut back = None;
        let error = in_class(AddressClass::Below64GiB, RADV.size, "test", silent, |m| back = Some(m)).unwrap_err();
        assert_eq!(back, Some(vk::DeviceMemory::from_raw(2)));
        assert!(error.to_string().contains("did not call our function"), "{error}");
    }

    #[test]
    fn a_range_beyond_64_gib_is_an_error_with_both_addresses() {
        SAYS.set((0, 100 * GIB));
        let error = in_class(AddressClass::Below64GiB, RADV.size, "test", asking, |_| panic!("no memory was made")).unwrap_err().to_string();
        assert!(error.contains("0x1000000000") && error.contains("0x1900000000"), "{error}");
    }
    #[test]
    fn low_memory_is_seen_by_nobody_until_vulkan_says_it_is_low() {
        let low = |at| really_in_class(AddressClass::Below64GiB, 2 * MIB, "test", || Ok(at));
        assert!(low(HEAP).is_ok() && low(64 * GIB - 2 * MIB).is_ok());
        for at in [0, 64 * GIB - MIB, 64 * GIB, 0xffff_8001_0020_0000, u64::MAX] {
            let error = low(at).expect_err("a wrong address was let through").to_string();
            assert!(error.contains(&format!("{at:#x}")) && error.contains("0x1000000000"), "{error}");
        }
        really_in_class(AddressClass::Drivers, 2 * MIB, "test", || panic!("a question more than today")).unwrap();
    }
}
