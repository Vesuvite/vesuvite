//! On llvmpipe alone: the three submissions, one wrong byte at each place where one can be, and a card that never answers.

use std::cell::{Cell, RefCell};

use super::*;
use crate::gpu::Gpu;

/// Runs the work with `between` in place of nothing.
fn run(between: &dyn Fn(Moment, &[Live])) -> Answer {
    let _alone = crate::cpu::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    with_device(|device| on_card(device, Way::None, &Hands { wait: &wait, between, silent: &ends_loudly }))
}

/// With work in flight a test must not unwind either, and it must not look like a test that passed.
fn ends_loudly(why: &str) {
    say(format!("a real time-out in a test: {why}"));
    std::process::abort()
}

fn with_device<T>(then: impl FnOnce(&Device<'_>) -> T) -> T {
    let gpu = Gpu::open(0).ok().expect("a device");
    assert!(gpu.name().starts_with("llvmpipe"), "not on {}", gpu.name());
    let device = Device::open(&gpu, &crate::needs::offers(&gpu)).unwrap();
    then(&device)
}

#[test]
#[ignore = "needs llvmpipe alone: VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json"]
fn every_word_comes_back_right() {
    let moments = RefCell::new(Vec::new());
    let answer = run(&|moment, live| {
        assert_eq!((live.len(), live.iter().filter(|l| l.cpu.is_some()).count()), (8, 4));
        moments.borrow_mut().push(moment);
    });
    assert!(matches!(&answer, Answer::NotTried(why) if why.starts_with("read and written right")), "{answer:?}");
    assert_eq!(*moments.borrow(), [Moment::Written, Moment::Answered(1), Moment::Answered(2), Moment::Answered(3)]);
}

/// Flips one bit of one byte in what the CPU has of buffer `n`, `at` bytes in.
fn flip(live: &[Live], n: usize, at: u64) {
    let byte = (live[n].cpu.unwrap() + at) as *mut u8;
    // SAFETY: inside the live buffer, and the card has no work at that moment.
    unsafe { byte.write_volatile(byte.read_volatile() ^ 1) };
}

#[test]
#[ignore = "needs llvmpipe alone: VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json"]
fn one_wrong_byte_is_one_wrong_comparison() {
    // What the card reads: the last byte of the RAM piece, wrong before the first submission. Only its own read can see it.
    let read = run(&|moment, live| if moment == Moment::Written { flip(live, 7, live[7].len - 1) });
    assert!(matches!(&read, Answer::No(why) if why.starts_with("1 comparisons")), "{read:?}");
    // What the card wrote, and the CPU's own byte right before and right behind it.
    for at in [WRITTEN_AT, WRITTEN_AT + WRITTEN - 1, WRITTEN_AT - 1, WRITTEN_AT + WRITTEN] {
        let written = run(&|moment, live| if moment == Moment::Answered(3) { flip(live, 5, at) });
        assert!(matches!(&written, Answer::No(why) if why.starts_with("1 comparisons")), "{at:#x}: {written:?}");
    }
}

const CHILD: &str = "VSV_BOOT_PROBE_TEST_SILENT";
const NAME: &str = "report::full::work::tests::a_card_that_never_answers_ends_the_process_and_nothing_is_given_back";

/// Says so if anything runs behind the end.
struct Destroyed;

impl Drop for Destroyed {
    fn drop(&mut self) {
        say("DESTROYED");
    }
}

#[test]
#[ignore = "needs llvmpipe alone: VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json"]
fn a_card_that_never_answers_ends_the_process_and_nothing_is_given_back() {
    if std::env::var_os(CHILD).is_some() {
        let _witness = Destroyed;
        let waits = Cell::new(0);
        // The second submission's fence is one that nobody submits: the driver itself says TIMEOUT.
        let never = |device: &Device<'_>, fence: vk::Fence| {
            waits.set(waits.get() + 1);
            if waits.get() != 2 {
                return wait(device, fence);
            }
            unsafe {
                let other = device.raw.create_fence(&vk::FenceCreateInfo::default(), None)?;
                device.raw.wait_for_fences(&[other], true, 50_000_000)
            }
        };
        let silent = |why: &str| say(format!("SILENT: {why}"));
        with_device(|device| on_card(device, Way::None, &Hands { wait: &never, between: &|_, _| (), silent: &silent }));
        unreachable!("the process has ended");
    }
    let _alone = crate::cpu::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let child = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", NAME, "--ignored", "--nocapture"]).env(CHILD, "1").output().unwrap();
    let said = String::from_utf8_lossy(&child.stdout);
    assert!(said.contains("SILENT: the card did not answer submission 2 of 3"), "{said}");
    assert!(said.contains("submission 1 of 3, ") && !said.contains("submission 3 of 3"), "{said}");
    assert!(!said.contains("DESTROYED") && !said.contains("not given back") && !said.contains("test result"), "{said}");
    assert_eq!(child.status.code(), Some(0), "as a child of the probe that has said all it knows");
}

/// `work.comp` and the `work.spv` made from it, as they were checked together: a change in either needs the program made again, looked at, and both sums put here.
#[test]
fn the_program_and_its_source_are_the_pair_that_was_checked() {
    let sum = |bytes: &[u8]| bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |sum, &byte| (sum ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3));
    let now = [sum(include_bytes!("../work.comp")), sum(PROGRAM)];
    assert_eq!(now, CHECKED, "make work.spv as `PROGRAM` says, then put {now:#x?} here");
}

const CHECKED: [u64; 2] = [0xb283_7258_43a7_3c59, 0x2efc_7e02_0f64_0cd5];
