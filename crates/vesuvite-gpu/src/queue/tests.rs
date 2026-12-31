use super::*;

const SRGB: u32 = 0; // DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709

fn plane(colour_space: u32, resource: &This) -> Plane {
    Plane {
        token: 0,
        count: 1,
        resources: resource,
        _source: std::ptr::null(),
        _placement: std::ptr::null(),
        colour_space,
        _rest: [0; 7],
    }
}

#[test]
fn the_first_plane_is_the_base_in_sdr() {
    let resource: This = std::ptr::null();
    // The scene, then the interface: both sRGB.
    assert_eq!(
        base_plane(&[plane(SRGB, &resource), plane(SRGB, &resource)]),
        0
    );
    assert_eq!(base_plane(&[plane(SRGB, &resource)]), 0);
}

#[test]
fn the_hdr10_scene_is_the_base_when_the_interface_comes_first() {
    let resource: This = std::ptr::null();
    let planes = [plane(SRGB, &resource), plane(HDR10_COLOUR_SPACE, &resource)];
    assert_eq!(base_plane(&planes), 1);
}

#[test]
fn an_hdr10_scene_given_first_stays_the_base() {
    let resource: This = std::ptr::null();
    let planes = [plane(HDR10_COLOUR_SPACE, &resource), plane(SRGB, &resource)];
    assert_eq!(base_plane(&planes), 0);
    assert_eq!(base_plane(&[plane(HDR10_COLOUR_SPACE, &resource)]), 0);
}

#[test]
fn an_hdr10_plane_without_a_resource_is_not_the_base() {
    let resource: This = std::ptr::null();
    let mut empty = plane(HDR10_COLOUR_SPACE, &resource);
    empty.count = 0;
    assert_eq!(base_plane(&[plane(SRGB, &resource), empty]), 0);
    let mut unlisted = plane(HDR10_COLOUR_SPACE, &resource);
    unlisted.resources = std::ptr::null();
    assert_eq!(base_plane(&[plane(SRGB, &resource), unlisted]), 0);
}

#[test]
fn the_colour_space_alone_says_the_encoding_and_an_unknown_one_is_sdr_and_said_once() {
    use crate::hdr::Encoding;
    let resource: This = std::ptr::null();
    let taken = |colour_space| (known_encoding(colour_space), encoding_of(&plane(colour_space, &resource)));
    assert_eq!(taken(SRGB), (Some(Encoding::Sdr), Encoding::Sdr));
    assert_eq!(taken(HDR10_COLOUR_SPACE), (Some(Encoding::Hdr10Pq), Encoding::Hdr10Pq));
    let (unknown, other) = (0x7001, 0x7002);
    assert_eq!(taken(unknown), (None, Encoding::Sdr));
    assert!(!first_seen(unknown), "it was said as it was taken");
    assert!(first_seen(other) && !first_seen(other), "each has its own line");
    assert_eq!(base_plane(&[plane(SRGB, &resource), plane(unknown, &resource)]), 0);
}

#[test]
fn no_plane_gives_the_first() {
    assert_eq!(base_plane(&[]), 0);
}

/// Another thread has the queue's line for as long as the title's call is asked; the call would wait for it.
#[test]
fn while_nothing_records_for_a_present_a_submission_takes_no_lock_for_its_frame() {
    let queue = QueueForTest::new();
    let line = lock(&queue.0.held);
    let (this, (answers, answered)) = (queue.this() as usize, std::sync::mpsc::channel());
    let asks = std::thread::spawn(move || answers.send(frame_in_the_making(this as This).is_none()));
    let off = answered.recv_timeout(std::time::Duration::from_secs(10));
    drop(line);
    asks.join().unwrap().unwrap();
    assert_eq!(off, Ok(true));
}

/// Suspend and resume are a success where the title calls them in newer queues (0xb8, 0xc0). Called as the title does: an optimised build has a function at more than one address, so an address says nothing.
#[test]
fn suspend_and_resume_are_in_the_newer_table() {
    // Suspend asks for the host, and there is none here: that answer must not be another test's.
    let name = format!("{}::suspend_and_resume_are_in_the_newer_table", module_path!().split_once("::").unwrap().1);
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_QUEUE_TABLE", &name, |_| ()) {
        return;
    }
    let answers = |table: [*const (); 38]| {
        [0xb8, 0xc0].map(|at| {
            // SAFETY: every slot of a queue's table has a function that takes the object, or takes nothing, and answers so.
            let method: extern "win64" fn(This) -> HRESULT = unsafe { std::mem::transmute(table[at / 8]) };
            method(std::ptr::null())
        })
    };
    assert_eq!(answers(queue_table(true)), [S_OK; 2]);
    assert_eq!(answers(queue_table(false)), [object::E_NOTIMPL; 2], "older queues have nothing there, as newer ones had before");
}

/// Suspend returns only once what was sent to the card has landed: with
/// a flight being landed, it waits for the landing to end.
#[test]
#[ignore = "requires a Vulkan device"]
fn suspend_returns_once_the_flights_in_the_air_have_landed() {
    use std::time::{Duration, Instant};
    const LANDING: Duration = Duration::from_millis(150);
    crate::host::host().expect("a Vulkan device");
    assert!(crate::host::late(), "flights are settled only with late submission (VSV_GPU_TIMING unset)");
    crate::host::set_line_landing(true);
    let landed = std::thread::spawn(|| {
        std::thread::sleep(LANDING);
        crate::host::set_line_landing(false);
    });
    let asked = Instant::now();
    assert_eq!(suspend(std::ptr::null_mut()), S_OK);
    assert!(asked.elapsed() >= LANDING, "suspend returned while a flight was still landing");
    landed.join().unwrap();
    // Nothing in the air: it does not wait (a wait with nothing to land
    // would never end, so a loose bound tells; a tight one could fail
    // on a busy machine).
    let asked = Instant::now();
    assert_eq!(suspend(std::ptr::null_mut()), S_OK);
    assert!(asked.elapsed() < Duration::from_secs(2));
}
