//! vesuvite's start and its memory work on an AMD chip under Linux (RADV): way L, set 0 in a descriptor buffer, the CPU's map, one dispatch, draw and ray query.
//! All ignored: `scripts/vk_radv_cases.sh` runs them one at a time, each in a process of its own. A wrong device is a failure.
//! `VSV_RADV_REHEARSAL=1` (llvmpipe alone): for the byte case only, a plain backend, imported RAM and card copies stand in. llvmpipe can do neither the title's start nor a records pipeline (too few views), so the other cases are red there.
//! A rehearsal proves nothing about RADV, the title's addresses or the shaders.
//! `VSV_RADV_FAULT` plants a fault, in a rehearsal alone.

use ash::vk;
use vesuvite_gpu::{areas, fixed, listmem, shader_interface};
use vesuvite_gpu_abi::address_map::{ALIAS_POOL, BUFFER_AREAS, LIST_MEMORY, PIECES};
use vesuvite_gpu_abi::graphics_heap::{CARD, CARD_BYTES, HELD, ROOM};

use super::*;
use crate::card_case;
use crate::shared_ram::reserve;

mod bytes;
mod draw_alone;
pub(crate) mod logs;
mod start;
mod work;

const CASE: &str = "VSV_RADV_CASE";
const FAULT: &str = "VSV_RADV_FAULT";
const REHEARSAL: &str = "VSV_RADV_REHEARSAL";
const NODE: &str = "VSV_RADV_NODE";
const DONE: &str = "radv case done:";

#[test]
#[ignore = "for the AMD chip: scripts/vk_radv_cases.sh"]
fn an_address_that_is_taken_refuses_the_start_and_says_so() {
    in_a_process_of_its_own("occupied");
}

#[test]
#[ignore = "for the AMD chip: scripts/vk_radv_cases.sh"]
fn the_titles_start_on_radv_goes_by_way_l() {
    in_a_process_of_its_own("start");
}

#[test]
#[ignore = "for the AMD chip: scripts/vk_radv_cases.sh"]
fn bytes_go_both_ways_at_the_titles_addresses() {
    in_a_process_of_its_own("bytes");
}

#[test]
#[ignore = "for the AMD chip: scripts/vk_radv_cases.sh"]
fn a_dispatch_a_draw_and_a_ray_query_answer_as_computed() {
    in_a_process_of_its_own("work");
}

fn rehearsal() -> bool {
    std::env::var_os(REHEARSAL).is_some()
}

fn planted(name: &str) -> bool {
    std::env::var(FAULT).is_ok_and(|fault| fault == name)
}

/// No planted fault and no rehearsal ever reaches a real card.
fn guard() {
    if rehearsal() || std::env::var_os(FAULT).is_some() {
        assert!(rehearsal(), "{FAULT} is for a rehearsal alone");
        shared_ram::only_llvmpipe();
    }
}

/// The runner of these cases, for the shared refusal where a real card has no frame.
const RUNNER: &str = "scripts/vk_radv_cases.sh --card";

fn in_a_process_of_its_own(case: &str) {
    if device_gate::refused_without_a_frame(RUNNER) {
        return;
    }
    guard();
    let mut child = card_case::child("55");
    child
        .args(["--exact", "radv_boot::case_in_a_process_of_its_own", "--nocapture", "--test-threads=1"])
        .env(CASE, case)
        .env("VSV_VK_REQUIRE_DEVICE", "1")
        .env("VSV_VK_DEBUG", "1")
        .env("VSV_TEST_ISOLATED", "1");
    for name in ["VSV_ALIAS_SHARE", "VSV_PLACED_MAPS", "VSV_VK_DEVICE", "VSV_VK_FINAL_SET", "VSV_VK_COMPUTE_OBJECTS", "VSV_NO_FINAL_SET_BLOCK", "VSV_VK_DESTROY_DEVICE_AT_EXIT"] {
        child.env_remove(name);
    }
    if rehearsal() {
        // llvmpipe has no placed maps.
        child.env("VSV_PLACED_MAPS", "off");
    }
    let out = child.output().expect("the case's process");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    print!("{text}");
    card_case::passed_on(out.status);
    assert!(out.status.success(), "{case}: {}", out.status);
    assert!(!text.contains("SKIPPED ") && !text.contains("NOTHING CHECKED"), "{case}: something was not checked");
    assert!(text.contains(&format!("{DONE} {case}:")) && text.contains("ended: "), "{case} did not run to its end");
}

#[test]
fn case_in_a_process_of_its_own() {
    let Ok(case) = std::env::var(CASE) else { return };
    // Before any Vulkan call: a case started by hand on a real card does nothing.
    if device_gate::refused_without_a_frame(RUNNER) {
        return;
    }
    logs::say_on_panic();
    card_case::worker();
    logs::listen();
    guard();
    let inst = VkInstance::new(&[]).expect("instance");
    assert!(inst.validation_enabled, "no validation layer in this process");
    drop(inst);
    let said = match case.as_str() {
        "occupied" => start::occupied(),
        "start" => start::start(),
        "bytes" => bytes::bytes(),
        "work" => work::work(),
        other => panic!("no case {other}"),
    };
    logs::nothing_wrong("at the end");
    let what = if rehearsal() { " REHEARSAL on llvmpipe, not RADV:" } else { "" };
    println!("{DONE} {case}:{what} {said}");
}

/// Fails unless the selected device is the AMD chip asked for, by RADV. Its name; in a rehearsal nothing is asked.
fn the_device_asked_for() -> String {
    let inst = VkInstance::new(&[]).expect("instance");
    if rehearsal() {
        return inst.device_name.clone();
    }
    let extensions = unsafe { inst.instance.enumerate_device_extension_properties(inst.physical_device) }.expect("extensions");
    let has_drm = extensions.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|name| name == ash::ext::physical_device_drm::NAME));
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
    if has_drm {
        props = props.push_next(&mut drm);
    }
    unsafe { inst.instance.get_physical_device_properties2(inst.physical_device, &mut props) };
    let node: i64 = std::env::var(NODE).map_or(128, |n| n.parse().expect(NODE));
    let found = (driver.driver_id, drm.has_render == vk::TRUE, drm.render_minor);
    assert_eq!(found, (vk::DriverId::MESA_RADV, true, node), "wrong device: {} (driver, has a render node, its number)", inst.device_name);
    inst.device_name.clone()
}

/// A backend the chip's start made, or in a rehearsal a plain one.
fn start_backend() -> VulkanBackend {
    card_case::may_submit();
    let name = the_device_asked_for();
    let backend = if rehearsal() {
        VulkanBackend::new(WindowSurfaceDesc::Headless).expect("a backend")
    } else {
        VulkanBackend::new_for_title(WindowSurfaceDesc::Headless).expect("the title's start")
    };
    assert_eq!(backend.device_name(), name);
    assert_eq!(backend.records_refusal(), None, "the start's gate refused");
    if !rehearsal() {
        assert!(backend.driver().starts_with("radv "), "{}", backend.driver());
    }
    println!("\ndevice {name}, {}", backend.driver());
    backend
}

/// vesuvite's start in the order of `apps/vesuvite/src/run.rs`, up to where it stands, without what that does for title memory in RAM alone. A rehearsal cannot take the last gate.
fn titles_start() -> &'static VulkanBackend {
    if !rehearsal() {
        shader_interface::read_at_start().expect("the switches of the shader interface");
    }
    // Before the driver is loaded, as vesuvite does; a rehearsal stands RAM in from the view pool to the end of the heap's zeros.
    let heap = if rehearsal() { (HELD.at, CARD.at + CARD_BYTES - HELD.at) } else { (ROOM.at, ROOM.len) };
    for (at, len) in [heap, (ALIAS_POOL.at, ALIAS_POOL.len), (BUFFER_AREAS.at, BUFFER_AREAS.len), (LIST_MEMORY.at, LIST_MEMORY.len), (PIECES.at, PIECES.len)] {
        reserve(at, len);
    }
    vesuvite_gpu::install_backend(Box::new(start_backend()));
    let backend: &'static dyn HostBackend = vesuvite_gpu::backend::backend().expect("installed");
    // SAFETY: the backend installed above.
    let backend = unsafe { &*std::ptr::from_ref(backend).cast::<VulkanBackend>() };
    card_case::watch_backend(backend);
    println!("{}", fixed::graphics_heap_at_start());
    listmem::open(LIST_MEMORY.at as usize).expect("list memory");
    let said = areas::at_start().expect("the areas");
    println!("{said}");
    if rehearsal() {
        // What the layer says of a driver without placed maps.
        for by_design in ["list memory: its first segment is in RAM", "fixed memory: a range could not be made", "areas: the card gave less memory the CPU can map"] {
            logs::forgive(by_design);
        }
    } else {
        assert!(said.contains("refused 0"), "{said}");
    }
    println!("{}", fixed::alias_pool_at_start().expect("the alias pool's question"));
    if !rehearsal() {
        println!("{}", shader_interface::stands().expect("the start stands"));
    }
    backend
}

/// The checked end of a backend: nothing complains before or after it, each queue answers, and the pages of `windows` are back. Its watch may go on: a device that is gone answers at once.
fn end(backend: &VulkanBackend, windows: &[(u64, u64)]) {
    logs::nothing_wrong("before the shutdown");
    card_case::end(backend, windows);
    // The end asks a buffer of the device it shut down, to see it refused; the engine says so as an error.
    logs::forgive("a buffer was asked of a device that was shut down");
    logs::nothing_wrong("the shutdown");
}

/// The loader is given a driver file that is not there: no card is touched, also where the rule were not kept.
#[test]
fn on_a_real_card_without_a_frame_no_case_starts() {
    for (case, direct) in [("radv_boot::the_titles_start_on_radv_goes_by_way_l", false), ("radv_boot::case_in_a_process_of_its_own", true)] {
        let mut child = std::process::Command::new(std::env::current_exe().expect("current_exe"));
        child.args(["--exact", case, "--nocapture", "--test-threads=1"]);
        if direct {
            child.env(CASE, "start");
        } else {
            child.arg("--ignored");
        }
        // A card's name is no frame.
        child.env("VK_DRIVER_FILES", "/nonexistent/card_icd.json").env("VSV_TEST_CARD", "a card").env_remove(card_case::STOP_FILE).env_remove(REHEARSAL).env_remove(FAULT).env("VSV_VK_REQUIRE_DEVICE", "1");
        let out = child.output().expect("the case's process");
        let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(said.contains("NOTHING CHECKED") && said.contains(RUNNER) && !said.contains(DONE), "{case}: {said}");
    }
}
