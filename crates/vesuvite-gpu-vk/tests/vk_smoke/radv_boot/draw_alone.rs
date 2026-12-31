//! The work case's target and the state of its draw, on the device that is there, with the validation layers on. Without the draw itself:
//! a pipeline of the engine is made of records, which llvmpipe cannot have, so that the triangle and its one pixel are checked nowhere before the chip.

use super::work::{begin_draw, draw_target};
use super::*;

const CASE: &str = "VSV_TEST_DRAW_CASE";

#[test]
fn case_that_binds_the_target() {
    let Ok(case) = std::env::var(CASE) else { return };
    card_case::worker();
    logs::listen();
    let backend: &'static VulkanBackend = Box::leak(Box::new(create_backend()));
    card_case::watch_backend(backend);
    assert!(VkInstance::new(&[]).expect("instance").validation_enabled, "no validation layer in this process");
    let flags = match case.as_str() {
        "as_the_case" => FLAG_ALLOW_RENDER_TARGET,
        "no_render_target_flag" => 0,
        other => panic!("no case {other}"),
    };
    let target = draw_target(backend, flags);
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    begin_draw(backend, cmd, target, 1);
    backend.close_cmd_list(cmd).expect("closed");
    // Looked at before anything goes to the device: an invalid list is not submitted.
    logs::nothing_wrong("the recorded target");
    card_case::may_submit();
    let fence = backend.create_fence(0).expect("a fence");
    backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)]).expect("submitted");
    assert!(backend.fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS).expect("waited"), "the device did not answer");
    logs::nothing_wrong("the submitted target");
    println!("draw case done: {case}");
}

/// Runs `case` in a process of its own with the validation layers on; whether it passed, and what it said.
fn run(case: &str) -> (bool, String) {
    let mut child = card_case::child("60");
    child.args(["--exact", "radv_boot::draw_alone::case_that_binds_the_target", "--nocapture", "--test-threads=1"]).env(CASE, case).env("VSV_VK_DEBUG", "1").env("VSV_TEST_ISOLATED", "1");
    let out = child.output().expect("the case's process");
    card_case::passed_on(out.status);
    (out.status.success(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

#[test]
fn the_work_cases_target_is_a_colour_target() {
    // It plants a fault, which never reaches a real card.
    if !device_gate::llvmpipe_alone() {
        return device_gate::nothing_to_check("the planted missing flag is for llvmpipe alone");
    }
    let (passed, said) = run("as_the_case");
    assert!(passed && said.contains("draw case done: as_the_case"), "{said}");
    let (passed, said) = run("no_render_target_flag");
    // The usage of an attachment's image, and nothing else.
    assert!(!passed && said.contains("VUID-VkRenderingInfo-colorAttachmentCount-06087") && said.contains("the recorded target"), "planted: {said}");
}
