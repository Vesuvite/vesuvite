//! Whether records run on this machine's card, asked as the game asks at its start and as a preparation does. `-- --ignored pipeline::interface::card_tests`

use vesuvite_gpu_vk::{VulkanBackend, instance::WindowSurfaceDesc};

use super::{as_asked, run};

fn alone(name: &str) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_INTERFACE_ON_CARD", &format!("pipeline::interface::card_tests::{name}"), |command| {
        command.arg("--ignored");
    })
}

fn begins(backend: VulkanBackend) {
    assert_eq!(backend.records_refusal(), None);
    crate::backend::install_backend(Box::new(backend));
    assert_eq!(as_asked(), Ok(()));
    assert!(run().is_ok(), "{:?}", run().err());
    let faults: Vec<_> = vesuvite_core::faults::snapshot_nonzero().into_iter().filter(|f| matches!(f.subsystem, "vk.final_set" | "vk.records" | "gpu.cardrec" | "gpu.shader_interface")).map(|f| (f.subsystem, f.name)).collect();
    assert_eq!(faults, []);
}

#[test]
#[ignore = "needs the card"]
fn a_start_as_the_games_has_records() {
    if alone("a_start_as_the_games_has_records") {
        begins(VulkanBackend::new_for_title(WindowSurfaceDesc::Headless).expect("a Vulkan device"));
    }
}

#[test]
#[ignore = "needs the card"]
fn a_preparation_gets_the_games_answer_and_asks_for_no_set() {
    if alone("a_preparation_gets_the_games_answer_and_asks_for_no_set") {
        begins(VulkanBackend::new_compile_only_for_title().expect("a Vulkan device"));
    }
}
