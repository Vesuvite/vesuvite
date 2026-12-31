//! The rule for a case that starts a child with a time limit ([`device_gate::refused_without_a_frame`]).

use super::*;

/// What `case` says with a loader that is given a driver file that is not there, no frame and nobody's isolation.
fn on_no_driver(case: &str, placed_maps_off: bool) -> String {
    let mut command = std::process::Command::new(std::env::current_exe().expect("current_exe"));
    command
        .args(["--exact", case, "--nocapture", "--test-threads=1"])
        .env("VK_DRIVER_FILES", "/nonexistent/other_icd.json")
        .env("VK_ICD_FILENAMES", "/nonexistent/other_icd.json")
        .env_remove("VSV_PLACED_MAPS")
        .env_remove("VSV_VK_REQUIRE_DEVICE")
        // A card's name is no frame: it must not let a case in.
        .env("VSV_TEST_CARD", "a card")
        .env_remove("CARD_STOP_FILE")
        .env_remove("VSV_TEST_ISOLATED")
        .env_remove("VSV_SHARED_RAM_REHEARSAL")
        .env_remove(FAULT);
    if placed_maps_off {
        command.env("VSV_PLACED_MAPS", "off");
    }
    let out = command.output().expect("the case");
    let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success() && said.contains("running 1 test"), "{case}: {}\n{said}", out.status);
    said
}

/// The loader is given a driver file that is not there: no card is touched, also where the rule were not kept.
#[test]
fn on_another_driver_than_llvmpipe_and_without_a_frame_no_case_starts_a_child() {
    let shader = "shared_ram::shader_alone::the_cases_shader_reads_and_writes_only_where_it_is_told";
    for case in [
        "shared_ram::the_card_reads_what_the_cpu_wrote_at_the_titles_address",
        shader,
        "fixed_memory::a_refused_card_address_still_gives_memory_the_cpu_has_at_the_titles",
        "buffer_areas::what_the_title_writes_at_its_address_the_card_reads_there_and_neighbours_stay_apart",
        "buffer_areas::a_small_card_reads_the_same_from_small_areas_and_from_ram",
    ] {
        let said = on_no_driver(case, true);
        assert!(said.contains("NOTHING CHECKED") && said.contains("scripts/vk_shared_ram_cases.sh"), "{case}: {said}");
    }
}

/// The older test of a refused address is not the runner's: without the switch its child starts on any device and asks for one.
#[test]
fn the_older_test_of_a_refused_address_is_still_run_where_the_switch_is_off() {
    let said = on_no_driver("fixed_memory::a_refused_card_address_still_gives_memory_the_cpu_has_at_the_titles", false);
    assert!(said.contains("SKIPPED") && !said.contains("NOTHING CHECKED"), "its own process looked for a device: {said}");
}

/// The command lines alone, no child started: a time limit for llvmpipe's own driver file, this test's program bare for everything else.
#[test]
fn the_launcher_puts_a_time_limit_on_llvmpipe_alone() {
    let exe = std::env::current_exe().expect("current_exe").into_os_string();
    let line = |files: Option<&str>| {
        let command = card_case::launcher(device_gate::only_llvmpipes_file(files.map(std::ffi::OsStr::new)), "60");
        std::iter::once(command.get_program()).chain(command.get_args()).map(|word| word.to_os_string()).collect::<Vec<_>>()
    };
    let limited: Vec<std::ffi::OsString> = ["timeout".into(), "-k".into(), "5".into(), "60".into(), exe.clone()].into();
    for llvmpipe in ["/usr/share/vulkan/icd.d/lvp_icd.json", "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"] {
        assert_eq!(line(Some(llvmpipe)), limited, "{llvmpipe}");
    }
    for other in [
        None,
        Some("/usr/share/vulkan/icd.d/nvidia_icd.json"),
        Some("/usr/share/vulkan/icd.d/radeon_icd.x86_64.json"),
        Some("/tmp/lvp_icd.json"),
        Some("lvp_icd.json"),
        Some("/usr/share/vulkan/icd.d/lvp_icd.json:/usr/share/vulkan/icd.d/nvidia_icd.json"),
        Some("/usr/share/vulkan/icd.d/lvp_icd.json.real"),
    ] {
        assert_eq!(line(other), [exe.clone()], "{other:?}");
    }
}
