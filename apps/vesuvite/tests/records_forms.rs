//! `vesuvite` as it was built, for either system, finds the shaders the build made for it, each with its records form. Needs no graphics driver: whatever the start ends with comes after.

use std::path::Path;
use std::process::Command;

#[path = "../../../crates/vesuvite-gpu/src/shader_replace/retired.rs"]
mod retired;

/// Text without the log's colours.
fn plain(text: &[u8]) -> String {
    let text = String::from_utf8_lossy(text);
    let mut parts = text.split("\u{1b}[");
    let first = parts.next().unwrap_or_default().to_owned();
    parts.fold(first, |said, part| said + part.split_once('m').map_or(part, |(_, rest)| rest))
}

/// A preparation in an empty folder of its own, with the shaders of `replace` or those the program finds by itself: its exit code and all it said.
fn started(name: &str, replace: Option<&Path>) -> (Option<i32>, String) {
    let own = std::env::temp_dir().join(format!("vesuvite-records-forms-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&own).unwrap();
    let mut vesuvite = Command::new(env!("CARGO_BIN_EXE_vesuvite"));
    vesuvite.arg("prepare-pipelines").current_dir(&own).env("VSV_CACHE_DIR", own.join("cache")).env("VSV_DATA_DIR", own.join("data"));
    vesuvite.env("VK_DRIVER_FILES", "/no/such/driver.json").env("VK_ICD_FILENAMES", "/no/such/driver.json");
    for switch in ["VSV_GAME_DIR", "VSV_SHADER_REPLACE", "VSV_LOG"] {
        vesuvite.env_remove(switch);
    }
    let out = vesuvite.envs(replace.map(|folder| ("VSV_SHADER_REPLACE", folder))).output().unwrap();
    std::fs::remove_dir_all(&own).unwrap();
    (out.status.code(), plain(&out.stdout) + &plain(&out.stderr))
}

#[test]
fn every_replaced_program_has_its_records_form() {
    let sources = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
    let names = std::fs::read_dir(&sources).unwrap().map(|entry| entry.unwrap().file_name().into_string().unwrap());
    let replaced = names.filter(|name| name.strip_suffix(".hlsl").and_then(|stem| stem.split_once('.')).is_some_and(|(hash, stage)| !retired::is_retired(hash, stage))).count();
    assert!(replaced > 60, "{replaced} sources in {}", sources.display());

    let (_, said) = started("whole", None);
    assert!(said.contains(&format!("with={replaced} without=0 ")), "{replaced} are replaced: {said}");
    assert!(!said.contains("Install the whole package again"), "{said}");
}

/// A package that lost the forms, as every Windows build was made without them; then one that lost a single one.
#[test]
fn a_package_without_the_records_forms_is_refused_and_one_that_lacks_a_form_says_so() {
    let built = Path::new(env!("CARGO_BIN_EXE_vesuvite")).ancestors().nth(2).unwrap().join("shader-replace-spv");
    let package = std::env::temp_dir().join(format!("vesuvite-package-{}", std::process::id()));
    let copy = |from: &Path, to: &Path| {
        std::fs::create_dir_all(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap().map(Result::unwrap).filter(|entry| entry.file_type().unwrap().is_file()) {
            std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
        }
    };
    copy(&built, &package);
    let (code, said) = started("none", Some(&package));
    assert_eq!(code, Some(78), "{said}");
    assert!(said.contains("Cannot start: ") && said.contains("Install the whole package again"), "{said}");
    assert!(!said.contains("Vulkan"), "before anything is made: {said}");

    copy(&built.join("records"), &package.join("records"));
    std::fs::remove_file(package.join("records/002e93a6cc2aa355.compute.spv")).unwrap();
    let (_, said) = started("one", Some(&package));
    std::fs::remove_dir_all(&package).unwrap();
    assert!(said.contains("vesuvite: 1 of ") && said.contains("names=\"002e93a6cc2aa355.compute\""), "{said}");
    assert!(said.contains("Vulkan") || said.contains("graphics card"), "it went on: {said}");
}
