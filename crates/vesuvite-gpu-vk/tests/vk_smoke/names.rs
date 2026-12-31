//! `VSV_NAMES`: game pipelines get debug names, and the driver's pipeline key stays what it was.

use std::time::{Duration, Instant};

use super::*;

const CHILD: &str = "mesh_bda::names::vk_named_pipelines_child";
/// The names below under a GPU trace: how long the child draws, and where it keeps its pipeline binaries.
const SECONDS: &str = "VSV_VK_SMOKE_NAMES_SECONDS";
const DIR: &str = "VSV_VK_SMOKE_NAMES_DIR";
/// The key of a child that had no backend for its pipelines.
const NO_SET: &str = "no final set 0";

fn driver_key(names: bool) -> String {
    let mut cmd = std::process::Command::new(std::env::current_exe().expect("current_exe"));
    cmd.args(["--exact", CHILD, "--ignored", "--nocapture", "--test-threads=1"]);
    cmd.env("VSV_VK_SMOKE_CHILD", "1").env("VSV_VK_COMPUTE_OBJECTS", "0").env_remove(SECONDS).env_remove(DIR).env_remove("VSV_VK_DEBUG").env_remove("VSV_NAMES");
    if names {
        cmd.env("VSV_NAMES", "1");
    }
    let out = cmd.output().expect("spawn child");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "names={names}:\n{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    let key = stdout.lines().find_map(|l| Some(l.split_once("DRIVER_KEY ")?.1.trim().to_owned()));
    key.unwrap_or_else(|| panic!("names={names}: the child printed no key:\n{stdout}"))
}

#[test]
fn vk_names_keep_the_drivers_pipeline_key() {
    let (plain, named) = (driver_key(false), driver_key(true));
    if plain == NO_SET || named == NO_SET {
        return device_gate::skip(NO_SET);
    }
    if plain == "-" {
        return device_gate::skip("the device keeps no pipeline binaries");
    }
    assert_eq!(plain, named, "VSV_NAMES would make every stored pipeline binary useless");
}

#[test]
#[ignore]
// Private device: child process with its own VSV_NAMES; draws with a linked, an optimized and a shared compute pipeline.
fn vk_named_pipelines_child() {
    if std::env::var("VSV_VK_SMOKE_CHILD").as_deref() != Ok("1") {
        return;
    }
    let seconds = std::env::var(SECONDS).ok().map_or(0, |s| s.parse().expect(SECONDS));
    let kept = std::env::var_os(DIR).map(std::path::PathBuf::from);
    let dir = kept.clone().unwrap_or_else(|| std::env::temp_dir().join(format!("vesuvite-vk-names-{}", std::process::id())));
    let Some(backend) = records::shared() else { return println!("\nDRIVER_KEY {NO_SET}") };
    backend.pipeline_cache_set_dir(&dir);
    let mut keys: Vec<String> = std::fs::read_dir(dir.join("pipeline-binaries"))
        .map(|d| d.map(|e| e.expect("entry").file_name().to_string_lossy().into_owned()).filter(|n| !n.ends_with(".lock")).collect())
        .unwrap_or_default();
    keys.sort();
    println!("\nDRIVER_KEY {}", if keys.is_empty() { "-".to_owned() } else { keys.join(" ") });
    assert!(backend.capabilities().mesh_shaders, "the names need a mesh pipeline");
    let (linked, optimized) = (mesh_pipeline(backend), mesh_pipeline(backend));
    println!("linked pipeline restored from a stored binary: {}", backend.last_pipeline_from_binary());
    backend.pipeline_binary_compile_optimized(optimized, &mesh_pipeline_desc()).expect("compile_optimized");
    let began = Instant::now();
    loop {
        for pso in [linked, optimized] {
            draw_triangles(backend, pso);
        }
        bda_atomics(backend);
        if began.elapsed() >= Duration::from_secs(seconds) {
            break;
        }
    }
    for pso in [linked, optimized] {
        backend.destroy_pipeline(pso);
    }
    backend.pipeline_cache_flush();
    if kept.is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
}
