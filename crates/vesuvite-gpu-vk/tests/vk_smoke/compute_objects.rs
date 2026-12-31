//! `VSV_VK_COMPUTE_OBJECTS`: a compute program as a shader object and as a pipeline gives the same bytes, and neither form touches the other's store.

use std::path::{Path, PathBuf};
use std::process::Command;

use super::child::{ChildOutcome, run_set0_child, set0_child_active, set0_child_done};
use super::frames_pools::{static_sampler, tap_count, tap_validation};
use super::*;

use five_arrays::dispatch_with;

pub(super) mod five_arrays;

const SWITCH: &str = "VSV_VK_COMPUTE_OBJECTS";
const DIR: &str = "VSV_VK_SMOKE_OBJECTS_DIR";
const FORMS_CHILD: &str = "compute_objects::vk_compute_forms_child";
const NAMES_CHILD: &str = "mesh_bda::names::vk_named_pipelines_child";
const SAMPLERS_SPV: &[u8] = include_bytes!("compute_objects/embedded_samplers.comp.spv");

/// A folder beside the test program: the store of objects shares blocks with that of pipelines, which a temporary file system cannot.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::current_exe().expect("current_exe").parent().expect("deps").join(format!("{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch folder");
        Self(dir)
    }

    fn path(&self) -> &str {
        self.0.to_str().expect("a folder name in UTF-8")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn has_objects() -> bool {
    let inst = VkInstance::new(&[]).expect("VkInstance::new failed");
    let exts = unsafe { inst.instance.enumerate_device_extension_properties(inst.physical_device) }.expect("extensions");
    inst.is_nvidia_proprietary && exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == ash::vk::EXT_SHADER_OBJECT_NAME))
}

fn words_of(dir: &Path, form: &str) -> Vec<String> {
    let text = std::fs::read_to_string(dir.join(form)).unwrap_or_else(|e| panic!("the {form} child left no words: {e}"));
    text.lines().map(str::to_owned).collect()
}

#[test]
fn vk_objects_and_pipelines_give_the_same_bytes() {
    if !has_objects() {
        return device_gate::skip("compute shader objects are for NVIDIA's own driver");
    }
    let scratch = Scratch::new("vesuvite-objects");
    for form in ["0", "1"] {
        let envs = [(SWITCH, form), (DIR, scratch.path()), ("VSV_VK_DESC_BUFFER", "0"), ("VSV_VK_FINAL_SET", "plain"), ("VSV_VK_DEBUG", "1")];
        assert_eq!(run_set0_child(FORMS_CHILD, &envs, &["VSV_VK_ROBUST_ACCESS", "VSV_VK_ROBUST_SSBO_LOADS"]), ChildOutcome::Ran, "form {form}");
    }
    let (pipelines, objects) = (words_of(&scratch.0, "0"), words_of(&scratch.0, "1"));
    // Two programs, each directly and indirectly, and one of 64 lanes on both paths of a card with 32.
    assert_eq!(pipelines.len(), 6, "outputs to compare: {pipelines:#?}");
    assert_eq!(pipelines, objects);
}

fn sampler_program(backend: &VulkanBackend) -> vesuvite_gpu_abi::PipelineId {
    let hash = 0x0B1E_C700_0001;
    let point = StaticSamplerDesc { filter: 0, ..static_sampler(0) };
    backend
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Compute, Arc::from(SAMPLERS_SPV), hash, Some(32)),
            schema: StageBindingSchema { static_samplers: vec![point, static_sampler(1)], ..records::schema() },
            cache_key: hash,
        })
        .expect("create_compute_pipeline failed")
}

/// Every output of one backend, by name. `stored`: each program must come from the store.
fn outputs(dir: &Path, stored: bool) -> Vec<String> {
    let backend = &records::own().expect("the child asks for a plain final set");
    backend.pipeline_cache_set_dir(dir);
    let mut out = Vec::new();
    let from_store = |name: &str| assert_eq!(backend.last_pipeline_from_binary(), stored, "{name}: from the store");
    let mut fx = five_arrays::setup(backend);
    from_store("set 0");
    let sig = backend.create_command_signature(IndirectKind::Dispatch, 12).expect("signature");
    let args = backend.create_buffer(MemoryKind::Upload, MemoryPool::Upload, 64, false, false).expect("arguments");
    let groups = words_to_bytes(&[1, 1, 1]);
    unsafe { std::ptr::copy_nonoverlapping(groups.as_ptr(), backend.buffer_mapped_ptr(args).expect("mapped"), groups.len()) };
    let mut both_ways = |name: &str, fx: &five_arrays::Fixture| {
        let direct = dispatch_with(backend, fx, |cmd| backend.cmd_dispatch(cmd, 1, 1, 1));
        let indirect = dispatch_with(backend, fx, |cmd| backend.cmd_execute_indirect(cmd, sig, 1, args, 0, None));
        assert_eq!(direct, indirect, "{name}: direct and indirect");
        assert_ne!(direct[0], direct[1], "{name} wrote nothing");
        for (way, words) in [("direct", direct), ("indirect", indirect)] {
            out.push(format!("{name} {way} {words:x?}"));
        }
    };
    both_ways("images, buffers and a sampler of set 0", &fx);
    let set0 = std::mem::replace(&mut fx.pso, sampler_program(backend));
    from_store("embedded samplers");
    both_ways("embedded samplers of set 1, 32 lanes", &fx);
    for (name, words) in subgroups::full_exec_words(backend) {
        out.push(format!("{name} {words:x?}"));
        from_store(&name);
    }
    for pso in [set0, fx.pso] {
        backend.destroy_pipeline(pso);
    }
    out
}

#[test]
#[ignore]
// Private devices with validation, in the form of the parent's switch: the second one makes every program from the first one's store.
fn vk_compute_forms_child() {
    if !set0_child_active(FORMS_CHILD) {
        return;
    }
    let tap = tap_validation();
    let form = std::env::var(SWITCH).expect(SWITCH);
    let dir = PathBuf::from(std::env::var_os(DIR).expect(DIR));
    {
        let device = VkDevice::new(VkInstance::new(&[]).expect("instance"), &[]).expect("device");
        assert!(device.instance.validation_enabled, "the check needs the validation layer");
        assert_eq!(device.makes_compute_objects(), form == "1", "the switch decides the form");
    }
    let first = outputs(&dir, false);
    let again = outputs(&dir, true);
    assert_eq!(first, again, "programs from the store");
    assert_eq!(tap_count(tap, "VUID-"), 0, "validation errors with form {form}");
    std::fs::write(dir.join(&form), first.join("\n")).expect("words");
    set0_child_done(ChildOutcome::Ran);
}

/// Runs a child test of the suite with its programs as objects.
fn as_objects(child: &str) {
    let envs = [(SWITCH, "1"), ("VSV_VK_DESC_BUFFER", "0"), ("VSV_VK_FINAL_SET", "plain"), ("VSV_VK_ROBUST_ACCESS", "0"), ("VSV_VK_ROBUST_SSBO_LOADS", "1")];
    assert_eq!(run_set0_child(child, &envs, &["VSV_FRAME_LATENCY"]), ChildOutcome::Ran, "{child} as objects");
}

#[test]
fn vk_objects_read_zero_and_write_nothing_past_the_end_of_a_buffer() {
    if !has_objects() {
        return device_gate::skip("compute shader objects are for NVIDIA's own driver");
    }
    as_objects("robust_ssbo_oob::v2_robust_ssbo_oob_child");
}

fn linked_from_store(dir: &Path, form: &str) -> bool {
    let out = Command::new(std::env::current_exe().expect("current_exe"))
        .args(["--exact", NAMES_CHILD, "--ignored", "--nocapture", "--test-threads=1"])
        .envs([("VSV_VK_SMOKE_CHILD", "1"), (SWITCH, form), ("VSV_VK_DESC_BUFFER", "0"), ("VSV_VK_FINAL_SET", "plain")])
        .env("VSV_VK_SMOKE_NAMES_DIR", dir)
        .output()
        .expect("spawn child");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "form {form}:\n{stdout}\n{}", String::from_utf8_lossy(&out.stderr));
    let said = stdout.lines().find_map(|l| Some(l.split_once("restored from a stored binary: ")?.1.trim() == "true"));
    said.unwrap_or_else(|| panic!("form {form}: the child did not say where its pipeline came from:\n{stdout}"))
}

#[test]
fn vk_a_store_for_objects_starts_with_the_graphics_pipelines_of_the_other() {
    if !has_objects() {
        return device_gate::skip("compute shader objects are for NVIDIA's own driver");
    }
    let scratch = Scratch::new("vesuvite-objects-seed");
    linked_from_store(&scratch.0, "0");
    let stores = || {
        let dir = std::fs::read_dir(scratch.0.join("pipeline-binaries")).expect("stores");
        dir.filter(|e| e.as_ref().expect("entry").path().join("pipelines.bin.dat").is_file()).count()
    };
    assert_eq!(stores(), 1);
    assert!(linked_from_store(&scratch.0, "1"), "a device with objects takes the graphics binaries of one without");
    assert_eq!(stores(), 2, "and keeps a store of its own");
    assert!(linked_from_store(&scratch.0, "0"));
}

/// Registers of the static samplers a module reads from set 1.
fn sampler_registers(spv: &[u8]) -> Vec<u32> {
    const DECORATE: u32 = 71;
    const BINDING: u32 = 33;
    const SET: u32 = 34;
    let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let (mut sets, mut bindings, mut at) = (std::collections::HashMap::new(), std::collections::HashMap::new(), 5);
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        if words[at] & 0xffff == DECORATE && len == 4 {
            match words[at + 2] {
                SET => drop(sets.insert(words[at + 1], words[at + 3])),
                BINDING => drop(bindings.insert(words[at + 1], words[at + 3])),
                _ => {}
            }
        }
        at += len.max(1);
    }
    let mut found: Vec<u32> = sets.iter().filter(|(_, set)| **set == 1).filter_map(|(id, _)| bindings.get(id).copied()).collect();
    found.sort_unstable();
    found.dedup();
    found
}

/// What the card's memory and this process hold, in KiB.
fn held(inst: &VkInstance) -> (u64, u64) {
    let mut budget = ash::vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut props = ash::vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    unsafe { inst.instance.get_physical_device_memory_properties2(inst.physical_device, &mut props) };
    let pages: u64 = std::fs::read_to_string("/proc/self/statm").unwrap().split(' ').nth(1).unwrap().parse().unwrap();
    (budget.heap_usage[0] >> 10, pages * 4)
}

/// Compiles only. `VSV_VK_SMOKE_SPV_DIRS=<folder>:<folder>` holds one `.spv` for each program; the form is that of [`SWITCH`].
#[test]
#[ignore = "a measurement over a folder of modules"]
fn vk_compute_forms_cost() {
    let mut files: Vec<PathBuf> = std::env::split_paths(&std::env::var_os("VSV_VK_SMOKE_SPV_DIRS").expect("VSV_VK_SMOKE_SPV_DIRS"))
        .flat_map(|dir| std::fs::read_dir(dir).expect("folder").map(|e| e.expect("entry").path()))
        .filter(|p| p.extension().is_some_and(|e| e == "spv"))
        .collect();
    files.sort();
    let scratch = Scratch::new("vesuvite-objects-cost");
    for stored in [false, true] {
        let backend = VulkanBackend::new_compile_only().expect("backend");
        let inst = VkInstance::new(&[]).expect("instance");
        backend.pipeline_cache_set_dir(&scratch.0);
        let before = held(&inst);
        let (mut kept, mut times) = (Vec::new(), Vec::new());
        for (i, file) in files.iter().enumerate() {
            let spv = std::fs::read(file).expect("module");
            let hash = 0x0B1E_C057_0000 + i as u64;
            let desc = ComputePipelineDesc {
                schema: StageBindingSchema { static_samplers: sampler_registers(&spv).into_iter().map(static_sampler).collect(), ..records::schema() },
                cs: ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Compute, Arc::from(spv), hash, Some(32)),
                cache_key: hash,
            };
            let began = std::time::Instant::now();
            kept.push(backend.create_compute_pipeline(&desc).unwrap_or_else(|e| panic!("{}: {e:?}", file.display())));
            times.push(began.elapsed().as_secs_f64() * 1e3);
            assert_eq!(backend.last_pipeline_from_binary(), stored, "{}", file.display());
        }
        let after = held(&inst);
        let n = times.len() as f64;
        let sum: f64 = times.iter().sum();
        times.sort_by(f64::total_cmp);
        println!(
            "COST objects={} stored={stored} programs={n} total={sum:.0} ms mean={:.2} median={:.2} max={:.1} ms; card {} KiB, process {} KiB a program",
            std::env::var(SWITCH).as_deref() == Ok("1"),
            sum / n,
            times[times.len() / 2],
            times[times.len() - 1],
            after.0.saturating_sub(before.0) as f64 / n,
            after.1.saturating_sub(before.1) as f64 / n,
        );
        for id in kept {
            backend.destroy_pipeline(id);
        }
        backend.pipeline_cache_flush();
    }
    let bytes: u64 = std::fs::read_dir(scratch.0.join("pipeline-binaries"))
        .expect("stores")
        .filter_map(|e| std::fs::metadata(e.expect("entry").path().join("pipelines.bin.dat")).ok())
        .map(|m| m.len())
        .max()
        .unwrap_or(0);
    println!("COST stored bytes a program: {}", bytes / files.len() as u64);
}
