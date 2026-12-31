//! AMD's FSR 3 upscaler shaders: unchanged sources, reproducible modules, known bindings.
#![cfg(target_os = "linux")]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use ash::vk;
use vesuvite_corpus_gate::spirv::{ModuleIndex, SpvScalar, SpvType, decode_string};
use vesuvite_gpu_abi::DxgiFormat;
use vesuvite_gpu_vk::resource::dxgi_to_vk_format;
use vesuvite_gpu_vk::shaders::fsr3;

const GLSLANG_VALIDATOR: &str = "/usr/bin/glslangValidator";
const SHA256SUM: &str = "/usr/bin/sha256sum";
const AMD_FILES: usize = 30;
const OP_NAME: u16 = 5;
const OP_LOAD: u16 = 61;
const OP_IMAGE_FETCH: u16 = 95;
const OP_IMAGE_READ: u16 = 98;
const OP_IMAGE_WRITE: u16 = 99;
const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
const OP_IMAGE_QUERY_SIZE: u16 = 104;
const STORAGE_CLASS_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_CLASS_UNIFORM: u32 = 2;
const DIM_2D: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Uniform,
    Sampler,
    Sampled,
    SampledUint,
    Storage(&'static str),
}
use Kind::{Sampled, SampledUint, Sampler, Storage, Uniform};

type Bindings = &'static [(u32, Kind, &'static str)];

/// Every module, with every resource it declares, in set 0.
const MODULES: &[(&str, Bindings)] = &[
    (
        "prepare_inputs.spv",
        &[
            (0, Sampled, "r_input_motion_vectors"),
            (1, Sampled, "r_input_depth"),
            (2, Sampled, "r_input_color_jittered"),
            (3, Storage("Rg16f"), "rw_dilated_motion_vectors"),
            (4, Storage("R32f"), "rw_dilated_depth"),
            (5, Storage("R32ui"), "rw_reconstructed_previous_nearest_depth"),
            (6, Storage("R16f"), "rw_farthest_depth"),
            (7, Storage("R16f"), "rw_current_luma"),
            (8, Uniform, "cbFSR3Upscaler"),
        ],
    ),
    (
        "luma_pyramid.spv",
        &[
            (0, Sampled, "r_current_luma"),
            (1, Sampled, "r_farthest_depth"),
            (2, Storage("R32ui"), "rw_spd_global_atomic"),
            (3, Storage("Rgba32f"), "rw_frame_info"),
            (9, Storage("Rg16f"), "rw_spd_mip5"),
            (10, Storage("R16f"), "rw_farthest_depth_mip1"),
            (11, Uniform, "cbFSR3Upscaler"),
            (12, Uniform, "cbSPD"),
        ],
    ),
    (
        "shading_change_pyramid.spv",
        &[
            (0, Sampled, "r_current_luma"),
            (1, Sampled, "r_previous_luma"),
            (2, Sampled, "r_dilated_motion_vectors"),
            (3, Sampled, "r_input_exposure"),
            (4, Storage("R32ui"), "rw_spd_global_atomic"),
            (5, Storage("Rg16f"), "rw_spd_mip0"),
            (6, Storage("Rg16f"), "rw_spd_mip1"),
            (7, Storage("Rg16f"), "rw_spd_mip2"),
            (8, Storage("Rg16f"), "rw_spd_mip3"),
            (9, Storage("Rg16f"), "rw_spd_mip4"),
            (10, Storage("Rg16f"), "rw_spd_mip5"),
            (11, Uniform, "cbFSR3Upscaler"),
            (12, Uniform, "cbSPD"),
        ],
    ),
    (
        "shading_change.spv",
        &[
            (0, Sampled, "r_spd_mips"),
            (1, Storage("R8"), "rw_shading_change"),
            (2, Uniform, "cbFSR3Upscaler"),
            (1001, Sampler, "s_LinearClamp"),
        ],
    ),
    (
        "prepare_reactivity.spv",
        &[
            (0, SampledUint, "r_reconstructed_previous_nearest_depth"),
            (1, Sampled, "r_dilated_motion_vectors"),
            (2, Sampled, "r_dilated_depth"),
            (3, Sampled, "r_reactive_mask"),
            (4, Sampled, "r_transparency_and_composition_mask"),
            (5, Sampled, "r_accumulation"),
            (6, Sampled, "r_shading_change"),
            (7, Sampled, "r_current_luma"),
            (8, Sampled, "r_input_exposure"),
            (9, Storage("Rgba8"), "rw_dilated_reactive_masks"),
            (10, Storage("R8"), "rw_new_locks"),
            (11, Storage("R8"), "rw_accumulation"),
            (12, Uniform, "cbFSR3Upscaler"),
            (1001, Sampler, "s_LinearClamp"),
        ],
    ),
    (
        "luma_instability.spv",
        &[
            (0, Sampled, "r_input_exposure"),
            (1, Sampled, "r_dilated_reactive_masks"),
            (2, Sampled, "r_dilated_motion_vectors"),
            (4, Sampled, "r_luma_history"),
            (6, Sampled, "r_current_luma"),
            (7, Storage("Rgba16f"), "rw_luma_history"),
            (8, Storage("R16f"), "rw_luma_instability"),
            (9, Uniform, "cbFSR3Upscaler"),
            (1001, Sampler, "s_LinearClamp"),
        ],
    ),
    (
        "accumulate.spv",
        &[
            (0, Sampled, "r_input_exposure"),
            (1, Sampled, "r_dilated_reactive_masks"),
            (2, Sampled, "r_dilated_motion_vectors"),
            (3, Sampled, "r_internal_upscaled_color"),
            (5, Sampled, "r_farthest_depth_mip1"),
            (7, Sampled, "r_luma_instability"),
            (8, Sampled, "r_input_color_jittered"),
            (9, Storage("Rgba16f"), "rw_internal_upscaled_color"),
            (10, Storage("Unknown"), "rw_upscaled_output"),
            (11, Storage("R8"), "rw_new_locks"),
            (12, Uniform, "cbFSR3Upscaler"),
            (1001, Sampler, "s_LinearClamp"),
        ],
    ),
    (
        "accumulate_sharp.spv",
        &[
            (0, Sampled, "r_input_exposure"),
            (1, Sampled, "r_dilated_reactive_masks"),
            (2, Sampled, "r_dilated_motion_vectors"),
            (3, Sampled, "r_internal_upscaled_color"),
            (5, Sampled, "r_farthest_depth_mip1"),
            (7, Sampled, "r_luma_instability"),
            (8, Sampled, "r_input_color_jittered"),
            (9, Storage("Rgba16f"), "rw_internal_upscaled_color"),
            (11, Storage("R8"), "rw_new_locks"),
            (12, Uniform, "cbFSR3Upscaler"),
            (1001, Sampler, "s_LinearClamp"),
        ],
    ),
    (
        "rcas.spv",
        &[
            (0, Sampled, "r_input_exposure"),
            (1, Sampled, "r_rcas_input"),
            (2, Storage("Unknown"), "rw_upscaled_output"),
            (3, Uniform, "cbFSR3Upscaler"),
            (4, Uniform, "cbRCAS"),
        ],
    ),
];

fn fsr3_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders/fsr3")
}

fn read(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

fn read_text(name: &str) -> String {
    String::from_utf8(read(&fsr3_dir().join(name))).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn run(command: &mut Command) -> String {
    let result = command.output().unwrap_or_else(|e| panic!("cannot run {command:?}: {e}"));
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(result.status.success(), "{command:?} failed: {text}");
    text
}

fn spv_files(folder: &Path) -> BTreeSet<String> {
    fs::read_dir(folder)
        .unwrap_or_else(|e| panic!("read {}: {e}", folder.display()))
        .map(|entry| entry.expect("folder entry").file_name().into_string().expect("utf8 name"))
        .filter(|name| name.ends_with(".spv"))
        .collect()
}

fn module_names() -> BTreeSet<String> {
    MODULES.iter().map(|(name, _)| name.to_string()).collect()
}

fn collect_files(folder: &Path, root: &Path, files: &mut BTreeSet<String>) {
    for entry in fs::read_dir(folder).unwrap_or_else(|e| panic!("read {}: {e}", folder.display())) {
        let path = entry.expect("folder entry").path();
        if path.is_dir() {
            collect_files(&path, root, files);
        } else {
            let name = path.strip_prefix(root).expect("below the root").to_str().expect("utf8 path");
            files.insert(name.to_string());
        }
    }
}

fn image_format(format: u32) -> &'static str {
    match format {
        0 => "Unknown",
        1 => "Rgba32f",
        2 => "Rgba16f",
        3 => "R32f",
        4 => "Rgba8",
        7 => "Rg16f",
        9 => "R16f",
        15 => "R8",
        33 => "R32ui",
        other => panic!("image format {other} is not in this test's list"),
    }
}

fn module_words(module: &str) -> Vec<u32> {
    let bytes = read(&fsr3_dir().join(module));
    let (chunks, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty(), "{module}: {} bytes are no whole words", bytes.len());
    chunks.iter().map(|chunk| u32::from_le_bytes(*chunk)).collect()
}

fn names(module: &str, index: &ModuleIndex<'_>) -> BTreeMap<u32, String> {
    index
        .instructions
        .iter()
        .filter(|inst| inst.opcode == OP_NAME)
        .map(|inst| {
            let (name, _) = decode_string(&inst.operands[1..], 0, OP_NAME)
                .unwrap_or_else(|e| panic!("{module}: name of %{}: {e:?}", inst.operands[0]));
            (inst.operands[0], name)
        })
        .collect()
}

/// (accesses by position, size queries) of every image the module reaches by position.
fn checked_accesses(module: &str) -> BTreeMap<String, (usize, usize)> {
    let words = module_words(module);
    let index = ModuleIndex::build(&words).unwrap_or_else(|e| panic!("{module}: {e:?}"));
    let names = names(module, &index);
    let image = |loaded: u32| {
        let load = index.def_inst(loaded).filter(|inst| inst.opcode == OP_LOAD);
        let load = load.unwrap_or_else(|| panic!("{module}: image %{loaded} is not loaded directly"));
        let variable = load.operands[2];
        names.get(&variable).unwrap_or_else(|| panic!("{module}: image %{variable} has no name")).clone()
    };
    let mut images: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for inst in &index.instructions {
        match inst.opcode {
            OP_IMAGE_FETCH | OP_IMAGE_READ => images.entry(image(inst.operands[2])).or_default().0 += 1,
            OP_IMAGE_WRITE => images.entry(image(inst.operands[0])).or_default().0 += 1,
            OP_IMAGE_QUERY_SIZE | OP_IMAGE_QUERY_SIZE_LOD => {
                images.entry(image(inst.operands[2])).or_default().1 += 1;
            }
            _ => {}
        }
    }
    images.retain(|_, (accesses, _)| *accesses > 0);
    images
}

/// (binding, kind, name) of every resource the module declares, in binding order.
fn declared(module: &str) -> Vec<(u32, Kind, String)> {
    let words = module_words(module);
    let index = ModuleIndex::build(&words).unwrap_or_else(|e| panic!("{module}: {e:?}"));
    let names = names(module, &index);

    let mut found = Vec::new();
    for variable in index.global_variables() {
        let id = variable.id;
        let Some(binding) = index.binding(id) else {
            assert!(
                ![STORAGE_CLASS_UNIFORM_CONSTANT, STORAGE_CLASS_UNIFORM]
                    .contains(&variable.storage_class),
                "{module}: resource %{id} has no binding"
            );
            continue;
        };
        let name = names
            .get(&id)
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| panic!("{module}: the resource at binding {binding} has no name"));
        assert_eq!(index.descriptor_set(id), Some(0), "{module}: set of {name}");
        let (class, pointee) = index
            .pointer_type(variable.result_type)
            .unwrap_or_else(|| panic!("{module}: {name} is no pointer"));
        let kind = match (class, index.type_of(pointee)) {
            (STORAGE_CLASS_UNIFORM, Some(SpvType::Struct { .. })) => Uniform,
            (STORAGE_CLASS_UNIFORM_CONSTANT, Some(SpvType::Sampler)) => Sampler,
            (STORAGE_CLASS_UNIFORM_CONSTANT, Some(SpvType::Image(image))) => {
                assert!(
                    image.dim == DIM_2D && !image.arrayed && !image.multisampled,
                    "{module}: {name} is no plain 2D image: {image:?}"
                );
                let unsigned = match index.scalar_type(image.sampled_type) {
                    Some(SpvScalar::Float(32)) => false,
                    Some(SpvScalar::Uint(32)) => true,
                    other => panic!("{module}: {name} holds {other:?}"),
                };
                match (image.sampled, unsigned) {
                    (1, false) => Sampled,
                    (1, true) => SampledUint,
                    (2, _) => {
                        let format = image_format(image.format);
                        assert_eq!(unsigned, format == "R32ui", "{module}: {name} is {format}");
                        Storage(format)
                    }
                    (other, _) => panic!("{module}: {name} has Sampled = {other}"),
                }
            }
            (class, ty) => panic!("{module}: {name} has storage class {class}, type {ty:?}"),
        };
        found.push((binding, kind, name.clone()));
    }
    found.sort_by_key(|(binding, ..)| *binding);
    found
}

#[test]
fn amd_files_match_their_hashes_and_none_is_unlisted() {
    let sums = read_text("SHA256SUMS");
    let listed: BTreeSet<String> = sums
        .lines()
        .map(|line| line.split_once("  ").unwrap_or_else(|| panic!("bad line {line:?}")).1.to_string())
        .collect();
    assert_eq!(listed.len(), AMD_FILES, "files in SHA256SUMS");
    assert_eq!(sums.lines().count(), AMD_FILES, "lines in SHA256SUMS");
    let root = fsr3_dir();
    let mut on_disk = BTreeSet::new();
    collect_files(&root.join("sdk"), &root, &mut on_disk);
    assert_eq!(on_disk, listed, "files on disk (left) against SHA256SUMS (right)");
    run(Command::new(SHA256SUM).args(["--check", "--strict", "--quiet", "SHA256SUMS"]).current_dir(&root));
}

#[test]
fn build_script_gives_the_committed_modules() {
    let source = read_text("SOURCE.md");
    let wanted = source
        .lines()
        .find_map(|line| line.strip_prefix("Compiler: glslangValidator "))
        .expect("SOURCE.md names the compiler version");
    let version = run(Command::new(GLSLANG_VALIDATOR).arg("--version"));
    let installed = version
        .lines()
        .find_map(|line| line.strip_prefix("Glslang Version: "))
        .unwrap_or_else(|| panic!("{GLSLANG_VALIDATOR} names no version: {version}"));
    assert_eq!(installed, wanted, "{GLSLANG_VALIDATOR} (left) is not the version SOURCE.md names (right)");

    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("fsr3_shader_sources");
    if out.exists() {
        fs::remove_dir_all(&out).unwrap_or_else(|e| panic!("empty {}: {e}", out.display()));
    }
    fs::create_dir_all(&out).unwrap_or_else(|e| panic!("create {}: {e}", out.display()));
    run(Command::new(fsr3_dir().join("build.sh")).arg(&out));
    assert_eq!(spv_files(&out), module_names(), "modules build.sh writes (left) against the table (right)");
    let differing: Vec<_> = MODULES
        .iter()
        .map(|(name, _)| *name)
        .filter(|name| read(&out.join(name)) != read(&fsr3_dir().join(name)))
        .collect();
    assert!(differing.is_empty(), "committed modules differ from {}: {differing:?}", out.display());
}

#[test]
fn every_module_is_listed_and_valid() {
    assert_eq!(spv_files(&fsr3_dir()), module_names(), "modules on disk (left) against the table (right)");
    for (name, _) in MODULES {
        vesuvite_shader::spirv_val::validate(&read(&fsr3_dir().join(name)), "vulkan1.3")
            .unwrap_or_else(|e| panic!("spirv-val rejected {name}: {e}"));
    }
}

#[test]
fn bindings_match_the_table() {
    let mut wrong = String::new();
    for (module, table) in MODULES {
        let wanted: Vec<_> = table.iter().map(|&(b, kind, name)| (b, kind, name.to_string())).collect();
        let found = declared(module);
        for entry in found.iter().filter(|entry| !wanted.contains(entry)) {
            wrong += &format!("{module}: declares {entry:?}, not in the table\n");
        }
        for entry in wanted.iter().filter(|entry| !found.contains(entry)) {
            wrong += &format!("{module}: does not declare {entry:?} of the table\n");
        }
        assert!(!wrong.is_empty() || found == wanted, "{module}: a binding is declared twice, or the table is out of order");
    }
    assert!(wrong.is_empty(), "{wrong}");
}

/// The kind of a binding of vesuvite's own table, in this file's words.
fn kind_in_vesuvite(kind: fsr3::Kind) -> Kind {
    match kind {
        fsr3::Kind::Constants { .. } => Uniform,
        fsr3::Kind::Sampler => Sampler,
        fsr3::Kind::Sampled => Sampled,
        fsr3::Kind::SampledUint => SampledUint,
        fsr3::Kind::Output => Storage("Unknown"),
        fsr3::Kind::Storage(format) => Storage(match format {
            vk::Format::R32G32B32A32_SFLOAT => "Rgba32f",
            vk::Format::R16G16B16A16_SFLOAT => "Rgba16f",
            vk::Format::R32_SFLOAT => "R32f",
            vk::Format::R8G8B8A8_UNORM => "Rgba8",
            vk::Format::R16G16_SFLOAT => "Rg16f",
            vk::Format::R16_SFLOAT => "R16f",
            vk::Format::R8_UNORM => "R8",
            vk::Format::R32_UINT => "R32ui",
            other => panic!("{other:?} is not in this test's list"),
        }),
    }
}

#[test]
fn vesuvites_table_binds_what_the_modules_declare() {
    let ours: BTreeSet<_> = fsr3::Module::ALL.iter().map(|module| format!("{module}.spv")).collect();
    assert_eq!(ours, module_names(), "modules vesuvite makes (left) against those there are (right)");
    for module in fsr3::Module::ALL {
        let file = format!("{module}.spv");
        assert!(module.spirv() == read(&fsr3_dir().join(&file)), "{file}: vesuvite holds another module under this name");
        let table: Vec<_> = module.bindings().iter().map(|&(b, kind, name)| (b, kind_in_vesuvite(kind), name.to_string())).collect();
        assert_eq!(table, declared(&file), "{file}: vesuvite's table (left) against the module (right)");
    }
}

/// The format of the picture behind each storage name (FSR-SPEC.md, 2.2).
const PICTURES: &[(&str, DxgiFormat)] = &[
    ("rw_accumulation", DxgiFormat::R8_UNORM),
    ("rw_current_luma", DxgiFormat::R16_FLOAT),
    ("rw_dilated_depth", DxgiFormat::R32_FLOAT),
    ("rw_dilated_motion_vectors", DxgiFormat::R16G16_FLOAT),
    ("rw_dilated_reactive_masks", DxgiFormat::R8G8B8A8_UNORM),
    ("rw_farthest_depth", DxgiFormat::R16_FLOAT),
    ("rw_farthest_depth_mip1", DxgiFormat::R16_FLOAT),
    ("rw_frame_info", DxgiFormat::R32G32B32A32_FLOAT),
    ("rw_internal_upscaled_color", DxgiFormat::R16G16B16A16_FLOAT),
    ("rw_luma_history", DxgiFormat::R16G16B16A16_FLOAT),
    ("rw_luma_instability", DxgiFormat::R16_FLOAT),
    ("rw_new_locks", DxgiFormat::R8_UNORM),
    ("rw_reconstructed_previous_nearest_depth", DxgiFormat::R32_UINT),
    ("rw_shading_change", DxgiFormat::R8_UNORM),
    ("rw_spd_global_atomic", DxgiFormat::R32_UINT),
    ("rw_spd_mip0", DxgiFormat::R16G16_FLOAT),
    ("rw_spd_mip1", DxgiFormat::R16G16_FLOAT),
    ("rw_spd_mip2", DxgiFormat::R16G16_FLOAT),
    ("rw_spd_mip3", DxgiFormat::R16G16_FLOAT),
    ("rw_spd_mip4", DxgiFormat::R16G16_FLOAT),
    ("rw_spd_mip5", DxgiFormat::R16G16_FLOAT),
];

#[test]
fn every_storage_format_is_that_of_its_picture() {
    let mut named = BTreeSet::new();
    for module in fsr3::Module::ALL {
        for &(_, kind, name) in module.bindings() {
            let fsr3::Kind::Storage(format) = kind else { continue };
            let (_, picture) = PICTURES.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("{module}: no picture for {name}"));
            assert_eq!(format, dxgi_to_vk_format(*picture, false), "{module}: {name}");
            named.insert(name);
        }
    }
    assert_eq!(named.len(), PICTURES.len(), "pictures no module writes");
}

#[test]
fn every_module_checks_its_accesses_by_position() {
    let mut unchecked = String::new();
    for (module, _) in MODULES {
        let images = checked_accesses(module);
        assert!(!images.is_empty(), "{module}: no access by position found, so nothing was checked");
        println!(
            "{module}: {} accesses to {} images",
            images.values().map(|(accesses, _)| accesses).sum::<usize>(),
            images.len()
        );
        for (name, (accesses, sizes)) in images.iter().filter(|(_, (accesses, sizes))| sizes < accesses) {
            unchecked += &format!("{module}: {name} has {accesses} accesses, {sizes} size queries\n");
        }
    }
    assert!(unchecked.is_empty(), "bounds.glsl is not in effect:\n{unchecked}");
}

/// A package without the source carries the texts of `licenses/`: they are those that lie beside the sources.
#[test]
fn the_packages_licences_are_those_of_the_sources() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for (packaged, source) in [
        ("AMD-FidelityFX-SDK-1.1.4.txt", "crates/vesuvite-gpu-vk/src/shaders/fsr3/LICENSE.txt"),
        ("NVIDIA-Image-Scaling-1.0.3.txt", "crates/vesuvite-gpu/src/nis/LICENSE.txt"),
    ] {
        assert_eq!(read(&root.join("licenses").join(packaged)), read(&root.join(source)), "{packaged}");
    }
}
