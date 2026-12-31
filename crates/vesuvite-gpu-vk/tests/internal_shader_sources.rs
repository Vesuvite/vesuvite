use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const GLSLC: &str = "/usr/bin/glslc";
const GLSLANG_VALIDATOR: &str = "/usr/bin/glslangValidator";
const DXC: &str = "/usr/bin/dxc";

#[derive(Clone, Copy)]
enum Compiler {
    Glslc,
    GlslangValidator,
    Dxc,
}

const GLSLANG_COMP: &[&str] = &["-V", "--target-env", "vulkan1.3", "-S", "comp"];
const GLSLANG_VERT: &[&str] = &["-V", "--target-env", "vulkan1.3", "-S", "vert"];
const GLSLANG_FRAG: &[&str] = &["-V", "--target-env", "vulkan1.3", "-S", "frag"];
const DXC_NIS: &[&str] = &[
    "-nologo",
    "-T",
    "cs_6_0",
    "-E",
    "main",
    "-O3",
    "-spirv",
    "-fspv-target-env=vulkan1.3",
];

struct Entry {
    source: &'static str,
    spv: &'static str,
    compiler: Compiler,
    args: &'static [&'static str],
}

const COMPILED: &[Entry] = &[
    Entry {
        source: "retile.comp",
        spv: "retile.comp.spv",
        compiler: Compiler::Glslc,
        args: &["--target-env=vulkan1.3", "-O"],
    },
    Entry {
        source: "detile.comp",
        spv: "detile.comp.spv",
        compiler: Compiler::Glslc,
        args: &["--target-env=vulkan1.3", "-O"],
    },
    Entry {
        source: "depth_extract.frag",
        spv: "depth_extract.frag.spv",
        compiler: Compiler::Glslc,
        args: &["--target-env=vulkan1.3", "-O"],
    },
    Entry {
        source: "indirect_clamp.comp",
        spv: "indirect_clamp.comp.spv",
        compiler: Compiler::GlslangValidator,
        args: GLSLANG_COMP,
    },
    Entry {
        source: "card_compare.comp",
        spv: "card_compare.comp.spv",
        compiler: Compiler::GlslangValidator,
        args: GLSLANG_COMP,
    },
    Entry {
        source: "card_fetch.comp",
        spv: "card_fetch.comp.spv",
        compiler: Compiler::GlslangValidator,
        args: GLSLANG_COMP,
    },
    Entry {
        source: "depth_plane.vert",
        spv: "depth_plane.vert.spv",
        compiler: Compiler::GlslangValidator,
        args: GLSLANG_VERT,
    },
    Entry {
        source: "depth_plane_floats.frag",
        spv: "depth_plane_floats.frag.spv",
        compiler: Compiler::GlslangValidator,
        args: GLSLANG_FRAG,
    },
    Entry {
        source: "depth_plane_steps.frag",
        spv: "depth_plane_steps.frag.spv",
        compiler: Compiler::GlslangValidator,
        args: GLSLANG_FRAG,
    },
    Entry {
        source: "nis_sharpen_hdr.comp",
        spv: "nis_sharpen_hdr.comp.spv",
        compiler: Compiler::Dxc,
        args: DXC_NIS,
    },
    Entry {
        source: "nis_sharpen_sdr.comp",
        spv: "nis_sharpen_sdr.comp.spv",
        compiler: Compiler::Dxc,
        args: DXC_NIS,
    },
    Entry {
        source: "present_plane.frag",
        spv: "present_plane.frag.spv",
        compiler: Compiler::GlslangValidator,
        args: GLSLANG_FRAG,
    },
    Entry {
        source: "present_plane.vert",
        spv: "present_plane.vert.spv",
        compiler: Compiler::GlslangValidator,
        args: GLSLANG_VERT,
    },
    Entry {
        source: "rt_build_instances.comp",
        spv: "rt_build_instances.comp.spv",
        compiler: Compiler::GlslangValidator,
        args: GLSLANG_COMP,
    },
    Entry {
        source: "rt_copy_pool.comp",
        spv: "rt_copy_pool.comp.spv",
        compiler: Compiler::GlslangValidator,
        args: GLSLANG_COMP,
    },
    Entry {
        source: "rt_copy_triangles.comp",
        spv: "rt_copy_triangles.comp.spv",
        compiler: Compiler::GlslangValidator,
        args: GLSLANG_COMP,
    },
    Entry {
        source: "rt_decode_indices.comp",
        spv: "rt_decode_indices.comp.spv",
        compiler: Compiler::GlslangValidator,
        args: GLSLANG_COMP,
    },
    Entry {
        source: "rt_decode_positions.comp",
        spv: "rt_decode_positions.comp.spv",
        compiler: Compiler::GlslangValidator,
        args: GLSLANG_COMP,
    },
    Entry {
        source: "driver_floats.comp",
        spv: "driver_floats.comp.spv",
        compiler: Compiler::GlslangValidator,
        args: GLSLANG_COMP,
    },
    Entry {
        source: "query_sum.comp",
        spv: "query_sum.comp.spv",
        compiler: Compiler::GlslangValidator,
        args: GLSLANG_COMP,
    },
];

const MISSING_SOURCE: &[&str] = &[];

const SOURCE_EXTENSIONS: &[&str] = &["comp", "frag", "vert"];

const PROBE: &[&str] = &["--target-env=vulkan1.3", "-O"];
const RECORDS_PROBE: &[&str] = &["--target-env=vulkan1.3", "-O", "-DRECORDS"];
const RECORDS_PLAIN_PROBE: &[&str] = &["--target-env=vulkan1.3", "-O", "-DRECORDS", "-DPLAIN"];

/// Shaders of the backend's own card tests, outside the shaders folder.
const PROBES: &[Entry] = &[
    Entry { source: "../cmd/records_shaders/probe.comp", spv: "../cmd/records_shaders/lists.comp.spv", compiler: Compiler::Glslc, args: PROBE },
    Entry { source: "../cmd/records_shaders/probe.vert", spv: "../cmd/records_shaders/lists.vert.spv", compiler: Compiler::Glslc, args: PROBE },
    Entry { source: "../cmd/records_shaders/probe.frag", spv: "../cmd/records_shaders/lists.frag.spv", compiler: Compiler::Glslc, args: PROBE },
    Entry { source: "../cmd/records_shaders/probe.comp", spv: "../cmd/records_shaders/records.comp.spv", compiler: Compiler::Glslc, args: RECORDS_PROBE },
    Entry { source: "../cmd/records_shaders/probe.vert", spv: "../cmd/records_shaders/records.vert.spv", compiler: Compiler::Glslc, args: RECORDS_PROBE },
    Entry { source: "../cmd/records_shaders/probe.frag", spv: "../cmd/records_shaders/records.frag.spv", compiler: Compiler::Glslc, args: RECORDS_PROBE },
    Entry { source: "../cmd/records_shaders/scene.mesh", spv: "../cmd/records_shaders/scene_records.mesh.spv", compiler: Compiler::Glslc, args: RECORDS_PROBE },
    Entry { source: "../cmd/records_shaders/scene.mesh", spv: "../cmd/records_shaders/scene_plain_records.mesh.spv", compiler: Compiler::Glslc, args: RECORDS_PLAIN_PROBE },
    Entry { source: "../cmd/records_shaders/scene.vert", spv: "../cmd/records_shaders/scene_records.vert.spv", compiler: Compiler::Glslc, args: RECORDS_PROBE },
    Entry { source: "../cmd/records_shaders/scene.vert", spv: "../cmd/records_shaders/scene_plain_records.vert.spv", compiler: Compiler::Glslc, args: RECORDS_PLAIN_PROBE },
    Entry { source: "../cmd/records_shaders/scene.frag", spv: "../cmd/records_shaders/scene_records.frag.spv", compiler: Compiler::Glslc, args: RECORDS_PROBE },
    Entry { source: "../cmd/records_shaders/scene.frag", spv: "../cmd/records_shaders/scene_plain_records.frag.spv", compiler: Compiler::Glslc, args: RECORDS_PLAIN_PROBE },
    Entry { source: "../cmd/records_shaders/scene.comp", spv: "../cmd/records_shaders/scene_records.comp.spv", compiler: Compiler::Glslc, args: RECORDS_PROBE },
];

fn shaders_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders")
}

fn require_tool(path: &str) {
    assert!(Path::new(path).exists(), "required tool {path} is not installed");
}

fn compile(entry: &Entry) -> Vec<u8> {
    let tool = match entry.compiler {
        Compiler::Glslc => GLSLC,
        Compiler::GlslangValidator => GLSLANG_VALIDATOR,
        Compiler::Dxc => DXC,
    };
    require_tool(tool);
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("internal_shader_{}", entry.spv.replace('/', "_")));
    let source = shaders_dir().join(entry.source);
    let out_flag = match entry.compiler {
        Compiler::Dxc => "-Fo",
        Compiler::Glslc | Compiler::GlslangValidator => "-o",
    };
    let mut cmd = Command::new(tool);
    cmd.args(entry.args).arg(&source).arg(out_flag).arg(&out);
    let result = cmd.output().unwrap_or_else(|e| panic!("spawn {tool}: {e}"));
    assert!(
        result.status.success(),
        "{tool} failed for {}: {}{}",
        entry.source,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    fs::read(&out).unwrap_or_else(|e| panic!("read {}: {e}", out.display()))
}

fn validate(spv: &Path) {
    let bytes = fs::read(spv).unwrap_or_else(|e| panic!("read {}: {e}", spv.display()));
    if let Err(err) = vesuvite_shader::spirv_val::validate(&bytes, "vulkan1.3") {
        panic!("spirv-val rejected {}: {err}", spv.display());
    }
}

fn check(entry: &Entry) {
    let checked_in_path = shaders_dir().join(entry.spv);
    let checked_in = fs::read(&checked_in_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", checked_in_path.display()));
    let fresh = compile(entry);
    assert!(
        fresh == checked_in,
        "{} no longer compiles byte-identically to {} ({} vs {} bytes); run spirv-dis on both to diff",
        entry.source,
        entry.spv,
        fresh.len(),
        checked_in.len()
    );
    validate(&checked_in_path);
}

fn entry(source: &str) -> &'static Entry {
    COMPILED
        .iter()
        .find(|e| e.source == source)
        .unwrap_or_else(|| panic!("no COMPILED entry for {source}"))
}

#[test]
fn retile_source_matches_checked_in_spv() {
    check(entry("retile.comp"));
}

#[test]
fn detile_source_matches_checked_in_spv() {
    check(entry("detile.comp"));
}

#[test]
fn depth_extract_source_matches_checked_in_spv() {
    check(entry("depth_extract.frag"));
}

#[test]
fn indirect_clamp_source_matches_checked_in_spv() {
    check(entry("indirect_clamp.comp"));
}

#[test]
fn card_compare_source_matches_checked_in_spv() {
    check(entry("card_compare.comp"));
}

#[test]
fn card_fetch_source_matches_checked_in_spv() {
    check(entry("card_fetch.comp"));
}

#[test]
fn depth_plane_vert_source_matches_checked_in_spv() {
    check(entry("depth_plane.vert"));
}

#[test]
fn depth_plane_floats_source_matches_checked_in_spv() {
    check(entry("depth_plane_floats.frag"));
}

#[test]
fn depth_plane_steps_source_matches_checked_in_spv() {
    check(entry("depth_plane_steps.frag"));
}

#[test]
fn nis_sharpen_hdr_source_matches_checked_in_spv() {
    check(entry("nis_sharpen_hdr.comp"));
}

#[test]
fn nis_sharpen_sdr_source_matches_checked_in_spv() {
    check(entry("nis_sharpen_sdr.comp"));
}

#[test]
fn present_plane_frag_source_matches_checked_in_spv() {
    check(entry("present_plane.frag"));
}

#[test]
fn present_plane_vert_source_matches_checked_in_spv() {
    check(entry("present_plane.vert"));
}

#[test]
fn rt_build_instances_source_matches_checked_in_spv() {
    check(entry("rt_build_instances.comp"));
}

#[test]
fn rt_copy_pool_source_matches_checked_in_spv() {
    check(entry("rt_copy_pool.comp"));
}

#[test]
fn rt_copy_triangles_source_matches_checked_in_spv() {
    check(entry("rt_copy_triangles.comp"));
}

#[test]
fn rt_decode_indices_source_matches_checked_in_spv() {
    check(entry("rt_decode_indices.comp"));
}

#[test]
fn rt_decode_positions_source_matches_checked_in_spv() {
    check(entry("rt_decode_positions.comp"));
}

#[test]
fn driver_floats_source_matches_checked_in_spv() {
    check(entry("driver_floats.comp"));
}

#[test]
fn query_sum_source_matches_checked_in_spv() {
    check(entry("query_sum.comp"));
}

#[test]
fn records_probe_sources_match_checked_in_spv() {
    PROBES.iter().for_each(check);
}

#[test]
fn every_spv_has_a_source_or_is_listed_missing() {
    let compiled: BTreeSet<&str> = COMPILED.iter().map(|e| e.spv).collect();
    let missing: BTreeSet<&str> = MISSING_SOURCE.iter().copied().collect();
    assert_eq!(missing.len(), MISSING_SOURCE.len(), "duplicate MISSING_SOURCE entry");
    let overlap: Vec<_> = compiled.intersection(&missing).collect();
    assert!(overlap.is_empty(), "now compiled, remove from MISSING_SOURCE: {overlap:?}");

    let mut on_disk_spv = BTreeSet::new();
    let mut on_disk_sources = BTreeSet::new();
    for dirent in fs::read_dir(shaders_dir()).expect("read shaders dir") {
        let name = dirent.expect("shaders dir entry").file_name().into_string().expect("utf8 name");
        let ext = Path::new(&name).extension().and_then(|e| e.to_str()).unwrap_or("");
        if ext == "spv" {
            on_disk_spv.insert(name);
        } else if SOURCE_EXTENSIONS.contains(&ext) {
            on_disk_sources.insert(name);
        }
    }

    for spv in &on_disk_spv {
        assert!(
            compiled.contains(spv.as_str()) || missing.contains(spv.as_str()),
            "{spv} has no source entry in COMPILED and is not listed in MISSING_SOURCE"
        );
    }
    for spv in compiled.iter().chain(missing.iter()) {
        assert!(on_disk_spv.contains(*spv), "{spv} is listed but missing on disk");
    }
    for e in COMPILED {
        assert!(on_disk_sources.contains(e.source), "{} is listed but missing on disk", e.source);
    }
    let listed_sources: BTreeSet<&str> = COMPILED.iter().map(|e| e.source).collect();
    for source in &on_disk_sources {
        assert!(
            listed_sources.contains(source.as_str()),
            "{source} exists but has no COMPILED entry"
        );
    }
}
