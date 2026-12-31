//! Compile gate for translated stage modules: every `.spv` in `VSV_STAGE_GATE_DIR` goes through the backend's own precompile path (pre-raster library for mesh and vertex,
//! fragment library for pixel, compute pipeline for compute), so descriptor-buffer layouts, pipeline flags and device features are the shipped ones. Nothing is submitted to the device.
//! With `VSV_STAGE_GATE_CORPUS` (a `created-shaders.bin`) the folder is filled first: every guest shader of the wanted stages is translated under the live device's
//! own options for the records interface, so the modules are the ones the title gets. The folder says in `interface` what its modules were made for: one made for
//! slot lists, or for other numbers of the interface, is refused, as its modules could compile and prove nothing. `VSV_STAGE_GATE_STAGES` narrows them (default `mesh,compute`)
//! and `VSV_STAGE_GATE_TITLES`, a file with one title a line, picks shaders among them; a title the corpus lacks fails the gate.
//! A shader the translator refuses is never compiled, so it fails the gate after the rest ran, unless its title is in `VSV_STAGE_GATE_REFUSED` (comma-separated).
//! A driver crash kills only the child process that hit it: the parent records the module and goes on with the rest.
#![cfg(target_os = "linux")]

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use vesuvite_gpu_abi::interface::{ShaderInterface, compiled_numbers, digest};
use vesuvite_gpu_abi::{
    BackendResult, ComputePipelineDesc, GraphicsPipelineDesc, GraphicsPrecompileStage, HostBackend, IndexStripCut, PrecompileOutcome, PrecompileResult, PrimitiveTopologyType, RasterizerDesc, ShaderBytecode, ShaderStage,
    ShaderTarget, StageBindingSchema,
};
use vesuvite_gpu_vk::VulkanBackend;

const ENV_DIR: &str = "VSV_STAGE_GATE_DIR";
const ENV_CORPUS: &str = "VSV_STAGE_GATE_CORPUS";
const ENV_STAGES: &str = "VSV_STAGE_GATE_STAGES";
const ENV_TITLES: &str = "VSV_STAGE_GATE_TITLES";
const ENV_REFUSED: &str = "VSV_STAGE_GATE_REFUSED";
const ENV_JOBS: &str = "VSV_STAGE_GATE_JOBS";
const ENV_LIST: &str = "VSV_STAGE_GATE_CHILD_LIST";
const RECORDS: Option<ShaderInterface> = Some(ShaderInterface::Records { k_high: 0 });
/// The file beside the modules with the digest of the interface they were made for.
const INTERFACE_FILE: &str = "interface";
const TEST_NAME: &str = "every_stage_module_compiles";
const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_ENTRY_POINT: u32 = 15;
const CORPUS_MAGIC: &[u8; 8] = b"VICPSHD1";
/// Deep guest control flow recurses in the translator's front end.
const TRANSLATOR_STACK: usize = 256 << 20;

fn schema() -> StageBindingSchema {
    StageBindingSchema { interface: RECORDS, ..StageBindingSchema::default() }
}

/// The backend a preparation for the title makes its pipelines with: the forms are those of a run on records.
fn title_backend() -> VulkanBackend {
    VulkanBackend::new_compile_only_for_title().expect("compile-only backend")
}

fn interface_mark() -> String {
    digest(&compiled_numbers()).iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Why the modules in `dir` are not for this gate.
fn other_interface(dir: &Path) -> Option<String> {
    let mark = interface_mark();
    match std::fs::read_to_string(dir.join(INTERFACE_FILE)) {
        Ok(found) if found.trim() == mark => None,
        Ok(found) => Some(format!("{} was made for the interface {}, this is {mark}", dir.display(), found.trim())),
        Err(e) => Some(format!("{} does not say its interface ({INTERFACE_FILE}: {e}); modules made for records need the line {mark} there", dir.display())),
    }
}

/// The stage of a module's entry point; an unknown execution model is an error, never a skip.
fn stage_of(bytes: &[u8]) -> Result<ShaderStage, String> {
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if words.len() < 5 || !bytes.len().is_multiple_of(4) || words[0] != SPIRV_MAGIC {
        return Err("not a SPIR-V module".into());
    }
    let mut at = 5;
    while at < words.len() {
        let (op, len) = (words[at] & 0xffff, (words[at] >> 16) as usize);
        if len == 0 {
            return Err(format!("zero-length instruction at word {at}"));
        }
        if op == OP_ENTRY_POINT {
            return match words.get(at + 1) {
                Some(0) => Ok(ShaderStage::Vertex),
                Some(4) => Ok(ShaderStage::Pixel),
                Some(5) => Ok(ShaderStage::Compute),
                Some(5365) => Ok(ShaderStage::Mesh),
                model => Err(format!("execution model {model:?} is not a gated stage")),
            };
        }
        at += len;
    }
    Err("no entry point".into())
}

/// A module some store already held was not compiled, so it is no pass.
fn compiled(made: BackendResult<PrecompileResult>) -> Result<(), String> {
    match made.map_err(|e| e.to_string())?.outcome {
        PrecompileOutcome::Compiled => Ok(()),
        PrecompileOutcome::AlreadyStored => Err("answered from a store, not compiled".into()),
    }
}

fn compile(backend: &VulkanBackend, path: &Path) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let stage = stage_of(&bytes)?;
    let subgroup = (stage != ShaderStage::Vertex).then_some(32);
    let shader = ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from(bytes), 0, subgroup);
    if stage == ShaderStage::Compute {
        let desc = ComputePipelineDesc { cs: shader, schema: schema(), cache_key: 0 };
        return compiled(backend.precompile_compute_pipeline(&desc, &[]));
    }
    let part = if stage == ShaderStage::Pixel { GraphicsPrecompileStage::Frag } else { GraphicsPrecompileStage::PreRast };
    let (vs, ms, ps) = match stage {
        ShaderStage::Mesh => (None, Some(shader), None),
        ShaderStage::Pixel => (None, None, Some(shader)),
        _ => (Some(shader), None, None),
    };
    let desc = GraphicsPipelineDesc {
        vs,
        ms,
        ps,
        gs: None,
        stage0_schema: schema(),
        ps_schema: schema(),
        blend: Default::default(),
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc { fill_mode: 3, cull_mode: 1, depth_clip_enable: 1, ..RasterizerDesc::default() },
        depth_stencil: Default::default(),
        input_layout: Vec::new(),
        strip_cut: IndexStripCut::Disabled,
        topology_type: PrimitiveTopologyType::Triangle,
        rt_formats: Default::default(),
        dsv_format: Default::default(),
        sample_desc: Default::default(),
        quad_mask: None,
        cache_key: 0,
    };
    compiled(backend.precompile_graphics_stage(&desc, part, &[]))
}

fn corpus_shaders(data: &[u8]) -> Vec<&[u8]> {
    let mut rest = data.strip_prefix(CORPUS_MAGIC).expect("corpus magic");
    let mut out = Vec::new();
    while !rest.is_empty() {
        let len = u32::from_le_bytes(rest[..4].try_into().expect("record length")) as usize;
        let (shader, tail) = rest[4..].split_at(len);
        out.push(shader);
        rest = tail;
    }
    out
}

/// The DXIL program kinds named in `list`.
fn wanted_kinds(list: &str) -> Vec<u16> {
    list.split(',')
        .map(|s| match s.trim() {
            "pixel" => 0,
            "vertex" => 1,
            "compute" => 5,
            "mesh" => 13,
            other => panic!("{ENV_STAGES}: {other:?} is not mesh, compute, pixel or vertex"),
        })
        .collect()
}

/// Writes every wanted corpus shader's production translation to `dir` as `<blake3 title>.spv` and returns the refusals nobody named.
fn translate_corpus(corpus: &Path, dir: &Path, jobs: usize) -> Vec<String> {
    let data = std::fs::read(corpus).unwrap_or_else(|e| panic!("{}: {e}", corpus.display()));
    let kinds = wanted_kinds(&std::env::var(ENV_STAGES).unwrap_or_else(|_| "mesh,compute".into()));
    let all = corpus_shaders(&data);
    let mut todo: Vec<&[u8]> = all.iter().copied().filter(|s| kinds.contains(&kind_of(s))).collect();
    if let Some(list) = std::env::var_os(ENV_TITLES) {
        let text = std::fs::read_to_string(&list).unwrap_or_else(|e| panic!("{ENV_TITLES} {list:?}: {e}"));
        let mut titles: std::collections::BTreeSet<&str> = text.split_whitespace().collect();
        todo.retain(|s| titles.remove(&blake3::hash(s).to_hex()[..16]));
        assert!(titles.is_empty(), "{ENV_TITLES}: no wanted corpus shader is {titles:?}");
    }
    assert!(!todo.is_empty(), "the corpus holds no shader of the wanted stages");
    std::fs::create_dir_all(dir).expect("module folder");
    assert!(std::fs::read_dir(dir).expect("module folder").next().is_none(), "{} is not empty: old modules would mix with these", dir.display());
    let backend = title_backend();
    let made = vesuvite_gpu::shader_cache::host_spirv_options(&backend.capabilities(), backend.keeps_heap_tables());
    let opts = vesuvite_shader::emit_spirv::SpirvOptions { interface: RECORDS, ..made };
    drop(backend);
    std::fs::write(dir.join(INTERFACE_FILE), interface_mark()).expect("write the interface");
    let (next, refused) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
    let work = || {
        while let Some(shader) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
            let title = &blake3::hash(shader).to_hex()[..16];
            match vesuvite_shader::translate_selected(shader, &opts) {
                Ok(made) => std::fs::write(dir.join(format!("{title}.spv")), made.translated.shader.spirv_bytes()).expect("write module"),
                Err(e) => refused.lock().unwrap().push(format!("{title}: {e}")),
            }
        }
    };
    std::thread::scope(|s| {
        for _ in 0..jobs {
            std::thread::Builder::new().stack_size(TRANSLATOR_STACK).spawn_scoped(s, work).expect("translator thread");
        }
    });
    let refused: Vec<String> = refused.into_inner().unwrap();
    println!("STAGE_GATE translated={} refused={} of {} corpus shaders, kinds {kinds:?}", todo.len() - refused.len(), refused.len(), all.len());
    for why in &refused {
        println!("STAGE_GATE REFUSED {why}");
    }
    let known = std::env::var(ENV_REFUSED).unwrap_or_default();
    refused.into_iter().filter(|why| !known.split(',').any(|title| !title.is_empty() && why.starts_with(title))).collect()
}

/// The program kind in the container's DXIL header (console containers keep the header but not PC bitcode).
fn kind_of(container: &[u8]) -> u16 {
    let parsed = vesuvite_shader::Container::parse(container).expect("corpus container");
    let part = [vesuvite_shader::FourCC(*b"DXIL"), vesuvite_shader::FourCC::ILDB].into_iter().find_map(|cc| parsed.part(cc)).expect("a DXIL part");
    u16::from_le_bytes([part.data[2], part.data[3]])
}

fn say(line: &str) {
    let mut out = std::io::stdout().lock();
    writeln!(out, "\n{line}").and_then(|()| out.flush()).expect("the parent reads this pipe");
}

fn child(list: &str) {
    let backend = title_backend();
    for path in std::fs::read_to_string(list).expect("module list").lines() {
        say(&format!("GATE_START {path}"));
        match compile(&backend, Path::new(path)) {
            Ok(()) => say(&format!("GATE_OK {path}")),
            Err(e) => say(&format!("GATE_FAIL {path}\t{}", e.replace('\n', " "))),
        }
    }
    say("GATE_END");
}

/// Compiles `todo` in child processes, starting a new one after each module that kills its child.
fn run_shard(shard: usize, mut todo: Vec<PathBuf>, bad: &Mutex<Vec<String>>) -> usize {
    let list = std::env::temp_dir().join(format!("vesuvite-stage-gate-{}-{shard}.txt", std::process::id()));
    let mut ok = 0;
    if todo.is_empty() {
        return 0;
    }
    while !todo.is_empty() {
        let text: Vec<String> = todo.iter().map(|p| p.display().to_string()).collect();
        std::fs::write(&list, text.join("\n")).expect("write module list");
        let mut proc = Command::new(std::env::current_exe().expect("own path"))
            .args(["--ignored", "--exact", TEST_NAME, "--nocapture"])
            .env(ENV_LIST, &list)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn child");
        let (mut done, mut open, mut ended) = (0, None, false);
        for line in BufReader::new(proc.stdout.take().expect("piped stdout")).lines().map_while(Result::ok) {
            if let Some(p) = line.strip_prefix("GATE_START ") {
                open = Some(p.to_owned());
            } else if line.starts_with("GATE_OK ") {
                (ok, done, open) = (ok + 1, done + 1, None);
            } else if let Some(p) = line.strip_prefix("GATE_FAIL ") {
                bad.lock().unwrap().push(format!("FAILED {p}"));
                (done, open) = (done + 1, None);
            } else if line == "GATE_END" {
                ended = true;
            }
        }
        let status = proc.wait().expect("wait for child");
        if ended && done == todo.len() {
            assert!(status.success(), "a child compiled every module and then died ({status})");
            break;
        }
        let Some(p) = open else { panic!("a child ended outside a compile ({status}) after {done} of {} modules", todo.len()) };
        bad.lock().unwrap().push(format!("CRASHED ({status}) {p}"));
        todo.drain(..=done);
    }
    std::fs::remove_file(&list).expect("remove module list");
    ok
}

#[test]
#[ignore = "needs the GPU driver; set VSV_STAGE_GATE_DIR to a folder of .spv modules"]
fn every_stage_module_compiles() {
    if let Ok(list) = std::env::var(ENV_LIST) {
        return child(&list);
    }
    let dir = std::env::var(ENV_DIR).unwrap_or_else(|_| panic!("{ENV_DIR} is unset"));
    let jobs = std::env::var(ENV_JOBS).map_or(4, |v| v.parse::<usize>().expect("VSV_STAGE_GATE_JOBS is a number").max(1));
    let refused = std::env::var_os(ENV_CORPUS).map_or_else(Vec::new, |corpus| translate_corpus(Path::new(&corpus), Path::new(&dir), jobs));
    if let Some(why) = other_interface(Path::new(&dir)) {
        panic!("{why}");
    }
    let mut modules: Vec<PathBuf> =
        std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{dir}: {e}")).map(|e| e.expect("entry").path()).filter(|p| p.extension().is_some_and(|x| x == "spv")).collect();
    modules.sort();
    assert!(!modules.is_empty(), "{dir} holds no .spv module");
    let bad = Mutex::new(Vec::new());
    let ok: usize = std::thread::scope(|s| {
        let shards: Vec<_> = (0..jobs)
            .map(|k| (k, modules.iter().skip(k).step_by(jobs).cloned().collect::<Vec<_>>()))
            .map(|(k, todo)| s.spawn({ let bad = &bad; move || run_shard(k, todo, bad) }))
            .collect();
        shards.into_iter().map(|h| h.join().expect("shard")).sum()
    });
    let mut bad = bad.into_inner().unwrap();
    bad.sort();
    for b in &bad {
        println!("STAGE_GATE {b}");
    }
    println!("STAGE_GATE compiled={ok} bad={} total={}", bad.len(), modules.len());
    assert_eq!(ok + bad.len(), modules.len(), "every module has a verdict");
    assert!(refused.is_empty(), "not translated, so not compiled: {refused:#?}");
    assert!(bad.is_empty(), "{} of {} modules did not compile", bad.len(), modules.len());
}

#[test]
fn the_stage_comes_from_the_entry_point_and_unknown_modules_are_refused() {
    let module = |model: u32| [SPIRV_MAGIC, 0x0001_0600, 0, 1, 0, 2 << 16 | 17, 1, 4 << 16 | OP_ENTRY_POINT, model, 1, 0].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    assert!(matches!(stage_of(&module(5365)), Ok(ShaderStage::Mesh)));
    assert!(matches!(stage_of(&module(5)), Ok(ShaderStage::Compute)));
    assert!(matches!(stage_of(&module(0)), Ok(ShaderStage::Vertex)));
    assert!(matches!(stage_of(&module(4)), Ok(ShaderStage::Pixel)));
    assert!(stage_of(&module(3)).is_err(), "a geometry shader has no gate");
    assert!(stage_of(b"DXBC").is_err());
}

#[test]
fn a_folder_of_another_interface_is_refused() {
    let dir = std::env::temp_dir().join(format!("vesuvite-stage-gate-interface-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("folder");
    let unmarked = other_interface(&dir);
    let marked = |text: &str| {
        std::fs::write(dir.join(INTERFACE_FILE), text).expect("mark");
        other_interface(&dir)
    };
    let (other, own) = (marked("00"), marked(&interface_mark()));
    std::fs::remove_dir_all(&dir).expect("remove the folder");
    assert!(unmarked.is_some_and(|why| why.contains("does not say its interface")));
    assert!(other.is_some_and(|why| why.contains("was made for the interface 00")));
    assert_eq!(own, None);
}
