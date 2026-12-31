#[path = "../shader_math_oracle/asm.rs"]
pub mod asm;
#[allow(dead_code)]
#[path = "../shader_math_oracle/container.rs"]
pub mod container;
#[allow(dead_code)]
#[path = "../shader_math_oracle/corpus_diff.rs"]
pub mod corpus_diff;
#[allow(dead_code)]
#[path = "../shader_math_oracle/gpu.rs"]
pub mod gpu;
#[allow(dead_code)]
#[path = "../shader_math_oracle/kernels.rs"]
pub mod kernels;
#[allow(dead_code)]
#[path = "../shader_math_oracle/oracle.rs"]
pub mod oracle;
#[allow(dead_code)]
#[path = "../shader_math_oracle/ref_eval.rs"]
pub mod ref_eval;

use corpus_diff::{Corpus, corpus_path, parse_corpus};
use vesuvite_shader::VerifiedProvenance;
use vesuvite_shader::emit_spirv::{SpirvOptions, SpirvShader};

pub const HEAP: oracle::HeapLimits = corpus_diff::Layout::TABLES.heap();

pub const REPEATS: usize = 8;

pub fn stable_output<T: Eq>(mut dispatch: impl FnMut() -> T) -> Option<T> {
    let first = dispatch();
    let mut stable = true;
    for _ in 1..REPEATS {
        stable &= dispatch() == first;
    }
    stable.then_some(first)
}

pub fn strict() -> bool {
    std::env::var("VSV_ORACLE_REQUIRE_CORPUS").as_deref() == Ok("1")
}

pub fn corpus() -> Option<Corpus> {
    let path = corpus_path();
    match std::fs::read(&path) {
        Ok(bytes) => Some(parse_corpus(bytes).expect("invalid shader corpus")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && !strict() => {
            eprintln!("skipping missing corpus {}", path.display());
            None
        }
        Err(e) => panic!("{}: {e}", path.display()),
    }
}

pub fn devices() -> Option<&'static gpu::Host> {
    let required = strict() || std::env::var("VSV_ORACLE_REQUIRE_DUAL_GPU").as_deref() == Ok("1");
    match std::panic::catch_unwind(gpu::host) {
        Ok(host) if !host.gpus.is_empty() => {
            let infos: Vec<_> = host
                .gpus
                .iter()
                .map(|g| g.lock().unwrap().info.clone())
                .collect();
            oracle::assert_dual_gpu_if_required(&infos.iter().collect::<Vec<_>>(), "corpus");
            Some(host)
        }
        Ok(host) => {
            assert!(!required, "no hardware device: {:?}", host.skipped);
            eprintln!("skipping Vulkan: {:?}", host.skipped);
            None
        }
        Err(e) if required => std::panic::resume_unwind(e),
        Err(_) => {
            eprintln!("skipping unavailable Vulkan host");
            None
        }
    }
}

pub fn spirv_options(caps: gpu::SpirvExtCaps, disable_opt: bool) -> SpirvOptions {
    SpirvOptions {
        disable_opt,
        ..caps.options()
    }
}

/// `spirv_options` with the host width pinned to `wave`, so v2 never inherits a device default that differs from the dispatch width.
pub fn wave_options(caps: gpu::SpirvExtCaps, disable_opt: bool, wave: u32) -> SpirvOptions {
    SpirvOptions {
        host_wave: Some(vesuvite_shader::v2::ir::Width::from_lanes(wave).expect("host wave is 32 or 64")),
        ..spirv_options(caps, disable_opt)
    }
}

/// Requires the translation to come from the selected compiler.
pub fn assert_selected(compiler: vesuvite_shader::CompilerProvenance, label: &str) {
    oracle::assert_console_v2(compiler, label);
    assert_eq!(compiler, oracle::selected_compiler(), "{label}: translated by the wrong compiler");
}

fn spirv_key(spirv: &[u32]) -> [u8; 32] {
    let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    *blake3::hash(&bytes).as_bytes()
}

fn provenance_cache() -> &'static std::sync::Mutex<std::collections::HashMap<[u8; 32], VerifiedProvenance>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<[u8; 32], VerifiedProvenance>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(Default::default)
}

pub fn record_provenance(spirv: &[u32], prov: &VerifiedProvenance) {
    provenance_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(spirv_key(spirv), prov.clone());
}

pub fn provenance_for(spirv: &[u32]) -> Option<VerifiedProvenance> {
    provenance_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&spirv_key(spirv))
        .cloned()
}

/// Translates at host width `wave`; a refusal is returned, never retried.
pub fn try_translate_with_provenance(
    bytes: &[u8],
    wave: u32,
    disable_opt: bool,
    caps: gpu::SpirvExtCaps,
) -> Result<(SpirvShader, VerifiedProvenance), String> {
    let opts = wave_options(caps, disable_opt, wave);
    let hash = corpus_diff::hash_of(bytes);
    let (selected, prov) = oracle::translate_selected_with_provenance_in(wave, Some(HEAP), bytes, &opts)
        .map_err(|e| oracle::select_error_string(&e))?;
    assert_selected(selected.compiler, &format!("{hash:016x} wave{wave}"));
    corpus_diff::verify_v2_provenance(&prov)
        .map_err(|e| format!("{hash:016x} wave{wave}: {e}"))?;
    let shader = selected.value.shader;
    oracle::spirv_val_strict(shader.spirv_bytes())
        .unwrap_or_else(|e| panic!("{hash:016x} wave{wave} disable_opt={disable_opt}: {e}"));
    record_provenance(&shader.spirv, &prov);
    Ok((shader, prov))
}

pub fn try_translate(
    bytes: &[u8],
    wave: u32,
    disable_opt: bool,
    caps: gpu::SpirvExtCaps,
) -> Result<SpirvShader, String> {
    try_translate_with_provenance(bytes, wave, disable_opt, caps).map(|(s, _)| s)
}

pub fn translate_with_provenance(
    bytes: &[u8],
    wave: u32,
    disable_opt: bool,
    caps: gpu::SpirvExtCaps,
) -> (SpirvShader, VerifiedProvenance) {
    try_translate_with_provenance(bytes, wave, disable_opt, caps).unwrap_or_else(|e| {
        panic!(
            "{:016x} wave{wave} disable_opt={disable_opt}: {e}",
            corpus_diff::hash_of(bytes)
        )
    })
}

pub fn translate(
    bytes: &[u8],
    wave: u32,
    disable_opt: bool,
    caps: gpu::SpirvExtCaps,
) -> SpirvShader {
    try_translate(bytes, wave, disable_opt, caps).unwrap_or_else(|e| {
        panic!(
            "{:016x} wave{wave} disable_opt={disable_opt}: {e}",
            corpus_diff::hash_of(bytes)
        )
    })
}
