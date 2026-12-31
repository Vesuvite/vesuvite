//! Run with TEST_CORPUS=<path> cargo test --profile gpu-test -p vesuvite-shader --test v2_depth_modes -- --ignored --nocapture
#[path = "support/refusals.rs"]
mod refusals;

use vesuvite_shader::emit_spirv::{SpirvOptions, SubgroupPinStages};
use vesuvite_shader::native::StageIo;
use vesuvite_shader::v2::contracts::scan_entry_modes;
use vesuvite_shader::v2::ir::Width;
use vesuvite_shader::{CompilerProvenance, Container, DbShaderControl, DepthMode, DepthPlan, FourCC, HwStage, ShaderInterface, Validation, translate_selected_with};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The distinct pixel containers of a VICPSHD1 corpus with their `DB_SHADER_CONTROL`, and how many there should be: each of `ids`, or without any all of a corpus somebody counted.
fn pixel_programs(bytes: &[u8], ids: &[String]) -> (Vec<(Vec<u8>, u32)>, Option<usize>) {
    let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("corpus magic");
    let count = if ids.is_empty() { refusals::known_count(bytes, true) } else { Some(ids.len()) };
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    while !rest.is_empty() {
        let len = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
        let (container, tail) = rest[4..].split_at(len);
        rest = tail;
        if !seen.insert(container) || !(ids.is_empty() || ids.contains(&blake3::hash(container).to_hex()[..16].to_string())) {
            continue;
        }
        let parsed = Container::parse(container).unwrap();
        let Some(part) = parsed.part(FourCC::DXIL) else { continue };
        let words = vesuvite_shader::native_programs(part.data).unwrap_or_default().into_iter().find_map(|p| match p.io {
            StageIo::Ps { db_shader_control, .. } => Some(db_shader_control),
            _ => None,
        });
        out.extend(words.map(|w| (container.to_vec(), w)));
    }
    (out, count)
}

/// The depth kind the pixel signature names; the register must agree with it.
fn signature_mode(outputs: &[vesuvite_shader::emit_spirv::IoSemantic]) -> Option<DepthMode> {
    outputs.iter().find_map(|r| match r.name.to_ascii_lowercase().as_str() {
        "sv_depth" => Some(DepthMode::Late),
        "sv_depthlessequal" => Some(DepthMode::Less),
        "sv_depthgreaterequal" => Some(DepthMode::Greater),
        _ => None,
    })
}

/// Image writes, atomics and stores through addresses.
fn writes_memory(words: &[u32]) -> bool {
    let mut rest = &words[5..];
    while let Some(&head) = rest.first() {
        let n = (head >> 16) as usize;
        match head as u16 {
            99 | 227..=242 => return true,
            62 if n > 3 && rest[3] & 2 != 0 => return true,
            _ => rest = &rest[n..],
        }
    }
    false
}

/// Every pixel program declares exactly its planned mode, with and without the quad mask, and passes spirv-val.
/// `TEST_DEPTH_EXPORT=<dir>` keeps the modules that declare one.
#[test]
#[ignore = "requires a local VICPSHD1 corpus and an optimized build"]
fn every_pixel_program_declares_its_console_depth_state() {
    let export = std::env::var_os("TEST_DEPTH_EXPORT").map(std::path::PathBuf::from);
    let bytes = std::fs::read(std::env::var_os("TEST_CORPUS").expect("set TEST_CORPUS")).unwrap();
    let (programs, count) = pixel_programs(&bytes, &refusals::asked_ids());
    assert!(!programs.is_empty());
    let next = AtomicUsize::new(0);
    let census = Mutex::new(BTreeMap::<(bool, u32, String), usize>::new());
    let failures = Mutex::new(Vec::new());
    let refused = [false, true].map(|_| Mutex::new(Vec::new()));
    let worker = || {
        while let Some((container, word)) = programs.get(next.fetch_add(1, Ordering::Relaxed)) {
            let title = blake3::hash(container).to_hex()[..16].to_string();
            for quad_mask in [false, true] {
                let pins = SubgroupPinStages::ALL;
                let opts = SpirvOptions {
                    compiler: CompilerProvenance::V2,
                    host_wave: Some(Width::W32),
                    interface: Some(ShaderInterface::Records { k_high: 0 }),
                    heap_image_dims: true,
                    maximal_reconvergence: true,
                    quad_control: true,
                    pinnable_subgroup_stages: Some(pins),
                    pin32_stages: Some(pins),
                    pin64_stages: Some(SubgroupPinStages::NONE),
                    quad_mask,
                    ..Default::default()
                };
                let plan = DepthPlan::of(HwStage::Ps, DbShaderControl(*word), quad_mask);
                let result = translate_selected_with(container, &opts, Validation::Required);
                refused[usize::from(quad_mask)].lock().unwrap().push((title.clone(), result.as_ref().err().map(ToString::to_string)));
                let row = match result {
                    Ok(selected) => {
                        let words = &selected.translated.shader.spirv;
                        let modes = scan_entry_modes(words).unwrap();
                        let identity = selected.translation_identity.as_ref().unwrap();
                        if modes.depth != plan.mode() || identity.execution.depth != plan {
                            failures.lock().unwrap().push(format!("{title} {word:#x} quad={quad_mask}: {:?} instead of {plan:?}", modes.depth));
                        }
                        let signature = signature_mode(&selected.translated.shader.output_semantics);
                        let exports = word & 1 != 0;
                        if exports != modes.depth_replacing || (exports && signature.is_some_and(|m| m != plan.mode() && plan.undeclared().is_none())) {
                            failures.lock().unwrap().push(format!("{title} {word:#x} quad={quad_mask}: export={} signature={:?}", modes.depth_replacing, signature));
                        }
                        if let Some(dir) = export.as_ref().filter(|_| !quad_mask && plan.mode() != DepthMode::Late) {
                            std::fs::write(dir.join(format!("{title}.spv")), words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                        }
                        format!("{:?} undeclared={:?} signature={signature:?} writes={}", plan.mode(), plan.undeclared(), writes_memory(words))
                    }
                    Err(e) => format!("refused {e}"),
                };
                *census.lock().unwrap().entry((quad_mask, *word, row)).or_default() += 1;
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..8 {
            std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(scope, worker).unwrap();
        }
    });
    println!("{} pixel programs", programs.len());
    for ((quad, word, row), n) in census.lock().unwrap().iter() {
        println!("quad={quad}\t{word:#06x}\t{n}\t{row}");
    }
    for (rows, name) in refused.into_iter().zip(["pixel programs", "pixel programs with the quad mask"]) {
        refusals::check(name, count, &rows.into_inner().unwrap()).unwrap();
    }
    let failures = failures.into_inner().unwrap();
    assert!(failures.is_empty(), "{} disagree:\n{}", failures.len(), failures[..failures.len().min(40)].join("\n"));
}

#[test]
fn a_program_asked_for_and_not_there_is_told() {
    let (programs, count) = pixel_programs(b"VICPSHD1", &["6539386abadf88c7".to_string()]);
    assert_eq!((programs.len(), count), (0, Some(1)));
    assert!(refusals::check("one missing", count, &[]).is_err());
}
