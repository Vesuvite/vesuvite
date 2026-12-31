//! Run with TEST_CORPUS=<path> cargo test --release -p vesuvite-shader --test v2_corpus -- --ignored --nocapture
#[path = "support/refusals.rs"]
mod refusals;

use vesuvite_shader::emit_spirv::{SpirvOptions, SubgroupPinStages};
use vesuvite_shader::v2::ir::Width;
use vesuvite_shader::{CompilerProvenance, ShaderInterface, Validation, translate_selected_with};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn options(width: Width) -> SpirvOptions {
    let pins = match width {
        Width::W32 => SubgroupPinStages::ALL,
        Width::W64 => SubgroupPinStages::RADV_DEFAULT,
    };
    SpirvOptions {
        compiler: CompilerProvenance::V2,
        host_wave: Some(width),
        interface: Some(ShaderInterface::Records { k_high: 0 }),
        heap_image_dims: true,
        maximal_reconvergence: true,
        quad_control: true,
        compute_derivative_group_quads: true,
        compute_derivative_group_linear: true,
        pinnable_subgroup_stages: Some(pins),
        pin32_stages: Some(pins),
        pin64_stages: Some(if width == Width::W64 {
            pins
        } else {
            SubgroupPinStages::NONE
        }),
        ..Default::default()
    }
}

/// Whether `words` decorates anything with `decoration`.
fn decorates(words: &[u32], decoration: u32) -> bool {
    let mut at = 5;
    while at < words.len() {
        if words[at] as u16 == 71 && words[at + 2] == decoration {
            return true;
        }
        at += ((words[at] >> 16) as usize).max(1);
    }
    false
}

/// Costly pixel shaders of the title: which still wait on a per-lane descriptor.
#[test]
#[ignore = "requires a local VICPSHD1 corpus"]
fn pixel_materials_are_uniform_where_the_console_code_allows() {
    const NON_UNIFORM: u32 = 5300;
    let cases = [
        // Foliage and world materials: every texture hangs off a root constant.
        ("6539386abadf88c7", false),
        ("7bdefdfde461f6e3", false),
        // Layers in a loop the draw bounds, beside tables a flat attribute picks.
        ("398971d1222d8f95", true),
        ("59b1ba494f18c894", true),
        // Tiled lighting: a light list per tile, walked lane by lane.
        ("a9a0b814cd938ec0", true),
        // Terrain.
        ("d9fcb8a4425fc59b", false),
    ];
    let bytes = std::fs::read(std::env::var_os("TEST_CORPUS").expect("set TEST_CORPUS")).unwrap();
    let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("corpus magic");
    let opts = SpirvOptions { float_contract: vesuvite_shader::FloatContract::NvObservation, ..options(Width::W32) };
    let mut seen = 0;
    while !rest.is_empty() {
        let len = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
        let (container, tail) = rest[4..].split_at(len);
        rest = tail;
        let title = blake3::hash(container).to_hex()[..16].to_string();
        let Some(&(_, per_lane)) = cases.iter().find(|c| c.0 == title) else { continue };
        let made = translate_selected_with(container, &opts, Validation::Required).unwrap();
        assert_eq!(decorates(&made.translated.shader.spirv, NON_UNIFORM), per_lane, "{title}");
        seen += 1;
    }
    assert_eq!(seen, cases.len());
}

#[test]
#[ignore = "requires a local VICPSHD1 corpus and an optimized build"]
fn profile_07() {
    let bytes = std::fs::read(std::env::var_os("TEST_CORPUS").expect("set TEST_CORPUS")).unwrap();
    let mut rest = bytes.strip_prefix(b"VICPSHD1").expect("corpus magic");
    let ids = refusals::asked_ids();
    let count = if ids.is_empty() { refusals::known_count(&bytes, false) } else { Some(ids.len()) };
    let mut shaders = Vec::new();
    while !rest.is_empty() {
        let len = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
        let (container, tail) = rest[4..].split_at(len);
        let title = blake3::hash(container).to_hex()[..16].to_string();
        if ids.is_empty() || ids.contains(&title) {
            shaders.push((title, container));
        }
        rest = tail;
    }
    assert!(!shaders.is_empty());
    for width in [Width::W64, Width::W32] {
        let opts = options(width);
        let next = AtomicUsize::new(0);
        let rows = Mutex::new(Vec::new());
        let worker = || {
            while let Some((title, container)) = shaders.get(next.fetch_add(1, Ordering::Relaxed)) {
                let start = Instant::now();
                let result = translate_selected_with(container, &opts, Validation::Required);
                let micros = start.elapsed().as_micros();
                rows.lock().unwrap().push((title.clone(), result.as_ref().err().map(ToString::to_string)));
                let (digest, count) = match result {
                    Ok(selected) => {
                        let words = selected.translated.shader.spirv;
                        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                        (blake3::hash(&bytes).to_string(), words.len())
                    }
                    Err(e) => (format!("refused:{e}"), 0),
                };
                println!("{}\t{title}\t{digest}\t{count}\t{micros}", width.lanes());
            }
        };
        std::thread::scope(|scope| {
            for _ in 0..8 {
                std::thread::Builder::new()
                    .stack_size(256 << 20)
                    .spawn_scoped(scope, worker)
                    .unwrap();
            }
        });
        refusals::check(&format!("profile 07, {} lanes", width.lanes()), count, &rows.into_inner().unwrap()).unwrap();
    }
}

#[test]
fn a_program_that_is_missing_or_refused_anew_is_told() {
    let known = || ("002e93a6cc2aa355".to_string(), Some("refused in Wave at 0x1: records: memory at an address read from data".to_string()));
    let fine = || ("6539386abadf88c7".to_string(), None);
    assert_eq!(refusals::check("as before", Some(2), &[known(), fine()]), Ok(()));
    assert!(refusals::check("one less", Some(2), &[known()]).is_err());
    assert!(refusals::check("refused anew", Some(1), &[(fine().0, known().1)]).is_err());
    assert!(refusals::check("another reason", Some(1), &[(known().0, Some("another".into()))]).is_err());
}
