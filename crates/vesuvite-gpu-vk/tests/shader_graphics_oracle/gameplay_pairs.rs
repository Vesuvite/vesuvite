//! The live mesh + pixel and vertex + pixel draws of the 00067719 playtest (`vesuvite-game-1797156981.log`, VSV_CARD_TIMES, heaviest first), drawn as real paired pipelines through the dual-GPU graphics oracle: the translated first stage feeds the translated pixel stage, linked as the host links them, into the pixel stage's own color targets, the sampler heap backed. Every pair is judged across RTX wave32, RADV wave64 and RADV wave32; a pair whose draw writes a color target for some fixture seed is verified, and a strict run needs `MIN_VERIFIED_PAIRS` of them.

use super::*;
use crate::judge::ledger::{OracleLedger, SkipReason, StageBucket};
use vesuvite_shader::emit_spirv::link_stage_io;

pub const GAMEPLAY_PAIRS: [(u64, u64); 50] = [
    (0xa6a6702e5c2a8ba9, 0x43fc2af1f70920f1),
    (0xdf4b2c7798c14c90, 0xd9fcb8a4425fc59b),
    (0x244ca58c13650317, 0x73644c6a0b7b5b35),
    (0xadc5c689b0552cc2, 0x64ea0f3428db6a24),
    (0xfd08d25a8c755b78, 0x11f05e25425baf60),
    (0xd27a28b2a81e6227, 0x939cfeb940ab3530),
    (0x244ca58c13650317, 0x97175c2c1a214a2f),
    (0xf0c7efd2aceb2aaa, 0x7d85c9cab3c80721),
    (0xf4fa58d124fdc362, 0x01444918b01f75f2),
    (0xc89489afd89ee7f0, 0x59b1ba494f18c894),
    (0x89a622617919c92a, 0x6539386abadf88c7),
    (0xf841ad74ec6e7367, 0x6695d7f5e3f6d351),
    (0xff2afa5e9a460ff0, 0x3084ebdc38f9b9ec),
    (0x903776ba469c8bac, 0x47ec43235084505f),
    (0x5bd95fdec765c0d6, 0x398971d1222d8f95),
    (0xc3ba22ec6fc5dd4a, 0xf23ac5187c49056a),
    (0xfd08d25a8c755b78, 0x2af15279e972b948),
    (0x093c64546c55554e, 0x818a9a0ec6a53abb),
    (0x9d81dbdaa685de5f, 0xd48516f283cc78d9),
    (0x3b408d7e675fddc5, 0xc5d4ff74b695d1f2),
    (0x1ac06b126e55082b, 0xd91190df1426cc9c),
    (0x3a087a87f2a2ad3c, 0x89069e131eabee03),
    (0xfe660f2d6d57de76, 0xb0e293b1b8fa5a77),
    (0x18bbb989c875c8fb, 0x2af15279e972b948),
    (0xba8d52f4ea1a1bac, 0xb37565055f2f7d3b),
    (0xb9ed861b05394e93, 0xf7e1d1eb6ccd3923),
    (0xb7a81f5b96f4ca93, 0x43e24028d4a1faef),
    (0x18bbb989c875c8fb, 0x11f05e25425baf60),
    (0x380b405ddff5e093, 0x6b243b1af419b934),
    (0xadb3ace598f95ee2, 0x84fa3f0e36ec63f4),
    (0xbad29c92addfa881, 0x26319e68357cef57),
    (0xda22b2adfd4f76d3, 0xd4f7cbbbf181e452),
    (0x090efc0cef5eb988, 0x823fea5847ec6d4d),
    (0xf1c62d49965f1c8b, 0x3a04b4c364e17249),
    (0x1fa95eef5c15717d, 0xd4a26c61d22bc186),
    (0xbb8e58b3ddd93bfd, 0x0f4693d56bb63abc),
    (0xba9865c71b8d1947, 0xa6e15c9b7799fbf5),
    (0x1c451759513efb4c, 0x64d9a8c65c927eaf),
    (0x755e7d4e4c137918, 0x7f44975302e32c80),
    (0xf698acc9d4fa6bba, 0x9a326171ff144fc9),
    (0x8321022826281144, 0x659fd97066bea4fc),
    (0x93b71ecaee341239, 0x41a3abc010f0e04d),
    (0x60f9746372f4ad2d, 0xdb07933e964ee6d6),
    (0x29f7805ffefc2e63, 0x4b3d2c8f7a15e7a1),
    (0x31c6eff3a81e08d9, 0x59896277ae8f8dac),
    (0x945ebe8ac96f3b06, 0x18667fd598832386),
    (0x0a2ea81ca59d6510, 0x19acd330dacc8f32),
    (0x8c8f0165ddd5199d, 0x4cde906781d9b043),
    (0x0a2ea81ca59d6510, 0x4b3d2c8f7a15e7a1),
    (0xd4111a6e6ea49d91, 0xc0a7fe77b1862e10),
];

/// The heaviest live vertex + pixel draws of the same log; a vertex stage without vertex inputs (a fullscreen pass) places its own primitives.
pub const GAMEPLAY_VERTEX_PAIRS: [(u64, u64); 30] = [
    (0x261e81368a8b7838, 0x9cffa7bb2f7674a4),
    (0x25ebc92075b62822, 0x48e74d16cbfa45e3),
    (0x4e35b816f2f91d68, 0x659fe9cae59dbd88),
    (0x72c739b61097456d, 0x6118bc6caf96212f),
    (0x1df91ec81a678fd0, 0x2d0cace65bc05bb2),
    (0x25ebc92075b62822, 0x21e71a8255a23fba),
    (0x0602c2384acbb3b2, 0xa78d088fa55aa495),
    (0xb3ba0ef9ee352720, 0x7115e46a79c78f98),
    (0x5d81780e36bf1a03, 0x3d47668f90fc7155),
    (0x25ebc92075b62822, 0xa944b2f732760372),
    (0x25ebc92075b62822, 0x01999631eaafe981),
    (0x7affbd5bbaa830f3, 0x6318f669e4f17d65),
    (0xdea09b0bb4ee04b3, 0x87e1b24c2ba5f304),
    (0xf7f331c8c5b3a0d8, 0x3bfe730f7e24ee1a),
    (0xdfafaf385b2f94e8, 0x06295fb1d1aefb78),
    (0xd166c341988178de, 0xe370f602fa0db9b2),
    (0x58d926085fca4999, 0xedc1cad8ffb79bc9),
    (0x24abbd85477b8da6, 0x4536a8bd77616602),
    (0x25ebc92075b62822, 0xe3bcc5316b65b7b0),
    (0xe38865315b050ed9, 0x62306a1922b106e8),
    (0xbbc8a9d9207f6dcf, 0x82ba5eae46a856a4),
    (0x022926508d7aa8ba, 0xc3f65a5eb6b8cbb3),
    (0x5d627391703fcb4c, 0x4a399c417a239bc8),
    (0x25ebc92075b62822, 0xe5a6ec7657990b89),
    (0x80cb958cde505e15, 0xf9bf13c6c099ccec),
    (0xedf57b4b2a271c0b, 0x8751a6c86d96574a),
    (0x25ebc92075b62822, 0x1702071f810bed34),
    (0x25ebc92075b62822, 0xa9a0b814cd938ec0),
    (0x25ebc92075b62822, 0x78a7a69c077ecfdc),
    (0x25ebc92075b62822, 0xe719b4c6e4da60b5),
];

/// Pairs a strict run (`VSV_ORACLE_REQUIRE_DUAL_GPU=1`) needs drawn and verified: a non-clear color target, every mode agreeing.
const MIN_VERIFIED_PAIRS: usize = 2;
/// Fixture seeds searched per pair for one whose draw puts a primitive on screen.
const PAIR_SEEDS: u64 = 8;

struct PairModules {
    first: [SpirvShader; 2],
    first_provenances: [vesuvite_shader::VerifiedProvenance; 2],
    pixel: [SpirvShader; 2],
    pixel_provenances: [vesuvite_shader::VerifiedProvenance; 2],
    linked: [Vec<u32>; 2],
    tap: capture::Layout,
    resources: Vec<vesuvite_shader::UsedResource>,
    colors: usize,
    depth: bool,
}

#[derive(Clone)]
struct StageEntry {
    resources: Vec<vesuvite_shader::UsedResource>,
    modules: [SpirvShader; 2],
    provenances: [vesuvite_shader::VerifiedProvenance; 2],
    admission: Admission,
}

type StageResult = Result<StageEntry, PrepError>;

struct StageCache {
    caps: SpirvExtCaps,
    pins: [WavePins; 2],
    stages: BTreeMap<u64, StageResult>,
}

impl StageCache {
    fn new(caps: SpirvExtCaps, pins: [WavePins; 2]) -> Self {
        Self { caps, pins, stages: BTreeMap::new() }
    }
}

fn cached_stage(c: &Corpus, cache: &mut StageCache, hash: u64) -> StageResult {
    if let Some(res) = cache.stages.get(&hash) {
        return res.clone();
    }
    let res = (|| {
        let r = c
            .find(hash)
            .ok_or_else(|| PrepError::failed(format!("{hash:016x} is not in the corpus")))?;
        let bytes = c.bytes(&r);
        let p = corpus::native(bytes)
            .ok_or_else(|| PrepError::failed(format!("{hash:016x}: no native program")))?;
        let (modules, provenances) = translate_pair(hash, bytes, p.stage, cache.caps, cache.pins)?;
        let admission = admit_waves(&modules, p.stage, true);
        Ok(StageEntry {
            resources: p.resources().copied().collect(),
            modules,
            provenances,
            admission,
        })
    })();
    cache.stages.insert(hash, res.clone());
    res
}

pub fn quota_shortfalls(verified: &[(u64, u64, HwStage)]) -> Vec<String> {
    let mut short = Vec::new();
    if verified.len() < MIN_VERIFIED_PAIRS {
        short.push(format!(
            "only {} live pairs verified (a strict run needs {MIN_VERIFIED_PAIRS})",
            verified.len()
        ));
    }
    if !verified.iter().any(|v| v.2 == HwStage::Ms) {
        short.push("no live mesh + pixel pair verified".into());
    }
    if !verified.iter().any(|v| v.2 == HwStage::Vs) {
        short.push("no live vertex + pixel pair verified".into());
    }
    let (m, p) = GAMEPLAY_PAIRS[0];
    if !verified.iter().any(|v| (v.0, v.1) == (m, p)) {
        short.push(format!(
            "the heaviest playtest pair mesh {m:016x} + pixel {p:016x} was not verified"
        ));
    }
    short
}

pub fn producer_outputs(first: &SpirvShader) -> Vec<vesuvite_shader::emit_spirv::IoSemantic> {
    first
        .output_semantics
        .iter()
        .chain(&first.prim_output_semantics)
        .cloned()
        .collect()
}

fn pair_modules_from_stages(
    first_res: StageResult,
    pixel_res: StageResult,
) -> Result<PairModules, PrepError> {
    let (first_entry, pixel_entry) = match (first_res, pixel_res) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(PrepError::Failed(e1)), Err(PrepError::Failed(e2))) => {
            return Err(PrepError::failed(format!("first: {e1}; pixel: {e2}")));
        }
        (Err(e @ PrepError::Failed(_)), _) | (_, Err(e @ PrepError::Failed(_))) => return Err(e),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    let mut admission = first_entry.admission;
    admission.merge(pixel_entry.admission);
    let (first_res, mut first, first_provenances) = (first_entry.resources, first_entry.modules, first_entry.provenances);
    let (pixel_res, pixel, pixel_provenances) = (pixel_entry.resources, pixel_entry.modules, pixel_entry.provenances);
    if !matches!(first[0].stage, HwStage::Ms | HwStage::Vs) || pixel[0].stage != HwStage::Ps {
        return Err(PrepError::failed(format!(
            "not a mesh/vertex + pixel pair: {:?} + {:?}",
            first[0].stage, pixel[0].stage
        )));
    }
    if !stage_interface_matches(&first[0], &first[1]) {
        return Err(PrepError::failed(
            "first-stage wave modes disagree on graphics interface",
        ));
    }
    if !stage_interface_matches(&pixel[0], &pixel[1]) {
        return Err(PrepError::failed(
            "pixel-stage wave modes disagree on graphics interface",
        ));
    }
    let link = |w: usize| -> Result<Vec<u32>, String> {
        let produced = producer_outputs(&first[w]);
        let linked = link_stage_io(
            &first[w].spirv,
            &produced,
            &pixel[w].spirv,
            &pixel[w].input_semantics,
        )
        .map_err(|e| format!("link_stage_io: {e:?}"))?
        .unwrap_or_else(|| pixel[w].spirv.clone());
        let bytes: Vec<u8> = linked.iter().flat_map(|w| w.to_le_bytes()).collect();
        oracle::spirv_val_strict(&bytes).map_err(|e| format!("linked pixel module: {e}"))?;
        Ok(linked)
    };
    let linked = match (link(0), link(1)) {
        (Ok(l32), Ok(l64)) => [l32, l64],
        (Err(e32), Ok(_)) => return Err(PrepError::failed(format!("wave32 {e32}"))),
        (Ok(_), Err(e64)) => return Err(PrepError::failed(format!("wave64 {e64}"))),
        (Err(e32), Err(e64)) => {
            return Err(PrepError::failed(format!("wave32 {e32}; wave64 {e64}")));
        }
    };
    let tap = mirror_stage_pair(&mut first)?;
    let colors = pixel[0]
        .output_semantics
        .iter()
        .filter(|x| x.kind == 16)
        .map(|x| x.location as usize + 1)
        .max()
        .unwrap_or(0);
    let depth = pixel[0]
        .output_semantics
        .iter()
        .any(|x| matches!(x.kind, 17..=19));
    let pair = PairModules {
        first,
        first_provenances,
        pixel,
        pixel_provenances,
        linked,
        tap,
        resources: first_res.into_iter().chain(pixel_res).collect(),
        colors,
        depth,
    };
    if !admission.exclusions.is_empty() {
        admission.absorb(pair_fixture(&pair, 1));
    }
    admission.into_result().map(|()| pair)
}

fn pair_modules(
    c: &Corpus,
    cache: &mut StageCache,
    first_hash: u64,
    pixel_hash: u64,
) -> Result<PairModules, PrepError> {
    let first_res = cached_stage(c, cache, first_hash);
    let pixel_res = cached_stage(c, cache, pixel_hash);
    pair_modules_from_stages(first_res, pixel_res)
}

fn pair_modules_from_cache(
    cache: &StageCache,
    first_hash: u64,
    pixel_hash: u64,
) -> Result<PairModules, PrepError> {
    let first_res = cache
        .stages
        .get(&first_hash)
        .cloned()
        .unwrap_or_else(|| Err(PrepError::failed(format!("{first_hash:016x} missing from stage cache"))));
    let pixel_res = cache
        .stages
        .get(&pixel_hash)
        .cloned()
        .unwrap_or_else(|| Err(PrepError::failed(format!("{pixel_hash:016x} missing from stage cache"))));
    pair_modules_from_stages(first_res, pixel_res)
}

fn prepare_stage_cache_parallel(c: &Corpus, hashes: &[u64], caps: SpirvExtCaps, pins: [WavePins; 2]) -> StageCache {
    struct RawStage<'a> {
        hash: u64,
        bytes: &'a [u8],
        stage: HwStage,
        resources: Vec<vesuvite_shader::UsedResource>,
    }

    let lookups: Vec<Result<RawStage<'_>, PrepError>> = crate::gpu::parallel_map(hashes, |_, &hash| {
        let r = c
            .find(hash)
            .ok_or_else(|| PrepError::failed(format!("{hash:016x} is not in the corpus")))?;
        let bytes = c.bytes(&r);
        let p = corpus::native(bytes)
            .ok_or_else(|| PrepError::failed(format!("{hash:016x}: no native program")))?;
        Ok(RawStage {
            hash,
            bytes,
            stage: p.stage,
            resources: p.resources().copied().collect(),
        })
    });
    let valid_idx: Vec<usize> = lookups
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.is_ok().then_some(i))
        .collect();
    let opts = caps.options();
    let dump_dir = std::env::var_os("VSV_ORACLE_DUMP");
    let raw_items: Vec<(u64, &[u8])> = valid_idx
        .iter()
        .map(|&idx| {
            let raw = lookups[idx].as_ref().unwrap();
            (raw.hash, raw.bytes)
        })
        .collect();
    let (w32, w64) = translate_stage_batch_parallel(&raw_items, &opts, pins, dump_dir.as_deref());
    let pending: Vec<(
        usize,
        std::sync::Mutex<Option<(Translated, Translated)>>,
    )> = valid_idx
        .into_iter()
        .zip(w32)
        .zip(w64)
        .map(|((idx, a), b)| (idx, std::sync::Mutex::new(Some((a, b)))))
        .collect();
    let validated: Vec<(u64, StageResult)> =
        crate::gpu::parallel_map(&pending, |_, (idx, pair_cell)| {
            let raw = lookups[*idx].as_ref().unwrap();
            let (t32, t64) = pair_cell.lock().unwrap().take().unwrap();
            let res = match (t32, t64) {
                (Ok((a, c32, p32)), Ok((b, c64, p64))) => {
                    if c32 != c64 || c32 != oracle::selected_compiler() {
                        Err(PrepError::failed(format!(
                            "compiler provenance mismatch: wave32={c32:?}, wave64={c64:?}, selected={:?}",
                            oracle::selected_compiler()
                        )))
                    } else {
                        validate_waves(a, b, raw.stage).map(|modules| StageEntry {
                            admission: admit_waves(&modules, raw.stage, true),
                            resources: raw.resources.clone(),
                            modules,
                            provenances: [p32, p64],
                        })
                    }
                }
                (Err(e32), Ok(_)) => Err(PrepError::failed(format!("wave32 translate: {e32}"))),
                (Ok(_), Err(e64)) => Err(PrepError::failed(format!("wave64 translate: {e64}"))),
                (Err(e32), Err(e64)) => Err(PrepError::failed(format!(
                    "wave32 translate: {e32}; wave64 translate: {e64}"
                ))),
            };
            (raw.hash, res)
        });
    let mut stages = BTreeMap::new();
    for (&hash, lookup) in hashes.iter().zip(&lookups) {
        if let Err(err) = lookup {
            stages.insert(hash, Err(err.clone()));
        }
    }
    for (hash, res) in validated {
        stages.insert(hash, res);
    }
    StageCache { caps, pins, stages }
}

struct PreparedPairWork {
    modules: PairModules,
    seed1: Result<(fixture::Fixture, Vec<Vec<bool>>), PrepError>,
}

/// Compiles every pair pipeline the serial seed-probe and judge loop will draw into each GPU's shared pipeline cache, in parallel and without queue or command-pool use.
fn prewarm_pair_pipelines(prepared: &[Option<Result<PreparedPairWork, PrepError>>], pair: &[Gpu; 2]) {
    let mut work = Vec::new();
    for p in prepared.iter().flatten().filter_map(|r| r.as_ref().ok()) {
        if let Ok((fixture, _)) = &p.seed1 {
            work.extend(MODES.map(|(gpu_idx, wave)| (&p.modules, fixture, gpu_idx, wave)));
        }
    }
    let warmed = crate::gpu::parallel_map(&work, |_, &(m, fixture, gpu_idx, wave)| {
        let w = usize::from(wave == 64);
        draw::prewarm_pair(&pair[gpu_idx], &m.first[w], &m.pixel[w], &m.linked[w], wave, fixture, &m.tap.baseline()).is_ok()
    });
    // A refused prewarm is not a verdict: the real draw rebuilds that pipeline and books its own error.
    eprintln!("gameplay pairs: prewarmed {} of {} pipelines in parallel", warmed.iter().filter(|&&ok| ok).count(), work.len());
}

fn pair_fixture(m: &PairModules, seed: u64) -> Result<(fixture::Fixture, Vec<Vec<bool>>), PrepError> {
    let fixture = fixture::build_fixture_with_provenance(
        &m.resources,
        &[
            (
                corpus::FixtureShader::V2(&m.first[0], &m.first_provenances[0]),
                corpus::FixtureShader::V2(&m.first[1], &m.first_provenances[1]),
            ),
            (
                corpus::FixtureShader::V2(&m.pixel[0], &m.pixel_provenances[0]),
                corpus::FixtureShader::V2(&m.pixel[1], &m.pixel_provenances[1]),
            ),
        ],
        seed,
    )?;
    let floats = pair_output_floats(&m.pixel[0], &fixture, &m.tap);
    if pair_output_floats(&m.pixel[1], &fixture, &m.tap) != floats {
        return Err(PrepError::failed(
            "wave modes disagree on output float typing",
        ));
    }
    Ok((fixture, floats))
}

struct SeedChoice {
    seed: u64,
    tap_summary: capture::StageTapSummary,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SeedProbeError {
    PreDraw(PrepError),
    RadvExecuted(String),
}

fn probe_pair_seeds<T, Fx, Dr>(
    radv_name: &str,
    target: Target,
    tap: &capture::Layout,
    seeds: u64,
    mut make_fixture: Fx,
    mut run_draw: Dr,
) -> Result<SeedChoice, SeedProbeError>
where
    Fx: FnMut(u64) -> Result<T, PrepError>,
    Dr: FnMut(u64, T) -> Result<draw::Batch, draw::DrawError>,
{
    let mut best_tap: Option<(usize, SeedChoice)> = None;
    let mut first_summary: Option<capture::StageTapSummary> = None;
    let mut radv_executed = false;
    for seed in 1..=seeds {
        let fx = make_fixture(seed).map_err(|e| {
            if radv_executed {
                SeedProbeError::RadvExecuted(format!("seed {seed} fixture failed: {e}"))
            } else {
                SeedProbeError::PreDraw(e)
            }
        })?;
        let batch = run_draw(seed, fx).map_err(|e| {
            let detail = format!("[{radv_name} w64 seed={seed}] draw failed: {e}");
            if radv_executed || e.submitted() {
                SeedProbeError::RadvExecuted(detail)
            } else {
                SeedProbeError::PreDraw(PrepError::failed(detail))
            }
        })?;
        radv_executed = true;
        let out = &batch.outputs[0];
        let summary = capture::parse_stage_tap(tap, &batch.baseline[0], &out[0]).map_err(|e| {
            SeedProbeError::RadvExecuted(format!(
                "malformed stage tap [{radv_name} w64 seed={seed}]: {e}"
            ))
        })?;
        if first_summary.is_none() {
            first_summary = Some(summary.clone());
        }
        if target.pixel_contributed(&batch.baseline, out) {
            return Ok(SeedChoice {
                seed,
                tap_summary: summary,
            });
        }
        if summary.has_varying_exports() {
            let score = summary.varying_words_written;
            if best_tap.as_ref().is_none_or(|(best, _)| score > *best) {
                best_tap = Some((
                    score,
                    SeedChoice {
                        seed,
                        tap_summary: summary,
                    },
                ));
            }
        }
    }
    if let Some((_, choice)) = best_tap {
        return Ok(choice);
    }
    Ok(SeedChoice {
        seed: 1,
        tap_summary: first_summary.unwrap_or_default(),
    })
}

fn select_pair_seed_with_cached(
    m: &PairModules,
    seed1: &Result<(fixture::Fixture, Vec<Vec<bool>>), PrepError>,
    radv: &Gpu,
    seeds: u64,
) -> Result<SeedChoice, SeedProbeError> {
    let target = Target::Pair {
        colors: m.colors,
        depth: m.depth,
    };
    let baseline = m.tap.baseline();
    probe_pair_seeds(
        &radv.id.name,
        target,
        &m.tap,
        seeds,
        |seed| {
            if seed == 1 {
                seed1.as_ref().map(|_| None).map_err(Clone::clone)
            } else {
                pair_fixture(m, seed).map(|(fx, _)| Some(fx))
            }
        },
        |_seed, owned_fx| {
            let fx = owned_fx
                .as_ref()
                .unwrap_or_else(|| &seed1.as_ref().expect("seed1 fixture").0);
            draw::run_pair(
                radv,
                &m.first[1],
                &m.pixel[1],
                &m.linked[1],
                64,
                fx,
                &baseline,
                1,
            )
        },
    )
}

fn record_seed_probe_error(
    ledger: &mut OracleLedger,
    bucket: StageBucket,
    label: &str,
    err: SeedProbeError,
) {
    match err {
        SeedProbeError::PreDraw(PrepError::Excluded { reason, detail }) => {
            eprintln!(
                "gameplay SKIP [{}] {label}: {} ({detail})",
                bucket.label(),
                reason.label()
            );
            ledger.record_skipped_all(bucket, reason);
        }
        SeedProbeError::PreDraw(PrepError::Failed(detail)) => {
            let msg = format!("seed probe setup failed: {detail}");
            eprintln!("gameplay FAIL [{}] {label}: {msg}", bucket.label());
            ledger.record_pre_draw_failed_all(bucket, label, msg);
        }
        SeedProbeError::RadvExecuted(detail) => {
            let msg = format!("seed probe failed: {detail}");
            eprintln!("gameplay FAIL [{}] {label}: {msg}", bucket.label());
            ledger.record_pre_draw_failed(
                0,
                bucket,
                label,
                format!("not executed (blocked by RADV seed-probe failure: {detail})"),
            );
            ledger.record_failed(1, bucket, label, msg);
        }
    }
}

fn execute_pair(
    m: &PairModules,
    fixture: &fixture::Fixture,
    floats: &[Vec<bool>],
    pair: &[Gpu; 2],
) -> Result<judge::JudgeOutcome, ExecFailure> {
    let required = judge::manifest(&pair[0].id, &pair[1].id);
    let baseline = m.tap.baseline();
    let runs = run_modes([&pair[0].id, &pair[1].id], [false, true], |gpu_idx, wave| {
        let w = usize::from(wave == 64);
        draw::run_pair(
            &pair[gpu_idx],
            &m.first[w],
            &m.pixel[w],
            &m.linked[w],
            wave,
            fixture,
            &baseline,
            REPEATS,
        )
    })?;
    let target = Target::Pair {
        colors: m.colors,
        depth: m.depth,
    };
    runs.judge_with_tap(&required, target, floats, Some(&m.tap))
        .map_err(|detail| ExecFailure {
            executed: [true, true],
            failed_gpu: None,
            detail,
        })
}

fn parse_pair_seeds(raw: Option<&str>) -> Result<u64, String> {
    let Some(raw) = raw else {
        return Ok(PAIR_SEEDS);
    };
    let n = raw
        .trim()
        .parse::<u64>()
        .map_err(|e| format!("invalid VSV_ORACLE_PAIR_SEEDS {raw:?}: {e}"))?;
    if n == 0 {
        return Err("VSV_ORACLE_PAIR_SEEDS must be at least 1".into());
    }
    Ok(n)
}

fn select_pairs(
    only_env: Option<&str>,
    ms_all: &[(u64, u64)],
    vs_all: &[(u64, u64)],
) -> Result<(Vec<(u64, u64)>, Vec<(u64, u64)>), String> {
    let Some(raw) = only_env else {
        if ms_all.is_empty() && vs_all.is_empty() {
            return Err("empty gameplay pair list".into());
        }
        return Ok((ms_all.to_vec(), vs_all.to_vec()));
    };
    let mut wanted = BTreeSet::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            return Err(format!(
                "VSV_ORACLE_PAIR_ONLY {raw:?} contains an empty hash entry"
            ));
        }
        let hash = u64::from_str_radix(trimmed, 16)
            .map_err(|e| format!("VSV_ORACLE_PAIR_ONLY {trimmed:?}: {e}"))?;
        wanted.insert(hash);
    }
    let ms_pairs: Vec<(u64, u64)> = ms_all
        .iter()
        .copied()
        .filter(|(m, _)| wanted.contains(m))
        .collect();
    let vs_pairs: Vec<(u64, u64)> = vs_all
        .iter()
        .copied()
        .filter(|(v, _)| wanted.contains(v))
        .collect();
    let matched: BTreeSet<u64> = ms_pairs
        .iter()
        .chain(&vs_pairs)
        .map(|&(first, _)| first)
        .collect();
    let missing: Vec<String> = wanted
        .iter()
        .filter(|h| !matched.contains(h))
        .map(|h| format!("{h:016x}"))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "VSV_ORACLE_PAIR_ONLY matched no pinned pairs for: {}",
            missing.join(", ")
        ));
    }
    if ms_pairs.is_empty() && vs_pairs.is_empty() {
        return Err(format!("VSV_ORACLE_PAIR_ONLY {raw:?} selected 0 pairs"));
    }
    Ok((ms_pairs, vs_pairs))
}

#[test]
fn gameplay_pairs_dual_gpu() {
    let strict = std::env::var("VSV_ORACLE_REQUIRE_DUAL_GPU").as_deref() == Ok("1");
    let seeds_env = std::env::var("VSV_ORACLE_PAIR_SEEDS").ok();
    let seeds = parse_pair_seeds(seeds_env.as_deref()).unwrap_or_else(|e| panic!("{e}"));
    let only_env = std::env::var("VSV_ORACLE_PAIR_ONLY").ok();
    assert!(
        !(strict && (only_env.is_some() || seeds < PAIR_SEEDS)),
        "a strict run judges every pinned pair with at least {PAIR_SEEDS} seeds"
    );
    let (ms_pairs, vs_pairs) =
        select_pairs(only_env.as_deref(), &GAMEPLAY_PAIRS, &GAMEPLAY_VERTEX_PAIRS)
            .unwrap_or_else(|e| panic!("{e}"));
    let Some(c) = load_corpus(&corpus::corpus_path(), strict)
        .unwrap_or_else(|e| panic!("gameplay pairs corpus: {e}"))
    else {
        eprintln!("gameplay pairs: corpus absent");
        return;
    };
    let probe = Probe::open();
    let pair = match probe
        .as_ref()
        .map_err(|e| e.to_string())
        .and_then(|p| p.pair().map_err(|e| e.to_string()))
    {
        Ok(pair) => pair,
        Err(e) if !strict => {
            eprintln!("gameplay pairs skipped, {e}");
            return;
        }
        Err(e) => panic!("gameplay pairs: {e}"),
    };
    let mut ledger = OracleLedger::new(vec![pair[0].profile(), pair[1].profile()]);
    ledger.set_expected(StageBucket::MsPair, ms_pairs.len());
    ledger.set_expected(StageBucket::VsPair, vs_pairs.len());
    let mut verified = Vec::new();
    let work: Vec<(StageBucket, u64, u64)> = ms_pairs
        .iter()
        .copied()
        .map(|(f, p)| (StageBucket::MsPair, f, p))
        .chain(
            vs_pairs
                .iter()
                .copied()
                .map(|(f, p)| (StageBucket::VsPair, f, p)),
        )
        .collect();
    let has_mesh_all = pair.iter().all(|g| g.mesh_shader);
    let unique_hashes: Vec<u64> = {
        let mut set = BTreeSet::new();
        for &(bucket, first, pixel) in &work {
            if !(bucket.is_mesh() && !has_mesh_all) {
                set.insert(first);
                set.insert(pixel);
            }
        }
        set.into_iter().collect()
    };
    let cache = prepare_stage_cache_parallel(
        &c,
        &unique_hashes,
        Gpu::common_spirv_caps(&pair),
        WavePins::of_pair(pair[0].caps, pair[1].caps),
    );
    let prepared: Vec<Option<Result<PreparedPairWork, PrepError>>> =
        crate::gpu::parallel_map(&work, |_, &(bucket, first, pixel)| {
            if bucket.is_mesh() && !has_mesh_all {
                return None;
            }
            Some(pair_modules_from_cache(&cache, first, pixel).map(|modules| {
                let seed1 = pair_fixture(&modules, 1);
                PreparedPairWork { modules, seed1 }
            }))
        });
    prewarm_pair_pipelines(&prepared, &pair);
    for ((bucket, first, pixel), prep) in work.into_iter().zip(prepared) {
        let label = format!("first {first:016x} + pixel {pixel:016x}");
        let Some(prep) = prep else {
            for (gpu_idx, gpu) in pair.iter().enumerate() {
                if !gpu.mesh_shader {
                    ledger.record_skipped(gpu_idx, bucket, SkipReason::MissingMeshShaderExt);
                } else {
                    ledger.record_pre_draw_failed(
                        gpu_idx,
                        bucket,
                        &label,
                        "peer GPU lacks VK_EXT_mesh_shader for dual-GPU mesh comparison",
                    );
                }
            }
            continue;
        };
        let PreparedPairWork { modules: m, seed1 } = match prep {
            Ok(work_item) => work_item,
            Err(PrepError::Excluded { reason, detail }) => {
                eprintln!(
                    "gameplay SKIP [{}] {label}: {} ({detail})",
                    bucket.label(),
                    reason.label()
                );
                ledger.record_skipped_all(bucket, reason);
                continue;
            }
            Err(PrepError::Failed(detail)) => {
                eprintln!("gameplay FAIL [{}] {label}: {detail}", bucket.label());
                ledger.record_pre_draw_failed_all(bucket, label, detail);
                continue;
            }
        };
        let choice = match select_pair_seed_with_cached(&m, &seed1, &pair[1], seeds) {
            Ok(choice) => choice,
            Err(err) => {
                record_seed_probe_error(&mut ledger, bucket, &label, err);
                continue;
            }
        };
        let selected_fixture = if choice.seed == 1 {
            seed1
        } else {
            pair_fixture(&m, choice.seed)
        };
        let judged = selected_fixture
            .map_err(|e| ExecFailure {
                executed: [false, true],
                failed_gpu: None,
                detail: format!("seed {} fixture failed: {e}", choice.seed),
            })
            .and_then(|(fixture, floats)| execute_pair(&m, &fixture, &floats, &pair));
        match judged {
            Ok(out)
                if out.verdict == judge::EXACT
                    || out.verdict.starts_with(corpus::VENDOR_FP_TOLERATED) =>
            {
                let tap_note = out
                    .tap_summary
                    .as_ref()
                    .map_or(String::new(), |s| s.format_short());
                eprintln!(
                    "gameplay verified [{}] {label} seed {}: {} (pixel={}, stage_tap={}; {tap_note})",
                    bucket.label(),
                    choice.seed,
                    out.verdict,
                    out.pixel_contributed,
                    out.stage_tap_contributed
                );
                ledger.record_compared_all(
                    bucket,
                    out.pixel_contributed,
                    out.stage_tap_contributed,
                );
                verified.push((first, pixel, m.first[0].stage));
            }
            Ok(out) if out.verdict == judge::EMPTY => {
                let tap_note = out.tap_summary.as_ref().map_or_else(
                    || choice.tap_summary.format_short(),
                    |s| s.format_short(),
                );
                let detail = format!(
                    "seed 1..={seeds}: zero pixel and zero stage-export varying contribution ({tap_note})"
                );
                eprintln!("gameplay FAIL [{}] {label}: {detail}", bucket.label());
                ledger.record_failed_all(bucket, label, detail);
            }
            Ok(out) => {
                let detail = format!("seed {}: {}", choice.seed, out.verdict);
                eprintln!("gameplay FAIL [{}] {label}: {detail}", bucket.label());
                ledger.record_failed_all(bucket, label, detail);
            }
            Err(exec_err) => {
                let prefix = format!("seed {}: execution failed: ", choice.seed);
                eprintln!("gameplay FAIL [{}] {label}: {prefix}{}", bucket.label(), exec_err.detail);
                record_exec_failure(&mut ledger, bucket, &label, &prefix, &exec_err);
            }
        }
    }
    for g in &pair {
        g.flush_pipeline_cache();
    }
    let report = ledger.format_report();
    eprintln!("{report}");
    let mut required_buckets = Vec::new();
    if !ms_pairs.is_empty() {
        required_buckets.push(StageBucket::MsPair);
    }
    if !vs_pairs.is_empty() {
        required_buckets.push(StageBucket::VsPair);
    }
    let mut errors = ledger.validate(&required_buckets);
    if only_env.is_none() {
        for short in quota_shortfalls(&verified) {
            if strict {
                errors.push(short);
            } else {
                eprintln!("gameplay pairs: WARNING {short}");
            }
        }
    }
    assert!(
        errors.is_empty(),
        "live gameplay pairs:\n{report}\n{}",
        errors.join("\n")
    );
}

#[test]
fn strict_quota_needs_a_mesh_pair_and_the_heaviest_pair() {
    let (m, p) = GAMEPLAY_PAIRS[0];
    let (vm, vp) = GAMEPLAY_VERTEX_PAIRS[0];
    let (vm2, vp2) = GAMEPLAY_VERTEX_PAIRS[1];
    let vertex_only = [(vm, vp, HwStage::Vs), (vm2, vp2, HwStage::Vs)];
    assert_eq!(quota_shortfalls(&vertex_only).len(), 2, "two vertex pairs never stand in for a mesh pair or the heaviest pair");
    assert_eq!(quota_shortfalls(&[(vm, vp, HwStage::Vs), (m, p, HwStage::Ms)]), Vec::<String>::new());
    let (om, op) = GAMEPLAY_PAIRS[1];
    assert_eq!(quota_shortfalls(&[(vm, vp, HwStage::Vs), (om, op, HwStage::Ms)]).len(), 1, "another mesh pair is not the heaviest one");
    assert_eq!(quota_shortfalls(&[(m, p, HwStage::Ms), (om, op, HwStage::Ms)]).len(), 1, "mesh-only pairs never stand in for a vertex pair");
}

#[test]
fn primitive_outputs_follow_vertex_outputs_into_the_linker() {
    let mut s = crate::capture::test_vertex();
    let io = |location: u32, per_primitive: bool| vesuvite_shader::emit_spirv::IoSemantic { name: "TEXCOORD".into(), index: location, kind: 0, comp: 9, row: location, col: 0, cols: 4, location, component: 0, per_primitive, var_id: 100 + location };
    s.output_semantics = vec![io(0, false)];
    s.prim_output_semantics = vec![io(5, true)];
    let produced = producer_outputs(&s);
    assert_eq!(produced.iter().map(|x| (x.location, x.per_primitive)).collect::<Vec<_>>(), [(0, false), (5, true)]);
}

#[test]
fn pinned_pairs_cover_the_heaviest_playtest_pair() {
    assert_eq!(GAMEPLAY_PAIRS[0], (0xa6a6_702e_5c2a_8ba9, 0x43fc_2af1_f709_20f1));
    let all: BTreeSet<_> = GAMEPLAY_PAIRS.iter().chain(&GAMEPLAY_VERTEX_PAIRS).collect();
    assert_eq!(all.len(), GAMEPLAY_PAIRS.len() + GAMEPLAY_VERTEX_PAIRS.len(), "every pinned pair is distinct");
}

#[test]
fn select_pairs_and_seeds_reject_empty_unmatched_and_invalid_values() {
    let (m0, p0) = GAMEPLAY_PAIRS[0];
    let (v0, vp0) = GAMEPLAY_VERTEX_PAIRS[0];
    let (ms, vs) = select_pairs(None, &GAMEPLAY_PAIRS, &GAMEPLAY_VERTEX_PAIRS).unwrap();
    assert_eq!(ms.len(), GAMEPLAY_PAIRS.len());
    assert_eq!(vs.len(), GAMEPLAY_VERTEX_PAIRS.len());

    let only = format!("{m0:016x},{v0:016x}");
    let (ms, vs) = select_pairs(Some(&only), &GAMEPLAY_PAIRS, &GAMEPLAY_VERTEX_PAIRS).unwrap();
    assert!(ms.contains(&(m0, p0)));
    assert!(vs.contains(&(v0, vp0)));

    for bad in ["", "   ", "0000000000000000", "nothex", &format!("{m0:016x},deadbeefcafebabe"), &format!("{m0:016x},")] {
        assert!(
            select_pairs(Some(bad), &GAMEPLAY_PAIRS, &GAMEPLAY_VERTEX_PAIRS).is_err(),
            "VSV_ORACLE_PAIR_ONLY={bad:?} must fail closed"
        );
    }
    assert!(select_pairs(None, &[], &[]).is_err());
    assert_eq!(parse_pair_seeds(None).unwrap(), PAIR_SEEDS);
    assert_eq!(parse_pair_seeds(Some("4")).unwrap(), 4);
    for bad in ["", "0", "-1", "abc"] {
        assert!(parse_pair_seeds(Some(bad)).is_err(), "seeds={bad:?}");
    }
}

#[test]
fn seed_probe_and_pair_draw_errors_separate_pre_submit_from_post_submit() {
    use crate::device::DeviceId;
    use crate::draw::{Batch, DrawError};
    use crate::judge::ledger::GpuProfile;

    let profile = |index: usize, name: &str, waves: &[u32]| GpuProfile {
        id: DeviceId {
            index,
            uuid: [index as u8 + 1; 16],
            name: name.into(),
        },
        mesh_shader: true,
        wave_modes: waves.to_vec(),
    };
    let make_ledger = |expected: usize| {
        let mut l = OracleLedger::new(vec![
            profile(0, "RTX 4090", &[32]),
            profile(1, "RADV", &[64, 32]),
        ]);
        l.set_expected(StageBucket::MsPair, expected);
        l
    };

    let mut ms = synthetic_mesh_shader(false);
    let tap = capture::mirror(&mut ms).unwrap();
    let target = Target::Pair { colors: 1, depth: false };
    let empty_batch = || Batch {
        baseline: vec![tap.baseline(), vec![0; 4]],
        outputs: vec![vec![tap.baseline(), vec![0; 4]]],
    };

    let pre_err = probe_pair_seeds(
        "RADV",
        target,
        &tap,
        4,
        |_| Ok(()),
        |_, ()| Err(DrawError::PreSubmit("graphics pipeline: ERROR_INITIALIZATION_FAILED".into())),
    )
    .err()
    .unwrap();
    assert!(matches!(pre_err, SeedProbeError::PreDraw(PrepError::Failed(_))));
    let mut pre_ledger = make_ledger(1);
    record_seed_probe_error(&mut pre_ledger, StageBucket::MsPair, "pair pre", pre_err);
    let rtx = &pre_ledger.gpus[0].buckets[&StageBucket::MsPair];
    let radv = &pre_ledger.gpus[1].buckets[&StageBucket::MsPair];
    assert_eq!((rtx.executed, rtx.failed, rtx.pre_draw_failed), (0, 0, 1));
    assert_eq!((radv.executed, radv.failed, radv.pre_draw_failed), (0, 0, 1));
    let errs = pre_ledger.validate(&[]);
    assert!(!errs.iter().any(|e| e.contains("accounting mismatch")), "{errs:?}");

    let post_err = probe_pair_seeds(
        "RADV",
        target,
        &tap,
        4,
        |_| Ok(()),
        |_, ()| Err(DrawError::PostSubmit("wait: ERROR_DEVICE_LOST".into())),
    )
    .err()
    .unwrap();
    assert!(matches!(post_err, SeedProbeError::RadvExecuted(_)));
    let mut post_ledger = make_ledger(2);
    post_ledger.record_compared_all(StageBucket::MsPair, true, true);
    record_seed_probe_error(&mut post_ledger, StageBucket::MsPair, "pair post", post_err);
    let rtx = &post_ledger.gpus[0].buckets[&StageBucket::MsPair];
    let radv = &post_ledger.gpus[1].buckets[&StageBucket::MsPair];
    assert_eq!((rtx.executed, rtx.failed, rtx.pre_draw_failed), (1, 0, 1));
    assert_eq!((radv.executed, radv.failed, radv.pre_draw_failed), (2, 1, 0));
    let errs = post_ledger.validate(&[StageBucket::MsPair]);
    assert!(!errs.iter().any(|e| e.contains("accounting mismatch")), "{errs:?}");
    assert!(errs.iter().any(|e| e.contains("RTX 4090") && e.contains("not executed")), "{errs:?}");
    assert!(errs.iter().any(|e| e.contains("RADV") && e.contains("ERROR_DEVICE_LOST")), "{errs:?}");

    let seed2_pre = probe_pair_seeds(
        "RADV",
        target,
        &tap,
        4,
        |_| Ok(()),
        |seed, ()| {
            if seed == 1 {
                Ok(empty_batch())
            } else {
                Err(DrawError::PreSubmit("seed 2 pipeline creation failed".into()))
            }
        },
    )
    .err()
    .unwrap();
    assert!(matches!(seed2_pre, SeedProbeError::RadvExecuted(_)));
    let mut seed2_ledger = make_ledger(1);
    record_seed_probe_error(&mut seed2_ledger, StageBucket::MsPair, "pair seed2", seed2_pre);
    assert_eq!(
        (
            seed2_ledger.gpus[0].buckets[&StageBucket::MsPair].executed,
            seed2_ledger.gpus[0].buckets[&StageBucket::MsPair].pre_draw_failed,
        ),
        (0, 1)
    );
    assert_eq!(
        (
            seed2_ledger.gpus[1].buckets[&StageBucket::MsPair].executed,
            seed2_ledger.gpus[1].buckets[&StageBucket::MsPair].failed,
        ),
        (1, 1)
    );

    let rtx_id = profile(0, "RTX 4090", &[32]).id;
    let radv_id = profile(1, "RADV", &[64, 32]).id;
    let rtx_pre_err = run_modes([&rtx_id, &radv_id], [false, true], |_, _| {
        Err(DrawError::PreSubmit("RTX pipeline creation failed".into()))
    })
    .err()
    .unwrap();
    let mut exec_pre = make_ledger(1);
    record_exec_failure(&mut exec_pre, StageBucket::MsPair, "pair rtx-pre", "seed 1: ", &rtx_pre_err);
    assert_eq!(
        (
            exec_pre.gpus[0].buckets[&StageBucket::MsPair].executed,
            exec_pre.gpus[0].buckets[&StageBucket::MsPair].failed,
            exec_pre.gpus[0].buckets[&StageBucket::MsPair].pre_draw_failed,
        ),
        (0, 0, 1)
    );
    assert_eq!(
        (
            exec_pre.gpus[1].buckets[&StageBucket::MsPair].executed,
            exec_pre.gpus[1].buckets[&StageBucket::MsPair].failed,
            exec_pre.gpus[1].buckets[&StageBucket::MsPair].pre_draw_failed,
        ),
        (1, 1, 0)
    );

    let rtx_post_err = run_modes([&rtx_id, &radv_id], [false, true], |_, _| {
        Err(DrawError::PostSubmit("RTX wait timeout".into()))
    })
    .err()
    .unwrap();
    let mut exec_post = make_ledger(1);
    record_exec_failure(&mut exec_post, StageBucket::MsPair, "pair rtx-post", "seed 1: ", &rtx_post_err);
    assert_eq!(
        (
            exec_post.gpus[0].buckets[&StageBucket::MsPair].executed,
            exec_post.gpus[0].buckets[&StageBucket::MsPair].failed,
            exec_post.gpus[0].buckets[&StageBucket::MsPair].pre_draw_failed,
        ),
        (1, 1, 0)
    );
    assert_eq!(
        (
            exec_post.gpus[1].buckets[&StageBucket::MsPair].executed,
            exec_post.gpus[1].buckets[&StageBucket::MsPair].failed,
            exec_post.gpus[1].buckets[&StageBucket::MsPair].pre_draw_failed,
        ),
        (1, 1, 0)
    );
}

#[test]
fn synthetic_ms_and_vs_pairs_link_mirror_validate_and_detect_wave_asymmetry() {
    use crate::asm::*;
    use crate::container::*;
    use vesuvite_shader::dxbc::{Container, FourCC};
    use vesuvite_shader::emit_spirv::types::{dec, op as spv_op};

    let mut ms_asm = Asm::new();
    ms_asm.push(vop1(op::V_MOV_B32, 1, INLINE_ONE_F));
    ms_asm.push2(exp(EXP_POS0, [1; 4], 15, true, false));
    ms_asm.push2(exp(EXP_PARAM0, [1; 4], 15, false, false));
    let ms_bytes = ms_container(&ms_asm.finish(), 64, 3, 1, 0, 2, true, true);

    let mut vs_asm = Asm::new();
    vs_asm.push(vop1(op::V_MOV_B32, 1, INLINE_ONE_F));
    vs_asm.push2(exp(EXP_POS0, [1; 4], 15, true, false));
    vs_asm.push2(exp(EXP_PARAM0, [1; 4], 15, false, false));
    let vs_bytes = vs_container(&vs_asm.finish(), true);

    let mut ps_asm = Asm::new();
    ps_asm.push(vintrp(VINTRP_MOV_F32, 2, INTERP_P0, 0, 0));
    ps_asm.push(vintrp(VINTRP_MOV_F32, 3, INTERP_P0, 1, 0));
    ps_asm.push2(exp(EXP_MRT0, [2, 3, 2, 3], 15, true, false));
    let ps_inputs = [
        PsAttr { row: 5, mask: 0x0f, attr: 0, flat: true },
        PsAttr { row: 6, mask: 0x0f, attr: 1, flat: true },
    ];
    let base_ps = ps_container_with_inputs(&ps_asm.finish(), 1, 0, &ps_inputs);
    let parsed_ps = Container::parse(&base_ps).unwrap();
    let isg1 = sig_part(&[
        SigRow { name: "VERTDATA", sys_val: 0, comp: 1, reg: 5, mask: 0x0f },
        SigRow { name: "PRIMDATA", sys_val: 0, comp: 1, reg: 6, mask: 0x0f },
    ]);
    let ps_bytes = dxbc_with_parts(&[
        (b"ISG1", &isg1),
        (b"OSG1", parsed_ps.part(FourCC::OSG1).unwrap().data),
        (b"DXIL", parsed_ps.part(FourCC::DXIL).unwrap().data),
    ]);

    let var_location = |words: &[u32], var_id: u32| -> Option<u32> {
        let mut at = 5usize;
        while let Some(&w) = words.get(at) {
            let wc = (w >> 16) as usize;
            if (w as u16) == spv_op::DECORATE
                && wc >= 4
                && words[at + 1] == var_id
                && words[at + 2] == dec::LOCATION
            {
                return Some(words[at + 3]);
            }
            at += wc;
        }
        None
    };
    let has_per_prim = |words: &[u32], var_id: u32| -> bool {
        let mut at = 5usize;
        while let Some(&w) = words.get(at) {
            let wc = (w >> 16) as usize;
            if (w as u16) == spv_op::DECORATE
                && wc >= 3
                && words[at + 1] == var_id
                && words[at + 2] == dec::PER_PRIMITIVE_EXT
            {
                return true;
            }
            at += wc;
        }
        false
    };

    let (pixel, pixel_prov) = translate_and_admit_pair(0x3333, &ps_bytes, HwStage::Ps, true, SpirvExtCaps::default(), [WavePins::default(); 2]).unwrap();
    for w in 0..2 {
        assert_eq!(pixel[w].input_semantics.len(), 2, "PS must declare VERTDATA and PRIMDATA inputs");
        assert!(pixel[w].input_semantics.iter().any(|s| s.name == "VERTDATA" && s.location == 5));
        assert!(pixel[w].input_semantics.iter().any(|s| s.name == "PRIMDATA" && s.location == 6));
    }
    for (hash, bytes, stage, expect_mesh) in [
        (0x1111u64, &ms_bytes, HwStage::Ms, true),
        (0x2222u64, &vs_bytes, HwStage::Vs, false),
    ] {
        let (mut first, first_prov) = translate_and_admit_pair(hash, bytes, stage, true, SpirvExtCaps::default(), [WavePins::default(); 2]).unwrap();
        for w in 0..2 {
            let produced = producer_outputs(&first[w]);
            let linked = link_stage_io(
                &first[w].spirv,
                &produced,
                &pixel[w].spirv,
                &pixel[w].input_semantics,
            )
            .unwrap()
            .expect("link_stage_io must genuinely remap non-trivial consumer locations");
            let ps_vert = pixel[w]
                .input_semantics
                .iter()
                .find(|s| s.name == "VERTDATA")
                .unwrap();
            let prod_vert = produced.iter().find(|s| s.name == "VERTDATA").unwrap();
            assert_ne!(prod_vert.location, 5);
            assert_eq!(var_location(&linked, ps_vert.var_id), Some(prod_vert.location));
            if expect_mesh {
                let ps_prim = pixel[w]
                    .input_semantics
                    .iter()
                    .find(|s| s.name == "PRIMDATA")
                    .unwrap();
                let prod_prim = produced.iter().find(|s| s.name == "PRIMDATA").unwrap();
                assert_ne!(prod_prim.location, 6);
                assert_eq!(var_location(&linked, ps_prim.var_id), Some(prod_prim.location));
                assert!(has_per_prim(&linked, ps_prim.var_id));
            }
            let spv_bytes: Vec<u8> = linked.iter().flat_map(|w| w.to_le_bytes()).collect();
            oracle::spirv_val_strict(&spv_bytes).unwrap();
        }
        let tap = mirror_stage_pair(&mut first).unwrap();
        assert!(tap.has_varying_fields());
        assert_eq!(tap.mesh_meta.is_some(), expect_mesh);
        let fx = fixture::build_fixture_with_provenance(
            &[],
            &[
                (
                    corpus::FixtureShader::V2(&first[0], &first_prov[0]),
                    corpus::FixtureShader::V2(&first[1], &first_prov[1]),
                ),
                (
                    corpus::FixtureShader::V2(&pixel[0], &pixel_prov[0]),
                    corpus::FixtureShader::V2(&pixel[1], &pixel_prov[1]),
                ),
            ],
            1,
        )
        .unwrap();
        let f32_mask = pair_output_floats(&pixel[0], &fx, &tap);
        assert_eq!(f32_mask, pair_output_floats(&pixel[1], &fx, &tap));
        assert_eq!(f32_mask[0].len(), tap.bytes / 4);
    }

    let mut w32_only_cull = synthetic_mesh_shader(false);
    w32_only_cull.spirv = compile_glsl_test(
        "mesh",
        r#"#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x=1) in;
layout(triangles, max_vertices=3, max_primitives=1) out;
void main() {
    SetMeshOutputsEXT(3, 1);
    gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
}
"#,
    );
    let mut asym = [w32_only_cull, synthetic_mesh_shader(false)];
    assert!(
        matches!(
            mirror_stage_pair(&mut asym),
            Err(PrepError::Failed(ref msg)) if msg.contains("stage-export tap asymmetry")
        ),
        "one-sided wave32/wave64 tap failure must fail closed deterministically"
    );
}

#[test]
fn heaviest_ms_and_vs_pairs_prepare_stage_export_tap_and_floats() {
    let Some(c) = load_corpus(&corpus::corpus_path(), false)
        .unwrap_or_else(|e| panic!("gameplay tap prepare corpus: {e}"))
    else {
        eprintln!("gameplay tap prepare test: corpus absent");
        return;
    };
    let mut cache = dual_gpu_stage_cache();
    for (first, pixel, expect_mesh) in [
        (GAMEPLAY_PAIRS[0].0, GAMEPLAY_PAIRS[0].1, true),
        (GAMEPLAY_PAIRS[7].0, GAMEPLAY_PAIRS[7].1, true),
        (GAMEPLAY_VERTEX_PAIRS[0].0, GAMEPLAY_VERTEX_PAIRS[0].1, false),
    ] {
        let m = pair_modules(&c, &mut cache, first, pixel)
            .unwrap_or_else(|e| panic!("pair {first:016x}+{pixel:016x} failed: {e}"));
        let (_, floats) = pair_fixture(&m, 1)
            .unwrap_or_else(|e| panic!("fixture {first:016x}+{pixel:016x} failed: {e}"));
        assert!(m.tap.bytes > 0);
        assert!(m.tap.has_varying_fields());
        assert_eq!(m.tap.mesh_meta.is_some(), expect_mesh);
        assert!(
            m.tap
                .fields
                .iter()
                .any(|f| f.builtin == Some(vesuvite_shader::emit_spirv::types::builtin::POSITION) && f.is_varying)
        );
        assert_eq!(floats[0].len(), m.tap.bytes / 4);
    }

    let (asym_m, asym_p) = GAMEPLAY_PAIRS[49];
    let m = pair_modules(&c, &mut cache, asym_m, asym_p)
        .unwrap_or_else(|e| panic!("pair {asym_m:016x}+{asym_p:016x} failed: {e}"));
    let (_, floats) = pair_fixture(&m, 1)
        .unwrap_or_else(|e| panic!("fixture {asym_m:016x}+{asym_p:016x} failed: {e}"));
    assert!(m.tap.has_varying_fields());
    assert_eq!(floats[0].len(), m.tap.bytes / 4);
}

#[test]
fn excluded_first_stage_still_surfaces_a_pair_fixture_failure() {
    use crate::asm::*;
    use crate::container::*;

    let mut ms_asm = Asm::new();
    ms_asm.push(vop1(op::V_MOV_B32, 1, INLINE_ONE_F));
    ms_asm.push2(exp(EXP_POS0, [1; 4], 15, true, false));
    let ms_bytes = ms_container(&ms_asm.finish(), 64, 3, 1, 0, 2, true, true);
    let mut ps_asm = Asm::new();
    ps_asm.push(vop1(op::V_MOV_B32, 0, INLINE_ONE_F));
    ps_asm.push2(exp(EXP_MRT0, [0; 4], 15, true, false));
    let ps_bytes = ps_container(&ps_asm.finish(), 0, 0);

    let stage = |hash: u64, bytes: &[u8], stage: HwStage, skip: bool, tables: u8| -> StageResult {
        let (mut modules, provenances) = translate_pair(hash, bytes, stage, SpirvExtCaps::default(), [WavePins::default(); 2])?;
        for m in &mut modules {
            if skip {
                m.capabilities.0 |= vesuvite_shader::emit_spirv::SpirvCapabilities::RAY_QUERY;
            }
            m.user_data = (0..tables)
                .map(|slot| vesuvite_shader::emit::UserData {
                    index: u32::from(slot),
                    slot,
                    root: vesuvite_shader::RootType::Table,
                    dword: 0,
                })
                .collect();
        }
        let admission = admit_waves(&modules, stage, true);
        Ok(StageEntry {
            resources: Vec::new(),
            modules,
            provenances,
            admission,
        })
    };
    let pair = |tables: u8| {
        pair_modules_from_stages(
            stage(0x1111, &ms_bytes, HwStage::Ms, true, tables),
            stage(0x3333, &ps_bytes, HwStage::Ps, false, 0),
        )
    };
    assert!(matches!(
        pair(1),
        Err(PrepError::Excluded { reason: SkipReason::UnsupportedDeviceCapability, .. })
    ));
    assert!(matches!(
        pair(5),
        Err(PrepError::Failed(ref msg)) if msg.contains("descriptor tables")
    ), "the skipped first stage must not mask the fixture failure");
}

#[test]
fn prepare_stage_cache_parallel_records_selected_compiler_provenance() {
    use crate::asm::*;
    use crate::container::*;

    let mut ms_asm = Asm::new();
    ms_asm.push(vop1(op::V_MOV_B32, 1, INLINE_ONE_F));
    ms_asm.push2(exp(EXP_POS0, [1; 4], 15, true, false));
    let ms_bytes = ms_container(&ms_asm.finish(), 64, 3, 1, 0, 2, true, true);
    let mut ps_asm = Asm::new();
    ps_asm.push(vop1(op::V_MOV_B32, 0, INLINE_ONE_F));
    ps_asm.push2(exp(EXP_MRT0, [0; 4], 15, true, false));
    let ps_bytes = ps_container(&ps_asm.finish(), 0, 0);

    let items = [(0x1111_u64, ms_bytes.as_slice()), (0x3333_u64, ps_bytes.as_slice())];
    let opts = SpirvExtCaps::default().options();
    let (w32, w64) = translate_stage_batch_parallel(&items, &opts, [WavePins::default(); 2], None);
    let expected = oracle::selected_compiler();
    for (wave_label, results) in [("wave32", w32), ("wave64", w64)] {
        assert_eq!(results.len(), 2, "{wave_label} count");
        for (i, res) in results.into_iter().enumerate() {
            let (_, compiler, prov) = res.unwrap_or_else(|msg| {
                panic!("{wave_label} item {i} failed under {expected:?}: {msg}")
            });
            assert!(prov.compiler_verified, "{wave_label} item {i} must carry verified provenance");
            assert_eq!(
                compiler, expected,
                "{wave_label} item {i} compiler provenance must match selected_compiler"
            );
        }
    }
}

fn subgroup_caps(min: u32, max: u32, stages: vk::ShaderStageFlags) -> SubgroupSizeControlCaps {
    SubgroupSizeControlCaps {
        subgroup_size_control: true,
        min_subgroup_size: min,
        max_subgroup_size: max,
        required_subgroup_size_stages: stages,
        ..Default::default()
    }
}

/// Subgroup-size caps of the live `Probe::pair`: an RTX 4090 (fixed 32, pins VS) and RADV (32..64, no VS pin).
fn rtx_and_radv_subgroup_caps() -> (SubgroupSizeControlCaps, SubgroupSizeControlCaps) {
    let graphics = vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::COMPUTE;
    (subgroup_caps(32, 32, graphics | vk::ShaderStageFlags::VERTEX), subgroup_caps(32, 64, graphics))
}

/// The stage cache `gameplay_pairs_dual_gpu` builds for the RTX 4090 + RADV pair.
fn dual_gpu_stage_cache() -> StageCache {
    let (rtx, radv) = rtx_and_radv_subgroup_caps();
    let caps = SpirvExtCaps { maximal_reconvergence: true, quad_control: true, ..Default::default() };
    StageCache::new(caps, WavePins::of_pair(rtx, radv))
}

#[test]
fn wave_pins_follow_the_devices_each_wave_mode_runs_on() {
    use vesuvite_shader::emit_spirv::{SpirvOptions, SubgroupPinStages as P};
    use vesuvite_shader::v2::ir::Width;
    let caps = subgroup_caps;
    let (rtx, radv) = rtx_and_radv_subgroup_caps();
    let [w32, w64] = WavePins::of_pair(rtx, radv);
    let rdna = P::PS | P::MS | P::CS;
    assert_eq!(w32, WavePins { pin32: rdna, pin64: 0 }, "wave32 also runs on RADV, which cannot pin VS; a wave32 host pins nothing to 64");
    assert_eq!(w64, WavePins { pin32: rdna, pin64: rdna }, "the dual-width RADV host pins both widths");
    let radv_no_ps = caps(32, 64, vk::ShaderStageFlags::COMPUTE);
    assert_eq!(WavePins::of_pair(rtx, radv_no_ps)[0].pin32, P::CS, "wave32 pins only what both devices can pin");

    let base = SpirvOptions { compiler: vesuvite_shader::CompilerProvenance::V2, host_wave: Some(Width::W64), ..SpirvExtCaps::default().options() };
    let o = w64.options(64, &base);
    assert_eq!(o.host_wave, None, "the translator lock supplies the host width");
    assert_eq!((o.pin32_stages, o.pin64_stages, o.pinnable_subgroup_stages), (Some(P(rdna)), Some(P(rdna)), Some(P(rdna))));
    let target = vesuvite_shader::v2_options(&SpirvOptions { host_wave: Some(Width::W64), ..o }).expect("v2 options").target;
    assert_eq!((target.pin32_stages, target.pin64_stages), (rdna, rdna), "a wave64 host may pin a Wave32 guest");
    let o = w32.options(32, &base);
    assert_eq!((o.pin32_stages, o.pin64_stages, o.pinnable_subgroup_stages), (Some(P(rdna)), Some(P(0)), Some(P(rdna))));
    let target = vesuvite_shader::v2_options(&SpirvOptions { host_wave: Some(Width::W32), ..o }).expect("v2 options").target;
    assert_eq!((target.pin32_stages, target.pin64_stages), (rdna, 0));
}
