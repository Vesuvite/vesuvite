//! `records_digests <corpus.bin> <out.tsv> <jobs> [sample]`: digests of every module in the records form; run through `scripts/records_digests.py`.
use vesuvite_corpus_gate::digest::hash_spirv_words;
use vesuvite_corpus_gate::full_digest::Variant;
use vesuvite_corpus_gate::run::{self, CorpusRecord};
use vesuvite_shader::emit_spirv::{FloatContract, SpirvOptions, SpirvShader, SubgroupPinStages, quad_mask_ps_under};
use vesuvite_shader::v2::contracts::ComputeLimits;
use vesuvite_shader::v2::ir::Width;
use vesuvite_shader::{CompilerProvenance, ShaderInterface, Validation, translate_selected_with};
use std::collections::BTreeMap;
use std::fmt::{Debug, Write as _};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// The one line that names the form; a checkout without a lists form changes it here.
const RECORDS: Option<ShaderInterface> = Some(ShaderInterface::Records { k_high: 0 });

/// The options of a game on the 4090, as `examples/both_forms.rs` has them.
fn options(variant: Variant) -> SpirvOptions {
    SpirvOptions {
        maximal_reconvergence: true,
        heap_image_dims: true,
        quad_control: true,
        compiler: CompilerProvenance::V2,
        host_wave: Some(Width::W32),
        pinnable_subgroup_stages: Some(SubgroupPinStages::ALL),
        pin32_stages: Some(SubgroupPinStages::ALL),
        pin64_stages: Some(SubgroupPinStages(0)),
        subgroup_uniform_cf: true,
        compute_derivative_group_quads: true,
        compute_derivative_group_linear: true,
        native_half: true,
        float_contract: FloatContract::NvObservation,
        driver_floats: vesuvite_shader::DriverFloats { int_casts: true, half_rounding: true },
        robust_ssbo_loads: true,
        compute: ComputeLimits::stage_limits(true, 49152, 1024, 1024, true, 28672, 128, 128),
        interface: RECORDS,
        quad_mask: matches!(variant, Variant::QuadMask | Variant::QuadMaskDualSource),
        dual_src_blend: matches!(variant, Variant::DualSource | Variant::QuadMaskDualSource),
        ..SpirvOptions::default()
    }
}

/// `Debug` without the fields that hold nothing, so that removing a field nobody fills under records moves no digest.
fn filled(value: &impl Debug) -> String {
    let mut out = String::new();
    for line in format!("{value:#?}").lines() {
        let empty = line.trim_start().split_once(": ").is_some_and(|(_, v)| matches!(v, "0," | "0.0," | "false," | "[]," | "None," | "{},"));
        if !empty {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn hex(text: &str) -> String {
    blake3::hash(text.as_bytes()).to_hex().to_string()
}

/// Module, push plan and everything else the host reads beside the words.
fn digests(mut shader: SpirvShader, beside: &str) -> [String; 3] {
    let module = hash_spirv_words(&std::mem::take(&mut shader.spirv));
    let plan = shader.push_plan.take().map_or_else(|| "-".to_string(), |plan| hex(&filled(&plan)));
    [module, plan, hex(&(filled(&shader) + beside))]
}

fn one(container: &[u8], variant: Variant) -> Result<[String; 3], String> {
    if variant == Variant::QuadStage {
        let shader = quad_mask_ps_under(container, RECORDS).map_err(|e| format!("{e:?}"))?;
        return Ok(digests(shader, ""));
    }
    let selected = translate_selected_with(container, &options(variant), Validation::Skip).map_err(|e| e.to_string())?;
    let mut beside = String::new();
    let translated = selected.translated;
    for part in [filled(&translated.form), filled(&translated.ps_quads), filled(&translated.substitution), filled(&selected.loop_caps), filled(&selected.uniform_left)] {
        beside.push_str(&part);
    }
    if let Some(identity) = selected.translation_identity {
        let mut execution = identity.execution;
        // The barriers' values are numbers inside the compiler; the host reads how many there are.
        let barriers = std::mem::take(&mut execution.barriers.0).len();
        write!(beside, "{} {barriers} {}", filled(&identity.entry_point), filled(&execution)).expect("string write");
    }
    Ok(digests(translated.shader, &beside))
}

/// `want` programs of every stage and console wave, spread over their sizes, the largest of each among them.
fn sample<'a>(records: Vec<CorpusRecord<'a>>, want: usize) -> Vec<CorpusRecord<'a>> {
    let total = records.len();
    let mut shapes: BTreeMap<(String, u32), Vec<CorpusRecord<'a>>> = BTreeMap::new();
    for r in records {
        shapes.entry((format!("{:?}", r.stage), r.console_wave)).or_default().push(r);
    }
    let floor = 10;
    let fixed: usize = shapes.values().map(|g| g.len().min(floor)).sum();
    let rest = total.saturating_sub(fixed).max(1);
    let mut out = Vec::new();
    for mut group in shapes.into_values() {
        group.sort_by_key(|r| (r.bytes.len(), r.id.title_be));
        let least = group.len().min(floor);
        let n = (least + want.saturating_sub(fixed) * (group.len() - least) / rest).min(group.len());
        out.extend((1..=n).map(|i| group[i * group.len() / n - 1]));
    }
    out
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (corpus, out, jobs, want) = match &args[..] {
        [c, o, j] => (c, o, j, None),
        [c, o, j, n] => (c, o, j, Some(n.parse::<usize>().map_err(|e| format!("sample {n}: {e}"))?)),
        _ => return Err("records_digests <corpus.bin> <out.tsv> <jobs> [sample]".to_string()),
    };
    let jobs: usize = jobs.parse().ok().filter(|j| (1..=10).contains(j)).ok_or("jobs: 1 to 10")?;
    let data = std::fs::read(corpus).map_err(|e| format!("{corpus}: {e}"))?;
    let parsed = run::parse_corpus_strict(&data).map_err(|r| format!("corpus: {}", r.errors.join("; ")))?;
    let all = parsed.records.len();
    let records = match want {
        Some(n) => sample(parsed.records, n),
        None => parsed.records,
    };
    let work: Vec<(&CorpusRecord<'_>, Variant)> = records.iter().flat_map(|r| Variant::of_stage(r.stage).iter().map(move |&v| (r, v))).collect();
    let next = AtomicUsize::new(0);
    let rows = Mutex::new(BTreeMap::new());
    let panics = AtomicUsize::new(0);
    std::panic::set_hook(Box::new(|_| {}));
    std::thread::scope(|scope| -> std::io::Result<()> {
        for _ in 0..jobs {
            std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(scope, || {
                loop {
                    let Some(&(r, variant)) = work.get(next.fetch_add(1, Ordering::Relaxed)) else { return };
                    let made = catch_unwind(AssertUnwindSafe(|| one(r.bytes, variant))).unwrap_or_else(|p| {
                        panics.fetch_add(1, Ordering::Relaxed);
                        let text = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned());
                        Err(format!("PANIC: {}", text.unwrap_or_default()))
                    });
                    let cols = match made {
                        Ok([module, plan, sidecar]) => format!("OK\t{module}\t{plan}\t{sidecar}"),
                        Err(e) => format!("REFUSED {}\t-\t-\t-", e.replace(['\t', '\n', '\r'], " ")),
                    };
                    let line = format!("{:016x}\t{:?}\t{}\t{cols}", r.id.title_be, r.stage, variant.label());
                    rows.lock().expect("no panic while it is held").insert((r.id.title_be, variant), line);
                }
            })?;
        }
        Ok(())
    })
    .map_err(|e| format!("worker: {e}"))?;
    let rows = rows.into_inner().expect("no panic while it is held");
    if rows.len() != work.len() {
        return Err(format!("{} rows for {} variants", rows.len(), work.len()));
    }
    let mut text = format!(
        "# vesuvite-records-digest/1\n# corpus {}\n# programs {} of {all}\n# id\tstage\tform\tstatus\tmodule\tpush plan\tsidecar\n",
        parsed.report.digest,
        records.len()
    );
    for line in rows.values() {
        writeln!(text, "{line}").expect("string write");
    }
    std::fs::write(out, text).map_err(|e| format!("{out}: {e}"))?;
    let mut programs: BTreeMap<String, usize> = BTreeMap::new();
    for r in &records {
        *programs.entry(format!("{:?} w{}", r.stage, r.console_wave)).or_default() += 1;
    }
    let refused = rows.values().filter(|l| l.contains("\tREFUSED ")).count();
    println!("programs {} of {all} by stage {programs:?}; rows {}, refused {refused}, panics {}", records.len(), rows.len(), panics.into_inner());
    Ok(())
}
