#![cfg(target_os = "linux")]

#[path = "rdna2_cpu_oracle/common.rs"]
mod common;
#[path = "rdna2_cpu_oracle/common_tests.rs"]
mod common_tests;
#[path = "rdna2_cpu_oracle/fixture.rs"]
mod fixture;
#[path = "rdna2_cpu_oracle/isa.rs"]
mod isa;
use common::*;
use fixture::Fixture;
use vesuvite_shader::HwStage;
use std::collections::BTreeMap;

fn additional_input(hash: u64, f: &mut Fixture) -> Option<&'static str> {
    match hash {
        0xb131_7a69_b110_72be => {
            // Equal high bytes share one atomic bucket, so give all its keys the same payload.
            const COUNT: u32 = 513;
            let src = f.table_offset(1, 0);
            for (i, word) in f.arena[src..src + COUNT as usize * 4]
                .chunks_exact_mut(4)
                .enumerate()
            {
                let key = (i * 137) as u8;
                word.copy_from_slice(&[key; 4]);
            }
            let at = f.table_offset(1, 2) + f.constant(2, 0) as usize * 4;
            f.arena[at..at + 4].copy_from_slice(&COUNT.to_le_bytes());
            Some("histogram-513")
        }
        0x969c_1cef_8b78_3b39 => {
            // Index zero selects a 90 degree rotation in the packed quaternion table.
            let at = f.table_offset(0, 0);
            f.arena[at..at + 8].copy_from_slice(&[0, 0, 0, 0, 0xa8, 0x39, 0xa8, 0x39]);
            Some("rotation-90")
        }
        _ => None,
    }
}

fn sweep(
    c: &corpus_diff::Corpus,
    mut verify: impl FnMut(u64, &str, &[u8], &Fixture, &vesuvite_shader::NativeProgram),
) {
    let mut totals = [[0usize; 3]; 2];
    let mut tainted = 0;
    let mut errors = BTreeMap::new();
    let trace = std::env::var("VSV_RDNA2_TRACE").ok();
    for r in &c.records {
        let bytes = c.bytes(r);
        let Some(p) = corpus_diff::native(bytes) else {
            continue;
        };
        if p.stage != HwStage::Cs {
            continue;
        }
        let mut f = Fixture::new(&p, r.hash);
        let counts = &mut totals[p.wave64 as usize];
        counts[0] += 1;
        let result = isa::run(&p, &f);
        if trace
            .as_ref()
            .is_some_and(|list| list.split(',').any(|h| h == format!("{:016x}", r.hash)))
        {
            eprintln!("container {:016x} {} {}", r.hash, r.offset, r.len);
            eprintln!(
                "{:016x} {:?} {:?} {:?} {:08x?}",
                r.hash,
                p.io,
                p.resources().collect::<Vec<_>>(),
                result.as_ref().err(),
                p.code
                    .chunks_exact(4)
                    .take(80)
                    .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
                    .collect::<Vec<_>>()
            );
        }
        match result {
            Ok(isa::Output { arena, precision }) => {
                counts[1] += 1;
                if arena != f.arena {
                    for view in &f.views {
                        let range = view.offset..view.offset + fixture::REGION;
                        if arena[range.clone()] != f.arena[range] {
                            assert_eq!(
                                view.kind,
                                vesuvite_shader::ResourceType::Uav,
                                "{:016x}: write to non-UAV slot {} entry {}",
                                r.hash,
                                view.slot,
                                view.entry
                            );
                        }
                    }
                    counts[2] += 1;
                    tainted += precision
                        .iter()
                        .filter(|&&v| v != isa::Precision::Exact)
                        .count();
                    verify(r.hash, "", bytes, &f, &p);
                }
            }
            Err((pc, e)) => {
                let name = match &e {
                    isa::Fault::UnsupportedOp(s) => s.clone(),
                    isa::Fault::Unmapped(_) => "unmapped".into(),
                    isa::Fault::MissingDescriptor(_) => "missing descriptor".into(),
                    isa::Fault::MissingRoot(_) => "missing root".into(),
                    _ => format!("{e:?}"),
                };
                let entry = errors.entry(name).or_insert((0usize, r.hash, pc, e));
                entry.0 += 1;
            }
        }
        if let Some(input) = additional_input(r.hash, &mut f) {
            let out = isa::run(&p, &f).unwrap_or_else(|e| panic!("{:016x} {input} {e:?}", r.hash));
            assert_ne!(out.arena, f.arena, "{:016x} {input} no output", r.hash);
            eprintln!("{:016x} additional input {input}", r.hash);
            verify(r.hash, input, bytes, &f, &p);
        }
    }
    eprintln!(
        "console [all, completed, changed]: wave32 {:?}, wave64 {:?}, tainted words {tainted}",
        totals[0], totals[1]
    );
    let mut reasons: Vec<_> = errors.into_iter().collect();
    reasons.sort_by_key(|(_, v)| std::cmp::Reverse(v.0));
    for (name, (n, hash, pc, e)) in reasons {
        eprintln!("{n:4} {name}: {hash:016x} +{:#x} {e:?}", 4 * pc);
    }
    let changed = totals.iter().map(|x| x[2]).sum::<usize>();
    assert!(changed > 0, "no changed real shader outputs");
    if strict() {
        assert!(
            changed >= 100 && totals.iter().all(|t| t[2] > 0),
            "insufficient coverage: {totals:?}"
        );
    }
}

#[test]
fn cpu_corpus_dry_run() {
    if let Some(c) = corpus() {
        sweep(&c, |_, _, _, _, _| {})
    }
}

#[derive(Default, Debug)]
struct DispatchCounts {
    changed: [usize; 2],
    unstable: usize,
    ray_tracing: usize,
    sampler_heap: usize,
}

impl DispatchCounts {
    fn record(&mut self, wave64: bool, stable: bool) {
        if stable {
            self.changed[wave64 as usize] += 1;
        } else {
            self.unstable += 1;
        }
    }
}

#[test]
fn late_gpu_variation_is_not_verified_cpu_parity() {
    let mut tally = DispatchCounts::default();
    let mut n = 0;
    let sample = stable_output(|| {
        n += 1;
        vec![u8::from(n == REPEATS)]
    });
    tally.record(true, sample.is_some());
    assert_eq!(tally.unstable, 1);
    assert_eq!(tally.changed, [0, 0]);
}

fn supports_wave(info: &gpu::GpuInfo, wave: u32) -> bool {
    (info.min_subgroup_size..=info.max_subgroup_size).contains(&wave)
        && info
            .required_subgroup_size_stages
            .contains(ash::vk::ShaderStageFlags::COMPUTE)
}

/// What the devices of this width have in common; on records one answer for each address their records can have.
fn caps_for_wave(infos: &[gpu::GpuInfo], wave: u32) -> Vec<gpu::SpirvExtCaps> {
    let caps: Vec<_> = infos.iter().filter(|i| supports_wave(i, wave)).map(gpu::GpuInfo::spirv_caps).collect();
    if caps.is_empty() {
        return Vec::new();
    }
    if !gpu::records_host::on_records() {
        return vec![gpu::SpirvExtCaps::common(caps)];
    }
    let mut each: Vec<u32> = caps.iter().map(|c| c.k_high).collect();
    each.sort_unstable();
    each.dedup();
    each.into_iter().map(|k| gpu::SpirvExtCaps::common(caps.iter().copied().filter(|c| c.k_high == k))).collect()
}

/// Whether a job for this width runs on the device: on records its modules are for one address alone.
fn takes(info: &gpu::GpuInfo, wave: u32, job: &gpu::CorpusJob<'_>) -> bool {
    supports_wave(info, wave) && job.records.as_ref().is_none_or(|form| form.k_high == info.k_high())
}

#[test]
fn caps_for_wave_intersects_only_devices_supporting_each_wave() {
    const CS: u32 = vesuvite_shader::emit_spirv::SubgroupPinStages::CS;
    let make = |name: &str, min_w: u32, max_w: u32, max_reconv: bool, quad: bool| gpu::GpuInfo {
        name: name.into(),
        vendor: gpu::VENDOR_AMD,
        subgroup_size: max_w,
        min_subgroup_size: min_w,
        max_subgroup_size: max_w,
        required_subgroup_size_stages: ash::vk::ShaderStageFlags::COMPUTE,
        has_graphics: false,
        has_mesh_shader: false,
        has_ray_query: false,
        has_khr_compute_derivatives: false,
        has_nv_compute_derivatives: false,
        has_compute_derivative_quads: false,
        has_compute_derivative_linear: false,
        has_maximal_reconvergence: max_reconv,
        has_quad_control: quad,
        zero_init_workgroup_memory: false,
        max_compute_shared_bytes: 0,
        float_facts: Default::default(),
    };
    let rtx = make("RTX", 32, 32, true, false);
    let radv = make("RADV", 32, 64, true, true);
    let infos = [rtx, radv];
    let k_high = infos[0].k_high();
    assert_eq!(
        caps_for_wave(&infos, 32),
        [gpu::SpirvExtCaps { maximal_reconvergence: true, quad_control: false, pin32_stages: CS, k_high, ..Default::default() }]
    );
    assert_eq!(
        caps_for_wave(&infos, 64),
        [gpu::SpirvExtCaps {
            maximal_reconvergence: true,
            quad_control: true,
            host_wave: Some(vesuvite_shader::v2::ir::Width::W64),
            pin32_stages: CS,
            pin64_stages: CS,
            k_high,
            ..Default::default()
        }]
    );
    assert_eq!(caps_for_wave(&infos[..1], 64), []);
}

fn dispatch_sweep(
    c: &corpus_diff::Corpus,
    widths: impl IntoIterator<Item = (u32, gpu::SpirvExtCaps)>,
    mut verify: impl FnMut(&str, u32, &gpu::CorpusJob<'_>, &isa::Output) -> bool,
) {
    let mut counts: BTreeMap<_, _> = widths
        .into_iter()
        .map(|(w, caps)| ((w, caps.k_high), (caps, DispatchCounts::default())))
        .collect();
    assert!(!counts.is_empty(), "no host widths");
    sweep(c, |hash, input, bytes, f, p| {
        let mut case = format!("{hash:016x}");
        if !input.is_empty() {
            case.push(' ');
            case.push_str(input);
        }
        for (&(wave, _), (caps, tally)) in &mut counts {
            let caps = *caps;
            let label = format!("{case} w{wave}");
            let shader = translate(bytes, wave, false, caps);
            let binding = Fixture::binding(&shader);
            match binding {
                fixture::Binding::Ready => {}
                fixture::Binding::Unsupported => panic!(
                    "{label} unexpected Vulkan bindings {:?}, roots {:?}",
                    corpus_diff::reflect_bindings(&shader.spirv),
                    shader.user_data
                ),
                fixture::Binding::RayTracing | fixture::Binding::SamplerHeap => {
                    eprintln!("{label} unsupported static binding {binding:?}");
                    if binding == fixture::Binding::RayTracing {
                        tally.ray_tracing += 1;
                    } else {
                        tally.sampler_heap += 1;
                    }
                    continue;
                }
            }
            let (mut job, bound) = f.job(&shader, &shader, caps.k_high);
            job.required_subgroup_size.get_or_insert(wave);
            assert_eq!(job.buffers[fixture::ARENA], f.arena);
            let mut expected =
                isa::run(p, &bound).unwrap_or_else(|e| panic!("{label} bound CPU input {e:?}"));
            assert!(expected.arena != f.arena, "{label} no bound output");
            let mut stable = true;
            if hash == fixture::MESH_DISPATCH {
                let (raw, raw_prov) = raw_mesh_shader(bytes, p, wave, caps, &label);
                oracle::spirv_val_strict(raw.spirv_bytes())
                    .unwrap_or_else(|e| panic!("{label} raw: {e}"));
                let (mut raw_job, _) = f.job_with_provenance(&raw, &raw, Some(&raw_prov), caps.k_high);
                raw_job.required_subgroup_size.get_or_insert(wave);
                stable &= verify(&format!("{case} raw"), wave, &raw_job, &expected);
                mesh_dispatch_abi(&bound, &mut expected);
            }
            stable &= verify(&case, wave, &job, &expected);
            tally.record(p.wave64, stable);
        }
    });
    let summary: BTreeMap<(u32, u32), &DispatchCounts> =
        counts.iter().map(|(&w, (_, t))| (w, t)).collect();
    eprintln!("dispatch counts by host width, changed [console32, console64]: {summary:?}");
    for ((wave, _), (_, tally)) in counts {
        let n = tally.changed.iter().sum::<usize>();
        assert!(n > 0, "no bindable outputs for w{wave}");
        if strict() {
            assert!(
                n >= 100 && !tally.changed.contains(&0),
                "insufficient w{wave} bindable cases: {tally:?}"
            );
        }
    }
}

/// The unpatched mesh program translated through the selector.
fn raw_mesh_shader(
    bytes: &[u8],
    p: &vesuvite_shader::NativeProgram,
    wave: u32,
    caps: gpu::SpirvExtCaps,
    label: &str,
) -> (vesuvite_shader::emit_spirv::SpirvShader, vesuvite_shader::VerifiedProvenance) {
    let mut raw_opts = wave_options(caps, false, wave);
    raw_opts.compiler = oracle::selected_compiler();
    let (selected, prov) = oracle::with_translator(wave, Some(HEAP), || {
        vesuvite_shader::translate_raw_selected_with_provenance(
            bytes,
            p,
            &raw_opts,
            vesuvite_shader::Validation::Required,
        )
    })
    .unwrap_or_else(|e| panic!("{label} raw: {}", oracle::select_error_string(&e)));
    assert_selected(selected.compiler, &format!("{label} raw"));
    assert_eq!(selected.compiler, vesuvite_shader::CompilerProvenance::V2, "{label} raw");
    oracle::attest_float_contract(&selected, raw_opts.float_contract)
        .unwrap_or_else(|e| panic!("{label} raw float contract attestation: {e}"));
    corpus_diff::verify_v2_provenance(&prov)
        .unwrap_or_else(|e| panic!("{label} raw: {e}"));
    let shader = selected.translated.shader;
    record_provenance(&shader.spirv, &prov);
    (shader, prov)
}

fn mesh_dispatch_abi(f: &Fixture, expected: &mut isa::Output) {
    let offset = f.table_offset(0, 2);
    let first = f.constant(1, 1) as usize;
    let count = f.constant(1, 0) as usize;
    assert_eq!(f.constant(1, 3), 16);
    for record in first..first + count {
        let at = offset + record * 16;
        fixture::exact(
            "raw dispatch YZW",
            &[0; 12],
            &expected.arena[at + 4..at + 16],
        );
        for field in [4, 8] {
            expected.arena[at + field..at + field + 4].copy_from_slice(&1u32.to_le_bytes());
        }
    }
}

#[test]
#[ignore = "translates every changed CPU result for both host widths, without opening Vulkan"]
fn cpu_validate_dispatch_inputs() {
    const CS: u32 = vesuvite_shader::emit_spirv::SubgroupPinStages::CS;
    let Some(c) = corpus() else { return };
    let compute = gpu::SpirvExtCaps {
        maximal_reconvergence: true,
        quad_control: true,
        compute_derivative_group_linear: true,
        pin32_stages: CS,
        pin64_stages: CS,
        // An RTX 4090's.
        shared_bytes: 49_152,
        ..Default::default()
    };
    dispatch_sweep(&c, [(32, compute), (64, compute)], |_, _, _, _| true);
}

#[test]
fn rdna2_cpu_vs_vulkan_real_corpus() {
    let Some(c) = corpus() else { return };
    let Some(host) = devices() else { return };
    let _flush = host.flush_guard();
    let (mut exact, mut tolerated) = (0, 0);
    let infos: Vec<_> = host
        .gpus
        .iter()
        .map(|g| g.lock().unwrap().info.clone())
        .collect();
    let widths: Vec<(u32, gpu::SpirvExtCaps)> = [32, 64]
        .into_iter()
        .flat_map(|w| caps_for_wave(&infos, w).into_iter().map(move |caps| (w, caps)))
        .collect();
    let mut failures = BTreeMap::new();
    let mut runs = BTreeMap::new();
    dispatch_sweep(&c, widths, |hash, wave, job, expected| {
        let mut stable = true;
        let mut matched = false;
        for gpu in &host.gpus {
            let mut gpu = gpu.lock().unwrap();
            if !takes(&gpu.info, wave, job) {
                continue;
            }
            let device = format!(
                "{} host{wave} subgroup{}",
                gpu.info.name,
                job.required_subgroup_size.unwrap()
            );
            let label = format!("{hash} {device}");
            *runs.entry(device).or_insert(0usize) += 1;
            matched = true;
            let Some((arena, images)) = stable_output(|| fixture::execute(&mut gpu, job, &label))
            else {
                eprintln!("{label} unstable across {REPEATS} identical dispatches");
                failures.insert(label, "unstable".to_string());
                stable = false;
                continue;
            };
            let comparison =
                isa::compare_words(&label, &expected.arena, &arena, Some(&expected.precision));
            let mut mismatches = comparison.report(&label);
            exact += comparison.exact;
            tolerated += comparison.tolerated;
            if comparison.tolerated != 0 {
                eprintln!(
                    "{label} exact words {}, tainted tolerated {}",
                    comparison.exact, comparison.tolerated
                );
            }
            for (i, (out, im)) in images
                .iter()
                .zip(job.images.iter().filter(|im| im.storage))
                .enumerate()
            {
                let image = format!("{label} image {i}");
                mismatches += isa::compare_words(&image, &im.texels, out, None).report(&image);
            }
            if mismatches != 0 {
                failures.insert(label, format!("{mismatches} mismatched words"));
            }
        }
        assert!(matched, "no device for w{wave}");
        stable
    });
    eprintln!("dispatches {runs:#?}, buffer words exact {exact}, tainted tolerated {tolerated}");
    assert!(
        failures.is_empty(),
        "failures by shader and device: {failures:#?}"
    );
}
