//! Programs of the local corpus under the records interface: the check of picks, and our quad mask stage behind their first stages.
use super::*;
use emit_spirv::{SpirvOptions, SubgroupPinStages, quad_mask_ps_under};
use vesuvite_gpu_abi::push_plan::{PushPlan, Side};
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// What `vesuvite_gpu::shader_cache::host_spirv_options` makes of the RTX 4090's capabilities (driver 620.85), field by field: the options
/// a start of the game translates under. The driver exposes no controls of 32-bit denormals.
fn options(check_picks: bool) -> SpirvOptions {
    let stages = Some(SubgroupPinStages::ALL);
    SpirvOptions {
        maximal_reconvergence: true,
        heap_image_dims: true,
        quad_control: true,
        // `true` lowers waves another way, and hid a fault of the check in 838 programs.
        pair_lanes: false,
        compiler: CompilerProvenance::V2,
        host_wave: Some(v2::ir::Width::W32),
        pinnable_subgroup_stages: stages,
        pin32_stages: stages,
        pin64_stages: Some(SubgroupPinStages::NONE),
        subgroup_uniform_cf: false,
        compute_derivative_group_quads: true,
        compute_derivative_group_linear: true,
        native_half: true,
        ftz32: false,
        preserve32: false,
        float_contract: FloatContract::NvObservation,
        robust_ssbo_loads: true,
        zero_init_workgroup_memory: true,
        host_isa_rdna2_aco: false,
        float_controls_32_only: false,
        driver_floats: DriverFloats::ALL,
        compute: ComputeLimits::stage_limits(true, 49152, 1024, 1024, true, 28672, 128, 128),
        interface: Some(ShaderInterface::Records { k_high: 0 }),
        check_picks,
        ..SpirvOptions::default()
    }
}

#[derive(Default)]
struct Seen {
    programs: usize,
    variants: [usize; 4],
    /// Dual source forms of programs that write a third render target: the form has room for two, so the compiler refuses it and no pipeline can ask for it.
    not_applicable: usize,
    refused: BTreeMap<String, usize>,
    checked: usize,
    quad: usize,
    faults: Vec<String>,
}

/// (`quad_mask`, `dual_src_blend`): the forms a start makes of a pixel program; other programs have the first alone.
const VARIANTS: [(bool, bool); 4] = [(false, false), (true, false), (false, true), (true, true)];

/// Whether the program writes a render target behind the second.
fn writes_a_third_target(program: &NativeProgram) -> bool {
    let code = gfx10::decode(&program.code).expect("a program of the corpus");
    code.iter().any(|i| matches!(i.fields(program.wave64), gfx10::Fields::Exp { target: 2..=7, .. }))
}

fn one(container: &[u8], name: &str, variant: usize, seen: &Mutex<Seen>) {
    let (quad_mask, dual_src_blend) = VARIANTS[variant];
    let made = |check| {
        let o = SpirvOptions { quad_mask, dual_src_blend, ..options(check) };
        translate_selected_with(container, &o, Validation::Required).map(|s| s.translated.shader)
    };
    let results = [made(false), made(true)];
    let name = format!("{name} (quad mask {quad_mask}, dual source {dual_src_blend})");
    let mut seen = seen.lock().unwrap();
    seen.variants[variant] += 1;
    let [plain, checked] = match results {
        [Ok(a), Ok(b)] => [a, b],
        [Err(SelectError { error: SelectFailure::Refused { obligation, .. }, .. }), Err(SelectError { error: SelectFailure::Refused { obligation: other, .. }, .. })]
            if obligation == other =>
        {
            *seen.refused.entry(format!("quad mask {quad_mask}, dual source {dual_src_blend}: {obligation}")).or_default() += 1;
            return;
        }
        [a, b] => {
            let text = |r: Result<emit_spirv::SpirvShader, SelectError>| r.map_or_else(|e| e.to_string(), |_| "made".into());
            seen.faults.push(format!("{name}: {} without the check, {} with it", text(a), text(b)));
            return;
        }
    };
    seen.checked += usize::from(plain.spirv != checked.spirv);
    if plain.push_plan != checked.push_plan || plain.push_plan.is_none() {
        seen.faults.push(format!("{name}: the check changes the push plan"));
    }
    if plain.push_plan.as_ref().is_some_and(|plan| plan.side == Side::First) {
        match quad_mask_ps_under(container, options(false).interface) {
            Ok(quad) => match PushPlan::join(plain.push_plan, quad.push_plan) {
                Ok(_) => seen.quad += 1,
                Err(fault) => seen.faults.push(format!("{name}: our quad stage does not join: {fault:?}")),
            },
            Err(SelectFailure::Refused { obligation, .. }) => *seen.refused.entry(format!("quad stage: {obligation}")).or_default() += 1,
            Err(other) => seen.faults.push(format!("{name}: our quad stage: {other:?}")),
        }
    }
}

/// The file `TEST_CORPUS` names.
fn corpus() -> Vec<u8> {
    let path = std::env::var("TEST_CORPUS").expect("TEST_CORPUS names created-shaders.bin");
    std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn records(data: &[u8]) -> Vec<&[u8]> {
    let (mut records, mut at) = (Vec::new(), 8);
    while let Some(len) = data.get(at..at + 4) {
        let len = u32::from_le_bytes(len.try_into().unwrap()) as usize;
        records.push(&data[at + 4..at + 4 + len]);
        at += 4 + len;
    }
    records
}

/// Programs with a read through a root view that the title's data alone bounds, held on lists by hand until the compiler bounded such reads.
const OPEN: [u64; 28] = [
    0x024bb426570bd221, 0x2db225a59eea5c81, 0x35574927c503c9f4, 0x35f67925cee1868a, 0x3a3ff7692fa707e9, 0x3c4e95b4ef73b703, 0x414e3e0e24e69883,
    0x49c2ee5f1a758bf0, 0x4a9de2d247c21f6a, 0x4e35b816f2f91d68, 0x538b82d4b81212e9, 0x5d627391703fcb4c, 0x608ea2207e0024cb, 0x615dc441878b0f8e,
    0x632920c79f26d5cc, 0x6afab03d484fdba3, 0x6b8abbc9300edf6f, 0x8157a974717876a9, 0x8921ce26b5ec9a83, 0x95a280f62e6feedf, 0xa47957bd190d900c,
    0xa62abba7a1c35478, 0xaf0a1f18b87d1db0, 0xb3ba0ef9ee352720, 0xcc03e2a011670101, 0xdfafaf385b2f94e8, 0xebe1bce99c0003b7, 0xec6e4c363cf9ef2b,
];
/// Reads past the end of a root view too, but never past the zeros behind it: it needs no bound.
const NEAR: u64 = 0xb158a04bf23afd41;

/// Without the bound each of [`OPEN`] counts such a read. That the count sees one at all is
/// `v2::opt::post::push_plan::tests::reads_that_can_pass_the_zeros_behind_a_root_view_are_counted`, on planted ones.
#[test]
#[ignore = "translates programs of the local created-shaders.bin corpus"]
fn no_read_through_a_root_view_can_leave_the_cards_memory() {
    let data = corpus();
    let mut far = BTreeMap::new();
    for container in records(&data) {
        let name = console_abi::hash(&Container::parse(container).unwrap());
        if OPEN.contains(&name) || name == NEAR {
            let made = translate_selected_with(container, &options(false), Validation::Skip).unwrap().translated.shader;
            far.insert(name, made.push_plan.unwrap().far_root_reads);
        }
    }
    assert_eq!(far.len(), OPEN.len() + 1, "not all are in the corpus");
    let open: Vec<_> = far.iter().filter(|&(_, &reads)| reads != 0).map(|(name, reads)| format!("{name:016x}: {reads}")).collect();
    assert!(open.is_empty(), "{} programs have reads nothing bounds: {open:?}", open.len());
}

/// `TEST_CORPUS` is the file, `TEST_STRIDE` takes every n-th program.
#[test]
#[ignore = "translates programs of the local created-shaders.bin corpus"]
fn corpus_programs_take_the_check_and_our_quad_stage() {
    let stride = std::env::var("TEST_STRIDE").map_or(1, |s| s.parse().expect("TEST_STRIDE is a number"));
    let data = corpus();
    let records = records(&data);
    let records: Vec<&[u8]> = records.into_iter().step_by(stride).collect();
    let (next, seen) = (AtomicUsize::new(0), Mutex::new(Seen::default()));
    let worker = || {
        while let Some(container) = records.get(next.fetch_add(1, Ordering::Relaxed)) {
            let parsed = Container::parse(container).unwrap_or_else(|e| panic!("a record of the corpus: {e}"));
            let name = format!("{:016x}", console_abi::hash(&parsed));
            let pixel = v2_program(&parsed).ok().filter(|p| p.stage == HwStage::Ps);
            let single_source_only = pixel.as_ref().is_some_and(writes_a_third_target);
            seen.lock().unwrap().programs += 1;
            for variant in 0..if pixel.is_some() { VARIANTS.len() } else { 1 } {
                if VARIANTS[variant].1 && single_source_only {
                    seen.lock().unwrap().not_applicable += 1;
                } else {
                    one(container, &name, variant, &seen);
                }
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 0..5 {
            std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(scope, worker).unwrap();
        }
    });
    let seen = seen.into_inner().unwrap();
    println!("{} programs, variants {:?}, {} dual source forms not applicable (a third target): {} pick, {} first stages join our quad stage, refused {:#?}", seen.programs, seen.variants, seen.not_applicable, seen.checked, seen.quad, seen.refused);
    assert_eq!(seen.faults, [""; 0]);
    assert!(!seen.refused.keys().any(|why| why.contains("effect trace")), "an export or access was lost on the way: {:?}", seen.refused);
    assert!(seen.checked > 0 && seen.quad > 0, "nothing was tested");
}

#[test]
fn the_check_needs_records() {
    let asked = |check_picks, interface| {
        let o = SpirvOptions { interface, ..options(check_picks) };
        v2_options(&o).map(|o| o.check_picks).map_err(|e| matches!(e, SelectFailure::Options(_)))
    };
    let records = Some(ShaderInterface::Records { k_high: 0 });
    assert_eq!([asked(false, records), asked(true, records)], [Ok(false), Ok(true)]);
    assert_eq!([false, true].map(|check| asked(check, None)), [Err(true); 2]);
}
