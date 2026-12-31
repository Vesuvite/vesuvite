use vesuvite_gpu_abi::HostBackend as _;
use vesuvite_gpu_abi::identity::CacheModeSet;
use vesuvite_gpu_abi::push_plan::{RootKind, Side, StagePlan, Wanted, What, place_roots};
use vesuvite_shader::HwStage;

use super::super::host::tests::cached_stage;
use super::super::host::{HostPipeline, note_not_made, sidecar};
use super::super::prepare::tests::{PersistedBinaryStore, StatefulHostBackend};
use super::super::{SpirvBytes, Translated};
use super::*;

const RECORDS: ShaderInterface = ShaderInterface::Records { k_high: 0 };
const ROOTS: [(u8, RootKind); 2] = [(0, RootKind::Table), (1, RootKind::Table)];

/// [`a_run`] on a card whose addresses are `k_high` off.
pub(crate) fn run_on(k_high: u32) -> Result<Run, Why> {
    Ok(Run { k_high })
}

/// A run with records.
pub(crate) fn a_run() -> Result<Run, Why> {
    run_on(0)
}

/// What the title creates of `shaders` in [`a_run`].
pub(crate) fn pending(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> super::super::make::Pending {
    super::super::make::Pending::new_in(a_run(), shaders, graphics)
}

/// For a shader that a test makes with what is translated of it: it is of a run on records, and of no title's program that anybody knows.
pub(crate) fn on_records(_stage: &'static str, hash: &str) -> Under {
    let name = format!("{hash}{}", driver_key_text(RECORDS));
    Under::Records(OfRecords { k_high: 0, name, reads_structure: OnceLock::new(), kept: Default::default(), refused: Default::default() })
}

/// What the sidecar of a stage on records says at the least. The type's own default names no interface, and such a sidecar is refused.
pub(crate) fn records_schema() -> vesuvite_gpu_abi::StageBindingSchema {
    vesuvite_gpu_abi::StageBindingSchema { interface: Some(RECORDS), ..Default::default() }
}

/// Of a `stage` that reads nothing of the title's.
pub(crate) fn stage_layout(stage: HwStage) -> Layout {
    let side = super::layout::side_of(stage).expect("a stage with a translation");
    Layout(StagePlan::seal(side, Vec::new(), Vec::new(), None, 0).expect("an empty plan"))
}

/// Of a pipeline that reads nothing of the title's.
pub(crate) fn a_layout(compute: bool) -> PipelineLayout {
    Layout::join(&stage_layout(if compute { HwStage::Cs } else { HwStage::Vs }), None).expect("one stage")
}

/// The compiler refuses the program of `code`, so its pipelines have no records form. Before the first of them is created.
pub(crate) fn refuse(stage: &'static str, code: &[u8]) {
    super::super::shader(stage, code).records(0).note_refused(false, false, "refused for a test");
}

/// For a test of what makes its pipelines in the process's own run and needs no device's answer: true in a child process of its own whose run is [`a_run`], false in the parent once the child passed. `path`: the test's, from the crate on.
pub(crate) fn alone_in_a_run(path: &str) -> bool {
    let child = crate::test_child::run_in_isolated_child_with("VSV_TEST_IN_A_RUN", path, |_| ());
    if child {
        assert!(RUN.set(a_run()).is_ok(), "nobody asked before");
    }
    child
}

/// For a pipeline that a test makes in a process of its own: its run is [`a_run`] if the test has begun none. A process that asked before it had a run has no pipelines, which is said here and not at the first draw.
pub(crate) fn have_a_run() {
    if let Err(why) = RUN.get_or_init(a_run) {
        panic!("this process asked for its run before the test began one: {why}");
    }
}

/// What this process's own run chooses for the programs `stages`, by stage and hash.
pub(crate) fn choice_of(stages: &[(&'static str, &str)], quad: bool) -> Choice {
    chosen(run(), stages.iter().map(|(stage, hash)| shader(stage, hash)).collect(), None, quad).1
}

pub(crate) fn shader(stage: &'static str, hash: &str) -> Arc<Shader> {
    Arc::new(Shader {
        stage,
        hash: hash.to_owned(),
        container: Default::default(),
        translated: OnceLock::new(),
        quad: OnceLock::new(),
        dual_src: OnceLock::new(),
        quad_dual_src: OnceLock::new(),
        under: Default::default(),
    })
}

pub(crate) fn plan(side: Side, roots: &[(u8, RootKind)], entry: u16) -> StagePlan {
    let wanted = vec![Wanted { slot: 1, entry, what: What::Slot }];
    StagePlan::seal(side, place_roots(roots.iter().copied()).unwrap(), wanted, Some(0), 0).unwrap()
}

fn code(stage: HwStage, layout: Layout) -> Translated {
    let bytes: Vec<u8> = [0x0723_0203u32, 0x0001_0500, 0, 8, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    Translated { layout, spirv_bytes: Some(SpirvBytes::resident(Arc::from(bytes))), ..cached_stage(stage) }
}

/// Gives a shader the translations it would have: with `roots` in the plan under records.
pub(crate) fn translate(shader: &Arc<Shader>, roots: &[(u8, RootKind)]) {
    translate_on(0, shader, roots);
}

/// [`translate`] on a card whose addresses are `k_high` off.
pub(crate) fn translate_on(k_high: u32, shader: &Arc<Shader>, roots: &[(u8, RootKind)]) {
    let (stage, side) = match shader.stage {
        "vertex" => (HwStage::Vs, Side::First),
        "pixel" => (HwStage::Ps, Side::Pixel),
        _ => (HwStage::Cs, Side::Compute),
    };
    let _ = shader.records(k_high).translated.set(Some(code(stage, Layout(plan(side, roots, 3)))));
}

/// A shader whose title says `heap` of what it reads of the view heap; its code is nothing to run.
pub(crate) fn says_of_heap(stage: &'static str, hash: &str, heap: vesuvite_shader::FssmDynamicHeapAccess) -> Arc<Shader> {
    let says = shader(stage, hash);
    let _ = says.records(0).translated.set(Some(Translated { used: vec![heap.to_used_sentinel()], ..code(HwStage::Cs, stage_layout(HwStage::Cs)) }));
    says.records(0)
}

/// A shader whose plan has a read that can leave the card's memory.
pub(crate) fn open_reads(stage: &'static str, hash: &str) -> Arc<Shader> {
    let open = shader(stage, hash);
    let plan = StagePlan { far_root_reads: 1, ..plan(Side::First, &ROOTS, 3) };
    let _ = open.records(0).translated.set(Some(code(HwStage::Vs, Layout(plan))));
    open
}

/// What the shader cache keeps of `shader` has a push plan that breaks a rule. Before a pipeline is created of it, which looks.
pub(crate) fn keep_a_bad_plan(shader: &Shader) {
    let (stage, side) = match shader.stage {
        "vertex" => (HwStage::Vs, Side::First),
        "pixel" => (HwStage::Ps, Side::Pixel),
        _ => (HwStage::Cs, Side::Compute),
    };
    let mut plan = plan(side, &ROOTS, 3);
    plan.words[0].at += 1;
    let Under::Records(own) = &shader.under else { panic!("a program of the title's") };
    assert!(own.kept[0].set(Kept::Entry { stage, plan: Some(plan), roots: ROOTS.to_vec() }).is_ok(), "nobody looked before");
}

/// The first translation of `shader`, whose plan has so many reads that can leave the card's memory.
pub(crate) fn translate_with_far_reads(shader: &Shader, far_root_reads: u16) {
    let (stage, side) = match shader.stage {
        "vertex" => (HwStage::Vs, Side::First),
        "pixel" => (HwStage::Ps, Side::Pixel),
        _ => (HwStage::Cs, Side::Compute),
    };
    let _ = shader.translated.set(Some(code(stage, Layout(StagePlan { far_root_reads, ..plan(side, &ROOTS, 3) }))));
}

/// The request key of a pipeline with our replacement of program `hash`, whose records form is `digest`: every byte of its preimage is written out here.
pub(crate) fn a_request_key_names_the_form(hash: &str, digest: u64) {
    let driver = b"a layout";
    let title = u64::from_str_radix(hash, 16).expect("a hash").to_le_bytes();
    let preimage = [&b"vesuvite-req-v2"[..], b"key", &[0], &title, &[0, 0, 0], driver, &digest.to_le_bytes()].concat();
    let request = sidecar::RequestKey::of_layout("key", &[shader("compute", hash).records(0)], None, false, driver);
    assert_eq!(request.0, *blake3::hash(&preimage).as_bytes(), "{hash}");
}

fn backend() -> StatefulHostBackend {
    StatefulHostBackend::new(Arc::new(PersistedBinaryStore::default()), true)
}

fn build(backend: &StatefulHostBackend, shaders: &[Arc<Shader>], key: &str) -> Option<HostPipeline> {
    let graphics = (shaders[0].stage != "compute").then(|| Arc::new(GraphicsState::default()));
    HostPipeline::build_with_backend(backend, backend.capabilities(), shaders, graphics.as_ref(), false, Some(key)).map(|(made, _)| made)
}

fn creates(backend: &StatefulHostBackend) -> u64 {
    backend.live_graphics_creates.load(Ordering::Relaxed) + backend.live_compute_creates.load(Ordering::Relaxed)
}

#[test]
fn records_are_taken_only_where_they_run_here() {
    let unasked = || -> Result<u32, String> { panic!("the device is not asked") };
    assert_eq!(decide(None, || Ok(0)), Ok(0));
    let before = NO_RECORDS.get();
    assert!(matches!(decide(None, || Err("no final set".into())), Err(Why::Device("no final set"))));
    assert!(NO_RECORDS.get() > before);
    let before = NO_RECORDS.get();
    assert_eq!(decide(Some("no address"), unasked), Err(Why::Device("no address")), "the card said it at the start");
    assert!(NO_RECORDS.get() > before);
}

#[test]
fn without_records_a_pipeline_is_left_out() {
    let shaders = vec![shader("vertex", "1a00000000000001"), shader("pixel", "1a00000000000002")];
    for why in [Why::NotAsked, Why::Device("K is not 0")] {
        let (kept, choice) = chosen(Err(why), shaders.clone(), None, false);
        assert_eq!(choice, Choice::LeftOut(why));
        assert!(kept.iter().zip(&shaders).all(|(a, b)| Arc::ptr_eq(a, b)));
    }
}

#[test]
fn a_pipeline_is_of_one_interface_whichever_stage_is_refused() {
    let stages = || [shader("vertex", "1b00000000000001"), shader("pixel", "1b00000000000002")];
    let (all, choice) = chosen(a_run(), stages().to_vec(), None, false);
    assert_eq!((one(&all), choice), (Some(RECORDS), Choice::Records));
    for refused in 0..2 {
        let stages = stages();
        stages[refused].records(0).note_refused(false, false, "a sampler in a table");
        let (all, choice) = chosen(a_run(), stages.to_vec(), None, false);
        assert_eq!((one(&all), choice), (Some(RECORDS), Choice::LeftOut(Why::Refused("a sampler in a table"))));
        // From whichever side they come, the answer is of all of them.
        let records: Vec<_> = stages.iter().map(|s| s.records(0)).collect();
        let (all, again) = chosen(a_run(), records.clone(), None, false);
        assert!(again == choice && all.iter().zip(&records).all(|(a, b)| Arc::ptr_eq(a, b)));
    }
    let [vs, ps] = stages();
    assert_eq!(one(&[vs.records(0), ps]), None);
}

#[test]
fn each_reason_has_its_name() {
    let vs = shader("vertex", "1c00000000000001");
    let ps = shader("pixel", "1c00000000000002");
    let choose = |shaders: &[Arc<Shader>], quad, dual_src| choose_under(0, shaders, quad, dual_src);
    assert_eq!(choose(&[vs.clone(), ps.clone()], true, true), Choice::Records);
    assert_eq!(choose(&[shader("compute", "a5dcdb5ab74beaeb")], false, false), Choice::Records, "constants may be shorter than its reads");
    assert!(matches!(choose(&[shader("geometry", "1c00000000000003")], false, false), Choice::LeftOut(Why::Refused(_))));
    assert_eq!(choose(&[vs.clone()], false, false), Choice::Records);
    ps.records(0).note_refused(true, false, "helper lanes");
    assert_eq!(choose(&[ps.clone()], false, false), Choice::Records, "another variant was refused");
    assert_eq!(choose(&[ps], true, false), Choice::LeftOut(Why::Refused("helper lanes")));
}

#[test]
fn a_quad_mask_without_a_pixel_stage_takes_records_unless_our_stage_is_refused() {
    let choose = |container: Vec<u8>| {
        let first = Arc::new(Shader { container: Arc::new(container), ..Arc::into_inner(shader("vertex", "1c00000000000004")).unwrap() });
        let choice = choose_under(0, &[Arc::clone(&first)], true, false);
        (choice, first)
    };
    let whole = sidecar::test_containers::minimal_vs_container();
    let (choice, first) = choose(whole.clone());
    assert_eq!(choice, Choice::Records);
    let stage = quad_stage(&first.records(0)).expect("made");
    assert!(stage.push_plan.is_some());

    let mut nameless = whole;
    let at = nameless.windows(4).position(|tag| tag == b"OSG1").expect("an output signature");
    nameless[at..at + 4].copy_from_slice(b"none");
    assert!(matches!(choose(nameless).0, Choice::LeftOut(Why::Refused(why)) if why.contains("position")));
    assert_eq!(choose(b"no container".to_vec()).0, Choice::Records, "a fault is no refusal: its making says so");
}

#[test]
fn the_check_of_picks_is_in_the_keys_of_records() {
    use super::layout::key_bytes_with;
    assert_ne!(key_bytes_with(RECORDS, true), key_bytes_with(RECORDS, false));
    assert_eq!((key_bytes_with(RECORDS, false), key_bytes_with(None, true)), (key_bytes(RECORDS), Vec::new()));
}

#[test]
fn a_variant_the_compiler_refused_rules_out_itself_and_no_other() {
    let shaders = [shader("vertex", "1d00000000000001"), shader("pixel", "1d00000000000002")];
    let choose = |quad, dual_src| choose_under(0, &shaders, quad, dual_src);
    shaders[1].records(0).note_refused(false, false, "itself");
    assert_eq!(choose(false, false), Choice::LeftOut(Why::Refused("itself")));
    assert_eq!((choose(true, false), choose(false, true)), (Choice::Records, Choice::Records));
    shaders[1].records(0).note_refused(true, false, "helper lanes");
    assert_eq!(choose(true, false), Choice::LeftOut(Why::Refused("helper lanes")));
    assert_eq!(choose(false, true), Choice::Records);
}

/// The four aliases and the request key of a pipeline, found without a translation.
fn aliases(shaders: &[Arc<Shader>], g: &GraphicsState) -> [[u8; 32]; 4] {
    aliases_in(shaders, g, CacheModeSet::EMPTY)
}

fn aliases_in(shaders: &[Arc<Shader>], g: &GraphicsState, mode: CacheModeSet) -> [[u8; 32]; 4] {
    let pre = sidecar::PreRastRequestKey::of(shaders, g, &Default::default()).unwrap();
    let frag = sidecar::FragRequestKey::of(shaders, g, false).unwrap();
    [
        sidecar::alias_of_pending("key", shaders, Some(g), false, mode),
        sidecar::pre_stage_alias(&pre, mode),
        sidecar::frag_stage_alias(&frag, mode),
        sidecar::frag_ps_alias(frag.ps_hash.as_deref(), mode),
    ]
}

/// A plain final set moves the pipelines to other binaries.
#[test]
fn a_plain_final_set_gives_aliases_of_their_own() {
    use vesuvite_gpu_abi::identity::CacheModeBit;
    let g = GraphicsState::default();
    let records = [shader("vertex", "1f00000000000001"), shader("pixel", "1f00000000000002")].map(|s| s.records(0));
    let buffers = CacheModeSet::EMPTY.with_bit(CacheModeBit::Descbuf, true);
    let plain = buffers.with_plain_records(true);
    let (before, after) = (aliases_in(&records, &g, buffers), aliases_in(&records, &g, plain));
    assert!(before.iter().zip(&after).all(|(a, b)| a != b), "each of the four");
    assert_eq!(after, aliases_in(&records, &g, CacheModeSet::EMPTY), "as on a device whose sets are all plain");
    let kept = [false, true].map(|plain| super::layout::kept_name_text_of(RECORDS, plain));
    assert_ne!(kept[0], kept[1], "the list of warmed pipelines and the blobs");
}

#[test]
fn no_alias_of_one_k_is_served_to_the_other() {
    let g = GraphicsState::default();
    let of = |k_high| [shader("vertex", "1e00000000000001"), shader("pixel", "1e00000000000002")].map(|s| s.records(k_high));
    let (records, other_k) = (of(0), of(1));
    let all = [aliases(&records, &g), aliases(&other_k, &g)];
    assert_eq!(all.iter().flatten().collect::<HashSet<_>>().len(), 8);
    let frag = |shaders: &[Arc<Shader>]| sidecar::FragRequestKey::of(shaders, &g, false).unwrap();
    assert_ne!(frag(&records), frag(&other_k), "the queue of quad libraries holds them apart too");
    assert_ne!(frag(&records[..1]), frag(&other_k[..1]), "a pipeline without a pixel stage");
}

#[test]
fn a_layout_is_made_of_a_plan_that_holds_or_not_at_all() {
    let good = plan(Side::Compute, &ROOTS, 3);
    let of = |interface: Option<ShaderInterface>, stage, plan: Option<&StagePlan>, roots: &[(u8, RootKind)]| Layout::of(interface, stage, plan, roots);
    assert_eq!(of(Some(RECORDS), HwStage::Cs, Some(&good), &ROOTS), Ok(Layout(good.clone())));
    assert!(of(Some(RECORDS), HwStage::Cs, None, &ROOTS).is_err(), "a translation without its plan");
    for plan in [None, Some(&good)] {
        assert!(of(None, HwStage::Cs, plan, &ROOTS).is_err(), "no interface, which nobody binds");
    }
    assert!(of(Some(RECORDS), HwStage::Ps, Some(&good), &ROOTS).is_err(), "the plan of another stage");
    assert!(of(Some(RECORDS), HwStage::Cs, Some(&good), &ROOTS[..1]).is_err(), "the plan of another program");
    let mut broken = good;
    broken.words[0].at += 1;
    assert!(of(Some(RECORDS), HwStage::Cs, Some(&broken), &ROOTS).is_err());
}

#[test]
fn root_words_are_those_of_the_signature_once_each() {
    use vesuvite_shader::{RootParam, RootType};
    let param = |root, slot, sgprs| RootParam { root, table_offset_dwords: 0, sgprs, base_register: 0, user_data: 0, slot };
    let layout = [
        param(RootType::Table, 0, 1),
        param(RootType::Table, 0, 1),
        param(RootType::Descriptor, 1, 2),
        param(RootType::Constants, 2, 13),
        param(RootType::ImmediateSampler, 3, 0),
        param(RootType::ResourceHeap, 0, 1),
    ];
    assert_eq!(vesuvite_shader::root_params(&layout), [(0, RootKind::Table), (1, RootKind::View), (2, RootKind::Constants(13))]);
    let long = vesuvite_shader::root_params(&[param(RootType::Constants, 0, 1000)]);
    assert!(place_roots(long).is_err(), "too many words are a fault and not cut off");
}

#[test]
fn a_pipeline_holds_the_joined_plan_of_its_stages() {
    let backend = backend();
    let shaders = [shader("vertex", "1f00000000000001"), shader("pixel", "1f00000000000002")];
    shaders.iter().for_each(|s| translate(s, &ROOTS));
    let records = shaders.each_ref().map(|s| s.records(0));
    let made = build(&backend, &records, "1f-both").expect("a pipeline under records");
    let plan = made.layout.plan();
    assert_eq!(plan.first, Some(self::plan(Side::First, &ROOTS, 3)));
    assert_eq!(plan.pixel, Some(self::plan(Side::Pixel, &ROOTS, 3)));
    assert!(build(&backend, &shaders, "1f-both").is_none(), "the title's own programs make none");

    let mode = sidecar::cache_mode_of(&backend);
    let interface = |shaders: &[Arc<Shader>]| {
        let alias = sidecar::alias_of_pending("1f-both", shaders, Some(&GraphicsState::default()), false, mode);
        let kept = sidecar::decode(&backend.pipeline_binary_get_sidecar(&alias).expect("a sidecar")).unwrap();
        kept.stages.iter().map(|s| s.schema.interface).collect::<Vec<_>>()
    };
    assert_eq!(interface(&records), vec![Some(RECORDS); 2]);

    let cs = shader("compute", "1f00000000000003");
    translate(&cs, &ROOTS);
    let made = build(&backend, &[cs.records(0)], "1f-compute").expect("a compute pipeline under records");
    assert_eq!(made.layout.plan().first, Some(self::plan(Side::Compute, &ROOTS, 3)));
}

#[test]
fn plans_that_do_not_join_make_no_pipeline() {
    let backend = backend();
    let shaders = [shader("vertex", "2000000000000001"), shader("pixel", "2000000000000002")];
    translate(&shaders[0], &ROOTS);
    translate(&shaders[1], &[ROOTS[0], ROOTS[1], (2, RootKind::View)]);
    let records = shaders.each_ref().map(|s| s.records(0));
    assert!(matches!(at_creation(&records, None, false), AtCreation::Fault(why) if why.contains("Roots")), "known where the title creates it");
    let before = PLAN_FAULTS.get();
    assert!(build(&backend, &records, "20-roots").is_none());
    assert!(PLAN_FAULTS.get() > before);
    let mixed = [records[0].clone(), shaders[1].clone()];
    assert!(build(&backend, &mixed, "20-mixed").is_none(), "two interfaces");
    assert_eq!(creates(&backend), 0, "the card was not asked");
}

#[test]
fn a_stage_refused_while_it_is_made_keeps_the_whole_pipeline_from_being_made() {
    let backend = backend();
    let shaders = [shader("vertex", "2100000000000001"), shader("pixel", "2100000000000002")];
    translate(&shaders[0], &ROOTS);
    let (records, choice) = chosen(a_run(), shaders.to_vec(), None, false);
    assert_eq!(choice, Choice::Records, "nothing is known of the pixel stage yet");
    assert_eq!(at_creation(&records, None, false), AtCreation::Unknown);
    records[1].note_refused(false, false, "a table entry at a computed index");
    assert_eq!(why_not_made(&records, None, false), Some(Why::Refused("a table entry at a computed index")), "what a draw is told");
    assert!(build(&backend, &records, "21-refused").is_none());
    assert_eq!(creates(&backend), 0, "the card was not asked");
    let (_, choice) = chosen(a_run(), shaders.to_vec(), None, false);
    assert_eq!(choice, Choice::LeftOut(Why::Refused("a table entry at a computed index")), "known from now on");
}

/// A bind has no room for more, and would drop the draw.
#[test]
fn more_constants_with_an_end_than_a_bind_sets_right_make_no_pipeline_of_one_stage_nor_of_a_pair() {
    let backend = backend();
    let asks = |shader: &Arc<Shader>, side, stage, ends: usize| {
        let wanted = (0..ends as u16).map(|entry| Wanted { slot: 1, entry, what: What::Check { end: 16 } }).collect();
        let plan = StagePlan::seal(side, place_roots(ROOTS).unwrap(), wanted, None, 0).unwrap();
        assert_eq!(vesuvite_gpu_abi::records_limits::ends(&plan), ends);
        let _ = shader.records(0).translated.set(Some(code(stage, Layout(plan))));
    };
    let left_out = Choice::LeftOut(Why::TooManyChecks);
    for (i, (first, pixel, wanted)) in [(20, 12, Choice::Records), (20, 13, left_out), (33, 0, left_out), (0, 33, left_out)].into_iter().enumerate() {
        let shaders = [shader("vertex", &format!("2a0000000000001{i}")), shader("pixel", &format!("2a0000000000002{i}"))];
        // As the title creates it in a new cache: nothing is known yet, and the maker finds out.
        let (records, before) = chosen(a_run(), shaders.to_vec(), None, false);
        assert_eq!(before, Choice::Records);
        asks(&shaders[0], Side::First, HwStage::Vs, first);
        asks(&shaders[1], Side::Pixel, HwStage::Ps, pixel);
        let made = build(&backend, &records, &format!("2a-{i}"));
        assert_eq!(made.is_some(), wanted == Choice::Records, "{first} and {pixel}");
        assert_eq!(chosen(a_run(), shaders.to_vec(), None, false).1, wanted, "{first} and {pixel}, known from now on");
    }
}

#[test]
fn a_records_stage_that_was_not_translated_is_no_refusal() {
    let backend = backend();
    let cs = shader("compute", "2200000000000001");
    let _ = cs.records(0).translated.set(None);
    assert!(matches!(at_creation(&[cs.records(0)], None, false), AtCreation::Fault(_)));
    assert!(build(&backend, &[cs.records(0)], "22-fault").is_none());
    assert_eq!(why_not_made(&[cs.records(0)], None, false), Some(Why::PlanFault));
    assert_eq!(creates(&backend), 0);
}

#[test]
fn a_pipeline_that_is_not_made_is_said_once_a_reason_and_key() {
    let shaders = [shader("vertex", "2300000000000001")];
    let say = |reason, key| note_not_made(reason, Some(key), &shaders);
    assert_eq!([say("a", "23-one"), say("a", "23-one"), say("a", "23-two"), say("b", "23-one")], [true, false, true, true]);
    let kept = vesuvite_core::faults::snapshot().iter().any(|row| row.name == "not_made" && row.count >= 3);
    assert!(kept, "and counted");
}

#[test]
fn the_counts_name_every_reason() {
    let mut tally = Tally::default();
    tally.change("a", Choice::Records);
    tally.change("b", Choice::LeftOut(Why::Replacement));
    tally.change("c", Choice::LeftOut(Why::Replacement));
    let line = tally.counts.line();
    assert!(line.starts_with("shader_interface[records=1 left_out=2 why=[a replaced stage 2] open_reads=0 plan_faults="), "{line}");
    tally.change("a", Choice::LeftOut(Why::Refused("helper lanes")));
    assert!(tally.counts.line().starts_with("shader_interface[records=0 left_out=3 why=[a replaced stage 2, refused: helper lanes 1]"));
    tally.change("d", Choice::LeftOut(Why::OpenReads));
    (0..2).for_each(|_| tally.change("e", Choice::LeftOut(Why::NotAsked)));
    assert!(tally.counts.line().starts_with("shader_interface[records=0 left_out=6 why=["), "each time, as it has no key: {}", tally.counts.line());
    assert!(tally.counts.line().contains("] open_reads=1 "), "{}", tally.counts.line());
}

#[test]
fn a_program_takes_records_unless_its_reads_can_leave_the_cards_memory() {
    let choose = |shaders: &[Arc<Shader>], quad, dual_src| choose_under(0, shaders, quad, dual_src);
    let (vs, other) = (shader("vertex", "2f00000000000001"), shader("pixel", "2f00000000000002"));
    for (quad, dual_src) in [(false, false), (true, false), (false, true), (true, true)] {
        assert_eq!(choose(&[vs.clone(), other.clone()], quad, dual_src), Choice::Records);
    }
    let open = open_reads("vertex", "2f00000000000005");
    for shaders in [&[open.clone(), other.clone()][..], &[open]] {
        assert_eq!(choose(shaders, false, false), Choice::LeftOut(Why::OpenReads), "with any partner");
    }
    other.records(0).note_refused(false, false, "helper lanes");
    assert_eq!(choose(&[vs, other], false, false), Choice::LeftOut(Why::Refused("helper lanes")));
}

/// Nobody named it anywhere: the title made it a moment ago.
#[test]
fn a_program_never_seen_before_is_left_out_once_its_translation_shows_reads_that_can_leave_the_memory() {
    let backend = backend();
    let shaders = [shader("vertex", "3a00000000000001"), shader("pixel", "3a00000000000002")];
    let run = a_run();
    let (records, before) = chosen(run, shaders.to_vec(), None, false);
    assert_eq!((before, at_creation(&records, None, false)), (Choice::Records, AtCreation::Unknown), "nothing is known of it yet");
    translate(&shaders[1], &ROOTS);
    let open = StagePlan { far_root_reads: 1, ..plan(Side::First, &ROOTS, 3) };
    let _ = shaders[0].records(0).translated.set(Some(code(HwStage::Vs, Layout(open))));
    assert!(build(&backend, &records, "3a-open").is_none());
    assert_eq!(why_not_made(&records, None, false), Some(Why::OpenReads));
    assert_eq!(chosen(run, shaders.to_vec(), None, false).1, Choice::LeftOut(Why::OpenReads), "known from now on");
}

#[test]
fn a_replacement_that_does_not_come_through_its_first_use_makes_no_pipeline() {
    let title = shader("compute", "3b00000000000001");
    let records = [title.records(0)];
    let before = REPLACEMENT_LOST.get();
    records[0].replacement_refused();
    assert!(matches!(records[0].known(false, false), Known::Refused(_)));
    assert!(matches!(settled_already(&records, None, false, None), Err(Why::Refused(_))), "the pipeline that was on its way");
    assert!(matches!(chosen(a_run(), vec![title], None, false).1, Choice::LeftOut(Why::Refused(_))), "and the next one");
    assert_eq!(REPLACEMENT_LOST.get(), before + 1);
}

/// A compute module that does nothing.
fn empty_compute_module() -> Vec<u8> {
    use vesuvite_shader::emit_spirv::types::{cap, op};
    let mut words = vec![0x0723_0203u32, 0x0001_0600, 0, 16, 0];
    for (opcode, ops) in [
        (op::CAPABILITY, &[cap::SHADER][..]),
        (op::MEMORY_MODEL, &[0, 1]),
        (op::ENTRY_POINT, &[5, 3, u32::from_le_bytes(*b"main"), 0]),
        (op::EXECUTION_MODE, &[3, 17, 1, 1, 1]),
        (op::TYPE_VOID, &[1]),
        (op::TYPE_FUNCTION, &[2, 1]),
        (op::FUNCTION, &[1, 3, 0, 2]),
        (op::LABEL, &[4]),
        (op::RETURN, &[]),
        (op::FUNCTION_END, &[]),
    ] {
        words.push((ops.len() as u32 + 1) << 16 | u32::from(opcode));
        words.extend_from_slice(ops);
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn a_replacement_without_its_plan_makes_no_pipeline_even_if_it_was_chosen_for_records() {
    let container = sidecar::test_containers::minimal_cs_container();
    let name = "pipeline::interface::tests::a_replacement_without_its_plan_makes_no_pipeline_even_if_it_was_chosen_for_records";
    let in_child = crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_REPLACEMENT", name, |command| {
        let folder = crate::shader_cache::test_support::TempDir::new("records-replacement");
        let file = format!("{}.compute.spv", &blake3::hash(&container).to_hex()[..16]);
        std::fs::create_dir_all(&folder.0).unwrap();
        std::fs::write(folder.0.join(file), empty_compute_module()).unwrap();
        command.env("VSV_SHADER_REPLACE", &folder.0);
        folder
    });
    if !in_child {
        return;
    }
    let _device = crate::shader_cache::test_device::with_test_device(&crate::shader_cache::test_support::caps(1));
    crate::shader_replace::open().expect("the replacements folder");
    let cs = super::super::shader("compute", &container);
    let (all, choice) = chosen(a_run(), vec![cs.clone()], None, false);
    assert_eq!((one(&all), choice), (Some(RECORDS), Choice::LeftOut(Why::Replacement)));
    let backend = backend();
    let before = (PLAN_FAULTS.get(), REPLACEMENT_LOST.get());
    assert!(build(&backend, &[cs.records(0)], "25-replaced").is_none(), "had the choice let it through");
    assert_eq!((PLAN_FAULTS.get(), REPLACEMENT_LOST.get(), creates(&backend)), (before.0, before.1 + 1, 0));
}

/// A program whose replacement is retired, even where a file of it lies in the folder: the title's own runs. One of another program there, without a records form, keeps its pipelines from being made.
#[test]
fn a_program_whose_replacement_is_retired_is_made_of_the_titles_own() {
    const RETIRED: &str = "136986812880cead";
    const REPLACED: &str = "d3c330847c597f3c";
    let name = "pipeline::interface::tests::a_program_whose_replacement_is_retired_is_made_of_the_titles_own";
    let in_child = crate::test_child::run_in_isolated_child_with("VSV_TEST_RETIRED_REPLACEMENT", name, |command| {
        let folder = crate::shader_cache::test_support::TempDir::new("retired-replacement");
        std::fs::create_dir_all(&folder.0).unwrap();
        for hash in [RETIRED, REPLACED] {
            std::fs::write(folder.0.join(format!("{hash}.compute.spv")), empty_compute_module()).unwrap();
        }
        command.env("VSV_SHADER_REPLACE", &folder.0);
        folder
    });
    if !in_child {
        return;
    }
    let _device = crate::shader_cache::test_device::with_test_device(&crate::shader_cache::test_support::caps(1));
    crate::shader_replace::open().expect("the replacements folder");
    let of = |hash| {
        let container = Arc::new(sidecar::test_containers::minimal_cs_container());
        Arc::new(Shader { container, ..Arc::into_inner(shader("compute", hash)).unwrap() })
    };
    let [retired, replaced] = [of(RETIRED), of(REPLACED)];
    assert_eq!([&retired, &replaced].map(|cs| takes_replacement(cs, false, false)), [false, true]);
    assert_eq!(chosen(a_run(), vec![replaced], None, false).1, Choice::LeftOut(Why::Replacement));

    let (records, choice) = chosen(a_run(), vec![retired], None, false);
    assert_eq!(choice, Choice::Records);
    let backend = backend();
    let faults = PLAN_FAULTS.get();
    assert!(build(&backend, &records, "136986812880cead").is_some());
    assert_eq!((creates(&backend), PLAN_FAULTS.get()), (1, faults));
    assert!(records[0].translated().is_some_and(|made| !made.replaced), "the title's own program");
}

#[test]
fn a_real_translation_under_records_has_its_plan_or_a_named_refusal() {
    use sidecar::test_containers::{minimal_cs_container, minimal_ps_dual_target_container, minimal_vs_container};
    let _device = crate::shader_cache::test_device::with_test_device(&crate::shader_cache::test_support::caps(1));
    for (stage, container) in
        [("vertex", minimal_vs_container()), ("pixel", minimal_ps_dual_target_container()), ("compute", minimal_cs_container())]
    {
        let title = super::super::shader(stage, &container);
        let records = title.records(0);
        assert_eq!(records.known(false, false), Known::Unknown, "{stage}");
        let made = records.translated().is_some();
        match records.known(false, false) {
            Known::Layout(Layout(plan)) => assert!(made && plan.check().is_ok(), "{stage}"),
            Known::Refused(reason) => assert!(!made && !reason.is_empty(), "{stage}"),
            other => panic!("{stage}: {other:?}"),
        }
        assert!(title.translated().is_none(), "{stage}: the title's own has no code");
    }
}
