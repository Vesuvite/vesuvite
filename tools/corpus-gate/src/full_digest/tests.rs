use super::reflection::{of_selected, of_shader};
use super::*;
use crate::parity::base_options;
use vesuvite_gpu_abi::push_plan::{RootKind, Side, StagePlan, Wanted, What, place_roots};
use vesuvite_shader::emit::{StaticSampler, UserData};
use vesuvite_shader::emit_spirv::{
    FormBase, IoSemantic, LocalWaves, PsQuads, RootBinding, RootDescKind, SpirvCapabilities, SpirvForm,
    SpirvMeshInfo, SpirvShader, Substitution, TranslatedSpirv,
};
use vesuvite_shader::v2::contracts::{BarrierTrace, Convergence, EntryFp32Mode, Execution, Remap, WaveModel};
use vesuvite_shader::v2::ir::{ValueId, Width};
use vesuvite_shader::{CompilerProvenance, DbShaderControl, DepthPlan, LoopCap, RootType, Selected, ShaderError, TranslationIdentity};

fn semantic(row: u32) -> IoSemantic {
    IoSemantic {
        name: "TEXCOORD".to_string(),
        index: 1,
        kind: 0,
        comp: 9,
        row,
        col: 1,
        cols: 2,
        location: 4,
        component: 1,
        per_primitive: false,
        var_id: 77,
    }
}

fn plan(end: u32) -> StagePlan {
    let roots = place_roots([(1, RootKind::Table)]).expect("roots");
    StagePlan::seal(Side::Pixel, roots, vec![Wanted { slot: 1, entry: 0, what: What::Constant { end } }], None, 0).expect("plan")
}

fn shader() -> SpirvShader {
    SpirvShader {
        stage: HwStage::Ps,
        spirv: vec![0x0723_0203, 1, 2, 3],
        entry_point: "main",
        workgroup_size: Some([8, 8, 1]),
        required_subgroup_size: Some(32),
        mesh_info: Some(SpirvMeshInfo { max_vertices: 64, max_primitives: 126, topology: 2 }),
        capabilities: SpirvCapabilities(3),
        user_data: vec![UserData { index: 1, slot: 2, root: RootType::Table, dword: 0 }],
        samplers: vec![[1, 2, 3, 4]],
        static_samplers: vec![StaticSampler {
            filter: 1,
            address: [1, 2, 3],
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison: 0,
            border: 0,
            min_lod: 0.0,
            max_lod: 1.0,
        }],
        root_bindings: vec![RootBinding { kind: RootDescKind::Cbv, slot: 3 }],
        half_views: vec![(1, 2)],
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: vec![(0, 1, 2, 3)],
        input_semantics: vec![semantic(0)],
        output_semantics: vec![semantic(1)],
        prim_output_semantics: vec![semantic(2)],
        push_plan: None,
    }
}

fn selected() -> Selected {
    let options = vesuvite_shader::v2_options(&SpirvOptions { host_wave: Some(Width::W32), ..base_options() }).expect("options");
    Selected {
        compiler: CompilerProvenance::V2,
        translated: TranslatedSpirv {
            shader: shader(),
            form: SpirvForm {
                base: FormBase::Plain,
                local: LocalWaves::Off,
                lane_pairs: false,
                wave_wide: false,
                console_branches: false,
                stall_guard_off: false,
            },
            ps_quads: PsQuads::Live,
            substitution: Substitution::None,
        },
        translation_identity: Some(TranslationIdentity {
            compiler: CompilerProvenance::V2,
            entry_point: "main",
            options,
            execution: Execution {
                stage: HwStage::Ps,
                guest: Width::W64,
                effective: Width::W32,
                pinned: None,
                model: WaveModel::Native(Width::W32),
                logical: None,
                physical: None,
                remap: Remap::Identity,
                barriers: BarrierTrace(vec![]),
                convergence: Convergence::Maximal,
                maximal: true,
                quad_derivatives: false,
                fp32_mode: EntryFp32Mode::Unconstrained,
                depth: DepthPlan::of(HwStage::Ps, DbShaderControl(0), false),
            },
        }),
        loop_caps: vec![],
        uniform_left: vec![],
    }
}

/// Every digest differs from the untouched one and from every other.
fn all_apart<T>(make: impl Fn() -> T, digest: impl Fn(&T) -> String, edits: &[(&str, fn(&mut T))]) {
    let mut seen = BTreeMap::from([(digest(&make()), "untouched")]);
    for (name, edit) in edits {
        let mut value = make();
        edit(&mut value);
        if let Some(other) = seen.insert(digest(&value), name) {
            panic!("{name} gives the digest of {other}");
        }
    }
}

#[test]
fn a_changed_field_of_the_shader_changes_the_reflection_alone() {
    let edits: &[(&str, fn(&mut SpirvShader))] = &[
        ("stage", |s| s.stage = HwStage::Vs),
        ("entry_point", |s| s.entry_point = "other"),
        ("workgroup_size", |s| s.workgroup_size = None),
        ("required_subgroup_size", |s| s.required_subgroup_size = None),
        ("mesh_info", |s| s.mesh_info = None),
        ("capabilities", |s| s.capabilities = SpirvCapabilities(7)),
        ("user_data", |s| s.user_data[0].dword = 1),
        ("user_data root", |s| s.user_data[0].root = RootType::Descriptor),
        ("user_data other root", |s| s.user_data[0].root = RootType::Other(0x109)),
        ("samplers", |s| s.samplers[0][3] = 5),
        ("static_samplers", |s| s.static_samplers[0].max_lod = 2.0),
        ("static_samplers negative zero", |s| s.static_samplers[0].min_lod = -0.0),
        ("root_bindings", |s| s.root_bindings[0].kind = RootDescKind::Srv),
        ("half_views", |s| s.half_views[0].1 = 3),
        ("half_accesses", |s| s.half_accesses = 1),
        ("lds_meetings", |s| s.lds_meetings = [0, 1]),
        ("constant_reads", |s| s.constant_reads[0].3 = 4),
        ("input_semantics", |s| s.input_semantics[0].location = 5),
        ("output_semantics", |s| s.output_semantics[0].location = 5),
        ("prim_output_semantics", |s| s.prim_output_semantics[0].per_primitive = true),
        ("push_plan", |s| s.push_plan = Some(plan(16))),
        ("the end of a constant in it", |s| s.push_plan = Some(plan(32))),
    ];
    all_apart(shader, of_shader, edits);
    for (name, edit) in edits {
        let mut edited = shader();
        edit(&mut edited);
        assert_eq!(hash_spirv_words(&edited.spirv), hash_spirv_words(&shader().spirv), "{name}: the old digest sees nothing");
    }
}

#[test]
fn changed_words_change_the_code_alone() {
    let mut edited = shader();
    edited.spirv[3] = 4;
    assert_eq!(of_shader(&edited), of_shader(&shader()));
    assert_ne!(hash_spirv_words(&edited.spirv), hash_spirv_words(&shader().spirv));
}

#[test]
fn what_stands_beside_the_shader_is_seen_too() {
    fn execution(s: &mut Selected) -> &mut Execution {
        &mut s.translation_identity.as_mut().expect("identity").execution
    }
    all_apart(selected, of_selected, &[
        ("a field of the shader", |s| s.translated.shader.half_views = vec![]),
        ("form", |s| s.translated.form.lane_pairs = true),
        ("form base", |s| s.translated.form.base = FormBase::Widened),
        ("ps_quads", |s| s.translated.ps_quads = PsQuads::NotPixel),
        ("ps_quads fell back", |s| s.translated.ps_quads = PsQuads::FellBack(ShaderError::NotDxbc)),
        ("substitution", |s| s.translated.substitution = Substitution::Used),
        ("loop_caps", |s| s.loop_caps = vec![LoopCap { offset: 4, limit: 256 }]),
        ("loop cap limit", |s| s.loop_caps = vec![LoopCap { offset: 4, limit: 512 }]),
        ("identity", |s| s.translation_identity = None),
        ("identity entry point", |s| s.translation_identity.as_mut().expect("identity").entry_point = "other"),
        ("stage", |s| execution(s).stage = HwStage::Vs),
        ("guest", |s| execution(s).guest = Width::W32),
        ("effective", |s| execution(s).effective = Width::W64),
        ("pinned", |s| execution(s).pinned = Some(Width::W32)),
        ("model", |s| execution(s).model = WaveModel::Native(Width::W64)),
        ("model without a width", |s| execution(s).model = WaveModel::SplitExchange),
        ("the thread form", |s| execution(s).model = WaveModel::Threads),
        ("logical", |s| execution(s).logical = Some([1; 3])),
        ("physical", |s| execution(s).physical = Some([1; 3])),
        ("remap", |s| execution(s).remap = Remap::SplitScratch { bytes: 16 }),
        ("barriers", |s| execution(s).barriers = BarrierTrace(vec![ValueId(3)])),
        ("convergence", |s| execution(s).convergence = Convergence::Independent),
        ("maximal", |s| execution(s).maximal = false),
        ("quad_derivatives", |s| execution(s).quad_derivatives = true),
        ("fp32_mode", |s| execution(s).fp32_mode = EntryFp32Mode::Preserve),
        ("depth", |s| execution(s).depth = DepthPlan::of(HwStage::Ps, DbShaderControl(1 << 12), true)),
    ]);
}

#[test]
fn every_form_the_host_asks_for_has_its_own_options() {
    assert_eq!(Variant::of_stage(HwStage::Ps).len(), 4);
    let asked: Vec<_> = Variant::of_stage(HwStage::Ps)
        .iter()
        .map(|v| v.options(&base_options()).map(|o| (o.quad_mask, o.dual_src_blend)))
        .collect();
    assert_eq!(asked, [Some((false, false)), Some((true, false)), Some((false, true)), Some((true, true))]);
    for first in [HwStage::Vs, HwStage::Ms] {
        assert_eq!(Variant::of_stage(first), [Variant::Plain, Variant::QuadStage]);
    }
    assert_eq!(Variant::QuadStage.options(&base_options()), None);
    assert_eq!(Variant::of_stage(HwStage::Cs), [Variant::Plain]);
}

fn key(title_be: u64, variant: Variant) -> Key {
    Key { title_be, wave: 32, profile: "0f+exact".to_string(), variant }
}

fn made(code: &str, reflection: &str) -> Row {
    let hash = |s: &str| blake3::hash(s.as_bytes()).to_hex().to_string();
    Row::Made { code: hash(code), reflection: hash(reflection) }
}

fn table() -> Rows {
    Rows::from([
        (key(1, Variant::Plain), made("a", "ra")),
        (key(1, Variant::QuadMask), made("b", "rb")),
        (key(2, Variant::Plain), Row::Failed("REFUSED:Bind:a root".to_string())),
        (key(3, Variant::Plain), made("c", "rc")),
    ])
}

#[test]
fn a_difference_is_named_with_its_row_and_its_side() {
    let before = table();
    assert_eq!(compare(&before, &before, None), Comparison { compared: 3, refused_alike: 1, ..Comparison::default() });

    let mut now = table();
    now.insert(key(1, Variant::Plain), made("a", "other"));
    now.insert(key(1, Variant::QuadMask), made("other", "rb"));
    now.insert(key(2, Variant::Plain), Row::Failed("REFUSED:Bind:another".to_string()));
    now.remove(&key(3, Variant::Plain));
    now.insert(key(4, Variant::Plain), made("d", "rd"));
    let c = compare(&before, &now, None);
    let named: Vec<(u64, Variant, &str)> = c.differing.iter().map(|(k, w)| (k.title_be, k.variant, w.as_str())).collect();
    assert_eq!(named, [
        (1, Variant::Plain, "reflection"),
        (1, Variant::QuadMask, "code"),
        (2, Variant::Plain, "status REFUSED:Bind:a root -> REFUSED:Bind:another"),
        (3, Variant::Plain, "only in the file"),
        (4, Variant::Plain, "only in this run"),
    ]);
    assert_eq!((c.compared, c.refused_alike, c.missing, c.not_selected), (2, 0, 2, 0));
}

#[test]
fn a_partial_run_leaves_out_only_the_programs_it_did_not_select() {
    let before = table();
    let mut now = table();
    now.remove(&key(3, Variant::Plain));
    now.remove(&key(1, Variant::QuadMask));
    let c = compare(&before, &now, Some(&BTreeSet::from([1, 2])));
    assert_eq!((c.not_selected, c.missing), (1, 1));
    assert_eq!(c.differing, [(key(1, Variant::QuadMask), "only in the file".to_string())]);
}

#[test]
fn a_file_is_read_back_and_a_damaged_one_refused() {
    let text = render(&table(), &["corpus x".to_string()]);
    assert_eq!(parse(&text), Ok((table(), vec!["corpus x".to_string()])));
    let lines: Vec<&str> = text.lines().collect();
    let join = |lines: &[&str]| lines.join("\n");
    let doubled = join(&[&lines[..], &lines[lines.len() - 1..]].concat());
    let damaged = [
        ("no schema", join(&lines[1..])),
        ("no rows", join(&lines[..3])),
        ("a doubled row", doubled),
        ("a short digest", text.replacen(&hash_of(&table(), 1)[..], "ab", 1)),
        ("an unknown variant", text.replace("quad-mask", "quad-mush")),
        ("a digest beside a refusal", text.replace("REFUSED:Bind:a root\t-", &format!("REFUSED:Bind:a root\t{}", hash_of(&table(), 1)))),
    ];
    for (what, text) in damaged {
        assert!(parse(&text).is_err(), "{what}");
    }
}

fn hash_of(rows: &Rows, title_be: u64) -> String {
    match &rows[&key(title_be, Variant::Plain)] {
        Row::Made { code, .. } => code.clone(),
        Row::Failed(status) => panic!("{status}"),
    }
}

#[test]
fn a_file_of_another_wave_or_profile_is_the_callers_mistake() {
    assert_eq!(same_scope(&table(), &[32], "0f+exact"), Ok(()));
    assert!(same_scope(&table(), &[32, 64], "0f+exact").is_err());
    assert!(same_scope(&table(), &[32], "3f+exact").is_err());
}
