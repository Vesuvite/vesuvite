use super::emit_spirv::{PsQuads, SpirvOptions, Substitution};
use super::v2::contracts::{CompilerProvenance, HostKey, Phase, WaveModel};
use super::v2::ir::Width;
use super::{SelectError, SelectFailure};

fn host() -> HostKey {
    HostKey {
        device_uuid: [1; 16],
        pipeline_cache_uuid: [2; 16],
        vendor_id: 3,
        driver_id: 4,
        driver_version: 5,
    }
}

#[test]
fn v2_semantics_project_onto_public_kind_and_comp_numbering() {
    let rows: &[(&str, u8, u8, u8, u8)] = &[
        ("TEXCOORD", 0, 1, 0, 5),
        ("TEXCOORD", 0, 2, 0, 4),
        ("TEXCOORD", 0, 3, 0, 9),
        ("TEXCOORD", 0, 6, 0, 9),
        ("SV_Position", 1, 3, 3, 9),
        ("SV_IsFrontFace", 9, 1, 13, 5),
        ("SV_Target", 64, 3, 16, 9),
        ("SV_Target", 64, 1, 16, 5),
        ("SV_Depth", 65, 3, 17, 9),
        ("SV_Coverage", 66, 1, 14, 5),
        ("SV_ViewID", 23, 1, 28, 5),
    ];
    for &(name, kind, comp, want_kind, want_comp) in rows {
        let s = super::emit_spirv::IoSemantic::from(super::v2::contracts::Semantic {
            name: name.into(),
            index: 0,
            kind,
            comp,
            row: 0,
            col: 0,
            cols: 4,
            location: 0,
            component: 0,
            per_primitive: false,
            var_id: 0,
        });
        assert_eq!((s.kind, s.comp), (want_kind, want_comp), "{name} kind {kind} comp {comp}");
    }
    assert_eq!(super::public_io_kind(11), None, "tessellation factors have no public kind");
    assert_eq!(super::public_io_comp(0, 0), None, "unknown component types have no public comp");
}

#[test]
fn v2_vs_and_ms_varyings_link_to_ps_inputs_without_patches() {
    use super::emit_spirv::{IoSemantic, link_stage_io};
    for stages in [super::v2::vs_to_ps(), super::v2::ms_to_ps()] {
        let super::v2::LinkedStages { producer, ps_words, consumer } = stages;
        let producer: Vec<IoSemantic> = producer.into_iter().map(IoSemantic::from).collect();
        let consumer: Vec<IoSemantic> = consumer.into_iter().map(IoSemantic::from).collect();
        assert_eq!(link_stage_io(&[], &producer, &ps_words, &consumer).unwrap(), None);
        let moved: Vec<IoSemantic> = producer
            .iter()
            .cloned()
            .map(|s| match s.name.as_str() {
                "TEXCOORD" => IoSemantic { location: s.location + 4, ..s },
                _ => s,
            })
            .collect();
        let patched = link_stage_io(&[], &moved, &ps_words, &consumer).unwrap();
        assert!(patched.is_some(), "the TEXCOORD match is live, not skipped");
    }
}

#[test]
fn projection_preserves_loop_caps_bindings_and_exact_identity() {
    let output = super::v2::contract_tests::output();
    let key = output.cache_identity(host(), [3; 32], [4; 32]);
    let caps = output.loop_caps().to_vec();
    let projected = super::project_v2(output);
    assert_eq!(projected.cache_identity(host(), [3; 32], [4; 32]), key);
    assert_eq!(projected.loop_caps(), caps.as_slice());
    assert_eq!(projected.identity().compiler, CompilerProvenance::V2);
    assert_eq!(projected.identity().execution.model, WaveModel::LanePairs);
    let t = projected.view();
    assert!(t.form.lane_pairs);
    assert_eq!(t.ps_quads, PsQuads::NotPixel);
    assert_eq!(t.substitution, Substitution::None);
    assert_eq!(t.shader.workgroup_size, Some([64, 1, 1]));
    assert_eq!(t.shader.required_subgroup_size, Some(32));
}

fn v2_opts() -> SpirvOptions {
    SpirvOptions {
        compiler: CompilerProvenance::V2,
        host_wave: Some(Width::W32),
        interface: Some(super::ShaderInterface::Records { k_high: 0 }),
        ..SpirvOptions::default()
    }
}

#[test]
fn v2_options_maps_the_float_contract() {
    use super::FloatContract;
    assert_eq!(super::v2_options(&v2_opts()).unwrap().float, FloatContract::Exact);
    let relaxed = SpirvOptions { float_contract: FloatContract::NvObservation, ..v2_opts() };
    assert_eq!(super::v2_options(&relaxed).unwrap().float, FloatContract::NvObservation);
}

#[test]
fn v2_options_maps_robust_ssbo_loads_outside_switches_and_the_profile() {
    assert!(!SpirvOptions::default().robust_ssbo_loads);
    assert!(!super::v2_options(&v2_opts()).unwrap().robust_ssbo_loads);
    let robust = SpirvOptions { robust_ssbo_loads: true, ..v2_opts() };
    let (on, off) = (super::v2_options(&robust).unwrap(), super::v2_options(&v2_opts()).unwrap());
    assert!(on.robust_ssbo_loads);
    assert_eq!(on.target, off.target, "the 6-bit SPIR-V profile is untouched");
    assert_eq!(crate::v2::contracts::SpirvProfile::SLOTS, 64);
    assert!(super::SWITCHES.iter().all(|s| !s.contains("ROBUST")));
}

#[test]
fn v2_options_maps_seam_a_host_flags_independently_into_target() {
    let d = SpirvOptions::default();
    assert!(!d.zero_init_workgroup_memory && !d.host_isa_rdna2_aco && !d.float_controls_32_only);
    let base = super::v2_options(&v2_opts()).unwrap();
    let t = base.target;
    assert!(!t.zero_init_workgroup_memory && !t.host_isa_rdna2_aco && !t.float_controls_32_only);
    let cases = [
        (SpirvOptions { zero_init_workgroup_memory: true, ..v2_opts() }, [true, false, false]),
        (SpirvOptions { host_isa_rdna2_aco: true, ..v2_opts() }, [false, true, false]),
        (SpirvOptions { float_controls_32_only: true, ..v2_opts() }, [false, false, true]),
    ];
    for (opts, want) in cases {
        let on = super::v2_options(&opts).unwrap();
        let got = [
            on.target.zero_init_workgroup_memory,
            on.target.host_isa_rdna2_aco,
            on.target.float_controls_32_only,
        ];
        assert_eq!(got, want);
        assert_eq!(on.target.profile, t.profile, "the SPIR-V profile is untouched");
        let cleared = crate::v2::contracts::TargetCaps {
            zero_init_workgroup_memory: false,
            host_isa_rdna2_aco: false,
            float_controls_32_only: false,
            ..on.target
        };
        assert_eq!(cleared, t, "no other target field moves");
        assert_eq!(crate::v2::contracts::V2Options { target: t, ..on }, base);
    }
    for s in ["ZERO_INIT", "RDNA2", "ACO", "FLOAT_CONTROLS"] {
        assert!(super::SWITCHES.iter().all(|w| !w.contains(s)));
    }
}

#[test]
fn v2_options_take_records_alone() {
    use super::ShaderInterface;
    let k_7 = super::v2_options(&SpirvOptions { interface: Some(ShaderInterface::Records { k_high: 7 }), ..v2_opts() }).unwrap();
    let k_0 = super::v2_options(&v2_opts()).unwrap();
    assert_eq!((k_7.k_high, k_0.k_high), (7, 0));
    assert_eq!(k_7.target, k_0.target);
    let unnamed = SpirvOptions { compiler: CompilerProvenance::V2, host_wave: Some(Width::W32), ..SpirvOptions::default() };
    for none in [unnamed, SpirvOptions { interface: None, ..v2_opts() }] {
        let refused = super::translate_raw_selected(b"", &cs_program(&[0xbf81_0000]), &none).unwrap_err();
        assert!(matches!(refused.error, SelectFailure::Options(super::NO_INTERFACE)), "{refused}");
    }
}

fn cs_program(code: &[u32]) -> super::NativeProgram {
    super::NativeProgram {
        stage: super::HwStage::Cs,
        wave64: true,
        vgprs: 4,
        layout: Vec::new(),
        used: Vec::new(),
        io: super::StageIo::Cs(super::ComputeIo {
            rsrc2: 0,
            threads: [64, 1, 1],
        }),
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

#[test]
fn derivative_free_pixel_shader_projects_live_quads() {
    let ps = super::NativeProgram {
        stage: super::HwStage::Ps,
        wave64: true,
        vgprs: 4,
        layout: Vec::new(),
        used: Vec::new(),
        io: super::StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 0,
            db_shader_control: 0,
            patches: Vec::new(),
        },
        code: 0xbf81_0000u32.to_le_bytes().to_vec(),
    };
    let ok = super::translate_raw_selected(b"", &ps, &v2_opts())
        .unwrap_or_else(|e| panic!("bare s_endpgm PS: {e}"));
    assert_eq!(ok.compiler, CompilerProvenance::V2);
    assert_eq!(
        ok.translated.ps_quads,
        PsQuads::Live,
        "v2 never reports a pixel fallback"
    );
    let cs =
        super::translate_raw_selected(b"", &cs_program(&[0xbf81_0000]), &v2_opts()).unwrap();
    assert_eq!(cs.translated.ps_quads, PsQuads::NotPixel);
}

#[test]
fn translate_selected_routes_before_decode_and_never_falls_back() {
    let err = |r: Result<super::Selected, SelectError>| r.unwrap_err();
    let e = err(super::translate_selected(b"not a container", &v2_opts()));
    assert_eq!(e.compiler, CompilerProvenance::V2);
    assert!(matches!(
        e.error,
        SelectFailure::Input(super::ShaderError::NotDxbc)
    ));
    assert_eq!(SpirvOptions::default().compiler, CompilerProvenance::V2);
    let unset = SpirvOptions {
        host_wave: None,
        ..v2_opts()
    };
    let native = cs_program(&[0xbf81_0000]);
    let e = err(super::translate_raw_selected(b"", &native, &unset));
    assert!(matches!(
        e.error,
        SelectFailure::Options("host width unset")
    ));
    let ok = super::translate_raw_selected(b"", &native, &v2_opts())
        .unwrap_or_else(|e| panic!("bare s_endpgm CS: {e}"));
    assert_eq!(ok.compiler, CompilerProvenance::V2);
    let identity = ok.translation_identity.expect("v2 carries its identity");
    assert_eq!(identity.compiler, CompilerProvenance::V2);
    assert!(!ok.translated.shader.spirv.is_empty());
    let s_call = cs_program(&[0xBB00_0000, 0xbf81_0000]);
    let e = err(super::translate_raw_selected(b"", &s_call, &v2_opts()));
    assert_eq!(e.compiler, CompilerProvenance::V2, "a v2 refusal never falls back to v1");
    assert!(
        matches!(
            e.error,
            SelectFailure::Refused {
                phase: Phase::Lift,
                offset: Some(0),
                obligation: "s_call_b64",
            }
        ),
        "{e}"
    );
    let e = err(super::translate_raw_selected(
        b"",
        &cs_program(&[]),
        &v2_opts(),
    ));
    assert!(matches!(
        e.error,
        SelectFailure::Refused { .. } | SelectFailure::Input(_)
    ));
}

#[test]
fn v2_options_map_pins_by_host_width() {
    use super::emit_spirv::SubgroupPinStages as Pins;
    let o = SpirvOptions {
        pinnable_subgroup_stages: Some(Pins(Pins::CS)),
        pin64_stages: Some(Pins(Pins::PS)),
        maximal_reconvergence: true,
        quad_control: true,
        ftz32: true,
        ..v2_opts()
    };
    let t = super::v2_options(&o).unwrap().target;
    assert_eq!((t.pin32_stages, t.pin64_stages), (Pins::CS, Pins::PS));
    assert!(t.profile.quad_control() && t.profile.ftz32() && !t.profile.preserve32());
    assert_eq!(t.target_env, super::TargetEnv::Vulkan13);
    let w64 = SpirvOptions {
        host_wave: Some(Width::W64),
        ..o
    };
    let t = super::v2_options(&w64).unwrap().target;
    assert_eq!((t.pin32_stages, t.pin64_stages), (0, Pins::PS));
    let gcn = SpirvOptions {
        pin64_stages: None,
        ..w64
    };
    let t = super::v2_options(&gcn).unwrap().target;
    assert_eq!((t.pin32_stages, t.pin64_stages), (0, Pins::CS));
    let radv = SpirvOptions {
        pin32_stages: Some(Pins(Pins::CS | Pins::PS)),
        ..gcn
    };
    let t = super::v2_options(&radv).unwrap().target;
    assert_eq!((t.pin32_stages, t.pin64_stages), (Pins::CS | Pins::PS, Pins::CS));
}

#[test]
fn v2_quad_mask_matches_emit() {
    assert_eq!(crate::v2::contracts::HOST_QUAD_MASK, crate::emit::USER_QUAD_MASK);
}

#[test]
fn v2_loop_policy_and_report_match_emit() {
    use crate::v2::contracts as c;
    assert_eq!(c::DEFAULT_LOOP_LIMIT, crate::emit::DEFAULT_LOOP_LIMIT);
    assert_eq!(c::LOOP_REPORT_ENTRIES, crate::emit::LOOP_REPORT_ENTRIES);
    let body = (crate::emit::LoopReportReason::LoopBody as u32) << crate::emit::LOOP_REPORT_REASON_SHIFT;
    assert_eq!(c::LOOP_REPORT_LOOP_BODY, body);
    for (hash, offset) in [(0u64, 0u32), (0x0123_4567_89ab_cdef, 0x1f4), (u64::MAX, 0x0fff_ffff)] {
        let (at, words) = c::loop_report_entry(hash, offset);
        assert_eq!((at, words), crate::emit::loop_report_entry(hash, body | offset), "{hash:#x} {offset:#x}");
        let read = crate::emit::loop_report_read_with_reason(words);
        assert_eq!(read, Some((hash, crate::emit::LoopReportReason::LoopBody, offset)));
    }
    let mut dxbc = b"DXBC".to_vec();
    dxbc.extend([7u8; 16]);
    dxbc.extend([1, 0, 0, 0]);
    dxbc.extend(32u32.to_le_bytes());
    dxbc.extend(0u32.to_le_bytes());
    let container = super::Container::parse(&dxbc).expect("empty container");
    assert_eq!(super::report_hash(&dxbc), crate::console_abi::hash(&container));
    assert_eq!(super::report_hash(b"not a container"), 0);
    let o = super::v2_options(&v2_opts()).unwrap().loops;
    assert_eq!(o.limit, crate::emit::loop_limit());
    assert_eq!(o.report_slot, crate::emit::loop_report().then_some(vesuvite_gpu_abi::view_record::LOOP_REPORT_SLOT));
}

#[test]
fn build_digest_includes_toolchain_and_excludes_headers() {
    use super::build_digest;
    assert!(super::TOOLCHAIN.contains("rustc") && super::TOOLCHAIN.contains("TARGET="));
    let v2 = build_digest(CompilerProvenance::V2, &[]);
    assert_eq!(v2, build_digest(CompilerProvenance::V2, &[]));
    assert_ne!(v2, build_digest(CompilerProvenance::V2, &[b"profile"]));
    assert_ne!(
        build_digest(CompilerProvenance::V2, &[b"ab", b"c"]),
        build_digest(CompilerProvenance::V2, &[b"a", b"bc"])
    );
}

#[test]
fn root_reexports_cover_stage_io() {
    let io = super::StageIo::Cs(super::ComputeIo {
        rsrc2: 0,
        threads: [64, 1, 1],
    });
    let _: Option<(&super::PsInput, &super::VsInput, &super::VsOutput)> = None;
    let _: Option<(&super::ExportPatch, &super::MeshIo, &super::Usage)> = None;
    assert!(matches!(io, super::StageIo::Cs(_)));
}

#[test]
fn v2_container_console_abi_leaves_other_code_untouched() {
    let mut other = cs_program(&[0u32; 192]);
    other.code[0x1c4..0x1c8].copy_from_slice(&0x7E0A_0280u32.to_le_bytes());
    other.code[0x1c8..0x1cc].copy_from_slice(&0x7E0C_0280u32.to_le_bytes());
    let before = other.code.clone();
    super::apply_v2_container_console_abi(&mut other, Width::W32);
    super::apply_v2_container_console_abi(&mut other, Width::W64);
    assert_eq!(other.code, before, "only exact FNV-matched console-ABI programs are remapped");
    let rules = super::console_abi::RULES;
    assert_eq!(rules.len(), 13);
    assert!(rules[..2].iter().all(|r| r.len == 2880 && !r.every_host));
    assert!(rules[2].len == 768 && rules[2].every_host);
    assert!(rules[3..].iter().all(|r| r.every_host && (r.len == 12544 || r.len == 13120)));
    super::console_abi::apply(&mut other, Width::W32);
    super::console_abi::apply(&mut other, Width::W64);
    assert_eq!(other.code, before, "console_abi leaves unmatched code untouched");
}

fn minimal_cs_dxbc_container(code: &[u32]) -> Vec<u8> {
    minimal_cs_dxbc_container_with_roots(code, &[], &[])
}

fn minimal_cs_dxbc_container_with_roots(
    code: &[u32],
    layouts: &[(u32, u32, u32, u8, u8)],
    used: &[(u8, u8, u8, u8)],
) -> Vec<u8> {
    let record_start = 0x80usize;
    let layout_off = 0x120usize;
    let used_off = layout_off + layouts.len() * 20;
    let code_off = (used_off + used.len() * 20).max(0x160);
    let mut payload = vec![0u8; (code_off + code.len() * 4).max(0x180)];
    payload[0..8].copy_from_slice(&6u64.to_le_bytes());
    for at in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        payload[at..at + 8].copy_from_slice(&0xDEAD_BEEF_DEAD_BEEFu64.to_le_bytes());
    }
    payload[0x60..0x68].copy_from_slice(&(record_start as u64).to_le_bytes());
    payload[record_start..record_start + 8].copy_from_slice(&(code_off as u64).to_le_bytes());
    payload[record_start + 8..record_start + 16].copy_from_slice(&((code.len() * 4) as u64).to_le_bytes());
    payload[record_start + 0x14..record_start + 0x18].copy_from_slice(&(1u32 << 5).to_le_bytes());
    if !layouts.is_empty() {
        payload[record_start + 0x28..record_start + 0x30].copy_from_slice(&(layout_off as u64).to_le_bytes());
        payload[record_start + 0x38..record_start + 0x3c].copy_from_slice(&(layouts.len() as u32).to_le_bytes());
        for (i, &(root_type, user_sgprs, base_reg, first_ud, root_slot)) in layouts.iter().enumerate() {
            let at = layout_off + i * 20;
            payload[at..at + 4].copy_from_slice(&root_type.to_le_bytes());
            payload[at + 8..at + 12].copy_from_slice(&user_sgprs.to_le_bytes());
            payload[at + 12..at + 16].copy_from_slice(&base_reg.to_le_bytes());
            payload[at + 16] = first_ud;
            payload[at + 17] = root_slot;
        }
    }
    if !used.is_empty() {
        payload[record_start + 0x30..record_start + 0x38].copy_from_slice(&(used_off as u64).to_le_bytes());
        payload[record_start + 0x3c..record_start + 0x40].copy_from_slice(&(used.len() as u32).to_le_bytes());
        for (i, &(res_type, root_type, first_ud, root_slot)) in used.iter().enumerate() {
            let at = used_off + i * 20;
            payload[at] = res_type;
            payload[at + 1] = root_type;
            payload[at + 16] = 2;
            payload[at + 17] = first_ud;
            payload[at + 18] = root_slot;
        }
    }
    for (i, &w) in code.iter().enumerate() {
        payload[code_off + i * 4..code_off + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    let user_sgprs: u32 = layouts
        .iter()
        .map(|&(_, count, base, _, _)| base + count)
        .max()
        .unwrap_or(0);
    payload[record_start + 0x54 + 0x24..record_start + 0x54 + 0x28]
        .copy_from_slice(&(user_sgprs << 1).to_le_bytes());
    for (i, d) in [64u32, 1, 1].into_iter().enumerate() {
        let at = record_start + 0x54 + 0x28 + i * 4;
        payload[at..at + 4].copy_from_slice(&d.to_le_bytes());
    }
    let mut fssm = [b"FSSM".as_slice(), &0x101u32.to_le_bytes(), &(payload.len() as u64).to_le_bytes()].concat();
    fssm.extend_from_slice(&payload);
    let mut packed = vec![0u8; zlib_rs::compress_bound(fssm.len())];
    let (compressed, rc) = zlib_rs::compress_slice(&mut packed, &fssm, zlib_rs::DeflateConfig::new(3));
    assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    let mut xbch = [b"XBCH".as_slice(), &3u32.to_le_bytes(), &(compressed.len() as u64).to_le_bytes(), &(fssm.len() as u64).to_le_bytes()].concat();
    xbch.extend_from_slice(compressed);
    let mut dxil = vec![0u8; 0x30];
    dxil[0x18..0x1c].copy_from_slice(b"XDAT");
    for (off, val) in [(0x1c, 1u32), (0x20, 0x24), (0x24, 0x0d), (0x28, 0x30), (0x2c, xbch.len() as u32)] {
        dxil[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }
    dxil.extend_from_slice(&xbch);
    let total = 0x24 + 8 + dxil.len();
    let mut dxbc = [b"DXBC".as_slice(), &[0u8; 16], &[1, 0, 0, 0], &(total as u32).to_le_bytes(), &1u32.to_le_bytes(), &0x24u32.to_le_bytes(), b"DXIL", &(dxil.len() as u32).to_le_bytes()].concat();
    dxbc.extend_from_slice(&dxil);
    dxbc
}

#[test]
fn translate_selected_with_provenance_seals_compiler_verified_evidence() {
    let container = minimal_cs_dxbc_container(&[0xbf81_0000]);
    let (selected, provenance) = super::translate_selected_with_provenance(
        &container,
        &v2_opts(),
        super::Validation::Skip,
    )
    .unwrap_or_else(|e| panic!("bare s_endpgm container: {e}"));
    assert_eq!(selected.compiler, CompilerProvenance::V2);
    assert!(provenance.compiler_verified);
    assert_eq!(provenance.accesses.as_deref(), Some(&[][..]));
    assert_eq!(provenance.loop_cap_guards.as_deref(), Some(&[][..]));
    assert!(provenance.loop_caps.is_empty());
    assert_eq!(provenance.loop_caps, selected.loop_caps);
    assert!(!provenance.has_loop_back_edges);
    assert!(!provenance.has_loop_report);
}

#[test]
fn translate_raw_selected_with_provenance_seals_compiler_verified_evidence() {
    let native = cs_program(&[0xbf81_0000]);
    let (selected, provenance) = super::translate_raw_selected_with_provenance(
        b"",
        &native,
        &v2_opts(),
        super::Validation::Skip,
    )
    .unwrap_or_else(|e| panic!("bare s_endpgm raw CS: {e}"));
    assert_eq!(selected.compiler, CompilerProvenance::V2);
    assert!(provenance.compiler_verified);
    assert_eq!(provenance.accesses.as_deref(), Some(&[][..]));
    assert_eq!(provenance.loop_cap_guards.as_deref(), Some(&[][..]));
    assert!(provenance.loop_caps.is_empty());
    assert_eq!(provenance.loop_caps, selected.loop_caps);
    assert!(!provenance.has_loop_back_edges);
    assert!(!provenance.has_loop_report);
}

#[test]
fn translate_selected_with_provenance_covers_descriptor_access_and_emitted_loop_cap() {
    use super::v2::ir::{AccessRole, DescKind};
    // A table at s0 and a constant at s2.
    let layouts = [
        (3u32, 1u32, 0u32, 0u8, 0u8),
        (0u32, 1u32, 2u32, 2u8, 1u8),
    ];
    let used = [(3u8, 3u8, 0u8, 0u8)];

    // s_mov_b32 s1, 0; s_load_dwordx4 s[8:11], s[0:1], 0; s_waitcnt 0; buffer_store_dword v1, v0, s[8:11], 0 offen; s_endpgm
    let store = [0xbe81_0380, 0xf408_0200, 0xfa00_0000, 0xbf8c_0000, 0xe070_1000, 0x8002_0100, 0xbf81_0000];
    // v_mov_b32 v1, s2; store
    let desc_code = [&[0x7e02_0202][..], &store].concat();
    let desc_container = minimal_cs_dxbc_container_with_roots(&desc_code, &layouts, &used);
    let (desc_sel, desc_prov) = super::translate_selected_with_provenance(
        &desc_container,
        &v2_opts(),
        super::Validation::Skip,
    )
    .unwrap_or_else(|e| panic!("descriptor access container: {e}"));
    let plan = desc_sel.translated.shader.push_plan.as_ref().unwrap();
    assert!(plan.place(0, 0, vesuvite_gpu_abi::push_plan::Kind::Slot).is_some(), "fixture must lower a real descriptor access");
    assert!(desc_prov.compiler_verified);
    assert_eq!(
        desc_prov.accesses.as_deref(),
        Some(
            &[super::AccessProvenance {
                offset: 20,
                kind: DescKind::Buffer,
                role: AccessRole::Write,
                arms: vec![super::ProvenanceArm::Table { slot: 0, entry: 0 }],
                bounds_verified: true,
                non_uniform: false,
                storage: false,
                texel: None,
                depth: false,
                title_limit: None,
            }][..]
        )
    );
    assert_eq!(desc_prov.loop_cap_guards.as_deref(), Some(&[][..]));
    assert!(desc_prov.loop_caps.is_empty());
    assert!(!desc_prov.has_loop_back_edges);
    assert!(!desc_prov.has_loop_report);

    // Runtime-bounded loop: s4 = 0; do { s4 += 1; } while (s4 < s2); v_mov_b32 v1, s4; store
    let loop_code = [&[0xbe84_0380, 0x8004_8104, 0xbf04_0204, 0xbf85_fffd, 0x7e02_0204][..], &store].concat();
    let loop_container = minimal_cs_dxbc_container_with_roots(&loop_code, &layouts, &used);
    let (loop_sel, loop_prov) = super::translate_selected_with_provenance(
        &loop_container,
        &v2_opts(),
        super::Validation::Skip,
    )
    .unwrap_or_else(|e| panic!("loop-cap container: {e}"));
    assert!(!loop_sel.loop_caps.is_empty(), "fixture must emit a real loop cap");
    assert_eq!(loop_prov.loop_caps, loop_sel.loop_caps);
    assert!(loop_prov.has_loop_back_edges);
    assert!(loop_prov.compiler_verified);
    assert_eq!(
        loop_prov.accesses.as_deref(),
        Some(
            &[super::AccessProvenance {
                offset: 36,
                kind: DescKind::Buffer,
                role: AccessRole::Write,
                arms: vec![super::ProvenanceArm::Table { slot: 0, entry: 0 }],
                bounds_verified: true,
                non_uniform: false,
                storage: false,
                texel: None,
                depth: false,
                title_limit: None,
            }][..]
        )
    );
    let expected_has_report = super::v2_options(&v2_opts())
        .unwrap()
        .loops
        .report_slot
        .is_some();
    let expected_guards: Vec<super::LoopCapGuard> = loop_sel
        .loop_caps
        .iter()
        .map(|c| super::LoopCapGuard {
            offset: c.offset,
            limit: c.limit,
            has_report: expected_has_report,
        })
        .collect();
    assert_eq!(loop_prov.has_loop_report, expected_has_report);
    assert_eq!(
        loop_prov.loop_cap_guards.as_deref(),
        Some(expected_guards.as_slice())
    );
}

#[test]
fn pass_invalid_error_formats_into_select_failure_invalid() {
    let err = super::v2::contracts::V2Error::PassInvalid {
        phase: Phase::Optimize,
        pass: "opt::dce",
        round: 3,
        error: super::v2::ir::Invalid::Value(super::v2::ir::ValueId(11)),
    };
    let failure = SelectFailure::from(err);
    match failure {
        SelectFailure::Invalid(msg) => {
            assert_eq!(msg, "Optimize::opt::dce[r3]: Value(ValueId(11))");
        }
        other => panic!("expected SelectFailure::Invalid, got {other:?}"),
    }
}
