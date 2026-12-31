//! CPU tests of the translator selector, lock token and judging policy.

use super::oracle::*;
use vesuvite_shader::emit_spirv::{SpirvOptions, SpirvShader, SubgroupPinStages};
use vesuvite_shader::v2::ir::Width;
use vesuvite_shader::{CompilerProvenance, NativeProgram, SelectFailure};
use super::container::container;
use super::gpu::{GpuInfo, SpirvExtCaps};
use super::kernels::{Kernel, Variant};

mod selector_tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::*;
    use crate::asm::{op::S_ENDPGM, sopp};
    use crate::gpu::{DeviceFloatFacts, GpuRunError, GpuRunPhase, device_float_facts};

    const V2: CompilerProvenance = CompilerProvenance::V2;

    fn endpgm() -> Vec<u8> {
        container(&[sopp(S_ENDPGM, 0)], 64, 0)
    }

    fn pc_as_data() -> Vec<u8> {
        const S_GETPC_B64: u32 = 0x1f;
        let mut k = crate::kernels::K::new();
        k.a.push(crate::asm::sop1(S_GETPC_B64, 10, 0));
        k.store_s(10, "pc_lo");
        let k = k.kernel("pc_as_data", 64, 0, vec![Variant::plain()], Vec::new());
        container(&k.code, k.threads, k.lds_bytes)
    }

    fn panics<T>(f: impl FnOnce() -> T) -> bool {
        catch_unwind(AssertUnwindSafe(f)).is_err()
    }

    fn native() -> NativeProgram {
        NativeProgram {
            stage: vesuvite_shader::HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: vesuvite_shader::StageIo::Cs(vesuvite_shader::ComputeIo { rsrc2: 0, threads: [64, 1, 1] }),
            code: 0xbf81_0000u32.to_le_bytes().to_vec(),
        }
    }

    #[test]
    fn v2_is_the_only_selected_compiler() {
        assert_eq!(selected_compiler(), V2);
        assert_console_v2(V2, "selector_probe");
    }

    #[test]
    fn locked_options_force_the_compiler_and_fill_the_installed_wave() {
        let base = SpirvOptions { native_half: true, ftz32: true, ..Default::default() };
        let o = locked_options(&base, 32);
        assert_eq!((o.compiler, o.host_wave), (V2, Some(Width::W32)));
        assert!(o.native_half && o.ftz32, "unrelated options must pass through");
        assert_eq!(locked_options(&base, 64).host_wave, Some(Width::W64));
        assert_eq!(locked_options(&base, 0).host_wave, None);
        let agree = SpirvOptions { host_wave: Some(Width::W64), ..base };
        assert_eq!(locked_options(&agree, 64).host_wave, Some(Width::W64));
        assert!(panics(|| locked_options(&agree, 32)), "a contradicting host_wave must fail closed");
    }

    #[test]
    fn v2_provenance_and_refusals_never_retry() {
        let bytes = endpgm();
        with_translator(64, None, || {
            let v2 = select_locked(&bytes, &SpirvOptions::default(), 64).expect("v2 translates the endpgm kernel");
            assert_eq!((v2.compiler, v2.loop_caps.is_some()), (V2, true));
            let e = select_locked(&pc_as_data(), &SpirvOptions::default(), 64).expect_err("v2 refuses the PC-as-data kernel");
            assert_eq!(e.compiler, V2);
            assert!(matches!(e.error, SelectFailure::Refused { obligation: "program counter read as data", .. }), "{e}");
            let raw = select_raw_locked(b"", &native(), &SpirvOptions::default(), 64).expect("v2 translates the raw endpgm program");
            assert_eq!((raw.compiler, raw.loop_caps.is_some()), (V2, true));
        });
    }

    #[test]
    fn select_error_strings_are_the_display_text() {
        let e = with_translator(64, None, || select_locked(b"not a container", &SpirvOptions::default(), 64).unwrap_err());
        assert_eq!(select_error_string(&e), e.to_string());
        assert!(select_error_string(&e).starts_with("V2 compiler: "), "{}", select_error_string(&e));
    }

    #[test]
    fn already_locked_variant_does_not_take_the_lock() {
        let bytes = endpgm();
        let (plain, raw) = with_translator(64, None, || {
            (
                translate_selected_already_locked(&bytes, &SpirvOptions::default()).map(|p| p.compiler).map_err(|e| e.compiler),
                translate_raw_selected_already_locked(b"", &native(), &SpirvOptions::default()).map(|p| p.compiler).map_err(|e| e.compiler),
            )
        });
        assert_eq!(plain, Ok(V2));
        assert_eq!(raw, Ok(V2));
    }

    #[test]
    fn locked_entry_inside_with_translator_panics_instead_of_deadlocking() {
        let bytes = endpgm();
        assert!(panics(|| drop(with_translator(64, None, || translate_selected_in(64, None, &bytes, &SpirvOptions::default())))));
        assert!(panics(|| drop(with_translator(64, None, || translate_raw_selected_in(64, None, b"", &native(), &SpirvOptions::default())))));
        assert!(panics(|| with_translator(64, None, || with_translator(32, None, || ()))));
        assert_eq!(with_translator(64, None, || 7), 7, "the lock and the held flag must be released after the panic");
    }

    #[test]
    fn locked_token_serves_worker_threads_only_while_the_lock_is_held() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LockedToken>();
        let bytes = endpgm();
        assert!(panics(locked_token), "no token outside with_translator");
        let token = with_translator(64, None, || {
            let token = locked_token();
            std::thread::scope(|s| {
                let (via_token, direct) = s
                    .spawn(|| {
                        assert!(panics(locked_token), "a worker has no held flag of its own");
                        (
                            translate_selected_with(token, &bytes, &SpirvOptions::default()).map(|p| p.compiler).map_err(|e| e.compiler),
                            translate_raw_selected_with(token, b"", &native(), &SpirvOptions::default()).map(|p| p.compiler).map_err(|e| e.compiler),
                        )
                    })
                    .join()
                    .unwrap();
                let same_thread = translate_selected_already_locked(&bytes, &SpirvOptions::default()).map(|p| p.compiler).map_err(|e| e.compiler);
                assert_eq!(via_token, same_thread, "the token path shares locked_options with the already_locked path");
                assert_eq!(direct, Ok(V2));
            });
            token
        });
        assert!(panics(|| drop(translate_selected_with(token, &bytes, &SpirvOptions::default()))), "a token must not outlive its lock");
        with_translator(32, None, || assert!(panics(|| drop(translate_selected_with(token, &bytes, &SpirvOptions::default()))), "nor revive under the next lock"));
    }

    #[test]
    fn already_locked_entries_panic_outside_the_lock() {
        let bytes = endpgm();
        assert!(panics(|| drop(translate_selected_already_locked(&bytes, &SpirvOptions::default()))));
        assert!(panics(|| drop(translate_raw_selected_already_locked(b"", &native(), &SpirvOptions::default()))));
    }

    #[test]
    fn translate_container_routes_through_the_selector_and_reports_v2_strings() {
        translate_container("selector_probe", &endpgm(), 64).unwrap_or_else(|e| panic!("v2 must translate the endpgm kernel: {e}"));
        let e = translate_container("selector_garbage", b"not a container", 64).unwrap_err();
        assert!(e.starts_with("V2 compiler: "), "{e}");
    }

    #[test]
    fn options_carry_the_device_facts_and_the_selected_compiler() {
        let caps = SpirvExtCaps { maximal_reconvergence: true, quad_control: true, native_half: true, ftz32: true, preserve32: false, compute_derivative_group_linear: true, zero_init_workgroup_memory: false, host_wave: Some(Width::W32), pin32_stages: 0b1110_0000, pin64_stages: 0b1000_0000, k_high: 0, shared_bytes: 49_152 };
        let o = caps.options();
        assert_eq!((o.pin32_stages, o.pin64_stages), (Some(SubgroupPinStages(0b1110_0000)), Some(SubgroupPinStages(0b1000_0000))));
        assert_eq!((SpirvExtCaps::default().options().pin32_stages, SpirvExtCaps::default().options().pin64_stages), (Some(SubgroupPinStages(0)), Some(SubgroupPinStages(0))));
        assert_eq!((o.maximal_reconvergence, o.quad_control, o.native_half, o.ftz32, o.preserve32, o.host_wave), (true, true, true, true, false, Some(Width::W32)));
        assert!(o.compute_derivative_group_linear, "compute quads need the device's linear derivative group");
        assert!(!SpirvExtCaps::default().options().compute_derivative_group_linear);
        assert_eq!(o.compiler, selected_compiler());
        let shared = |a: u32, b: u32| SpirvExtCaps::common([a, b].map(|shared_bytes| SpirvExtCaps { shared_bytes, ..caps })).options().compute.shared_bytes;
        assert_eq!([o.compute.shared_bytes, shared(49_152, 65_536), shared(49_152, 0)], [49_152, 49_152, 16_384], "the least of the devices, and Vulkan's own least where one was not asked");
        assert!(!SpirvExtCaps { quad_control: true, ..Default::default() }.options().quad_control, "quad control needs maximal reconvergence");
        assert_eq!(SpirvExtCaps::default().options().host_wave, None);
        let other = SpirvExtCaps { native_half: false, ftz32: true, preserve32: true, compute_derivative_group_linear: false, host_wave: Some(Width::W64), pin32_stages: 0b0110_0000, pin64_stages: 0, ..caps };
        let common = SpirvExtCaps::common([caps, other]);
        assert_eq!((common.pin32_stages, common.pin64_stages), (0b0110_0000, 0), "pin masks intersect across devices");
        assert_eq!((common.native_half, common.ftz32, common.preserve32, common.compute_derivative_group_linear, common.host_wave), (false, true, false, false, None));
        assert!(SpirvExtCaps::common([caps, caps]).compute_derivative_group_linear);
        assert_eq!(SpirvExtCaps::common([caps, caps]).host_wave, Some(Width::W32));
        assert_eq!(SpirvExtCaps::common([]), SpirvExtCaps::default());
    }

    #[test]
    fn device_float_facts_follow_the_production_derivation() {
        use ash::vk::{self, ShaderFloatControlsIndependence as I};
        let all = vk::PhysicalDeviceFloatControlsProperties::default()
            .denorm_behavior_independence(I::ALL)
            .rounding_mode_independence(I::ALL)
            .shader_denorm_flush_to_zero_float32(true)
            .shader_denorm_preserve_float32(true)
            .shader_rounding_mode_rte_float32(true)
            .shader_denorm_preserve_float16(true)
            .shader_rounding_mode_rte_float16(true)
            .shader_signed_zero_inf_nan_preserve_float16(true);
        assert_eq!(device_float_facts(&all, true), DeviceFloatFacts { native_half: true, ftz32: true, preserve32: true });
        assert!(!device_float_facts(&all, false).native_half, "shaderFloat16 must be enabled");
        let none_independent = all.denorm_behavior_independence(I::NONE);
        assert_eq!(device_float_facts(&none_independent, true), DeviceFloatFacts::default());
        let only32 = all.denorm_behavior_independence(I::TYPE_32_ONLY).rounding_mode_independence(I::TYPE_32_ONLY);
        assert_eq!(device_float_facts(&only32, true), DeviceFloatFacts { native_half: false, ftz32: true, preserve32: true });
    }

    #[test]
    fn gpu_run_errors_display_exactly_their_detail() {
        for phase in [GpuRunPhase::Setup, GpuRunPhase::Dispatch, GpuRunPhase::Wait, GpuRunPhase::Readback, GpuRunPhase::Repeat] {
            let e = GpuRunError::new(phase, "wait: ERROR_DEVICE_LOST");
            assert_eq!((e.phase, e.to_string().as_str()), (phase, "wait: ERROR_DEVICE_LOST"));
        }
        let boxed: Box<dyn std::error::Error> = Box::new(GpuRunError::new(GpuRunPhase::Setup, "x"));
        assert_eq!(boxed.to_string(), "x");
    }
}

mod policy_tests {
    use super::*;
    use crate::asm::{GS_ALLOC_REQ, op::S_ENDPGM, s_sendmsg, sopp};
    use crate::container::{ms_container, ps_container};
    use crate::kernels::Variant;

    fn check(kind: AtomicKind, init: u32, args: Vec<(u32, u32)>) -> AtomicCheck {
        AtomicCheck { kind, init, active_lanes: (0..args.len()).collect(), args, final_slot: 1, prior_inactive: Vec::new() }
    }

    #[test]
    fn float_policies_match_nan_and_untouched_halves() {
        let nan = 0x7fc0_0001;
        assert!(Float32Expect { allowed_bits: vec![1], allow_nan: true }.matches(nan));
        assert!(!Float32Expect::exact(1).matches(nan));
        assert!(Float32Expect::exact(0x7f80_0000).matches(0x7f80_0000));
        assert!(!HalfExpect::exact(1).matches(0x7e01));
        assert!(HalfExpect { allowed_bits: vec![0x7e01], alu_result: true }.matches(0x7e01));
        assert!(!HalfExpect { allowed_bits: vec![0x7e01], alu_result: true }.matches(0x7e02));
        assert!(!HalfExpect { allowed_bits: vec![0x7e01], alu_result: true }.matches(0x7e00));
        let lo = Float16Expect { hi_dst: false, prior_untouched: 0xabcd, written: HalfExpect::exact(0x3c00) };
        assert!(lo.matches(0xabcd_3c00));
        assert!(!lo.matches(0xabce_3c00));
        let hi = Float16Expect { hi_dst: true, ..lo };
        assert!(hi.matches(0x3c00_abcd));
        assert!(!hi.matches(0x3c00_abce));
    }

    #[test]
    fn atomic_add_accepts_any_serialization_and_rejects_forged_olds() {
        let c = check(AtomicKind::Add, 10, vec![(1, 0), (2, 0), (4, 0)]);
        assert_eq!(verify_atomic_linearizable(&c, &[10, 11, 13], 17), Ok(()));
        assert_eq!(verify_atomic_linearizable(&c, &[16, 10, 12], 17), Ok(()));
        assert!(verify_atomic_linearizable(&c, &[10, 11, 14], 17).is_err());
        assert!(verify_atomic_linearizable(&c, &[10, 11, 13], 16).is_err());
    }

    #[test]
    fn atomic_wrxchg_and_cmpst_need_a_real_chain() {
        let x = check(AtomicKind::WrXchg, 5, vec![(7, 0), (8, 0), (9, 0)]);
        assert_eq!(verify_atomic_linearizable(&x, &[5, 7, 8], 9), Ok(()));
        assert_eq!(verify_atomic_linearizable(&x, &[8, 5, 7], 9), Ok(()));
        assert!(verify_atomic_linearizable(&x, &[5, 7, 7], 9).is_err());
        assert!(verify_atomic_linearizable(&x, &[5, 7, 9], 8).is_err());
        let c = check(AtomicKind::CmpSt, 1, vec![(1, 2), (2, 3), (9, 4)]);
        assert_eq!(verify_atomic_linearizable(&c, &[1, 2, 3], 3), Ok(()));
        assert!(verify_atomic_linearizable(&c, &[1, 2, 3], 2).is_err());
    }

    #[test]
    fn atomic_cycles_unreachable_from_init_are_rejected() {
        let x = check(AtomicKind::WrXchg, 1, vec![(2, 0), (3, 0), (2, 0), (3, 0)]);
        assert!(verify_atomic_linearizable(&x, &[1, 2, 3, 2], 3).is_ok());
        let forged = check(AtomicKind::WrXchg, 1, vec![(1, 0), (5, 0), (6, 0)]);
        assert!(verify_atomic_linearizable(&forged, &[1, 6, 5], 1).is_err());
    }

    #[test]
    fn atomic_inactive_lanes_and_empty_launches_keep_their_priors() {
        let mut c = check(AtomicKind::Or, 1, vec![(2, 0)]);
        c.active_lanes = vec![1];
        c.prior_inactive = vec![(0, 0xdead_beef)];
        assert_eq!(verify_atomic_linearizable(&c, &[0xdead_beef, 1], 3), Ok(()));
        assert!(verify_atomic_linearizable(&c, &[0, 1], 3).is_err());
        let empty = check(AtomicKind::Add, 4, Vec::new());
        assert_eq!(verify_atomic_linearizable(&empty, &[], 4), Ok(()));
        assert!(verify_atomic_linearizable(&empty, &[], 5).is_err());
    }

    #[test]
    fn signed_and_unsigned_min_max_fold_in_their_own_order() {
        let c = check(AtomicKind::MinI, 5, vec![(0xffff_ffff, 0), (3, 0)]);
        assert_eq!(verify_atomic_linearizable(&c, &[5, 0xffff_ffff], 0xffff_ffff), Ok(()));
        let u = check(AtomicKind::MaxU, 5, vec![(0xffff_ffff, 0), (3, 0)]);
        assert_eq!(verify_atomic_linearizable(&u, &[5, 0xffff_ffff], 0xffff_ffff), Ok(()));
    }

    #[test]
    fn atomic_sub_folds_by_subtracting_and_wraps() {
        let wrap = check(AtomicKind::Sub, 0, vec![(1, 0)]);
        assert_eq!(commutative_final(&wrap), Some(0u32.wrapping_sub(1)));
        assert_eq!(verify_atomic_linearizable(&wrap, &[0], 0xffff_ffff), Ok(()));
        assert!(verify_atomic_linearizable(&wrap, &[0], 1).is_err());
        let c = check(AtomicKind::Sub, 1, vec![(2, 0), (3, 0)]);
        assert_eq!(commutative_final(&c), Some(1u32.wrapping_sub(5)));
        assert_eq!(verify_atomic_linearizable(&c, &[1, 0xffff_ffff], 0xffff_fffc), Ok(()));
        assert_eq!(verify_atomic_linearizable(&c, &[0xffff_fffe, 1], 0xffff_fffc), Ok(()));
        assert!(verify_atomic_linearizable(&c, &[1, 3], 6).is_err());
    }

    fn info(name: &str, vendor: u32, wave: u32) -> GpuInfo {
        GpuInfo {
            name: name.into(),
            vendor,
            subgroup_size: wave,
            min_subgroup_size: wave,
            max_subgroup_size: wave,
            required_subgroup_size_stages: ash::vk::ShaderStageFlags::COMPUTE,
            has_graphics: false,
            has_mesh_shader: false,
            has_ray_query: false,
            has_khr_compute_derivatives: false,
            has_nv_compute_derivatives: false,
            has_compute_derivative_quads: false,
            has_compute_derivative_linear: false,
            has_maximal_reconvergence: false,
            has_quad_control: false,
            zero_init_workgroup_memory: false,
            max_compute_shared_bytes: 49_152,
            float_facts: crate::gpu::DeviceFloatFacts::default(),
        }
    }

    #[test]
    fn gpu_info_spirv_caps_forward_the_float_facts() {
        let mut radv = info("radv", crate::gpu::VENDOR_AMD, 64);
        let bare = radv.spirv_caps();
        assert_eq!((bare.ftz32, bare.preserve32, bare.native_half, bare.shared_bytes), (false, false, false, 49_152));
        radv.float_facts = crate::gpu::DeviceFloatFacts { native_half: true, ftz32: false, preserve32: true };
        let caps = radv.spirv_caps();
        assert_eq!((caps.native_half, caps.ftz32, caps.preserve32), (true, false, true));
        let options = caps.options();
        assert!(options.preserve32 && !options.ftz32 && options.native_half);
        let rtx = info("rtx", crate::gpu::VENDOR_NVIDIA, 32);
        let common = SpirvExtCaps::common([caps, rtx.spirv_caps()]);
        assert!(!common.preserve32 && !common.native_half, "a pair offers only what both devices do");
    }

    fn endpgm_kernel() -> Kernel {
        Kernel {
            name: "verdict_probe",
            code: vec![sopp(S_ENDPGM, 0)],
            threads: 64,
            lds_bytes: 0,
            slots: vec!["out".into()],
            variants: vec![Variant::plain()],
            must_decode: Vec::new(),
        }
    }

    #[test]
    fn compute_translation_uses_only_common_enabled_extensions() {
        let mut device = info("mock", crate::gpu::VENDOR_AMD, 64);
        let neither = device.spirv_caps();
        device.has_maximal_reconvergence = true;
        let reconvergence = device.spirv_caps();
        device.has_quad_control = true;
        let both = device.spirv_caps();
        let k = endpgm_kernel();
        let bytes = container(&k.code, k.threads, k.lds_bytes);
        let extension = b"SPV_KHR_maximal_reconvergence";
        let declares_extension = |s: &SpirvShader| s.spirv_bytes().windows(extension.len()).any(|w| w == extension);
        assert!(!declares_extension(&translate_container(k.name, &bytes, 64).unwrap()));
        for (devices, maximal, quad) in [
            (&[][..], false, false),
            (&[both, neither], false, false),
            (&[reconvergence, both], true, false),
            (&[both, both], true, true),
        ] {
            let caps = SpirvExtCaps::common(devices.iter().copied());
            let options = caps.options();
            assert_eq!((options.maximal_reconvergence, options.quad_control), (maximal, quad));
            let shader = translate_container_in_heap(k.name, &bytes, 64, None, caps).unwrap();
            assert_eq!(declares_extension(&shader), maximal);
        }
    }

    #[test]
    fn policy_verdict_keeps_a_translation_error_beside_a_good_readback() {
        let k = endpgm_kernel();
        let initial = k.memory(&k.variants[0]);
        let shader = translate_container(k.name, &container(&k.code, k.threads, k.lds_bytes), 64).expect("translate the endpgm probe");
        let runs = vec![
            GpuRun { info: info("broken", crate::gpu::VENDOR_NVIDIA, 32), shader: Err("spirv-val: invalid id".into()), outputs: Vec::new() },
            GpuRun { info: info("good", crate::gpu::VENDOR_AMD, 64), shader: Ok(shader), outputs: vec![Ok(initial.clone())] },
        ];
        let verdict = policy_verdict(&k, &[vec![SlotPolicy::Exact]], std::slice::from_ref(&initial), &runs);
        assert_eq!(verdict.failures.len(), 1, "{:?}", verdict.failures);
        assert!(verdict.failures[0].contains("broken") && verdict.failures[0].contains("spirv-val: invalid id"), "{:?}", verdict.failures);
        assert_eq!(verdict.read_back.iter().map(|i| i.name.as_str()).collect::<Vec<_>>(), ["good"]);
    }

    #[test]
    fn policy_verdict_holds_reference_and_gpus_to_the_initial_inputs() {
        let k = endpgm_kernel();
        let mut corrupted = k.memory(&k.variants[0]);
        corrupted[8] ^= 1;
        let shader = translate_container(k.name, &container(&k.code, k.threads, k.lds_bytes), 64).expect("translate the endpgm probe");
        let runs = vec![GpuRun { info: info("same", crate::gpu::VENDOR_AMD, 64), shader: Ok(shader), outputs: vec![Ok(corrupted.clone())] }];
        let verdict = policy_verdict(&k, &[vec![SlotPolicy::Exact]], std::slice::from_ref(&corrupted), &runs);
        assert_eq!(verdict.failures.len(), 2, "{:?}", verdict.failures);
        assert!(verdict.failures.iter().all(|f| f.contains("input word 2")), "{:?}", verdict.failures);
        assert!(verdict.failures[0].contains("reference evaluator") && verdict.failures[1].contains("on same"), "{:?}", verdict.failures);
    }

    #[test]
    fn count_spv_op_walks_instruction_lengths() {
        let words: Vec<u32> = vec![0x0723_0203, 0x0001_0600, 0, 9, 0, (2 << 16) | 21, 32, (3 << 16) | 21, 1, 2, (1 << 16) | 56];
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!((count_spv_op(&bytes, 21), count_spv_op(&bytes, 56), count_spv_op(&bytes, 7)), (2, 1, 0));
    }

    #[test]
    fn mesh_and_pixel_containers_translate() {
        let ms = [s_sendmsg(GS_ALLOC_REQ), sopp(S_ENDPGM, 0)];
        for (verts, prims) in [(false, false), (true, false), (false, true), (true, true)] {
            let c = ms_container(&ms, 64, 3, 1, 0, 2, verts, prims);
            if let Err(e) = translate_container("ms_smoke", &c, 64) {
                panic!("ms_container(vert={verts}, prim={prims}) does not translate: {e}");
            }
        }
        let ps = [sopp(S_ENDPGM, 0)];
        if let Err(e) = translate_container("ps_smoke", &ps_container(&ps, 0x0300, 0), 64) {
            panic!("ps_container does not translate: {e}");
        }
    }

    #[test]
    fn rt_build_barriers_and_post_fence_publication_satisfy_vulkan_sync() {
        use ash::vk;
        let [host_to_as, blas_to_tlas, tlas_to_compute] = crate::gpu::rt_build_barriers();
        assert_eq!(host_to_as.src_stage_mask, vk::PipelineStageFlags2::HOST);
        assert_eq!(host_to_as.src_access_mask, vk::AccessFlags2::HOST_WRITE);
        assert_eq!(host_to_as.dst_stage_mask, vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR);
        assert!(!host_to_as.src_access_mask.contains(vk::AccessFlags2::SHADER_WRITE));

        assert_eq!(blas_to_tlas.src_stage_mask, vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR);
        assert_eq!(blas_to_tlas.src_access_mask, vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR);
        assert!(!blas_to_tlas.src_access_mask.contains(vk::AccessFlags2::SHADER_WRITE));
        assert_eq!(blas_to_tlas.dst_stage_mask, vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR);
        assert_eq!(
            blas_to_tlas.dst_access_mask,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
        );

        assert_eq!(tlas_to_compute.src_stage_mask, vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR);
        assert_eq!(tlas_to_compute.src_access_mask, vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR);
        assert_eq!(tlas_to_compute.dst_stage_mask, vk::PipelineStageFlags2::COMPUTE_SHADER);
        assert_eq!(tlas_to_compute.dst_access_mask, vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR);

        assert_eq!(crate::gpu::decide_rt_scene_publish(true, Ok(())), crate::gpu::RtScenePublishState::Published);
        assert_eq!(crate::gpu::decide_rt_scene_publish(false, Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)), crate::gpu::RtScenePublishState::DestroyedUnsubmitted);
        assert_eq!(crate::gpu::decide_rt_scene_publish(true, Err(vk::Result::ERROR_DEVICE_LOST)), crate::gpu::RtScenePublishState::DestroyedUnsubmitted);
        assert_eq!(crate::gpu::decide_rt_scene_publish(true, Err(vk::Result::TIMEOUT)), crate::gpu::RtScenePublishState::DeferredInFlight);
    }

    #[test]
    fn shared_compute_derivative_decoder_and_pre_dispatch_f117_gate() {
        use crate::gpu::{
            CAP_COMPUTE_DERIVATIVE_LINEAR, CAP_COMPUTE_DERIVATIVE_QUADS, ComputeDerivativeCaps, OP_EXTENSION, SPV_KHR_COMPUTE_SHADER_DERIVATIVES, SPV_NV_COMPUTE_SHADER_DERIVATIVES,
            spirv_compute_derivatives,
        };
        let spv_with_exts = |exts: &[&str], caps: &[u32]| {
            let mut w = vec![0x0723_0203, 0x0001_0600, 0, 10, 0];
            for &c in caps {
                w.extend([(2 << 16) | 17, c]);
            }
            for ext in exts {
                let mut bytes = ext.as_bytes().to_vec();
                bytes.push(0);
                while bytes.len() % 4 != 0 {
                    bytes.push(0);
                }
                let wc = 1 + bytes.len() / 4;
                w.push(((wc as u32) << 16) | OP_EXTENSION);
                for chunk in bytes.chunks_exact(4) {
                    w.push(u32::from_le_bytes(chunk.try_into().unwrap()));
                }
            }
            w
        };
        let spv = |caps: &[u32]| spv_with_exts(&[], caps);
        assert_eq!(CAP_COMPUTE_DERIVATIVE_QUADS, 5288);
        assert_eq!(CAP_COMPUTE_DERIVATIVE_LINEAR, 5350);
        assert_eq!(spirv_compute_derivatives(&spv(&[5288])), Ok(ComputeDerivativeCaps { quads: true, linear: false, ext_khr: false, ext_nv: false }));
        assert_eq!(spirv_compute_derivatives(&spv(&[5350])), Ok(ComputeDerivativeCaps { quads: false, linear: true, ext_khr: false, ext_nv: false }));
        assert_eq!(spirv_compute_derivatives(&spv(&[5288, 5350])), Ok(ComputeDerivativeCaps { quads: true, linear: true, ext_khr: false, ext_nv: false }));
        assert_eq!(spirv_compute_derivatives(&spv(&[5289])), Ok(ComputeDerivativeCaps::default()));
        assert_eq!(spirv_compute_derivatives(&spv(&[5351])), Ok(ComputeDerivativeCaps::default()));
        assert_eq!(
            spirv_compute_derivatives(&spv_with_exts(&[SPV_KHR_COMPUTE_SHADER_DERIVATIVES], &[5288])),
            Ok(ComputeDerivativeCaps { quads: true, linear: false, ext_khr: true, ext_nv: false }),
        );
        assert_eq!(
            spirv_compute_derivatives(&spv_with_exts(&[SPV_NV_COMPUTE_SHADER_DERIVATIVES], &[5350])),
            Ok(ComputeDerivativeCaps { quads: false, linear: true, ext_khr: false, ext_nv: true }),
        );
        assert_eq!(spirv_compute_derivatives(&spv_with_exts(&["SPV_KHR_ray_query"], &[])), Ok(ComputeDerivativeCaps::default()));
        assert!(spirv_compute_derivatives(&[0x0723_0203, 0]).is_err());
        assert!(spirv_compute_derivatives(&[0x0723_0203, 0x0001_0600, 0, 10, 0, (2 << 16) | OP_EXTENSION, 0x4141_4141]).is_err());

        let mut g = info("probe", crate::gpu::VENDOR_AMD, 64);
        assert!(g.check_compute_derivatives(ComputeDerivativeCaps::default()).is_ok());
        let q_err = g.check_compute_derivatives(ComputeDerivativeCaps { quads: true, ..Default::default() }).unwrap_err();
        assert!(q_err.contains("F117") && q_err.contains("5288"), "{q_err}");
        let l_err = g.check_compute_derivatives(ComputeDerivativeCaps { linear: true, ..Default::default() }).unwrap_err();
        assert!(l_err.contains("F117") && l_err.contains("5350"), "{l_err}");

        g.has_compute_derivative_linear = true;
        assert!(g.check_compute_derivatives(ComputeDerivativeCaps { linear: true, ..Default::default() }).is_err());
        assert!(!g.spirv_caps().compute_derivative_group_linear, "the feature bit alone does not enable the extension");
        g.has_khr_compute_derivatives = true;
        assert!(g.spirv_caps().compute_derivative_group_linear);
        assert!(g.check_compute_derivatives(ComputeDerivativeCaps { linear: true, ext_khr: true, ..Default::default() }).is_ok());
        assert!(g.check_compute_derivatives(ComputeDerivativeCaps { quads: true, ext_khr: true, ..Default::default() }).is_err());
        g.has_compute_derivative_quads = true;
        assert!(g.check_compute_derivatives(ComputeDerivativeCaps { quads: true, linear: true, ext_khr: true, ext_nv: false }).is_ok());

        let khr_module = spirv_compute_derivatives(&spv_with_exts(&[SPV_KHR_COMPUTE_SHADER_DERIVATIVES], &[5288])).unwrap();
        let nv_module = spirv_compute_derivatives(&spv_with_exts(&[SPV_NV_COMPUTE_SHADER_DERIVATIVES], &[5288])).unwrap();

        let khr_only_rejects_nv = g.check_compute_derivatives(nv_module).unwrap_err();
        assert!(khr_only_rejects_nv.contains("F117") && khr_only_rejects_nv.contains("VK_NV_compute_shader_derivatives"), "{khr_only_rejects_nv}");

        let mut nv_only = info("nv-only", crate::gpu::VENDOR_NVIDIA, 32);
        nv_only.has_nv_compute_derivatives = true;
        nv_only.has_compute_derivative_quads = true;
        nv_only.has_compute_derivative_linear = true;
        let nv_only_rejects_khr = nv_only.check_compute_derivatives(khr_module).unwrap_err();
        assert!(nv_only_rejects_khr.contains("F117") && nv_only_rejects_khr.contains("VK_KHR_compute_shader_derivatives"), "{nv_only_rejects_khr}");
        assert!(nv_only.check_compute_derivatives(nv_module).is_ok());
        assert!(!nv_only.spirv_caps().compute_derivative_group_linear, "v2 emits only SPV_KHR_compute_shader_derivatives");

        nv_only.has_khr_compute_derivatives = true;
        assert!(nv_only.check_compute_derivatives(khr_module).is_ok());
        assert!(nv_only.check_compute_derivatives(nv_module).is_ok());
    }
}

mod float_contract_tests {
    use super::*;
    use crate::asm::{op::S_ENDPGM, sopp};
    use crate::gpu::{VENDOR_AMD, VENDOR_NVIDIA};
    use vesuvite_shader::{FloatContract, Selected};

    const V2: CompilerProvenance = CompilerProvenance::V2;
    const EXACT: FloatContract = FloatContract::Exact;
    const RELAXED: FloatContract = FloatContract::NvObservation;

    fn endpgm() -> Vec<u8> {
        container(&[sopp(S_ENDPGM, 0)], 64, 0)
    }

    fn opts(float_contract: FloatContract) -> SpirvOptions {
        SpirvOptions { float_contract, ..SpirvOptions::default() }
    }

    /// A real translation of the endpgm kernel under the exact options `select_locked` builds.
    fn translated(wave: u32, float: FloatContract) -> Selected {
        with_translator(wave, None, || {
            let o = locked_options(&opts(float), wave);
            vesuvite_shader::translate_selected_with(&endpgm(), &o, vesuvite_shader::Validation::Required).unwrap_or_else(|e| panic!("{float:?} w{wave}: {e}"))
        })
    }

    #[test]
    fn harness_nv_vendor_is_the_oracle_gpu_nv_vendor() {
        assert_eq!(SELECTOR_VENDOR_NVIDIA, VENDOR_NVIDIA);
    }

    #[test]
    fn selection_matrix_is_nv_wave32_and_not_strict() {
        for vendor in [VENDOR_NVIDIA, VENDOR_AMD, 0] {
            for wave in [32, 64] {
                for strict in [None, Some("1"), Some("0"), Some("")] {
                    let want = if vendor == VENDOR_NVIDIA && wave == 32 && strict != Some("1") { RELAXED } else { EXACT };
                    assert_eq!(float_contract(vendor, wave, strict), want, "vendor {vendor:#x} wave {wave} strict {strict:?}");
                }
            }
        }
        assert_eq!(float_contract(VENDOR_NVIDIA, 32, None), RELAXED);
        assert_eq!(float_contract(VENDOR_NVIDIA, 32, Some("1")), EXACT);
        assert_eq!(float_contract(VENDOR_NVIDIA, 32, Some("0")), RELAXED);
        assert_eq!(float_contract(VENDOR_NVIDIA, 64, None), EXACT);
        assert_eq!(float_contract(VENDOR_AMD, 32, None), EXACT);
    }

    #[test]
    fn v2_contract_follows_the_selection_matrix() {
        for vendor in [VENDOR_NVIDIA, VENDOR_AMD] {
            for wave in [32, 64] {
                assert_eq!(contract_for(V2, vendor, wave, None), float_contract(vendor, wave, None));
            }
        }
        let run = run_float_contract(VENDOR_NVIDIA, 32);
        assert_eq!(run, contract_for(selected_compiler(), VENDOR_NVIDIA, 32, strict_float_env()));
        assert_eq!(run_float_contract(VENDOR_AMD, 64), EXACT);
    }

    #[test]
    fn attestation_accepts_matches_and_rejects_every_skew() {
        for requested in [EXACT, RELAXED] {
            let v2 = translated(32, requested);
            assert_eq!(v2.translation_identity.as_ref().map(|i| i.options.float), Some(requested), "v2 reports the contract it translated under");
            assert_eq!(attest_float_contract(&v2, requested), Ok(()));
            let other = if requested == EXACT { RELAXED } else { EXACT };
            let e = attest_float_contract(&v2, other).unwrap_err();
            assert!(e.contains("requested float contract") && e.contains(&format!("{other:?}")), "{e}");
        }
    }

    #[test]
    fn a_relaxed_request_silently_answered_exact_fails() {
        let mut v2 = translated(32, RELAXED);
        v2.translation_identity.as_mut().unwrap().options.float = EXACT;
        assert!(attest_float_contract(&v2, RELAXED).unwrap_err().contains("v2 translated Exact"));
        let mut exact = translated(32, EXACT);
        exact.translation_identity.as_mut().unwrap().options.float = RELAXED;
        assert!(attest_float_contract(&exact, EXACT).unwrap_err().contains("v2 translated NvObservation"));
        exact.translation_identity = None;
        assert!(attest_float_contract(&exact, EXACT).unwrap_err().contains("no identity"));
    }

    #[test]
    fn the_locked_select_paths_request_and_attest_the_contract() {
        for float in [EXACT, RELAXED] {
            let bytes = endpgm();
            let p = select_locked(&bytes, &opts(float), 32).unwrap_or_else(|e| panic!("{float:?}: {e}"));
            assert_eq!(p.compiler, V2);
            let raw = select_raw_locked(b"", &native_endpgm(), &opts(float), 32).unwrap_or_else(|e| panic!("raw {float:?}: {e}"));
            assert_eq!(raw.compiler, V2);
        }
    }

    #[test]
    fn container_translation_under_each_contract_attests() {
        let bytes = endpgm();
        for wave in [32, 64] {
            for float in [EXACT, RELAXED] {
                translate_container_in_heap_with("float_probe", &bytes, wave, None, cpu_compute_caps(), float).unwrap_or_else(|e| panic!("w{wave} {float:?}: {e}"));
            }
        }
        translate_container_in_heap("float_probe_default", &bytes, 64, None, cpu_compute_caps()).unwrap_or_else(|e| panic!("default: {e}"));
    }

    fn native_endpgm() -> NativeProgram {
        NativeProgram {
            stage: vesuvite_shader::HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: vesuvite_shader::StageIo::Cs(vesuvite_shader::ComputeIo { rsrc2: 0, threads: [64, 1, 1] }),
            code: 0xbf81_0000u32.to_le_bytes().to_vec(),
        }
    }

    #[test]
    fn native_half_roundtrip_and_subnormal_cmp_match_guest_on_every_device() {
        use crate::asm::{global, int, op::*, v, vop1, vop2, vopc};
        use crate::gpu::Dispatch;
        use crate::kernels::{K, UAV, Variant};
        const V_SIN_F32: u32 = 0x35;
        const V_COS_F32: u32 = 0x36;

        // Per-lane inputs covering f16 roundtrip, subnormals, -0.0, +/-Inf, qNaN, sNaN, and trig endpoints.
        let inputs: &[u32] = &[
            0x3400_0100,                  // 0: f16 subnormal (rounds to 0x3400_0000)
            0x3f80_0100,                  // 1: normal near 1.0 (rounds to 0x3f80_0000)
            0x0000_0001,                  // 2: +min f32 subnormal (+2^-149)
            0x8000_0001,                  // 3: -min f32 subnormal (-2^-149)
            0x0000_0000,                  // 4: +0.0
            0x8000_0000,                  // 5: -0.0
            0x7f80_0000,                  // 6: +Inf
            0xff80_0000,                  // 7: -Inf
            0x7fc0_0001,                  // 8: qNaN
            0x7f80_0001,                  // 9: sNaN
            0.25f32.to_bits(),            // 10: +0.25 turns
            (-0.25f32).to_bits(),         // 11: -0.25 turns
            0.5f32.to_bits(),             // 12: +0.5 turns
            (-0.5f32).to_bits(),          // 13: -0.5 turns
            1.0f32.to_bits(),             // 14: +1.0 turns
            (-1.0f32).to_bits(),          // 15: -1.0 turns
            1024.0f32.to_bits(),          // 16: large integer turns (1024.0)
            16_777_216.0f32.to_bits(),    // 17: 2^24 turns
            (-16_777_216.0f32).to_bits(), // 18: -2^24 turns
        ];

        // Lane `v0` loads `uav[v0 * 4]` and evaluates f16 roundtrip, subnormal cmp/min/max, sin, and cos.
        // Keep v14 (`V_TID4`) and v15 (`V_STORE`) untouched for `K::store`.
        let mut k = K::new();
        k.a.push(vop2(V_LSHLREV_B32, 20, int(2), 0)); // v20 = lane * 4
        k.a.push2(global(GLOBAL_LOAD_DWORD, 21, 20, UAV, 0)); // v21 = inputs[lane]
        k.a.wait();
        // 1. f32 -> f16 -> f32 roundtrip
        k.a.push(vop1(V_CVT_F16_F32, 22, v(21)));
        k.a.push(vop1(V_CVT_F32_F16, 23, v(22)));
        // 2. x == 0.0 and x > 0.0 (guest default mode flushes f32 inputs)
        k.a.v_mov_lit(24, 1);
        k.a.v_mov_lit(25, 0);
        k.a.push(vopc(V_CMP_EQ_F32, v(21), 25));
        k.a.push(vop2(V_CNDMASK_B32, 26, int(0), 24));
        k.a.push(vopc(V_CMP_GT_F32, v(21), 25));
        k.a.push(vop2(V_CNDMASK_B32, 27, int(0), 24));
        // 3. v_max_f32(x, -0.0) and v_min_f32(x, +0.0)
        k.a.v_mov_lit(28, 0x8000_0000);
        k.a.push(vop2(V_MAX_F32, 29, v(21), 28));
        k.a.push(vop2(V_MIN_F32, 30, v(21), 25));
        // 4. v_sin_f32(x) and v_cos_f32(x)
        k.a.push(vop1(V_SIN_F32, 31, v(21)));
        k.a.push(vop1(V_COS_F32, 32, v(21)));
        k.store(23, "f16_roundtrip");
        k.store(26, "cmp_eq_zero");
        k.store(27, "cmp_gt_zero");
        k.store(29, "max_neg_zero");
        k.store(30, "min_pos_zero");
        k.store(31, "sin_turns");
        k.store(32, "cos_turns");

        let patches: Vec<(usize, u32)> = inputs.iter().copied().enumerate().collect();
        let v_in = Variant { name: "c1_float_and_trig_edges".to_string(), user: [0; 4], patches };
        let kernel = k.kernel(
            "c1_float_and_trig_edges",
            64,
            0,
            vec![v_in],
            vec![
                "v_cvt_f16_f32",
                "v_cvt_f32_f16",
                "v_cmp_eq_f32",
                "v_cmp_gt_f32",
                "v_max_f32",
                "v_min_f32",
                "v_sin_f32",
                "v_cos_f32",
            ],
        );
        let bytes = container(&kernel.code, kernel.threads, kernel.lds_bytes);
        let h = crate::host();
        for g in &h.gpus {
            let mut gpu = g.lock().unwrap_or_else(|e| e.into_inner());
            let info = gpu.info.clone();
            let caps = info.spirv_caps();
            for float in [vesuvite_shader::FloatContract::Exact, device_float_contract(&info)] {
                let shader = translate_container_in_heap_with(kernel.name, &bytes, info.host_wave(), None, caps, float)
                    .expect("translate c1_float_and_trig_edges");
                spirv_val(shader.spirv_bytes()).expect("spirv-val");
                let memory = kernel.memory(&kernel.variants[0]);
                let job = Dispatch {
                    spirv: shader.spirv_bytes(),
                    required_subgroup_size: shader.required_subgroup_size,
                    user: kernel.variants[0].user,
                    memory: &memory,
                    root_bindings: shader.root_bindings.len(),
                    plan: shader.push_plan.as_ref().map(|plan| (plan, info.k_high())),
                };
                let out = gpu.run(&job).expect("gpu run");
                let base = crate::kernels::OUT_BASE as usize;
                let stride = crate::kernels::STRIDE * 4;
                let lane = |slot: usize, l: usize| -> u32 {
                    let off = base + slot * stride + l * 4;
                    u32::from_le_bytes(out[off..off + 4].try_into().unwrap())
                };
                let ctx = format!("{} ({float:?} native_half={} ftz32={})", info.label(), caps.native_half, caps.ftz32);

                // 1. f32->f16->f32 roundtrips
                assert_eq!(lane(0, 0), 0x3400_0000, "{ctx}: f16 subnormal roundtrip");
                assert_eq!(lane(0, 1), 0x3f80_0000, "{ctx}: f16 normal roundtrip");
                assert_eq!(lane(0, 4), 0x0000_0000, "{ctx}: +0.0 roundtrip");
                assert_eq!(lane(0, 5), 0x8000_0000, "{ctx}: -0.0 roundtrip");
                assert_eq!(lane(0, 6), 0x7f80_0000, "{ctx}: +Inf roundtrip");
                assert_eq!(lane(0, 7), 0xff80_0000, "{ctx}: -Inf roundtrip");
                assert!(f32::from_bits(lane(0, 8)).is_nan(), "{ctx}: qNaN roundtrip: {:#010x}", lane(0, 8));
                assert!(f32::from_bits(lane(0, 9)).is_nan(), "{ctx}: sNaN roundtrip: {:#010x}", lane(0, 9));

                // 2. Subnormal & special comparisons (guest flushes f32 inputs)
                assert_eq!(lane(1, 2), 1, "{ctx}: +min_subnorm == 0.0 must be true under FTZ32");
                assert_eq!(lane(1, 3), 1, "{ctx}: -min_subnorm == 0.0 must be true under FTZ32");
                assert_eq!(lane(2, 2), 0, "{ctx}: +min_subnorm > 0.0 must be false under FTZ32");
                assert_eq!(lane(2, 3), 0, "{ctx}: -min_subnorm > 0.0 must be false under FTZ32");
                assert_eq!(lane(1, 4), 1, "{ctx}: +0.0 == 0.0");
                assert_eq!(lane(1, 5), 1, "{ctx}: -0.0 == 0.0");
                assert_eq!(lane(1, 6), 0, "{ctx}: +Inf == 0.0");
                assert_eq!(lane(2, 6), 1, "{ctx}: +Inf > 0.0");
                assert_eq!(lane(1, 7), 0, "{ctx}: -Inf == 0.0");
                assert_eq!(lane(2, 7), 0, "{ctx}: -Inf > 0.0");
                assert_eq!((lane(1, 8), lane(2, 8)), (0, 0), "{ctx}: qNaN compares ordered-false");
                assert_eq!((lane(1, 9), lane(2, 9)), (0, 0), "{ctx}: sNaN compares ordered-false");

                // 3. v_max_f32 / v_min_f32 flush subnormal inputs (never return raw subnormal bits)
                assert_eq!(lane(3, 2) & 0x7fff_ffff, 0, "{ctx}: max(+min_subnorm, -0.0) must be zero, got {:#010x}", lane(3, 2));
                assert_eq!(lane(4, 3) & 0x7fff_ffff, 0, "{ctx}: min(-min_subnorm, +0.0) must be zero, got {:#010x}", lane(4, 3));

                // 4. v_sin_f32 and v_cos_f32 endpoints (0, -0, +-0.25, +-0.5, +-1.0, large magnitudes, +-Inf, qNaN, sNaN)
                let assert_near = |got_bits: u32, want: f32, max_ulp: u32, label: &str| {
                    let got = f32::from_bits(got_bits);
                    assert!(!got.is_nan(), "{ctx}: {label} got NaN ({got_bits:#010x}), want {want}");
                    let ulp = got_bits.abs_diff(want.to_bits());
                    assert!(
                        ulp <= max_ulp,
                        "{ctx}: {label} got {got} ({got_bits:#010x}), want {want} ({:#010x}), ulp={ulp}",
                        want.to_bits()
                    );
                };
                assert_eq!(lane(5, 4), 0x0000_0000, "{ctx}: sin(+0.0)");
                assert_eq!(lane(6, 4), 1.0f32.to_bits(), "{ctx}: cos(+0.0)");
                assert_eq!(lane(5, 5), 0x8000_0000, "{ctx}: sin(-0.0) keeps sign");
                assert_eq!(lane(6, 5), 1.0f32.to_bits(), "{ctx}: cos(-0.0)");
                assert_near(lane(5, 10), 1.0, 2, "sin(+0.25)");
                assert_eq!(lane(6, 10), 0x0000_0000, "{ctx}: cos(+0.25)");
                assert_near(lane(5, 11), -1.0, 2, "sin(-0.25)");
                assert_eq!(lane(6, 11), 0x0000_0000, "{ctx}: cos(-0.25)");
                assert_eq!(lane(5, 12), 0x0000_0000, "{ctx}: sin(+0.5)");
                assert_near(lane(6, 12), -1.0, 2, "cos(+0.5)");
                assert_eq!(lane(5, 13), 0x0000_0000, "{ctx}: sin(-0.5)");
                assert_near(lane(6, 13), -1.0, 2, "cos(-0.5)");
                assert_eq!(lane(5, 14), 0x0000_0000, "{ctx}: sin(+1.0)");
                assert_eq!(lane(6, 14), 1.0f32.to_bits(), "{ctx}: cos(+1.0)");
                assert_eq!(lane(5, 15), 0x0000_0000, "{ctx}: sin(-1.0)");
                assert_eq!(lane(6, 15), 1.0f32.to_bits(), "{ctx}: cos(-1.0)");
                for (idx, mag) in [(16, "1024.0"), (17, "2^24"), (18, "-2^24")] {
                    assert_eq!(lane(5, idx) & 0x7fff_ffff, 0, "{ctx}: sin({mag})");
                    assert_eq!(lane(6, idx), 1.0f32.to_bits(), "{ctx}: cos({mag})");
                }
                for (idx, sp) in [(6, "+Inf"), (7, "-Inf"), (8, "qNaN"), (9, "sNaN")] {
                    assert!(f32::from_bits(lane(5, idx)).is_nan(), "{ctx}: sin({sp}) must be NaN, got {:#010x}", lane(5, idx));
                    assert!(f32::from_bits(lane(6, idx)).is_nan(), "{ctx}: cos({sp}) must be NaN, got {:#010x}", lane(6, idx));
                }
            }
        }
    }

    #[test]
    fn cooperative_lds_zero_init_zeroes_before_first_read_on_every_device() {
        use crate::asm::{ds, int, op::*, vop2};
        use crate::gpu::Dispatch;
        use crate::kernels::{K, Variant};

        for lds_bytes in [64u32, 512u32] {
            let mut k = K::new();
            // Each lane reads LDS[lane * 4] (and LDS[256 + lane * 4] when lds_bytes == 512) before any write,
            // then poisons those slots with 0xdead_beef so a subsequent dispatch would see dirty LDS without zero-init.
            k.a.push(vop2(V_LSHLREV_B32, 10, int(2), 0)); // v10 = lane * 4
            k.a.push2(ds(DS_READ_B32, 11, 10, 0, 0));
            if lds_bytes > 256 {
                k.a.push2(ds(DS_READ_B32, 12, 10, 0, 256));
            }
            k.a.wait();
            k.a.v_mov_lit(13, 0xdead_beef);
            k.a.push2(ds(DS_WRITE_B32, 0, 10, 13, 0));
            if lds_bytes > 256 {
                k.a.push2(ds(DS_WRITE_B32, 0, 10, 13, 256));
            }
            k.a.wait();
            k.store(11, "first_read_lo");
            if lds_bytes > 256 {
                k.store(12, "first_read_hi");
            }
            let kernel = k.kernel(
                if lds_bytes == 64 { "lds_zero_init_small" } else { "lds_zero_init_large" },
                64,
                lds_bytes,
                vec![Variant::plain()],
                vec!["ds_read_b32", "ds_write_b32"],
            );
            let bytes = container(&kernel.code, kernel.threads, kernel.lds_bytes);
            let h = crate::host();
            for g in &h.gpus {
                let mut gpu = g.lock().unwrap_or_else(|e| e.into_inner());
                let info = gpu.info.clone();
                let mut caps = info.spirv_caps();
                caps.zero_init_workgroup_memory = false;
                let shader = translate_container_in_heap_with(
                    kernel.name,
                    &bytes,
                    info.host_wave(),
                    None,
                    caps,
                    device_float_contract(&info),
                )
                .unwrap_or_else(|e| panic!("{} lds={lds_bytes}: {e}", info.label()));
                spirv_val(shader.spirv_bytes()).expect("spirv-val");
                let memory = kernel.memory(&kernel.variants[0]);
                let job = Dispatch {
                    spirv: shader.spirv_bytes(),
                    required_subgroup_size: shader.required_subgroup_size,
                    user: kernel.variants[0].user,
                    memory: &memory,
                    root_bindings: shader.root_bindings.len(),
                    plan: shader.push_plan.as_ref().map(|plan| (plan, info.k_high())),
                };
                for run in 0..2 {
                    let out = gpu.run(&job).expect("gpu run");
                    let base = crate::kernels::OUT_BASE as usize;
                    let stride = crate::kernels::STRIDE * 4;
                    let slots = if lds_bytes > 256 { 2 } else { 1 };
                    for slot in 0..slots {
                        for lane in 0..64usize {
                            let off = base + slot * stride + lane * 4;
                            let val = u32::from_le_bytes(out[off..off + 4].try_into().unwrap());
                            assert_eq!(
                                val, 0,
                                "{} lds={lds_bytes} run={run} slot={slot} lane={lane}: LDS must read 0 before first write",
                                info.label()
                            );
                        }
                    }
                }
            }
        }
    }
}
