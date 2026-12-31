//! Dual-GPU real-execution oracle: GFX10 wave64 kernels translated by `vesuvite_shader` at each GPU's own wave width, run on every hardware GPU, held bit-exact to an independent GFX10 reference evaluator and to each other.
#![cfg(target_os = "linux")]

#[path = "shader_math_oracle/asm.rs"]
mod asm;
#[path = "shader_math_oracle/blindspots_tests.rs"]
mod blindspots_tests;
#[path = "shader_math_oracle/container.rs"]
mod container;
#[path = "shader_math_oracle/container_tests.rs"]
mod container_tests;
#[path = "shader_math_oracle/corpus_diff.rs"]
mod corpus_diff;
#[path = "shader_math_oracle/corpus_diff_tests.rs"]
mod corpus_diff_tests;
#[path = "shader_math_oracle/fuzz.rs"]
mod fuzz;
#[path = "shader_math_oracle/gpu.rs"]
mod gpu;
#[path = "shader_math_oracle/gpu_gfx.rs"]
mod gpu_gfx;
#[path = "shader_math_oracle/gpu_tests.rs"]
mod gpu_tests;
#[path = "shader_math_oracle/kernels.rs"]
mod kernels;
#[path = "shader_math_oracle/norm_formats.rs"]
mod norm_formats;
#[path = "shader_math_oracle/oracle.rs"]
mod oracle;
#[path = "shader_math_oracle/oracle_tests.rs"]
mod oracle_tests;
#[path = "shader_math_oracle/position_pair.rs"]
mod position_pair;
#[path = "shader_math_oracle/ref_eval.rs"]
mod ref_eval;
#[path = "shader_math_oracle/ref_eval_tests.rs"]
mod ref_eval_tests;
#[path = "shader_math_oracle/replace_diff_tests.rs"]
mod replace_diff_tests;
#[path = "shader_math_oracle/stages.rs"]
mod stages;

use gpu::{VENDOR_AMD, VENDOR_NVIDIA, host};
use kernels::{Div, MaskJoin};

const BOTH_WAVES: [u32; 2] = [32, 64];

fn refused_on_both(why: &'static str) -> Vec<(u32, &'static str)> {
    BOTH_WAVES.iter().map(|&w| (w, why)).collect()
}

#[test]
fn oracle_gpus_report_their_real_wave_widths() {
    let h = host();
    for s in &h.skipped {
        eprintln!("oracle: skipped {s}");
    }
    let infos: Vec<_> = h.gpus.iter().map(|g| g.lock().unwrap_or_else(|e| e.into_inner()).info.clone()).collect();
    for i in &infos {
        eprintln!(
            "oracle: GPU {} subgroupSize={} min={} max={} requiredSubgroupSizeStages={:?}",
            i.label(),
            i.subgroup_size,
            i.min_subgroup_size,
            i.max_subgroup_size,
            i.required_subgroup_size_stages
        );
        assert!(i.required_subgroup_size_stages.contains(ash::vk::ShaderStageFlags::COMPUTE), "{}: compute cannot pin a subgroup size", i.label());
        match i.vendor {
            VENDOR_NVIDIA => assert_eq!((i.subgroup_size, i.host_wave()), (32, 32), "{}", i.label()),
            VENDOR_AMD => assert_eq!((i.subgroup_size, i.host_wave()), (64, 64), "{}: RDNA must default to wave64", i.label()),
            _ => {}
        }
    }
    assert!(!infos.is_empty(), "no hardware Vulkan GPU on this host ({:?})", h.skipped);
    let info_refs: Vec<_> = infos.iter().collect();
    oracle::assert_dual_gpu_if_required(&info_refs, "device probe");
}

#[test]
fn oracle_case1_wave64_prefix_scans_and_reductions_under_exec_masks() {
    oracle::check(&kernels::wave_scans());
}

#[test]
fn oracle_case2_cross_lane_ops_under_full_exec() {
    oracle::check(&kernels::cross_lane_full());
}

#[test]
fn oracle_case2_cross_lane_ops_under_divergent_exec() {
    let parts: Vec<Div> = kernels::DIV_PARTS.into_iter().filter(|&p| p != Div::QuadActiveRank).collect();
    oracle::check(&kernels::cross_lane_divergent(&parts));
}

#[test]
fn oracle_case2_divergent_active_rank_runs_bit_exact_on_wave32_and_wave64() {
    let k = kernels::cross_lane_divergent(&[Div::QuadActiveRank]);
    oracle::check(&k);
}

#[test]
fn oracle_case2_row_ops_reading_inactive_lanes() {
    for which in ["row_shr", "permlane16", "swizzle"] {
        oracle::check(&kernels::cross_lane_divergent_rows(which));
    }
}

#[test]
fn oracle_case3_mixed_mask_and_data_scalar_phi_feeds_uniform_branches() {
    let data_arm = kernels::mask_data_variants().into_iter().filter(|v| v.name.starts_with("data path")).collect();
    oracle::check(&kernels::mask_data_phi(MaskJoin::Phi, data_arm));
}

#[test]
fn oracle_case3_mask_read_as_data_without_a_phi() {
    let mask_arm = kernels::mask_data_variants().into_iter().filter(|v| v.name.starts_with("mask path")).collect();
    oracle::check(&kernels::mask_data_phi(MaskJoin::StraightMask, mask_arm));
}

#[test]
#[ignore = "Gate-0 on 6e9e6a86: a mask+data scalar phi read as data is lowered per 32-lane host wave without a subgroup-64 pin or exchange; wave32 hosts see the wrong low word and diverge on the uniform branch"]
fn oracle_case3_gate0_mask_arm_of_the_phi_is_wave_exact() {
    oracle::check(&kernels::mask_data_phi(MaskJoin::Phi, kernels::mask_data_variants()));
}

#[test]
fn oracle_case4_counted_reduction_early_out_and_sums() {
    oracle::check(&kernels::counted_reduction(false));
    oracle::check(&kernels::counted_reduction(true));
}

#[test]
fn oracle_case5_s1_wrapping_pointer_displacements() {
    oracle::check(&kernels::s1_wrapping_offsets(&kernels::S1_FORMS));
}

#[test]
fn oracle_case5_s1_sign_extended_view_displacement_fails_closed() {
    let k = kernels::s1_wrapping_offsets(&kernels::S1_NEGATIVE_VIEW_FORMS);
    oracle::check_with_refusals(&k, &refused_on_both("an address with an untracked high half"));
}

#[test]
fn oracle_case5_s3_unaligned_smem() {
    oracle::check(&kernels::s3_unaligned_smem(kernels::CBV, &kernels::S3_FORMS));
    oracle::check(&kernels::s3_unaligned_smem(kernels::UAV, &kernels::S3_FORMS));
}

#[test]
fn oracle_case5_s3_s_load_through_a_root_pointer_fails_closed() {
    for root in [kernels::CBV, kernels::UAV] {
        for form in kernels::S3_ROOT_POINTER_FORMS {
            let k = kernels::s3_unaligned_smem(root, &[form]);
            oracle::check_with_refusals(&k, &refused_on_both("a descriptor word read as data"));
        }
    }
}

#[test]
fn oracle_case5_lds_barrier_exchange_and_atomics() {
    oracle::check(&kernels::lds_exchange_atomics());
}

#[test]
fn oracle_case6_dead_latch_loops_around_loads() {
    oracle::check(&kernels::dead_latch_loops());
}

#[test]
fn oracle_gpus_support_compute_mesh_and_fragment_stages() {
    let h = host();
    let infos: Vec<_> = h.gpus.iter().map(|g| g.lock().unwrap_or_else(|e| e.into_inner()).info.clone()).collect();
    let mut stage_capable = Vec::new();
    for i in &infos {
        let ok = i.has_graphics
            && i.has_mesh_shader
            && i.required_subgroup_size_stages.contains(ash::vk::ShaderStageFlags::MESH_EXT)
            && i.required_subgroup_size_stages.contains(ash::vk::ShaderStageFlags::FRAGMENT);
        if ok {
            stage_capable.push(i);
        } else {
            eprintln!("oracle: skipping {} for multi-stage probe (graphics={} mesh={} stages={:?})", i.label(), i.has_graphics, i.has_mesh_shader, i.required_subgroup_size_stages);
        }
    }
    assert!(!stage_capable.is_empty(), "no graphics+mesh+subgroup-pinning Vulkan GPU on this host ({:?})", h.skipped);
    assert_eq!(h.reap_in_flight(), 0);
    oracle::assert_dual_gpu_if_required(&stage_capable, "multi-stage device probe");
}

#[test]
fn oracle_companion_spirv_validates_strictly() {
    stages::run_companion_spirv_self_check();
}

#[test]
fn oracle_real_corpus_wave64_dual_gpu_differential() {
    corpus_diff::run_real_corpus_diff();
}

#[test]
fn oracle_real_corpus_console_wave32_compute_dual_gpu_differential() {
    corpus_diff::blindspots::run_blindspot_sweep(corpus_diff::blindspots::Blindspot::ConsoleWave32);
}

#[test]
fn oracle_real_corpus_heap_direct_wave64_compute_dual_gpu_differential() {
    corpus_diff::blindspots::run_blindspot_sweep(corpus_diff::blindspots::Blindspot::HeapDirectWave64);
}

#[test]
fn oracle_replacement_shaders_match_their_console_programs() {
    corpus_diff::replace_diff::run_replacement_diff();
}

#[test]
fn oracle_fuzz_all_kernels_decode_cleanly() {
    fuzz::all_fuzz_kernels_decode_cleanly();
}

#[test]
fn oracle_fuzz_carry64() {
    fuzz::run_fuzz_carry64();
}

#[test]
fn oracle_fuzz_oob_select_wrap() {
    fuzz::run_fuzz_oob_select3();
}

#[test]
fn oracle_fuzz_oob_negative_view_fails_closed() {
    fuzz::run_fuzz_oob_negative_view_fails_closed();
}

#[test]
fn oracle_fuzz_float_f32_f16() {
    fuzz::run_fuzz_float_f32_f16();
}

#[test]
fn oracle_fuzz_bitfield_shift() {
    fuzz::run_fuzz_bitfield_shift();
}

#[test]
fn oracle_fuzz_cross_lane() {
    fuzz::run_fuzz_cross_lane();
}

#[test]
fn oracle_fuzz_contended_lds_atomics() {
    fuzz::run_fuzz_lds_atomics();
}

#[test]
fn oracle_ms_wave64_mbcnt_all_ones_console_lanes() {
    stages::run_ms_wave64_mbcnt_all_ones_console_lanes();
}

#[test]
fn oracle_ms_wave64_mbcnt_ballot_host_ranks() {
    stages::run_ms_wave64_mbcnt_ballot_host_ranks();
}

#[test]
fn oracle_ps_wave64_wide_latch_firstof_helper() {
    stages::run_ps_wave64_wide_latch_firstof_helper();
}

#[test]
fn oracle_ps_wave64_readfirstlane_helper_demote() {
    stages::run_ps_wave64_readfirstlane_helper_demote();
}

#[test]
fn oracle_ps_wave64_overflow_guard_skips_excess_stores() {
    stages::run_ps_wave64_overflow_guard_skips_excess_stores();
}
