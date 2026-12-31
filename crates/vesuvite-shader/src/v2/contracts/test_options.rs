//! The one place where tests spell the options out: a test names the fields it is about and takes the rest from here.
use super::{ComputeLimits, FloatContract, LoopPolicy, SpirvProfile, TargetCaps, TargetEnv, V2Options};
use crate::v2::ir::Width;

impl TargetCaps {
    /// A host of `default_width` that pins no stage and whose profile allows nothing.
    pub(in crate::v2) fn for_tests(default_width: Width) -> Self {
        Self {
            default_width,
            pin32_stages: 0,
            pin64_stages: 0,
            profile: SpirvProfile::default(),
            subgroup_uniform_cf: false,
            compute_derivative_group_quads: false,
            compute_derivative_group_linear: false,
            target_env: TargetEnv::Vulkan13,
            compute: ComputeLimits::UNKNOWN,
            zero_init_workgroup_memory: false,
            host_isa_rdna2_aco: false,
            float_controls_32_only: false,
            shared_layout: false,
        }
    }
}

impl V2Options {
    /// The plain variant of a shader on `target`.
    pub(in crate::v2) fn for_tests(target: TargetCaps) -> Self {
        Self {
            target,
            disable_opt: false,
            quad_mask: false,
            pair_lanes: false,
            dual_src_blend: false,
            loops: LoopPolicy::DEFAULT,
            float: FloatContract::Exact,
            driver_floats: vesuvite_gpu_abi::DriverFloats::NONE,
            robust_ssbo_loads: false,
            k_high: 0,
            check_picks: false,
            pass_values: Default::default(),
        }
    }
}
