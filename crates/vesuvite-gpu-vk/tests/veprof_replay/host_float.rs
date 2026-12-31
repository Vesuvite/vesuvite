//! The host float options production translates a device under, taken from production's own capability path.

use ash::vk;
use vesuvite_gpu_abi::DeviceCapabilities;
use vesuvite_gpu_vk::device::{
    CapabilityFacts, DeviceIdentity, SubgroupSizeControlCaps, detect_host_isa_rdna2_aco, publish_capability_facts,
};
use vesuvite_shader::emit_spirv::SpirvOptions;
use vesuvite_shader::v2::contracts::TargetCaps;

use super::types::TargetId;
use crate::gpu::{VENDOR_AMD, VENDOR_NVIDIA};

pub const ENV_RADV_DEBUG: &str = "RADV_DEBUG";

/// The `SpirvOptions` float bits that depend on the device and its driver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostFloatOptions {
    pub native_half: bool,
    pub ftz32: bool,
    pub preserve32: bool,
    pub float_controls_32_only: bool,
    pub host_isa_rdna2_aco: bool,
}

impl HostFloatOptions {
    pub fn of_options(o: &SpirvOptions) -> Self {
        Self {
            native_half: o.native_half,
            ftz32: o.ftz32,
            preserve32: o.preserve32,
            float_controls_32_only: o.float_controls_32_only,
            host_isa_rdna2_aco: o.host_isa_rdna2_aco,
        }
    }

    pub fn of_target(t: &TargetCaps) -> Self {
        Self {
            native_half: t.profile.native_half(),
            ftz32: t.profile.ftz32(),
            preserve32: t.profile.preserve32(),
            float_controls_32_only: t.float_controls_32_only,
            host_isa_rdna2_aco: t.host_isa_rdna2_aco,
        }
    }

    pub fn apply(self, base: SpirvOptions) -> SpirvOptions {
        SpirvOptions {
            native_half: self.native_half,
            ftz32: self.ftz32,
            preserve32: self.preserve32,
            float_controls_32_only: self.float_controls_32_only,
            host_isa_rdna2_aco: self.host_isa_rdna2_aco,
            ..base
        }
    }
}

/// What production's float decisions read from one physical device.
#[derive(Clone, Copy, Debug)]
pub struct FloatDeviceFacts<'a> {
    pub identity: DeviceIdentity,
    pub device_name: &'a str,
    /// The `shaderFloat16` the device is created with.
    pub shader_float16: bool,
    pub float_controls: vk::PhysicalDeviceFloatControlsProperties<'static>,
}

impl FloatDeviceFacts<'_> {
    /// `radv_debug` is this process's `RADV_DEBUG`; production also applies its driver denylist and `VSV_FORCE_SW_F16`.
    pub fn production_options(&self, radv_debug: Option<&str>) -> HostFloatOptions {
        let id = &self.identity;
        let mut caps = DeviceCapabilities::default();
        publish_capability_facts(
            &mut caps,
            &CapabilityFacts {
                shader_float16: self.shader_float16,
                float_controls: &self.float_controls,
                host_isa_rdna2_aco: detect_host_isa_rdna2_aco(
                    id.driver_id,
                    id.driver_version,
                    id.device_id,
                    self.device_name,
                    radv_debug,
                ),
                identity: id,
                // None of these reaches a float option.
                shader_int8: false,
                subgroup_size_control: SubgroupSizeControlCaps::default(),
                null_descriptor: false,
                pipeline_robustness_ssbo2: false,
                has_maintenance8: false,
                zero_init_workgroup_memory: false,
            },
        );
        HostFloatOptions::of_options(&vesuvite_gpu::shader_cache::host_spirv_options(&caps, true))
    }

    pub fn process_options(&self) -> HostFloatOptions {
        self.production_options(std::env::var(ENV_RADV_DEBUG).ok().as_deref())
    }
}

/// The replay pair as `vulkaninfo` reported it on 2026-12-22: NVIDIA 620.85.2 and RADV 26.3.1 (RAPHAEL_MENDOCINO).
pub fn recorded_device_facts(target: TargetId) -> FloatDeviceFacts<'static> {
    use vk::ShaderFloatControlsIndependence as Independence;
    let nv = target == TargetId::Rtx4090W32;
    let independence = if nv { Independence::ALL } else { Independence::TYPE_32_ONLY };
    let float_controls = vk::PhysicalDeviceFloatControlsProperties::default()
        .denorm_behavior_independence(independence)
        .rounding_mode_independence(independence)
        .shader_signed_zero_inf_nan_preserve_float16(true)
        .shader_signed_zero_inf_nan_preserve_float32(true)
        .shader_signed_zero_inf_nan_preserve_float64(true)
        .shader_denorm_preserve_float16(true)
        .shader_denorm_preserve_float32(!nv)
        .shader_denorm_preserve_float64(!nv)
        .shader_denorm_flush_to_zero_float16(!nv)
        .shader_denorm_flush_to_zero_float32(!nv)
        .shader_denorm_flush_to_zero_float64(!nv)
        .shader_rounding_mode_rte_float16(true)
        .shader_rounding_mode_rte_float32(true)
        .shader_rounding_mode_rte_float64(true)
        .shader_rounding_mode_rtz_float16(!nv)
        .shader_rounding_mode_rtz_float32(true)
        .shader_rounding_mode_rtz_float64(true);
    let (vendor_id, device_id, driver_id, driver_version, device_name) = if nv {
        (VENDOR_NVIDIA, 0x2684, vk::DriverId::NVIDIA_PROPRIETARY, 2_601_861_248, "NVIDIA GeForce RTX 4090")
    } else {
        (
            VENDOR_AMD,
            0x164e,
            vk::DriverId::MESA_RADV,
            109_064_193,
            "AMD Ryzen 9 7900X 12-Core Processor (RADV RAPHAEL_MENDOCINO)",
        )
    };
    FloatDeviceFacts {
        identity: DeviceIdentity {
            vendor_id,
            device_id,
            driver_version,
            driver_id: driver_id.as_raw(),
            ..DeviceIdentity::default()
        },
        device_name,
        shader_float16: true,
        float_controls,
    }
}

/// Requires a v2 translation to carry exactly the `requested` host float options.
pub fn attest_host_float(selected: &vesuvite_shader::Selected, requested: HostFloatOptions) -> Result<(), String> {
    let id = selected
        .translation_identity
        .as_ref()
        .ok_or("v2 translation carries no identity to attest the host float options")?;
    let got = HostFloatOptions::of_target(&id.options.target);
    if got == requested {
        Ok(())
    } else {
        Err(format!("requested host float options {requested:?} but v2 translated {got:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::types::REQUIRED_TARGETS;

    const RADV: HostFloatOptions = HostFloatOptions {
        native_half: true,
        ftz32: true,
        preserve32: true,
        float_controls_32_only: true,
        host_isa_rdna2_aco: true,
    };

    /// `VSV_FORCE_SW_F16=1` in the test process drops native half in production too.
    fn half() -> bool {
        std::env::var("VSV_FORCE_SW_F16").as_deref() != Ok("1")
    }

    #[test]
    fn recorded_pair_gets_productions_float_options() {
        let options = |t| recorded_device_facts(t).production_options(None);
        let nv = HostFloatOptions { native_half: half(), ..HostFloatOptions::default() };
        assert_eq!(options(TargetId::Rtx4090W32), nv);
        for t in [TargetId::RadvW64, TargetId::RadvW32] {
            assert_eq!(options(t), HostFloatOptions { native_half: half(), ..RADV }, "{t}");
        }
    }

    #[test]
    fn each_device_fact_moves_only_its_own_options() {
        let radv = recorded_device_facts(TargetId::RadvW64);
        let full = HostFloatOptions { native_half: half(), ..RADV };
        assert_eq!(radv.production_options(Some("nocache,llvm")), HostFloatOptions { host_isa_rdna2_aco: false, ..full });
        assert_eq!(
            FloatDeviceFacts { shader_float16: false, ..radv }.production_options(None),
            HostFloatOptions { native_half: false, ..full }
        );
        let old_mesa = DeviceIdentity { driver_version: 26 << 22 | 2 << 12, ..radv.identity };
        assert_eq!(
            FloatDeviceFacts { identity: old_mesa, ..radv }.production_options(None),
            HostFloatOptions { host_isa_rdna2_aco: false, ..full }
        );
        let mut no_flush = radv;
        no_flush.float_controls.shader_denorm_flush_to_zero_float32 = vk::FALSE;
        assert_eq!(no_flush.production_options(None), HostFloatOptions { ftz32: false, ..full });
        let bare = FloatDeviceFacts { float_controls: Default::default(), shader_float16: false, ..radv };
        assert_eq!(
            bare.production_options(None),
            HostFloatOptions { host_isa_rdna2_aco: true, ..HostFloatOptions::default() }
        );
    }

    #[test]
    fn options_and_translator_target_round_trip_every_bit() {
        for bits in 0u32..32 {
            let b = |i: u32| bits >> i & 1 != 0;
            let want = HostFloatOptions {
                native_half: b(0),
                ftz32: b(1),
                preserve32: b(2),
                float_controls_32_only: b(3),
                host_isa_rdna2_aco: b(4),
            };
            let o = want.apply(SpirvOptions {
                host_wave: Some(vesuvite_shader::v2::ir::Width::W32),
                ..SpirvOptions::default()
            });
            assert_eq!(HostFloatOptions::of_options(&o), want);
            let v2 = vesuvite_shader::v2_options(&o).expect("v2 options");
            assert_eq!(HostFloatOptions::of_target(&v2.target), want, "bits {bits:#x}");
        }
    }

    #[test]
    fn synthetic_census_carries_the_recorded_float_options() {
        let profiles = crate::synthetic_census_profiles();
        for t in REQUIRED_TARGETS {
            assert_eq!(profiles[&t].host_float, recorded_device_facts(t).process_options(), "{t}");
        }
    }
}
