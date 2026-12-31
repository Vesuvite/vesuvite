//! CPU tests of the shared corpus helpers, run only by `rdna2_cpu_oracle`.

use super::common::*;
use vesuvite_shader::emit_spirv::SpirvShader;

#[test]
fn stability_checks_all_eight_dispatches_even_after_a_difference() {
    for changed in [1, 7] {
        let mut calls = 0;
        let output = stable_output(|| {
            let image = u8::from(calls == changed);
            calls += 1;
            (vec![0], vec![vec![image]])
        });
        assert_eq!(calls, 8);
        assert_eq!(output, None);
    }
    assert_eq!(stable_output(|| 42), Some(42));
}

#[test]
fn spirv_options_and_translate_respect_enabled_device_caps() {
    let none = gpu::SpirvExtCaps::default();
    let max_only = gpu::SpirvExtCaps { maximal_reconvergence: true, quad_control: false, ..Default::default() };
    let quad_only = gpu::SpirvExtCaps { maximal_reconvergence: false, quad_control: true, ..Default::default() };
    let both = gpu::SpirvExtCaps { maximal_reconvergence: true, quad_control: true, ..Default::default() };
    for (caps, disable_opt, want_max, want_quad) in [
        (none, false, false, false),
        (max_only, true, true, false),
        (quad_only, false, false, false),
        (both, true, true, true),
    ] {
        let opts = spirv_options(caps, disable_opt);
        assert_eq!((opts.maximal_reconvergence, opts.quad_control, opts.disable_opt), (want_max, want_quad, disable_opt));
    }
    let bytes = container::container(&[asm::sopp(asm::op::S_ENDPGM, 0)], 64, 0);
    let ext = b"SPV_KHR_maximal_reconvergence";
    let has_ext = |s: &SpirvShader| s.spirv_bytes().windows(ext.len()).any(|w| w == ext);
    assert!(!has_ext(&translate(&bytes, 64, false, none)));
    assert!(has_ext(&translate(&bytes, 64, false, max_only)));
    assert!(has_ext(&translate(&bytes, 32, true, both)));
}
