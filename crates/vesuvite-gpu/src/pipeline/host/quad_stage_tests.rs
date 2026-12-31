use vesuvite_gpu_abi::interface::ShaderInterface;

use super::*;
use crate::pipeline::host::sidecar::test_containers::minimal_vs_container;
use crate::pipeline::interface::tests::{run_on, shader, translate_on};
use crate::pipeline::interface::{Choice, chosen};

/// The descriptor of a whole pipeline, which the live build and the preparation compile, and that of the fragment library: each has our own stage in the form its first stage reads by, and no digest of one form is the other's.
#[test]
fn our_quad_mask_stage_is_of_the_pipelines_interface_on_every_path() {
    let g = GraphicsState::default();
    let icaps = IdentityCaps::of(&vesuvite_gpu_abi::DeviceCapabilities::default());
    let code = |first: &Shader| interface::quad_stage(first).expect("made").spirv_bytes().to_vec();
    let made = [0, 1].map(|k_high| {
        let title = Arc::new(Shader { container: Arc::new(minimal_vs_container()), ..Arc::into_inner(shader("vertex", "3000000000000001")).unwrap() });
        translate_on(k_high, &title, &[0, 1].map(|slot| (slot, vesuvite_gpu_abi::push_plan::RootKind::Table)));
        let (shaders, choice) = chosen(run_on(k_high), vec![title], Some(&g), true);
        assert_eq!((choice, shaders[0].interface()), (Choice::Records, Some(ShaderInterface::Records { k_high })));
        let full = full_graphics(&shaders, &g, true, &icaps).unwrap_or_else(|miss| panic!("{miss:?}"));
        let library = frag_desc(&shaders, &g, true).unwrap_or_else(|miss| panic!("{miss:?}"));
        assert!(full.quad_stage && library.quad_stage);
        let [whole, part] = [&full.desc, &library.desc].map(|desc| desc.ps.as_ref().expect("our stage").bytes().to_vec());
        assert!(whole == code(&shaders[0]) && part == whole, "{:?}", shaders[0]);
        assert_eq!([&full.desc.ps_schema, &library.desc.ps_schema].map(|schema| schema.interface), [shaders[0].interface(); 2]);
        let mode = CacheModeSet::EMPTY;
        (digest(&GraphicsId::of(&full.desc, &icaps), mode), digest(&FragId::of(&library.desc), mode))
    });
    let [near, far] = made;
    assert!(near.0 != far.0 && near.1 != far.1);
}
