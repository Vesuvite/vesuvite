//! T5: draws of a vertex or a mesh stage with a pixel stage, and the state they stand under: targets, samples, and the mask of a quad's samples.

use std::collections::HashMap;

use vesuvite_gpu_abi::ImageId;
use vesuvite_gpu_abi::push_plan::QUAD_MASK_AT;

use super::*;
use crate::texevents::TestRefill;

pub(super) const RGBA8: u32 = 28;
pub(super) const D32: u32 = 40;
pub(super) const COLOR_TARGET: u32 = 1;
pub(super) const DEPTH_TARGET: u32 = 2;

/// A target texture of the title's.
pub(super) fn texture(format: u32, flags: u32) -> This {
    let mut desc = [0u32; 14];
    (desc[0], desc[2], desc[4], desc[6]) = (3, 0x1_0000, 64, 64);
    (desc[7], desc[8], desc[9], desc[12]) = (1 | 1 << 16, format, 1, flags);
    crate::resource::test_committed_texture(&desc)
}

/// The handle of a target view of `of`, and its image.
pub(super) fn target(of: This, depth: bool) -> (u64, ImageId) {
    let handle = Box::leak(Box::new([0u128; 8])).as_mut_ptr() as u64;
    if depth {
        crate::descriptor::create_dsv(std::ptr::null(), of, &[D32, 3, 0, 0, 0, 0], handle);
    } else {
        crate::descriptor::create_rtv(std::ptr::null(), of, &[RGBA8, 4, 0, 0, 0, 0], handle);
    }
    (handle, crate::resource::host_resource(of).expect("an image"))
}

#[test]
fn draws_run_by_a_worker_have_the_targets_the_samples_and_the_quad_mask_they_have_in_place() {
    if !alone(module_path!(), "draws_run_by_a_worker_have_the_targets_the_samples_and_the_quad_mask_they_have_in_place") {
        return;
    }
    as_in_place(false);
}

#[test]
fn mesh_draws_run_by_a_worker_have_the_targets_the_samples_and_the_quad_mask_they_have_in_place() {
    if alone(module_path!(), "mesh_draws_run_by_a_worker_have_the_targets_the_samples_and_the_quad_mask_they_have_in_place") {
        as_in_place(true);
    }
}

/// `mesh`: the first stage is a mesh stage, not a vertex stage.
fn as_in_place(mesh: bool) {
    let [_, vertex, meshes, pixel] = programs();
    let first = if mesh { meshes } else { vertex };
    let mut b = with_workers();
    // Each image has the description it is made with.
    *b.backend.described.lock().unwrap() = Some(HashMap::new());
    let [one, four] = [1, 4].map(|samples| Pipe::graphics([&first, &pixel], mesh, samples));
    // As the first masked draw asks for them; until they are made such draws are refused.
    let quads = [&one, &four].map(|pipe| {
        let _ = crate::pipeline::quad_pipeline(pipe.title);
        crate::pipeline::wait_until_all_made();
        let quad = crate::pipeline::quad_pipeline(pipe.title).expect("made");
        assert!(quad.id != pipe.host.id, "a variant of its own, on records");
        quad.id
    });
    let ids = [one.host.id, four.host.id];

    let images = [1, 2].map(|n: u32| {
        let (texture, view) = TestRefill::unsent(0x5_C200_0000 + (u64::from(n) << 20), 0x5_BFF0_0000, ImageId::from_parts(n, 1));
        texture.hosted().set_sent(1);
        (texture, view)
    });
    let tables = images.each_ref().map(|(_, view)| {
        let record = b.record(view);
        b.table(&[record])
    });
    let [red, green] = [(); 2].map(|()| target(texture(RGBA8, COLOR_TARGET), false));
    let depth = target(texture(D32, DEPTH_TARGET), true);

    let names = layout(1, [&[0], &[], &[]]);
    let table = |n: usize| Call::Table { compute: false, at: tables[n], filled: Some(names) };
    let targets = |colors: &[(u64, ImageId)], depth: Option<(u64, ImageId)>| Call::Targets(colors.iter().map(|color| color.0).collect(), depth.map(|depth| depth.0));
    // Sample 0 of the quad's first pixel, sample 1 of its third: with one sample a pixel the third is off.
    const MASK: u64 = 1 | 2 << 32;
    /// Of the second and the fourth pixel.
    const OTHERS: u64 = 1 << 16 | 8 << 48;
    let draw = || if mesh { Call::DrawMesh } else { Call::Draw };
    let calls = [
        targets(&[red], Some(depth)), Call::Topology(4), Call::Pipeline(one.title), table(0), draw(),
        Call::QuadMask(MASK), draw(),
        // A pipeline ends the mask.
        targets(&[green, red], None), Call::Pipeline(four.title), draw(),
        Call::QuadMask(MASK), draw(),
        targets(&[], Some(depth)), Call::QuadMask(OTHERS), draw(),
        targets(&[green], None), Call::Pipeline(one.title), table(1), draw(),
    ];
    let here = in_place(&mut b, &calls);
    let list = TitleList::new(&b);
    list.calls(&calls);
    list.close();
    let there = by_workers(&b, 6);
    assert!(there.iter().all(|bind| bind.cmd == list.cmd));
    list.is_through(&b, 6);

    let [red, green, depth] = [red, green, depth].map(|target| target.1);
    let want = [
        (ids[0], 0b1111, vec![red, depth]),
        (quads[0], 0b0001, vec![red, depth]),
        (ids[1], 0b1111, vec![green, red]),
        (quads[1], 0b0101, vec![green, red]),
        (quads[1], 0b1010, vec![depth]),
        (ids[0], 0b1111, vec![green]),
    ];
    assert_eq!((here.len(), there.len()), (6, 6));
    let [first, second] = tables.map(|at| at as u32);
    for (n, (pipeline, mask, targets)) in want.into_iter().enumerate() {
        for bind in [&here[n], &there[n]] {
            // One that goes on with the pipeline of the draw before is not told it again.
            let named = if n == 4 { None } else { Some(pipeline) };
            assert_eq!((bind.compute, bind.pipeline, bind.push[usize::from(QUAD_MASK_AT)], &bind.targets), (false, named, mask, &targets), "draw {n}");
            assert_eq!(one.root(bind), if n == 5 { second } else { first });
        }
        same_but(&here[n], &there[n], &[]);
    }
    let shown = [&there[0], &there[5]].map(|bind| one.slots(bind));
    assert!(shown[0] != shown[1] && shown.iter().flatten().all(|&slot| slot != NULL_SLOT), "{shown:?}");
    ended(12, 0);
}
