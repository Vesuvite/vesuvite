//! A draw that reads its own depth target, which its state then does not write.
//!
//! The replay gives the shader's view and the target an image each, so both must start from the same bytes: those the capture holds of the view. A capture that lacks a part the draw's tests need leaves the draw out.

use vesuvite_perf_format::v1::{BindingSourceKind, BoundResourceInput, ResourceKind};

use super::admit::{PLANE_DEPTH, PLANE_STENCIL, rect_overlaps, texture_subresource_rect};
use super::executor::bench_run::pack_planes;
use super::executor::{attachment_copy_aspects, unpack_x8_d24_unorm_to_f32};
use super::pipeline_state::{DepthFamily, depth_family};
use super::types::{AttachmentPlan, DecodedDepthStencilState};

/// What the capture holds of the target, plane by plane; `None` where neither the capture has the plane nor a test of the draw needs it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnDepth {
    depth: Option<Vec<u8>>,
    stencil: Option<Vec<u8>>,
    /// The depth lies as 24 bits in a word.
    d24: bool,
}

type Bytes<'r> = &'r dyn Fn(&BoundResourceInput) -> Option<Vec<u8>>;

/// One plane of every layer of the target in order, `texel` bytes each; `Ok(None)` if a layer is in no view.
fn plane(target: &BoundResourceInput, views: &[&BoundResourceInput], mask: u8, texel: u64, read: Bytes<'_>) -> Result<Option<Vec<u8>>, String> {
    let mut out = Vec::new();
    for slice in target.array_slice..target.array_slice + target.view_layer_count.max(1) {
        let mut found: Option<(&BoundResourceInput, Vec<u8>)> = None;
        for view in views.iter().filter(|v| (v.mip_level, v.array_slice) == (target.mip_level, slice) && texture_subresource_rect(v).2 == mask) {
            let Some(bytes) = read(view) else { continue };
            match &found {
                Some((_, before)) if *before != bytes => return Err(format!("two views of layer {slice} hold other bytes of plane {mask}")),
                Some(_) => {}
                None => found = Some((*view, bytes)),
            }
        }
        let Some((view, bytes)) = found else { return Ok(None) };
        let need = u64::from(view.width) * u64::from(view.height) * texel;
        let of_target = [target.width, target.height].map(|side| (side >> target.mip_level).max(1));
        if [view.width, view.height] != of_target || bytes.len() as u64 != need {
            return Err(format!("layer {slice} of plane {mask} is {}x{} in {} bytes, the target {of_target:?}", view.width, view.height, bytes.len()));
        }
        out.extend(bytes);
    }
    Ok(Some(out))
}

/// The start of the depth target if a view that `required` names reads it, `Ok(None)` if none does. `Err` says what the capture lacks.
pub fn recorded(bindings: &[BoundResourceInput], required: &dyn Fn(&BoundResourceInput) -> bool, state: &DecodedDepthStencilState, read: Bytes<'_>) -> Result<Option<OwnDepth>, String> {
    let Some(target) = bindings.iter().find(|b| b.source == BindingSourceKind::DepthTarget as i32) else { return Ok(None) };
    let of_target = texture_subresource_rect(target);
    let is_view = |b: &&BoundResourceInput| {
        let texture = [ResourceKind::Texture1d, ResourceKind::Texture2d, ResourceKind::Texture3d].iter().any(|&kind| b.resource_kind == kind as i32);
        let source = [BindingSourceKind::TableSrv, BindingSourceKind::ResourceHeap].iter().any(|&source| b.source == source as i32);
        texture && source && !b.writable_uav && target.title_gpu_va != 0 && b.title_gpu_va == target.title_gpu_va && rect_overlaps(&texture_subresource_rect(b), &of_target)
    };
    let views: Vec<&BoundResourceInput> = bindings.iter().filter(is_view).collect();
    if !views.iter().any(|b| required(b)) {
        return Ok(None);
    }
    let family = depth_family(target.dxgi_format).ok_or_else(|| format!("a depth target of format {}", target.dxgi_format))?;
    let depth = plane(target, &views, PLANE_DEPTH, if family == DepthFamily::D16 { 2 } else { 4 }, read)?;
    let stencil = plane(target, &views, PLANE_STENCIL, 1, read)?;
    if depth.is_none() && (state.depth_enable || state.depth_bounds_test_enable) {
        return Err("the draw tests the depth it reads, and the capture does not hold all of it".into());
    }
    if stencil.is_none() && state.stencil_enable {
        return Err("the draw tests the stencil of the target it reads, and the capture does not hold it".into());
    }
    Ok(Some(OwnDepth { depth, stencil, d24: family == DepthFamily::D24S8 }))
}

impl OwnDepth {
    /// As the replay's target takes it on its card. A plane nobody tests and the capture lacks is zeros.
    pub fn packed(&self, target: &AttachmentPlan) -> Result<Vec<u8>, String> {
        use ash::vk;
        let format = vk::Format::from_raw(target.vk_format_raw);
        let texels = u64::from(target.width) * u64::from(target.height) * u64::from(target.layers);
        let unpacked = self.d24 && format != vk::Format::D24_UNORM_S8_UINT;
        let aspects = attachment_copy_aspects(format)?;
        let planes = aspects.iter().map(|aspect| {
            let zeros = || vec![0; (texels * aspect.texel_bytes) as usize];
            match (aspect.aspect, &self.depth, &self.stencil) {
                (vk::ImageAspectFlags::DEPTH, Some(depth), _) if unpacked => unpack_x8_d24_unorm_to_f32(depth),
                (vk::ImageAspectFlags::DEPTH, Some(depth), _) => Ok(depth.clone()),
                (vk::ImageAspectFlags::STENCIL, _, Some(stencil)) => Ok(stencil.clone()),
                (vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL, ..) => Ok(zeros()),
                (other, ..) => Err(format!("a depth target with plane {other:?}")),
            }
        });
        pack_planes(target, &planes.collect::<Result<Vec<_>, _>>()?)
    }
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::*;

    const VA: u64 = 0x500_0000;
    const READS: DecodedDepthStencilState = DecodedDepthStencilState { depth_enable: true, ..OFF };
    const OFF: DecodedDepthStencilState = DecodedDepthStencilState {
        depth_enable: false,
        depth_write_mask: 0,
        depth_func: 7,
        stencil_enable: false,
        stencil_read_mask: 0xff,
        stencil_write_mask: 0,
        front: super::super::types::DecodedStencilOp { fail_op: 1, depth_fail_op: 1, pass_op: 1, func: 8 },
        back: super::super::types::DecodedStencilOp { fail_op: 1, depth_fail_op: 1, pass_op: 1, func: 8 },
        depth_bounds_test_enable: false,
    };

    fn image(source: BindingSourceKind, [format, view]: [u32; 2]) -> BoundResourceInput {
        BoundResourceInput {
            source: source as i32,
            resource_kind: ResourceKind::Texture2d as i32,
            title_gpu_va: VA,
            dxgi_format: format,
            view_dxgi_format: view,
            width: 2,
            height: 1,
            view_mip_count: 1,
            view_layer_count: 1,
            ..Default::default()
        }
    }

    fn attachment(format: vk::Format) -> AttachmentPlan {
        AttachmentPlan {
            slot: 0,
            key: "depth".into(),
            vk_format_raw: format.as_raw(),
            width: 2,
            height: 1,
            layers: 1,
            is_depth: true,
            clear_color_f32: [0.0; 4],
            clear_color_u32: [0; 4],
            clear_depth: 1.0,
            clear_stencil: 0,
            is_integer: false,
        }
    }

    /// Bytes by the view's format: those of D24 in 24 bits, of stencil one a texel.
    fn read(b: &BoundResourceInput) -> Option<Vec<u8>> {
        match b.view_dxgi_format {
            46 => Some([0xff_ffffu32, 0].iter().flat_map(|w| w.to_le_bytes()).collect()),
            47 | 22 => Some(vec![5, 6]),
            _ => Some([0.25f32, 0.75].iter().flat_map(|f| f.to_le_bytes()).collect()),
        }
    }

    fn of(bindings: &[BoundResourceInput], state: &DecodedDepthStencilState) -> Result<Option<OwnDepth>, String> {
        recorded(bindings, &|_| true, state, &read)
    }

    #[test]
    fn the_target_starts_from_the_very_bytes_the_shader_reads() {
        let (target, view) = (image(BindingSourceKind::DepthTarget, [39, 40]), image(BindingSourceKind::TableSrv, [39, 41]));
        let own = of(&[target.clone(), view.clone()], &READS).unwrap().expect("it reads its target");
        assert_eq!(own.packed(&attachment(vk::Format::D32_SFLOAT)), Ok(read(&view).unwrap()));
        assert_eq!(recorded(&[target.clone(), view.clone()], &|_| false, &READS, &read), Ok(None), "a view no stage reads");
        for other in [BoundResourceInput { title_gpu_va: VA + 0x10_0000, ..view.clone() }, BoundResourceInput { mip_level: 1, ..view.clone() }] {
            assert_eq!(of(&[target.clone(), other], &READS), Ok(None));
        }
        assert_eq!(of(&[view], &READS), Ok(None));
    }

    #[test]
    fn a_target_of_24_bits_holds_the_same_depth_on_either_card() {
        let own = of(&[image(BindingSourceKind::DepthTarget, [44, 45]), image(BindingSourceKind::TableSrv, [44, 46])], &READS).unwrap().unwrap();
        let on = |format| own.packed(&attachment(format)).unwrap();
        assert_eq!(on(vk::Format::D24_UNORM_S8_UINT)[..8], [0xff, 0xff, 0xff, 0, 0, 0, 0, 0]);
        assert_eq!(on(vk::Format::D32_SFLOAT_S8_UINT)[..8], [1.0f32.to_le_bytes(), 0.0f32.to_le_bytes()].concat());
        assert_eq!(on(vk::Format::D32_SFLOAT_S8_UINT).len(), 18, "the stencil behind it, on 16 bytes");
    }

    #[test]
    fn what_a_test_needs_and_the_capture_lacks_leaves_the_draw_out() {
        let target = image(BindingSourceKind::DepthTarget, [44, 45]);
        let (depth, stencil) = (image(BindingSourceKind::TableSrv, [44, 46]), image(BindingSourceKind::TableSrv, [44, 47]));
        let tests_stencil = DecodedDepthStencilState { stencil_enable: true, ..READS };
        assert!(of(&[target.clone(), stencil.clone()], &READS).unwrap_err().contains("tests the depth it reads"));
        assert!(of(&[target.clone(), depth.clone()], &tests_stencil).unwrap_err().contains("tests the stencil"));
        let both = of(&[target.clone(), depth.clone(), stencil.clone()], &tests_stencil).unwrap().unwrap();
        assert_eq!(both.packed(&attachment(vk::Format::D24_UNORM_S8_UINT)).unwrap()[16..], [5, 6]);
        assert!(of(&[target.clone(), stencil], &OFF).unwrap().is_some(), "nothing tests the depth");
        assert!(recorded(&[target.clone(), depth.clone()], &|_| true, &READS, &|_| None).unwrap_err().contains("does not hold all of it"));
        let layers = BoundResourceInput { view_layer_count: 2, ..target.clone() };
        assert!(of(&[layers, depth.clone()], &READS).unwrap_err().contains("does not hold all of it"), "the second layer is in no view");
        let half = BoundResourceInput { width: 1, ..depth };
        assert!(of(&[target, half], &READS).unwrap_err().contains("the target [2, 1]"));
    }
}
