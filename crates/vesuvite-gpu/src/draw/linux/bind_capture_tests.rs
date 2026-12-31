//! What a capture keeps of the views of a bind.

use super::*;
use super::super::records::capture_parts::*;
use std::sync::Arc;
use vesuvite_gpu_abi::{DxgiFormat, ResourceDesc, SampleDesc};
use vesuvite_perf_format::v1::{
    BindingSourceKind, ShaderStageKind, UnsupportedBindingReason,
};

fn empty_plan() -> crate::host::micro_capture::ObservedBindPlan {
    crate::host::micro_capture::ObservedBindPlan {
        op_token: 1,
        session_id: 1,
        pipeline_id: 7,
        pipeline_name: "bind_test".to_owned(),
        stages: Vec::new(),
        buffers: Vec::new(),
        textures: Vec::new(),
        samplers: Vec::new(),
        unsupported: Vec::new(),
        depth_bounds: None,
        raster_area: None,
        pair: None,
        records: None,
    }
}

fn typed_buffer_srv(format: u32, base: u64, width: u64, first: u64, count: u32) -> crate::descriptor::View {
    let mut res = [0u32; 14];
    res[0] = 1;
    res[4] = width as u32;
    res[5] = (width >> 32) as u32;
    let mut desc = [0u32; 16];
    desc[0] = format;
    desc[1] = 1;
    desc[4] = first as u32;
    desc[5] = (first >> 32) as u32;
    desc[6] = count;
    desc[10] = base as u32;
    desc[11] = (base >> 32) as u32;
    crate::descriptor::View::Placed(false, res, desc)
}

fn typed_buffer_uav(format: u32, base: u64, width: u64, first: u64, count: u32) -> crate::descriptor::View {
    let mut res = [0u32; 14];
    res[0] = 1;
    res[4] = width as u32;
    res[5] = (width >> 32) as u32;
    let mut desc = [0u32; 16];
    desc[0] = format;
    desc[1] = 1;
    desc[2] = first as u32;
    desc[3] = (first >> 32) as u32;
    desc[4] = count;
    desc[10] = base as u32;
    desc[11] = (base >> 32) as u32;
    crate::descriptor::View::Placed(true, res, desc)
}

/// The memory at `base`, in `shadow`.
fn behind(shadow: &Arc<crate::shadow::Shadow>, base: u64) -> Behind<'_> {
    let (bytes, flags) = shadow.host_shape();
    Behind { buffer: shadow.buffer, offset: shadow.offset(base), end: bytes.min(shadow.span().1), writable: flags & 0x4 != 0, copy: Some(shadow) }
}

/// Keeps `view` as entry `entry` of a table, whose memory is in `shadow`.
fn keeps(list: &HostList, shadow: &Arc<crate::shadow::Shadow>, base: u64, width: u64, at: u64, view: &crate::descriptor::View, entry: u32, plan: &mut crate::host::micro_capture::ObservedBindPlan) {
    let on_element = |element| shadow.on_element(base, element);
    mc_record_buffer(list, &behind(shadow, base), width, at, view, CaptureSourceMode::Table, ShaderStageKind::Compute, 0, entry, plan, on_element);
}

#[test]
fn buffer_resolution_records_on_grid_alias_or_unproven_backing_without_guessing() {
    let list = HostList::new(CmdListHandle::from_parts(910, 1));
    let shadow_buf = BufferId::from_parts(401, 1);
    let grid_buf = BufferId::from_parts(402, 1);
    let start = 0x1000_0000u64;
    let shadow = Arc::new(crate::shadow::Shadow::pieces(shadow_buf, 0, start, 4096));

    let aligned_view = typed_buffer_srv(DxgiFormat::R32G32B32A32_FLOAT.0, start + 32, 256, 2, 4);
    let mut plan_aligned = empty_plan();
    keeps(&list, &shadow, start + 32, 256, start + 32 + 32, &aligned_view, 1, &mut plan_aligned);
    assert!(plan_aligned.unsupported.is_empty());
    assert_eq!(plan_aligned.buffers.len(), 1);
    assert_eq!(plan_aligned.buffers[0].buffer, shadow_buf);
    assert_eq!(plan_aligned.buffers[0].byte_offset, 64);
    assert_eq!(plan_aligned.buffers[0].byte_len, 64);
    assert!(!plan_aligned.buffers[0].alias_barrier_needed);

    let off_grid_base = start + 4;
    let off_grid_view = typed_buffer_srv(DxgiFormat::R32G32B32_FLOAT.0, off_grid_base, 240, 1, 5);
    let mut plan_unproven = empty_plan();
    keeps(&list, &shadow, off_grid_base, 240, off_grid_base + 12, &off_grid_view, 2, &mut plan_unproven);
    assert!(plan_unproven.buffers.is_empty(), "non-fed off-grid SRV must never guess shadow.buffer");
    assert_eq!(plan_unproven.unsupported.len(), 1);
    assert_eq!(plan_unproven.unsupported[0].reason, UnsupportedBindingReason::UnprovenBufferBacking);
    assert_eq!(plan_unproven.unsupported[0].detail, "off_grid_srv_unproven");

    let mut plan_on_grid = empty_plan();
    mc_record_buffer(
        &list,
        &behind(&shadow, off_grid_base),
        240,
        off_grid_base + 12,
        &off_grid_view,
        CaptureSourceMode::Table,
        ShaderStageKind::Compute,
        0,
        2,
        &mut plan_on_grid,
        |el| {
            assert_eq!(el, 12);
            Some((grid_buf, 24, 512))
        },
    );
    assert!(plan_on_grid.unsupported.is_empty());
    assert_eq!(plan_on_grid.buffers.len(), 1);
    assert_eq!(plan_on_grid.buffers[0].buffer, grid_buf, "must capture exact on_grid placed buffer");
    assert_eq!(plan_on_grid.buffers[0].byte_offset, 36, "grid_at (24) + first (1) * 12 = 36");
    assert_eq!(plan_on_grid.buffers[0].byte_len, 60, "count (5) * 12 = 60");
    assert!(plan_on_grid.buffers[0].alias_barrier_needed, "placed on_grid alias must require alias barrier");

    let uav_view = typed_buffer_uav(DxgiFormat::R32_UINT.0, start, 256, 0, 16);
    let mut plan_uav = empty_plan();
    keeps(&list, &shadow, start, 256, start, &uav_view, 3, &mut plan_uav);
    assert!(plan_uav.buffers.is_empty(), "non-writable shadow UAV must not be captured as proven");
    assert_eq!(plan_uav.unsupported.len(), 1);
    assert_eq!(plan_uav.unsupported[0].source, BindingSourceKind::TableUav);
    assert_eq!(plan_uav.unsupported[0].reason, UnsupportedBindingReason::UnprovenBufferBacking);
    assert_eq!(plan_uav.unsupported[0].detail, "uav_not_writable");
}

#[test]
fn image_subresource_range_matches_srv_uav_and_rejects_msaa() {
    let base_cube = ResourceDesc {
        dimension: 3,
        width: 32,
        height: 32,
        depth_or_array_size: 12,
        mip_levels: 4,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        ..ResourceDesc::default()
    };
    let mut cube_words = [0u32; 10];
    cube_words[0] = DxgiFormat::R8G8B8A8_UNORM.0;
    cube_words[1] = 9;
    cube_words[4] = 1;
    cube_words[5] = 2;
    assert_eq!(
        mc_image_subresource_range(&base_cube, false, Some(&cube_words), &[], None),
        Ok((1, 2, 0, 6, 0, DxgiFormat::R8G8B8A8_UNORM.0))
    );

    let mut cube_arr_words = [0u32; 10];
    cube_arr_words[0] = DxgiFormat::R8G8B8A8_UNORM.0;
    cube_arr_words[1] = 10;
    cube_arr_words[4] = 0;
    cube_arr_words[5] = 3;
    cube_arr_words[6] = 0;
    cube_arr_words[7] = 2;
    assert_eq!(
        mc_image_subresource_range(&base_cube, false, Some(&cube_arr_words), &[], None),
        Ok((0, 3, 0, 12, 0, DxgiFormat::R8G8B8A8_UNORM.0))
    );

    let mut uav_arr_words = [0u32; 10];
    uav_arr_words[0] = DxgiFormat::R8G8B8A8_UNORM.0;
    uav_arr_words[1] = 5;
    uav_arr_words[2] = 2;
    uav_arr_words[3] = 3;
    uav_arr_words[4] = 4;
    assert_eq!(
        mc_image_subresource_range(&base_cube, true, Some(&uav_arr_words), &[], None),
        Ok((2, 1, 3, 4, 0, DxgiFormat::R8G8B8A8_UNORM.0))
    );

    let mut msaa_words = [0u32; 10];
    msaa_words[1] = 6;
    assert_eq!(
        mc_image_subresource_range(&base_cube, false, Some(&msaa_words), &[], None),
        Err((UnsupportedBindingReason::MsaaImage, "msaa_srv_dimension"))
    );

    let base_msaa = ResourceDesc {
        sample_desc: SampleDesc { count: 4, quality: 0 },
        ..base_cube
    };
    assert_eq!(
        mc_image_subresource_range(&base_msaa, false, None, &[], None),
        Err((UnsupportedBindingReason::MsaaImage, "msaa_image"))
    );

    let base_3d = ResourceDesc {
        dimension: 4,
        width: 16,
        height: 16,
        depth_or_array_size: 8,
        mip_levels: 3,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        ..ResourceDesc::default()
    };
    let mut uav_3d = [0u32; 10];
    uav_3d[1] = 8;
    uav_3d[2] = 1;
    uav_3d[3] = 0;
    uav_3d[4] = 4;
    assert_eq!(
        mc_image_subresource_range(&base_3d, true, Some(&uav_3d), &[], None),
        Ok((1, 1, 0, 1, 0, 0))
    );
}

#[test]
fn image_subresource_range_classifies_partial_3d_uav_and_view_format_casts() {
    let base_3d = ResourceDesc {
        dimension: 4,
        width: 16,
        height: 16,
        depth_or_array_size: 8,
        mip_levels: 3,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        ..ResourceDesc::default()
    };
    let mut full_3d = [0u32; 10];
    full_3d[0] = DxgiFormat::R8G8B8A8_UNORM.0;
    full_3d[1] = 8;
    full_3d[2] = 1;
    full_3d[3] = 0;
    full_3d[4] = 4;
    assert_eq!(
        mc_image_subresource_range(&base_3d, true, Some(&full_3d), &[], None),
        Ok((1, 1, 0, 1, 0, DxgiFormat::R8G8B8A8_UNORM.0))
    );

    let mut partial_len_3d = full_3d;
    partial_len_3d[4] = 2;
    assert_eq!(
        mc_image_subresource_range(&base_3d, true, Some(&partial_len_3d), &[], None),
        Err((UnsupportedBindingReason::UnsupportedDimension, "partial_uav_3d_slices"))
    );

    let mut partial_offset_3d = full_3d;
    partial_offset_3d[3] = 1;
    partial_offset_3d[4] = 3;
    assert_eq!(
        mc_image_subresource_range(&base_3d, true, Some(&partial_offset_3d), &[], None),
        Err((UnsupportedBindingReason::UnsupportedDimension, "partial_uav_3d_slices"))
    );

    let base_2d = ResourceDesc {
        dimension: 3,
        width: 32,
        height: 32,
        depth_or_array_size: 1,
        mip_levels: 4,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        ..ResourceDesc::default()
    };
    let mut srv_srgb = [0u32; 10];
    srv_srgb[0] = DxgiFormat::R8G8B8A8_UNORM_SRGB.0;
    srv_srgb[1] = 4;
    srv_srgb[4] = 0;
    srv_srgb[5] = 4;
    assert_eq!(
        mc_image_subresource_range(&base_2d, false, Some(&srv_srgb), &[], None),
        Ok((0, 4, 0, 1, 0, DxgiFormat::R8G8B8A8_UNORM_SRGB.0)),
        "sRGB view of a UNORM image reads its bytes as they lie"
    );

    let mut srv_uint = srv_srgb;
    srv_uint[0] = DxgiFormat::R8G8B8A8_UINT.0;
    assert_eq!(
        mc_image_subresource_range(&base_2d, false, Some(&srv_uint), &[], None),
        Ok((0, 4, 0, 1, 0, DxgiFormat::R8G8B8A8_UINT.0))
    );

    let mut uav_uint = [0u32; 10];
    uav_uint[0] = DxgiFormat::R8G8B8A8_UINT.0;
    uav_uint[1] = 4;
    uav_uint[2] = 0;
    assert_eq!(
        mc_image_subresource_range(&base_2d, true, Some(&uav_uint), &[], None),
        Ok((0, 1, 0, 1, 0, DxgiFormat::R8G8B8A8_UINT.0))
    );

    let mut uav_srgb_linear = [0u32; 10];
    uav_srgb_linear[0] = DxgiFormat::R8G8B8A8_UNORM_SRGB.0;
    uav_srgb_linear[1] = 4;
    uav_srgb_linear[2] = 0;
    assert_eq!(
        mc_image_subresource_range(&base_2d, true, Some(&uav_srgb_linear), &[], None),
        Ok((0, 1, 0, 1, 0, DxgiFormat::R8G8B8A8_UNORM.0))
    );

    let base_typeless = ResourceDesc { format: DxgiFormat::R8G8B8A8_TYPELESS, ..base_2d };
    let mut srv_from_typeless = srv_srgb;
    srv_from_typeless[0] = DxgiFormat::R8G8B8A8_UNORM.0;
    assert_eq!(
        mc_image_subresource_range(&base_typeless, false, Some(&srv_from_typeless), &[], None),
        Ok((0, 4, 0, 1, 0, DxgiFormat::R8G8B8A8_UNORM.0))
    );
    assert_eq!(
        mc_image_subresource_range(&base_typeless, false, None, &[], None),
        Err((UnsupportedBindingReason::UnsupportedImageFormat, "typeless_image_view"))
    );
}

#[test]
fn unfound_texevent_reports_untracked_without_making_a_texture() {
    let list = HostList::new(CmdListHandle::from_parts(927, 1));
    let mut plan = empty_plan();
    mc_record_texevent_binding(
        |_| unreachable!(),
        &list,
        None,
        0x5000_0000,
        CaptureSourceMode::Table,
        ShaderStageKind::Pixel,
        1,
        3,
        &mut plan,
    );
    assert!(plan.textures.is_empty());
    assert_eq!(plan.unsupported.len(), 1);
    assert_eq!(plan.unsupported[0].reason, UnsupportedBindingReason::UnresolvedBacking);
    assert_eq!(plan.unsupported[0].detail, "untracked_texevent");
    assert_eq!(plan.unsupported[0].title_gpu_va, 0x5000_0000);
}

#[test]
fn image_range_accepts_depth_stencil_srgb_and_same_size_casts() {
    let desc = |format: DxgiFormat| ResourceDesc {
        dimension: 3,
        width: 16,
        height: 16,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        ..ResourceDesc::default()
    };
    let srv = |format: u32, plane: u32| {
        let mut w = [0u32; 10];
        w[0] = format;
        w[1] = 4;
        w[5] = 1;
        w[6] = plane;
        w
    };
    let ok = |base: &ResourceDesc, w: [u32; 10]| mc_image_subresource_range(base, false, Some(&w), &[], None);

    assert_eq!(ok(&desc(DxgiFormat(40)), srv(41, 0)), Ok((0, 1, 0, 1, 0, 41)), "R32_FLOAT view of D32_FLOAT");
    assert_eq!(ok(&desc(DxgiFormat(39)), srv(41, 0)), Ok((0, 1, 0, 1, 0, 41)), "R32_FLOAT view of R32_TYPELESS");
    assert_eq!(ok(&desc(DxgiFormat(45)), srv(46, 0)), Ok((0, 1, 0, 1, 0, 46)), "depth plane of D24S8");
    assert_eq!(ok(&desc(DxgiFormat(45)), srv(47, 1)), Ok((0, 1, 0, 1, 1, 47)), "stencil plane of D24S8");
    assert_eq!(ok(&desc(DxgiFormat(28)), srv(29, 0)), Ok((0, 1, 0, 1, 0, 29)), "sRGB view of UNORM");
    assert_eq!(ok(&desc(DxgiFormat(28)), srv(42, 0)), Ok((0, 1, 0, 1, 0, 42)), "R32_UINT bit cast of RGBA8");
    assert_eq!(ok(&desc(DxgiFormat(24)), srv(41, 0)), Ok((0, 1, 0, 1, 0, 41)), "R32_FLOAT bit cast of R10G10B10A2");
    assert_eq!(
        ok(&desc(DxgiFormat(28)), srv(10, 0)),
        Err((UnsupportedBindingReason::UnsupportedImageFormat, "view_format_override")),
        "8-byte view of a 4-byte image"
    );
    assert_eq!(
        ok(&desc(DxgiFormat(28)), srv(39, 0)),
        Err((UnsupportedBindingReason::UnsupportedImageFormat, "view_format_override")),
        "typeless views never bit cast"
    );
    assert_eq!(
        ok(&desc(DxgiFormat(28)), srv(27, 0)),
        Err((UnsupportedBindingReason::UnsupportedImageFormat, "view_format_override")),
        "same-family typeless views are also rejected"
    );
    assert!(!mc_view_format_reads_image(71, 28, &[]), "a block-compressed view never bit casts a texel image");
}

#[test]
fn view_format_casts_and_typeless_default_view_recovery() {
    let base_2d = ResourceDesc {
        dimension: 3,
        width: 32,
        height: 32,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        ..ResourceDesc::default()
    };
    assert!(!mc_view_format_reads_image(71, 28, &[]));
    assert!(mc_view_format_reads_image(71, 28, &[71]));
    assert!(!mc_view_format_reads_image(70, 28, &[70]), "typeless cast must remain rejected");

    let mut bc1_srv = [0u32; 10];
    bc1_srv[0] = 71;
    bc1_srv[1] = 4;
    bc1_srv[5] = 1;
    assert_eq!(
        mc_image_subresource_range(&base_2d, false, Some(&bc1_srv), &[71], None),
        Ok((0, 1, 0, 1, 0, 71))
    );

    let base_typeless_rgba8 = ResourceDesc { format: DxgiFormat::R8G8B8A8_TYPELESS, ..base_2d };
    assert_eq!(
        mc_image_subresource_range(&base_typeless_rgba8, true, None, &[], Some(29)),
        Ok((0, 1, 0, 1, 0, 28)),
        "sRGB UAV default view recovers concrete format and linearizes"
    );
    assert_eq!(
        mc_image_subresource_range(&base_typeless_rgba8, false, None, &[], Some(29)),
        Ok((0, 1, 0, 1, 0, 29))
    );
    let base_typeless_r32 = ResourceDesc { format: DxgiFormat(39), ..base_2d };
    assert_eq!(
        mc_image_subresource_range(&base_typeless_r32, false, None, &[], Some(40)),
        Ok((0, 1, 0, 1, 0, 40))
    );
    assert_eq!(
        mc_image_subresource_range(&base_typeless_rgba8, false, None, &[], None),
        Err((UnsupportedBindingReason::UnsupportedImageFormat, "typeless_image_view"))
    );
    assert_eq!(
        mc_image_subresource_range(&base_typeless_rgba8, false, None, &[], Some(27)),
        Err((UnsupportedBindingReason::UnsupportedImageFormat, "typeless_image_view"))
    );
}

#[test]
fn twin_uav_selection_matches_buffer_views_and_bumps_dirty_gen() {
    use crate::descriptor::host::TextureSide;
    use crate::host::micro_capture::CapturedTexture;
    use crate::resource::{HostTexture, Twin};
    use vesuvite_gpu_abi::{HostAspects, ImageId, ImageShape};

    let shape = ImageShape {
        mips: 1,
        layers: 1,
        guest_planes: 1,
        host_aspects: HostAspects::Color,
        split_ds_layouts: false,
    };
    let depth_img = ImageId::from_parts(901, 1);
    let stencil_img = ImageId::from_parts(902, 1);
    let plane_img = ImageId::from_parts(903, 1);
    let single_img = ImageId::from_parts(904, 1);

    let depth_copy = HostTexture::test_with_shape_and_flags(depth_img, shape, 0, 0x6, false);
    let stencil_colour = HostTexture::test_with_shape_and_flags(stencil_img, shape, 0, 0x4, false);
    let depth_plane = HostTexture::test_with_shape_and_flags(plane_img, shape, 0, 0x4, false);
    let single_colour = HostTexture::test_with_shape_and_flags(single_img, shape, 0, 0x4, false);

    let desc_of = |img: ImageId| {
        let fmt = if img == stencil_img {
            60
        } else if img == plane_img || img == single_img {
            39
        } else {
            44
        };
        ResourceDesc {
            dimension: 3,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DxgiFormat(fmt),
            sample_desc: SampleDesc { count: 1, quality: 0 },
            ..ResourceDesc::default()
        }
    };

    let list = HostList::new(CmdListHandle::from_parts(940, 1));
    let twin = Twin::test_twin(Arc::clone(&stencil_colour), true, Some(Arc::clone(&depth_plane)));

    let mut stencil_words = [0u32; 10];
    stencil_words[0] = 47;
    stencil_words[1] = 4;
    stencil_words[3] = 1;
    let mut plan_stencil = empty_plan();
    let depth_gen_before = depth_copy.mutation_gen();
    let stencil_gen_before = stencil_colour.mutation_gen();
    let side = TextureSide { copy: Some(Arc::clone(&depth_copy)), twin: Some(Arc::clone(&twin)), ..TextureSide::default() };
    mc_record_image(desc_of, &list, &side, None, Some(&stencil_words), true, 0, || None, BindingSourceKind::TableUav, true, ShaderStageKind::Compute, 0, 0, &mut plan_stencil);
    assert!(plan_stencil.unsupported.is_empty());
    assert_eq!(plan_stencil.textures.len(), 1);
    assert_eq!(plan_stencil.textures[0].plane, 0);
    assert_eq!(plan_stencil.textures[0].view_dxgi_format, 62);
    assert!(matches!(&plan_stencil.textures[0].texture, CapturedTexture::Host(t) if t.image == stencil_img));
    assert!(depth_copy.mutation_gen() > depth_gen_before);
    assert!(stencil_colour.mutation_gen() > stencil_gen_before);

    let mut depth_words = [0u32; 10];
    depth_words[0] = 46;
    depth_words[1] = 4;
    let mut plan_depth = empty_plan();
    let plane_gen_before = depth_plane.mutation_gen();
    let side = TextureSide { copy: Some(Arc::clone(&depth_copy)), twin: Some(Arc::clone(&twin)), ..TextureSide::default() };
    mc_record_image(desc_of, &list, &side, None, Some(&depth_words), true, 0, || None, BindingSourceKind::TableUav, true, ShaderStageKind::Compute, 0, 1, &mut plan_depth);
    assert!(plan_depth.unsupported.is_empty());
    assert_eq!(plan_depth.textures.len(), 1);
    assert_eq!(plan_depth.textures[0].plane, 0);
    assert_eq!(plan_depth.textures[0].view_dxgi_format, 41);
    assert!(matches!(&plan_depth.textures[0].texture, CapturedTexture::Host(t) if t.image == plane_img));
    assert!(depth_plane.mutation_gen() > plane_gen_before);

    let missing_plane = Twin::test_twin(Arc::clone(&stencil_colour), true, None);
    let mut plan_missing = empty_plan();
    let side = TextureSide { copy: Some(Arc::clone(&depth_copy)), twin: Some(missing_plane), ..TextureSide::default() };
    mc_record_image(desc_of, &list, &side, None, Some(&depth_words), true, 0, || None, BindingSourceKind::TableUav, true, ShaderStageKind::Compute, 0, 2, &mut plan_missing);
    assert!(plan_missing.textures.is_empty());
    assert_eq!(plan_missing.unsupported.len(), 1);
    assert_eq!(plan_missing.unsupported[0].reason, UnsupportedBindingReason::UnsupportedImageFormat);
    assert_eq!(plan_missing.unsupported[0].detail, "twin_image_view");

    let single_twin = Twin::test_twin(Arc::clone(&single_colour), false, None);
    let mut plan_single = empty_plan();
    let side = TextureSide { copy: Some(Arc::clone(&depth_copy)), twin: Some(single_twin), ..TextureSide::default() };
    mc_record_image(desc_of, &list, &side, None, None, true, 0, || None, BindingSourceKind::TableUav, true, ShaderStageKind::Compute, 0, 3, &mut plan_single);
    assert!(plan_single.unsupported.is_empty());
    assert_eq!(plan_single.textures.len(), 1);
    assert_eq!(plan_single.textures[0].plane, 0);
    assert_eq!(plan_single.textures[0].view_dxgi_format, 41);
    assert!(matches!(&plan_single.textures[0].texture, CapturedTexture::Host(t) if t.image == single_img));
}

#[test]
fn buffer_resolution_clamps_to_copy_window_and_fails_closed_past_copy() {
    let list = HostList::new(CmdListHandle::from_parts(941, 1));
    let shadow_buf = BufferId::from_parts(950, 1);
    let start = 0x3000_0000u64;
    let shadow = Arc::new(crate::shadow::Shadow::pieces(shadow_buf, 0, start, 256));

    let mut raw_res = [0u32; 14];
    raw_res[0] = 1;
    raw_res[4] = 1024;
    let mut raw_desc = [0u32; 16];
    raw_desc[0] = 39;
    raw_desc[1] = 1;
    raw_desc[6] = 256;
    raw_desc[8] = 1;
    raw_desc[10] = (start + 16) as u32;
    raw_desc[11] = ((start + 16) >> 32) as u32;
    let raw_view = crate::descriptor::View::Placed(false, raw_res, raw_desc);
    let mut plan_raw = empty_plan();
    keeps(&list, &shadow, start + 16, 1024, start + 16, &raw_view, 0, &mut plan_raw);
    assert!(plan_raw.unsupported.is_empty());
    assert_eq!(plan_raw.buffers.len(), 1);
    assert_eq!(plan_raw.buffers[0].byte_offset, 16);
    assert_eq!(plan_raw.buffers[0].byte_len, 240);

    let aligned_view = typed_buffer_srv(DxgiFormat::R32_FLOAT.0, start + 16, 1024, 0, 256);
    let mut plan_aligned = empty_plan();
    keeps(&list, &shadow, start + 16, 1024, start + 16, &aligned_view, 1, &mut plan_aligned);
    assert!(plan_aligned.unsupported.is_empty());
    assert_eq!(plan_aligned.buffers.len(), 1);
    assert_eq!(plan_aligned.buffers[0].byte_offset, 16);
    assert_eq!(plan_aligned.buffers[0].byte_len, 240);

    let past_first = typed_buffer_srv(DxgiFormat::R32_FLOAT.0, start + 16, 1024, 60, 4);
    let mut plan_past_first = empty_plan();
    keeps(&list, &shadow, start + 16, 1024, start + 16 + 240, &past_first, 2, &mut plan_past_first);
    assert!(plan_past_first.buffers.is_empty());
    assert_eq!(plan_past_first.unsupported.len(), 1);
    assert_eq!(plan_past_first.unsupported[0].detail, "buffer_view_past_copy");

    let past_offset = typed_buffer_srv(DxgiFormat::R32_FLOAT.0, start + 256, 64, 0, 4);
    let mut plan_past_offset = empty_plan();
    keeps(&list, &shadow, start + 256, 64, start + 256, &past_offset, 3, &mut plan_past_offset);
    assert!(plan_past_offset.buffers.is_empty());
    assert_eq!(plan_past_offset.unsupported.len(), 1);
    assert_eq!(plan_past_offset.unsupported[0].detail, "buffer_offset_past_copy");
}

#[test]
fn console_sampler_canonicalizes_to_13_d3d12_words() {
    let mut linear_words = [0u32; 27];
    linear_words[1] = 1;
    linear_words[2] = 1;
    linear_words[3] = 2;
    linear_words[5] = 0;
    linear_words[6] = 1;
    linear_words[7] = 3;
    linear_words[8] = 3;
    linear_words[9] = 0.5f32.to_bits();
    linear_words[10] = 8.0f32.to_bits();
    linear_words[11] = (-0.25f32).to_bits();
    linear_words[13] = 4;
    linear_words[16] = 1;
    linear_words[17] = 0.0f32.to_bits();
    linear_words[18] = 0.0f32.to_bits();
    linear_words[19] = 0.0f32.to_bits();
    linear_words[20] = 1.0f32.to_bits();
    let canonical = mc_console_sampler_words(&linear_words);
    assert_eq!(canonical.len(), 13);
    assert_eq!(canonical[0], 0x15);
    assert_eq!(&canonical[1..4], &[1, 3, 3]);
    assert_eq!(canonical[4], (-0.25f32).to_bits());
    assert_eq!(canonical[5], 1);
    assert_eq!(canonical[6], 1);
    assert_eq!(
        &canonical[7..11],
        &[0.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()]
    );
    assert_eq!(canonical[11], 0.5f32.to_bits());
    assert_eq!(canonical[12], 8.0f32.to_bits());

    let mut aniso_min = [0u32; 27];
    aniso_min[1] = 3;
    aniso_min[2] = 3;
    aniso_min[3] = 0;
    aniso_min[5] = 1;
    aniso_min[6] = 1;
    aniso_min[7] = 1;
    aniso_min[8] = 1;
    aniso_min[9] = 1.5f32.to_bits();
    aniso_min[10] = 9.0f32.to_bits();
    aniso_min[13] = 8;
    aniso_min[16] = 0;
    let aniso_words = mc_sampler_words(&crate::descriptor::View::ConsoleSampler(aniso_min))
        .expect("console sampler canonicalizes");
    assert_eq!(aniso_words.len(), 13);
    assert_eq!(aniso_words[0], (2 << 7) | 0x55);
    assert_eq!(aniso_words[5], 8);
    assert_eq!(aniso_words[6], 1);
    assert_eq!(aniso_words[11], 1.5f32.to_bits());
    assert_eq!(aniso_words[12], 1.5f32.to_bits());

    let raw_sampler = [0x15, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff];
    assert_eq!(
        mc_sampler_words(&crate::descriptor::View::Sampler(raw_sampler)),
        Some(raw_sampler.to_vec())
    );
    assert!(mc_sampler_words(&crate::descriptor::View::Constant(0x1000, 64)).is_none());
}

#[test]
fn buffer_resolution_populates_buffer_stride_and_raw_dxgi_format() {
    let list = HostList::new(CmdListHandle::from_parts(942, 1));
    let shadow_buf = BufferId::from_parts(951, 1);
    let grid_buf = BufferId::from_parts(952, 1);
    let start = 0x3100_0000u64;
    let shadow = Arc::new(crate::shadow::Shadow::pieces(shadow_buf, 0, start, 1024));

    let mut struct_res = [0u32; 14];
    struct_res[0] = 1;
    struct_res[4] = 512;
    let mut struct_desc = [0u32; 16];
    struct_desc[1] = 1;
    struct_desc[6] = 8;
    struct_desc[7] = 32;
    struct_desc[10] = (start + 16) as u32;
    struct_desc[11] = ((start + 16) >> 32) as u32;
    let struct_view = crate::descriptor::View::Placed(false, struct_res, struct_desc);
    let mut plan = empty_plan();
    keeps(&list, &shadow, start + 16, 512, start + 16, &struct_view, 0, &mut plan);
    assert_eq!(plan.buffers.len(), 1);
    assert_eq!(plan.buffers[0].buffer_stride, 32);
    assert_eq!(plan.buffers[0].dxgi_format, 0);

    let mut raw_res = [0u32; 14];
    raw_res[0] = 1;
    raw_res[4] = 512;
    let mut raw_desc = [0u32; 16];
    raw_desc[0] = 39;
    raw_desc[1] = 1;
    raw_desc[6] = 64;
    raw_desc[8] = 1;
    raw_desc[10] = (start + 16) as u32;
    raw_desc[11] = ((start + 16) >> 32) as u32;
    let raw_view = crate::descriptor::View::Placed(false, raw_res, raw_desc);
    keeps(&list, &shadow, start + 16, 512, start + 16, &raw_view, 1, &mut plan);
    assert_eq!(plan.buffers.len(), 2);
    assert_eq!(plan.buffers[1].buffer_stride, 1);
    assert_eq!(plan.buffers[1].dxgi_format, 39);

    let typed_aligned = typed_buffer_srv(DxgiFormat::R32G32B32A32_FLOAT.0, start + 16, 256, 0, 4);
    keeps(&list, &shadow, start + 16, 256, start + 16, &typed_aligned, 2, &mut plan);
    assert_eq!(plan.buffers.len(), 3);
    assert_eq!(plan.buffers[2].buffer_stride, 16);
    assert_eq!(plan.buffers[2].dxgi_format, DxgiFormat::R32G32B32A32_FLOAT.0);

    let typed_off_grid = typed_buffer_srv(DxgiFormat::R32G32B32A32_FLOAT.0, start + 4, 256, 0, 4);
    mc_record_buffer(
        &list,
        &behind(&shadow, start + 4),
        256,
        start + 4,
        &typed_off_grid,
        CaptureSourceMode::Table,
        ShaderStageKind::Compute,
        0,
        3,
        &mut plan,
        |_| Some((grid_buf, 16, 256)),
    );
    assert_eq!(plan.buffers.len(), 4);
    assert_eq!(plan.buffers[3].buffer, grid_buf);
    assert_eq!(plan.buffers[3].buffer_stride, 16);
    assert_eq!(plan.buffers[3].dxgi_format, DxgiFormat::R32G32B32A32_FLOAT.0);
    assert!(plan.buffers[3].alias_barrier_needed);
    assert!(plan.unsupported.is_empty());
}

#[test]
fn root_desc_capture_records_user_view_bias_as_buffer_shift() {
    let list = HostList::new(CmdListHandle::from_parts(943, 1));
    let start = 0x67_0000_0000u64;
    crate::fixed::insert_for_test(BufferId::from_parts(953, 1), start, start, 1 << 16);

    let mut state = State::default();
    state.compute_roots = vec![Root::View(start + 20, 64)];

    let mut plan = empty_plan();
    state.record_root_desc_for_capture(
        &list,
        true,
        ShaderStageKind::Compute,
        RootDescKind::Srv,
        0,
        true,
        &mut plan,
    );
    state.record_root_desc_for_capture(
        &list,
        true,
        ShaderStageKind::Compute,
        RootDescKind::Uav,
        0,
        true,
        &mut plan,
    );
    state.record_root_desc_for_capture(
        &list,
        true,
        ShaderStageKind::Compute,
        RootDescKind::Cbv,
        0,
        true,
        &mut plan,
    );
    state.record_root_desc_for_capture(
        &list,
        true,
        ShaderStageKind::Compute,
        RootDescKind::Srv,
        0,
        false,
        &mut plan,
    );

    assert!(plan.unsupported.is_empty());
    assert_eq!(plan.buffers.len(), 4);
    assert_eq!((plan.buffers[0].byte_offset, plan.buffers[0].byte_len, plan.buffers[0].buffer_shift), (16, 68, 4));
    assert_eq!((plan.buffers[1].byte_offset, plan.buffers[1].buffer_shift, plan.buffers[1].writable_uav), (16, 4, true));
    assert_eq!((plan.buffers[2].byte_offset, plan.buffers[2].byte_len, plan.buffers[2].buffer_shift), (20, 64, 0));
    assert_eq!((plan.buffers[3].byte_offset, plan.buffers[3].byte_len, plan.buffers[3].buffer_shift), (20, 64, 0));
}
