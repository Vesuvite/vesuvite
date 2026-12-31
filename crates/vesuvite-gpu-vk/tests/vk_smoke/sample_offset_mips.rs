use super::*;

use ash::vk;
use vesuvite_gpu_abi::{ImageId, PipelineId};
use vesuvite_shader::emit_spirv::{SpirvShader, validate_spirv};
use vesuvite_shader::native::StageIo;
use vesuvite_shader::{CompilerProvenance, HwStage, NativeProgram, RootParam, RootType};

const TEX_SIZE: u32 = 64;
const TEX_MIPS: u32 = 7;
const VIEW_BASE_MIP: u32 = 2;
const VIEW_MIP_COUNT: u32 = 3;
const VIEW_MIP0_SIZE: f32 = (TEX_SIZE >> VIEW_BASE_MIP) as f32;
/// The place the shaders pick from the view heap, and the slot its record names.
const SRV_PLACE: u32 = 1;
const SRV_SLOT: u32 = 7;
const CONSTANTS_ROOT: u8 = 2;
const SAMP_NEAREST_SLOT: u32 = 0;
const SAMP_LINEAR_SLOT: u32 = 1;
const OFF_X: i32 = 3;
const OFF_Y: i32 = -2;
const PACKED_OFFSET: u32 = ((OFF_X & 0x3F) as u32) | (((OFF_Y & 0x3F) as u32) << 8);
const U_BASE: f32 = 19.0 / 128.0;
const V_BASE: f32 = 107.0 / 128.0;
const RT_W: u32 = 32;
const RT_H: u32 = 8;
const REG_W: u32 = 8;
const NEAREST_TOL: u8 = 1;
const TRILINEAR_TOL: u8 = 4;

fn texel_rgba(phys_mip: u32, x: u32, y: u32) -> [u8; 4] {
    let r = (16 + ((x * 13) % 224)) as u8;
    let g = (16 + ((y * 14) % 224)) as u8;
    let b = (20 + phys_mip * 36) as u8;
    let a = (24 + (x & 15) * 5 + (y & 15) * 6 + phys_mip * 12) as u8;
    [r, g, b, a]
}

fn assert_device_and_subgroups() {
    let inst = VkInstance::new(&[]).expect("VkInstance::new failed");
    let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
    unsafe {
        inst.instance
            .get_physical_device_properties2(inst.physical_device, &mut props2);
    }
    let props = props2.properties;
    let device_name = props
        .device_name_as_c_str()
        .map(|c| c.to_string_lossy().into_owned())
        .unwrap_or_default();
    let (driver_name, driver_info) = if props.api_version >= vk::API_VERSION_1_2 {
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drv);
        unsafe {
            inst.instance
                .get_physical_device_properties2(inst.physical_device, &mut p2);
        }
        (
            drv.driver_name_as_c_str()
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_default(),
            drv.driver_info_as_c_str()
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_default(),
        )
    } else {
        (String::new(), String::new())
    };
    let mut sg_ctrl = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let has_sg_ctrl = if props.api_version >= vk::API_VERSION_1_3 {
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f13);
        unsafe {
            inst.instance
                .get_physical_device_features2(inst.physical_device, &mut f2);
        }
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg_ctrl);
        unsafe {
            inst.instance
                .get_physical_device_properties2(inst.physical_device, &mut p2);
        }
        f13.subgroup_size_control == vk::TRUE
    } else {
        false
    };
    let subgroup_size = subgroup_props.subgroup_size;
    let min_sg = if has_sg_ctrl && sg_ctrl.min_subgroup_size > 0 {
        sg_ctrl.min_subgroup_size
    } else {
        subgroup_size
    };
    let max_sg = if has_sg_ctrl && sg_ctrl.max_subgroup_size > 0 {
        sg_ctrl.max_subgroup_size
    } else {
        subgroup_size
    };
    println!(
        "sample_offset_mips device: name={device_name:?} driver={driver_name:?} ({driver_info:?}) subgroupSize={subgroup_size} minSubgroupSize={min_sg} maxSubgroupSize={max_sg}"
    );
    assert!(!device_name.is_empty(), "physical device name must be non-empty");
    assert!(
        subgroup_size >= 4 && subgroup_size.is_power_of_two(),
        "invalid subgroupSize: {subgroup_size}"
    );
    assert!(
        min_sg > 0 && min_sg <= subgroup_size && subgroup_size <= max_sg,
        "invalid subgroup bounds: min={min_sg} size={subgroup_size} max={max_sg}"
    );
    if let Ok(req) = std::env::var("VSV_VK_DEVICE") {
        let req_lower = req.trim().to_ascii_lowercase();
        if !req_lower.is_empty() {
            let name_lower = device_name.to_ascii_lowercase();
            let drv_lower = driver_name.to_ascii_lowercase();
            let matched = match req_lower.as_str() {
                "nvidia" => props.vendor_id == 0x10DE || name_lower.contains("nvidia"),
                "radv" | "amd" => {
                    props.vendor_id == 0x1002
                        || name_lower.contains("amd")
                        || name_lower.contains("radeon")
                        || drv_lower.contains("radv")
                }
                "lavapipe" => {
                    props.device_type == vk::PhysicalDeviceType::CPU
                        || name_lower.contains("llvmpipe")
                        || name_lower.contains("lavapipe")
                }
                sub => name_lower.contains(sub) || drv_lower.contains(sub),
            };
            assert!(
                matched,
                "VSV_VK_DEVICE={req:?} did not match selected GPU {device_name:?} (driver={driver_name:?})"
            );
        }
    }
}

pub(super) fn single_target_osg1_dxbc() -> Vec<u8> {
    let mut osg1 = Vec::new();
    let names_off = 8u32 + 32;
    osg1.extend_from_slice(&1u32.to_le_bytes());
    osg1.extend_from_slice(&8u32.to_le_bytes());
    osg1.extend_from_slice(&0u32.to_le_bytes());
    osg1.extend_from_slice(&names_off.to_le_bytes());
    osg1.extend_from_slice(&0u32.to_le_bytes());
    osg1.extend_from_slice(&64u32.to_le_bytes());
    osg1.extend_from_slice(&3u32.to_le_bytes());
    osg1.extend_from_slice(&0u32.to_le_bytes());
    osg1.extend_from_slice(&[0x0Fu8, 0x0Fu8, 0, 0]);
    osg1.extend_from_slice(&0u32.to_le_bytes());
    osg1.extend_from_slice(b"SV_Target\0");

    let mut dxbc = Vec::new();
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]);
    dxbc.extend_from_slice(&1u32.to_le_bytes());
    let part_off = 36u32;
    let total = part_off + 8 + osg1.len() as u32;
    dxbc.extend_from_slice(&total.to_le_bytes());
    dxbc.extend_from_slice(&1u32.to_le_bytes());
    dxbc.extend_from_slice(&part_off.to_le_bytes());
    dxbc.extend_from_slice(b"OSG1");
    dxbc.extend_from_slice(&(osg1.len() as u32).to_le_bytes());
    dxbc.extend_from_slice(&osg1);
    dxbc
}

fn s_mov_zero(dst: u8) -> u32 {
    (0x17du32 << 23) | (u32::from(dst) << 16) | (3 << 8) | 128
}

fn s_load_desc(dwords: u32, dst_sgpr: u8, base_sgpr: u8, byte_off: u32) -> [u32; 2] {
    let opc = if dwords == 4 { 0x02u32 } else { 0x03u32 };
    let w0 = (0x3Du32 << 26)
        | (opc << 18)
        | ((u32::from(dst_sgpr) & 0x7F) << 6)
        | ((u32::from(base_sgpr) >> 1) & 0x3F);
    let w1 = (125u32 << 25) | (byte_off & 0x1F_FFFF);
    [w0, w1]
}

fn v_mov_b32(dst: u8, src0: u32) -> u32 {
    (0x3Fu32 << 25) | (u32::from(dst) << 17) | (0x01 << 9) | (src0 & 0x1FF)
}

fn v_add_f32(dst: u8, src0: u32, vsrc1: u8) -> u32 {
    (0x03u32 << 25) | (u32::from(dst) << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF)
}

fn v_mul_f32(dst: u8, src0: u32, vsrc1: u8) -> u32 {
    (0x08u32 << 25) | (u32::from(dst) << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF)
}

fn encode_mimg(
    opc: u16,
    dmask: u8,
    dim: u8,
    vdata: u8,
    vaddr: u8,
    rsrc_grp: u8,
    samp_grp: u8,
) -> [u32; 2] {
    let w0 = (0x3Cu32 << 26)
        | ((u32::from(opc) & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 7) << 3)
        | ((u32::from(opc) >> 7) & 1);
    let w1 = (u32::from(samp_grp & 0x1F) << 21)
        | (u32::from(rsrc_grp & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

fn exp_mrt0_done(v0: u8, v1: u8, v2: u8, v3: u8) -> [u32; 2] {
    let w0 = (0x3Eu32 << 26) | (1 << 11) | 0x0F;
    let w1 = u32::from(v0)
        | (u32::from(v1) << 8)
        | (u32::from(v2) << 16)
        | (u32::from(v3) << 24);
    [w0, w1]
}

fn translate_ps(
    backend: &VulkanBackend,
    words: &[u32],
    const_sgprs: u32,
    input_addr: u32,
    host_wave: u32,
    label: &str,
) -> SpirvShader {
    let dxbc = single_target_osg1_dxbc();
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::SamplerHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 2,
                slot: 1,
            },
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: const_sgprs,
                base_register: 0,
                user_data: 4,
                slot: CONSTANTS_ROOT,
            },
        ],
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr,
            db_shader_control: 0,
            patches: Vec::new(),
        },
        code: words_to_bytes(words),
    };
    let options = records::options(crate::device_spirv_options(backend, host_wave));
    let selected =
        crate::selector::translate_raw(&dxbc, &native, options, host_wave)
            .unwrap_or_else(|e| panic!("{label}: translate_raw failed: {e}"));
    assert_eq!(selected.compiler, CompilerProvenance::V2, "{label}");
    let sh = selected.translated.shader;
    validate_spirv(&sh.spirv).unwrap_or_else(|e| panic!("{label}: validate_spirv failed: {e}"));
    validate_spirv_bytes(sh.spirv_bytes(), label);
    sh
}

fn build_explicit_lod_ps(backend: &VulkanBackend, sampler_slot: u32, host_wave: u32) -> SpirvShader {
    let mut words = vec![s_mov_zero(1), s_mov_zero(3)];
    words.extend_from_slice(&s_load_desc(8, 16, 0, SRV_PLACE * 32));
    words.extend_from_slice(&s_load_desc(4, 24, 2, sampler_slot * 16));
    words.push(v_mov_b32(0, 4));
    words.push(v_mov_b32(1, 5));
    words.push(v_mov_b32(2, 6));
    words.push(v_mov_b32(3, 7));
    words.extend_from_slice(&encode_mimg(0x034, 0xF, 1, 4, 0, 4, 6));
    words.extend_from_slice(&exp_mrt0_done(4, 5, 6, 7));
    words.push(0xBF81_0000);
    translate_ps(backend, &words, 4, 0, host_wave, "sample_l_o_ps")
}

fn build_implicit_grad_ps(backend: &VulkanBackend, sampler_slot: u32, host_wave: u32) -> SpirvShader {
    let mut words = vec![s_mov_zero(1), s_mov_zero(3)];
    words.extend_from_slice(&s_load_desc(8, 16, 0, SRV_PLACE * 32));
    words.extend_from_slice(&s_load_desc(4, 24, 2, sampler_slot * 16));
    words.push(v_add_f32(2, 9, 0));
    words.push(v_mul_f32(2, 7, 2));
    words.push(v_add_f32(9, 5, 2));
    words.push(v_add_f32(3, 10, 1));
    words.push(v_mul_f32(3, 8, 3));
    words.push(v_add_f32(10, 6, 3));
    words.push(v_mov_b32(8, 4));
    words.extend_from_slice(&encode_mimg(0x030, 0xF, 1, 4, 8, 4, 6));
    words.extend_from_slice(&exp_mrt0_done(4, 5, 6, 7));
    words.push(0xBF81_0000);
    translate_ps(
        backend,
        &words,
        7,
        (1 << 8) | (1 << 9),
        host_wave,
        "sample_o_ps",
    )
}

fn sample_mip_nearest(view_mip: u32, u: f32, v: f32) -> [f32; 4] {
    let phys_mip = VIEW_BASE_MIP + view_mip;
    let dim = TEX_SIZE >> phys_mip;
    let x = (u * dim as f32).floor().clamp(0.0, (dim - 1) as f32) as u32;
    let y = (v * dim as f32).floor().clamp(0.0, (dim - 1) as f32) as u32;
    let t = texel_rgba(phys_mip, x, y);
    t.map(|c| f32::from(c) / 255.0)
}

fn sample_mip_bilinear(view_mip: u32, u: f32, v: f32) -> [f32; 4] {
    let phys_mip = VIEW_BASE_MIP + view_mip;
    let dim = TEX_SIZE >> phys_mip;
    let last = (dim - 1) as i32;
    let a = u * dim as f32 - 0.5;
    let b = v * dim as f32 - 0.5;
    let i0 = a.floor() as i32;
    let j0 = b.floor() as i32;
    let fx = a - i0 as f32;
    let fy = b - j0 as f32;
    let fetch = |ix: i32, iy: i32| {
        let cx = ix.clamp(0, last) as u32;
        let cy = iy.clamp(0, last) as u32;
        texel_rgba(phys_mip, cx, cy).map(|c| f32::from(c) / 255.0)
    };
    let c00 = fetch(i0, j0);
    let c10 = fetch(i0 + 1, j0);
    let c01 = fetch(i0, j0 + 1);
    let c11 = fetch(i0 + 1, j0 + 1);
    let mut out = [0.0f32; 4];
    for ch in 0..4 {
        let top = c00[ch] * (1.0 - fx) + c10[ch] * fx;
        let bot = c01[ch] * (1.0 - fx) + c11[ch] * fx;
        out[ch] = top * (1.0 - fy) + bot * fy;
    }
    out
}

fn cpu_sample_view(u: f32, v: f32, lambda: f32, linear: bool) -> [u8; 4] {
    let max_mip = (VIEW_MIP_COUNT - 1) as f32;
    let clamped = lambda.clamp(0.0, max_mip);
    let color = if linear {
        let d0 = clamped.floor() as u32;
        let d1 = (d0 + 1).min(VIEW_MIP_COUNT - 1);
        let ft = clamped - d0 as f32;
        let s0 = sample_mip_bilinear(d0, u, v);
        let s1 = sample_mip_bilinear(d1, u, v);
        [
            s0[0] * (1.0 - ft) + s1[0] * ft,
            s0[1] * (1.0 - ft) + s1[1] * ft,
            s0[2] * (1.0 - ft) + s1[2] * ft,
            s0[3] * (1.0 - ft) + s1[3] * ft,
        ]
    } else {
        let d = (clamped + 0.5).floor().clamp(0.0, max_mip) as u32;
        sample_mip_nearest(d, u, v)
    };
    color.map(|c| (c * 255.0).round().clamp(0.0, 255.0) as u8)
}

fn shifted_uv_for_dim(dim: f32) -> (f32, f32) {
    (U_BASE + OFF_X as f32 / dim, V_BASE + OFF_Y as f32 / dim)
}

fn max_rgba_diff(a: [u8; 4], b: [u8; 4]) -> u8 {
    a.iter()
        .zip(&b)
        .map(|(&x, &y)| x.abs_diff(y))
        .max()
        .unwrap_or(0)
}

struct SampleFixture {
    tex: ImageId,
    rt: ImageId,
    rt_fp: PlacedSubresourceFootprint,
    readback: BufferId,
    view_heap: records::ViewHeap,
    vs_spv: Arc<[u8]>,
}

fn setup_fixture(backend: &records::Records) -> SampleFixture {
    let tex_desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: u64::from(TEX_SIZE),
        height: TEX_SIZE,
        depth_or_array_size: 1,
        mip_levels: TEX_MIPS as u16,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: 0,
    };
    let tex = backend
        .create_image(
            MemoryPool::Textures,
            &tex_desc,
            BarrierLayout::COMMON.0,
            &[],
            None,
        )
        .expect("create 64x64 7-mip texture failed");
    let mut fps = [PlacedSubresourceFootprint::default(); TEX_MIPS as usize];
    let total_bytes = backend.copyable_footprints(&tex_desc, 0, TEX_MIPS, 0, &mut fps);
    let upload = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, total_bytes, false, false)
        .expect("create mip upload buffer failed");
    let up_ptr = backend.buffer_mapped_ptr(upload).expect("upload mapped");
    unsafe {
        std::ptr::write_bytes(up_ptr, 0, total_bytes as usize);
        for (m, fp) in fps.iter().enumerate() {
            let dim = (TEX_SIZE >> m) as usize;
            let pitch = fp.footprint.row_pitch as usize;
            let base = fp.offset as usize;
            for y in 0..dim {
                for x in 0..dim {
                    let px = texel_rgba(m as u32, x as u32, y as u32);
                    std::ptr::copy_nonoverlapping(px.as_ptr(), up_ptr.add(base + y * pitch + x * 4), 4);
                }
            }
        }
    }

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create upload cmd list failed");
    for (m, &fp) in fps.iter().enumerate() {
        backend.cmd_copy_texture_region(
            cmd,
            &TextureCopyLocation::SubresourceIndex {
                image: tex,
                subresource: m as u32,
            },
            [0, 0, 0],
            &TextureCopyLocation::PlacedFootprint {
                buffer: upload,
                footprint: fp,
            },
            None,
        );
    }
    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::PIXEL_SHADING.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::SHADER_RESOURCE.0],
            layout: [BarrierLayout::COPY_DEST.0, BarrierLayout::SHADER_RESOURCE.0],
            image: tex,
            sub: [0, TEX_MIPS, 0, 1, 0, 1],
            discard: false,
        }],
        &[],
    );
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(upload);

    let rt_desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: u64::from(RT_W),
        height: RT_H,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_RENDER_TARGET,
    };
    let rt = backend
        .create_image(
            MemoryPool::Textures,
            &rt_desc,
            BarrierLayout::UNDEFINED.0,
            &[],
            None,
        )
        .expect("create RT failed");
    let mut rt_fps = [PlacedSubresourceFootprint::default(); 1];
    let rt_bytes = backend.copyable_footprints(&rt_desc, 0, 1, 0, &mut rt_fps);
    let readback = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, rt_bytes, false, false)
        .expect("create RT readback failed");

    backend.write_srv_image(
        backend.set(),
        SRV_SLOT,
        tex,
        &ImageSrvDesc {
            format: DxgiFormat::R8G8B8A8_UNORM,
            dimension: 4,
            component_mapping: ComponentMapping::DEFAULT,
            most_detailed_mip: VIEW_BASE_MIP,
            mip_levels: VIEW_MIP_COUNT,
            first_array_slice: 0,
            array_size: 1,
            plane_slice: 0,
            resource_min_lod_clamp: 0.0,
        },
    );
    let make_sampler = |filter: u32| SamplerDesc {
        filter,
        address_u: 3,
        address_v: 3,
        address_w: 3,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: [0.0; 4],
        min_lod: 0.0,
        max_lod: f32::MAX,
    };
    backend.write_sampler(backend.set(), SAMP_NEAREST_SLOT, &make_sampler(0x00));
    backend.write_sampler(backend.set(), SAMP_LINEAR_SLOT, &make_sampler(0x15));

    let vs_spv: Arc<[u8]> =
        Arc::from(include_bytes!("../../src/shaders/depth_plane.vert.spv").as_slice());

    SampleFixture {
        tex,
        rt,
        rt_fp: rt_fps[0],
        readback,
        view_heap: backend.view_heap(&[(SRV_PLACE, SRV_SLOT)]),
        vs_spv,
    }
}

fn destroy_fixture(backend: &VulkanBackend, fx: SampleFixture) {
    fx.view_heap.destroy(backend);
    backend.destroy_buffer(fx.readback);
    backend.destroy_image(fx.rt);
    backend.destroy_image(fx.tex);
}

fn create_sample_pso(
    backend: &VulkanBackend,
    vs_spv: &Arc<[u8]>,
    ps: &SpirvShader,
    hash_base: u64,
) -> PipelineId {
    let mut rt_formats = RtFormatArray::default();
    rt_formats.num_render_targets = 1;
    rt_formats.rt_formats[0] = DxgiFormat::R8G8B8A8_UNORM;
    let mut blend = BlendDesc::default();
    blend.render_target[0].render_target_write_mask = 0x0F;
    backend
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            vs: Some(ShaderBytecode::new(
                ShaderTarget::Spirv,
                ShaderStage::Vertex,
                Arc::clone(vs_spv),
                hash_base,
                None,
            )),
            ms: None,
            ps: Some(ShaderBytecode::new(
                ShaderTarget::Spirv,
                ShaderStage::Pixel,
                Arc::from(ps.spirv_bytes()),
                hash_base + 1,
                ps.required_subgroup_size,
            )),
            gs: None,
            stage0_schema: records::schema(),
            ps_schema: records::schema(),
            blend,
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc {
                fill_mode: 3,
                cull_mode: 1,
                depth_clip_enable: 1,
                ..RasterizerDesc::default()
            },
            depth_stencil: DepthStencilDesc1::default(),
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Disabled,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats,
            dsv_format: DxgiFormat::UNKNOWN,
            sample_desc: SampleDesc::default(),
            quad_mask: None,
            cache_key: hash_base + 2,
        })
        .expect("create sample_offset_mips pipeline failed")
}

fn draw_regions_and_readback(
    backend: &VulkanBackend,
    fx: &SampleFixture,
    (pso, ps): (PipelineId, &SpirvShader),
    region_constants: [&[u32]; 4],
) -> [[u8; 4]; 4] {
    let rtv = RtvDesc {
        format: DxgiFormat::R8G8B8A8_UNORM,
        dimension: 4,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        plane_slice: 0,
    };
    let rb_ptr = backend.buffer_mapped_ptr(fx.readback).expect("readback mapped");
    let total = fx.rt_fp.offset as usize + fx.rt_fp.footprint.row_pitch as usize * RT_H as usize;
    unsafe {
        std::ptr::write_bytes(rb_ptr, 0xCC, total);
    }

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create draw cmd list failed");
    backend.cmd_clear_rtv(cmd, fx.rt, &rtv, [0.0, 0.0, 0.0, 0.0], &[]);
    backend.cmd_set_render_targets(cmd, &[(fx.rt, rtv)], None);
    backend.cmd_set_primitive_topology(cmd, 4);
    backend.cmd_set_viewports(
        cmd,
        &[Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: RT_W as f32,
            height: RT_H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }],
    );
    for (reg, constants) in region_constants.iter().enumerate() {
        let x0 = (reg as u32 * REG_W) as i32;
        backend.cmd_set_scissors(
            cmd,
            &[Rect {
                left: x0,
                top: 0,
                right: x0 + REG_W as i32,
                bottom: RT_H as i32,
            }],
        );
        let push = records::plan_words(&[ps], fx.view_heap.host_block, &[(CONSTANTS_ROOT, constants)], &[]);
        records::bind_graphics(backend, cmd, pso, &push);
        backend.cmd_draw_instanced(cmd, 3, 1, 0, 0);
    }
    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::RENDER_TARGET.0, BarrierSync::COPY.0],
            access: [BarrierAccess::RENDER_TARGET.0, BarrierAccess::COPY_SOURCE.0],
            layout: [BarrierLayout::RENDER_TARGET.0, BarrierLayout::COPY_SOURCE.0],
            image: fx.rt,
            sub: [u32::MAX, 0, 0, 0, 0, 0],
            discard: false,
        }],
        &[],
    );
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::PlacedFootprint {
            buffer: fx.readback,
            footprint: fx.rt_fp,
        },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex {
            image: fx.rt,
            subresource: 0,
        },
        None,
    );
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    backend.destroy_cmd_list(cmd);

    let pitch = fx.rt_fp.footprint.row_pitch as usize;
    let base = fx.rt_fp.offset as usize;
    let bytes = unsafe { std::slice::from_raw_parts(rb_ptr, total) };
    let mut out = [[0u8; 4]; 4];
    for (reg, slot) in out.iter_mut().enumerate() {
        let px_x = reg * REG_W as usize + 4;
        let px_y = 4usize;
        let off = base + px_y * pitch + px_x * 4;
        slot.copy_from_slice(&bytes[off..off + 4]);
    }
    out
}

#[test]
fn vk_sample_offset_explicit_lod_and_implicit_grad_restricted_mips() {
    assert_device_and_subgroups();
    let Some(backend) = records::own() else { return };
    let host_wave = backend.capabilities().max_wave_size.max(32);
    let fx = setup_fixture(&backend);

    let explicit_ps = build_explicit_lod_ps(&backend, SAMP_NEAREST_SLOT, host_wave);
    let explicit_pso = create_sample_pso(&backend, &fx.vs_spv, &explicit_ps, 0x5A0F_1000);
    let explicit_lods = [0.0f32, 1.0, 2.0, 5.0];
    let mut explicit_ud = [[0u32; 4]; 4];
    for (i, &lod) in explicit_lods.iter().enumerate() {
        explicit_ud[i][0] = PACKED_OFFSET;
        explicit_ud[i][1] = U_BASE.to_bits();
        explicit_ud[i][2] = V_BASE.to_bits();
        explicit_ud[i][3] = lod.to_bits();
    }
    let got_explicit = draw_regions_and_readback(&backend, &fx, (explicit_pso, &explicit_ps), explicit_ud.each_ref().map(|c| &c[..]));
    for (i, &lod) in explicit_lods.iter().enumerate() {
        let clamped_lvl = (lod.clamp(0.0, (VIEW_MIP_COUNT - 1) as f32) + 0.5).floor() as u32;
        let dim = (TEX_SIZE >> (VIEW_BASE_MIP + clamped_lvl)) as f32;
        let (u_exp, v_exp) = shifted_uv_for_dim(dim);
        let expected = cpu_sample_view(u_exp, v_exp, lod, false);
        let zero_ref = cpu_sample_view(U_BASE, V_BASE, lod, false);
        let (u_p0, v_p0) = shifted_uv_for_dim(TEX_SIZE as f32);
        let phys0_ref = cpu_sample_view(u_p0, v_p0, lod, false);
        let (u_v0, v_v0) = shifted_uv_for_dim(VIEW_MIP0_SIZE);
        let view0_ref = cpu_sample_view(u_v0, v_v0, lod, false);
        let actual = got_explicit[i];
        let diff = max_rgba_diff(actual, expected);
        println!(
            "explicit_lod lod={lod} clamped_view_lvl={clamped_lvl}: actual={actual:?} expected={expected:?} diff={diff} tol={NEAREST_TOL} zero_ref={zero_ref:?} phys0_ref={phys0_ref:?} view0_ref={view0_ref:?}"
        );
        assert!(
            diff <= NEAREST_TOL,
            "explicit lod={lod}: actual={actual:?} != expected={expected:?} (diff={diff} > {NEAREST_TOL})"
        );
        assert!(
            max_rgba_diff(actual, zero_ref) > NEAREST_TOL,
            "explicit lod={lod}: actual={actual:?} must strictly disagree with zero-offset ref={zero_ref:?}"
        );
        assert!(
            max_rgba_diff(actual, phys0_ref) > NEAREST_TOL,
            "explicit lod={lod}: actual={actual:?} must strictly disagree with phys-mip-0 ref={phys0_ref:?}"
        );
        if clamped_lvl > 0 {
            assert!(
                max_rgba_diff(actual, view0_ref) > NEAREST_TOL,
                "explicit lod={lod}: actual={actual:?} must strictly disagree with view-mip-0 ref={view0_ref:?}"
            );
        }
    }
    backend.destroy_pipeline(explicit_pso);

    let grad_regions: [(&str, f32); 4] = [
        ("lod_0", 1.0),
        ("lod_1", 2.0),
        ("lod_3_clamped_2", 8.0),
        ("lod_frac_0p585", 1.5),
    ];
    let mut grad_ud = [[0u32; 7]; 4];
    for (i, &(_, rho)) in grad_regions.iter().enumerate() {
        let step = rho / VIEW_MIP0_SIZE;
        let x_ref = (i as u32 * REG_W) as f32 + 4.5;
        let y_ref = 4.5f32;
        grad_ud[i][0] = PACKED_OFFSET;
        grad_ud[i][1] = U_BASE.to_bits();
        grad_ud[i][2] = V_BASE.to_bits();
        grad_ud[i][3] = step.to_bits();
        grad_ud[i][4] = (-step).to_bits();
        grad_ud[i][5] = (-x_ref).to_bits();
        grad_ud[i][6] = (-y_ref).to_bits();
    }

    for (mode_name, sampler_slot, linear, tol, hash_base) in [
        ("nearest_mip", SAMP_NEAREST_SLOT, false, NEAREST_TOL, 0x5A0F_2000u64),
        ("linear_mip", SAMP_LINEAR_SLOT, true, TRILINEAR_TOL, 0x5A0F_3000u64),
    ] {
        let ps = build_implicit_grad_ps(&backend, sampler_slot, host_wave);
        let pso = create_sample_pso(&backend, &fx.vs_spv, &ps, hash_base);
        let got = draw_regions_and_readback(&backend, &fx, (pso, &ps), grad_ud.each_ref().map(|c| &c[..]));
        for (i, &(label, rho)) in grad_regions.iter().enumerate() {
            let lambda = rho.log2();
            let clamped = lambda.clamp(0.0, (VIEW_MIP_COUNT - 1) as f32);
            let accessed_lvl = (clamped + 0.5).floor() as u32;
            let dim = (TEX_SIZE >> (VIEW_BASE_MIP + accessed_lvl)) as f32;
            let (u_exp, v_exp) = shifted_uv_for_dim(dim);
            let expected = cpu_sample_view(u_exp, v_exp, lambda, linear);
            let zero_ref = cpu_sample_view(U_BASE, V_BASE, lambda, linear);
            let (u_p0, v_p0) = shifted_uv_for_dim(TEX_SIZE as f32);
            let phys0_ref = cpu_sample_view(u_p0, v_p0, lambda, linear);
            let (u_v0, v_v0) = shifted_uv_for_dim(VIEW_MIP0_SIZE);
            let view0_ref = cpu_sample_view(u_v0, v_v0, lambda, linear);
            let actual = got[i];
            let diff = max_rgba_diff(actual, expected);
            println!(
                "implicit_grad mode={mode_name} region={label} lambda={lambda:.4} accessed_lvl={accessed_lvl}: actual={actual:?} expected={expected:?} diff={diff} tol={tol} zero_ref={zero_ref:?} phys0_ref={phys0_ref:?} view0_ref={view0_ref:?}"
            );
            assert!(
                diff <= tol,
                "{mode_name} {label} (lambda={lambda:.4}): actual={actual:?} != expected={expected:?} (diff={diff} > {tol})"
            );
            assert!(
                max_rgba_diff(actual, zero_ref) > tol,
                "{mode_name} {label}: actual={actual:?} must strictly disagree with zero-offset ref={zero_ref:?}"
            );
            assert!(
                max_rgba_diff(actual, phys0_ref) > tol,
                "{mode_name} {label}: actual={actual:?} must strictly disagree with phys-mip-0 ref={phys0_ref:?}"
            );
            if lambda > 0.0 {
                assert!(
                    max_rgba_diff(actual, view0_ref) > tol,
                    "{mode_name} {label}: actual={actual:?} must strictly disagree with view-mip-0 ref={view0_ref:?}"
                );
            }
        }
        backend.destroy_pipeline(pso);
    }

    destroy_fixture(&backend, fx);
}
