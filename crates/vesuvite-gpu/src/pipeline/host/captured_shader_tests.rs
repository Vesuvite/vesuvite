//! Real title shaders for tests; needs a copy of `created-shaders.bin` in `VSV_CORPUS_PATH`.

const TAG: &[u8] = b"VICPSHD1";

/// The containers of `hashes`, in their order.
pub(crate) fn corpus_containers(hashes: &[&str]) -> Vec<Vec<u8>> {
    let path = std::env::var("VSV_CORPUS_PATH").expect("VSV_CORPUS_PATH names a created-shaders.bin");
    let data = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut rest = data.strip_prefix(TAG).expect("a VICPSHD1 file");
    let mut found = vec![Vec::new(); hashes.len()];
    while let Some((len, tail)) = rest.split_first_chunk::<4>() {
        let (one, tail) = tail.split_at(u32::from_le_bytes(*len) as usize);
        let hash = blake3::hash(one).to_hex();
        if let Some(at) = hashes.iter().position(|h| hash.starts_with(h)) {
            found[at] = one.to_vec();
        }
        rest = tail;
    }
    for (hash, one) in hashes.iter().zip(&found) {
        assert!(!one.is_empty(), "{hash} is not in {path}");
    }
    found
}

/// What the translator asks of the device, as the RTX 4090 answers.
pub(crate) fn rtx4090() -> vesuvite_gpu_abi::DeviceCapabilities {
    vesuvite_gpu_abi::DeviceCapabilities {
        shader_target: vesuvite_gpu_abi::ShaderTarget::Spirv,
        mesh_shaders: true,
        depth_bounds: true,
        max_wave_size: 32,
        is_nvidia: true,
        dual_src_attachments: 1,
        shader_maximal_reconvergence: true,
        shader_quad_control: true,
        storage_image_read_without_format: true,
        storage_image_write_without_format: true,
        shader_float64: true,
        fragment_shader_barycentric: true,
        compute_derivative_group_quads: true,
        compute_derivative_group_linear: true,
        shader_float16: true,
        shader_int8: true,
        float16_controls: true,
        pin32_stages: u32::MAX,
        compute_full_subgroups: true,
        max_compute_shared_memory_size: 49152,
        max_compute_work_group_size: [1024, 1024, 1024],
        max_compute_work_group_invocations: 1024,
        mesh_full_subgroups: true,
        max_mesh_shared_memory_size: 28672,
        max_mesh_work_group_size: [128, 128, 128],
        max_mesh_work_group_invocations: 128,
        null_descriptor: true,
        pipeline_robustness_ssbo2: true,
        zero_init_workgroup_memory: true,
        vendor_id: 0x10de,
        driver_id: 4,
        ..Default::default()
    }
}
