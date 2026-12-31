//! GLSL kernels of the parity probe and the code that compiles, validates and runs them on one GPU.

use std::io::Write as _;
use std::process::{Command, Stdio};

use ash::vk;

use crate::gpu::{CorpusJob, Gpu, JobImage, JobSampler, Set0Binding, Set0Desc};

const GROUP: usize = 64;

pub const SAMPLE_LZ: &str = "o[n] = floatBitsToUint(textureLod(sampler2D(t, s), uintBitsToFloat(i[n].xy), uintBitsToFloat(i[n].z)));";
pub const GATHER_RED: &str = "o[n] = floatBitsToUint(textureGather(sampler2D(t, s), uintBitsToFloat(i[n].xy), 0));";
pub const FETCH: &str = "o[n] = floatBitsToUint(texelFetch(t, ivec2(i[n].xy), 0));";
pub const STORE: &str = "imageStore(img, ivec2(n % W, n / W), uintBitsToFloat(i[n]));";

/// `v_sin_f32` as our NvObservation lowering emits it (`lower_trig32_nv` in `fp_lower/fp32.rs`), on turns.
pub const SIN_POLY: &str = "float p = a - roundEven(a);\n\
    float q = p > 0.25 ? 0.5 - p : p < -0.25 ? -0.5 - p : p;\n\
    float w = q * q;\n\
    float y = fma(fma(fma(fma(uintBitsToFloat(0xc1682500u), w, uintBitsToFloat(0x42281b82u)), w, uintBitsToFloat(0xc299690au)), w, uintBitsToFloat(0x42a335e3u)), w, uintBitsToFloat(0xc2255de7u));\n\
    y = fma(q * w, y, q * uintBitsToFloat(0xb43bbd2eu));\n\
    o[n] = uvec4(floatBitsToUint(fma(q, uintBitsToFloat(0x40c90fdbu), y)), 0u, 0u, 0u);";
/// `v_sin_f32` as our Exact RADV lowering emits it: ACO folds the multiply into the bare opcode.
pub const SIN_HOST: &str = "o[n] = uvec4(floatBitsToUint(sin(a * uintBitsToFloat(0x40c90fdbu))), 0u, 0u, 0u);";
const INPUTS: &str = "float a = uintBitsToFloat(i[n].x), b = uintBitsToFloat(i[n].y), c = uintBitsToFloat(i[n].z);\n";

/// The f32 modes production modules declare: both hosts keep signed zeros, infinities and NaNs; RADV also flushes denormals.
#[derive(Clone, Copy)]
pub enum Modes {
    Nvidia,
    Radv,
}

/// A statement body over `a`, `b`, `c` compiled with one host's production f32 modes.
pub fn compile_math(body: &str, modes: Modes) -> Vec<u8> {
    let mode = |ext: &str, cap: u32, mode: u32| format!("spirv_execution_mode(extensions = [\"{ext}\"], capabilities = [{cap}], {mode}, 32);\n");
    let mut head = mode("SPV_KHR_float_controls", 4466, 4461);
    if matches!(modes, Modes::Radv) {
        head += &mode("SPV_KHR_float_controls", 4465, 4460);
        head += &mode("SPV_KHR_float_controls", 4467, 4462);
    }
    compile_with(&format!("{INPUTS}{body}"), &head)
}

pub fn alu(expr: &str) -> String {
    format!("o[n] = uvec4({expr}, 0u, 0u, 0u);")
}

fn source(body: &str, head: &str) -> String {
    let img = if body == STORE {
        "layout(set = 0, binding = 2) uniform writeonly image2D img;\nconst uint W = 64;"
    } else {
        "layout(set = 0, binding = 2) uniform texture2D t;\nlayout(set = 0, binding = 3) uniform sampler s;"
    };
    format!(
        "#version 460\n#extension GL_EXT_shader_image_load_formatted : enable\n#extension GL_EXT_samplerless_texture_functions : enable\n\
         #extension GL_EXT_spirv_intrinsics : enable\n{head}\
         layout(local_size_x = {GROUP}) in;\n\
         layout(set = 0, binding = 0, std430) readonly buffer I {{ uvec4 i[]; }};\n\
         layout(set = 0, binding = 1, std430) writeonly buffer O {{ uvec4 o[]; }};\n{img}\n\
         void main() {{ uint n = gl_GlobalInvocationID.x; if (n >= uint(i.length())) return;\n{body}\n}}\n"
    )
}

fn piped(cmd: &str, args: &[&str], input: &[u8]) -> Vec<u8> {
    let mut child = Command::new(cmd)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("{cmd}: {e}"));
    child.stdin.take().unwrap().write_all(input).unwrap_or_else(|e| panic!("{cmd} stdin: {e}"));
    let out = child.wait_with_output().unwrap_or_else(|e| panic!("{cmd}: {e}"));
    assert!(out.status.success(), "{cmd} failed: {}\n{}", String::from_utf8_lossy(&out.stderr), String::from_utf8_lossy(input));
    out.stdout
}

/// Compiles one kernel; nothing reaches a GPU before `spirv-val` accepts it.
pub fn compile(body: &str) -> Vec<u8> {
    compile_with(body, "")
}

fn compile_with(body: &str, head: &str) -> Vec<u8> {
    let spirv = piped("glslc", &["--target-env=vulkan1.3", "-fshader-stage=comp", "-O0", "-o", "-", "-"], source(body, head).as_bytes());
    piped("spirv-val", &["--target-env", "vulkan1.3", "-"], &spirv);
    spirv
}

pub fn sampler(filter: vk::Filter, mip: vk::SamplerMipmapMode) -> JobSampler {
    JobSampler {
        mag: filter,
        min: filter,
        mip,
        address: [vk::SamplerAddressMode::CLAMP_TO_EDGE; 3],
        compare: None,
        reduction: None,
        border: vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        mip_lod_bias: 0.0,
        min_lod: 0.0,
        max_lod: 12.0,
        anisotropy: None,
    }
}

pub fn image(format: vk::Format, w: u32, h: u32, mips: u32, storage: bool, mut texels: Vec<u8>) -> JobImage {
    let mut img = JobImage { view_type: vk::ImageViewType::TYPE_2D, format, extent: [w, h, 1], layers: 1, mips, storage, texels: vec![] };
    // The harness sizes every staging buffer as uncompressed texels, so BC payloads are padded up to that.
    let need = img.byte_len() as usize;
    assert!(texels.len() <= need, "{format:?}: {} texel bytes for a {need}-byte image", texels.len());
    texels.resize(need, 0);
    img.texels = texels;
    img
}

pub struct Output {
    pub rows: Vec<[u32; 4]>,
    pub image: Option<Vec<u8>>,
}

pub fn run(gpu: &mut Gpu, spirv: &[u8], rows: &[[u32; 4]], img: Option<&JobImage>, smp: JobSampler) -> Result<Output, String> {
    let bytes: Vec<u8> = rows.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
    let size = bytes.len() as u64;
    let buf = |k: usize| Set0Binding {
        binding: k as u32,
        ty: vk::DescriptorType::STORAGE_BUFFER,
        slots: vec![Set0Desc::Buffer { buf: k, offset: 0, range: size }],
    };
    let mut set0 = vec![buf(0), buf(1)];
    if let Some(img) = img {
        let ty = if img.storage { vk::DescriptorType::STORAGE_IMAGE } else { vk::DescriptorType::SAMPLED_IMAGE };
        set0.push(Set0Binding { binding: 2, ty, slots: vec![Set0Desc::Image { image: 0 }] });
        set0.push(Set0Binding { binding: 3, ty: vk::DescriptorType::SAMPLER, slots: vec![Set0Desc::Sampler { sampler: 0 }] });
    }
    let job = CorpusJob {
        spirv,
        required_subgroup_size: None,
        groups: [rows.len().div_ceil(GROUP) as u32, 1, 1],
        push: [0; 128],
        push_ptrs: vec![],
        buffers: vec![bytes, vec![0; size as usize]],
        ptrs: vec![],
        set0,
        images: img.cloned().into_iter().collect(),
        samplers: vec![smp],
        records: None,
    };
    let back = gpu.run_corpus(&job)?;
    let words: Vec<u32> = back.buffers[1].chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    Ok(Output { rows: words.chunks_exact(4).map(|c| c.try_into().unwrap()).collect(), image: back.images.into_iter().next().flatten() })
}
