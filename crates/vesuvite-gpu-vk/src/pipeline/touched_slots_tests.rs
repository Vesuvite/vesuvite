use std::io::Write as _;
use std::process::{Command, Stdio};

use super::helpers::validate_spirv_with_tool;
use super::touched_places::Places;
use super::touched_slots::{InstrumentResult, PROBE_MAX_SLOT, instrument, mark};

const OP_EXTENSION: u16 = 10;
const OP_MEMORY_MODEL: u16 = 14;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT: u16 = 43;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
const OP_UCONVERT: u16 = 113;
const OP_SCONVERT: u16 = 114;
const OP_SELECT: u16 = 169;
const OP_IEQUAL: u16 = 170;
const OP_ATOMIC_LOAD: u16 = 227;
const OP_ATOMIC_OR: u16 = 241;
const OP_PHI: u16 = 245;
const OP_SELECTION_MERGE: u16 = 247;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const ADDR_MODEL_PSB64: u32 = 5348;
const MEMORY_MODEL_GLSL450: u32 = 1;
const MEMORY_MODEL_VULKAN: u32 = 3;
const STORAGE_CLASS_PSB: u32 = 5349;

pub(super) fn assemble_spirv(target_env: &str, asm: &str) -> Vec<u32> {
    let mut child = Command::new("/usr/bin/spirv-as")
        .args(["--target-env", target_env, "-o", "-", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn /usr/bin/spirv-as");
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(asm.as_bytes()).expect("write spirv-as stdin");
    }
    let output = child.wait_with_output().expect("wait spirv-as");
    assert!(
        output.status.success(),
        "spirv-as failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout.len() % 4, 0);
    output
        .stdout
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub(super) fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn iter_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut pos = 5;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        let op = (words[pos] & 0xFFFF) as u16;
        out.push((op, &words[pos..pos + wc]));
        pos += wc;
    }
    out
}

fn has_opcode(words: &[u32], opcode: u16) -> bool {
    iter_insts(words).into_iter().any(|(op, _)| op == opcode)
}

fn memory_model(words: &[u32]) -> Option<(u32, u32)> {
    iter_insts(words)
        .into_iter()
        .find(|(op, inst)| *op == OP_MEMORY_MODEL && inst.len() == 3)
        .map(|(_, inst)| (inst[1], inst[2]))
}

fn has_u64_const(words: &[u32], value: u64) -> bool {
    let lo = value as u32;
    let hi = (value >> 32) as u32;
    iter_insts(words)
        .into_iter()
        .any(|(op, inst)| op == OP_CONSTANT && inst.len() == 5 && inst[3] == lo && inst[4] == hi)
}

fn has_psb_pointer(words: &[u32]) -> bool {
    iter_insts(words)
        .into_iter()
        .any(|(op, inst)| op == OP_TYPE_POINTER && inst.len() == 4 && inst[2] == STORAGE_CLASS_PSB)
}

fn has_extension(words: &[u32], expected: &str) -> bool {
    iter_insts(words).into_iter().any(|(op, inst)| {
        if op != OP_EXTENSION || inst.len() < 2 {
            return false;
        }
        let mut bytes = Vec::new();
        'outer: for &w in &inst[1..] {
            for b in w.to_le_bytes() {
                if b == 0 {
                    break 'outer;
                }
                bytes.push(b);
            }
        }
        std::str::from_utf8(&bytes).ok() == Some(expected)
    })
}

/// Marks the first index of every access chain of `words` that is no constant, ahead of the chain: what a mark does to a module, whatever is picked.
fn mark_indices(words: &[u32], probe_va: u64) -> Result<InstrumentResult, String> {
    let constants: Vec<u32> = iter_insts(words).into_iter().filter(|&(op, _)| op == OP_CONSTANT).map(|(_, inst)| inst[2]).collect();
    let mut picked = Vec::new();
    let mut at = 5;
    for (op, inst) in iter_insts(words) {
        if matches!(op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN) && !constants.contains(&inst[4]) {
            picked.push((at, inst[4]));
        }
        at += inst.len();
    }
    mark(words, probe_va, PROBE_MAX_SLOT, Places { literal: Vec::new(), picked })
}

#[test]
fn compute_glsl450_logical_dynamic_sampled_image_and_ssbo() {
    let asm = r#"
               OpCapability Shader
               OpCapability RuntimeDescriptorArray
               OpCapability ShaderNonUniform
               OpCapability SampledImageArrayNonUniformIndexing
               OpCapability StorageBufferArrayNonUniformIndexing
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %pc %imgs %ssbos
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %pc_blk Block
               OpMemberDecorate %pc_blk 0 Offset 0
               OpMemberDecorate %pc_blk 1 Offset 4
               OpDecorate %imgs DescriptorSet 0
               OpDecorate %imgs Binding 0
               OpDecorate %ssbos DescriptorSet 0
               OpDecorate %ssbos Binding 2
               OpDecorate %u32_rt ArrayStride 4
               OpDecorate %ssbo_blk Block
               OpMemberDecorate %ssbo_blk 0 Offset 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %uint = OpTypeInt 32 0
        %f32 = OpTypeFloat 32
     %pc_blk = OpTypeStruct %uint %uint
 %ptr_pc_blk = OpTypePointer PushConstant %pc_blk
 %ptr_pc_u32 = OpTypePointer PushConstant %uint
         %pc = OpVariable %ptr_pc_blk PushConstant
        %img = OpTypeImage %f32 2D 0 0 0 1 Unknown
    %img_arr = OpTypeRuntimeArray %img
%ptr_img_arr = OpTypePointer UniformConstant %img_arr
    %ptr_img = OpTypePointer UniformConstant %img
       %imgs = OpVariable %ptr_img_arr UniformConstant
     %u32_rt = OpTypeRuntimeArray %uint
   %ssbo_blk = OpTypeStruct %u32_rt
   %ssbo_arr = OpTypeRuntimeArray %ssbo_blk
%ptr_ssbo_arr = OpTypePointer StorageBuffer %ssbo_arr
%ptr_ssbo_u32 = OpTypePointer StorageBuffer %uint
      %ssbos = OpVariable %ptr_ssbo_arr StorageBuffer
         %c0 = OpConstant %uint 0
         %c1 = OpConstant %uint 1
       %main = OpFunction %void None %fn
      %entry = OpLabel
       %p_i0 = OpAccessChain %ptr_pc_u32 %pc %c0
       %idx0 = OpLoad %uint %p_i0
       %p_i1 = OpAccessChain %ptr_pc_u32 %pc %c1
       %idx1 = OpLoad %uint %p_i1
    %img_ptr = OpAccessChain %ptr_img %imgs %idx0
   %ssbo_ptr = OpAccessChain %ptr_ssbo_u32 %ssbos %idx1 %c0 %c0
        %val = OpLoad %uint %ssbo_ptr
               OpStore %ssbo_ptr %val
               OpReturn
               OpFunctionEnd
"#;
    let input = assemble_spirv("vulkan1.3", asm);
    let probe_va = 0x0000_0004_1234_0000u64;
    let res = mark_indices(&input, probe_va)
        .expect("instrument compute shader");
    assert_eq!(res.instrumented_sites, 2);
    assert!(res.static_slots.is_empty());
    assert!(!res.needs_vulkan_memory_model_device_scope);
    assert_eq!(memory_model(&res.words), Some((ADDR_MODEL_PSB64, MEMORY_MODEL_GLSL450)));
    assert!(has_opcode(&res.words, OP_ATOMIC_OR));
    assert!(has_psb_pointer(&res.words));
    assert!(has_u64_const(&res.words, probe_va));
    validate_spirv_with_tool(&words_to_bytes(&res.words), 1).expect("spirv-val compute");
}

#[test]
fn fragment_vulkan_model_psb64_signed_i32_in_bounds_storage_image() {
    let asm = r#"
               OpCapability Shader
               OpCapability Int64
               OpCapability PhysicalStorageBufferAddresses
               OpCapability VulkanMemoryModel
               OpCapability RuntimeDescriptorArray
               OpCapability ShaderNonUniform
               OpCapability StorageImageArrayNonUniformIndexing
               OpMemoryModel PhysicalStorageBuffer64 Vulkan
               OpEntryPoint Fragment %main "main" %in_idx %simgs
               OpExecutionMode %main OriginUpperLeft
               OpDecorate %in_idx Location 0
               OpDecorate %in_idx Flat
               OpDecorate %simgs DescriptorSet 0
               OpDecorate %simgs Binding 1
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
        %int = OpTypeInt 32 1
        %f32 = OpTypeFloat 32
     %ptr_in = OpTypePointer Input %int
     %in_idx = OpVariable %ptr_in Input
       %simg = OpTypeImage %f32 2D 0 0 0 2 Rgba8
   %simg_arr = OpTypeRuntimeArray %simg
%ptr_simg_arr = OpTypePointer UniformConstant %simg_arr
   %ptr_simg = OpTypePointer UniformConstant %simg
      %simgs = OpVariable %ptr_simg_arr UniformConstant
       %main = OpFunction %void None %fn
      %entry = OpLabel
        %idx = OpLoad %int %in_idx
   %simg_ptr = OpInBoundsAccessChain %ptr_simg %simgs %idx
               OpReturn
               OpFunctionEnd
"#;
    let input = assemble_spirv("vulkan1.3", asm);
    let probe_va = 0x0000_0008_CAFE_BAB0u64;
    let res = mark_indices(&input, probe_va)
        .expect("instrument fragment shader");
    assert_eq!(res.instrumented_sites, 1);
    assert!(res.static_slots.is_empty());
    assert!(res.needs_vulkan_memory_model_device_scope);
    assert_eq!(memory_model(&res.words), Some((ADDR_MODEL_PSB64, MEMORY_MODEL_VULKAN)));
    assert!(has_opcode(&res.words, OP_ATOMIC_OR));
    assert!(has_psb_pointer(&res.words));
    assert!(has_u64_const(&res.words, probe_va));
    validate_spirv_with_tool(&words_to_bytes(&res.words), 2).expect("spirv-val fragment");
}

#[test]
fn u64_and_signed_i16_dynamic_indices_clamp_before_narrowing() {
    let asm = r#"
               OpCapability Shader
               OpCapability Int64
               OpCapability Int16
               OpCapability RuntimeDescriptorArray
               OpCapability ShaderNonUniform
               OpCapability SampledImageArrayNonUniformIndexing
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %pc %imgs
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %pc_blk Block
               OpMemberDecorate %pc_blk 0 Offset 0
               OpMemberDecorate %pc_blk 1 Offset 4
               OpDecorate %imgs DescriptorSet 0
               OpDecorate %imgs Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %uint = OpTypeInt 32 0
      %ulong = OpTypeInt 64 0
     %ushort = OpTypeInt 16 0
      %short = OpTypeInt 16 1
        %f32 = OpTypeFloat 32
         %c0 = OpConstant %uint 0
         %c1 = OpConstant %uint 1
     %pc_blk = OpTypeStruct %uint %uint
 %ptr_pc_blk = OpTypePointer PushConstant %pc_blk
 %ptr_pc_u32 = OpTypePointer PushConstant %uint
         %pc = OpVariable %ptr_pc_blk PushConstant
        %img = OpTypeImage %f32 2D 0 0 0 1 Unknown
    %img_arr = OpTypeRuntimeArray %img
%ptr_img_arr = OpTypePointer UniformConstant %img_arr
    %ptr_img = OpTypePointer UniformConstant %img
       %imgs = OpVariable %ptr_img_arr UniformConstant
       %main = OpFunction %void None %fn
      %entry = OpLabel
       %p_i0 = OpAccessChain %ptr_pc_u32 %pc %c0
       %raw0 = OpLoad %uint %p_i0
      %idx64 = OpUConvert %ulong %raw0
       %p_i1 = OpAccessChain %ptr_pc_u32 %pc %c1
       %raw1 = OpLoad %uint %p_i1
      %raw16 = OpUConvert %ushort %raw1
      %idx16 = OpBitcast %short %raw16
     %img_p0 = OpAccessChain %ptr_img %imgs %idx64
     %img_p1 = OpAccessChain %ptr_img %imgs %idx16
               OpReturn
               OpFunctionEnd
"#;
    let input = assemble_spirv("vulkan1.3", asm);
    let res = mark_indices(&input, 0x5000)
        .expect("instrument u64 and i16 shader");
    assert_eq!(res.instrumented_sites, 2);
    assert!(res.static_slots.is_empty());
    assert!(!res.needs_vulkan_memory_model_device_scope);
    assert!(has_opcode(&res.words, OP_ATOMIC_OR));
    assert!(has_u64_const(&res.words, u64::from(PROBE_MAX_SLOT)));

    let insts = iter_insts(&res.words);
    let find_int_ty = |width: u32, signed: u32| {
        insts
            .iter()
            .find(|&&(op, inst)| op == OP_TYPE_INT && inst.len() == 4 && inst[2] == width && inst[3] == signed)
            .map(|&(_, inst)| inst[1])
    };
    let ty_u32 = find_int_ty(32, 0).expect("u32 type");
    let ty_i32 = find_int_ty(32, 1).expect("i32 type declared for signed i16 widening");
    let ty_u64 = find_int_ty(64, 0).expect("u64 type");

    let u64_select_id = insts
        .iter()
        .find(|&&(op, inst)| op == OP_SELECT && inst.len() == 6 && inst[1] == ty_u64)
        .map(|&(_, inst)| inst[2])
        .expect("64-bit clamp OpSelect before narrowing");
    assert!(
        insts
            .iter()
            .any(|&(op, inst)| op == OP_UCONVERT && inst.len() == 4 && inst[1] == ty_u32 && inst[3] == u64_select_id),
        "u64 index must narrow to u32 from the 64-bit clamped OpSelect result",
    );
    assert!(
        insts
            .iter()
            .any(|&(op, inst)| op == OP_SCONVERT && inst.len() == 4 && inst[1] == ty_i32),
        "signed i16 index must sign-extend via OpSConvert to i32 before clamping",
    );
    validate_spirv_with_tool(&words_to_bytes(&res.words), 7).expect("spirv-val u64/i16 clamp");
}

#[test]
fn spv14_adds_physical_storage_buffer_extension() {
    let asm = r#"
               OpCapability Shader
               OpCapability RuntimeDescriptorArrayEXT
               OpCapability ShaderNonUniformEXT
               OpCapability SampledImageArrayNonUniformIndexingEXT
               OpExtension "SPV_EXT_descriptor_indexing"
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %pc %imgs
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %pc_blk Block
               OpMemberDecorate %pc_blk 0 Offset 0
               OpDecorate %imgs DescriptorSet 0
               OpDecorate %imgs Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %uint = OpTypeInt 32 0
        %f32 = OpTypeFloat 32
         %c0 = OpConstant %uint 0
     %pc_blk = OpTypeStruct %uint
 %ptr_pc_blk = OpTypePointer PushConstant %pc_blk
 %ptr_pc_u32 = OpTypePointer PushConstant %uint
         %pc = OpVariable %ptr_pc_blk PushConstant
        %img = OpTypeImage %f32 2D 0 0 0 1 Unknown
    %img_arr = OpTypeRuntimeArray %img
%ptr_img_arr = OpTypePointer UniformConstant %img_arr
    %ptr_img = OpTypePointer UniformConstant %img
       %imgs = OpVariable %ptr_img_arr UniformConstant
       %main = OpFunction %void None %fn
      %entry = OpLabel
        %p_i = OpAccessChain %ptr_pc_u32 %pc %c0
        %idx = OpLoad %uint %p_i
    %img_ptr = OpAccessChain %ptr_img %imgs %idx
               OpReturn
               OpFunctionEnd
"#;
    let input = assemble_spirv("vulkan1.1spv1.4", asm);
    assert!(input[1] < 0x0001_0500);
    let res = mark_indices(&input, 0x4000)
        .expect("instrument spv1.4 shader");
    assert_eq!(res.instrumented_sites, 1);
    assert!(has_extension(&res.words, "SPV_KHR_physical_storage_buffer"));
    validate_spirv_with_tool(&words_to_bytes(&res.words), 5).expect("spirv-val spv14");
}

#[test]
fn malformed_inputs_and_bad_probe_va_fail_closed() {
    let valid_min = [
        0x0723_0203,
        0x0001_0600,
        0,
        10,
        0,
        (2 << 16) | 17,
        1,
        (3 << 16) | 14,
        0,
        1,
    ];
    assert!(instrument(&valid_min, 0, PROBE_MAX_SLOT).is_err());
    assert!(instrument(&valid_min, 0x1002, PROBE_MAX_SLOT).is_err());
    assert!(instrument(&valid_min, u64::MAX - 3, PROBE_MAX_SLOT).is_err());
    assert!(instrument(&[0x0723_0203, 0x0001_0600], 0x1000, PROBE_MAX_SLOT).is_err());
    assert!(instrument(&[0xDEAD_BEEF, 0x0001_0600, 0, 10, 0], 0x1000, PROBE_MAX_SLOT).is_err());
    let zero_wc = [0x0723_0203, 0x0001_0600, 0, 10, 0, 17];
    assert!(instrument(&zero_wc, 0x1000, PROBE_MAX_SLOT).is_err());
    let truncated = [0x0723_0203, 0x0001_0600, 0, 10, 0, (4 << 16) | 17, 1];
    assert!(instrument(&truncated, 0x1000, PROBE_MAX_SLOT).is_err());
    let no_mm = [0x0723_0203, 0x0001_0600, 0, 10, 0, (2 << 16) | 17, 1];
    assert!(instrument(&no_mm, 0x1000, PROBE_MAX_SLOT).is_err());
}

fn assert_test_and_set_guard(words: &[u32]) {
    assert!(has_opcode(words, OP_ATOMIC_LOAD));
    assert!(has_opcode(words, OP_IEQUAL));
    assert!(has_opcode(words, OP_SELECTION_MERGE));
    assert!(has_opcode(words, OP_BRANCH_CONDITIONAL));
    assert!(has_opcode(words, OP_ATOMIC_OR));
}

#[test]
fn test_and_set_splits_block_and_updates_downstream_phi() {
    let asm = r#"
               OpCapability Shader
               OpCapability RuntimeDescriptorArray
               OpCapability ShaderNonUniform
               OpCapability SampledImageArrayNonUniformIndexing
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %pc %imgs
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %pc_blk Block
               OpMemberDecorate %pc_blk 0 Offset 0
               OpMemberDecorate %pc_blk 1 Offset 4
               OpDecorate %imgs DescriptorSet 0
               OpDecorate %imgs Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %bool = OpTypeBool
       %uint = OpTypeInt 32 0
        %f32 = OpTypeFloat 32
         %c0 = OpConstant %uint 0
         %c1 = OpConstant %uint 1
         %c7 = OpConstant %uint 7
         %c9 = OpConstant %uint 9
     %pc_blk = OpTypeStruct %uint %uint
 %ptr_pc_blk = OpTypePointer PushConstant %pc_blk
 %ptr_pc_u32 = OpTypePointer PushConstant %uint
         %pc = OpVariable %ptr_pc_blk PushConstant
        %img = OpTypeImage %f32 2D 0 0 0 1 Unknown
    %img_arr = OpTypeRuntimeArray %img
%ptr_img_arr = OpTypePointer UniformConstant %img_arr
    %ptr_img = OpTypePointer UniformConstant %img
       %imgs = OpVariable %ptr_img_arr UniformConstant
       %main = OpFunction %void None %fn
      %entry = OpLabel
       %p_i0 = OpAccessChain %ptr_pc_u32 %pc %c0
       %idx0 = OpLoad %uint %p_i0
       %p_i1 = OpAccessChain %ptr_pc_u32 %pc %c1
       %idx1 = OpLoad %uint %p_i1
       %cond = OpUGreaterThan %bool %idx0 %c0
               OpSelectionMerge %merge None
               OpBranchConditional %cond %then %else
       %then = OpLabel
     %img_p0 = OpAccessChain %ptr_img %imgs %idx0
     %img_p1 = OpAccessChain %ptr_img %imgs %idx1
               OpBranch %merge
       %else = OpLabel
               OpBranch %merge
      %merge = OpLabel
        %res = OpPhi %uint %c7 %then %c9 %else
               OpReturn
               OpFunctionEnd
"#;
    let input = assemble_spirv("vulkan1.3", asm);
    let orig_then = iter_insts(&input)
        .into_iter()
        .find(|&(op, inst)| op == OP_PHI && inst.len() == 7)
        .expect("input OpPhi")
        .1[4];
    let res = mark_indices(&input, 0x8000)
        .expect("instrument branched phi shader");
    assert_eq!(res.instrumented_sites, 2);
    assert_test_and_set_guard(&res.words);
    let new_phi = iter_insts(&res.words)
        .into_iter()
        .find(|&(op, inst)| op == OP_PHI && inst.len() == 7)
        .expect("output OpPhi")
        .1;
    assert_ne!(new_phi[4], orig_then, "OpPhi incoming block must be rewritten to final split merge block");
    validate_spirv_with_tool(&words_to_bytes(&res.words), 8).expect("spirv-val split block phi");
}

#[test]
fn test_and_set_in_loop_header_and_single_block_loop_validate() {
    let multi_block = r#"
               OpCapability Shader
               OpCapability RuntimeDescriptorArray
               OpCapability ShaderNonUniform
               OpCapability SampledImageArrayNonUniformIndexing
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %pc %imgs
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %pc_blk Block
               OpMemberDecorate %pc_blk 0 Offset 0
               OpDecorate %imgs DescriptorSet 0
               OpDecorate %imgs Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %bool = OpTypeBool
       %uint = OpTypeInt 32 0
        %f32 = OpTypeFloat 32
         %c0 = OpConstant %uint 0
         %c1 = OpConstant %uint 1
         %c4 = OpConstant %uint 4
     %pc_blk = OpTypeStruct %uint
 %ptr_pc_blk = OpTypePointer PushConstant %pc_blk
 %ptr_pc_u32 = OpTypePointer PushConstant %uint
         %pc = OpVariable %ptr_pc_blk PushConstant
        %img = OpTypeImage %f32 2D 0 0 0 1 Unknown
    %img_arr = OpTypeRuntimeArray %img
%ptr_img_arr = OpTypePointer UniformConstant %img_arr
    %ptr_img = OpTypePointer UniformConstant %img
       %imgs = OpVariable %ptr_img_arr UniformConstant
       %main = OpFunction %void None %fn
      %entry = OpLabel
        %p_n = OpAccessChain %ptr_pc_u32 %pc %c0
          %n = OpLoad %uint %p_n
               OpBranch %hdr
        %hdr = OpLabel
          %i = OpPhi %uint %c0 %entry %next %cont
        %idx = OpIAdd %uint %i %n
      %img_p = OpAccessChain %ptr_img %imgs %idx
        %cmp = OpULessThan %bool %i %c4
               OpLoopMerge %exit %cont None
               OpBranchConditional %cmp %body %exit
       %body = OpLabel
               OpBranch %cont
       %cont = OpLabel
       %next = OpIAdd %uint %i %c1
               OpBranch %hdr
       %exit = OpLabel
        %out = OpPhi %uint %i %hdr
               OpReturn
               OpFunctionEnd
"#;
    let res_multi = mark_indices(&assemble_spirv("vulkan1.3", multi_block), 0x9000)
        .expect("instrument loop header probe");
    assert_eq!(res_multi.instrumented_sites, 1);
    assert_test_and_set_guard(&res_multi.words);
    validate_spirv_with_tool(&words_to_bytes(&res_multi.words), 9).expect("spirv-val loop header");

    let single_block = r#"
               OpCapability Shader
               OpCapability RuntimeDescriptorArray
               OpCapability ShaderNonUniform
               OpCapability SampledImageArrayNonUniformIndexing
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %pc %imgs
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %pc_blk Block
               OpMemberDecorate %pc_blk 0 Offset 0
               OpDecorate %imgs DescriptorSet 0
               OpDecorate %imgs Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %bool = OpTypeBool
       %uint = OpTypeInt 32 0
        %f32 = OpTypeFloat 32
         %c0 = OpConstant %uint 0
         %c1 = OpConstant %uint 1
         %c4 = OpConstant %uint 4
     %pc_blk = OpTypeStruct %uint
 %ptr_pc_blk = OpTypePointer PushConstant %pc_blk
 %ptr_pc_u32 = OpTypePointer PushConstant %uint
         %pc = OpVariable %ptr_pc_blk PushConstant
        %img = OpTypeImage %f32 2D 0 0 0 1 Unknown
    %img_arr = OpTypeRuntimeArray %img
%ptr_img_arr = OpTypePointer UniformConstant %img_arr
    %ptr_img = OpTypePointer UniformConstant %img
       %imgs = OpVariable %ptr_img_arr UniformConstant
       %main = OpFunction %void None %fn
      %entry = OpLabel
        %p_n = OpAccessChain %ptr_pc_u32 %pc %c0
          %n = OpLoad %uint %p_n
               OpBranch %hdr
        %hdr = OpLabel
          %i = OpPhi %uint %c0 %entry %next %hdr
      %img_p = OpAccessChain %ptr_img %imgs %i
       %next = OpIAdd %uint %i %c1
        %cmp = OpULessThan %bool %next %n
               OpLoopMerge %exit %hdr None
               OpBranchConditional %cmp %hdr %exit
       %exit = OpLabel
        %out = OpPhi %uint %next %hdr
               OpReturn
               OpFunctionEnd
"#;
    let res_single = mark_indices(&assemble_spirv("vulkan1.3", single_block), 0xA000)
        .expect("instrument single-block loop probe");
    assert_eq!(res_single.instrumented_sites, 1);
    assert_test_and_set_guard(&res_single.words);
    validate_spirv_with_tool(&words_to_bytes(&res_single.words), 10).expect("spirv-val single-block loop");
}

#[test]
fn test_and_set_in_selection_header_preserves_selection_merge() {
    let asm = r#"
               OpCapability Shader
               OpCapability RuntimeDescriptorArray
               OpCapability ShaderNonUniform
               OpCapability SampledImageArrayNonUniformIndexing
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main" %pc %imgs
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %pc_blk Block
               OpMemberDecorate %pc_blk 0 Offset 0
               OpDecorate %imgs DescriptorSet 0
               OpDecorate %imgs Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %bool = OpTypeBool
       %uint = OpTypeInt 32 0
        %f32 = OpTypeFloat 32
         %c0 = OpConstant %uint 0
         %c1 = OpConstant %uint 1
     %pc_blk = OpTypeStruct %uint
 %ptr_pc_blk = OpTypePointer PushConstant %pc_blk
 %ptr_pc_u32 = OpTypePointer PushConstant %uint
         %pc = OpVariable %ptr_pc_blk PushConstant
        %img = OpTypeImage %f32 2D 0 0 0 1 Unknown
    %img_arr = OpTypeRuntimeArray %img
%ptr_img_arr = OpTypePointer UniformConstant %img_arr
    %ptr_img = OpTypePointer UniformConstant %img
       %imgs = OpVariable %ptr_img_arr UniformConstant
       %main = OpFunction %void None %fn
      %entry = OpLabel
        %p_i = OpAccessChain %ptr_pc_u32 %pc %c0
        %idx = OpLoad %uint %p_i
      %img_p = OpAccessChain %ptr_img %imgs %idx
       %cond = OpUGreaterThan %bool %idx %c0
               OpSelectionMerge %merge None
               OpBranchConditional %cond %taken %merge
      %taken = OpLabel
               OpBranch %merge
      %merge = OpLabel
        %val = OpPhi %uint %c0 %entry %c1 %taken
               OpReturn
               OpFunctionEnd
"#;
    let res = mark_indices(&assemble_spirv("vulkan1.3", asm), 0xB000)
        .expect("instrument selection header probe");
    assert_eq!(res.instrumented_sites, 1);
    assert_test_and_set_guard(&res.words);
    validate_spirv_with_tool(&words_to_bytes(&res.words), 11).expect("spirv-val selection header");
}
