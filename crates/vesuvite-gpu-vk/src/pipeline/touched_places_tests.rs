use vesuvite_gpu_abi::interface::{NULL_PLACE, VIEW_HEAP_PLACES};

use super::super::helpers::validate_spirv_with_tool;
use super::super::touched_slots::{InstrumentResult, PROBE_MAX_SLOT, instrument};
use super::super::touched_slots_tests::{assemble_spirv, words_to_bytes};
use super::*;

const HEAD: &str = r#"
               OpCapability Shader
               OpCapability Int64
               OpCapability PhysicalStorageBufferAddresses
               OpMemoryModel PhysicalStorageBuffer64 GLSL450
               OpEntryPoint GLCompute %main "main" %push %out %images
               OpExecutionMode %main LocalSize 1 1 1
               OpDecorate %blk Block
               OpMemberDecorate %blk 0 Offset 0
               OpDecorate %words64 ArrayStride 4
               OpDecorate %out_blk Block
               OpMemberDecorate %out_blk 0 Offset 0
               OpDecorate %out DescriptorSet 0
               OpDecorate %out Binding 7
               OpDecorate %images DescriptorSet 0
               OpDecorate %images Binding 0
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
       %bool = OpTypeBool
        %u32 = OpTypeInt 32 0
        %u64 = OpTypeInt 64 0
        %f32 = OpTypeFloat 32
       %pair = OpTypeVector %u32 2
      %carry = OpTypeStruct %u32 %u32
        %n64 = OpConstant %u32 64
    %words64 = OpTypeArray %u32 %n64
        %blk = OpTypeStruct %words64
    %ptr_blk = OpTypePointer PushConstant %blk
     %ptr_pc = OpTypePointer PushConstant %u32
       %push = OpVariable %ptr_blk PushConstant
    %out_blk = OpTypeStruct %u32
%ptr_out_blk = OpTypePointer StorageBuffer %out_blk
    %ptr_out = OpTypePointer StorageBuffer %u32
        %out = OpVariable %ptr_out_blk StorageBuffer
      %image = OpTypeImage %f32 2D 0 0 0 1 Unknown
     %imgarr = OpTypeArray %image %n64
 %ptr_imgarr = OpTypePointer UniformConstant %imgarr
  %ptr_image = OpTypePointer UniformConstant %image
     %images = OpVariable %ptr_imgarr UniformConstant
        %mem = OpTypePointer PhysicalStorageBuffer %u32
         %c0 = OpConstant %u32 0
         %c1 = OpConstant %u32 1
         %c5 = OpConstant %u32 5
         %c9 = OpConstant %u32 9
        %c24 = OpConstant %u32 24
        %c32 = OpConstant %u32 32
     %places = OpConstant %u32 360448
     %fewer  = OpConstant %u32 360447
       %null = OpConstant %u32 6064128
        %l12 = OpConstant %u64 12
        %l16 = OpConstant %u64 16
        %l20 = OpConstant %u64 20
        %l32 = OpConstant %u64 32
        %l63 = OpConstant %u64 63
      %l1000 = OpConstant %u64 1000
       %main = OpFunction %void None %fn
      %entry = OpLabel
         %p0 = OpAccessChain %ptr_pc %push %c0 %c0
         %p1 = OpAccessChain %ptr_pc %push %c0 %c1
         %p9 = OpAccessChain %ptr_pc %push %c0 %c9
         %b0 = OpLoad %u32 %p0
         %b1 = OpLoad %u32 %p1
      %index = OpLoad %u32 %p9
         %bb = OpCompositeConstruct %pair %b0 %b1
      %block = OpBitcast %u64 %bb
        %a16 = OpIAdd %u64 %block %l16
        %a20 = OpIAdd %u64 %l20 %block
        %h0p = OpConvertUToPtr %mem %a16
        %h1p = OpConvertUToPtr %mem %a20
         %h0 = OpLoad %u32 %h0p Aligned 4
         %h1 = OpLoad %u32 %h1p Aligned 4
         %hh = OpCompositeConstruct %pair %h0 %h1
       %heap = OpBitcast %u64 %hh
"#;
const TAIL: &str = "\nOpReturn\nOpFunctionEnd\n";

/// The compiler's guard and place in bytes, from `%index`.
const GUARDED: &str = r#"
         %in = OpULessThan %bool %index %places
      %place = OpSelect %u32 %in %index %null
      %bytes = OpShiftLeftLogical %u32 %place %c5
         %at = OpUConvert %u64 %bytes
"#;
/// The slot word of the record at `%at`, stored for the CPU.
const READ: &str = r#"
     %record = OpIAdd %u64 %heap %at
       %word = OpIAdd %u64 %record %l16
         %rp = OpConvertUToPtr %mem %word
       %slot = OpLoad %u32 %rp Aligned 4
         %op = OpAccessChain %ptr_out %out %c0
               OpStore %op %slot
"#;

fn module(body: &[&str]) -> Vec<u32> {
    let words = assemble_spirv("vulkan1.3", &[&[HEAD], body, &[TAIL]].concat().concat());
    validate_spirv_with_tool(&words_to_bytes(&words), 1).expect("the test's own module");
    words
}

fn id_of(words: &[u32], place: u32) -> (u16, Vec<u32>) {
    let (code, operands) = Module::parse(words).unwrap().def(place).expect("a value");
    (code, operands.to_vec())
}

fn probed(words: &[u32]) -> InstrumentResult {
    let made = instrument(words, 0x4_1234_0000, PROBE_MAX_SLOT).expect("a probe");
    validate_spirv_with_tool(&words_to_bytes(&made.words), 2).expect("the probe is a good module");
    made
}

#[test]
fn a_pick_is_marked_by_its_place_and_a_literal_one_is_known_without() {
    assert_eq!((VIEW_HEAP_PLACES, NULL_PLACE), (360_448, 6_064_128), "as in the modules here");
    let words = module(&[GUARDED, READ]);
    let found = find(&words).unwrap();
    assert_eq!((found.literal.len(), found.picked.len()), (0, 1));
    let (code, _) = id_of(&words, found.picked[0].1);
    assert_eq!(code, op::SELECT, "the place behind the guard, not the index the title gave");
    let made = probed(&words);
    assert_eq!((made.instrumented_sites, made.static_slots), (1, vec![]));

    // 1,000 bytes in: record 31, whose bytes 8 to 12 are its size.
    let literal = "%word = OpIAdd %u64 %heap %l1000\n%rp = OpConvertUToPtr %mem %word\n%size = OpLoad %u32 %rp Aligned 4\n";
    let words = module(&[literal]);
    assert_eq!(find(&words).unwrap(), Places { literal: vec![31], picked: vec![] });
    let made = probed(&words);
    assert_eq!((made.instrumented_sites, made.static_slots, made.words == words), (0, vec![31], true));
    assert_eq!(find(&module(&[])).unwrap(), Places::default(), "the heap's address alone");
}

/// The host's slots are no places of the title's, so what a module on records does with descriptors is not marked.
/// As the cure for lost mesh values makes a 0: 3,257 of 27,318 modules of a cache.
#[test]
fn a_number_made_of_an_addresss_top_bits_is_no_address() {
    let rest = |by: &str| format!("%rest = OpShiftRightLogical %u32 %b1 {by}\n%none = OpBitwiseAnd %u32 %rest %index\n%less = OpISub %u32 %index %none\n%op2 = OpAccessChain %ptr_out %out %c0\nOpStore %op2 %less\n");
    let words = module(&[&rest("%c24"), GUARDED, READ]);
    assert_eq!(find(&words).unwrap().picked.len(), 1);
    assert!(find(&module(&[&rest("%c9"), GUARDED, READ])).is_err(), "23 bits may still be half of one");
    let wide = "%upper = OpShiftRightLogical %u64 %heap %l32\n%sum = OpISub %u64 %upper %l16\n";
    assert!(find(&module(&[wide, GUARDED, READ])).is_err(), "the upper half of the whole one is followed");
    let of_the_heap = "%rest = OpShiftRightLogical %u32 %h1 %c24\n%less = OpISub %u32 %index %rest\n%op2 = OpAccessChain %ptr_out %out %c0\nOpStore %op2 %less\n";
    assert!(find(&module(&[of_the_heap, GUARDED, READ])).is_err(), "only the host block's own upper half is let off");
}

#[test]
fn every_pick_of_a_module_is_found() {
    let second = GUARDED.replace("%index", "%h2").replace("%in ", "%in2 ").replace("%place ", "%place2 ").replace("%place\n", "%place2\n").replace("%bytes", "%bytes2").replace("%at ", "%at2 ").replace("%place %c5", "%place2 %c5");
    let read = READ.replace("%at\n", "%at2\n").replace("%record", "%record2").replace("%word", "%word2").replace("%rp", "%rp2").replace("%slot", "%slot2").replace("%op", "%op2");
    let other = "%h2 = OpIAdd %u32 %index %c1\n";
    let words = module(&[GUARDED, READ, other, &second, &read]);
    assert_eq!(find(&words).unwrap().picked.len(), 2);
    assert_eq!(probed(&words).instrumented_sites, 2);
}

/// Of two picks one is found, as the other's address is made in a way this does not know: the module is refused, not probed by half.
#[test]
fn a_guard_no_read_was_found_behind_refuses_the_module() {
    let second = "%other = OpIAdd %u32 %index %c1\n%in2 = OpULessThan %bool %other %places\n%place2 = OpSelect %u32 %in2 %other %null\n%op2 = OpAccessChain %ptr_out %out %c0\nOpStore %op2 %place2\n";
    assert!(find(&module(&[GUARDED, READ, second])).unwrap_err().contains("no read of the view heap"));
}

#[test]
fn an_instruction_nobody_follows_refuses_what_takes_a_part_of_an_address() {
    let switch = |on: &str| format!("OpSelectionMerge %after None\nOpSwitch {on} %after\n%after = OpLabel\n");
    assert!(find(&module(&[&switch("%h0"), GUARDED, READ])).unwrap_err().contains("nobody follows"));
    let elsewhere = switch("%index");
    assert_eq!(find(&module(&[&elsewhere, GUARDED, READ])).unwrap().picked.len(), 1, "of another number it is nobody's matter");
    assert_eq!(reads_view_heap(&module(&[GUARDED, READ])), Ok(true));
    assert_eq!(reads_view_heap(&module(&[])), Ok(false));
}

#[test]
fn a_descriptor_a_records_module_touches_says_nothing() {
    let touch = "%ip = OpAccessChain %ptr_image %images %index\n%picture = OpLoad %image %ip\n";
    let words = module(&[touch]);
    assert_eq!(probed(&words).instrumented_sites, 0);
}

/// As the HLSL compiler writes it: a product, and halves joined by a shift.
#[test]
fn the_hlsl_compilers_picks_are_found() {
    let picked = r#"
         %in = OpULessThan %bool %index %places
      %place = OpSelect %u32 %in %index %null
      %bytes = OpIMul %u32 %c32 %place
         %at = OpUConvert %u64 %bytes
        %lo = OpUConvert %u64 %h0
        %hi = OpUConvert %u64 %h1
        %by = OpBitwiseAnd %u64 %l32 %l63
      %high = OpShiftLeftLogical %u64 %hi %by
    %joined = OpBitwiseOr %u64 %high %lo
       %rec = OpIAdd %u64 %joined %at
      %word = OpIAdd %u64 %rec %l12
        %rp = OpConvertUToPtr %mem %word
     %shape = OpLoad %u32 %rp Aligned 4
"#;
    let words = module(&[picked]);
    assert_eq!(find(&words).unwrap().picked.len(), 1);
    assert_eq!(probed(&words).instrumented_sites, 1);
}

/// One that was probed all the same would pass for whole.
#[test]
fn a_module_that_reads_the_heap_at_a_place_nobody_can_name_is_refused() {
    let raw = |bytes: &str| format!("%word = OpIAdd %u64 %heap {bytes}\n%rp = OpConvertUToPtr %mem %word\n%size = OpLoad %u32 %rp Aligned 4\n");
    let wide = "%wide = OpUConvert %u64 %index\n";
    let refused = [
        ("no guard", module(&["%bytes = OpShiftLeftLogical %u32 %index %c5\n%at = OpUConvert %u64 %bytes\n", READ])),
        ("another guard", module(&[&GUARDED.replace("%index %places", "%index %fewer"), READ])),
        ("a guard of another number", module(&[&GUARDED.replace("OpULessThan %bool %index", "OpULessThan %bool %b0"), READ])),
        ("another null", module(&[&GUARDED.replace("%index %null", "%index %places"), READ])),
        ("bytes as they come", module(&[wide, &raw("%wide")])),
        ("two numbers", module(&[wide, GUARDED, "%two = OpIAdd %u64 %heap %wide\n", &READ.replace("%heap %at", "%two %at")])),
        ("a word past the record", module(&[GUARDED, &READ.replace("%record %l16", "%record %l32")])),
        ("one of two addresses", module(&[GUARDED, "%either = OpSelect %u64 %in %heap %block\n%rp = OpConvertUToPtr %mem %either\n%size = OpLoad %u32 %rp Aligned 4\n"])),
        ("half an address worked out", module(&["%h2 = OpIAdd %u32 %h0 %index\n%hh2 = OpCompositeConstruct %pair %h2 %h1\n%at = OpBitcast %u64 %hh2\n%rp = OpConvertUToPtr %mem %at\n%size = OpLoad %u32 %rp Aligned 4\n"])),
        ("the address stored", module(&["%op = OpAccessChain %ptr_out %out %c0\nOpStore %op %h0\n"])),
        ("the block at a computed byte", module(&[wide, "%far = OpIAdd %u64 %block %wide\n%rp = OpConvertUToPtr %mem %far\n%size = OpLoad %u32 %rp Aligned 4\n"])),
        ("push data at a computed word", module(&["%px = OpAccessChain %ptr_pc %push %c0 %index\n%any = OpLoad %u32 %px\n"])),
    ];
    for (what, words) in refused {
        let why = find(&words).expect_err(what);
        assert!(why.contains('%'), "{what}: names what it is about: {why}");
        assert!(instrument(&words, 0x4_1234_0000, PROBE_MAX_SLOT).is_err(), "{what}");
    }
}

/// A mark splits a block, and a place may be made in any: right ahead of a loop's merge, in a loop of one block, before a branch.
#[test]
fn a_place_is_marked_in_a_loop_and_ahead_of_a_branch() {
    let head = "OpBranch %loop\n%loop = OpLabel\n%n = OpPhi %u32 %index %entry %next %LAST\n%next = OpIAdd %u32 %n %c1\n%in = OpULessThan %bool %n %places\n%place = OpSelect %u32 %in %n %null\n";
    let read = "%bytes = OpShiftLeftLogical %u32 %place %c5\n%at = OpUConvert %u64 %bytes\n%record = OpIAdd %u64 %heap %at\n%rp = OpConvertUToPtr %mem %record\n%word = OpLoad %u32 %rp Aligned 4\n%more = OpINotEqual %bool %word %c0\n";
    let of_one_block = [&head.replace("LAST", "loop"), read, "OpLoopMerge %done %loop None\nOpBranchConditional %more %loop %done\n%done = OpLabel\n"].concat();
    let of_two = [&head.replace("LAST", "body"), "OpLoopMerge %done %body None\nOpBranch %body\n%body = OpLabel\n", read, "OpBranchConditional %more %loop %done\n%done = OpLabel\n"].concat();
    let branch = [GUARDED, "OpSelectionMerge %out_of None\nOpBranchConditional %in %inside %out_of\n%inside = OpLabel\n", READ, "OpBranch %out_of\n%out_of = OpLabel\n"].concat();
    let branch_at_once = [&GUARDED[..GUARDED.find("%bytes").unwrap()], "OpSelectionMerge %out_of None\nOpBranchConditional %in %inside %out_of\n%inside = OpLabel\n%bytes = OpShiftLeftLogical %u32 %place %c5\n%at = OpUConvert %u64 %bytes\n", READ, "OpBranch %out_of\n%out_of = OpLabel\n"].concat();
    for (what, body) in [("one block", of_one_block), ("the place last before the merge", of_two), ("a branch", branch), ("the place last before a branch", branch_at_once)] {
        let made = probed(&module(&[&body]));
        assert_eq!(made.instrumented_sites, 1, "{what}");
    }
}

/// Whether `words` has the push words of a module on records, one block of 64; on slot lists it has fewer.
fn on_records(words: &[u32]) -> bool {
    let (mut at, mut types, mut numbers) = (5, HashMap::new(), HashMap::new());
    while at < words.len() {
        let (len, opcode) = ((words[at] >> 16) as usize, words[at] as u16);
        let operands = &words[at + 1..at + len.max(1)];
        match (opcode, operands) {
            // An array, a structure, a pointer.
            (28, &[id, _, count]) => drop(types.insert(id, count)),
            (30, &[id, first, ..]) | (op::TYPE_POINTER, &[id, _, first]) => drop(types.insert(id, first)),
            (op::CONSTANT, &[_, id, value]) => drop(numbers.insert(id, value)),
            (op::VARIABLE, &[ty, _, PUSH_CONSTANT, ..]) => {
                let count = [0; 3].iter().try_fold(ty, |id, _| types.get(&id).copied());
                return count.and_then(|count| numbers.get(&count)) == Some(&64);
            }
            _ => {}
        }
        at += len.max(1);
    }
    false
}

/// `VSV_TEST_RECORDS_MODULES=<directory>`: of how many of the modules on records in it the probe can say which places of the view heap they read, by why not. Every one that a recording wants is asked, so also those without the guard's null place, which must come out as reading none. Of a shader cache, or of `.spv` files.
#[test]
#[ignore = "real modules of a cache"]
fn how_many_real_modules_can_be_probed() {
    let dir = std::env::var("VSV_TEST_RECORDS_MODULES").expect("a directory");
    let (mut none, mut good, mut refused) = (0, 0, std::collections::BTreeMap::<String, Vec<String>>::new());
    let mut open = vec![std::path::PathBuf::from(dir)];
    while let Some(dir) = open.pop() {
        for entry in std::fs::read_dir(dir).expect("readable").flatten() {
            let path = entry.path();
            if path.is_dir() {
                open.push(path);
                continue;
            }
            let mut bytes = std::fs::read(&path).expect("readable");
            // An entry of the compiler's second version: its identity stands before the blob.
            if bytes.starts_with(b"VSV2") {
                bytes.drain(..8 + u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize);
            }
            let mut words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            // A cache's blob: its name, version, and the words of the module.
            if bytes.starts_with(b"VSP3") {
                words = words[3..3 + words[2] as usize].to_vec();
            }
            if words.first() != Some(&0x0723_0203) || !on_records(&words) {
                continue;
            }
            let guarded = words.windows(4).any(|w| w[0] == 4 << 16 | u32::from(op::CONSTANT) && w[3] == NULL_PLACE);
            match find(&words) {
                Ok(places) if !guarded && places == Places::default() => {
                    assert_eq!(reads_view_heap(&words), Ok(false));
                    none += 1;
                }
                Ok(places) if !guarded => refused.entry(format!("has no guard and reads {} places", places.literal.len() + places.picked.len())).or_default().push(path.display().to_string()),
                Ok(places) if places.picked.is_empty() => refused.entry("has the guard and no pick was found".into()).or_default().push(path.display().to_string()),
                Ok(_) => {
                    let made = instrument(&words, 0x4_1234_0000, PROBE_MAX_SLOT).expect("found and not marked");
                    assert!(made.words.len() > words.len() || !made.static_slots.is_empty());
                    good += 1;
                }
                Err(why) => {
                    let why: String = why.split_whitespace().map(|word| if word.contains('%') { "%" } else { word }).collect::<Vec<_>>().join(" ");
                    refused.entry(why).or_default().push(path.display().to_string());
                }
            }
        }
    }
    println!("{none} pick nothing, {good} pick and can be probed, {} refused", refused.values().map(Vec::len).sum::<usize>());
    for (why, of) in refused {
        println!("{} {why}: {:?}", of.len(), &of[..of.len().min(3)]);
    }
}
