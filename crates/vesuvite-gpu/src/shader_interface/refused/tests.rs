use vesuvite_gpu_abi::records_limits::set_refusal;

use super::*;
use RefusalKind::*;

const LIMITS: &str = include_str!("../../../../vesuvite-gpu-abi/src/records_limits.rs");
const ENGINE: &str = include_str!("../../shader_interface.rs");

/// Where a run's records are refused beside [`called`], by file and the beginning of each function.
const PLACES: [(&str, &[&str]); 9] = [
    (include_str!("../../../../vesuvite-gpu-vk/src/descriptors/records_layout.rs"), &["fn short_of(", "fn holes_refusal(", "fn positions_refusal("]),
    (
        include_str!("../../../../vesuvite-gpu-vk/src/descriptors/final_set.rs"),
        &["fn short_of(&self", "fn short_of(device", "fn region_of(", "fn layout_bytes(", "fn build_layout(", "fn make_final_set(", "fn plain_final_set(", "fn fill_final_set("],
    ),
    (include_str!("../../../../vesuvite-gpu-vk/src/descriptors/final_set/plain.rs"), &["fn new(\n        device"]),
    (include_str!("../../../../vesuvite-gpu-vk/src/descriptors/encode.rs"), &["fn validate_desc_sizes("]),
    (include_str!("../../../../vesuvite-gpu-vk/src/memory/mapped.rs"), &["fn descriptor_buffer("]),
    (include_str!("../../../../vesuvite-gpu-vk/src/memory/graphics_heap.rs"), &["fn lies_at(", "fn relocated_range_ok(", "fn decide_low_addresses(", "fn one_memory_for_both(", "fn by_way(", "fn beside(", "fn takes_title_addresses(", "fn has_one_memory_for_both(", "fn takes_addresses_when_asked(", "fn tries_relocated_below_4gib(", "fn takes_memory_far_above("]),
    (include_str!("../../../../vesuvite-gpu-abi/src/backend.rs"), &["fn check_records(", "fn create_final_set("]),
    (include_str!("../../pipeline/interface.rs"), &["fn title_device(", "fn device("]),
    (include_str!("../../descriptor/cardrec/shared.rs"), &["fn set_refused("]),
];

/// Every reason of [`PLACES`] as it stands there.
const KNOWN: [(&str, RefusalKind); 40] = [
    ("the driver offers no VK_KHR_ray_tracing_position_fetch, and six ray programs on records read the hit triangle by it", Device),
    ("the device offers {} bytes of push data, the interface needs {RECORDS_PUSH_SIZE}", Device),
    ("the device offers {has} {what}, the interface needs {needs}", Device),
    ("the device does not promise zeros where a sparse buffer has no memory (residencyNonResidentStrict), and shaders on records may read there", Device),
    ("the device offers {has} {what}, the set needs {needs}", Device),
    ("{what} buffers start on {has} bytes here, the set's on {needs}", Device),
    ("the device has no null descriptors", Device),
    ("it needs a descriptor buffer, which this device does not use", Device),
    ("{bytes} bytes of descriptors, the device takes {range} in a set", Device),
    ("the CPU cannot write all of the card's memory in place (Resizable BAR is off)", Device),
    ("the CPU cannot write its memory", Device),
    ("no descriptor buffers", Device),
    ("create the final set 0 layout", Device),
    ("asked for {slots} slots, or for a second set", Device),
    ("asked for a second set", Device),
    ("uniform descriptors of {window_size} bytes at {windows_at} of {bytes}", Device),
    ("{bytes} bytes of descriptors, the device takes {space} in all", Device),
    ("create the final set 0's pool", Device),
    ("allocate the final set 0", Device),
    ("set0 binding {binding} descriptor is {size} B, above the {DESC_BYTES_MAX} B host encode limit", Device),
    ("a descriptor buffer needs VK_EXT_descriptor_buffer", Device),
    ("vkCreateBuffer(descriptor buffer)", Device),
    ("vkBindBufferMemory(descriptor buffer)", Device),
    ("the driver puts memory for {asked:#x} at {card:#x}", Addresses),
    ("the driver puts the contiguous graphics heap at unaligned address {front_card:#x}", Addresses),
    ("the driver puts the contiguous graphics heap at {front_card:#x}+{bytes:#x}, above 4 GiB", Addresses),
    ("the driver gives no buffer an address that is asked for (no bufferDeviceAddressCaptureReplay)", Addresses),
    ("the driver maps no memory at an address that is asked for (VK_EXT_map_memory_placed and what it needs), nor does it take RAM of ours at {TRIED:#x}: {error}", PlacedMaps),
    ("the driver refuses the address {at:#x} of the title's {what} (ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS), and contiguous placement below 4 GiB failed: {why}", Addresses),
    ("the driver refuses the address {at:#x} of the title's {what} ({error}); another program in this process may have it", Addresses),
    ("no card memory kind available", Memory),
    ("the driver refuses the address {TRIED:#x}: {error}", Addresses),
    ("the driver refuses the address {TRIED:#x}", Addresses),
    ("the driver refuses the address {:#x} of the title's graphics heap and view heap: {error}", Addresses),
    ("this backend has no records interface", Device),
    ("this backend has no final set 0", Device),
    ("the card has no graphics heap at the title's address", Memory),
    ("the card has no memory for its copy of the view heap", Memory),
    ("no device when the first pipeline was created", Device),
    ("no backend to make it", Device),
];

/// What else stands in [`PLACES`]: parts of a reason, and what the log says of a set that was made.
const BESIDE: [&str; 18] = [
    // A refused address stands before it, and says the kind.
    "{why}; {}",
    "memory at the title's own addresses: without placed maps, what the title writes is RAM that the card reads over the bus: slower",
    "memory at the title's own addresses: driver refused low capture-replay; using contiguous graphics heap below 4 GiB",
    "relocated only when low address refused",
    "{bytes} bytes: {why}",
    "bound descriptor buffers",
    "bound descriptor buffers with views",
    "bound descriptor buffers with samplers",
    "views in every array",
    "ray structures",
    "uniform buffers",
    "bytes in a uniform buffer",
    "resources in a stage",
    "final set 0 made, a plain descriptor set",
    "final set 0 made, in a descriptor buffer",
    "{dark} of {WINDOWS} uniform windows are null: {heap:x?}",
    "view heap",
    "graphics heap",
];

/// What the engine makes by calls that this crate can make itself, with the kind of each.
fn called() -> Vec<(String, RefusalKind)> {
    const SLOTS: u32 = vesuvite_gpu_abi::FINAL_VIEW_SLOTS;
    let set = |k_high, asked, made| set_refusal(k_high, asked, made).expect("refused");
    let mut all = vec![
        (set(1, SLOTS, Some(SLOTS)), Addresses),
        (set(0, SLOTS + 64, Some(SLOTS)), Device),
        (set(0, SLOTS, Some(SLOTS - 64)), Device),
        (set(0, SLOTS, None), Device),
        (format!("unsupported: 26214400 bytes: {ONLY_RAM}"), Memory),
        (format!("{NO_HEAP}: out of memory: vkAllocateMemory(fixed): ERROR_OUT_OF_DEVICE_MEMORY"), GraphicsHeap),
    ];
    all.extend([(false, true), (true, false), (false, false)].map(|(areas, lists)| (super::super::lacks(areas, lists).expect("one is missing").to_string(), TitleMemory)));
    all
}

/// Sentences of `source` in the function that begins with `head`: what stands in quotes and has a space.
fn sentences(source: &'static str, head: &str) -> Vec<&'static str> {
    let mut found = source.match_indices(head);
    let (Some((at, _)), None) = (found.next(), found.next()) else { panic!("`{head}` is not there once: name where that reason went") };
    let line = source[..at].rfind('\n').map_or(0, |end| end + 1);
    let indent = source[line..].len() - source[line..].trim_start_matches(' ').len();
    let end = source[at..].find(&format!("\n{}}}", " ".repeat(indent))).expect("its end");
    let code = source[at..at + end].lines().filter(|line| !line.trim_start().starts_with("//"));
    code.flat_map(|line| line.split('"').skip(1).step_by(2)).filter(|text| text.contains(' ')).collect()
}

#[test]
fn every_reason_the_code_can_give_is_sorted() {
    let mut seen = Vec::new();
    for (source, heads) in PLACES {
        for head in heads {
            for text in sentences(source, head) {
                assert!(BESIDE.contains(&text) || KNOWN.iter().any(|(known, _)| *known == text), "a reason nobody sorted, in `{head}`: {text}");
                seen.push(text);
            }
        }
    }
    assert!(seen.len() > KNOWN.len(), "{}", seen.len());
    for (text, kind) in KNOWN {
        assert!(seen.contains(&text), "nobody says this any more: {text}");
        assert_eq!(sorted(text), Some(kind), "{text}");
    }
    for (text, kind) in called() {
        assert_eq!(sorted(&text), Some(kind), "{text}");
    }
    assert_eq!((sentences(LIMITS, "fn set_refusal(").len(), sentences(ENGINE, "fn lacks(").len()), (4, 3), "`called` has all of them");
}

/// What the driver says stands behind the engine's words.
#[test]
fn a_card_without_room_is_told_from_one_that_cannot() {
    for (why, kind) in [
        ("driver error (-2): create the final set 0's pool: ERROR_OUT_OF_DEVICE_MEMORY", Memory),
        ("driver error (-2): allocate the final set 0: ERROR_OUT_OF_DEVICE_MEMORY", Memory),
        ("out of memory: vkAllocateMemory: ERROR_OUT_OF_DEVICE_MEMORY", Memory),
        ("driver error (-13): allocate the final set 0: ERROR_UNKNOWN", Device),
        ("driver error (-13): create sampler: ERROR_UNKNOWN", Device),
        ("nothing here (VK_EXT_map_memory_placed and what it needs), nor does it take RAM of ours at 0x1000: out of memory: vkAllocateMemory(shared RAM): ERROR_OUT_OF_DEVICE_MEMORY", PlacedMaps),
        ("nor does it take RAM of ours at 0x1000: card address refused: it takes no wish for an address (no bufferDeviceAddressCaptureReplay)", PlacedMaps),
        ("the driver refuses the address 0x1000: out of memory: vkAllocateMemory(fixed): ERROR_OUT_OF_DEVICE_MEMORY", Addresses),
    ] {
        assert_eq!(sorted(why), Some(kind), "{why}");
    }
}

#[test]
fn a_reason_nobody_sorted_is_the_cards_and_said_whole() {
    const NAME: &str = "shader_interface::refused::tests::a_reason_nobody_sorted_is_the_cards_and_said_whole";
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_UNSORTED_REFUSAL", NAME, |_| {}) {
        return;
    }
    crate::test_log::listen();
    assert_eq!(StartRefused::new("a wholly new reason").kind, Device);
    let said = crate::test_log::lines_with("that nobody sorted");
    assert!(said.len() == 1 && said[0].starts_with("ERROR") && said[0].contains("a wholly new reason"), "{said:?}");
    assert_eq!(crate::test_log::lines_with("start refused: cannot run records").len(), 1);
    assert_eq!(StartRefused::new("no backend to make it").kind, Device);
    assert_eq!(crate::test_log::lines_with("that nobody sorted").len(), 1, "a sorted one is not");
}

#[test]
fn each_kind_has_a_sentence_of_its_own() {
    let mut all: Vec<_> = [Addresses, PlacedMaps, Memory, GraphicsHeap, Switch, TitleMemory, Device].map(|kind| StartRefused { kind, detail: String::new() }.player_message().to_owned()).to_vec();
    assert!(all.iter().all(|text| !text.is_empty() && !text.starts_with("start.")), "{all:?}");
    all.sort_unstable();
    all.dedup();
    assert_eq!(all.len(), 7);
}
