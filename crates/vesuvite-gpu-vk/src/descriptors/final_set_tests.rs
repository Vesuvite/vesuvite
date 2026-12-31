use super::*;
use crate::device_gate::{require_device, skip};
use crate::instance::VkInstance;

const VIEWS: [u32; 6] = [BIND_SAMPLED_IMAGE, BIND_STORAGE_IMAGE, BIND_STORAGE_BUFFER, BIND_UNIFORM_TEXEL, BIND_TLAS, BIND_STORAGE_TEXEL];

impl SlotArrays {
    fn read(&self, binding: u32, elem: u32) -> Vec<u8> {
        let at = self.geom.slot_range(binding, elem, 1).expect("inside the array");
        // SAFETY: the test is the only writer.
        unsafe { std::slice::from_raw_parts(self.region.add(at.start), at.len()) }.to_vec()
    }

    fn null(&self, binding: u32) -> &[u8] {
        self.nulls[binding as usize].as_ref().expect("filled").as_slice()
    }

    /// The arrays in which `slot` shows something.
    fn lit(&self, slot: u32) -> Vec<u32> {
        VIEWS.into_iter().filter(|&b| self.read(b, slot) != self.null(b)).collect()
    }
}

impl FinalSet {
    fn arrays(&self) -> &SlotArrays {
        match &self.storage {
            Storage::InBuffer(own) => &own.arrays,
            Storage::Plain(_) => panic!("a plain set has no bytes"),
        }
    }
}

const SLOTS: u32 = 5000;
const SAMPLERS: u32 = 16;
const SIZE: u64 = 8;

/// Arrays in RAM: nulls are `0xa0 + binding`, guards of `0x55` lie between and around the arrays.
fn arrays(region: &mut Vec<u8>) -> SlotArrays {
    let mut counts = [SLOTS; SET0_BINDINGS];
    counts[BIND_SAMPLER_HEAP as usize] = SAMPLERS;
    let mut end = 64;
    let offsets = std::array::from_fn(|b| {
        let at = end;
        end += u64::from(counts[b]) * SIZE + 64;
        at
    });
    let geom = Set0Geometry::new(offsets, [SIZE; SET0_BINDINGS], counts, end);
    *region = vec![0x55; end as usize];
    // SAFETY: the caller keeps `region` as long as the arrays.
    let mut arrays = unsafe { SlotArrays::new(region.as_mut_ptr(), geom, SLOTS) };
    for binding in 0..SET0_BINDINGS as u32 {
        arrays.fill(binding, &DescBytes::from_slice(&[0xa0 + binding as u8; SIZE as usize]));
    }
    arrays
}

fn write(binding: u32, elem: u32, byte: u8) -> Encoded {
    Encoded { binding, elem, bytes: DescBytes::from_slice(&[byte; SIZE as usize]) }
}

#[test]
fn a_slot_is_what_was_shown_there_last_and_nothing_else() {
    let mut region = Vec::new();
    let set = arrays(&mut region);
    let is = |byte| set.is(70, &write(BIND_STORAGE_BUFFER, 70, byte));
    assert_eq!(is(1), Some(false), "null");
    set.show(70, [write(BIND_STORAGE_BUFFER, 70, 1)]);
    set.show(71, [write(BIND_STORAGE_BUFFER, 71, 2)]);
    assert_eq!([is(1), is(2)], [Some(true), Some(false)]);
    set.show(70, [write(BIND_STORAGE_BUFFER, 70, 1), write(BIND_UNIFORM_TEXEL, 70, 3)]);
    assert_eq!(is(1), Some(false), "it shows a typed view too");
    set.show(70, [write(BIND_STORAGE_BUFFER, 70, 1)]);
    // Another's bytes, written past the set.
    let at = set.geom.slot_range(BIND_STORAGE_BUFFER, 70, 1).unwrap();
    // SAFETY: the test is the only writer.
    unsafe { set.region.add(at.end - 1).write(9) };
    assert_eq!(is(1), Some(false));
}

#[test]
fn a_slot_shows_its_last_view_and_null_in_every_other_array() {
    let mut region = Vec::new();
    let set = arrays(&mut region);
    let kinds: [&[u32]; 6] = [
        &[BIND_STORAGE_BUFFER],
        &[BIND_SAMPLED_IMAGE],
        &[BIND_STORAGE_IMAGE, BIND_SAMPLED_IMAGE],
        &[BIND_UNIFORM_TEXEL, BIND_STORAGE_BUFFER],
        &[BIND_STORAGE_TEXEL, BIND_UNIFORM_TEXEL, BIND_STORAGE_BUFFER],
        &[BIND_TLAS],
    ];
    let mut byte = 0;
    for before in kinds {
        for after in kinds {
            for kind in [before, after] {
                byte += 1;
                let writes: Vec<_> = kind.iter().map(|&b| write(b, 70, byte)).collect();
                set.show(70, writes);
                let mut lit = kind.to_vec();
                lit.sort_unstable();
                assert_eq!(set.lit(70), lit, "{before:?} then {after:?}");
                assert!(kind.iter().all(|&b| set.read(b, 70) == [byte; 8]));
            }
        }
    }
    set.show(70, []);
    assert_eq!(set.lit(70), [0; 0], "a view with nothing to show");
    set.show(70, [write(BIND_SAMPLED_IMAGE, 70, 1)]);
    set.clear(&[70]);
    assert_eq!(set.lit(70), [0; 0]);
}

#[test]
fn a_write_reaches_its_own_slot_only_and_samplers_have_their_own_numbers() {
    let mut region = Vec::new();
    let set = arrays(&mut region);
    let fresh = region.clone();
    set.show(7, [write(BIND_STORAGE_BUFFER, 7, 1)]);
    set.sampler(&write(BIND_SAMPLER_HEAP, 7, 2));
    assert_eq!((set.lit(7), set.read(BIND_SAMPLER_HEAP, 7)), (vec![BIND_STORAGE_BUFFER], vec![2; 8]), "sampler 7 is not slot 7");
    set.show(SLOTS - 1, [write(BIND_STORAGE_TEXEL, SLOTS - 1, 3)]);
    let changed = region.iter().zip(&fresh).filter(|(a, b)| a != b).count();
    assert_eq!(changed as u64, 3 * SIZE, "three descriptors and no byte beside them");
}

#[test]
fn a_buffer_from_an_outbox_shows_in_its_slot_alone_and_nulls_what_was_there() {
    let mut region = Vec::new();
    let set = arrays(&mut region);
    set.show(9, [write(BIND_SAMPLED_IMAGE, 9, 1)]);
    let outboxes = Outboxes::new(SIZE as usize);
    for slot in [9, 10] {
        assert!(outboxes.put(slot, |out| out.fill(slot as u8), set.from_outbox(), store_fence));
    }
    assert_eq!((set.lit(9), set.lit(10)), (vec![BIND_SAMPLED_IMAGE], vec![]), "nothing before it is sent");
    assert_eq!(outboxes.send_all(set.from_outbox(), store_fence), 2);
    for slot in [9, 10] {
        assert_eq!((set.lit(slot), set.read(BIND_STORAGE_BUFFER, slot)), (vec![BIND_STORAGE_BUFFER], vec![slot as u8; 8]));
    }
    assert_eq!(set.lit(11), [0; 0]);
}

#[test]
fn a_storage_buffer_starts_on_the_records_grid_and_keeps_the_cap_of_the_shaders_sentinel() {
    let at = |at, len| storage_at(at, len, u64::from(u32::MAX)).map(|src| match src {
        Set0Src::Buffer { addr, range, .. } => (addr, range),
        other => panic!("{other:?}"),
    });
    assert_eq!(at(0x2100_0000, 64), Some((0x2100_0000, 64)));
    assert_eq!(at(0x2100_000c, 64), Some((0x2100_0000, 76)), "the bytes before the view are inside, the record says how many");
    assert_eq!((at(0, 64), at(0x2100_0000, 0), at(0x2100_0000, 3)), (None, None, None));
    let cap = 4 * u64::from(vesuvite_shader::D3_OOB_SENTINEL_DWORD);
    assert_eq!((at(0x2100_0000, cap + 4), at(0x2100_0004, u64::MAX)), (Some((0x2100_0000, cap)), Some((0x2100_0000, cap))));
}

fn heap(card: u64, held: bool) -> Option<GraphicsHeap> {
    use vesuvite_gpu_abi::{BufferId, HeapId};
    Some(GraphicsHeap { memory: HeapId::from_parts(1, 1), buffer: BufferId::from_parts(1, 1), card, held, front: None, cpu: None })
}

#[test]
fn windows_cover_the_heaps_room_and_end_with_their_buffer() {
    let all: Vec<_> = (0..WINDOWS).map(|i| window(i, heap(CARD.at, true)).expect("shown")).collect();
    let short: Vec<_> = all.iter().filter(|w| w.len != WINDOW_LEN).map(|w| (w.at, w.len)).collect();
    assert_eq!(short, [(HELD.end() - WINDOW_STEP, WINDOW_STEP), (ROOM.end() - WINDOW_STEP, WINDOW_STEP)], "at the seam and at the end");
    assert!(all.iter().enumerate().all(|(i, w)| w.at == 0x2001_0000 + i as u64 * 0x8000 && w.len >= WINDOW_STEP));
    let dark = |heap| (0..WINDOWS).filter(|&i| window(i, heap).is_none()).count();
    assert_eq!((dark(None), dark(heap(0xde_0000_0000, false)), dark(heap(CARD.at, false))), (6144, 6144, 352));
    // Contiguous relocated heap below 4 GiB covers all 6,144 windows at their shifted card addresses.
    let front_base = 0x06fd_0000u64;
    let relocated = Some(GraphicsHeap {
        memory: vesuvite_gpu_abi::HeapId::from_parts(1, 1),
        buffer: vesuvite_gpu_abi::BufferId::from_parts(1, 1),
        card: front_base + HELD.len,
        held: true,
        front: Some(vesuvite_gpu_abi::BufferId::from_parts(2, 1)),
        cpu: None,
    });
    let reloc_all: Vec<_> = (0..WINDOWS).map(|i| window(i, relocated).expect("relocated window")).collect();
    assert!(reloc_all.iter().enumerate().all(|(i, w)| w.at == front_base + i as u64 * 0x8000 && w.len >= WINDOW_STEP));
}

#[test]
fn a_device_that_offers_less_is_named() {
    let enough = Offer { views: 262_144, samplers: 2048, structures: Some(262_144), windows: 6144, window_len: 65536, window_align: 64, storage_align: 16, resources: 1_581_056, null_descriptor: true };
    assert_eq!(enough.short_of(262_144), None);
    for (less, named) in [
        (Offer { views: 262_143, ..enough }, "views"),
        (Offer { structures: Some(262_143), ..enough }, "ray structures"),
        (Offer { samplers: 2047, ..enough }, "samplers"),
        (Offer { windows: 6143, ..enough }, "uniform buffers"),
        (Offer { window_len: 65535, ..enough }, "bytes in a uniform buffer"),
        (Offer { resources: 1_581_055, ..enough }, "resources"),
        (Offer { storage_align: 32, ..enough }, "storage buffers start"),
        (Offer { window_align: 65536, ..enough }, "uniform buffers start"),
        (Offer { null_descriptor: false, ..enough }, "null descriptors"),
    ] {
        let said = less.short_of(262_144).expect(named);
        assert!(said.contains(named), "{said}");
    }
    assert_eq!(Offer { structures: None, resources: 1_318_912, ..enough }.short_of(262_144), None, "no ray queries, no array for them");
}

#[test]
fn an_rtx_4090_has_room_for_its_limit_of_views_and_not_for_one_chunk_more() {
    // Driver 620.85.02: images and typed buffers share 1,048,576 descriptors, so there is half of them for each.
    let card = Offer { views: 524_288, samplers: 1 << 20, structures: Some(1 << 20), windows: 1 << 20, window_len: 65_536, window_align: 64, storage_align: 16, resources: u32::MAX, null_descriptor: true };
    assert_eq!([262_144, 393_216, 524_288].map(|slots| card.short_of(slots)), [None, None, None]);
    assert!(card.short_of(524_288 + 64).is_some_and(|why| why.contains("the device offers 524288 views")));
}

#[test]
fn a_set_that_only_ram_has_room_for_is_refused_by_name() {
    let mut byte = 0u8;
    let region = &raw mut byte;
    assert_eq!(region_of(Some(region), true), Ok(region));
    assert_eq!(region_of(Some(region), false), Err(ONLY_RAM));
    assert!(region_of(None, true).is_err_and(|why| why != ONLY_RAM), "card memory the CPU does not see");
}

#[path = "final_set_device_tests.rs"]
mod device;
