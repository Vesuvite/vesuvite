use ash::vk;
use vesuvite_shader::emit::UserData;
use vesuvite_shader::native::{ComputeIo, NativeProgram, StageIo};
use vesuvite_shader::{HwStage, UsedResource};

use super::super::super::abi::tests::{module, requirements};
use super::super::super::executor::tests::plan as empty_plan;
use super::super::super::types::{
    BufferUploadPlan, HeapSamplerSlot, ImageViewPlan, ObservableOutputSpec, SplitPartPayload, StageCombo, TextureUploadPlan,
};
use super::super::exec::Relocated;
use super::super::pointers::TableWord;
use super::super::program::launch_program;
use super::super::textures::tests::texture;
use super::*;

const CONSTANTS: u8 = 0;
const TABLE: u8 = 2;
const ROOT: u8 = 4;
const VIEWS: u8 = 6;
const SAMPLERS: u8 = 7;
const ROOT_SLOTS: [(RootType, u32, u8); 5] = [
    (RootType::Constants, 2, CONSTANTS),
    (RootType::Table, 1, TABLE),
    (RootType::Descriptor, 2, ROOT),
    (RootType::ResourceHeap, 1, VIEWS),
    (RootType::SamplerHeap, 1, SAMPLERS),
];
const TABLE_SLOT: u8 = 1;
/// Addresses the tests pretend the driver gave the buffers and tables.
const BUFFER_VA: u64 = 0x12_3400_0000;
const TABLE_VA: u64 = 0x5000_0000;
const VA_STEP: u64 = 0x100_0000;

fn used(root: RootType, slot: u8, kind: ResourceType, table_offset_dwords: u32) -> UsedResource {
    UsedResource { kind, root, table_offset_dwords, lower_bound: 0, stride: 4, dwords: 4, user_data: 0, slot }
}

/// A program with every root type, whose parameters start at user-data dword `first`.
fn launch(first: u8) -> NativeLaunch {
    let layout = ROOT_SLOTS.iter().enumerate().map(|(slot, &(root, sgprs, at))| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data: first + at,
        slot: slot as u8,
    });
    launch_program(NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 1,
        layout: layout.collect(),
        used: vec![
            used(RootType::Table, TABLE_SLOT, ResourceType::Srv, 0),
            used(RootType::Table, TABLE_SLOT, ResourceType::Uav, 8),
            used(RootType::Table, TABLE_SLOT, ResourceType::Cbv, 24),
            used(RootType::Descriptor, 2, ResourceType::Srv, 0),
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: if first == 0 { 8 } else { 2 } << 1, threads: [8, 8, 1] }),
        code: 0xbf81_0000_u32.to_le_bytes().to_vec(),
    })
    .unwrap()
}

/// What the program of [`launch`] loads through its pointers.
fn addresses(first: u8) -> Addresses {
    Addresses {
        heaps: BTreeMap::from([
            (first + TABLE, BTreeSet::from([(0, 16), (32, 16), (96, 16)])),
            (first + VIEWS, BTreeSet::from([(96, 16), (160, 32)])),
            (first + SAMPLERS, BTreeSet::from([(16, 16)])),
        ]),
        root_reach: BTreeMap::from([(first + ROOT, 16)]),
        user_reads: (first..first + 8).collect(),
        vector: Vec::new(),
        unproven: Vec::new(),
    }
}

fn place(source: BindingSourceKind, root_slot: u8, offset: u32) -> TablePlace {
    TablePlace { role: StageRole::Compute, source, root_slot, offset }
}

fn storage(slot: u32, buf_idx: usize, offset: u64, len: u64) -> Set0SlotBinding {
    Set0SlotBinding { slot, storage_buf_idx: Some(buf_idx), storage_buf_offset: offset, storage_buf_len: len, ..Default::default() }
}

fn image_view(t: &TextureUploadPlan) -> ImageViewPlan {
    ImageViewPlan {
        tex_idx: 0,
        view_type_raw: t.view_type_raw,
        vk_format_raw: t.vk_format_raw,
        aspect_mask: vk::ImageAspectFlags::COLOR.as_raw(),
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
        swizzle: [0; 4],
    }
}

/// Table: raw SRV of buffer 0 shifted by 4, structured UAV of buffer 1, CBV of buffer 0; root SRV of buffer 0 shifted by 8;
/// heap view 3 a texel buffer, heap view 5 an image. The outputs are buffer 1 and the image.
fn plan(first: u8, t: TextureUploadPlan) -> ReplayPlan {
    let mut p = empty_plan(StageCombo::Compute, ReplayDispatch::ComputeDirect { groups: [3, 2, 1] }, Vec::new());
    let ud = |index, slot, root, dword| UserData { index: u32::from(first) + index, slot, root, dword };
    p.stages = vec![module(
        StageRole::Compute,
        requirements(
            StageRole::Compute,
            vec![ud(0, 0, RootType::Constants, 0), ud(1, 0, RootType::Constants, 1), ud(2, TABLE_SLOT, RootType::Table, 0)],
        ),
        Vec::new(),
    )];
    let upload = |len: u8| BufferUploadPlan { key: "b".into(), bytes: (0..len).collect(), writable: true, usage_flags: 0, title_gpu_va: 0 };
    p.buffers = vec![upload(128), upload(64)];
    let format = vk::Format::R16G16_UINT.as_raw();
    let texel = TexelViewSpec { buf_idx: 1, vk_format_raw: format, byte_offset: 32, byte_len: 16 };
    p.set0_slots = vec![
        storage(10, 0, 16, 36),
        storage(11, 1, 0, 64),
        storage(12, 0, 64, 32),
        Set0SlotBinding { uniform_texel_view: Some(texel), ..storage(3, 1, 32, 18) },
        Set0SlotBinding { slot: 5, storage_tex_idx: Some(0), storage_view_idx: Some(0), sampled_view_idx: Some(0), ..Default::default() },
    ];
    for (slot, shift, stride) in [(10, 4, 1), (11, 0, 8), (12, 0, 0), (3, 0, 4)] {
        (p.shifts[slot], p.strides[slot]) = (shift, stride);
    }
    p.image_views = vec![image_view(&t)];
    p.textures = vec![t];
    p.heap_samplers = vec![HeapSamplerSlot { slot: 1, words: vec![0x11, 0x22, 0x33, 0x44] }];
    p.guest.views = BTreeMap::from([
        (place(BindingSourceKind::TableSrv, TABLE_SLOT, 0), 10),
        (place(BindingSourceKind::TableUav, TABLE_SLOT, 1), 11),
        (place(BindingSourceKind::TableCbv, TABLE_SLOT, 3), 12),
        (place(BindingSourceKind::ResourceHeap, 0, 3), 3),
        (place(BindingSourceKind::ResourceHeap, 0, 5), 5),
    ]);
    p.guest.samplers = BTreeMap::from([(place(BindingSourceKind::SamplerHeap, 0, 1), 1)]);
    let slice = BufferSlice { buf_idx: 0, byte_offset: 48, byte_len: 24 };
    p.guest.root_descs = BTreeMap::from([((StageRole::Compute, BindingSourceKind::RootSrv, 2), (slice, 8))]);
    p.observable_outputs = vec![
        ObservableOutputSpec { key: "buffer/1".into(), kind: ObservableOutputKind::Buffer { buf_idx: 1 } },
        ObservableOutputSpec { key: "image/0".into(), kind: ObservableOutputKind::StorageImage { tex_idx: 0 } },
    ];
    p
}

fn image() -> TextureUploadPlan {
    texture(vk::ImageViewType::TYPE_2D, vk::Format::R32_UINT, [5, 3, 1], 1, 1)
}

fn sample(first: u8, args: &[u32]) -> PipelineInputSample {
    let mut user_data = vec![0xdead_0000; first.into()];
    user_data.extend([0xaaaa, 0xbbbb, 0x40]);
    let stage = StageInputSnapshot { stage: ShaderStageKind::Compute as i32, user_data, ..Default::default() };
    PipelineInputSample { stages: vec![stage], dispatch_args: args.to_vec(), ..Default::default() }
}

/// Binds the standard case after `edit`.
fn bound_with(edit: impl FnOnce(&mut NativeLaunch, &mut Addresses, &mut ReplayPlan, &mut PipelineInputSample)) -> Result<(Relocated, BoundCase<'static>, ReplayPlan), SkipReason> {
    let (mut l, mut a, mut p, mut s) = (launch(0), addresses(0), plan(0, image()), sample(0, &[3, 2, 1]));
    edit(&mut l, &mut a, &mut p, &mut s);
    let b = bind(Box::leak(Box::new(l)), &a, &p, &s, None)?;
    Ok((relocated(&b), b, p))
}

/// The memory of a case at the pretended addresses.
fn relocated(b: &BoundCase<'_>) -> Relocated {
    let mut memory = Relocated { buffers: b.case.buffers.clone(), tables: b.case.tables.clone(), parts: b.case.parts.clone() };
    let vas = |base, n| (0..n as u64).map(|i| base + i * VA_STEP).collect::<Vec<u64>>();
    memory.apply(&b.case.relocs, &vas(BUFFER_VA, b.case.buffers.len()), &vas(TABLE_VA, b.case.tables.len())).unwrap();
    memory
}

fn refusal(edit: impl FnOnce(&mut NativeLaunch, &mut Addresses, &mut ReplayPlan, &mut PipelineInputSample)) -> SkipReason {
    bound_with(edit).map(|(_, b, _)| b.notes).expect_err("a refused case")
}

/// The words of entry `k` in the table whose address is in user-data dword `dword` of `memory`.
fn entry(memory: &Relocated, dword: u8, k: usize, words: usize) -> Vec<u32> {
    let table = (u64::from(memory.parts[0].user_data[usize::from(dword)]) - TABLE_VA) / VA_STEP;
    let bytes = &memory.tables[table as usize][4 * words * k..][..4 * words];
    bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

/// Base address, stride and record count of a `V#`.
fn vsharp(w: &[u32]) -> (u64, u32, u32) {
    (u64::from(w[0]) | u64::from(w[1] & 0xffff) << 32, w[1] >> 16 & 0x3fff, w[2])
}

#[test]
fn every_root_parameter_reaches_its_captured_bytes() {
    let (m, b, _) = bound_with(|_, _, _, _| ()).unwrap();
    let user = m.parts[0].user_data;
    assert_eq!((m.parts.len(), m.parts[0].groups), (1, [3, 2, 1]));
    assert_eq!(user[..2], [0xaaaa, 0xbbbb], "root constants keep their registers");
    assert_eq!(user[3], 0, "no parameter owns s3");
    let root = u64::from(user[4]) | u64::from(user[5]) << 32;
    assert_eq!(root, BUFFER_VA + 48 + 8, "the root address skips the capture's 8 leading bytes");
    assert_eq!(vsharp(&entry(&m, TABLE, 0, 8)), (BUFFER_VA + 16 + 4, 0, 32), "a raw view loses its shift");
    assert_eq!(vsharp(&entry(&m, TABLE, 1, 8)), (BUFFER_VA + VA_STEP, 8, 8));
    assert_eq!(entry(&m, TABLE, 2, 8), [0; 8], "the program names no entry 2");
    assert_eq!(vsharp(&entry(&m, TABLE, 3, 8)), (BUFFER_VA + 64, 16, 2), "a constant buffer is an array of rows");
    assert_eq!(vsharp(&entry(&m, VIEWS, 3, 8)), (BUFFER_VA + VA_STEP + 32, 4, 4), "whole texels only");
    let tsharp = entry(&m, VIEWS, 5, 8);
    assert_eq!((u64::from(tsharp[0]) | u64::from(tsharp[1] & 0xff) << 32) << 8, BUFFER_VA + 2 * VA_STEP);
    assert_eq!(entry(&m, SAMPLERS, 1, 4), [0x11, 0x22, 0x33, 0x44]);
    assert_eq!(b.readback, [1, 2]);
}

#[test]
fn a_heap_holds_the_loaded_entries_and_each_must_be_captured() {
    let (m, b, _) = bound_with(|_, _, p, _| {
        p.guest.views.insert(place(BindingSourceKind::ResourceHeap, 0, 900), 3);
    })
    .unwrap();
    let heap = &m.tables[((u64::from(m.parts[0].user_data[usize::from(VIEWS)]) - TABLE_VA) / VA_STEP) as usize];
    assert_eq!(heap.len(), 32 * 6, "the captured entry 900 is never loaded");
    let live = heap.chunks(32).enumerate().filter(|(_, e)| e.iter().any(|&b| b != 0)).map(|(k, _)| k);
    assert_eq!(live.collect::<Vec<_>>(), [3, 5]);
    assert_eq!(b.notes, BindingNotes { table_addresses: 1, ..BindingNotes::default() });

    let why = refusal(|_, _, p, _| p.guest.views.retain(|at, _| at.source != BindingSourceKind::ResourceHeap));
    assert!(matches!(&why, SkipReason::MissingBinding(w) if w.contains("ResourceHeap entry 3")), "{why}");
    let why = refusal(|_, a, _, _| {
        a.heaps.get_mut(&SAMPLERS).unwrap().insert((32, 16));
    });
    assert!(matches!(&why, SkipReason::MissingBinding(w) if w.contains("SamplerHeap entry 2")), "{why}");
    let why = refusal(|_, a, _, _| {
        a.heaps.remove(&VIEWS);
    });
    assert!(matches!(why, SkipReason::UnprovenAddress(_)), "a heap pointer that goes untraced: {why}");
}

#[test]
fn a_sampler_table_starts_at_any_whole_sampler_and_a_view_table_at_any_whole_view() {
    let samplers = |word: u32| {
        bound_with(|l, a, p, s| {
            l.used.retain(|u| u.slot != TABLE_SLOT);
            l.used.push(used(RootType::Table, TABLE_SLOT, ResourceType::Sampler, 4));
            a.heaps.insert(TABLE, BTreeSet::from([(16, 16)]));
            p.guest.samplers.insert(place(BindingSourceKind::TableSampler, TABLE_SLOT, 1), 1);
            s.stages[0].user_data[2] = word;
        })
    };
    let (m, ..) = samplers(0x50).unwrap();
    assert_eq!(entry(&m, TABLE, 1, 4), [0x11, 0x22, 0x33, 0x44]);
    assert!(matches!(samplers(0x48).map(|_| ()), Err(SkipReason::LaunchState(_))));
    let why = refusal(|_, _, _, s| s.stages[0].user_data[2] = 0x50);
    assert!(matches!(&why, SkipReason::LaunchState(w) if w.contains("0x50 is no address of root table 1")), "{why}");
}

#[test]
fn a_view_the_replay_dropped_is_missing_and_one_it_nulled_is_listed_with_its_evidence() {
    let drop_uav = |p: &mut ReplayPlan| {
        p.guest.views.remove(&place(BindingSourceKind::TableUav, TABLE_SLOT, 1));
    };
    match refusal(|_, _, p, _| drop_uav(p)) {
        SkipReason::MissingBinding(why) => assert!(why.contains("Uav at entry 1 of root table 1"), "{why}"),
        other => panic!("{other}"),
    }
    let (m, b, _) = bound_with(|_, _, p, _| {
        drop_uav(p);
        p.guest.null_views.insert((StageRole::Compute, TABLE_SLOT, 1), NullViewEvidence::GuestViewNotNull);
    })
    .unwrap();
    assert_eq!(entry(&m, TABLE, 1, 8), [0; 8]);
    let null = |entry: &str, may_hide_writes, evidence| NullView { entry: entry.into(), may_hide_writes, evidence };
    assert_eq!(b.notes.null_views, [null("root table 1 entry 1 (Uav)", true, NullViewEvidence::GuestViewNotNull)]);
    // An SRV, and an entry the program loads without declaring it, which may be a UAV.
    let (_, b, _) = bound_with(|_, a, p, _| {
        p.guest.views.remove(&place(BindingSourceKind::TableSrv, TABLE_SLOT, 0));
        a.heaps.get_mut(&TABLE).unwrap().insert((64, 16));
        for k in [0, 2] {
            p.guest.null_views.insert((StageRole::Compute, TABLE_SLOT, k), NullViewEvidence::Unrecorded);
        }
    })
    .unwrap();
    let (srv, unknown) = (null("root table 1 entry 0 (Srv)", false, NullViewEvidence::Unrecorded), null("root table 1 entry 2 (descriptor)", true, NullViewEvidence::Unrecorded));
    assert_eq!(b.notes.null_views, [srv, unknown]);

    // A load the resource list does not mention, and a view of the wrong kind.
    let why = refusal(|_, a, _, _| {
        a.heaps.get_mut(&TABLE).unwrap().insert((64, 16));
    });
    assert!(matches!(&why, SkipReason::MissingBinding(w) if w.contains("entry 2")), "{why}");
    let why = refusal(|_, _, p, _| {
        drop_uav(p);
        p.guest.views.insert(place(BindingSourceKind::TableSrv, TABLE_SLOT, 1), 11);
    });
    assert!(matches!(why, SkipReason::MissingBinding(_)), "{why}");
    let why = refusal(|_, _, p, _| p.guest.root_descs.clear());
    assert!(matches!(&why, SkipReason::MissingBinding(w) if w.contains("root descriptor 2")), "{why}");
}

#[test]
fn constants_need_the_native_numbering_and_every_word_the_program_reads() {
    let user = |p: &mut ReplayPlan, i: usize, index| p.stages[0].requirements.user_data[i].index = index;
    let why = refusal(|_, _, p, _| user(p, 1, 2));
    assert!(matches!(&why, SkipReason::LaunchState(w) if w.contains("word 2 and read from s1")), "{why}");
    let why = refusal(|_, _, _, s| s.stages[0].user_data[2] = 0xcafe);
    assert!(matches!(&why, SkipReason::LaunchState(w) if w.contains("no address of root table 1")), "{why}");
    let forget = |p: &mut ReplayPlan| {
        p.stages[0].requirements.user_data.remove(1);
    };
    let why = refusal(|_, _, p, _| forget(p));
    assert!(matches!(&why, SkipReason::MissingBinding(w) if w.contains("root constant 1 of slot 0")), "{why}");
    let (m, b, _) = bound_with(|_, a, p, _| {
        forget(p);
        a.user_reads.remove(&1);
    })
    .unwrap();
    assert_eq!((m.parts[0].user_data[1], b.notes.unread_constants), (0, 1));
}

#[test]
fn accesses_past_a_capture_are_refused_before_they_can_fault() {
    let reach = |bytes| move |_: &mut _, a: &mut Addresses, _: &mut _, _: &mut _| {
        a.root_reach.insert(ROOT, bytes);
    };
    bound_with(reach(16)).unwrap();
    let why = refusal(reach(17));
    assert!(matches!(&why, SkipReason::UnprovenAddress(w) if w.contains("reads 17 bytes") && w.contains("16 are captured")), "{why}");
    let why = refusal(|_, a, _, _| a.unproven.push("global_load_dword at 0x8: why".into()));
    assert!(matches!(&why, SkipReason::UnprovenAddress(w) if w.starts_with("global_load_dword at 0x8")), "{why}");
    let why = refusal(|_, _, p, _| p.set0_slots[0].storage_buf_len = 113);
    assert!(matches!(why, SkipReason::BufferEncoding(_)), "{why}");
}

#[test]
fn a_view_whose_shape_cannot_serve_an_access_is_refused() {
    let access = |pointer, byte, strided, row| VectorAccess { what: "load at 0x8".into(), from: Some(TableWord { pointer, byte }), strided, row };
    let with = |v: VectorAccess| bound_with(|_, a, _, _| a.vector.push(v)).map(|_| ());
    // Entry 3 of the table is the constant buffer, entry 0 raw and entry 1 structured; heap entry 3 is typed.
    for ok in [access(TABLE, Some(96), true, true), access(TABLE, Some(0), false, false), access(TABLE, Some(32), true, false), access(VIEWS, None, true, false)] {
        assert_eq!(with(ok.clone()), Ok(()), "{ok:?}");
    }
    let why = with(access(TABLE, Some(96), false, false)).unwrap_err();
    assert!(matches!(&why, SkipReason::UnprovenAddress(w) if w.contains("constant buffer at entry 3")), "{why}");
    let why = with(access(TABLE, Some(0), true, true)).unwrap_err();
    assert!(matches!(&why, SkipReason::BufferEncoding(w) if w.contains("entry 0, which was captured without a stride")), "{why}");
    assert!(with(access(TABLE, None, false, false)).is_err(), "an access that may use any entry");
    assert!(with(VectorAccess { from: None, ..access(0, None, false, false) }).is_err());
    let why = refusal(|_, a, p, _| {
        (p.strides[3], p.set0_slots[3].uniform_texel_view) = (1, None);
        a.vector.push(access(VIEWS, None, true, false));
    });
    assert!(matches!(&why, SkipReason::BufferEncoding(w) if w.contains("entry 3")), "a heap view of unknown shape: {why}");
    let why = refusal(|_, _, p, _| p.set0_slots[2].storage_buf_len = 24);
    assert!(matches!(&why, SkipReason::BufferEncoding(w) if w.contains("16-byte elements")), "half a row: {why}");
}

#[test]
fn block_compressed_images_ask_for_their_page_alignment() {
    let bc = texture(vk::ImageViewType::TYPE_2D, vk::Format::BC1_RGBA_UNORM_BLOCK, [16, 16, 1], 1, 1);
    let (_, b, _) = bound_with(|_, _, p, _| {
        p.image_views = vec![image_view(&bc)];
        p.textures = vec![bc];
        (p.set0_slots[4].storage_view_idx, p.set0_slots[4].storage_tex_idx) = (None, None);
    })
    .unwrap();
    assert!(b.case.relocs.iter().any(|r| r.encoding == RelocEncoding::TSharpBase { alignment: 4096 }));
}

fn groups_of(dispatch: ReplayDispatch, args: &[u32], indirect: Option<&[u32]>, buffer: &[u32]) -> Result<Vec<[u32; 3]>, SkipReason> {
    let bytes = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    let mut p = plan(0, image());
    p.dispatch = dispatch;
    p.buffers.push(BufferUploadPlan { key: "args".into(), bytes: bytes(buffer), writable: false, usage_flags: 0, title_gpu_va: 0 });
    let l = launch(0);
    let b = bind(&l, &addresses(0), &p, &sample(0, args), indirect.map(bytes).as_deref())?;
    // Every part must carry the whole root signature.
    let m = relocated(&b);
    assert!(m.parts.iter().all(|part| part.user_data == m.parts[0].user_data));
    Ok(m.parts.iter().map(|p| p.groups).collect())
}

#[test]
fn split_dispatches_run_whole_and_only_when_the_parts_add_up() {
    let part = |x| SplitPartPlan { groups: [x, 2, 1], payload: SplitPartPayload::PushConstants([0; 128]) };
    let split = |parts: &[u32]| ReplayDispatch::ComputeSplit { parts: parts.iter().map(|&x| part(x)).collect() };
    let args = [70_000, 2, 1, 2, 65_535, 9, 0];
    assert_eq!(groups_of(split(&[65_535, 4465]), &args, None, &[]), Ok(vec![[70_000, 2, 1]]));
    let why = groups_of(split(&[65_535, 4464]), &args, None, &[]).unwrap_err();
    assert!(matches!(&why, SkipReason::Dispatch(w) if w.contains("[70000, 2, 1]") && w.contains("[69999, 2, 1]")), "{why}");

    let indirect = |parts: &[u32]| ReplayDispatch::ComputeIndirectSplit { precomputed_args_buf_idx: 2, parts: parts.iter().map(|&x| part(x)).collect() };
    assert_eq!(groups_of(indirect(&[65_535, 1, 0]), &[], Some(&[65_536, 2, 1]), &[]), Ok(vec![[65_536, 2, 1]]));
    assert!(groups_of(indirect(&[65_535, 65_535]), &[], Some(&[200_000, 2, 1]), &[]).is_err(), "the splitter's cap cut groups off");
    assert!(groups_of(indirect(&[1]), &[], None, &[]).is_err());
}

#[test]
fn indirect_dispatches_take_their_groups_from_the_captured_records() {
    let indirect = |stride, count| ReplayDispatch::ComputeIndirectDirect { args_buf_idx: 2, stride, count };
    let args = [4, 5, 6, 99, 0, 1, 1, 99, 7, 8, 9, 99];
    assert_eq!(groups_of(indirect(16, 3), &[], None, &args), Ok(vec![[4, 5, 6], [7, 8, 9]]), "an empty record dispatches nothing");
    assert!(matches!(groups_of(indirect(16, 4), &[], None, &args), Err(SkipReason::Dispatch(_))), "past the capture");
    let why = groups_of(indirect(12, 1), &[], None, &[0, 1, 1]).unwrap_err();
    assert!(matches!(&why, SkipReason::Dispatch(w) if w.contains("no group")), "{why}");
}

#[test]
fn spilled_parameters_move_to_the_table_s0_points_at() {
    let l = launch(16);
    assert!(l.spilled);
    let b = bind(&l, &addresses(16), &plan(16, image()), &sample(16, &[3, 2, 1]), None).unwrap();
    let m = relocated(&b);
    let user = m.parts[0].user_data;
    assert_eq!(user[2..], [0; 14]);
    let table = ((u64::from(user[0]) | u64::from(user[1]) << 32) - TABLE_VA) / VA_STEP;
    let words: Vec<u32> = m.tables[table as usize].as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
    assert_eq!((words.len(), &words[..2]), (8, &[0xaaaa, 0xbbbb][..]));
    assert_eq!(u64::from(words[4]) | u64::from(words[5]) << 32, BUFFER_VA + 56);
    let tables: BTreeSet<u32> = [2, 6, 7].map(|i: usize| words[i]).into();
    assert!(tables.iter().all(|&va| (u64::from(va) - TABLE_VA) % VA_STEP == 0) && tables.len() == 3, "{tables:x?}");
}

#[test]
fn outputs_have_the_keys_order_and_bytes_of_the_vulkan_replay() {
    let (_, b, p) = bound_with(|_, _, _, _| ()).unwrap();
    let texels = p.textures[0].subresources[0].bytes.clone();
    let initial = b.initial(&p).unwrap();
    assert_eq!(initial, BTreeMap::from([("buffer/1".to_owned(), p.buffers[1].bytes.clone()), ("image/0".to_owned(), texels.clone())]));
    let mut readbacks: Vec<Vec<u8>> = b.readback.iter().map(|&i| b.case.buffers[i].clone()).collect();
    readbacks[0][7] ^= 0xff;
    let out = typed_outputs(&p, readbacks).unwrap();
    assert_eq!(out.iter().map(|o| o.key.as_str()).collect::<Vec<_>>(), ["buffer/1", "image/0"]);
    assert_eq!((out[0].class, out[0].format, out[0].bytes[7]), (OutputClass::Buffer, vk::Format::UNDEFINED, 0xf8));
    assert_eq!((out[1].class, out[1].format, &out[1].bytes), (OutputClass::StorageImage, vk::Format::R32_UINT, &texels));
}
