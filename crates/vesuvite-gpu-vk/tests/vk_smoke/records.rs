//! Pipelines of the records interface for the modules here: a backend with its final set 0, slots in it, a schema, and a bind with its push words.
//! The set's form is the process's: `VSV_VK_FINAL_SET=plain` with `VSV_VK_COMPUTE_OBJECTS=1` is what the game runs on NVIDIA, nothing set is the descriptor buffer.

use std::ops::Deref;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use vesuvite_gpu_abi::interface::{ShaderInterface, host_block};
use vesuvite_gpu_abi::push_plan::{HOST_BLOCK_AT, Kind, PUSH_WORDS, RootKind, STAGE_SPLIT, StagePlan};
use vesuvite_gpu_abi::view_record::{Content, START_SHIFT, VIEW_WORDS, pack, start_in_descriptor};
use vesuvite_gpu_abi::{DescHeapHandle, FINAL_VIEW_SLOTS, PipelineId, RecordsBind};
use vesuvite_shader::RootType;
use vesuvite_shader::emit::UserData;
use vesuvite_shader::emit_spirv::{SpirvOptions, SpirvShader};

use super::*;

pub(crate) const RECORDS: Option<ShaderInterface> = Some(ShaderInterface::Records { k_high: 0 });
const WORDS: usize = PUSH_WORDS as usize;
pub(crate) type Push = [u32; WORDS];
/// Bytes a shader may read as zeros, and as many it may write to nowhere.
const SPARE_BYTES: u64 = 64 << 10;
/// Slots below are for shaders that have the number compiled in, each number for one module: `mesh_bda` has 32 and 33. 0 to 2 show nothing.
const FIRST_TAKEN: u32 = 64;

/// A backend with its final set 0. Goes wherever a `&VulkanBackend` does.
pub(crate) struct Records {
    backend: VulkanBackend,
    set: Result<DescHeapHandle, String>,
    views: AtomicU32,
    /// Of the host block, the zeros and the sink.
    block: OnceLock<[u64; 3]>,
}

/// A view heap of a test's own and the host block that names it.
pub(crate) struct ViewHeap {
    /// In place of [`Records::host_block`].
    pub(crate) host_block: u64,
    buffers: [BufferId; 2],
}

impl ViewHeap {
    pub(crate) fn destroy(self, backend: &VulkanBackend) {
        self.buffers.into_iter().for_each(|id| backend.destroy_buffer(id));
    }
}

impl Deref for Records {
    type Target = VulkanBackend;
    fn deref(&self) -> &VulkanBackend {
        &self.backend
    }
}

impl Records {
    fn new() -> Self {
        let backend = create_backend();
        let set = backend.create_final_set(FINAL_VIEW_SLOTS).map(|set| set.heap).map_err(|e| e.to_string());
        Self { backend, set, views: AtomicU32::new(FIRST_TAKEN), block: OnceLock::new() }
    }

    /// Over a backend a case made itself; fails where it can have no final set.
    pub(crate) fn over(backend: VulkanBackend) -> Self {
        let set = backend.create_final_set(FINAL_VIEW_SLOTS).map(|set| set.heap).map_err(|e| e.to_string());
        set.as_ref().expect("the final set");
        Self { backend, set, views: AtomicU32::new(FIRST_TAKEN), block: OnceLock::new() }
    }

    /// Names the final set in every `write_*` call, for views and for samplers.
    pub(crate) fn set(&self) -> DescHeapHandle {
        *self.set.as_ref().expect("`own` and `shared` give none without a set")
    }

    /// The first of `count` view slots nobody else has: tests of the shared backend run beside each other.
    pub(crate) fn take_views(&self, count: u32) -> u32 {
        let first = self.views.fetch_add(count, Ordering::Relaxed);
        assert!(first + count <= FINAL_VIEW_SLOTS, "the final set has {FINAL_VIEW_SLOTS} slots");
        first
    }

    /// The card address of the host block, which translated shaders find in their first two push words. It lives as long as the backend.
    pub(crate) fn host_block(&self) -> u64 {
        self.block_and_spares()[0]
    }

    fn block_and_spares(&self) -> [u64; 3] {
        *self.block.get_or_init(|| {
            let [zeros, sink] = [(); 2].map(|()| self.buffer_gpu_address(self.filled(&[], SPARE_BYTES)));
            [self.buffer_gpu_address(self.filled(&block_words(zeros, sink, 0), u64::from(host_block::BYTES))), zeros, sink]
        })
    }

    /// Upload memory of `bytes` that begins with `words`; the rest is 0.
    fn filled(&self, words: &[u32], bytes: u64) -> BufferId {
        assert!(words.len() as u64 * 4 <= bytes);
        let id = self.create_buffer(MemoryKind::Upload, MemoryPool::Upload, bytes, true, false).expect("upload memory");
        let at = self.buffer_mapped_ptr(id).expect("mapped");
        // SAFETY: the buffer is new and `bytes` long, and the words fit.
        unsafe {
            std::ptr::write_bytes(at, 0, bytes as usize);
            std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), at, words.len() * 4);
        }
        id
    }

    /// For shaders that pick from the title's view heap by a literal place: `images` by place and by slot in the final set; every other place up to the last holds a null record.
    /// The place of a sampler is its slot, so there is no heap of those.
    pub(crate) fn view_heap(&self, images: &[(u32, u32)]) -> ViewHeap {
        let places = images.iter().map(|image| image.0 as usize + 1).max().unwrap_or(1);
        let mut heap = vec![pack(Content::Null, 0).expect("a null record"); places];
        for &(place, slot) in images {
            heap[place as usize] = pack(Content::Numbered { number: slot, slot }, 1).expect("a record of an image");
        }
        let records = self.filled(heap.as_flattened(), (places * VIEW_WORDS * 4) as u64);
        let [_, zeros, sink] = self.block_and_spares();
        let block = self.filled(&block_words(zeros, sink, self.buffer_gpu_address(records)), u64::from(host_block::BYTES));
        ViewHeap { host_block: self.buffer_gpu_address(block), buffers: [records, block] }
    }
}

fn block_words(zeros: u64, sink: u64, view_heap: u64) -> [u32; host_block::BYTES as usize / 4] {
    let mut words = [0; host_block::BYTES as usize / 4];
    for (field, address) in [(host_block::ZEROS, zeros), (host_block::SINK, sink), (host_block::VIEW_HEAP, view_heap)] {
        words[field as usize / 4..][..2].copy_from_slice(&halves(address));
    }
    words
}

fn process() -> &'static Records {
    static SHARED: OnceLock<Records> = OnceLock::new();
    SHARED.get_or_init(Records::new)
}

/// The one backend of the process, for `shared_backend` too: also there where the device can have no final set.
pub(crate) fn process_backend() -> &'static VulkanBackend {
    process()
}

fn with_set<R: Deref<Target = Records>>(records: R) -> Option<R> {
    if let Err(why) = &records.set {
        device_gate::skip(format_args!("no final set 0 here: {why}"));
        return None;
    }
    Some(records)
}

/// The process's backend, or `None` after `skip`. Its slots are taken ([`Records::take_views`]), never chosen.
pub(crate) fn shared() -> Option<&'static Records> {
    with_set(process())
}

/// A backend of the test's own, or `None` after `skip`. Slots from 3 on may be chosen; samplers from 0.
pub(crate) fn own() -> Option<Box<Records>> {
    with_set(Box::new(Records::new()))
}

/// Takes the place of `StageBindingSchema::default()`.
pub(crate) fn schema() -> StageBindingSchema {
    StageBindingSchema { interface: RECORDS, ..StageBindingSchema::default() }
}

/// `options` for a shader that is translated for [`schema`].
pub(crate) fn options(options: SpirvOptions) -> SpirvOptions {
    SpirvOptions { interface: RECORDS, ..options }
}

pub(crate) fn halves(address: u64) -> [u32; 2] {
    [address as u32, (address >> 32) as u32]
}

fn put(push: &mut Push, at: usize, words: &[u32], end: usize) {
    assert!(at + words.len() <= end, "{} words from word {at} on end past word {end}", words.len());
    push[at..at + words.len()].copy_from_slice(words);
}

/// Push data of a hand-written compute shader, each word where the slot lists had it: `cmd_set_root_cbv` 0 and 1, then `cmd_set_root_constants`.
pub(crate) fn compute_words(roots: [u64; 2], user: &[u32]) -> Push {
    let mut push = [0; WORDS];
    (0..2).for_each(|i| put(&mut push, 2 * i, &halves(roots[i]), 4));
    put(&mut push, 4, user, WORDS);
    push
}

/// As [`compute_words`], of a graphics pipeline: `cmd_set_root_cbv` 0 to 2, then `cmd_set_root_constants` of parameter 0 and of parameter 1.
pub(crate) fn graphics_words(roots: [u64; 3], first: &[u32], pixel: &[u32]) -> Push {
    let mut push = [0; WORDS];
    (0..3).for_each(|i| put(&mut push, 2 * i, &halves(roots[i]), 6));
    put(&mut push, 8, first, 20);
    put(&mut push, 20, pixel, 32);
    push
}

/// Why `plan` cannot be met without a table in memory. `reads`: the root words its program reads; `given`: the root slots somebody has words for.
fn unmet_table(plan: &StagePlan, reads: &[UserData], given: &[u8]) -> Option<String> {
    if plan.persistent.is_some() || plan.left_in_memory > 0 || plan.words.iter().any(|word| word.what.kind() == Kind::Check) {
        return Some("the shader reads a table in memory, which has no place here".into());
    }
    let read = |slot| reads.iter().any(|word| word.slot == slot && word.root == RootType::Table);
    let unmet = plan.roots.iter().find(|root| root.kind == RootKind::Table && !given.contains(&root.slot) && read(root.slot))?;
    Some(format!("the shader reads the address of the table at root slot {}, and nobody gave it", unmet.slot))
}

/// Push data of translated `stages` of one pipeline, by their plans. `roots`: each root parameter's words by its slot, with [`halves`] of an address for a root view; a table needs none if its address is not read.
/// `entries`: by table slot, entry and kind, the slot in the final set, the address or the count. A word the plan has and nobody gave is a failure.
pub(crate) fn plan_words(stages: &[&SpirvShader], host_block: u64, roots: &[(u8, &[u32])], entries: &[(u8, u16, Kind, u64)]) -> Push {
    let mut push = [0; WORDS];
    put(&mut push, usize::from(HOST_BLOCK_AT), &halves(host_block), 2);
    for stage in stages {
        let plan = stage.push_plan.as_ref().expect("translate with `records::options`");
        let given: Vec<u8> = roots.iter().map(|given| given.0).collect();
        if let Some(why) = unmet_table(plan, &stage.user_data, &given) {
            panic!("{why}: {plan:?}");
        }
        for root in &plan.roots {
            let given = roots.iter().find(|given| given.0 == root.slot).map(|given| given.1);
            let words = match (given, root.kind) {
                (Some(words), _) => words,
                (None, RootKind::Table) => &[0][..],
                (None, _) => panic!("no words for root {root:?}"),
            };
            assert_eq!(words.len(), usize::from(root.kind.words()), "{root:?}");
            put(&mut push, usize::from(root.at), words, WORDS);
        }
        for word in &plan.words {
            let kind = word.what.kind();
            let given = entries.iter().find(|given| (given.0, given.1, given.2) == (word.slot, word.entry, kind));
            let value = given.unwrap_or_else(|| panic!("nothing for {word:?}")).3;
            assert!(kind.words() == 2 || value <= u64::from(u32::MAX), "{word:?} is one word, not {value:#x}");
            put(&mut push, usize::from(word.at), &halves(value)[..usize::from(kind.words())], WORDS);
        }
    }
    push
}

/// The result buffer of the translated programs here, a raw UAV as the title writes one: entry 0 of the table at root slot 1, whose address is in s4. The records form refuses a root view that is written; of the game's 19,066 programs none has one.
/// `OUT_LAYOUT` and `OUT_USED` are its lines in the program's lists of root parameters and of what it reads.
pub(crate) const OUT_LAYOUT: [u8; 20] = {
    let mut line = [0; 20];
    (line[0], line[8], line[16], line[17]) = (3, 1, 4, 1);
    line
};
pub(crate) const OUT_USED: [u8; 20] = {
    let mut line = [0; 20];
    (line[0], line[1], line[12], line[16], line[17], line[18]) = (3, 3, 4, 4, 4, 1);
    line
};
/// The first instructions of such a program: `s_mov_b32 s5, 0`, `s_load_dwordx4 s[48:51], s[4:5], 0`, `s_waitcnt 0`.
pub(crate) const OUT_VIEW: [u32; 4] = [0xbe85_0380, 0xf408_0c02, 0xfa00_0000, 0xbf8c_0000];
pub(crate) const LOAD_1: u32 = 0x0c;
pub(crate) const LOAD_2: u32 = 0x0d;
pub(crate) const LOAD_4: u32 = 0x0e;
pub(crate) const STORE_1: u32 = 0x1c;

/// `buffer_load_dword*` or `buffer_store_dword` of the result buffer at the byte offset in `vaddr`, behind [`OUT_VIEW`].
pub(crate) const fn out_access(op: u32, vdata: u32, vaddr: u32) -> [u32; 2] {
    [(0x38 << 26) | (op << 18) | (1 << 12), (128 << 24) | ((48 / 4) << 16) | (vdata << 8) | vaddr]
}

/// Push data of such a program, whose root slot 0 has 4 constants. `slot`: the slot word of the view's record.
pub(crate) fn out_words(shader: &SpirvShader, host_block: u64, slot: u32) -> Push {
    plan_words(&[shader], host_block, &[(0, &[0; 4])], &[(1, 0, Kind::Slot, slot.into())])
}

/// [`out_words`] with a view of the first `bytes` of `out` in a slot of its own.
pub(crate) fn out_push(backend: &Records, shader: &SpirvShader, out: BufferId, bytes: u64) -> Push {
    let slot = backend.take_views(1);
    let desc = BufferUavDesc { format: DxgiFormat::UNKNOWN, num_elements: (bytes / 4) as u32, structure_byte_stride: 4, ..BufferUavDesc::default() };
    assert_eq!(backend.write_uav_buffer_checked(backend.set(), slot, out, &desc), vesuvite_gpu_abi::ViewWrite::Written);
    let start = start_in_descriptor(backend.buffer_gpu_address(out));
    out_words(shader, backend.host_block(), start << START_SHIFT | slot)
}

/// The managers of a test that builds them itself, with the final set, made in the order of the backend's start.
pub(crate) struct Managers {
    pub(crate) device: Arc<VkDevice>,
    pub(crate) resources: Arc<ResourceStore>,
    pub(crate) descriptors: Arc<DescriptorManager>,
    pub(crate) pipelines: Arc<PipelineManager>,
    pub(crate) set: DescHeapHandle,
    pub(crate) cmd: CmdManager,
}

/// Bytes of mapped card memory the set needs, as the start of the process's backend took them; 0 for a plain set and where there can be none.
fn set_block() -> u64 {
    let blocks = process_backend().memory_stats().expect("memory stats").mapped.blocks;
    blocks.iter().find(|block| block.name == "set0").expect("the block of set 0").taken
}

/// [`Managers`] on `device`, or `None` after `skip`.
pub(crate) fn managers(device: Arc<VkDevice>) -> Option<Managers> {
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    memory.take_mapped_blocks(set_block()).expect("mapped blocks");
    let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
    let descriptors = Arc::new(DescriptorManager::new(Arc::clone(&device), Arc::clone(&resources)).expect("DescriptorManager::new failed"));
    let set = match descriptors.create_final_set(&memory, FINAL_VIEW_SLOTS) {
        Ok(made) => made.heap,
        Err(why) => {
            device_gate::skip(format_args!("no final set 0 here: {why}"));
            return None;
        }
    };
    let pipelines = Arc::new(PipelineManager::new(Arc::clone(&device), Arc::clone(&descriptors)).expect("PipelineManager::new failed"));
    let cmd = CmdManager::new(
        Arc::clone(&device),
        Arc::clone(&resources),
        Arc::clone(&descriptors),
        Arc::clone(&pipelines),
        Arc::new(RtManager::new(Arc::clone(&device), Arc::clone(&resources), Arc::clone(&descriptors))),
        Arc::new(InternalShaders::new(Arc::clone(&device)).expect("InternalShaders")),
        Arc::new(TimingManager::new(Arc::clone(&device))),
        Arc::new(GpuProfiler::new(Arc::clone(&device))),
    )
    .expect("CmdManager::new failed");
    Some(Managers { device, resources, descriptors, pipelines, set, cmd })
}

/// For `CmdManager::cmd_bind_records`; with a backend, [`bind_compute`].
pub(crate) fn compute_bind(pipeline: PipelineId, push: &Push) -> RecordsBind<'_> {
    RecordsBind { compute: true, pipeline: Some(pipeline), push, first: 0..PUSH_WORDS, pixel: PUSH_WORDS..PUSH_WORDS }
}

/// As [`compute_bind`], of a graphics pipeline.
pub(crate) fn graphics_bind(pipeline: PipelineId, push: &Push) -> RecordsBind<'_> {
    RecordsBind { compute: false, pipeline: Some(pipeline), push, first: 0..STAGE_SPLIT, pixel: STAGE_SPLIT..PUSH_WORDS }
}

/// Takes the place of `cmd_set_pipeline` and of every `cmd_set_root_*` and `cmd_set_descriptor_heaps` beside it. A draw or dispatch without it is refused.
pub(crate) fn bind_compute(backend: &VulkanBackend, cmd: CmdListHandle, pipeline: PipelineId, push: &Push) {
    backend.cmd_bind_records(cmd, &compute_bind(pipeline, push)).expect("bind compute");
}

/// As [`bind_compute`], of a graphics pipeline. Again for other words.
pub(crate) fn bind_graphics(backend: &VulkanBackend, cmd: CmdListHandle, pipeline: PipelineId, push: &Push) {
    backend.cmd_bind_records(cmd, &graphics_bind(pipeline, push)).expect("bind graphics");
}

#[test]
fn words_lie_where_the_slot_lists_had_them() {
    let push = compute_words([0x1_0000_0002, 0x3_0000_0004], &[5, 6]);
    assert_eq!(push[..7], [2, 1, 4, 3, 5, 6, 0]);
    let push = graphics_words([1, 2, 3], &[4; 12], &[5; 12]);
    assert_eq!((&push[..8], &push[8..20], &push[20..32]), (&[1, 0, 2, 0, 3, 0, 0, 0][..], &[4; 12][..], &[5; 12][..]));
    assert!(push[32..].iter().all(|&word| word == 0));
}

/// Without a device: the program of `lane_pairs` is given a plan under [`options`], and its words are where the plan says.
#[test]
fn a_translated_shader_gets_the_words_of_its_plan() {
    let shader = lane_pairs::translate_with(SpirvOptions { pair_lanes: true, ..options(subgroups::cpu_w32_options()) }, 64);
    let plan = shader.push_plan.as_ref().expect("a plan under records");
    let push = out_words(&shader, 0x5_0000_0040, 77);
    assert_eq!(push[..2], [0x40, 5]);
    let [word] = plan.words[..] else { panic!("one word, the slot of the view that is written: {plan:?}") };
    assert_eq!((word.slot, word.entry, word.what.kind()), (1, 0, Kind::Slot));
    assert_eq!(push[usize::from(word.at)], 77);
    let push = plan_words(&[&shader], 0, &[(0, &[7; 4])], &[(1, 0, Kind::Slot, 77)]);
    assert_eq!(push[usize::from(plan.root(0).expect("a root of the program").at)..][..4], [7; 4]);
}

#[test]
fn a_table_read_in_memory_is_refused_and_an_unread_one_needs_no_words() {
    use vesuvite_gpu_abi::push_plan::{Side, place_roots};
    let plan = |persistent, left| {
        let roots = place_roots([(0, RootKind::Constants(4)), (2, RootKind::Table)]).expect("roots");
        StagePlan::seal(Side::Compute, roots, Vec::new(), persistent, left).expect("a plan")
    };
    let read = [UserData { index: 4, slot: 2, root: RootType::Table, dword: 0 }];
    assert_eq!(unmet_table(&plan(None, 0), &[], &[0]), None);
    assert_eq!(unmet_table(&plan(None, 0), &read, &[0, 2]), None);
    assert!(unmet_table(&plan(None, 0), &read, &[0]).is_some_and(|why| why.contains("root slot 2")));
    for in_memory in [plan(None, 1), plan(Some(2), 0)] {
        assert!(unmet_table(&in_memory, &[], &[0, 2]).is_some_and(|why| why.contains("in memory")));
    }
}
