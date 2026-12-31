//! A case's modules on the CPU, invocation by invocation, over the memory the replay gives them: whether every read by address ends inside it. On the card such a read has no bound, and a wild one faults.
//!
//! One lane runs alone, so what it learns from other lanes, shared memory or an image is not the card's. Where an address can depend on that, the answer is [`Reach::Open`], never [`Reach::Inside`].

use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use vesuvite_corpus_gate::interface_diff::module::{Name, Num};
use vesuvite_corpus_gate::interface_diff::world::At;
use vesuvite_corpus_gate::interface_diff::{Access, Atomic, Image, Input, Module, Place, Steps, View, World, parse, run};
use vesuvite_gpu_abi::graphics_heap::HELD;
use vesuvite_gpu_abi::interface::VIEW_HEAP_PLACES;
use vesuvite_gpu_abi::view_record::{NULL_TABLE, START_SHIFT, VIEW_BYTES, WORD_SLOT, ZEROS, null};
use vesuvite_shader::emit_spirv::BIND_STORAGE_BUFFER;
use vesuvite_shader::emit_spirv::types::builtin;

use super::super::pipeline_state::indirect_record_words;
use super::super::types::{REPLAY_FAULTS_BYTES, REPLAY_SINK_BYTES, ReplayDispatch, ReplayPlan, Set0SlotBinding, StageRole, TranslatedStageModule};
use crate::gpu::records_host::addresses::{Computed, Known, computed, literal_places};
use crate::gpu::records_host::memory::{Given, Laid, OPEN_END_BYTES, lay_out};

use super::plan::{Word, plan_of};

const LANES: u32 = 32;
const STEPS: Steps = Steps(2_000_000);
/// Invocations are handed out to the threads in runs of this many.
const RUN: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Reach {
    /// All of them end inside.
    Inside { invocations: usize },
    /// Not every address could be followed.
    Open(String),
    /// One ends outside.
    Wild(String),
}

/// The memory of a case, as [`crate::gpu::records_host::memory`] lays it out, with addresses the CPU makes up for the buffers.
pub struct Memory {
    push: Vec<u32>,
    /// By first address; none overlaps another.
    blocks: BTreeMap<u64, Vec<u8>>,
    slots: HashMap<u32, Set0SlotBinding>,
    buffers: Vec<(u64, u64)>,
}

/// The made-up buffers lie behind each other from here, above everything that has an address of its own, with this much nothing between them.
const FIRST_BUFFER: u64 = 1 << 34;
const APART: u64 = 1 << 28;

impl Memory {
    /// `without_starts`: the records say that every view begins where its descriptor does.
    pub fn of(plan: &ReplayPlan, without_starts: bool) -> Result<Self, String> {
        let form = plan.records.as_ref().ok_or("a case of the lists")?;
        let mut next = FIRST_BUFFER;
        let mut give = |bytes: u64| {
            let at = next;
            next = (at + bytes + OPEN_END_BYTES).next_multiple_of(1 << 20) + APART;
            at
        };
        let buffers: Vec<(u64, u64)> = plan.buffers.iter().map(|b| b.bytes.len() as u64).map(|len| (give(len), len)).collect();
        let (sink, faults) = (give(REPLAY_SINK_BYTES), give(REPLAY_FAULTS_BYTES));
        let Laid { mut push, mut writes, .. } = lay_out(form, &Given { buffers: &buffers, sink, fault_ring: (faults, REPLAY_FAULTS_BYTES as u32), k_high: 0 })?;
        if without_starts {
            let start = 15u32 << START_SHIFT;
            for (&at, word) in &form.push {
                if matches!(word, Word::Slot(_)) {
                    push[usize::from(at)] &= !start;
                }
            }
            for (_, bytes) in writes.iter_mut().skip(1) {
                for record in bytes.chunks_exact_mut(VIEW_BYTES as usize) {
                    let word: [u8; 4] = record[4 * WORD_SLOT..4 * WORD_SLOT + 4].try_into().expect("4 bytes");
                    record[4 * WORD_SLOT..4 * WORD_SLOT + 4].copy_from_slice(&(u32::from_le_bytes(word) & !start).to_le_bytes());
                }
            }
        }
        let nulls = |count: usize| -> Vec<u8> { null(0).iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>().repeat(count) };
        let mut heap = nulls(VIEW_HEAP_PLACES as usize);
        let mut blocks = BTreeMap::from([
            (NULL_TABLE.at, nulls((NULL_TABLE.len / VIEW_BYTES) as usize)),
            (ZEROS.at, vec![0; ZEROS.len as usize]),
            (sink, vec![0; REPLAY_SINK_BYTES as usize]),
            (faults, vec![0; REPLAY_FAULTS_BYTES as usize]),
        ]);
        for (at, bytes) in writes {
            if HELD.holds(at, bytes.len() as u64) {
                let from = (at - HELD.at) as usize;
                heap[from..from + bytes.len()].copy_from_slice(&bytes);
            } else {
                blocks.insert(at, bytes);
            }
        }
        blocks.insert(HELD.at, heap);
        for (i, (b, &(at, _))) in plan.buffers.iter().zip(&buffers).enumerate() {
            let mut bytes = b.bytes.clone();
            if form.open_ended.contains(&i) {
                bytes.resize(bytes.len() + OPEN_END_BYTES as usize, 0);
            }
            blocks.insert(at, bytes);
        }
        Ok(Self { push: push.to_vec(), blocks, slots: plan.set0_slots.iter().map(|b| (b.slot, *b)).collect(), buffers })
    }

    /// `len` bytes at `at`, if one block holds them all.
    fn at(&self, at: u64, len: usize) -> Option<&[u8]> {
        let (&first, bytes) = self.blocks.range(..=at).next_back()?;
        let from = usize::try_from(at - first).ok()?;
        bytes.get(from..from.checked_add(len)?)
    }

    /// Where the storage descriptor of `slot` begins, and its bytes.
    fn descriptor(&self, slot: u32) -> Option<(u64, u64)> {
        let shown = self.slots.get(&slot)?.storage_buf_slice()?;
        Some((self.buffers.get(shown.buf_idx)?.0 + shown.byte_offset, shown.byte_len & !3))
    }
}

impl Known for Memory {
    fn push(&self, word: u32) -> Option<u32> {
        self.push.get(word as usize).copied()
    }

    fn dword(&self, at: u64) -> Option<u32> {
        self.at(at, 4).map(|bytes| u32::from_le_bytes(bytes.try_into().expect("4 bytes")))
    }
}

/// One lane over [`Memory`]. What it stores only it sees.
struct Lane<'m> {
    memory: &'m Memory,
    stored: HashMap<u64, u8>,
    wild: Option<String>,
    /// Everything the lane does to the outside.
    effects: DefaultHasher,
}

impl Lane<'_> {
    fn place(&self, at: Place, len: usize) -> Option<u64> {
        match at {
            Place::Address(at) => Some(at),
            Place::View { view: View { set: 0, binding: BIND_STORAGE_BUFFER, slot }, byte } => {
                let (first, bytes) = self.memory.descriptor(slot)?;
                (byte.checked_add(len as u64)? <= bytes).then_some(first + byte)
            }
            Place::View { .. } => None,
        }
    }

    /// A number for what one lane cannot know: small, and the same for the same question.
    fn guess(&self, question: impl Hash, num: Num) -> u64 {
        let mut hasher = DefaultHasher::new();
        question.hash(&mut hasher);
        let small = hasher.finish() % 7;
        match num {
            Num::Float(32) => u64::from((small as f32 / 8.0).to_bits()),
            Num::Float(64) => (small as f64 / 8.0).to_bits(),
            Num::Float(_) => 0,
            Num::Bool => small & 1,
            Num::Int(_) => small,
        }
    }
}

impl World for Lane<'_> {
    fn push(&mut self, byte: u32) -> u32 {
        self.memory.push.get(byte as usize / 4).copied().unwrap_or(0)
    }

    fn input(&mut self, name: Name, path: &[u32], num: Num, _: At) -> u64 {
        self.guess((name, path), num)
    }

    fn load(&mut self, access: &Access, at: Place, out: &mut [u8]) {
        out.fill(0);
        let Some(first) = self.place(at, out.len()) else { return };
        match self.memory.at(first, out.len()) {
            Some(bytes) => out.copy_from_slice(bytes),
            None => {
                self.wild.get_or_insert_with(|| format!("instruction %{} reads {} bytes at {first:#x}, where the replay has no memory", access.id, out.len()));
            }
        }
        for (i, byte) in (first..).zip(out) {
            if let Some(&stored) = self.stored.get(&i) {
                *byte = stored;
            }
        }
    }

    fn store(&mut self, access: &Access, at: Place, bytes: &[u8]) {
        (at, bytes).hash(&mut self.effects);
        let Some(first) = self.place(at, bytes.len()) else { return };
        if self.memory.at(first, bytes.len()).is_none() {
            self.wild.get_or_insert_with(|| format!("instruction {} writes {} bytes at {first:#x}, where the replay has no memory", access.inst, bytes.len()));
        }
        self.stored.extend((first..).zip(bytes.iter().copied()));
    }

    fn atomic(&mut self, access: &Access, at: Place, atomic: &Atomic) -> u64 {
        let mut old = [0; 8];
        let size = atomic.num.bits() as usize / 8;
        self.load(access, at, &mut old[..size]);
        let old = u64::from_le_bytes(old);
        self.store(access, at, &atomic.apply(old).to_le_bytes()[..size]);
        old
    }

    fn size(&mut self, _: &Access, view: View) -> u64 {
        self.memory.descriptor(view.slot).filter(|_| view.binding == BIND_STORAGE_BUFFER).map_or(0, |d| d.1)
    }

    fn image(&mut self, access: &Access, image: &Image, num: Num) -> [u64; 4] {
        let question = (access.inst, image.view, &image.coordinates, &image.operands);
        (&question, &image.texel).hash(&mut self.effects);
        [0, 1, 2, 3].map(|part: u32| self.guess((&question, part), num))
    }

    fn image_atomic(&mut self, access: &Access, image: &Image, atomic: &Atomic) -> u64 {
        (access.inst, image.view, &image.coordinates, atomic.value).hash(&mut self.effects);
        0
    }

    fn export(&mut self, name: Name, path: &[u32], _: Num, value: u64) {
        (name, path, value).hash(&mut self.effects);
    }

    fn mesh_outputs(&mut self, vertices: u32, primitives: u32) {
        (vertices, primitives).hash(&mut self.effects);
    }

    fn discard(&mut self) {
        0u8.hash(&mut self.effects);
    }
}

/// The groups of every dispatch or mesh draw the plan issues.
fn groups(plan: &ReplayPlan) -> Result<Vec<[u32; 3]>, String> {
    let from = |buf: usize, stride: u32, count: u32| -> Result<Vec<[u32; 3]>, String> {
        let bytes = &plan.buffers.get(buf).ok_or("indirect arguments name a missing buffer")?.bytes;
        (0..count).map(|i| indirect_record_words(bytes, stride, i).ok_or_else(|| "short indirect arguments".to_owned())).collect()
    };
    match plan.dispatch {
        ReplayDispatch::ComputeDirect { groups } | ReplayDispatch::Mesh { groups } => Ok(vec![groups]),
        ReplayDispatch::ComputeIndirectDirect { args_buf_idx, stride, count } => from(args_buf_idx, stride, count),
        ReplayDispatch::MeshIndirect { args_buf_idx, stride, effective_count, .. } => from(args_buf_idx, stride, effective_count),
        ref other => Err(format!("no groups in {other:?}")),
    }
}

/// What the hardware hands invocation `n` of `count` groups of `size`.
fn group_input(count: [u32; 3], size: [u32; 3], n: u64) -> Input {
    let per_group = u64::from(size.iter().product::<u32>());
    let (g, index) = (n / per_group, (n % per_group) as u32);
    let (x, y) = (u64::from(count[0]), u64::from(count[1]));
    let group = [(g % x) as u32, (g / x % y) as u32, (g / x / y) as u32];
    let local = [index % size[0], index / size[0] % size[1], index / size[0] / size[1]];
    let wide = |[x, y, z]: [u32; 3]| [x, y, z, 0];
    Input {
        lane: index % LANES,
        built_ins: BTreeMap::from([
            (builtin::SUBGROUP_SIZE, [LANES; 4]),
            (builtin::NUM_WORKGROUPS, wide(count)),
            (builtin::WORKGROUP_ID, wide(group)),
            (builtin::LOCAL_INVOCATION_ID, wide(local)),
            (builtin::GLOBAL_INVOCATION_ID, wide([0, 1, 2].map(|i| group[i] * size[i] + local[i]))),
            (builtin::LOCAL_INVOCATION_INDEX, [index; 4]),
            (builtin::SUBGROUP_ID, [index / LANES; 4]),
            (builtin::NUM_SUBGROUPS, [(per_group as u32).div_ceil(LANES); 4]),
            (builtin::DRAW_INDEX, [0; 4]),
        ]),
    }
}

fn vertex_input(vertex: u32, instance: u32, base: [u32; 2]) -> Input {
    let built_ins = [
        (builtin::SUBGROUP_SIZE, LANES),
        (builtin::VERTEX_INDEX, vertex),
        (builtin::INSTANCE_INDEX, instance),
        (builtin::BASE_VERTEX, base[0]),
        (builtin::BASE_INSTANCE, base[1]),
        (builtin::DRAW_INDEX, 0),
    ];
    Input { lane: 0, built_ins: built_ins.into_iter().map(|(name, value)| (name, [value; 4])).collect() }
}

/// Every vertex a direct draw shades, each index once.
fn vertices(plan: &ReplayPlan) -> Result<Vec<Input>, String> {
    match plan.dispatch {
        ReplayDispatch::Draw { vertex_count, instance_count, first_vertex, first_instance } => Ok((0..instance_count)
            .flat_map(|i| (0..vertex_count).map(move |v| vertex_input(first_vertex + v, first_instance + i, [first_vertex, first_instance])))
            .collect()),
        ReplayDispatch::DrawIndexed { index_count, instance_count, first_index, base_vertex, first_instance } => {
            let (buffer, wide) = plan.index_buffer.ok_or("an indexed draw without its index buffer")?;
            let size = if wide { 4 } else { 2 };
            let bytes = plan.buffers.get(buffer).and_then(|b| b.bytes.get(plan.index_buffer_offset as usize..)).ok_or("no index bytes")?;
            let one = |c: &[u8]| c.iter().rev().fold(0u32, |x, &b| x << 8 | u32::from(b));
            let read: std::collections::BTreeSet<u32> = bytes.chunks_exact(size).skip(first_index as usize).take(index_count as usize).map(one).collect();
            Ok((0..instance_count)
                .flat_map(|i| read.iter().map(move |&v| vertex_input(v.wrapping_add_signed(base_vertex), first_instance + i, [base_vertex as u32, first_instance])))
                .collect())
        }
        ref other => Err(format!("the vertices of {other:?} are not listed here")),
    }
}

/// The invocations of a stage, made one by one.
enum Work {
    Groups { calls: Vec<[u32; 3]>, size: [u32; 3] },
    Listed(Vec<Input>),
}

impl Work {
    fn of(plan: &ReplayPlan, role: StageRole, module: &Module) -> Result<Self, String> {
        match role {
            StageRole::Compute | StageRole::Mesh => {
                let size = module.local_size.filter(|s| !s.contains(&0)).ok_or("a module without a group size")?;
                Ok(Self::Groups { calls: groups(plan)?, size })
            }
            StageRole::Vertex => vertices(plan).map(Self::Listed),
            StageRole::Pixel | StageRole::Geometry => Err(format!("what {role:?} runs on, only the card knows")),
        }
    }

    fn len(&self) -> u64 {
        match self {
            Self::Groups { calls, size } => calls.iter().map(|c| c.iter().chain(size).map(|&n| u64::from(n)).product::<u64>()).sum(),
            Self::Listed(all) => all.len() as u64,
        }
    }

    fn get(&self, mut n: u64) -> Input {
        match self {
            Self::Listed(all) => all[n as usize].clone(),
            Self::Groups { calls, size } => {
                for &call in calls {
                    let len = call.iter().chain(size).map(|&n| u64::from(n)).product::<u64>();
                    if n < len {
                        return group_input(call, *size, n);
                    }
                    n -= len;
                }
                unreachable!("asked for an invocation past the last")
            }
        }
    }
}

fn lane_of(module: &Module, memory: &Memory, input: &Input) -> Result<(Option<String>, u64), String> {
    let mut lane = Lane { memory, stored: HashMap::new(), wild: None, effects: DefaultHasher::new() };
    let ran = run(module, &mut lane, input, STEPS);
    // A wild read that came before the lane could not be followed any more is a wild read.
    if lane.wild.is_none() {
        ran.map_err(|e| e.to_string())?;
    }
    Ok((lane.wild, lane.effects.finish()))
}

fn stage_reach(plan: &ReplayPlan, stage: &TranslatedStageModule, memory: &Memory, until: Instant) -> Result<Reach, String> {
    let form = plan.records.as_ref().ok_or("a case of the lists")?;
    let name = format!("{:?} {:016x}", stage.role, stage.shader_hash);
    let Some(push) = plan_of(form, stage.role) else { return Err(format!("{name} has no push plan")) };
    let writes = plan.buffers.iter().any(|b| b.writable) || plan.textures.iter().any(|t| t.writable_uav);
    let wild = |why: String| Ok(Reach::Wild(format!("{name}: {why}")));
    let open = |why: String| Ok(Reach::Open(format!("{name}: {why}")));
    let places = match literal_places(&stage.spirv_words, push, memory) {
        Ok(places) => places,
        Err(why) => return wild(why),
    };
    // A whole vector where one can lie there, else a word.
    let outside = places.iter().find_map(|(id, at)| at.iter().find(|&&at| memory.at(at, if at % 16 == 0 { 16 } else { 4 }).is_none()).map(|at| (id, at)));
    if let Some((id, at)) = outside {
        return wild(format!("pointer %{id} leads to {at:#x} whatever the call does, and the replay has no memory there"));
    }
    let Computed { reads, unknown } = computed(&stage.spirv_words, push, writes)?;
    // Neither followed here nor known to need a run: said, not passed over.
    if let Some((id, _)) = places.iter().find(|(id, at)| at.is_empty() && !reads.contains(id)) {
        return open(format!("nobody knows where pointer %{id} leads"));
    }
    if reads.is_empty() {
        return Ok(Reach::Inside { invocations: 0 });
    }
    let module = match parse(&stage.spirv_words) {
        Ok(module) => module,
        Err(e) => return open(format!("not parsed: {e}")),
    };
    let work = match Work::of(plan, stage.role, &module) {
        Ok(work) => work,
        Err(why) => return open(why),
    };
    let len = work.len();
    let runs: Vec<u64> = (0..len.div_ceil(RUN as u64)).collect();
    let ended = AtomicBool::new(false);
    let results = crate::gpu::parallel_map(&runs, |_, &r| -> Result<(usize, Option<String>), String> {
        let mut followed = 0;
        for n in r * RUN as u64..((r + 1) * RUN as u64).min(len) {
            if ended.load(Ordering::Relaxed) || Instant::now() > until {
                break;
            }
            let (wild, _) = lane_of(&module, memory, &work.get(n)).inspect_err(|_| ended.store(true, Ordering::Relaxed)).map_err(|e| format!("invocation {n}: {e}"))?;
            if let Some(wild) = wild {
                ended.store(true, Ordering::Relaxed);
                return Ok((followed, Some(format!("invocation {n}: {wild}"))));
            }
            followed += 1;
        }
        Ok((followed, None))
    });
    let mut followed = 0;
    let mut not = None;
    for result in results {
        match result {
            Ok((_, Some(wild))) => return Ok(Reach::Wild(format!("{name}: {wild}"))),
            Ok((n, None)) => followed += n,
            Err(why) => not = Some(why),
        }
    }
    match (not, unknown) {
        (Some(why), _) => open(why),
        (None, _) if followed as u64 != len => open(format!("{followed} of {len} invocations followed in the time given, all inside")),
        (None, Some(why)) => open(format!("all {len} invocations end inside, but {why}")),
        (None, None) => Ok(Reach::Inside { invocations: followed }),
    }
}

/// Whether every read by address of the case ends inside its memory; the worst of its stages.
pub fn reach(plan: &ReplayPlan, time: Duration) -> Result<Reach, String> {
    let memory = Memory::of(plan, false)?;
    let until = Instant::now() + time;
    let mut worst = Reach::Inside { invocations: 0 };
    for stage in &plan.stages {
        worst = match (worst, stage_reach(plan, stage, &memory, until)?) {
            (_, wild @ Reach::Wild(_)) => return Ok(wild),
            (Reach::Open(a), Reach::Open(b)) => Reach::Open(format!("{a}; {b}")),
            (open @ Reach::Open(_), _) | (_, open @ Reach::Open(_)) => open,
            (Reach::Inside { invocations: a }, Reach::Inside { invocations: b }) => Reach::Inside { invocations: a + b },
            (wild @ Reach::Wild(_), _) => wild,
        };
    }
    Ok(worst)
}

/// How many of the first invocations of the first stage do something else when no record says a start: the stage then reads through one of its views off 16.
pub fn use_starts(plan: &ReplayPlan, most: u64, time: Duration) -> Result<(usize, usize), String> {
    let (with, without) = (Memory::of(plan, false)?, Memory::of(plan, true)?);
    let stage = plan.stages.iter().find(|s| s.role != StageRole::Pixel).ok_or("no first stage")?;
    let module = parse(&stage.spirv_words).map_err(|e| e.to_string())?;
    let work = Work::of(plan, stage.role, &module)?;
    let all: Vec<u64> = (0..work.len().min(most)).collect();
    let until = Instant::now() + time;
    let other = crate::gpu::parallel_map(&all, |_, &n| -> Option<bool> {
        if Instant::now() > until {
            return None;
        }
        let input = work.get(n);
        let (a, b) = (lane_of(&module, &with, &input).ok()?, lane_of(&module, &without, &input).ok()?);
        Some(a != b)
    });
    let asked = other.iter().flatten().count();
    Ok((other.into_iter().flatten().filter(|&differs| differs).count(), asked))
}

#[cfg(test)]
#[path = "captured_tests.rs"]
mod tests;
