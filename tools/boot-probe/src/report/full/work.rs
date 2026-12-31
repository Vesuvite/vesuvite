//! Work on the card, by `--work` alone: three submissions that write, read and write again at the title's addresses, and the CPU's comparison of every word.
//!
//! No draw, no picture, no indirect work, no sparse bind; loops of fixed length. An answer that does not come ends this process with everything in flight left as it is.

mod check;

use std::sync::atomic::{Ordering::SeqCst, fence};
use std::time::{Duration, Instant};

use ash::vk;

use super::{Block, Cpu, Item, Mix, Way, no_cpu_side, no_room, part, round};
use crate::answers::Answer;
use crate::gpu::failed;
use crate::ranges::{Kind, MIB};
use crate::report::{SUBMISSION, say, step};
use crate::tries::{Device, usage};
use crate::verdict::Wish;
use check::{Access, END, Live, UNTOLD, WORDS, WRITTEN, WRITTEN_AT, compare, pattern, refusal, with_written, word};

/// `work.comp`, made by `glslangValidator -V --target-env vulkan1.2 -g0`.
const PROGRAM: &[u8] = include_bytes!("work.spv");
/// The most a submission may take; the parent waits longer (`SILENCE` in `main.rs`).
const PATIENCE: Duration = Duration::from_secs(10);
const _: () = assert!(PATIENCE.as_secs() < crate::SILENCE.as_secs());
/// The four that only the card can write, then the four that the CPU writes at the title's address, by name and how many of it come before.
const TARGETS: [(&str, usize); 8] = [
    ("graphics heap, views", 0),
    ("graphics heap", 0),
    ("buffer area, card alone", 0),
    ("geometry pieces", 0),
    ("buffer area", 0),
    ("list memory", 0),
    ("list memory", 1),
    ("geometry pieces in RAM", 0),
];
const BY_CARD: usize = 4;

/// When [`Hands::between`] is called.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Moment {
    /// The CPU has written, nothing is submitted.
    Written,
    /// This submission was answered, and nobody has looked yet.
    Answered(u32),
}

/// What a test does otherwise than the program.
pub struct Hands<'h> {
    /// Waits for a submission's fence.
    pub wait: &'h dyn Fn(&Device<'_>, vk::Fence) -> Result<(), vk::Result>,
    pub between: &'h dyn Fn(Moment, &[Live]),
    /// The card did not answer: says so. The process ends behind it ([`Hands::end`]).
    pub silent: &'h dyn Fn(&str),
}

impl Hands<'_> {
    /// With work in flight nothing may be given back, so no way leads on from here.
    fn end(&self, why: &str) -> ! {
        (self.silent)(why);
        crate::os::end_now()
    }
}

/// Waits as long as a submission may take.
pub fn wait(device: &Device<'_>, fence: vk::Fence) -> Result<(), vk::Result> {
    unsafe { device.raw.wait_for_fences(&[fence], true, PATIENCE.as_nanos() as u64) }
}

/// What is recorded with, given back when dropped: only after every fence was answered.
struct Bench<'a> {
    device: &'a Device<'a>,
    queue: vk::Queue,
    module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::CommandPool,
    fences: Vec<vk::Fence>,
}

impl Drop for Bench<'_> {
    fn drop(&mut self) {
        let raw = &self.device.raw;
        unsafe {
            for &fence in &self.fences {
                raw.destroy_fence(fence, None);
            }
            raw.destroy_command_pool(self.pool, None);
            raw.destroy_pipeline(self.pipeline, None);
            raw.destroy_pipeline_layout(self.layout, None);
            raw.destroy_shader_module(self.module, None);
        }
    }
}

impl<'a> Bench<'a> {
    fn make(device: &'a Device<'a>) -> Result<Self, String> {
        let raw = &device.raw;
        let family = device.computes.ok_or("the device's queue cannot compute")?;
        let queue = unsafe { raw.get_device_queue(family, 0) };
        let mut bench = Self { device, queue, module: vk::ShaderModule::null(), layout: vk::PipelineLayout::null(), pipeline: vk::Pipeline::null(), pool: vk::CommandPool::null(), fences: Vec::new() };
        let code = ash::util::read_spv(&mut std::io::Cursor::new(PROGRAM)).map_err(|_| "the program is no SPIR-V")?;
        bench.module = unsafe { raw.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) }.map_err(failed("vkCreateShaderModule"))?;
        let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(size_of::<[u32; 6]>() as u32)];
        bench.layout = unsafe { raw.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None) }.map_err(failed("vkCreatePipelineLayout"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(bench.module).name(c"main");
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(bench.layout)];
        bench.pipeline = unsafe { raw.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }.map_err(|(_, error)| failed("vkCreateComputePipelines")(error))?[0];
        bench.pool = unsafe { raw.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None) }.map_err(failed("vkCreateCommandPool"))?;
        Ok(bench)
    }

    /// Records, submits and waits. An error is one from before the card had the work.
    fn submit(&mut self, number: u32, what: &str, record: impl FnOnce(vk::CommandBuffer), hands: &Hands<'_>) -> Result<(), String> {
        let raw = &self.device.raw;
        let info = vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        let list = unsafe { raw.allocate_command_buffers(&info) }.map_err(failed("vkAllocateCommandBuffers"))?[0];
        let fence = unsafe { raw.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(failed("vkCreateFence"))?;
        self.fences.push(fence);
        let once = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe { raw.begin_command_buffer(list, &once) }.map_err(failed("vkBeginCommandBuffer"))?;
        record(list);
        unsafe { raw.end_command_buffer(list) }.map_err(failed("vkEndCommandBuffer"))?;
        step(&format!("{SUBMISSION}{number} of 3, {what}"));
        let began = Instant::now();
        let lists = [list];
        let sent = unsafe { raw.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&lists)], fence) };
        match sent {
            Err(vk::Result::ERROR_DEVICE_LOST) => hands.end(&format!("submission {number} of 3 ({what}): vkQueueSubmit: ERROR_DEVICE_LOST")),
            other => other.map_err(failed("vkQueueSubmit"))?,
        }
        match (hands.wait)(self.device, fence) {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => hands.end(&format!("the card did not answer submission {number} of 3 ({what})")),
            // Whether the card still works on it is not known.
            Err(error) => hands.end(&format!("submission {number} of 3 ({what}): vkWaitForFences: {error:?}")),
        }
        say(format!("  submission {number} of 3, {what}: answered in {:.1} ms", began.elapsed().as_secs_f64() * 1e3));
        Ok(())
    }
}

/// Records into one command buffer.
#[derive(Clone, Copy)]
struct Recorder<'a> {
    raw: &'a ash::Device,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Recorder<'_> {
    fn program(self, list: vk::CommandBuffer) {
        unsafe { self.raw.cmd_bind_pipeline(list, vk::PipelineBindPoint::COMPUTE, self.pipeline) };
    }

    /// One group: it reads [`END`] bytes at `title` into `result`, or with `first` writes [`WRITTEN`] bytes there, its words counting up from it.
    fn dispatch(self, list: vk::CommandBuffer, title: u64, result: u64, first: Option<u32>) {
        let words = [title as u32, (title >> 32) as u32, result as u32, (result >> 32) as u32, u32::from(first.is_some()), first.unwrap_or(0)];
        // SAFETY: `words` are plain numbers without gaps.
        let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), size_of_val(&words)) };
        unsafe {
            self.raw.cmd_push_constants(list, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            self.raw.cmd_dispatch(list, 1, 1, 1);
        }
    }

    fn barrier(self, list: vk::CommandBuffer, [from, to]: [(vk::PipelineStageFlags, vk::AccessFlags); 2]) {
        let memory = [vk::MemoryBarrier::default().src_access_mask(from.1).dst_access_mask(to.1)];
        unsafe { self.raw.cmd_pipeline_barrier(list, from.0, to.0, vk::DependencyFlags::empty(), &memory, &[], &[]) };
    }
}

const COPIES_THEN_READS: [(vk::PipelineStageFlags, vk::AccessFlags); 2] = [(vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE), (vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ)];
const WRITES_THEN_CPU: [(vk::PipelineStageFlags, vk::AccessFlags); 2] = [(vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE), (vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ)];

/// The `before`-th buffer of that name among `blocks`, and the handle of it.
fn find(blocks: &[Block<'_>], items: &[Item], way: Way, (name, before): (&'static str, usize)) -> Result<(Live, vk::Buffer), String> {
    let mut all = blocks.iter().zip(items).flat_map(|(block, (part, ..))| block.buffers.iter().zip(&part.buffers).map(move |(&buffer, &(name, at, len))| (block, part, buffer, name, at, len)));
    let (block, part, buffer, _, at, len) = all.by_ref().filter(|found| found.3 == name).nth(before).ok_or_else(|| format!("{name} is not there"))?;
    let given = block.device.address(buffer);
    let asked = match way {
        Way::Wished(k, _) => k + at,
        Way::Low => at,
        Way::None => given,
    };
    // What only the card writes is left to it, also where the CPU could.
    let cpu = if part.cpu == Cpu::Title { Some(block.cpu.ok_or_else(|| format!("{name} is not mapped"))?) } else { None };
    if cpu.is_some() && !block.is_coherent() {
        return Err(format!("{name}: the CPU's memory is not coherent"));
    }
    Ok((Live { name, asked, given, len, cpu }, buffer))
}

/// A buffer of ours in RAM, at the driver's own address.
fn own<'a>(device: &'a Device<'a>, name: &'static str) -> Result<(Block<'a>, Live, u64), String> {
    let block = Block::make(device, &part(name, 0, 2 * MIB, Kind::Ram, Cpu::Anywhere), Way::None, usage()).map_err(|why| format!("{name}: {why}"))?;
    let given = device.address(block.buffers[0]);
    let cpu = block.cpu.filter(|_| block.is_coherent()).ok_or_else(|| format!("{name}: no coherent memory for the CPU"))?;
    Ok((block, Live { name, asked: given, given, len: 2 * MIB, cpu: Some(cpu) }, cpu))
}

/// # Safety
/// `words` fit at `at`, which is mapped and which the card does not use now.
unsafe fn write(at: u64, words: &[u32]) {
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), at as *mut u32, words.len()) }
}

/// # Safety
/// As [`write`], for [`WORDS`] words.
unsafe fn read(at: u64) -> Vec<u32> {
    let mut words = vec![0; WORDS];
    unsafe { std::ptr::copy_nonoverlapping(at as *const u32, words.as_mut_ptr(), WORDS) };
    words
}

/// The three submissions on the memory of the stress mix, all of it alive.
pub fn on_card(device: &Device<'_>, way: Way, hands: &Hands<'_>) -> Answer {
    say("Work on the card (--work): three submissions, on the memory of mix 2, all of it alive:");
    say(format!("  time limits: {} seconds for each answer of the card, then this test ends by itself; {} seconds without a word, then the program ends it", PATIENCE.as_secs(), crate::SILENCE.as_secs()));
    if let Some(why) = no_cpu_side(device) {
        say(format!("  not tried: {why}"));
        return Answer::NotTried(why.into());
    }
    let one_heap = !matches!(way, Way::None | Way::Wished(0, Wish::Buffer));
    let items: Vec<Item> = Mix::Stress.parts(one_heap).into_iter().map(|part| (part, way, usage())).collect();
    if let Some(why) = no_room(device, &items) {
        say(format!("  not tried: {why}"));
        return Answer::NotTried(why);
    }
    let made = round(device, &items, true);
    if made.good != items.len() {
        return Answer::NotTried("its memory was not made, see above".into());
    }
    match submissions(device, &made.blocks, &items, way, hands) {
        Err(why) => {
            say(format!("  NO, {why}"));
            Answer::No(why)
        }
        Ok(0) if way == Way::None => Answer::NotTried("read and written right, but at the driver's own addresses".into()),
        Ok(0) => way.yes("every word read and written right".into()),
        Ok(wrong) => Answer::No(format!("{wrong} comparisons wrong, see above")),
    }
}

/// How many comparisons went wrong; an error is a reason for which something was not submitted.
fn submissions(device: &Device<'_>, blocks: &[Block<'_>], items: &[Item], way: Way, hands: &Hands<'_>) -> Result<usize, String> {
    let mut live = Vec::new();
    let mut handles = Vec::new();
    for target in TARGETS {
        let (found, buffer) = find(blocks, items, way, target)?;
        live.push(found);
        handles.push(buffer);
    }
    let (source_block, source, source_cpu) = own(device, "RAM to copy from")?;
    let (_told_block, told, told_cpu) = own(device, "RAM for what was read")?;
    // Sixteen ends, each with a pattern of its own: end `n` is of buffer `n / 2`.
    let ends: Vec<u64> = live.iter().flat_map(Live::ends).collect();
    let cards = 2 * BY_CARD;
    let written: Vec<(usize, u64)> = (BY_CARD..live.len()).map(|n| (n, live[n].given + WRITTEN_AT)).collect();

    let access = |what: &str, of, at, len| Access { what: what.into(), of, at, len };
    let mut all = Vec::new();
    for (n, &at) in ends.iter().enumerate() {
        let of = &live[n / 2];
        if n < cards {
            all.push(access("copy from", &source, source.given + n as u64 * END, END));
            all.push(access(&format!("copy to {}", of.name), of, at, END));
        }
        all.push(access(&format!("read of {}", of.name), of, at, END));
        all.push(access("answer to a read", &told, told.given + n as u64 * END, END));
    }
    all.extend(written.iter().map(|&(n, at)| access(&format!("write to {}", live[n].name), &live[n], at, WRITTEN)));
    if let Some(why) = all.iter().find_map(refusal) {
        return Err(format!("nothing submitted: {why}"));
    }
    say(format!("  checked before anything is recorded: {} accesses, each whole in a live buffer that lies where it was asked for, on 16 bytes", all.len()));

    // SAFETY: all of it was checked to lie in its buffer, whose memory the CPU has mapped whole, and the card has no work.
    unsafe {
        for n in 0..cards {
            write(source_cpu + n as u64 * END, &pattern(n as u32));
        }
        for (n, &at) in ends.iter().enumerate().skip(cards) {
            let of = &live[n / 2];
            write(of.cpu.ok_or("no CPU side")? + (at - of.given), &pattern(n as u32));
        }
        for n in 0..ends.len() {
            write(told_cpu + n as u64 * END, &[UNTOLD; WORDS]);
        }
    }
    (hands.between)(Moment::Written, &live);
    // What waits in the CPU's write-combining buffers goes out.
    fence(SeqCst);

    let raw = &device.raw;
    let mut bench = Bench::make(device)?;
    let recorder = Recorder { raw, layout: bench.layout, pipeline: bench.pipeline };

    bench.submit(1, "8 copies of 64 KiB into card memory (then: transfer write before compute read)", |list| {
        for (n, &at) in ends.iter().enumerate().take(cards) {
            let region = [vk::BufferCopy::default().src_offset(n as u64 * END).dst_offset(at - live[n / 2].given).size(END)];
            unsafe { raw.cmd_copy_buffer(list, source_block.buffers[0], handles[n / 2], &region) };
        }
        recorder.barrier(list, COPIES_THEN_READS);
    }, hands)?;
    (hands.between)(Moment::Answered(1), &live);
    bench.submit(2, "16 dispatches that read 64 KiB each through the address (then: compute write before CPU read)", |list| {
        recorder.program(list);
        for (n, &at) in ends.iter().enumerate() {
            recorder.dispatch(list, at, told.given + n as u64 * END, None);
        }
        recorder.barrier(list, WRITES_THEN_CPU);
    }, hands)?;
    (hands.between)(Moment::Answered(2), &live);
    let mut wrong = 0;
    let mut judge = |what: String, result: Result<(), String>| {
        wrong += usize::from(result.is_err());
        say(format!("    {what}: {}", result.map_or_else(|why| format!("NO, {why}"), |()| "right".into())));
    };
    for (n, &at) in ends.iter().enumerate() {
        // SAFETY: as above; the submission that wrote it was answered.
        let got = unsafe { read(told_cpu + n as u64 * END) };
        let who = if n < cards { "the card" } else { "the CPU" };
        judge(format!("{at:#x} {}, {} 64 KiB, written by {who}, read by the card", live[n / 2].name, ["first", "last"][n % 2]), compare(&got, &pattern(n as u32)));
    }

    let new = |n: usize| (ends.len() + n) as u32;
    bench.submit(3, "4 dispatches that write 1 KiB each through the address (then: compute write before CPU read)", |list| {
        recorder.program(list);
        for &(n, at) in &written {
            recorder.dispatch(list, at, at, Some(word(new(n), 0)));
        }
        recorder.barrier(list, WRITES_THEN_CPU);
    }, hands)?;
    (hands.between)(Moment::Answered(3), &live);
    for &(n, at) in &written {
        let of = &live[n];
        // SAFETY: as above.
        let got = unsafe { read(of.cpu.ok_or("no CPU side")?) };
        judge(format!("{at:#x} {}, 1 KiB inside a page of 4 KiB, written by the card, read by the CPU, and the CPU's own 63 KiB around it", of.name), compare(&got, &with_written(2 * n as u32, new(n))));
    }
    Ok(wrong)
}

#[cfg(test)]
mod tests;
