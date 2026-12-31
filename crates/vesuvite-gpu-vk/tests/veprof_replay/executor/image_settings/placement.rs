//! Whether where or when a set of targets gets its memory changes what the same passes cost on it.

use serde_json::{Value, json};

use super::passes::{Pass, Pipelines, Probe};
use super::*;

/// Steps in order, comma separated: see [`Step::parse`].
const ENV_PLAN: &str = "VSV_IMAGE_PLACEMENT";
const ENV_ROUNDS: &str = "VSV_IMAGE_PLACEMENT_ROUNDS";
const ENV_JSON: &str = "VSV_IMAGE_PLACEMENT_JSON";
const DEFAULT_PLAN: &str = "slab,slab,slab,slab,slab,slab";
const DEFAULT_ROUNDS: usize = 90;
/// Untimed frames for this long bring the GPU to its load clocks.
const WARMUP: std::time::Duration = std::time::Duration::from_millis(500);
/// How much the content varies from pixel to pixel; 0 compresses so well that every input fits the L2.
const ENV_NOISE: &str = "VSV_IMAGE_PLACEMENT_NOISE";
const PROBE_BYTES: u64 = 256 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// A set of targets, timed.
    Set(Memory),
    /// A buffer read through its address as [`PROBES`] says, timed; `mapped` in memory the host sees too.
    Buffer { mapped: bool },
    /// So many MiB of video memory, kept.
    Fill(u64),
    /// So many MiB of video memory, given back before the next step.
    Hole(u64),
    /// One frame on the newest set, before any later step.
    Use,
}

impl Step {
    fn parse(word: &str) -> Result<Self, String> {
        let mib = |raw: &str| raw.parse::<u64>().map(|n| n << 20).map_err(|e| format!("{ENV_PLAN} {word:?}: {e}"));
        match word.split_once(':') {
            Some(("fill", n)) => Ok(Self::Fill(mib(n)?)),
            Some(("hole", n)) => Ok(Self::Hole(mib(n)?)),
            None if word == "slab" => Ok(Self::Set(Memory::Slab)),
            None if word == "slab2m" => Ok(Self::Set(Memory::WholePages)),
            None if word == "own" => Ok(Self::Set(Memory::Own)),
            None if word == "dedicated" => Ok(Self::Set(Memory::Dedicated)),
            None if word == "slabp" => Ok(Self::Set(Memory::Probed)),
            None if word == "buffer" => Ok(Self::Buffer { mapped: false }),
            None if word == "rebar" => Ok(Self::Buffer { mapped: true }),
            None if word == "use" => Ok(Self::Use),
            _ => Err(format!("{ENV_PLAN}: no step {word:?}")),
        }
    }
}

enum Work {
    /// The targets, their descriptors, and the address of their memory where a buffer covers it.
    Set(Box<Targets>, vk::DescriptorSet, Option<u64>),
    Buffer(u64),
}

/// What follows the usual passes: each input of the lighting passes read alone, then the memory itself.
const READ_ALONE: [&str; 7] = ["Color0", "Color1", "Color2", "Color3", "Color4", "Color5", "Depth"];
const PROBES: [&str; 5] = ["InOrder", "Scattered", "Again32M", "Again48M", "Again64M"];
/// How often an `Again` probe reads its bytes: after the first time they come from the L2, as far as it holds them.
const AGAIN: usize = 4;

/// Records probe `at` of [`PROBES`] on the memory at `va`.
fn record_probe(d: &ash::Device, cmd: vk::CommandBuffer, probe: &Probe, va: u64, at: usize) {
    match at {
        0 | 1 => probe.record(d, cmd, va, PROBE_BYTES, at == 1),
        _ => (0..AGAIN).for_each(|_| probe.record(d, cmd, va, [32 << 20, 48 << 20, 64 << 20][at - 2], false)),
    }
}

struct Timed {
    name: String,
    work: Work,
    /// Milliseconds by pass, then round.
    ms: Vec<Vec<f64>>,
}

struct Bench<'a, 'd> {
    scope: Scope<'d>,
    fence: vk::Fence,
    stamps: vk::QueryPool,
    /// Milliseconds a timestamp tick.
    tick: f64,
    pipelines: &'a Pipelines,
    probe: &'a Probe,
    noise: f32,
}

impl Bench<'_, '_> {
    fn passes(work: &Work) -> Vec<String> {
        match work {
            Work::Set(_, _, memory) => {
                let usual = Pass::EVERY.iter().map(|p| format!("{p:?}"));
                let probes = if memory.is_some() { &PROBES[..] } else { &[] };
                usual.chain(READ_ALONE.iter().chain(probes).map(ToString::to_string)).collect()
            }
            Work::Buffer(_) => PROBES.map(String::from).to_vec(),
        }
    }

    /// One frame of every pass, in milliseconds; `tag` tiny dispatches in front name the set in a GPU trace.
    fn frame(&mut self, work: &mut Work, tag: usize) -> Result<Vec<f64>, String> {
        let count = Self::passes(work).len();
        let (d, stamps, pipelines, probe, noise) = (self.scope.d(), self.stamps, self.pipelines, self.probe, self.noise);
        self.scope.submit(self.fence, |cmd| {
            (0..tag).for_each(|_| probe.record(d, cmd, probe.own_address(), 8192, false));
            unsafe {
                d.cmd_reset_query_pool(cmd, stamps, 0, count as u32 + 1);
                d.cmd_write_timestamp2(cmd, ALL, stamps, 0);
            }
            for at in 0..count {
                match work {
                    Work::Set(targets, set, memory) => match (at.checked_sub(Pass::EVERY.len()), memory) {
                        (None, _) => pipelines.record(d, cmd, targets, *set, Pass::EVERY[at], noise),
                        (Some(i), Some(va)) if i >= READ_ALONE.len() => record_probe(d, cmd, probe, *va, i - READ_ALONE.len()),
                        (Some(i), _) => pipelines.read_one(d, cmd, targets, *set, i as u32),
                    },
                    Work::Buffer(va) => record_probe(d, cmd, probe, *va, at),
                }
                unsafe { d.cmd_write_timestamp2(cmd, ALL, stamps, at as u32 + 1) };
            }
            Ok(())
        })?;
        let mut ticks = vec![0u64; count + 1];
        unsafe { d.get_query_pool_results(stamps, 0, &mut ticks, vk::QueryResultFlags::TYPE_64) }.map_err(|e| format!("timestamps: {e:?}"))?;
        Ok(ticks.windows(2).map(|w| w[1].wrapping_sub(w[0]) as f64 * self.tick).collect())
    }

    fn allocate(&self, bytes: u64) -> Result<vk::DeviceMemory, String> {
        let index = self.scope.dev.memory_type(u32::MAX, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no video memory type")?;
        let info = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(index);
        unsafe { self.scope.d().allocate_memory(&info, None) }.map_err(|e| format!("allocate {bytes} bytes: {e:?}"))
    }

    fn newest_block(&self) -> Result<vk::DeviceMemory, String> {
        self.scope.owned.shared_memory.last().copied().ok_or_else(|| "no block made yet".into())
    }

    /// The address of a buffer over the first [`PROBE_BYTES`] of `memory`.
    fn cover(&mut self, memory: vk::DeviceMemory) -> Result<u64, String> {
        let d = self.scope.d();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let buffer = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(PROBE_BYTES).usage(usage), None) }.map_err(|e| format!("buffer: {e:?}"))?;
        // Listed without memory: the block it lies in is freed on its own.
        self.scope.owned.buffers.push(HostBuf { buffer, memory: vk::DeviceMemory::null(), ptr: std::ptr::null_mut(), va: 0, size: 0 });
        unsafe { d.bind_buffer_memory(buffer, memory, 0) }.map_err(|e| format!("bind buffer: {e:?}"))?;
        Ok(unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) })
    }

    fn build(&mut self, plan: &str) -> Result<Vec<Timed>, String> {
        let mut all: Vec<Timed> = Vec::new();
        for word in plan.split(',') {
            let work = match Step::parse(word)? {
                Step::Fill(bytes) => {
                    let memory = self.allocate(bytes)?;
                    self.scope.owned.shared_memory.push(memory);
                    continue;
                }
                Step::Hole(bytes) => {
                    let memory = self.allocate(bytes)?;
                    unsafe { self.scope.d().free_memory(memory, None) };
                    continue;
                }
                Step::Use => {
                    let newest = all.last_mut().ok_or("nothing made to use yet")?;
                    self.frame(&mut newest.work, 0)?;
                    continue;
                }
                Step::Buffer { mapped: true } => {
                    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
                    Work::Buffer(self.scope.buffer(PROBE_BYTES, usage)?.va)
                }
                Step::Buffer { mapped: false } => {
                    let mut address = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                    let index = self.scope.dev.memory_type(u32::MAX, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no video memory type")?;
                    let info = vk::MemoryAllocateInfo::default().allocation_size(PROBE_BYTES).memory_type_index(index).push_next(&mut address);
                    let memory = unsafe { self.scope.d().allocate_memory(&info, None) }.map_err(|e| format!("buffer memory: {e:?}"))?;
                    self.scope.owned.shared_memory.push(memory);
                    Work::Buffer(self.cover(memory)?)
                }
                Step::Set(memory) => {
                    let targets = Targets::new(&mut self.scope, Settings { memory, ..GAME })?;
                    let set = self.pipelines.bind_targets(&mut self.scope, &targets)?;
                    let covered = if memory == Memory::Probed { Some(self.cover(self.newest_block()?)?) } else { None };
                    Work::Set(Box::new(targets), set, covered)
                }
            };
            let ms = vec![Vec::new(); Self::passes(&work).len()];
            all.push(Timed { name: format!("{}:{word}", all.len()), work, ms });
        }
        if all.is_empty() {
            return Err(format!("{ENV_PLAN} {plan:?} times nothing"));
        }
        Ok(all)
    }
}

/// `0..n` in an order that changes with `round`.
pub(in super::super) fn shuffled(n: usize, round: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut x = (round + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for i in (1..n).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        order.swap(i, (x % (i as u64 + 1)) as usize);
    }
    order
}

fn median(ms: &[f64]) -> f64 {
    report::quantile(ms, 0.5)
}

fn print(all: &[Timed]) -> Vec<Value> {
    let mut rows = Vec::new();
    let mut shown: Vec<Vec<String>> = Vec::new();
    for t in all {
        let passes = Bench::passes(&t.work);
        if shown.contains(&passes) {
            continue;
        }
        let peers: Vec<&Timed> = all.iter().filter(|p| Bench::passes(&p.work) == passes).collect();
        println!("{:<13} us, the best peer | then each: % over it, first and last third of the rounds: {}", "pass", peers.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(" "));
        for (at, pass) in passes.iter().enumerate() {
            let best = peers.iter().map(|p| median(&p.ms[at])).fold(f64::INFINITY, f64::min);
            print!("{pass:<13} {:>7.1} |", best * 1e3);
            for p in &peers {
                let ms = &p.ms[at];
                let over = |part: &[f64]| 100.0 * (median(part) / best - 1.0);
                let third = ms.len().div_ceil(3);
                print!(" {:>4.0} ({:>3.0} {:>3.0})", over(ms), over(&ms[..third]), over(&ms[ms.len() - third..]));
                rows.push(json!({"pass": pass, "set": p.name, "p50_us": median(ms) * 1e3, "p25_us": report::quantile(ms, 0.25) * 1e3, "p75_us": report::quantile(ms, 0.75) * 1e3}));
            }
            println!();
        }
        shown.push(passes);
    }
    rows
}

pub fn run() {
    let plan = std::env::var(ENV_PLAN).unwrap_or_else(|_| DEFAULT_PLAN.into());
    let rounds = std::env::var(ENV_ROUNDS).map_or(DEFAULT_ROUNDS, |raw| raw.parse().unwrap_or_else(|e| panic!("{ENV_ROUNDS} {raw:?}: {e}")));
    assert!(rounds > 0, "{ENV_ROUNDS} is 0");
    let noise = std::env::var(ENV_NOISE).map_or(0.0, |raw| raw.parse().unwrap_or_else(|e| panic!("{ENV_NOISE} {raw:?}: {e}")));
    let dev = ReplayHost::open_rtx4090().unwrap_or_else(|e| panic!("{e}"));
    let rows = measure(&dev, &plan, rounds, noise).unwrap_or_else(|e| panic!("image placement {plan:?}: {e}"));
    if let Ok(path) = std::env::var(ENV_JSON) {
        let text = serde_json::to_string_pretty(&json!({"plan": plan, "rounds": rounds, "rows": rows})).expect("numbers and names");
        std::fs::write(&path, text).unwrap_or_else(|e| panic!("write {path}: {e}"));
    }
}

fn measure(dev: &TargetDevice, plan: &str, rounds: usize, noise: f32) -> Result<Vec<Value>, String> {
    let mut fixed = Scope::device_local(dev);
    let pipelines = Pipelines::new(&mut fixed)?;
    let probe = Probe::new(&mut fixed)?;
    let mut scope = Scope::device_local(dev);
    let fence = scope.fence()?;
    let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count((Pass::EVERY.len() + READ_ALONE.len() + PROBES.len()) as u32 + 1);
    let stamps = unsafe { scope.d().create_query_pool(&info, None) }.map_err(|e| format!("timestamps: {e:?}"))?;
    scope.owned.query_pools.push(stamps);
    let tick = f64::from(unsafe { dev.instance().get_physical_device_properties(dev.pd) }.limits.timestamp_period) * 1e-6;
    let mut bench = Bench { scope, fence, stamps, tick, pipelines: &pipelines, probe: &probe, noise };
    let started = std::time::Instant::now();
    let mut all = bench.build(plan)?;
    println!("plan {plan}, noise {noise}, {rounds} rounds; made in {:?}", started.elapsed());
    while started.elapsed() < WARMUP {
        for (i, timed) in all.iter_mut().enumerate() {
            bench.frame(&mut timed.work, i + 1)?;
        }
    }
    for round in 0..rounds {
        for i in shuffled(all.len(), round as u64) {
            let ms = bench.frame(&mut all[i].work, i + 1)?;
            all[i].ms.iter_mut().zip(ms).for_each(|(kept, ms)| kept.push(ms));
        }
    }
    println!("timed by {:?}", started.elapsed());
    Ok(print(&all))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shuffle_holds_every_index_once_and_changes_with_the_round() {
        let sorted = |mut v: Vec<usize>| {
            v.sort_unstable();
            v
        };
        assert!((0..50).all(|r| sorted(shuffled(7, r)) == (0..7).collect::<Vec<_>>()));
        assert!((1..50).any(|r| shuffled(7, r) != shuffled(7, 0)));
    }

    #[test]
    fn an_unknown_step_is_an_error() {
        assert_eq!(Step::parse("fill:3"), Ok(Step::Fill(3 << 20)));
        assert_eq!(Step::parse("slab2m"), Ok(Step::Set(Memory::WholePages)));
        assert!(Step::parse("slob").is_err() && Step::parse("fill:x").is_err());
    }
}
