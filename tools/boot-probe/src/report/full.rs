//! The memory of vesuvite's start in its full sizes, all of it alive at once, then freed and made again. Nothing is submitted.

mod mix;
pub mod work;

use std::ffi::c_void;
use std::time::Instant;

use ash::vk;

use super::{say, step};
use crate::answers::Answer;
use crate::cpu;
use crate::gpu::failed;
use crate::needs::Offers;
use crate::os;
use crate::ranges::{GIB, Kind, MIB, POOL_AT, POOL_LEN};
use crate::shared::RAM;
use crate::tries::{Device, usage};
use crate::verdict::{Outcome, Wish};
pub use mix::Mix;

/// What stays free on the card and of the PC's RAM beside a try.
const CARD_SPARE: u64 = 256 * MIB;
const RAM_SPARE: u64 = GIB;

/// How the title's addresses are had here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// The driver takes a wish, at this offset.
    Wished(u64, Wish),
    Low,
    /// None: the sizes are tried wherever the driver puts them.
    None,
}

impl Way {
    /// A yes at the addresses this way gives: the title's own, or those at K.
    pub fn yes(self, more: String) -> Answer {
        match self {
            Self::Wished(k, _) if k != 0 => Answer::AtK(k, more),
            _ => Answer::Yes(more),
        }
    }
}

/// How the CPU reaches a memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cpu {
    No,
    /// Where the driver maps it.
    Anywhere,
    /// At the title's address: a placed map, or RAM that is imported.
    Title,
}

/// One memory and the buffers in it.
#[derive(Clone, Debug)]
pub struct Part {
    at: u64,
    len: u64,
    kind: Kind,
    cpu: Cpu,
    buffers: Vec<(&'static str, u64, u64)>,
}

fn part(name: &'static str, at: u64, len: u64, kind: Kind, cpu: Cpu) -> Part {
    Part { at, len, kind, cpu, buffers: vec![(name, at, len)] }
}

/// A part that was made; gives everything back when dropped.
struct Block<'a> {
    device: &'a Device<'a>,
    buffers: Vec<vk::Buffer>,
    memory: vk::DeviceMemory,
    memory_type: u32,
    /// Mapped at the title's address, which is ours from then on.
    placed: Option<(u64, u64)>,
    /// Pages of ours that the memory was made of.
    pages: Option<(u64, u64)>,
    /// Where the CPU has the memory's first byte.
    cpu: Option<u64>,
}

impl Drop for Block<'_> {
    fn drop(&mut self) {
        let complain = |what: &str, result: Result<(), String>| {
            if let Err(why) = result {
                say(format!("    {what} not given back: {why}"));
            }
        };
        for &buffer in &self.buffers {
            unsafe { self.device.raw.destroy_buffer(buffer, None) };
        }
        if let Some((at, len)) = self.placed {
            complain("a placed map", self.device.unmap_keeping(self.memory));
            complain("addresses", cpu::free(at, len));
        }
        unsafe { self.device.raw.free_memory(self.memory, None) };
        // The driver's memory first, then the pages under it.
        if let Some((at, len)) = self.pages {
            complain("RAM", cpu::free(at, len));
        }
    }
}

/// Runs `allocate` so that its addresses start at `at`.
#[cfg(target_os = "linux")]
fn low<T>(at: u64, bytes: u64, allocate: impl FnOnce() -> T) -> T {
    crate::low::at(at, bytes, allocate).0
}

#[cfg(not(target_os = "linux"))]
fn low<T>(_: u64, _: u64, _: impl FnOnce() -> T) -> T {
    unreachable!("way L is found under Linux alone")
}

impl<'a> Block<'a> {
    /// Whether what the CPU writes needs no flush, and what it reads no invalidation.
    fn is_coherent(&self) -> bool {
        self.device.gpu.types()[self.memory_type as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT)
    }

    /// Makes `part`; `way` is `None` for a memory whose address nobody asks for, `usage` is its buffers'.
    fn make(device: &'a Device<'a>, part: &Part, way: Way, usage: vk::BufferUsageFlags) -> Result<Self, String> {
        let raw = &device.raw;
        let mut block = Self { device, buffers: Vec::new(), memory: vk::DeviceMemory::null(), memory_type: 0, placed: None, pages: None, cpu: None };
        let import = part.cpu == Cpu::Title && !device.maps_placed();
        let (k, wish) = match way {
            Way::Wished(k, wish) => (k, Some(wish)),
            Way::Low | Way::None => (0, None),
        };
        let replay = if wish.is_some() { vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY } else { vk::BufferCreateFlags::empty() };
        if import && let Some(why) = device.import_refusal(replay, usage) {
            return Err(why);
        }
        let mut types = u32::MAX;
        for &(name, at, len) in &part.buffers {
            let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(RAM);
            let mut ask = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(k + at);
            let mut info = vk::BufferCreateInfo::default().flags(replay).size(len).usage(usage);
            if matches!(wish, Some(Wish::Buffer | Wish::Both)) {
                info = info.push_next(&mut ask);
            }
            if import {
                info = info.push_next(&mut external);
            }
            let buffer = unsafe { raw.create_buffer(&info, None) }.map_err(failed("vkCreateBuffer"))?;
            block.buffers.push(buffer);
            let needs = unsafe { raw.get_buffer_memory_requirements(buffer) };
            if needs.size > part.len - (at - part.at) || !(at - part.at).is_multiple_of(needs.alignment.max(1)) {
                return Err(format!("{name}: the buffer wants {:#x} bytes on {:#x}", needs.size, needs.alignment));
            }
            types &= needs.memory_type_bits;
        }
        let mut pages = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(RAM).host_pointer(part.at as *mut c_void);
        if import {
            cpu::commit(part.at, part.len).map_err(|why| format!("no RAM at the title's address: {why}"))?;
            block.pages = Some((part.at, part.len));
            types &= device.pointer_types(part.at)?;
        }
        let kind = if import { Kind::Ram } else { part.kind };
        block.memory_type = device.memory_type(types, kind).ok_or_else(|| format!("no memory type fits ({types:#x})"))?;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        if wish.is_some() {
            flags.flags |= vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY;
        }
        let mut ask = vk::MemoryOpaqueCaptureAddressAllocateInfo::default().opaque_capture_address(k + part.at);
        let mut info = vk::MemoryAllocateInfo::default().allocation_size(part.len).memory_type_index(block.memory_type).push_next(&mut flags);
        if import {
            info = info.push_next(&mut pages);
        } else if matches!(wish, Some(Wish::Memory | Wish::Both)) {
            info = info.push_next(&mut ask);
        }
        let allocate = || unsafe { raw.allocate_memory(&info, None) };
        let memory = if way == Way::Low { low(part.at, part.len, allocate) } else { allocate() };
        block.memory = memory.map_err(failed("vkAllocateMemory"))?;
        for (&buffer, &(_, at, _)) in block.buffers.iter().zip(&part.buffers) {
            unsafe { raw.bind_buffer_memory(buffer, block.memory, at - part.at) }.map_err(failed("vkBindBufferMemory"))?;
        }
        let first = match part.cpu {
            Cpu::No => return Ok(block),
            Cpu::Anywhere => unsafe { raw.map_memory(block.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.map_err(failed("vkMapMemory"))? as u64,
            Cpu::Title => {
                if !import {
                    device.map_over(block.memory, part.at, part.len)?;
                    block.placed = Some((part.at, part.len));
                }
                part.at
            }
        };
        block.cpu = Some(first);
        // SAFETY: `part.len` bytes from `first` on are this block's, and nobody else has them.
        if unsafe { ends_hold(first, part.len) } { Ok(block) } else { Err("the CPU reads other bytes than it wrote".into()) }
    }
}

/// Whether the first and the last word keep what is written to them.
///
/// # Safety
/// `len` bytes from `at` on are mapped for reading and writing, and nobody else uses them.
unsafe fn ends_hold(at: u64, len: u64) -> bool {
    [at, at + len - 8].into_iter().all(|word| unsafe {
        (word as *mut u64).write_volatile(!word);
        (word as *const u64).read_volatile() == !word
    })
}

/// How a buffer's address is judged.
fn judged(way: Way, asked: u64, given: u64) -> (bool, String) {
    match way {
        Way::None => (true, format!("made, lies at {given:#x}")),
        _ => (given == asked, Outcome::At(given).words(asked)),
    }
}

/// A memory to make: the way its address is asked for, and what its buffers are for.
type Item = (Part, Way, vk::BufferUsageFlags);

/// The alias pool as the engine makes it: sparse buffers of 12 GiB, none with memory.
struct Pool<'a> {
    device: &'a Device<'a>,
    buffers: Vec<vk::Buffer>,
}

impl Drop for Pool<'_> {
    fn drop(&mut self) {
        for &buffer in &self.buffers {
            unsafe { self.device.raw.destroy_buffer(buffer, None) };
        }
    }
}

impl<'a> Pool<'a> {
    /// The pool, and whether it lies where asked. The two behind it are for elements of 12 bytes, at the driver's own addresses.
    fn make(device: &'a Device<'a>, way: Way, quiet: bool) -> (Self, bool) {
        use vk::BufferCreateFlags as F;
        let mut pool = Self { device, buffers: Vec::new() };
        let mut good = true;
        let k = if let Way::Wished(k, _) = way { k } else { 0 };
        for (n, name) in ["alias pool", "alias pool, second grid", "alias pool, third grid"].into_iter().enumerate() {
            step(&format!("{name}, a sparse buffer of 12 GiB without memory"));
            let len = POOL_LEN - n as u64 * (64 << 10);
            let way = if n == 0 { way } else { Way::None };
            let mut ask = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(k + POOL_AT);
            let mut flags = F::SPARSE_BINDING | F::SPARSE_RESIDENCY | F::SPARSE_ALIASED;
            let mut info = vk::BufferCreateInfo::default().size(len).usage(usage());
            if way != Way::None {
                flags |= F::DEVICE_ADDRESS_CAPTURE_REPLAY;
                info = info.push_next(&mut ask);
            }
            let (yes, words) = match unsafe { device.raw.create_buffer(&info.flags(flags), None) } {
                Ok(buffer) => {
                    pool.buffers.push(buffer);
                    judged(way, k + POOL_AT, device.address(buffer))
                }
                Err(error) => (false, format!("NO, {}", failed("vkCreateBuffer")(error))),
            };
            good &= yes;
            if !quiet || !yes {
                let asked = if way == Way::None { String::new() } else { format!(" at {:#x}", k + POOL_AT) };
                say(format!("    {name}: 12 GiB of addresses{asked} [sparse, no memory]: {words}"));
            }
        }
        (pool, good)
    }
}

struct Round<'a> {
    /// Kept until the round is over: all of it lives at once.
    blocks: Vec<Block<'a>>,
    good: usize,
    bytes: u64,
}

/// Makes every part; says each, or with `quiet` only what fails.
fn round<'a>(device: &'a Device<'a>, all: &[Item], quiet: bool) -> Round<'a> {
    let mut round = Round { blocks: Vec::new(), good: 0, bytes: 0 };
    for (part, way, usage) in all {
        let (name, ..) = part.buffers[0];
        step(&format!("{}{name}, {} MiB at {:#x}, beside {} MiB", if quiet { "again: " } else { "" }, part.len >> 20, part.at, round.bytes >> 20));
        let k = if let Way::Wished(k, _) = way { *k } else { 0 };
        let block = match Block::make(device, part, *way, *usage) {
            Ok(block) => block,
            Err(why) => {
                say(format!("    {name}: {} MiB at {:#x}: NO, {why}", part.len >> 20, k + part.at));
                continue;
            }
        };
        let place = format!("type {}, {}{}", block.memory_type, device.place(block.memory_type), if block.pages.is_some() { ", imported" } else { "" });
        if part.buffers.len() > 1 && !quiet {
            say(format!("    one memory of {} MiB from {:#x} for the next {}:", part.len >> 20, k + part.at, part.buffers.len()));
        }
        let mut met = true;
        for (&buffer, &(name, at, len)) in block.buffers.iter().zip(&part.buffers) {
            let (yes, words) = judged(*way, k + at, device.address(buffer));
            met &= yes;
            if !quiet || !yes {
                let asked = if *way == Way::None { String::new() } else { format!(" at {:#x}", k + at) };
                say(format!("    {name}: {} MiB{asked} [{place}]: {words}", len >> 20));
            }
        }
        round.good += usize::from(met);
        round.bytes += part.len;
        round.blocks.push(block);
    }
    round
}

/// Bytes that `all` takes of each heap and of the PC's RAM.
fn needs(device: &Device<'_>, all: &[Item]) -> Result<(Vec<u64>, u64), String> {
    let gpu = device.gpu;
    let mut heaps = vec![0; gpu.heaps().len()];
    let mut ram = 0;
    // Card and CPU share their memory: all of it is RAM.
    let one = matches!(gpu.props.device_type, vk::PhysicalDeviceType::INTEGRATED_GPU | vk::PhysicalDeviceType::CPU);
    for (part, _, usage) in all {
        let import = part.cpu == Cpu::Title && !device.maps_placed();
        let kind = if import { Kind::Ram } else { part.kind };
        let memory_type = device.type_for(*usage, kind)?;
        let heap = gpu.types()[memory_type as usize].heap_index as usize;
        heaps[heap] += part.len;
        if one || import || !gpu.heaps()[heap].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            ram += part.len;
        }
    }
    Ok((heaps, ram))
}

/// The first need that does not fit in what is free with `spare` beside it, in words.
fn short(wants: &[(String, u64, u64, u64)]) -> Option<String> {
    let (name, needs, free, spare) = wants.iter().find(|&&(_, needs, free, spare)| needs != 0 && needs + spare > free)?;
    Some(format!("{name}: {} MiB needed and {} MiB to stay free, {} MiB are free", needs >> 20, spare >> 20, free >> 20))
}

/// Why `all` does not fit; what it needs and what is free is said either way.
fn no_room(device: &Device<'_>, all: &[Item]) -> Option<String> {
    let (heaps, ram) = match needs(device, all) {
        Ok(needs) => needs,
        Err(why) => return Some(why),
    };
    let free_ram = match os::free_ram() {
        Ok(free) => free,
        Err(why) => return Some(format!("free RAM is not known: {why}")),
    };
    let gpu = device.gpu;
    let mut wants: Vec<_> = heaps.iter().zip(gpu.free()).enumerate().map(|(i, (&needs, free))| {
        let card = gpu.heaps()[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        (format!("heap {i} ({})", if card { "card" } else { "RAM" }), needs, free, CARD_SPARE)
    }).collect();
    wants.push(("RAM of the PC".into(), ram, free_ram, RAM_SPARE));
    let words: Vec<_> = wants.iter().filter(|w| w.1 != 0).map(|(name, needs, free, _)| format!("{name} {} of {} MiB free", needs >> 20, free >> 20)).collect();
    let told = if gpu.says_free() { "" } else { " (the driver does not say what is free: whole sizes)" };
    say(format!("  needs {}{told}", words.join(", ")));
    short(&wants)
}

/// Why nothing the CPU writes can lie at the title's address, in card memory or in RAM.
fn no_cpu_side(device: &Device<'_>) -> Option<&'static str> {
    (!device.maps_placed() && device.host_memory.is_none()).then_some("neither placed maps nor imports of RAM (VK_EXT_map_memory_placed, VK_EXT_external_memory_host)")
}

/// Mix 1 in the form this device gets, and why if it is the small one.
pub fn start_mix(device: &Device<'_>, way: Way) -> Mix {
    let why = mix::small_way(device.gpu, way);
    match &why {
        Some(why) => say(format!("vesuvite's start here: the way of a small card, six areas of 16 MiB and a shared alias pool ({why})")),
        None => say("vesuvite's start here: the big way, ten areas of 64 MiB and the alias pool in one buffer"),
    }
    Mix::Start { small: why.is_some() }
}

/// The memory of `mix` by `way`, all alive at once, twice.
pub fn all_at_once(device: &Device<'_>, offers: &Offers, way: Way, mix: Mix) -> Answer {
    let by = match way {
        Way::Wished(k, wish) => format!("at K = {k:#x}, {}", wish.words()),
        Way::Low => "by way L".into(),
        Way::None => "with no address asked for, as none can be had".into(),
    };
    say(format!("{}, full sizes, all alive at once, {by}:", mix.name()));
    if let Some(why) = no_cpu_side(device) {
        say(format!("  not tried: {why}"));
        return Answer::No(why.into());
    }
    // Two memories where the wish stands on the buffer, as vesuvite has it today; else one.
    let one_heap = !matches!(way, Way::None | Way::Wished(0, Wish::Buffer));
    let mut all: Vec<Item> = mix.parts(one_heap).into_iter().map(|part| (part, way, usage())).collect();
    if device.gpu.mapped_card_type().is_some() {
        all.extend(mix.blocks().into_iter().map(|part| (part, Way::None, usage())));
    } else if !mix.blocks().is_empty() {
        say("  mapped blocks: not tried, vesuvite has them in RAM without Resizable BAR");
    }
    let mut left_out = "";
    match device.set_bytes() {
        _ if offers.plain => say("  set of all views: not tried, vesuvite has a plain set here, which the driver places"),
        None => {
            left_out = "; the set of all views not, there are no descriptor buffers";
            say("  set of all views: not tried, no descriptor buffers");
        }
        Some(Err(why)) => {
            left_out = "; the set of all views not, it has no layout";
            say(format!("  set of all views: not tried, {why}"));
        }
        Some(Ok((bytes, _))) => {
            use vk::BufferUsageFlags as U;
            let usage = U::RESOURCE_DESCRIPTOR_BUFFER_EXT | U::SAMPLER_DESCRIPTOR_BUFFER_EXT | U::SHADER_DEVICE_ADDRESS | U::TRANSFER_SRC | U::TRANSFER_DST;
            all.push((part("set of all views", 0, bytes.next_multiple_of(MIB), Kind::CardMapped, Cpu::Anywhere), Way::None, usage));
        }
    }
    if let Some(why) = no_room(device, &all) {
        say(format!("  not tried: {why}"));
        return Answer::NotTried(why);
    }
    say(format!("  what the CPU writes at the title's addresses is {}", if device.maps_placed() { "a placed map" } else { "RAM, imported: placed maps are missing" }));
    let mut met = [false; 2];
    let mut bytes = 0;
    for (n, met) in met.iter_mut().enumerate() {
        let began = Instant::now();
        let made = round(device, &all, n == 1);
        let pool = mix.has_pool().then(|| Pool::make(device, way, n == 1));
        (*met, bytes) = (made.good == all.len() && pool.as_ref().is_none_or(|(_, good)| *good), made.bytes);
        let took = began.elapsed().as_millis();
        let words = match (n, way) {
            (0, _) => "made",
            (_, Way::None) => "freed and made again",
            _ => "freed and made again at the same addresses",
        };
        let pool_words = pool.as_ref().map_or("", |(_, good)| if *good { " and the alias pool" } else { ", the alias pool NOT" });
        say(format!("  {words}: {} of {} memories good{pool_words}, {} MiB at once, in {took} ms", made.good, all.len(), bytes >> 20));
        step("freeing the full sizes");
        drop(pool);
        drop(made.blocks);
    }
    let mib = format!("{} MiB at once", bytes >> 20);
    match (met, way) {
        ([true, true], Way::None) => Answer::NotTried(format!("{mib}, twice, but at no address asked for{left_out}")),
        ([true, true], _) if left_out.is_empty() => way.yes(format!("{mib}, twice")),
        ([true, true], _) => Answer::NotTried(format!("{mib}, twice{left_out}")),
        ([true, false], _) => Answer::No("the first time, but not again after freeing".into()),
        _ => Answer::No("see the lines with NO above".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn another_address_is_a_no_unless_none_was_asked_for() {
        assert!(judged(Way::Low, 8, 8).0 && !judged(Way::Low, 8, 9).0 && !judged(Way::Wished(0, Wish::Buffer), 8, 0).0);
        assert!(judged(Way::None, 8, 9).0);
        assert_eq!(Way::Wished(1 << 40, Wish::Memory).yes("x".into()), Answer::AtK(1 << 40, "x".into()));
        assert!([Way::Low, Way::Wished(0, Wish::Buffer)].iter().all(|way| way.yes("x".into()).is_yes()));
    }

    #[test]
    fn what_does_not_fit_is_said_with_its_numbers() {
        let want = |name: &str, needs: u64, free: u64| (name.to_owned(), needs * MIB, free * MIB, 256 * MIB);
        assert_eq!(short(&[want("a", 2018, 2274), want("b", 0, 10)]), None, "just enough, and a heap nothing goes to");
        assert_eq!(short(&[want("a", 1, 999), want("b", 2018, 2273)]).unwrap(), "b: 2018 MiB needed and 256 MiB to stay free, 2273 MiB are free");
    }

    /// llvmpipe has no placed maps, so all that the CPU writes is imported, twice, and nothing may be left behind; a wish it ignores is no yes.
    #[test]
    #[ignore = "needs llvmpipe alone: VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json"]
    fn the_full_sizes_live_at_once_and_go() {
        let _alone = cpu::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = crate::gpu::Gpu::open(0).ok().expect("a device");
        assert!(gpu.name().starts_with("llvmpipe"), "not on {}", gpu.name());
        let offers = crate::needs::offers(&gpu);
        let device = Device::open(&gpu, &offers).unwrap();
        let start = start_mix(&device, Way::None);
        assert_eq!(start, Mix::Start { small: true }, "its buffers end at 4 GiB, as RADV's");
        for mix in [start, Mix::Stress] {
            let sizes = all_at_once(&device, &offers, Way::None, mix);
            assert!(matches!(&sizes, Answer::NotTried(why) if why.contains("twice")), "{sizes:?}");
            for part in mix.parts(false).iter().filter(|p| p.cpu == Cpu::Title) {
                cpu::keep(part.at, part.len).unwrap();
                cpu::free(part.at, part.len).unwrap();
            }
        }
        assert!(matches!(all_at_once(&device, &offers, Way::Wished(0, Wish::Buffer), start), Answer::No(_)));
    }

    /// A device with neither extension, as a stranger's may be: the driver is never asked for what it does not know, and nothing stays behind.
    #[test]
    #[ignore = "needs llvmpipe alone: VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json"]
    fn without_placed_maps_and_imports_nothing_is_made() {
        let _alone = cpu::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let gpu = crate::gpu::Gpu::open(0).ok().expect("a device");
        assert!(gpu.name().starts_with("llvmpipe"), "not on {}", gpu.name());
        let offers = Offers { host_memory: false, ..crate::needs::offers(&gpu) };
        let device = Device::open(&gpu, &offers).unwrap();
        assert!(!device.maps_placed() && device.host_memory.is_none());
        for mix in [Mix::Start { small: true }, Mix::Stress] {
            assert!(matches!(all_at_once(&device, &offers, Way::None, mix), Answer::No(why) if why.starts_with("neither")));
        }
        let hands = work::Hands { wait: &|_, _| unreachable!("nothing is submitted"), between: &|_, _| unreachable!("nothing is written"), silent: &|_| unreachable!() };
        assert!(matches!(work::on_card(&device, Way::None, &hands), Answer::NotTried(why) if why.starts_with("neither")));
        // The guard of the memory itself, whoever asks.
        for part in Mix::Stress.parts(false).iter().filter(|p| p.cpu == Cpu::Title) {
            let why = Block::make(&device, part, Way::None, usage()).err().expect("no import");
            assert_eq!(why, "VK_EXT_external_memory_host is missing", "before vkCreateBuffer, not behind it");
            cpu::keep(part.at, part.len).unwrap();
            cpu::free(part.at, part.len).unwrap();
        }
    }
}
