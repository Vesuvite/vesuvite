//! What is said of one device, in the process of its own that a driver may take down.

mod full;

use std::io::Write;

use ash::vk;

use crate::answers::{Answer, Answers};
use crate::gpu::{Gpu, NoGpu};
use crate::needs::{self, Item};
use crate::ranges::{AREAS_AT, CPU_RANGES, GIB, Kind, LISTS_AT, POOL_AT, POOL_LEN, RANGES};
use crate::shared::Came;
use crate::tries::Device;
use crate::verdict::{self, Outcome, Wish};
use crate::words::Words;
use crate::{NO_DRIVER, OTHER_NAME, PAST, STEP, cpu, extras};

/// How the steps begin in which the card has work.
pub const SUBMISSION: &str = "submission ";

fn say(line: impl AsRef<str>) {
    println!("{}", line.as_ref());
    flush();
}

/// Tells the parent what is tried next, so that it can name it if the driver ends this process.
fn step(what: &str) {
    println!("{STEP}{what}");
    flush();
}

fn flush() {
    std::io::stdout().flush().expect("the parent reads on");
}

/// `words` behind `head`, in lines of a readable width.
fn list(head: &str, words: &[String]) {
    if words.is_empty() {
        return say(format!("{head}: none"));
    }
    let mut line = format!("{head}:");
    for (i, word) in words.iter().enumerate() {
        if line.len() + word.len() > 110 {
            say(&line);
            line = "   ".into();
        }
        line += &format!(" {word}{}", if i + 1 < words.len() { "," } else { "" });
    }
    say(line);
}

fn there_and_missing(head: &str, items: &[Item]) {
    let of = |there| items.iter().filter(|i| i.there == there).map(|i| i.what.clone()).collect::<Vec<_>>();
    list(&format!("{head}, there"), &of(true));
    list(&format!("{head}, MISSING"), &of(false));
}

fn gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / GIB as f64)
}

/// The report of device `index`; the exit code of its process.
pub fn device(index: usize, words: &Words) -> i32 {
    step("keeping the title's CPU addresses");
    let mut held = cpu::Held::take();
    step("opening the driver");
    let gpu = match Gpu::open(index) {
        Ok(gpu) => gpu,
        Err(NoGpu::Past) => return PAST,
        Err(NoGpu::Failed(why)) => {
            say(format!("No device could be opened: {why}"));
            return NO_DRIVER;
        }
    };
    if !words.wants(&gpu.name()) {
        return OTHER_NAME;
    }
    describe(index, &gpu);
    say(format!("CPU addresses of the title in this process, before its driver, and held since: {}", if held.failed.is_empty() { "yes, all 8 ranges" } else { "NOT all" }));
    for line in &held.failed {
        say(format!("  {line}"));
    }
    step("reading what the driver offers");
    let mut offers = needs::offers(&gpu);
    step("creating the device");
    let device = match Device::open(&gpu, &offers) {
        Ok(device) => device,
        Err(why) => {
            demanded(&offers);
            optional(&gpu);
            say(format!("The driver makes no device: {why}"));
            finish(&Answers { demands: demands(&offers), work: words.work.then(|| Answer::NotTried("no device".into())), ..Answers::open("no device", cpu_answer(&mut held)) });
            return 0;
        }
    };
    step("measuring the set of all views");
    match device.set_bytes() {
        None => {}
        Some(Err(why)) => offers.set.push(Item { what: format!("layout of the set of all views, {why}"), there: false }),
        Some(Ok((bytes, takes))) => offers.set.push(Item { what: format!("{} MiB of descriptors in one set (the driver takes {} MiB)", bytes >> 20, takes >> 20), there: bytes <= takes }),
    }
    demanded(&offers);
    optional(&gpu);
    let answers = tries(&device, &offers, cpu_answer(&mut held), words.work);
    finish(&answers);
    0
}

fn describe(index: usize, gpu: &Gpu) {
    let api = gpu.props.api_version;
    say(format!("--- Device {}: {} ---", index + 1, gpu.name()));
    say(format!("Vendor {:#06x}, device {:#06x}, {:?}, Vulkan {}.{}.{}", gpu.props.vendor_id, gpu.props.device_id, gpu.props.device_type, vk::api_version_major(api), vk::api_version_minor(api), vk::api_version_patch(api)));
    say(format!("Driver: {}", gpu.driver().1));
    let mut mapped = 0;
    for (i, heap) in gpu.heaps().iter().enumerate() {
        let card = heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let visible = gpu.types().iter().any(|t| t.heap_index as usize == i && t.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE));
        say(format!("Memory heap {i}: {}, {}{}", gib(heap.size), if card { "card" } else { "RAM" }, if visible { ", CPU-visible" } else { "" }));
        if card && visible {
            mapped = mapped.max(heap.size);
        }
    }
    let whole = gpu.mapped_card_type().is_some();
    say(format!("Card memory CPU-visible: {}", if whole { format!("yes, {}", gib(mapped)) } else if mapped > 0 { format!("only {} (Resizable BAR is off?)", gib(mapped)) } else { "no".into() }));
}

fn optional(gpu: &Gpu) {
    there_and_missing("Used where it is there: extensions (VK_...)", &extras::extensions(gpu));
    let features = extras::features(gpu);
    list(&format!("Used where it is there: features, {} of {} there, MISSING", features.iter().filter(|f| f.there).count(), features.len()), &features.iter().filter(|f| !f.there).map(|f| f.what.clone()).collect::<Vec<_>>());
    let largest = gpu.limits::<vk::PhysicalDeviceMaintenance4Properties>().max_buffer_size;
    let one = gpu.limits::<vk::PhysicalDeviceMaintenance3Properties>().max_memory_allocation_size;
    say(format!("maxBufferSize {largest:#x} ({}): {} for the alias pool's one buffer of {}", gib(largest), if largest >= POOL_LEN { "enough" } else { "TOO SMALL" }, gib(POOL_LEN)));
    say(format!("maxMemoryAllocationSize {}, sparse address space {}, storage buffer range {}", gib(one), gib(gpu.props.limits.sparse_address_space_size), gib(gpu.props.limits.max_storage_buffer_range.into())));
    if gpu.has(vk::EXT_DESCRIPTOR_BUFFER_NAME) {
        let p: vk::PhysicalDeviceDescriptorBufferPropertiesEXT = gpu.limits();
        say(format!(
            "Descriptor buffers: {} bound at once ({} views, {} samplers), offsets on {}, range {} MiB views, {} MiB samplers, address space {} MiB",
            p.max_descriptor_buffer_bindings, p.max_resource_descriptor_buffer_bindings, p.max_sampler_descriptor_buffer_bindings, p.descriptor_buffer_offset_alignment,
            p.max_resource_descriptor_buffer_range >> 20, p.max_sampler_descriptor_buffer_range >> 20, p.descriptor_buffer_address_space_size >> 20
        ));
    }
}

fn demanded(offers: &needs::Offers) {
    let replay = Item { what: "bufferDeviceAddressCaptureReplay".into(), there: offers.capture_replay };
    there_and_missing("Needed for the title's addresses", &[vec![replay], offers.placed.clone()].concat());
    there_and_missing("Demanded by vesuvite's start", &offers.demands);
    there_and_missing(&format!("Demanded of the set of all views ({})", offers.form), &offers.set);
}

fn demands(offers: &needs::Offers) -> Answer {
    let all: Vec<_> = offers.demands.iter().chain(&offers.set).collect();
    let missing: Vec<_> = all.iter().filter(|i| !i.there).map(|i| i.what.as_str()).collect();
    if missing.is_empty() { Answer::Yes(format!("{} of {}", all.len(), all.len())) } else { Answer::No(format!("missing {} of {}: {}", missing.len(), all.len(), missing.join("; "))) }
}

/// Whether vesuvite has the title's CPU addresses: it takes them before the driver, so what is free behind it is told and decides nothing.
fn cpu_answer(held: &mut cpu::Held) -> Answer {
    // The heap and 4 to 8 GiB, which no try needs, stay held as in vesuvite; the windows are what the tries map.
    held.give_back(64 * GIB);
    let windows = cpu::failures().into_iter().filter(|line| !line.starts_with(CPU_RANGES[0].0) && !line.starts_with(CPU_RANGES[1].0)).collect::<Vec<_>>();
    say(format!("CPU addresses from 64 GiB up, given back with the driver loaded and asked for again: {}", if windows.is_empty() { "yes" } else { "NOT all (for information, vesuvite holds them)" }));
    for line in &windows {
        say(format!("  {line}"));
    }
    if held.failed.is_empty() { Answer::Yes("kept before the driver was loaded, and held".into()) } else { Answer::No(format!("{} of {} ranges, before the driver was loaded", held.failed.len(), CPU_RANGES.len())) }
}

fn finish(answers: &Answers) {
    say("Answers:");
    for line in answers.lines() {
        say(format!("  {line}"));
    }
}

/// Every range at the offset `k`, said as it is tried.
fn at_offset(device: &Device<'_>, k: u64) -> Option<Wish> {
    let mut last = None;
    verdict::at_k(k, |range, asked, wish| {
        if last != Some(wish) {
            say(format!("  {}:", wish.words()));
            last = Some(wish);
        }
        step(&format!("{} at {asked:#x}, {}", range.name, wish.words()));
        let (outcome, place) = device.ask(range, asked, wish);
        say(format!("    {asked:#x} {} [{place}]: {}", range.name, outcome.words(asked)));
        outcome
    })
}

fn sparse_at(device: &Device<'_>, k: u64) -> Outcome {
    let asked = k + POOL_AT;
    step(&format!("a sparse buffer at {asked:#x}"));
    let outcome = device.ask_sparse(k);
    let off = match outcome {
        Outcome::At(at) if at != asked && at != 0 => format!(" (asked + {:#x})", at.wrapping_sub(asked)),
        _ => String::new(),
    };
    say(format!("  sparse buffer without memory, wish on the buffer:\n    {asked:#x} alias pool: {}{off}", outcome.words(asked)));
    outcome
}

fn tries(device: &Device<'_>, offers: &needs::Offers, cpu: Answer, work: bool) -> Answers {
    let mut answers = Answers { demands: demands(offers), work: work.then(|| Answer::NotTried("bufferDeviceAddress is missing".into())), ..Answers::open("bufferDeviceAddress is missing", cpu) };
    let mut replayable = None;
    if offers.addresses {
        for (kind, words) in [(Kind::Card, "card memory"), (Kind::Ram, "RAM")] {
            for replay in [false, true].into_iter().filter(|&replay| !replay || device.may_ask()) {
                step(&format!("a buffer in {words} with no wish"));
                let own = device.own_address(kind, replay);
                let more = if replay { ", replayable" } else { "" };
                say(format!("Driver's own address, {words}{more}: {}", own.as_ref().map_or_else(Clone::clone, |at| format!("{at:#x}"))));
                if replay && kind == Kind::Card {
                    replayable = own.ok();
                }
            }
        }
    }
    if device.may_ask() {
        addresses(device, offers, replayable, &mut answers);
    } else {
        let no = || Answer::No("no address can be asked for: bufferDeviceAddressCaptureReplay is missing".into());
        (answers.own, answers.offset, answers.sparse) = (no(), no(), no());
        say("Addresses asked for: not tried, bufferDeviceAddressCaptureReplay is missing");
    }
    answers.placed = placed(device, offers, answers.found);
    if offers.addresses {
        answers.low = low(device);
        answers.shared = shared(device, offers);
        let way = match answers.found {
            Some((0, wish, _)) => full::Way::Wished(0, wish),
            _ if answers.low.is_yes() => full::Way::Low,
            Some((k, wish, _)) => full::Way::Wished(k, wish),
            None => full::Way::None,
        };
        let start = full::start_mix(device, way);
        answers.full = full::all_at_once(device, offers, way, start);
        answers.stress = full::all_at_once(device, offers, way, full::Mix::Stress);
        if work {
            let silent = |why: &str| {
                say(format!("  STOPPED: {why}. Nothing more is submitted, and this test ends with the work left as it is."));
                finish(&Answers { work: Some(Answer::No(why.into())), ..answers.clone() });
            };
            let hands = full::work::Hands { wait: &full::work::wait, between: &|_, _| (), silent: &silent };
            answers.work = Some(full::work::on_card(device, way, &hands));
        }
    }
    answers
}

fn addresses(device: &Device<'_>, offers: &needs::Offers, own: Option<u64>, answers: &mut Answers) {
    say("Asked for at the title's own addresses (K = 0), 2 MiB each:");
    let mut found = at_offset(device, 0).map(|wish| (0, wish, true));
    let mut sparse = offers.sparse.then(|| sparse_at(device, 0));
    if let Some((_, wish, _)) = found {
        answers.own = Answer::Yes(wish.words().into());
        answers.offset = Answer::NotTried("not needed".into());
    } else {
        answers.own = Answer::No("see the addresses above".into());
        for (k, by_rule) in verdict::further(own) {
            say(format!("Asked for at an offset K = {k:#x} ({}):", if by_rule { "by vesuvite's rule" } else { "a trial, not by vesuvite's rule" }));
            let wish = at_offset(device, k);
            let at_k = offers.sparse.then(|| sparse_at(device, k));
            if let Some(wish) = wish {
                (found, sparse) = (Some((k, wish, by_rule)), at_k);
                break;
            }
        }
        answers.offset = match found {
            Some((k, wish, by_rule)) => Answer::Yes(format!("K = {k:#x}, {}{}", wish.words(), if by_rule { "" } else { ", not by vesuvite's rule" })),
            None => Answer::No("none of the offsets tried".into()),
        };
    }
    answers.found = found;
    let k = found.map_or(0, |(k, ..)| k);
    answers.sparse = match sparse {
        None => Answer::NotTried("sparse buffers are missing".into()),
        Some(outcome) if outcome.is_at(k + POOL_AT) => Answer::Yes(format!("K = {k:#x}; no memory bound{}", if offers.holds_pool { "" } else { "; but maxBufferSize is below the 12 GiB vesuvite makes" })),
        Some(outcome) => Answer::No(format!("K = {k:#x}: {}", outcome.words(k + POOL_AT).trim_start_matches("NO, "))),
    };
}

fn placed(device: &Device<'_>, offers: &needs::Offers, found: Option<(u64, Wish, bool)>) -> Answer {
    let missing: Vec<_> = offers.placed.iter().filter(|i| !i.there).map(|i| i.what.as_str()).collect();
    if !missing.is_empty() {
        say(format!("Memory mapped at a chosen CPU address: not tried, missing {}", missing.join(", ")));
        return Answer::No(format!("missing {}", missing.join(", ")));
    }
    say("Memory mapped at a chosen CPU address:");
    let mut failed = 0;
    for (name, at) in [("list memory", LISTS_AT), ("buffer areas", AREAS_AT)] {
        let kind = RANGES.iter().find(|r| r.at == at).expect("one of the ranges").kind;
        step(&format!("mapping {name} at {at:#x}"));
        let result = device.placed(at, kind, found.map(|(k, wish, _)| (k + at, wish)));
        failed += usize::from(result.is_err());
        say(format!("  {at:#x} {name}: {}", result.unwrap_or_else(|why| format!("NO, {why}"))));
    }
    if failed == 0 { Answer::Yes("both tries".into()) } else { Answer::No(format!("{failed} of 2 tries failed")) }
}

/// Way L: the ranges that have memory, each twice, so that the second shows that the first gave its address back.
#[cfg(target_os = "linux")]
fn low(device: &Device<'_>) -> Answer {
    use crate::low;
    use crate::tries::How;
    let calls = low::calls();
    say(format!("Way L: the driver called our amdgpu_va_range_alloc {calls} times so far"));
    if calls == 0 {
        return Answer::NotTried("the driver does not ask our function".into());
    }
    say(format!("  handed on to libdrm's, found by {}; not found for {} calls", low::found_by(), low::lost()));
    let needed: Vec<_> = RANGES.iter().filter(|r| r.memory).collect();
    let mut good = 0;
    for range in &needed {
        let mut rounds = [false; 2];
        for (round, met) in rounds.iter_mut().enumerate() {
            step(&format!("way L, {} at {:#x}", range.name, range.at));
            let before = low::calls();
            let mut taken = None;
            let made = device.make_by(range.kind, How::Plain, |bytes, allocate| {
                let (memory, was) = low::at(range.at, bytes, allocate);
                taken = was;
                memory
            });
            let libdrm = match taken {
                None => "NOT ASKED for this memory".to_owned(),
                Some(t) if t.error != 0 => format!("REFUSED it (error {})", t.error),
                Some(t) => format!("gave {:#x}{}", t.at, t.lowered.map_or(String::new(), |was| format!(", alignment lowered from {was:#x}"))),
            };
            let (outcome, place) = match &made {
                Ok(made) => (Outcome::At(made.at), made.place),
                Err(why) => (Outcome::Refused(why.clone()), "none"),
            };
            *met = outcome.is_at(range.at);
            say(format!("    {:#x} {} [{place}]{}: libdrm {libdrm}; buffer: {}; {} calls", range.at, range.name, if round == 0 { "" } else { ", again after freeing" }, outcome.words(range.at), low::calls() - before));
        }
        good += usize::from(rounds == [true; 2]);
    }
    step("memory without a wish after way L");
    let after = device.own_address(Kind::Card, false);
    say(format!("  other memory afterwards lies at {}", after.map_or_else(|why| why, |at| format!("{at:#x}"))));
    if good == needed.len() { Answer::Yes(format!("{good} of {good} ranges, each twice")) } else { Answer::No(format!("{good} of {} ranges", needed.len())) }
}

#[cfg(not(target_os = "linux"))]
fn low(_: &Device<'_>) -> Answer {
    Answer::NotTried("for Linux alone".into())
}

fn shared(device: &Device<'_>, offers: &needs::Offers) -> Answer {
    if device.host_memory.is_none() {
        say("Shared RAM: not tried, VK_EXT_external_memory_host is missing");
        return Answer::No("VK_EXT_external_memory_host is missing".into());
    }
    say(format!("Shared RAM: 2 MiB of ordinary RAM at the title's address, imported for the card (pointers on {} bytes):", device.import_step()));
    let ranges = RANGES.iter().filter(|r| r.at == LISTS_AT || r.at == AREAS_AT);
    let came: Vec<_> = ranges
        .map(|range| {
            say(format!("  {:#x} {}:", range.at, range.name));
            let came = device.share(range, offers.capture_replay, step, say);
            if came.pointer && !offers.capture_replay {
                say("    buffer with the wish for this address: not tried, bufferDeviceAddressCaptureReplay is missing");
            }
            came
        })
        .collect();
    if offers.capture_replay && came.iter().all(|c| c.address) {
        device.share_startup_layout(step, say);
    }
    judged(&came, offers.capture_replay)
}

/// The first step that did not work everywhere.
fn judged(came: &[Came], may_ask: bool) -> Answer {
    let all = |step: fn(&Came) -> bool| came.iter().all(step);
    if !all(|c| c.ram) {
        return Answer::No("no RAM at the title's address".into());
    }
    if !all(|c| c.pointer) {
        return Answer::No("the driver does not take the pointer".into());
    }
    match (all(|c| c.import), all(|c| c.address)) {
        (true, true) => Answer::Yes("import and address".into()),
        (false, true) => Answer::Yes("with the wish; without one it fails".into()),
        (true, false) if !may_ask => Answer::No("the import works, but no address can be asked for".into()),
        (true, false) => Answer::No("the import works, the address does not".into()),
        (false, false) => Answer::No("the import fails, with and without the wish".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_step_that_fails_is_the_one_that_is_named() {
        let whole = Came { ram: true, pointer: true, import: true, address: true };
        let of = |came: Came, may_ask| judged(&[whole, came], may_ask);
        assert!(matches!(of(whole, true), Answer::Yes(_)));
        for (came, may_ask, why) in [
            (Came { address: false, ..whole }, true, "the address does not"),
            (Came { address: false, ..whole }, false, "no address can be asked for"),
            (Came { address: false, import: false, ..whole }, true, "the import fails"),
            (Came { ram: true, ..Came::default() }, true, "the pointer"),
            (Came::default(), true, "no RAM"),
        ] {
            assert!(matches!(of(came, may_ask), Answer::No(said) if said.contains(why)), "{why}");
        }
    }
}
