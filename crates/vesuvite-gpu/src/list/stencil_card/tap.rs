//! What the validation layer and the code under test say while a card test runs: neither has another listener here.

use std::collections::BTreeMap;
use std::sync::Mutex;

use vesuvite_gpu_abi::{CmdListHandle, HostBackend, MemoryKind, MemoryPool, QueueKind};
use tracing::field::{Field, Visit};

static VALIDATION: Mutex<BTreeMap<String, u64>> = Mutex::new(BTreeMap::new());

/// What the layer's message of a missing barrier holds.
pub(super) const HAZARD: &str = "hazard detected";

struct Tap;

#[derive(Default)]
struct Line {
    message: String,
    fields: String,
}

impl Visit for Line {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.message = format!("{value:?}");
        } else {
            self.fields.push_str(&format!(" {}={value:?}", field.name()));
        }
    }
}

impl tracing::Subscriber for Tap {
    fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
        *meta.level() <= tracing::Level::INFO
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        let meta = event.metadata();
        let mut line = Line::default();
        event.record(&mut line);
        if meta.target() == "vesuvite_gpu_vk::validation" {
            let mut seen = VALIDATION.lock().unwrap_or_else(|e| e.into_inner());
            *seen.entry(format!("{} {}", meta.level(), line.message)).or_insert(0) += 1;
        } else if line.message.starts_with("depth twins") || *meta.level() <= tracing::Level::WARN {
            println!("  [{}] {}{}", meta.level(), line.message, line.fields);
        }
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

pub(super) fn listen() {
    tracing::subscriber::set_global_default(Tap).expect("the first listener of this process");
}

#[path = "validation_asked.rs"]
mod validation_asked;
/// Whether the validation layer was asked for. That it is there, only [`looks_at_the_order`] shows.
pub(super) use validation_asked::validation_asked as validated;

/// Whether the test is asked to run on the software driver (`VSV_CARD_TEST_SOFTWARE=1`).
pub(super) fn software() -> bool {
    std::env::var("VSV_CARD_TEST_SOFTWARE").is_ok_and(|v| v == "1")
}

/// The backend of a card test. If [`software`]: the software driver and no other, which cannot make the title's memory; its program is built with fewer slots in the final set (`records/framegen/soft.sh`) and refuses a card.
pub(super) fn device() -> vesuvite_gpu_vk::VulkanBackend {
    const HEADLESS: vesuvite_gpu_vk::instance::WindowSurfaceDesc = vesuvite_gpu_vk::instance::WindowSurfaceDesc::Headless;
    let software = software();
    assert!(software || vesuvite_gpu_abi::FINAL_VIEW_SLOTS > 1 << 17, "a program built for the software driver never runs on a card");
    let backend = if software { vesuvite_gpu_vk::VulkanBackend::new(HEADLESS).expect("a Vulkan device") } else { vesuvite_gpu_vk::VulkanBackend::new_for_title(HEADLESS).expect("a Vulkan device") };
    let driver = backend.driver();
    println!("CARD {driver}");
    assert_eq!(software, driver.contains("llvmpipe"), "VSV_CARD_TEST_SOFTWARE and the driver say different things");
    backend
}

/// The layer's messages since the last call, with how often each came.
pub(super) fn take_validation() -> BTreeMap<String, u64> {
    std::mem::take(&mut *VALIDATION.lock().unwrap_or_else(|e| e.into_inner()))
}

/// How often the layer says something that holds all of `words` while `record` is recorded.
/// The list is recorded, closed and given back; it NEVER goes to a queue. What the layer said before, or beside that message, is kept for the next [`take_validation`].
pub(super) fn reports(backend: &dyn HostBackend, words: &[&str], record: impl FnOnce(CmdListHandle)) -> u64 {
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    let before = take_validation();
    record(cmd);
    backend.close_cmd_list(cmd).expect("closed");
    let said = take_validation();
    backend.destroy_cmd_list(cmd);
    said.iter().for_each(|(line, times)| println!("control, recorded only ({times}x): {line}"));
    let (control, beside): (BTreeMap<_, _>, BTreeMap<_, _>) = said.into_iter().partition(|(line, _)| words.iter().all(|word| line.contains(word)));
    let mut kept = VALIDATION.lock().unwrap_or_else(|e| e.into_inner());
    before.into_iter().chain(beside).for_each(|(line, times)| *kept.entry(line).or_insert(0) += times);
    control.values().sum()
}

/// Whether the layer looks at the order inside a list: it must report each of more copies into one buffer than its limit for one kind lets through, with nothing between them, when they are recorded.
/// The list is recorded, closed and given back; it NEVER goes to a queue. It does not vouch for what the layer finds between two submitted lists or queues.
pub(super) fn looks_at_the_order(backend: &dyn HostBackend) -> bool {
    const TO: &str = "the control's target, never written";
    let [from, to] = [(); 2].map(|()| backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, 256, false, false).expect("a buffer"));
    backend.set_buffer_debug_name(to, TO);
    const COPIES: u64 = 14;
    let reported = reports(backend, &["WRITE_AFTER_WRITE", HAZARD, TO], |cmd| (0..COPIES).for_each(|_| backend.cmd_copy_buffer_region(cmd, to, 0, from, 0, 256)));
    [from, to].into_iter().for_each(|buffer| backend.destroy_buffer(buffer));
    println!("control: {reported} reports for {COPIES} copies");
    if (1..COPIES - 1).contains(&reported) {
        println!("the layer does not tell all: set khronos_validation.enable_message_limit = false");
    }
    reported == COPIES - 1
}
