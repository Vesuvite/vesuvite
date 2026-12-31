//! What the engine said, by a tap on its tracing: for the checks that read it, and printed behind a panic.

use std::sync::Mutex;


struct Tap(Mutex<Vec<(tracing::Level, String, String)>>);

static TAP: Tap = Tap(Mutex::new(Vec::new()));

struct Fields(String);

impl tracing::field::Visit for Fields {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        use std::fmt::Write;
        let _ = match field.name() {
            "message" => write!(self.0, "{value:?} "),
            name => write!(self.0, "{name}={value:?} "),
        };
    }
}

impl tracing::Subscriber for &'static Tap {
    fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
        meta.target().starts_with("vesuvite") && *meta.level() <= tracing::Level::INFO
    }

    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut fields = Fields(String::new());
        event.record(&mut fields);
        let meta = event.metadata();
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push((*meta.level(), meta.target().to_owned(), fields.0));
    }

    fn enter(&self, _: &tracing::span::Id) {}

    fn exit(&self, _: &tracing::span::Id) {}
}

fn events() -> std::sync::MutexGuard<'static, Vec<(tracing::Level, String, String)>> {
    TAP.0.lock().unwrap_or_else(|e| e.into_inner())
}

/// Keeps what the engine says from here on. Fails where another subscriber has the process, as nothing would be seen.
pub(crate) fn listen() {
    tracing::subscriber::set_global_default(&TAP).expect("another subscriber has this process: the engine cannot be heard");
}

pub(crate) fn said(part: &str) -> Option<String> {
    events().iter().find(|event| event.2.contains(part)).map(|event| event.2.clone())
}

pub(crate) fn forget() {
    events().clear();
}

/// Drops an error that a rehearsal makes by design.
pub(crate) fn forgive(part: &str) {
    events().retain(|event| event.1 == "vesuvite_gpu_vk::validation" || !event.2.contains(part));
}

/// Whether a memory manager made since [`listen`] found way L.
pub(crate) fn way_l() -> bool {
    said("they are had through libdrm (way L)").is_some()
}

/// Nothing at ERROR, nothing of the validation layers, and no wait that failed.
pub(crate) fn nothing_wrong(when: &str) {
    let bad: Vec<String> = events()
        .iter()
        .filter(|(level, target, text)| *level == tracing::Level::ERROR || target == "vesuvite_gpu_vk::validation" || text.contains("device_wait_idle failed"))
        .map(|(level, target, text)| format!("{level} {target}: {text}"))
        .collect();
    assert!(bad.is_empty(), "{when}: the engine or the validation layers complain:\n{}", bad.join("\n"));
}

/// A panic prints what the engine last said before it ends ([`crate::card_case::worker`] installs its hook over this one).
pub(crate) fn say_on_panic() {
    let said = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        said(info);
        for (level, target, text) in events().iter().rev().take(15).rev() {
            eprintln!("  engine said: {level} {target}: {text}");
        }
    }));
}
