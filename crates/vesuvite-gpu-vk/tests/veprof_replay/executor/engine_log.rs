//! The engine tells of everything it refuses, replaces or misses through `tracing` alone. A replay must not swallow that: warnings and errors go to stderr.

use std::fmt::Write as _;
use std::sync::Once;

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

struct ToStderr;

#[derive(Default)]
struct Text(String);

impl Visit for Text {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        let _ = if field.name() == "message" { write!(self.0, " {value:?}") } else { write!(self.0, " {}={value:?}", field.name()) };
    }
}

impl Subscriber for ToStderr {
    fn enabled(&self, of: &Metadata<'_>) -> bool {
        // The levels fall from ERROR to TRACE. Spans have no place to go.
        of.is_event() && *of.level() <= Level::WARN
    }
    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, event: &Event<'_>) {
        let mut text = Text::default();
        event.record(&mut text);
        eprintln!("ENGINE {} {}:{}", event.metadata().level(), event.metadata().target(), text.0);
    }
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

pub fn listen() {
    static SET: Once = Once::new();
    SET.call_once(|| {
        if tracing::subscriber::set_global_default(ToStderr).is_err() {
            eprintln!("WARNING: something else listens to the engine already; its warnings are not shown here");
        }
    });
}
