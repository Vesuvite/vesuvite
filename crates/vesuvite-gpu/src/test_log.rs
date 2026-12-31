//! What the engine writes into its log, for a test alone in its process (`crate::test_child`).

use std::fmt::Write as _;
use std::sync::Mutex;

use tracing::field::{Field, Visit};

static LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct Log;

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
            let _ = write!(self.fields, " {}={value:?}", field.name());
        }
    }
}

impl tracing::Subscriber for Log {
    fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
        *meta.level() <= tracing::Level::INFO
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        let mut line = Line::default();
        event.record(&mut line);
        LINES.lock().unwrap_or_else(|e| e.into_inner()).push(format!("{} {}{}", event.metadata().level(), line.message, line.fields));
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

/// From here on the lines are kept; before anything else listens.
pub(crate) fn listen() {
    tracing::subscriber::set_global_default(Log).expect("the first listener of this process");
}

/// The lines so far that hold `part`, each as its level, its words and its fields.
pub(crate) fn lines_with(part: &str) -> Vec<String> {
    LINES.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|line| line.contains(part)).cloned().collect()
}
