use super::*;
use crate::v2::wave::build::{caps, options};
use crate::HwStage;
use crate::v2::ir::Width;
use std::sync::{Arc, Mutex};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};

/// Each event's message behind the `program` of every span it stands in.
#[derive(Clone, Default)]
struct Log(Arc<Mutex<State>>);

#[derive(Default)]
struct State {
    names: Vec<String>,
    open: Vec<usize>,
    lines: Vec<String>,
}

struct Pick(&'static str, String);

impl Visit for Pick {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == self.0 {
            self.1 = format!("{value:?}");
        }
    }
}

impl tracing::Subscriber for Log {
    fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
        *meta.level() <= tracing::Level::WARN
    }
    fn new_span(&self, span: &Attributes<'_>) -> Id {
        let mut name = Pick("program", String::new());
        span.record(&mut name);
        let mut state = self.0.lock().unwrap();
        state.names.push(name.1);
        Id::from_u64(state.names.len() as u64)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        let mut message = Pick("message", String::new());
        event.record(&mut message);
        let mut state = self.0.lock().unwrap();
        let line = state.open.iter().map(|&at| state.names[at].as_str()).chain([message.1.as_str()]).collect::<Vec<_>>().join(" ");
        state.lines.push(line);
    }
    fn enter(&self, id: &Id) {
        self.0.lock().unwrap().open.push(id.into_u64() as usize - 1);
    }
    fn exit(&self, _: &Id) {
        self.0.lock().unwrap().open.pop();
    }
}

/// Warns at every step of the pipeline it is shown.
struct Loud;

impl Observer for Loud {
    fn decoded(&mut self, _: &[gfx10::Instruction]) {
        tracing::warn!("decoded");
    }
    fn module(&mut self, at: Checkpoint, _: &Module) {
        tracing::warn!("{at:?}");
    }
    fn lowered(&mut self, _: &crate::v2::host::HostModule) {
        tracing::warn!("lowered");
    }
    fn planned(&mut self, _: &WavePlan) {
        tracing::warn!("planned");
    }
}

#[test]
fn a_warning_from_any_step_names_its_program_and_none_after_it() {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: Vec::new(),
        used: Vec::new(),
        io: crate::StageIo::Cs(crate::ComputeIo { rsrc2: 0, threads: [32, 1, 1] }),
        code: 0xbf81_0000u32.to_le_bytes().to_vec(),
    };
    let log = Log::default();
    tracing::subscriber::with_default(log.clone(), || {
        for program in [0x0914_e7ab_5623_cd47, 7] {
            run_program(&[], &native, options(caps(Width::W32, true)), program, Validation::Required, &mut Loud).unwrap();
        }
        tracing::warn!("after");
    });
    let steps = ["decoded", "Lift", "Opt", "Bind", "lowered", "planned"];
    let mut want: Vec<String> = Vec::new();
    for program in ["0914e7ab5623cd47", "0000000000000007"] {
        want.extend(steps.map(|step| format!("{program} {step}")));
    }
    want.push("after".into());
    assert_eq!(log.0.lock().unwrap().lines, want);
}
