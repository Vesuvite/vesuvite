//! Opt-in map from emitted SPIR-V words back to IR values and guest (RDNA2) addresses.
//!
//! An origin that no pass kept is reported as absent; nothing here infers an address.
mod annotate;
mod graph;
mod names;
mod text;
#[cfg(test)]
mod tests;

pub use super::births::{EmitOrigins, Mark};
pub use graph::{IrGraph, IrNode};
pub use names::opcode_name;

use super::births::Recorder;
use super::contracts::{V2Error, V2Options, Validation, WavePlan};
use super::driver::{Checkpoint, Observer, run_program};
use super::ir::{Module, Op, ValueId};
use super::schedule::loads_constants;
use crate::{HwStage, NativeProgram, gfx10};
use std::collections::HashMap;

/// The guest (RDNA2) byte address of an instruction within its program.
pub type GuestAddr = u32;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestInst {
    pub addr: GuestAddr,
    pub text: String,
}

/// Where one value of the final IR (the one `inspect --dump-ir wave` prints) comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueOrigin {
    /// Absent when the lift or a pass gave the value no address. Address 0 is indistinguishable from none and reads as absent.
    pub guest: Option<GuestAddr>,
    /// The pass that created the value; `None` when the lift created it. With a pass, `guest` means the value was derived
    /// from that instruction, not that it is the instruction's result.
    pub pass: Option<String>,
    /// The operation, for reading; its spelling is not stable.
    pub op: String,
}

/// What an emitted instruction belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    /// Lowering of the row's first value.
    Value,
    /// A label, merge, branch or return. The IR keeps no address for these.
    Control,
    /// Entry-function code written before any value (declarations of `Function` variables, stage setup).
    Prologue,
    /// A shared helper function; its callers carry the addresses.
    Helper,
    /// Module-scope: capabilities, decorations, types, constants, variables.
    Module,
}

/// One emitted SPIR-V instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// Offset in 32-bit words from the start of the module.
    pub word: u32,
    /// Result id, or 0.
    pub result: u32,
    pub opcode: u16,
    pub part: Part,
    /// The value being lowered, if any, then every other value whose SPIR-V id is `result`.
    pub values: Vec<u32>,
    /// The distinct known addresses of `values`, in their order; empty means unknown.
    pub guest: Vec<GuestAddr>,
}

/// The origin of every instruction of one module; [`std::fmt::Display`] writes the `.map` file and `FromStr` reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceMap {
    pub stage: HwStage,
    /// Length of the module in words.
    pub word_count: u32,
    /// The guest program in address order.
    pub guest: Vec<GuestInst>,
    /// Indexed by IR value id.
    pub values: Vec<ValueOrigin>,
    /// In word order, covering every instruction after the five-word header.
    pub rows: Vec<Row>,
}

/// A translated module with its source map.
#[derive(Clone, Debug)]
pub struct MappedModule {
    /// The module exactly as `translate` returns it, without debug instructions.
    pub words: Vec<u32>,
    pub map: SourceMap,
    /// The data flow of the final IR, whose ids index `SourceMap::values`.
    pub lowered: IrGraph,
    /// The IR values that load declared constants, ascending.
    pub constants: Vec<u32>,
}

impl MappedModule {
    /// `words` with an `OpLine` before each entry-function instruction that has an address: line is the guest address,
    /// column the IR value id, file `file`.
    pub fn with_lines(&self, file: &str) -> Vec<u32> {
        annotate::with_lines(&self.words, &self.map, file)
    }
}

/// Body-instruction counts: how much of the module has a known guest address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Coverage {
    /// Instructions lowering an IR value, and those of them with an address.
    pub value: u32,
    pub value_known: u32,
    pub control: u32,
    pub prologue: u32,
    pub helper: u32,
}

impl SourceMap {
    /// The instruction that contains `word`, an offset into the module; `None` in the header or past its end.
    pub fn at_word(&self, word: u32) -> Option<&Row> {
        let i = self.rows.partition_point(|r| r.word <= word).checked_sub(1)?;
        (word < self.word_count).then(|| &self.rows[i])
    }

    /// The instruction defining SPIR-V id `id`.
    pub fn of_result(&self, id: u32) -> Option<&Row> {
        self.rows.iter().find(|r| id != 0 && r.result == id)
    }

    /// Address and creating pass of IR value `value`.
    pub fn of_value(&self, value: u32) -> Option<&ValueOrigin> {
        self.values.get(value as usize)
    }

    /// Every instruction emitted for IR value `value` or whose result carries it.
    pub fn rows_of_value(&self, value: u32) -> impl Iterator<Item = &Row> {
        self.rows.iter().filter(move |r| r.values.contains(&value))
    }

    /// Every instruction mapped to guest address `addr`.
    pub fn rows_of_guest(&self, addr: GuestAddr) -> impl Iterator<Item = &Row> {
        self.rows.iter().filter(move |r| r.guest.contains(&addr))
    }

    /// Guest addresses of the instruction that contains `word`; empty means unknown.
    pub fn guest_of_word(&self, word: u32) -> &[GuestAddr] {
        self.at_word(word).map_or(&[], |r| &r.guest)
    }

    /// The pass that created the value `word` was emitted for; `None` when the lift did or nothing is known.
    pub fn pass_of_word(&self, word: u32) -> Option<&str> {
        let value = *self.at_word(word)?.values.first()?;
        self.of_value(value)?.pass.as_deref()
    }

    pub fn guest_text(&self, addr: GuestAddr) -> Option<&str> {
        self.guest.binary_search_by_key(&addr, |g| g.addr).ok().map(|i| self.guest[i].text.as_str())
    }

    pub fn coverage(&self) -> Coverage {
        let mut c = Coverage::default();
        for r in &self.rows {
            match r.part {
                Part::Value => {
                    c.value += 1;
                    c.value_known += u32::from(!r.guest.is_empty());
                }
                Part::Control => c.control += 1,
                Part::Prologue => c.prologue += 1,
                Part::Helper => c.helper += 1,
                Part::Module => {}
            }
        }
        c
    }
}

struct Tap {
    wave64: bool,
    recorder: Option<Recorder>,
    guest: Vec<GuestInst>,
    lowered: IrGraph,
    values: Vec<ValueOrigin>,
    constants: Vec<u32>,
}

impl Observer for Tap {
    const RECORDS_ORIGINS: bool = true;

    fn decoded(&mut self, instructions: &[gfx10::Instruction]) {
        let text = |i: &gfx10::Instruction| GuestInst { addr: i.offset as u32, text: i.text(self.wave64) };
        self.guest = instructions.iter().map(text).collect();
    }

    fn module(&mut self, at: Checkpoint, m: &Module) {
        if at == Checkpoint::Lift {
            self.recorder = Some(Recorder::start(m.values.len()));
        }
    }

    fn planned(&mut self, plan: &WavePlan) {
        let m = plan.module();
        let born = self.recorder.take().map_or_else(Vec::new, |r| r.finish(m.values.len()));
        self.lowered = IrGraph::of(m);
        self.values = origins(&self.lowered, &born);
        let constant = |&(i, v): &(usize, &super::ir::Value)| matches!(&v.op, Op::Mem(a) if loads_constants(plan.host(), ValueId(i as u32), a));
        self.constants = m.values.iter().enumerate().filter(constant).map(|(i, _)| i as u32).collect();
    }
}

fn origins(g: &IrGraph, born: &[Option<&'static str>]) -> Vec<ValueOrigin> {
    let one = |(i, n): (usize, &IrNode)| {
        let reads: Vec<String> = n.operands.iter().map(|v| format!("v{v}")).collect();
        ValueOrigin {
            guest: n.guest,
            pass: born.get(i).copied().flatten().map(str::to_string),
            op: format!("{} [{}]", n.label, reads.join(" ")),
        }
    };
    g.nodes.iter().enumerate().map(one).collect()
}

/// Translate exactly as `translate` does, keeping where every instruction came from.
pub fn translate_mapped(
    container: &[u8],
    native: &NativeProgram,
    options: V2Options,
    report_hash: u64,
) -> Result<MappedModule, V2Error> {
    let mut tap = Tap {
        wave64: native.wave64,
        recorder: None,
        guest: Vec::new(),
        lowered: IrGraph::default(),
        values: Vec::new(),
        constants: Vec::new(),
    };
    let out = run_program(container, native, options, report_hash, Validation::Required, &mut tap)?;
    let encoded = out.view();
    let marks = encoded.layout.origins.as_ref().expect("an observer that records origins gets them");
    let ids: Vec<(ValueId, u32)> = encoded.layout.values.iter().map(|&(_, v, id)| (v, id)).collect();
    let rows = rows(&encoded.words, marks, &ids, &tap.values);
    let word_count = encoded.words.len() as u32;
    Ok(MappedModule {
        words: encoded.words.clone(),
        map: SourceMap { stage: native.stage, word_count, guest: tap.guest, values: tap.values, rows },
        lowered: tap.lowered,
        constants: tap.constants,
    })
}

/// `(word, opcode, length)` of each instruction after the header.
fn instructions(words: &[u32]) -> impl Iterator<Item = (usize, u16, usize)> {
    let mut at = 5;
    std::iter::from_fn(move || {
        let &w = words.get(at)?;
        let (here, len) = (at, (w >> 16) as usize);
        at = if len == 0 { words.len() } else { at + len };
        Some((here, w as u16, len))
    })
}

fn rows(words: &[u32], o: &EmitOrigins, ids: &[(ValueId, u32)], values: &[ValueOrigin]) -> Vec<Row> {
    let mut by_id: HashMap<u32, Vec<u32>> = HashMap::new();
    for &(v, id) in ids {
        by_id.entry(id).or_default().push(v.0);
    }
    let mut next = 0;
    let mut out = Vec::new();
    for (at, opcode, _) in instructions(words) {
        let word = at as u32;
        while o.marks.get(next).is_some_and(|m| m.0 <= word) {
            next += 1;
        }
        let mark = next.checked_sub(1).map(|i| o.marks[i].1);
        let (part, lowered) = match mark {
            _ if word < o.entry_at => (Part::Module, None),
            _ if word >= o.helpers_at => (Part::Helper, None),
            Some(Mark::Value(v)) => (Part::Value, Some(v.0)),
            Some(Mark::Control) => (Part::Control, None),
            Some(Mark::Prologue) | None => (Part::Prologue, None),
        };
        let result = super::emit_spirv::result_slot(opcode).map_or(0, |i| words[at + i]);
        let mut own: Vec<u32> = lowered.into_iter().collect();
        // A helper's ids are local to it, so no entry value aliases one.
        for &v in by_id.get(&result).into_iter().flatten().filter(|_| result != 0) {
            if !own.contains(&v) {
                own.push(v);
            }
        }
        let mut guest = Vec::new();
        for a in own.iter().filter_map(|&v| values.get(v as usize)?.guest) {
            if !guest.contains(&a) {
                guest.push(a);
            }
        }
        out.push(Row { word, result, opcode, part, values: own, guest });
    }
    out
}
