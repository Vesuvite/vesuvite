//! The `.map` text format.
use super::{GuestInst, Part, Row, SourceMap, ValueOrigin, opcode_name};
use crate::HwStage;
use std::fmt;
use std::str::FromStr;

const MAGIC: &str = "vesuvite-source-map";
const VERSION: u32 = 1;

/// Written at the top of every map file.
const LEGEND: &str = "\
# Lines are space separated; `-` is unknown or none. Guest addresses are byte offsets into the RDNA2 program.
# G <address> <text>                          one guest instruction
# V <id> <address> <pass> <op...>             one final-IR value (`inspect --dump-ir wave` ids). With pass `lift` it comes straight
#                                             from the instruction at <address>; any other pass created it, and it is only
#                                             DERIVED FROM that instruction, not its result
# I <word> <result> <opcode> <part> <values> <addresses> <pass>
#                                             one SPIR-V instruction at word offset <word>. <values>: the IR value being lowered,
#                                             then others that share the result id. <pass> is that of the first value: anything but
#                                             `lift` means the addresses are derived from, as in V
#   parts: value    lowering of an IR value
#          control  label, merge, branch or return; the IR keeps no address for these
#          prologue entry code before the first value
#          helper   shared helper function; its callers carry the addresses
#          module   capability, decoration, type, constant or variable
# Address 0 cannot be told from no address, so work of an instruction at 0 is written as unknown and never counted as known. A value merged into an equal one keeps only the
# address of the survivor.
";

const PARTS: [(Part, &str); 5] = [
    (Part::Value, "value"),
    (Part::Control, "control"),
    (Part::Prologue, "prologue"),
    (Part::Helper, "helper"),
    (Part::Module, "module"),
];

const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn list<T: Copy>(items: &[T], one: impl Fn(T) -> String) -> String {
    match items {
        [] => "-".to_string(),
        items => items.iter().map(|&i| one(i)).collect::<Vec<_>>().join(","),
    }
}

/// The pass column of a value: `lift`, or the pass that created it.
fn pass(v: &ValueOrigin) -> &str {
    v.pass.as_deref().unwrap_or("lift")
}

impl SourceMap {
    fn row_pass(&self, r: &Row) -> &str {
        r.values.first().and_then(|&v| self.of_value(v)).map_or("-", pass)
    }
}

impl fmt::Display for SourceMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{MAGIC} {VERSION} stage={:?} words={}", self.stage, self.word_count)?;
        f.write_str(LEGEND)?;
        let addr = |a: u32| format!("{a:#x}");
        for g in &self.guest {
            writeln!(f, "G {:#x} {}", g.addr, g.text)?;
        }
        for (i, v) in self.values.iter().enumerate() {
            writeln!(f, "V v{i} {} {} {}", list(v.guest.as_slice(), addr), pass(v), v.op)?;
        }
        for r in &self.rows {
            let result = if r.result == 0 { "-".to_string() } else { format!("%{}", r.result) };
            let part = PARTS.iter().find(|p| p.0 == r.part).expect("every part is named").1;
            let op = opcode_name(r.opcode).map_or_else(|| r.opcode.to_string(), |n| format!("{}:{n}", r.opcode));
            let values = list(&r.values, |v| format!("v{v}"));
            writeln!(f, "I {} {result} {op} {part} {values} {} {}", r.word, list(&r.guest, addr), self.row_pass(r))?;
        }
        Ok(())
    }
}

fn number(s: &str) -> Result<u32, String> {
    let (digits, radix) = s.strip_prefix("0x").map_or((s, 10), |h| (h, 16));
    u32::from_str_radix(digits, radix).map_err(|e| format!("{s:?}: {e}"))
}

fn numbers(s: &str, prefix: &str) -> Result<Vec<u32>, String> {
    if s == "-" {
        return Ok(Vec::new());
    }
    s.split(',').map(|x| number(x.strip_prefix(prefix).ok_or_else(|| format!("{x:?}: no {prefix:?}"))?)).collect()
}

impl FromStr for SourceMap {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let mut lines = text.lines().enumerate();
        let head = lines.next().map_or("", |l| l.1);
        let fields: Vec<&str> = head.split(' ').collect();
        let [MAGIC, version, stage, words] = fields[..] else {
            return Err(format!("line 1: not a {MAGIC} header: {head:?}"));
        };
        if number(version)? != VERSION {
            return Err(format!("line 1: version {version}, this reader knows {VERSION}"));
        }
        let stage = stage.strip_prefix("stage=").and_then(|s| STAGES.into_iter().find(|x| format!("{x:?}") == s));
        let mut map = SourceMap {
            stage: stage.ok_or("line 1: unknown stage")?,
            word_count: number(words.strip_prefix("words=").ok_or("line 1: no words=")?)?,
            guest: Vec::new(),
            values: Vec::new(),
            rows: Vec::new(),
        };
        for (n, line) in lines {
            map.read(line).map_err(|e| format!("line {}: {e}", n + 1))?;
        }
        Ok(map)
    }
}

impl SourceMap {
    fn read(&mut self, line: &str) -> Result<(), String> {
        let (kind, rest) = line.split_once(' ').unwrap_or((line, ""));
        match kind {
            "" | "#" => {}
            "G" => {
                let (addr, text) = rest.split_once(' ').ok_or("short G line")?;
                self.guest.push(GuestInst { addr: number(addr)?, text: text.to_string() });
            }
            "V" => {
                let f: Vec<&str> = rest.splitn(4, ' ').collect();
                let [id, guest, pass, op] = f[..] else { return Err("short V line".into()) };
                if numbers(id, "v")? != [self.values.len() as u32] {
                    return Err(format!("value {id} out of order"));
                }
                self.values.push(ValueOrigin {
                    guest: numbers(guest, "")?.first().copied(),
                    pass: (pass != "lift").then(|| pass.to_string()),
                    op: op.to_string(),
                });
            }
            "I" => {
                let f: Vec<&str> = rest.split(' ').collect();
                let [word, result, op, part, values, guest, pass] = f[..] else { return Err("short I line".into()) };
                let row = Row {
                    word: number(word)?,
                    result: numbers(result, "%")?.first().copied().unwrap_or(0),
                    opcode: number(op.split(':').next().unwrap_or(op))? as u16,
                    part: PARTS.iter().find(|p| p.1 == part).ok_or_else(|| format!("unknown part {part:?}"))?.0,
                    values: numbers(values, "v")?,
                    guest: numbers(guest, "")?,
                };
                if self.row_pass(&row) != pass {
                    return Err(format!("pass {pass:?} disagrees with the value's {:?}", self.row_pass(&row)));
                }
                self.rows.push(row);
            }
            other => return Err(format!("unknown line kind {other:?}")),
        }
        Ok(())
    }
}
