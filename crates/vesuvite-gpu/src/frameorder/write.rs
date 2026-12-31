//! The file: one JSON object a line; pipelines and memory ranges once, by number.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Result, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::log::{Entry, Log, Op, Program};
use super::session::{Landed, Sent};
use super::touch::{Images, Place, Shadows, Touch, Unknown, copied};
use crate::cardzones::{TitleQueue, order::work_name};
use crate::host::FastMap;

const VERSION: u32 = 1;

pub(crate) struct Writer {
    path: PathBuf,
    out: BufWriter<File>,
    bytes: u64,
    programs: FastMap<u64, usize>,
    places: FastMap<Place, usize>,
    submissions: u64,
    /// Lists with commands but no log.
    unlogged: u64,
}

fn text(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c < ' ' => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn joined<T>(items: impl IntoIterator<Item = T>, one: impl FnMut(T) -> String) -> String {
    items.into_iter().map(one).collect::<Vec<_>>().join(",")
}

fn place(p: &Place) -> String {
    match p {
        Place::Buffer { at, len } => format!("\"k\":\"buf\",\"at\":{at},\"len\":{len}"),
        Place::Host { handle, at, len } => format!("\"k\":\"host\",\"h\":{handle},\"at\":{at},\"len\":{len}"),
        Place::Structure { at } => format!("\"k\":\"rtas\",\"at\":{at},\"len\":1"),
        Place::Image { at, len, shape, part: Images { mips, slices, planes } } => format!(
            "\"k\":\"img\",\"at\":{at},\"len\":{len},\"shape\":{shape:?},\"mips\":[{},{}],\"slices\":[{},{}],\"planes\":[{},{}]",
            mips.0, mips.1, slices.0, slices.1, planes.0, planes.1
        ),
    }
}

/// The first timestamp and the nanoseconds from each to the next; `null` where there is none.
fn times(ns: &[u64]) -> String {
    let steps = joined(ns.windows(2), |w| w[1].saturating_sub(w[0]).to_string());
    format!("\"at\":{},\"ns\":[{steps}]", ns.first().map_or_else(|| "null".to_owned(), u64::to_string))
}

fn unknown(u: &Unknown) -> String {
    let flags = [(u.reads_buffers, "rb"), (u.reads_images, "ri"), (u.writes_buffers, "wb"), (u.writes_images, "wi")];
    format!("[\"{}\",{},[{}]]", u.why.name(), u.at, joined(flags.iter().filter(|f| f.0), |f| format!("\"{}\"", f.1)))
}

impl Writer {
    pub(crate) fn create(path: &Path) -> Result<Self> {
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        Ok(Self {
            path: path.to_owned(),
            out: BufWriter::new(File::create(path)?),
            bytes: 0,
            programs: FastMap::default(),
            places: FastMap::default(),
            submissions: 0,
            unlogged: 0,
        })
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    fn line(&mut self, line: &str) -> Result<()> {
        self.bytes += line.len() as u64 + 1;
        self.out.write_all(line.as_bytes())?;
        self.out.write_all(b"\n")
    }

    pub(super) fn head(&mut self, frames: u64, present: u64) -> Result<()> {
        self.line(&format!("{{\"t\":\"head\",\"v\":{VERSION},\"frames\":{frames},\"present\":{present}}}"))
    }

    pub(super) fn end(&mut self, frames: u64, unread: u64) -> Result<()> {
        let (submissions, unlogged) = (self.submissions, self.unlogged);
        self.line(&format!("{{\"t\":\"end\",\"frames\":{frames},\"submissions\":{submissions},\"unlogged\":{unlogged},\"unread\":{unread}}}"))?;
        self.out.flush()?;
        tracing::info!(path = %self.path.display(), mib = self.bytes >> 20, frames, submissions, unlogged, unread, "frame order: written");
        Ok(())
    }

    pub(super) fn edge(&mut self, seq: u64, frame: u64, what: &str, queue: Option<TitleQueue>, object: u64, value: u64) -> Result<()> {
        let queue = queue.map_or("cpu", TitleQueue::name);
        self.line(&format!(
            "{{\"t\":\"edge\",\"seq\":{seq},\"frame\":{frame},\"what\":\"{what}\",\"queue\":\"{queue}\",\"fence\":{object},\"value\":{value}}}"
        ))
    }

    /// Barrier commands inside the layer's own work or outside every list.
    pub(super) fn unlisted(&mut self, frame: u64, places: &std::collections::BTreeMap<&'static str, u64>) -> Result<()> {
        let places = joined(places, |(place, n)| format!("\"{place}\":{n}"));
        self.line(&format!("{{\"t\":\"unlisted\",\"frame\":{frame},\"barriers\":{{{places}}}}}"))
    }

    fn program(&mut self, p: &Arc<Program>) -> Result<usize> {
        if let Some(&id) = self.programs.get(&p.id) {
            return Ok(id);
        }
        let id = self.programs.len();
        self.programs.insert(p.id, id);
        let stages = joined(&p.stages, |s| {
            format!("[\"{}\",{},{}]", s.stage, text(&s.hash), s.name.as_deref().map_or_else(|| "null".to_owned(), text))
        });
        self.line(&format!("{{\"t\":\"prog\",\"id\":{id},\"name\":{},\"stages\":[{stages}]}}", text(&p.name)))?;
        Ok(id)
    }

    fn place(&mut self, p: &Place) -> Result<usize> {
        if let Some(&id) = self.places.get(p) {
            return Ok(id);
        }
        let id = self.places.len();
        self.places.insert(p.clone(), id);
        self.line(&format!("{{\"t\":\"res\",\"id\":{id},{}}}", place(p)))?;
        Ok(id)
    }

    fn touch(&mut self, t: &Touch) -> Result<String> {
        let id = self.place(&t.place)?;
        let mode = [(t.reads, "r"), (t.writes, "w"), (t.open, "o"), (t.whole, "f")];
        let mode: String = mode.iter().filter(|m| m.0).map(|m| m.1).collect();
        Ok(format!("[{id},\"{}\",\"{mode}\"]", t.via.name()))
    }

    fn op(&mut self, op: &Op) -> Result<String> {
        let mut out = format!("{{\"op\":\"{}\"", op.kind);
        if let Some(p) = &op.program {
            let _ = write!(out, ",\"p\":{}", self.program(p)?);
        }
        let touches = op.touches.iter().map(|t| self.touch(t)).collect::<Result<Vec<_>>>()?.join(",");
        let _ = write!(out, ",\"args\":{:?},\"c\":{},\"r\":[{touches}]", op.args, op.constants);
        if op.indirect {
            out.push_str(",\"ind\":1");
        }
        if !op.unknown.is_empty() {
            let _ = write!(out, ",\"u\":[{}]", joined(&op.unknown, unknown));
        }
        out.push('}');
        Ok(out)
    }

    /// `shadows`: which title memory host buffers are copies of.
    fn entry(&mut self, e: &Entry, shadows: &Shadows) -> Result<String> {
        Ok(match e {
            Entry::Copies(to, from) => {
                let (to, from) = (self.place(&copied(*to, shadows))?, self.place(&copied(*from, shadows))?);
                format!("{{\"to\":{to},\"from\":{from}}}")
            }
            Entry::Op(op) => self.op(op)?,
            Entry::Work(w) => format!("{{\"w\":{},\"s\":{}}}", text(&work_name(w.work)), w.stretch),
            Entry::Barrier(named) => {
                let ids = named.iter().map(|t| Ok(self.place(&t.place)?.to_string())).collect::<Result<Vec<_>>>()?;
                format!("{{\"b\":[{}]}}", ids.join(","))
            }
            Entry::Asked { who, own, all_commands } => {
                let own = if *own { "vk:" } else { "" };
                format!("{{\"a\":\"{own}{who}\",\"all\":{}}}", u8::from(*all_commands))
            }
            Entry::Value(what, at, value) => format!("{{\"v\":\"{what}\",\"at\":{at},\"x\":{value}}}"),
        })
    }

    fn entries(&mut self, log: Option<&Log>, shadows: &Shadows) -> Result<String> {
        let entries = log.map_or(&[][..], |l| &l.entries);
        Ok(entries.iter().map(|e| self.entry(e, shadows)).collect::<Result<Vec<_>>>()?.join(","))
    }

    fn list(&mut self, run: usize, (holds, log): (bool, Option<&Log>), ns: &[u64], shadows: &Shadows) -> Result<String> {
        self.unlogged += u64::from(holds && log.is_none());
        let entries = self.entries(log, shadows)?;
        Ok(format!("{{\"run\":{run},\"logged\":{},{},\"log\":[{entries}]}}", u8::from(log.is_some() || !holds), times(ns)))
    }

    pub(super) fn submission(&mut self, sent: &Sent, landed: &Landed) -> Result<()> {
        self.submissions += 1;
        let mut lists = Vec::with_capacity(sent.lists.len());
        for (run, (holds, log)) in sent.lists.iter().enumerate() {
            let ns = landed.lists.iter().find(|l| l.0 == run).map_or(&[][..], |l| &l.1);
            lists.push(self.list(run, (*holds, log.as_deref()), ns, &sent.shadows)?);
        }
        let mut layers = Vec::with_capacity(sent.layers.len());
        for (i, l) in sent.layers.iter().enumerate() {
            let ns = landed.layers.get(i).map_or(&[][..], |ns| ns);
            let entries = self.entries(l.log.as_deref(), &sent.shadows)?;
            layers.push(format!("{{\"before\":{},\"name\":{},{},\"log\":[{entries}]}}", l.before, text(&l.name), times(ns)));
        }
        let mut contents = Vec::with_capacity(sent.contents.len());
        for (p, hash) in &sent.contents {
            contents.push(format!("[{},{}]", self.place(p)?, hash.map_or_else(|| "null".to_owned(), |h| h.to_string())));
        }
        self.line(&format!(
            "{{\"t\":\"sub\",\"seq\":{},\"n\":{},\"frame\":{},\"queue\":\"{}\",\"lists\":[{}],\"layers\":[{}],\"hash\":[{}]}}",
            sent.seq,
            sent.submission,
            sent.frame,
            sent.queue.name(),
            lists.join(","),
            layers.join(","),
            contents.join(",")
        ))
    }
}
