//! Where the thread that sends the lists spends its time on the copies back, by part, and what they copy: `VSV_BEHIND_PARTS=1`. Off, a submission costs one look at a flag.

use std::collections::BTreeMap;
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

/// The parts of [`super::behind`], in the order it runs them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Part {
    /// The textures the lists wrote.
    Textures,
    /// The objects' ranges the lists wrote, joined by object.
    Writes,
    /// A read-back buffer for each object.
    Slots,
    /// Which layouts the textures leave and come back to.
    Layouts,
    /// A list to record into.
    Open,
    /// The textures' barriers and copies.
    TextureCopies,
    /// The barrier ahead of the objects' copies.
    Barrier,
    /// The objects' copy commands.
    Commands,
    Close,
    /// What lands when the submission has run.
    Kept,
}

const NAMES: [&str; 10] =
    ["textures", "writes", "slots", "layouts", "open", "texture_copies", "barrier", "commands", "close", "kept"];
const N: usize = NAMES.len();

/// Lines come this many frames apart.
const FRAMES: u64 = 300;

static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("VSV_BEHIND_PARTS").is_ok_and(|v| v == "1"));

pub(super) fn on() -> bool {
    *ON
}

/// Laps of one submission's copies back; none taken while the switch is off.
pub(super) struct Laps {
    last: Option<Instant>,
    ns: [u64; N],
}

impl Laps {
    pub(super) fn start() -> Self {
        Self { last: on().then(Instant::now), ns: [0; N] }
    }

    /// The time since the last lap goes to `part`.
    pub(super) fn lap(&mut self, part: Part) {
        if let Some(last) = &mut self.last {
            let now = Instant::now();
            self.ns[part as usize] += now.duration_since(*last).as_nanos() as u64;
            *last = now;
        }
    }

    /// The time since the last lap is the counting's own.
    pub(super) fn skip(&mut self) {
        if let Some(last) = &mut self.last {
            *last = Instant::now();
        }
    }
}

/// What was copied of one kind.
#[derive(Clone, Copy, Default)]
struct Copied {
    copies: u64,
    bytes: u64,
    /// Read locks of the title's.
    reads: u64,
}

#[derive(Default)]
struct Sums {
    since: Option<u64>,
    submissions: u64,
    ns: [u64; N],
    /// Neighbouring copies of objects that read one buffer of the card.
    same_source: u64,
    ranges: u64,
    /// Of images, in the one barrier call ahead of the textures' copies and the one behind.
    image_barriers: u64,
    textures: BTreeMap<&'static str, Copied>,
    /// By the object's size.
    objects: BTreeMap<usize, Copied>,
}

static SUMS: LazyLock<Mutex<Sums>> = LazyLock::new(Mutex::default);

fn sums() -> std::sync::MutexGuard<'static, Sums> {
    SUMS.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A read lock of the title's on an object of `len` bytes.
pub(super) fn read(len: usize) {
    if on() {
        sums().objects.entry(len).or_default().reads += 1;
    }
}

/// A submission's copies are done: `textures` as kind and bytes, `objects` as size, bytes copied, ranges and the source buffer.
pub(super) fn done(
    laps: &Laps,
    image_barriers: usize,
    textures: impl Iterator<Item = (&'static str, u64)>,
    objects: impl Iterator<Item = (usize, u64, usize, vesuvite_gpu_abi::BufferId)>,
) {
    if laps.last.is_none() {
        return;
    }
    let mut s = sums();
    s.submissions += 1;
    s.image_barriers += image_barriers as u64;
    for (sum, ns) in s.ns.iter_mut().zip(laps.ns) {
        *sum += ns;
    }
    for (kind, bytes) in textures {
        let of = s.textures.entry(kind).or_default();
        of.copies += 1;
        of.bytes += bytes;
    }
    let mut before = None;
    for (len, bytes, ranges, source) in objects {
        let of = s.objects.entry(len).or_default();
        of.copies += 1;
        of.bytes += bytes;
        s.ranges += ranges as u64;
        s.same_source += u64::from(before.replace(source) == Some(source));
    }
    let frame = crate::frame::current();
    let since = *s.since.get_or_insert(frame);
    if frame.saturating_sub(since) >= FRAMES {
        let line = s.line((frame - since) as f64);
        *s = Sums { since: Some(frame), ..Sums::default() };
        drop(s);
        tracing::info!("{line}");
    }
}

impl Sums {
    /// All per frame: microseconds by part, then copies, kilobytes and read locks by kind.
    fn line(&self, frames: f64) -> String {
        let per = |n: u64| n as f64 / frames;
        let of = |c: &Copied| format!("n={:.2},kb={:.2},reads={:.2}", per(c.copies), per(c.bytes) / 1e3, per(c.reads));
        let parts: Vec<String> = NAMES.iter().zip(self.ns).map(|(name, ns)| format!("{name}={:.1}", per(ns) / 1e3)).collect();
        let textures: Vec<String> = self.textures.iter().map(|(kind, c)| format!("{kind}:[{}]", of(c))).collect();
        let objects: Vec<String> = self.objects.iter().map(|(len, c)| format!("{len}:[{}]", of(c))).collect();
        format!(
            "behind_parts: frames={frames} submissions={:.2} us per frame={:.1} [{}] ranges={:.1} same_source={:.1} image_barriers={:.1} textures=[{}] objects_by_size=[{}]",
            per(self.submissions),
            per(self.ns.iter().sum()) / 1e3,
            parts.join(" "),
            per(self.ranges),
            per(self.same_source),
            per(self.image_barriers),
            textures.join(" "),
            objects.join(" "),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_is_per_frame_and_names_every_part() {
        let mut s = Sums { submissions: 14, ranges: 6, ..Sums::default() };
        s.ns[Part::Commands as usize] = 500_000;
        s.ns[Part::Kept as usize] = 100_000;
        s.objects.insert(8000, Copied { copies: 4, bytes: 32_000, reads: 1 });
        let line = s.line(2.0);
        assert!(line.starts_with("behind_parts: frames=2 submissions=7.00 us per frame=300.0 ["), "{line}");
        assert!(line.contains("commands=250.0 ") && line.contains("kept=50.0]"), "{line}");
        assert!(line.contains("objects_by_size=[8000:[n=2.00,kb=16.00,reads=0.50]]"), "{line}");
        assert_eq!(Part::Kept as usize + 1, N);
    }
}
