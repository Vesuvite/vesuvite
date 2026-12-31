//! What the validation layer said while a card test ran, and which of it is red. All is, but for the hazards NVIDIA's frame generation has among its own commands on its own resources.

use std::collections::{BTreeMap, BTreeSet};

use ash::vk;

use super::report::Report;

/// How NVIDIA's library names its resources and the regions of its commands.
const NGX: &str = "nv.ngx.dlssg.";
/// The hazards of its version 310.9.16, seen on the card on 30 December 2026.
const KNOWN: [&str; 2] = ["vkCmdClearColorImage WRITE_AFTER_WRITE behind vkCmdPipelineBarrier", "vkCmdFillBuffer WRITE_AFTER_WRITE behind vkCmdFillBuffer"];

fn word(text: &str) -> &str {
    &text[..text.find(|c: char| !c.is_ascii_alphanumeric() && c != '_').unwrap_or(text.len())]
}

/// Every handle a text writes out, and what follows it.
fn handles(text: &str) -> impl Iterator<Item = (Option<u64>, &str)> {
    text.split("0x").skip(1).map(|after| {
        let rest = after.trim_start_matches(|c: char| c.is_ascii_hexdigit());
        (u64::from_str_radix(&after[..after.len() - rest.len()], 16).ok(), rest)
    })
}

/// The kind of a hazard whose WHOLE text says that it is NGX's own, and the handle it writes: a write to a resource with NGX's name, behind a command in a region of NGX, and nothing else is named. A name proves nothing yet: [`Judge`] asks for the rest.
pub(crate) fn text_of_ngx(text: &str) -> Option<(String, u64)> {
    // The layer's own remark ahead of the last report under its limit, which `Heard::sorts_in` counts.
    let text = text.strip_prefix("(Warning - ").and_then(|rest| rest.split_once("). ")).map_or(text, |(_, text)| text);
    let command = word(text);
    let (hazard, rest) = text.strip_prefix(command)?.strip_prefix("(): ")?.split_once(" hazard detected. ")?;
    if !command.starts_with("vkCmd") || word(hazard) != hazard || !hazard.contains("_AFTER_") {
        return None;
    }
    let (written, behind) = rest.strip_prefix(command)?.strip_prefix(" writes to ")?.split_once(", which was previously ")?;
    let (handle, name) = written.split_once('[')?;
    if !handle.contains("Vk") || !name.starts_with(NGX) || !name.ends_with(']') {
        return None;
    }
    let earlier = &behind[behind.find("vkCmd")?..];
    let by = word(earlier);
    if !earlier[by.len()..].starts_with(&format!("[{NGX}")) {
        return None;
    }
    // `[0]` is an index.
    let foreign_name = text.split('[').skip(1).any(|after| !after.starts_with(NGX) && !after.split(']').next().is_some_and(|i| !i.is_empty() && i.bytes().all(|b| b.is_ascii_digit())));
    if foreign_name || handles(text).any(|(handle, rest)| handle.is_none() || !rest.starts_with(&format!("[{NGX}"))) {
        return None;
    }
    Some((format!("{command} {hazard} behind {by}"), handles(handle).next()?.0?))
}

/// All the layer said in a stretch of time.
#[derive(Default)]
pub(crate) struct Heard {
    kept: Vec<Report>,
    /// Said during NVIDIA's call with a text of NGX's: as many as come, so that they push nothing out of the ring.
    aside: Vec<Report>,
    /// Pushed out of the ring unread.
    dropped: u64,
    /// Kinds the layer says it will not report again.
    limited: u64,
}

impl Heard {
    /// Gives back what goes into the ring.
    pub(crate) fn sorts_in(&mut self, report: Report) -> Option<Report> {
        self.limited += u64::from(report.text.contains("duplicate_message_limit"));
        if !report.in_nvidias_call || text_of_ngx(&report.text).is_none() {
            return Some(report);
        }
        self.aside.push(report);
        None
    }

    pub(crate) fn lost_one(&mut self) {
        self.dropped += 1;
    }

    pub(crate) fn with(mut self, ring: impl Iterator<Item = Report>) -> Self {
        self.kept.extend(ring);
        self
    }

    pub(crate) fn complete(&self) -> bool {
        self.dropped == 0 && self.limited == 0
    }

    /// Takes out the messages `which` names.
    pub(crate) fn take_out(&mut self, which: impl Fn(&Report) -> bool) -> Vec<Report> {
        let (out, kept) = std::mem::take(&mut self.kept).into_iter().partition(|m| which(m));
        self.kept = kept;
        out
    }

    /// For a test that excuses nothing. Each with its id in front: newer layers name a hazard there alone.
    pub(crate) fn all(self) -> Vec<String> {
        let lost = (!self.complete()).then(|| format!("{} messages were lost, {} kinds limited", self.dropped, self.limited));
        self.kept.into_iter().chain(self.aside).map(|r| format!("[{}] {}", r.id.1, r.text)).chain(lost).collect()
    }
}

/// When a message came: in the run of a list, which is raw command buffer `.0` with `.1` evaluates, or in none.
type List = Option<(u64, u64)>;

enum Said {
    NotJudged(String),
    /// What the line behind `RED ` begins with, and why.
    Red(&'static str, &'static str),
}

/// Every message of a test's run. What each is, is settled at the end, when all of ours is known.
#[derive(Default)]
pub(crate) struct Judge {
    reports: Vec<(Report, List)>,
    /// The raw handles of all the test and its backend made.
    ours: BTreeSet<u64>,
    /// Dropped by the ring, and kinds the layer stopped to report.
    lost: (u64, u64),
}

impl Judge {
    pub(crate) fn hears(&mut self, heard: Heard, list: List) {
        self.lost.0 += heard.dropped;
        self.lost.1 += heard.limited;
        self.reports.extend(heard.kept.into_iter().chain(heard.aside).map(|report| (report, list)));
    }

    pub(crate) fn knows_ours(&mut self, handles: impl IntoIterator<Item = u64>) {
        self.ours.extend(handles);
    }

    fn says(&self, report: &Report, list: List) -> Said {
        const OURS: &str = "names a handle of ours ";
        const WHOSE: &str = "cannot tell whose ";
        let buffers = |o: &&super::report::Object| o.kind == vk::ObjectType::COMMAND_BUFFER;
        // The list is ours by nature: only the one that is recorded may be named, and only as such.
        if report.objects.iter().filter(buffers).any(|o| list.is_none_or(|(raw, _)| raw != o.handle)) {
            return Said::Red(OURS, "another command buffer");
        }
        let others = || report.objects.iter().filter(|o| o.kind != vk::ObjectType::COMMAND_BUFFER);
        if others().map(|o| Some(o.handle)).chain(handles(&report.text).map(|(handle, _)| handle)).any(|handle| handle.is_some_and(|h| self.ours.contains(&h))) {
            return Said::Red(OURS, "");
        }
        if report.objects.is_empty() {
            return Said::Red(WHOSE, "no objects");
        }
        let Some((kind, written)) = text_of_ngx(&report.text) else { return Said::Red("", "") };
        if !others().any(|o| o.handle == written) || report.objects.iter().filter(buffers).count() != 1 {
            return Said::Red(WHOSE, "the objects are not complete");
        }
        let nvidias = |name: &String| name.starts_with(NGX);
        let why = if !report.id.1.starts_with("SYNC-HAZARD-") || report.id.0 == 0 {
            "not told as a synchronization hazard"
        } else if !others().all(|o| nvidias(&o.name)) {
            "an object without NVIDIA's name"
        } else if report.regions.is_empty() {
            "the current command has no region"
        } else if !report.regions.iter().chain(&report.queue_regions).all(nvidias) {
            "in a region that is not NVIDIA's"
        } else if !report.in_nvidias_call {
            "not during NVIDIA's call"
        } else if list.is_none_or(|(_, evaluates)| evaluates != 1) {
            "not in a list of one evaluate"
        } else {
            return Said::NotJudged(kind);
        };
        Said::Red("", why)
    }

    /// The lines of the result, and whether nothing is red.
    pub(crate) fn verdict(&self) -> (Vec<String>, bool) {
        // One kind of ours differs in its handles from message to message.
        let same = |text: &str| -> String { text.split("0x").enumerate().map(|(i, part)| if i == 0 { part } else { part.trim_start_matches(|c: char| c.is_ascii_hexdigit()) }).collect() };
        let (mut not_judged, mut red) = (BTreeMap::new(), BTreeMap::new());
        for (report, list) in &self.reports {
            match self.says(report, *list) {
                Said::NotJudged(kind) => not_judged.entry(kind).or_insert((0u64, report)).0 += 1,
                Said::Red(begins, why) => red.entry((begins, why, same(&report.text))).or_insert((0u64, report)).0 += 1,
            }
        }
        let [inside, reds] = [not_judged.values().map(|g| g.0).sum::<u64>(), red.values().map(|g| g.0).sum()];
        let mut lines = vec![match (inside, reds) {
            (0, _) => format!("{reds} messages"),
            (_, 0) => format!("{inside} hazards inside NVIDIA's library, not judged, and no other messages"),
            _ => format!("{inside} hazards inside NVIDIA's library, not judged, and {reds} other messages"),
        }];
        if self.lost != (0, 0) {
            lines.push(format!("LOST: {} messages were pushed out unread, the layer's limit ended the reports of {} kinds (set khronos_validation.enable_message_limit = false)", self.lost.0, self.lost.1));
        }
        for (kind, (times, first)) in &not_judged {
            let new = if KNOWN.contains(&kind.as_str()) { "" } else { "NEW KIND " };
            lines.push(format!("not judged, {new}{times}x {kind}, the first: {first} | {}", first.fields()));
        }
        for ((begins, why, _), (times, first)) in &red {
            let why = if why.is_empty() { String::new() } else { format!(" ({why})") };
            lines.push(format!("RED {begins}{times}x{why}: {first} | {}", first.fields()));
        }
        (lines, reds == 0 && self.lost == (0, 0))
    }
}
