//! One line of the log with the processors the system lets each kind of the frame's threads run on, read back from it: once when the placement is decided and once when the title's roles are known.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

use super::roles::Role;

/// The title's main thread, whose name every thread it starts inherits: the title names none itself.
pub(crate) const TITLE_COMM: &[u8] = b"title-main";
/// The layer's submission worker, cut to the kernel's 15 bytes.
pub(crate) const SUBMIT_COMM: &[u8] = b"vsv-vk-submit";
const REAPER_COMM: &[u8] = b"vsv-gpu-reaper";
const LATE_WAIT_COMM: &[u8] = b"vsv-late-wait";
const LIST_COMM_PREFIX: &[u8] = b"vsv-list-";

const _: () = assert!(SUBMIT_COMM.len() <= 15);
const _: () = assert!(REAPER_COMM.len() <= 15);
const _: () = assert!(LATE_WAIT_COMM.len() <= 15);
const _: () = assert!(LIST_COMM_PREFIX.len() <= 13);

/// The kinds of the line, in its order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Helpers,
    Recorders,
    Render,
    Submit,
    VkSubmit,
    Reaper,
    LateWait,
    TitleOthers,
}

const KINDS: [(Kind, &str); 8] = [
    (Kind::Helpers, "helpers"),
    (Kind::Recorders, "recorders"),
    (Kind::Render, "render"),
    (Kind::Submit, "submit"),
    (Kind::VkSubmit, "vsv-vk-submit"),
    (Kind::Reaper, "vsv-gpu-reaper"),
    (Kind::LateWait, "vsv-late-wait"),
    (Kind::TitleOthers, "title's others"),
];

/// Which kind a thread is, by its role, else by its name.
fn kind_of(role: Option<Role>, comm: &[u8]) -> Option<Kind> {
    match role {
        Some(Role::Recorder) => Some(Kind::Recorders),
        Some(Role::Render) => Some(Kind::Render),
        Some(Role::Submit) => Some(Kind::Submit),
        Some(Role::Audio) | None => match comm {
            TITLE_COMM => Some(Kind::TitleOthers),
            SUBMIT_COMM => Some(Kind::VkSubmit),
            REAPER_COMM => Some(Kind::Reaper),
            LATE_WAIT_COMM => Some(Kind::LateWait),
            _ if comm.starts_with(LIST_COMM_PREFIX) => Some(Kind::Helpers),
            _ => None,
        },
    }
}

/// Of each kind, how many threads hold which processors.
fn line(threads: impl IntoIterator<Item = (Kind, u64)>) -> String {
    let mut held: BTreeMap<Kind, BTreeMap<u64, u32>> = BTreeMap::new();
    for (kind, mask) in threads {
        *held.entry(kind).or_default().entry(mask).or_default() += 1;
    }
    let of = |kind: &Kind| match held.get(kind) {
        Some(masks) => masks.iter().map(|(&mask, count)| format!("{count} on {}", super::listed(mask))).collect::<Vec<_>>().join(" and "),
        None => "none yet".to_owned(),
    };
    KINDS.iter().map(|(kind, name)| format!("{name}: {}", of(kind))).collect::<Vec<_>>().join("; ")
}

fn threads(roles: &HashMap<u32, Role>) -> Vec<(Kind, u64)> {
    let Ok(tasks) = std::fs::read_dir("/proc/self/task") else { return Vec::new() };
    let of = |task: std::fs::DirEntry| {
        let tid = task.file_name().to_str()?.parse().ok()?;
        // One that ends meanwhile is left out.
        let comm = std::fs::read(task.path().join("comm")).ok()?;
        Some((kind_of(roles.get(&tid).copied(), comm.trim_ascii_end())?, super::held_by(tid)?))
    };
    tasks.flatten().filter_map(of).collect()
}

/// Says the line, `when`.
pub(super) fn say(when: &'static str) {
    let held = line(threads(&super::roles::known()));
    tracing::info!("thread placement: processors held {when} (VSV_HELPERS_ON {}): {held}", super::helpers::named());
}

/// Whether `roles` are all there will be: each of the frame's, and as many as at the look before, `last`.
fn complete(roles: &HashMap<u32, Role>, last: usize) -> bool {
    let each = [Role::Recorder, Role::Render, Role::Submit];
    each.iter().all(|role| roles.values().any(|of| of == role)) && roles.len() == last
}

/// A look at the roles, off the frame's threads, every few seconds: says the line once they are all known.
pub(crate) fn look() {
    /// How many roles the last look found; `None` once the line is said.
    static LAST: Mutex<Option<usize>> = Mutex::new(Some(0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let Some(before) = *last else { return };
    let roles = super::roles::known();
    *last = Some(roles.len()).filter(|_| !complete(&roles, before));
    if last.is_none() {
        say("once the title's roles are known");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_counts_each_kind_by_the_processors_it_holds() {
        let threads = [
            (None, &b"vsv-list-0"[..], 0b1100), (None, b"vsv-list-1", 0b1100), (None, b"vsv-list-2", 0b0011),
            (Some(Role::Recorder), TITLE_COMM, 0b0011), (Some(Role::Render), TITLE_COMM, 0b0011), (Some(Role::Submit), TITLE_COMM, 0b0011),
            (Some(Role::Audio), TITLE_COMM, 0b1111), (None, TITLE_COMM, 0b1111), (None, SUBMIT_COMM, 0b0011), (None, LATE_WAIT_COMM, 0b0011),
            (None, b"vesuvite-pipelines-0", 0b1100),
        ];
        let kinds = threads.into_iter().filter_map(|(role, comm, mask)| Some((kind_of(role, comm)?, mask)));
        assert_eq!(
            line(kinds),
            "helpers: 1 on 0-1 and 2 on 2-3; recorders: 1 on 0-1; render: 1 on 0-1; submit: 1 on 0-1; vsv-vk-submit: 1 on 0-1; \
             vsv-gpu-reaper: none yet; vsv-late-wait: 1 on 0-1; title's others: 2 on 0-3"
        );
    }

    #[test]
    fn the_roles_are_known_once_each_is_there_and_no_more_come() {
        let mut roles = HashMap::from([(1, Role::Render), (2, Role::Submit)]);
        assert!(!complete(&roles, 2), "nobody records yet");
        roles.insert(3, Role::Recorder);
        assert!(!complete(&roles, 2), "one came since the last look");
        assert!(complete(&roles, 3));
    }
}
