use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::fs::File;
use std::io::{self, Read};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::Mutex;

use crate::ccd::held::{SUBMIT_COMM, TITLE_COMM};
use crate::ccd::roles::Role;

const CLK_TCK: u64 = 100;
const STAT_FIRST_FIELD_AFTER_COMM: usize = 3;
const STAT_FIELD_STARTTIME: usize = 22;
const STAT_FIELD_PROCESSOR: usize = 39;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TaskStat {
    starttime: u64,
    processor: u32,
}

fn ascii_fields(bytes: &[u8]) -> impl Iterator<Item = &[u8]> {
    bytes.split(u8::is_ascii_whitespace).filter(|field| !field.is_empty())
}

fn parse_number<T: std::str::FromStr>(field: &[u8]) -> Option<T> {
    std::str::from_utf8(field).ok()?.parse().ok()
}

/// `starttime` and `processor` of one `/proc/<pid>/task/<tid>/stat`, counted from the last `)` byte because `comm` may hold spaces, parentheses and bytes that are not UTF-8.
fn parse_task_stat(stat: &[u8]) -> Option<TaskStat> {
    let after_comm = &stat[stat.iter().rposition(|&b| b == b')')? + 1..];
    let field = |number: usize| ascii_fields(after_comm).nth(number - STAT_FIRST_FIELD_AFTER_COMM);
    Some(TaskStat {
        starttime: parse_number(field(STAT_FIELD_STARTTIME)?)?,
        processor: parse_number(field(STAT_FIELD_PROCESSOR)?)?,
    })
}

/// The name in a `stat` line, between the first `(` and the last `)`.
fn comm(stat: &[u8]) -> Option<&[u8]> {
    let first = stat.iter().position(|&b| b == b'(')?;
    let last = stat.iter().rposition(|&b| b == b')')?;
    stat.get(first + 1..last)
}

/// Run and run-queue wait nanoseconds from a `schedstat` file.
fn parse_schedstat(text: &[u8]) -> Option<(u64, u64)> {
    let mut fields = ascii_fields(text);
    Some((parse_number(fields.next()?)?, parse_number(fields.next()?)?))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ThreadSample {
    tid: u32,
    starttime: u64,
    cpu: u32,
    run_ns: u64,
    wait_ns: u64,
    group: Group,
}

/// Whose work a thread does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Group {
    Recorders,
    Render,
    Submit,
    TitleJobs,
    Audio,
    Ours,
}

const GROUPS: [(Group, &str); 6] = [
    (Group::Recorders, "recorders"),
    (Group::Render, "render"),
    (Group::Submit, "submit"),
    (Group::TitleJobs, "title_jobs"),
    (Group::Audio, "audio"),
    (Group::Ours, "ours"),
];

/// The layer's audio threads, by the start of their names.
const AUDIO_COMMS: [&[u8]; 3] = [b"vesuvite XMA", b"audio-bus", b"spatial-audio"];

/// A thread's group: by the role it was seen in, else by its name. A title thread seen in none is one of its jobs.
fn group_of(role: Option<Role>, comm: &[u8]) -> Group {
    match role {
        Some(Role::Recorder) => Group::Recorders,
        Some(Role::Render) => Group::Render,
        Some(Role::Submit) => Group::Submit,
        Some(Role::Audio) => Group::Audio,
        None if comm == TITLE_COMM => Group::TitleJobs,
        None if comm == SUBMIT_COMM => Group::Submit,
        None if AUDIO_COMMS.iter().any(|name| comm.starts_with(name)) => Group::Audio,
        None => Group::Ours,
    }
}

/// The run, run-queue and blocked time of a set of threads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Bucket {
    run_ns: u64,
    wait_ns: u64,
    blocked_ns: u64,
    threads: u32,
}

impl Bucket {
    /// Adds a thread that lived `span_ns` of the window; what it neither ran nor waited for a processor it was blocked.
    fn add(&mut self, run_ns: u64, wait_ns: u64, span_ns: u64) {
        self.run_ns = self.run_ns.saturating_add(run_ns);
        self.wait_ns = self.wait_ns.saturating_add(wait_ns);
        self.blocked_ns = self.blocked_ns.saturating_add(span_ns.saturating_sub(run_ns).saturating_sub(wait_ns));
        self.threads += 1;
    }
}

/// What the process's threads ran and waited since the previous walk, by where each last ran and by whose work it does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SchedWindow {
    window_ms: u64,
    frames: u64,
    groups: [Bucket; GROUPS.len()],
    bg: Bucket,
    process: Bucket,
    other: Bucket,
}

impl SchedWindow {
    fn bucket_mut(&mut self, cpu: u32, split: Option<(u64, u64)>) -> &mut Bucket {
        let bit = 1u64.checked_shl(cpu).unwrap_or(0);
        match split {
            Some((bg, _)) if bg & bit != 0 => &mut self.bg,
            Some((_, process)) if process & bit != 0 => &mut self.process,
            _ => &mut self.other,
        }
    }
}

type Counters = HashMap<(u32, u64), (u64, u64)>;

/// Adds each thread's growth since `prev` to its bucket and makes `now` the next `prev`. A key is (tid, starttime), so a reused tid is a new thread: counted whole when born after `prev_ticks`, else only remembered.
fn fold(prev: &mut Counters, prev_ticks: Option<u64>, now_ticks: u64, now: &[ThreadSample], split: Option<(u64, u64)>) -> SchedWindow {
    let mut window = SchedWindow::default();
    let mut next = Counters::with_capacity(now.len());
    for s in now {
        let key = (s.tid, s.starttime);
        let base = match prev.get(&key) {
            Some(&base) => Some(base),
            None if prev_ticks.is_some_and(|ticks| s.starttime >= ticks) => Some((0, 0)),
            None => None,
        };
        next.insert(key, (s.run_ns, s.wait_ns));
        if let Some((run, wait)) = base {
            let (run, wait) = (s.run_ns.saturating_sub(run), s.wait_ns.saturating_sub(wait));
            let since = prev_ticks.map_or(s.starttime, |ticks| ticks.max(s.starttime));
            let span = now_ticks.saturating_sub(since) * (1_000_000_000 / CLK_TCK);
            window.bucket_mut(s.cpu, split).add(run, wait, span);
            window.groups[s.group as usize].add(run, wait, span);
        }
    }
    *prev = next;
    window
}

struct SchedState {
    at_ticks: Option<u64>,
    at_frame: u64,
    prev: Counters,
}

static STATE: Mutex<Option<SchedState>> = Mutex::new(None);

fn uptime_ticks() -> Option<u64> {
    let uptime = std::fs::read_to_string("/proc/uptime").ok()?;
    let seconds: f64 = uptime.split_whitespace().next()?.parse().ok()?;
    Some((seconds * CLK_TCK as f64) as u64)
}

/// One thread's sample from its two files; `None` when it ended between the reads or a file does not parse.
fn sample_task(tid: u32, role: Option<Role>, mut read: impl FnMut(&CStr) -> io::Result<Vec<u8>>) -> Option<ThreadSample> {
    let text = read(c"stat").ok()?;
    let stat = parse_task_stat(&text)?;
    let (run_ns, wait_ns) = parse_schedstat(&read(c"schedstat").ok()?)?;
    Some(ThreadSample { tid, starttime: stat.starttime, cpu: stat.processor, run_ns, wait_ns, group: group_of(role, comm(&text)?) })
}

/// Samples every tid in `tids`; `open` gives the reader of one task's files, so both files come from the same task.
fn collect_samples<R: FnMut(&CStr) -> io::Result<Vec<u8>>>(
    tids: impl IntoIterator<Item = u32>,
    roles: &HashMap<u32, Role>,
    mut open: impl FnMut(u32) -> Option<R>,
) -> Vec<ThreadSample> {
    tids.into_iter().filter_map(|tid| sample_task(tid, roles.get(&tid).copied(), open(tid)?)).collect()
}

fn open_task_dir(tid: u32) -> Option<OwnedFd> {
    let path = CString::new(format!("/proc/self/task/{tid}")).ok()?;
    let fd = unsafe { libc::open(path.as_ptr(), libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC) };
    (fd >= 0).then(|| unsafe { OwnedFd::from_raw_fd(fd) })
}

/// Reads `name` relative to an open task directory, so it is the same task however the tid is reused meanwhile.
fn read_at(dir: &OwnedFd, name: &CStr) -> io::Result<Vec<u8>> {
    let fd = unsafe { libc::openat(dir.as_raw_fd(), name.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let mut bytes = Vec::new();
    File::from(unsafe { OwnedFd::from_raw_fd(fd) }).read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn read_samples() -> Vec<ThreadSample> {
    let Ok(tasks) = std::fs::read_dir("/proc/self/task") else { return Vec::new() };
    let tids = tasks.flatten().filter_map(|task| task.file_name().to_str()?.parse::<u32>().ok());
    collect_samples(tids, &crate::ccd::roles::known(), |tid| {
        let dir = open_task_dir(tid)?;
        Some(move |name: &CStr| read_at(&dir, name))
    })
}

/// The window since the previous call; `None` on the first call (it only takes the baseline) or where `/proc` has no thread accounting.
pub(super) fn window() -> Option<SchedWindow> {
    let ticks = uptime_ticks()?;
    let samples = read_samples();
    if samples.is_empty() {
        return None;
    }
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.get_or_insert_with(|| SchedState { at_ticks: None, at_frame: 0, prev: Counters::new() });
    let mut window = fold(&mut state.prev, state.at_ticks, ticks, &samples, crate::ccd::split_processors());
    let frame = crate::queue::presented();
    window.frames = frame.saturating_sub(std::mem::replace(&mut state.at_frame, frame));
    let since = state.at_ticks.replace(ticks)?;
    window.window_ms = ticks.saturating_sub(since) * 1000 / CLK_TCK;
    count(&window);
    Some(window)
}

/// Adds the window to the capture's counters, `sched.{run,queued,blocked}_ns` by `group`.
fn count(window: &SchedWindow) {
    let registry = vesuvite_perf_format::registry();
    for (&(_, name), b) in GROUPS.iter().zip(&window.groups) {
        for (kind, ns) in [("sched.run_ns", b.run_ns), ("sched.queued_ns", b.wait_ns), ("sched.blocked_ns", b.blocked_ns)] {
            registry.counter_with_unit(kind, &[("group", name)], "ns").add(ns);
        }
    }
}

/// Each group's threads and their run, queued and blocked milliseconds a frame, all of its threads together.
fn format_groups(window: &SchedWindow) -> String {
    let per = |ns: u64| ns as f64 / 1_000_000.0 / window.frames.max(1) as f64;
    let groups: Vec<String> = GROUPS
        .iter()
        .zip(&window.groups)
        .map(|((_, name), b)| {
            format!("{name} n={} run={:.2} queued={:.2} blocked={:.2}", b.threads, per(b.run_ns), per(b.wait_ns), per(b.blocked_ns))
        })
        .collect();
    format!("frames={} ms_per_frame[{}]", window.frames, groups.join(" | "))
}

pub(super) fn format(window: &SchedWindow) -> String {
    let ms = |ns: u64| ns as f64 / 1_000_000.0;
    let bucket = |name: &str, b: &Bucket| format!("{name} run={:.1}ms rq={:.1}ms n={}", ms(b.run_ns), ms(b.wait_ns), b.threads);
    format!(
        "l0_sched: window_ms={} sched[{} | {} | {}] last_cpu_approx {}",
        window.window_ms,
        bucket("bg", &window.bg),
        bucket("proc", &window.process),
        bucket("other", &window.other),
        format_groups(window),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stat_line(comm: &[u8]) -> Vec<u8> {
        let fields: Vec<String> = (STAT_FIRST_FIELD_AFTER_COMM..=52)
            .map(|n| if n == STAT_FIRST_FIELD_AFTER_COMM { "S".to_string() } else { n.to_string() })
            .collect();
        [b"4242 (", comm, b") ", fields.join(" ").as_bytes()].concat()
    }

    fn thread(tid: u32, starttime: u64, cpu: u32, run_ns: u64, wait_ns: u64) -> ThreadSample {
        ThreadSample { tid, starttime, cpu, run_ns, wait_ns, group: Group::Ours }
    }

    #[test]
    fn stat_parse_after_last_paren_with_spaces_and_parens_in_comm() {
        for comm in ["vesuvite", "we ird", "a) (b", "x) 1 2 3 (y)"] {
            let got = parse_task_stat(&stat_line(comm.as_bytes())).expect(comm);
            assert_eq!(got, TaskStat { starttime: 22, processor: 39 }, "proc(5) fields 22 and 39 of {comm:?}");
        }
        assert_eq!(parse_task_stat(b"4242 no comm S 1 2 3"), None);
        assert_eq!(parse_task_stat(b"4242 (short) S 1 2 3"), None, "a line too short for field 39");
        assert_eq!(parse_schedstat(b"123456 789 42\n"), Some((123_456, 789)));
        assert_eq!(parse_schedstat(b"123456"), None);
    }

    #[test]
    fn non_utf8_comm_does_not_drop_a_live_thread() {
        let comm: &[u8] = b"\xff\xfe w\x80rk) (\xc3\x28 er)\xed\xa0\x80";
        assert!(String::from_utf8(comm.to_vec()).is_err(), "the comm is not UTF-8");
        let line = stat_line(comm);
        assert_eq!(parse_task_stat(&line), Some(TaskStat { starttime: 22, processor: 39 }));
        let samples = collect_samples([7], &HashMap::new(), |_| {
            let line = line.clone();
            Some(move |name: &CStr| match name.to_bytes() {
                b"stat" => Ok(line.clone()),
                _ => Ok(b"1500 20 3\n".to_vec()),
            })
        });
        assert_eq!(samples, [thread(7, 22, 39, 1_500, 20)], "the thread is sampled, not dropped");
    }

    #[test]
    fn thread_gone_between_stat_and_schedstat_is_skipped_without_losing_the_rest() {
        type Reader = Box<dyn FnMut(&CStr) -> io::Result<Vec<u8>>>;
        let line = stat_line(b"vesuvite");
        let live = |line: Vec<u8>| -> Reader {
            Box::new(move |name: &CStr| Ok(if name.to_bytes() == b"stat" { line.clone() } else { b"9 8 7".to_vec() }))
        };
        let samples = collect_samples([1, 2, 3, 4, 5], &HashMap::new(), |tid| -> Option<Reader> {
            match tid {
                2 => {
                    let line = line.clone();
                    Some(Box::new(move |name: &CStr| match name.to_bytes() {
                        b"stat" => Ok(line.clone()),
                        _ => Err(io::Error::from_raw_os_error(libc::ESRCH)),
                    }))
                }
                3 => None,
                4 => Some(Box::new(|_: &CStr| Err(io::Error::from_raw_os_error(libc::ENOENT)))),
                _ => Some(live(line.clone())),
            }
        });
        let tids: Vec<u32> = samples.iter().map(|s| s.tid).collect();
        assert_eq!(tids, [1, 5], "threads that ended between the reads, or before the open, are skipped");
        assert!(samples.iter().all(|s| (s.run_ns, s.wait_ns) == (9, 8)));
    }

    #[test]
    fn sched_slot_never_overwrites_an_unread_window() {
        use crate::host::linux::stats::SchedSlot;
        let mut slot = SchedSlot::<u32>::new();
        assert_eq!(slot.tick(false), (None, false), "a host without the accounting never walks");
        assert_eq!(slot.tick(true), (None, true));
        assert_eq!(slot.tick(true), (None, false), "one walk at a time");
        slot.finish(None);
        assert_eq!(slot.tick(true), (None, true), "a walk that made no window is retried");
        slot.finish(Some(7));
        assert_eq!(slot.tick(true), (Some(7), true), "the window waiting is taken before the next walk starts");
        assert_eq!(slot.tick(true), (None, false));
        slot.finish(Some(8));
        assert_eq!(slot.tick(false), (Some(8), false));
        assert_eq!(slot.tick(false), (None, false), "a window is printed once");
    }

    #[test]
    fn sched_walk_guard_releases_slot_and_counts_fault_on_panic() {
        use crate::host::linux::stats::{SCHED_WALK_FAILED, SchedSlot, run_sched_walk_with};
        let slot = std::sync::Mutex::new(SchedSlot::<u32>::new());
        assert_eq!(slot.lock().unwrap().tick(true), (None, true));
        let before = SCHED_WALK_FAILED.get();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_sched_walk_with(
                || -> Option<u32> { panic!("boom") },
                |w| slot.lock().unwrap().finish(w),
                || {
                    SCHED_WALK_FAILED.hit();
                    slot.lock().unwrap().finish(None);
                },
            );
        }));
        assert!(panicked.is_err(), "worker panic propagates instead of being silently swallowed");
        assert_eq!(SCHED_WALK_FAILED.get(), before + 1, "worker panic records a fault");
        assert_eq!(slot.lock().unwrap().tick(true), (None, true), "guard released the walk slot for future ticks");
    }

    #[test]
    fn sched_deltas_keyed_by_tid_starttime_skip_reused_tid() {
        let split = Some((0b0001, 0b1111));
        let mut prev = Counters::new();
        let first = [thread(10, 100, 0, 5_000, 1), thread(11, 100, 0, 1_000, 0), thread(20, 90, 0, 1_000, 10)];
        assert_eq!(fold(&mut prev, None, 500, &first, split), SchedWindow::default(), "the first walk is only a baseline");
        assert_eq!(prev.len(), 3);
        let second = [
            thread(10, 520, 2, 700, 50),
            thread(11, 400, 0, 9_000, 9_000),
            thread(13, 450, 0, 4_000, 4_000),
            thread(20, 90, 0, 1_600, 15),
        ];
        let got = fold(&mut prev, Some(500), 600, &second, split);
        assert_eq!(got.bg, Bucket { run_ns: 600, wait_ns: 5, blocked_ns: 1_000_000_000 - 605, threads: 1 }, "only the thread seen before is a delta");
        assert_eq!(got.process, Bucket { run_ns: 700, wait_ns: 50, blocked_ns: 800_000_000 - 750, threads: 1 }, "a tid reused after the walk counts whole");
        assert_eq!(got.other, Bucket::default(), "a reused tid started before the walk and an unseen old thread are skipped");
        assert!(!prev.contains_key(&(10, 100)) && !prev.contains_key(&(11, 100)), "vanished threads are forgotten");
        let third = [thread(11, 400, 0, 9_100, 9_050), thread(13, 450, 3, 4_500, 4_000)];
        let got = fold(&mut prev, Some(600), 700, &third, split);
        assert_eq!(got.bg, Bucket { run_ns: 100, wait_ns: 50, blocked_ns: 1_000_000_000 - 150, threads: 1 }, "the skipped thread counts from the next walk");
        assert_eq!(got.process, Bucket { run_ns: 500, wait_ns: 0, blocked_ns: 1_000_000_000 - 500, threads: 1 });
    }

    #[test]
    fn threads_group_by_role_then_by_name() {
        assert!(GROUPS.iter().enumerate().all(|(at, (group, _))| *group as usize == at), "a group's bucket is its place");
        for (role, name, group) in [
            (Some(Role::Recorder), "title-main", Group::Recorders),
            (Some(Role::Render), "title-main", Group::Render),
            (Some(Role::Submit), "title-main", Group::Submit),
            (Some(Role::Audio), "title-main", Group::Audio),
            (None, "title-main", Group::TitleJobs),
            (None, "vsv-vk-submit", Group::Submit),
            (None, "vesuvite XMA decode", Group::Audio),
            (None, "dstorage 3", Group::Ours),
            (None, "vsv-gpu-reaper", Group::Ours),
        ] {
            assert_eq!(group_of(role, name.as_bytes()), group, "{role:?} {name}");
        }
        assert_eq!(comm(b"42 (a) (b) S 1"), Some(&b"a) (b"[..]));
    }

    #[test]
    fn a_window_says_each_groups_time_per_frame() {
        let mut prev = Counters::new();
        let recorder = |run_ns, wait_ns| ThreadSample { group: Group::Recorders, ..thread(1, 10, 0, run_ns, wait_ns) };
        fold(&mut prev, None, 100, &[recorder(0, 0)], None);
        let mut window = fold(&mut prev, Some(100), 110, &[recorder(60_000_000, 20_000_000)], None);
        window.frames = 2;
        let line = format(&window);
        assert!(line.contains("frames=2 ms_per_frame[recorders n=1 run=30.00 queued=10.00 blocked=10.00 | render n=0"), "{line}");
    }

    #[test]
    fn cpu_outside_masks_buckets_other() {
        let split = Some((0b0011, 0b0111_1111));
        let mut window = SchedWindow::default();
        for cpu in [1, 5, 9, 70] {
            window.bucket_mut(cpu, split).add(10, 1, 11);
        }
        assert_eq!(window.bg.threads, 1, "cpu 1 is a background processor");
        assert_eq!(window.process.threads, 1, "cpu 5 is the process's, not the background's");
        assert_eq!(window.other, Bucket { run_ns: 20, wait_ns: 2, blocked_ns: 0, threads: 2 }, "cpu 9 is out of both masks, cpu 70 is beyond them");
        let mut unsplit = SchedWindow::default();
        for cpu in [0, 1, 63] {
            unsplit.bucket_mut(cpu, None).add(10, 1, 11);
        }
        assert_eq!(unsplit.other.threads, 3, "without a split every thread is other");
        assert_eq!((unsplit.bg.threads, unsplit.process.threads), (0, 0));
    }
}
