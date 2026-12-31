use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use crate::model::{CommandSpec, Event, ExitInfo, VesuvitePaths, LogLevel, LogLine, LogStream, Sink};
use crate::prewarm::{PrewarmParser, level_of, strip_ansi};
use crate::refusal;

const PROGRESS_THROTTLE: Duration = Duration::from_millis(100);
const WAIT_POLL_INTERVAL: Duration = Duration::from_millis(100);
const RELAUNCH_POLL_INTERVAL: Duration = Duration::from_millis(50);
const KILLED_POLL_INTERVAL: Duration = Duration::from_millis(5);
const READER_DRAIN_TIMEOUT: Duration = Duration::from_millis(500);
const CAPTURE_TIMEOUT_DRAIN: Duration = Duration::from_millis(200);

#[cfg(unix)]
#[derive(Clone)]
struct ProcessGroup {
    pgid: libc::pid_t,
}

#[cfg(unix)]
impl ProcessGroup {
    fn attach(child: &mut Child) -> io::Result<Option<Self>> {
        Ok(libc::pid_t::try_from(child.id())
            .ok()
            .filter(|&pgid| pgid > 0)
            .map(|pgid| Self { pgid }))
    }

    fn is_alive(&self) -> bool {
        let rc = unsafe { libc::kill(-self.pgid, 0) };
        rc == 0 || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }

    fn kill(&self) -> io::Result<()> {
        let rc = unsafe { libc::kill(-self.pgid, libc::SIGKILL) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ESRCH) {
            Ok(())
        } else {
            Err(err)
        }
    }

    fn set_low_priority(&self) -> io::Result<()> {
        let rc = unsafe { libc::setpriority(libc::PRIO_PGRP, self.pgid as libc::id_t, 10) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ESRCH) {
            Ok(())
        } else {
            Err(err)
        }
    }
}

#[cfg(any(windows, test))]
fn nt_resume_error(status: i32) -> io::Error {
    io::Error::other(format!("NtResumeProcess failed: 0x{:08x}", status as u32))
}

#[cfg(any(windows, test))]
fn attach_suspended_with<C, G, A, R, T, K>(
    child: &mut C,
    attach: A,
    resume: R,
    terminate_group: T,
    kill_and_reap: K,
) -> io::Result<G>
where
    A: FnOnce(&C) -> io::Result<G>,
    R: FnOnce(&C) -> i32,
    T: FnOnce(&G),
    K: FnOnce(&mut C),
{
    let group = match attach(child) {
        Ok(group) => group,
        Err(err) => {
            kill_and_reap(child);
            return Err(err);
        }
    };
    let status = resume(child);
    if status < 0 {
        terminate_group(&group);
        kill_and_reap(child);
        return Err(nt_resume_error(status));
    }
    Ok(group)
}

#[cfg(windows)]
mod win_job {
    use std::ffi::c_void;
    use std::io;
    use std::mem::size_of;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;
    use std::ptr;

    pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    pub const CREATE_SUSPENDED: u32 = 0x0000_0004;
    const JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION: i32 = 1;

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicAccountingInformation {
        total_user_time: i64,
        total_kernel_time: i64,
        this_period_total_user_time: i64,
        this_period_total_kernel_time: i64,
        total_page_fault_count: u32,
        total_processes: u32,
        active_processes: u32,
        total_terminated_processes: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(attributes: *const c_void, name: *const u16) -> *mut c_void;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        fn QueryInformationJobObject(
            job: *mut c_void,
            class: i32,
            info: *mut c_void,
            len: u32,
            ret_len: *mut u32,
        ) -> i32;
        fn TerminateJobObject(job: *mut c_void, exit_code: u32) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtResumeProcess(process: *mut c_void) -> i32;
    }

    pub fn resume_process(child: &Child) -> i32 {
        unsafe { NtResumeProcess(child.as_raw_handle()) }
    }

    pub struct JobHandle(*mut c_void);

    unsafe impl Send for JobHandle {}
    unsafe impl Sync for JobHandle {}

    impl JobHandle {
        pub fn attach(child: &Child) -> io::Result<Self> {
            let handle = unsafe { CreateJobObjectW(ptr::null(), ptr::null()) };
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }
            let job = Self(handle);
            let ok = unsafe { AssignProcessToJobObject(job.0, child.as_raw_handle()) };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(job)
        }

        pub fn active_processes(&self) -> io::Result<u32> {
            let mut info = JobObjectBasicAccountingInformation::default();
            let ok = unsafe {
                QueryInformationJobObject(
                    self.0,
                    JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION,
                    ptr::from_mut(&mut info).cast::<c_void>(),
                    size_of::<JobObjectBasicAccountingInformation>() as u32,
                    ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(info.active_processes)
        }

        pub fn terminate(&self) -> io::Result<()> {
            let ok = unsafe { TerminateJobObject(self.0, 1) };
            if ok == 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }
    }

    impl Drop for JobHandle {
        fn drop(&mut self) {
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
}

#[cfg(windows)]
#[derive(Clone)]
struct ProcessGroup {
    job: Arc<win_job::JobHandle>,
}

#[cfg(windows)]
impl ProcessGroup {
    fn attach(child: &mut Child) -> io::Result<Option<Self>> {
        let job = attach_suspended_with(
            child,
            win_job::JobHandle::attach,
            win_job::resume_process,
            |job| {
                let _ = job.terminate();
            },
            |child| {
                let _ = child.kill();
                let _ = child.wait();
            },
        )?;
        Ok(Some(Self { job: Arc::new(job) }))
    }

    fn is_alive(&self) -> bool {
        self.job.active_processes().is_ok_and(|n| n > 0)
    }

    fn kill(&self) -> io::Result<()> {
        match self.job.terminate() {
            Ok(()) => Ok(()),
            Err(_) if !self.is_alive() => Ok(()),
            Err(err) => Err(err),
        }
    }
}

#[cfg(not(any(unix, windows)))]
#[derive(Clone)]
struct ProcessGroup;

#[cfg(not(any(unix, windows)))]
impl ProcessGroup {
    fn attach(_child: &mut Child) -> io::Result<Option<Self>> {
        Ok(None)
    }

    fn is_alive(&self) -> bool {
        false
    }

    fn kill(&self) -> io::Result<()> {
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobKind {
    Prepare,
    Game,
}

#[derive(Clone)]
pub struct ChildHandle {
    child: Arc<Mutex<Child>>,
    pid: u32,
    group: Option<ProcessGroup>,
    killed_by_launcher: Arc<AtomicBool>,
    waiter: Arc<Mutex<Option<Thread>>>,
    exited: Arc<(Mutex<bool>, Condvar)>,
    events_flushed: Arc<(Mutex<bool>, Condvar)>,
}

impl ChildHandle {
    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn set_low_priority(&self) -> io::Result<()> {
        #[cfg(unix)]
        {
            let done = self.exited.0.lock().unwrap_or_else(|e| e.into_inner());
            if *done {
                return Ok(());
            }
            if let Some(group) = &self.group {
                return group.set_low_priority();
            }
            let rc = unsafe { libc::setpriority(libc::PRIO_PROCESS, self.pid as libc::id_t, 10) };
            if rc == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ESRCH) {
                Ok(())
            } else {
                Err(err)
            }
        }
        #[cfg(not(unix))]
        {
            Ok(())
        }
    }

    pub fn kill(&self) -> io::Result<()> {
        let mut group_res = Ok(());
        {
            let done = self.exited.0.lock().unwrap_or_else(|e| e.into_inner());
            if *done {
                return Ok(());
            }
            self.killed_by_launcher.store(true, Ordering::SeqCst);
            if let Some(group) = &self.group {
                group_res = group.kill();
            }
        }
        let child_res = {
            let mut child = self.child.lock().unwrap_or_else(|e| e.into_inner());
            match child.kill() {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == io::ErrorKind::InvalidInput => Ok(()),
                Err(_) if child.try_wait().ok().flatten().is_some() => Ok(()),
                Err(_) if self.group.is_some() && group_res.is_ok() => Ok(()),
                Err(e) => Err(e),
            }
        };
        if let Some(waiter) = self
            .waiter
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            waiter.unpark();
        }
        group_res.and(child_res)
    }

    pub fn kill_and_wait(&self, timeout: Duration) -> bool {
        let _ = self.kill();
        let (lock, cv) = &*self.events_flushed;
        let deadline = Instant::now() + timeout;
        let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return false;
            }
            let (guard, res) = cv
                .wait_timeout(done, rem)
                .unwrap_or_else(|e| e.into_inner());
            done = guard;
            if res.timed_out() && !*done {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GateState {
    Pending,
    Go,
    Abort,
}

fn wait_for_start(gate: &(Mutex<GateState>, Condvar)) -> bool {
    let (lock, cv) = gate;
    let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
    while *state == GateState::Pending {
        state = cv.wait(state).unwrap_or_else(|e| e.into_inner());
    }
    *state == GateState::Go
}

fn release_start(gate: &(Mutex<GateState>, Condvar), next: GateState) {
    let (lock, cv) = gate;
    let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
    *state = next;
    cv.notify_all();
}

fn abort_spawn(
    child: &Mutex<Child>,
    group: Option<&ProcessGroup>,
    gate: &(Mutex<GateState>, Condvar),
) {
    if let Some(g) = group {
        let _ = g.kill();
    }
    {
        let mut guard = child.lock().unwrap_or_else(|e| e.into_inner());
        let _ = guard.kill();
        let _ = guard.wait();
    }
    release_start(gate, GateState::Abort);
}

struct ReaderDone {
    remaining: Mutex<usize>,
    cv: Condvar,
}

impl ReaderDone {
    fn new(count: usize) -> Arc<Self> {
        Arc::new(Self {
            remaining: Mutex::new(count),
            cv: Condvar::new(),
        })
    }

    fn finish_one(&self) {
        let mut rem = self.remaining.lock().unwrap_or_else(|e| e.into_inner());
        *rem = rem.saturating_sub(1);
        if *rem == 0 {
            self.cv.notify_all();
        }
    }

    fn wait_timeout(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut rem = self.remaining.lock().unwrap_or_else(|e| e.into_inner());
        while *rem > 0 {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            let (guard, res) = self
                .cv
                .wait_timeout(rem, left)
                .unwrap_or_else(|e| e.into_inner());
            rem = guard;
            if res.timed_out() && *rem > 0 {
                return false;
            }
        }
        true
    }
}

struct DoneGuard(Arc<ReaderDone>);

impl Drop for DoneGuard {
    fn drop(&mut self) {
        self.0.finish_one();
    }
}

struct SignalGuard(Arc<(Mutex<bool>, Condvar)>);

impl Drop for SignalGuard {
    fn drop(&mut self) {
        let (lock, cv) = &*self.0;
        let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        cv.notify_all();
    }
}

struct PrewarmState {
    parser: PrewarmParser,
    last_emit: Option<Instant>,
    emitted_seq: u64,
}

impl PrewarmState {
    fn new() -> Self {
        Self {
            parser: PrewarmParser::new(),
            last_emit: None,
            emitted_seq: 0,
        }
    }

    fn flush_progress(&mut self, sink: &Sink) {
        let seq = self.parser.seq();
        if seq > self.emitted_seq {
            self.emitted_seq = seq;
            self.last_emit = Some(Instant::now());
            sink.send(Event::PrewarmProgress(self.parser.progress().clone()));
        }
    }
}

struct LogWriter {
    file: Option<File>,
    failed: bool,
}

impl LogWriter {
    fn open(path: Option<PathBuf>) -> (Self, Option<LogLine>) {
        let Some(path) = path else {
            return (
                Self {
                    file: None,
                    failed: false,
                },
                None,
            );
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fs::create_dir_all(parent);
        }
        match OpenOptions::new().create(true).append(true).open(&path) {
            Ok(file) => (
                Self {
                    file: Some(file),
                    failed: false,
                },
                None,
            ),
            Err(err) => (
                Self {
                    file: None,
                    failed: true,
                },
                Some(LogLine {
                    stream: LogStream::Stderr,
                    level: LogLevel::Plain,
                    text: format!("unable to open log file {}: {err}", path.display()),
                }),
            ),
        }
    }

    fn write_line(&mut self, stream: LogStream, text: &str, kind: JobKind, sink: &Sink) {
        let Some(file) = self.file.as_mut() else {
            return;
        };
        let tag = match stream {
            LogStream::Stdout => "[out]",
            LogStream::Stderr => "[err]",
        };
        if let Err(err) = writeln!(file, "{tag} {text}")
            && !self.failed
        {
            self.failed = true;
            self.file = None;
            send_line(
                kind,
                sink,
                LogLine {
                    stream: LogStream::Stderr,
                    level: LogLevel::Plain,
                    text: format!("log write failed: {err}"),
                },
            );
        }
    }
}

fn send_line(kind: JobKind, sink: &Sink, line: LogLine) {
    match kind {
        JobKind::Prepare => sink.send(Event::PrewarmLine(line)),
        JobKind::Game => sink.send(Event::GameLine(line)),
    }
}

struct ReaderCtx {
    /// The game's last line that may say why it refused its start.
    sentence: Arc<Mutex<Option<String>>>,
    name: &'static str,
    stream: LogStream,
    kind: JobKind,
    started: Instant,
    prewarm: Option<Arc<Mutex<PrewarmState>>>,
    log: Arc<Mutex<LogWriter>>,
    sink: Sink,
    gate: Arc<(Mutex<GateState>, Condvar)>,
    readers_done: Arc<ReaderDone>,
    detached: Arc<AtomicBool>,
}

fn spawn_reader<R: Read + Send + 'static>(
    pipe: R,
    ctx: ReaderCtx,
) -> io::Result<thread::JoinHandle<()>> {
    thread::Builder::new()
        .name(ctx.name.to_owned())
        .spawn(move || {
            let _done_guard = DoneGuard(ctx.readers_done);
            if !wait_for_start(&ctx.gate) {
                return;
            }
            let mut reader = BufReader::new(pipe);
            let mut buf = Vec::new();
            loop {
                buf.clear();
                match reader.read_until(b'\n', &mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
                if ctx.detached.load(Ordering::Acquire) {
                    break;
                }
                let raw = String::from_utf8_lossy(&buf);
                let trimmed = raw.trim_end_matches(['\r', '\n']);
                if let Some(prewarm_arc) = ctx.prewarm.as_ref() {
                    let now_ms = ctx.started.elapsed().as_millis() as u64;
                    let text = {
                        let mut state = prewarm_arc.lock().unwrap_or_else(|e| e.into_inner());
                        let had_v3 = state.parser.progress().v3_store_dir.is_some();
                        let (line, changed) = state.parser.feed(ctx.stream, trimmed, now_ms);
                        if !had_v3
                            && let Some(dir) = state.parser.progress().v3_store_dir.clone()
                            && !crate::prewarm::is_temp_shard_store_dir(&dir)
                            && let Some(id) = crate::cache_probe::read_store_identity(&dir)
                        {
                            state.parser.set_v3_store_identity(id);
                        }
                        let text = line.text.clone();
                        if !ctx.detached.load(Ordering::Acquire) {
                            send_line(ctx.kind, &ctx.sink, line);
                            if changed {
                                let seq = state.parser.seq();
                                let force = state.parser.is_finished();
                                let due = state
                                    .last_emit
                                    .is_none_or(|t| t.elapsed() >= PROGRESS_THROTTLE);
                                if seq > state.emitted_seq && (force || due) {
                                    state.emitted_seq = seq;
                                    state.last_emit = Some(Instant::now());
                                    ctx.sink.send(Event::PrewarmProgress(
                                        state.parser.progress().clone(),
                                    ));
                                }
                            }
                        }
                        text
                    };
                    ctx.log
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .write_line(ctx.stream, &text, ctx.kind, &ctx.sink);
                } else {
                    let text = strip_ansi(trimmed).into_owned();
                    let level = match ctx.stream {
                        LogStream::Stderr => level_of(&text),
                        LogStream::Stdout => LogLevel::Plain,
                    };
                    ctx.log
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .write_line(ctx.stream, &text, ctx.kind, &ctx.sink);
                    if !ctx.detached.load(Ordering::Acquire) {
                        let line = LogLine {
                            stream: ctx.stream,
                            level,
                            text,
                        };
                        if refusal::may_be_sentence(&line) {
                            let last = line.text.trim().to_owned();
                            *ctx.sentence.lock().unwrap_or_else(|e| e.into_inner()) = Some(last);
                        }
                        send_line(ctx.kind, &ctx.sink, line);
                    }
                }
            }
            if !ctx.detached.load(Ordering::Acquire)
                && let Some(prewarm_arc) = ctx.prewarm.as_ref()
            {
                let mut state = prewarm_arc.lock().unwrap_or_else(|e| e.into_inner());
                state.flush_progress(&ctx.sink);
            }
        })
}

fn spawn_command(
    spec: &CommandSpec,
    new_group: bool,
    prepare_pdeathsig: bool,
    low_priority: bool,
) -> io::Result<Child> {
    let mut attempt = 0u8;
    loop {
        let mut cmd = spec.to_command();
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            unsafe {
                cmd.pre_exec(move || {
                    if new_group && libc::setpgid(0, 0) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    if prepare_pdeathsig {
                        #[cfg(target_os = "linux")]
                        let _ = libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                    }
                    if low_priority {
                        let _ = libc::setpriority(libc::PRIO_PROCESS, 0, 10);
                    }
                    Ok(())
                });
            }
        }
        #[cfg(windows)]
        {
            let _ = (prepare_pdeathsig, low_priority);
            if new_group {
                use std::os::windows::process::CommandExt;
                // CommandExt::creation_flags replaces CommandSpec::to_command's CREATE_NO_WINDOW.
                cmd.creation_flags(win_job::CREATE_NO_WINDOW | win_job::CREATE_SUSPENDED);
            }
        }
        #[cfg(not(any(unix, windows)))]
        let _ = (new_group, prepare_pdeathsig, low_priority);
        match cmd.spawn() {
            Ok(child) => return Ok(child),
            Err(err) if err.kind() == io::ErrorKind::ExecutableFileBusy && attempt < 5 => {
                attempt += 1;
                thread::sleep(Duration::from_millis(5 * u64::from(attempt)));
            }
            Err(err) => return Err(err),
        }
    }
}

pub fn spawn(
    kind: JobKind,
    spec: &CommandSpec,
    log_file: Option<PathBuf>,
    veprof: Option<PathBuf>,
    sink: Sink,
) -> io::Result<ChildHandle> {
    let new_group = kind == JobKind::Game || (cfg!(unix) && kind == JobKind::Prepare);
    let mut child = spawn_command(spec, new_group, kind == JobKind::Prepare, false)?;
    let pid = child.id();
    let group = if new_group {
        ProcessGroup::attach(&mut child)?
    } else {
        None
    };
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let started = Instant::now();

    let (log_writer, log_err) = LogWriter::open(log_file);
    let log = Arc::new(Mutex::new(log_writer));
    let prewarm = (kind == JobKind::Prepare).then(|| Arc::new(Mutex::new(PrewarmState::new())));
    let gate = Arc::new((Mutex::new(GateState::Pending), Condvar::new()));
    let reader_count = usize::from(stdout.is_some()) + usize::from(stderr.is_some());
    let readers_done = ReaderDone::new(reader_count);
    let detached = Arc::new(AtomicBool::new(false));
    let sentence = Arc::new(Mutex::new(None));

    let child_arc = Arc::new(Mutex::new(child));
    let killed = Arc::new(AtomicBool::new(false));
    let waiter = Arc::new(Mutex::new(None));
    let exited = Arc::new((Mutex::new(false), Condvar::new()));
    let events_flushed = Arc::new((Mutex::new(false), Condvar::new()));

    let out_thread = match stdout
        .map(|pipe| {
            spawn_reader(
                pipe,
                ReaderCtx {
                    sentence: Arc::clone(&sentence),
                    name: "vesuvite-out",
                    stream: LogStream::Stdout,
                    kind,
                    started,
                    prewarm: prewarm.clone(),
                    log: Arc::clone(&log),
                    sink: Arc::clone(&sink),
                    gate: Arc::clone(&gate),
                    readers_done: Arc::clone(&readers_done),
                    detached: Arc::clone(&detached),
                },
            )
        })
        .transpose()
    {
        Ok(thread) => thread,
        Err(err) => {
            abort_spawn(&child_arc, group.as_ref(), &gate);
            return Err(err);
        }
    };

    let err_thread = match stderr
        .map(|pipe| {
            spawn_reader(
                pipe,
                ReaderCtx {
                    sentence: Arc::clone(&sentence),
                    name: "vesuvite-err",
                    stream: LogStream::Stderr,
                    kind,
                    started,
                    prewarm: prewarm.clone(),
                    log: Arc::clone(&log),
                    sink: Arc::clone(&sink),
                    gate: Arc::clone(&gate),
                    readers_done: Arc::clone(&readers_done),
                    detached: Arc::clone(&detached),
                },
            )
        })
        .transpose()
    {
        Ok(thread) => thread,
        Err(err) => {
            abort_spawn(&child_arc, group.as_ref(), &gate);
            if let Some(t) = out_thread {
                let _ = t.join();
            }
            return Err(err);
        }
    };

    let handle = ChildHandle {
        child: Arc::clone(&child_arc),
        pid,
        group: group.clone(),
        killed_by_launcher: Arc::clone(&killed),
        waiter: Arc::clone(&waiter),
        exited: Arc::clone(&exited),
        events_flushed: Arc::clone(&events_flushed),
    };

    let wait_gate = Arc::clone(&gate);
    let wait_sink = Arc::clone(&sink);
    let wait_child = Arc::clone(&child_arc);
    let wait_group = group.clone();
    let wait_spawn = thread::Builder::new()
        .name("vesuvite-wait".to_owned())
        .spawn(move || {
            let _flushed_guard = SignalGuard(events_flushed);
            *waiter.lock().unwrap_or_else(|e| e.into_inner()) = Some(thread::current());
            if !wait_for_start(&wait_gate) {
                *waiter.lock().unwrap_or_else(|e| e.into_inner()) = None;
                return;
            }
            let status = loop {
                let step = {
                    let mut guard = wait_child.lock().unwrap_or_else(|e| e.into_inner());
                    guard.try_wait()
                };
                match step {
                    Ok(Some(status)) => break Some(status),
                    Ok(None) => {
                        let poll = if killed.load(Ordering::SeqCst) {
                            KILLED_POLL_INTERVAL
                        } else {
                            WAIT_POLL_INTERVAL
                        };
                        thread::park_timeout(poll);
                    }
                    Err(_) => break None,
                }
            };
            if let Some(group) = &wait_group
                && (kind == JobKind::Game || killed.load(Ordering::SeqCst))
            {
                while group.is_alive() {
                    let poll = if killed.load(Ordering::SeqCst) {
                        let _ = group.kill();
                        KILLED_POLL_INTERVAL
                    } else {
                        RELAUNCH_POLL_INTERVAL
                    };
                    thread::park_timeout(poll);
                }
            }
            *waiter.lock().unwrap_or_else(|e| e.into_inner()) = None;
            {
                let (lock, cv) = &*exited;
                let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                *done = true;
                cv.notify_all();
            }

            if readers_done.wait_timeout(READER_DRAIN_TIMEOUT) {
                if let Some(t) = out_thread {
                    let _ = t.join();
                }
                if let Some(t) = err_thread {
                    let _ = t.join();
                }
            } else {
                detached.store(true, Ordering::Release);
            }

            let killed_by_launcher = killed.load(Ordering::SeqCst);
            let exit = ExitInfo {
                code: if killed_by_launcher {
                    None
                } else {
                    status.and_then(|s| s.code())
                },
                success: !killed_by_launcher && status.is_some_and(|s| s.success()),
                killed_by_launcher,
            };
            match kind {
                JobKind::Prepare => {
                    let summary = prewarm.as_ref().and_then(|p| {
                        let mut state = p.lock().unwrap_or_else(|e| e.into_inner());
                        state.flush_progress(&wait_sink);
                        state.parser.summary().cloned()
                    });
                    wait_sink.send(Event::PrewarmExited { exit, summary });
                }
                JobKind::Game => {
                    if refusal::is_refusal(&exit)
                        && let Some(said) = sentence.lock().unwrap_or_else(|e| e.into_inner()).take()
                    {
                        wait_sink.send(Event::StartRefused(said));
                    }
                    wait_sink.send(Event::GameExited { exit });
                }
            }
        });

    if let Err(err) = wait_spawn {
        abort_spawn(&child_arc, group.as_ref(), &gate);
        return Err(err);
    }

    match kind {
        JobKind::Prepare => sink.send(Event::PrewarmStarted { pid }),
        JobKind::Game => sink.send(Event::GameStarted { pid, veprof }),
    }
    if let Some(line) = log_err {
        send_line(kind, &sink, line);
    }
    release_start(&gate, GateState::Go);

    Ok(handle)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Captured {
    pub exit: ExitInfo,
    pub stdout: String,
    pub stderr: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureOutcome {
    Finished(Captured),
    TimedOut {
        stdout: String,
        stderr: String,
        open_paths: Vec<PathBuf>,
    },
}

fn spawn_capture_reader<R: Read + Send + 'static>(
    name: &str,
    mut pipe: R,
) -> io::Result<mpsc::Receiver<Vec<u8>>> {
    let (tx, rx) = mpsc::channel();
    thread::Builder::new()
        .name(name.to_owned())
        .spawn(move || {
            let mut chunk = [0u8; 4096];
            loop {
                match pipe.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        if tx.send(chunk[..n].to_vec()).is_err() {
                            break;
                        }
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        })?;
    Ok(rx)
}

fn drain_until(rx: Option<mpsc::Receiver<Vec<u8>>>, deadline: Instant) -> (Vec<u8>, bool) {
    let Some(rx) = rx else {
        return (Vec::new(), true);
    };
    let mut buf = Vec::new();
    loop {
        match rx.try_recv() {
            Ok(chunk) => {
                buf.extend_from_slice(&chunk);
                continue;
            }
            Err(mpsc::TryRecvError::Disconnected) => return (buf, true),
            Err(mpsc::TryRecvError::Empty) => {}
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return (buf, false);
        }
        match rx.recv_timeout(rem) {
            Ok(chunk) => buf.extend_from_slice(&chunk),
            Err(mpsc::RecvTimeoutError::Disconnected) => return (buf, true),
            Err(mpsc::RecvTimeoutError::Timeout) => return (buf, false),
        }
    }
}

#[cfg(target_os = "linux")]
fn fdinfo_has_write_access(fdinfo: &str) -> bool {
    fdinfo.lines().any(|line| {
        line.strip_prefix("flags:")
            .and_then(|rest| u64::from_str_radix(rest.trim(), 8).ok())
            .is_some_and(|flags| (flags & 0o3) != 0)
    })
}

#[cfg(target_os = "linux")]
fn open_write_paths(pid: u32) -> Vec<PathBuf> {
    let proc_dir = PathBuf::from(format!("/proc/{pid}"));
    let fd_dir = proc_dir.join("fd");
    let fdinfo_dir = proc_dir.join("fdinfo");
    let Ok(entries) = fs::read_dir(&fd_dir) else {
        return Vec::new();
    };
    let mut paths = Vec::new();
    for entry in entries.flatten() {
        let fd_name = entry.file_name();
        let Ok(fdinfo) = fs::read_to_string(fdinfo_dir.join(&fd_name)) else {
            continue;
        };
        if !fdinfo_has_write_access(&fdinfo) {
            continue;
        }
        let Ok(target) = fs::read_link(entry.path()) else {
            continue;
        };
        if target.is_absolute() && !paths.contains(&target) {
            paths.push(target);
        }
    }
    paths
}

#[cfg(not(target_os = "linux"))]
fn open_write_paths(_pid: u32) -> Vec<PathBuf> {
    Vec::new()
}

pub fn run_capture_with_partial(
    spec: &CommandSpec,
    timeout: Duration,
) -> io::Result<CaptureOutcome> {
    let deadline = Instant::now() + timeout;
    let mut child = spawn_command(spec, false, false, false)?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let out_rx = match stdout_pipe
        .map(|p| spawn_capture_reader("vesuvite-cap-out", p))
        .transpose()
    {
        Ok(rx) => rx,
        Err(err) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(err);
        }
    };
    let err_rx = match stderr_pipe
        .map(|p| spawn_capture_reader("vesuvite-cap-err", p))
        .transpose()
    {
        Ok(rx) => rx,
        Err(err) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(err);
        }
    };

    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        let now = Instant::now();
        if now >= deadline {
            let open_paths = open_write_paths(child.id());
            let _ = child.kill();
            let _ = child.wait();
            let drain_deadline = Instant::now() + CAPTURE_TIMEOUT_DRAIN;
            let (stdout_bytes, _) = drain_until(out_rx, drain_deadline);
            let (stderr_bytes, _) = drain_until(err_rx, drain_deadline);
            return Ok(CaptureOutcome::TimedOut {
                stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
                stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
                open_paths,
            });
        }
        let step = deadline
            .saturating_duration_since(now)
            .min(Duration::from_millis(20));
        thread::park_timeout(step);
    };

    let (stdout_bytes, out_done) = drain_until(out_rx, deadline);
    let (stderr_bytes, err_done) = drain_until(err_rx, deadline);
    let stdout = String::from_utf8_lossy(&stdout_bytes).into_owned();
    let stderr = String::from_utf8_lossy(&stderr_bytes).into_owned();
    if !out_done || !err_done {
        return Ok(CaptureOutcome::TimedOut {
            stdout,
            stderr,
            open_paths: Vec::new(),
        });
    }

    Ok(CaptureOutcome::Finished(Captured {
        exit: ExitInfo {
            code: status.code(),
            success: status.success(),
            killed_by_launcher: false,
        },
        stdout,
        stderr,
    }))
}

pub fn run_capture(spec: &CommandSpec, timeout: Duration) -> io::Result<Captured> {
    match run_capture_with_partial(spec, timeout)? {
        CaptureOutcome::Finished(captured) => Ok(captured),
        CaptureOutcome::TimedOut { .. } => {
            Err(io::Error::new(io::ErrorKind::TimedOut, "command timed out"))
        }
    }
}

pub fn log_file_for(paths: &VesuvitePaths, state_dir: &Path, kind: JobKind, unix: u64) -> PathBuf {
    let tag = match kind {
        JobKind::Prepare => "prepare",
        JobKind::Game => "game",
    };
    let file_name = format!("vesuvite-{tag}-{unix}.log");
    if let Some(dir) = paths.logs_dir()
        && (dir.is_dir() || fs::create_dir_all(&dir).is_ok())
    {
        return dir.join(file_name);
    }
    state_dir.join("logs").join(file_name)
}

pub fn open_in_file_manager(path: &Path) -> io::Result<()> {
    let program = if cfg!(windows) {
        "explorer.exe"
    } else {
        "xdg-open"
    };
    let mut child = Command::new(program)
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    child.wait()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::sync::mpsc;

    use super::*;
    use crate::model::{EnvProfile, PrewarmProgress, Provenance};

    fn shell_spec(unix_cmd: &str, win_cmd: &str) -> CommandSpec {
        if cfg!(windows) {
            CommandSpec {
                program: PathBuf::from("cmd"),
                args: vec![OsString::from("/C"), OsString::from(win_cmd)],
                env: EnvProfile::default(),
                cwd: None,
            }
        } else {
            CommandSpec {
                program: PathBuf::from("sh"),
                args: vec![OsString::from("-c"), OsString::from(unix_cmd)],
                env: EnvProfile::default(),
                cwd: None,
            }
        }
    }

    fn make_sink() -> (Sink, mpsc::Receiver<Event>) {
        let (tx, rx) = mpsc::channel();
        (Arc::new(Mutex::new(tx)), rx)
    }

    fn collect_until_exit(rx: &mpsc::Receiver<Event>, timeout: Duration) -> Vec<Event> {
        let deadline = Instant::now() + timeout;
        let mut events = Vec::new();
        while Instant::now() < deadline {
            let rem = deadline.saturating_duration_since(Instant::now());
            match rx.recv_timeout(rem) {
                Ok(ev) => {
                    let done = matches!(ev, Event::PrewarmExited { .. } | Event::GameExited { .. });
                    events.push(ev);
                    if done {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        events
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-test-runner-{name}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch dir");
        dir
    }

    #[test]
    fn spawn_streams_stdout_and_stderr_lines() {
        let spec = shell_spec(
            "echo a; echo b >&2; exit 3",
            "echo a & echo b 1>&2 & exit 3",
        );
        let (sink, rx) = make_sink();
        let handle = spawn(JobKind::Game, &spec, None, None, sink).expect("spawn");
        assert!(handle.pid() > 0);

        let events = collect_until_exit(&rx, Duration::from_secs(5));
        let mut saw_out = false;
        let mut saw_err = false;
        let mut exit_info = None;
        for ev in events {
            match ev {
                Event::GameLine(l) => {
                    if l.stream == LogStream::Stdout && l.text.trim() == "a" {
                        saw_out = true;
                    }
                    if l.stream == LogStream::Stderr && l.text.trim() == "b" {
                        saw_err = true;
                    }
                }
                Event::GameExited { exit } => exit_info = Some(exit),
                _ => {}
            }
        }
        assert!(saw_out, "expected stdout line `a`");
        assert!(saw_err, "expected stderr line `b`");
        let exit = exit_info.expect("expected GameExited");
        assert_eq!(exit.code, Some(3));
        assert!(!exit.success);
        assert!(!exit.killed_by_launcher);
    }

    #[test]
    fn kill_marks_killed_by_launcher() {
        let spec = shell_spec("sleep 30", "ping -n 30 127.0.0.1 >NUL");
        let (sink, rx) = make_sink();
        let handle = spawn(JobKind::Prepare, &spec, None, None, sink).expect("spawn");
        handle.kill().expect("kill");

        let events = collect_until_exit(&rx, Duration::from_secs(5));
        let exit = events
            .into_iter()
            .find_map(|ev| match ev {
                Event::PrewarmExited { exit, .. } => Some(exit),
                _ => None,
            })
            .expect("expected PrewarmExited");
        assert!(exit.killed_by_launcher);
        assert!(!exit.success);
    }

    #[test]
    fn log_file_receives_tagged_lines() {
        let root = scratch("log-file");
        let log_path = root.join("logs").join("vesuvite-game-42.log");
        let spec = shell_spec("echo alpha; echo beta >&2", "echo alpha & echo beta 1>&2");
        let (sink, rx) = make_sink();
        let _handle =
            spawn(JobKind::Game, &spec, Some(log_path.clone()), None, sink).expect("spawn");
        let _ = collect_until_exit(&rx, Duration::from_secs(5));

        let text = fs::read_to_string(&log_path).expect("read log file");
        assert!(text.contains("[out] alpha"), "log was: {text}");
        assert!(text.contains("[err] beta"), "log was: {text}");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn run_capture_collects_and_times_out() {
        let ok_spec = shell_spec("echo hi; echo err >&2", "echo hi & echo err 1>&2");
        let cap = run_capture(&ok_spec, Duration::from_secs(5)).expect("capture ok");
        assert!(cap.exit.success);
        assert!(cap.stdout.contains("hi"));
        assert!(cap.stderr.contains("err"));

        let slow_spec = shell_spec("sleep 30", "ping -n 30 127.0.0.1 >NUL");
        let err = run_capture(&slow_spec, Duration::from_millis(120)).expect_err("timeout");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
    }

    #[test]
    fn prepare_parser_is_fed() {
        let sched = "2026-12-10T12:00:00Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=10 pre_rast=20 frag=30 drawn=5";
        let prog = "2026-12-10T12:00:02Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\\\"compute\\\" done=5 total=10 elapsed_ms=2000";
        let unix_cmd = format!("printf '%s\\n%s\\n' \"{sched}\" \"{prog}\" >&2");
        let win_cmd = format!(
            "echo {sched} 1>&2 & echo 2026-12-10T12:00:02Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"compute\" done=5 total=10 elapsed_ms=2000 1>&2"
        );
        let spec = shell_spec(&unix_cmd, &win_cmd);
        let (sink, rx) = make_sink();
        let _handle = spawn(JobKind::Prepare, &spec, None, None, sink).expect("spawn");
        let events = collect_until_exit(&rx, Duration::from_secs(5));

        let last_progress: Option<PrewarmProgress> = events.into_iter().fold(None, |acc, ev| {
            if let Event::PrewarmProgress(p) = ev {
                Some(p)
            } else {
                acc
            }
        });
        let prog = last_progress.expect("expected PrewarmProgress event");
        assert!(prog.scheduled);
        assert_eq!(prog.done_total(), (5, 65));
    }

    #[test]
    fn log_file_for_prefers_vesuvite_root_then_state_dir() {
        let root = scratch("log-file-for");
        let vesuvite_root = root.join("vesuvite");
        let state_dir = root.join("state");
        let paths = VesuvitePaths {
            vesuvite_exe: Some(vesuvite_root.join("bin").join("vesuvite")),
            vesuvite_root: Some(vesuvite_root.clone()),
            cache_dir: root.join("cache"),
            cache_from: Provenance::Default,
            data_dir: root.join("data"),
            data_from: Provenance::Default,
        };
        let p = log_file_for(&paths, &state_dir, JobKind::Game, 12345);
        assert_eq!(p, vesuvite_root.join("logs").join("vesuvite-game-12345.log"));
        assert!(vesuvite_root.join("logs").is_dir());

        let no_root = VesuvitePaths {
            vesuvite_exe: None,
            vesuvite_root: None,
            ..paths
        };
        let p2 = log_file_for(&no_root, &state_dir, JobKind::Prepare, 67890);
        assert_eq!(
            p2,
            state_dir.join("logs").join("vesuvite-prepare-67890.log")
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn started_is_always_first_event() {
        let spec = shell_spec(
            "echo first; echo second >&2",
            "echo first & echo second 1>&2",
        );
        let (sink, rx) = make_sink();
        let handle = spawn(JobKind::Game, &spec, None, None, sink).expect("spawn");
        let events = collect_until_exit(&rx, Duration::from_secs(5));
        assert!(
            matches!(events.first(), Some(Event::GameStarted { pid, .. }) if *pid == handle.pid()),
            "expected GameStarted first, got: {events:?}"
        );
    }

    #[test]
    fn kill_and_wait_synchronously_reaps_child() {
        let spec = shell_spec("sleep 30", "ping -n 30 127.0.0.1 >NUL");
        let (sink, rx) = make_sink();
        let handle = spawn(JobKind::Game, &spec, None, None, sink).expect("spawn");
        let start = Instant::now();
        assert!(
            handle.kill_and_wait(Duration::from_secs(2)),
            "expected kill_and_wait to reap child within timeout"
        );
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "reap took too long: {:?}",
            start.elapsed()
        );
        let events = collect_until_exit(&rx, Duration::from_secs(2));
        let exit = events
            .into_iter()
            .find_map(|ev| match ev {
                Event::GameExited { exit } => Some(exit),
                _ => None,
            })
            .expect("expected GameExited");
        assert!(exit.killed_by_launcher);
    }

    #[test]
    fn kill_and_wait_flushes_prewarm_progress_and_exit_before_returning() {
        let sched = "2026-12-10T12:00:00Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: scheduled compute=10 pre_rast=20 frag=30 drawn=5";
        let prog = "2026-12-10T12:00:02Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\\\"compute\\\" done=5 total=10 elapsed_ms=2000";
        let unix_cmd = format!(
            "printf '%s\\n%s\\n' \"{sched}\" \"{prog}\" >&2; printf 'READY\\n'; exec sleep 30"
        );
        let win_cmd = format!(
            "echo {sched} 1>&2 & echo 2026-12-10T12:00:02Z  INFO vesuvite_gpu::pipeline::prepare: prepare-pipelines: progress phase=\"compute\" done=5 total=10 elapsed_ms=2000 1>&2 & echo READY & ping -n 30 127.0.0.1 >NUL"
        );
        let spec = shell_spec(&unix_cmd, &win_cmd);
        let (sink, rx) = make_sink();
        let handle = spawn(JobKind::Prepare, &spec, None, None, sink).expect("spawn");

        let mut seen = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let rem = deadline.saturating_duration_since(Instant::now());
            match rx.recv_timeout(rem) {
                Ok(ev) => {
                    let ready = matches!(
                        &ev,
                        Event::PrewarmLine(l) if l.stream == LogStream::Stdout && l.text.trim() == "READY"
                    );
                    seen.push(ev);
                    if ready {
                        break;
                    }
                }
                Err(_) => break,
            }
        }

        assert!(
            handle.kill_and_wait(Duration::from_secs(2)),
            "expected kill_and_wait to flush events within timeout"
        );
        while let Ok(ev) = rx.try_recv() {
            seen.push(ev);
        }

        let last_progress = seen.iter().rev().find_map(|ev| match ev {
            Event::PrewarmProgress(p) => Some(p.done_total()),
            _ => None,
        });
        assert_eq!(last_progress, Some((5, 65)));
        let exit = seen
            .iter()
            .find_map(|ev| match ev {
                Event::PrewarmExited { exit, .. } => Some(*exit),
                _ => None,
            })
            .expect("PrewarmExited must already be enqueued when kill_and_wait returns");
        assert!(exit.killed_by_launcher);
        assert!(!exit.success);
    }

    #[cfg(unix)]
    #[test]
    fn run_capture_times_out_when_grandchild_holds_stdout() {
        let spec = shell_spec("(sleep 5) & echo hi", "echo hi");
        let start = Instant::now();
        let err = run_capture(&spec, Duration::from_millis(200)).expect_err("expected timeout");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "run_capture hung on grandchild stdout: {:?}",
            start.elapsed()
        );

        let partial_start = Instant::now();
        let outcome = run_capture_with_partial(&spec, Duration::from_millis(200))
            .expect("capture with partial");
        let CaptureOutcome::TimedOut { stdout, .. } = outcome else {
            panic!("expected TimedOut outcome");
        };
        assert!(stdout.contains("hi"), "stdout was: {stdout:?}");
        assert!(
            partial_start.elapsed() < Duration::from_secs(2),
            "run_capture_with_partial hung on grandchild stdout: {:?}",
            partial_start.elapsed()
        );
    }

    #[test]
    fn run_capture_with_partial_preserves_output_on_timeout() {
        let spec = shell_spec(
            "printf 'partial-out\\n'; printf 'partial-err\\n' >&2; exec sleep 5",
            "echo partial-out & echo partial-err 1>&2 & ping -n 6 127.0.0.1 >NUL 2>&1",
        );
        let outcome = run_capture_with_partial(&spec, Duration::from_millis(400))
            .expect("capture with partial");
        let CaptureOutcome::TimedOut { stdout, stderr, .. } = outcome else {
            panic!("expected TimedOut outcome");
        };
        assert!(stdout.contains("partial-out"), "stdout was: {stdout:?}");
        assert!(stderr.contains("partial-err"), "stderr was: {stderr:?}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn run_capture_with_partial_collects_only_write_open_paths_on_timeout() {
        assert!(!fdinfo_has_write_access("pos:\t0\nflags:\t0100000\n"));
        assert!(fdinfo_has_write_access("pos:\t0\nflags:\t0100001\n"));
        assert!(fdinfo_has_write_access("pos:\t0\nflags:\t0100002\n"));

        let root = scratch("partial-open-paths");
        let ro_path = root.join("readonly.txt");
        let wo_path = root.join("writing.zip");
        fs::write(&ro_path, b"keep").expect("write readonly fixture");

        let cmd = format!(
            "exec 3<'{}'; exec 4>'{}'; printf 'partial' >&4; exec sleep 5",
            ro_path.display(),
            wo_path.display()
        );
        let spec = shell_spec(&cmd, "echo unused");
        let outcome = run_capture_with_partial(&spec, Duration::from_millis(400))
            .expect("capture with partial");
        let CaptureOutcome::TimedOut { open_paths, .. } = outcome else {
            panic!("expected TimedOut outcome");
        };
        let canon_wo = fs::canonicalize(&wo_path).expect("canonicalize write path");
        let canon_ro = fs::canonicalize(&ro_path).expect("canonicalize readonly path");
        assert!(
            open_paths.iter().any(|p| p == &wo_path || p == &canon_wo),
            "expected write path in open_paths: {open_paths:?}"
        );
        assert!(
            !open_paths.iter().any(|p| p == &ro_path || p == &canon_ro),
            "readonly path must not be in open_paths: {open_paths:?}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn spawn_exits_promptly_when_grandchild_holds_stdout() {
        let spec = shell_spec("(sleep 5) & echo hi", "echo hi");
        let (sink, rx) = make_sink();
        let _handle = spawn(JobKind::Prepare, &spec, None, None, sink).expect("spawn");
        let start = Instant::now();
        let events = collect_until_exit(&rx, Duration::from_secs(3));
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "spawn hung on grandchild stdout: {:?}",
            start.elapsed()
        );
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, Event::PrewarmExited { .. }))
        );
        assert!(events.iter().any(|ev| matches!(
            ev,
            Event::PrewarmLine(l) if l.stream == LogStream::Stdout && l.text.trim() == "hi"
        )));
    }

    #[cfg(unix)]
    #[test]
    fn game_relaunch_stays_supervised_and_kill_stops_successor() {
        let spec = shell_spec("sleep 10 & echo $!; exit 0", "exit 0");
        let (sink, rx) = make_sink();
        let handle = spawn(JobKind::Game, &spec, None, None, sink).expect("spawn");
        let initial_pid = handle.pid() as libc::pid_t;

        let mut successor_pid: Option<libc::pid_t> = None;
        let line_deadline = Instant::now() + Duration::from_secs(2);
        while successor_pid.is_none() && Instant::now() < line_deadline {
            let rem = line_deadline.saturating_duration_since(Instant::now());
            match rx.recv_timeout(rem) {
                Ok(Event::GameLine(line)) if line.stream == LogStream::Stdout => {
                    if let Ok(parsed) = line.text.trim().parse::<libc::pid_t>() {
                        successor_pid = Some(parsed);
                    }
                }
                Ok(Event::GameExited { .. }) => {
                    panic!("GameExited emitted while relaunched successor should still be running");
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        let successor_pid = successor_pid.expect("expected successor pid on stdout");
        assert_ne!(successor_pid, initial_pid);

        let reap_deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < reap_deadline {
            let initial_dead = unsafe { libc::kill(initial_pid, 0) } != 0
                && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH);
            if initial_dead {
                break;
            }
            match rx.recv_timeout(Duration::from_millis(10)) {
                Ok(Event::GameExited { .. }) => {
                    panic!("GameExited emitted while relaunched successor is still alive");
                }
                Ok(_) | Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => panic!("event sink disconnected"),
            }
        }

        assert_eq!(
            unsafe { libc::kill(successor_pid, 0) },
            0,
            "expected successor process {successor_pid} to still be alive"
        );
        match rx.recv_timeout(Duration::from_millis(200)) {
            Ok(Event::GameExited { .. }) => {
                panic!("GameExited must not be emitted while successor is alive");
            }
            Ok(_) | Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => panic!("event sink disconnected"),
        }

        let kill_start = Instant::now();
        assert!(
            handle.kill_and_wait(Duration::from_secs(2)),
            "expected kill_and_wait to stop successor within timeout"
        );
        let events = collect_until_exit(&rx, Duration::from_secs(2));
        assert!(
            kill_start.elapsed() < Duration::from_secs(2),
            "stopping successor took too long: {:?}",
            kill_start.elapsed()
        );
        let exit = events
            .into_iter()
            .find_map(|ev| match ev {
                Event::GameExited { exit } => Some(exit),
                _ => None,
            })
            .expect("expected GameExited after killing successor");
        assert!(exit.killed_by_launcher);
        assert!(!exit.success);
        assert!(
            unsafe { libc::kill(successor_pid, 0) } != 0
                && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH),
            "expected successor process {successor_pid} to be dead"
        );
    }

    #[test]
    fn suspended_attach_failure_reaps_child_and_returns_error() {
        let events: std::cell::RefCell<Vec<&'static str>> = std::cell::RefCell::new(Vec::new());
        let mut child_reaped = false;
        let err = attach_suspended_with(
            &mut child_reaped,
            |_| Err::<&'static str, _>(io::Error::new(io::ErrorKind::PermissionDenied, "denied")),
            |_| {
                events.borrow_mut().push("resume");
                0
            },
            |_| events.borrow_mut().push("terminate_job"),
            |reaped| {
                events.borrow_mut().push("kill_and_reap");
                *reaped = true;
            },
        )
        .expect_err("attach failure must not fall back to unsupervised tracking");

        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert!(child_reaped);
        assert_eq!(*events.borrow(), vec!["kill_and_reap"]);
    }

    #[test]
    fn suspended_resume_failure_terminates_job_and_reaps_child() {
        let events: std::cell::RefCell<Vec<&'static str>> = std::cell::RefCell::new(Vec::new());
        let mut child_reaped = false;
        let status = 0xC000_0005u32 as i32;
        let err = attach_suspended_with(
            &mut child_reaped,
            |_| Ok("job-handle"),
            |_| status,
            |job| {
                assert_eq!(*job, "job-handle");
                events.borrow_mut().push("terminate_job");
            },
            |reaped| {
                events.borrow_mut().push("kill_and_reap");
                *reaped = true;
            },
        )
        .expect_err("negative NTSTATUS from NtResumeProcess must abort launch");

        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert!(
            err.to_string()
                .contains("NtResumeProcess failed: 0xc0000005"),
            "unexpected error: {err}"
        );
        assert!(child_reaped);
        assert_eq!(*events.borrow(), vec!["terminate_job", "kill_and_reap"]);
    }

    #[test]
    fn suspended_attach_and_resume_success_returns_group_without_cleanup() {
        let order: std::cell::RefCell<Vec<&'static str>> = std::cell::RefCell::new(Vec::new());
        let mut child_reaped = false;
        let group = attach_suspended_with(
            &mut child_reaped,
            |_| {
                order.borrow_mut().push("attach");
                Ok("job-handle")
            },
            |_| {
                order.borrow_mut().push("resume");
                0
            },
            |_| order.borrow_mut().push("terminate_job"),
            |reaped| {
                order.borrow_mut().push("kill_and_reap");
                *reaped = true;
            },
        )
        .expect("attach and resume should succeed");

        assert_eq!(group, "job-handle");
        assert!(!child_reaped);
        assert_eq!(*order.borrow(), vec!["attach", "resume"]);
    }

    #[cfg(unix)]
    #[test]
    fn prepare_spawns_at_normal_priority_and_lowers_process_group_on_background() {
        let parent_nice = unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) };
        let spec = shell_spec("sleep 30 & echo $!; wait", "exit 0");
        let (sink, rx) = make_sink();
        let handle = spawn(JobKind::Prepare, &spec, None, None, sink).expect("spawn");

        let mut grandchild_pid: Option<libc::pid_t> = None;
        let deadline = Instant::now() + Duration::from_secs(2);
        while grandchild_pid.is_none() && Instant::now() < deadline {
            let rem = deadline.saturating_duration_since(Instant::now());
            match rx.recv_timeout(rem) {
                Ok(Event::PrewarmLine(line)) if line.stream == LogStream::Stdout => {
                    if let Ok(parsed) = line.text.trim().parse::<libc::pid_t>() {
                        grandchild_pid = Some(parsed);
                    }
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
        let grandchild_pid = grandchild_pid.expect("expected grandchild pid on stdout");
        let child_nice =
            unsafe { libc::getpriority(libc::PRIO_PROCESS, handle.pid() as libc::id_t) };
        let gc_nice =
            unsafe { libc::getpriority(libc::PRIO_PROCESS, grandchild_pid as libc::id_t) };
        assert_eq!(
            child_nice, parent_nice,
            "foreground prepare child must inherit normal nice"
        );
        assert_eq!(
            gc_nice, parent_nice,
            "foreground prepare worker must inherit normal nice"
        );
        if parent_nice < 10 {
            assert!(
                child_nice < 10,
                "foreground prepare must not start at nice +10"
            );
        }

        if parent_nice <= 10 {
            handle.set_low_priority().expect("set_low_priority");
        }
        let bg_child_nice =
            unsafe { libc::getpriority(libc::PRIO_PROCESS, handle.pid() as libc::id_t) };
        let bg_gc_nice =
            unsafe { libc::getpriority(libc::PRIO_PROCESS, grandchild_pid as libc::id_t) };
        assert!(
            bg_child_nice >= 10,
            "backgrounded prepare child nice must be >= 10, got {bg_child_nice}"
        );
        assert!(
            bg_gc_nice >= 10,
            "backgrounded prepare worker nice must be >= 10, got {bg_gc_nice}"
        );

        assert!(
            handle.kill_and_wait(Duration::from_secs(2)),
            "expected kill_and_wait to reap prepare group"
        );
    }

    #[cfg(windows)]
    #[test]
    fn windows_game_spawn_attaches_job_and_resumes_child() {
        let spec = shell_spec("echo ok", "echo ok");
        let (sink, rx) = make_sink();
        let handle = spawn(JobKind::Game, &spec, None, None, sink).expect("spawn game");
        assert!(
            handle.group.is_some(),
            "game spawn must attach a Job Object"
        );
        let events = collect_until_exit(&rx, Duration::from_secs(5));
        assert!(events.iter().any(|ev| matches!(
            ev,
            Event::GameLine(l) if l.stream == LogStream::Stdout && l.text.trim() == "ok"
        )));
        assert!(events.iter().any(|ev| matches!(
            ev,
            Event::GameExited { exit } if exit.success && !exit.killed_by_launcher
        )));

        let (prep_sink, prep_rx) = make_sink();
        let prep_handle =
            spawn(JobKind::Prepare, &spec, None, None, prep_sink).expect("spawn prepare");
        assert!(
            prep_handle.group.is_none(),
            "prepare spawn must not attach a Job Object"
        );
        let _ = collect_until_exit(&prep_rx, Duration::from_secs(5));
    }
}
