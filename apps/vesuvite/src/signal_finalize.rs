#[cfg(not(target_os = "linux"))]
pub(crate) fn install() {}

#[cfg(target_os = "linux")]
pub(crate) use linux::install;

#[cfg(target_os = "linux")]
mod linux {
    use std::ffi::c_void;
    use std::io;
    use std::panic::catch_unwind;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicI32, Ordering};
    use std::sync::Once;
    use std::thread;
    use std::time::Duration;

    const FAILSAFE_DEADLINE: Duration = Duration::from_secs(5);
    const DRAIN_WAIT_TIMEOUT: Duration = Duration::from_secs(3);

    static INSTALLED: Once = Once::new();
    static SIGNAL_PIPE_WR: AtomicI32 = AtomicI32::new(-1);

    pub(crate) fn install() {
        INSTALLED.call_once(install_once);
    }

    fn install_once() {
        let mut fds = [-1 as libc::c_int; 2];
        if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC | libc::O_NONBLOCK) } != 0 {
            tracing::warn!(err = %io::Error::last_os_error(), "veprof: pipe2 failed; signal finalization disabled");
            return;
        }
        let (rd_fd, wr_fd) = (fds[0], fds[1]);
        let spawned = thread::Builder::new().name("veprof-signal".into()).spawn(move || watcher_loop(rd_fd));
        if let Err(err) = spawned {
            tracing::warn!(%err, "veprof: failed to spawn signal watcher; signal finalization disabled");
            unsafe {
                libc::close(rd_fd);
                libc::close(wr_fd);
            }
            return;
        }
        SIGNAL_PIPE_WR.store(wr_fd, Ordering::Release);
        install_handler(libc::SIGINT);
        install_handler(libc::SIGTERM);
    }

    fn install_handler(sig: libc::c_int) {
        unsafe {
            let mut old: libc::sigaction = std::mem::zeroed();
            if libc::sigaction(sig, null(), &mut old) != 0 {
                tracing::warn!(sig, err = %io::Error::last_os_error(), "veprof: sigaction inspect failed");
                return;
            }
            if old.sa_sigaction == libc::SIG_IGN {
                return;
            }
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = handle_signal as *const () as usize;
            // Omit SA_RESETHAND so rapid double Ctrl+C cannot terminate mid-flush.
            sa.sa_flags = libc::SA_RESTART | libc::SA_ONSTACK;
            libc::sigemptyset(&mut sa.sa_mask);
            let mut prev: libc::sigaction = std::mem::zeroed();
            if libc::sigaction(sig, &sa, &mut prev) != 0 {
                tracing::warn!(sig, err = %io::Error::last_os_error(), "veprof: sigaction install failed");
            } else if prev.sa_sigaction == libc::SIG_IGN {
                let _ = libc::sigaction(sig, &prev, null_mut());
            }
        }
    }

    extern "C" fn handle_signal(sig: libc::c_int) {
        unsafe {
            let errno_ptr = libc::__errno_location();
            let saved_errno = *errno_ptr;
            let fd = SIGNAL_PIPE_WR.load(Ordering::Acquire);
            if fd >= 0 && sig > 0 && sig <= libc::c_int::from(u8::MAX) {
                let byte = sig as u8;
                let _ = libc::write(fd, (&byte as *const u8).cast::<c_void>(), 1);
            }
            *errno_ptr = saved_errno;
        }
    }

    fn watcher_loop(rd_fd: libc::c_int) {
        let mut pfd = libc::pollfd { fd: rd_fd, events: libc::POLLIN, revents: 0 };
        loop {
            pfd.revents = 0;
            if unsafe { libc::poll(&mut pfd, 1, -1) } < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted { continue; }
                tracing::warn!(%err, "veprof: signal watcher poll failed");
                break;
            }
            let mut sig_byte = 0u8;
            let n = unsafe { libc::read(rd_fd, (&mut sig_byte as *mut u8).cast::<c_void>(), 1) };
            if n < 0 {
                let err = io::Error::last_os_error();
                if matches!(err.kind(), io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock) { continue; }
                tracing::warn!(%err, "veprof: signal watcher read failed");
                break;
            }
            if n == 0 { break; }
            let sig = libc::c_int::from(sig_byte);
            if sig != libc::SIGINT && sig != libc::SIGTERM { continue; }
            let deadline = thread::Builder::new().name("veprof-sig-deadline".into()).spawn(move || {
                thread::sleep(FAILSAFE_DEADLINE);
                reraise_default(sig);
            });
            if let Err(err) = deadline {
                tracing::warn!(%err, "veprof: failed to spawn signal failsafe deadline thread");
            }
            let _ = catch_unwind(|| finalize_active_veprof_for_signal("signal"));
            reraise_default(sig);
        }
        unsafe { libc::close(rd_fd) };
    }

    fn finalize_active_veprof_for_signal(reason: &'static str) {
        crate::live_veprof::shutdown_for_signal(reason);
        let sid = vesuvite_perf_format::recorder::session_id();
        if sid != 0 && let Err(err) = vesuvite_perf_format::recorder::finish_for(sid, reason) {
            tracing::warn!(session_id = sid, %err, "veprof: standalone recorder signal finish failed");
        }
        if !vesuvite_perf_format::recorder::wait_draining_timeout(DRAIN_WAIT_TIMEOUT) {
            tracing::warn!("veprof: timed out waiting for draining capture on signal");
        }
    }

    fn reraise_default(sig: libc::c_int) -> ! {
        vesuvite_core::log_queue::flush();
        unsafe {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = libc::SIG_DFL;
            libc::sigemptyset(&mut sa.sa_mask);
            libc::sigaction(sig, &sa, null_mut());
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            libc::sigaddset(&mut set, sig);
            libc::pthread_sigmask(libc::SIG_UNBLOCK, &set, null_mut());
            libc::raise(sig);
            libc::_exit(128 + sig);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use vesuvite_perf_format::{read_capture_strict_file, recorder, v1};

    static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(1);

    struct TempFile(PathBuf);
    impl TempFile {
        fn new(label: &str) -> Self {
            let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
            Self(std::env::temp_dir().join(format!("vesuvite-veprof-sig-{label}-{}-{id}.veprof", std::process::id())))
        }
    }
    impl Drop for TempFile {
        fn drop(&mut self) { let _ = fs::remove_file(&self.0); }
    }

    fn start_test_capture(path: &Path) -> recorder::RecorderGuard {
        let header = v1::RunHeader { git_commit: "signal-test".into(), gpu_name: "TestGPU".into(), ..Default::default() };
        let frame = v1::FrameSample {
            frame_index: 1,
            timestamp_ns: 16_666_666,
            phase: v1::FramePhase::FramePhase3d as i32,
            frame_us: 16_666,
            ..Default::default()
        };
        let file = File::create(path).expect("create veprof");
        let prepared = recorder::prepare_file(file, path.to_path_buf(), header, |e| panic!("writer fault: {e}"))
            .expect("prepare veprof");
        let guard = prepared.activate().expect("activate veprof");
        assert_eq!(recorder::record_frame_for(guard.session_id(), frame), recorder::Publish::Accepted);
        guard
    }

    fn assert_strict_signal_capture(path: &Path) {
        let parsed = read_capture_strict_file(path)
            .unwrap_or_else(|err| panic!("strict read failed for {}: {err}", path.display()));
        assert!(parsed.finished && !parsed.truncated, "capture incomplete or truncated");
        assert_eq!(parsed.capture.frames.len(), 1);
        assert_eq!(parsed.capture.footers.len(), 1);
        assert_eq!(parsed.capture.footers[0].total_frames, 1);
        assert_eq!(parsed.capture.footers[0].stop_reason, "signal");
    }

    #[test]
    fn veprof_finish_for_signal_produces_strict_readable_capture() {
        let _lock = crate::live_veprof_tests::VEPROF_MAIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = TempFile::new("finish");
        let guard = start_test_capture(&tmp.0);
        assert!(recorder::finish_for(guard.session_id(), "signal").expect("finish_for signal"));
        drop(guard);
        assert_strict_signal_capture(&tmp.0);
    }

    #[cfg(target_os = "linux")]
    const CHILD_PATH_ENV: &str = "VSV_VEPROF_SIGNAL_CHILD_PATH";
    #[cfg(target_os = "linux")]
    const CHILD_TEST: &str = "signal_finalize::tests::veprof_signal_subprocess_child";
    #[cfg(target_os = "linux")]
    const READY_MARKER: &str = "VEPROF_SIGNAL_READY";

    #[cfg(target_os = "linux")]
    #[test]
    fn veprof_signal_subprocess_child() {
        let Some(path) = std::env::var_os(CHILD_PATH_ENV) else { return };
        // Ensure SIGINT/SIGTERM are not inherited as ignored or blocked from the test runner.
        unsafe {
            let (mut sa, mut set): (libc::sigaction, libc::sigset_t) = (std::mem::zeroed(), std::mem::zeroed());
            sa.sa_sigaction = libc::SIG_DFL;
            libc::sigemptyset(&mut sa.sa_mask);
            libc::sigemptyset(&mut set);
            for sig in [libc::SIGINT, libc::SIGTERM] {
                libc::sigaction(sig, &sa, std::ptr::null_mut());
                libc::sigaddset(&mut set, sig);
            }
            libc::pthread_sigmask(libc::SIG_UNBLOCK, &set, std::ptr::null_mut());
        }
        super::install();
        let guard = start_test_capture(Path::new(&path));
        let ready = format!("{READY_MARKER}\n");
        let _ = unsafe { libc::write(1, ready.as_ptr().cast(), ready.len()) };
        for _ in 0..200 {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        drop(guard);
        panic!("child did not receive expected signal before deadline");
    }

    #[cfg(target_os = "linux")]
    fn run_signal_subprocess(sig: libc::c_int, label: &str) {
        use std::io::{BufRead, BufReader, Read};
        use std::os::unix::process::ExitStatusExt;
        use std::process::{Command, Stdio};
        use std::{sync::mpsc, thread, time::Duration};

        let deadline = Duration::from_secs(10);
        let tmp = TempFile::new(label);
        let mut child = Command::new(std::env::current_exe().expect("current_exe"))
            .args(["--exact", CHILD_TEST, "--nocapture", "--test-threads=1"])
            .env(CHILD_PATH_ENV, &tmp.0)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn signal child");
        let pid = child.id() as libc::pid_t;
        let (stdout_pipe, mut stderr_pipe) = (child.stdout.take().expect("stdout"), child.stderr.take().expect("stderr"));
        let (ready_tx, ready_rx) = mpsc::channel();
        let stdout_reader = thread::spawn(move || {
            let (mut reader, mut out, mut line, mut tx) = (BufReader::new(stdout_pipe), String::new(), String::new(), Some(ready_tx));
            while reader.read_line(&mut line).unwrap_or(0) > 0 {
                if line.contains(READY_MARKER) && let Some(s) = tx.take() { let _ = s.send(()); }
                out.push_str(&line);
                line.clear();
            }
            out
        });
        let stderr_reader = thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = stderr_pipe.read_to_end(&mut buf);
            String::from_utf8_lossy(&buf).into_owned()
        });
        let (done_tx, done_rx) = mpsc::channel();
        let reaper = thread::spawn(move || { let _ = done_tx.send(child.wait().expect("wait child")); });
        let status = if ready_rx.recv_timeout(deadline).is_err() {
            None
        } else {
            assert_eq!(unsafe { libc::kill(pid, sig) }, 0, "kill failed: {}", std::io::Error::last_os_error());
            done_rx.recv_timeout(deadline).ok()
        };
        let Some(status) = status else {
            unsafe { libc::kill(pid, libc::SIGKILL) };
            let _ = reaper.join();
            let (out, err) = (stdout_reader.join().unwrap_or_default(), stderr_reader.join().unwrap_or_default());
            panic!("child failed or timed out for signal {sig}\nstdout:\n{out}\nstderr:\n{err}");
        };
        let _ = reaper.join();
        let (out, err) = (stdout_reader.join().expect("stdout"), stderr_reader.join().expect("stderr"));
        assert_eq!(status.signal(), Some(sig), "got {status:?}\nstdout:\n{out}\nstderr:\n{err}");
        assert_strict_signal_capture(&tmp.0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn veprof_signal_sigterm_finalizes_capture_in_subprocess() { run_signal_subprocess(libc::SIGTERM, "sigterm"); }

    #[cfg(target_os = "linux")]
    #[test]
    fn veprof_signal_sigint_finalizes_capture_in_subprocess() { run_signal_subprocess(libc::SIGINT, "sigint"); }
}
