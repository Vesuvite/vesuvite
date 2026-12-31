use std::io::Read as _;

use super::*;

fn queue_into(mut log: impl Write + Send + 'static) -> &'static Queue {
    let lost = Box::leak(Box::new(FaultCounter::new(FaultKind::Fault, "test.log_queue", "lost")));
    let queue: &'static Queue = Box::leak(Box::new(Queue::new(lost)));
    std::thread::spawn(move || queue.write(&mut log, &mut io::sink()));
    queue
}

/// The reader of the log's pipe stands still for three seconds while a presenting thread says more than fits.
#[test]
fn a_reader_that_stands_still_holds_nobody_and_what_is_lost_is_counted() {
    const LINES: usize = 60_000;
    let (mut reader, writer) = io::pipe().unwrap();
    let queue = queue_into(writer);
    let since = Instant::now();
    let mut longest = Duration::ZERO;
    for i in 0..LINES {
        let line = format!("{i:07} {}\n", "x".repeat(200));
        let one = Instant::now();
        queue.put(To::Log, line.as_bytes(), false);
        longest = longest.max(one.elapsed());
    }
    queue.put(To::Log, b"ERROR the device is lost\n", true);
    let said = since.elapsed();
    assert!(said < Duration::from_secs(2), "saying them took {said:?} with nobody reading");
    assert!(longest < Duration::from_millis(500), "one line held its thread for {longest:?}");
    assert!(queue.flush(Duration::from_millis(50)) > 0, "nothing can be written yet");
    std::thread::sleep(Duration::from_secs(3).saturating_sub(since.elapsed()));

    let read = std::thread::spawn(move || {
        let (mut text, mut part) = (Vec::new(), [0; 1 << 16]);
        while !text.ends_with(b"missing here\n") {
            let n = reader.read(&mut part).unwrap();
            text.extend_from_slice(&part[..n]);
        }
        String::from_utf8(text).unwrap()
    });
    let since = Instant::now();
    while !read.is_finished() {
        assert!(since.elapsed() < Duration::from_secs(20), "the log never caught up");
        std::thread::sleep(Duration::from_millis(5));
    }
    let text = read.join().unwrap();
    let mut lines: Vec<&str> = text.lines().collect();
    let last = lines.pop().unwrap();
    assert_eq!(lines.pop(), Some("ERROR the device is lost"), "an error finds room when the rest is full");
    let numbers: Vec<usize> = lines.iter().map(|l| l[..7].parse().unwrap()).collect();
    assert!(numbers.iter().copied().eq(0..numbers.len()), "in order, without a gap before the loss");
    let lost = LINES - numbers.len();
    assert!(lost > 0, "the test must fill the queue");
    assert!(last.contains(&format!("{lost} lines are missing")), "{last}, not {lost}");
    assert_eq!(queue.lost.get(), lost as u64);
}

#[test]
fn a_flush_waits_for_the_lines_before_it() {
    struct Slow(std::sync::mpsc::Sender<Vec<u8>>);
    impl Write for Slow {
        fn write(&mut self, line: &[u8]) -> io::Result<usize> {
            std::thread::sleep(Duration::from_millis(20));
            self.0.send(line.to_vec()).unwrap();
            Ok(line.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let (send, written) = std::sync::mpsc::channel();
    let queue = queue_into(Slow(send));
    for line in ["one", "two", "three"] {
        queue.put(To::Log, line.as_bytes(), false);
    }
    assert_eq!(queue.flush(Duration::from_secs(10)), 0);
    let written: Vec<Vec<u8>> = written.try_iter().collect();
    assert_eq!(written, [&b"one"[..], b"two", b"three"]);
}

#[test]
fn a_closed_log_stops_nothing_and_its_lines_count_as_lost() {
    let (reader, writer) = io::pipe().unwrap();
    drop(reader);
    let queue = queue_into(writer);
    queue.put(To::Log, b"into the void\n", false);
    queue.finish(Duration::from_secs(10));
    assert_eq!(queue.lost.get(), 1, "refused, and not counted a second time as unwritten");
}

/// A disk that is full for a while: the log says what is missing as soon as it can be written again.
#[test]
fn lines_a_full_disk_refused_are_counted_and_told_of_before_a_flush_ends() {
    struct Disk(std::sync::Arc<Mutex<(bool, Vec<u8>)>>);
    impl Write for Disk {
        fn write(&mut self, line: &[u8]) -> io::Result<usize> {
            // The notice comes slowly, so a flush that does not wait for it is seen.
            if line.starts_with(b"vesuvite: ") {
                std::thread::sleep(Duration::from_millis(200));
            }
            let mut disk = self.0.lock().unwrap();
            if disk.0 {
                return Err(io::ErrorKind::StorageFull.into());
            }
            disk.1.extend_from_slice(line);
            Ok(line.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let disk = std::sync::Arc::new(Mutex::new((true, Vec::new())));
    let queue = queue_into(Disk(disk.clone()));
    for line in ["one\n", "two\n"] {
        queue.put(To::Log, line.as_bytes(), false);
    }
    assert_eq!(queue.flush(Duration::from_secs(10)), 0);
    assert_eq!(queue.lost.get(), 2);
    disk.lock().unwrap().0 = false;
    queue.put(To::Log, b"three\n", false);
    assert_eq!(queue.flush(Duration::from_secs(10)), 0);
    let text = String::from_utf8(disk.lock().unwrap().1.clone()).unwrap();
    assert!(text.starts_with("three\n") && text.contains("2 lines are missing"), "{text}");
}

/// The reader stands still at the end of the process: two seconds at the most, once, and the rest is counted.
#[test]
fn lines_nobody_read_by_the_end_count_as_lost() {
    let (_reader, writer) = io::pipe().unwrap();
    let queue = queue_into(writer);
    // One line more than a pipe holds stands in the writer; two wait behind it.
    for line in [vec![b'x'; 1 << 21], b"two\n".to_vec(), b"three\n".to_vec()] {
        queue.put(To::Log, &line, false);
    }
    queue.finish(Duration::from_millis(100));
    assert_eq!(queue.lost.get(), 3);
    let again = Instant::now();
    assert_eq!(queue.flush(Duration::from_secs(10)), 3);
    assert!(again.elapsed() < Duration::from_secs(1), "nothing moved since: not waited for again");
}

/// The system's thread number, and not `std::thread::current`, which aborts in a destructor that runs late.
#[test]
#[cfg(target_os = "linux")]
fn a_thread_in_its_late_teardown_may_flush() {
    const CHILD: &str = "VSV_LOG_QUEUE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let name = "log_queue::tests::a_thread_in_its_late_teardown_may_flush";
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture", "--test-threads=1"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(out.status.success(), "{:?}: {}", out.status, String::from_utf8_lossy(&out.stderr));
        assert!(String::from_utf8_lossy(&out.stderr).contains("said late"));
        return;
    }
    unsafe extern "C" fn late(_: *mut std::ffi::c_void) {
        QUEUE.put(To::Log, b"said late\n", false);
        flush();
    }
    // A key made before the thread's own is not enough: this destructor asks to run in the last round.
    unsafe extern "C" fn again(round: *mut std::ffi::c_void) {
        let round = round as usize;
        // SAFETY: the key is set before the thread starts.
        unsafe {
            if round < 4 {
                libc::pthread_setspecific(KEY.load(Ordering::Relaxed) as _, (round + 1) as *const _);
            } else {
                late(std::ptr::null_mut());
            }
        }
    }
    static KEY: AtomicU64 = AtomicU64::new(0);
    start().unwrap();
    let mut key = 0;
    // SAFETY: a key of our own with a destructor that lives as long as the process.
    assert_eq!(unsafe { libc::pthread_key_create(&mut key, Some(again)) }, 0);
    KEY.store(u64::from(key), Ordering::Relaxed);
    let thread = std::thread::spawn(move || {
        // SAFETY: the key made above.
        assert_eq!(unsafe { libc::pthread_setspecific(key, 1 as *const _) }, 0);
    });
    thread.join().unwrap();
}
