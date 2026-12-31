//! End-to-end checks of the CPU sampler on real threads of this process; no GPU is touched.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{Builder, JoinHandle};
use std::time::{Duration, Instant};

use vesuvite_perf::cpu_sampler::{
    CpuSampler, CpuSamplerConfig, CpuSamplerError, DEFAULT_HZ, MAX_HZ, probe, register_guest_image,
};
use vesuvite_perf_format::{CpuProfileRow, CpuProfileWindow};

const SPIN_LOOPS: u64 = 1_000_000;

/// One test at a time: they compare CPU clocks, and every sampler sees all threads.
fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

#[inline(never)]
fn spin_in_a_known_function(loops: u64) {
    // SAFETY: counts one register down to zero and touches nothing else.
    unsafe {
        std::arch::asm!("2:", "sub {n}, 1", "jnz 2b", n = inout(reg) loops => _, options(nomem, nostack));
    }
}

fn cpu_time(clock: libc::clockid_t) -> Duration {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: writes one timespec into a live local.
    assert_eq!(unsafe { libc::clock_gettime(clock, &mut time) }, 0);
    Duration::new(time.tv_sec as u64, time.tv_nsec as u32)
}

/// Runs `work` until the thread used `budget` of CPU time, and returns what it really used.
fn burn(budget: Duration, mut work: impl FnMut()) -> Duration {
    let start = cpu_time(libc::CLOCK_THREAD_CPUTIME_ID);
    loop {
        work();
        let used = cpu_time(libc::CLOCK_THREAD_CPUTIME_ID) - start;
        if used >= budget {
            return used;
        }
    }
}

fn spawn<T: Send + 'static>(
    name: &str,
    body: impl FnOnce() -> T + Send + 'static,
) -> JoinHandle<T> {
    Builder::new().name(name.into()).spawn(body).unwrap()
}

struct Recording {
    sampler: CpuSampler,
    windows: Arc<Mutex<Vec<CpuProfileWindow>>>,
}

impl Recording {
    fn start(flush_interval: Duration) -> Self {
        let windows = Arc::new(Mutex::new(Vec::new()));
        let sink = windows.clone();
        let epoch = Instant::now();
        let cfg = CpuSamplerConfig {
            hz: DEFAULT_HZ,
            flush_interval,
        };
        let sampler = CpuSampler::start(
            cfg,
            move || epoch.elapsed().as_nanos() as u64,
            move |window| sink.lock().unwrap().push(window),
        )
        .unwrap_or_else(|error| panic!("the CPU sampler must work on a test host: {error}"));
        Self { sampler, windows }
    }

    fn stop(self) -> Vec<CpuProfileWindow> {
        self.sampler.stop();
        std::mem::take(&mut self.windows.lock().unwrap())
    }
}

fn rows_of<'a>(windows: &'a [CpuProfileWindow], thread: &str) -> Vec<&'a CpuProfileRow> {
    let rows = windows.iter().flat_map(|window| &window.rows);
    rows.filter(|row| row.thread == thread).collect()
}

fn sampled_time(windows: &[CpuProfileWindow], rows: &[&CpuProfileRow]) -> Duration {
    let samples: u64 = rows.iter().map(|row| row.samples).sum();
    Duration::from_nanos(samples * windows[0].sample_period_ns)
}

#[track_caller]
fn assert_close(sampled: Duration, used: Duration) {
    let ratio = sampled.as_secs_f64() / used.as_secs_f64();
    assert!(
        (0.9..1.1).contains(&ratio),
        "sampled {sampled:?} of {used:?} CPU time"
    );
}

#[test]
fn a_busy_function_is_found_under_its_thread_and_name() {
    let _serial = serial();
    let recording = Recording::start(Duration::from_millis(100));
    // The sampler starts first and the threads come later, so this also covers discovery.
    std::thread::sleep(Duration::from_millis(120));
    let busy = spawn("late-spinner", || {
        burn(Duration::from_millis(800), || {
            spin_in_a_known_function(SPIN_LOOPS)
        })
    });
    let used = busy.join().unwrap();
    let windows = recording.stop();

    let rows = rows_of(&windows, "late-spinner");
    assert_close(sampled_time(&windows, &rows), used);
    let named: Vec<_> = rows
        .iter()
        .copied()
        .filter(|row| row.symbol == "cpu_sampler::spin_in_a_known_function")
        .collect();
    assert_close(sampled_time(&windows, &named), used);
    assert!(named.iter().all(|row| row.module.starts_with("cpu_sampler")
        && row.function_offset == named[0].function_offset
        && row.tid != 0));
    let fullest = windows
        .iter()
        .max_by_key(|window| rows_of(std::slice::from_ref(window), "late-spinner").len())
        .unwrap();
    assert!(fullest.threads_sampled >= 2 && fullest.threads_unavailable == 0);
    for pair in windows.windows(2) {
        assert_eq!(pair[0].end_ns, pair[1].start_ns);
    }
}

#[test]
fn stop_delivers_the_partial_window_with_threads_that_already_ended() {
    let _serial = serial();
    let recording = Recording::start(Duration::from_secs(3600));
    let busy = spawn("short-lived", || {
        burn(Duration::from_millis(300), || {
            spin_in_a_known_function(SPIN_LOOPS)
        })
    });
    let used = busy.join().unwrap();
    std::thread::sleep(Duration::from_millis(100));
    let windows = recording.stop();
    assert_eq!(windows.len(), 1);
    assert!(windows[0].end_ns > windows[0].start_ns);
    assert_eq!(windows[0].lost_samples, 0);
    // Discovery takes up to one 50 ms scan, which a 300 ms thread notices.
    let sampled = sampled_time(&windows, &rows_of(&windows, "short-lived"));
    assert!(
        sampled > used / 2 && sampled < used * 11 / 10,
        "{sampled:?} of {used:?}"
    );
}

#[test]
fn a_sleeping_thread_and_the_sampler_itself_have_no_samples() {
    let _serial = serial();
    let done = Arc::new(AtomicBool::new(false));
    let idle = spawn("idle-sleeper", {
        let done = done.clone();
        move || {
            while !done.load(Ordering::Acquire) {
                std::thread::park();
            }
        }
    });
    let recording = Recording::start(Duration::from_millis(100));
    std::thread::sleep(Duration::from_millis(500));
    let windows = recording.stop();
    done.store(true, Ordering::Release);
    idle.thread().unpark();
    idle.join().unwrap();
    assert!(windows.len() >= 2 && windows.iter().all(|window| window.threads_sampled >= 1));
    let samples: u64 = rows_of(&windows, "idle-sleeper")
        .iter()
        .map(|row| row.samples)
        .sum();
    assert!(samples <= 1, "{samples} samples while parked");
    assert!(rows_of(&windows, "veprof-cpu").is_empty());
}

fn kernel_samples_allowed() -> bool {
    let paranoid = std::fs::read_to_string("/proc/sys/kernel/perf_event_paranoid").unwrap();
    paranoid.trim().parse::<i32>().unwrap() <= 1
}

fn burn_in_the_kernel(budget: Duration) -> Duration {
    let mut zeros = std::fs::File::open("/dev/zero").unwrap();
    burn(budget, || {
        std::io::Read::read_exact(&mut zeros, &mut [0; 1 << 16]).unwrap();
    })
}

#[test]
fn time_inside_system_calls_goes_to_kernel_functions() {
    let _serial = serial();
    let recording = Recording::start(Duration::from_millis(100));
    let busy = spawn("syscaller", || {
        burn_in_the_kernel(Duration::from_millis(400))
    });
    let used = busy.join().unwrap();
    let windows = recording.stop();
    let mut rows = rows_of(&windows, "syscaller");
    rows.retain(|row| row.module.starts_with('['));
    rows.retain(|row| row.module != "[vdso]");
    let kernel = sampled_time(&windows, &rows);
    if kernel_samples_allowed() {
        assert!(kernel > used / 4, "{kernel:?} of {used:?} in the kernel");
        assert!(
            rows.iter()
                .any(|row| row.module == "[kernel]" && row.symbol != "[kernel]")
        );
    } else {
        assert!(kernel.is_zero(), "refused kernel samples were delivered");
    }
}

#[test]
fn hand_mapped_guest_code_is_named_from_its_pdata() {
    let _serial = serial();
    const SIZE: usize = 0x4000;
    const SPIN_RVA: usize = 0x1040;
    // SAFETY: a fresh anonymous mapping, leaked so it stays valid for every sampler.
    let base = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            SIZE,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(base, libc::MAP_FAILED);
    let put = |at: usize, bytes: &[u8]| {
        assert!(at + bytes.len() <= SIZE);
        // SAFETY: bounds checked against the mapping above.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.cast::<u8>().add(at), bytes.len())
        };
    };
    put(0, b"MZ");
    put(0x3c, &0x80u32.to_le_bytes());
    put(0x80, b"PE\0\0");
    put(0x84, &0x8664u16.to_le_bytes());
    put(0x94, &240u16.to_le_bytes());
    put(0x98, &0x20bu16.to_le_bytes());
    put(0x98 + 108, &16u32.to_le_bytes());
    put(0x98 + 136, &0x400u32.to_le_bytes());
    put(0x98 + 140, &24u32.to_le_bytes());
    let entries = [0x1000u32, 0x1010, 0x600, SPIN_RVA as u32, 0x1080, 0x600];
    for (index, field) in entries.iter().enumerate() {
        put(0x400 + index * 4, &field.to_le_bytes());
    }
    put(0x600, &[1, 0, 0, 0]);
    // sub rdi, 1; jnz -6; ret
    put(SPIN_RVA, &[0x48, 0x83, 0xef, 0x01, 0x75, 0xfa, 0xc3]);
    // SAFETY: the image above is complete and never unmapped.
    unsafe { register_guest_image("title.exe", base as usize, SIZE) };

    let entry = base as usize + SPIN_RVA;
    let recording = Recording::start(Duration::from_millis(100));
    let guest = spawn("guest-thread", move || {
        // SAFETY: the bytes at `entry` are a whole SysV function of one integer argument.
        let spin: extern "C" fn(u64) = unsafe { std::mem::transmute(entry) };
        burn(Duration::from_millis(400), || spin(SPIN_LOOPS))
    });
    let used = guest.join().unwrap();
    let windows = recording.stop();
    let rows: Vec<_> = rows_of(&windows, "guest-thread")
        .into_iter()
        .filter(|row| row.module == "title.exe")
        .collect();
    assert!(sampled_time(&windows, &rows) > used / 2);
    assert!(
        rows.iter()
            .all(|row| row.symbol == "sub_1040" && row.function_offset == SPIN_RVA as u64)
    );
}

#[test]
fn settings_out_of_range_are_refused() {
    probe(DEFAULT_HZ).unwrap_or_else(|error| panic!("perf events must work here: {error}"));
    for hz in [0, MAX_HZ + 1] {
        assert!(matches!(
            probe(hz),
            Err(CpuSamplerError::InvalidRate { .. })
        ));
    }
    let cfg = CpuSamplerConfig {
        flush_interval: Duration::ZERO,
        ..Default::default()
    };
    let started = CpuSampler::start(cfg, || 0, |_| {});
    assert!(matches!(
        started,
        Err(CpuSamplerError::InvalidFlushInterval { .. })
    ));
}

/// CPU time of the one thread of this process that is named `name`.
fn thread_cpu_time(name: &str) -> Duration {
    for entry in std::fs::read_dir("/proc/self/task").unwrap() {
        let path = entry.unwrap().path();
        let comm = std::fs::read_to_string(path.join("comm")).unwrap_or_default();
        if comm.trim_end() == name {
            let stat = std::fs::read_to_string(path.join("schedstat")).unwrap();
            return Duration::from_nanos(stat.split(' ').next().unwrap().parse().unwrap());
        }
    }
    panic!("no thread is named {name}");
}

#[test]
fn the_sampler_costs_under_one_percent_with_24_busy_threads() {
    let _serial = serial();
    const THREADS: usize = 24;
    let recording = Recording::start(Duration::from_secs(1));
    let done = Arc::new(AtomicBool::new(false));
    let workers: Vec<_> = (0..THREADS)
        .map(|index| {
            let done = done.clone();
            spawn(&format!("busy-{index}"), move || {
                while !done.load(Ordering::Relaxed) {
                    spin_in_a_known_function(SPIN_LOOPS);
                }
            })
        })
        .collect();
    // Symbol tables load at the first sample that needs them, a one-off cost reported on its own.
    let warm_up = spawn("warm-up", || burn_in_the_kernel(Duration::from_millis(200)));
    warm_up.join().unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    let loaded = || {
        let windows = recording.windows.lock().unwrap();
        let mut rows = windows.iter().flat_map(|window| &window.rows);
        windows.len() >= 2 && (!kernel_samples_allowed() || rows.any(|r| r.module == "[kernel]"))
    };
    while !loaded() {
        assert!(Instant::now() < deadline, "no window with kernel rows");
        std::thread::sleep(Duration::from_millis(50));
    }
    let loading = thread_cpu_time("veprof-cpu");
    let process_start = cpu_time(libc::CLOCK_PROCESS_CPUTIME_ID);
    std::thread::sleep(Duration::from_secs(4));
    let sampler = thread_cpu_time("veprof-cpu") - loading;
    let process = cpu_time(libc::CLOCK_PROCESS_CPUTIME_ID) - process_start;
    done.store(true, Ordering::Relaxed);
    for worker in workers {
        worker.join().unwrap();
    }
    let windows = recording.stop();
    let share = sampler.as_secs_f64() / process.as_secs_f64();
    let samples: u64 = windows
        .iter()
        .flat_map(|w| &w.rows)
        .map(|r| r.samples)
        .sum();
    let lost: u64 = windows.iter().map(|window| window.lost_samples).sum();
    println!(
        "sampler {sampler:?} of {process:?} process CPU time = {:.3}%, after {loading:?} of start-up ({samples} samples, {lost} lost)",
        share * 100.0
    );
    assert_eq!(lost, 0);
    assert!(share < 0.01, "{:.3}% sampler CPU time", share * 100.0);
}

const FEW_FDS_ENV: &str = "VEPROF_TEST_SPARE_FDS";

/// Runs only as the child of the next test: the descriptor limit is process-wide.
#[test]
fn few_descriptors_child() {
    let Ok(spare) = std::env::var(FEW_FDS_ENV) else { return };
    // The next free descriptor; everything below it is in use.
    let next = {
        use std::os::fd::AsRawFd;
        std::fs::File::open("/dev/null").unwrap().as_raw_fd() as u64
    };
    let limit = next + spare.parse::<u64>().unwrap();
    let limit = libc::rlimit { rlim_cur: limit, rlim_max: limit };
    // SAFETY: passes one live struct.
    assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limit) }, 0);
    let sampled = Arc::new(Mutex::new(0));
    let sink = sampled.clone();
    let started = CpuSampler::start(
        CpuSamplerConfig::default(),
        || 0,
        move |window| *sink.lock().unwrap() += window.threads_sampled,
    );
    match started {
        Ok(sampler) => {
            sampler.stop();
            assert!(*sampled.lock().unwrap() > 0, "started without a sampled thread");
            println!("outcome=started");
        }
        Err(error) => println!("outcome=refused {error}"),
    }
}

#[test]
fn start_succeeds_only_with_a_sampled_thread_when_descriptors_run_out() {
    let _serial = serial();
    let (mut started, mut refused) = (0, 0);
    for spare in 0..=8 {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "few_descriptors_child", "--nocapture", "--test-threads=1"])
            .env(FEW_FDS_ENV, spare.to_string())
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "{spare} spare descriptors: {text}{}", String::from_utf8_lossy(&out.stderr));
        started += u32::from(text.contains("outcome=started"));
        refused += u32::from(text.contains("outcome=refused"));
    }
    assert_eq!(started + refused, 9);
    assert!(started > 0 && refused > 2, "{started} started, {refused} refused");
}
