use super::*;

/// The queue's table has spare slots past the 2020 ones, each its own
/// logging stub, so a newer method never jumps past the table.
#[test]
fn the_queue_table_has_room_after_its_last_method() {
    let table = &QUEUE_VTABLE.0;
    assert!(table.len() >= 16, "{} slots", table.len());
    let spares = &table[12..];
    assert!(spares.iter().all(|f| !f.is_null()));
    for (i, f) in spares.iter().enumerate() {
        assert!(!spares[..i].contains(f), "spare slot {} repeats", 12 + i);
    }
}

#[test]
fn the_staging_gate_charges_plain_files_and_the_overlapping_decode_buffers() {
    let base = Request {
        options: 0, destination: std::ptr::null_mut(), _page_offset: 0, destination_size: 64 << 20,
        source: std::ptr::null(), offset: 0, source_size: 8 << 20, intermediate_size: 24 << 20,
        tag: 0, name: std::ptr::null(),
    };
    let size = |options| staging_bytes(&Request { options, ..base });
    assert_eq!(size(0) * 4, STAGING);
    assert_eq!(size(MEMORY_SOURCE), 0);
    assert_eq!(size(ZLIB), 8 << 20);
    assert_eq!(size(ZLIB | 2), STAGING);
    assert_eq!(size(MEMORY_SOURCE | ZLIB | 2), 24 << 20);
}

fn queue_for_test() -> *mut Instance<Queue> {
    let desc = QueueDesc { source_type: 0, capacity: 8, priority: 0, name: std::ptr::null(), unknown: 1 };
    let mut raw = std::ptr::null_mut();
    assert_eq!(create_queue(std::ptr::null(), &desc, std::ptr::null(), &mut raw), S_OK);
    raw.cast()
}

fn global_scheduler_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn cancelling_a_queue_leaves_an_overlapping_running_read_protected() {
    let _serial = global_scheduler_test_lock();
    let (a, b) = (queue_for_test(), queue_for_test());
    let mut bytes = [0u8; 96];
    let source = [1u8; 32];
    let at = bytes.as_ptr() as usize;
    let r = Request {
        options: MEMORY_SOURCE, destination: bytes.as_mut_ptr().cast(), _page_offset: 0, destination_size: 32,
        source: source.as_ptr().cast(), offset: 0, source_size: 32, intermediate_size: 0, tag: 0, name: std::ptr::null(),
    };
    enqueue_request(a, &r);
    enqueue_request(b, &r);
    enqueue_request(b, &Request { destination: bytes[64..].as_mut_ptr().cast(), ..r });
    assert!(destination_in_flight(at + 64, 32));

    let scheduler = scheduler().unwrap();
    let job = {
        let mut lanes = scheduler.lock();
        // SAFETY: the test holds its newly created queue until `release`.
        let id = unsafe { (*a).state.id };
        lanes.submit(id);
        assert!(lanes.destinations.meets(at, 32));
        let job = lanes.start().expect("the submitted read");
        assert_eq!(job.lane, id);
        job
    };
    close(b);
    assert!(!destination_in_flight(at + 64, 32));
    assert!(destination_in_flight(at + 31, 1));
    scheduler.lock().finish(&job, Err(E_INVALIDARG));
    assert!(!destination_in_flight(at, 32));
    release(a);
    release(b);
}

#[test]
fn dstorage_workers_are_capped_by_installed_memory() {
    assert_eq!(dstorage_workers_for(Some(15), 16), 4);
    assert_eq!(dstorage_workers_for(Some(16), 16), 4);
    assert_eq!(dstorage_workers_for(Some(17), 16), 6);
    assert_eq!(dstorage_workers_for(Some(23), 16), 6);
    assert_eq!(dstorage_workers_for(Some(24), 16), 6);
    assert_eq!(dstorage_workers_for(Some(25), 16), 12);
    assert_eq!(dstorage_workers_for(Some(31), 24), 12);
    assert_eq!(dstorage_workers_for(Some(32), 16), 12);
    assert_eq!(dstorage_workers_for(Some(33), 32), 16);
    assert_eq!(dstorage_workers_for(Some(63), 32), 16);
    assert_eq!(dstorage_workers_for(Some(64), 32), 16);
    assert_eq!(dstorage_workers_for(Some(65), 32), 24);
    assert_eq!(dstorage_workers_for(Some(128), 32), 24);
    assert_eq!(dstorage_workers_for(None, 12), 8);
    assert_eq!(dstorage_workers_for(Some(32), 4), 4);
    assert_eq!(dstorage_workers_for(Some(16), 0), 1);
}

fn test_lanes(staging: u64) -> Lanes {
    Lanes {
        lanes: HashMap::new(),
        destinations: Default::default(),
        next_id: 0,
        next_seq: 0,
        loaded: 0,
        staged: 0,
        staging,
        starved: false,
        blocked: None,
        clock: [0; 3],
        now: 0,
        lane_now: [0; 3],
    }
}

fn test_req(source_size: u32, options: u64) -> Request {
    Request {
        options,
        destination: std::ptr::null_mut(),
        _page_offset: 0,
        destination_size: source_size,
        source: std::ptr::null(),
        offset: 0,
        source_size,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    }
}

fn push_read(lanes: &mut Lanes, id: u64, source_size: u32) {
    let request = test_req(source_size, 0);
    let reg = lanes.destinations.register(request.address_destination());
    let queued = lanes.try_enqueue_read(id, OwnedRead { request, file: None, into: None, reg });
    assert!(queued.is_ok(), "lane {id} had no room for test read");
    lanes.submit(id);
}

#[test]
fn start_bypasses_head_of_line_blocking_across_lanes_and_allows_first_large_request() {
    let mut lanes = test_lanes(16 << 20);
    lanes.lanes.insert(1, Lane::new(1, 8));
    lanes.lanes.insert(2, Lane::new(0, 8));

    // First large request (> staging) is still allowed when staged == 0.
    push_read(&mut lanes, 1, 20 << 20);
    let mut large = lanes.start().expect("first large request allowed");
    assert_eq!(large.lane, 1);
    assert_eq!(lanes.staged, 20 << 20);
    lanes.release_staging(&mut large);
    assert_eq!(lanes.staged, 0);
    assert_eq!(large.staging, 0);
    lanes.finish(&large, Ok(()));
    assert_eq!(lanes.staged, 0);

    // Hold 10 MiB in flight; high-priority lane 1 wants 12 MiB (doesn't fit),
    // normal-priority lane 2 wants 4 MiB (fits) -> lane 2 starts instead of HoL blocking.
    push_read(&mut lanes, 2, 10 << 20);
    let hold = lanes.start().expect("10 MiB request fits");
    assert_eq!(lanes.staged, 10 << 20);

    push_read(&mut lanes, 1, 12 << 20);
    push_read(&mut lanes, 2, 4 << 20);

    let small = lanes.start().expect("smaller lane 2 request bypasses HoL");
    assert_eq!(small.lane, 2);
    assert_eq!(lanes.staged, 14 << 20);
    assert!(!lanes.starved);

    // Now only lane 1's 12 MiB remains and doesn't fit -> starved.
    assert!(lanes.start().is_none());
    assert!(lanes.starved);

    lanes.finish(&hold, Ok(()));
    lanes.finish(&small, Ok(()));
    assert_eq!(lanes.staged, 0);
    let now_fits = lanes.start().expect("lane 1 fits once staging freed");
    assert_eq!(now_fits.lane, 1);
    lanes.finish(&now_fits, Ok(()));
}

#[test]
fn start_prevents_hol_starvation_under_sustained_small_requests() {
    // 1. Sustained stream of small requests while a holding job keeps staging > 0.
    let mut lanes = test_lanes(16 << 20);
    lanes.lanes.insert(1, Lane::new(1, 32));
    lanes.lanes.insert(2, Lane::new(0, 64));

    push_read(&mut lanes, 2, 10 << 20);
    let hold = lanes.start().expect("10 MiB hold starts");
    assert_eq!(lanes.staged, 10 << 20);

    push_read(&mut lanes, 1, 12 << 20);
    for _ in 0..8 {
        push_read(&mut lanes, 2, 2 << 20);
    }

    let mut bypasses = 0usize;
    for _ in 0..(MAX_HOL_BYPASS + 4) {
        if let Some(job) = lanes.start() {
            assert_eq!(job.lane, 2, "only small fitting requests may bypass hold");
            bypasses += 1;
            lanes.finish(&job, Ok(()));
            push_read(&mut lanes, 2, 2 << 20);
        } else {
            assert!(lanes.starved);
            break;
        }
    }
    assert_eq!(bypasses, MAX_HOL_BYPASS);

    lanes.finish(&hold, Ok(()));
    assert_eq!(lanes.staged, 0);
    let large = lanes
        .start()
        .expect("blocked large winner starts immediately after drain");
    assert_eq!(large.lane, 1);
    assert_eq!(large.staging, 12 << 20);
    lanes.finish(&large, Ok(()));
    lanes.drain_lane_queued(1);
    lanes.drain_lane_queued(2);

    // 2. Partial drain where hold finishes while a 6 MiB bypass stays in flight:
    //    subsequent 6 MiB requests cannot keep staged >= 6 MiB forever.
    let mut lanes = test_lanes(16 << 20);
    lanes.lanes.insert(1, Lane::new(1, 32));
    lanes.lanes.insert(2, Lane::new(0, 64));

    push_read(&mut lanes, 2, 8 << 20);
    let hold = lanes.start().expect("8 MiB hold starts");
    push_read(&mut lanes, 1, 12 << 20);
    push_read(&mut lanes, 2, 6 << 20);
    push_read(&mut lanes, 2, 6 << 20);

    let mut in_flight = lanes.start().expect("first 6 MiB bypasses hold");
    assert_eq!(in_flight.lane, 2);
    lanes.finish(&hold, Ok(()));
    assert_eq!(lanes.staged, 6 << 20);

    let mut total_bypasses = 1usize;
    for _ in 0..MAX_HOL_BYPASS {
        push_read(&mut lanes, 2, 6 << 20);
        if let Some(next) = lanes.start() {
            assert_eq!(next.lane, 2);
            total_bypasses += 1;
            lanes.finish(&in_flight, Ok(()));
            in_flight = next;
        } else {
            assert!(lanes.starved);
            break;
        }
    }
    assert_eq!(total_bypasses, MAX_HOL_BYPASS);
    assert!(lanes.start().is_none());
    assert!(lanes.starved);

    lanes.finish(&in_flight, Ok(()));
    assert_eq!(lanes.staged, 0);
    let large = lanes
        .start()
        .expect("12 MiB winner starts once remaining bypass drains");
    assert_eq!(large.lane, 1);
    lanes.finish(&large, Ok(()));
    lanes.drain_lane_queued(1);
    lanes.drain_lane_queued(2);

    // 3. Oversized winner (> staging) still starts at staged == 0 even with small stream.
    let mut lanes = test_lanes(16 << 20);
    lanes.lanes.insert(1, Lane::new(1, 32));
    lanes.lanes.insert(2, Lane::new(0, 64));

    push_read(&mut lanes, 2, 10 << 20);
    let hold = lanes.start().expect("10 MiB hold starts");
    push_read(&mut lanes, 1, 20 << 20);
    for _ in 0..8 {
        push_read(&mut lanes, 2, 2 << 20);
    }

    for _ in 0..MAX_HOL_BYPASS {
        let job = lanes.start().expect("bypass within budget");
        assert_eq!(job.lane, 2);
        lanes.finish(&job, Ok(()));
        push_read(&mut lanes, 2, 2 << 20);
    }
    assert!(lanes.start().is_none());
    assert!(lanes.starved);

    lanes.finish(&hold, Ok(()));
    assert_eq!(lanes.staged, 0);
    let oversized = lanes
        .start()
        .expect("oversized request starts when staged == 0");
    assert_eq!(oversized.lane, 1);
    assert_eq!(lanes.staged, 20 << 20);
    lanes.finish(&oversized, Ok(()));

    let resumed = lanes
        .start()
        .expect("small stream resumes once oversized finishes");
    assert_eq!(resumed.lane, 2);
    lanes.finish(&resumed, Ok(()));
    lanes.drain_lane_queued(1);
    lanes.drain_lane_queued(2);
}

fn status_array_for_test(capacity: usize) -> Array {
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        StatusArray { entries },
    )
    .cast()
}

struct TempFile(std::path::PathBuf);

impl TempFile {
    fn create(bytes: &[u8]) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "vesuvite_dstorage_r5c2_{}_{}.bin",
            std::process::id(),
            n
        ));
        std::fs::write(&path, bytes).expect("write temp test file");
        Self(path)
    }

    fn open_instance(&self) -> *mut Instance<File> {
        let file = std::fs::File::open(&self.0).expect("open temp test file");
        Instance::create(
            Object::new("dstorage file", &FILE_VTABLE),
            File { file, id: None },
        )
        .cast()
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn close_lane_with_running_and_unsubmitted_no_deadlock() {
    let _serial = global_scheduler_test_lock();
    let leaks_before = super::destinations::DEST_LEAK.get();
    let q = queue_for_test();
    let status = status_array_for_test(1);
    // SAFETY: test owns `q` until `release(q)` below.
    let id = unsafe { (*q).state.id };

    let entered = std::sync::Arc::new(std::sync::Barrier::new(2));
    let proceed = std::sync::Arc::new(std::sync::Barrier::new(2));
    let (drain_tx, drain_rx) = std::sync::mpsc::channel();
    let _gate = test_gate::install(
        id,
        Some(std::sync::Arc::clone(&entered)),
        Some(std::sync::Arc::clone(&proceed)),
        None,
        Some(drain_tx),
    );

    let source = [0x5au8; 32];
    let mut dst1 = [0u8; 32];
    let mut dst2 = [0u8; 32];
    let mut dst3 = [0u8; 32];
    let at1 = dst1.as_ptr() as usize;
    let at2 = dst2.as_ptr() as usize;
    let at3 = dst3.as_ptr() as usize;

    let req1 = Request {
        options: MEMORY_SOURCE,
        destination: dst1.as_mut_ptr().cast(),
        _page_offset: 0,
        destination_size: 32,
        source: source.as_ptr().cast(),
        offset: 0,
        source_size: 32,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    };
    enqueue_request(q, &req1);
    submit(q);
    entered.wait();

    enqueue_request(q, &Request { destination: dst2.as_mut_ptr().cast(), ..req1 });
    enqueue_request(q, &Request { destination: dst3.as_mut_ptr().cast(), ..req1 });
    enqueue_status(q, status, 0);
    assert!(destination_in_flight(at1, 32));
    assert!(destination_in_flight(at2, 32));
    assert!(destination_in_flight(at3, 32));

    let q_addr = q as usize;
    let closer = std::thread::spawn(move || close(q_addr as QueueRef));
    drain_rx.recv().expect("close_lane drained unsubmitted reads");

    assert!(!destination_in_flight(at2, 32));
    assert!(!destination_in_flight(at3, 32));
    assert!(destination_in_flight(at1, 32));

    proceed.wait();
    closer.join().expect("close_lane completes without deadlock");

    assert!(!destination_in_flight(at1, 32));
    assert_eq!(dst1, source);
    assert_eq!(status_result(status, 0), E_ABORT);
    assert_eq!(super::destinations::DEST_LEAK.get(), leaks_before);
    release(status);
    release(q);
}

#[test]
fn reject_on_full_releases_token_under_lock() {
    let _serial = global_scheduler_test_lock();
    let leaks_before = super::destinations::DEST_LEAK.get();
    let tmp = TempFile::create(b"0123456789abcdef");
    let file_ptr = tmp.open_instance();
    let scheduler = scheduler().expect("scheduler starts");
    let mut lanes = scheduler.lock();
    lanes.next_id += 1;
    let lane_id = lanes.next_id;
    lanes.lanes.insert(lane_id, Lane::new(0, 2));

    let mut req1 = test_req(64, MEMORY_SOURCE);
    req1.destination = 0x10_0000 as *mut c_void;
    let reg1 = lanes.destinations.register(req1.address_destination());
    assert!(lanes.try_enqueue_read(
        lane_id,
        OwnedRead { request: req1, file: None, into: None, reg: reg1 }
    ).is_ok());
    assert!(lanes.destinations.meets(0x10_0000, 64));

    let mut req2 = test_req(64, 0);
    req2.destination = 0x20_0000 as *mut c_void;
    req2.source = file_ptr.cast();
    let hold = FileHold::acquire(&req2);
    assert!(hold.is_some());
    // SAFETY: `file_ptr` is alive with title + `hold` refs.
    assert_eq!(unsafe { &*file_ptr }.refs.load(Ordering::Acquire), 2);
    let reg2 = lanes.destinations.register(req2.address_destination());
    assert!(lanes.destinations.meets(0x20_0000, 64));

    let rejected = lanes
        .try_enqueue_read(
            lane_id,
            OwnedRead { request: req2, file: hold, into: None, reg: reg2 },
        )
        .expect_err("full lane must reject");
    assert!(!lanes.destinations.meets(0x20_0000, 64));
    assert!(lanes.destinations.meets(0x10_0000, 64));
    // SAFETY: `FileHold` stays alive until dropped outside the scheduler lock.
    assert_eq!(unsafe { &*file_ptr }.refs.load(Ordering::Acquire), 2);

    let drained = lanes.drain_lane_queued(lane_id).expect("lane exists");
    assert!(!lanes.destinations.meets(0x10_0000, 64));

    let mut req3 = test_req(64, MEMORY_SOURCE);
    req3.destination = 0x30_0000 as *mut c_void;
    let reg3 = lanes.destinations.register(req3.address_destination());
    let rejected_closed = lanes
        .try_enqueue_read(
            lane_id,
            OwnedRead { request: req3, file: None, into: None, reg: reg3 },
        )
        .expect_err("closed lane must reject");
    assert!(!lanes.destinations.meets(0x30_0000, 64));
    lanes.lanes.remove(&lane_id);
    drop(lanes);

    drop(rejected);
    drop(drained);
    drop(rejected_closed);
    // SAFETY: `FileHold` was released outside the scheduler lock so only the title ref remains.
    assert_eq!(unsafe { &*file_ptr }.refs.load(Ordering::Acquire), 1);
    assert_eq!(super::destinations::DEST_LEAK.get(), leaks_before);
    assert_eq!(release(file_ptr), 0);
}

#[test]
fn title_release_file_mid_read() {
    let _serial = global_scheduler_test_lock();
    let leaks_before = super::destinations::DEST_LEAK.get();
    let payload = *b"directstorage-file-hold-payload!";
    let tmp = TempFile::create(&payload);
    let file_ptr = tmp.open_instance();
    assert_eq!(add_ref_instance(file_ptr), 2);
    let q = queue_for_test();
    let status = status_array_for_test(1);
    // SAFETY: test owns `q` until `release(q)` below.
    let id = unsafe { (*q).state.id };

    let entered = std::sync::Arc::new(std::sync::Barrier::new(2));
    let proceed = std::sync::Arc::new(std::sync::Barrier::new(2));
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let _gate = test_gate::install(
        id,
        Some(std::sync::Arc::clone(&entered)),
        Some(std::sync::Arc::clone(&proceed)),
        Some(done_tx),
        None,
    );

    let mut dst = [0u8; 32];
    let req = Request {
        options: 0,
        destination: dst.as_mut_ptr().cast(),
        _page_offset: 0,
        destination_size: 32,
        source: file_ptr.cast(),
        offset: 0,
        source_size: 32,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    };
    enqueue_request(q, &req);
    enqueue_status(q, status, 0);
    // SAFETY: `file_ptr` has the test observer ref, the title ref, and `FileHold`.
    assert_eq!(unsafe { &*file_ptr }.refs.load(Ordering::Acquire), 3);
    submit(q);
    entered.wait();

    assert_eq!(release(file_ptr), 2);
    proceed.wait();
    done_rx.recv().expect("worker finished file read");
    close(q);

    // SAFETY: `FileHold` dropped on completion so only the test observer ref remains.
    assert_eq!(unsafe { &*file_ptr }.refs.load(Ordering::Acquire), 1);
    assert_eq!(release(file_ptr), 0);
    assert!(is_complete(status, 0));
    assert_eq!(status_result(status, 0), S_OK);
    assert_eq!(dst, payload);

    let file_ptr2 = tmp.open_instance();
    assert_eq!(add_ref_instance(file_ptr2), 2);
    let q2 = queue_for_test();
    let req2 = Request { source: file_ptr2.cast(), ..req };
    enqueue_request(q2, &req2);
    // SAFETY: `file_ptr2` has the test observer ref, the title ref, and `FileHold`.
    assert_eq!(unsafe { &*file_ptr2 }.refs.load(Ordering::Acquire), 3);
    assert_eq!(release(file_ptr2), 2);
    close(q2);
    // SAFETY: `FileHold` dropped on lane close outside `LANES` so only the test observer ref remains.
    assert_eq!(unsafe { &*file_ptr2 }.refs.load(Ordering::Acquire), 1);
    assert_eq!(release(file_ptr2), 0);

    assert_eq!(super::destinations::DEST_LEAK.get(), leaks_before);
    release(status);
    release(q);
    release(q2);
}

#[test]
fn destinations_balanced_property() {
    let _serial = global_scheduler_test_lock();
    let leaks_before = super::destinations::DEST_LEAK.get();
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let mut lanes = test_lanes(64 << 20);
    let mut lane_ids = Vec::new();
    let mut running_jobs: Vec<Job> = Vec::new();
    let mut oracle: HashMap<u64, Vec<Option<(usize, usize)>>> = HashMap::new();
    let mut next_lane_id = 1u64;

    let scan = |oracle: &HashMap<u64, Vec<Option<(usize, usize)>>>, at: usize, len: usize| {
        let end = at.saturating_add(len.max(1));
        oracle
            .values()
            .flatten()
            .flatten()
            .any(|&(a, n)| a < end && at < a.saturating_add(n.max(1)))
    };

    for _ in 0..4000 {
        let op = next() % 100;
        if lane_ids.is_empty() || (op < 8 && lane_ids.len() < 8) {
            let id = next_lane_id;
            next_lane_id += 1;
            let cap = (next() % 5 + 2) as u16;
            let prio = (next() % 3) as i8 - 1;
            lanes.lanes.insert(id, Lane::new(prio, cap));
            lane_ids.push(id);
            oracle.insert(id, Vec::new());
            continue;
        }
        if op < 48 {
            let id = lane_ids[(next() as usize) % lane_ids.len()];
            let is_page = (next() % 8) == 0;
            let addr = ((next() % 64) as usize) << 12;
            let len = if (next() % 7) == 0 { 0 } else { (1usize << (next() % 6)) << 10 };
            let mut req = test_req(len as u32, if is_page { PAGE_DESTINATION } else { MEMORY_SOURCE });
            req.destination = addr as *mut c_void;
            let dest = req.address_destination();
            let reg = lanes.destinations.register(dest);
            if lanes.try_enqueue_read(id, OwnedRead { request: req, file: None, into: None, reg }).is_ok() {
                oracle.get_mut(&id).unwrap().push(dest);
            }
        } else if op < 62 {
            let id = lane_ids[(next() as usize) % lane_ids.len()];
            lanes.submit(id);
        } else if op < 78 {
            if let Some(job) = lanes.start() {
                running_jobs.push(job);
            }
        } else if op < 92 {
            if !running_jobs.is_empty() {
                let idx = (next() as usize) % running_jobs.len();
                let job = running_jobs.swap_remove(idx);
                let dest = job.request.address_destination();
                lanes.finish(&job, Ok(()));
                if let Some(list) = oracle.get_mut(&job.lane) {
                    if let Some(pos) = list.iter().position(|&d| d == dest) {
                        list.swap_remove(pos);
                    }
                }
            }
        } else {
            let idx = (next() as usize) % lane_ids.len();
            let id = lane_ids.swap_remove(idx);
            lanes.drain_lane_queued(id);
            let mut still_running = Vec::new();
            for job in running_jobs.drain(..) {
                if job.lane == id {
                    lanes.finish(&job, Ok(()));
                } else {
                    still_running.push(job);
                }
            }
            running_jobs = still_running;
            lanes.lanes.remove(&id);
            oracle.remove(&id);
        }

        for _ in 0..4 {
            let at = ((next() % 68) as usize) << 12;
            let len = if (next() % 5) == 0 { 0 } else { (1usize << (next() % 5)) << 10 };
            assert_eq!(lanes.destinations.meets(at, len), scan(&oracle, at, len));
        }
    }

    for job in running_jobs.drain(..) {
        lanes.finish(&job, Ok(()));
    }
    for id in lane_ids.drain(..) {
        lanes.drain_lane_queued(id);
        lanes.lanes.remove(&id);
    }
    assert!(lanes.destinations.is_empty());
    assert_eq!(super::destinations::DEST_LEAK.get(), leaks_before);
}

#[test]
fn a_dropped_destination_token_counts_a_release_leak_and_stays_protected() {
    let _serial = global_scheduler_test_lock();
    let leaks_before = super::destinations::DEST_LEAK.get();
    let (at, len) = (0x2000usize, 64usize);
    let scheduler = scheduler().expect("scheduler starts");
    let token = scheduler.lock().destinations.register(Some((at, len)));
    assert!(destination_in_flight(at, len));

    drop(token);

    assert_eq!(super::destinations::DEST_LEAK.get(), leaks_before + 1);
    let row = vesuvite_core::faults::snapshot_nonzero()
        .into_iter()
        .find(|r| (r.subsystem, r.name) == ("hle.dstorage", "dest_leak"))
        .expect("the leak counter is registered and nonzero");
    assert_eq!(row.kind, vesuvite_core::faults::FaultKind::Invariant);
    assert_eq!(row.count, leaks_before + 1);
    assert!(destination_in_flight(at, len));
    assert!(destination_in_flight(at + len - 1, 1));
    assert!(scheduler.lock().destinations.meets(at + 8, 8));
    assert!(!destination_in_flight(at + len, 1));
}
