//! Memory given back while the card works: a buffer of the title's inside an area, the piece's memory and a segment of list memory.

use std::time::{Duration, Instant};

use super::*;

const HALF: u64 = 30 * MIB;
/// Copies of one submission, 1.9 GiB of RAM read over the bus: the driver's job, which it may reset after about 5 s.
const COPIES: usize = 64;
/// A submission alone has to take less than this, or nothing more is handed in.
const JOB_MOST: Duration = Duration::from_secs(1);
/// The work the card is to have while memory goes, and the most submissions it is made of.
const WORK: Duration = Duration::from_millis(1700);
const JOBS_MOST: u32 = 64;
const WAIT_NS: u64 = 10_000_000_000;

/// The card's work: copies of `from` into `into`, each behind the last one's writes. The last job also copies `into`'s first and last page to `back`.
struct Work<'a> {
    card: &'a Card,
    backend: &'static VulkanBackend,
    from: (BufferId, u64),
    into: BufferId,
    back: BufferId,
    fence: vesuvite_gpu_abi::FenceHandle,
    lists: Vec<CmdListHandle>,
}

impl Work<'_> {
    fn job(&mut self, last: bool) -> CmdListHandle {
        let cmd = self.backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
        let copy = (BarrierSync::COPY, BarrierAccess::COPY_DEST);
        for _ in 0..COPIES {
            self.card.barrier(cmd, copy, copy);
            self.backend.cmd_copy_buffer_region(cmd, self.into, 0, self.from.0, self.from.1, HALF);
        }
        if last {
            self.card.barrier(cmd, copy, (BarrierSync::COPY, BarrierAccess::COPY_SOURCE));
            self.backend.cmd_copy_buffer_region(cmd, self.back, 0, self.into, 0, PAGE);
            self.backend.cmd_copy_buffer_region(cmd, self.back, PAGE, self.into, HALF - PAGE, PAGE);
            self.card.barrier(cmd, copy, (BarrierSync::HOST, BarrierAccess::HOST_READ));
        }
        self.backend.close_cmd_list(cmd).expect("closed");
        self.lists.push(cmd);
        cmd
    }

    fn submit(&self, cmd: CmdListHandle, value: Option<u64>) {
        card_case::may_submit();
        let signals: Vec<_> = value.map(|value| (self.fence, value)).into_iter().collect();
        self.backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &signals).expect("submitted");
    }

    /// One job by itself, waited for: how long it took. One that takes [`JOB_MOST`] ends the case here, with nothing more handed in.
    fn alone(&mut self, value: u64) -> Duration {
        let cmd = self.job(false);
        let started = Instant::now();
        self.submit(cmd, Some(value));
        println!("job {value} handed in");
        assert!(self.backend.fence_wait_cpu(self.fence, value, WAIT_NS).expect("waited"), "the card did not answer in 10 s");
        // Planted (`slow`, llvmpipe alone, as every planted fault): a card on which the job takes too long.
        let took = if planted().as_deref() == Some("slow") { JOB_MOST } else { started.elapsed() };
        assert!(took < JOB_MOST, "a submission takes {took:?}: too near the driver's limit, nothing more is handed in");
        took
    }
}

/// The last value the fence gets: the end of all the work handed in at once. 1 and 2 are the two jobs alone.
const DONE: u64 = 3;

pub(super) fn run() -> String {
    let mut title = title();
    let backend = title.backend;
    // Two buffers in the first area.
    assert!(areas::freed(title.buffers[0]));
    let [a, b] = [(); 2].map(|()| create_buffer(HALF));
    assert_eq!([a, b], [title.buffers[0], title.buffers[0] + HALF], "both in the first area");
    let ((area_a, _), (area_b, from)) = (on_card(backend, a), on_card(backend, b));
    assert_eq!(area_a, area_b, "one buffer on the card");
    fill_title(a, HALF, 0x11);
    fill_title(b, HALF, 0x22);
    fill_title(PIECE_AT, PIECE, 0x33);

    let into = backend.create_buffer(MemoryKind::Card, MemoryPool::Copies, HALF, false, false).expect("card memory");
    let back = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, 2 * PAGE, false, false).expect("readback");
    title.card.live(b, HALF);
    let fence = backend.create_fence(0).expect("a fence");
    let mut work = Work { card: &title.card, backend, from: (area_b, from), into, back, fence, lists: Vec::new() };
    // The first wakes the card and the bus from rest; the second says what a job takes.
    let first = work.alone(1);
    let one = work.alone(2);
    let jobs = (WORK.as_secs_f64() / one.as_secs_f64()).ceil().clamp(2.0, f64::from(JOBS_MOST)) as u32;
    let lists: Vec<CmdListHandle> = (0..jobs).map(|job| work.job(job + 1 == jobs)).collect();
    let handed_in = Instant::now();
    for (job, &cmd) in lists.iter().enumerate() {
        work.submit(cmd, (job + 1 == lists.len()).then_some(DONE));
    }
    let lists = std::mem::take(&mut work.lists);
    // Takes the time of the end while this thread gives memory back.
    let end = std::thread::spawn(move || {
        assert!(backend.fence_wait_cpu(fence, DONE, WAIT_NS).expect("waited"), "the card did not answer in 10 s");
        Instant::now()
    });
    let at_work = || backend.fence_completed_value(fence) < DONE;
    if planted().as_deref() == Some("idle") {
        assert!(backend.fence_wait_cpu(fence, DONE, WAIT_NS).expect("waited"));
    }

    // The title frees the buffer the card does not use: its address is held back while the card has work of any kind.
    assert!(areas::freed(a));
    let other = create_buffer(HALF);
    assert!(other != a && other != b, "the address of a freed buffer was given while the card worked: {other:#x}");
    // Memory itself goes while the card works: the piece, which no job names.
    let held = imported(backend);
    let started = Instant::now();
    backend.release_fixed(title.piece.buffer);
    let let_go = started.elapsed();
    assert!(at_work(), "the card had finished before all this was done: nothing was checked");
    assert!(mapped_as(PIECE_AT, PIECE, "---p"), "the pages are given back");
    assert_eq!(imported(backend), (held.0 - 1, held.1 - PIECE));
    // And memory the layer lets go as the title's lists would: it waits for every batch submitted by then, these too.
    const SEG: u64 = LIST_MEMORY.at + 3 * SEGMENT;
    let with_segment = imported(backend);
    assert!(vesuvite_gpu::fixed::release(SEG), "the fourth segment of list memory is let go");
    assert!(mapped_as(SEG, SEGMENT, "rw") && imported(backend) == with_segment, "an import went while a submitted batch had no end yet");
    assert!(at_work(), "the card finished while the segment was looked at: nothing was checked");
    // The piece is there again at once, at its address, zero.
    let started = Instant::now();
    title.piece = make_piece(backend);
    let anew = started.elapsed();
    let still = if at_work() { "at work" } else { "done" };
    assert!(cpu(PIECE_AT, PIECE).iter().all(|&w| w == 0), "new pages are zero");
    // What the layer does to every new buffer of pieces before the title gets it.
    let started = Instant::now();
    cpu(PIECE_AT, PIECE).fill(0);
    let zeroed = started.elapsed();
    let memory = format!("the piece of {} MiB let go in {let_go:?}, made anew in {anew:?} and zeroed in {zeroed:?}, the card {still} when it was there", PIECE / MIB);
    println!("times: {memory}");
    title.card.knows(PIECE_AT, PIECE, title.piece.buffer);
    assert_eq!(imported(backend), held);
    fill_title(PIECE_AT, PIECE, 0x55);

    let on_card_for = end.join().expect("the wait for the end") - handed_in;
    let times = format!("times: two jobs of {COPIES} x {} MiB alone {first:?} and {one:?}; {jobs} handed in at once, {on_card_for:?} on the card; {memory}", HALF / MIB);
    println!("{times}");
    let got = words(unsafe { std::slice::from_raw_parts(backend.buffer_mapped_ptr(back).expect("mapped"), 2 * PAGE as usize) });
    let last = (HALF - PAGE) as usize / 4;
    assert_eq!(wrong(&got[..1024], 0, 0x22) + wrong(&got[1024..], last, 0x22), 0, "the buffer the card worked on");
    // Now the freed address is given again, as soon as no other room is left.
    let asked = (1..=32).find(|_| create_buffer(HALF) == a).expect("the address is given again once the card is done");
    // That ask took back what the batches had held, the segment too.
    assert!(mapped_as(SEG, SEGMENT, "---p"), "the segment's pages are still there after its batches ended");
    on_card(backend, a);
    assert!(cpu(a, HALF).iter().all(|&w| w == 0), "given again, it is zero");
    fill_title(a, HALF, 0x44);
    for (at, len, seed) in [(a, HALF, 0x44), (b, HALF, 0x22), (PIECE_AT, PIECE, 0x55)] {
        for from in [0, len - PAGE] {
            let got = title.card.read(at + from).expect("a buffer the card knows");
            assert_eq!(wrong(&got, from as usize / 4, seed), 0, "{at:#x}+{from:#x}: the card reads the new contents");
        }
    }
    backend.destroy_fence(fence);
    lists.into_iter().for_each(|cmd| backend.destroy_cmd_list(cmd));
    card_case::end(backend, &WINDOWS);
    format!("given back while the card had work, the freed buffer's address held back until then, given again at ask {asked}; {times}")
}

#[test]
fn a_first_job_that_takes_too_long_is_the_last_one_handed_in() {
    if !device_gate::llvmpipe_alone() {
        return device_gate::nothing_to_check("the planted fault is for llvmpipe alone");
    }
    let mut child = card_case::child("50");
    child
        .args(["--exact", "shared_ram::case_in_a_process_of_its_own", "--nocapture", "--test-threads=1"])
        .env(CASE, "give_back")
        .env(REHEARSAL, "1")
        .env("VSV_TEST_ISOLATED", "1")
        .env("VSV_PLACED_MAPS", "off")
        .env(FAULT, "slow");
    let out = child.output().expect("the case's process");
    let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert_eq!(out.status.code(), Some(101), "{said}");
    assert!(said.contains("job 1 handed in") && !said.contains("job 2 handed in") && said.contains("too near the driver's limit"), "{said}");
}
