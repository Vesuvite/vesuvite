//! Title lists whose draws read records, run by the list workers (`VSV_LIST_WORKERS`): what a bind reads is what the title's calls named, whatever the title does before the worker's turn. Each test makes the title's calls through the list's own methods in a process of its own, and compares with the same calls made on a draw state in place.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::{Acquire, Release}};
use std::time::{Duration, Instant};

use vesuvite_gpu_abi::CmdListHandle;
use vesuvite_gpu_abi::push_plan::Kind;
use vesuvite_gpu_abi::view_record::{NULL_SLOT, SLOT_MASK};

use super::super::State;
use super::super::draw::micro_capture_tests::{SimRecordsBind, real_graphics_pipeline_from, title_compute_pipeline};
use super::super::mixed_stage_tests::{ConsoleStage, table_container};
use super::closed_elsewhere_tests::{method, rewrite};
use super::live_tests::{Bench, memory, typed};
use super::program_tests::bench;
use super::report::{F, N, counted, faulted};
use crate::descriptor::TargetRef;
use crate::descriptor::cardrec::test_rig::InSlot;
use crate::descriptor::cardrec::{TableNote, bound, note};
use crate::object::This;
use crate::pipeline::host::HostPipeline;
use crate::tablefill::test_tables::{layout, persistent_table};
use crate::workers::{self, Job, Ran};

#[path = "worker_tests/captures.rs"]
mod captures;
#[path = "worker_tests/graphics.rs"]
mod graphics;
#[path = "worker_tests/hudless.rs"]
mod hudless;
#[path = "worker_tests/left_out.rs"]
mod left_out;
#[path = "worker_tests/queried.rs"]
mod queried;
#[path = "worker_tests/relaid.rs"]
mod relaid;
#[path = "worker_tests/slots.rs"]
mod slots;
#[path = "worker_tests/together.rs"]
mod together;

const WORKERS: usize = 2;
/// Of pipelines ([`pipes`]).
const KINDS: usize = 3;
/// How often a waiting thread looks, a millisecond apart: counted, as a process may be held for minutes.
const LOOKS: u32 = 20_000;

/// Whether this is the child that runs test `name` of module `module` alone, with workers asked for.
fn alone(module: &str, name: &str) -> bool {
    let test = format!("{}::{name}", module.split_once("::").expect("a module of the crate").1);
    crate::test_child::run_in_isolated_child_with("VSV_TEST_RECORDS_WORKERS", &test, |command| {
        // The check of late packets keeps every list from the workers.
        command.env("VSV_LIST_WORKERS", WORKERS.to_string()).env_remove("VSV_PACKET_CHECK");
    })
}

/// [`bench`] in a run with workers.
fn with_workers() -> Bench {
    assert_eq!(workers::count(), WORKERS);
    let b = bench();
    assert_eq!(workers::count(), WORKERS);
    b
}

/// Looks until `there` has an answer, at most [`LOOKS`] times.
fn within_looks<T>(mut there: impl FnMut() -> Option<T>) -> Option<T> {
    (0..LOOKS).find_map(|_| {
        there().or_else(|| {
            std::thread::sleep(Duration::from_millis(1));
            None
        })
    })
}

/// A title pipeline on records whose stages each read entry 0 of the table at root slot 0.
struct Pipe {
    title: This,
    host: &'static HostPipeline,
    /// The push words of its images' slots, a stage each.
    slots: Vec<usize>,
    /// The push word that says where the table is.
    root: usize,
}

impl Pipe {
    fn of(title: This, host: &'static HostPipeline) -> Self {
        let plan = host.layout.plan();
        let place = |stage: &vesuvite_gpu_abi::push_plan::StagePlan| stage.place(0, 0, Kind::Slot).map(usize::from);
        let slots = plan.first.iter().chain(&plan.pixel).filter_map(place).collect();
        let root = plan.first.as_ref().expect("a first stage").root(0).expect("a table").at.into();
        Self { title, host, slots, root }
    }

    fn compute(code: &[u8]) -> Self {
        let title = title_compute_pipeline(code);
        Self::of(title, crate::pipeline::host_pipeline(title).expect("made"))
    }

    /// Of a vertex or, if `mesh`, a mesh stage and a pixel stage, `samples` samples a pixel.
    fn graphics([first, pixel]: [&[u8]; 2], mesh: bool, samples: u64) -> Self {
        const VERTEX: u64 = 1;
        const PIXEL: u64 = 2;
        const MESH: u64 = 24;
        const SAMPLES: u64 = 17;
        const TOPOLOGY: u64 = 14;
        const TRIANGLES: u64 = 3;
        let part = |kind: u64, code: &[u8]| [kind, code.as_ptr() as u64, code.len() as u64];
        // A sample description takes two words, and the topology is the third.
        let described = [SAMPLES | samples << 32, 0, TOPOLOGY | TRIANGLES << 32];
        let (title, host) = real_graphics_pipeline_from(&[part(if mesh { MESH } else { VERTEX }, first), part(PIXEL, pixel), described]);
        assert_eq!((host.mesh, u64::from(host.samples)), (mesh, samples));
        let pipe = Self::of(title, host);
        assert_eq!(pipe.slots.len(), 2, "both stages read the image");
        pipe
    }

    /// The slot each stage of `bind`, one of this pipeline's, gets for its image.
    fn slots(&self, bind: &SimRecordsBind) -> Vec<u32> {
        self.slots.iter().map(|&at| bind.push[at]).collect()
    }

    fn root(&self, bind: &SimRecordsBind) -> u32 {
        bind.push[self.root]
    }
}

/// The programs of [`pipes`].
fn programs() -> [Vec<u8>; 4] {
    [ConsoleStage::Compute, ConsoleStage::Vertex, ConsoleStage::Mesh, ConsoleStage::Pixel].map(table_container)
}

/// One that dispatches, one that draws vertices and one that draws meshes, as nearly all the title's do.
fn pipes([compute, vertex, mesh, pixel]: &[Vec<u8>; 4]) -> [Pipe; KINDS] {
    [Pipe::compute(compute), Pipe::graphics([vertex, pixel], false, 1), Pipe::graphics([mesh, pixel], true, 1)]
}

/// A call of the title's.
enum Call {
    Pipeline(This),
    /// A table at root slot 0, behind its fill if that has a layout.
    Table { compute: bool, at: u64, filled: Option<u64> },
    QuadMask(u64),
    /// Color targets by their handles, and the depth target's.
    Targets(Vec<u64>, Option<u64>),
    Topology(u32),
    Dispatch,
    Draw,
    DrawMesh,
    /// What the title does beside its list.
    Beside(Box<dyn Fn()>),
}

impl Call {
    /// Sets `pipe`, binds the table at `at` for it and works with it once.
    fn work(pipe: &Pipe, at: u64, filled: Option<u64>) -> [Self; 3] {
        let works = match (pipe.host.compute, pipe.host.mesh) {
            (true, _) => Self::Dispatch,
            (false, true) => Self::DrawMesh,
            (false, false) => Self::Draw,
        };
        [Self::Pipeline(pipe.title), Self::Table { compute: pipe.host.compute, at, filled }, works]
    }
}

fn heap_of(b: &Bench) -> This {
    std::ptr::from_ref(b.state.view_heap().expect("the bench's")) as This
}

/// `calls` made on a draw state of their own, each at once and on this thread; its binds.
fn in_place<'a>(b: &mut Bench, calls: impl IntoIterator<Item = &'a Call>) -> Vec<SimRecordsBind> {
    let list = b.list();
    let _live = list.recording();
    let mut state = State::default();
    state.set_heaps(&[heap_of(b)]);
    let mut worked = 0;
    for call in calls {
        worked += usize::from(matches!(call, Call::Dispatch | Call::Draw | Call::DrawMesh));
        match call {
            Call::Pipeline(pipeline) => state.set_pipeline(*pipeline),
            &Call::Table { compute, at, filled } => {
                if let Some(layout) = filled {
                    crate::tablefill::filled(at, layout);
                }
                state.set_table(compute, 0, at, bound(at, list.live_serial()));
            }
            &Call::QuadMask(mask) => state.set_quad_mask(mask),
            Call::Targets(colors, depth) => {
                let colors: Vec<TargetRef> = colors.iter().map(|&color| TargetRef::rtv(color)).collect();
                state.set_targets(&list, &colors, depth.map(TargetRef::dsv).unwrap_or_default());
            }
            &Call::Topology(topology) => state.set_topology(&list, topology),
            Call::Dispatch => state.dispatch(&list, 1, 1, 1, false),
            Call::Draw => state.draw(&list, 3, 1, 0, 0),
            Call::DrawMesh => state.dispatch_mesh(&list, 1, 1, 1),
            Call::Beside(does) => does(),
        }
    }
    let binds = b.backend.take_records_binds();
    assert!(binds.iter().all(|bind| bind.cmd == list.unnamed() && !on_a_worker(bind)));
    assert_eq!(b.backend.recorded_op_count(list.unnamed()), worked, "every draw and dispatch ran");
    binds
}

/// A list of the title's, open and with the heap set.
struct TitleList {
    this: This,
    /// The number of its job.
    job: u64,
    cmd: CmdListHandle,
}

impl TitleList {
    fn new(b: &Bench) -> Self {
        let (_allocator, this) = crate::list::test_newer_list();
        let (job, cmd) = crate::list::test_names(this);
        // SAFETY: the types of the methods in the table (`list::tables`), here and below.
        let heaps: extern "win64" fn(This, u32, *const This) = unsafe { method(this, 32) };
        let heap = heap_of(b);
        heaps(this, 1, &raw const heap);
        Self { this, job, cmd }
    }

    fn calls(&self, calls: &[Call]) {
        let this = self.this;
        for call in calls {
            // SAFETY: as in `new`.
            unsafe {
                match call {
                    Call::Pipeline(pipeline) => method::<extern "win64" fn(This, This)>(this, 25)(this, *pipeline),
                    &Call::Table { compute, at, filled } => {
                        if let Some(layout) = filled {
                            crate::tablefill::filled(at, layout);
                        }
                        method::<extern "win64" fn(This, u32, u64)>(this, if compute { 35 } else { 36 })(this, 0, at);
                    }
                    &Call::QuadMask(mask) => method::<extern "win64" fn(This, u64)>(this, 142)(this, mask),
                    Call::Targets(colors, depth) => {
                        let depth = depth.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
                        method::<extern "win64" fn(This, u32, *const u64, i32, *const u64)>(this, 50)(this, colors.len() as u32, colors.as_ptr(), 0, depth);
                    }
                    &Call::Topology(topology) => method::<extern "win64" fn(This, u32)>(this, 20)(this, topology),
                    Call::Dispatch => method::<extern "win64" fn(This, u32, u32, u32)>(this, 14)(this, 1, 1, 1),
                    Call::Draw => method::<extern "win64" fn(This, u32, u32, u32, u32)>(this, 12)(this, 3, 1, 0, 0),
                    Call::DrawMesh => method::<extern "win64" fn(This, u32, u32, u32)>(this, 129)(this, 1, 1, 1),
                    Call::Beside(does) => does(),
                }
            }
        }
    }

    /// The title's Close, which hands the list to the workers.
    fn close(&self) {
        // SAFETY: as in `new`.
        let close: extern "win64" fn(This) -> i32 = unsafe { method(self.this, 9) };
        assert_eq!(close(self.this), 0);
    }

    /// Of a closed list whose binds have come: the workers run what is behind them too, the submission finds nothing left, and all it worked is recorded.
    fn is_through(&self, b: &Bench, work: usize) {
        within_looks(|| crate::list::pending().is_none().then_some(())).expect("the workers run every list to its end");
        crate::list::settle(self.this);
        assert_eq!(b.backend.recorded_op_count(self.cmd), work, "every draw and dispatch ran");
        assert!(b.backend.take_records_binds().is_empty(), "no bind but those that were looked at");
    }

    /// The title's last Release.
    fn release(self) {
        // SAFETY: as in `new`.
        let release: extern "win64" fn(This) -> u32 = unsafe { method(self.this, 2) };
        assert_eq!(release(self.this), 0);
    }
}

pub(super) fn on_a_worker(bind: &SimRecordsBind) -> bool {
    bind.thread.starts_with("vsv-list-")
}

/// The next `count` binds, each made by a worker: nobody else runs packets as long as this waits.
#[track_caller]
pub(super) fn by_workers(b: &Bench, count: usize) -> Vec<SimRecordsBind> {
    let mut binds = Vec::new();
    let all = within_looks(|| {
        binds.extend(b.backend.take_records_binds());
        (binds.len() >= count).then_some(())
    });
    assert!(all.is_some() && binds.len() == count, "{} binds for {count}: {binds:?}", binds.len());
    assert!(binds.iter().all(on_a_worker), "{binds:?}");
    binds
}

/// `there` is what `here` is, but for the words that differ by right, those at `own`. Of the push words those the card gets.
#[track_caller]
fn same_but(here: &SimRecordsBind, there: &SimRecordsBind, own: &[usize]) {
    assert_eq!((here.compute, here.pipeline, &here.words, &here.targets), (there.compute, there.pipeline, &there.words, &there.targets));
    let words: Vec<usize> = here.words.iter().cloned().flatten().map(usize::from).collect();
    assert!(words.len() > own.len() && own.iter().all(|at| words.contains(at)), "{own:?} of {words:?}");
    for at in words.into_iter().filter(|at| !own.contains(at)) {
        assert_eq!(here.push[at], there.push[at], "word {at} of {here:?} and {there:?}");
    }
}

/// Keeps one worker until it is let go.
struct Gate {
    number: u64,
    begun: AtomicBool,
    open: AtomicBool,
}

impl Job for Gate {
    fn number(&self) -> u64 {
        self.number
    }

    fn run(&self, on_worker: bool) -> Ran {
        assert!(on_worker);
        self.begun.store(true, Release);
        within_looks(|| self.open.load(Acquire).then_some(())).expect("the test opens the gate");
        Ran::Did
    }

    fn failed(&self, why: &str, _until: Instant) {
        eprintln!("a gate failed: {why}");
    }

    fn what(&self) -> String {
        "a gate of a test".to_owned()
    }
}

/// Every worker, each kept in a gate of its own.
fn all_workers_held() -> [Arc<Gate>; WORKERS] {
    let gates: [Arc<Gate>; WORKERS] = std::array::from_fn(|n| Arc::new(Gate { number: u64::MAX - n as u64, begun: AtomicBool::new(false), open: AtomicBool::new(false) }));
    for gate in &gates {
        assert!(workers::hand(Arc::clone(gate) as Arc<dyn Job>));
    }
    within_looks(|| gates.iter().all(|gate| gate.begun.load(Acquire)).then_some(())).expect("each worker takes one");
    gates
}

impl Gate {
    fn open(&self) {
        self.open.store(true, Release);
    }
}

/// The end of a test of `binds` binds in all, `unnamed` of them of a table whose layout leaves out what the shaders read: the workers did every job, and the binds met no other fault.
#[track_caller]
fn ended(binds: usize, unnamed: u64) {
    workers::stop();
    let done = workers::take_counts().expect("workers");
    assert_eq!((done.failed, done.helped), (0, 0), "{done:?}");
    // A worker tells its counts as its thread ends.
    let told = within_looks(|| Some(counted(N::Draws) + counted(N::Dispatches)).filter(|&told| told >= binds as u64));
    assert_eq!((told, counted(N::ListDraws) + counted(N::ListDispatches)), (Some(binds as u64), 0), "all of them on records");
    assert_eq!((faulted(F::Unnamed), counted(N::Undescribed)), (unnamed, 0), "every table came with what describes it");
    for fault in [F::Backend, F::Walk, F::BadTag, F::Absent, F::Structure, F::Nowhere, F::OldCopy, F::NoSlot, F::NoOwnTable, F::Table, F::NoVersion, F::ImageUnused, F::PushDiffers, F::Differs] {
        assert_eq!(faulted(fault), 0, "{fault:?}");
    }
}

/// The null slot in each stage.
fn null(pipe: &Pipe) -> Vec<u32> {
    vec![NULL_SLOT; pipe.slots.len()]
}

/// What the persistent table holds at each of its binds: the slot in its record.
const BYTES: [u32; 2 * KINDS] = [7, 9, 11, 13, 15, 17];

/// The calls of both tests below, on a title thread that writes over each persistent table right behind its draw: three kinds of tables, each read by a dispatch and by both kinds of draws.
struct Mixed {
    pipes: [Pipe; KINDS],
    persistent: u64,
    filled: u64,
    /// Behind the persistent table: filled by a layout that does not name entry 0, which holds a view all the same.
    unnamed: u64,
    view: crate::descriptor::View,
}

impl Mixed {
    fn new(b: &mut Bench, code: &[Vec<u8>; 4]) -> Self {
        let pipes = pipes(code);
        let at = b.buffer(4096, 0x3c);
        // Memory the card has nowhere: the bind finds the copy and makes the slot, on whichever thread it runs.
        let view = typed(at, 64);
        let homeless = b.record(&view);
        let [persistent, filled, unnamed] = [memory(7), homeless, memory(5)].map(|record| b.table(&[record]));
        persistent_table(layout(1, [&[0], &[], &[]]), persistent);
        Self { pipes, persistent, filled, unnamed, view }
    }

    /// The first half: tables that say what they are only through the calling thread's note.
    fn filled(&self) -> Vec<Call> {
        let [names, leaves_out] = [layout(1, [&[0], &[], &[]]), layout(1, [&[], &[], &[]])];
        let of = |pipe: &Pipe| [Call::work(pipe, self.filled, Some(names)), Call::work(pipe, self.unnamed, Some(leaves_out))];
        self.pipes.iter().flat_map(of).flatten().collect()
    }

    /// The second: the persistent table, with [`BYTES`] in turn and 7 again at the end.
    fn rewritten(&self) -> Vec<Call> {
        let table = self.persistent;
        let mut calls = Vec::new();
        for (next, pipe) in BYTES[1..].iter().copied().chain([7]).zip(self.pipes.iter().cycle()) {
            calls.extend(Call::work(pipe, table, None));
            calls.push(Call::Beside(Box::new(move || rewrite(table, memory(next)))));
        }
        calls
    }

    /// Holds the binds of [`Self::filled`] against each other, and against what the tables hold.
    fn compare_filled(&self, b: &Bench, here: &[SimRecordsBind], there: &[SimRecordsBind]) {
        assert_eq!((here.len(), there.len()), (2 * KINDS, 2 * KINDS));
        let mut made = Vec::new();
        for (n, pipe) in self.pipes.iter().enumerate() {
            let [named, unnamed] = [2 * n, 2 * n + 1];
            for binds in [here, there] {
                assert_eq!((pipe.root(&binds[named]), pipe.root(&binds[unnamed])), (self.filled as u32, self.unnamed as u32));
                assert_eq!(pipe.slots(&binds[unnamed]), null(pipe), "the layout of the title's fill came with the bind");
                for slot in pipe.slots(&binds[named]) {
                    assert_eq!(b.rig.card.at(slot & SLOT_MASK), Some(InSlot::Typed(self.view.clone())));
                    made.push((binds[named].cmd, slot & SLOT_MASK));
                }
            }
            // Each list makes a slot for itself.
            same_but(&here[named], &there[named], &pipe.slots);
            same_but(&here[unnamed], &there[unnamed], &[]);
        }
        made.sort_unstable();
        made.dedup();
        assert!(made.len() == 2 && made[0].1 != made[1].1, "one slot for each list: {made:?}");
    }

    /// The same for [`Self::rewritten`].
    fn compare_rewritten(&self, here: &[SimRecordsBind], there: &[SimRecordsBind]) {
        assert_eq!((here.len(), there.len()), (2 * KINDS, 2 * KINDS));
        for (n, slot) in BYTES.into_iter().enumerate() {
            let pipe = &self.pipes[n % KINDS];
            for bind in [&here[n], &there[n]] {
                assert_eq!(pipe.slots(bind), vec![slot; pipe.slots.len()], "the bytes at the title's bind, not those at the run");
                assert_ne!(pipe.root(bind), self.persistent as u32, "a room of the version's own");
            }
            same_but(&here[n], &there[n], &[pipe.root]);
        }
        let mut rooms: Vec<u32> = there.iter().enumerate().map(|(n, bind)| self.pipes[n % KINDS].root(bind)).collect();
        rooms.sort_unstable();
        rooms.dedup();
        assert_eq!(rooms.len(), BYTES.len(), "each of them another");
    }
}

/// T1: a closed list.
#[test]
fn a_closed_list_run_by_a_worker_binds_what_the_titles_calls_named() {
    if !alone(module_path!(), "a_closed_list_run_by_a_worker_binds_what_the_titles_calls_named") {
        return;
    }
    let code = programs();
    let mut b = with_workers();
    let of = Mixed::new(&mut b, &code);
    let calls = [of.filled(), of.rewritten()];
    let here = in_place(&mut b, calls.iter().flatten());

    let list = TitleList::new(&b);
    calls.iter().for_each(|calls| list.calls(calls));
    assert!(b.backend.take_records_binds().is_empty(), "the packets wait, and the tables have been written since");
    list.close();
    let there = by_workers(&b, 4 * KINDS);
    assert!(there.iter().all(|bind| bind.cmd == list.cmd));
    list.is_through(&b, 4 * KINDS);
    of.compare_filled(&b, &here[..2 * KINDS], &there[..2 * KINDS]);
    of.compare_rewritten(&here[2 * KINDS..], &there[2 * KINDS..]);
    ended(8 * KINDS, 2 * KINDS as u64);
    assert_eq!(counted(N::ByWorkers), 4 * KINDS as u64);
}

/// T1: a list long enough that a worker goes after it while the title records on.
#[test]
fn a_worker_that_follows_an_open_list_binds_what_the_titles_calls_named() {
    if !alone(module_path!(), "a_worker_that_follows_an_open_list_binds_what_the_titles_calls_named") {
        return;
    }
    /// More calls than an open list gathers before a worker is sent for (`list::waiting::FOLLOW_AT`).
    const MANY: usize = 600;
    let code = programs();
    let mut b = with_workers();
    let of = Mixed::new(&mut b, &code);
    let many = || (0..MANY).map(|_| Call::Topology(4));
    let calls: [Vec<Call>; 2] = [of.filled(), of.rewritten()].map(|calls| calls.into_iter().chain(many()).collect());
    let here = in_place(&mut b, calls.iter().flatten());

    let list = TitleList::new(&b);
    list.calls(&calls[0]);
    let there = by_workers(&b, 2 * KINDS);
    of.compare_filled(&b, &here[..2 * KINDS], &there);
    // Again far behind the title: both workers are kept until it has written over what it bound.
    let gates = all_workers_held();
    list.calls(&calls[1]);
    assert!(b.backend.take_records_binds().is_empty());
    gates.iter().for_each(|gate| gate.open());
    let there: Vec<_> = there.into_iter().chain(by_workers(&b, 2 * KINDS)).collect();
    // All of them have come, and only now the title closes the list.
    list.close();
    assert!(there.iter().all(|bind| bind.cmd == list.cmd));
    list.is_through(&b, 4 * KINDS);
    of.compare_rewritten(&here[2 * KINDS..], &there[2 * KINDS..]);
    ended(8 * KINDS, 2 * KINDS as u64);
    assert_eq!(counted(N::ByWorkers), 4 * KINDS as u64);
}

/// T2.
#[test]
fn a_list_run_ahead_of_an_older_one_has_its_own_version_of_their_table_and_so_has_the_older_one() {
    if !alone(module_path!(), "a_list_run_ahead_of_an_older_one_has_its_own_version_of_their_table_and_so_has_the_older_one") {
        return;
    }
    let code = programs();
    let mut b = with_workers();
    let pipes = pipes(&code);
    let table = b.table(&[memory(7)]);
    persistent_table(layout(1, [&[0], &[], &[]]), table);
    let calls: Vec<Call> = pipes.iter().flat_map(|pipe| Call::work(pipe, table, None)).collect();
    // What the title's bind of the table names now.
    let room = || match note(table) {
        TableNote::Version(version) => version.card(),
        _ => panic!("a persistent table has a version"),
    };

    let mut here = Vec::new();
    for next in [9, 7] {
        here.push(in_place(&mut b, &calls));
        rewrite(table, memory(next));
    }
    let gates = all_workers_held();
    let mut lists = Vec::new();
    for next in [9, 11] {
        let list = TitleList::new(&b);
        list.calls(&calls);
        lists.push((room(), list));
        lists.last().expect("just made").1.close();
        rewrite(table, memory(next));
    }
    let newest = room();
    let [older, newer] = [&lists[0], &lists[1]];
    workers::first(&[newer.1.job]);
    assert!(b.backend.take_records_binds().is_empty(), "both lists wait");
    // One worker runs both, the newer list first.
    gates[0].open();
    let there = by_workers(&b, 2 * KINDS);
    gates[1].open();
    let order: Vec<CmdListHandle> = there.iter().map(|bind| bind.cmd).collect();
    assert_eq!(order, [[newer.1.cmd; KINDS], [older.1.cmd; KINDS]].concat(), "the newer list ran first");

    for (binds, here, (own, _), slot) in [(&there[..KINDS], &here[1], newer, 9), (&there[KINDS..], &here[0], older, 7)] {
        for ((bind, here), pipe) in binds.iter().zip(here).zip(&pipes) {
            assert_eq!((pipe.root(bind), pipe.slots(bind)), (*own, vec![slot; pipe.slots.len()]), "the room and the slot of its own bind");
            same_but(here, bind, &[pipe.root]);
        }
    }
    let mut rooms = [older.0, newer.0, newest, table as u32];
    rooms.sort_unstable();
    assert!(rooms.windows(2).all(|two| two[0] != two[1]), "{rooms:x?}");
    lists.iter().for_each(|(_, list)| list.is_through(&b, KINDS));
    ended(4 * KINDS, 0);
}
