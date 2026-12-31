//! Every [`DropReason`] provoked through the entry point the title's calls reach, with the faults behind it.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use vesuvite_core::faults::FaultKind;
use vesuvite_gpu_abi::view_record::null;
use vesuvite_gpu_abi::{HostBackend, QueueKind};

use super::draw::micro_capture_tests::{
    RecordingMicroCaptureBackend, UnboundedIndirectGuard, real_compute_pipeline, split_user_group_base_cs_container, title_compute_pipeline, title_graphics_pipeline,
};
use super::mixed_stage_tests::{ConsoleStage, drop_counts, run_with_replacement, table_container};
use super::prepare::QUAD_PIPELINE_REFUSED;
use super::records::live_tests::{Bench, reads_a_root_view, reads_nothing};
use super::records::program_tests::bench;
use super::{DropReason, IndexView, State, VertexView, dispatched, drawn};
use crate::descriptor::cardrec::TableNote;
use crate::host::HostList;
use crate::object::This;

/// In the first 64 KiB, where no title memory is.
const UNMAPPED: u64 = 0x100;
/// Where nothing of the title's is.
const NOWHERE: u64 = 0x40_0000_1000;
const LEFT_OUT: Cause = Cause::Fault("gpu.records", "on_lists_while_off");
const NO_ROOT_VIEW: Cause = Cause::Fault("gpu.records", "root_view");
const NO_VERTICES: Cause = Cause::Fault("gpu.draw", "unresolved_vb");

struct Fixture {
    sim: Arc<RecordingMicroCaptureBackend>,
    backend: &'static dyn HostBackend,
    /// Its heaps, with an empty table at root parameter 0 of both kinds of work.
    bench: Bench,
    table: u64,
    /// A vertex stage that reads the table at root parameter 0, and a pixel stage that does too: on records.
    drawn: This,
    /// `drawn`, reading vertex buffer slot 0.
    drawn_vb: This,
    /// A pixel stage whose replacement has no records form: left out.
    replaced: This,
    /// A compute program reading the table at root parameter 0.
    table_cs: This,
    plain_cs: This,
    /// A compute program whose replacement has no records form: left out.
    replaced_cs: This,
    /// As `drawn`, and no draw asked for them yet: the first one has the pipeline and its quad mask variant made.
    unasked: [This; 2],
    /// A pipeline whose program does not translate.
    broken: This,
    /// Mapped title memory for indirect arguments and indices.
    memory: Box<[u32; 16]>,
}

impl Fixture {
    fn new() -> Self {
        let mut bench = bench();
        let table = bench.table(&[null(0)]);
        crate::shader_replace::open().expect("open the replacements folder");
        let (sim, backend) = (Arc::clone(&bench.backend), crate::backend::backend().expect("installed backend"));
        let memory = Box::new([1u32; 16]);
        crate::shadow::register(0x5601, memory.as_ptr() as u64, 64);
        let on_records = |this: This| crate::pipeline::host_pipeline(this).is_some();
        let broken = title_compute_pipeline(b"not a shader container");
        assert!(crate::pipeline::host_pipeline(broken).is_none());
        let fixture = Self {
            sim,
            backend,
            bench,
            table,
            drawn: graphics(1, false),
            drawn_vb: graphics(1, true),
            replaced: graphics(0, false),
            unasked: [2, 4].map(|digest| graphics(digest, false)),
            table_cs: title_compute_pipeline(&table_container(ConsoleStage::Compute)),
            plain_cs: real_compute_pipeline().0,
            replaced_cs: title_compute_pipeline(&split_user_group_base_cs_container()),
            broken,
            memory,
        };
        assert!([fixture.drawn, fixture.drawn_vb, fixture.table_cs, fixture.plain_cs].into_iter().all(on_records));
        assert!(![fixture.replaced, fixture.replaced_cs].into_iter().any(on_records));
        fixture
    }

    fn state(&self) -> State {
        let mut state = State::default();
        state.heaps = self.bench.state.heaps;
        for compute in [false, true] {
            state.set_table(compute, 0, self.table, TableNote::Nothing);
        }
        state
    }

    fn list(&self) -> HostList {
        HostList::new(self.backend.create_cmd_list(QueueKind::Graphics, true).unwrap())
    }

    fn mapped(&self) -> u64 {
        self.memory.as_ptr() as u64
    }

    fn indirect(&self, s: &mut State, list: &HostList, pipeline: This, kind: u32, stride: u32) -> Option<bool> {
        s.set_pipeline(pipeline);
        Some(s.execute_indirect(list, (kind, stride, 1), self.mapped(), None))
    }

    /// `f` with every card and upload allocation refused.
    fn without_memory<R>(&self, f: impl FnOnce() -> R) -> R {
        self.sim.refuse_buffers.store(true, Ordering::Relaxed);
        let r = f();
        self.sim.refuse_buffers.store(false, Ordering::Relaxed);
        r
    }
}

fn draw(s: &mut State, list: &HostList, pipeline: This, quad_mask: Option<u64>) -> Option<bool> {
    s.set_pipeline(pipeline);
    // A pipeline ends the mask.
    quad_mask.into_iter().for_each(|mask| s.set_quad_mask(mask));
    s.draw(list, 3, 1, 0, 0);
    None
}

fn indexed(s: &mut State, list: &HostList, pipeline: This) -> Option<bool> {
    s.set_pipeline(pipeline);
    s.draw_indexed(list, 3, 1, 0, 0, 0);
    None
}

fn mesh(s: &mut State, list: &HostList, pipeline: This) -> Option<bool> {
    s.set_pipeline(pipeline);
    s.dispatch_mesh(list, 1, 1, 1);
    None
}

fn dispatch(s: &mut State, list: &HostList, pipeline: This) -> Option<bool> {
    s.set_pipeline(pipeline);
    s.dispatch(list, 1, 1, 1, false);
    None
}

/// A vertex and a pixel stage that each read the table. `digest`: changes that of the pixel container, for which the folder has a replacement if it is 0.
fn graphics(digest: u8, vertex_buffer: bool) -> This {
    let vertex = table_container(ConsoleStage::Vertex);
    let mut pixel = table_container(ConsoleStage::Pixel);
    pixel[4] ^= digest;
    let element = vesuvite_gpu_abi::InputElementDesc {
        semantic_name: c"POSITION".as_ptr().cast(),
        semantic_index: 0,
        format: vesuvite_gpu_abi::DxgiFormat::R32G32B32_FLOAT,
        input_slot: 0,
        aligned_byte_offset: 0,
        input_slot_class: 0,
        instance_data_step_rate: 0,
    };
    let mut stream = vec![[1, vertex.as_ptr() as u64, vertex.len() as u64], [2, pixel.as_ptr() as u64, pixel.len() as u64]];
    if vertex_buffer {
        stream.push([12, (&raw const element) as u64, 1]);
    }
    title_graphics_pipeline(&stream)
}

/// What besides the drop itself must count, once.
#[derive(Clone, Copy)]
enum Cause {
    /// A fault counter, by subsystem and name.
    Fault(&'static str, &'static str),
    Tally(&'static AtomicU64),
}

/// The answer of an indirect call: whether it ran. The others have none.
type Provoke = fn(&Fixture, &mut State, &HostList) -> Option<bool>;

struct Row {
    label: &'static str,
    causes: Vec<Cause>,
    provoke: Provoke,
}

fn row(label: &'static str, causes: Vec<Cause>, provoke: Provoke) -> Row {
    Row { label, causes, provoke }
}

/// The ways each reason is provoked; a new variant does not compile until it has its arm.
fn rows(why: DropReason) -> Vec<Row> {
    use DropReason as D;
    match why {
        D::DispatchNoPipeline => vec![row("no pipeline", vec![], |_, s, l| dispatch(s, l, std::ptr::null()))],
        D::DispatchPipelineMissing => vec![
            row("program does not translate", vec![LEFT_OUT], |f, s, l| dispatch(s, l, f.broken)),
            row("no records form", vec![LEFT_OUT], |f, s, l| dispatch(s, l, f.replaced_cs)),
        ],
        D::DispatchNotCompute => vec![row("graphics pipeline", vec![], |f, s, l| dispatch(s, l, f.drawn))],
        D::DispatchBind => vec![row("a root view of no memory", vec![NO_ROOT_VIEW], |f, s, l| {
            f.without_memory(|| {
                s.set_view(true, 0, NOWHERE, 0);
                s.dispatch_pipeline(f.backend, l, l.unnamed(), &reads_a_root_view(), 1, 1, 1, false);
            });
            None
        })],
        D::DispatchTooWide => vec![
            row("the title's call with too many groups in y", vec![], |f, s, l| {
                s.set_pipeline(f.table_cs);
                s.dispatch(l, 1, 65536, 1, false);
                None
            }),
            row("the title's indirect call, of a program that can ask too many", vec![], |f, s, l| {
                // Of its own: a pipeline keeps the bound its first indirect dispatch found.
                let mut program = table_container(ConsoleStage::Compute);
                program[4] ^= 1;
                let _unbounded = UnboundedIndirectGuard::enter(&blake3::hash(&program).to_hex()[..16]);
                let pipeline = title_compute_pipeline(&program);
                assert!(crate::pipeline::host_pipeline(pipeline).is_some(), "it is not missing");
                f.indirect(s, l, pipeline, 2, 12)
            }),
            row("too many groups in y", vec![], |f, s, l| {
                s.dispatch_pipeline(f.backend, l, l.unnamed(), &reads_nothing(), 1, 65536, 1, false);
                None
            }),
            row("indirect, of a program that can ask too many", vec![], |f, s, l| {
                let p = reads_nothing();
                let _unbounded = UnboundedIndirectGuard::enter(&p.stages[0].shader.hash);
                Some(s.execute_indirect_pipeline(f.backend, l, &p, (2, 12, 1), f.mapped(), None))
            }),
        ],
        D::MeshPrepare => vec![
            row("no pipeline", vec![], |_, s, l| mesh(s, l, std::ptr::null())),
            row("no records form", vec![LEFT_OUT], |f, s, l| mesh(s, l, f.replaced)),
        ],
        D::DrawPrepare => vec![
            row("no pipeline", vec![], |_, s, l| draw(s, l, std::ptr::null(), None)),
            row("program does not translate", vec![LEFT_OUT], |f, s, l| draw(s, l, f.broken, None)),
            row("no records form", vec![LEFT_OUT], |f, s, l| draw(s, l, f.replaced, None)),
            row("unmapped vertex buffer", vec![NO_VERTICES], |f, s, l| {
                s.set_vertex_buffers(0, &[VertexView { address: UNMAPPED, size: 64, stride: 12 }]);
                draw(s, l, f.drawn_vb, None)
            }),
            row("no quad mask variant, as the driver refused it", vec![Cause::Tally(&QUAD_PIPELINE_REFUSED[0])], |f, s, l| {
                f.sim.refuse_quad_variants.store(true, Ordering::Relaxed);
                draw(s, l, f.unasked[0], Some(1));
                f.sim.refuse_quad_variants.store(false, Ordering::Relaxed);
                None
            }),
            row("the driver refused the pipeline", vec![], |f, s, l| {
                f.sim.refuse_graphics_pipelines.store(true, Ordering::Relaxed);
                draw(s, l, f.unasked[1], None);
                f.sim.refuse_graphics_pipelines.store(false, Ordering::Relaxed);
                None
            }),
        ],
        D::DrawIndexedPrepare => vec![
            row("no pipeline", vec![], |_, s, l| indexed(s, l, std::ptr::null())),
            row("no index buffer", vec![], |f, s, l| indexed(s, l, f.drawn)),
            row("no records form", vec![LEFT_OUT], |f, s, l| indexed(s, l, f.replaced)),
        ],
        D::IndirectNoPipeline => vec![row("no pipeline", vec![], |f, s, l| f.indirect(s, l, std::ptr::null(), 2, 12))],
        D::IndirectUnsupportedKind => vec![row("kind 7", vec![], |f, s, l| f.indirect(s, l, f.plain_cs, 7, 12))],
        D::IndirectPipelineMissing => vec![
            row("program does not translate", vec![LEFT_OUT], |f, s, l| f.indirect(s, l, f.broken, 2, 12)),
            row("dispatch without a records form", vec![LEFT_OUT], |f, s, l| f.indirect(s, l, f.replaced_cs, 2, 12)),
            row("draw without a records form", vec![LEFT_OUT], |f, s, l| f.indirect(s, l, f.replaced, 0, 16)),
            row("indexed draw without a records form", vec![LEFT_OUT], |f, s, l| f.indirect(s, l, f.replaced, 1, 20)),
            row("mesh draw without a records form", vec![LEFT_OUT], |f, s, l| f.indirect(s, l, f.replaced, 10, 12)),
        ],
        D::IndirectKindMismatch => vec![
            row("draw with a compute pipeline", vec![], |f, s, l| f.indirect(s, l, f.plain_cs, 0, 16)),
            row("dispatch with a graphics pipeline", vec![], |f, s, l| f.indirect(s, l, f.drawn, 2, 12)),
            row("mesh dispatch with a vertex pipeline", vec![], |f, s, l| f.indirect(s, l, f.drawn, 10, 12)),
        ],
        D::IndirectArguments => vec![row("unmapped arguments", vec![], |f, s, l| {
            s.set_pipeline(f.plain_cs);
            Some(s.execute_indirect(l, (2, 12, 1), UNMAPPED, None))
        })],
        D::IndirectCount => vec![row("unmapped count", vec![], |f, s, l| {
            s.set_pipeline(f.plain_cs);
            Some(s.execute_indirect(l, (2, 12, 1), f.mapped(), Some(UNMAPPED)))
        })],
        D::IndirectSignature => vec![row("refused command signature", vec![], |f, s, l| {
            const UNCACHED_STRIDE: u32 = 20;
            f.sim.refuse_signatures.store(true, Ordering::Relaxed);
            let ran = f.indirect(s, l, f.plain_cs, 2, UNCACHED_STRIDE);
            f.sim.refuse_signatures.store(false, Ordering::Relaxed);
            ran
        })],
        D::IndirectBind => vec![
            row("dispatch with a root view of no memory", vec![NO_ROOT_VIEW], |f, s, l| {
                s.set_view(true, 0, NOWHERE, 0);
                // Its arguments have their copy by now.
                Some(f.without_memory(|| s.execute_indirect_pipeline(f.backend, l, &reads_a_root_view(), (2, 12, 1), f.mapped(), None)))
            }),
            row("draw with an unmapped vertex buffer", vec![NO_VERTICES], |f, s, l| {
                s.set_vertex_buffers(0, &[VertexView { address: UNMAPPED, size: 64, stride: 12 }]);
                f.indirect(s, l, f.drawn_vb, 0, 16)
            }),
            row("indexed draw without an index buffer", vec![], |f, s, l| f.indirect(s, l, f.drawn, 1, 20)),
        ],
    }
}

/// The entry points and pipelines [`rows`] uses, with nothing withheld.
fn controls() -> Vec<(&'static str, Provoke)> {
    vec![
        ("draw", |f, s, l| draw(s, l, f.drawn, None)),
        ("masked draw", |f, s, l| draw(s, l, f.drawn, Some(1))),
        ("draw reading a vertex buffer", |f, s, l| {
            s.set_vertex_buffers(0, &[VertexView { address: f.mapped(), size: 64, stride: 12 }]);
            draw(s, l, f.drawn_vb, None)
        }),
        ("indexed draw", |f, s, l| {
            s.set_index_buffer(Some(&IndexView {
                address: f.mapped(),
                size: 64,
                format: vesuvite_gpu_abi::DxgiFormat::R16_UINT.0,
            }));
            indexed(s, l, f.drawn)
        }),
        ("mesh dispatch", |f, s, l| mesh(s, l, f.drawn)),
        ("dispatch", |f, s, l| dispatch(s, l, f.table_cs)),
        ("indirect dispatch", |f, s, l| f.indirect(s, l, f.plain_cs, 2, 12)),
        ("indirect dispatch reading a table", |f, s, l| f.indirect(s, l, f.table_cs, 2, 12)),
        ("indirect dispatch with a count", |f, s, l| {
            s.set_pipeline(f.plain_cs);
            Some(s.execute_indirect(l, (2, 12, 1), f.mapped(), Some(f.mapped())))
        }),
        ("indirect draw", |f, s, l| f.indirect(s, l, f.drawn, 0, 16)),
    ]
}

/// The counts of the subsystems a refused draw or dispatch counts in, the drop counters included.
fn draw_faults() -> BTreeMap<(&'static str, &'static str), u64> {
    vesuvite_core::faults::snapshot_nonzero()
        .into_iter()
        .filter(|f| matches!(f.subsystem, "gpu.draw" | "gpu.globals" | "gpu.arena") || f.subsystem == "gpu.records" && f.kind == FaultKind::Fault)
        .map(|f| ((f.subsystem, f.name), f.count))
        .collect()
}

/// What one call counted and recorded, and nothing of the calls before it.
#[derive(Debug, PartialEq)]
struct Outcome {
    /// The drops by reason and the faults, each with how often.
    faults: BTreeMap<(&'static str, &'static str), u64>,
    /// How often each tally behind it counted.
    tallies: Vec<u64>,
    recorded: usize,
    /// Draws and dispatches counted as run.
    ran: (u64, u64),
    says: Option<bool>,
}

fn outcome(f: &Fixture, provoke: Provoke, causes: &[Cause]) -> Outcome {
    let tallies = || -> Vec<u64> { causes.iter().filter_map(|cause| if let Cause::Tally(tally) = cause { Some(tally.load(Ordering::Relaxed)) } else { None }).collect() };
    let before = (draw_faults(), tallies(), (drawn(), dispatched()));
    let list = f.list();
    let says = provoke(f, &mut f.state(), &list);
    let since = |(at, count): ((&'static str, &'static str), u64)| (at, count - before.0.get(&at).copied().unwrap_or(0));
    Outcome {
        faults: draw_faults().into_iter().map(since).filter(|&(_, count)| count != 0).collect(),
        tallies: tallies().iter().zip(&before.1).map(|(now, before)| now - before).collect(),
        recorded: f.sim.recorded_op_count(list.unnamed()),
        ran: (drawn() - before.2.0, dispatched() - before.2.1),
        says,
    }
}

/// `why` once and no other, what is behind it once, and nothing recorded, counted or said as run.
fn wanted(why: DropReason, causes: &[Cause], says: Option<bool>) -> Outcome {
    let behind = causes.iter().filter_map(|cause| if let Cause::Fault(subsystem, name) = *cause { Some(((subsystem, name), 1)) } else { None });
    Outcome {
        faults: std::iter::once((("gpu.draw", why.name()), 1)).chain(behind).collect(),
        tallies: causes.iter().filter(|cause| matches!(cause, Cause::Tally(_))).map(|_| 1).collect(),
        recorded: 0,
        ran: (0, 0),
        says: says.map(|_| false),
    }
}

/// Every row is looked at, whatever became of those before it, and all are printed.
#[test]
fn every_drop_reason_is_counted_once_where_its_call_is_refused() {
    if !run_with_replacement(
        "VSV_TEST_DROP_REASONS",
        "draw::linux::drop_reason_tests::every_drop_reason_is_counted_once_where_its_call_is_refused",
    ) {
        return;
    }
    let f = Fixture::new();
    let mut wrong = Vec::new();
    for (label, run) in controls() {
        let got = outcome(&f, run, &[]);
        let runs = got.recorded > 0 && got.ran.0 + got.ran.1 == 1 && got.faults.is_empty() && got.says != Some(false);
        eprintln!("{} control {label}: {got:?}", if runs { "ok   " } else { "WRONG" });
        wrong.extend((!runs).then(|| label.to_owned()));
    }
    for why in DropReason::ALL {
        let rows = rows(why);
        assert!(!rows.is_empty(), "{}: no row", why.name());
        for Row { label, causes, provoke } in rows {
            let got = outcome(&f, provoke, &causes);
            let want = wanted(why, &causes, got.says);
            let same = got == want;
            eprintln!("{} {}: {label}: {got:?}{}", if same { "ok   " } else { "WRONG" }, why.name(), if same { String::new() } else { format!(", wanted {want:?}") });
            wrong.extend((!same).then(|| format!("{}: {label}", why.name())));
        }
    }
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
}
