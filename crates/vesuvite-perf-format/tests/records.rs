//! What a capture keeps of a draw whose shaders read records, from the recorder to the reader. One test: the recorder is one for the process.

use vesuvite_perf_format::recorder::Publish;
use vesuvite_perf_format::v1::{
    BindingSourceKind, BoundRecord, BoundTable, BoundTableKind, DispatchKind, PipelineInputConfig, PipelineInputSample, PickedRecord, RecordsBindSnapshot, RecordsCaptureReport, RecordsNull, RootParameterKind, RootParameterSnapshot, RunHeader, ShaderStageKind, StageInputSnapshot, StageModuleSnapshot,
    UnsupportedBinding, UnsupportedBindingReason,
};
use vesuvite_perf_format::{PipelineInputSubmission, ProgramLost, RecordsDraw, content_hash, finish, init_path, note_records_draw_for, note_records_program_lost_for, read_capture_strict_file, record_pipeline_input_for, validate_pipeline_inputs};

const COMPUTE: i32 = ShaderStageKind::Compute as i32;

fn records() -> RecordsBindSnapshot {
    let root = |slot, kind: RootParameterKind, title_address, constants: &[u32]| RootParameterSnapshot { slot, kind: kind as i32, title_address, constants: constants.to_vec() };
    let plan = vec![3, 0, 0, 9];
    RecordsBindSnapshot {
        revision: 1,
        k_high: 0x15b,
        roots: vec![
            root(0, RootParameterKind::Constants, 0, &[7, 0, 9]),
            root(2, RootParameterKind::Table, 0x2100_0040, &[]),
            root(3, RootParameterKind::View, 0x9_0000_0000, &[]),
            root(5, RootParameterKind::Unset, 0, &[]),
        ],
        push: (0..64).collect(),
        first_end: 40,
        pixel_start: 64,
        modules: vec![StageModuleSnapshot { stage: COMPUTE, module_sha256: vec![4; 32], push_plan_sha256: content_hash(&plan).to_vec(), push_plan: plan, replaced: true }],
        own_tables: vec![2],
        nulls: vec![
            RecordsNull { stage: COMPUTE, source: BindingSourceKind::TableSrv as i32, root_slot: 2, entry: 0 },
            RecordsNull { stage: COMPUTE, source: BindingSourceKind::ResourceHeap as i32, root_slot: 0, entry: 360_447 },
        ],
        picked: vec![PickedRecord { place: 7, words: (1..9).collect() }, PickedRecord { place: 360_447, words: vec![0; 8] }],
        tables: vec![
            BoundTable { root_slot: 2, kind: BoundTableKind::Version as i32, card: 0x4100_0000, entries: vec![BoundRecord { entry: 0, words: (1..9).collect() }, BoundRecord { entry: 300, words: vec![0; 8] }] },
            BoundTable { root_slot: 6, kind: BoundTableKind::Nulls as i32, card: 0x10_0000, entries: vec![] },
        ],
    }
}

fn sample(records: Option<RecordsBindSnapshot>) -> PipelineInputSample {
    PipelineInputSample {
        pipeline_id: 0x77,
        dispatch_kind: DispatchKind::Dispatch as i32,
        dispatch_args: vec![1, 1, 1],
        stages: vec![StageInputSnapshot { stage: COMPUTE, ..Default::default() }],
        records,
        ..Default::default()
    }
}

fn submission(sample: PipelineInputSample) -> PipelineInputSubmission {
    let unsupported_details = vec!["lost".into(); sample.unsupported_bindings.len()];
    PipelineInputSubmission { pipeline_name: "records".into(), stage_shader_hashes: vec!["feedf00d".into()], unsupported_details, sample, blobs: Vec::new() }
}

#[test]
fn a_draw_on_records_is_kept_as_the_title_bound_it_and_counted() {
    let path = std::env::temp_dir().join(format!("veprof_records_{}.veprof", std::process::id()));
    let config = PipelineInputConfig { enabled: true, max_samples_per_pipeline: 9, max_pass_bytes: 1 << 20, max_staging_pool_bytes: 1 << 20, ..Default::default() };
    let guard = init_path(&path, RunHeader { pipeline_inputs: Some(config), ..Default::default() }).expect("a session");
    let id = guard.session_id();
    let record = |sample| record_pipeline_input_for(id, submission(sample));

    // Nothing else to say of it, as of a program that picks its constants from push data alone.
    assert_eq!(record(sample(Some(records()))), Publish::Accepted);
    let lost = UnsupportedBinding { stage: COMPUTE, source: BindingSourceKind::TableSrv as i32, reason: UnsupportedBindingReason::UnresolvedBacking as i32, ..Default::default() };
    assert_eq!(record(PipelineInputSample { unsupported_bindings: vec![lost], ..sample(Some(records())) }), Publish::Accepted);
    assert_ne!(record(sample(None)), Publish::Accepted, "a draw on lists with no word at all says nothing");

    let broken: [(&str, fn(&mut RecordsBindSnapshot)); 20] = [
        ("a revision", |r| r.revision = 0),
        ("the words of push data", |r| r.push.truncate(63)),
        ("the stages' halves", |r| r.first_end = 65),
        ("the pixel stage's start", |r| r.pixel_start = 65),
        ("the order of the roots", |r| r.roots.swap(0, 1)),
        ("a root twice", |r| r.roots[1].slot = 0),
        ("a kind", |r| r.roots[1].kind = 0),
        ("a table with constants", |r| r.roots[1].constants = vec![1]),
        ("a module", |r| r.modules.clear()),
        ("the stage of a module", |r| r.modules[0].stage = ShaderStageKind::Pixel as i32),
        ("the words of a record", |r| r.picked[0].words.truncate(7)),
        ("the order of the picked places", |r| r.picked.swap(0, 1)),
        ("the kind of a table", |r| r.tables[0].kind = 0),
        ("the order of the tables", |r| r.tables.swap(0, 1)),
        ("the order of a table's entries", |r| r.tables[0].entries.swap(0, 1)),
        ("the words of a table's entry", |r| r.tables[0].entries[1].words.truncate(7)),
        ("a table of nulls with an entry", |r| r.tables[0].kind = BoundTableKind::Nulls as i32),
        ("the stage of an empty entry", |r| r.nulls[0].stage = ShaderStageKind::Pixel as i32),
        ("how many empty entries there can be", |r| r.nulls = vec![r.nulls[0]; 4097]),
        ("the push plan its hash is of", |r| r.modules[0].push_plan[3] ^= 1),
    ];
    for (what, change) in broken {
        let mut records = records();
        change(&mut records);
        assert_ne!(record(sample(Some(records))), Publish::Accepted, "{what}");
    }

    for what in [RecordsDraw::Asked, RecordsDraw::Asked, RecordsDraw::Asked, RecordsDraw::Refused] {
        note_records_draw_for(id, what);
    }
    note_records_draw_for(id + 1, RecordsDraw::Asked);
    // A program is one, however many of its draws were passed over.
    for (session, program, why) in [(id, 7, ProgramLost::ModuleRefused), (id, 7, ProgramLost::ModuleRefused), (id, 8, ProgramLost::ModuleRefused), (id, 9, ProgramLost::ProbeFailed), (id, 7, ProgramLost::CodeMissing), (id + 1, 1, ProgramLost::ProbeFailed)] {
        note_records_program_lost_for(session, program, why);
    }
    finish("done");
    drop(guard);
    let read = read_capture_strict_file(&path).expect("strict read");
    let _ = std::fs::remove_file(&path);
    validate_pipeline_inputs(&read.capture).expect("good samples");
    let kept = &read.capture.pipeline_inputs;
    assert_eq!(kept.len(), 2);
    assert!(kept.iter().all(|sample| sample.records.as_ref() == Some(&records())), "every field, zeros among constants included");
    let report = read.capture.footers.last().expect("a footer").records;
    assert_eq!(report, Some(RecordsCaptureReport { asked: 3, whole: 1, incomplete: 1, refused: 1, modules_refused: 2, probes_failed: 1, code_missing: 1 }));
}
