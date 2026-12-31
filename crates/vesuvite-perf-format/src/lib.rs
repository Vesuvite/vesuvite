#[allow(clippy::all)]
pub mod v1 {
    include!(concat!(env!("OUT_DIR"), "/vesuvite.perf.v1.rs"));

    pub const FORMAT: u32 = 1;
    /// As [`FORMAT`], and large blobs may lie in the store beside it in pieces, which readers of [`FORMAT`] alone would take for missing ones.
    pub const FORMAT_PIECES: u32 = 2;

    pub const PREP_PHASE_NAMES: [&str; 14] = [
        "plan",
        "census",
        "begin",
        "ask",
        "refresh",
        "textures",
        "open_uses",
        "small_sends",
        "heap_feed",
        "copy_route",
        "side",
        "behind",
        "flight",
        "settle",
    ];

    impl PrepPhaseBreakdown {
        pub fn from_array(us: [u64; 14]) -> Self {
            Self {
                plan_us: us[0],
                census_us: us[1],
                begin_us: us[2],
                ask_us: us[3],
                refresh_us: us[4],
                textures_us: us[5],
                open_uses_us: us[6],
                small_sends_us: us[7],
                heap_feed_us: us[8],
                copy_route_us: us[9],
                side_us: us[10],
                behind_us: us[11],
                flight_us: us[12],
                settle_us: us[13],
            }
        }

        pub fn to_array(&self) -> [u64; 14] {
            [
                self.plan_us,
                self.census_us,
                self.begin_us,
                self.ask_us,
                self.refresh_us,
                self.textures_us,
                self.open_uses_us,
                self.small_sends_us,
                self.heap_feed_us,
                self.copy_route_us,
                self.side_us,
                self.behind_us,
                self.flight_us,
                self.settle_us,
            ]
        }
    }
    impl PipelineInputBlob {
        pub fn from_bytes(data: Vec<u8>) -> Self {
            let sha256 = crate::hash::content_hash(&data).to_vec();
            let byte_len = data.len() as u64;
            Self {
                sha256,
                byte_len,
                data,
            }
        }
    }
}

pub mod card_rows;
pub mod blob_store;
pub mod counters;
pub mod cpu_profile;
pub mod hash;
pub mod interner;
pub mod draw_list;
pub mod pair;
pub mod reader;
pub mod recorder;
pub mod records;
pub mod shader_name;
pub mod slow;
pub mod stretch;
pub mod writer;
#[cfg(test)]
mod graphics_state_tests;

pub use blob_store::{BLOB_DIR_ENV, BlobPutOutcome, BlobStore, StoredBlob, resolve_blob_dir};
pub use counters::{
    Counter, CounterReport, CounterReporter, Gauge, Registry, counter, gauge, registry,
};
pub use cpu_profile::{CpuProfileRow, CpuProfileWindow};
pub use hash::{content_hash, format_hash_hex};
pub use interner::{Interner, StringTable};
pub use draw_list::{DRAW_LIST_HEADER, DrawList, ListedPipeline};
pub use pair::{CAPTURE_PAIRS_ENV, JudgedPair, MeshFamily, PairList, PairSelection, StageId, judge_pairs};
pub use prost::Message as ProtoMessage;
pub use reader::{
    PROTO3_MAX_FIELD_NUMBER, ReadCapture, ReadError, StrictReadLimits, ValidatedPipelineInputs,
    read_capture_bytes, read_capture_file, read_capture_strict_bytes,
    read_capture_strict_bytes_with_blob_store, read_capture_strict_bytes_with_limits,
    read_capture_strict_file, read_capture_strict_file_with_blob_store,
    read_capture_strict_file_with_limits, read_capture_strict_reader,
    read_capture_strict_reader_with_stats_and_store, validate_pipeline_inputs,
    validate_pipeline_inputs_with_store,
};
pub use recorder::{
    InputBacklogGuard, InputCaptureHook, InputCaptureState, InputDropReason,
    MAX_HOST_INPUT_BACKLOG_BYTES, PipelineInputSubmission, RecorderGuard,
    conservative_input_charge_bytes, effective_host_backlog_budget, elapsed_ns,
    exact_submission_charge_bytes, finish, init_from_env, init_path, is_recording,
    note_records_draw_for, note_records_program_lost_for, record_counters, record_cpu_profile_for, record_frame, record_input_drop_for, record_memory, record_pipeline_input_for,
    record_shader_timings, record_subsystem, register_input_capture_hook, session_blob_dir_for,
    PairReportSlot, pair_report_slot_for, submit_reserved_pipeline_input, submit_reserved_pipeline_inputs, try_reserve_pipeline_input_for, update_header,
    wait_draining_timeout, writer_input_table_reserve_bytes,
};
pub use records::{ProgramLost, RecordsDraw};
pub use shader_name::{shader_family_name, title_shader_name};
pub use slow::{DEFAULT_SLOW_THRESHOLD_US, SLOW_RING_CAPACITY, SlowRing};
pub use stretch::StretchRow;
pub use v1::{FORMAT, FORMAT_PIECES, PREP_PHASE_NAMES};
pub use writer::{
    CHANNEL_CAPACITY, CaptureField, CaptureWriter, FieldSender, WRITER_SCRATCH_HARD_CAP,
    WRITER_SCRATCH_RETAIN_CAP, WRITER_THREAD_NAME, WriterThread,
};
