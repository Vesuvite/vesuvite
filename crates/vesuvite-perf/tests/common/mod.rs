#![allow(dead_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;
use vesuvite_perf::run_from_args_to_writer;
use vesuvite_perf_format::v1::{
    CpuProfileBlock, CpuProfileEntry, FramePhase, FrameSample, QueueKind, RunFooter, RunHeader,
    ShaderTimingBlock, ShaderTimingEntry,
};
use vesuvite_perf_format::{CaptureField, CaptureWriter, Interner};

pub const MS: u64 = 1_000_000;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// A capture file removed on drop.
pub struct TempCapture(PathBuf);

impl TempCapture {
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("veprof_it_{}_{id}.veprof", std::process::id()));
        fs::write(&path, bytes).expect("write capture");
        Self(path)
    }

    pub fn path(&self) -> &str {
        self.0.to_str().expect("utf-8 temp path")
    }

    pub fn run(&self, command: &str, extra: &[&str]) -> String {
        let mut args = vec![command, self.path()];
        args.extend_from_slice(extra);
        run_cli(&args)
    }

    pub fn json(&self, command: &str, extra: &[&str]) -> Value {
        let mut args = extra.to_vec();
        args.push("--json");
        serde_json::from_str(&self.run(command, &args)).expect("valid json")
    }
}

impl Drop for TempCapture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

pub fn run_cli(args: &[&str]) -> String {
    let mut out = Vec::new();
    run_from_args_to_writer(std::iter::once("veprof").chain(args.iter().copied()), &mut out)
        .unwrap_or_else(|e| panic!("veprof {args:?}: {e:#}"));
    String::from_utf8(out).expect("utf-8 output")
}

pub struct CpuRow {
    pub thread: &'static str,
    pub tid: u32,
    pub symbol: &'static str,
    pub offset: u64,
    pub samples: u64,
}

pub fn cpu(thread: &'static str, tid: u32, symbol: &'static str, samples: u64) -> CpuRow {
    CpuRow {
        thread,
        tid,
        symbol,
        offset: 0x1000,
        samples,
    }
}

#[derive(Default)]
pub struct Fixture {
    interner: Interner,
    fields: Vec<CaptureField>,
    frames: u64,
    clock_ns: u64,
}

impl Fixture {
    pub fn new(header: RunHeader) -> Self {
        Self {
            fields: vec![CaptureField::Header(header)],
            ..Self::default()
        }
    }

    /// Appends `count` back-to-back frames after the ones already there.
    pub fn frames(mut self, count: u64, phase: FramePhase, frame_ms: u64) -> Self {
        for _ in 0..count {
            self.frames += 1;
            self.clock_ns += frame_ms * MS;
            self.fields.push(CaptureField::Frame(FrameSample {
                frame_index: self.frames,
                timestamp_ns: self.clock_ns,
                phase: phase as i32,
                frame_us: frame_ms * 1_000,
                ..FrameSample::default()
            }));
        }
        self
    }

    /// Leaves out the samples of frames `first..=last`, as a full recorder queue would.
    pub fn drop_samples(mut self, first: u64, last: u64) -> Self {
        self.fields.retain(|f| {
            !matches!(f, CaptureField::Frame(s) if (first..=last).contains(&s.frame_index))
        });
        self
    }

    pub fn in_flight(mut self, frame: u64, batches: u32) -> Self {
        for field in &mut self.fields {
            if let CaptureField::Frame(s) = field
                && s.frame_index == frame
            {
                s.in_flight = batches;
            }
        }
        self
    }

    pub fn gpu(mut self, first: u64, last: u64, shaders: &[(&str, u64)]) -> Self {
        let entries = shaders
            .iter()
            .map(|&(name, us)| ShaderTimingEntry {
                shader_name_id: self.interner.intern(name),
                queue_kind: QueueKind::Compute as i32,
                gpu_us_total: us,
                invocations: 1,
                longest_us: us,
                overlapped: 0,
            })
            .collect();
        self.fields
            .push(CaptureField::ShaderTiming(ShaderTimingBlock {
                frame_start: first,
                frame_end: last,
                entries,
                ..ShaderTimingBlock::default()
            }));
        self
    }

    /// One CPU block with a 1 ms sample period, 3 lost samples and 2 unavailable threads.
    pub fn cpu(mut self, start_ms: u64, end_ms: u64, rows: &[CpuRow]) -> Self {
        let entries = rows
            .iter()
            .map(|r| CpuProfileEntry {
                thread_name_id: self.interner.intern(r.thread),
                tid: r.tid,
                module_name_id: self.interner.intern("vesuvite"),
                symbol_name_id: self.interner.intern_opt(r.symbol),
                function_offset: r.offset,
                samples: r.samples,
            })
            .collect();
        self.fields.push(CaptureField::CpuProfile(CpuProfileBlock {
            start_ns: start_ms * MS,
            end_ns: end_ms * MS,
            sample_period_ns: MS,
            lost_samples: 3,
            threads_sampled: 4,
            threads_unavailable: 2,
            entries,
        }));
        self
    }

    pub fn write(mut self) -> TempCapture {
        let mut raw = Vec::new();
        let mut writer = CaptureWriter::new(&mut raw).expect("create writer");
        for entry in self.interner.take_new() {
            writer
                .write(CaptureField::String(entry))
                .expect("write string");
        }
        self.fields.push(CaptureField::Footer(RunFooter {
            total_frames: self.frames,
            stop_reason: "normal".into(),
            ..RunFooter::default()
        }));
        for field in self.fields {
            writer.write(field).expect("write field");
        }
        writer.finish().expect("finish capture");
        TempCapture::from_bytes(&raw)
    }
}

pub fn assert_near(actual: &Value, expected: f64) {
    let actual = actual.as_f64().expect("number");
    assert!(
        (actual - expected).abs() < 1e-9,
        "expected {expected}, got {actual}"
    );
}
