use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::thread::{self, JoinHandle};

use flate2::Compression;
use flate2::write::GzEncoder;
use prost::Message;

use crate::v1::{self, Capture, FORMAT, FORMAT_PIECES};

pub const CHANNEL_CAPACITY: usize = 4096;
pub const WRITER_THREAD_NAME: &str = "veprof-writer";
pub const WRITER_SCRATCH_RETAIN_CAP: usize = 64 * 1024;
pub const WRITER_SCRATCH_HARD_CAP: usize = 16 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub enum CaptureField {
    Header(v1::RunHeader),
    String(v1::StringEntry),
    CounterDef(v1::CounterDef),
    CounterSample(v1::CounterSample),
    Frame(v1::FrameSample),
    Memory(v1::MemorySnapshot),
    Subsystem(v1::SubsystemSnapshot),
    ShaderTiming(v1::ShaderTimingBlock),
    SlowFrame(v1::SlowFrameRecord),
    Footer(v1::RunFooter),
    InputBlob(v1::PipelineInputBlob),
    PipelineInput(v1::PipelineInputSample),
    CpuProfile(v1::CpuProfileBlock),
    Stretch(v1::Stretch),
}

impl CaptureField {
    fn into_capture(self) -> Capture {
        let mut c = Capture::default();
        match self {
            CaptureField::Header(m) => c.headers.push(m),
            CaptureField::String(m) => c.strings.push(m),
            CaptureField::CounterDef(m) => c.counter_defs.push(m),
            CaptureField::CounterSample(m) => c.counter_samples.push(m),
            CaptureField::Frame(m) => c.frames.push(m),
            CaptureField::Memory(m) => c.memory_snapshots.push(m),
            CaptureField::Subsystem(m) => c.subsystem_snapshots.push(m),
            CaptureField::ShaderTiming(m) => c.shader_timings.push(m),
            CaptureField::SlowFrame(m) => c.slow_frames.push(m),
            CaptureField::Footer(m) => c.footers.push(m),
            CaptureField::InputBlob(m) => c.input_blobs.push(m),
            CaptureField::PipelineInput(m) => c.pipeline_inputs.push(m),
            CaptureField::CpuProfile(m) => c.cpu_profile.push(m),
            CaptureField::Stretch(m) => c.stretches.push(m),
        }
        c
    }
}

pub(crate) struct StreamedStage<'a> {
    pub(crate) stage: i32,
    pub(crate) shader_hash_id: u32,
    pub(crate) tail_wire: &'a [u8],
}

pub(crate) struct StreamedUnsupported<'a> {
    pub(crate) detail_id: u32,
    pub(crate) head_wire: &'a [u8],
}

pub(crate) struct StreamedPipelineInput<'a> {
    pub(crate) prefix_wire: &'a [u8],
    pub(crate) pipeline_name_id: u32,
    pub(crate) sample_index: u32,
    pub(crate) middle_wire: &'a [u8],
    pub(crate) stages: &'a [StreamedStage<'a>],
    pub(crate) bindings_wire: &'a [u8],
    pub(crate) unsupported: &'a [StreamedUnsupported<'a>],
    pub(crate) tail_wire: &'a [u8],
}

#[inline]
fn varint_len(mut v: u64) -> usize {
    let mut n = 1usize;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

#[inline]
fn encode_varint_into(mut v: u64, dst: &mut [u8]) -> usize {
    let mut i = 0usize;
    while v >= 0x80 {
        dst[i] = (v as u8 & 0x7f) | 0x80;
        v >>= 7;
        i += 1;
    }
    dst[i] = v as u8;
    i + 1
}

/// Writes a `.veprof` capture as a sync-flushed RFC 1952 gzip protobuf stream.
pub struct CaptureWriter<W: Write> {
    gz: GzEncoder<W>,
    buf: Vec<u8>,
    #[cfg(test)]
    peak_buf_cap: usize,
}

impl<W: Write> CaptureWriter<W> {
    pub fn new(out: W) -> io::Result<Self> {
        Self::of_format(out, FORMAT)
    }

    /// For a capture whose blobs go into a store beside it.
    pub fn with_store(out: W) -> io::Result<Self> {
        Self::of_format(out, FORMAT_PIECES)
    }

    fn of_format(out: W, format: u32) -> io::Result<Self> {
        let mut writer = Self {
            gz: GzEncoder::new(out, Compression::default()),
            buf: Vec::new(),
            #[cfg(test)]
            peak_buf_cap: 0,
        };
        writer.append(&Capture {
            format,
            ..Capture::default()
        })?;
        Ok(writer)
    }

    pub fn write(&mut self, field: CaptureField) -> io::Result<()> {
        match field {
            CaptureField::String(entry) => self.write_string_entry(&entry),
            CaptureField::InputBlob(blob) => self.write_input_blob(&blob),
            other => self.append(&other.into_capture()),
        }
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.gz.flush()
    }

    pub fn get_ref(&self) -> &W {
        self.gz.get_ref()
    }

    pub fn get_mut(&mut self) -> &mut W {
        self.gz.get_mut()
    }

    pub fn try_finish(&mut self) -> io::Result<()> {
        self.buf = Vec::new();
        self.gz.try_finish()?;
        self.gz.get_mut().flush()
    }

    pub fn finish(mut self) -> io::Result<W> {
        self.buf = Vec::new();
        self.gz.finish()
    }

    fn write_string_entry(&mut self, entry: &v1::StringEntry) -> io::Result<()> {
        let mut inner_len = 0usize;
        if entry.id != 0 {
            inner_len += 1 + varint_len(u64::from(entry.id));
        }
        if !entry.value.is_empty() {
            inner_len += 1 + varint_len(entry.value.len() as u64) + entry.value.len();
        }
        let wire_len = 1 + varint_len(inner_len as u64) + inner_len;
        if wire_len > WRITER_SCRATCH_HARD_CAP {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "capture record exceeds writer scratch cap",
            ));
        }
        let mut hdr = [0u8; 48];
        let mut n = 0usize;
        n += encode_varint_into((3u64 << 3) | 2, &mut hdr[n..]);
        n += encode_varint_into(inner_len as u64, &mut hdr[n..]);
        if entry.id != 0 {
            n += encode_varint_into((1u64 << 3) | 0, &mut hdr[n..]);
            n += encode_varint_into(u64::from(entry.id), &mut hdr[n..]);
        }
        if !entry.value.is_empty() {
            n += encode_varint_into((2u64 << 3) | 2, &mut hdr[n..]);
            n += encode_varint_into(entry.value.len() as u64, &mut hdr[n..]);
            self.gz.write_all(&hdr[..n])?;
            self.gz.write_all(entry.value.as_bytes())?;
        } else {
            self.gz.write_all(&hdr[..n])?;
        }
        self.gz.flush()
    }

    fn write_input_blob(&mut self, blob: &v1::PipelineInputBlob) -> io::Result<()> {
        let inner_len = blob.encoded_len();
        let mut hdr = [0u8; 48];
        let mut n = 0usize;
        n += encode_varint_into((12u64 << 3) | 2, &mut hdr[n..]);
        n += encode_varint_into(inner_len as u64, &mut hdr[n..]);
        if !blob.sha256.is_empty() {
            n += encode_varint_into((1u64 << 3) | 2, &mut hdr[n..]);
            n += encode_varint_into(blob.sha256.len() as u64, &mut hdr[n..]);
            self.gz.write_all(&hdr[..n])?;
            self.gz.write_all(&blob.sha256)?;
            n = 0;
        }
        if blob.byte_len != 0 {
            n += encode_varint_into((2u64 << 3) | 0, &mut hdr[n..]);
            n += encode_varint_into(blob.byte_len, &mut hdr[n..]);
        }
        if !blob.data.is_empty() {
            n += encode_varint_into((3u64 << 3) | 2, &mut hdr[n..]);
            n += encode_varint_into(blob.data.len() as u64, &mut hdr[n..]);
            self.gz.write_all(&hdr[..n])?;
            self.gz.write_all(&blob.data)?;
        } else if n > 0 {
            self.gz.write_all(&hdr[..n])?;
        }
        self.gz.flush()
    }

    pub(crate) fn write_input_blob_parts(&mut self, sha256: &[u8; 32], data: &[u8]) -> io::Result<()> {
        let byte_len = data.len() as u64;
        let mut inner_len = 1 + 1 + sha256.len();
        if byte_len != 0 {
            inner_len += 1 + varint_len(byte_len);
            inner_len += 1 + varint_len(byte_len) + data.len();
        }
        let mut hdr = [0u8; 32];
        let mut n = 0usize;
        n += encode_varint_into((12u64 << 3) | 2, &mut hdr[n..]);
        n += encode_varint_into(inner_len as u64, &mut hdr[n..]);
        n += encode_varint_into((1u64 << 3) | 2, &mut hdr[n..]);
        n += encode_varint_into(sha256.len() as u64, &mut hdr[n..]);
        self.gz.write_all(&hdr[..n])?;
        self.gz.write_all(sha256)?;
        if !data.is_empty() {
            let mut tail = [0u8; 32];
            let mut t = 0usize;
            t += encode_varint_into((2u64 << 3) | 0, &mut tail[t..]);
            t += encode_varint_into(byte_len, &mut tail[t..]);
            t += encode_varint_into((3u64 << 3) | 2, &mut tail[t..]);
            t += encode_varint_into(byte_len, &mut tail[t..]);
            self.gz.write_all(&tail[..t])?;
            self.gz.write_all(data)?;
        }
        self.gz.flush()
    }

    pub(crate) fn write_streamed_pipeline_input(
        &mut self,
        input: &StreamedPipelineInput<'_>,
    ) -> io::Result<()> {
        let mut inner_len = input.prefix_wire.len()
            + input.middle_wire.len()
            + input.bindings_wire.len()
            + input.tail_wire.len();
        if input.pipeline_name_id != 0 {
            inner_len += varint_len((6u64 << 3) | 0) + varint_len(u64::from(input.pipeline_name_id));
        }
        if input.sample_index != 0 {
            inner_len += varint_len((7u64 << 3) | 0) + varint_len(u64::from(input.sample_index));
        }
        for st in input.stages {
            let mut st_len = st.tail_wire.len();
            if st.stage != 0 {
                st_len += varint_len((1u64 << 3) | 0) + varint_len(i64::from(st.stage) as u64);
            }
            if st.shader_hash_id != 0 {
                st_len += varint_len((2u64 << 3) | 0) + varint_len(u64::from(st.shader_hash_id));
            }
            inner_len += varint_len((14u64 << 3) | 2) + varint_len(st_len as u64) + st_len;
        }
        for u in input.unsupported {
            let mut u_len = u.head_wire.len();
            if u.detail_id != 0 {
                u_len += varint_len((10u64 << 3) | 0) + varint_len(u64::from(u.detail_id));
            }
            inner_len += varint_len((16u64 << 3) | 2) + varint_len(u_len as u64) + u_len;
        }

        let mut hdr = [0u8; 32];
        let mut n = 0usize;
        n += encode_varint_into((13u64 << 3) | 2, &mut hdr[n..]);
        n += encode_varint_into(inner_len as u64, &mut hdr[n..]);
        self.gz.write_all(&hdr[..n])?;
        if !input.prefix_wire.is_empty() {
            self.gz.write_all(input.prefix_wire)?;
        }
        let mut ids = [0u8; 32];
        let mut id_len = 0usize;
        if input.pipeline_name_id != 0 {
            id_len += encode_varint_into((6u64 << 3) | 0, &mut ids[id_len..]);
            id_len += encode_varint_into(u64::from(input.pipeline_name_id), &mut ids[id_len..]);
        }
        if input.sample_index != 0 {
            id_len += encode_varint_into((7u64 << 3) | 0, &mut ids[id_len..]);
            id_len += encode_varint_into(u64::from(input.sample_index), &mut ids[id_len..]);
        }
        if id_len > 0 {
            self.gz.write_all(&ids[..id_len])?;
        }
        if !input.middle_wire.is_empty() {
            self.gz.write_all(input.middle_wire)?;
        }
        for st in input.stages {
            let mut st_len = st.tail_wire.len();
            if st.stage != 0 {
                st_len += varint_len((1u64 << 3) | 0) + varint_len(i64::from(st.stage) as u64);
            }
            if st.shader_hash_id != 0 {
                st_len += varint_len((2u64 << 3) | 0) + varint_len(u64::from(st.shader_hash_id));
            }
            let mut shdr = [0u8; 48];
            let mut sn = 0usize;
            sn += encode_varint_into((14u64 << 3) | 2, &mut shdr[sn..]);
            sn += encode_varint_into(st_len as u64, &mut shdr[sn..]);
            if st.stage != 0 {
                sn += encode_varint_into((1u64 << 3) | 0, &mut shdr[sn..]);
                sn += encode_varint_into(i64::from(st.stage) as u64, &mut shdr[sn..]);
            }
            if st.shader_hash_id != 0 {
                sn += encode_varint_into((2u64 << 3) | 0, &mut shdr[sn..]);
                sn += encode_varint_into(u64::from(st.shader_hash_id), &mut shdr[sn..]);
            }
            self.gz.write_all(&shdr[..sn])?;
            if !st.tail_wire.is_empty() {
                self.gz.write_all(st.tail_wire)?;
            }
        }
        if !input.bindings_wire.is_empty() {
            self.gz.write_all(input.bindings_wire)?;
        }
        for u in input.unsupported {
            let mut u_len = u.head_wire.len();
            if u.detail_id != 0 {
                u_len += varint_len((10u64 << 3) | 0) + varint_len(u64::from(u.detail_id));
            }
            let mut uhdr = [0u8; 32];
            let mut un = 0usize;
            un += encode_varint_into((16u64 << 3) | 2, &mut uhdr[un..]);
            un += encode_varint_into(u_len as u64, &mut uhdr[un..]);
            self.gz.write_all(&uhdr[..un])?;
            if !u.head_wire.is_empty() {
                self.gz.write_all(u.head_wire)?;
            }
            if u.detail_id != 0 {
                let mut utail = [0u8; 16];
                let mut tn = 0usize;
                tn += encode_varint_into((10u64 << 3) | 0, &mut utail[tn..]);
                tn += encode_varint_into(u64::from(u.detail_id), &mut utail[tn..]);
                self.gz.write_all(&utail[..tn])?;
            }
        }
        if !input.tail_wire.is_empty() {
            self.gz.write_all(input.tail_wire)?;
        }
        self.gz.flush()
    }

    fn append(&mut self, single: &Capture) -> io::Result<()> {
        let need = single.encoded_len();
        if need > WRITER_SCRATCH_HARD_CAP {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "capture record exceeds writer scratch cap",
            ));
        }
        self.buf.clear();
        if self.buf.capacity() < need {
            let target = if need <= WRITER_SCRATCH_RETAIN_CAP {
                self.buf
                    .capacity()
                    .saturating_mul(2)
                    .max(need)
                    .min(WRITER_SCRATCH_RETAIN_CAP)
            } else {
                need
            };
            self.buf.reserve_exact(target);
        }
        single.encode(&mut self.buf).map_err(io::Error::other)?;
        #[cfg(test)]
        {
            self.peak_buf_cap = self.peak_buf_cap.max(self.buf.capacity());
        }
        let res = self.gz.write_all(&self.buf).and_then(|()| self.gz.flush());
        if self.buf.capacity() > WRITER_SCRATCH_RETAIN_CAP {
            self.buf.clear();
            self.buf.shrink_to(WRITER_SCRATCH_RETAIN_CAP);
        }
        res
    }
}

#[derive(Clone)]
pub struct FieldSender {
    tx: SyncSender<CaptureField>,
    dropped: Arc<AtomicU64>,
}

impl FieldSender {
    pub fn try_send(&self, field: CaptureField) -> bool {
        match self.tx.try_send(field) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
                false
            }
            Err(TrySendError::Disconnected(_)) => false,
        }
    }

    pub fn send_blocking(&self, field: CaptureField) -> io::Result<()> {
        self.tx
            .send(field)
            .map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))
    }

    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// Runs a `CaptureWriter` on a dedicated thread fed via a bounded channel.
pub struct WriterThread<W> {
    sender: Option<FieldSender>,
    dropped: Arc<AtomicU64>,
    handle: JoinHandle<io::Result<W>>,
}

impl<W: Write + Send + 'static> WriterThread<W> {
    pub fn spawn(out: W) -> io::Result<Self> {
        let (tx, rx) = mpsc::sync_channel::<CaptureField>(CHANNEL_CAPACITY);
        let dropped = Arc::new(AtomicU64::new(0));
        let handle = thread::Builder::new()
            .name(WRITER_THREAD_NAME.into())
            .spawn(move || run_writer(out, rx))?;
        Ok(Self {
            sender: Some(FieldSender {
                tx,
                dropped: Arc::clone(&dropped),
            }),
            dropped,
            handle,
        })
    }

    pub fn sender(&self) -> FieldSender {
        self.sender
            .as_ref()
            .expect("writer thread sender still active")
            .clone()
    }

    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    pub fn finish(mut self, mut footer: v1::RunFooter) -> io::Result<W> {
        footer.dropped_messages = footer.dropped_messages.saturating_add(self.dropped());
        let send_res = if let Some(sender) = self.sender.take() {
            sender.send_blocking(CaptureField::Footer(footer))
        } else {
            Ok(())
        };
        let write_res = self
            .handle
            .join()
            .map_err(|_| io::Error::other("veprof writer thread panicked"))?;
        match write_res {
            Ok(out) => {
                send_res?;
                Ok(out)
            }
            Err(err) => Err(err),
        }
    }
}

fn run_writer<W: Write>(out: W, rx: Receiver<CaptureField>) -> io::Result<W> {
    let mut writer = CaptureWriter::new(out)?;
    for field in rx {
        writer.write(field)?;
    }
    writer.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    use flate2::read::GzDecoder;

    fn inflate_all(gz: &[u8]) -> Vec<u8> {
        let mut dec = GzDecoder::new(gz);
        let mut out = Vec::new();
        dec.read_to_end(&mut out).expect("inflate gzip");
        out
    }

    #[test]
    fn streaming_input_blob_matches_prost_wire_bytes_exactly() {
        let cases = [
            v1::PipelineInputBlob::from_bytes(Vec::new()),
            v1::PipelineInputBlob::default(),
            v1::PipelineInputBlob::from_bytes(b"hello world".to_vec()),
            v1::PipelineInputBlob::from_bytes(vec![0xABu8; 2 * 1024 * 1024]),
        ];

        for blob in cases {
            let mut writer = CaptureWriter::new(Vec::new()).expect("new writer");
            writer
                .write(CaptureField::InputBlob(blob.clone()))
                .expect("write blob");
            assert!(writer.buf.capacity() <= WRITER_SCRATCH_RETAIN_CAP);
            let gz = writer.finish().expect("finish");
            let actual = inflate_all(&gz);

            let mut expected = Capture {
                format: FORMAT,
                ..Capture::default()
            }
            .encode_to_vec();
            expected.extend_from_slice(
                &Capture {
                    input_blobs: vec![blob.clone()],
                    ..Capture::default()
                }
                .encode_to_vec(),
            );
            assert_eq!(actual, expected);

            if blob.sha256.len() == 32 && blob.byte_len == blob.data.len() as u64 {
                let sha: [u8; 32] = blob.sha256.as_slice().try_into().unwrap();
                let mut w2 = CaptureWriter::new(Vec::new()).expect("new writer");
                w2.write_input_blob_parts(&sha, &blob.data)
                    .expect("write parts");
                let actual_parts = inflate_all(&w2.finish().expect("finish"));
                assert_eq!(actual_parts, expected);
            }
        }
    }

    #[test]
    fn streamed_pipeline_input_matches_prost_wire_bytes_exactly() {
        let sha = crate::hash::content_hash(b"payload").to_vec();
        for (pipeline_name_id, sample_index, detail_id) in [(0u32, 0u32, 0u32), (7u32, 2u32, 9u32)]
        {
            let sample = v1::PipelineInputSample {
                timestamp_ns: 123_456,
                frame_index: 42,
                submission_id: 99,
                list_id: 5,
                pipeline_id: 0x1234_5678,
                pipeline_name_id,
                sample_index,
                dispatch_kind: v1::DispatchKind::Dispatch as i32,
                dispatch_args: vec![8, 4, 1],
                topology: 4,
                quad_bits: 0x55,
                pass_captured_bytes: 7,
                truncated_by_pass_cap: true,
                stages: vec![v1::StageInputSnapshot {
                    stage: v1::ShaderStageKind::Compute as i32,
                    shader_hash_id: 3,
                    user_data: vec![10, 20, 30],
                    inline_dwords: 2,
                }],
                bindings: vec![
                    v1::BoundResourceInput {
                        stage: v1::ShaderStageKind::Compute as i32,
                        source: v1::BindingSourceKind::RootSrv as i32,
                        resource_kind: v1::ResourceKind::Buffer as i32,
                        root_slot: 1,
                        table_slot_offset: 0,
                        writable_uav: false,
                        title_gpu_va: 0x1000_0000,
                        byte_offset: 16,
                        byte_len: 7,
                        blob_sha256: sha.clone(),
                        dxgi_format: 0,
                        width: 0,
                        height: 0,
                        depth_or_layers: 0,
                        mip_level: 0,
                        array_slice: 0,
                        row_pitch: 0,
                        sample_count: 0,
                        original_layout: 0,
                        sampler_words: Vec::new(),
                        view_mip_count: 0,
                        view_layer_count: 0,
                        view_dxgi_format: 28,
                        vb_stride: 32,
                        buffer_shift: 4,
                        buffer_stride: 64,
                        plane_slice: 1,
                        resource_mip_levels: 5,
                        view_component_mapping: 5768,
                    },
                    v1::BoundResourceInput {
                        stage: v1::ShaderStageKind::Compute as i32,
                        source: v1::BindingSourceKind::SamplerHeap as i32,
                        resource_kind: v1::ResourceKind::Sampler as i32,
                        root_slot: 0,
                        table_slot_offset: 11,
                        sampler_words: vec![0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888],
                        ..Default::default()
                    },
                ],
                unsupported_bindings: vec![v1::UnsupportedBinding {
                    stage: v1::ShaderStageKind::Compute as i32,
                    source: v1::BindingSourceKind::TableSrv as i32,
                    root_slot: 2,
                    table_slot_offset: 3,
                    reason: v1::UnsupportedBindingReason::UnprovenBufferBacking as i32,
                    title_gpu_va: 0x2000_0000,
                    requested_bytes: 4096,
                    dxgi_format: 0,
                    sample_count: 0,
                    detail_id,
                }],
                stencil_ref: 0x7f,
                blend_constants: vec![0.25, 0.5, 0.75, 1.0],
                pso_state_hash: 0xDEAD_BEEF_0123_4567,
                graphics_state: None,
                depth_bounds: vec![0.1, 0.9],
                raster_area: None,
                pair: None,
                touched_heap_slots: None,
                records: None,
                null_heap_slots: Vec::new(),
            };

            let prefix_wire = v1::PipelineInputSample {
                timestamp_ns: sample.timestamp_ns,
                frame_index: sample.frame_index,
                submission_id: sample.submission_id,
                list_id: sample.list_id,
                pipeline_id: sample.pipeline_id,
                ..Default::default()
            }
            .encode_to_vec();
            let middle_wire = v1::PipelineInputSample {
                dispatch_kind: sample.dispatch_kind,
                dispatch_args: sample.dispatch_args.clone(),
                topology: sample.topology,
                quad_bits: sample.quad_bits,
                pass_captured_bytes: sample.pass_captured_bytes,
                truncated_by_pass_cap: sample.truncated_by_pass_cap,
                ..Default::default()
            }
            .encode_to_vec();
            let bindings_wire = v1::PipelineInputSample {
                bindings: sample.bindings.clone(),
                ..Default::default()
            }
            .encode_to_vec();
            let stage_tail_wire = v1::StageInputSnapshot {
                stage: 0,
                shader_hash_id: 0,
                user_data: sample.stages[0].user_data.clone(),
                inline_dwords: sample.stages[0].inline_dwords,
            }
            .encode_to_vec();
            let tail_wire = v1::PipelineInputSample {
                stencil_ref: sample.stencil_ref,
                blend_constants: sample.blend_constants.clone(),
                pso_state_hash: sample.pso_state_hash,
                depth_bounds: sample.depth_bounds.clone(),
                ..Default::default()
            }
            .encode_to_vec();
            let mut unsup_clean = sample.unsupported_bindings[0].clone();
            unsup_clean.detail_id = 0;
            let unsup_head_wire = unsup_clean.encode_to_vec();

            let mut writer = CaptureWriter::new(Vec::new()).expect("new writer");
            let stages = [StreamedStage {
                stage: sample.stages[0].stage,
                shader_hash_id: sample.stages[0].shader_hash_id,
                tail_wire: &stage_tail_wire,
            }];
            let unsupported = [StreamedUnsupported {
                detail_id,
                head_wire: &unsup_head_wire,
            }];
            writer
                .write_streamed_pipeline_input(&StreamedPipelineInput {
                    prefix_wire: &prefix_wire,
                    pipeline_name_id,
                    sample_index,
                    middle_wire: &middle_wire,
                    stages: &stages,
                    bindings_wire: &bindings_wire,
                    unsupported: &unsupported,
                    tail_wire: &tail_wire,
                })
                .expect("write streamed");
            assert!(writer.buf.capacity() <= WRITER_SCRATCH_RETAIN_CAP);
            let actual = inflate_all(&writer.finish().expect("finish"));

            let mut expected = Capture {
                format: FORMAT,
                ..Capture::default()
            }
            .encode_to_vec();
            expected.extend_from_slice(
                &Capture {
                    pipeline_inputs: vec![sample.clone()],
                    ..Capture::default()
                }
                .encode_to_vec(),
            );
            assert_eq!(actual, expected);

            if sample_index == 0 {
                let mut strict_w = CaptureWriter::new(Vec::new()).expect("strict writer");
                strict_w
                    .write(CaptureField::Header(v1::RunHeader::default()))
                    .expect("header");
                strict_w
                    .write(CaptureField::String(v1::StringEntry {
                        id: 3,
                        value: "0123456789abcdef".into(),
                    }))
                    .expect("shader hash string");
                strict_w
                    .write(CaptureField::InputBlob(v1::PipelineInputBlob::from_bytes(
                        b"payload".to_vec(),
                    )))
                    .expect("blob");
                strict_w
                    .write_streamed_pipeline_input(&StreamedPipelineInput {
                        prefix_wire: &prefix_wire,
                        pipeline_name_id,
                        sample_index,
                        middle_wire: &middle_wire,
                        stages: &stages,
                        bindings_wire: &bindings_wire,
                        unsupported: &unsupported,
                        tail_wire: &tail_wire,
                    })
                    .expect("write streamed strict");
                strict_w
                    .write(CaptureField::Footer(v1::RunFooter {
                        stop_reason: "done".into(),
                        ..Default::default()
                    }))
                    .expect("footer");
                let gz = strict_w.finish().expect("finish strict");
                let parsed = crate::reader::read_capture_strict_bytes(&gz)
                    .expect("strict read streamed sample");
                let validated = crate::reader::validate_pipeline_inputs(&parsed.capture)
                    .expect("validate streamed sample");
                assert_eq!(validated.samples, &[sample]);
            }
        }
    }

    #[test]
    fn strict_reader_rejects_invalid_depth_bounds_and_sampler_heap_bindings() {
        let blob = v1::PipelineInputBlob::from_bytes(b"payload".to_vec());
        let base_sample = v1::PipelineInputSample {
            timestamp_ns: 100,
            frame_index: 1,
            submission_id: 1,
            list_id: 1,
            pipeline_id: 0x55AA,
            sample_index: 0,
            dispatch_kind: v1::DispatchKind::Dispatch as i32,
            dispatch_args: vec![1, 1, 1],
            pass_captured_bytes: blob.byte_len,
            stages: vec![v1::StageInputSnapshot {
                stage: v1::ShaderStageKind::Compute as i32,
                shader_hash_id: 1,
                user_data: vec![7],
                inline_dwords: 1,
            }],
            bindings: vec![
                v1::BoundResourceInput {
                    stage: v1::ShaderStageKind::Compute as i32,
                    source: v1::BindingSourceKind::RootSrv as i32,
                    resource_kind: v1::ResourceKind::Buffer as i32,
                    byte_len: blob.byte_len,
                    blob_sha256: blob.sha256.clone(),
                    buffer_stride: 16,
                    plane_slice: 0,
                    resource_mip_levels: 1,
                    ..Default::default()
                },
                v1::BoundResourceInput {
                    stage: v1::ShaderStageKind::Compute as i32,
                    source: v1::BindingSourceKind::SamplerHeap as i32,
                    resource_kind: v1::ResourceKind::Sampler as i32,
                    root_slot: 0,
                    table_slot_offset: 3,
                    sampler_words: vec![0xAA, 0xBB, 0xCC, 0xDD],
                    ..Default::default()
                },
            ],
            depth_bounds: vec![0.1, 0.9],
            ..Default::default()
        };
        let encode_sample = |sample: v1::PipelineInputSample| -> Vec<u8> {
            let mut w = CaptureWriter::new(Vec::new()).expect("writer");
            w.write(CaptureField::Header(v1::RunHeader::default())).expect("hdr");
            w.write(CaptureField::String(v1::StringEntry { id: 1, value: "deadbeef".into() }))
                .expect("str");
            w.write(CaptureField::InputBlob(blob.clone())).expect("blob");
            w.write(CaptureField::PipelineInput(sample)).expect("sample");
            w.write(CaptureField::Footer(v1::RunFooter {
                stop_reason: "done".into(),
                ..Default::default()
            }))
            .expect("footer");
            w.finish().expect("finish")
        };

        assert!(crate::reader::read_capture_strict_bytes(&encode_sample(base_sample.clone())).is_ok());

        for bad_bounds in [vec![0.5], vec![f32::NAN, 1.0], vec![0.0, f32::INFINITY]] {
            let mut s = base_sample.clone();
            s.depth_bounds = bad_bounds;
            assert!(matches!(
                crate::reader::read_capture_strict_bytes(&encode_sample(s)),
                Err(crate::reader::ReadError::InvalidSample { sample_index: 0, .. })
            ));
        }
        let mut too_many_bounds = base_sample.clone();
        too_many_bounds.depth_bounds = vec![0.1, 0.5, 0.9];
        assert!(matches!(
            crate::reader::read_capture_strict_bytes(&encode_sample(too_many_bounds)),
            Err(crate::reader::ReadError::LimitExceeded {
                kind: "depth_bounds_per_sample",
                limit: 2,
            })
        ));

        let mut bad_slot = base_sample.clone();
        bad_slot.bindings[1].root_slot = 1;
        assert!(matches!(
            crate::reader::read_capture_strict_bytes(&encode_sample(bad_slot)),
            Err(crate::reader::ReadError::InvalidSample { sample_index: 0, ref reason })
                if reason.contains("SamplerHeap") && reason.contains("root_slot")
        ));

        let mut bad_unsup_slot = base_sample.clone();
        bad_unsup_slot.unsupported_bindings.push(v1::UnsupportedBinding {
            stage: v1::ShaderStageKind::Compute as i32,
            source: v1::BindingSourceKind::SamplerHeap as i32,
            root_slot: 2,
            table_slot_offset: 5,
            reason: v1::UnsupportedBindingReason::UnresolvedBacking as i32,
            ..Default::default()
        });
        assert!(matches!(
            crate::reader::read_capture_strict_bytes(&encode_sample(bad_unsup_slot)),
            Err(crate::reader::ReadError::InvalidSample { sample_index: 0, ref reason })
                if reason.contains("SamplerHeap") && reason.contains("root_slot")
        ));

        let mut bad_rk = base_sample.clone();
        bad_rk.bindings[1].resource_kind = v1::ResourceKind::Buffer as i32;
        let mut empty_sw = base_sample.clone();
        empty_sw.bindings[1].sampler_words.clear();
        let mut nonzero_len = base_sample;
        nonzero_len.bindings[1].byte_len = blob.byte_len;
        nonzero_len.bindings[1].blob_sha256 = blob.sha256.clone();
        for invalid in [bad_rk, empty_sw, nonzero_len] {
            assert!(matches!(
                crate::reader::read_capture_strict_bytes(&encode_sample(invalid)),
                Err(crate::reader::ReadError::InvalidSample { sample_index: 0, .. })
            ));
        }
    }

    #[test]
    fn writer_append_enforces_hard_cap_and_shrinks_scratch() {
        let mut writer = CaptureWriter::new(Vec::new()).expect("new writer");
        let medium = v1::CounterSample {
            timestamp_ns: 1,
            raw_values: vec![u64::MAX; 16 * 1024],
        };
        writer
            .write(CaptureField::CounterSample(medium))
            .expect("medium counter sample fits");
        assert!(writer.buf.capacity() <= WRITER_SCRATCH_RETAIN_CAP);

        let oversized = v1::StringEntry {
            id: 1,
            value: "x".repeat(WRITER_SCRATCH_HARD_CAP + 1024),
        };
        let err = writer
            .write(CaptureField::String(oversized))
            .expect_err("oversized record rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn writer_append_never_overshoots_scratch_hard_cap() {
        let mut writer = CaptureWriter::new(Vec::new()).expect("new writer");
        writer
            .write(CaptureField::String(v1::StringEntry {
                id: 1,
                value: "a".repeat(50),
            }))
            .expect("small record seeds non-power-of-two capacity");
        let large_counter = v1::CounterSample {
            timestamp_ns: 7,
            raw_values: vec![u64::MAX; 1_400_000],
        };
        let encoded_len = Capture {
            counter_samples: vec![large_counter.clone()],
            ..Capture::default()
        }
        .encoded_len();
        assert!(encoded_len > WRITER_SCRATCH_HARD_CAP / 2);
        assert!(encoded_len <= WRITER_SCRATCH_HARD_CAP);
        writer
            .write(CaptureField::CounterSample(large_counter))
            .expect("large counter sample within hard cap fits");
        assert!(
            writer.peak_buf_cap <= WRITER_SCRATCH_HARD_CAP,
            "peak scratch capacity {} exceeded hard cap {}",
            writer.peak_buf_cap,
            WRITER_SCRATCH_HARD_CAP
        );
        assert!(writer.buf.capacity() <= WRITER_SCRATCH_RETAIN_CAP);
        let exact_cap_pad = 16usize;
        let max_str = v1::StringEntry {
            id: 2,
            value: "z".repeat(WRITER_SCRATCH_HARD_CAP - exact_cap_pad),
        };
        let str_encoded = Capture {
            strings: vec![max_str.clone()],
            ..Capture::default()
        }
        .encoded_len();
        assert!(str_encoded <= WRITER_SCRATCH_HARD_CAP);
        writer
            .write(CaptureField::String(max_str))
            .expect("record right below hard cap fits");
        assert!(
            writer.peak_buf_cap <= WRITER_SCRATCH_HARD_CAP,
            "peak scratch capacity {} exceeded hard cap {}",
            writer.peak_buf_cap,
            WRITER_SCRATCH_HARD_CAP
        );
        assert!(writer.buf.capacity() <= WRITER_SCRATCH_RETAIN_CAP);
    }

    #[test]
    fn try_finish_finalizes_and_flushes_without_consuming_writer() {
        let mut writer = CaptureWriter::new(Vec::new()).expect("new writer");
        writer
            .write(CaptureField::Header(v1::RunHeader::default()))
            .expect("header");
        writer
            .write(CaptureField::Footer(v1::RunFooter {
                stop_reason: "try_finish_ok".into(),
                ..Default::default()
            }))
            .expect("footer");
        writer.try_finish().expect("try_finish");
        let bytes_after_try = writer.get_ref().clone();
        drop(writer);
        let parsed = crate::reader::read_capture_strict_bytes(&bytes_after_try)
            .expect("strict read after try_finish");
        assert!(parsed.finished);
        assert_eq!(parsed.capture.footers[0].stop_reason, "try_finish_ok");
    }

    #[test]
    fn write_string_entry_streams_without_scratch_and_matches_prost() {
        for (id, value) in [(0u32, ""), (0, "only_val"), (7, ""), (42, "pipeline_stage_hash")] {
            let entry = v1::StringEntry {
                id,
                value: value.to_string(),
            };
            let expected = Capture {
                format: FORMAT,
                strings: vec![entry.clone()],
                ..Capture::default()
            }
            .encode_to_vec();
            let mut writer = CaptureWriter::new(Vec::new()).expect("new writer");
            let cap_before = writer.peak_buf_cap;
            writer
                .write(CaptureField::String(entry))
                .expect("stream string entry");
            assert_eq!(writer.peak_buf_cap, cap_before);
            let gz = writer.finish().expect("finish");
            let mut dec = flate2::read::GzDecoder::new(&gz[..]);
            let mut raw = Vec::new();
            std::io::Read::read_to_end(&mut dec, &mut raw).expect("inflate");
            assert_eq!(raw, expected, "wire parity mismatch for id={id} val={value:?}");
        }
        let mut writer = CaptureWriter::new(Vec::new()).expect("new writer");
        let cap_before = writer.peak_buf_cap;
        writer
            .write(CaptureField::String(v1::StringEntry {
                id: 9,
                value: "s".repeat(128 * 1024),
            }))
            .expect("large streamed string entry");
        assert_eq!(writer.peak_buf_cap, cap_before);
    }
}
