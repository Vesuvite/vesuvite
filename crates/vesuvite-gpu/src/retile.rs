//! GPU retiling of title textures: the tiled bytes go up once, a compute pass writes each subresource's linear rows into device memory.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use vesuvite_formats::texture::RetileParams;
use vesuvite_gpu_abi::{
    Accepted, BackendError, BarrierAccess, BarrierSync, CmdListHandle, GlobalBarrier, HostBackend, MemoryKind, MemoryPool, RetilePassDesc,
};

use crate::host::OwnedBuffer;
use crate::oneblock::{Blocks, Cuts, Lacks, Making};

const MIN_GPU_RETILE_BYTES: u64 = 16 * 1024;
const SLAB_BYTES: u64 = 16 << 20;
/// Over this a buffer of its own, so that each slab serves four at the least.
const OWN_BYTES: u64 = SLAB_BYTES / 4;
const PLACEMENT: u64 = 512;
const LUT_ALIGN: u64 = 16;

static UNSUPPORTED: AtomicBool = AtomicBool::new(false);
static FAILURE_WARNED: AtomicBool = AtomicBool::new(false);
static RETILE_REJECTED: AtomicU64 = AtomicU64::new(0);

struct Slab {
    buffer: OwnedBuffer,
    used: u64,
}

#[derive(Default)]
struct State {
    slab: Option<Slab>,
    /// A thread makes the next one ([`crate::oneblock`]).
    making: Option<Making>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn parse_enabled(value: Option<&str>) -> bool {
    value.is_none_or(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("VSV_GPU_RETILE").ok().as_deref()))
}

pub(crate) fn wanted(total: u64) -> bool {
    enabled() && !UNSUPPORTED.load(Ordering::Relaxed) && total >= MIN_GPU_RETILE_BYTES
}

pub(crate) struct RetileGroup<'a> {
    pub layout: &'a vesuvite_formats::texture::Layout,
    pub parts: &'a [crate::texture::Part],
}

struct Geometry {
    offset: u64,
    row_pitch: u32,
    rows: u32,
    depth: u32,
}

struct Pass {
    params: RetileParams,
    lut_rel: Option<u64>,
    lut_idx: Option<usize>,
    geometry: Geometry,
    depth_pitch: u32,
}

struct Plan {
    lo: u64,
    src_len: u64,
    luts: Vec<(u64, Vec<u32>)>,
    upload_total: u64,
    passes: Vec<Pass>,
}

fn build_plan(source_len: u64, total: u64, entries: Vec<(RetileParams, Vec<u32>, Geometry)>) -> Option<Plan> {
    if entries.is_empty() {
        return None;
    }
    let mut lo = u64::MAX;
    let mut hi = 0u64;
    for (p, _, g) in &entries {
        let elem_align = p.element_bytes.min(4);
        let fits = elem_align != 0
            && g.offset % 4 == 0
            && g.row_pitch % 4 == 0
            && g.rows >= p.height
            && g.depth >= p.depth
            && g.row_pitch >= p.row_pitch
            && p.height > 0
            && (p.depth <= 1 || p.slab_bytes % elem_align == 0);
        if !fits {
            return None;
        }
        let size = u64::from(g.row_pitch).checked_mul(u64::from(g.rows))?.checked_mul(u64::from(g.depth))?;
        let end = g.offset.checked_add(size)?;
        if end > total {
            return None;
        }
        lo = lo.min(p.base);
        hi = hi.max(p.base.checked_add(p.src_len)?);
    }
    let lo = lo & !3;
    if hi > source_len || lo > hi || hi - lo > u64::from(u32::MAX) {
        return None;
    }
    if entries.iter().any(|(p, _, _)| (p.base - lo) % u64::from(p.element_bytes.min(4)) != 0) {
        return None;
    }
    let src_len = hi - lo;
    let src_padded = src_len.next_multiple_of(4);
    if src_padded > u64::from(u32::MAX) {
        return None;
    }
    let mut cursor = src_padded;
    let mut placed: HashMap<Vec<u32>, usize> = HashMap::new();
    let mut luts: Vec<(u64, Vec<u32>)> = Vec::new();
    let mut passes = Vec::with_capacity(entries.len());
    for (params, lut, geometry) in entries {
        let (lut_rel, lut_idx) = if params.linear {
            (None, None)
        } else if lut.is_empty() {
            return None;
        } else if let Some(&idx) = placed.get(&lut) {
            (Some(luts[idx].0), Some(idx))
        } else {
            let at = cursor.next_multiple_of(LUT_ALIGN);
            cursor = at + lut.len() as u64 * 4;
            let idx = luts.len();
            placed.insert(lut.clone(), idx);
            luts.push((at, lut));
            (Some(at), Some(idx))
        };
        let depth_pitch = geometry.row_pitch.checked_mul(geometry.rows)?;
        passes.push(Pass { params, lut_rel, lut_idx, geometry, depth_pitch });
    }
    Some(Plan { lo, src_len, luts, upload_total: cursor, passes })
}

impl Plan {
    fn desc(&self, pass: &Pass, src_va: u64, dst_va: u64) -> RetilePassDesc {
        let p = &pass.params;
        RetilePassDesc {
            src_va,
            dst_va: dst_va + pass.geometry.offset,
            lut_va: pass.lut_rel.map_or(0, |at| src_va + at),
            element_bytes: p.element_bytes,
            width: p.width,
            height: p.height,
            depth: p.depth,
            row_pitch: pass.geometry.row_pitch,
            depth_pitch: pass.depth_pitch,
            base: (p.base - self.lo) as u32,
            slab_bytes: p.slab_bytes,
            pitch_blocks: p.pitch_blocks,
            align_log2: p.align_log2,
            block_log2: p.block_log2,
            tail: p.tail,
            thick: u32::from(p.thick),
            linear: u32::from(p.linear),
        }
    }

    /// Safety: `data` holds `upload_total` writable bytes and `bytes` reaches `lo + src_len`.
    unsafe fn fill(&self, bytes: &[u8], data: *mut u8) {
        let lo = self.lo as usize;
        let len = self.src_len as usize;
        // SAFETY: the caller's.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes[lo..lo + len].as_ptr(), data, len);
            std::ptr::write_bytes(data.add(len), 0, (self.src_len.next_multiple_of(4) as usize) - len);
            for (at, lut) in &self.luts {
                std::ptr::copy_nonoverlapping(lut.as_ptr().cast::<u8>(), data.add(*at as usize), lut.len() * 4);
            }
        }
    }
}

fn new_card_buffer(backend: &dyn HostBackend, size: u64) -> Option<OwnedBuffer> {
    let id = backend.create_buffer(MemoryKind::Card, MemoryPool::Bind, size, true, false).ok()?;
    Some(OwnedBuffer::new(id))
}

enum Made {
    Own(OwnedBuffer),
    Slab(Slab),
}

impl Cuts for State {
    type Made = Made;
    type Cut = (OwnedBuffer, u64);

    fn making(&mut self) -> &mut Option<Making> {
        &mut self.making
    }

    fn cut(&mut self, len: u64, made: Option<Made>) -> Result<(Self::Cut, Option<Made>), Lacks> {
        let len = len.next_multiple_of(PLACEMENT);
        if len > OWN_BYTES {
            return Err(Lacks::Own(len));
        }
        let back = if self.slab.as_ref().is_none_or(|slab| slab.used + len > SLAB_BYTES) {
            match made {
                Some(Made::Slab(slab)) => self.slab.replace(slab).map(Made::Slab),
                _ => return Err(Lacks::Block),
            }
        } else {
            made
        };
        let slab = self.slab.as_mut().ok_or(Lacks::Block)?;
        let at = slab.used;
        slab.used += len;
        Ok(((slab.buffer.clone(), at), back))
    }

    fn own(made: Made) -> Option<Self::Cut> {
        match made {
            Made::Own(buffer) => Some((buffer, 0)),
            Made::Slab(_) => None,
        }
    }

    fn unused(made: &Made) -> bool {
        matches!(made, Made::Slab(slab) if slab.used == 0)
    }
}

/// Who waits for the slab: the same threads as for the upload block, right before it.
pub(crate) static SLABS: Blocks = Blocks::new("what the card detiles into");

#[track_caller]
fn cut_destination(backend: &dyn HostBackend, len: u64) -> Option<(OwnedBuffer, u64)> {
    let make = |lacks| {
        Some(match lacks {
            Lacks::Own(bytes) => Made::Own(new_card_buffer(backend, bytes.next_multiple_of(PLACEMENT))?),
            Lacks::Block => Made::Slab(Slab { buffer: new_card_buffer(backend, SLAB_BYTES)?, used: 0 }),
        })
    };
    SLABS.cut(&STATE, len, |lacks| make(lacks).ok_or(())).ok()
}

fn note_failure(what: &str, e: &BackendError) {
    if matches!(e, BackendError::Unsupported(_)) {
        if !UNSUPPORTED.swap(true, Ordering::Relaxed) {
            tracing::info!(error = %e, "gpu retile unsupported by the backend, detiling on the CPU");
        }
    } else if !FAILURE_WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(error = %e, what, "gpu retile failed, detiling on the CPU (said once)");
    }
}

const MAX_GROUPS: u32 = 65_535;

/// Whether the backend's retile dispatch accepts `desc`, so recording it later cannot fail.
fn validate_pass_desc(desc: &RetilePassDesc) -> bool {
    if desc.width == 0 || desc.height == 0 || desc.depth == 0 {
        return false;
    }
    let linear = desc.linear != 0;
    let needs_lut = !linear;
    if desc.src_va == 0 || desc.dst_va == 0 || (needs_lut && desc.lut_va == 0) {
        return false;
    }
    if desc.src_va % 4 != 0 || desc.dst_va % 4 != 0 || (needs_lut && desc.lut_va % 4 != 0) {
        return false;
    }
    if !matches!(desc.element_bytes, 1 | 2 | 4 | 8 | 16) {
        return false;
    }
    let elem_align = desc.element_bytes.min(4);
    if desc.base % elem_align != 0 || (desc.depth > 1 && desc.slab_bytes % elem_align != 0) {
        return false;
    }
    if desc.align_log2 >= 64 || desc.block_log2.iter().any(|&b| b >= 32) {
        return false;
    }
    if desc.row_pitch % 4 != 0 || (desc.depth > 1 && desc.depth_pitch % 4 != 0) {
        return false;
    }
    if u64::from(desc.row_pitch) < u64::from(desc.width) * u64::from(desc.element_bytes) {
        return false;
    }
    if desc.depth > 1 && u64::from(desc.depth_pitch) < u64::from(desc.row_pitch) * u64::from(desc.height) {
        return false;
    }
    let items = if desc.element_bytes >= 4 { desc.width } else { desc.width.saturating_mul(desc.element_bytes).div_ceil(4) };
    items.div_ceil(64) <= MAX_GROUPS && desc.height <= MAX_GROUPS && desc.depth <= MAX_GROUPS
}

struct JobPass {
    desc: RetilePassDesc,
    params: RetileParams,
    lut_idx: Option<usize>,
    dst_offset: u64,
    dst_row_pitch: u32,
    dst_depth_pitch: u32,
}

/// The compute passes of one retiled texture and the upload memory they read, to keep until the list that records them has finished.
pub(crate) struct RetileJob {
    _upload: OwnedBuffer,
    upload_ptr: usize,
    src_len: u64,
    total: u64,
    dst_at: u64,
    luts: Vec<Vec<u32>>,
    passes: Vec<JobPass>,
}

fn cpu_detile_pass(pass: &JobPass, src: &[u8], luts: &[Vec<u32>], dst: &mut [u8]) -> bool {
    let p = &pass.params;
    let bpe = p.element_bytes as usize;
    if bpe == 0 || p.width == 0 || p.height == 0 || p.depth == 0 || p.align_log2 >= 64 {
        return false;
    }
    let lut: &[u32] = if p.linear {
        &[]
    } else {
        let Some(lut) = pass.lut_idx.and_then(|idx| luts.get(idx)) else {
            return false;
        };
        if p.block_log2.iter().any(|&b| b >= 16) {
            return false;
        }
        if p.width.checked_add(p.tail[0]).is_none() || p.height.checked_add(p.tail[1]).is_none() {
            return false;
        }
        let bw = 1usize << p.block_log2[0];
        let bh = 1usize << p.block_log2[1];
        let max_zi = if p.thick { ((p.depth - 1) as usize).min((1usize << p.block_log2[2]) - 1) } else { 0 };
        let Some(max_zp) = max_zi.checked_add(p.tail[2] as usize) else {
            return false;
        };
        if bw.checked_add(bh).and_then(|v| v.checked_add(max_zp)).is_none_or(|idx| idx >= lut.len()) {
            return false;
        }
        lut
    };
    let Ok(dst_offset) = usize::try_from(pass.dst_offset) else {
        return false;
    };
    let row_pitch = pass.dst_row_pitch as usize;
    let depth_pitch = pass.dst_depth_pitch as usize;
    let Some(row_bytes) = (p.width as usize).checked_mul(bpe) else {
        return false;
    };
    if row_pitch < row_bytes {
        return false;
    }
    if p.depth > 1 && row_pitch.checked_mul(p.height as usize).is_none_or(|slice| depth_pitch < slice) {
        return false;
    }
    let Some(dst_end) = (p.depth as usize - 1)
        .checked_mul(depth_pitch)
        .and_then(|s| (p.height as usize - 1).checked_mul(row_pitch).and_then(|r| s.checked_add(r)))
        .and_then(|o| dst_offset.checked_add(o))
        .and_then(|o| o.checked_add(row_bytes))
    else {
        return false;
    };
    if dst_end > dst.len() {
        return false;
    }
    for z in 0..p.depth {
        let z_dst = dst_offset + z as usize * depth_pitch;
        for y in 0..p.height {
            let row_dst = z_dst + y as usize * row_pitch;
            for x in 0..p.width {
                let src_off = p.offset(lut, x, y, z);
                let Some(src_end) = src_off.checked_add(bpe) else {
                    return false;
                };
                if src_end > src.len() {
                    return false;
                }
                let dst_off = row_dst + x as usize * bpe;
                dst[dst_off..dst_off + bpe].copy_from_slice(&src[src_off..src_end]);
            }
        }
    }
    true
}

impl RetileJob {
    pub(crate) fn dst_at(&self) -> u64 {
        self.dst_at
    }

    pub(crate) fn upload_buffer(&self) -> OwnedBuffer {
        self._upload.clone()
    }

    pub(crate) fn cpu_fallback(&self) -> Option<(OwnedBuffer, u64)> {
        if self.upload_ptr == 0 {
            return None;
        }
        let src_len = usize::try_from(self.src_len).ok()?;
        let total = usize::try_from(self.total).ok()?;
        let (cpu_buf, cpu_at, dst_ptr) = crate::texevents::upload_memory(self.total)?;
        if dst_ptr.is_null() {
            return None;
        }
        // SAFETY: `_upload` holds the mapped staging bytes for `src_len` and `cpu_buf` owns `total` writable bytes at `dst_ptr`.
        let (src, dst) = unsafe {
            (std::slice::from_raw_parts(self.upload_ptr as *const u8, src_len), std::slice::from_raw_parts_mut(dst_ptr, total))
        };
        dst.fill(0);
        if self.passes.iter().all(|pass| cpu_detile_pass(pass, src, &self.luts, dst)) {
            Some((cpu_buf, cpu_at))
        } else {
            None
        }
    }
}

/// A retile prepared but not recorded: the device buffer it fills, where in it, and the job that fills it.
pub(crate) struct Retiled {
    pub(crate) buffer: OwnedBuffer,
    pub(crate) at: u64,
    pub(crate) job: RetileJob,
}

/// Records the passes of `jobs` into `cmd`, then one compute-to-copy barrier iff any pass succeeded; returns per-job acceptance.
pub(crate) fn record_jobs(backend: &dyn HostBackend, cmd: CmdListHandle, jobs: &[RetileJob]) -> Accepted {
    let mut recorded = false;
    let mut accepted = Accepted::none(jobs.len());
    for (job_i, job) in jobs.iter().enumerate() {
        let mut job_ok = true;
        for pass in &job.passes {
            match backend.cmd_retile(cmd, &pass.desc) {
                Ok(()) => recorded = true,
                Err(e) => {
                    RETILE_REJECTED.fetch_add(1, Ordering::Relaxed);
                    note_failure("record", &e);
                    job_ok = false;
                    break;
                }
            }
        }
        if job_ok {
            accepted.accept(job_i);
        }
    }
    if recorded {
        let barrier = GlobalBarrier {
            sync: [BarrierSync::COMPUTE_SHADING.0, BarrierSync::COPY.0],
            access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::COPY_SOURCE.0],
        };
        backend.cmd_barrier(cmd, &[barrier], &[], &[]);
    }
    accepted
}

/// Plans the retile of every part of every group from `bytes` into one device buffer laid out as the parts' footprints say, with the bytes uploaded and nothing recorded; the CPU detiles when this is `None`.
pub(crate) fn prepare_groups(bytes: &[u8], total: u64, groups: &[RetileGroup<'_>]) -> Option<Retiled> {
    if !wanted(total) || groups.is_empty() {
        return None;
    }
    let mut entries = Vec::new();
    for group in groups {
        for part in group.parts {
            let (params, lut) = group.layout.retile_params(part.mip, part.slice).ok()?;
            let f = &part.footprint;
            let geometry = Geometry { offset: f.offset, row_pitch: f.footprint.row_pitch, rows: part.rows, depth: f.footprint.depth };
            entries.push((params, lut, geometry));
        }
    }
    let plan = build_plan(bytes.len() as u64, total, entries)?;
    let host = crate::host::host()?;
    let backend = host.backend();
    let (dst, dst_at) = cut_destination(backend, total.next_multiple_of(4))?;
    let (upload, upload_at, data) = crate::texevents::upload_memory(plan.upload_total)?;
    // SAFETY: the cut holds `upload_total` bytes; the plan was checked against `bytes`.
    unsafe { plan.fill(bytes, data) };
    let src_base = backend.buffer_gpu_address(upload.id());
    let dst_base = backend.buffer_gpu_address(dst.id());
    let (Some(src_va), Some(dst_va)) = (src_base.checked_add(upload_at), dst_base.checked_add(dst_at)) else {
        return None;
    };
    if src_base == 0 || dst_base == 0 || src_va % 4 != 0 || dst_va % 4 != 0 {
        return None;
    }
    let passes: Vec<JobPass> = plan
        .passes
        .iter()
        .map(|pass| {
            let mut params = pass.params;
            params.base -= plan.lo;
            JobPass {
                desc: plan.desc(pass, src_va, dst_va),
                params,
                lut_idx: pass.lut_idx,
                dst_offset: pass.geometry.offset,
                dst_row_pitch: pass.geometry.row_pitch,
                dst_depth_pitch: pass.depth_pitch,
            }
        })
        .collect();
    if !passes.iter().all(|p| validate_pass_desc(&p.desc)) {
        note_failure("validate", &BackendError::InvalidArgument("retile pass descriptor".into()));
        return None;
    }
    let luts: Vec<Vec<u32>> = plan.luts.into_iter().map(|(_, lut)| lut).collect();
    Some(Retiled {
        buffer: dst,
        at: dst_at,
        job: RetileJob {
            _upload: upload,
            upload_ptr: data as usize,
            src_len: plan.src_len,
            total,
            dst_at,
            luts,
            passes,
        },
    })
}

pub(crate) fn prepare_parts(
    layout: &vesuvite_formats::texture::Layout,
    bytes: &[u8],
    total: u64,
    parts: &[crate::texture::Part],
) -> Option<Retiled> {
    prepare_groups(bytes, total, &[RetileGroup { layout, parts }])
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn params(base: u64, src_len: u64, linear: bool) -> RetileParams {
        RetileParams {
            element_bytes: 4,
            width: 16,
            height: 8,
            depth: 1,
            row_pitch: 64,
            depth_pitch: 512,
            base,
            slab_bytes: 0,
            pitch_blocks: 2,
            align_log2: 8,
            block_log2: [3, 3, 0],
            tail: [0; 3],
            thick: false,
            linear,
            src_len,
        }
    }

    /// Threads that find the slab full, and go on to fill others: one new slab at a time, cuts apart, none for nothing, and a long one in a buffer of its own.
    #[test]
    fn sixteen_threads_share_the_next_slab() {
        let made = std::sync::atomic::AtomicU32::new(0);
        let new = || {
            std::thread::sleep(std::time::Duration::from_millis(3));
            OwnedBuffer::new(vesuvite_gpu_abi::BufferId::from_parts(0x5300 + made.fetch_add(1, Ordering::SeqCst), 1))
        };
        let make = |lacks| {
            Ok::<_, ()>(match lacks {
                Lacks::Own(_) => Made::Own(new()),
                Lacks::Block => Made::Slab(Slab { buffer: new(), used: 0 }),
            })
        };
        let full = State { slab: Some(Slab { buffer: new(), used: SLAB_BYTES }), making: None };
        let (lock, blocks, start) = (Mutex::new(Some(full)), Blocks::new("test"), std::sync::Barrier::new(16));
        let cuts: Vec<(u64, (OwnedBuffer, u64))> = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..16u64)
                .map(|t| {
                    let (lock, blocks, start, make) = (&lock, &blocks, &start, &make);
                    scope.spawn(move || {
                        start.wait();
                        let first = blocks.cut(lock, 100, make).unwrap();
                        start.wait();
                        assert!(blocks.line().starts_with("made=1 unused=0"), "{}", blocks.line());
                        start.wait();
                        let lens = (0..12u64).map(|i| ((t * 977 + i * 131_071 * 13) % (OWN_BYTES + (1 << 19))).max(1));
                        std::iter::once((100, first)).chain(lens.map(|len| (len, blocks.cut(lock, len, make).unwrap()))).collect::<Vec<_>>()
                    })
                })
                .collect();
            threads.into_iter().flat_map(|t| t.join().unwrap()).collect()
        });
        assert!(cuts.iter().all(|(len, (_, at))| *len <= OWN_BYTES || *at == 0) && cuts.iter().any(|c| c.0 > OWN_BYTES));
        let mut parts: Vec<(u64, u64, u64)> = cuts.iter().filter(|c| c.0 <= OWN_BYTES).map(|(len, (buffer, at))| (buffer.id().raw(), *at, at + len)).collect();
        assert!(parts.iter().all(|p| p.1.is_multiple_of(PLACEMENT) && p.2 <= SLAB_BYTES));
        parts.sort_unstable();
        assert!(parts.windows(2).all(|w| w[0].0 != w[1].0 || w[0].2 <= w[1].1), "two cuts share bytes");
        let line = blocks.line();
        assert!(line.contains(" unused=0 ") && line.contains(" overdue=0 "), "{line}");
    }

    fn geometry(offset: u64) -> Geometry {
        Geometry { offset, row_pitch: 256, rows: 8, depth: 1 }
    }

    #[test]
    fn env_toggle_defaults_on() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("on")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("false")));
        assert!(!parse_enabled(Some(" Off ")));
        assert!(!parse_enabled(Some("NO")));
    }

    #[test]
    fn span_is_aligned_and_luts_follow_it() {
        let lut = vec![1, 2, 3, 4];
        let mut p = params(7, 100, false);
        p.element_bytes = 1;
        p.row_pitch = 16;
        let plan = build_plan(1000, 4096, vec![(p, lut.clone(), geometry(0))]).unwrap();
        assert_eq!((plan.lo, plan.src_len), (4, 103));
        assert_eq!(plan.luts, vec![(112, lut)]);
        assert_eq!(plan.upload_total, 128);
        assert_eq!(plan.passes[0].lut_rel, Some(112));
        assert_eq!(plan.desc(&plan.passes[0], 1000, 5000).base, 3);
    }

    #[test]
    fn equal_luts_are_stored_once() {
        let lut = vec![9u32; 8];
        let entries = vec![
            (params(0, 64, false), lut.clone(), geometry(0)),
            (params(64, 64, false), lut.clone(), geometry(2048)),
            (params(128, 64, false), vec![5u32; 8], geometry(4096)),
        ];
        let plan = build_plan(256, 8192, entries).unwrap();
        assert_eq!(plan.luts.len(), 2);
        assert_eq!(plan.passes[0].lut_rel, plan.passes[1].lut_rel);
        assert_ne!(plan.passes[0].lut_rel, plan.passes[2].lut_rel);
        assert!(plan.luts.iter().all(|(at, _)| at % LUT_ALIGN == 0));
    }

    #[test]
    fn linear_parts_have_no_table() {
        let plan = build_plan(256, 4096, vec![(params(0, 128, true), Vec::new(), geometry(0))]).unwrap();
        assert_eq!(plan.passes[0].lut_rel, None);
        assert_eq!(plan.upload_total, 128);
        assert_eq!(plan.desc(&plan.passes[0], 100, 200).lut_va, 0);
    }

    #[test]
    fn desc_maps_the_pass() {
        let plan = build_plan(256, 8192, vec![(params(16, 64, false), vec![1; 4], geometry(1024))]).unwrap();
        let d = plan.desc(&plan.passes[0], 0x1000, 0x9000);
        assert_eq!((d.src_va, d.dst_va, d.lut_va), (0x1000, 0x9400, 0x1000 + 64));
        assert_eq!((d.row_pitch, d.depth_pitch, d.base), (256, 2048, 0));
        assert_eq!((d.element_bytes, d.width, d.height, d.depth), (4, 16, 8, 1));
        assert_eq!((d.block_log2, d.thick, d.linear), ([3, 3, 0], 0, 0));
    }

    #[test]
    fn pass_descriptors_are_validated_before_recording() {
        let plan = build_plan(256, 8192, vec![(params(0, 64, false), vec![1; 4], geometry(0))]).unwrap();
        let ok = plan.desc(&plan.passes[0], 0x1000, 0x9000);
        assert!(validate_pass_desc(&ok));
        let linear = build_plan(256, 4096, vec![(params(0, 128, true), Vec::new(), geometry(0))]).unwrap();
        assert!(validate_pass_desc(&linear.desc(&linear.passes[0], 0x1000, 0x9000)));
        let bad = |edit: fn(&mut RetilePassDesc)| {
            let mut d = ok;
            edit(&mut d);
            assert!(!validate_pass_desc(&d));
        };
        bad(|d| d.src_va = 0);
        bad(|d| d.dst_va = 0);
        bad(|d| d.lut_va = 0);
        bad(|d| d.dst_va += 2);
        bad(|d| d.width = 0);
        bad(|d| d.height = 0);
        bad(|d| d.depth = 0);
        bad(|d| d.element_bytes = 3);
        bad(|d| d.base = 2);
        bad(|d| d.align_log2 = 64);
        bad(|d| d.block_log2[1] = 32);
        bad(|d| d.row_pitch = 62);
        bad(|d| d.row_pitch = 32);
        bad(|d| d.width = 70_000 * 64);
        bad(|d| {
            d.depth = 2;
            d.depth_pitch = 4;
        });
    }

    #[test]
    fn unaddressable_plans_are_rejected() {
        let ok = || (params(0, 64, false), vec![1u32; 4], geometry(0));
        assert!(build_plan(64, 4096, vec![ok()]).is_some());
        assert!(build_plan(64, 4096, Vec::new()).is_none());
        assert!(build_plan(63, 4096, vec![ok()]).is_none());
        let mut unaligned = ok();
        unaligned.2.row_pitch = 250;
        assert!(build_plan(64, 4096, vec![unaligned]).is_none());
        let mut no_rows = ok();
        no_rows.2.rows = 0;
        assert!(build_plan(64, 4096, vec![no_rows]).is_none());
        let mut short = ok();
        short.2.rows = 4;
        assert!(build_plan(64, 4096, vec![short]).is_none());
        assert!(build_plan(64, 2047, vec![ok()]).is_none());
        let mut no_table = ok();
        no_table.1.clear();
        assert!(build_plan(64, 4096, vec![no_table]).is_none());
        let huge = (params(0, u64::from(u32::MAX) + 1, true), Vec::new(), geometry(0));
        assert!(build_plan(u64::MAX, 4096, vec![huge]).is_none());
        let overflow = (params(u64::MAX - 8, 64, true), Vec::new(), geometry(0));
        assert!(build_plan(u64::MAX, 4096, vec![overflow]).is_none());
        let mut odd_2bpe = ok();
        odd_2bpe.0.element_bytes = 2;
        odd_2bpe.0.base = 1;
        assert!(build_plan(128, 4096, vec![odd_2bpe]).is_none());
        let mut unaligned_4bpe = ok();
        unaligned_4bpe.0.base = 2;
        assert!(build_plan(128, 4096, vec![unaligned_4bpe]).is_none());
        let mut bad_slab = ok();
        bad_slab.0.element_bytes = 2;
        bad_slab.0.depth = 2;
        bad_slab.0.slab_bytes = 3;
        bad_slab.2.depth = 2;
        assert!(build_plan(128, 8192, vec![bad_slab]).is_none());
        let mut bad_offset = ok();
        bad_offset.2.offset = 2;
        assert!(build_plan(128, 4096, vec![bad_offset]).is_none());
    }

    struct FakeRetileBackend {
        fail_dst_vas: Vec<u64>,
        dispatched: Mutex<Vec<u64>>,
        barriers: Mutex<Vec<GlobalBarrier>>,
    }

    impl FakeRetileBackend {
        fn new(fail_dst_vas: Vec<u64>) -> Self {
            Self { fail_dst_vas, dispatched: Mutex::new(Vec::new()), barriers: Mutex::new(Vec::new()) }
        }
    }

    impl HostBackend for FakeRetileBackend {
        fn capabilities(&self) -> vesuvite_gpu_abi::DeviceCapabilities { vesuvite_gpu_abi::DeviceCapabilities::default() }
        fn format_supports_rt_uav(&self, _format: vesuvite_gpu_abi::DxgiFormat) -> bool { false }
        fn format_supports_typed_uav_load(&self, _format: vesuvite_gpu_abi::DxgiFormat) -> bool { false }
        fn video_memory_info(&self) -> Option<vesuvite_gpu_abi::VideoMemoryInfo> { None }
        fn device_removed_reason(&self) -> Option<String> { None }
        fn set_buffer_debug_name(&self, _buffer: vesuvite_gpu_abi::BufferId, _name: &str) {}
        fn set_image_debug_name(&self, _image: vesuvite_gpu_abi::ImageId, _name: &str) {}
        fn set_pipeline_debug_name(&self, _pipeline: vesuvite_gpu_abi::PipelineId, _name: &str) {}
        fn flush_debug_messages(&self) {}
        fn wait_idle(&self) {}
        fn create_heap(&self, _kind: MemoryKind, _pool: MemoryPool, _size: u64, _allow_textures: bool) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::HeapId> { Err(BackendError::Unsupported("fake".into())) }
        fn destroy_heap(&self, _heap: vesuvite_gpu_abi::HeapId) {}
        fn create_buffer(&self, _kind: MemoryKind, _pool: MemoryPool, _size: u64, _uav: bool, _accel_struct: bool) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::BufferId> { Err(BackendError::Unsupported("fake".into())) }
        fn create_placed_buffer(&self, _heap: vesuvite_gpu_abi::HeapId, _offset: u64, _size: u64, _uav: bool) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::BufferId> { Err(BackendError::Unsupported("fake".into())) }
        fn create_reserved_buffer(&self, _size: u64, _initial_state: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::BufferId> { Err(BackendError::Unsupported("fake".into())) }
        fn destroy_buffer(&self, _buffer: vesuvite_gpu_abi::BufferId) {}
        fn buffer_gpu_address(&self, _buffer: vesuvite_gpu_abi::BufferId) -> u64 { 0 }
        fn buffer_mapped_ptr(&self, _buffer: vesuvite_gpu_abi::BufferId) -> Option<*mut u8> { None }
        fn buffer_desc(&self, _buffer: vesuvite_gpu_abi::BufferId) -> vesuvite_gpu_abi::ResourceDesc { vesuvite_gpu_abi::ResourceDesc::default() }
        fn queue_bind_sparse(&self, _queue: vesuvite_gpu_abi::QueueKind, _ops: &[vesuvite_gpu_abi::SparseBindOp], _wait_fence: Option<(vesuvite_gpu_abi::FenceHandle, u64)>, _signal_fence: Option<(vesuvite_gpu_abi::FenceHandle, u64)>) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
        fn create_image(&self, _pool: MemoryPool, _desc: &vesuvite_gpu_abi::ResourceDesc, _initial_layout: u32, _castable_formats: &[vesuvite_gpu_abi::DxgiFormat], _clear_value: Option<vesuvite_gpu_abi::ClearValue>) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::ImageId> { Err(BackendError::Unsupported("fake".into())) }
        fn create_placed_image(&self, _heap: vesuvite_gpu_abi::HeapId, _offset: u64, _desc: &vesuvite_gpu_abi::ResourceDesc, _initial_layout: u32, _castable_formats: &[vesuvite_gpu_abi::DxgiFormat], _clear_value: Option<vesuvite_gpu_abi::ClearValue>) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::ImageId> { Err(BackendError::Unsupported("fake".into())) }
        fn alloc_streamed_image(&self, _desc: &vesuvite_gpu_abi::ResourceDesc, _initial_state: u32, _may_grow: bool) -> vesuvite_gpu_abi::BackendResult<(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::StreamedAllocInfo)> { Err(BackendError::Unsupported("fake".into())) }
        fn streamed_allocator_stats(&self) -> Option<vesuvite_gpu_abi::StreamedStats> { None }
        fn destroy_image(&self, _image: vesuvite_gpu_abi::ImageId) {}
        fn image_desc(&self, _image: vesuvite_gpu_abi::ImageId) -> vesuvite_gpu_abi::ResourceDesc { vesuvite_gpu_abi::ResourceDesc::default() }
        fn resource_allocation_info(&self, _desc: &vesuvite_gpu_abi::ResourceDesc) -> (u64, u64) { (0, 0) }
        fn alias_requirements(&self, _desc: &vesuvite_gpu_abi::ResourceDesc, _castable_formats: &[vesuvite_gpu_abi::DxgiFormat]) -> Option<(u64, u64, u32)> { None }
        fn copyable_footprints(&self, _desc: &vesuvite_gpu_abi::ResourceDesc, _first_sub: u32, _num_subs: u32, _base_offset: u64, _out: &mut [vesuvite_gpu_abi::PlacedSubresourceFootprint]) -> u64 { 0 }
        fn create_descriptor_heap(&self, _kind: vesuvite_gpu_abi::DescHeapKind, _count: u32) -> vesuvite_gpu_abi::BackendResult<(vesuvite_gpu_abi::DescHeapHandle, vesuvite_gpu_abi::DescHeapInfo)> { Err(BackendError::Unsupported("fake".into())) }
        fn clear_final_slots(&self, _slots: &[u32]) {}
        fn destroy_descriptor_heap(&self, _heap: vesuvite_gpu_abi::DescHeapHandle) {}
        fn write_cbv(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _desc: &vesuvite_gpu_abi::CbvDesc) {}
        fn write_srv_buffer(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _buffer: vesuvite_gpu_abi::BufferId, _desc: &vesuvite_gpu_abi::BufferSrvDesc) {}
        fn write_srv_image(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _image: vesuvite_gpu_abi::ImageId, _desc: &vesuvite_gpu_abi::ImageSrvDesc) {}
        fn write_srv_accel_struct(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _tlas_gpu_va: u64) -> bool { false }
        fn write_uav_buffer(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _buffer: vesuvite_gpu_abi::BufferId, _desc: &vesuvite_gpu_abi::BufferUavDesc) {}
        fn write_uav_image(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _image: vesuvite_gpu_abi::ImageId, _desc: &vesuvite_gpu_abi::ImageUavDesc) {}
        fn write_null_srv(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _dimension: u32, _format: vesuvite_gpu_abi::DxgiFormat) {}
        fn write_null_uav(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _dimension: u32, _format: vesuvite_gpu_abi::DxgiFormat) {}
        fn write_sampler(&self, _heap: vesuvite_gpu_abi::DescHeapHandle, _slot: u32, _desc: &vesuvite_gpu_abi::SamplerDesc) {}
        fn create_graphics_pipeline(&self, _desc: &vesuvite_gpu_abi::GraphicsPipelineDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId> { Err(BackendError::Unsupported("fake".into())) }
        fn create_compute_pipeline(&self, _desc: &vesuvite_gpu_abi::ComputePipelineDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PipelineId> { Err(BackendError::Unsupported("fake".into())) }
        fn destroy_pipeline(&self, _pipeline: vesuvite_gpu_abi::PipelineId) {}
        fn pipeline_cache_set_dir(&self, _dir: &std::path::Path) {}
        fn pipeline_cache_flush(&self) {}
        fn shutdown(&self) {}
        fn create_command_signature(&self, _kind: vesuvite_gpu_abi::IndirectKind, _byte_stride: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::CmdSigHandle> { Err(BackendError::Unsupported("fake".into())) }
        fn destroy_command_signature(&self, _sig: vesuvite_gpu_abi::CmdSigHandle) {}
        fn create_cmd_list(&self, _queue: vesuvite_gpu_abi::QueueKind, _initially_open: bool) -> vesuvite_gpu_abi::BackendResult<CmdListHandle> { Err(BackendError::Unsupported("fake".into())) }
        fn open_cmd_list(&self, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
        fn close_cmd_list(&self, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
        fn destroy_cmd_list(&self, _cmd: CmdListHandle) {}
        fn create_helper_cmd_list(&self, _queue: vesuvite_gpu_abi::QueueKind) -> vesuvite_gpu_abi::BackendResult<CmdListHandle> { Err(BackendError::Unsupported("fake".into())) }
        fn open_helper_cmd_list(&self, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
        fn create_fence(&self, _initial_value: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::FenceHandle> { Err(BackendError::Unsupported("fake".into())) }
        fn destroy_fence(&self, _fence: vesuvite_gpu_abi::FenceHandle) {}
        fn fence_completed_value(&self, _fence: vesuvite_gpu_abi::FenceHandle) -> u64 { 0 }
        fn fence_wait_cpu(&self, _fence: vesuvite_gpu_abi::FenceHandle, _value: u64, _timeout_ns: u64) -> vesuvite_gpu_abi::BackendResult<bool> { Ok(false) }
        fn queue_submit(&self, _queue: vesuvite_gpu_abi::QueueKind, _lists: &[CmdListHandle], _waits: &[(vesuvite_gpu_abi::FenceHandle, u64)], _signals: &[(vesuvite_gpu_abi::FenceHandle, u64)]) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
        fn queue_signal(&self, _queue: vesuvite_gpu_abi::QueueKind, _fence: vesuvite_gpu_abi::FenceHandle, _value: u64) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
        fn queue_wait(&self, _queue: vesuvite_gpu_abi::QueueKind, _fence: vesuvite_gpu_abi::FenceHandle, _value: u64) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
        fn queue_clock(&self, _queue: vesuvite_gpu_abi::QueueKind) -> Option<(u64, u64)> { None }
        fn submitted_values(&self) -> [u64; 3] { [0; 3] }
        fn completed_values(&self) -> [u64; 3] { [0; 3] }
        fn cmd_barrier(&self, _cmd: CmdListHandle, globals: &[GlobalBarrier], _textures: &[vesuvite_gpu_abi::TextureBarrier], _buffers: &[vesuvite_gpu_abi::BufferBarrier]) {
            self.barriers.lock().unwrap().extend_from_slice(globals);
        }
        fn cmd_legacy_barriers(&self, _cmd: CmdListHandle, _barriers: &[vesuvite_gpu_abi::LegacyBarrier]) {}
        fn cmd_set_render_targets(&self, _cmd: CmdListHandle, _color: &[(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::RtvDesc)], _depth: Option<(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::DsvDesc)>) {}
        fn cmd_clear_rtv(&self, _cmd: CmdListHandle, _image: vesuvite_gpu_abi::ImageId, _desc: &vesuvite_gpu_abi::RtvDesc, _rgba: [f32; 4], _rects: &[vesuvite_gpu_abi::Rect]) {}
        fn cmd_clear_dsv(&self, _cmd: CmdListHandle, _image: vesuvite_gpu_abi::ImageId, _desc: &vesuvite_gpu_abi::DsvDesc, _flags: u32, _depth: f32, _stencil: u8, _rects: &[vesuvite_gpu_abi::Rect]) {}
        fn cmd_set_viewports(&self, _cmd: CmdListHandle, _viewports: &[vesuvite_gpu_abi::Viewport]) {}
        fn cmd_set_scissors(&self, _cmd: CmdListHandle, _rects: &[vesuvite_gpu_abi::Rect]) {}
        fn cmd_set_blend_factor(&self, _cmd: CmdListHandle, _factor: [f32; 4]) {}
        fn cmd_set_stencil_ref(&self, _cmd: CmdListHandle, _reference: u32) {}
        fn cmd_set_depth_bounds(&self, _cmd: CmdListHandle, _min: f32, _max: f32) {}
        fn cmd_set_primitive_topology(&self, _cmd: CmdListHandle, _topology: u32) {}
        fn cmd_set_pipeline(&self, _cmd: CmdListHandle, _pipeline: vesuvite_gpu_abi::PipelineId) {}
        fn cmd_set_descriptor_heaps(&self, _cmd: CmdListHandle, _view_heap: Option<vesuvite_gpu_abi::DescHeapHandle>, _sampler_heap: Option<vesuvite_gpu_abi::DescHeapHandle>) {}
        fn cmd_set_root_constants(&self, _cmd: CmdListHandle, _compute: bool, _param_idx: u32, _values: &[u32], _dest_offset: u32) {}
        fn cmd_set_vertex_buffers(&self, _cmd: CmdListHandle, _start_slot: u32, _views: &[vesuvite_gpu_abi::VertexBufferView]) {}
        fn cmd_set_index_buffer(&self, _cmd: CmdListHandle, _view: Option<vesuvite_gpu_abi::IndexBufferView>) {}
        fn cmd_draw_instanced(&self, _cmd: CmdListHandle, _vertex_count: u32, _instance_count: u32, _start_vertex: u32, _start_instance: u32) -> bool { false }
        fn cmd_draw_indexed_instanced(&self, _cmd: CmdListHandle, _index_count: u32, _instance_count: u32, _start_index: u32, _base_vertex: i32, _start_instance: u32) -> bool { false }
        fn cmd_dispatch(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) {}
        fn cmd_dispatch_mesh(&self, _cmd: CmdListHandle, _x: u32, _y: u32, _z: u32) -> bool { false }
        fn cmd_execute_indirect(&self, _cmd: CmdListHandle, _sig: vesuvite_gpu_abi::CmdSigHandle, _max_count: u32, _arg_buf: vesuvite_gpu_abi::BufferId, _arg_offset: u64, _count_buf: Option<(vesuvite_gpu_abi::BufferId, u64)>) {}
        fn cmd_copy_buffer_region(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::BufferId, _dst_offset: u64, _src: vesuvite_gpu_abi::BufferId, _src_offset: u64, _bytes: u64) {}
        fn cmd_copy_image_whole(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::ImageId, _src: vesuvite_gpu_abi::ImageId) {}
        fn cmd_copy_buffer_whole(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::BufferId, _src: vesuvite_gpu_abi::BufferId) {}
        fn cmd_copy_texture_region(&self, _cmd: CmdListHandle, _dst: &vesuvite_gpu_abi::TextureCopyLocation, _dst_xyz: [u32; 3], _src: &vesuvite_gpu_abi::TextureCopyLocation, _src_box: Option<vesuvite_gpu_abi::Box3d>) {}
        fn cmd_resolve_subresource(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::ImageId, _dst_sub: u32, _src: vesuvite_gpu_abi::ImageId, _src_sub: u32, _format: vesuvite_gpu_abi::DxgiFormat) {}
        fn cmd_write_buffer_immediate(&self, _cmd: CmdListHandle, _buffer: vesuvite_gpu_abi::BufferId, _offset: u64, _value: u32, _bottom_of_pipe: bool) {}
        fn create_query_pool(&self, _kind: vesuvite_gpu_abi::QueryKind, _count: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::QueryPoolHandle> { Err(BackendError::Unsupported("fake".into())) }
        fn destroy_query_pool(&self, _pool: vesuvite_gpu_abi::QueryPoolHandle) {}
        fn cmd_begin_query(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _kind: vesuvite_gpu_abi::QueryKind, _index: u32) {}
        fn cmd_end_query(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _kind: vesuvite_gpu_abi::QueryKind, _index: u32) {}
        fn cmd_write_timestamp(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _index: u32) {}
        fn cmd_resolve_query_data(&self, _cmd: CmdListHandle, _pool: vesuvite_gpu_abi::QueryPoolHandle, _kind: vesuvite_gpu_abi::QueryKind, _start: u32, _count: u32, _dst: vesuvite_gpu_abi::BufferId, _dst_offset: u64) {}
        fn cmd_sum_counts(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::BufferId, _sums: &[vesuvite_gpu_abi::CountSum], _pieces: &[vesuvite_gpu_abi::CountPiece]) -> bool { false }
        fn query_refusals(&self) -> vesuvite_gpu_abi::QueryRefusals { vesuvite_gpu_abi::QueryRefusals::default() }
        fn cmd_begin_event(&self, _cmd: CmdListHandle, _name: &str) {}
        fn cmd_end_event(&self, _cmd: CmdListHandle) {}
        fn cmd_set_marker(&self, _cmd: CmdListHandle, _name: &str) {}
        fn cmd_clamp_indirect(&self, _cmd: CmdListHandle, _params: &vesuvite_gpu_abi::IndirectClampParams, _src_args_va: u64, _count_va: u64, _dst_args_va: u64, _budget_va: u64) {}
        fn cmd_retile(&self, _cmd: CmdListHandle, desc: &RetilePassDesc) -> vesuvite_gpu_abi::BackendResult<()> {
            self.dispatched.lock().unwrap().push(desc.dst_va);
            if self.fail_dst_vas.contains(&desc.dst_va) {
                Err(BackendError::Other("injected retile failure".into()))
            } else {
                Ok(())
            }
        }
        fn cmd_card_compare(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::CardComparePassDesc) {}
        fn cmd_card_fetch(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::CardFetchPassDesc) {}
        fn cmd_draw_depth_plane(&self, _cmd: CmdListHandle, _twin: vesuvite_gpu_abi::ImageId, _depth: vesuvite_gpu_abi::ImageId, _depth_format: vesuvite_gpu_abi::DxgiFormat, _sixteen_bit_steps: bool) {}
        fn cmd_present_plane(&self, _cmd: CmdListHandle, _back: vesuvite_gpu_abi::ImageId, _back_size: [u32; 2], _back_format: vesuvite_gpu_abi::DxgiFormat, _src: vesuvite_gpu_abi::ImageId, _src_format: vesuvite_gpu_abi::DxgiFormat, _blend: bool, _exposure_mul: f32, _paper_white_nits: f32, _flags: u32) {}
        fn cmd_nis_sharpen(&self, _cmd: CmdListHandle, _src: vesuvite_gpu_abi::ImageId, _dst: vesuvite_gpu_abi::ImageId, _format: vesuvite_gpu_abi::DxgiFormat, _config_words: &[u32; 28], _width: u32, _height: u32, _hdr: bool) -> vesuvite_gpu_abi::BackendResult<()> { Ok(()) }
        fn cmd_rt_decode_indices(&self, _cmd: CmdListHandle, _triangles: u32, _swap: bool, _bias: u32, _src_va: u64, _dst_va: u64) {}
        fn cmd_rt_decode_positions(&self, _cmd: CmdListHandle, _vertices: u32, _stride: u32, _header_va: u64, _src_va: u64, _dst_va: u64) {}
        fn cmd_rt_build_instances(&self, _cmd: CmdListHandle, _params: &vesuvite_gpu_abi::RtInstancesPassDesc) {}
        fn cmd_rt_copy_triangles(&self, _cmd: CmdListHandle, _params: &vesuvite_gpu_abi::RtTrianglesPassDesc) {}
        fn cmd_rt_copy_pool(&self, _cmd: CmdListHandle, _dst_offset: u32, _src_offset: u32, _dwords: u32, _pool_va: u64) {}
        fn rt_prebuild_info(&self, _inputs: &vesuvite_gpu_abi::AccelStructInputs, _flags: u32) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::AccelStructPrebuildInfo> { Err(BackendError::Unsupported("fake".into())) }
        fn create_accel_struct(&self, _level: vesuvite_gpu_abi::AccelStructLevel, _buffer: vesuvite_gpu_abi::BufferId, _offset: u64, _size: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::AccelStructHandle> { Err(BackendError::Unsupported("fake".into())) }
        fn destroy_accel_struct(&self, _accel: vesuvite_gpu_abi::AccelStructHandle) {}
        fn accel_struct_gpu_address(&self, _accel: vesuvite_gpu_abi::AccelStructHandle) -> u64 { 0 }
        fn cmd_build_accel_struct(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::AccelStructHandle, _src: Option<vesuvite_gpu_abi::AccelStructHandle>, _inputs: &vesuvite_gpu_abi::AccelStructInputs, _flags: u32, _scratch_va: u64, _postbuild: Option<(vesuvite_gpu_abi::BufferId, u64)>) {}
        fn cmd_copy_accel_struct(&self, _cmd: CmdListHandle, _dst: vesuvite_gpu_abi::AccelStructHandle, _src: vesuvite_gpu_abi::AccelStructHandle, _mode: vesuvite_gpu_abi::AccelStructCopyMode) {}
        fn cmd_emit_accel_struct_postbuild_info(&self, _cmd: CmdListHandle, _accel: vesuvite_gpu_abi::AccelStructHandle, _kind: vesuvite_gpu_abi::RtPostbuildInfoKind, _dst: vesuvite_gpu_abi::BufferId, _dst_offset: u64) {}
        fn cmd_build_accel_structs(&self, _cmd: CmdListHandle, _builds: &[vesuvite_gpu_abi::AccelStructBuild<'_>]) {}
        fn cmd_write_accel_struct_compacted_sizes(&self, _cmd: CmdListHandle, _accels: &[vesuvite_gpu_abi::AccelStructHandle], _dst: vesuvite_gpu_abi::BufferId, _dst_offset: u64) {}
        fn hdr_display_info(&self) -> Option<[f32; 3]> { None }
        fn create_swapchain(&self, _width: u32, _height: u32, _format: vesuvite_gpu_abi::DxgiFormat, _hdr10: bool) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::SwapchainHandle> { Err(BackendError::Unsupported("fake".into())) }
        fn resize_swapchain(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle, _width: u32, _height: u32, _format: vesuvite_gpu_abi::DxgiFormat, _hdr10: bool) -> vesuvite_gpu_abi::BackendResult<()> { Err(BackendError::Unsupported("fake".into())) }
        fn destroy_swapchain(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) {}
        fn swapchain_acquire_next(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> vesuvite_gpu_abi::BackendResult<(u32, vesuvite_gpu_abi::ImageId)> { Err(BackendError::Unsupported("fake".into())) }
        fn swapchain_bind_writer(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle, _image_index: u32, _cmd: CmdListHandle) -> vesuvite_gpu_abi::BackendResult<()> { Err(BackendError::Unsupported("fake".into())) }
        fn swapchain_present(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle, _image_index: u32, _tearing: bool, _frame_id: u64) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::PresentStatus> { Err(BackendError::Unsupported("fake".into())) }
        fn swapchain_client_size(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> Option<[u32; 2]> { None }
        fn swapchain_dpi(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) -> Option<(u32, u32)> { None }
        fn swapchain_toggle_fullscreen(&self, _swapchain: vesuvite_gpu_abi::SwapchainHandle) {}
        fn upscaler_prepare(&self) -> vesuvite_gpu_abi::UpscalerCaps { vesuvite_gpu_abi::UpscalerCaps::default() }
        fn upscaler_create(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::UpscalerCreateDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::UpscalerHandle> { Err(BackendError::Unsupported("fake".into())) }
        fn upscaler_evaluate(&self, _cmd: CmdListHandle, _handle: vesuvite_gpu_abi::UpscalerHandle, _eval: &vesuvite_gpu_abi::UpscalerEvalDesc) -> vesuvite_gpu_abi::BackendResult<()> { Err(BackendError::Unsupported("fake".into())) }
        fn upscaler_destroy(&self, _handle: vesuvite_gpu_abi::UpscalerHandle) {}
        fn framegen_caps(&self) -> vesuvite_gpu_abi::FrameGenCaps { vesuvite_gpu_abi::FrameGenCaps::default() }
        fn framegen_create(&self, _cmd: CmdListHandle, _desc: &vesuvite_gpu_abi::FrameGenCreateDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::FrameGenHandle> { Err(BackendError::Unsupported("fake".into())) }
        fn framegen_evaluate(&self, _cmd: CmdListHandle, _handle: vesuvite_gpu_abi::FrameGenHandle, _eval: &vesuvite_gpu_abi::FrameGenEvalDesc) -> vesuvite_gpu_abi::BackendResult<()> { Err(BackendError::Unsupported("fake".into())) }
        fn framegen_destroy(&self, _handle: vesuvite_gpu_abi::FrameGenHandle) {}
        fn reflex_set_sleep_mode(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _low_latency: bool, _boost: bool, _min_interval_us: u32) -> bool { false }
        fn reflex_sleep(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _frame_id: u64) -> bool { false }
        fn reflex_set_marker(&self, _swapchain: Option<vesuvite_gpu_abi::SwapchainHandle>, _frame_id: u64, _kind: vesuvite_gpu_abi::LatencyMarkerKind) -> bool { false }
    }

    /// A job no mock backend takes and no CPU can do: its upload goes back to the queue.
    pub(crate) fn hopeless_job() -> RetileJob {
        fake_job(&[0x1000])
    }

    fn fake_job(dst_vas: &[u64]) -> RetileJob {
        let passes = dst_vas
            .iter()
            .map(|&dst_va| JobPass {
                desc: RetilePassDesc { dst_va, ..RetilePassDesc::default() },
                params: params(0, 64, true),
                lut_idx: None,
                dst_offset: 0,
                dst_row_pitch: 64,
                dst_depth_pitch: 512,
            })
            .collect();
        RetileJob {
            _upload: OwnedBuffer::new(vesuvite_gpu_abi::BufferId::from_parts(1, 1)),
            upload_ptr: 0,
            src_len: 0,
            total: 0,
            dst_at: 0,
            luts: Vec::new(),
            passes,
        }
    }

    fn pattern(seed: u64, len: usize) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut out = Vec::with_capacity(len + 8);
        while out.len() < len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            out.extend_from_slice(&s.to_le_bytes());
        }
        out.truncate(len);
        out
    }

    #[test]
    fn record_jobs_isolates_per_job_failures_and_gates_barrier() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<RetileJob>();

        let cmd = CmdListHandle::from_parts(7, 1);
        let jobs = vec![fake_job(&[0x1000, 0x2000]), fake_job(&[0x3000, 0x4000]), fake_job(&[0x5000])];
        let backend = FakeRetileBackend::new(vec![0x3000]);
        let ok = record_jobs(&backend, cmd, &jobs);
        assert_eq!((ok.len(), ok.count()), (3, 2));
        assert!(ok.get(0));
        assert!(!ok.get(1));
        assert!(ok.get(2));
        assert_eq!(*backend.dispatched.lock().unwrap(), vec![0x1000, 0x2000, 0x3000, 0x5000]);
        let barriers = backend.barriers.lock().unwrap();
        assert_eq!(barriers.len(), 1);
        assert_eq!(barriers[0].sync, [BarrierSync::COMPUTE_SHADING.0, BarrierSync::COPY.0]);
        assert_eq!(barriers[0].access, [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::COPY_SOURCE.0]);

        let partial = FakeRetileBackend::new(vec![0x7000]);
        let partial_ok = record_jobs(&partial, cmd, &[fake_job(&[0x6000, 0x7000])]);
        assert_eq!((partial_ok.len(), partial_ok.count()), (1, 0));
        assert!(!partial_ok.get(0));
        assert_eq!(*partial.dispatched.lock().unwrap(), vec![0x6000, 0x7000]);
        assert_eq!(partial.barriers.lock().unwrap().len(), 1);

        let all_fail = FakeRetileBackend::new(vec![0x8000, 0x9000]);
        let all_fail_ok = record_jobs(&all_fail, cmd, &[fake_job(&[0x8000, 0x8100]), fake_job(&[0x9000])]);
        assert_eq!((all_fail_ok.len(), all_fail_ok.count()), (2, 0));
        assert!(!all_fail_ok.get(0));
        assert!(!all_fail_ok.get(1));
        assert_eq!(*all_fail.dispatched.lock().unwrap(), vec![0x8000, 0x9000]);
        assert!(all_fail.barriers.lock().unwrap().is_empty());
    }

    #[test]
    fn cpu_detile_pass_matches_layout_detile_across_2d_linear_and_3d_thick() {
        use vesuvite_formats::texture::{Desc, Dimension, Layout, Swizzle};

        let cases = [
            (
                "2d_sw_64kb_d_mip0",
                Desc { dimension: Dimension::Tex2d, width: 64, height: 48, depth: 1, mips: 7, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_D },
                0u32,
                512u64,
                512u32,
                0u32,
            ),
            (
                "2d_sw_64kb_d_tail",
                Desc { dimension: Dimension::Tex2d, width: 64, height: 48, depth: 1, mips: 7, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_D },
                4u32,
                256u64,
                256u32,
                0u32,
            ),
            (
                "2d_linear",
                Desc { dimension: Dimension::Tex2d, width: 48, height: 32, depth: 1, mips: 1, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::LINEAR },
                0u32,
                512u64,
                512u32,
                0u32,
            ),
            (
                "3d_thick_sw_64kb_s",
                Desc { dimension: Dimension::Tex3d, width: 32, height: 24, depth: 12, mips: 4, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_S },
                0u32,
                768u64,
                256u32,
                4u32,
            ),
        ];

        for (i, (label, desc, mip, dst_offset, row_pitch, extra_rows)) in cases.into_iter().enumerate() {
            let layout = Layout::new(&desc).expect(label);
            let tiled = pattern(0x100 + i as u64, layout.size as usize);
            let (raw_params, lut) = layout.retile_params(mip, 0).expect(label);
            let rows = raw_params.height + extra_rows;
            let depth_pitch = row_pitch * rows;
            let region_bytes = u64::from(depth_pitch) * u64::from(raw_params.depth);
            let total = dst_offset + region_bytes + 128;
            let geom = Geometry { offset: dst_offset, row_pitch, rows, depth: raw_params.depth };
            let plan = build_plan(tiled.len() as u64, total, vec![(raw_params, lut, geom)]).expect(label);
            let lo = plan.lo as usize;
            let src = &tiled[lo..lo + plan.src_len as usize];
            let luts: Vec<Vec<u32>> = plan.luts.iter().map(|(_, t)| t.clone()).collect();
            let mut rel_params = plan.passes[0].params;
            rel_params.base -= plan.lo;
            let job_pass = JobPass {
                desc: RetilePassDesc::default(),
                params: rel_params,
                lut_idx: plan.passes[0].lut_idx,
                dst_offset,
                dst_row_pitch: row_pitch,
                dst_depth_pitch: depth_pitch,
            };

            let mut got = vec![0u8; total as usize];
            assert!(cpu_detile_pass(&job_pass, src, &luts, &mut got), "{label}: cpu_detile_pass failed");

            let mut want = vec![0u8; region_bytes as usize];
            layout.detile(&tiled, mip, 0, &mut want, row_pitch as usize, depth_pitch as usize).expect(label);

            let start = dst_offset as usize;
            let end = start + want.len();
            assert!(got[..start].iter().all(|&b| b == 0), "{label}: leading bytes modified");
            assert_eq!(&got[start..end], &want[..], "{label}: bit-exact parity mismatch");
            assert!(got[end..].iter().all(|&b| b == 0), "{label}: trailing bytes modified");
        }
    }

    #[test]
    fn cpu_detile_pass_rejects_truncated_buffers_and_bad_geometry() {
        use vesuvite_formats::texture::{Desc, Dimension, Layout, Swizzle};

        let desc = Desc { dimension: Dimension::Tex2d, width: 32, height: 16, depth: 1, mips: 1, element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_D };
        let layout = Layout::new(&desc).unwrap();
        let tiled = pattern(0x555, layout.size as usize);
        let (raw_params, lut) = layout.retile_params(0, 0).unwrap();
        let row_pitch = 256u32;
        let depth_pitch = row_pitch * raw_params.height;
        let dst_offset = 128u64;
        let total = dst_offset + u64::from(depth_pitch);
        let geom = Geometry { offset: dst_offset, row_pitch, rows: raw_params.height, depth: 1 };
        let plan = build_plan(tiled.len() as u64, total, vec![(raw_params, lut, geom)]).unwrap();
        let lo = plan.lo as usize;
        let src = &tiled[lo..lo + plan.src_len as usize];
        let luts: Vec<Vec<u32>> = plan.luts.iter().map(|(_, t)| t.clone()).collect();
        let mut rel_params = plan.passes[0].params;
        rel_params.base -= plan.lo;
        let pass = JobPass {
            desc: RetilePassDesc::default(),
            params: rel_params,
            lut_idx: plan.passes[0].lut_idx,
            dst_offset,
            dst_row_pitch: row_pitch,
            dst_depth_pitch: depth_pitch,
        };

        let mut dst = vec![0u8; total as usize];
        assert!(cpu_detile_pass(&pass, src, &luts, &mut dst));
        assert!(!cpu_detile_pass(&pass, &src[..16], &luts, &mut dst));
        assert!(!cpu_detile_pass(&pass, &[], &luts, &mut dst));
        let min_dst = dst_offset as usize + (raw_params.height as usize - 1) * row_pitch as usize + (raw_params.width * raw_params.element_bytes) as usize;
        assert!(!cpu_detile_pass(&pass, src, &luts, &mut vec![0u8; min_dst - 1]));
        assert!(!cpu_detile_pass(&pass, src, &[], &mut dst));
        assert!(!cpu_detile_pass(&pass, src, &[vec![0u32; 4]], &mut dst));
        let mut short_pitch = JobPass { dst_row_pitch: 64, ..pass };
        assert!(!cpu_detile_pass(&short_pitch, src, &luts, &mut dst));
        short_pitch.dst_row_pitch = row_pitch;
        short_pitch.params.element_bytes = 0;
        assert!(!cpu_detile_pass(&short_pitch, src, &luts, &mut dst));
    }
}
