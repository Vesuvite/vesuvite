//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Commands complete when submitted here.
//!
//! Mono 1024-sample convolution streams are computed on the CPU using
//! partitioned frequency-domain convolution with a 2048-point radix-2 FFT.
//! Unsupported stream kinds, channel counts, or block sizes output silence and complete with an error result.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{Ordering, fence};
use std::sync::{Mutex, OnceLock};

use vesuvite_core::faults::{FaultCounter, FaultKind};
use vesuvite_core::should_warn_pow2;

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

const BLOCK_SIZE: usize = 1024;
const FFT_SIZE: usize = 2048;
const HALF_BINS: usize = 1024;
const FFT_LOG2: u32 = 11;
const CFFT_SIZE: usize = FFT_SIZE / 2;
const CFFT_LOG2: u32 = FFT_LOG2 - 1;
const IR_SENTINEL: u32 = 0xFFFF_ACE1;
const IFFT_SCALE: f32 = 1.0 / (FFT_SIZE as f32);
/// Partitions folded into one pass over the accumulator.
const MAC_GROUP: usize = 4;

struct FftPlan {
    bit_rev: [u16; CFFT_SIZE],
    fwd_re: Vec<f32>,
    fwd_im: Vec<f32>,
    inv_re: Vec<f32>,
    inv_im: Vec<f32>,
    /// `cos`/`sin` of `2 pi k / FFT_SIZE`: the split twiddles of the real transforms.
    split_cos: Vec<f32>,
    split_sin: Vec<f32>,
}

static FFT_PLAN: OnceLock<FftPlan> = OnceLock::new();

fn fft_plan() -> &'static FftPlan {
    FFT_PLAN.get_or_init(|| {
        let mut bit_rev = [0u16; CFFT_SIZE];
        let shift = u16::BITS - CFFT_LOG2;
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = (i as u16).reverse_bits() >> shift;
        }
        let mut fwd_re = Vec::with_capacity(CFFT_SIZE - 1);
        let mut fwd_im = Vec::with_capacity(CFFT_SIZE - 1);
        let mut inv_re = Vec::with_capacity(CFFT_SIZE - 1);
        let mut inv_im = Vec::with_capacity(CFFT_SIZE - 1);
        for stage in 0..CFFT_LOG2 {
            let half = 1usize << stage;
            let len = (half << 1) as f64;
            for k in 0..half {
                let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                let (sin, cos) = angle.sin_cos();
                let (c, s) = (cos as f32, sin as f32);
                fwd_re.push(c);
                fwd_im.push(-s);
                inv_re.push(c);
                inv_im.push(s);
            }
        }
        let (split_cos, split_sin) = (0..CFFT_SIZE)
            .map(|k| {
                let (sin, cos) = (2.0 * std::f64::consts::PI * (k as f64) / (FFT_SIZE as f64)).sin_cos();
                (cos as f32, sin as f32)
            })
            .unzip();
        FftPlan {
            bit_rev,
            fwd_re,
            fwd_im,
            inv_re,
            inv_im,
            split_cos,
            split_sin,
        }
    })
}

#[inline(always)]
fn fft_butterfly_block(
    are: &mut [f32],
    aim: &mut [f32],
    bre: &mut [f32],
    bim: &mut [f32],
    wr: &[f32],
    wi: &[f32],
) {
    let len = are
        .len()
        .min(aim.len())
        .min(bre.len())
        .min(bim.len())
        .min(wr.len())
        .min(wi.len());
    let are = &mut are[..len];
    let aim = &mut aim[..len];
    let bre = &mut bre[..len];
    let bim = &mut bim[..len];
    let wr = &wr[..len];
    let wi = &wi[..len];
    for k in 0..len {
        let (ar, ai) = (are[k], aim[k]);
        let (br, bi) = (bre[k], bim[k]);
        let (cr, ci) = (wr[k], wi[k]);
        let tr = br * cr - bi * ci;
        let ti = br * ci + bi * cr;
        are[k] = ar + tr;
        aim[k] = ai + ti;
        bre[k] = ar - tr;
        bim[k] = ai - ti;
    }
}

/// In-place radix-2 DIT FFT over split real/imaginary arrays (unnormalized for
/// both forward and inverse) so butterfly stages auto-vectorize cleanly.
#[inline(always)]
fn fft(plan: &FftPlan, re: &mut [f32; CFFT_SIZE], im: &mut [f32; CFFT_SIZE], inverse: bool) {
    for i in 0..CFFT_SIZE {
        let j = plan.bit_rev[i] as usize;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let (tw_re, tw_im) = if inverse {
        (plan.inv_re.as_slice(), plan.inv_im.as_slice())
    } else {
        (plan.fwd_re.as_slice(), plan.fwd_im.as_slice())
    };
    // Stage 0 (half = 1): twiddle is (1.0, 0.0).
    for (rc, ic) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
        let (ar, br) = (rc[0], rc[1]);
        let (ai, bi) = (ic[0], ic[1]);
        rc[0] = ar + br;
        rc[1] = ar - br;
        ic[0] = ai + bi;
        ic[1] = ai - bi;
    }
    // Stage 1 (half = 2): two butterflies per 4-element block.
    let (c0r, c0i, c1r, c1i) = (tw_re[1], tw_im[1], tw_re[2], tw_im[2]);
    for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
        let (t0r, t0i) = (rc[2] * c0r - ic[2] * c0i, rc[2] * c0i + ic[2] * c0r);
        let (t1r, t1i) = (rc[3] * c1r - ic[3] * c1i, rc[3] * c1i + ic[3] * c1r);
        let (a0r, a0i, a1r, a1i) = (rc[0], ic[0], rc[1], ic[1]);
        rc[0] = a0r + t0r;
        ic[0] = a0i + t0i;
        rc[2] = a0r - t0r;
        ic[2] = a0i - t0i;
        rc[1] = a1r + t1r;
        ic[1] = a1i + t1i;
        rc[3] = a1r - t1r;
        ic[3] = a1i - t1i;
    }
    for stage in 2..CFFT_LOG2 {
        let half = 1usize << stage;
        let step = half << 1;
        let wr = &tw_re[(half - 1)..(half - 1 + half)];
        let wi = &tw_im[(half - 1)..(half - 1 + half)];
        for (rc, ic) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
            let (are, bre) = rc.split_at_mut(half);
            let (aim, bim) = ic.split_at_mut(half);
            fft_butterfly_block(are, aim, bre, bim, wr, wi);
        }
    }
}

/// Bins `0..HALF_BINS` of a zero-padded real block's transform, via one half-size complex FFT.
#[inline(always)]
fn forward_real(
    plan: &FftPlan,
    input: &[f32],
    zr: &mut [f32; CFFT_SIZE],
    zi: &mut [f32; CFFT_SIZE],
    out_re: &mut [f32; HALF_BINS],
    out_im: &mut [f32; HALF_BINS],
) {
    let (head_r, tail_r) = zr.split_at_mut(BLOCK_SIZE / 2);
    let (head_i, tail_i) = zi.split_at_mut(BLOCK_SIZE / 2);
    for ((r, i), pair) in head_r.iter_mut().zip(head_i).zip(input[..BLOCK_SIZE].chunks_exact(2)) {
        (*r, *i) = (pair[0], pair[1]);
    }
    tail_r.fill(0.0);
    tail_i.fill(0.0);
    fft(plan, zr, zi, false);
    (out_re[0], out_im[0]) = (zr[0] + zi[0], 0.0);
    let (cos, sin) = (&plan.split_cos[..], &plan.split_sin[..]);
    for k in 1..=CFFT_SIZE / 2 {
        let m = CFFT_SIZE - k;
        let (zkr, zki, zmr, zmi) = (zr[k], zi[k], zr[m], zi[m]);
        let (er, ei) = ((zkr + zmr) * 0.5, (zki - zmi) * 0.5);
        let (or, oi) = ((zki + zmi) * 0.5, (zmr - zkr) * 0.5);
        out_re[k] = er + cos[k] * or + sin[k] * oi;
        out_im[k] = ei + cos[k] * oi - sin[k] * or;
        out_re[m] = er + cos[m] * or - sin[m] * oi;
        out_im[m] = -ei - cos[m] * oi - sin[m] * or;
    }
}

/// Inverse of the Hermitian spectrum of bins `0..HALF_BINS` (bin 0 real, Nyquist 0): sample `2m` in `zr[m]`, `2m + 1` in `zi[m]`.
#[inline(always)]
fn inverse_real(
    plan: &FftPlan,
    y_re: &[f32; HALF_BINS],
    y_im: &[f32; HALF_BINS],
    zr: &mut [f32; CFFT_SIZE],
    zi: &mut [f32; CFFT_SIZE],
) {
    (zr[0], zi[0]) = (y_re[0], y_re[0]);
    let (cos, sin) = (&plan.split_cos[..], &plan.split_sin[..]);
    for k in 1..=CFFT_SIZE / 2 {
        let m = CFFT_SIZE - k;
        let (ar, ai) = (y_re[k] + y_re[m], y_im[k] - y_im[m]);
        let (dr, di) = (y_re[k] - y_re[m], y_im[k] + y_im[m]);
        let (br, bi) = (dr * cos[k] - di * sin[k], dr * sin[k] + di * cos[k]);
        zr[k] = ar - bi;
        zi[k] = ai + br;
        zr[m] = ar + bi;
        zi[m] = br - ai;
    }
    fft(plan, zr, zi, true);
}

fn partition(v: &[f32], index: usize) -> &[f32; HALF_BINS] {
    v[index * HALF_BINS..(index + 1) * HALF_BINS]
        .try_into()
        .expect("a partition is HALF_BINS long")
}

/// Adds `G` partitions' products to the accumulator in order, so the sums match one at a time.
#[inline(always)]
fn mac_group<const G: usize>(
    acc_re: &mut [f32; HALF_BINS],
    acc_im: &mut [f32; HALF_BINS],
    x_re: [&[f32; HALF_BINS]; G],
    x_im: [&[f32; HALF_BINS]; G],
    h_re: [&[f32; HALF_BINS]; G],
    h_im: [&[f32; HALF_BINS]; G],
) {
    for b in 0..HALF_BINS {
        let (mut re, mut im) = (acc_re[b], acc_im[b]);
        for g in 0..G {
            let (xr, xi, hr, hi) = (x_re[g][b], x_im[g][b], h_re[g][b], h_im[g][b]);
            re += xr * hr - xi * hi;
            im += xr * hi + xi * hr;
        }
        acc_re[b] = re;
        acc_im[b] = im;
    }
}

struct ConvolutionState {
    ir_re: Vec<f32>,
    ir_im: Vec<f32>,
    num_partitions: usize,
    ring_re: Vec<f32>,
    ring_im: Vec<f32>,
    ring_head: usize,
    work_re: Box<[f32; CFFT_SIZE]>,
    work_im: Box<[f32; CFFT_SIZE]>,
    acc_re: Box<[f32; HALF_BINS]>,
    acc_im: Box<[f32; HALF_BINS]>,
}

impl ConvolutionState {
    /// Parses a partitioned frequency-domain IR for mono 1024-sample convolution, or says which way the stream is unsupported.
    fn from_desc(desc: &StreamDesc) -> Result<Self, Unsupported> {
        let (kind, frames, channels, ir_floats, ir) =
            (desc.kind, desc.frames, desc.channels, desc.ir_floats, desc.ir);
        if kind != CONVOLUTION {
            return Err(Unsupported::OtherKind);
        }
        if channels != 1 || frames != BLOCK_SIZE as u32 {
            return Err(Unsupported::ConvolutionShape);
        }
        let mut num_partitions = (ir_floats as usize) / FFT_SIZE;
        if ir.is_null() || num_partitions == 0 {
            return Err(Unsupported::BadImpulseResponse);
        }
        // SAFETY: `ir` is non-null and the title provides at least `ir_floats` f32 values.
        let ir_slice = unsafe { std::slice::from_raw_parts(ir, num_partitions * FFT_SIZE) };
        if ir_slice[(num_partitions - 1) * FFT_SIZE].to_bits() == IR_SENTINEL {
            num_partitions -= 1;
        }
        if num_partitions == 0 {
            return Err(Unsupported::BadImpulseResponse);
        }
        let mut ir_re = Vec::with_capacity(num_partitions * HALF_BINS);
        let mut ir_im = Vec::with_capacity(num_partitions * HALF_BINS);
        for p in 0..num_partitions {
            let part = &ir_slice[p * FFT_SIZE..(p + 1) * FFT_SIZE];
            for b in 0..HALF_BINS {
                ir_re.push(part[2 * b]);
                ir_im.push(part[2 * b + 1]);
            }
        }
        Ok(Self {
            ir_re,
            ir_im,
            num_partitions,
            ring_re: vec![0.0; num_partitions * HALF_BINS],
            ring_im: vec![0.0; num_partitions * HALF_BINS],
            ring_head: 0,
            work_re: Box::new([0.0; CFFT_SIZE]),
            work_im: Box::new([0.0; CFFT_SIZE]),
            acc_re: Box::new([0.0; HALF_BINS]),
            acc_im: Box::new([0.0; HALF_BINS]),
        })
    }

    fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was just detected.
            unsafe { self.process_avx2(input, output, gains) };
            return;
        }
        self.process_portable(input, output, gains);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn process_avx2(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        self.process_portable(input, output, gains);
    }

    #[inline(always)]
    fn process_portable(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        let plan = fft_plan();
        let head = self.ring_head;
        let start = head * HALF_BINS;
        forward_real(
            plan,
            input,
            &mut self.work_re,
            &mut self.work_im,
            (&mut self.ring_re[start..start + HALF_BINS]).try_into().expect("one partition"),
            (&mut self.ring_im[start..start + HALF_BINS]).try_into().expect("one partition"),
        );
        self.accumulate(head);
        self.ring_head = if head + 1 == self.num_partitions { 0 } else { head + 1 };
        inverse_real(plan, &self.acc_re, &self.acc_im, &mut self.work_re, &mut self.work_im);

        let gain_start = gains[0];
        let gain_step = (gains[1] - gains[0]) / (BLOCK_SIZE as f32);
        let (zr, zi) = (&self.work_re[CFFT_SIZE / 2..], &self.work_im[CFFT_SIZE / 2..]);
        for (j, ((dst, &re), &im)) in output[..BLOCK_SIZE].chunks_exact_mut(2).zip(zr).zip(zi).enumerate() {
            let gain_even = gain_start + gain_step * ((2 * j) as f32);
            let gain_odd = gain_start + gain_step * ((2 * j + 1) as f32);
            dst[0] = re * IFFT_SCALE * gain_even;
            dst[1] = im * IFFT_SCALE * gain_odd;
        }
    }

    /// Sums every partition's spectrum times its stage of the IR into `acc`, newest input first.
    #[inline(always)]
    fn accumulate(&mut self, head: usize) {
        let n = self.num_partitions;
        let Self { ir_re, ir_im, ring_re, ring_im, acc_re, acc_im, .. } = self;
        acc_re.fill(0.0);
        acc_im.fill(0.0);
        let slot = |k: usize| if k <= head { head - k } else { head + n - k };
        let mut k = 0;
        while k + MAC_GROUP <= n {
            let at = |g: usize| slot(k + g);
            mac_group::<MAC_GROUP>(
                acc_re,
                acc_im,
                std::array::from_fn(|g| partition(ring_re, at(g))),
                std::array::from_fn(|g| partition(ring_im, at(g))),
                std::array::from_fn(|g| partition(ir_re, k + g)),
                std::array::from_fn(|g| partition(ir_im, k + g)),
            );
            k += MAC_GROUP;
        }
        while k < n {
            mac_group::<1>(
                acc_re,
                acc_im,
                [partition(ring_re, slot(k))],
                [partition(ring_im, slot(k))],
                [partition(ir_re, k)],
                [partition(ir_im, k)],
            );
            k += 1;
        }
    }
}

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: u32,
    completed: u32,
    reserved: u32,
    result: HRESULT,
}

pub struct Stream {
    dsp: *mut Dsp,
    frames: u32,
    channels: u32,
    status: Box<Status>,
    convolution: Option<ConvolutionState>,
    unsupported: Option<Unsupported>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Unsupported {
    ConvolutionShape,
    OtherKind,
    BadImpulseResponse,
}

static SILENT_CONVOLUTION_SHAPE: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.dsp", "silent_convolution_shape")
    .what("blocks completed silent with an error result: convolution of a shape we do not run");
static SILENT_OTHER_KIND: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.dsp", "silent_other_kind")
    .what("blocks completed silent with an error result: a stream kind other than convolution");
static MISSING_INPUT: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.dsp", "missing_input")
    .what("blocks completed silent with an error result: command without an input buffer");
static BAD_IMPULSE_RESPONSE: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.dsp", "bad_impulse_response")
    .what("blocks completed silent with an error result: convolution with a missing or too short impulse response");
static MISSING_OUTPUT: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.dsp", "missing_output")
    .what("commands without an output buffer, completed with S_OK and no work");
static ACTIVATED_SHAPES: Mutex<Vec<[u32; 4]>> = Mutex::new(Vec::new());
const ACTIVATED_SHAPES_CAP: usize = 64;

/// Blocks completed with an error result since start, by class, for the audio meter.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct SilentBlocks {
    pub convolution_shape: u64,
    pub other_kind: u64,
    pub missing_input: u64,
    pub bad_impulse_response: u64,
}

pub fn silent_block_counts() -> SilentBlocks {
    SilentBlocks {
        convolution_shape: SILENT_CONVOLUTION_SHAPE.get(),
        other_kind: SILENT_OTHER_KIND.get(),
        missing_input: MISSING_INPUT.get(),
        bad_impulse_response: BAD_IMPULSE_RESPONSE.get(),
    }
}

fn count_silent(counter: &'static FaultCounter, what: &'static str, stream: &Stream) {
    let nth = counter.hit();
    if should_warn_pow2(nth) {
        let (frames, channels) = (stream.frames, stream.channels);
        tracing::warn!(what, frames, channels, nth, "audio DSP: block completed with an error result and silent output");
    }
}

fn log_activated_shape(desc: &StreamDesc, supported: bool) {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let first = {
        let mut seen = ACTIVATED_SHAPES.lock().unwrap_or_else(|e| e.into_inner());
        let shape = [kind, options, frames, channels];
        let new = !seen.contains(&shape) && seen.len() < ACTIVATED_SHAPES_CAP;
        if new {
            seen.push(shape);
        }
        new
    };
    if first {
        tracing::info!(kind, options, frames, channels, supported, "audio DSP stream shape activated");
    }
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "win64" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::debug!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP: connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "win64" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "win64" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    tracing::trace!(
        kind,
        options,
        frames,
        channels,
        "audio DSP stream: activated"
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let (convolution, unsupported) = match ConvolutionState::from_desc(desc) {
        Ok(convolution) => (Some(convolution), None),
        Err(unsupported) => (None, Some(unsupported)),
    };
    log_activated_shape(desc, convolution.is_some());
    let new = Box::new(Stream {
        dsp,
        frames: desc.frames,
        channels: desc.channels,
        status: Box::new(Status {
            submitted: 0,
            completed: 0,
            reserved: 0,
            result: S_OK,
        }),
        convolution,
        unsupported,
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(&*new.status);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "win64" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Processes one block and publishes completion: mono 1024-sample convolution runs on the CPU; an unsupported stream or a missing input writes silence and completes with an error result.
pub extern "win64" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&mut *stream, &*command) };
    vesuvite_gpu::ccd::roles::noticed(vesuvite_gpu::ccd::roles::Role::Audio);
    let mut result = S_OK;
    if !command.output.is_null() {
        if let Some(conv) = stream.convolution.as_mut()
            && !command.input.is_null()
        {
            // SAFETY: mono 1024-sample convolution stream; title provides one
            // `BLOCK_SIZE` input block and one `BLOCK_SIZE` output block.
            let (input, output) = unsafe {
                (
                    std::slice::from_raw_parts(command.input, BLOCK_SIZE),
                    std::slice::from_raw_parts_mut(command.output, BLOCK_SIZE),
                )
            };
            conv.process(input, output, command.gains);
        } else {
            let samples = (stream.frames * stream.channels) as usize;
            // SAFETY: the title's output buffer holds one block of the stream.
            unsafe { std::ptr::write_bytes(command.output, 0, samples) };
            match stream.unsupported {
                Some(Unsupported::ConvolutionShape) => {
                    result = E_NOTIMPL;
                    count_silent(&SILENT_CONVOLUTION_SHAPE, "convolution shape", stream);
                }
                Some(Unsupported::OtherKind) => {
                    result = E_NOTIMPL;
                    count_silent(&SILENT_OTHER_KIND, "stream kind", stream);
                }
                Some(Unsupported::BadImpulseResponse) => {
                    result = E_NOTIMPL;
                    count_silent(&BAD_IMPULSE_RESPONSE, "impulse response", stream);
                }
                None => {
                    result = E_POINTER;
                    count_silent(&MISSING_INPUT, "missing input buffer", stream);
                }
            }
        }
    } else {
        let nth = MISSING_OUTPUT.hit();
        if should_warn_pow2(nth) {
            let (frames, channels) = (stream.frames, stream.channels);
            tracing::warn!(frames, channels, nth, "audio DSP: command without an output buffer completed with S_OK");
        }
    }
    let status = &mut *stream.status;
    let next = status.submitted.wrapping_add(1);
    // SAFETY: the status block is read by title code on other threads; the
    // release fence ensures output samples are visible before `completed`.
    unsafe {
        std::ptr::write_volatile(&mut status.submitted, next);
        std::ptr::write_volatile(&mut status.result, result);
        fence(Ordering::Release);
        std::ptr::write_volatile(&mut status.completed, next);
    }
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
mod parity;
#[cfg(test)]
mod reference;

#[cfg(test)]
mod tests {
    use super::*;

    fn make_desc(kind: u32, frames: u32, channels: u32, ir: &[f32]) -> StreamDesc {
        StreamDesc {
            kind,
            options: 0,
            frames,
            channels,
            ir_floats: ir.len() as u32,
            ir: if ir.is_empty() {
                std::ptr::null()
            } else {
                ir.as_ptr()
            },
        }
    }

    #[test]
    fn convolution_bin_scale_and_gain_ramp() {
        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("mono 1024 convolution");

        let mut input = vec![0.0f32; BLOCK_SIZE];
        input[0] = 1.0;
        let mut output = vec![0.0f32; BLOCK_SIZE];

        conv.process(&input, &mut output, [0.25, 0.75]);

        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let gain = 0.25 + 0.5 * (i as f32 / BLOCK_SIZE as f32);
            let expected =
                2.0 * (2.0 * std::f32::consts::PI * 4.0 * n / 2048.0).cos() / 2048.0 * gain;
            assert!(
                (sample - expected).abs() < 1e-5,
                "sample {i}: got {sample}, expected {expected}"
            );
        }
    }

    fn lcg_block(seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut block: Vec<f32> = (0..BLOCK_SIZE)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect();
        let alternating: f32 = block.iter().enumerate().map(|(n, v)| if n % 2 == 0 { *v } else { -*v }).sum();
        block[0] -= alternating;
        block
    }

    #[test]
    fn forward_then_inverse_round_trips_at_unity_gain() {
        let plan = fft_plan();
        let input = lcg_block(7);
        let (mut zr, mut zi) = (Box::new([0.0f32; CFFT_SIZE]), Box::new([0.0f32; CFFT_SIZE]));
        let (mut re, mut im) = (Box::new([0.0f32; HALF_BINS]), Box::new([0.0f32; HALF_BINS]));
        forward_real(plan, &input, &mut zr, &mut zi, &mut re, &mut im);
        inverse_real(plan, &re, &im, &mut zr, &mut zi);
        let scale = 1.0 / 2048.0;
        let mut worst = 0.0f32;
        for m in 0..CFFT_SIZE {
            for (n, got) in [(2 * m, zr[m] * scale), (2 * m + 1, zi[m] * scale)] {
                let want = input.get(n).copied().unwrap_or(0.0);
                worst = worst.max((got - want).abs());
            }
        }
        assert!(worst < 1e-4, "round trip error {worst}");
        let energy_in: f32 = input.iter().map(|v| v * v).sum();
        let energy_out: f32 = (0..CFFT_SIZE).map(|m| (zr[m] * scale).powi(2) + (zi[m] * scale).powi(2)).sum();
        assert!((energy_out / energy_in - 1.0).abs() < 1e-4, "gain {}", energy_out / energy_in);
    }

    #[test]
    fn impulse_has_a_flat_spectrum_and_a_unity_inverse() {
        let plan = fft_plan();
        let mut input = vec![0.0f32; BLOCK_SIZE];
        input[3] = 1.0;
        input[4] = 1.0;
        let (mut zr, mut zi) = (Box::new([0.0f32; CFFT_SIZE]), Box::new([0.0f32; CFFT_SIZE]));
        let (mut re, mut im) = (Box::new([0.0f32; HALF_BINS]), Box::new([0.0f32; HALF_BINS]));
        forward_real(plan, &input, &mut zr, &mut zi, &mut re, &mut im);
        let w = 2.0 * std::f64::consts::PI / 2048.0;
        for k in [0usize, 1, 5, 511, 1023] {
            let want_re = (w * 3.0 * k as f64).cos() + (w * 4.0 * k as f64).cos();
            let want_im = -(w * 3.0 * k as f64).sin() - (w * 4.0 * k as f64).sin();
            assert!((re[k] as f64 - want_re).abs() < 1e-4, "re[{k}]");
            assert!((im[k] as f64 - want_im).abs() < 1e-4, "im[{k}]");
        }
        inverse_real(plan, &re, &im, &mut zr, &mut zi);
        assert!((zi[1] / 2048.0 - 1.0).abs() < 1e-5, "sample 3");
        assert!((zr[2] / 2048.0 - 1.0).abs() < 1e-5, "sample 4");
        assert!(zr[1].abs() < 1e-2 && zi[2].abs() < 1e-2, "samples 2 and 5");
    }

    #[test]
    fn convolution_with_a_one_block_delay_passes_the_input_at_unity_gain() {
        let mut ir = vec![0.0f32; FFT_SIZE];
        for b in 0..HALF_BINS {
            ir[2 * b] = if b % 2 == 0 { 1.0 } else { -1.0 };
        }
        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("mono 1024 convolution");
        let input = lcg_block(11);
        let mut output = vec![0.0f32; BLOCK_SIZE];
        conv.process(&input, &mut output, [1.0, 1.0]);
        let worst = input.iter().zip(&output).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst < 1e-4, "unity-gain error {worst}");
    }

    #[test]
    fn ir_sentinel_skips_final_partition() {
        let mut ir = vec![0.0f32; 2 * FFT_SIZE];
        ir[FFT_SIZE] = f32::from_bits(IR_SENTINEL);
        ir[FFT_SIZE + 2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("1 valid partition remains");
        assert_eq!(conv.num_partitions, 1);

        let mut impulse = vec![0.0f32; BLOCK_SIZE];
        impulse[0] = 1.0;
        let zeros = vec![0.0f32; BLOCK_SIZE];
        let mut output = vec![1.0f32; BLOCK_SIZE];

        conv.process(&impulse, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        let mut only_sentinel = vec![0.0f32; FFT_SIZE];
        only_sentinel[0] = f32::from_bits(IR_SENTINEL);
        let empty_desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &only_sentinel);
        assert_eq!(ConvolutionState::from_desc(&empty_desc).err(), Some(Unsupported::BadImpulseResponse));
    }

    #[test]
    fn spectrum_ring_delays_by_partition() {
        let mut ir = vec![0.0f32; 2 * FFT_SIZE];
        ir[FFT_SIZE + 2 * 4] = 1.0;

        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut conv = ConvolutionState::from_desc(&desc).expect("2-partition convolution");

        let mut impulse = vec![0.0f32; BLOCK_SIZE];
        impulse[0] = 1.0;
        let zeros = vec![0.0f32; BLOCK_SIZE];
        let mut output = vec![0.0f32; BLOCK_SIZE];

        conv.process(&impulse, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        for (i, &sample) in output.iter().enumerate() {
            let n = (BLOCK_SIZE + i) as f32;
            let expected = 2.0 * (2.0 * std::f32::consts::PI * 4.0 * n / 2048.0).cos() / 2048.0;
            assert!(
                (sample - expected).abs() < 1e-5,
                "delayed sample {i}: got {sample}, expected {expected}"
            );
        }

        conv.process(&zeros, &mut output, [1.0, 1.0]);
        assert!(output.iter().all(|&s| s.abs() < 1e-6));
    }

    #[test]
    fn unsupported_modes_output_silence_and_complete_with_an_error_result() {
        let before = silent_block_counts();
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        let hr = XDspConnectWithMaximumStreamLimit(
            dsp_mem.as_mut_ptr().cast(),
            dsp_mem.len() as u32,
            1,
            4,
            2,
            &mut dsp,
        );
        assert_eq!(hr, S_OK);
        assert!(!dsp.is_null());

        for (kind, channels) in [(CONVOLUTION, 2), (2, 1)] {
            let desc = make_desc(kind, BLOCK_SIZE as u32, channels, &[]);
            let mut status_ptr = std::ptr::null();
            let mut stream = std::ptr::null_mut();
            assert_eq!(
                XDspActivate(dsp, &desc, &mut status_ptr, &mut stream),
                S_OK
            );
            assert!(!status_ptr.is_null());
            assert!(!stream.is_null());

            let samples = BLOCK_SIZE * channels as usize;
            let input = vec![1.0f32; samples];
            let mut output = vec![1.0f32; samples];
            let cmd = Command {
                gains: [1.0, 1.0],
                input: input.as_ptr(),
                output: output.as_mut_ptr(),
                reserved: 0,
            };
            let mut ticket = 0u32;
            assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
            assert_eq!(ticket, 1);
            assert!(output.iter().all(|&s| s == 0.0));

            // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
            let status = unsafe { &*status_ptr };
            assert_eq!(status.submitted, 1);
            assert_eq!(status.completed, 1);
            assert_eq!(status.result, E_NOTIMPL);

            assert_eq!(XDspDeactivate(stream), S_OK);
        }

        let after = silent_block_counts();
        assert_eq!(after.convolution_shape - before.convolution_shape, 1);
        assert_eq!(after.other_kind - before.other_kind, 1);
        assert_eq!(after.missing_input - before.missing_input, 0);
        for name in ["silent_convolution_shape", "silent_other_kind"] {
            assert!(fault_count(name).is_some_and(|n| n >= 1), "{name} is in the fault snapshot");
        }

        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;
        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut status_ptr = std::ptr::null();
        let mut stream = std::ptr::null_mut();
        assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);
        // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
        let status = unsafe { &*status_ptr };
        let input = vec![1.0f32; BLOCK_SIZE];
        let mut output = vec![1.0f32; BLOCK_SIZE];
        let mut cmd = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        assert_eq!(XDspSubmitCommand(stream, &cmd, std::ptr::null_mut()), S_OK);
        assert_eq!(status.result, S_OK, "a supported block completes cleanly");
        let now = silent_block_counts();
        assert_eq!(
            (now.convolution_shape, now.other_kind, now.missing_input),
            (after.convolution_shape, after.other_kind, after.missing_input)
        );

        cmd.input = std::ptr::null();
        assert_eq!(XDspSubmitCommand(stream, &cmd, std::ptr::null_mut()), S_OK);
        assert_eq!(status.result, E_POINTER);
        assert_eq!(status.completed, 2);
        assert!(output.iter().all(|&s| s == 0.0));
        assert_eq!(silent_block_counts().missing_input - after.missing_input, 1);
        assert_eq!(XDspDeactivate(stream), S_OK);

        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    fn connect(max_streams: u32) -> (Vec<u8>, *mut Dsp) {
        let mut dsp_mem = vec![0u8; 0x1_0000];
        let mut dsp = std::ptr::null_mut();
        let hr = XDspConnectWithMaximumStreamLimit(dsp_mem.as_mut_ptr().cast(), dsp_mem.len() as u32, 1, max_streams, 2, &mut dsp);
        assert_eq!(hr, S_OK);
        (dsp_mem, dsp)
    }

    fn fault_count(name: &str) -> Option<u64> {
        vesuvite_core::faults::snapshot_nonzero()
            .into_iter()
            .find(|row| row.subsystem == "hle.dsp" && row.name == name)
            .map(|row| row.count)
    }

    #[test]
    fn a_missing_or_short_impulse_response_is_its_own_fault() {
        let mono = |ir: &[f32]| make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, ir);
        assert_eq!(ConvolutionState::from_desc(&mono(&[])).err(), Some(Unsupported::BadImpulseResponse));
        let short = vec![0.0f32; FFT_SIZE - 1];
        assert_eq!(ConvolutionState::from_desc(&mono(&short)).err(), Some(Unsupported::BadImpulseResponse));
        let stereo = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 2, &[]);
        assert_eq!(ConvolutionState::from_desc(&stereo).err(), Some(Unsupported::ConvolutionShape));
        let other = make_desc(2, BLOCK_SIZE as u32, 1, &[]);
        assert_eq!(ConvolutionState::from_desc(&other).err(), Some(Unsupported::OtherKind));

        let (_mem, dsp) = connect(4);
        let before = silent_block_counts();
        let desc = mono(&[]);
        let mut status_ptr = std::ptr::null();
        let mut stream = std::ptr::null_mut();
        assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);
        let input = vec![1.0f32; BLOCK_SIZE];
        let mut output = vec![1.0f32; BLOCK_SIZE];
        let cmd = Command { gains: [1.0, 1.0], input: input.as_ptr(), output: output.as_mut_ptr(), reserved: 0 };
        assert_eq!(XDspSubmitCommand(stream, &cmd, std::ptr::null_mut()), S_OK);
        assert!(output.iter().all(|&s| s == 0.0));
        // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
        assert_eq!(unsafe { &*status_ptr }.result, E_NOTIMPL);
        let after = silent_block_counts();
        assert_eq!(after.bad_impulse_response - before.bad_impulse_response, 1);
        assert!(fault_count("bad_impulse_response").is_some_and(|n| n >= 1));
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn a_command_without_an_output_buffer_is_counted() {
        let (_mem, dsp) = connect(4);
        let mut ir = vec![0.0f32; FFT_SIZE];
        ir[2 * 4] = 1.0;
        let desc = make_desc(CONVOLUTION, BLOCK_SIZE as u32, 1, &ir);
        let mut status_ptr = std::ptr::null();
        let mut stream = std::ptr::null_mut();
        assert_eq!(XDspActivate(dsp, &desc, &mut status_ptr, &mut stream), S_OK);
        let input = vec![1.0f32; BLOCK_SIZE];
        let cmd = Command { gains: [1.0, 1.0], input: input.as_ptr(), output: std::ptr::null_mut(), reserved: 0 };
        let before = MISSING_OUTPUT.get();
        let mut ticket = 0u32;
        assert_eq!(XDspSubmitCommand(stream, &cmd, &mut ticket), S_OK);
        assert_eq!(MISSING_OUTPUT.get() - before, 1);
        assert!(fault_count("missing_output").is_some_and(|n| n >= 1));
        // SAFETY: `status_ptr` points to the stream's live status block until deactivation.
        let status = unsafe { &*status_ptr };
        assert_eq!((status.result, status.completed, ticket), (S_OK, 1, 1));
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn activated_shapes_are_deduplicated() {
        let desc = make_desc(0x7e57, 0x800, 1, &[]);
        log_activated_shape(&desc, false);
        log_activated_shape(&desc, false);
        let seen = ACTIVATED_SHAPES.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(seen.iter().filter(|s| **s == [0x7e57, 0, 0x800, 1]).count(), 1);
    }
}
