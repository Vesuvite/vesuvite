use std::cell::UnsafeCell;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

#[repr(align(64))]
struct CachePadded<T>(T);

pub(super) struct SpscRing {
    buf: Box<[UnsafeCell<f32>]>,
    mask: usize,
    write_idx: CachePadded<AtomicU64>,
    read_idx: CachePadded<AtomicU64>,
}

unsafe impl Send for SpscRing {}
unsafe impl Sync for SpscRing {}

impl SpscRing {
    pub(super) fn new(min_capacity: usize) -> Self {
        let cap = min_capacity.max(2).next_power_of_two();
        let mut storage = Vec::with_capacity(cap);
        storage.resize_with(cap, || UnsafeCell::new(0.0));
        Self {
            buf: storage.into_boxed_slice(),
            mask: cap - 1,
            write_idx: CachePadded(AtomicU64::new(0)),
            read_idx: CachePadded(AtomicU64::new(0)),
        }
    }

    pub(super) fn capacity(&self) -> usize {
        self.buf.len()
    }

    pub(super) fn len(&self) -> usize {
        let w = self.write_idx.0.load(Ordering::Acquire);
        let r = self.read_idx.0.load(Ordering::Acquire);
        w.saturating_sub(r).min(self.buf.len() as u64) as usize
    }

    pub(super) fn free(&self) -> usize {
        self.buf.len().saturating_sub(self.len())
    }

    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cfg(test)]
    pub(super) fn is_full(&self) -> bool {
        self.free() == 0
    }

    pub(super) fn push_slice(&self, src: &[f32]) -> usize {
        if src.is_empty() {
            return 0;
        }
        let w = self.write_idx.0.load(Ordering::Relaxed);
        let r = self.read_idx.0.load(Ordering::Acquire);
        let used = w.wrapping_sub(r) as usize;
        let avail = self.buf.len().saturating_sub(used);
        let n = src.len().min(avail);
        if n == 0 {
            return 0;
        }
        let start = (w as usize) & self.mask;
        let first = n.min(self.buf.len() - start);
        let second = n - first;
        let base = self.buf.as_ptr() as *mut f32;
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), base.add(start), first);
            if second > 0 {
                ptr::copy_nonoverlapping(src.as_ptr().add(first), base, second);
            }
        }
        self.write_idx.0.store(w.wrapping_add(n as u64), Ordering::Release);
        n
    }

    pub(super) fn pop_slice(&self, dst: &mut [f32]) -> usize {
        if dst.is_empty() {
            return 0;
        }
        let r = self.read_idx.0.load(Ordering::Relaxed);
        let w = self.write_idx.0.load(Ordering::Acquire);
        let avail = w.wrapping_sub(r) as usize;
        let n = dst.len().min(avail);
        if n == 0 {
            return 0;
        }
        let start = (r as usize) & self.mask;
        let first = n.min(self.buf.len() - start);
        let second = n - first;
        let base = self.buf.as_ptr() as *const f32;
        unsafe {
            ptr::copy_nonoverlapping(base.add(start), dst.as_mut_ptr(), first);
            if second > 0 {
                ptr::copy_nonoverlapping(base, dst.as_mut_ptr().add(first), second);
            }
        }
        self.read_idx.0.store(r.wrapping_add(n as u64), Ordering::Release);
        n
    }

    #[cfg(test)]
    pub(super) fn pop_or_silence(&self, dst: &mut [f32]) -> (usize, usize) {
        let read = self.pop_slice(dst);
        if read < dst.len() {
            dst[read..].fill(0.0);
        }
        (read, dst.len() - read)
    }

    pub(super) fn pop_whole_frames(&self, dst: &mut [f32], channels: usize) -> usize {
        if channels == 0 {
            return 0;
        }
        let avail = self.len();
        let whole_avail = avail - avail % channels;
        let max_dst = dst.len() - dst.len() % channels;
        let want = whole_avail.min(max_dst);
        if want == 0 {
            return 0;
        }
        self.pop_slice(&mut dst[..want])
    }

    #[cfg(test)]
    pub(super) fn clear_consumer(&self) {
        let w = self.write_idx.0.load(Ordering::Acquire);
        self.read_idx.0.store(w, Ordering::Release);
    }
}

pub(super) const EDGE_RAMP_FRAMES: usize = 128;
pub(super) const MAX_EDGE_CHANNELS: usize = 8;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct DrainReport {
    pub(super) read: usize,
    pub(super) silent: usize,
    pub(super) underrun: bool,
}

enum EdgeState {
    Playing,
    FadingIn { pos: usize },
    FadingOut { pos: usize },
    Silent,
}

pub(super) struct EdgeDeclick {
    channels: usize,
    ramp_frames: usize,
    state: EdgeState,
    last: [f32; MAX_EDGE_CHANNELS],
}

impl EdgeDeclick {
    pub(super) fn new(channels: usize, ramp_frames: usize) -> Self {
        Self {
            channels: channels.clamp(1, MAX_EDGE_CHANNELS),
            ramp_frames: ramp_frames.max(1),
            state: EdgeState::Silent,
            last: [0.0; MAX_EDGE_CHANNELS],
        }
    }

    pub(super) fn drain(&mut self, ring: &SpscRing, dst: &mut [f32]) -> DrainReport {
        let ch = self.channels;
        let total = dst.len() - (dst.len() % ch);
        if dst.len() > total {
            dst[total..].fill(0.0);
        }
        let mut off = 0;
        let mut read = 0;
        let mut silent = 0;
        let mut underrun = false;
        while off < total {
            match self.state {
                EdgeState::Playing => {
                    let n = ring.pop_whole_frames(&mut dst[off..total], ch);
                    read += n;
                    off += n;
                    if n > 0 {
                        self.last[..ch].copy_from_slice(&dst[off - ch..off]);
                    }
                    if off < total {
                        self.state = EdgeState::FadingOut { pos: 0 };
                        underrun = true;
                    }
                }
                EdgeState::FadingOut { mut pos } => {
                    let rem_frames = (total - off) / ch;
                    let steps = rem_frames.min(self.ramp_frames - pos);
                    for _ in 0..steps {
                        let gain = (self.ramp_frames - 1 - pos) as f32 / self.ramp_frames as f32;
                        for c in 0..ch {
                            dst[off + c] = self.last[c] * gain;
                        }
                        off += ch;
                        silent += ch;
                        pos += 1;
                    }
                    if pos >= self.ramp_frames {
                        self.last[..ch].fill(0.0);
                        self.state = EdgeState::Silent;
                    } else {
                        self.state = EdgeState::FadingOut { pos };
                    }
                }
                EdgeState::Silent => {
                    if ring.len() >= self.ramp_frames * ch {
                        self.state = EdgeState::FadingIn { pos: 0 };
                    } else {
                        dst[off..total].fill(0.0);
                        silent += total - off;
                        off = total;
                    }
                }
                EdgeState::FadingIn { mut pos } => {
                    let want_frames = ((total - off) / ch).min(self.ramp_frames - pos);
                    let want_samples = want_frames * ch;
                    let n = ring.pop_whole_frames(&mut dst[off..off + want_samples], ch);
                    let popped_frames = n / ch;
                    for _ in 0..popped_frames {
                        let gain = (pos + 1) as f32 / self.ramp_frames as f32;
                        for c in 0..ch {
                            dst[off + c] *= gain;
                        }
                        off += ch;
                        read += ch;
                        pos += 1;
                    }
                    if popped_frames > 0 {
                        self.last[..ch].copy_from_slice(&dst[off - ch..off]);
                    }
                    if n < want_samples {
                        self.state = EdgeState::FadingOut { pos: 0 };
                        underrun = true;
                    } else if pos >= self.ramp_frames {
                        self.state = EdgeState::Playing;
                    } else {
                        self.state = EdgeState::FadingIn { pos };
                    }
                }
            }
        }
        DrainReport {
            read,
            silent,
            underrun,
        }
    }
}

pub(super) struct RingBuf {
    buf: Box<[f32]>,
    mask: usize,
    head: usize,
    tail: usize,
}

impl RingBuf {
    pub(super) fn new(min_capacity: usize) -> Self {
        let cap = min_capacity.max(2).next_power_of_two();
        Self {
            buf: vec![0.0; cap].into_boxed_slice(),
            mask: cap - 1,
            head: 0,
            tail: 0,
        }
    }

    #[cfg(test)]
    pub(super) fn capacity(&self) -> usize {
        self.buf.len()
    }

    pub(super) fn len(&self) -> usize {
        self.tail.wrapping_sub(self.head)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.head == self.tail
    }

    pub(super) fn clear(&mut self) {
        self.head = self.tail;
    }

    pub(super) fn get(&self, offset: usize) -> f32 {
        self.buf[self.head.wrapping_add(offset) & self.mask]
    }

    pub(super) fn drop_front(&mut self, count: usize) {
        let n = count.min(self.len());
        self.head = self.head.wrapping_add(n);
    }

    fn write_unchecked(&mut self, src: &[f32]) {
        if src.is_empty() {
            return;
        }
        let start = self.tail & self.mask;
        let first = src.len().min(self.buf.len() - start);
        let second = src.len() - first;
        self.buf[start..start + first].copy_from_slice(&src[..first]);
        if second > 0 {
            self.buf[..second].copy_from_slice(&src[first..]);
        }
        self.tail = self.tail.wrapping_add(src.len());
    }

    pub(super) fn push_slice_bounded(&mut self, src: &[f32], max_len: usize, align: usize) -> usize {
        let align = align.max(1);
        let cap_limit = max_len.min(self.buf.len());
        let cap_limit = (cap_limit / align) * align;
        if src.is_empty() || cap_limit == 0 {
            return 0;
        }
        let cur_len = self.len();
        let total = cur_len.saturating_add(src.len());
        if total <= cap_limit {
            self.write_unchecked(src);
            return 0;
        }
        let over = (total - cap_limit).div_ceil(align) * align;
        if over >= cur_len {
            let skip = (over - cur_len).min(src.len());
            self.head = self.tail;
            self.write_unchecked(&src[skip..]);
            cur_len + skip
        } else {
            self.head = self.head.wrapping_add(over);
            self.write_unchecked(src);
            over
        }
    }

    pub(super) fn copy_range(&self, start_offset: usize, dst: &mut [f32]) {
        if dst.is_empty() {
            return;
        }
        let start = self.head.wrapping_add(start_offset) & self.mask;
        let first = dst.len().min(self.buf.len() - start);
        let second = dst.len() - first;
        dst[..first].copy_from_slice(&self.buf[start..start + first]);
        if second > 0 {
            dst[first..].copy_from_slice(&self.buf[..second]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn spsc_ring_power_of_two_and_empty_full_partial() {
        let r = SpscRing::new(5);
        assert_eq!(r.capacity(), 8);
        assert!(r.is_empty());
        assert!(!r.is_full());
        assert_eq!(r.free(), 8);

        let mut out = [9.0f32; 4];
        assert_eq!(r.pop_slice(&mut out), 0);
        assert_eq!(r.pop_or_silence(&mut out), (0, 4));
        assert_eq!(out, [0.0; 4]);

        assert_eq!(r.push_slice(&[1.0, 2.0, 3.0, 4.0, 5.0]), 5);
        assert_eq!(r.len(), 5);
        assert_eq!(r.free(), 3);

        assert_eq!(r.push_slice(&[6.0, 7.0, 8.0, 9.0, 10.0]), 3);
        assert!(r.is_full());
        assert_eq!(r.push_slice(&[11.0]), 0);

        let mut part = [0.0f32; 3];
        assert_eq!(r.pop_slice(&mut part), 3);
        assert_eq!(part, [1.0, 2.0, 3.0]);
        assert_eq!(r.len(), 5);

        let mut rest = [9.0f32; 7];
        assert_eq!(r.pop_or_silence(&mut rest), (5, 2));
        assert_eq!(rest, [4.0, 5.0, 6.0, 7.0, 8.0, 0.0, 0.0]);
        assert!(r.is_empty());
    }

    #[test]
    fn spsc_ring_wrap_around_exact_preservation() {
        let r = SpscRing::new(16);
        let mut next_in = 0u32;
        let mut next_out = 0u32;
        for round in 0..64usize {
            let chunk = (round % 11) + 3;
            let src: Vec<f32> = (0..chunk)
                .map(|_| {
                    let v = next_in as f32 * 0.25;
                    next_in += 1;
                    v
                })
                .collect();
            let pushed = r.push_slice(&src);
            assert_eq!(pushed, chunk);

            let mut dst = vec![-1.0f32; chunk];
            let popped = r.pop_slice(&mut dst);
            assert_eq!(popped, chunk);
            for v in dst {
                assert_eq!(v, next_out as f32 * 0.25);
                next_out += 1;
            }
        }
        assert!(r.is_empty());
    }

    #[test]
    fn spsc_ring_clear_consumer_resets_to_empty() {
        let r = SpscRing::new(8);
        assert_eq!(r.push_slice(&[1.0, 2.0, 3.0, 4.0]), 4);
        r.clear_consumer();
        assert!(r.is_empty());
        assert_eq!(r.free(), 8);
        assert_eq!(r.push_slice(&[5.0, 6.0]), 2);
        let mut out = [0.0f32; 2];
        assert_eq!(r.pop_slice(&mut out), 2);
        assert_eq!(out, [5.0, 6.0]);
    }

    #[test]
    fn spsc_ring_concurrent_producer_consumer_integrity() {
        const TOTAL: usize = 200_000;
        let ring = Arc::new(SpscRing::new(256));
        let prod_ring = Arc::clone(&ring);

        let producer = std::thread::spawn(move || {
            let mut sent = 0usize;
            let mut batch = [0.0f32; 37];
            while sent < TOTAL {
                let n = batch.len().min(TOTAL - sent);
                for (i, slot) in batch[..n].iter_mut().enumerate() {
                    *slot = (sent + i) as f32;
                }
                let mut off = 0;
                while off < n {
                    let pushed = prod_ring.push_slice(&batch[off..n]);
                    if pushed == 0 {
                        std::thread::yield_now();
                    } else {
                        off += pushed;
                    }
                }
                sent += n;
            }
        });

        let mut received = 0usize;
        let mut buf = [0.0f32; 53];
        while received < TOTAL {
            let n = buf.len().min(TOTAL - received);
            let got = ring.pop_slice(&mut buf[..n]);
            if got == 0 {
                std::thread::yield_now();
                continue;
            }
            for &sample in &buf[..got] {
                assert_eq!(sample, received as f32, "corrupted sample at {received}");
                received += 1;
            }
        }
        producer.join().expect("producer thread panicked");
        assert!(ring.is_empty());
    }

    #[test]
    fn ring_buf_wrap_around_drop_front_and_copy_range() {
        let mut rb = RingBuf::new(8);
        assert_eq!(rb.capacity(), 8);
        assert_eq!(rb.push_slice_bounded(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 8, 2), 0);
        rb.drop_front(4);
        assert_eq!(rb.len(), 2);
        assert_eq!(rb.get(0), 5.0);
        assert_eq!(rb.get(1), 6.0);

        assert_eq!(rb.push_slice_bounded(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 8, 2), 0);
        assert_eq!(rb.len(), 8);
        let mut out = [0.0f32; 6];
        rb.copy_range(2, &mut out);
        assert_eq!(out, [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    }

    #[test]
    fn ring_buf_bounded_overrun_drops_oldest_aligned() {
        let mut rb = RingBuf::new(6);
        assert_eq!(rb.capacity(), 8);
        assert_eq!(rb.push_slice_bounded(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 6, 2), 0);
        assert_eq!(rb.push_slice_bounded(&[7.0, 8.0, 9.0, 10.0], 6, 2), 4);
        assert_eq!(rb.len(), 6);
        let mut out = [0.0f32; 6];
        rb.copy_range(0, &mut out);
        assert_eq!(out, [5.0, 6.0, 7.0, 8.0, 9.0, 10.0]);

        let huge: Vec<f32> = (1..=12).map(|v| v as f32).collect();
        assert_eq!(rb.push_slice_bounded(&huge, 6, 2), 12);
        assert_eq!(rb.len(), 6);
        rb.copy_range(0, &mut out);
        assert_eq!(out, [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    }

    fn dc_frames(levels: &[f32], frames: usize) -> Vec<f32> {
        (0..frames).flat_map(|_| levels.iter().copied()).collect()
    }

    fn max_channel_steps(stream: &[f32], ch: usize) -> Vec<f32> {
        let mut prev = vec![0.0f32; ch];
        let mut max = vec![0.0f32; ch];
        for frame in stream.chunks_exact(ch) {
            for c in 0..ch {
                max[c] = max[c].max((frame[c] - prev[c]).abs());
                prev[c] = frame[c];
            }
        }
        max
    }

    #[test]
    fn pop_whole_frames_never_splits_a_frame() {
        let r = SpscRing::new(16);
        assert_eq!(r.push_slice(&[1.0, 2.0, 3.0, 4.0, 5.0]), 5);

        let mut out = [9.0f32; 8];
        assert_eq!(r.pop_whole_frames(&mut out, 2), 4);
        assert_eq!(&out[..4], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(&out[4..], &[9.0; 4]);
        assert_eq!(r.len(), 1);

        assert_eq!(r.pop_whole_frames(&mut out, 2), 0);
        assert_eq!(r.len(), 1);

        assert_eq!(r.push_slice(&[6.0, 7.0, 8.0, 9.0]), 4);
        let mut odd = [0.0f32; 5];
        assert_eq!(r.pop_whole_frames(&mut odd, 2), 4);
        assert_eq!(&odd[..4], &[5.0, 6.0, 7.0, 8.0]);
        assert_eq!(r.len(), 1);

        assert_eq!(r.pop_whole_frames(&mut out, 0), 0);
        assert_eq!(r.len(), 1);
    }

    #[test]
    fn edge_declick_passes_through_bit_exact_after_fade_in() {
        const R: usize = 8;
        let ring = SpscRing::new(256);
        let mut edge = EdgeDeclick::new(2, R);
        let src: Vec<f32> = (0..64 * 2).map(|i| 0.3 + (i as f32) * 0.00123).collect();
        assert_eq!(ring.push_slice(&src), src.len());

        let mut out = vec![0.0f32; src.len()];
        let report = edge.drain(&ring, &mut out);
        assert_eq!(report.read, src.len());
        assert_eq!(report.silent, 0);
        assert!(!report.underrun);
        assert_eq!(&out[R * 2..], &src[R * 2..]);

        let more: Vec<f32> = (0..16 * 2).map(|i| 0.1 + (i as f32) * 0.01).collect();
        assert_eq!(ring.push_slice(&more), more.len());
        let mut out2 = vec![0.0f32; more.len()];
        let report = edge.drain(&ring, &mut out2);
        assert_eq!(report.read, more.len());
        assert_eq!(out2, more);
    }

    #[test]
    fn edge_declick_first_fade_in_frame_is_input_over_ramp() {
        const R: usize = 8;
        let ring = SpscRing::new(64);
        let mut edge = EdgeDeclick::new(2, R);
        let src = dc_frames(&[0.5, -0.25], R + 4);
        ring.push_slice(&src);

        let mut out = vec![0.0f32; src.len()];
        edge.drain(&ring, &mut out);
        assert_eq!(out[0], 0.5 / R as f32);
        assert_eq!(out[1], -0.25 / R as f32);
        assert_eq!(out[(R - 1) * 2], 0.5);
    }

    #[test]
    fn edge_declick_underrun_decays_monotonically_to_exact_zero() {
        const R: usize = 16;
        let ring = SpscRing::new(256);
        let mut edge = EdgeDeclick::new(1, R);
        ring.push_slice(&dc_frames(&[0.8], 64));

        let mut stream = vec![0.0f32; 64];
        let first = edge.drain(&ring, &mut stream);
        assert!(!first.underrun);

        let mut tail = vec![9.0f32; 3 * R];
        let report = edge.drain(&ring, &mut tail);
        assert!(report.underrun);
        assert_eq!(report.read, 0);
        assert_eq!(report.silent, tail.len());
        for pair in tail[..R].windows(2) {
            assert!(pair[1] <= pair[0]);
        }
        assert_eq!(tail[R - 1], 0.0);
        assert!(tail[R..].iter().all(|&v| v == 0.0));

        let again = edge.drain(&ring, &mut vec![0.0f32; R]);
        assert!(!again.underrun);

        stream.extend_from_slice(&tail);
        let step = max_channel_steps(&stream, 1)[0];
        assert!(step <= 0.8 / R as f32 + 1e-6, "step {step}");
    }

    #[test]
    fn edge_declick_short_partial_stays_within_step_bound() {
        const R: usize = 16;
        let bound = 0.8 / R as f32 + 1e-6;

        let ring = SpscRing::new(256);
        let mut edge = EdgeDeclick::new(1, R);
        ring.push_slice(&dc_frames(&[0.8], R));
        let mut stream = vec![0.0f32; 4];
        edge.drain(&ring, &mut stream);
        let mut sink = [0.0f32; 6];
        assert_eq!(ring.pop_slice(&mut sink), 6);
        let mut rest = vec![0.0f32; 40];
        let report = edge.drain(&ring, &mut rest);
        assert!(report.underrun);
        assert_eq!(report.read, R - 4 - 6);
        stream.extend_from_slice(&rest);
        assert!(max_channel_steps(&stream, 1)[0] <= bound);
        assert_eq!(*stream.last().unwrap(), 0.0);

        let ring = SpscRing::new(256);
        let mut edge = EdgeDeclick::new(1, R);
        ring.push_slice(&dc_frames(&[0.8], 3 * R));
        let mut stream = vec![0.0f32; 3 * R - 10];
        edge.drain(&ring, &mut stream);
        assert_eq!(ring.len(), 10);
        let mut rest = vec![0.0f32; 40];
        let report = edge.drain(&ring, &mut rest);
        assert!(report.underrun);
        assert_eq!(report.read, 10);
        stream.extend_from_slice(&rest);
        assert!(max_channel_steps(&stream, 1)[0] <= bound);
        assert_eq!(*stream.last().unwrap(), 0.0);
    }

    #[test]
    fn edge_declick_six_channels_respect_per_channel_step_bound() {
        const R: usize = 16;
        const CH: usize = 6;
        let levels = [0.2f32, 0.35, 0.5, 0.65, 0.8, -0.7];
        let ring = SpscRing::new(1024);
        let mut edge = EdgeDeclick::new(CH, R);
        ring.push_slice(&dc_frames(&levels, 64));

        let mut stream = vec![0.0f32; 64 * CH];
        edge.drain(&ring, &mut stream);
        let mut tail = vec![0.0f32; 40 * CH];
        let report = edge.drain(&ring, &mut tail);
        assert!(report.underrun);
        stream.extend_from_slice(&tail);

        let steps = max_channel_steps(&stream, CH);
        for c in 0..CH {
            let bound = levels[c].abs() / R as f32 + 1e-6;
            assert!(steps[c] <= bound, "channel {c} step {} > {bound}", steps[c]);
        }
        assert!(stream[stream.len() - CH..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn edge_declick_silent_needs_a_full_ramp_of_frames() {
        const R: usize = 16;
        let ring = SpscRing::new(256);
        let mut edge = EdgeDeclick::new(2, R);
        ring.push_slice(&dc_frames(&[0.6, 0.6], R - 1));

        let mut out = vec![9.0f32; 2 * R * 2];
        let report = edge.drain(&ring, &mut out);
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(report.read, 0);
        assert_eq!(report.silent, out.len());
        assert!(!report.underrun);
        assert_eq!(ring.len(), (R - 1) * 2);

        ring.push_slice(&[0.6, 0.6]);
        let mut out = vec![0.0f32; 2 * R];
        let report = edge.drain(&ring, &mut out);
        assert_eq!(report.read, 2 * R);
        assert_eq!(out[0], 0.6 / R as f32);
    }

    #[test]
    fn edge_declick_conserves_samples_across_cycles() {
        const R: usize = 8;
        const CH: usize = 2;
        let ring = SpscRing::new(512);
        let mut edge = EdgeDeclick::new(CH, R);
        let mut pushed = 0usize;
        let mut popped = 0usize;
        for cycle in 0..200usize {
            let push_frames = (cycle * 7) % 23;
            let src = dc_frames(&[0.5, -0.5], push_frames);
            pushed += ring.push_slice(&src);

            let drain_len = ((cycle * 5) % 19 + 3) * CH + (cycle % 2);
            let mut out = vec![9.0f32; drain_len];
            let report = edge.drain(&ring, &mut out);
            assert_eq!(report.read % CH, 0);
            assert_eq!(report.read + report.silent, drain_len - (drain_len % CH));
            if drain_len % CH == 1 {
                assert_eq!(out[drain_len - 1], 0.0);
            }
            popped += report.read;
            assert_eq!(popped + ring.len(), pushed);
        }
        assert!(popped > 0);
    }
}
