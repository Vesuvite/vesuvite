//! What `VSV_FRAMEGEN_PROOF` asks to see: a picture of the title's, the generated one behind it and the title's next, and the title's motion vectors beside the ones its camera gives.
//! `VSV_FRAMEGEN_PROOF=<folder>`, `_AT=<which generated picture first>`, `_EVERY=<seconds>`. The title's thread only records copies and sends them; a thread of its own waits for the card and writes the files.

use std::path::{Path, PathBuf};

use vesuvite_gpu_abi::{
    BarrierAccess, BarrierSync, Box3d, BufferBarrier, BufferId, CmdListHandle, DxgiFormat, FenceHandle, FrameGenMatrices, GlobalBarrier, HostBackend, ImageId, MemoryKind,
    MemoryPool, PlacedSubresourceFootprint, QueueKind, SubresourceFootprint, TextureCopyLocation,
};

use super::*;

const FOLDER: &str = "VSV_FRAMEGEN_PROOF";
const AT: &str = "VSV_FRAMEGEN_PROOF_AT";
const AGAIN: &str = "VSV_FRAMEGEN_PROOF_EVERY";
/// Times in one run.
const MOST: u32 = 5;
/// Bytes from one texel read back to the next.
const APART: u64 = 512;
const POINTS: usize = 9;
/// Seconds the writer waits for the card.
const PATIENCE: u32 = 30;

#[derive(Clone, Debug, PartialEq)]
struct Asked {
    folder: PathBuf,
    first: u64,
    every: Option<Duration>,
}

impl Asked {
    fn read(var: impl Fn(&str) -> Option<String>) -> Result<Option<Self>, String> {
        let number = |name: &str, unset: u64| match var(name) {
            Some(said) => said.trim().parse::<u64>().map_err(|e| format!("{name}={said}: {e}")),
            None => Ok(unset),
        };
        let (first, every) = (number(AT, 300)?, number(AGAIN, 20)?);
        let Some(folder) = var(FOLDER).filter(|v| !v.is_empty()) else {
            return if var(AT).or(var(AGAIN)).is_some() { Err(format!("{AT} and {AGAIN} do nothing without {FOLDER}=<folder>")) } else { Ok(None) };
        };
        if first < 2 {
            return Err(format!("{AT}={first}: the first generated picture has no frame ahead of it that was looked at; 2 or more"));
        }
        Ok(Some(Self { folder: folder.into(), first, every: (every != 0).then(|| Duration::from_secs(every)) }))
    }
}

/// A frame the generator has seen, its list sent already.
pub(super) struct Seen<'a> {
    /// Its number in the log.
    pub(super) frame: u64,
    /// Which generated picture it brought, or `None` for a frame that starts anew.
    pub(super) nth: Option<u64>,
    pub(super) pictures: &'a Arc<Pictures>,
    pub(super) size: [u32; 2],
    pub(super) format: DxgiFormat,
    pub(super) inputs: &'a Inputs,
    pub(super) matrices: &'a FrameGenMatrices,
}

pub(super) struct Watch {
    folder: PathBuf,
    first: u64,
    every: Option<Duration>,
    /// Begun, also those that failed.
    times: u32,
    /// Not before.
    next: Option<Instant>,
    /// The title's picture that may be the one ahead of the next generated one.
    before: Option<(u64, Arc<Copied>)>,
}

impl Watch {
    pub(super) fn asked() -> Option<Self> {
        let made = Asked::read(|name| std::env::var_os(name).map(|v| v.to_string_lossy().into_owned())).and_then(|asked| {
            let Some(asked) = asked else { return Ok(None) };
            let seconds = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?.as_secs();
            let folder = asked.folder.join(format!("run-{seconds}"));
            vesuvite_core::ensure_outside_repo(&folder).map_err(|e| e.to_string())?;
            std::fs::create_dir_all(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
            Ok(Some(Self::new(folder, asked.first, asked.every)))
        });
        match made {
            Ok(watch) => {
                if let Some(watch) = &watch {
                    tracing::warn!(folder = %watch.folder.display(), first = watch.first, every = ?watch.every, "frame generation: proof: generated pictures are saved with the title's on both sides");
                }
                watch
            }
            Err(why) => {
                tracing::error!("frame generation: proof: NOTHING is saved: {why}");
                None
            }
        }
    }

    fn new(folder: PathBuf, first: u64, every: Option<Duration>) -> Self {
        Self { folder, first, every, times: 0, next: None, before: None }
    }

    fn due(&self, nth: u64, now: Instant) -> bool {
        let times = if self.every.is_some() { MOST } else { 1 };
        self.times < times && nth + 1 >= self.first && self.next.is_none_or(|next| now >= next)
    }

    /// To be called for every frame the generator has seen, in order.
    pub(super) fn look(&mut self, host: &Host, seen: &Seen) {
        let now = Instant::now();
        let ahead = self.before.take();
        let Some(nth) = seen.nth else {
            if let Some((frame, _)) = ahead {
                tracing::info!(frame, "frame generation: proof: no picture was generated behind this one; tried again");
            }
            return;
        };
        let taken = match ahead {
            None if !self.due(nth, now) => return,
            None => match copied(host, seen, &[seen.pictures.kept], false) {
                Ok(copy) => {
                    self.before = Some((seen.frame, copy));
                    return;
                }
                Err(why) => Err(why),
            },
            Some((before, copy)) => {
                let facts = Facts::of(seen, nth, [before, seen.frame]);
                copied(host, seen, &[seen.pictures.generated, seen.pictures.kept], facts.unread.is_none()).and_then(|after| {
                    let three = Three { stem: format!("triple-{}", self.times + 1), folder: self.folder.clone(), facts, copies: [copy, after] };
                    std::thread::Builder::new().name("framegen proof".into()).spawn(move || three.write()).map(drop).map_err(|e| format!("no thread to write them: {e}"))
                })
            }
        };
        // A failure is one of the times too: it must not come back with every frame.
        self.times += 1;
        self.next = self.every.map(|every| now + every);
        if let Err(why) = taken {
            tracing::error!(frame = seen.frame, "frame generation: proof: pictures were not saved: {why}");
        }
    }
}

/// Pictures of one frame on their way to the processor.
struct Copied {
    list: CmdListHandle,
    /// 1 when the list is through.
    fence: FenceHandle,
    buffer: BufferId,
    each: SubresourceFootprint,
    /// Bytes from one picture to the next.
    stride: u64,
    pictures: usize,
    points: bool,
}

/// By the last of its two holders: the writer, and `crate::frame::retire`, which lets go when the card is through.
impl Drop for Copied {
    fn drop(&mut self) {
        if let Some(backend) = crate::backend::backend() {
            backend.destroy_cmd_list(self.list);
            backend.destroy_fence(self.fence);
            backend.destroy_buffer(self.buffer);
        }
    }
}

impl Copied {
    fn new(backend: &dyn HostBackend, size: [u32; 2], format: DxgiFormat, pictures: usize, points: bool) -> Result<Self, String> {
        let bytes = crate::capture::format_bpp(format).ok_or_else(|| format!("format {} is not read here", format.0))?;
        let each = SubresourceFootprint { format, width: size[0], height: size[1], depth: 1, row_pitch: (size[0] * bytes).next_multiple_of(256) };
        let stride = (u64::from(each.row_pitch) * u64::from(size[1])).next_multiple_of(APART);
        let buffer = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::Diagnostics, Self::bytes(stride, pictures, points), false, false).map_err(|e| format!("no buffer: {e}"))?;
        let list = backend.create_cmd_list(QueueKind::Graphics, false).inspect_err(|_| backend.destroy_buffer(buffer)).map_err(|e| format!("no list: {e}"))?;
        let fence = backend.create_fence(0).inspect_err(|_| {
            backend.destroy_cmd_list(list);
            backend.destroy_buffer(buffer);
        });
        Ok(Self { list, fence: fence.map_err(|e| format!("no fence: {e}"))?, buffer, each, stride, pictures, points })
    }

    fn bytes(stride: u64, pictures: usize, points: bool) -> u64 {
        stride * pictures as u64 + if points { 2 * POINTS as u64 * APART } else { 0 }
    }

    fn record(&self, backend: &dyn HostBackend, from: &[ImageId], inputs: &Inputs) {
        let list = self.list;
        let order = |sync: [BarrierSync; 2], access: [BarrierAccess; 2]| GlobalBarrier { sync: sync.map(|s| s.0), access: access.map(|a| a.0) };
        backend.cmd_barrier(list, &[order([BarrierSync::ALL, BarrierSync::COPY], [BarrierAccess::COMMON, BarrierAccess::COPY_SOURCE])], &[], &[]);
        let copy = |image, offset, footprint, part| {
            let to = TextureCopyLocation::PlacedFootprint { buffer: self.buffer, footprint: PlacedSubresourceFootprint { offset, footprint } };
            backend.cmd_copy_texture_region_host(list, &to, [0; 3], &TextureCopyLocation::SubresourceIndex { image, subresource: 0 }, part);
        };
        from.iter().enumerate().for_each(|(i, &image)| copy(image, i as u64 * self.stride, self.each, None));
        if self.points {
            let sources = [(inputs.copies.depth, R32, inputs.render), (inputs.copies.vectors, RG16F, inputs.vectors_size)];
            for (s, (image, format, size)) in sources.into_iter().enumerate() {
                for (i, [x, y]) in texels(size).into_iter().enumerate() {
                    let one = SubresourceFootprint { format, width: 1, height: 1, depth: 1, row_pitch: 256 };
                    let part = Box3d { left: x, top: y, front: 0, right: x + 1, bottom: y + 1, back: 1 };
                    copy(image, self.stride * self.pictures as u64 + (s * POINTS + i) as u64 * APART, one, Some(part));
                }
            }
        }
        let sync = [BarrierSync::COPY.0, BarrierSync::HOST.0];
        let access = [BarrierAccess::COPY_DEST.0, BarrierAccess::HOST_READ.0];
        let read = BufferBarrier { sync, access, buffer: self.buffer, offset: 0, size: Self::bytes(self.stride, self.pictures, self.points) };
        // The generator or the title's next copy writes them again.
        backend.cmd_barrier(list, &[order([BarrierSync::COPY, BarrierSync::ALL], [BarrierAccess::COPY_SOURCE, BarrierAccess::COMMON])], &[], &[read]);
    }

    /// Waits for the card, on the writer's thread, and takes the bytes out.
    fn read(&self) -> Result<Vec<u8>, String> {
        let backend = crate::backend::backend().ok_or("no backend")?;
        let mut through = false;
        for _ in 0..PATIENCE {
            through = backend.fence_wait_cpu(self.fence, 1, 1_000_000_000).map_err(|e| format!("the wait for the card: {e}"))?;
            if through {
                break;
            }
        }
        if !through {
            return Err(format!("the card was not through with the copy within {PATIENCE} s"));
        }
        let from = backend.buffer_mapped_ptr(self.buffer).ok_or("the buffer is not mapped")?;
        // SAFETY: the buffer was made with this many bytes, and the list that wrote them is through.
        Ok(unsafe { std::slice::from_raw_parts(from, Self::bytes(self.stride, self.pictures, self.points) as usize) }.to_vec())
    }

    fn png(&self, bytes: &[u8], picture: usize) -> Result<Vec<u8>, String> {
        let from = self.stride as usize * picture;
        let rows = &bytes[from..from + self.each.row_pitch as usize * self.each.height as usize];
        crate::capture::rows_to_png(&self.each, rows).ok_or_else(|| format!("format {} is not read here", self.each.format.0))
    }
}

/// Copies `from`, and with `points` single texels of the frame's inputs, behind all that was sent. Nothing is waited for.
fn copied(host: &Host, seen: &Seen, from: &[ImageId], points: bool) -> Result<Arc<Copied>, String> {
    let backend = host.backend();
    let made = Arc::new(Copied::new(backend, seen.size, seen.format, from.len(), points)?);
    let list = made.list;
    let mut why = None;
    let sent = host.submit_frame_generation(list, (made.fence, 1), |_| {
        let opened = backend.open_cmd_list(list).map_err(|e| format!("the list did not open: {e}"));
        let closed = opened.and_then(|()| {
            made.record(backend, from, seen.inputs);
            backend.close_cmd_list(list).map_err(|e| format!("the list did not close: {e}"))
        });
        why = closed
            .and_then(|()| match backend.cmd_fault(list) {
                Some(fault) => {
                    backend.discard_cmd_list(list);
                    Err(format!("a recording call was refused: {fault:?}"))
                }
                None => Ok(()),
            })
            .err();
        why.is_none()
    });
    if let Some(why) = why {
        return Err(why);
    }
    let uses = (made.clone(), seen.pictures.clone(), seen.inputs.copies.clone());
    if matches!(sent, Err(vesuvite_gpu_abi::BackendError::DeviceLost(_))) {
        // The card may have the list, and no line of the host's will ever tell when it is through.
        kept::for_good("the proof's read-back", uses);
    } else {
        crate::frame::retire(uses);
    }
    sent.map(|_| made).map_err(|e| format!("the list was not sent: {e}"))
}

const R32: DxgiFormat = DxgiFormat(39);
const RG16F: DxgiFormat = DxgiFormat(34);

/// The middle of each ninth of a picture of `size`.
fn texels(size: [u32; 2]) -> [[u32; 2]; POINTS] {
    let part = |i: usize, of: u32| of * [1, 3, 5][i] / 6;
    std::array::from_fn(|i| [part(i % 3, size[0]), part(i / 3, size[1])])
}

/// The title's depth, and its vector as stored, at one place.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Point {
    depth: f32,
    vector: [f32; 2],
}

fn points(bytes: &[u8]) -> [Point; POINTS] {
    let word = |i: usize| <[u8; 4]>::try_from(&bytes[i * APART as usize..][..4]).expect("four bytes");
    std::array::from_fn(|i| {
        let [a, b, c, d] = word(POINTS + i);
        Point { depth: f32::from_le_bytes(word(i)), vector: [[a, b], [c, d]].map(|h| crate::primitive::half_to_f32(u16::from_le_bytes(h))) }
    })
}

/// What is known of the generated picture when its list is sent.
#[derive(Clone, Debug)]
struct Facts {
    /// The title's frames on both sides.
    real: [u64; 2],
    nth: u64,
    size: [u32; 2],
    format: DxgiFormat,
    render: [u32; 2],
    vectors_size: [u32; 2],
    scale: [f32; 2],
    jitter: [f32; 2],
    vectors_jittered: bool,
    depth_inverted: bool,
    reset: bool,
    matrices: FrameGenMatrices,
    counts: Counts,
    /// Why the points are not read.
    unread: Option<String>,
}

impl Facts {
    fn of(seen: &Seen, nth: u64, real: [u64; 2]) -> Self {
        let inputs = seen.inputs;
        let [depth, vectors] = inputs.copies.made_for.map(|d| d.format.0);
        let read = matches!(depth, 19 | 20 | 39 | 40) && matches!(vectors, 33 | 34);
        let inside = inputs.copies.made_for.iter().zip([inputs.render, inputs.vectors_size]).all(|(d, [w, h])| w != 0 && h != 0 && d.width >= u64::from(w) && d.height >= h);
        Self {
            real,
            nth,
            size: seen.size,
            format: seen.format,
            render: inputs.render,
            vectors_size: inputs.vectors_size,
            scale: scale_told(inputs),
            jitter: inputs.jitter,
            vectors_jittered: inputs.vectors_jittered,
            depth_inverted: inputs.depth_inverted,
            reset: inputs.reset,
            matrices: *seen.matrices,
            counts: counts(),
            unread: if !read {
                Some(format!("depth of format {depth} and vectors of format {vectors} are not read here"))
            } else {
                (!inside).then(|| format!("the frame names more than its pictures hold: rendered {:?}, vectors {:?}", inputs.render, inputs.vectors_size))
            },
        }
    }

    /// The text beside the pictures.
    fn text(&self, read: Result<[Point; POINTS], String>) -> String {
        let ([before, after], [w, h], c) = (self.real, self.size, &self.counts);
        let mut lines = vec![
            format!("pictures: 1 is the title's frame {before}, 2 was generated between {before} and {after}, 3 is the title's frame {after}"),
            format!("generated picture number {} of the run", self.nth),
            format!("size {w}x{h}, format {}; vesuvite's own panels are not in the pictures", self.format.0),
            format!("rendered {}x{}, vectors {}x{}, vectors_scale {} {}, vectors jittered {}, depth inverted {}", self.render[0], self.render[1], self.vectors_size[0], self.vectors_size[1], self.scale[0], self.scale[1], self.vectors_jittered, self.depth_inverted),
            format!("jitter {} {}, reset {}", self.jitter[0], self.jitter[1], self.reset),
            format!(
                "since the start: title frames {}, generations submitted {}, accepted by the driver {} real and {} generated (this frame not yet), features made {}, frames without a generated picture {}",
                c.real, c.made, c.real_accepted, c.generated_accepted, c.features, c.refused.iter().sum::<u64>()
            ),
            "motion in pixels of the output, from this frame back to the one before, x to the right and y down:".to_owned(),
        ];
        match read {
            Ok(points) => lines.extend(self.compared(&points)),
            Err(why) => lines.push(format!("points: not read: {why}")),
        }
        lines.join("\n") + "\n"
    }

    /// A line for each point, and one over all.
    fn compared(&self, points: &[Point; POINTS]) -> Vec<String> {
        let mut near = 0;
        let mut lines = Vec::new();
        for (i, (texel, point)) in texels(self.render).into_iter().zip(points).enumerate() {
            let at: [f64; 2] = std::array::from_fn(|a| (f64::from(texel[a]) + 0.5) / f64::from(self.render[a]) * f64::from(self.size[a]));
            let title: [f64; 2] = std::array::from_fn(|a| f64::from(point.vector[a]) * f64::from(self.scale[a]) * f64::from(self.size[a]) / f64::from(self.vectors_size[a]));
            let head = format!("point {} at {:.0} {:.0} depth {:.6} title {:.2} {:.2}", i + 1, at[0], at[1], point.depth, title[0], title[1]);
            lines.push(match vector_of_camera(&self.matrices, at, point.depth, self.size) {
                Some(camera) => {
                    let off = [title[0] - camera[0], title[1] - camera[1]];
                    let apart = off[0].hypot(off[1]);
                    near += usize::from(apart <= 1.0);
                    format!("{head} camera {:.2} {:.2} difference {:.2} {:.2} apart {apart:.2}", camera[0], camera[1], off[0], off[1])
                }
                None => format!("{head} camera none (behind it)"),
            });
        }
        lines.push(format!("points within 1 pixel: {near} of {POINTS}; a thing that moves by itself may be apart"));
        lines
    }
}

/// All of one time, for the thread that writes it.
struct Three {
    stem: String,
    folder: PathBuf,
    facts: Facts,
    /// Of the frame before, and of the one with the generated picture.
    copies: [Arc<Copied>; 2],
}

/// In one step, so that a file with its name is a whole one.
fn save(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let part = path.with_extension("part");
    std::fs::write(&part, bytes).and_then(|()| std::fs::rename(&part, path)).map_err(|e| format!("{}: {e}", path.display()))
}

impl Three {
    fn write(self) {
        match self.files() {
            Ok(()) => tracing::info!(folder = %self.folder.display(), "frame generation: proof: {} saved, title frames {:?}", self.stem, self.facts.real),
            Err(why) => tracing::error!(folder = %self.folder.display(), "frame generation: proof: {} is NOT whole: {why}", self.stem),
        }
    }

    /// The text comes last: with it the three are whole.
    fn files(&self) -> Result<(), String> {
        let ([before, after], [first, second]) = (self.facts.real, &self.copies);
        let bytes = [first.read()?, second.read()?];
        let pictures = [
            (first, &bytes[0], 0, format!("1-real-{before}")),
            (second, &bytes[1], 0, format!("2-generated-between-{before}-and-{after}")),
            (second, &bytes[1], 1, format!("3-real-{after}")),
        ];
        for (of, bytes, picture, name) in pictures {
            save(&self.folder.join(format!("{}-{name}.png", self.stem)), &of.png(bytes, picture)?)?;
        }
        let read = match &self.facts.unread {
            Some(why) => Err(why.clone()),
            None => Ok(points(&bytes[1][second.stride as usize * second.pictures..])),
        };
        save(&self.folder.join(format!("{}.txt", self.stem)), self.facts.text(read).as_bytes())
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::read_for_test;

#[cfg(all(test, target_os = "linux"))]
mod on_card_tests;
