//! AMD FSR 3.1.4 upscaling, as Vulkan compute: a context and the recording of its frames.
//!
//! **Order of locks**: the list's slot, then the context's history ([`Fsr3Context::record`] takes it inside [`CmdManager::with_guest`]), then rings and `ResourceStore`. [`Guest::never_ran`] comes under the lock of any slot and only sets a mark.
//!
//! **End of a context**: its pictures and buffer go with its last `Arc`. The table behind the handle has one, each recording has one until it is reopened, discarded or destroyed, and each flight until its fence is reached. None of them lets go under a slot's lock: a recording's keep is moved out of the slot first, or a flight has a share of it; [`Fsr3Context::record`] only borrows its caller's.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::{BackendError, BackendResult, CmdListHandle, DeviceCapabilities, QueueKind, UpscalerCreateDesc, UpscalerEvalDesc};

use crate::cmd::CmdManager;
use crate::cmd::guest::{Guest, Scope};
use crate::device::VkDevice;
use crate::prof::BarrierSite;
use crate::resource::{ImageBacking, ResourceStore, UnknownBacking, claim_first_uses};
use crate::shaders::as_bytes;
use crate::shaders::fsr3::{Module, Place, RCAS_AT, SPD_AT};
use pictures::Pictures;
use plan::{ClearValue, Frame, History, Pass, Picture, Refused, Replaced};
use views::{Formats, Given, Use};

mod pictures;
pub(super) mod plan;
mod views;

pub(super) const VERSION: &str = "3.1.4";

static NOT_MADE: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.fsr", "context_refused").what("FSR contexts that could not be made");
static REFUSED: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.fsr", "frame_refused").what("FSR dispatches refused before anything was recorded; the next one is a reset");
static CAMERA: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.fsr", "camera").what("FSR frames whose camera could not be used: another in its place, and a reset");
static JITTER: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.fsr", "jitter").what("FSR frames whose jitter was not finite: 0 in its place, and a reset");
static PRE_EXPOSURE: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.fsr", "pre_exposure").what("FSR frames whose pre-exposure could not be used: 1 in its place, and a reset");
static FRAME_TIME: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.fsr", "frame_time").what("FSR frames whose time was not finite: 0 in its place");
static UNKNOWN_BACKING: FaultCounter = FaultCounter::new(FaultKind::Count, "vk.fsr", "unknown_backing").what("FSR overlap checks skipped because a picture's memory backing is unknown");
static WARNED_UNKNOWN: [AtomicBool; UnknownBacking::COUNT] = [const { AtomicBool::new(false) }; UnknownBacking::COUNT];

fn note_unknown_backing(what: &'static str, kind: UnknownBacking) {
    let nth = UNKNOWN_BACKING.hit();
    if !WARNED_UNKNOWN[kind as usize].swap(true, Ordering::AcqRel) {
        tracing::warn!(target: "vesuvite_gpu_vk::upscale", nth, kind = kind.label(), what, "vk.fsr.unknown_backing: cannot check memory overlap for {what} ({} picture has no recorded backing); accepting without guessing (said once)", kind.label());
    }
}

fn tell(counter: &'static FaultCounter, why: std::fmt::Arguments<'_>) {
    let nth = counter.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(target: "vesuvite_gpu_vk::upscale", nth, "vk.fsr.{}: {why} (said at each count that doubles)", counter.name());
    }
}

/// Why there is no FSR on this card or in this run. Compiles nothing and asks NGX nothing.
pub(super) fn missing(caps: &DeviceCapabilities, switched_off: bool) -> Option<&'static str> {
    if switched_off {
        Some("disabled via VSV_UPSCALER=off")
    } else if !caps.storage_image_extended_formats {
        Some("FSR needs shaderStorageImageExtendedFormats, which this card's driver lacks")
    } else if !caps.storage_image_write_without_format {
        Some("FSR needs shaderStorageImageWriteWithoutFormat, which this card's driver lacks")
    } else {
        None
    }
}

struct State {
    history: History,
    formats: Formats,
}

pub(super) struct Fsr3Context {
    device: Arc<VkDevice>,
    resources: Arc<ResourceStore>,
    create: UpscalerCreateDesc,
    pictures: Pictures,
    state: Mutex<State>,
    /// A frame was refused, or a recording never ran: the next frame is a reset.
    missed: AtomicBool,
}

impl Guest for Fsr3Context {
    fn never_ran(&self) {
        self.missed.store(true, Ordering::Release);
    }
}

impl Fsr3Context {
    /// Makes FSR's programs too, where this is the first context. Records nothing.
    pub(super) fn new(device: &Arc<VkDevice>, resources: &Arc<ResourceStore>, cmd: &CmdManager, create: &UpscalerCreateDesc) -> BackendResult<Arc<Self>> {
        Self::make(device, resources, cmd, create).inspect_err(|e| tell(&NOT_MADE, format_args!("{create:?}: {e}")))
    }

    fn make(device: &Arc<VkDevice>, resources: &Arc<ResourceStore>, cmd: &CmdManager, create: &UpscalerCreateDesc) -> BackendResult<Arc<Self>> {
        let _alive = device.try_live_read().ok_or_else(|| BackendError::DeviceLost("FSR's context: device shut down".into()))?;
        let unfit = |e: Refused| BackendError::Unsupported(e.to_string());
        if let Some(why) = missing(&device.caps, super::switched_off()) {
            return Err(BackendError::Unsupported(why.into()));
        }
        plan::check_context(create).map_err(unfit)?;
        let (render, output) = ([create.render_width, create.render_height], [create.output_width, create.output_height]);
        if render.contains(&0) {
            return Err(unfit(Refused::RenderSize { size: render, max: render }));
        }
        if output.contains(&0) {
            return Err(unfit(Refused::OutputSize(output)));
        }
        cmd.internal_shaders().fsr3()?;
        let pictures = Pictures::new(device, resources, render, output)?;
        tracing::info!(
            target: "vesuvite_gpu_vk::upscale",
            "FSR {VERSION}: a context from at most {}x{} to {}x{}, {} pictures, {:.1} MiB of the card",
            render[0], render[1], output[0], output[1], pictures.count(), pictures.bytes as f64 / f64::from(1 << 20)
        );
        Ok(Arc::new(Self {
            device: Arc::clone(device),
            resources: Arc::clone(resources),
            create: *create,
            pictures,
            state: Mutex::new(State { history: History::default(), formats: Formats::default() }),
            missed: AtomicBool::new(false),
        }))
    }

    /// Records one frame into `list`, or nothing at all; then the next frame is a reset.
    pub(super) fn record(self: &Arc<Self>, cmd: &CmdManager, list: CmdListHandle, eval: &UpscalerEvalDesc) -> BackendResult<()> {
        // Held from ahead of the scope to behind it, so that none ends under the slot's lock; the device is the caller's, from ahead of them to behind them.
        let replaced = self.given(eval).and_then(|given| {
            cmd.with_guest(list, QueueKind::Graphics, |scope| {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                // Taken before the plan: a mark of another list that comes while this frame is recorded is the next one's.
                let missed = self.missed.swap(false, Ordering::AcqRel);
                let eval = UpscalerEvalDesc { reset: eval.reset || missed, ..*eval };
                self.frame(scope, &mut state, &eval, &given).inspect_err(|_| self.missed.store(true, Ordering::Release))
            })
        });
        let replaced = replaced.inspect_err(|e| {
            self.missed.store(true, Ordering::Release);
            tell(&REFUSED, format_args!("{e}"));
        })?;
        let Replaced { camera, jitter, pre_exposure, frame_time } = replaced;
        if camera {
            tell(&CAMERA, format_args!("{:?} cannot be used", eval.camera));
        }
        if jitter {
            tell(&JITTER, format_args!("{:?} is not finite", eval.jitter));
        }
        if pre_exposure {
            tell(&PRE_EXPOSURE, format_args!("{} cannot be used", eval.pre_exposure));
        }
        if frame_time {
            tell(&FRAME_TIME, format_args!("{} is not finite", eval.frame_ms));
        }
        Ok(())
    }

    fn frame(self: &Arc<Self>, scope: Scope<'_>, state: &mut State, eval: &UpscalerEvalDesc, given: &[Given]) -> BackendResult<Replaced> {
        let (history, frame) = state.history.next(&self.create, eval).map_err(|e| BackendError::InvalidArgument(e.to_string()))?;
        // Fast pre-check before allocating views or leasing sets; unknown backings are counted once at claim time.
        check_memory_overlaps(&frame, given, |i| given[i].image.awaits_first_use(), |_, _| {})?;
        let title = given.iter().map(|one| Ok((one.picture, state.formats.view(&self.device, &self.resources, one)?))).collect::<BackendResult<Vec<_>>>()?;
        let sharpen = frame.passes.iter().any(|&(pass, _)| pass == Pass::Rcas);
        let sets = scope.shaders().lease_fsr3_frame(scope.lease_owner(), sharpen)?;
        sets.write(self.pictures.constants, |_, name| {
            let bound = frame.bound(name)?;
            self.pictures.view(bound).or_else(|| title.iter().find(|(picture, _)| *picture == bound.picture).map(|&(_, view)| view))
        })?;
        let clears: Vec<_> = frame
            .clears
            .iter()
            .map(|clear| {
                let (image, range) = self.pictures.whole(clear.picture).ok_or_else(|| BackendError::Other(format!("FSR: {:?} is no picture of the context", clear.picture)))?;
                let value = match clear.value {
                    ClearValue::Float(float32) => vk::ClearColorValue { float32 },
                    ClearValue::Uint(uint32) => vk::ClearColorValue { uint32 },
                };
                Ok((image, range, value))
            })
            .collect::<BackendResult<_>>()?;
        // Validate overlaps and publish claims under one ordered hold of all `first_use` locks, then drop them ahead of `scope.begin`.
        let images: Vec<_> = given.iter().map(|one| one.image.clone()).collect();
        let mut unknown = Vec::new();
        let claimed = claim_first_uses(&images, |awaited| {
            check_memory_overlaps(&frame, given, |i| awaited[i], |what, kind| unknown.push((what, kind)))
        })?;
        for (what, kind) in unknown {
            note_unknown_backing(what, kind);
        }

        // Nothing fails from here on.
        let guest: Arc<dyn Guest> = Arc::<Self>::clone(self);
        let mut work = scope.begin("FSR upscaling", guest);
        let sets = sets.hand_over(&work);
        work.use_images(BarrierSite::Upscaler, claimed);
        Place::Start.record(&mut work, BarrierSite::Upscaler);
        work.update_buffer(self.pictures.constants, 0, as_bytes(&frame.constants));
        work.update_buffer(self.pictures.constants, SPD_AT, as_bytes(&frame.spd));
        if sharpen {
            work.update_buffer(self.pictures.constants, RCAS_AT, as_bytes(&frame.rcas));
        }
        for (image, range, value) in clears {
            work.clear(image, range, value);
        }
        let mut place = Place::Cleared;
        for &(pass, [x, y]) in &frame.passes {
            place.record(&mut work, BarrierSite::Upscaler);
            sets.run_pass(&mut work, module(pass), [x, y, 1]);
            place = Place::Passes;
        }
        state.history = history;
        Ok(frame.replaced)
    }

    /// The title's pictures that this frame uses. Under auto exposure the title's exposure is not looked at.
    fn given(&self, eval: &UpscalerEvalDesc) -> BackendResult<Vec<Given>> {
        let (render, output) = (eval.render_size, [self.create.output_width, self.create.output_height]);
        let exposure = eval.exposure.filter(|_| !self.create.auto_exposure);
        [
            (Picture::TitleColor, "colour", Some(eval.color), Use::Fetched, render),
            (Picture::TitleDepth, "depth", Some(eval.depth), Use::Depth, render),
            (Picture::TitleMotionVectors, "motion vectors", Some(eval.motion_vectors), Use::Vectors, render),
            (Picture::TitleReactiveMask, "reactive mask", eval.reactive, Use::Fetched, render),
            (Picture::TitleTransparencyMask, "transparency mask", eval.transparency, Use::Sampled, render),
            (Picture::TitleExposure, "exposure", exposure, Use::Fetched, [1, 1]),
            (Picture::TitleOutput, "output", Some(eval.output), Use::Written, output),
        ]
        .into_iter()
        .filter_map(|(picture, what, id, used, least)| {
            let id = id?;
            let image = self.resources.image_ref(id).ok_or_else(|| BackendError::InvalidArgument(format!("FSR: the {what} is no picture of ours ({id:?})")));
            Some(image.map(|image| Given { picture, what, image, used, least }))
        })
        .collect()
    }
}

fn binds(frame: &Frame, pass: Pass, picture: Picture) -> bool {
    module(pass).bindings().iter().any(|&(.., name)| frame.bound(name).is_some_and(|bound| bound.picture == picture))
}

fn backing_overlaps(
    a_idx: usize,
    a: &Given,
    b_idx: usize,
    b: &Given,
    noted: &mut [bool],
    on_unknown: &mut impl FnMut(&'static str, UnknownBacking),
) -> Option<(ImageBacking, ImageBacking)> {
    let mut backing = |idx: usize, one: &Given| match one.image.backing() {
        Ok(b) => Some(b),
        Err(kind) => {
            if !std::mem::replace(&mut noted[idx], true) {
                on_unknown(one.what, kind);
            }
            None
        }
    };
    let (ba, bb) = (backing(a_idx, a), backing(b_idx, b));
    let (ba, bb) = (ba?, bb?);
    ba.overlaps(bb).then_some((ba, bb))
}

/// Refuses an output that shares memory with a picture read by the same pass, and any picture awaiting its first-use transition that overlaps a distinct picture read by this frame.
fn check_memory_overlaps(
    frame: &Frame,
    given: &[Given],
    is_first: impl Fn(usize) -> bool,
    mut on_unknown: impl FnMut(&'static str, UnknownBacking),
) -> BackendResult<()> {
    let mut noted = vec![false; given.len()];
    if let Some((out_idx, output)) = given.iter().enumerate().find(|(_, one)| one.picture == Picture::TitleOutput) {
        for (in_idx, input) in given.iter().enumerate() {
            if input.picture == output.picture {
                continue;
            }
            let Some(pass) = frame.passes.iter().find_map(|&(pass, _)| (binds(frame, pass, output.picture) && binds(frame, pass, input.picture)).then_some(pass)) else {
                continue;
            };
            if Arc::ptr_eq(&input.image.0, &output.image.0) {
                let (what, format) = (input.what, input.image.entry().vk_format);
                return Err(BackendError::InvalidArgument(format!("FSR: the output and the {what} are one picture ({format:?}), which one pass would read and write")));
            }
            if let Some((ob, ib)) = backing_overlaps(out_idx, output, in_idx, input, &mut noted, &mut on_unknown) {
                return Err(BackendError::InvalidArgument(format!(
                    "FSR: the output and the {} overlap in memory ({} bytes at {:#x} and {} bytes at {:#x}), which pass {} would read and write",
                    input.what,
                    ob.size(),
                    ob.offset,
                    ib.size(),
                    ib.offset,
                    module(pass),
                )));
            }
        }
    }
    for (a_idx, awaited) in given.iter().enumerate() {
        if !is_first(a_idx) {
            continue;
        }
        for (r_idx, read) in given.iter().enumerate() {
            if read.picture == Picture::TitleOutput || Arc::ptr_eq(&awaited.image.0, &read.image.0) {
                continue;
            }
            if !frame.passes.iter().any(|&(pass, _)| binds(frame, pass, read.picture)) {
                continue;
            }
            if let Some((ab, rb)) = backing_overlaps(a_idx, awaited, r_idx, read, &mut noted, &mut on_unknown) {
                return Err(BackendError::InvalidArgument(format!(
                    "FSR: the {} awaits its first-use transition and overlaps the {} in memory ({} bytes at {:#x} and {} bytes at {:#x}), which this frame reads",
                    awaited.what,
                    read.what,
                    ab.size(),
                    ab.offset,
                    rb.size(),
                    rb.offset,
                )));
            }
        }
    }
    Ok(())
}

fn module(pass: Pass) -> Module {
    match pass {
        Pass::PrepareInputs => Module::PrepareInputs,
        Pass::LumaPyramid => Module::LumaPyramid,
        Pass::ShadingChangePyramid => Module::ShadingChangePyramid,
        Pass::ShadingChange => Module::ShadingChange,
        Pass::PrepareReactivity => Module::PrepareReactivity,
        Pass::LumaInstability => Module::LumaInstability,
        Pass::Accumulate => Module::Accumulate,
        Pass::AccumulateSharp => Module::AccumulateSharp,
        Pass::Rcas => Module::Rcas,
    }
}

#[cfg(test)]
mod context_tests;
#[cfg(test)]
mod life_tests;
#[cfg(test)]
mod plan_tests;
