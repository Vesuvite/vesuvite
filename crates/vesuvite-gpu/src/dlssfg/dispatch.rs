#[allow(unused_imports)]
use super::*;
use crate::titlecopy::Frame;

static LOST: vesuvite_core::faults::FaultCounter =
    vesuvite_core::faults::FaultCounter::new(vesuvite_core::faults::FaultKind::Fault, "gpu.dlssfg", "inputs_lost")
        .what("not all of a frame's upscaler dispatches were known at its present, so no picture is generated from it");

static NO_COPIES: vesuvite_core::faults::FaultCounter =
    vesuvite_core::faults::FaultCounter::new(vesuvite_core::faults::FaultKind::Fault, "gpu.dlssfg", "no_input_copies")
        .what("a frame's depth and motion vectors were not copied, so no picture is generated from it");

pub(crate) type OnList = crate::titlecopy::Notes<Taken>;

/// A frame's inputs, or why it has none: a failure where the card gave no pictures for them, and nothing where they were only all in use.
pub(crate) type Taken = Result<Inputs, Option<Failure>>;

#[inline(always)]
pub(crate) fn generating() -> bool {
    #[cfg(test)]
    if handed_tests::ON.get() {
        return true;
    }
    generated_each() != 0
}

/// Behind the title's upscaler. `told` is asked only while frame generation is on.
#[inline]
pub(crate) fn dispatched(list: &HostList, told: impl FnOnce() -> Dispatched) {
    if !generating() {
        // One recorded while it was switched off may have made pictures again.
        if COPIES_ANY.load(Relaxed) {
            forget_inputs();
        }
        return;
    }
    take_inputs(list, &told());
}

fn take_inputs(list: &HostList, d: &Dispatched) {
    let _zone = vesuvite_tracy::zone!("frame generation: copy the frame's inputs");
    let copies = match copy_inputs(list, d) {
        Ok(copies) => Ok(copies),
        Err(why) => {
            let nth = NO_COPIES.hit();
            if vesuvite_core::faults::should_warn_pow2(nth) {
                tracing::warn!(nth, ?why, "frame generation: a frame has no copies of its depth and motion vectors and is shown as it is");
            }
            Err(match why {
                NoCopies::NotMade(failure) => Some(failure),
                NoCopies::AllInUse | NoCopies::Unknown => None,
            })
        }
    };
    let inputs = copies.map(|copies| Inputs {
        copies,
        render: d.render,
        vectors_size: if d.vectors_at_output { d.upscale } else { d.render },
        vectors_scale: d.vectors_scale,
        jitter: d.jitter,
        reset: d.reset,
        planes: d.planes,
        fov: d.fov,
        depth_inverted: d.depth_inverted,
        vectors_jittered: d.vectors_jittered,
        vectors_at_output: d.vectors_at_output,
        camera: CAMERA_SOURCE.get().and_then(|read| read()),
    });
    list.framegen.note(inputs);
}

fn copy_inputs(list: &HostList, d: &Dispatched) -> Result<Arc<InputCopies>, NoCopies> {
    let (Some(depth), Some(vectors)) = (crate::resource::host_resource(d.depth), crate::resource::host_resource(d.vectors)) else {
        return Err(NoCopies::Unknown);
    };
    let backend = crate::backend::backend().ok_or(NoCopies::Unknown)?;
    let copies = input_copies(depth, vectors)?;
    const COPY_SOURCE: u32 = 0x800;
    crate::list::uses(list, d.depth, COPY_SOURCE);
    list.stencil_taken(d.depth, "frame generation input copy");
    crate::list::uses(list, d.vectors, COPY_SOURCE);
    crate::cardzones::own(list, CARD_INPUTS);
    list.hold(Box::new(copies.clone()));
    let rec = list.recording();
    let pictures = [(copies.depth, depth), (copies.vectors, vectors)];
    crate::titlecopy::record(backend, rec.cmd(), &pictures, &before_copy(&copies), &after_copy(&copies));
    Ok(copies)
}

/// The host gave a list to the card that has these ([`crate::titlecopy`]).
#[inline]
pub(crate) fn sent(notes: &OnList) {
    if !notes.any() {
        return;
    }
    if generating() {
        held(&HANDED).accept(notes);
    } else {
        notes.clear();
    }
}

pub(crate) fn never_sent(notes: usize) {
    if notes != 0 {
        count(|c| c.never_sent += notes as u64);
    }
}

/// The inputs of frames whose lists the card has, until their present.
pub(super) struct Handed {
    sent: crate::titlecopy::Sent<Taken>,
    /// The last frame whose inputs were used.
    used: Option<Frame>,
}

impl Handed {
    pub(super) const fn new() -> Self {
        Self { sent: crate::titlecopy::Sent::new(), used: None }
    }

    pub(super) fn accept(&mut self, notes: &OnList) {
        self.sent.accept(notes);
    }

    /// Those of the title's frame `frame`, never another's. They start anew unless the frame before was used: the vectors lead back one dispatch.
    pub(super) fn for_present(&mut self, frame: Frame) -> Result<Inputs, No> {
        let mut of_frame = match self.sent.take(frame) {
            Ok(all) => all,
            Err(why) => {
                let nth = LOST.hit();
                if vesuvite_core::faults::should_warn_pow2(nth) {
                    tracing::warn!(nth, ?why, "frame generation: not all of a frame's upscaler dispatches are known at its present, and it is shown as it is");
                }
                let why = match why {
                    crate::titlecopy::Lost::Gone => Refused::Gone,
                    crate::titlecopy::Lost::Underway => Refused::Underway,
                };
                return Err((why, None));
            }
        };
        let more = of_frame.len() > 1;
        let mut inputs = of_frame.pop().ok_or((Refused::NoneSent, None))?.map_err(|failure| (Refused::NoCopies, failure))?;
        inputs.reset |= more || self.used.is_none_or(|used| !frame.follows(used));
        self.used = Some(frame);
        Ok(inputs)
    }

    pub(super) fn forget(&mut self) {
        self.sent.clear();
        self.used = None;
    }

    #[cfg(test)]
    pub(super) fn waiting(&self) -> usize {
        self.sent.len()
    }
}

pub(super) type M4 = [[f64; 4]; 4];

#[cfg(test)]
impl Dispatched {
    pub(crate) fn for_test(depth: This, vectors: This, tag: f32) -> Self {
        let (render, upscale) = ([64; 2], [128; 2]);
        Self { depth, vectors, render, upscale, vectors_scale: [1.0; 2], jitter: [tag, 0.0], reset: false, planes: [0.1, 1000.0], fov: 1.0, depth_inverted: true, vectors_jittered: false, vectors_at_output: false }
    }
}

/// Our pictures of the title's frame `frame` that a present would take now, and the dispatch's jitter across.
#[cfg(test)]
pub(crate) fn taken_for_test(frame: Frame) -> Option<([vesuvite_gpu_abi::ImageId; 2], f32)> {
    held(&HANDED).for_present(frame).ok().map(|inputs| ([inputs.copies.depth, inputs.copies.vectors], inputs.jitter[0]))
}

/// On for every thread of a test's own process.
#[cfg(test)]
pub(crate) fn generates_for_test() {
    GENERATED_EACH.store(1, Relaxed);
}
