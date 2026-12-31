//! The colour of a presented frame without the title's interface, for frame generation (`DLSSG.HUDLess`): NGX moves pixels, and what is laid over the scene must not move with it.
//!
//! The title draws its interface into a target of its own and lays that over the frame with one triangle of one pair of programs ([`is_interface`]), the last draw into the texture it presents. Ahead of that draw the texture is copied into a picture of ours ([`before_interface`]), while frame generation is on ([`wanted`]) and at no other time.
//!
//! What a list copied, or why it did not, stays with the list ([`OnList`]); when it counts, and for which present, `crate::titlecopy` says.
//!
//! The draw and the way to it are those of the layer's D3D12 days (`git show 138076dd7~1:crates/vesuvite-gpu/src/hudless.rs`).

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

use vesuvite_core::{FaultCounter, FaultKind};
use vesuvite_gpu_abi::{DxgiFormat, HostBackend, ImageId, MemoryPool, ResourceDesc, ResourceState, RtvDesc, SampleDesc};

use crate::host::HostList;

#[cfg(test)]
pub(crate) mod tests;

/// The vertex and the pixel program of the draw that lays the interface over the frame (blake3's first 16 hex digits).
const INTERFACE_COMPOSITE: [(&str, &str); 2] = [("vertex", "0602c2384acbb3b2"), ("pixel", "a78d088fa55aa495")];

/// The `crate::cardzones` label of the copy of the colour without the interface.
pub(crate) const CARD_COPY: &str =
    "layer: frame generation's copy of the colour without the interface";

/// Pictures there are at most, those of a size before that the card still reads among them; made one by one as they are needed.
const MOST: usize = 4;

/// Between copies a picture is as frame generation reads its inputs.
const REST: ResourceState = ResourceState::NON_PIXEL_SHADER_RESOURCE;

/// Whether draws are looked at for the interface: one load while frame generation is off (`VSV_FG_HUDLESS=0` leaves it off for good).
#[inline(always)]
pub(crate) fn wanted() -> bool {
    generating() && !switched_off()
}

#[inline(always)]
fn generating() -> bool {
    #[cfg(test)]
    if tests::ON.get() {
        return true;
    }
    crate::dlssfg::generated_each() != 0
}

fn switched_off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let off = std::env::var("VSV_FG_HUDLESS").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false" | "no"));
        if off {
            tracing::info!("hudless: VSV_FG_HUDLESS=0, interface capture off");
        }
        off
    })
}

/// Whether a pipeline of these stages (what runs there, its program's hash) lays the interface over the frame.
pub(crate) fn is_interface<'a>(stages: impl Iterator<Item = (&'a str, &'a str)> + Clone) -> bool {
    INTERFACE_COMPOSITE.iter().all(|wanted| stages.clone().any(|stage| stage == *wanted))
}

/// Why a presented frame has no colour without the interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    Off,
    NoDraw,
    NeverDrawn,
    OtherTexture,
    TwoDraws,
    TooMany,
    Underway,
    NotOneTriangle,
    NotOneTarget,
    ReadsTarget,
    ReadsUnknown,
    NotPlain,
    QueryOpen,
    NoFreePicture,
    NotMade,
    NoMemory,
}

impl Why {
    /// Its counter, and what the log says.
    fn told(self) -> (&'static FaultCounter, &'static str) {
        macro_rules! told {
            ($name:literal, $what:literal) => {{
                static COUNT: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.hudless", $name).what($what);
                (&COUNT, $what)
            }};
        }
        match self {
            Why::Off => told!("off", "presents asked about while frame generation or the copy was off"),
            Why::NoDraw => told!("no_draw", "presents of a frame over which no interface was laid (menus, loading, videos)"),
            Why::NeverDrawn => told!("never_drawn", "presents before the interface's pair of programs was drawn at all: if this goes on in the game, an update changed the programs"),
            Why::OtherTexture => told!("other_texture", "presents of another texture than the interface was laid over"),
            Why::TwoDraws => told!("two_draws", "presents of a texture the interface was laid over twice since the last present: which copy is the frame's is not known"),
            Why::TooMany => told!("too_many", "presents of a frame some interface draws of which are no longer known (more than are kept, or just switched on): none of them is trusted"),
            Why::Underway => told!("underway", "presents that passed a submission the title called before them: whether it lays the interface over the frame is not known"),
            Why::NotOneTriangle => told!("not_one_triangle", "interface draws of another shape than one triangle"),
            Why::NotOneTarget => told!("not_one_target", "interface draws into more or less than one target"),
            Why::ReadsTarget => told!("reads_target", "interface draws that read a color or depth target they have bound"),
            Why::ReadsUnknown => told!("reads_unknown", "interface draws of which it is not known whether they read a color or depth target they have bound"),
            Why::NotPlain => told!("not_plain", "interface draws into a texture with several levels, layers or samples, or of a format that is not shown"),
            Why::QueryOpen => told!("query_open", "interface draws inside an occlusion query of the title's, which a copy would split"),
            Why::NoFreePicture => told!("no_free_picture", "interface draws while the card or a list still had every picture"),
            Why::NotMade => told!("not_made", "interface draws for which no picture could be made"),
            Why::NoMemory => told!("no_memory", "interface draws for whose picture the card had no memory"),
        }
    }

    /// Counts it, and says it the first time.
    fn note(self) -> Self {
        static SAID: AtomicU32 = AtomicU32::new(0);
        let (counter, what) = self.told();
        counter.hit();
        let bit = 1 << self as u32;
        if SAID.fetch_or(bit, Relaxed) & bit == 0 {
            tracing::warn!(why = ?self, "frame generation: a frame has no colour without the interface (said once a reason): {what}");
        }
        self
    }
}

/// A picture of ours with a presented texture's colour, free for another copy when nobody but [`Copies`] has it: a list that copies into it keeps it until the card is through, and so must whoever has the card read it.
pub(crate) struct Picture {
    pub(crate) image: ImageId,
    pub(crate) size: [u32; 2],
    pub(crate) format: DxgiFormat,
}

impl Drop for Picture {
    fn drop(&mut self) {
        if let Some(backend) = crate::backend::backend() {
            backend.destroy_image(self.image);
        }
    }
}

/// The interface was laid over `target`: the copy made ahead of that, or why there is none.
pub(crate) struct Laid {
    target: ImageId,
    copy: Result<Arc<Picture>, Why>,
}

pub(crate) type OnList = crate::titlecopy::Notes<Laid>;

/// The host gave a list to the card that has these ([`crate::titlecopy`]).
#[inline]
pub(crate) fn sent(notes: &OnList) {
    if !notes.any() {
        return;
    }
    if wanted() {
        lock(&COPIES).accept(notes);
    } else {
        notes.clear();
    }
}

struct Copies {
    /// Of the size and format asked for last.
    pictures: Vec<Arc<Picture>>,
    /// Every picture that lives, also those only a list or a present still has.
    made: Vec<Weak<Picture>>,
    sent: crate::titlecopy::Sent<Laid>,
    /// The interface was laid over a frame in this run.
    ever: bool,
}

static COPIES: Mutex<Copies> = Mutex::new(Copies::new());

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl Copies {
    const fn new() -> Self {
        Self { pictures: Vec::new(), made: Vec::new(), sent: crate::titlecopy::Sent::new(), ever: false }
    }

    fn accept(&mut self, notes: &OnList) {
        self.ever = true;
        self.sent.accept(notes);
    }

    /// A picture nobody has, like the presented texture `desc` describes.
    fn free(&mut self, backend: &dyn HostBackend, desc: &ResourceDesc) -> Result<Arc<Picture>, Why> {
        let plain = desc.dimension == 3 && desc.depth_or_array_size == 1 && desc.mip_levels == 1 && desc.sample_desc.count <= 1;
        let format = crate::host::swap_format(desc.format).filter(|_| plain).ok_or(Why::NotPlain)?;
        let size = [desc.width as u32, desc.height];
        // Those of the size or format before are gone when the card is through with them.
        self.pictures.retain(|p| p.size == size && p.format == format);
        if let Some(free) = self.pictures.iter().find(|p| Arc::strong_count(p) == 1) {
            return Ok(free.clone());
        }
        self.made.retain(|p| p.strong_count() != 0);
        if self.made.len() >= MOST {
            return Err(Why::NoFreePicture);
        }
        let ours = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: desc.width,
            height: desc.height,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 0x4,
        };
        let image = backend.create_image(MemoryPool::FrameGen, &ours, REST.0, &[], None).map_err(|error| {
            tracing::debug!(%error, ?size, format = format.0, "frame generation: no picture for the colour without the interface");
            if matches!(error, vesuvite_gpu_abi::BackendError::OutOfMemory(_)) { Why::NoMemory } else { Why::NotMade }
        })?;
        backend.set_image_debug_name(image, "colour without the interface");
        let made = Arc::new(Picture { image, size, format });
        self.made.push(Arc::downgrade(&made));
        self.pictures.push(made.clone());
        Ok(made)
    }

    /// For the title's present `frame`, which shows `shown`.
    fn present(&mut self, shown: ImageId, frame: crate::titlecopy::Frame) -> Result<Arc<Picture>, Why> {
        let laid = self.sent.take(frame).map_err(|lost| match lost {
            crate::titlecopy::Lost::Gone => Why::TooMany,
            crate::titlecopy::Lost::Underway => Why::Underway,
        })?;
        let nothing = laid.is_empty();
        let mut of_shown = laid.into_iter().filter(|laid| laid.target == shown);
        match (of_shown.next(), of_shown.next()) {
            (Some(laid), None) => laid.copy,
            (Some(_), Some(_)) => Err(Why::TwoDraws),
            (None, _) if !nothing => Err(Why::OtherTexture),
            (None, _) if self.ever => Err(Why::NoDraw),
            (None, _) => Err(Why::NeverDrawn),
        }
    }
}

/// Ahead of the title's draw that lays the interface over `targets`, which `list` has bound: copies the frame as it is now, or notes why not. `fits`: what the draw itself says against it. The pass behind the copy loads and stores every target, as all of the backend's passes do.
#[cold]
pub(crate) fn before_interface(backend: &dyn HostBackend, list: &HostList, targets: &[(ImageId, RtvDesc)], fits: Result<(), Why>) {
    before_interface_in(&COPIES, backend, list, targets, fits);
}

fn before_interface_in(copies: &Mutex<Copies>, backend: &dyn HostBackend, list: &HostList, targets: &[(ImageId, RtvDesc)], fits: Result<(), Why>) {
    let &[(target, _)] = targets else {
        if targets.is_empty() {
            Why::NotOneTarget.note();
        }
        // Which texture it will show cannot be told: every one it draws into has no copy.
        targets.iter().for_each(|&(target, _)| list.hudless.note(Laid { target, copy: Err(Why::NotOneTarget) }));
        return;
    };
    let copy = if let Err(why) = fits {
        Err(why)
    } else if list.queries().open() {
        Err(Why::QueryOpen)
    } else {
        lock(copies).free(backend, &backend.image_desc(target))
    };
    if let Ok(picture) = &copy {
        crate::cardzones::own(list, CARD_COPY);
        crate::frameorder::ours(list, "ours: frame without interface", || {
            use crate::frameorder::{Images, Touch, Via, host_image_place};
            host_image_place(target, Images::WHOLE).map(|place| Touch::new(place, Via::Copy, true, false)).into_iter().collect()
        });
        list.retain_arc(picture);
        crate::titlecopy::record_in_a_pass(backend, list.recording().cmd(), target, picture.image, REST);
    }
    list.hudless.note(Laid { target, copy });
}

/// The colour without the interface of the frame shown in `shown`, or why there is none (counted, said once). To be called once at EVERY present of the title's while frame generation is on, also one that is bypassed (a screenshot, no inputs, just switched on), behind the submission of the frame's lists. `frame`: the title's, which its present carries. A present that does not ask loses its own frame's copy and no other's, but keeps its pictures from the next ones. The picture is in the state of frame generation's other inputs and goes back to it; whoever has the card read it keeps it until the card is through.
#[allow(dead_code)]
pub(crate) fn for_present(shown: ImageId, frame: crate::titlecopy::Frame) -> Result<Arc<Picture>, Why> {
    let copy = lock(&COPIES).present(shown, frame);
    if wanted() { copy } else { Err(Why::Off) }.map_err(Why::note)
}

/// Frame generation goes off: lets go of the pictures and of what was sent. Those the card still has count until it is through.
#[allow(dead_code)]
pub(crate) fn forget() {
    let mut copies = lock(&COPIES);
    copies.sent.clear();
    copies.pictures.clear();
}
