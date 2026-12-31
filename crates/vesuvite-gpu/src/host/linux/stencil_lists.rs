//! What a list does to stencils that live in a depth image and its colour twin: a copy is recorded only where a command needs the image that lacks it.

use super::*;
use crate::resource::stencil_home::{CopyFor, Era, IN_DEPTH, IN_TWIN, note_copy, note_stale_view};
use crate::resource::{HostTexture, Twin};

/// What one of the title's barriers says of a texture's stencil plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StencilMove {
    /// Into the unordered access layout, its contents kept or not.
    IntoShaders { kept: bool },
    /// Out of it.
    OutOfShaders { kept: bool },
    /// Out of no layout: it holds nothing.
    Discarded,
    /// To a layout shaders or copies may read.
    ToReads,
    /// To the layout draws write it in.
    ToDraws,
}

/// Which images hold a stencil as one list goes along; no image until its first command that needs one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Plane {
    /// The images it must be in when the list starts.
    pub(super) needs: u8,
    pub(super) holds: u8,
    /// The list wrote it, so an image not in `holds` lacks it.
    pub(super) wrote: bool,
    /// Whether it is in the unordered access layout, once the list has said or shown which.
    in_shaders: Option<bool>,
}

impl Plane {
    /// A command needs it in `image`; whether a copy must bring it there first.
    fn want(&mut self, image: u8) -> bool {
        if self.holds & image != 0 {
            return false;
        }
        let known = self.holds != 0;
        if !known {
            self.needs |= image;
        }
        self.holds |= image;
        known
    }

    fn wrote(&mut self, image: u8) {
        self.holds = image;
        self.wrote = true;
    }

    /// The images it is in behind the list, given those it was in when the list started.
    pub(super) fn left_in(self, start: u8) -> u8 {
        if self.wrote { self.holds } else { start | self.holds }
    }
}

/// One texture's stencil on one list.
#[derive(Clone)]
pub(super) struct ListStencil {
    pub(super) texture: Arc<HostTexture>,
    pub(super) twin: Arc<Twin>,
    pub(super) plane: Plane,
    /// Who first needed it in the depth image and in the twin, for [`Plane::needs`].
    asked: [Option<Arc<str>>; 2],
    /// A move was under way during the list, whose views may show either image when it runs: every reader finds it in both.
    both: bool,
    /// Keeps a move that began later from its end while the list may still run.
    _era: Era,
}

/// Every access of a twin's by shaders and copies, on both sides: the twin rests in one layout.
fn twin_fence(image: ImageId) -> vesuvite_gpu_abi::TextureBarrier {
    use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout, BarrierSync, TextureBarrier};
    let sync = BarrierSync::ALL_SHADING.0 | BarrierSync::COPY.0;
    TextureBarrier {
        sync: [sync, sync],
        access: [BarrierAccess::COMMON.0; 2],
        layout: [BarrierLayout::UNORDERED_ACCESS.0; 2],
        image,
        sub: crate::barriers::WHOLE,
        discard: false,
    }
}

const TITLE_BARRIER: &str = "title barrier";
const SHADER_VIEW: &str = "shader view";

impl ListStencil {
    /// [`Plane::want`], with who asked kept for a need the submission meets.
    fn want(&mut self, image: u8, who: &str) -> bool {
        let needed = self.plane.needs;
        let copy = self.plane.want(image);
        if self.plane.needs != needed {
            self.asked[usize::from(image == IN_TWIN)] = Some(who.into());
        }
        copy
    }

    /// The images a reader may find it in when the list runs.
    fn readers(&self) -> &'static [u8] {
        match (self.both, self.twin.stencil.home()) {
            (true, _) => &[IN_DEPTH, IN_TWIN],
            (false, IN_TWIN) => &[IN_TWIN],
            _ => &[IN_DEPTH],
        }
    }
}

impl HostList {
    /// Changes with every change of where a stencil is on this list.
    pub(crate) fn stencil_gen(&self) -> u64 {
        self.stencil_gen.load(Ordering::Relaxed)
    }

    fn with_stencil<R>(&self, texture: &Arc<HostTexture>, twin: &Arc<Twin>, f: impl FnOnce(&mut ListStencil) -> R) -> R {
        self.touch();
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        let at = d.stencils.iter().position(|s| Arc::ptr_eq(&s.twin, twin)).unwrap_or_else(|| {
            d.stencils.push(ListStencil {
                texture: Arc::clone(texture),
                twin: Arc::clone(twin),
                plane: Plane::default(),
                asked: [None, None],
                both: false,
                _era: twin.stencil.era(),
            });
            d.stencils.len() - 1
        });
        let s = &mut d.stencils[at];
        s.both |= twin.stencil.moving();
        let before = s.plane;
        let out = f(s);
        if s.plane != before {
            self.stencil_gen.fetch_add(1, Ordering::Relaxed);
        }
        out
    }

    /// The stencils the list used, for its submission.
    pub(super) fn stencils(&self) -> Vec<ListStencil> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).stencils.clone()
    }

    fn stencil_copy(&self, texture: &Arc<HostTexture>, twin: &Arc<Twin>, image: u8, needed: CopyFor, who: &str) {
        let into_twin = image == IN_TWIN;
        let mut copied = false;
        crate::query::outside(self, || copied = self.twin_copy(texture, twin, crate::barriers::WHOLE, into_twin));
        if copied {
            note_copy(needed, into_twin, who, twin.stencil.title());
        } else {
            self.fail(RecordFault::MissingResource);
        }
    }

    fn stencil_want(&self, texture: &Arc<HostTexture>, twin: &Arc<Twin>, image: u8, needed: CopyFor, who: &str) {
        if self.with_stencil(texture, twin, |s| s.want(image, who)) {
            self.stencil_copy(texture, twin, image, needed, who);
        }
    }

    /// Has it in every image a reader may look in.
    fn stencil_for_readers(&self, texture: &Arc<HostTexture>, twin: &Arc<Twin>, needed: CopyFor) {
        for &image in self.with_stencil(texture, twin, |s| s.readers()) {
            self.stencil_want(texture, twin, image, needed, TITLE_BARRIER);
        }
    }

    /// The title's barrier moves the stencil plane of a tracked texture as `how` says.
    pub(crate) fn stencil_moved(&self, texture: &Arc<HostTexture>, twin: &Arc<Twin>, how: StencilMove) {
        let home = &twin.stencil;
        home.advance();
        let in_shaders = matches!(how, StencilMove::IntoShaders { .. });
        match how {
            StencilMove::IntoShaders { kept } => {
                if kept {
                    self.stencil_want(texture, twin, IN_TWIN, CopyFor::BarrierIn, TITLE_BARRIER);
                }
                if home.viewed() || !kept {
                    home.note_shader_writes();
                    self.with_stencil(texture, twin, |s| s.plane.wrote(IN_TWIN));
                }
                self.fence_twin(twin);
            }
            StencilMove::OutOfShaders { kept } => {
                if home.viewed() {
                    home.note_shader_writes();
                    // An earlier list may have written it in the layout: the twin has it, unless this list last had it in the depth image.
                    self.with_stencil(texture, twin, |s| {
                        if s.plane.holds != IN_DEPTH {
                            s.want(IN_TWIN, TITLE_BARRIER);
                            s.plane.wrote(IN_TWIN);
                        }
                    });
                    if kept {
                        self.stencil_for_readers(texture, twin, CopyFor::BarrierOut);
                    }
                }
                self.fence_twin(twin);
            }
            StencilMove::Discarded => self.with_stencil(texture, twin, |s| s.plane.wrote(IN_DEPTH | IN_TWIN)),
            StencilMove::ToReads => self.stencil_for_readers(texture, twin, CopyFor::BarrierRead),
            StencilMove::ToDraws => {}
        }
        self.with_stencil(texture, twin, |s| s.plane.in_shaders = Some(in_shaders));
    }

    fn fence_twin(&self, twin: &Arc<Twin>) {
        if let Some(backend) = crate::backend::backend() {
            self.holds_twin(twin);
            backend.cmd_barrier(self.list, &[], &[twin_fence(twin.colour.image)], &[]);
        }
    }

    /// A shader's view of the twin that can write the stencil is bound. Outside the unordered access layout a table only holds it; what draws write is copied at the barriers alone.
    pub(crate) fn stencil_shader_writes(&self, texture: &Arc<HostTexture>, twin: &Arc<Twin>) {
        let home = &twin.stencil;
        home.note_viewed();
        home.advance();
        if home.drawn() || self.with_stencil(texture, twin, |s| s.plane.in_shaders == Some(false)) {
            return;
        }
        home.note_shader_writes();
        self.stencil_want(texture, twin, IN_TWIN, CopyFor::View, "unordered access view");
        self.with_stencil(texture, twin, |s| {
            s.plane.wrote(IN_TWIN);
            s.plane.in_shaders = Some(true);
        });
    }

    /// A shader view of the stencil is bound that shows the twin or the depth image.
    pub(crate) fn stencil_shader_reads(&self, texture: &Arc<HostTexture>, twin: &Arc<Twin>, shows_twin: bool) {
        let shown = if shows_twin { IN_TWIN } else { IN_DEPTH };
        self.holds_twin(twin);
        twin.stencil.advance();
        let lacks = self.with_stencil(texture, twin, |s| {
            if s.plane.in_shaders == Some(true) {
                return false;
            }
            if s.plane.holds == 0 {
                for image in [IN_DEPTH, IN_TWIN] {
                    if image == shown || s.readers().contains(&image) {
                        s.plane.needs |= image;
                        s.plane.holds |= image;
                        s.asked[usize::from(image == IN_TWIN)] = Some(SHADER_VIEW.into());
                    }
                }
            }
            // A read behind a draw's write needs a barrier of the title's, which has copied; without one the table only holds the view.
            s.plane.holds & shown == 0 && !shows_twin
        });
        if lacks {
            note_stale_view(twin.stencil.title());
            self.stencil_want(texture, twin, shown, CopyFor::View, SHADER_VIEW);
        }
        if shows_twin && micro_capture::capture_window_open() && self.with_stencil(texture, twin, |s| s.plane.in_shaders != Some(true)) {
            self.stencil_want(texture, twin, IN_DEPTH, CopyFor::Capture, SHADER_VIEW);
        }
    }

    /// The texture is bound as the depth target: it is not in the unordered access layout.
    pub(crate) fn stencil_bound_to_draws(&self, texture: &Arc<HostTexture>, twin: &Arc<Twin>) {
        twin.stencil.advance();
        self.with_stencil(texture, twin, |s| s.plane.in_shaders = Some(false));
    }

    /// A draw by `who` tests the stencil, and writes it where `writes`.
    pub(crate) fn stencil_drawn(&self, texture: &Arc<HostTexture>, twin: &Arc<Twin>, writes: bool, needed: CopyFor, who: &str) {
        self.stencil_want(texture, twin, IN_DEPTH, needed, who);
        if writes {
            twin.stencil.note_drawn();
            self.with_stencil(texture, twin, |s| s.plane.wrote(IN_DEPTH));
        }
    }

    /// A clear, copy or resolve reads the stencil of title texture `resource` from its depth image.
    pub(crate) fn stencil_taken(&self, resource: crate::object::This, who: &str) {
        if let Some((texture, twin)) = crate::resource::tracked_stencil(resource) {
            self.stencil_want(&texture, &twin, IN_DEPTH, CopyFor::Copy, who);
        }
    }

    /// A clear, copy or resolve writes the stencil of title texture `resource` in its depth image, all of it where `whole`.
    pub(crate) fn stencil_filled(&self, resource: crate::object::This, whole: bool, needed: CopyFor, who: &str) {
        if let Some((texture, twin)) = crate::resource::tracked_stencil(resource) {
            if !whole {
                self.stencil_want(&texture, &twin, IN_DEPTH, needed, who);
            }
            self.with_stencil(&texture, &twin, |s| s.plane.wrote(IN_DEPTH));
        }
    }
}

/// A stencil a list needs in images it is not in when the list starts.
pub(super) struct Bridge {
    texture: Arc<HostTexture>,
    twin: Arc<Twin>,
    into: u8,
    by: Option<Arc<str>>,
}

/// Walks the lists of a submission in order: what must be copied ahead of each, and where each leaves its stencils.
#[derive(Default)]
pub(super) struct StencilWalk {
    now: Vec<(Arc<Twin>, u8)>,
}

impl StencilWalk {
    pub(super) fn step(&mut self, used: Vec<ListStencil>) -> (Vec<Bridge>, Vec<(Arc<Twin>, u8)>) {
        let (mut bridges, mut left) = (Vec::new(), Vec::new());
        for s in used {
            let at = self.now.iter().position(|(t, _)| Arc::ptr_eq(t, &s.twin)).unwrap_or_else(|| {
                self.now.push((Arc::clone(&s.twin), s.twin.stencil.rest()));
                self.now.len() - 1
            });
            let needs = s.plane.needs;
            let mut holds = self.now[at].1;
            for into in [IN_DEPTH, IN_TWIN] {
                if needs & into != 0 && holds & into == 0 {
                    let by = s.asked[usize::from(into == IN_TWIN)].clone();
                    bridges.push(Bridge { texture: Arc::clone(&s.texture), twin: Arc::clone(&s.twin), into, by });
                    holds |= into;
                }
            }
            holds = s.plane.left_in(holds);
            self.now[at].1 = holds;
            left.push((s.twin, holds));
        }
        (bridges, left)
    }
}

impl Bridge {
    /// What the copy names, for the submission to hold.
    pub(super) fn held(self) -> (Arc<HostTexture>, Arc<Twin>) {
        (self.texture, self.twin)
    }
}

/// Records the copies `bridges` into `cmd`; false where one could not be.
pub(super) fn record_bridges(backend: &dyn vesuvite_gpu_abi::HostBackend, cmd: CmdListHandle, bridges: &[Bridge]) -> bool {
    bridges.iter().all(|b| {
        let into_twin = b.into == IN_TWIN;
        let copied = record_twin_copy(backend, cmd, &b.texture, &b.twin, crate::barriers::WHOLE, into_twin);
        if copied {
            note_copy(CopyFor::Bridge, into_twin, b.by.as_deref().unwrap_or("unknown"), b.twin.stencil.title());
        }
        copied
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plane_is_copied_once_per_image_that_lacks_it() {
        let mut p = Plane::default();
        assert!(!p.want(IN_TWIN), "the first need is the submission's to meet");
        assert_eq!((p.needs, p.holds), (IN_TWIN, IN_TWIN));
        assert!(p.want(IN_DEPTH), "from the twin");
        assert!(!p.want(IN_DEPTH) && !p.want(IN_TWIN));
        assert_eq!(p.left_in(IN_TWIN), IN_DEPTH | IN_TWIN, "a list that only read leaves it where it was, and where it copied it");
        p.wrote(IN_DEPTH);
        assert_eq!(p.left_in(IN_DEPTH | IN_TWIN), IN_DEPTH);
        assert!(p.want(IN_TWIN));
        assert_eq!(p.needs, IN_TWIN, "only first needs reach the submission");
    }

    /// A texture and its twin whose stencil starts in `rest`, at home in the twin where `moved`.
    fn texture(n: u32, rest: u8, moved: bool) -> (Arc<HostTexture>, Arc<Twin>) {
        let shape = vesuvite_gpu_abi::ImageShape {
            mips: 1,
            layers: 1,
            guest_planes: 2,
            host_aspects: vesuvite_gpu_abi::HostAspects::DepthStencil,
            split_ds_layouts: false,
        };
        let image = |n| HostTexture::test_with_shape(ImageId::from_parts(n, 1), shape, crate::barriers::LAYOUT_COMMON);
        let twin = Twin::test_twin(image(n + 1), true, None);
        if moved {
            twin.stencil.note_viewed();
            twin.stencil.note_shader_writes();
            twin.stencil.advance();
        }
        let mut txn = crate::resource::LayoutTxn::new(crate::resource::LayoutTxn::next_id());
        txn.stage_stencil(1, &twin, rest);
        txn.accept_through(0);
        assert_eq!(twin.stencil.rest(), IN_DEPTH, "not sent yet");
        txn.accept_through(1);
        txn.finish();
        assert_eq!(twin.stencil.rest(), rest);
        (image(n), twin)
    }

    fn list_of((texture, twin): &(Arc<HostTexture>, Arc<Twin>), does: impl FnOnce(&mut Plane)) -> Vec<ListStencil> {
        let mut plane = Plane::default();
        does(&mut plane);
        vec![ListStencil { texture: Arc::clone(texture), twin: Arc::clone(twin), plane, asked: [None, None], both: false, _era: twin.stencil.era() }]
    }

    #[test]
    fn a_submission_copies_between_lists_only_what_the_next_list_starts_from() {
        let t = texture(0x9a00, IN_TWIN, true);
        let mut walk = StencilWalk::default();
        let mut step = |list| {
            let (bridges, left) = walk.step(list);
            (bridges.iter().map(|b| b.into).collect::<Vec<_>>(), left.iter().map(|l| l.1).collect::<Vec<_>>())
        };
        let reads = |image| list_of(&t, |p| assert!(!p.want(image)));
        let draws = || {
            list_of(&t, |p| {
                p.want(IN_DEPTH);
                p.wrote(IN_DEPTH);
            })
        };
        assert_eq!(step(reads(IN_TWIN)), (vec![], vec![IN_TWIN]));
        assert_eq!(step(draws()), (vec![IN_DEPTH], vec![IN_DEPTH]), "the first draw's list");
        assert_eq!(step(draws()), (vec![], vec![IN_DEPTH]), "the next one starts where that one left it");
        assert_eq!(step(reads(IN_TWIN)), (vec![IN_TWIN], vec![IN_DEPTH | IN_TWIN]));
        assert_eq!(step(reads(IN_DEPTH)), (vec![], vec![IN_DEPTH | IN_TWIN]), "a read leaves both");
        assert_eq!(step(Vec::new()), (vec![], vec![]));
        assert_eq!(t.1.stencil.rest(), IN_TWIN, "nothing is taken over before the submission is sent");
    }

    #[test]
    fn the_twins_fence_orders_shaders_and_copies_both_ways() {
        use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout, BarrierSync};
        let fence = twin_fence(ImageId::from_parts(0x9c00, 1));
        for side in [0, 1] {
            assert_eq!(fence.sync[side], BarrierSync::ALL_SHADING.0 | BarrierSync::COPY.0);
            assert_eq!(fence.access[side], BarrierAccess::COMMON.0, "any access of these stages, writes too");
            assert_eq!(fence.layout[side], BarrierLayout::UNORDERED_ACCESS.0);
        }
        assert_eq!((fence.sub, fence.discard), (crate::barriers::WHOLE, false));
    }

    #[test]
    fn a_plane_written_whole_needs_nothing_at_the_start() {
        let mut p = Plane::default();
        p.wrote(IN_DEPTH);
        assert_eq!((p.needs, p.left_in(IN_TWIN)), (0, IN_DEPTH));
    }
}
