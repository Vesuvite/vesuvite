//! Which of its two images holds the stencil of a depth texture the title also writes as unordered access: the depth image, the colour twin, or both.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Acquire, Ordering::Relaxed, Ordering::Release};
use std::sync::{Arc, Mutex};

use super::Twin;
use vesuvite_core::faults::{FaultCounter, FaultKind};

/// The depth image, the only one a stencil test, a clear or a title copy reaches.
pub(crate) const IN_DEPTH: u8 = 1;
/// The colour twin, the only one shaders write.
pub(crate) const IN_TWIN: u8 = 2;

const R8_UINT: u32 = 62;

/// What a stencil copy between the two images was needed for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub(crate) enum CopyFor {
    /// The title's barrier into the unordered access layout.
    BarrierIn,
    /// The title's barrier out of it, for a texture whose home is the depth image.
    BarrierOut,
    /// Another barrier of the title's, ahead of shader reads.
    BarrierRead,
    /// A draw with stencil test or write.
    Draw,
    /// A clear of part of the stencil.
    Clear,
    /// A copy or resolve of the title's or of the layer's.
    Copy,
    /// A shader's view.
    View,
    /// An input capture.
    Capture,
    /// Between two lists: the later one starts from the image the earlier one did not leave it in.
    Bridge,
    /// Any barrier of a texture of several levels or slices, whose copies follow the title's barriers alone.
    Layered,
}

const REASONS: [(CopyFor, &str); 10] = [
    (CopyFor::BarrierIn, "barrier_in"),
    (CopyFor::BarrierOut, "barrier_out"),
    (CopyFor::BarrierRead, "barrier_read"),
    (CopyFor::Draw, "draw"),
    (CopyFor::Clear, "clear"),
    (CopyFor::Copy, "copy"),
    (CopyFor::View, "view"),
    (CopyFor::Capture, "capture"),
    (CopyFor::Bridge, "bridge"),
    (CopyFor::Layered, "layered"),
];

/// Stencil copies recorded since the start, by reason: into the depth image, into the twin.
static COPIES: [[AtomicU64; 2]; REASONS.len()] = [const { [const { AtomicU64::new(0) }; 2] }; REASONS.len()];
/// Textures whose stencil moved to the twin, and those of them it moved back from.
static MOVED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Textures whose stencil waits for lists from before a move.
static WAITING: AtomicU64 = AtomicU64::new(0);
/// Who has been named in the log already.
static NAMED: Mutex<Vec<(CopyFor, bool, String)>> = Mutex::new(Vec::new());
const NAMED_MOST: usize = 256;

static STALE_VIEW: FaultCounter = FaultCounter::new(FaultKind::Invariant, "gpu.stencil_home", "view_lacked_stencil")
    .what("a list bound a view of the depth image's stencil after it wrote the twin, and got a copy of its own");

/// A bound view shows the depth image, which lacks what the list wrote: the caller copies it there.
pub(crate) fn note_stale_view(title: usize) {
    let n = STALE_VIEW.hit();
    if vesuvite_core::should_warn_pow2(n) {
        tracing::error!(resource = format_args!("{title:#x}"), hits = n, "depth twins: a bound view lacked the stencil the list wrote; copied");
    }
}

/// Counts one stencil copy and says once who needed it.
pub(crate) fn note_copy(needed: CopyFor, into_twin: bool, who: &str, title: usize) {
    COPIES[needed as usize][usize::from(into_twin)].fetch_add(1, Relaxed);
    let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    if named.len() >= NAMED_MOST || named.iter().any(|(n, i, w)| *n == needed && *i == into_twin && w == who) {
        return;
    }
    named.push((needed, into_twin, who.to_owned()));
    drop(named);
    tracing::info!(
        needed = REASONS[needed as usize].1,
        into = if into_twin { "twin" } else { "depth image" },
        by = who,
        resource = format_args!("{title:#x}"),
        "depth twins: stencil copied"
    );
}

/// Copies recorded for `needed` since the start: into the depth image, into the twin.
#[cfg(test)]
pub(crate) fn copies(needed: CopyFor) -> [u64; 2] {
    COPIES[needed as usize].each_ref().map(|c| c.load(Relaxed))
}

/// The counts since the start, once every [`REPORT_FRAMES`] frames from the first texture whose stencil moved or was copied.
pub(crate) fn report(frame: u64) {
    const REPORT_FRAMES: u64 = 512;
    if !frame.is_multiple_of(REPORT_FRAMES) {
        return;
    }
    let counts = COPIES.each_ref().map(|c| c.each_ref().map(|n| n.load(Relaxed)));
    let [depth, twin] = [0, 1].map(|i| counts.iter().map(|c| c[i]).sum::<u64>());
    let [moved, back] = MOVED.each_ref().map(|n| n.load(Relaxed));
    let waiting = WAITING.load(Relaxed);
    if depth + twin + moved + waiting == 0 {
        return;
    }
    let by: Vec<String> = REASONS
        .iter()
        .filter(|(r, _)| counts[*r as usize] != [0, 0])
        .map(|(r, name)| format!("{name}={}+{}", counts[*r as usize][0], counts[*r as usize][1]))
        .collect();
    tracing::info!(frame, moved, moved_back = back, waiting, into_depth = depth, into_twin = twin, by = by.join(" "), "depth twins: stencil copies so far");
}

/// Where a stencil lives. Ordered as a texture goes through them; it moves to the twin once and back once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum Stage {
    /// In the depth image; shaders have not written it.
    Depth,
    /// Shaders write it. Lists from before may still run: new ones leave it in both images, and views show the depth image.
    ToTwin,
    /// No list from before is left: the views are being made again on the twin.
    TwinViews,
    Twin,
    /// A draw wrote it: as [`Stage::ToTwin`], the other way round.
    ToDepth,
    DepthViews,
    /// In the depth image for good: draws write it.
    Drawn,
}

const STAGES: [Stage; 7] =
    [Stage::Depth, Stage::ToTwin, Stage::TwinViews, Stage::Twin, Stage::ToDepth, Stage::DepthViews, Stage::Drawn];

/// Held by every list that used the stencil since the last move began, until the list has run and is reset.
pub(crate) type Era = Arc<()>;

#[derive(Default)]
struct Eras {
    now: Era,
    /// The lists a move waits for hold this one.
    before: Option<Era>,
    /// A draw wrote the stencil while its views were being made on the twin.
    back: bool,
}

/// Where one depth texture's stencil is ([`Twin::stencil`]).
pub(crate) struct StencilHome {
    title: usize,
    /// The title texture's, for those who follow which image its stencil views show.
    cell: Option<super::CellId>,
    tracked: bool,
    viewed: AtomicBool,
    stage: AtomicU8,
    eras: Mutex<Eras>,
    rest: AtomicU8,
}

impl Drop for StencilHome {
    fn drop(&mut self) {
        if matches!(self.stage(), Stage::ToTwin | Stage::ToDepth) {
            WAITING.fetch_sub(1, Relaxed);
        }
    }
}

impl StencilHome {
    /// `tracked`: the stencil plane is a single subresource, so one state says where it is.
    pub(super) fn new(title: usize, cell: Option<super::CellId>, tracked: bool) -> Self {
        Self {
            title,
            cell,
            tracked,
            viewed: AtomicBool::new(false),
            stage: AtomicU8::new(Stage::Depth as u8),
            eras: Mutex::default(),
            rest: AtomicU8::new(IN_DEPTH),
        }
    }

    fn stage(&self) -> Stage {
        STAGES[usize::from(self.stage.load(Acquire))]
    }

    fn eras(&self) -> std::sync::MutexGuard<'_, Eras> {
        self.eras.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether the copies follow what is read and written; else each of the title's barriers copies.
    pub(crate) fn tracked(&self) -> bool {
        self.tracked
    }

    pub(crate) fn title(&self) -> usize {
        self.title
    }

    /// A host view that writes the twin was made: from here on shaders may write the stencil.
    pub(crate) fn note_viewed(&self) {
        self.viewed.store(true, Release);
    }

    pub(crate) fn viewed(&self) -> bool {
        self.viewed.load(Acquire)
    }

    /// For a list that uses the stencil for the first time.
    pub(crate) fn era(&self) -> Era {
        Arc::clone(&self.eras().now)
    }

    /// Whether a shader view of the stencil is made on the twin.
    pub(crate) fn shows_twin(&self) -> bool {
        matches!(self.stage(), Stage::TwinViews | Stage::Twin | Stage::ToDepth)
    }

    /// Whether a move is under way, so a list leaves the stencil in both images for its readers.
    pub(crate) fn moving(&self) -> bool {
        matches!(self.stage(), Stage::ToTwin | Stage::TwinViews | Stage::ToDepth | Stage::DepthViews)
    }

    /// Whether draws write it, so it stays in the depth image and is copied at the title's barriers.
    pub(crate) fn drawn(&self) -> bool {
        self.stage() == Stage::Drawn
    }

    /// The image readers find the stencil in while no move is under way.
    pub(crate) fn home(&self) -> u8 {
        if self.shows_twin() { IN_TWIN } else { IN_DEPTH }
    }

    fn begin(&self, eras: &mut Eras, stage: Stage) {
        eras.before = Some(std::mem::take(&mut eras.now));
        self.stage.store(stage as u8, Release);
        WAITING.fetch_add(1, Relaxed);
    }

    /// Shaders write the stencil now: a texture whose stencil no draw wrote begins to move to the twin.
    pub(crate) fn note_shader_writes(&self) {
        if !self.tracked || self.stage() != Stage::Depth || !self.viewed() {
            return;
        }
        let mut eras = self.eras();
        if self.stage() == Stage::Depth {
            self.begin(&mut eras, Stage::ToTwin);
        }
    }

    /// A draw writes the stencil: it stays in the depth image, or begins to move back there.
    pub(crate) fn note_drawn(&self) {
        if !self.tracked || self.stage() >= Stage::ToDepth {
            return;
        }
        let mut eras = self.eras();
        match self.stage() {
            Stage::Depth => self.stage.store(Stage::Drawn as u8, Release),
            Stage::ToTwin => {
                eras.before = None;
                WAITING.fetch_sub(1, Relaxed);
                self.stage.store(Stage::Drawn as u8, Release);
            }
            Stage::TwinViews => eras.back = true,
            Stage::Twin => self.begin(&mut eras, Stage::ToDepth),
            Stage::ToDepth | Stage::DepthViews | Stage::Drawn => {}
        }
    }

    /// Finishes a move whose lists from before have all run: the views are made again on the image that has the stencil now.
    pub(crate) fn advance(&self) {
        let stage = self.stage();
        if !matches!(stage, Stage::ToTwin | Stage::ToDepth) {
            return;
        }
        let to_twin = stage == Stage::ToTwin;
        {
            let mut eras = self.eras();
            if self.stage() != stage || eras.before.as_ref().is_some_and(|era| Arc::strong_count(era) > 1) {
                return;
            }
            eras.before = None;
            self.stage.store(if to_twin { Stage::TwinViews } else { Stage::DepthViews } as u8, Release);
            WAITING.fetch_sub(1, Relaxed);
        }
        if let Some(cell) = self.cell {
            use crate::descriptor::cardrec::{changed, now::Key, work_off};
            changed(Key::Object(cell));
            // Shaders write the other image from the next stage on: no view may still be linked to this one.
            work_off();
        }
        crate::descriptor::tell_stencil_moved(self.title);
        MOVED[usize::from(!to_twin)].fetch_add(1, Relaxed);
        let resource = format_args!("{:#x}", self.title);
        if to_twin {
            tracing::info!(resource, "depth twins: stencil moved to the colour twin");
        } else {
            tracing::info!(resource, "depth twins: stencil moved back to the depth image for good, draws write it");
        }
        let mut eras = self.eras();
        if !to_twin {
            self.stage.store(Stage::Drawn as u8, Release);
        } else if std::mem::take(&mut eras.back) {
            self.begin(&mut eras, Stage::ToDepth);
        } else {
            self.stage.store(Stage::Twin as u8, Release);
        }
    }

    /// The images that hold the stencil after the lists submitted so far.
    pub(crate) fn rest(&self) -> u8 {
        self.rest.load(Acquire)
    }

    pub(super) fn set_rest(&self, holds: u8) {
        self.rest.store(holds, Release);
    }
}

/// What the lists of one submission leave of stencils, taken over once they are sent ([`super::LayoutTxn`]).
#[derive(Default)]
pub(super) struct StagedStencils(Vec<(u32, Arc<Twin>, u8)>);

impl StagedStencils {
    pub(super) fn stage(&mut self, phase: u32, twin: &Arc<Twin>, holds: u8) {
        self.0.push((phase, Arc::clone(twin), holds));
    }

    pub(super) fn accept_through(&mut self, phase: u32) {
        self.0.retain(|(p, twin, holds)| {
            let sent = *p <= phase;
            if sent {
                twin.stencil.set_rest(*holds);
            }
            !sent
        });
    }
}

/// Whether description `words` of an unordered access view name a stencil plane.
pub(crate) fn uav_names_stencil(words: Option<&[u32; 10]>) -> bool {
    words.is_some_and(|w| {
        let plane = match w[1] {
            4 => w[3],
            5 => w[5],
            _ => 0,
        };
        plane == 1 || matches!(super::pc_format(w[0]), 22 | 47)
    })
}

/// Whether description `words` of a shader view name a stencil plane.
pub(crate) fn srv_names_stencil(words: Option<&[u32; 10]>) -> bool {
    words.is_some_and(|w| {
        let plane = match w[1] {
            4 => w[6],
            5 => w[8],
            _ => 0,
        };
        plane == 1 || matches!(super::pc_format(w[0]), 22 | 47)
    })
}

/// Shader view `words` of a stencil plane as a view of its twin: the console has the stencil in green, the twin in red.
pub(crate) fn stencil_srv_on_twin(words: &[u32; 10]) -> [u32; 10] {
    const DEFAULT: u32 = 0x1688;
    const ALWAYS_SET: u32 = 1 << 12;
    let mapping = if words[2] == 0 { DEFAULT } else { words[2] };
    let mut on = *words;
    on[0] = R8_UINT;
    on[2] = (0..4).fold(ALWAYS_SET, |out, i| {
        let component = match (mapping >> (3 * i)) & 7 {
            1 => 0,
            0 | 2 => 4,
            3 => 5,
            forced => forced,
        };
        out | component << (3 * i)
    });
    match on[1] {
        4 => on[6] = 0,
        5 => on[8] = 0,
        _ => {}
    }
    on
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stencil_views_are_told_by_plane_or_format() {
        let srv = |format, dimension, plane_at: usize, plane| {
            let mut w = [0u32; 10];
            (w[0], w[1], w[plane_at]) = (format, dimension, plane);
            w
        };
        for (words, stencil) in [
            (srv(47, 4, 6, 0), true),
            (srv(22, 4, 6, 1), true),
            (srv(120, 4, 6, 0), true),
            (srv(46, 4, 6, 0), false),
            (srv(21, 4, 6, 0), false),
            (srv(44, 4, 6, 1), true),
            (srv(44, 5, 8, 1), true),
            (srv(44, 5, 6, 1), false),
        ] {
            assert_eq!(srv_names_stencil(Some(&words)), stencil, "srv {words:?}");
        }
        for (words, stencil) in [(srv(47, 4, 3, 0), true), (srv(44, 4, 3, 1), true), (srv(44, 5, 5, 1), true), (srv(45, 4, 3, 0), false)] {
            assert_eq!(uav_names_stencil(Some(&words)), stencil, "uav {words:?}");
        }
        assert!(!srv_names_stencil(None) && !uav_names_stencil(None));
    }

    #[test]
    fn a_twin_view_gives_each_component_what_the_stencil_view_gave() {
        // A stencil view reads (0, stencil, 0, 1); the twin's reads (stencil, 0, 0, 1).
        let read = |texel: [u32; 4], mapping: u32| {
            [0, 1, 2, 3].map(|i| match (mapping >> (3 * i)) & 7 {
                c @ 0..=3 => texel[c as usize],
                4 => 0,
                _ => 1,
            })
        };
        for a in 0..6u32 {
            for b in 0..6u32 {
                let mapping = 1 << 12 | a | b << 3 | ((a + 1) % 6) << 6 | ((b + 1) % 6) << 9;
                let mut words = [0u32; 10];
                (words[0], words[1], words[2], words[5], words[6]) = (47, 4, mapping, 1, 1);
                let on = stencil_srv_on_twin(&words);
                assert_eq!((on[0], on[5], on[6]), (R8_UINT, 1, 0));
                assert_eq!(read([0xa7, 0, 0, 1], on[2]), read([0, 0xa7, 0, 1], mapping), "{mapping:#x}");
            }
        }
        let on = stencil_srv_on_twin(&[47, 4, 0, 0, 0, 1, 0, 0, 0, 0]);
        assert_eq!(read([9, 0, 0, 1], on[2]), [0, 9, 0, 1], "no mapping is the default one");
    }

    fn written_by_shaders() -> StencilHome {
        let home = StencilHome::new(0, None, true);
        home.note_viewed();
        home.note_shader_writes();
        home
    }

    #[test]
    fn a_stencil_no_shader_can_write_stays() {
        let untouched = StencilHome::new(0, None, true);
        untouched.note_shader_writes();
        assert_eq!((untouched.stage(), untouched.home(), untouched.rest()), (Stage::Depth, IN_DEPTH, IN_DEPTH), "no view writes it");
        let layered = StencilHome::new(0, None, false);
        layered.note_viewed();
        layered.note_shader_writes();
        layered.note_drawn();
        assert_eq!(layered.stage(), Stage::Depth, "several subresources");
        let drawn = StencilHome::new(0, None, true);
        drawn.note_drawn();
        drawn.note_viewed();
        drawn.note_shader_writes();
        assert!(drawn.drawn() && !drawn.moving());
    }

    #[test]
    fn a_move_waits_for_every_list_from_before_it() {
        let home = StencilHome::new(0, None, true);
        let (first, second) = (home.era(), home.era());
        home.note_viewed();
        home.note_shader_writes();
        let during = home.era();
        for before in [first, second] {
            home.advance();
            assert_eq!((home.stage(), home.shows_twin(), home.moving()), (Stage::ToTwin, false, true));
            drop(before);
        }
        home.advance();
        assert_eq!((home.stage(), home.home(), home.moving()), (Stage::Twin, IN_TWIN, false), "a list from during the move leaves it in both images");
        home.note_drawn();
        home.advance();
        assert_eq!((home.stage(), home.shows_twin()), (Stage::ToDepth, true), "it waits for the lists that left it in the twin alone");
        drop(during);
        home.advance();
        assert_eq!((home.stage(), home.home()), (Stage::Drawn, IN_DEPTH));
        home.note_shader_writes();
        home.advance();
        assert!(home.drawn(), "it moves once each way");
    }

    #[test]
    fn a_draw_during_the_move_ends_it() {
        let home = written_by_shaders();
        home.note_drawn();
        assert!(home.drawn(), "no view was made again yet");
        home.advance();
        assert!(home.drawn());

        let home = written_by_shaders();
        home.eras().back = true;
        home.advance();
        assert_eq!(home.stage(), Stage::ToDepth, "a draw while the views were made on the twin");
    }
}
