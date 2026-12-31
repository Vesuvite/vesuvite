//! Overlay layers drawn over the swapchain back buffer: F10 menu, F9 HUD, top pipeline progress, .veprof badge, and hotkey hint bar.

#[doc(hidden)]
pub mod compose;
mod font;
pub(crate) mod frame_split;
pub mod hud;
pub mod panels;
pub mod perf;
pub mod pointer;
pub mod ui;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// The colour of a span of text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Heading,
    Text,
    Dim,
    /// A value as it stands.
    Value,
    /// A value fixed elsewhere (by the environment).
    Fixed,
    /// "Takes effect at once".
    Now,
    /// "Takes effect at the next start".
    Later,
    /// A colour of its own (the performance panel's memory pools).
    Rgb([u8; 3]),
}

/// What a row is, which sets its height and its background.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Band {
    Plain,
    /// The panel's title row.
    Title,
    /// The row the cursor is on.
    Selected,
    /// A thin row with a line across.
    Rule,
    /// A bar graph across the row (oldest first, newest on the right) with height 0..=255 and tone; spans are ignored.
    Bars(Vec<(u8, Tone)>),
    /// A two-line row whose first span draws at 2x size while subsequent spans sit on its baseline.
    Head,
    /// A stacked horizontal meter bar `thick` px high with proportional parts (in 65535ths) and optional budget mark.
    Meter { parts: Vec<(u16, [u8; 3])>, mark: Option<u16>, thick: u8 },
}

/// Text at a column of the panel's grid.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub column: u16,
    pub text: String,
    pub tone: Tone,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub band: Band,
    pub spans: Vec<Span>,
}

/// A panel of rows on a grid `columns` characters wide (text past the edge is clipped).
#[derive(Debug, Clone, PartialEq)]
pub struct Panel {
    pub columns: u16,
    pub rows: Vec<Row>,
}

/// Columns kept clear between left text and a right-aligned value by [`Panel::fit`].
const FIT_GAP: u16 = 2;

impl Panel {
    /// Widens the panel to at least `least` columns so translated labels and right-aligned values never overlap.
    pub fn fit(mut self, least: u16) -> Self {
        let edge = self.columns;
        let width = |row: &Row, i: usize| {
            let big = if row.band == Band::Head && i == 0 { 2 } else { 1 };
            vesuvite_core::i18n::display_width(&row.spans[i].text) as u16 * big
        };
        let mut wanted = edge.max(least);
        for row in &self.rows {
            if matches!(row.band, Band::Bars(_) | Band::Meter { .. } | Band::Rule) {
                continue;
            }
            let mut spans: Vec<(u16, u16)> =
                (0..row.spans.len()).map(|i| (row.spans[i].column, row.spans[i].column + width(row, i))).collect();
            spans.sort_unstable();
            let mut reach = 0u16;
            for (start, end) in spans {
                if end == edge && start > 0 && reach > 0 {
                    // Moved out by what it lacks, it ends that far past the edge.
                    wanted = wanted.max(edge + (reach + FIT_GAP).saturating_sub(start));
                } else {
                    wanted = wanted.max(end);
                }
                reach = reach.max(end);
            }
        }
        let moved = wanted - edge;
        if moved > 0 {
            for row in &mut self.rows {
                for i in 0..row.spans.len() {
                    if row.spans[i].column + width(row, i) == edge && row.spans[i].column > 0 {
                        row.spans[i].column += moved;
                    }
                }
            }
        }
        self.columns = wanted;
        self
    }
}

/// Compositor layer slot identity shared across HUD, dock menu, pipeline progress, badge, and hint bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Layer {
    Menu = 0,
    Hud = 1,
    Top = 2,
    Badge = 3,
    Hint = 4,
}

pub(crate) const LAYERS: [Layer; 5] = [Layer::Menu, Layer::Hud, Layer::Top, Layer::Badge, Layer::Hint];

/// Per-layer visibility flag and versioned content payload.
pub(crate) struct Slot {
    pub(crate) shown: AtomicBool,
    pub(crate) panel: Mutex<Option<(u64, Content)>>,
}

/// Content held by an overlay layer: a text Panel rasterized at compose time or a pre-rendered Surface Frame.
#[derive(Clone)]
pub(crate) enum Content {
    Panel(Panel),
    Surface(Arc<ui::surface::Frame>),
}

pub(crate) static SLOTS: [Slot; 5] = [const { Slot { shown: AtomicBool::new(false), panel: Mutex::new(None) } }; 5];
static REPAINT: [AtomicBool; 5] = [const { AtomicBool::new(false) }; 5];
static DISPLAYED_GEN: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Whether any overlay layer is shown; the only atomic read on the present path while hidden.
static SHOWN: AtomicBool = AtomicBool::new(false);
/// Serializes per-slot visibility flags with SHOWN so concurrent show/hide never loses visibility.
static CHANGING: Mutex<()> = Mutex::new(());
static NUMBER: AtomicU64 = AtomicU64::new(0);

fn put(layer: Layer, panel: Panel) {
    put_content(layer, Content::Panel(panel));
}

fn put_content(layer: Layer, content: Content) {
    let slot = &SLOTS[layer as usize];
    let number = NUMBER.fetch_add(1, Ordering::Relaxed) + 1;
    let mut guard = slot.panel.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some((number, content));
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    slot.shown.store(true, Ordering::Release);
    SHOWN.store(true, Ordering::Release);
}

fn take_away(layer: Layer) {
    let slot = &SLOTS[layer as usize];
    let all_off = {
        let mut guard = slot.panel.lock().unwrap_or_else(|e| e.into_inner());
        *guard = None;
        DISPLAYED_GEN[layer as usize].store(0, Ordering::Release);
        let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
        slot.shown.store(false, Ordering::Release);
        let any = SLOTS.iter().any(|s| s.shown.load(Ordering::Acquire));
        SHOWN.store(any, Ordering::Release);
        !any
    };
    if all_off {
        compose::all_hidden();
    }
}

/// Publishes a pre-rendered premultiplied RGBA Frame on `layer`.
pub fn present_surface(layer: Layer, frame: Arc<ui::surface::Frame>) {
    put_content(layer, Content::Surface(frame));
}

/// Hides `layer` from the next present on and retires compositor resources if no layer remains shown.
pub fn withdraw(layer: Layer) {
    take_away(layer);
}

/// Flags `layer` so its owner thread repaints on the next poll (used on output or HUD-mode changes).
pub fn request_repaint(layer: Layer) {
    REPAINT[layer as usize].store(true, Ordering::Release);
}

/// Consumes and returns whether a repaint was requested for `layer`.
pub fn take_repaint(layer: Layer) -> bool {
    REPAINT[layer as usize].swap(false, Ordering::AcqRel)
}

/// Returns the surface generation last blended onto the swapchain for `layer`, or `0` if not displayed.
pub fn displayed_generation(layer: Layer) -> u64 {
    DISPLAYED_GEN[layer as usize].load(Ordering::Acquire)
}

/// Records the surface generation currently displayed on the swapchain for `layer`.
#[doc(hidden)]
pub fn mark_displayed(layer: Layer, generation: u64) {
    DISPLAYED_GEN[layer as usize].store(generation, Ordering::Release);
}

/// Returns whether all 5 displayed-generation atomics already match `gens` (lock-free steady fast path).
pub(crate) fn displayed_matches(gens: [u64; 5]) -> bool {
    gens.iter().enumerate().all(|(i, &generation)| DISPLAYED_GEN[i].load(Ordering::Acquire) == generation)
}

/// Commits presented per-layer generations without locking on unchanged slots or clobbering concurrent withdrawals.
pub(crate) fn commit_displayed(gens: [u64; 5]) {
    for (i, &generation) in gens.iter().enumerate() {
        if DISPLAYED_GEN[i].load(Ordering::Acquire) == generation {
            continue;
        }
        if generation == 0 {
            DISPLAYED_GEN[i].store(0, Ordering::Release);
            continue;
        }
        let guard = SLOTS[i].panel.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_some() {
            DISPLAYED_GEN[i].store(generation, Ordering::Release);
        }
    }
}

/// Shows `panel` on the Menu layer from the next present on.
pub fn show(panel: Panel) {
    put(Layer::Menu, panel);
}

/// Hides the Menu layer from the next present on.
pub fn hide() {
    take_away(Layer::Menu);
}

/// Shows `panel` on the Top layer from the next present on.
pub(crate) fn show_at_top(panel: Panel) {
    put(Layer::Top, panel);
}

/// Hides the Top layer from the next present on.
pub(crate) fn hide_top() {
    take_away(Layer::Top);
}

/// Whether any overlay layer is currently shown.
pub(crate) fn shown() -> bool {
    SHOWN.load(Ordering::Acquire)
}

/// Unscaled text grid cell dimensions (10x18 smoothed glyph plus 1px horizontal/bottom spacing).
const CELL_W: u32 = 12;
const GLYPH_H: u32 = 18;
/// Unscaled row heights and panel margin.
const ROW_H: u32 = 26;
const TITLE_H: u32 = 34;
const RULE_H: u32 = 12;
const MARGIN: u32 = 20;

/// Panel scale and unscaled spacing metrics.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Look {
    /// Output pixels per unscaled grid pixel (need not be integer).
    scale: f32,
    /// Outer margin between panel border and rows.
    margin: u32,
    /// Plain row height.
    row: u32,
    /// Whether a 1px border is drawn around the panel.
    border: bool,
}

impl Look {
    /// Settings menu look at an integer scale.
    fn menu(scale: u32) -> Look {
        Look { scale: scale as f32, margin: MARGIN, row: ROW_H, border: true }
    }

    /// Tighter borderless look for corner and top progress panels.
    fn corner(scale: f32) -> Look {
        Look { scale, margin: 12, row: 22, border: false }
    }

    /// Converts an unscaled length to rounded output pixels.
    fn px(&self, v: u32) -> u32 {
        (v as f32 * self.scale).round() as u32
    }
}

const BACKGROUND: [u8; 3] = ui::tokens::OBSIDIAN_900.rgb();
const BORDER: [u8; 3] = ui::tokens::OBSIDIAN_700.rgb();
const TITLE_BAND: [u8; 3] = ui::tokens::OBSIDIAN_850.rgb();
const SELECTED_BAND: [u8; 3] = ui::tokens::VES_900.rgb();
const RULE: [u8; 3] = ui::tokens::OBSIDIAN_700.rgb();
const MARK: [u8; 3] = ui::tokens::CALCITE_50.rgb();

fn tone(tone: Tone) -> [u8; 3] {
    match tone {
        Tone::Heading => ui::tokens::CALCITE_50.rgb(),
        Tone::Text => ui::tokens::CALCITE_300.rgb(),
        Tone::Dim => ui::tokens::CALCITE_500.rgb(),
        Tone::Value => ui::tokens::VES_300.rgb(),
        Tone::Fixed => ui::tokens::MAGMA_300.rgb(),
        Tone::Now => ui::tokens::VES_400.rgb(),
        Tone::Later => ui::tokens::MAGMA_400.rgb(),
        Tone::Rgb(colour) => colour,
    }
}

fn row_height(band: &Band, look: &Look) -> u32 {
    match band {
        Band::Title => TITLE_H,
        Band::Rule => RULE_H,
        Band::Bars(_) | Band::Head => 2 * look.row,
        Band::Meter { thick, .. } => u32::from(*thick) + 3,
        Band::Plain | Band::Selected => look.row,
    }
}

/// Top y offset before scaling: 1px below border when starting with a title row, otherwise margin.
fn top(panel: &Panel, look: &Look) -> u32 {
    if panel.rows.first().is_some_and(|r| r.band == Band::Title) { 1 } else { look.margin }
}

/// Unscaled panel size in pixels.
fn size(panel: &Panel, look: &Look) -> (u32, u32) {
    let width = 2 * look.margin + u32::from(panel.columns) * CELL_W;
    let height = top(panel, look) + look.margin + panel.rows.iter().map(|r| row_height(&r.band, look)).sum::<u32>();
    (width, height)
}

/// Largest integer scale at which the classic menu panel fits inside `width` x `height`, or 0 if it does not fit.
fn scale(panel: &Panel, width: u32, height: u32) -> u32 {
    let (w, h) = size(panel, &Look::menu(1));
    let mut s = (height / 1080).max(1);
    while s > 0 && (w * s > width || h * s > height) {
        s -= 1;
    }
    s
}

mod raster;
use raster::{raster, squeeze, squeeze_of};

pub(crate) use compose::enter_present;
pub(crate) use copy::record;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{Band, Layer, Panel, Row, Span, Tone, present_surface, request_repaint, shown, take_repaint, ui, withdraw};

    fn row(spans: &[(u16, &str)]) -> Row {
        Row {
            band: Band::Plain,
            spans: spans.iter().map(|&(column, text)| Span { column, text: text.into(), tone: Tone::Text }).collect(),
        }
    }

    fn columns(row: &Row) -> Vec<u16> {
        row.spans.iter().map(|s| s.column).collect()
    }

    #[test]
    fn a_panel_whose_labels_fit_keeps_its_width() {
        let panel = Panel { columns: 30, rows: vec![row(&[(0, "named by no pool"), (24, "504 MB")])] }.fit(0);
        assert_eq!(panel.columns, 30);
        assert_eq!(columns(&panel.rows[0]), [0, 24]);
    }

    #[test]
    fn a_long_label_widens_the_panel_and_moves_its_value_out() {
        let panel = Panel {
            columns: 30,
            rows: vec![row(&[(0, "não nomeada por nenhum pool"), (24, "504 MB")]), row(&[(0, "RAM"), (24, "6.3 GB")])],
        }
        .fit(0);
        // 27 columns of label, two clear, six of value.
        assert_eq!(panel.columns, 35);
        assert_eq!(columns(&panel.rows[0]), [0, 29]);
        assert_eq!(columns(&panel.rows[1]), [0, 29]);
    }

    #[test]
    fn a_title_past_the_edge_widens_the_panel() {
        let panel = Panel { columns: 40, rows: vec![row(&[(0, "Carregando cache de pipelines"), (27, "46016 / 84251")])] }
            .fit(0);
        assert_eq!(panel.columns, 44);
        assert_eq!(columns(&panel.rows[0]), [0, 31]);
    }

    #[test]
    fn the_width_does_not_fall_under_the_least_asked() {
        let panel = Panel { columns: 30, rows: vec![row(&[(0, "RAM"), (24, "6.3 GB")])] }.fit(33);
        assert_eq!(panel.columns, 33);
        assert_eq!(columns(&panel.rows[0]), [0, 27]);
    }

    #[test]
    fn a_head_rows_large_figure_counts_twice() {
        let head = Row {
            band: Band::Head,
            spans: vec![
                Span { column: 0, text: "144".into(), tone: Tone::Heading },
                Span { column: 7, text: "(288)".into(), tone: Tone::Text },
                Span { column: 13, text: "fps".into(), tone: Tone::Dim },
                Span { column: 23, text: "6.9 ms".into(), tone: Tone::Value },
            ],
        };
        let panel = Panel { columns: 29, rows: vec![head] }.fit(0);
        assert_eq!(panel.columns, 29);
    }

    #[test]
    fn layer_present_withdraw_and_repaint_flags_work() {
        let _lock = super::perf::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let frame = Arc::new(ui::surface::Frame::default());
        present_surface(Layer::Badge, frame);
        assert!(shown());
        request_repaint(Layer::Badge);
        assert!(take_repaint(Layer::Badge));
        assert!(!take_repaint(Layer::Badge));
        withdraw(Layer::Badge);
    }
}

mod copy;
