//! Dock view model, hit-test targets, status note kinds, and shared layout geometry constants.

use std::ops::Range;

#[allow(dead_code)]
pub(super) const DOCK_W: f32 = 580.0;
#[allow(dead_code)]
pub(super) const DOCK_H: f32 = 636.0;
#[allow(dead_code)]
pub(super) const DOCK_TOP: f32 = 200.0;
#[allow(dead_code)]
pub(super) const LIST_TOP: f32 = 98.0;
pub(super) const DOCK_LIST_H: f32 = 348.0;
pub(super) const HEADING_H: f32 = 28.0;
pub(super) const ROW_H: f32 = 40.0;
#[allow(dead_code)]
pub(super) const OPTIONS_SHOWN: usize = 6;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)]
pub(super) enum BadgeKind {
    Live,
    FrameReset,
    NextStart,
    PendingRestart,
    Env,
}

/// Interactive hit regions emitted by the dock painter and consumed by pointer navigation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)]
pub(super) enum DockHit {
    Tab(u16),
    PrevTab,
    NextTab,
    Row(u16),
    Prev(u16),
    Next(u16),
    OpenChoice(u16),
    Toggle(u16),
    Option(u16),
    DropdownBackdrop,
    Close,
    ResetTab,
    ResetYes,
    ResetNo,
}

pub(super) use super::super::menu::NoteKind;

/// A row's control at the right of the list.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub(super) enum Control {
    Switch(bool),
    #[default]
    Choice,
}

/// A laid-out section heading or setting row in the dock list viewport.
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(super) enum Line {
    Heading(String),
    Row { label: String, value: String, values: Vec<String>, control: Control, dim: bool, pending: bool, badge: Option<BadgeKind> },
}

/// Localized static strings rendered by the dock painter.
#[derive(Clone, Debug, Default)]
pub(super) struct Words {
    pub(super) buttons: [(String, char); 5],
    pub(super) reset_title: String,
    pub(super) reset_text: String,
    pub(super) yes: String,
    pub(super) no: String,
}

/// Immutable snapshot of the dock menu passed from HLE settings state to the dock painter.
#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
pub(super) struct View {
    pub(super) view_gen: u64,
    pub(super) chinese: bool,
    pub(super) title: String,
    pub(super) tabs: Vec<String>,
    pub(super) tab: usize,
    pub(super) lines: Vec<Line>,
    pub(super) picked: usize,
    pub(super) help_title: String,
    pub(super) help_text: String,
    pub(super) options: Vec<(String, bool)>,
    pub(super) choosing: Option<usize>,
    pub(super) notes: Vec<String>,
    pub(super) foot_note: Option<String>,
    pub(super) pad: bool,
    pub(super) ask_reset: bool,
    pub(super) see: u8,
    pub(super) text: f32,
    pub(super) words: Words,
    pub(super) hover: Option<DockHit>,
    pub(super) scroll: usize,
    pub(super) focus_visible: bool,
    pub(super) note_kind: NoteKind,
    pub(super) tab_keys: [String; 2],
    pub(super) dropdown_scroll: usize,
    pub(super) reset_focus_yes: bool,
}

/// Reference pixel height of a single dock list line.
#[allow(dead_code)]
pub(super) fn line_height(line: &Line) -> f32 {
    match line {
        Line::Heading(_) => HEADING_H,
        Line::Row { .. } => ROW_H,
    }
}

/// Returns the range of lines starting at `scroll` that fit inside `DOCK_LIST_H`.
#[allow(dead_code)]
pub(super) fn visible_lines(lines: &[Line], scroll: usize) -> Range<usize> {
    let start = scroll.min(lines.len());
    let mut y = 0.0f32;
    let mut end = start;
    while end < lines.len() {
        let h = line_height(&lines[end]);
        if end > start && y + h > DOCK_LIST_H + 0.5 {
            break;
        }
        y += h;
        end += 1;
    }
    start..end
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(label: &str) -> Line {
        Line::Row { label: label.into(), value: String::new(), values: Vec::new(), control: Control::Choice, dim: false, pending: false, badge: None }
    }

    #[test]
    fn visible_lines_fits_within_dock_list_height() {
        assert_eq!(visible_lines(&[], 0), 0..0);
        let mut lines = vec![Line::Heading("DISPLAY".into())];
        for i in 0..12 {
            lines.push(row(&format!("row {i}")));
        }
        // 28 + 8 * 40 = 348 <= 348, while 28 + 9 * 40 = 388 > 348.
        assert_eq!(visible_lines(&lines, 0), 0..9);
        // Starting at row 1 (8 * 40 = 320 <= 348, 9 * 40 = 360 > 348).
        assert_eq!(visible_lines(&lines, 1), 1..9);
        assert_eq!(visible_lines(&lines, 99), 13..13);
    }
}
