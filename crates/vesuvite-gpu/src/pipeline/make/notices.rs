//! What the top of the screen says for a while where no batch of pipelines counts: that a full card slows the game down, and what is odd about the whole run. One at a time, and each for its full time: a batch in its place, or the other notice, takes nothing off it.

use std::time::{Duration, Instant};

use crate::overlay::{Band, Panel, Row, Span, Tone};
use vesuvite_core::i18n::{char_width, display_width};

/// How long a notice stands: long enough to be seen, and out of the picture after.
pub(super) const NOTICE_FOR: Duration = Duration::from_secs(60);
/// A row's most columns: it fits a screen 1280 wide at twice the size and more.
const COLUMNS: usize = 56;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Which {
    /// A full card, by the number of its event (`crate::cardmem::moved`).
    Card(u64),
    Run,
}

/// The notice that stands now, and when it goes if nothing comes between.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Standing {
    pub(super) which: Which,
    pub(super) says: [String; 2],
    pub(super) ends: Instant,
}

#[derive(Debug)]
pub(super) struct Notices {
    /// The time each still has to stand; the card's with its event.
    run: Duration,
    card: (u64, Duration),
    /// The one on the screen, and until when its time is taken off.
    on: Option<(Which, Instant)>,
    /// The run's comes once more behind a later batch: the first may have been over before anybody looked.
    run_again: bool,
}

impl Notices {
    pub(super) fn new() -> Self {
        Self { run: NOTICE_FOR, card: (0, Duration::ZERO), on: None, run_again: true }
    }

    fn time_passes(&mut self, now: Instant) {
        let Some((which, since)) = &mut self.on else { return };
        let stood = now.saturating_duration_since(std::mem::replace(since, now));
        let left = if *which == Which::Run { &mut self.run } else { &mut self.card.1 };
        *left = left.saturating_sub(stood);
    }

    /// The notice for the free place. The one that stands stays to its end; else the card's goes first.
    pub(super) fn stands(&mut self, card: Option<(u64, [String; 2])>, run: Option<[&'static str; 2]>, now: Instant) -> Option<Standing> {
        self.time_passes(now);
        if let Some((number, _)) = card.as_ref().filter(|(number, _)| *number != self.card.0) {
            self.card = (*number, NOTICE_FOR);
            self.on = self.on.filter(|(which, _)| *which == Which::Run);
        }
        let run = run.filter(|_| !self.run.is_zero());
        let card = card.filter(|_| !self.card.1.is_zero());
        let run_stays = run.is_some() && self.on.is_some_and(|(which, _)| which == Which::Run);
        let (which, says, left) = match (card, run) {
            (Some((number, says)), _) if !run_stays => (Which::Card(number), says, self.card.1),
            (_, Some(says)) => (Which::Run, says.map(str::to_owned), self.run),
            _ => {
                self.on = None;
                return None;
            }
        };
        self.on = Some((which, now));
        Some(Standing { which, says, ends: now + left })
    }

    /// A batch's counts take the place.
    pub(super) fn hidden(&mut self, now: Instant) {
        self.time_passes(now);
        self.on = None;
        if self.run.is_zero() && std::mem::take(&mut self.run_again) {
            self.run = NOTICE_FOR;
        }
    }
}

/// `text` in rows of at most `columns`, broken between words, or between the signs of a script without spaces; a mark stays with what it ends.
fn wrapped(text: &str, columns: usize) -> Vec<String> {
    let mut pieces: Vec<(bool, String)> = Vec::new();
    for word in text.split(' ').filter(|word| !word.is_empty()) {
        // What stands before the sign: nothing of this word, a sign wide or narrow.
        let mut before: Option<bool> = None;
        for sign in word.chars() {
            let wide = char_width(sign) == 2;
            let clings = matches!(sign, '.' | ',' | ';' | ':' | '!' | '?' | '，' | '。' | '；');
            match pieces.last_mut() {
                Some((_, piece)) if clings || !wide && before == Some(false) => {
                    if before.is_none() {
                        piece.push(' ');
                    }
                    piece.push(sign);
                }
                _ => pieces.push((before.is_none(), sign.to_string())),
            }
            before = Some(wide);
        }
    }
    let mut rows: Vec<String> = Vec::new();
    for (space, piece) in pieces {
        match rows.last_mut() {
            Some(row) if display_width(row) + usize::from(space) + display_width(&piece) <= columns => {
                if space {
                    row.push(' ');
                }
                row.push_str(&piece);
            }
            _ => rows.push(piece),
        }
    }
    rows
}

/// What is so, and what can be done or why.
pub(crate) fn notice_panel([what, why]: [&str; 2]) -> Panel {
    let rows = [(what, Tone::Later), (why, Tone::Text)]
        .into_iter()
        .flat_map(|(text, tone)| wrapped(text, COLUMNS).into_iter().map(move |text| Row { band: Band::Plain, spans: vec![Span { column: 0, text, tone }] }))
        .collect();
    Panel { columns: 40, rows }.fit(40)
}

#[cfg(test)]
#[path = "notices_tests.rs"]
mod tests;
