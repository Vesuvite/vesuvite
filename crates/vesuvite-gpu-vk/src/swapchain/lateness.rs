//! Why the driver confirms a held picture later than was planned: the way of each pair, taken apart. It is only written down, nothing is steered by it.
//! The parts add up, but for the rounding to microseconds: woke + handed + card + after = (real confirmed - generated confirmed) - the hold that was planned.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use vesuvite_gpu_abi::{Lateness, Shows};

/// Pictures under way at most: while a window is hidden none may ever be confirmed.
const MOST: usize = 32;

struct Picture {
    id: u64,
    real: bool,
    mark: u64,
    /// The hold that was planned; only for a real picture that went at its time.
    planned: Option<Duration>,
    handed: Option<Instant>,
    returned: Option<Instant>,
    /// When the card was through with it, by the card's own clock.
    card: Option<Instant>,
    /// When our thread that waits for the card knew that.
    woke: Option<Instant>,
    confirmed: Option<Instant>,
}

#[derive(Default)]
pub(super) struct Ways {
    pictures: VecDeque<Picture>,
    sums: Lateness,
}

/// `a - b` in microseconds.
fn us(a: Instant, b: Instant) -> i64 {
    a.saturating_duration_since(b).as_micros() as i64 - b.saturating_duration_since(a).as_micros() as i64
}

impl Ways {
    /// The next picture, whether or not its work could be sent: each keeps its place, so that no two of different frames stand beside each other. The card says `mark` when it is through.
    pub(super) fn follows(&mut self, id: u64, shows: Shows, mark: u64) {
        if self.pictures.len() == MOST {
            self.drop_first(1);
        }
        self.pictures.push_back(Picture { id, real: shows == Shows::Real, mark, planned: None, handed: None, returned: None, card: None, woke: None, confirmed: None });
    }

    fn of(&mut self, id: u64) -> Option<&mut Picture> {
        self.pictures.iter_mut().find(|p| p.id == id)
    }

    /// The driver is called with the picture now.
    pub(super) fn handed(&mut self, id: u64, at: Instant, planned: Option<Duration>) {
        if let Some(picture) = self.of(id) {
            (picture.handed, picture.planned) = (Some(at), planned.filter(|_| picture.real));
        }
    }

    /// The call is over; a picture that was not taken is never confirmed, and its pair stays unknown.
    pub(super) fn returned(&mut self, id: u64, at: Instant, taken: bool) {
        if let Some(picture) = self.of(id).filter(|_| taken) {
            picture.returned = Some(at);
        }
        self.add_up();
    }

    /// `card` is `None` when the card's own time could not be read.
    pub(super) fn through(&mut self, mark: u64, card: Option<Instant>, woke: Instant) {
        if let Some(picture) = self.pictures.iter_mut().find(|p| p.mark == mark) {
            (picture.card, picture.woke) = (card, Some(woke));
        }
        self.add_up();
    }

    /// Only for a picture that was confirmed by itself: of several told at once no moment is known.
    pub(super) fn confirmed(&mut self, id: u64, at: Instant) {
        if let Some(picture) = self.of(id) {
            picture.confirmed = Some(at);
        }
        self.add_up();
    }

    fn drop_first(&mut self, count: usize) {
        self.sums.missed += self.pictures.drain(..count).filter(|p| p.planned.is_some()).count() as u64;
    }

    /// Adds each pair of which all is known; those before it are given up, as confirmations come in order.
    fn add_up(&mut self) {
        while let Some((at, way)) = (1..self.pictures.len()).find_map(|i| Some((i, way(&self.pictures[i - 1], &self.pictures[i])?))) {
            self.drop_first(at - 1);
            self.pictures.drain(..2);
            let sums = &mut self.sums;
            sums.measured += 1;
            sums.woke_us += way.woke;
            sums.handed_us += way.handed;
            sums.card_us += way.card;
            sums.card_times += u64::from(way.card > 0);
            sums.after_us += way.after;
            sums.after_squares_us += (way.after * way.after) as u64;
            sums.call_us += way.call;
        }
    }

    pub(super) fn take(&mut self) -> Lateness {
        std::mem::take(&mut self.sums)
    }
}

struct Way {
    woke: i64,
    handed: i64,
    card: i64,
    after: i64,
    call: i64,
}

fn way(generated: &Picture, real: &Picture) -> Option<Way> {
    if generated.real || !real.real || generated.returned.is_none() {
        return None;
    }
    // From when each could be seen: with the driver, and the card through with it.
    let first = generated.handed?.max(generated.card?);
    let (handed, card) = (real.handed?, real.card?);
    let woke = generated.woke?;
    let after = |picture: &Picture, from: Instant| Some(us(picture.confirmed?, from));
    Some(Way {
        woke: us(woke, first),
        handed: us(handed, woke + real.planned?),
        card: us(card, handed).max(0),
        after: after(real, handed.max(card))? - after(generated, first)?,
        call: us(real.returned?, handed),
    })
}
