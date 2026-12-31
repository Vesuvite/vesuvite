//! The buffer copies behind root, vertex and index views and behind buffer copies: which one, and where in it, at the call and as the packet's run takes it.

use super::slots::{Backing, Would};
use super::tables::{Judged, judged};
use super::told::{Case, Kind, N, Skipped, Weight, add, differs, explained, skip};
use super::{Ran, Sheet, in_run, on};
use crate::fixed::{CardAt, card_of};
use crate::shadow::{Peeked, Shadow, peek};

/// What names title memory by its address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Use {
    Root,
    /// A vertex or index view.
    Input,
    Copy,
}

/// The addresses that one call names.
pub(super) struct Views {
    views: Vec<(u64, Would, Option<u64>)>,
    _weight: Weight,
}

/// An address that the last packet of its use to name it bound.
pub(super) struct Viewed {
    would: Would,
    /// Of a root view: the title's own address, if the card had its memory there at the call. Slot lists do not ask for that, draws of records do.
    placed: Option<u64>,
    /// The number of the packet that bound it.
    number: u64,
    told: bool,
}

impl Views {
    /// None if too much is kept.
    pub(super) fn at_call(by: Use, views: impl Iterator<Item = (u64, u64)>) -> Option<Self> {
        let views: Vec<_> = views.map(|(address, len)| (address, would(by, address, len), placed_at(by, address, len))).collect();
        let weight = Weight::of(size_of_val(&*views))?;
        Some(Self { views, _weight: weight })
    }
}

fn placed_at(by: Use, address: u64, len: u64) -> Option<u64> {
    match card_of(address, len) {
        CardAt::Final(card) if by == Use::Root => Some(card),
        _ => None,
    }
}

fn would(by: Use, address: u64, len: u64) -> Would {
    let is = |shadow: &Shadow| Would::Is(Backing::buffer(shadow, address, 0));
    // A draw asks the fed heap ahead of all others.
    if by != Use::Copy
        && let Some(fed) = crate::heapfeed::copy_holding(address, len)
    {
        return is(fed);
    }
    match peek(address, len) {
        Peeked::Copy(shadow) => is(&shadow),
        Peeked::Unmade => Would::Something(Skipped::ViewUnmade),
        Peeked::Refused => Would::Is(Backing::Null("no copy of its memory")),
    }
}

impl Ran {
    pub(super) fn named(&mut self, by: Use, named: Views) {
        let number = self.epoch;
        self.views.extend(named.views.into_iter().map(|(address, would, placed)| ((by, address), Viewed { would, placed, number, told: false })));
    }
}

/// The title let go of a small buffer while recordings were under way.
pub(crate) fn small_released() {
    add(N::SmallReleased, 1);
}

/// A buffer goes as one that nobody can name.
pub(crate) fn let_go() {
    add(N::LetGo, 1);
}

/// The run of a packet takes the title memory at `address` that the packet names, for `by`: whatever small buffer stood there at the call must stand.
#[inline]
pub(crate) fn asked(by: N, address: u64) {
    if on() {
        in_run(|sheet, ran| gone(sheet, ran, by, address, ran.epoch));
    }
}

/// [`asked`] for a lookup, which may also be for a view in a heap: that names what stands at the run, and no buffer beside it was let go of.
#[inline]
pub(crate) fn looked_up(address: u64) {
    if on() && !crate::resource::buffer_step_viewed(address) {
        asked(N::AskedLookups, address);
    }
}

/// Whether the buffer at `address` that a packet recorded at `number` names was let go of since; told once for each address of a recording.
fn gone(sheet: &Sheet, ran: &mut Ran, by: N, address: u64, number: u64) -> bool {
    add(by, 1);
    let missed = crate::list::named::missed(address, number);
    if missed && ran.told.insert((Kind::Unnamed, address)) {
        differs(Kind::Unnamed, || Case { place: sheet.place(ran), field: format!("a title buffer ({by:?})"), call: "one that stood".into(), run: "let go of since".into(), address });
    }
    missed
}

/// The run of a packet takes `shadow` for the title memory at `address`.
#[inline]
pub(crate) fn viewed(by: Use, address: u64, shadow: Option<&Shadow>) {
    if on() {
        let run = shadow.map_or(Backing::Null("no copy of its memory"), |shadow| Backing::buffer(shadow, address, 0));
        in_run(|sheet, ran| compare(sheet, ran, by, address, run, None));
    }
}

/// The run of a draw of records takes the memory of the root view at `address` where the title has it, at `card`.
#[inline]
pub(crate) fn placed(address: u64, card: u64) {
    if !on() {
        return;
    }
    // As a draw of slot lists finds it, for one whose call found it so.
    let copy = crate::heapfeed::copy_holding(address, 1).cloned().or_else(|| match peek(address, 1) {
        Peeked::Copy(copy) => Some(copy),
        Peeked::Unmade | Peeked::Refused => None,
    });
    let run = copy.filter(|copy| copy.gpu(address) == card).map_or(Backing::Card(card), |copy| Backing::buffer(&copy, address, 0));
    in_run(|sheet, ran| compare(sheet, ran, Use::Root, address, run, Some(card)));
}

fn compare(sheet: &Sheet, ran: &mut Ran, by: Use, address: u64, run: Backing, placed: Option<u64>) {
    let place = sheet.place(ran);
    let bound = ran.views.get(&(by, address)).map_or(ran.epoch, |view| view.number);
    if gone(sheet, ran, N::AskedViews, address, bound) {
        return;
    }
    let Some(view) = ran.views.get_mut(&(by, address)) else {
        skip(Skipped::ViewUnbound, 1);
        return;
    };
    let stays = placed.is_some() && placed == view.placed;
    let judged = if stays { Judged::Same } else { judged(&view.would, Some(run)) };
    add(N::RootViewsPlaced, u64::from(stays));
    if by == Use::Root && matches!(judged, Judged::Same | Judged::Other(_)) {
        add(N::RootViews, 1);
    }
    match judged {
        Judged::Same => add(N::Views, 1),
        Judged::Explained(why, note) => explained(why, || Case { place, field: format!("the memory of a view or copy ({by:?}); {note}"), call: "another".into(), run: run.said(), address }),
        Judged::Not(why) => skip(why, 1),
        Judged::Other(call) => {
            add(N::Views, 1);
            if !std::mem::replace(&mut view.told, true) {
                differs(Kind::View, || Case {
                    place,
                    field: format!("the memory of a view or copy ({by:?})"),
                    call: call.map_or_else(|| "a copy not made yet".into(), Backing::said),
                    run: run.said(),
                    address,
                });
            }
        }
    }
}
