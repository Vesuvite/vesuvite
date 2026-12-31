//! Views as a list's bind may follow them. A title object that a view names can end while the bind looks: on another thread, or since the title bound the table, as a release waits for an open list for a second at most (`crate::list::releases`). [`View`] itself is a pointer that holds nothing.
//!
//! So [`view_held`] gives a buffer's view as one of the memory it shows ([`super::view_behind`]). And it gives it as long as a list lives that was live as the view ended: the title bound the table before, and the console's card reads the descriptor as it was. An image needs no view for that: its slot keeps it (`cardrec::record::links`).

use std::collections::{BTreeMap, VecDeque};

use super::cardrec::record::Shows;
use super::records::{Behind, behind};
use super::{VIEWS, View};
use crate::reclaim::HOST;

/// Views that ended, for the lists that were live then.
pub(super) struct Ended {
    /// Each with the last serial given as it ended.
    by_key: BTreeMap<u64, (u64, View)>,
    /// Those serials and the keys, in the order of the ends.
    order: VecDeque<(u64, u64)>,
}

impl Ended {
    pub(super) const fn new() -> Self {
        Self { by_key: BTreeMap::new(), order: VecDeque::new() }
    }

    /// The view under `key` is about to end; the object it names stands. With the views locked.
    pub(super) fn keep(&mut self, key: u64, view: &View) {
        let oldest_live = HOST.frontier();
        while let Some((_, key)) = self.order.pop_front_if(|(last, _)| *last < oldest_live) {
            self.by_key.remove(&key);
        }
        let last = HOST.ticket([0; 3]).recording();
        if last < oldest_live {
            return;
        }
        let Behind { view, shows, .. } = behind(view);
        if shows != Shows::Image {
            self.by_key.insert(key, (last, view));
            self.order.push_back((last, key));
        }
    }

    /// The view that ended under `key`, if a list of then lives.
    fn get(&self, key: u64) -> Option<View> {
        self.by_key.get(&key).filter(|(last, _)| *last >= HOST.frontier()).map(|(_, view)| view.clone())
    }
}

/// A view that a record names, for a bind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Held {
    /// It stands.
    Stands(View),
    /// Its object ended since a list that is live began: the view as it was. What stands at its memory now may be another's.
    Ended(View),
}

impl Held {
    pub(crate) fn view(self) -> View {
        match self {
            Self::Stands(view) | Self::Ended(view) => view,
        }
    }
}

/// The view of memory under record key `key` (`generation << 32 | i`), with no title object in it. `None`: it ended before the oldest live list began, or is one of a texture, whose slot has it. Takes the views' lock to read.
pub(crate) fn view_held(key: u64) -> Option<Held> {
    match super::view_behind(key) {
        Some(Behind { shows: Shows::Image, .. }) => None,
        Some(Behind { view, .. }) => Some(Held::Stands(view)),
        // If it ended since, it is kept by now.
        None => VIEWS.read().unwrap_or_else(|e| e.into_inner()).ended.get(key).map(Held::Ended),
    }
}
