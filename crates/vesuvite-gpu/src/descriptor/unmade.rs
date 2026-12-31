//! What lists that pick buffers of the view heap by index get at their submission, as the console reads each record when the list runs: every buffer the heap's records name, those the title wrote since the last bind among them.
//!
//! **Why it waits for the submission.** Such a program reads the card's copy of the view heap as the submission leaves it, so what the heap names at the bind says nothing yet. A bind notes that its list picks ([`HostList::note_picks_records`]). Here each such list gets the heap's buffers once, on one thread: at the bind, all helpers wanted the locks of the views and of the set at the same time. What a record names in between stays by itself: memory and places wait for every live list (`crate::shadow::leave_memory`, `cardrec::write::later`), and a freed slot keeps its copy until it goes back to the title's pool. Only a pick that may store is told at the bind too, as later binds of its list ask what the list writes.
//!
//! **Where the refreshes stand.** Behind the list's own steps. What its shaders and the card's copies write is refreshed by whoever declares it, ahead of the declaration (`Shadow::gpu_writes`), and from there on a refresh leaves those bytes alone (`Shadow::update`), so none lays older bytes over them. A title copy done in title memory is another matter: a pick ahead of it must have the bytes from before it, and one behind it those from after. So a list that picked is told ahead of the copy ([`before_title_copy`]) and once more at its submission.
//!
//! **Barriers.** None is made here or was at the bind: the refreshes are uploads ahead of the submission's first list, and between two uses on the card stand the title's own barriers.

use super::cardrec::at_bind;
use crate::host::HostList;

/// Has each of `lists` that picks through records use every buffer of the view heap; before the submission's hazards are looked for, which are found by the lists' refreshes, and again after each wait for one. What joins later than that, while the submission is prepared, [`at_bind::use_late_copies`] has them use.
pub(crate) fn before_submission<'a>(lists: impl Fn() -> Vec<&'a HostList>) {
    let picks: Vec<&HostList> = lists().into_iter().filter(|list| list.picks_records()).collect();
    if !picks.is_empty() {
        crate::draw::records_report::picks_at_submission(picks.len(), || at_bind::refresh_picked_of(&picks));
    }
}

/// A title copy is about to be recorded into `list`. If the list picked since the last one, it gets the buffers it can pick here: the copy then sees what it must not overtake, and what a later pick reads is refreshed again behind it.
pub(crate) fn before_title_copy(list: &HostList) {
    if list.take_untold_picks() {
        at_bind::refresh_picked_buffers(list, at_bind::buffers_picked_stored(list));
        at_bind::picks_again_behind_a_copy(list);
    }
}
