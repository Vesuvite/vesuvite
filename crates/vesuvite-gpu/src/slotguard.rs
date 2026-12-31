//! Every build: a slot a drawn material names, null though its texture is on the card, is counted and named (`gpu.texture.bound_null`); one whose record names no memory at all, for as long as it is looked at, apart from those (`bound_unplaced`).
//!
//! A material's texture is picked by a slot number in data, so no draw notices that the slot is null: the surface is black and nothing says so. The front end tells the slots of a material's table when a draw binds it for the first time since it was written ([`bound`]); [`SETTLE`] frames later, when the drains behind that bind have run, the present looks at each once ([`frame`]). A slot that still rightly waits is looked at again later.
//!
//! What cannot be asked is never taken for right: a slot in no heap, or of a run without records, is counted as not looked at (`bound_not_checked`). A null one no streamed texture explains is looked at twice, then counted and named by what its view names: nothing anybody knows (`bound_null_untold`), or a texture object, which streams nothing and so is not in the registry, without an image (`bound_null_object_no_image`) or with one (`bound_null_object_has_image`).

use std::sync::Mutex;

use crate::descriptor::View;
use crate::descriptor::probe::{SlotSeen, Stands};
use crate::texevents::losses::{Loss, lost};

/// Frames between a bind and the look at its slots, and between two looks at one that waits.
const SETTLE: u64 = 8;
/// Slots looked at in one present at most.
const MOST: usize = 512;
/// Looks at a slot whose texture is not on the card before that is said.
const LOOKS: u8 = 40;
/// Slots kept at most: past it a bind's are counted as not looked at.
const KEPT: usize = 1 << 18;
/// Bytes between two view slots' records.
const STEP: u64 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Asked {
    slot: u64,
    due: u64,
    looks: u8,
    last: Last,
}

/// The last look at a slot. What a first look finds null may be about to be made, by a drain at work or a write under way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Last {
    None,
    /// Null, its texture on the card.
    Null,
    /// Null, and no streamed texture's ([`Look::Untold`], [`Look::Object`]).
    Open,
}

/// In the order due.
static ASKED: Mutex<std::collections::VecDeque<Asked>> = Mutex::new(std::collections::VecDeque::new());

static LOOKED_AT: vesuvite_core::FaultCounter =
    vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Count, "gpu.texture", "bound_checked").what("slots of bound materials the null check looked at (bound_null is of these)");
static NOT_LOOKED_AT: vesuvite_core::FaultCounter =
    vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Count, "gpu.texture", "bound_not_checked").what("slots of bound materials the null check had no room for, that lie in no view heap any more, or that a run without records has");

/// Since the start: slots looked at, null ones nobody can explain, slots nobody looked at; and those that wait for a look now.
pub(crate) fn totals() -> [u64; 4] {
    [LOOKED_AT.get(), crate::texevents::losses::total(Loss::BoundUntold), NOT_LOOKED_AT.get(), asked().len() as u64]
}

fn asked() -> std::sync::MutexGuard<'static, std::collections::VecDeque<Asked>> {
    ASKED.lock().unwrap_or_else(|e| e.into_inner())
}

/// A draw binds a material's texture-index table for the first time since the title wrote it: it names `slots`, numbered from the record at `base`.
pub fn bound(base: u64, slots: &[u32]) {
    let due = crate::frame::current() + SETTLE;
    let mut asked = asked();
    if asked.len() + slots.len() > KEPT {
        drop(asked);
        NOT_LOOKED_AT.add(slots.len() as u64);
        return;
    }
    asked.extend(slots.iter().map(|&n| Asked { slot: base.wrapping_add(u64::from(n) * STEP), due, looks: 0, last: Last::None }));
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Look {
    /// It shows something, or is null because the title wrote a null view there.
    Fine,
    /// A run without records: nobody knows whether it is null.
    NotAsked,
    /// Null, and nothing says what it should show.
    Untold(String),
    /// Null, its view of a texture object, or of one made for placed views, that has an image or not.
    Object { image: bool, what: String },
    /// Its texture is not on the card yet.
    Waits(String),
    Null(String),
    /// Its record names no memory: a mip slot's texture with no levels, which the title is to give some and view again.
    Unplaced,
}

fn look(seen: &SlotSeen, finished: u64) -> Look {
    match seen.null() {
        None => return Look::NotAsked,
        Some(false) => return Look::Fine,
        Some(true) => {}
    }
    let Some(view) = seen.view.as_ref() else {
        return Look::Untold(if seen.tag == 0 { "its record is gone".to_owned() } else { format!("its record's view is gone (its tag is {:#x}, its key {:#x})", seen.tag, seen.key) });
    };
    if matches!(view, View::Shader(0, _)) {
        return Look::Fine;
    }
    if crate::texevents::unplaced(view) {
        return Look::Unplaced;
    }
    let Some(known) = crate::texevents::known(view) else { return open(view, seen.stands()) };
    let sent = known.hosted.sent_with();
    // The drain that sent it has run whole once its submission finished.
    if sent == 0 || sent > finished {
        return Look::Waits(known.hosted.said());
    }
    Look::Null(format!("null, {}", known.hosted.said()))
}

/// A null slot whose `view` names no streamed texture the registry has.
fn open(view: &View, stands: Stands) -> Look {
    let view = said(view);
    match stands {
        Stands::ViewGone => Look::Untold(format!("{view}: the view is gone since")),
        Stands::NoTexture => Look::Untold(format!("{view}: it is no texture's")),
        Stands::Unknown(miss) => Look::Untold(format!("{view}: the registry has no such texture ({miss:?})")),
        Stands::NoImage(why) => Look::Object { image: false, what: format!("{view}: {why}") },
        Stands::HasImage => Look::Object { image: true, what: format!("{view}: its image is there") },
    }
}

/// What `view` names, for a line. An object by its address alone: it may be gone.
fn said(view: &View) -> String {
    let words = |words: &Option<[u32; 10]>| words.map_or_else(|| "as the object is".to_owned(), |w| format!("format {} dimension {}", w[0], w[1]));
    match view {
        View::Placed(unordered, resource, desc) => {
            let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            format!("a {} view (format {} dimension {}) of a place at {at:#x}, {}", if *unordered { "written" } else { "read" }, desc[0], desc[1], crate::texevents::losses::brief(resource))
        }
        View::Shader(object, desc) => format!("a read view ({}) of object {object:#x}", words(desc)),
        View::Unordered(object, _, desc) => format!("a written view ({}) of object {object:#x}", words(desc)),
        other => format!("{other:x?}"),
    }
}

/// A present: looks at the slots due, no heap going away meanwhile.
pub(crate) fn frame() {
    frame_at(crate::frame::current());
}

fn frame_at(now: u64) {
    let due: Vec<Asked> = {
        let mut asked = asked();
        let n = asked.iter().take(MOST).take_while(|a| a.due <= now).count();
        if n == 0 {
            return;
        }
        asked.drain(..n).collect()
    };
    let _zone = vesuvite_tracy::zone_fine!("slot guard: bound slots looked at");
    let finished = crate::host::finished();
    let mut again = Vec::new();
    let mut unplaced = Vec::new();
    let mut looked_at = 0;
    crate::descriptor::probe::with_slots(|slot| for a in due {
        let Some(seen) = slot(a.slot) else {
            NOT_LOOKED_AT.hit();
            continue;
        };
        let look = look(&seen, finished);
        looked_at += u64::from(look != Look::NotAsked);
        if a.last == Last::Open && !matches!(look, Look::Untold(_) | Look::Object { .. }) {
            lost(Loss::BoundNullSettled, || format!("slot {} ({:#x}) of a bound material: {look:?}", seen.index, a.slot));
        }
        match look {
            Look::Fine => {}
            Look::NotAsked => {
                NOT_LOOKED_AT.hit();
            }
            // A slot that keeps changing is looked at no more often than one that waits.
            Look::Untold(_) | Look::Object { .. } if a.last != Last::Open && a.looks <= LOOKS => again.push(Asked { due: now + SETTLE, looks: a.looks + 1, last: Last::Open, ..a }),
            Look::Null(_) if a.last != Last::Null && a.looks <= LOOKS => again.push(Asked { due: now + SETTLE, looks: a.looks + 1, last: Last::Null, ..a }),
            Look::Untold(what) => lost(Loss::BoundUntold, || format!("slot {} ({:#x}) of a bound material is null: {what}", seen.index, a.slot)),
            Look::Object { image, what } => lost(if image { Loss::BoundObjectNull } else { Loss::BoundObjectNoImage }, || format!("slot {} ({:#x}) of a bound material is null: {what}", seen.index, a.slot)),
            Look::Waits(_) | Look::Unplaced if a.looks < LOOKS => again.push(Asked { due: now + SETTLE, looks: a.looks + 1, last: Last::None, ..a }),
            Look::Waits(what) => lost(Loss::BoundNull, || format!("slot {} ({:#x}) of a bound material: {what} is still not on the card", seen.index, a.slot)),
            Look::Unplaced => unplaced.push((seen.index, a.slot)),
            Look::Null(what) => lost(Loss::BoundNull, || format!("slot {} ({:#x}) of a bound material: it is {what} is on the card", seen.index, a.slot)),
        }
    });
    LOOKED_AT.add(looked_at);
    say_unplaced(&unplaced);
    if !again.is_empty() {
        asked().extend(again);
    }
}

/// Counts the slots (number, record) that named no memory at every look; with the texture probe on, each with what the title's own books say of its texture now.
fn say_unplaced(slots: &[(u32, u64)]) {
    if slots.is_empty() {
        return;
    }
    let says = crate::texprobe::title_says(&slots.iter().map(|s| s.1).collect::<Vec<_>>());
    for (index, slot) in slots {
        lost(Loss::BoundUnplaced, || {
            let books = says.get(slot).map_or_else(String::new, |s| format!("; the title's books: {s}"));
            format!("slot {index} ({slot:#x}) of a bound material: its record still names no memory {} frames after the bind{books}", u64::from(LOOKS) * SETTLE)
        });
    }
}

/// [`frame`] as `times` times `SETTLE` frames after now.
#[cfg(test)]
pub(crate) fn test_settled(times: u64) {
    frame_at(crate::frame::current() + times * SETTLE);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bound_table_is_looked_at_once_its_frames_are_over() {
        let now = crate::frame::current();
        // A base no heap has: only the queue is looked at here.
        let base = 0x7777_0000_0000;
        bound(base, &[1, 4]);
        let mine = || asked().iter().filter(|a| (base..base + 0x1000).contains(&a.slot)).copied().collect::<Vec<_>>();
        assert_eq!(mine(), [base + 32, base + 128].map(|slot| Asked { slot, due: now + SETTLE, looks: 0, last: Last::None }));
        frame();
        assert_eq!(mine().len(), 2, "not due yet");
    }

    fn seen(slot: Option<u32>, view: Option<View>) -> SlotSeen {
        let key = view.as_ref().map_or(0, crate::descriptor::probe::test_key);
        SlotSeen { handle: 0x40, index: 2, tag: 0, view, key, slot }
    }

    fn flat(flags: u32) -> [u32; 14] {
        let mut words = [0; 14];
        (words[0], words[4], words[6], words[7], words[8], words[9], words[12]) = (3, 64, 64, 1 << 16 | 1, 28, 1, flags);
        words
    }

    fn placed(unordered: bool, at: u64) -> View {
        let mut desc = [0; 16];
        (desc[0], desc[1], desc[10], desc[11]) = (28, 4, at as u32, (at >> 32) as u32);
        if !unordered {
            (desc[2], desc[5]) = (0x1688, 1);
        }
        View::Placed(unordered, flat(if unordered { 4 } else { 0 }), desc)
    }

    /// A texture view at an address where the registry has none.
    fn stranger() -> View {
        placed(false, 0x5_9E00_0000)
    }

    fn untold(seen: &SlotSeen) -> String {
        match look(seen, 0) {
            Look::Untold(why) => why,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_slot_nobody_can_ask_is_never_taken_for_right() {
        use vesuvite_gpu_abi::view_record::{FIRST_VIEW_SLOT, NULL_SLOT, UNMADE_SLOT};
        for view in [None, Some(stranger()), Some(View::Shader(0, None))] {
            assert_eq!(look(&seen(None, view.clone()), 0), Look::NotAsked, "{view:?}");
            assert_eq!(look(&seen(Some(FIRST_VIEW_SLOT), view.clone()), 0), Look::Fine, "{view:?}");
        }
        for null in [NULL_SLOT, UNMADE_SLOT] {
            assert_eq!(untold(&seen(Some(null), None)), "its record is gone");
            let gone = untold(&SlotSeen { tag: 0x77, key: 0x5, ..seen(Some(null), None) });
            assert!(gone.contains("view is gone") && gone.contains("0x77"), "{gone}");
            let gone = untold(&SlotSeen { key: 0, ..seen(Some(null), Some(stranger())) });
            assert!(gone.ends_with("the view is gone since"), "{gone}");
            let unknown = untold(&seen(Some(null), Some(stranger())));
            assert!(unknown.contains("a read view (format 28 dimension 4) of a place at 0x59e000000, 64x64x1 levels 1 format 28: the registry has no such texture"), "{unknown}");
            let memory = untold(&seen(Some(null), Some(View::Constant(0x2100_0000, 256))));
            assert!(memory.ends_with("it is no texture's"), "{memory}");
            assert_eq!(look(&seen(Some(null), Some(View::Shader(0, None))), 0), Look::Fine, "null as the title wrote it");
        }
    }

    #[test]
    fn a_null_slot_of_a_texture_object_is_told_by_the_objects_image() {
        use crate::resource::{HostTexture, test_release, test_show, test_texture_at};
        const AT: u64 = 0x5_9F00_0000;
        let object = test_texture_at(AT, &flat(4));
        let views = [View::Shader(object as usize, None), placed(true, AT)];
        let slots = views.map(|view| seen(Some(vesuvite_gpu_abi::view_record::NULL_SLOT), Some(view)));
        let images = || slots.each_ref().map(|slot| match look(slot, 0) {
            Look::Object { image, what } => (image, what),
            other => panic!("{other:?}"),
        });
        for (image, what) in images() {
            assert!(!image && what.ends_with("no image is made for it yet"), "{what}");
        }
        test_show(object, (std::sync::Arc::new(HostTexture::test_image(vesuvite_gpu_abi::ImageId::from_parts(0x9F01, 1))), None));
        for (image, what) in images() {
            assert!(image && what.ends_with("its image is there"), "{what}");
        }
        test_release(object);
        assert!(untold(&slots[0]).ends_with("the view is gone since"));
    }

    #[test]
    fn a_null_slot_nobody_can_explain_is_counted_at_its_second_look_and_one_that_settled_apart() {
        let test = "slotguard::tests::a_null_slot_nobody_can_explain_is_counted_at_its_second_look_and_one_that_settled_apart";
        if !crate::test_child::run_in_isolated_child_with("VSV_TEST_SLOTGUARD_COUNTS", test, |_| ()) {
            return;
        }
        use crate::texevents::losses::total;
        // Records of zeros: null, and of no view.
        let records: &'static mut [[u32; 8]] = Box::leak(vec![[0; 8]; 5].into_boxed_slice());
        let start = (records.as_ptr() as u64).next_multiple_of(STEP);
        crate::descriptor::test_register(Box::leak(crate::descriptor::test_view_heap_at(start, 4)));
        let counts = || [LOOKED_AT.get(), NOT_LOOKED_AT.get(), total(Loss::BoundUntold), total(Loss::BoundNullSettled)];
        let before = counts();
        let since = || std::array::from_fn::<u64, 4, _>(|i| counts()[i] - before[i]);
        bound(start, &[1, 2, 9]);
        test_settled(1);
        assert_eq!(since(), [2, 1, 0, 0], "looked at, in no heap; what is null may be about to be written");
        let slot_word = (start + STEP + 4 * vesuvite_gpu_abi::view_record::WORD_SLOT as u64) as *mut u32;
        // SAFETY: the test's own record.
        unsafe { slot_word.write_volatile(vesuvite_gpu_abi::view_record::FIRST_VIEW_SLOT) };
        test_settled(2);
        assert_eq!(since(), [4, 1, 1, 1], "one stays null and one shows something now");
        test_settled(3);
        assert_eq!(since(), [4, 1, 1, 1], "each is counted once");
    }
}
