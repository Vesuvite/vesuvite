//! For the report: which places of the view heap show what the card writes. A shader that picks a view by an index nobody knows can reach written memory only through such a place.
//!
//! Told by the views alone. A view that only reads memory says nothing of who writes there, so those are counted apart and not judged; so are places the title has freed, whose record is gone while the card keeps what they showed.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::sync::Mutex;

use vesuvite_gpu_abi::view_record::{NUMBERED, WORD_SHAPE};

use super::places::{Places, Words};
use super::spare::VIEW_PLACES;
use super::write::{Kind, key_in};
use crate::descriptor::stripes::read_words;
use crate::descriptor::{View, structure_address, view_of_key};
use crate::object::This;

/// The title's persistent tables lie from this place on; before it, its pool of single views.
const TABLES: u32 = 327_680;
const PARTS: [(&str, std::ops::Range<u32>); 2] = [("pool", 0..TABLES), ("persistent", TABLES..VIEW_PLACES)];
/// Views named in a run.
const NAMED: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shows {
    /// An image, through a view that writes.
    ImageStored,
    /// An image the host draws into or writes, through a view that reads.
    ImageRead,
    /// Memory, through a view that writes.
    Raw,
    Structured,
    Typed,
    /// Memory through a view that reads: not judged.
    MemoryRead,
    /// Freed by the title.
    Freed,
}

const NAMES: [&str; 7] = ["images_stored", "images_read", "raw", "structured", "typed", "memory_read_only", "freed"];
/// Those that show what the card writes.
const WRITTEN: usize = Shows::MemoryRead as usize;

/// What a view with a record `numbered` or not shows; `None` for all that the card does not write.
fn shows(view: &View, numbered: bool) -> Option<Shows> {
    if structure_address(view).is_some() {
        return None;
    }
    match view {
        View::Unordered(0, ..) => None,
        View::Unordered(..) | View::Placed(true, ..) if numbered => Some(Shows::ImageStored),
        View::Unordered(..) | View::Placed(true, ..) => Some(match Kind::of(view) {
            Kind::Raw => Shows::Raw,
            Kind::Typed => Shows::Typed,
            Kind::Structured | Kind::Constants => Shows::Structured,
        }),
        View::Placed(false, _, desc) if numbered => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            crate::resource::target_named(address, |_| ()).map(|()| Shows::ImageRead)
        }
        View::Shader(texture, _) if numbered => crate::resource::host_writes(*texture as This).then_some(Shows::ImageRead),
        View::Shader(0, _) => None,
        View::Placed(false, ..) | View::Shader(..) => Some(Shows::MemoryRead),
        View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_) => None,
    }
}

/// The places looked at that hold something, and by [`Shows`] the places and the different views in them.
#[derive(Default)]
struct Found {
    held: u32,
    places: [u32; NAMES.len()],
    views: [BTreeSet<u64>; NAMES.len()],
}

/// Reads records while others write them: takes no place and no lock C, and may be off by the few that change meanwhile.
fn look(places: &Places, range: std::ops::Range<u32>) -> Found {
    let mut found = Found::default();
    for place in range.filter(|&place| !places.is_empty(place)) {
        found.held += 1;
        let record: Words = read_words(places.handle(place));
        let key = key_in(&record);
        let shown = match key {
            None => Some(Shows::Freed),
            Some(key) => view_of_key(key).and_then(|view| shows(&view, record[WORD_SHAPE] & NUMBERED != 0)),
        };
        if let Some(shown) = shown {
            found.places[shown as usize] += 1;
            found.views[shown as usize].extend(key);
        }
    }
    found
}

/// The report's part, and the first views of what the card writes by name.
pub(super) fn line(places: &Places) -> String {
    let mut out = String::from("card_records[written:");
    for (part, range) in PARTS {
        let found = look(places, range);
        let written = |by: &dyn Fn(usize) -> usize| (0..WRITTEN).map(by).sum::<usize>();
        let _ = write!(out, " {part}=[{} of {} places held, {} views", written(&|n| found.places[n] as usize), found.held, written(&|n| found.views[n].len()));
        for (n, name) in NAMES.iter().enumerate() {
            let _ = write!(out, " {name}={}/{}", found.places[n], found.views[n].len());
        }
        out.push(']');
        for (name, views) in NAMES.iter().zip(&found.views).take(WRITTEN) {
            views.iter().for_each(|&key| name_view(part, name, key));
        }
    }
    out.push(']');
    out
}

fn name_view(part: &str, shows: &str, key: u64) {
    static SAID: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() < NAMED && said.insert(key) {
        let view = view_of_key(key);
        tracing::info!(part, shows, ?view, "view records: a place shows what the card writes (the first {NAMED} views)");
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_rig::{AT, Rig};
    use super::*;

    fn placed(unordered: bool, resource: [u32; 14], words: [u32; 10], at: u64) -> View {
        let mut desc = [0; 16];
        desc[..10].copy_from_slice(&words);
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        View::Placed(unordered, resource, desc)
    }

    /// A 64 x 64 texture of one level.
    fn texture(flags: u32) -> [u32; 14] {
        let mut words = [0; 14];
        (words[0], words[4], words[6], words[7], words[8], words[9], words[12]) = (3, 64, 64, 1 << 16 | 1, 28, 1, flags);
        words
    }

    #[test]
    fn each_place_counts_by_what_its_view_says_of_the_cards_writes() {
        const TARGET: u64 = 0x5_AA00_0000;
        let rig = Rig::new();
        let object = crate::resource::test_texture_at(TARGET, &texture(4));
        let mut buffer = [0; 14];
        (buffer[0], buffer[4]) = (1, 0x1_0000);
        let read = |at| placed(false, texture(0), [28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0], at);
        let stores = placed(true, buffer, [0, 1, 0, 0, 16, 32, 0, 0, 0, 0], AT);
        let views = [
            read(TARGET),
            read(TARGET + (1 << 20)),
            View::Unordered(object as usize, 0, None),
            stores.clone(),
            stores,
            placed(true, buffer, [39, 1, 0, 0, 16, 0, 0, 0, 1, 0], AT),
            placed(false, buffer, [0, 1, 0x1688, 0, 0, 0, 16, 32, 0, 0], AT),
            View::Constant(AT, 256),
            View::Shader(0, None),
        ];
        (0..).zip(&views).for_each(|(place, view)| rig.write(place, view));
        rig.write(20, &views[0]);
        rig.free(20);
        let found = look(&rig.all.places, 0..super::super::test_rig::PLACES);
        assert_eq!(found.places, [1, 1, 1, 2, 0, 1, 1], "{NAMES:?}");
        assert_eq!(found.views.each_ref().map(BTreeSet::len), [1, 1, 1, 1, 0, 1, 0]);
        rig.give_back(20);
        crate::resource::test_release(object);
        rig.settle();
        rig.all_given_back();
    }
}
