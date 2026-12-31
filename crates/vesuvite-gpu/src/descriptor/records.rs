#[allow(unused_imports)]
use super::*;

/// Texture objects without a host copy of which a view was written ([`left_to_submission`]): the next submission looks at them.
static LEFT: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// A view of texture `resource`, which has no host copy, was written. The next submission makes the copy and sends its fill, both ahead of its lists, if the title fills it and has stated it written or if many views wait for it ([`make_waiting`], `Host::object_send`). `resource` is not followed here: a call that copies a view holds nothing of its object.
pub(crate) fn left_to_submission(resource: usize) {
    LEFT.lock().unwrap_or_else(|e| e.into_inner()).push(resource);
}

/// A view was written at `handle`, in the title's call that did. A table's fill has the image of a view made that has none yet, but a shader that picks the view from the view heap by index asks nobody. So of such a view there:
/// - a texture the title fills, of which it stated the bytes before: its host copy is made for the next submission. If the statement comes behind the view, that makes it (`crate::resource::host_copy_stated`); without one the view stays null, which reads the zeros the copy would hold. So one of the two finds the other: the view is listed before the submission asks for the statement, and that is noted before it asks for views;
/// - a placed view of a texture for shaders to read: the texture made for such views, which the lookup itself holds, gets its image now. Where it may show the title's texture the host writes there, in another format, the submission makes what it shows then ([`read_view_image`]);
/// - a placed view shaders write gets its image from its first use other than by index, as it did with slot lists: until then it is null, and counted here;
/// - so does a texture object the host writes, unless more than 64 places have a view of it: then the submission makes it (`crate::resource::host_copy_viewed`). The round over the numbers counts its views (`cardrec::report`).
pub(super) fn made_for_picks(handle: u64) {
    if !cardrec::waits_for_its_image(handle) {
        return;
    }
    match view(handle) {
        Some(View::Shader(r, _) | View::Unordered(r, ..)) => left_to_submission(r),
        Some(View::Placed(true, ..)) => _ = WRITTEN_WITHOUT.hit(),
        Some(view @ View::Placed(false, resource, desc)) => match host::placed_names(&view, |_| ()) {
            Some(host::PlacedNames::Cast((), _)) => LEFT_READS.lock().unwrap_or_else(|e| e.into_inner()).push(handle),
            Some(host::PlacedNames::Own(_)) if !own_image(&resource, &desc) => not_made(handle, &view),
            // One of the title's events is shown by its upload.
            _ => {}
        },
        _ => {}
    }
}

/// Places of the title's view heap with a placed view for shaders to read that may show the title's texture at its address: the next submission has its image made.
static LEFT_READS: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

/// Makes the image of the texture made for placed views of description `resource`, which the lookup holds. Whether there is one.
fn own_image(resource: &[u32; 14], desc: &[u32; 16]) -> bool {
    crate::resource::texture_at(host::placed_address(desc), resource).is_some_and(|own| crate::resource::host_side(own.this()).is_some())
}

/// Has the image made that the placed view at `handle` shows shaders, if one still waits there: looked up anew, as another texture may lie at its address by now. The title's texture is followed only under the lock of a table it leaves before it is freed.
fn read_view_image(handle: u64) {
    if !cardrec::waits_for_its_image(handle) {
        return;
    }
    let Some(view @ View::Placed(false, resource, desc)) = view(handle) else { return };
    let made = match host::placed_names(&view, |written| (written as usize, crate::resource::cell_of(written).map(|cell| cell.id()))) {
        // The title's texture is gone since. The address is one of the title's events now, and only the write of a view has their texture made.
        Some(host::PlacedNames::Event) => {
            if crate::texevents::find(&view).is_err() {
                not_made(handle, &view);
            }
            return;
        }
        Some(host::PlacedNames::Cast((written, Some(cell)), format)) => crate::resource::cast_made_of(written as This, cell, format),
        _ => false,
    };
    if !made && !own_image(&resource, &desc) {
        not_made(handle, &view);
    }
}

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

pub(crate) static WRITTEN_WITHOUT: FaultCounter = FaultCounter::new(FaultKind::Count, "gpu.cardrec", "written_views_without_image")
    .what("writes of a placed view shaders write into the view heap while it had no image: what a shader that picks it by index writes is lost until a table's fill or a bind uses it");
pub(crate) static READ_NOT_MADE: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.cardrec", "read_views_not_made")
    .what("placed views shaders read, in the view heap, whose image could not be made: a shader that picks one by index reads zeros");

fn not_made(handle: u64, view: &View) {
    let count = READ_NOT_MADE.hit();
    if should_warn_pow2(count) {
        tracing::error!(handle = format_args!("{handle:#x}"), ?view, count, "view records: a placed view has no image, shaders that pick it by index find null (counted; said at each count that doubles)");
    }
}

/// Diagnostics, since the start: what the title's statements made.
/// Slots made at
/// the write of a shader view the title placed at an object's memory, and
/// those of them the host made no view for; host copies of textures the
/// title fills made at a view's write because the title had stated them
/// written, and such views found by a slot made inside a drain (left to
/// the next submission); host copies made at a statement because slots
/// waited for them.
#[cfg(feature = "diagnostics")]
pub(crate) static MAKINGS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
#[cfg(feature = "diagnostics")]
pub(crate) const PLACED_AT_WRITE: usize = 0;
#[cfg(feature = "diagnostics")]
pub(crate) const PLACED_AT_WRITE_NULL: usize = 1;
#[cfg(feature = "diagnostics")]
pub(crate) const COPY_AT_WRITE: usize = 2;
#[cfg(feature = "diagnostics")]
pub(crate) const COPY_LEFT_BY_DRAIN: usize = 3;
#[cfg(feature = "diagnostics")]
pub(crate) const COPY_AT_STATEMENT: usize = 4;

/// The report's line of [`MAKINGS`] (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn makings_line() {
    let [placed, null, write, drain, statement] = MAKINGS.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
    tracing::debug!(
        "texture views made at the title's statements since the start: {placed} slots made at the write of a view \
         placed at an object's memory ({null} of them null: the host made no view); host copies of textures the \
         title fills made because the title had stated them written: {write} at a view's write ({drain} more found \
         by a slot made inside a drain and left to the next submission), {statement} at the statement for slots \
         that waited"
    );
}

/// Makes the images that views written since the last call left to this submission ([`left_to_submission`], [`LEFT_READS`]). Called before a submission runs, by the thread that submits, and before that takes the queued fills.
pub(crate) fn make_waiting() {
    let mut left = std::mem::take(&mut *LEFT.lock().unwrap_or_else(|e| e.into_inner()));
    left.sort_unstable();
    left.dedup();
    for resource in left {
        crate::resource::host_copy_viewed(resource as This);
    }
    let reads = std::mem::take(&mut *LEFT_READS.lock().unwrap_or_else(|e| e.into_inner()));
    reads.into_iter().for_each(read_view_image);
}

pub(super) fn record(handle: u64, view: View) {
    if write_record(handle, view) {
        made_for_picks(handle);
    }
}

/// Writes `view`'s record at `handle` and has nothing made for it. False
/// for no slot.
pub(super) fn write_record(handle: u64, view: View) -> bool {
    if handle == 0 {
        return false;
    }
    let key = key_for(&view);
    cardrec::write::view(handle, &view, key, |store| store());
    true
}

/// Says which title buffers `view` may ask for, before a record of it can be read ([`crate::resource::buffer_viewed`]); every kind of view says so here.
fn names_buffers(view: &View) {
    use crate::resource::{buffer_bytes, buffer_viewed};
    let object = |resource: usize| {
        if let Some((start, _)) = buffer_bytes(resource as crate::object::This) {
            buffer_viewed(start as u64);
        }
    };
    let bytes = || {
        if let Some((start, _)) = host::buffer_range(view) {
            buffer_viewed(start);
        }
    };
    match view {
        View::Constant(address, _) => buffer_viewed(*address),
        View::Shader(resource, _) => {
            object(*resource);
            bytes();
        }
        View::Unordered(resource, counter, _) => {
            object(*resource);
            object(*counter);
            bytes();
        }
        View::Placed(_, resource, desc) => {
            if resource[0] == 1 {
                buffer_viewed(u64::from(desc[10]) | u64::from(desc[11]) << 32);
                bytes();
            }
        }
        View::Sampler(_) | View::ConsoleSampler(_) => {}
    }
}

/// The key that names `view`, as every record of it holds it.
pub(super) fn key_for(view: &View) -> u64 {
    names_buffers(view);
    let [i, generation] = words_for(view.clone());
    u64::from(generation) << 32 | u64::from(i)
}

/// Table entries whose view a release ended ([`forget`]): the last
/// [`ENDED_LOG`] of them as (count after it, entry), and in [`ENDED_COUNT`]
/// how many there were. For what keeps, from one frame to the next, what a
/// slot's view reads without a draw naming the slot (`crate::draw`'s pass
/// over the buffer views shaders pick by index): it hears of a release
/// here.
pub(super) static ENDED: std::sync::Mutex<std::collections::VecDeque<(u64, u32)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
pub(super) static ENDED_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Entries [`ENDED`] keeps: after more releases than this between two asks,
/// the asker is told that it does not have them all.
pub(super) const ENDED_LOG: usize = 1 << 14;

/// How many table entries releases have ended so far. A record read after
/// this count names a view a later release ends only with a later count.
pub(crate) fn ended_count() -> u64 {
    ENDED_COUNT.load(std::sync::atomic::Ordering::SeqCst)
}

/// The table entries whose views releases ended with counts in
/// `(after, upto]`; `None` if the log no longer has them all.
pub(crate) fn ended_in(after: u64, upto: u64) -> Option<Vec<u32>> {
    if upto <= after {
        return Some(Vec::new());
    }
    let log = ENDED.lock().unwrap_or_else(|e| e.into_inner());
    if log.front().is_none_or(|e| e.0 > after + 1) {
        return None;
    }
    Some(log.iter().rev().skip_while(|e| e.0 > upto).take_while(|e| e.0 > after).map(|e| e.1).collect())
}

/// The table entry the record at `handle` names, if it names one: a view of
/// a resource object, which that resource's release ends ([`forget`]). A
/// view its record holds whole is of no resource object.
pub(crate) fn entry_at(handle: u64) -> Option<u32> {
    if handle == 0 {
        return None;
    }
    let [tag, i, generation] = read_key(handle, false);
    (tag == VIEW_TAG && generation >> KIND_SHIFT == 0).then_some(i)
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    let mut views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    // Under the views' lock, after the generation is changed: a record read
    // after a count names no view this release ended at or before it.
    let mut ended = ENDED.lock().unwrap_or_else(|e| e.into_inner());
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.retire_entry(i, &view, generation);
        if ended.len() == ENDED_LOG {
            ended.pop_front();
        }
        // (The count is given under the log's lock: the log's are in order.)
        ended.push_back((ENDED_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1, i));
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
pub(super) fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            if generation == 0 {
                return None;
            }
            let idx = i as usize;
            if idx < VIEW_PAGES_MAX * VIEW_PAGE {
                return view_slot_read(idx, generation);
            }
            let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
            let (view, current) = views.list.get(idx)?;
            (*current == generation).then(|| view.clone())
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED | MIP => placed_of(i, generation),
        _ => None,
    }
}

/// Whether record key `key` (`generation << 32 | i`) names a view: `view_of_key(key).is_some()` without the decode.
pub(crate) fn key_alive(key: u64) -> bool {
    let (i, generation) = (key as u32, (key >> 32) as u32);
    match generation >> KIND_SHIFT {
        0 => {
            if generation == 0 {
                return false;
            }
            let idx = i as usize;
            if idx < VIEW_PAGES_MAX * VIEW_PAGE {
                return view_slot_alive(idx, generation);
            }
            let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
            views.list.get(idx).is_some_and(|(_, current)| *current == generation)
        }
        CONSTANT => true,
        PLACED | MIP => shape_at((payload(i, generation) >> PLACED_ADDRESS_BITS) as usize).is_some(),
        _ => false,
    }
}

/// The view record key `key` (`generation << 32 | i`) names.
pub(crate) fn view_of_key(key: u64) -> Option<View> {
    view_at(key as u32, (key >> 32) as u32)
}

/// A view with no title object left to follow ([`view_behind`]).
pub(crate) struct Behind {
    /// Of a buffer: the view of its memory by address, whatever the title wrote. Of an image: as the title wrote it, and its pointer is only a name.
    pub(crate) view: View,
    pub(crate) shows: cardrec::record::Shows,
    /// The object of an image.
    pub(crate) cell: Option<std::sync::Arc<crate::resource::ObjectCell>>,
}

/// [`view_of_key`] for whoever is no call of the title's and no open list, so that no release waits for it: the object behind the view may be freed on another thread as soon as the view was looked up. Here it is looked up and followed under the views' lock, which [`forget`] takes before the object is freed, and nothing that is given points at it.
///
/// Under the lock only plain fields are read: no other lock is taken and nothing is dropped, as a second look at the views behind a release that waits would never end.
pub(crate) fn view_behind(key: u64) -> Option<Behind> {
    let (i, generation) = (key as u32, (key >> 32) as u32);
    if generation >> KIND_SHIFT != 0 {
        // Held whole by its key.
        return view_at(i, generation).map(|view| behind(&view));
    }
    let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
    let (view, current) = views.list.get(i as usize)?;
    if generation == 0 || *current != generation {
        return None;
    }
    #[cfg(test)]
    cardrec::test_rig::stops::at(cardrec::test_rig::stops::Stop::ViewFound, None);
    Some(behind(view))
}

/// [`view_behind`], the view alone.
pub(crate) fn view_by_itself(key: u64) -> Option<View> {
    view_behind(key).map(|behind| behind.view)
}

/// Expects: the object of `view` lives through the call.
pub(crate) fn behind(view: &View) -> Behind {
    let (of, words, unordered) = match view {
        _ if structure_address(view).is_some() => (0, &None, false),
        View::Shader(of, words) => (*of, words, false),
        View::Unordered(of, _, words) => (*of, words, true),
        _ => (0, &None, false),
    };
    let shows = cardrec::record::shows(view);
    let of = of as crate::object::This;
    match crate::resource::buffer_bytes(of) {
        None => Behind { view: view.clone(), shows, cell: crate::resource::cell_of(of) },
        Some((at, bytes)) => {
            let (mut resource, mut desc) = ([0; 14], [0; 16]);
            (resource[0], resource[4], resource[5]) = (1, bytes as u32, (bytes >> 32) as u32);
            (desc[10], desc[11]) = (at as usize as u32, (at as u64 >> 32) as u32);
            let view = words.as_ref().map_or(View::Shader(0, None), |words| {
                desc[..10].copy_from_slice(words);
                View::Placed(unordered, resource, desc)
            });
            Behind { view, shows, cell: None }
        }
    }
}

/// Diagnostics: what the record at a handle names ([`named`]).
#[cfg(feature = "diagnostics")]
pub(crate) enum Named {
    /// The handle is no slot of a shader-visible view heap.
    Outside,
    /// No record of ours: the word where its tag would be (0 from the
    /// title's free of the slot on, `crate::slotfree`).
    None(u32),
    /// A record of a view that has ended (its resource was released).
    Ended,
    View(View),
}

/// Diagnostics: what the record at `handle` names, for a reader of slot
/// numbers the title wrote into data (`crate::tableslots`).
#[cfg(feature = "diagnostics")]
pub(crate) fn named(handle: u64) -> Named {
    if !shader_slot(handle).is_some_and(|(heap, _)| !heap.samplers()) {
        return Named::Outside;
    }
    let [tag, i, generation] = read_key(handle, false);
    if tag != VIEW_TAG {
        return Named::None(tag);
    }
    view_at(i, generation).map_or(Named::Ended, Named::View)
}

/// The view recorded at `handle`, a slot of views, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    view_with_key(handle, false).1
}

/// The key and view of the record at `handle`, a slot of views or a `sampler`'s.
pub(crate) fn view_with_key(handle: u64, sampler: bool) -> (u64, Option<View>) {
    if handle == 0 {
        return (0, None);
    }
    let [tag, i, generation] = read_key(handle, sampler);
    if tag != VIEW_TAG {
        return (0, None);
    }
    let key = (u64::from(generation) << 32) | u64::from(i);
    (key, view_at(i, generation))
}

/// The address in the record words `i` and `generation`, if they name a
/// view of placed memory whole ([`placed_words`]).
pub(crate) fn placed_address(i: u32, generation: u32) -> Option<u64> {
    (generation >> KIND_SHIFT == PLACED).then(|| payload(i, generation) & ((1 << PLACED_ADDRESS_BITS) - 1))
}

/// A description of `N` words, if the title passes one.
pub(super) fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}
