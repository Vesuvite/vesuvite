use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

use super::*;

static UNMAP_FAILED: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.xmem", "unmap_failed")
    .what("physical page views the host would not take away; the title's call failed");
static MAP_FAILED: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.xmem", "map_failed")
    .what("physical page runs the host would not map; the title's call was rolled back and failed");

fn remap_span(physical: &Physical, base: usize, len: usize, mapping: bool) -> (usize, usize) {
    let (from, to) = reach(physical, base, len);
    if mapping { joins(physical, from, to) } else { (from, to) }
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "win64" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let base = address as usize;
    #[cfg(feature = "diagnostics")]
    count_change(n, !pages.is_null());
    let Some(len) = n.checked_mul(PAGE) else {
        return std::ptr::null_mut();
    };
    if len == 0 {
        return address;
    }
    let wanted = (!pages.is_null()).then(|| unsafe { std::slice::from_raw_parts(pages, n) });
    let (mut from, mut to) = {
        let physical = physical();
        if let Some(wanted) = wanted
            && shown_already(&physical, base, wanted)
        {
            vesuvite_gpu::mapping_note(3, n as u64);
            return address;
        }
        remap_span(&physical, base, len, wanted.is_some())
    };
    // Lock order is always remapping span before PHYSICAL; union carry guarantees termination.
    let (_changing, mut physical) = loop {
        #[cfg(test)]
        test_before_remap_wait(from, to);
        let changing = vesuvite_gpu::title_memory_remapping(from, to - from);
        #[cfg(test)]
        test_after_remap_wait();
        let physical = physical();
        if let Some(wanted) = wanted
            && shown_already(&physical, base, wanted)
        {
            vesuvite_gpu::mapping_note(3, n as u64);
            return address;
        }
        let (f2, t2) = remap_span(&physical, base, len, wanted.is_some());
        if f2 >= from && t2 <= to {
            break (changing, physical);
        }
        (from, to) = (from.min(f2), to.max(t2));
        drop(physical);
        drop(changing);
    };
    // Plan before applying: an unknown page fails the call before anything changes.
    if let Some(pages) = wanted
        && let Some(&page) = pages.iter().find(|&&page| !physical.knows(page))
    {
        tracing::warn!(page, "XMemMapPhysicalPages: unknown page");
        return std::ptr::null_mut();
    }
    if unmap(&mut physical, base, len).is_err() {
        return std::ptr::null_mut();
    }
    let Some(pages) = wanted else {
        return address;
    };
    let wanted = physical.wanted(base);
    let slices: Vec<Slice> = pages
        .iter()
        .enumerate()
        .map(|(k, &page)| physical.slice(page, wanted.map(|w| w + k)).expect("every page was found known above"))
        .collect();
    let mut i = 0;
    while i < n {
        let first = &slices[i];
        // One view per run of consecutive slices of one section.
        let run = 1 + slices[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(s, k)| Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k)
            .count();
        if let Some(next) = slices.get(i + run) {
            let why = if Arc::ptr_eq(&next.section, &first.section) {
                vesuvite_gpu::ViewShort::Place
            } else {
                vesuvite_gpu::ViewShort::Section
            };
            vesuvite_gpu::title_memory_view_short(why, 1);
        }
        if let Err(error) = map_joined(&mut physical, base + i * PAGE, run * PAGE, first.clone()) {
            let failures = MAP_FAILED.hit();
            if should_warn_pow2(failures) {
                tracing::warn!(
                    address = format_args!("{:#x}", base + i * PAGE),
                    len = run * PAGE,
                    %error,
                    failures,
                    "XMemMapPhysicalPages: mapping failed, the call's runs taken back"
                );
            }
            let _ = unmap(&mut physical, base, i * PAGE);
            return std::ptr::null_mut();
        }
        i += run;
    }
    address
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// Whether the thread is in `XMemMapPhysicalPagesScatter`.
    static IN_SCATTER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Diagnostics: an `XMemMapPhysicalPages` call of `n` pages, mapping them
/// (`map`) or clearing them, counted by who called: the scattered mapping,
/// or the title from where it returns to (taken from the stack; first frame
/// skipped is this function, the second `XMemMapPhysicalPages`).
#[cfg(feature = "diagnostics")]
#[inline(never)]
pub(super) fn count_change(n: usize, map: bool) {
    let origin = if IN_SCATTER.get() {
        vesuvite_gpu::MappingOrigin::Scatter
    } else {
        let mut frames = [std::ptr::null_mut(); 1];
        let found = crate::os::sys::capture_backtrace(2, &mut frames) == 1;
        vesuvite_gpu::MappingOrigin::Title {
            at: if found { frames[0] as usize } else { 0 },
            image: crate::runtime::main_image().unwrap_or(0),
        }
    };
    vesuvite_gpu::mapping_change(origin, map, n as u64);
}

/// Lists mapped 64 KiB pages in `[from, to)` and returns the table generation, or `None` if busy.
pub(super) fn mapped_pages(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> Option<u64> {
    let physical = match PHYSICAL.try_lock() {
        Ok(physical) => physical,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    if from < to {
        let first = physical
            .views()
            .range(..=from)
            .next_back()
            .filter(|(base, (len, _))| **base + len > from)
            .map_or(from, |(&base, _)| base);
        for (&base, (len, slice)) in physical.views().range(first..to) {
            let section = Arc::as_ptr(&slice.section) as usize;
            let mut at = if base < from { base + (from - base).next_multiple_of(PAGE) } else { base };
            while at < (base + len).min(to) {
                out.push((at, [section, slice.index + (at - base) / PAGE]));
                at += PAGE;
            }
        }
    }
    Some(physical.generation())
}

pub(super) fn backing_of_with_generation(va: usize) -> (Option<(u64, u64)>, u64) {
    let physical = physical();
    let generation = physical.generation();
    let backing = physical
        .views()
        .range(..=va)
        .next_back()
        .filter(|(base, (len, _))| **base + *len > va)
        .and_then(|(&base, (_, slice))| {
            let window = slice.section.5.as_ref()?;
            Some((window.id(), (slice.index * PAGE + (va - base)) as u64))
        });
    (backing, generation)
}

/// The section id and byte offset in its window that title address `va` shows, if a view of a windowed section holds it.
pub fn backing_of(va: usize) -> Option<(u64, u64)> {
    backing_of_with_generation(va).0
}

/// Whether every page of `pages` is shown at `base` on, page after page, by
/// the views mapped now: mapping them there again changes nothing.
pub(super) fn shown_already(physical: &Physical, base: usize, pages: &[usize]) -> bool {
    pages.iter().enumerate().all(|(k, page)| {
        let at = base + k * PAGE;
        let Some(want) = physical.placed(*page) else {
            return false;
        };
        physical
            .views()
            .range(..=at)
            .next_back()
            .filter(|(start, (size, _))| at < *start + size)
            .is_some_and(|(start, (_, slice))| {
                Arc::ptr_eq(&slice.section, &want.section) && slice.index + (at - start) / PAGE == want.index
            })
    })
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "win64" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    // Addresses that follow one another and are all mapped or all cleared
    // go to `XMemMapPhysicalPages` as one run: one view for the pages that
    // also follow one another in their section, one call to take a run
    // away. A view per page made tens of thousands of views, and under
    // Wine every view mapped or taken away costs a walk of the server's
    // list of them all, under the lock over the process's memory map (0.3
    // to 0.4 ms each with the world loaded). Windows cannot cut
    // a mapped view, so a later change of one page of a run takes its view
    // away whole and maps the rest again; a title thread touching the rest
    // in that moment faults, waits and goes on
    // (`vesuvite_gpu::title_memory_remapping`'s handler).
    #[cfg(feature = "diagnostics")]
    {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (addresses, pages) = unsafe {
            (std::slice::from_raw_parts(addresses, n), (!pages.is_null()).then(|| std::slice::from_raw_parts(pages, n)))
        };
        let clear = |i: usize| pages.is_none_or(|p| p[i] == 0);
        let runs = (0..n)
            .filter(|&i| i == 0 || addresses[i] as usize != addresses[i - 1] as usize + PAGE || clear(i) != clear(i - 1))
            .count();
        vesuvite_gpu::mapping_note(0, 1);
        vesuvite_gpu::mapping_note(1, n as u64);
        vesuvite_gpu::mapping_note(2, runs as u64);
    }
    // The runs' calls below are counted as the scattered mapping's.
    #[cfg(feature = "diagnostics")]
    let _scattering = {
        struct Scattering;
        impl Drop for Scattering {
            fn drop(&mut self) {
                IN_SCATTER.set(false);
            }
        }
        IN_SCATTER.set(true);
        Scattering
    };
    // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
    let address = |i: usize| unsafe { *addresses.add(i) };
    // SAFETY: as above.
    let clear = |i: usize| pages.is_null() || unsafe { *pages.add(i) } == 0;
    // Pages shown already where the title maps them stay out of the runs
    // (a run with one of them inside would be taken away and mapped again
    // whole, a gap over a page that does not change).
    let shown: Vec<bool> = {
        let physical = physical();
        // SAFETY: inside the title's `n` pages, read only where `clear` found them there.
        let page = |i: usize| unsafe { *pages.add(i) };
        if let Some(i) = (0..n).find(|&i| !clear(i) && !physical.knows(page(i))) {
            tracing::warn!(page = page(i), "XMemMapPhysicalPagesScatter: unknown page");
            return 0;
        }
        (0..n)
            .map(|i| {
                // SAFETY: inside the title's `n` pages.
                !clear(i) && shown_already(&physical, address(i) as usize, unsafe { std::slice::from_raw_parts(pages.add(i), 1) })
            })
            .collect()
    };
    let mut i = 0;
    while i < n {
        if shown[i] {
            vesuvite_gpu::mapping_note(3, 1);
            i += 1;
            continue;
        }
        let mut run = 1;
        while i + run < n
            && !shown[i + run]
            && address(i + run) as usize == address(i) as usize + run * PAGE
            && clear(i + run) == clear(i)
        {
            run += 1;
        }
        // SAFETY: inside the title's `n` pages.
        let page = if clear(i) { std::ptr::null() } else { unsafe { pages.add(i) } };
        if XMemMapPhysicalPages(address(i), run, page).is_null() {
            return 0;
        }
        i += run;
    }
    1
}

/// The most a view grows to by joining its neighbours ([`map_joined`]). A
/// view is taken away and mapped again whole for every page that joins it
/// and for every page of it the title changes, and for that moment none of
/// it is mapped.
pub(super) const VIEW_MOST: usize = 64 * PAGE;

/// [`map`], after joining the view to its neighbours: where the view that
/// ends at `base` shows the places just before `slice`'s in the same
/// section, or the view that starts at the range's end those just after,
/// that view is taken away and one view is mapped over both, up to
/// [`VIEW_MOST`]. So the views follow the places whatever the order the
/// title maps its pages in: its pool at start-up goes page by page, 47,380
/// calls, and one view a page left as many views for the system to keep,
/// which under Wine every later change of mapping walks (the server's list
/// of a process's views: 0.3 to 0.4 ms a call with 50,000 of them,
/// in two runs). The caller's change of mapping holds the neighbours
/// too ([`joins`]).
#[cfg(windows)]
pub(super) fn map_joined(physical: &mut Physical, mut base: usize, mut len: usize, mut slice: Slice) -> std::io::Result<()> {
    let fresh = (base, base + len);
    let (left, right) = neighbours(physical, base, len, &slice);
    let mut joined = 0;
    // A neighbour the host would not take away stays as it is, unjoined.
    if let Some((at, size, s)) = left
        && lifted(physical, at)
    {
        (base, len, slice) = (at, len + size, s);
        joined += 1;
    }
    if let Some(size) = right
        && lifted(physical, base + len)
    {
        len += size;
        joined += 1;
    }
    if joined > 0 {
        vesuvite_gpu::title_memory_view_short(vesuvite_gpu::ViewShort::Joined, joined);
        // One placeholder under the view to be: `map` then maps at once.
        join(physical, base, len);
    }
    if map(physical, base, len, slice, fresh) {
        return Ok(());
    }
    if joined > 0 {
        forget_unviewed(physical, base, len);
    }
    Err(std::io::Error::other("the host would not map the view"))
}

/// [`lift`], saying why when the host refuses.
#[cfg(windows)]
fn lifted(physical: &mut Physical, at: usize) -> bool {
    lift(physical, at)
        .inspect_err(|error| tracing::warn!(address = format_args!("{at:#x}"), %error, "physical pages: a neighbour could not be lifted to join"))
        .is_ok()
}

/// Maps `[base, base + len)` as `slice` shows it, joined in the books to the view ending at `base` only: the host maps just the fresh range, so no live neighbour's mapping, protection or guards are ever replaced (a failed `MAP_FIXED` may tear down what it replaces).
#[cfg(target_os = "linux")]
pub(super) fn map_joined(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> std::io::Result<()> {
    let (left, _) = neighbours(physical, base, len, &slice);
    let (at, first) = left.as_ref().map_or((base, slice.clone()), |(at, _, s)| (*at, s.clone()));
    map_fresh(base, len, &slice, at, base + len - at)?;
    if left.is_some() {
        vesuvite_gpu::title_memory_view_short(vesuvite_gpu::ViewShort::Joined, 1);
        physical.remove_view(at);
    }
    physical.placeholders.forget(base, len);
    publish(physical, at, base + len - at, first, (base, base + len));
    vesuvite_gpu::title_memory_view_call(true, len / PAGE, physical.views().len());
    Ok(())
}

/// The neighbours [`map_joined`] joins to `[base, base + len)` showing `slice`: the view ending at `base` (its start, length and slice) and the length of the view starting at the end.
fn neighbours(physical: &Physical, base: usize, len: usize, slice: &Slice) -> (Option<(usize, usize, Slice)>, Option<usize>) {
    let left = physical
        .views()
        .range(..base)
        .next_back()
        .filter(|(at, (size, s))| {
            **at + size == base
                && size + len <= VIEW_MOST
                && Arc::ptr_eq(&s.section, &slice.section)
                && s.index + size / PAGE == slice.index
        })
        .map(|(&at, (size, s))| (at, *size, s.clone()));
    let joined = len + left.as_ref().map_or(0, |l| l.1);
    let right = physical
        .views()
        .get(&(base + len))
        .filter(|(size, s)| {
            size + joined <= VIEW_MOST && Arc::ptr_eq(&s.section, &slice.section) && s.index == slice.index + len / PAGE
        })
        .map(|(size, _)| *size);
    (left, right)
}

/// Maps `[base, base + len)` of `slice`'s section from its place on, the part of the view `[at, at + size)` to be that is not mapped yet, and registers the view whole as an alias pool view if it is one.
#[cfg(target_os = "linux")]
fn map_fresh(base: usize, len: usize, slice: &Slice, at: usize, size: usize) -> std::io::Result<()> {
    // The alias pool's views start with no access, as its uncommitted views on Windows; a touch commits a page (`alias_pool_pages`).
    let pool = slice.section.4;
    let mut pool_views = pool.then(pool_views_mut);
    #[cfg(test)]
    if should_fail_map(at) {
        return Err(std::io::Error::other("test: mapping fails"));
    }
    let prot = if pool { libc::PROT_NONE } else { libc::PROT_READ | libc::PROT_WRITE };
    let mapped = vesuvite_gpu::mapping_call(false, || {
        #[cfg(test)]
        if should_tear_map(base) {
            // SAFETY: the test's own placeholder range, torn down as a failing `MAP_FIXED` may leave it.
            unsafe { libc::munmap(base as *mut c_void, len) };
            return Err(std::io::Error::other("test: mapping fails after tearing the placeholder down"));
        }
        // SAFETY: a view of our own section over addresses of the title's reservation.
        let mapped = unsafe {
            libc::mmap(
                base as *mut c_void,
                len,
                prot,
                libc::MAP_SHARED | libc::MAP_FIXED,
                slice.section.0,
                (slice.index * PAGE) as libc::off_t,
            )
        };
        if mapped == libc::MAP_FAILED || mapped as usize != base {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(())
        }
    });
    if let Err(error) = mapped {
        let _ = torn(base, base + len);
        tracing::warn!(address = format_args!("{base:#x}"), len, %error, "physical pages: mapping failed");
        return Err(error);
    }
    if let Some(views) = pool_views.as_mut() {
        let inside: Vec<usize> = views.range(at..at + size).map(|(&v, _)| v).collect();
        for v in inside {
            views.remove(&v);
        }
        views.insert(at, size);
    }
    Ok(())
}

/// Tells the GPU side that the view `[base, base + len)` shows `slice` from there on (what it showed in `fresh` is new), and books it.
fn publish(physical: &mut Physical, base: usize, len: usize, slice: Slice, fresh: (usize, usize)) {
    let (from, to) = (fresh.0.clamp(base, base + len), fresh.1.clamp(base, base + len));
    if from < to {
        vesuvite_gpu::title_memory_remapped(from, to - from);
    }
    vesuvite_gpu::title_memory_view(base, len, slice.section.0 as usize, (slice.index * PAGE) as u64);
    if let Some(window) = &slice.section.5 {
        vesuvite_gpu::titleslab::view_mapped(base, len, window.id(), (slice.index * PAGE) as u64);
    }
    physical.insert_view(base, len, slice);
}

/// Tells the GPU side that the parts of `[base, base + len)` no view covers are gone.
#[cfg(windows)]
fn forget_unviewed(physical: &Physical, base: usize, len: usize) {
    let end = base + len;
    let mut cursor = base;
    let held = physical
        .views()
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base);
    for (&at, &(size, _)) in held.into_iter().chain(physical.views().range(base + 1..end)) {
        if at > cursor {
            vesuvite_gpu::titleslab::view_unmapped(cursor, at - cursor);
        }
        cursor = cursor.max(at + size);
    }
    if cursor < end {
        vesuvite_gpu::titleslab::view_unmapped(cursor, end - cursor);
    }
}

/// The bytes a mapping of `[from, to)` changes with the neighbours
/// [`map_joined`] may join: the view ending at `from` and the one starting
/// at `to`, where they could still grow.
pub(super) fn joins(physical: &Physical, from: usize, to: usize) -> (usize, usize) {
    let mut reach = (from, to);
    if let Some((&at, &(size, _))) = physical.views().range(..from).next_back()
        && at + size == from
        && size < VIEW_MOST
    {
        reach.0 = at;
    }
    if let Some(&(size, _)) = physical.views().get(&to)
        && size < VIEW_MOST
    {
        reach.1 = to + size;
    }
    reach
}

/// Takes the whole view at `at` away, to be mapped again at once as part
/// of a longer one: what it shows does not change, and the GPU side is
/// told so (`vesuvite_gpu::title_memory_view_again`: as for what stays of a
/// view `unmap` cuts).
#[cfg(windows)]
pub(super) fn lift(physical: &mut Physical, at: usize) -> std::io::Result<()> {
    let Some(&(size, _)) = physical.views().get(&at) else {
        return Ok(());
    };
    unmap_view(at)?;
    vesuvite_gpu::title_memory_view_again(at, size);
    physical.remove_view(at);
    physical.placeholders.one(at, size);
    vesuvite_gpu::title_memory_view_call(false, size / PAGE, physical.views().len());
    Ok(())
}

/// Takes the view at `at` away on the host, its placeholder kept.
#[cfg(windows)]
fn unmap_view(at: usize) -> std::io::Result<()> {
    vesuvite_gpu::mapping_call(true, || {
        // SAFETY: a view of ours, taken away with its placeholder kept.
        let unmapped = unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void },
                MEM_PRESERVE_PLACEHOLDER,
            )
        } != 0;
        if unmapped { Ok(()) } else { Err(std::io::Error::last_os_error()) }
    })
}

#[cfg(windows)]
pub(super) fn join(physical: &mut Physical, base: usize, len: usize) -> bool {
    {
        if physical.placeholders.exact(base, len) {
            return true;
        }
        for edge in [base, base + len - PAGE] {
            let split = vesuvite_gpu::mapping_call_of(
                vesuvite_gpu::MappingCall::Split,
                || unsafe {
                    VirtualFree(edge as *mut c_void, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)
                        != 0
                },
                |&split| split,
            );
            if split {
                physical.placeholders.split(edge, PAGE);
            }
        }
        let joined = vesuvite_gpu::mapping_call_of(
            vesuvite_gpu::MappingCall::Split,
            || unsafe {
                VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) != 0
            },
            |&joined| joined,
        );
        if joined {
            physical.placeholders.one(base, len);
        }
        joined
    }
}

#[cfg(windows)]
pub(super) fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice, fresh: (usize, usize)) -> bool {
    #[cfg(test)]
    if should_fail_map(base) {
        return false;
    }
    {
        let replace = || {
            #[cfg(test)]
            if should_fail_replace(base, len) {
                return MEMORY_MAPPED_VIEW_ADDRESS { Value: std::ptr::null_mut() };
            }
            vesuvite_gpu::mapping_call(false, || unsafe {
                MapViewOfFile3(
                    slice.section.0,
                    GetCurrentProcess(),
                    base as *const c_void,
                    (slice.index * PAGE) as u64,
                    len,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            })
        };
        let mut view = MEMORY_MAPPED_VIEW_ADDRESS {
            Value: std::ptr::null_mut(),
        };
        if physical.placeholders.exact(base, len) {
            vesuvite_gpu::mapping_note(4, 1);
            view = replace();
            if view.Value as usize != base {
                vesuvite_gpu::mapping_note(5, 1);
                physical.placeholders.forget(base, len);
            }
        }
        if view.Value as usize != base {
            let split = vesuvite_gpu::mapping_call_of(
                vesuvite_gpu::MappingCall::Split,
                || unsafe {
                    VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)
                        != 0
                },
                |&split| split,
            );
            if split {
                physical.placeholders.split(base, len);
            }
            view = replace();
        }
        if view.Value as usize != base && len > PAGE && join(physical, base, len) {
            view = replace();
        }
        if view.Value as usize != base && len > PAGE {
            vesuvite_gpu::title_memory_view_short(vesuvite_gpu::ViewShort::Placeholders, len / PAGE);
            let mapped = (0..len / PAGE)
                .take_while(|&k| {
                    let slice = Slice {
                        index: slice.index + k,
                        section: slice.section.clone(),
                    };
                    map(physical, base + k * PAGE, PAGE, slice, fresh)
                })
                .count();
            if mapped == len / PAGE {
                return true;
            }
            // The pages mapped one by one before the failure go too: the range is mapped whole or not at all.
            let _ = unmap(physical, base, mapped * PAGE);
            return false;
        }
        if view.Value as usize != base {
            tracing::warn!(
                address = format_args!("{base:#x}"),
                len,
                error = %std::io::Error::last_os_error(),
                "physical pages: mapping failed"
            );
            return false;
        }
        physical.placeholders.forget(base, len);
        if !commit(base, len, &slice) {
            if unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) } != 0
            {
                physical.placeholders.one(base, len);
            }
            return false;
        }
    }
    publish(physical, base, len, slice, fresh);
    vesuvite_gpu::title_memory_view_call(true, len / PAGE, physical.views().len());
    true
}

#[cfg(windows)]
pub(super) fn commit(base: usize, len: usize, slice: &Slice) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Release};
    let pages = slice.index..slice.index + len.div_ceil(PAGE);
    if slice.section.4 {
        return true;
    }
    let committed = &slice.section.1;
    if pages.clone().all(|i| committed[i / 64].load(Acquire) >> (i % 64) & 1 != 0) {
        return true;
    }
    if !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        for i in pages {
            committed[i / 64].fetch_or(1 << (i % 64), Release);
        }
        return true;
    }
    let error = std::io::Error::last_os_error();
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        let mut info = PERFORMANCE_INFORMATION {
            cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
            ..Default::default()
        };
        let queried = unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0;
        vesuvite_loader::log_crash(&commit_limit_message(len, &error, queried.then_some(&info)));
    } else {
        tracing::warn!(len, %error, "physical pages: committing failed");
    }
    false
}

#[cfg(windows)]
pub(super) fn commit_limit_message(
    len: usize,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!(
        "vesuvite: Windows commit limit reached while committing {len} bytes of physical pages: {error}.\n"
    );
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Start and end of the bytes whose mapping `unmap(physical, base, len)`
/// and mapping `[base, base + len)` again change: the range, and the whole
/// of the views reaching out of it (`unmap` takes them away and maps what
/// stays of them again).
pub(super) fn reach(physical: &Physical, base: usize, len: usize) -> (usize, usize) {
    let end = base.saturating_add(len);
    if len == 0 {
        return (base, end); // `unmap` changes nothing
    }
    let mut reach = (base, end);
    // As `unmap` finds them: the view holding `base`, the last starting
    // inside (views do not overlap).
    if let Some((&at, &(size, _))) = physical.views().range(..=base).next_back()
        && at + size > base
    {
        reach = (at, end.max(at + size));
    }
    if let Some((&at, &(size, _))) = physical.views().range(base + 1..end).next_back() {
        reach.1 = reach.1.max(at + size);
    }
    reach
}

/// Returns `[base, base + len)` to placeholders, keeping what views reaching past it show outside it; stops at the first view the host will not take away, which stays booked and shown whole.
pub(super) fn unmap(physical: &mut Physical, base: usize, len: usize) -> std::io::Result<()> {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return Ok(());
    }
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside.
    let first = physical
        .views()
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views().range(base + 1..end).map(|(at, _)| *at))
        .collect();
    for at in hit {
        let Some((size, slice)) = physical.views().get(&at).map(|(size, slice)| (*size, slice.clone())) else {
            continue;
        };
        let (gone, gone_end) = (at.max(base), (at + size).min(end));
        #[cfg(target_os = "linux")]
        let taken = cut_view(physical, at, size, slice, gone, gone_end);
        #[cfg(windows)]
        let taken = replace_view(physical, at, size, slice, gone, gone_end);
        if let Err(error) = taken {
            let failures = UNMAP_FAILED.hit();
            if should_warn_pow2(failures) {
                tracing::warn!(
                    address = format_args!("{gone:#x}"),
                    len = gone_end - gone,
                    %error,
                    failures,
                    "physical pages: unmapping failed"
                );
            }
            return Err(error);
        }
    }
    Ok(())
}

/// [`unmap`] of `[gone, gone_end)` out of the view `[at, at + size)`: the host takes only that part away, and what stays of the view keeps its mapping, protection and guards. A failed host call drops from the books only what the host is found to have torn down.
#[cfg(target_os = "linux")]
fn cut_view(physical: &mut Physical, at: usize, size: usize, slice: Slice, gone: usize, gone_end: usize) -> std::io::Result<()> {
    let (runs, result) = cut(at, size, gone, gone_end, slice.section.4);
    if !runs.is_empty() {
        drop_runs(physical, at, size, &slice, &runs, result.is_ok());
    }
    result
}

/// The parts of `[at, end)` outside `runs` (sorted, inside it, not overlapping).
#[cfg(target_os = "linux")]
fn kept(at: usize, end: usize, runs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut kept = Vec::new();
    let mut cursor = at;
    for &(from, to) in runs {
        if cursor < from {
            kept.push((cursor, from));
        }
        cursor = to;
    }
    if cursor < end {
        kept.push((cursor, end));
    }
    kept
}

/// Books that `runs` of the view `[at, at + size)` no longer show it (behind a placeholder when `placed`): the GPU side drops them, what stays is booked and registered again piece by piece, and freed pages there are punched.
#[cfg(target_os = "linux")]
fn drop_runs(physical: &mut Physical, at: usize, size: usize, slice: &Slice, runs: &[(usize, usize)], placed: bool) {
    for &(from, to) in runs {
        vesuvite_gpu::title_memory_remapped(from, to - from);
        vesuvite_gpu::titleslab::view_unmapped(from, to - from);
    }
    physical.remove_view(at);
    // `title_memory_remapped` forgot the whole view on the GPU side; its slab table only lost the runs.
    for (from, to) in kept(at, at + size, runs) {
        let piece = Slice { index: slice.index + (from - at) / PAGE, section: slice.section.clone() };
        vesuvite_gpu::title_memory_view(from, to - from, piece.section.0 as usize, (piece.index * PAGE) as u64);
        physical.insert_view(from, to - from, piece);
    }
    let mut pages = 0;
    for &(from, to) in runs {
        if placed {
            physical.placeholders.one(from, to - from);
        } else {
            physical.placeholders.forget(from, to - from);
        }
        // Freed pages this view showed go back to the host unless another view still shows them (`punch`).
        let freed = slice.section.freed_in(slice.index + (from - at) / PAGE..slice.index + (to - at) / PAGE);
        if !freed.is_empty() {
            punch(physical, &slice.section, freed.into_iter());
        }
        pages += (to - from) / PAGE;
    }
    vesuvite_gpu::title_memory_view_call(false, pages, physical.views().len());
}

/// Puts a placeholder over `[gone, gone_end)` of the view `[at, at + size)` in one host call: the runs that no longer show the view, and the host's error. A failed `MAP_FIXED` may have torn down some of the range already; those pages are found, reserved again where nothing took them, and returned.
#[cfg(target_os = "linux")]
fn cut(at: usize, size: usize, gone: usize, gone_end: usize, pool: bool) -> (Vec<(usize, usize)>, std::io::Result<()>) {
    let mut pool_views = pool.then(pool_views_mut);
    let result = vesuvite_gpu::mapping_call(true, || {
        #[cfg(test)]
        if should_fail_unmap(gone) {
            return Err(std::io::Error::other("test: unmapping fails"));
        }
        #[cfg(test)]
        if should_tear_unmap(gone) {
            // SAFETY: the test's own view part, torn down as a failing `MAP_FIXED` may leave it.
            unsafe { libc::munmap(gone as *mut c_void, gone_end - gone) };
            return Err(std::io::Error::other("test: unmapping fails after tearing the range down"));
        }
        // SAFETY: a part of a view of ours, replaced by an inaccessible placeholder.
        let placed = unsafe { placeholder_at(gone, gone_end - gone, libc::MAP_FIXED) };
        if placed { Ok(()) } else { Err(std::io::Error::last_os_error()) }
    });
    let runs = match result {
        Ok(()) => vec![(gone, gone_end)],
        Err(_) => torn(gone, gone_end),
    };
    if let Some(views) = pool_views.as_mut()
        && !runs.is_empty()
    {
        views.remove(&at);
        for (from, to) in kept(at, at + size, &runs) {
            views.insert(from, to - from);
        }
    }
    (runs, result)
}

/// Maps an inaccessible placeholder over `[at, at + len)` with `fixed` (`MAP_FIXED`, or `MAP_FIXED_NOREPLACE` to take only a hole); whether it was mapped there.
#[cfg(target_os = "linux")]
unsafe fn placeholder_at(at: usize, len: usize, fixed: libc::c_int) -> bool {
    // SAFETY: the caller owns `[at, at + len)` of the title's reservation.
    let placed = unsafe { libc::mmap(at as *mut c_void, len, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | fixed, -1, 0) };
    placed as usize == at
}

/// The runs of `[from, to)` that hold no mapping now, page by page, each reserved again with a placeholder where the address space is still free.
#[cfg(target_os = "linux")]
fn torn(from: usize, to: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut residency = [0u8; PAGE / 0x1000];
    for page in (from..to).step_by(PAGE) {
        // SAFETY: `mincore` only reads the mapping; it fails with ENOMEM where part of the page is unmapped.
        let mapped = unsafe { libc::mincore(page as *mut c_void, PAGE, residency.as_mut_ptr()) } == 0;
        if mapped {
            continue;
        }
        match runs.last_mut() {
            Some(run) if run.1 == page => run.1 += PAGE,
            _ => runs.push((page, page + PAGE)),
        }
    }
    for &(at, end) in &runs {
        // SAFETY: only a hole is taken; whatever the host put there since stays.
        if !unsafe { placeholder_at(at, end - at, libc::MAP_FIXED_NOREPLACE) } {
            tracing::warn!(address = format_args!("{at:#x}"), len = end - at, "physical pages: a torn range could not be reserved again");
        }
    }
    runs
}

/// [`unmap`] of `[gone, gone_end)` out of the view `[at, at + size)`: Windows cannot cut a view, so it is taken away whole and what stays of it mapped again where it was. The GPU side hears of it only once the host took the view away.
#[cfg(windows)]
fn replace_view(physical: &mut Physical, at: usize, size: usize, slice: Slice, gone: usize, gone_end: usize) -> std::io::Result<()> {
    #[cfg(test)]
    let unmapped = if should_fail_unmap(gone) { Err(std::io::Error::other("test: unmapping fails")) } else { unmap_view(at) };
    #[cfg(not(test))]
    let unmapped = unmap_view(at);
    unmapped?;
    vesuvite_gpu::title_memory_remapped(gone, gone_end - gone);
    vesuvite_gpu::titleslab::view_unmapped(gone, gone_end - gone);
    // What stays shows what it showed, read-write anew once mapped again: the GPU side gives up its guards there and is told nothing else.
    if at < gone {
        vesuvite_gpu::title_memory_view_again(at, gone - at);
    }
    if gone_end < at + size {
        vesuvite_gpu::title_memory_view_again(gone_end, at + size - gone_end);
    }
    physical.remove_view(at);
    physical.placeholders.one(at, size);
    vesuvite_gpu::title_memory_view_call(false, size / PAGE, physical.views().len());
    let again = (gone - at) + (at + size - gone_end);
    if again > 0 {
        vesuvite_gpu::title_memory_view_cut(again / PAGE);
    }
    let mut remapped = Ok(());
    if at < gone && !map(physical, at, gone - at, slice.clone(), (at, at)) {
        forget_unviewed(physical, at, gone - at);
        remapped = Err(std::io::Error::other("the host would not map again what stays before the cut"));
    }
    if gone_end < at + size {
        let index = slice.index + (gone_end - at) / PAGE;
        if !map(physical, gone_end, at + size - gone_end, Slice { index, ..slice }, (gone_end, gone_end)) {
            forget_unviewed(physical, gone_end, at + size - gone_end);
            remapped = Err(std::io::Error::other("the host would not map again what stays after the cut"));
        }
    }
    remapped
}

#[cfg(test)]
#[derive(Default)]
struct TestGate {
    remap_pauses: std::collections::VecDeque<(Arc<std::sync::Barrier>, Arc<std::sync::Barrier>)>,
    observed_spans: Option<Arc<Mutex<Vec<(usize, usize)>>>>,
    remap_after_wait: Option<Arc<std::sync::atomic::AtomicBool>>,
    fail_map_at: Option<usize>,
    tear_map_at: Option<usize>,
    fail_unmap_at: Option<usize>,
    tear_unmap_at: Option<usize>,
    fail_replace: Vec<(usize, usize)>,
}

#[cfg(test)]
thread_local! {
    static TEST_GATE: std::cell::RefCell<TestGate> = const {
        std::cell::RefCell::new(TestGate {
            remap_pauses: std::collections::VecDeque::new(),
            observed_spans: None,
            remap_after_wait: None,
            fail_map_at: None,
            tear_map_at: None,
            fail_unmap_at: None,
            tear_unmap_at: None,
            fail_replace: Vec::new(),
        })
    };
}

#[cfg(test)]
struct TestGateGuard;

#[cfg(test)]
impl Drop for TestGateGuard {
    fn drop(&mut self) {
        TEST_GATE.with(|gate| *gate.borrow_mut() = TestGate::default());
    }
}

#[cfg(test)]
fn install_test_gate(gate: TestGate) -> TestGateGuard {
    TEST_GATE.with(|slot| *slot.borrow_mut() = gate);
    TestGateGuard
}

#[cfg(test)]
fn test_before_remap_wait(from: usize, to: usize) {
    let pause = TEST_GATE.with(|slot| {
        let mut gate = slot.borrow_mut();
        if let Some(spans) = &gate.observed_spans {
            spans.lock().unwrap_or_else(|e| e.into_inner()).push((from, to));
        }
        gate.remap_pauses.pop_front()
    });
    if let Some((entered, resume)) = pause {
        entered.wait();
        resume.wait();
    }
}

#[cfg(test)]
fn test_after_remap_wait() {
    let flag = TEST_GATE.with(|slot| slot.borrow().remap_after_wait.clone());
    if let Some(flag) = flag {
        flag.store(true, Ordering::Release);
    }
}

#[cfg(test)]
fn should_fail_map(base: usize) -> bool {
    TEST_GATE.with(|slot| slot.borrow().fail_map_at == Some(base))
}

#[cfg(test)]
fn should_fail_unmap(at: usize) -> bool {
    TEST_GATE.with(|slot| slot.borrow().fail_unmap_at == Some(at))
}

#[cfg(test)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn should_tear_map(at: usize) -> bool {
    TEST_GATE.with(|slot| slot.borrow().tear_map_at == Some(at))
}

#[cfg(test)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn should_tear_unmap(at: usize) -> bool {
    TEST_GATE.with(|slot| slot.borrow().tear_unmap_at == Some(at))
}

#[cfg(test)]
#[cfg_attr(not(windows), allow(dead_code))]
fn should_fail_replace(base: usize, len: usize) -> bool {
    TEST_GATE.with(|slot| slot.borrow().fail_replace.contains(&(base, len)))
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicBool;

    use super::*;

    fn serial() -> MutexGuard<'static, ()> {
        PHYSICAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn reserve_pages(n: usize) -> usize {
        let base = XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_NOACCESS) as usize;
        assert_ne!(base, 0);
        base
    }

    fn release_pages(base: usize, n: usize) {
        physical().reservations.remove(&base);
        #[cfg(windows)]
        unsafe {
            let _ = VirtualFree(base as *mut c_void, n * PAGE, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS);
        }
        #[cfg(not(windows))]
        let _ = n;
        assert!(unsafe { crate::os::mem::virtual_free(base as *mut c_void, 0, MEM_RELEASE) });
    }

    fn alloc_pages(n: usize) -> Vec<usize> {
        let mut count = n;
        let mut pages = vec![0usize; n];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        pages
    }

    fn free_pages(pages: &[usize]) {
        assert_eq!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
    }

    #[test]
    fn remap_blocks_only_its_range() {
        let _serial = serial();
        let a_base = reserve_pages(2);
        let b_base = reserve_pages(2);
        let pages = alloc_pages(2);
        let (page_a, page_b) = (pages[0], pages[1]);

        let r_holding = Arc::new(Barrier::new(2));
        let r_release = Arc::new(Barrier::new(2));
        let (m1_in_wait_tx, m1_in_wait_rx) = std::sync::mpsc::channel();
        let m1_passed_wait = Arc::new(AtomicBool::new(false));
        let m1_done = Arc::new(AtomicBool::new(false));
        let r_released = Arc::new(AtomicBool::new(false));

        let reader = {
            let r_holding = r_holding.clone();
            let r_release = r_release.clone();
            let m1_passed_wait = m1_passed_wait.clone();
            let m1_done = m1_done.clone();
            let r_released = r_released.clone();
            std::thread::spawn(move || {
                let held = vesuvite_gpu::title_memory_reading(a_base, PAGE);
                r_holding.wait();
                r_release.wait();
                assert!(!m1_passed_wait.load(Ordering::Acquire), "M1 passed wait while R held range A");
                assert!(!m1_done.load(Ordering::Acquire), "M1 completed while R held range A");
                r_released.store(true, Ordering::Release);
                drop(held);
            })
        };

        r_holding.wait();

        let m1 = {
            let m1_passed_wait = m1_passed_wait.clone();
            let m1_done = m1_done.clone();
            let r_released = r_released.clone();
            std::thread::spawn(move || {
                let _wait_hook = vesuvite_gpu::on_remap_wait_for_test(m1_in_wait_tx);
                let _gate = install_test_gate(TestGate {
                    remap_after_wait: Some(m1_passed_wait),
                    ..TestGate::default()
                });
                let res = XMemMapPhysicalPages(a_base as *mut c_void, 1, &page_a);
                assert_eq!(res as usize, a_base);
                assert!(r_released.load(Ordering::Acquire), "M1 must wait until R releases range A");
                m1_done.store(true, Ordering::Release);
            })
        };

        let waited = m1_in_wait_rx.recv().expect("M1 entered ChangeWait inside title_memory_remapping");
        assert_eq!(waited, (a_base, a_base + PAGE));
        assert!(vesuvite_gpu::title_memory_reading_now(a_base, PAGE).is_none(), "M1 change must block readers on range A");
        assert!(!m1_passed_wait.load(Ordering::Acquire));
        assert!(!m1_done.load(Ordering::Acquire));

        let m2 = std::thread::spawn(move || {
            let res = XMemMapPhysicalPages(b_base as *mut c_void, 1, &page_b);
            assert_eq!(res as usize, b_base);
        });
        m2.join().expect("M2 completes on range B while M1 is blocked on range A");

        let mut b_mapped = Vec::new();
        assert!(mapped_pages(b_base, b_base + PAGE, &mut b_mapped).is_some());
        assert_eq!(b_mapped.len(), 1);
        assert_eq!(b_mapped[0].0, b_base);
        assert!(vesuvite_gpu::title_memory_reading_now(a_base, PAGE).is_none(), "M1 change must still be registered on range A");
        assert!(!m1_passed_wait.load(Ordering::Acquire));
        assert!(!m1_done.load(Ordering::Acquire));

        r_release.wait();
        reader.join().expect("reader finishes");
        m1.join().expect("M1 finishes after R releases A");

        assert!(m1_passed_wait.load(Ordering::Acquire));
        assert!(m1_done.load(Ordering::Acquire));
        let mut a_mapped = Vec::new();
        assert!(mapped_pages(a_base, a_base + PAGE, &mut a_mapped).is_some());
        assert_eq!(a_mapped.len(), 1);
        assert_eq!(a_mapped[0].0, a_base);

        assert!(!XMemMapPhysicalPages(a_base as *mut c_void, 1, std::ptr::null()).is_null());
        assert!(!XMemMapPhysicalPages(b_base as *mut c_void, 1, std::ptr::null()).is_null());
        free_pages(&pages);
        release_pages(a_base, 2);
        release_pages(b_base, 2);
    }

    #[test]
    fn union_carried_across_retries() {
        let _serial = serial();
        let base = reserve_pages(4);
        let pages = alloc_pages(3);
        let (p0, p1, p2) = (pages[0], pages[1], pages[2]);

        let p1_enter = Arc::new(Barrier::new(2));
        let p1_resume = Arc::new(Barrier::new(2));
        let p2_enter = Arc::new(Barrier::new(2));
        let p2_resume = Arc::new(Barrier::new(2));
        let p3_enter = Arc::new(Barrier::new(2));
        let p3_resume = Arc::new(Barrier::new(2));
        let observed = Arc::new(Mutex::new(Vec::new()));

        let m1 = {
            let pauses = VecDeque::from([
                (p1_enter.clone(), p1_resume.clone()),
                (p2_enter.clone(), p2_resume.clone()),
                (p3_enter.clone(), p3_resume.clone()),
            ]);
            let observed = observed.clone();
            std::thread::spawn(move || {
                let _gate = install_test_gate(TestGate {
                    remap_pauses: pauses,
                    observed_spans: Some(observed),
                    ..TestGate::default()
                });
                let res = XMemMapPhysicalPages((base + PAGE) as *mut c_void, 1, &p1);
                assert_eq!(res as usize, base + PAGE);
            })
        };

        p1_enter.wait();
        assert!(!XMemMapPhysicalPages(base as *mut c_void, 1, &p0).is_null());
        p1_resume.wait();

        p2_enter.wait();
        assert!(!XMemMapPhysicalPages(base as *mut c_void, 1, std::ptr::null()).is_null());
        assert!(!XMemMapPhysicalPages((base + 2 * PAGE) as *mut c_void, 1, &p2).is_null());
        p2_resume.wait();

        p3_enter.wait();
        assert!(!XMemMapPhysicalPages(base as *mut c_void, 1, &p0).is_null());
        p3_resume.wait();

        m1.join().expect("M1 terminates with carried union");
        assert_eq!(
            *observed.lock().unwrap_or_else(|e| e.into_inner()),
            vec![
                (base + PAGE, base + 2 * PAGE),
                (base, base + 2 * PAGE),
                (base, base + 3 * PAGE),
            ]
        );
        let mut all_mapped = Vec::new();
        assert!(mapped_pages(base, base + 3 * PAGE, &mut all_mapped).is_some());
        assert_eq!(all_mapped.len(), 3);

        assert!(!XMemMapPhysicalPages(base as *mut c_void, 3, std::ptr::null()).is_null());
        free_pages(&pages);
        release_pages(base, 4);
    }

    /// The views in `[base, base + n pages)`: their offset from `base` and length in pages, and the place they start at.
    fn views_in(base: usize, n: usize) -> Vec<(usize, usize, usize)> {
        physical()
            .views()
            .range(base..base + n * PAGE)
            .map(|(&at, (len, slice))| ((at - base) / PAGE, len / PAGE, slice.index))
            .collect()
    }

    fn place(page: usize) -> usize {
        physical().placed(page).expect("placed").index
    }

    #[test]
    fn a_failed_map_rolls_back_and_an_unknown_page_changes_nothing() {
        let _serial = serial();
        let base = reserve_pages(4);
        let pages = alloc_pages(2);
        assert!(!XMemMapPhysicalPages(base as *mut c_void, 1, pages.as_ptr()).is_null());
        let gen1 = physical().generation();

        let failed = MAP_FAILED.get();
        {
            let _gate = install_test_gate(TestGate { fail_map_at: Some(base), ..TestGate::default() });
            let res = XMemMapPhysicalPages((base + PAGE) as *mut c_void, 1, &pages[1]);
            assert!(res.is_null(), "a joined map failure returns null");
        }
        assert_eq!(MAP_FAILED.get(), failed + 1);
        #[cfg(target_os = "linux")]
        {
            assert_eq!(physical().generation(), gen1, "the fresh mapping failed before the books changed");
            assert_eq!(views_in(base, 4), [(0, 1, place(pages[0]))], "the left neighbour stays as it was");
        }
        #[cfg(windows)]
        {
            assert!(physical().generation() > gen1, "the lifted neighbour is unbooked");
            assert!(views_in(base, 4).is_empty());
        }

        let (sec_a, sec_b, sec_c) = (alloc_pages(1), alloc_pages(1), alloc_pages(1));
        assert!(!XMemMapPhysicalPages((base + 2 * PAGE) as *mut c_void, 1, sec_c.as_ptr()).is_null());
        let gen2 = physical().generation();
        let two = [sec_a[0], sec_b[0]];
        {
            let _gate = install_test_gate(TestGate { fail_map_at: Some(base + PAGE), ..TestGate::default() });
            let res = XMemMapPhysicalPages(base as *mut c_void, 2, two.as_ptr());
            assert!(res.is_null(), "a failure in the second run returns null");
        }
        assert_eq!(MAP_FAILED.get(), failed + 2);
        assert!(physical().generation() > gen2, "the first run was mapped and taken back");
        assert_eq!(views_in(base, 4), [(2, 1, place(sec_c[0]))], "the requested range is unmapped, its neighbour kept");

        let sec_d = alloc_pages(1);
        let gen3 = physical().generation();
        let mut before = Vec::new();
        assert_eq!(mapped_pages(base, base + 4 * PAGE, &mut before), Some(gen3));
        let bad = [sec_d[0], 0xdead_0000];
        assert!(XMemMapPhysicalPages(base as *mut c_void, 2, bad.as_ptr()).is_null());
        let addresses = [base as *mut c_void, (base + PAGE) as *mut c_void];
        assert_eq!(XMemMapPhysicalPagesScatter(addresses.as_ptr(), 2, bad.as_ptr()), 0);
        let mut after = Vec::new();
        assert_eq!(mapped_pages(base, base + 4 * PAGE, &mut after), Some(gen3), "no view changed");
        assert_eq!(after, before);
        assert!(physical().placed(sec_d[0]).is_none(), "no place was taken");

        assert!(!XMemMapPhysicalPages(base as *mut c_void, 4, std::ptr::null()).is_null());
        for p in [&pages[..], &sec_a, &sec_b, &sec_c, &sec_d] {
            free_pages(p);
        }
        release_pages(base, 4);
    }

    #[test]
    fn a_failed_unmap_returns_null_and_leaves_the_books() {
        let _serial = serial();
        let base = reserve_pages(4);
        let pages = alloc_pages(4);
        assert!(!XMemMapPhysicalPages(base as *mut c_void, 4, pages.as_ptr()).is_null());
        let views = views_in(base, 4);
        let generation = physical().generation();
        let failed = UNMAP_FAILED.get();
        {
            let _gate = install_test_gate(TestGate { fail_unmap_at: Some(base + PAGE), ..TestGate::default() });
            assert!(XMemMapPhysicalPages((base + PAGE) as *mut c_void, 2, std::ptr::null()).is_null());
            let other = [pages[2]];
            assert!(XMemMapPhysicalPages((base + PAGE) as *mut c_void, 1, other.as_ptr()).is_null(), "no page is mapped over a view that stays");
        }
        assert_eq!(UNMAP_FAILED.get(), failed + 2);
        assert_eq!(physical().generation(), generation);
        assert_eq!(views_in(base, 4), views);
        #[cfg(target_os = "linux")]
        assert_eq!(
            vesuvite_gpu::titleslab::backing_of((base + PAGE) as u64).map(|(id, offset, _)| (id, offset)),
            backing_of(base + PAGE),
            "the GPU side was told nothing of an unmap the host refused"
        );
        // SAFETY: the page is still mapped read-write; the refused unmap changed nothing.
        unsafe { ((base + PAGE + 8) as *mut u8).write_volatile(0x3c) };
        assert_eq!(unsafe { ((base + PAGE + 8) as *const u8).read_volatile() }, 0x3c);
        assert!(!XMemMapPhysicalPages(base as *mut c_void, 4, std::ptr::null()).is_null());
        free_pages(&pages);
        release_pages(base, 4);
    }

    #[cfg(target_os = "linux")]
    fn host_mapped(at: usize) -> bool {
        let mut residency = [0u8; PAGE / 0x1000];
        // SAFETY: `mincore` only reads the mapping.
        unsafe { libc::mincore(at as *mut c_void, PAGE, residency.as_mut_ptr()) == 0 }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_torn_failed_cut_drops_only_what_the_host_tore_down() {
        let _serial = serial();
        let base = reserve_pages(4);
        let pages = alloc_pages(4);
        assert!(!XMemMapPhysicalPages(base as *mut c_void, 4, pages.as_ptr()).is_null());
        let p: Vec<usize> = pages.iter().map(|&page| place(page)).collect();
        let failed = UNMAP_FAILED.get();
        {
            let _gate = install_test_gate(TestGate { tear_unmap_at: Some(base + PAGE), ..TestGate::default() });
            assert!(XMemMapPhysicalPages((base + PAGE) as *mut c_void, 2, std::ptr::null()).is_null());
        }
        assert_eq!(UNMAP_FAILED.get(), failed + 1);
        assert_eq!(views_in(base, 4), [(0, 1, p[0]), (3, 1, p[3])], "the torn pages are no longer booked");
        assert!(backing_of(base + PAGE).is_none() && backing_of(base + 2 * PAGE).is_none());
        for k in [1, 2] {
            assert!(vesuvite_gpu::titleslab::backing_of((base + k * PAGE) as u64).is_none(), "the GPU side dropped page {k}");
            assert!(host_mapped(base + k * PAGE), "page {k} is reserved again");
        }
        assert_eq!(vesuvite_gpu::titleslab::backing_of(base as u64).map(|(id, offset, _)| (id, offset)), backing_of(base));
        assert!(!XMemMapPhysicalPages(base as *mut c_void, 4, std::ptr::null()).is_null());
        free_pages(&pages);
        release_pages(base, 4);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_torn_failed_fresh_map_re_reserves_the_placeholder_hole() {
        let _serial = serial();
        let base = reserve_pages(4);
        let pages = alloc_pages(2);
        let failed = MAP_FAILED.get();
        {
            let _gate = install_test_gate(TestGate { tear_map_at: Some(base + PAGE), ..TestGate::default() });
            assert!(XMemMapPhysicalPages((base + PAGE) as *mut c_void, 2, pages.as_ptr()).is_null());
        }
        assert_eq!(MAP_FAILED.get(), failed + 1);
        assert!(views_in(base, 4).is_empty());
        for k in [1, 2] {
            assert!(host_mapped(base + k * PAGE), "torn fresh-map page {k} is reserved again");
        }
        free_pages(&pages);
        release_pages(base, 4);
    }

    #[cfg(windows)]
    #[test]
    fn a_failure_in_the_page_by_page_fallback_leaves_no_page_mapped() {
        let _serial = serial();
        let base = reserve_pages(4);
        let pages = alloc_pages(3);
        let failed = MAP_FAILED.get();
        {
            let _gate = install_test_gate(TestGate {
                fail_replace: vec![(base, 3 * PAGE), (base + PAGE, PAGE)],
                ..TestGate::default()
            });
            assert!(XMemMapPhysicalPages(base as *mut c_void, 3, pages.as_ptr()).is_null());
        }
        assert_eq!(MAP_FAILED.get(), failed + 1);
        assert!(views_in(base, 4).is_empty(), "the first page, mapped alone, was taken back");
        assert!(!XMemMapPhysicalPages(base as *mut c_void, 3, pages.as_ptr()).is_null());
        assert!(!XMemMapPhysicalPages(base as *mut c_void, 3, std::ptr::null()).is_null());
        free_pages(&pages);
        release_pages(base, 4);
    }

    #[test]
    fn cuts_keep_what_stays_of_a_view() {
        let _serial = serial();
        let base = reserve_pages(4);
        let pages = alloc_pages(4);
        let map_all = || assert!(!XMemMapPhysicalPages(base as *mut c_void, 4, pages.as_ptr()).is_null());
        let cut = |k: usize, n: usize| assert!(!XMemMapPhysicalPages((base + k * PAGE) as *mut c_void, n, std::ptr::null()).is_null());
        map_all();
        let p: Vec<usize> = pages.iter().map(|&page| place(page)).collect();
        assert_eq!(views_in(base, 4), [(0, 4, p[0])]);

        cut(1, 2);
        assert_eq!(views_in(base, 4), [(0, 1, p[0]), (3, 1, p[3])], "a middle cut keeps head and tail");
        let mut out = Vec::new();
        assert!(mapped_pages(base, base + 4 * PAGE, &mut out).is_some());
        assert_eq!(out.iter().map(|&(at, [_, index])| (at, index)).collect::<Vec<_>>(), [(base, p[0]), (base + 3 * PAGE, p[3])]);
        cut(0, 4);

        map_all();
        cut(0, 1);
        assert_eq!(views_in(base, 4), [(1, 3, p[1])], "a head cut keeps the tail");
        cut(0, 4);

        map_all();
        cut(3, 1);
        assert_eq!(views_in(base, 4), [(0, 3, p[0])], "a tail cut keeps the head");
        cut(0, 4);

        let other = alloc_pages(2);
        assert!(!XMemMapPhysicalPages(base as *mut c_void, 2, pages.as_ptr()).is_null());
        assert!(!XMemMapPhysicalPages((base + 2 * PAGE) as *mut c_void, 2, other.as_ptr()).is_null());
        let q = place(other[0]);
        assert_eq!(views_in(base, 4), [(0, 2, p[0]), (2, 2, q)]);
        cut(1, 2);
        assert_eq!(views_in(base, 4), [(0, 1, p[0]), (3, 1, q + 1)], "a cut over two views keeps the head of one and the tail of the other");
        cut(0, 4);
        free_pages(&pages);
        free_pages(&other);
        release_pages(base, 4);
    }
}
