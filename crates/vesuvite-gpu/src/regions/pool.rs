#[allow(unused_imports)]
use super::*;

/// The alias pool's reservations now: (start, end).
pub(crate) fn pool_ranges() -> Vec<(usize, usize)> {
    owned_map().iter().filter(|(_, v)| v.1 == Owner::Pool).map(|(&s, v)| (s, v.0)).collect()
}

/// The alias pool's reservations the title has made ([`own`]): one for each
/// time it places the pool, the first and at every frame reset.
pub(super) static POOL_PLACEMENTS: AtomicU64 = AtomicU64::new(0);

/// How many times the title has reserved its alias pool: a reservation at
/// addresses an earlier one had is another placement, with other pages
/// under them.
pub(crate) fn pool_placements() -> u64 {
    POOL_PLACEMENTS.load(Relaxed)
}

/// The alias pool's reservation that holds `address`.
pub(crate) fn pool_range_of(address: usize) -> Option<(usize, usize)> {
    owned_map().range(..=address).next_back().filter(|(_, v)| v.1 == Owner::Pool && address < v.0).map(|(&s, v)| (s, v.0))
}

const MAPPED_PAGES_RETRIES: usize = 4;

fn read_pages_with(
    mut ask: impl FnMut(usize, usize, &mut Vec<(usize, [usize; 2])>) -> Option<u64>,
    ranges: &[(usize, usize)],
    out: &mut Vec<(usize, [usize; 2])>,
) -> Option<u64> {
    let mut probe = Vec::new();
    for _ in 0..MAPPED_PAGES_RETRIES {
        out.clear();
        let mut before = None;
        let mut stale = false;
        for &(from, to) in ranges {
            let generation = ask(from, to, out)?;
            if let Some(prev) = before
                && prev != generation
            {
                stale = true;
                break;
            }
            before = Some(generation);
        }
        if stale {
            continue;
        }
        let before = match before {
            Some(generation) => generation,
            None => ask(0, 0, &mut probe)?,
        };
        let after = ask(0, 0, &mut probe)?;
        if after == before {
            return Some(before);
        }
    }
    None
}

/// Lists mapped pages in `[from, to)` with the verified mapping table generation, or `None` if busy.
pub(crate) fn pool_pages_with_generation(from: usize, to: usize) -> Option<(Vec<(usize, [usize; 2])>, u64)> {
    let ask = *MAPPED_PAGES.get()?;
    let mut pages = Vec::new();
    let generation = read_pages_with(ask, &[(from, to)], &mut pages)?;
    Some((pages, generation))
}

/// Queries the current mapping table generation with an empty range, or `None` if busy.
pub(crate) fn mapped_pages_generation() -> Option<u64> {
    let ask = *MAPPED_PAGES.get()?;
    let mut probe = Vec::new();
    ask(0, 0, &mut probe)
}

/// Lists mapped 64 KiB pages in `[from, to)` and returns the table generation, or `None` if busy.
pub type MappedPages = fn(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> Option<u64>;

/// [`MappedPages`], once `vesuvite_hle` gives it ([`mapped_pages_from`]).
pub(super) static MAPPED_PAGES: std::sync::OnceLock<MappedPages> = std::sync::OnceLock::new();

/// `vesuvite_hle` gives the way to ask what physical pages are mapped where
/// ([`MappedPages`]): for the alias pool's layout on the host
/// ([`pool_pages`]) and its line ([`log_pool`]).
pub fn mapped_pages_from(pages: MappedPages) {
    let _ = MAPPED_PAGES.set(pages);
}

#[cfg(feature = "diagnostics")]
const POOL_PAGE: usize = 64 << 10;

#[cfg(feature = "diagnostics")]
fn lies_under(ranges: &[(usize, usize)], at: usize) -> bool {
    let i = ranges.partition_point(|&(s, _)| s < at + POOL_PAGE);
    i > 0 && ranges[i - 1].1 > at
}

#[cfg(feature = "diagnostics")]
struct PoolSummary {
    mapped: Vec<(usize, [usize; 2])>,
    distinct_count: usize,
    shared: u64,
    most: u64,
    distinct: [u64; 5],
    by_address: [u64; 4],
}

#[cfg(feature = "diagnostics")]
fn summarize_pool_with(
    mut ask: impl FnMut(usize, usize, &mut Vec<(usize, [usize; 2])>) -> Option<u64>,
    pool: &[(usize, usize)],
    buffer_ranges: &[(usize, usize)],
    texture_ranges: &[(usize, usize)],
    window_ranges: &[(usize, usize)],
) -> Option<PoolSummary> {
    let mut mapped = Vec::new();
    let mut probe = Vec::new();
    let mut physical: std::collections::HashMap<[usize; 2], (u64, u8)> = std::collections::HashMap::new();
    for _ in 0..MAPPED_PAGES_RETRIES {
        mapped.clear();
        let mut before = None;
        let mut stale = false;
        for &(from, to) in pool {
            let generation = ask(from, to, &mut mapped)?;
            if let Some(prev) = before
                && prev != generation
            {
                stale = true;
                break;
            }
            before = Some(generation);
        }
        if stale {
            continue;
        }
        let before = match before {
            Some(generation) => generation,
            None => ask(0, 0, &mut probe)?,
        };
        let mut by_address = [0u64; 4];
        physical.clear();
        if physical.capacity() < mapped.len() {
            physical.reserve(mapped.len() - physical.capacity());
        }
        for &(at, page) in &mapped {
            let kinds = u8::from(lies_under(buffer_ranges, at))
                | u8::from(lies_under(texture_ranges, at)) << 1
                | u8::from(lies_under(window_ranges, at)) << 2;
            for (bit, n) in by_address.iter_mut().take(3).enumerate() {
                *n += u64::from(kinds >> bit & 1);
            }
            by_address[3] += u64::from(kinds == 0);
            let entry = physical.entry(page).or_default();
            entry.0 += 1;
            entry.1 |= kinds;
        }
        let shared: u64 = physical.values().filter(|p| p.0 > 1).map(|p| p.0).sum();
        let most = physical.values().map(|p| p.0).max().unwrap_or(0);
        let mut distinct = [0u64; 5];
        for &(_, kinds) in physical.values() {
            distinct[0] += u64::from(kinds & 1 != 0);
            distinct[1] += u64::from(kinds & 2 != 0);
            distinct[2] += u64::from(kinds & 3 != 0);
            distinct[3] += u64::from(kinds & 4 != 0);
            distinct[4] += u64::from(kinds == 0);
        }
        let after = ask(0, 0, &mut probe)?;
        if after == before {
            return Some(PoolSummary {
                mapped,
                distinct_count: physical.len(),
                shared,
                most,
                distinct,
                by_address,
            });
        }
    }
    None
}

/// Logs what the alias pool's reservation holds on the card and in
/// physical pages: the host copies of buffers in it (`crate::shadow`), of
/// textures in it (`textures`: each one's title memory, start and end, and
/// its host copy's bytes, from `crate::resource::census`), and the
/// physical pages the title mapped under it ([`MappedPages`]): how many
/// distinct ones, how many of its addresses show one, and which of them
/// lie under a host copy. The title maps one physical page under several
/// resources whose passes do not overlap; a host copy is memory of its own
/// per resource.
///
/// `VSV_ALIAS_POOL_DUMP=1`: with it, a line for each resource of the
/// pool the layer knows (`all`: every texture whose object lies in it,
/// with its host copy's bytes or 0 and its kind; and the buffers' host
/// copies), with the physical pages under it as numbers of this dump's own
/// (runs `a-b`): which resources the title has share pages, for working out
/// offline how the host could share memory between them.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_pool(textures: &[(usize, usize, u64)], all: &[(usize, usize, u64, usize)]) {
    const PAGE: usize = 64 << 10;
    let mib = |v: u64| v as f64 / (1 << 20) as f64;
    let pool = pool_ranges();
    if pool.is_empty() {
        tracing::debug!("memory of the alias pool: no reservation of it alive");
        return;
    }
    let reserved: usize = pool.iter().map(|&(s, e)| e - s).sum();
    // The ranges of each kind of host copy, by start, each with the
    // highest end up to it (windows may overlap): an address page lies
    // under one of them if the highest end among those starting before the
    // page's end is past the page's start.
    fn under(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        ranges.sort_unstable();
        let mut high = 0;
        for range in &mut ranges {
            high = high.max(range.1);
            range.1 = high;
        }
        ranges
    }
    // Buffers' copies and windows', each as `crate::shadow` makes it in
    // the card's memory (64 KiB steps).
    let mut buffers = [0u64; 4];
    let mut buffer_ranges = Vec::new();
    static DUMP: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("VSV_ALIAS_POOL_DUMP").is_some_and(|v| v == "1"));
    let mut window_ranges = Vec::new();
    for &(from, to) in &pool {
        for (start, len, window) in crate::shadow::owned_in(from as u64, to as u64) {
            let i = if window { 2 } else { 0 };
            buffers[i] += 1;
            buffers[i + 1] += len.next_multiple_of(PAGE as u64);
            let range = (start as usize, (start + len) as usize);
            if window { window_ranges.push(range) } else { buffer_ranges.push(range) }
        }
    }
    let buffer_raw = buffer_ranges.clone();
    let buffer_ranges = under(buffer_ranges);
    let window_ranges = under(window_ranges);
    let texture_ranges = under(textures.iter().map(|&(s, e, _)| (s, e)).collect());
    let texture_host: u64 = textures.iter().map(|t| t.2).sum();
    let texture_title: u64 = textures.iter().map(|t| (t.1 - t.0) as u64).sum();
    let pages = match MAPPED_PAGES.get() {
        None => "physical pages not known: vesuvite_hle gave no way to ask".to_owned(),
        Some(ask) => {
            // Asked with no lock of ours held so `vesuvite_hle` can take its own table lock.
            match summarize_pool_with(*ask, &pool, &buffer_ranges, &texture_ranges, &window_ranges) {
                None => "physical pages not known this time: a mapping call held their table".to_owned(),
                Some(summary) => {
                    if *DUMP {
                        let mut names: Vec<[usize; 2]> = summary.mapped.iter().map(|m| m.1).collect();
                        names.sort_unstable();
                        names.dedup();
                        let number: std::collections::HashMap<[usize; 2], usize> =
                            names.iter().enumerate().map(|(i, &n)| (n, i)).collect();
                        let by_address: std::collections::BTreeMap<usize, usize> =
                            summary.mapped.iter().map(|&(at, page)| (at, number[&page])).collect();
                        let line = |kind: &str, start: usize, end: usize, host: u64| {
                            let mut runs = String::new();
                            let mut run: Option<(usize, usize)> = None;
                            let close = |run: (usize, usize), runs: &mut String| {
                                if !runs.is_empty() {
                                    runs.push(',');
                                }
                                if run.0 == run.1 {
                                    runs.push_str(&run.0.to_string())
                                } else {
                                    runs.push_str(&format!("{}-{}", run.0, run.1))
                                }
                            };
                            for (_, &page) in by_address.range(start & !(PAGE - 1)..end) {
                                run = match run {
                                    Some((a, b)) if page == b + 1 => Some((a, page)),
                                    Some(r) => {
                                        close(r, &mut runs);
                                        Some((page, page))
                                    }
                                    None => Some((page, page)),
                                };
                            }
                            if let Some(r) = run {
                                close(r, &mut runs);
                            }
                            tracing::debug!(
                                "alias pool dump: {kind} at {start:#x} title bytes {} host bytes {host} pages {runs}",
                                end - start
                            );
                        };
                        tracing::debug!(
                            "alias pool dump: begins, {} physical pages, {} textures, {} buffers",
                            names.len(),
                            all.len(),
                            buffer_raw.len()
                        );
                        for &(start, end, host, kind) in all {
                            line(crate::resource::KINDS[kind], start, end, host);
                        }
                        for &(start, end) in &buffer_raw {
                            line("buffer", start, end, ((end - start) as u64).next_multiple_of(PAGE as u64));
                        }
                        tracing::debug!("alias pool dump: ends");
                    }
                    let page_mib = |n: u64| mib(n * PAGE as u64);
                    let [b, t, e, w, none] = summary.distinct;
                    format!(
                        "address pages mapped {} ({:.1} MiB) of {}; distinct physical pages under them {} ({:.1} MiB); \
                         address pages whose physical page another address page of the pool shows too {}, the most address \
                         pages one physical page shows at {}; distinct physical pages any of whose address pages lies \
                         under a buffer's host copy {b} ({:.1} MiB), a texture's {t} ({:.1} MiB), either {e} ({:.1} MiB), a \
                         window's {w} ({:.1} MiB), none of these at any address {none} ({:.1} MiB); address pages under a \
                         buffer's host copy {}, a texture's {}, a window's {}, none {}",
                        summary.mapped.len(),
                        page_mib(summary.mapped.len() as u64),
                        reserved / PAGE,
                        summary.distinct_count,
                        page_mib(summary.distinct_count as u64),
                        summary.shared,
                        summary.most,
                        page_mib(b),
                        page_mib(t),
                        page_mib(e),
                        page_mib(w),
                        page_mib(none),
                        summary.by_address[0],
                        summary.by_address[1],
                        summary.by_address[2],
                        summary.by_address[3],
                    )
                }
            }
        }
    };
    tracing::debug!(
        "memory of the alias pool: reserved {} ({:.1} MiB); host copies of buffers in it {} {:.1} MiB, of windows \
         outside buffers {} {:.1} MiB, of textures {} {:.1} MiB ({:.1} MiB of title memory); {pages}",
        pool.iter().map(|&(s, e)| format!("{s:#x}+{:#x}", e - s)).collect::<Vec<_>>().join(", "),
        mib(reserved as u64),
        buffers[0],
        mib(buffers[1]),
        buffers[2],
        mib(buffers[3]),
        textures.len(),
        mib(texture_host),
        mib(texture_title),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_pages_recomputes_when_generation_changes_after_read() {
        let mut calls = 0usize;
        let mut out = Vec::new();
        let generation = read_pages_with(
            |from, to, dst| {
                calls += 1;
                match calls {
                    1 => {
                        assert_eq!((from, to), (0x10_0000, 0x20_0000));
                        dst.push((0x10_0000, [1, 0]));
                        Some(10)
                    }
                    2 => {
                        assert_eq!((from, to), (0, 0));
                        Some(11)
                    }
                    3 => {
                        assert_eq!((from, to), (0x10_0000, 0x20_0000));
                        dst.push((0x10_0000, [2, 7]));
                        Some(11)
                    }
                    4 => {
                        assert_eq!((from, to), (0, 0));
                        Some(11)
                    }
                    _ => unreachable!("unexpected call {calls}"),
                }
            },
            &[(0x10_0000, 0x20_0000)],
            &mut out,
        );
        assert_eq!(generation, Some(11));
        assert_eq!(out, [(0x10_0000, [2, 7])]);
        assert_eq!(calls, 4);
    }

    #[test]
    fn pool_pages_recomputes_on_torn_multi_range_read() {
        let mut calls = 0usize;
        let mut out = Vec::new();
        let ranges = [(0x10_0000, 0x20_0000), (0x30_0000, 0x40_0000)];
        let generation = read_pages_with(
            |from, to, dst| {
                calls += 1;
                match calls {
                    1 => {
                        assert_eq!((from, to), ranges[0]);
                        dst.push((0x10_0000, [1, 0]));
                        Some(5)
                    }
                    2 => {
                        assert_eq!((from, to), ranges[1]);
                        dst.push((0x30_0000, [1, 1]));
                        Some(6)
                    }
                    3 => {
                        assert_eq!((from, to), ranges[0]);
                        dst.push((0x10_0000, [2, 0]));
                        Some(6)
                    }
                    4 => {
                        assert_eq!((from, to), ranges[1]);
                        dst.push((0x30_0000, [2, 1]));
                        Some(6)
                    }
                    5 => {
                        assert_eq!((from, to), (0, 0));
                        Some(6)
                    }
                    _ => unreachable!("unexpected call {calls}"),
                }
            },
            &ranges,
            &mut out,
        );
        assert_eq!(generation, Some(6));
        assert_eq!(out, [(0x10_0000, [2, 0]), (0x30_0000, [2, 1])]);
        assert_eq!(calls, 5);
    }

    #[test]
    fn pool_pages_returns_none_when_busy_or_unstable() {
        let mut out = Vec::new();
        assert_eq!(read_pages_with(|_, _, _| None, &[(0x10_0000, 0x20_0000)], &mut out), None);

        let mut next = 1u64;
        let mut calls = 0usize;
        let res = read_pages_with(
            |_, _, dst| {
                calls += 1;
                dst.push((0x10_0000, [1, calls]));
                let g = next;
                next += 1;
                Some(g)
            },
            &[(0x10_0000, 0x20_0000)],
            &mut out,
        );
        assert_eq!(res, None);
        assert_eq!(calls, MAPPED_PAGES_RETRIES * 2);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn log_pool_summary_recomputes_when_generation_changes_after_use() {
        let mut calls = 0usize;
        let pool = [(0x10_0000, 0x30_0000)];
        let buffers = [(0x10_0000, 0x20_0000)];
        let summary = summarize_pool_with(
            |from, to, dst| {
                calls += 1;
                match calls {
                    1 => {
                        assert_eq!((from, to), pool[0]);
                        dst.push((0x10_0000, [1, 0]));
                        Some(20)
                    }
                    2 => {
                        assert_eq!((from, to), (0, 0));
                        Some(21)
                    }
                    3 => {
                        assert_eq!((from, to), pool[0]);
                        dst.push((0x10_0000, [9, 0]));
                        dst.push((0x20_0000, [9, 0]));
                        Some(21)
                    }
                    4 => {
                        assert_eq!((from, to), (0, 0));
                        Some(21)
                    }
                    _ => unreachable!("unexpected call {calls}"),
                }
            },
            &pool,
            &buffers,
            &[],
            &[],
        )
        .expect("recomputed summary");
        assert_eq!(calls, 4);
        assert_eq!(summary.mapped, [(0x10_0000, [9, 0]), (0x20_0000, [9, 0])]);
        assert_eq!(summary.distinct_count, 1);
        assert_eq!(summary.shared, 2);
        assert_eq!(summary.most, 2);
        assert_eq!(summary.by_address, [1, 0, 0, 1]);
    }
}
