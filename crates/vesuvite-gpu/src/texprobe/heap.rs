//! The parts of the title's graphics heap that go up without the usual copies, or only where they changed (`crate::heapfeed::on_card`), against the card.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, CopyBufferRegion, GlobalBarrier, HostBackend};

use crate::heapfeed::history;
use crate::heapfeed::on_card::{self, Expected};

/// A flip meanwhile spoils an answer; with the present held back by the probe they stop coming.
const TRIES: usize = 4;
/// Runs of differing bytes said in the log.
const SAID: usize = 16;
/// Places whose writers are said.
const PLACES: usize = 8;

/// A byte that differs: its address, what went up, what the card has.
type Wrong = (usize, u8, u8);

/// The bytes of `expected`'s ranges that differ from `card`, read for them one after another (each on 4).
fn differing(expected: &Expected, card: &[u8]) -> Vec<Wrong> {
    let (mut place, mut wrong) = (0, Vec::new());
    for (at, bytes) in &expected.ranges {
        let has = &card[place..place + bytes.len()];
        place += bytes.len().next_multiple_of(4);
        if has != bytes {
            wrong.extend(bytes.iter().zip(has).enumerate().filter(|(_, (a, b))| a != b).map(|(i, (went, is))| (at + i, *went, *is)));
        }
    }
    wrong
}

/// `wrong` in runs of bytes at most 16 apart: the first one, how many, and what went up and what the card has in the first 8 of them.
fn runs(wrong: &[Wrong]) -> Vec<(usize, usize, Vec<(u8, u8)>)> {
    let mut out: Vec<(usize, usize, Vec<(u8, u8)>)> = Vec::new();
    let mut last = 0;
    for &(at, went, is) in wrong {
        match out.last_mut() {
            Some(run) if at - last <= 16 => {
                run.1 += 1;
                if run.2.len() < 8 {
                    run.2.push((went, is));
                }
            }
            _ => out.push((at, 1, vec![(went, is)])),
        }
        last = at;
    }
    out
}

/// `wrong` as places with at most 4 KiB between two of their bytes: from, to, how many; the largest first, no more than [`PLACES`].
fn largest_places(wrong: &[Wrong]) -> Vec<(usize, usize, usize)> {
    let mut out: Vec<(usize, usize, usize)> = Vec::new();
    for &(at, ..) in wrong {
        match out.last_mut() {
            Some(place) if at < place.1 + 4096 => (place.1, place.2) = (at + 1, place.2 + 1),
            _ => out.push((at, at + 1, 1)),
        }
    }
    out.sort_by_key(|place| std::cmp::Reverse(place.2));
    out.truncate(PLACES);
    out
}

/// The bytes of `[from, to)` that went up, and the card's; 0 in both where nothing was compared.
fn around(expected: &Expected, card: &[u8], from: usize, to: usize) -> (Vec<u8>, Vec<u8>) {
    let (mut went, mut is, mut place) = (vec![0; to - from], vec![0; to - from], 0);
    for (at, bytes) in &expected.ranges {
        let (a, b) = (from.max(*at), to.min(at + bytes.len()));
        if a < b {
            went[a - from..b - from].copy_from_slice(&bytes[a - at..b - at]);
            is[a - from..b - from].copy_from_slice(&card[place + a - at..place + b - at]);
        }
        place += bytes.len().next_multiple_of(4);
    }
    (went, is)
}

fn read(backend: &dyn HostBackend, expected: &Expected) -> Option<Vec<u8>> {
    let (buffer, start, len) = crate::heapfeed::card_buffer()?;
    let mut total = 0;
    let mut regions = Vec::with_capacity(expected.ranges.len());
    for (at, bytes) in &expected.ranges {
        let (from, size) = ((*at as u64).checked_sub(start)?, bytes.len() as u64);
        if from + size > len {
            return None;
        }
        regions.push(CopyBufferRegion { dst_offset: total, src_offset: from, size });
        total += size.next_multiple_of(4);
    }
    super::readback::with_buffer(backend, total, |cmd, to| {
        let written = GlobalBarrier { sync: [BarrierSync::ALL.0, BarrierSync::COPY.0], access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0] };
        backend.cmd_barrier(cmd, &[written], &[], &[]);
        backend.cmd_copy_buffer_regions(cmd, to, buffer, &regions);
    })
}

/// Compares both parts with the card and says what came of it; every differing byte goes into `<picture>.heap.tsv`.
pub(super) fn say(backend: &dyn HostBackend, picture: &Path) {
    let mut table = String::from("what\taddress\twent_up\tcard\tfield\n");
    for ask in [on_card::frame_heaps as fn() -> Expected, on_card::whole_region] {
        if !(0..TRIES).any(|_| compare(backend, &ask(), &mut table)) {
            tracing::warn!("heap probe: {}: not compared (nothing went up, a flip came at each of {TRIES} tries, or the card was not read)", ask().what);
        }
    }
    let list = picture.with_extension("heap.tsv");
    if let Err(e) = std::fs::write(&list, table) {
        tracing::error!(error = %e, path = %list.display(), "heap probe: the list of differing bytes was not written");
    }
}

/// Whether `expected` could be compared; what came of it is said.
fn compare(backend: &dyn HostBackend, expected: &Expected, table: &mut String) -> bool {
    if expected.ranges.is_empty() {
        return false;
    }
    let Some(card) = read(backend, expected) else { return false };
    let what = expected.what;
    let mut wrong = differing(expected, &card);
    // A range that went up again while the card was read may rightly have other bytes.
    let still = expected.still();
    if still.is_empty() {
        return false;
    }
    wrong.retain(|w| still.iter().any(|(from, len)| (*from..from + len).contains(&w.0)));
    let places: Vec<usize> = wrong.iter().map(|w| w.0).collect();
    let fields = expected.fields(&places);
    let mut by_field: BTreeMap<String, usize> = BTreeMap::new();
    let mut left = Vec::new();
    for (i, w) in wrong.iter().enumerate() {
        let field = fields.as_ref().map(|(fields, _)| fields[i]);
        let cards = field.is_some() && on_card::left_to_the_card(w.0);
        let name = if cards { "WrittenByAList".to_owned() } else { field.map_or_else(|| "-".to_owned(), |f| format!("{f:?}")) };
        let _ = writeln!(table, "{what}\t{:#x}\t{:#04x}\t{:#04x}\t{name}", w.0, w.1, w.2);
        *by_field.entry(name).or_default() += 1;
        if !cards && !field.is_some_and(|f| f.is_the_cards()) {
            left.push(*w);
        }
    }
    let bytes: usize = still.iter().map(|r| r.1).sum();
    tracing::info!(
        "heap probe: {what}: {} ranges, {:.2} MB compared with the card, {} bytes differ, {} of them where the card writes (counts the title leaves to it, and what a list was declared to write), {} UNEXPLAINED; by field {by_field:?}",
        still.len(),
        bytes as f64 / 1e6,
        wrong.len(),
        wrong.len() - left.len(),
        left.len(),
    );
    if let Some((_, twice)) = fields {
        tracing::info!(
            "heap probe: {what}: {} write-backs held bytes written back before in the turn, {} of them with a list begun in between (first {:x?})",
            twice.ranges,
            twice.after_a_list,
            twice.first,
        );
    }
    for (at, n, first) in runs(&left).iter().take(SAID) {
        tracing::error!("heap probe: {what}: {n} bytes differ from {at:#x} on (went up, on the card): {first:02x?}");
    }
    for (from, to, n) in largest_places(&left) {
        let (went, is) = around(expected, &card, from, to);
        tracing::error!("heap probe: {what}: {n} of the bytes in {from:#x}..{to:#x} differ; what came there, the latest first:");
        for line in history::of(from, to, &went, &is) {
            tracing::error!("heap probe:   {line}");
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_range_is_compared_with_its_own_place_in_what_was_read() {
        let expected = on_card::expected_for_test(vec![(0x1000, vec![1, 2, 3, 4, 5]), (0x2000, vec![6; 4]), (0x3000, vec![7; 3])]);
        // Each on 4 bytes, whatever lies between them.
        let card = [1, 2, 3, 4, 5, 99, 99, 99, 6, 6, 6, 6, 7, 7, 7, 99];
        assert_eq!(differing(&expected, &card), []);
        let card = [1, 2, 0, 4, 8, 99, 99, 99, 6, 6, 6, 6, 7, 7, 9, 99];
        let wrong = differing(&expected, &card);
        assert_eq!(wrong, [(0x1002, 3, 0), (0x1004, 5, 8), (0x3002, 7, 9)]);
        assert_eq!(runs(&wrong), [(0x1002, 2, vec![(3, 0), (5, 8)]), (0x3002, 1, vec![(7, 9)])]);
        assert_eq!(largest_places(&wrong), [(0x1002, 0x1005, 2), (0x3002, 0x3003, 1)]);
        assert_eq!(around(&expected, &card, 0x1002, 0x1005), (vec![3, 4, 5], vec![0, 4, 8]));
        assert_eq!(around(&expected, &card, 0x3001, 0x3004), (vec![7, 7, 0], vec![7, 9, 0]));
    }
}
