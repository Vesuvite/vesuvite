//! The shader interface, the thread form and the explicit layout of shared memory in a translation's identity.
use super::super::contracts::*;
use super::fixtures::{halves, host, options, output, plan, simple};
use vesuvite_gpu_abi::interface::compiled_numbers;
use std::collections::HashSet;

fn identity() -> CacheIdentity {
    output().cache_identity(host(), [3; 32], [4; 32])
}

fn under(k_high: u32) -> CacheIdentity {
    let mut id = identity();
    id.translation.options.k_high = k_high;
    id
}

fn refusal<T>(r: Result<T, V2Error>) -> (Phase, &'static str) {
    match r {
        Err(V2Error::Refused(r)) => (r.phase, r.obligation),
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("not refused"),
    }
}

#[test]
fn each_card_offset_is_its_own_identity() {
    let all = [0, 1, 1 << 8, 0x2d5b, u32::MAX];
    let headers: HashSet<Vec<u8>> = all.iter().map(|&i| under(i).header()).collect();
    assert_eq!(headers.len(), all.len());
    for &a in &all {
        let header = under(a).header();
        assert_eq!(CacheIdentity::decode(&header), Some(under(a)), "{a:?}");
        for &b in &all {
            assert_eq!(under(b).reopen(&header).is_some(), a == b, "{a:?} served as {b:?}");
        }
        for len in 0..header.len() {
            assert_eq!(CacheIdentity::decode(&header[..len]), None, "{a:?} cut to {len}");
        }
    }
}

#[test]
fn each_compiled_number_is_part_of_the_identity() {
    let records = under(0);
    let numbers = compiled_numbers();
    let mut seen = HashSet::from([records.header()]);
    for at in 0..numbers.len() {
        let mut changed = numbers;
        changed[at] += 1;
        let other = records.header_of(&changed);
        assert!(seen.insert(other.clone()), "number {at}");
        assert_eq!(CacheIdentity::decode(&other), None, "number {at}: another compiler's shader");
        assert_eq!(records.reopen(&other), None, "number {at}");
    }
}

#[test]
fn the_check_of_picks_is_part_of_the_identity() {
    let mut checked = under(0);
    checked.translation.options.check_picks = true;
    let header = checked.header();
    assert_eq!(under(0).reopen(&header), None);
    assert_eq!(checked.reopen(&under(0).header()), None);
    assert_eq!(CacheIdentity::decode(&header), Some(checked.clone()));
    for len in 0..header.len() {
        assert_eq!(CacheIdentity::decode(&header[..len]), None, "cut to {len}");
    }
}

#[test]
fn the_explicit_layout_is_part_of_the_identity() {
    let mut laid_out = identity();
    laid_out.translation.options.target.shared_layout = true;
    assert_eq!(identity().reopen(&laid_out.header()), None);
    assert_eq!(laid_out.reopen(&identity().header()), None);
    assert_eq!(CacheIdentity::decode(&laid_out.header()), Some(laid_out));
}

#[test]
fn the_thread_form_has_an_identity_and_no_halves() {
    let mut id = identity();
    id.translation.execution.model = WaveModel::Threads;
    assert_eq!(identity().reopen(&id.header()), None);
    assert_eq!(CacheIdentity::decode(&id.header()), Some(id));
    let threads = RouteRequest { model: WaveModel::Threads, ..halves() };
    assert_eq!(refusal(plan(simple(), threads)), (Phase::Wave, "uncertified lane remapping"));
}

#[test]
fn every_shader_has_a_push_plan() {
    let o = options();
    for made in [CertifiedRoute::certify(simple(), o, halves()), CertifiedRoute::certify_selected(simple(), o)] {
        assert!(WavePlan::seal(made.unwrap()).host().mem_meta.push_plan.is_some());
    }
}

/// What stood in a header of the slot lists where the interface's part is now, and the whole of it.
const LISTS: u8 = 0;

#[test]
fn a_header_of_the_slot_lists_is_not_read() {
    let of = |k_high| under(k_high).header();
    let (records, other) = (of(0), of(1));
    let mark = records.iter().zip(&other).position(|(a, b)| a != b).unwrap() - 1;
    // `k_high`, the digest of the interface's numbers, and whether picks are checked.
    let behind = mark + 1 + 4 + 32 + 1;
    let as_lists = [&records[..mark], &[LISTS], &records[behind..]].concat();
    assert_eq!(CacheIdentity::decode(&records), Some(under(0)));
    assert_eq!(CacheIdentity::decode(&as_lists), None);
    assert_eq!(CacheIdentity::decode_prefix(&as_lists), None);
}
