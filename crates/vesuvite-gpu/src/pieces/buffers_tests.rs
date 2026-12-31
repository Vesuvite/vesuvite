//! The buffers' own rules; with a card that makes them: `crate::draw::linux::pieces_tests`.

use super::*;
pub(crate) const STEP: u64 = super::STEP;

/// Opens slots from `base` on, as many as `slots`.
pub(crate) fn open_for_test(base: u64, slots: u64) {
    super::super::open(base as usize, (slots * LARGE) as usize);
}

/// A piece of `len` bytes for buffer object `object`: its address.
pub(crate) fn piece(object: usize, len: u64) -> Option<u64> {
    let len = len.next_multiple_of(UNIT);
    place(len, |s, room| {
        let (slot, offset) = room?;
        Some(s.enter(object, slot, offset, memory_of(object), 16, 0, Kind::Other, len).0)
    })
}

/// The system copy of the piece that [`piece`] makes for `object`: 16 bytes.
pub(crate) fn memory_of(object: usize) -> usize {
    0x4000_0000 + object * 0x1000
}

/// Reads asked for at the address of a piece that was no more.
pub(crate) fn reads_with_no_piece() -> u64 {
    let rows = vesuvite_core::faults::snapshot();
    rows.iter().find(|r| (r.subsystem, r.name) == ("gpu.pieces", "read_no_piece")).map_or(0, |r| r.count)
}

/// The pieces and bytes that rest, and the pieces refused meanwhile.
pub(crate) fn resting() -> (usize, u64, u64) {
    let g = state();
    let s = g.as_ref().unwrap();
    (s.resting.len(), s.rested.bytes, WHILE_RESTING.get())
}

/// The bytes of buffers let go that the card still has.
pub(crate) fn going() -> u64 {
    GOING.load(Relaxed)
}

pub(crate) fn release(address: u64) {
    state().as_mut().unwrap().release(address);
}

/// What waited for submissions is looked at, as each submission does.
pub(crate) fn settle() {
    let gone = state().as_mut().unwrap().settle();
    drop(gone);
}

/// The bytes of the buffers in RAM, by first slot, and those the memory account has.
pub(crate) fn in_ram() -> (Vec<(u32, u64)>, u64) {
    let g = state();
    let s = g.as_ref().unwrap();
    let held = s.buffers.iter().filter(|(_, b)| b.place == Place::Pc).map(|(&slot, b)| (slot, b.held.as_ref().unwrap().size)).collect();
    (held, crate::hostmem::now().pools[crate::hostmem::Pool::Geometry as usize][Place::Pc as usize])
}

/// Waits until the thread has nothing left to do.
pub(crate) fn idle() {
    for _ in 0..2_000 {
        if !asked().ahead {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    panic!("the thread is still at it");
}

/// Large and own buffers alive; and made, made ahead, waited for, gone; made in RAM, slots refused.
pub(crate) fn counts() -> ([usize; 2], [u64; 4], [u64; 2]) {
    let g = state();
    let s = g.as_ref().unwrap();
    let larges = s.larges().count();
    ([larges, s.buffers.len() - larges], [&MADE, &MADE_AHEAD, &WAITED, &GONE].map(|c| c.load(Relaxed)), [IN_RAM.get(), SLOTS_REFUSED.get()])
}

#[test]
fn title_memory_several_pieces_were_made_from_counts_once() {
    assert_eq!(covered(vec![]), [0, 0]);
    // The same bytes twice, a part of them, and a part that goes on past their end.
    let twice = vec![(0x1000, 0x3000), (0x1000, 0x3000), (0x1800, 0x2000), (0x2800, 0x3800)];
    assert_eq!(covered(twice), [0x2800, 0x2000]);
    assert_eq!(covered(vec![(0x1001, 0x1fff), (0x5fff, 0x7001)]), [0xffe + 0x1002, 0x1000]);
}

#[test]
fn a_run_counts_as_low_by_its_longest_part_not_by_the_sum() {
    let mut s = State::default();
    assert!(!s.has_run(1));
    let free = BTreeMap::from([(0, AHEAD - 1), (AHEAD + 5, AHEAD - 1)]);
    s.buffers.insert(0, Buffer { resource: BufferId::from_parts(1, 1), place: Place::Card, units: 2 * AHEAD, free: Some(free), held: None });
    assert!(!s.has_run(AHEAD) && s.has_run(AHEAD - 1));
    assert_eq!(s.room(u64::from(AHEAD) * UNIT), Err(Lacks::Units(AHEAD)));
    assert_eq!(s.room(3 * UNIT), Ok((0, 0)));
    assert_eq!(s.room(OWN + 1), Err(Lacks::Own((OWN + 1 + TAIL).next_multiple_of(1 << 16))));
}

/// `n` live pieces at addresses from `base` on, with no buffer behind them.
pub(crate) fn live_pieces(base: u64, n: usize) -> Vec<u64> {
    open_for_test(base, 4);
    let mut g = state();
    let s = g.get_or_insert_with(State::default);
    (0..n).map(|i| s.enter(0x100 + i, 0, i as u64 * UNIT, memory_of(i), 16, 0, Kind::Other, UNIT).0).collect()
}

#[test]
fn ram_can_be_had_retries_address_refused_slots_and_fails_closed_otherwise() {
    let base = vesuvite_gpu_abi::address_map::PIECES.at;
    let mut tried = Vec::new();
    let ok = ram_can_be_had_with(base, |at| {
        tried.push(at);
        if at == base { Err(BackendError::AddressRefused("refused".into())) } else { Ok(()) }
    });
    assert!(ok.is_ok());
    assert_eq!(tried, [base, base + LARGE]);

    let mut tried = Vec::new();
    let oom = ram_can_be_had_with(base, |at| {
        tried.push(at);
        Err(BackendError::OutOfMemory("no ram".into()))
    });
    assert!(oom.is_err());
    assert_eq!(tried, [base], "non-address-refused errors fail immediately");

    let mut tried = Vec::new();
    let all_refused = ram_can_be_had_with(base, |at| {
        tried.push(at);
        Err(BackendError::AddressRefused("all refused".into()))
    });
    assert!(all_refused.is_err());
    assert_eq!(tried.len(), TRIES as usize);
}
