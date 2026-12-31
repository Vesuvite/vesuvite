//! What the card must hold of the fed heap, for the probe at a picture (`crate::texprobe`, `VSV_TEXTURE_PROBE=1`): the other checks compare title memory with what the feed says it sent, and see neither a direct write that did not arrive nor two that came in the wrong order.
//!
//! **The frame heaps' buffers filled last**: every range written back since they were flipped to, with title memory's bytes, but for what a copy still waits for. The title fills them no more until the flip after next, so title memory is what it was; an answer is good only if no flip came until the card was read ([`Expected::still`]).
//!
//! Programs write some of these bytes on the card: the title writes a draw packet with counts of 0, and its culling fills them in. The packets are noted as the title builds them ([`packet`]), so each differing byte is told apart by the field it lies in ([`Field`]). A program names these fields by offsets into one view of the whole heap, so no declared range tells them.
//!
//! **Bytes written back twice** in a turn are noted too, and whether a list was begun in between: from then on the card may have filled a count, and title memory's 0 must not go over it.
//!
//! **The region written back whole**: the bytes of the last copies, but for the lines a copy still waits for. Lines that went up again while the card was read are left out.

use std::collections::BTreeMap;

use super::*;

/// The memory of a draw packet the title built (`drawpacket_build`), by title address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Packet {
    /// Indexed draws' arguments, 20 bytes each. The last one is a slot of zeros behind the draws.
    pub args: usize,
    pub args_count: usize,
    /// Its other draws, and the bytes of each: 12 or 16.
    pub entries: usize,
    pub entries_bytes: usize,
    pub entry: usize,
    /// The record of the view's constants, 140 bytes.
    pub view: usize,
}

const ARGS: usize = 20;
const VIEW: usize = 140;

/// Where in a packet a byte lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Field {
    /// The second word of an indexed draw: its number of instances.
    Instances,
    /// The slot behind the draws.
    Behind,
    /// The first word of another draw: its number of groups or instances.
    Groups,
    /// Another byte of these, at this offset in its element.
    Args(usize),
    Entry(usize),
    View(usize),
    /// In no packet the title built in that turn.
    None,
}

impl Field {
    /// Whether the title leaves it 0 for its culling on the card to fill in.
    pub(crate) fn is_the_cards(self) -> bool {
        matches!(self, Field::Instances | Field::Behind | Field::Groups)
    }
}

impl Packet {
    fn parts(&self) -> [(usize, usize); 3] {
        [(self.args, self.args_count * ARGS), (self.entries, self.entries_bytes), (self.view, VIEW)]
    }

    fn field(&self, part: usize, offset: usize) -> Field {
        match part {
            0 if offset / ARGS + 1 == self.args_count => Field::Behind,
            0 if (4..8).contains(&(offset % ARGS)) => Field::Instances,
            0 => Field::Args(offset % ARGS),
            1 if offset % self.entry.max(1) < 4 => Field::Groups,
            1 => Field::Entry(offset % self.entry.max(1)),
            _ => Field::View(offset),
        }
    }
}

/// The packets of a turn, by where each of their parts begins.
#[derive(Default)]
pub(crate) struct Packets(BTreeMap<usize, (usize, usize, Packet)>);

impl Packets {
    fn add(&mut self, packet: Packet) {
        for (part, (from, len)) in packet.parts().into_iter().enumerate().filter(|(_, p)| p.0 != 0 && p.1 != 0) {
            self.0.insert(from, (from + len, part, packet));
        }
    }

    pub(crate) fn field(&self, at: usize) -> Field {
        match self.0.range(..=at).next_back() {
            Some((from, (to, part, packet))) if at < *to => packet.field(*part, at - from),
            _ => Field::None,
        }
    }
}

/// What a turn's announcements were.
#[derive(Default)]
struct Turned {
    ranges: Vec<(usize, usize)>,
    /// By start: a range's end, and the last list begun when it was written back.
    by_start: BTreeMap<usize, (usize, u64)>,
    packets: Packets,
    twice: Twice,
}

/// Whether a list was declared to write the line of `at` on the card in the turn before the last flip: there the title's write-back of a whole heap leaves out what it did not change (`super::lines`).
pub(crate) fn left_to_the_card(at: usize) -> bool {
    LANES.direct.lines().is_some_and(|lines| lines.was_the_cards(at))
}

/// Ranges that hold bytes written back before in their turn: all, those with a list begun since, and the first of them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Twice {
    pub(crate) ranges: usize,
    pub(crate) after_a_list: usize,
    pub(crate) first: Option<(usize, usize)>,
}

impl Turned {
    fn written_back(&mut self, from: usize, to: usize, list: u64) {
        let met = self.by_start.range(..to).rev().take(64).filter(|(_, r)| from < r.0).map(|(_, r)| r.1).min();
        if let Some(earliest) = met {
            self.twice.ranges += 1;
            if earliest < list {
                self.twice.after_a_list += 1;
                self.twice.first.get_or_insert((from, to));
            }
        }
        let entry = self.by_start.entry(from).or_insert((to, list));
        entry.0 = entry.0.max(to);
        self.ranges.push((from, to));
    }
}

/// The turn's number, its announcements, and those of the turn before.
#[derive(Default)]
struct Filled {
    turn: u64,
    now: Turned,
    last: Turned,
}

static FILLED: Mutex<Option<Filled>> = Mutex::new(None);

fn filled<R>(with: impl FnOnce(&mut Filled) -> R) -> R {
    with(FILLED.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert_default())
}

/// `[from, to)` of a buffer the title fills was written back.
pub(super) fn written_back(from: usize, to: usize) {
    if crate::texprobe::on() {
        let list = crate::reclaim::HOST.ticket([0; 3]).recording();
        filled(|f| f.now.written_back(from, to, list));
    }
}

/// The title built a draw packet; `packet` says where.
pub fn packet(packet: impl FnOnce() -> Packet) {
    if crate::texprobe::on() {
        let packet = packet();
        filled(|f| f.now.packets.add(packet));
    }
}

/// The title's frame heaps flipped.
pub(super) fn turned() {
    if crate::texprobe::on() {
        filled(|f| {
            f.turn += 1;
            f.last = std::mem::take(&mut f.now);
        });
    }
}

/// `ranges` in order, with those that meet or touch joined.
pub(super) fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Bytes the card must have, by title address.
pub(crate) struct Expected {
    pub(crate) what: &'static str,
    pub(crate) ranges: Vec<(usize, Vec<u8>)>,
    /// The turn, for the frame heaps'.
    turn: Option<u64>,
}

/// The buffers the title filled before the last flip.
pub(crate) fn frame_heaps() -> Expected {
    let (turn, ranges) = filled(|f| (f.turn, joined(f.last.ranges.clone())));
    let (Some(first), Some(last)) = (ranges.first(), ranges.last()) else {
        return Expected { what: FRAME_HEAPS, ranges: Vec::new(), turn: Some(turn) };
    };
    let waiting = LANES.waiting_in(first.0, last.1);
    let read = |(from, to): (usize, usize)| {
        let mut bytes = vec![0; to - from];
        // (One that cannot be read is missing from what is compared, and the count says so.)
        crate::host::read_title(from as *const u8, &mut bytes).then_some((from, bytes))
    };
    let ranges = ranges.into_iter().flat_map(|(from, to)| outside(from, to, &waiting)).filter_map(read).collect();
    Expected { what: FRAME_HEAPS, ranges, turn: Some(turn) }
}

const FRAME_HEAPS: &str = "the frame heaps' buffers filled last";

/// The region written back whole, as it went up last.
pub(crate) fn whole_region() -> Expected {
    Expected { what: "the region written back whole", ranges: RESENT.sent_by_now(&LANES), turn: None }
}

impl Expected {
    /// The ranges (start, bytes) of it the card had to hold all the time until now; none if a flip came.
    pub(crate) fn still(&self) -> Vec<(usize, usize)> {
        let all = self.ranges.iter().map(|(at, bytes)| (*at, bytes.len()));
        if let Some(turn) = self.turn {
            return if turn == filled(|f| f.turn) { all.collect() } else { Vec::new() };
        }
        let now: BTreeMap<usize, Vec<u8>> = RESENT.sent_by_now(&LANES).into_iter().collect();
        self.ranges.iter().filter(|(at, bytes)| now.get(at) == Some(bytes)).map(|(at, bytes)| (*at, bytes.len())).collect()
    }

    /// Of the frame heaps': the field each of `places` lies in, and what was written back twice; `None` for other memory, or once a flip came.
    pub(crate) fn fields(&self, places: &[usize]) -> Option<(Vec<Field>, Twice)> {
        let turn = self.turn?;
        filled(|f| (f.turn == turn).then(|| (places.iter().map(|&at| f.last.packets.field(at)).collect(), f.last.twice)))
    }
}

#[cfg(test)]
pub(crate) fn expected_for_test(ranges: Vec<(usize, Vec<u8>)>) -> Expected {
    Expected { what: "a test's", ranges, turn: None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_that_touch_are_one() {
        assert_eq!(joined(vec![(8, 9), (1, 3), (3, 5), (2, 4), (6, 7)]), [(1, 5), (6, 7), (8, 9)]);
        assert_eq!(joined(vec![]), []);
    }

    #[test]
    fn a_byte_of_a_packet_is_told_by_its_field() {
        let mut packets = Packets::default();
        packets.add(Packet { args: 0x1000, args_count: 3, entries: 0x2000, entries_bytes: 24, entry: 12, view: 0x3000 });
        packets.add(Packet { args: 0x4000, args_count: 2, entries: 0x4028, entries_bytes: 32, entry: 16, view: 0 });
        for (at, field) in [
            (0x1000, Field::Args(0)),
            (0x1004, Field::Instances),
            (0x1014 + 7, Field::Instances),
            (0x1014 + 8, Field::Args(8)),
            (0x1028, Field::Behind),
            (0x103b, Field::Behind),
            (0x103c, Field::None),
            (0x200c, Field::Groups),
            (0x2010, Field::Entry(4)),
            (0x2018, Field::None),
            (0x308b, Field::View(139)),
            (0x4038, Field::Groups),
            (0x403c, Field::Entry(4)),
            (0xfff, Field::None),
        ] {
            assert_eq!(packets.field(at), field, "{at:#x}");
        }
        assert!(Field::Instances.is_the_cards() && Field::Groups.is_the_cards() && !Field::Args(0).is_the_cards() && !Field::None.is_the_cards());
    }

    #[test]
    fn bytes_written_back_twice_are_noted_with_the_lists_between() {
        let mut turn = Turned::default();
        turn.written_back(100, 200, 5);
        turn.written_back(200, 300, 6);
        assert_eq!(turn.twice, Twice::default(), "they touch");
        turn.written_back(250, 260, 6);
        assert_eq!((turn.twice.ranges, turn.twice.after_a_list), (1, 0));
        turn.written_back(0, 300, 7);
        assert_eq!(turn.twice, Twice { ranges: 2, after_a_list: 1, first: Some((0, 300)) });
    }
}
