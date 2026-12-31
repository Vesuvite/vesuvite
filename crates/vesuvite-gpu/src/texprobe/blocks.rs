//! The constant blocks and texture-index tables of the materials draws named, as they were at the bind, against the card's copy of the title's graphics heap and against title memory.

use std::sync::Mutex;

use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, BufferId, CopyBufferRegion, GlobalBarrier, HostBackend};

use crate::host::FastMap;

const SHARDS: usize = 16;

/// What a bind named: the block's place in the material (`None`: its texture-index table) and its bytes then.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Block {
    pub(super) frame: u64,
    pub(super) material: usize,
    pub(super) which: Option<u16>,
    pub(super) bytes: Vec<u8>,
}

pub(super) struct Blocks([Mutex<FastMap<usize, Block>>; SHARDS]);

impl Default for Blocks {
    fn default() -> Self {
        Self(std::array::from_fn(|_| Mutex::default()))
    }
}

impl Blocks {
    pub(super) fn bound(&self, frame: u64, material: usize, which: Option<u16>, at: usize, bytes: &[u8]) {
        let mut shard = self.0[at / 64 % SHARDS].lock().unwrap_or_else(|e| e.into_inner());
        match shard.get_mut(&at) {
            Some(b) => {
                (b.frame, b.material, b.which) = (frame, material, which);
                if b.bytes != bytes {
                    b.bytes = bytes.to_vec();
                }
            }
            None => {
                shard.insert(at, Block { frame, material, which, bytes: bytes.to_vec() });
            }
        }
    }

    /// Those bound in the last `within` frames before `frame`, by address; older ones are forgotten.
    pub(super) fn recent(&self, frame: u64, within: u64) -> Vec<(usize, Block)> {
        let mut out = Vec::new();
        for shard in &self.0 {
            let mut shard = shard.lock().unwrap_or_else(|e| e.into_inner());
            shard.retain(|_, b| b.frame + within >= frame);
            out.extend(shard.iter().map(|(&at, b)| (at, b.clone())));
        }
        out.sort_unstable_by_key(|b| b.0);
        out
    }
}

/// Bytes of `heap` (the card's buffer, and the title address and length it stands for) at each of `ranges` (address, length); none: outside it, or not read (said).
fn read_card(backend: &dyn HostBackend, heap: (BufferId, u64, u64), ranges: &[(usize, usize)]) -> Vec<Option<Vec<u8>>> {
    let (buffer, start, len) = heap;
    let mut regions = Vec::with_capacity(ranges.len());
    let mut places = Vec::with_capacity(ranges.len());
    let mut total = 0u64;
    for &(at, size) in ranges {
        let size = size as u64;
        let inside = (at as u64).checked_sub(start).filter(|from| from + size <= len && size != 0);
        places.push(inside.map(|from| {
            regions.push(CopyBufferRegion { dst_offset: total, src_offset: from, size });
            let place = total as usize;
            total += size.next_multiple_of(4);
            place
        }));
    }
    if regions.is_empty() {
        return vec![None; ranges.len()];
    }
    let bytes = super::readback::with_buffer(backend, total, |cmd, to| {
        let written = GlobalBarrier {
            sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
        };
        backend.cmd_barrier(cmd, &[written], &[], &[]);
        backend.cmd_copy_buffer_regions(cmd, to, buffer, &regions);
    });
    ranges.iter().zip(places).map(|(&(_, size), place)| bytes.as_ref().zip(place).map(|(b, at)| b[at..at + size].to_vec())).collect()
}

/// A block's bytes in title memory before the card was read, on the card, and in title memory after.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Reading {
    before: Vec<u8>,
    card: Vec<u8>,
    after: Vec<u8>,
}

impl Reading {
    /// The card has what title memory had while it was read.
    fn current(&self) -> bool {
        self.card == self.before || self.card == self.after
    }
}

/// Reads `ranges` on the card and in title memory around that; none: one of the two could not be read.
pub(super) fn read(backend: &dyn HostBackend, heap: (BufferId, u64, u64), ranges: &[(usize, usize)]) -> Vec<Option<Reading>> {
    let title = || -> Vec<Option<Vec<u8>>> {
        let one = |&(at, size): &(usize, usize)| {
            let mut bytes = vec![0; size];
            super::read_title(at, &mut bytes).then_some(bytes)
        };
        ranges.iter().map(one).collect()
    };
    let before = title();
    let card = read_card(backend, heap, ranges);
    let after = title();
    before.into_iter().zip(card).zip(after).map(|((before, card), after)| Some(Reading { before: before?, card: card?, after: after? })).collect()
}

/// What the card has of a block at the picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Card {
    /// The bytes of the bind, which title memory still has.
    Same,
    /// Not the bind's, and title memory's now: the title put a new instance here since. A free leaves an instance's bytes alone (the pool is a bitmap beside it), and one last bound in frame f is given out again from frame f + 3 on (0x144FB0200, 0x1400F9F00), so a bind of the frames looked at may name one that is.
    Reused,
    /// Not title memory's: on its way, or a fault; a later look tells ([`Open`]).
    Open,
    Unread,
}

pub(super) fn judge(bound: &[u8], reading: Option<&Reading>) -> Card {
    match reading {
        None => Card::Unread,
        Some(r) if !r.current() => Card::Open,
        Some(r) if r.card == bound => Card::Same,
        Some(_) => Card::Reused,
    }
}

/// Frames between two looks at a block the card had other bytes of than title memory: every copy asked for before one is on the card at the next.
pub(super) const AGAIN: u64 = 8;
/// Looks at one the title keeps writing.
const LOOKS: u8 = 6;

/// A block the card had other bytes of than title memory.
#[derive(Clone, Debug)]
pub(super) struct Open {
    pub(super) at: usize,
    pub(super) block: Block,
    pub(super) due: u64,
    looks: u8,
    last: Reading,
}

/// What a later look says of an [`Open`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum After {
    /// The card has title memory's bytes: they were on their way.
    Arrived,
    /// Title memory has not changed since the last look, and the card still has other bytes.
    Fault(String),
    /// The title wrote it again between the looks: looked at once more.
    Again,
    /// So at every look, or it could not be read.
    Untold,
}

impl Open {
    pub(super) fn new(at: usize, block: Block, now: u64, reading: Reading) -> Self {
        Self { at, block, due: now + AGAIN, looks: 0, last: reading }
    }

    pub(super) fn look(&mut self, now: u64, reading: Option<Reading>) -> After {
        let Some(reading) = reading else { return After::Untold };
        if reading.current() {
            return After::Arrived;
        }
        if reading.before == reading.after && reading.before == self.last.after {
            return After::Fault(self.fault(&reading));
        }
        (self.last, self.due, self.looks) = (reading, now + AGAIN, self.looks + 1);
        if self.looks < LOOKS { After::Again } else { After::Untold }
    }

    fn fault(&self, r: &Reading) -> String {
        let differ = || r.card.iter().zip(&r.after).enumerate().filter(|(_, (c, t))| c != t).map(|(i, _)| i);
        let first = differ().next().unwrap_or(0);
        let hex = |b: &[u8]| b[first..b.len().min(first + 16)].iter().map(|b| format!("{b:02x}")).collect::<String>();
        let bound = &self.block.bytes;
        let whose = match (r.card == *bound, r.after == *bound) {
            (true, _) => "the card still has the bytes of the last bind: the title wrote here since and nothing took it up",
            (_, true) => "title memory still has the bytes of the last bind, and the card never got them or lost them",
            _ if crate::texevents::losses::all_zero(&r.card) => "the card has zeros, neither the bytes of the last bind nor title memory's",
            _ => "the card has neither the bytes of the last bind nor title memory's",
        };
        format!(
            "{} differs in {} of {} bytes, first at +{first:#x}: the card has {}, title memory {}; {whose}",
            self.block.name(self.at),
            differ().count(),
            r.card.len(),
            hex(&r.card),
            hex(&r.after)
        )
    }
}

impl Block {
    pub(super) fn name(&self, at: usize) -> String {
        let which = self.which.map_or_else(|| "texture-index table".to_owned(), |k| format!("constant block {k}"));
        format!("material {:#x}: its {which} at {at:#x}, last bound in frame {}", self.material, self.frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_is_kept_as_it_was_at_its_last_bind() {
        let blocks = Blocks::default();
        blocks.bound(1, 10, Some(0), 0x1000, &[1, 2, 3, 4]);
        blocks.bound(5, 10, Some(0), 0x1000, &[1, 2, 3, 5]);
        blocks.bound(2, 11, None, 0x2000, &[9; 8]);
        let recent = blocks.recent(6, 2);
        assert_eq!(recent, [(0x1000, Block { frame: 5, material: 10, which: Some(0), bytes: vec![1, 2, 3, 5] })]);
    }

    fn reading(before: &[u8], card: &[u8], after: &[u8]) -> Reading {
        Reading { before: before.to_vec(), card: card.to_vec(), after: after.to_vec() }
    }

    fn open(last: Reading) -> Open {
        Open::new(0x1000, Block { frame: 5, material: 10, which: Some(0), bytes: vec![1, 2] }, 100, last)
    }

    #[test]
    fn a_reused_block_is_told_from_one_the_card_has_wrong() {
        let judged = |before, card, after| judge(&[1, 2], Some(&reading(before, card, after)));
        assert_eq!(judged(&[1, 2], &[1, 2], &[1, 2]), Card::Same);
        assert_eq!(judged(&[7, 8], &[7, 8], &[7, 8]), Card::Reused);
        assert_eq!(judged(&[7, 8], &[7, 8], &[9, 9]), Card::Reused, "written again only once the card was read");
        assert_eq!(judged(&[1, 2], &[7, 8], &[7, 8]), Card::Reused, "written while the card was read");
        assert_eq!(judged(&[7, 8], &[5, 5], &[7, 8]), Card::Open, "neither");
        assert_eq!(judged(&[7, 8], &[1, 2], &[7, 8]), Card::Open, "the title wrote, the card has the old bytes");
        assert_eq!(judged(&[1, 2], &[0, 0], &[1, 2]), Card::Open, "the title did not write, the card has others");
        assert_eq!(judge(&[1, 2], None), Card::Unread);
    }

    #[test]
    fn bytes_on_their_way_are_no_fault_and_bytes_that_never_come_are() {
        let late = reading(&[7, 8], &[1, 2], &[7, 8]);
        assert_eq!(open(late.clone()).look(108, Some(reading(&[7, 8], &[7, 8], &[7, 8]))), After::Arrived);
        let After::Fault(line) = open(late.clone()).look(108, Some(late.clone())) else { panic!("eight frames, and nothing came") };
        assert!(line.contains("differs in 2 of 2 bytes, first at +0x0: the card has 0102, title memory 0708; the card still has the bytes of the last bind"), "{line}");
        let After::Fault(line) = open(reading(&[7, 8], &[7, 5], &[7, 8])).look(108, Some(reading(&[7, 8], &[7, 5], &[7, 8]))) else { panic!("neither's bytes") };
        assert!(line.contains("differs in 1 of 2 bytes, first at +0x1: the card has 05, title memory 08; the card has neither"), "{line}");
        assert_eq!(open(late).look(108, None), After::Untold);
    }

    #[test]
    fn a_block_the_title_keeps_writing_is_looked_at_again_and_at_last_left() {
        let mut block = open(reading(&[0, 0], &[1, 2], &[0, 0]));
        for look in 1..LOOKS {
            let now = 100 + u64::from(look) * AGAIN;
            assert_eq!(block.look(now, Some(reading(&[look, 0], &[1, 2], &[look, 0]))), After::Again);
            assert_eq!(block.due, now + AGAIN);
        }
        assert_eq!(block.look(200, Some(reading(&[99, 0], &[1, 2], &[99, 0]))), After::Untold);
    }
}
