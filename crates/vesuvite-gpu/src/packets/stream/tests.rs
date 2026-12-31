//! Chunks, their pool, chunk borders and damaged words. The kinds have their tests in `packets::tests`.

use std::sync::atomic::Ordering::Relaxed;

use super::*;
use crate::packets::kinds::{Close, Draw, Topology};

fn topologies(packets: &mut Taken) -> Vec<u32> {
    let mut read = Vec::new();
    while let Some(packet) = packets.next() {
        let Packet::Topology(topology) = packet else { panic!("a {:?} packet", packet.kind()) };
        read.push(topology.topology);
    }
    read
}

#[test]
fn a_reader_gets_what_was_appended_and_the_writer_goes_on() {
    let mut stream = Stream::new();
    assert!(stream.is_empty());
    for topology in 0..3 {
        stream.push(Topology { topology });
    }
    assert!(!stream.is_empty());
    let mut first = stream.take();
    assert!(stream.is_empty());
    stream.push(Topology { topology: 3 });
    assert_eq!(first.next().map(|p| p.kind()), Some(Kind::Topology));
    stream.push(Topology { topology: 4 });
    assert_eq!(topologies(&mut first), [1, 2]);
    assert_eq!(topologies(&mut stream.take()), [3, 4]);
    assert!(stream.take().next().is_none());
}

#[test]
fn a_part_ends_at_its_number_and_what_is_put_back_goes_ahead_of_what_came_since() {
    const PACKETS: u32 = 20_000;
    let mut stream = Stream::new();
    let (mut appended, mut read) = (0..PACKETS, Vec::new());
    let mut append = |stream: &mut Stream, count: usize| appended.by_ref().take(count).for_each(|topology| stream.push(Topology { topology }));
    append(&mut stream, 9_000);
    let words = stream.words();
    assert_eq!(stream.filled.len(), 1);
    let mut taken = stream.take();
    assert!(taken.part(1).next().is_some_and(|packet| packet.kind() == Kind::Topology));
    read.push(0);
    stream.put_back(taken);
    assert!((1..=3).contains(&(words - stream.words())), "only what was read is gone");
    for round in 0.. {
        let mut taken = stream.take();
        assert!(stream.is_empty() && stream.words() == 0);
        append(&mut stream, if round % 3 == 0 { 700 } else { 0 });
        let most = [1, 64, 5_000, 0, 333][round % 5];
        let before = read.len();
        let mut part = taken.part(most);
        while let Some(packet) = part.next() {
            let Packet::Topology(topology) = packet else { panic!("a {:?} packet", packet.kind()) };
            read.push(topology.topology);
        }
        assert!(part.next().is_none());
        assert!(read.len() - before == most || taken.is_empty());
        let last = taken.is_empty();
        stream.put_back(taken);
        if last && stream.is_empty() {
            break;
        }
    }
    append(&mut stream, usize::MAX);
    read.extend(topologies(&mut stream.take()));
    assert_eq!(read, (0..PACKETS).collect::<Vec<_>>());
}

#[test]
fn no_packet_lies_over_a_chunk_border() {
    let mut stream = Stream::new();
    let sizes: Vec<usize> = (0..3000).map(|i| i * 7 % 97).collect();
    let values: Vec<u32> = (0..97).collect();
    for &n in &sizes {
        stream.constants(true, n as u32, 0, Some(&values[..n]));
    }
    let mut packets = stream.take();
    assert!(packets.chunks.len() > 5, "{} chunks", packets.chunks.len());
    assert!(packets.chunks.iter().all(|c| c.used <= CHUNK_WORDS && c.is_pooled()));
    for &n in &sizes {
        let Some(Packet::Constants { slot, values: Some(read), .. }) = packets.next() else { panic!("no constants") };
        assert_eq!((slot as usize, read), (n, &values[..n]));
    }
    assert!(packets.next().is_none());
    assert!(packets.chunks.is_empty(), "each chunk went back when it was read");
}

#[test]
fn a_chunk_is_filled_to_its_last_word() {
    let mut stream = Stream::new();
    let most = CHUNK_WORDS - 6;
    let values = vec![7; most];
    stream.constants(false, 0, 0, Some(&values));
    assert_eq!(stream.open.as_ref().unwrap().used, CHUNK_WORDS);
    stream.push(Close {});
    assert_eq!(stream.filled.len(), 1);
    let mut packets = stream.take();
    assert!(matches!(packets.next(), Some(Packet::Constants { values: Some(read), .. }) if read == values));
    assert!(matches!(packets.next(), Some(Packet::Close(_))));
}

#[test]
fn a_packet_longer_than_a_chunk_has_its_own_and_keeps_its_place() {
    // One word around the chunk's size, and one around the length a header holds.
    for n in [CHUNK_WORDS - 5, CHUNK_WORDS + 1, LONG as usize - 6, LONG as usize - 5, LONG as usize - 4, LONG as usize - 3, 1 << 20] {
        let values: Vec<u32> = (0..n as u32).collect();
        let mut stream = Stream::new();
        stream.push(Topology { topology: 1 });
        stream.constants(true, 9, 2, Some(&values));
        stream.push(Topology { topology: 2 });
        let mut packets = stream.take();
        assert_eq!(packets.chunks.len(), 3, "{n} constants");
        assert!(!packets.chunks[1].is_pooled());
        assert!(matches!(packets.next(), Some(Packet::Topology(t)) if { t.topology } == 1));
        assert!(matches!(packets.next(), Some(Packet::Constants { slot: 9, offset: 2, values: Some(read), .. }) if read == values));
        assert!(matches!(packets.next(), Some(Packet::Topology(t)) if { t.topology } == 2));
        assert!(packets.next().is_none());
    }
}

#[test]
fn a_chunk_out_of_room_for_notes_gives_way_to_the_next() {
    let mut stream = Stream::new();
    let count = CHUNK_NOTES as u64 + 5;
    for i in 1..=count {
        stream.table(true, 0, i, TableNote::Fill(crate::tablefill::Filled { layout: i, says: 7 }), None);
    }
    assert_eq!(stream.filled.len(), 1);
    assert_eq!(stream.filled[0].notes.capacity(), CHUNK_NOTES, "no note made the list of notes grow");
    let mut packets = stream.take();
    for i in 1..=count {
        assert!(matches!(packets.next(), Some(Packet::Table { handle, note: TableNote::Fill(filled), .. }) if handle == i && (filled.layout, filled.says) == (i, 7)));
    }
}

#[test]
fn the_pool_counts_its_bytes_and_keeps_no_more_than_its_cap() {
    let pool = Pool::new();
    let most = MOST_IDLE_BYTES / CHUNK_BYTES;
    let held: Vec<Chunk> = (0..most + 20).map(|_| pool.take(1)).collect();
    let all = (held.len() * CHUNK_BYTES) as u64;
    assert_eq!(pool.usage(), Usage { live: all, peak: all, idle: 0 });
    held.into_iter().for_each(|c| pool.give(c));
    let idle = (most * CHUNK_BYTES) as u64;
    assert!(idle <= MOST_IDLE_BYTES as u64);
    assert_eq!(pool.usage(), Usage { live: 0, peak: all, idle });

    let again = pool.take(CHUNK_WORDS);
    assert_eq!(pool.usage(), Usage { live: CHUNK_BYTES as u64, peak: all, idle: idle - CHUNK_BYTES as u64 });
    pool.give(again);

    let large = pool.take(CHUNK_WORDS + 1);
    assert_eq!(large.words.len(), CHUNK_WORDS + 2);
    let bytes = 4 * (CHUNK_WORDS as u64 + 2);
    assert_eq!(pool.usage().live, bytes);
    pool.give(large);
    assert_eq!(pool.usage(), Usage { live: 0, peak: all, idle }, "a large chunk is freed, not kept");
}

#[test]
fn a_chunk_given_back_is_empty() {
    let pool = Pool::new();
    let mut chunk = pool.take(1);
    chunk.used = 40;
    chunk.notes.push(Some(TableNote::Fill(crate::tablefill::Filled { layout: 1, says: 7 })));
    pool.give(chunk);
    let chunk = pool.take(1);
    assert_eq!((chunk.used, chunk.notes.len(), chunk.notes.capacity()), (0, 0, CHUNK_NOTES));
    assert_eq!(pool.live.load(Relaxed), CHUNK_BYTES as u64);
}

/// The error of a stream of two draws whose word `at` is `value`; the first header is word 1, the second word 7.
fn damage(at: usize, value: u32) -> Damaged {
    let mut stream = Stream::new();
    for first in [1, 2] {
        stream.push(Draw { vertices: 3, instances: 1, first, first_instance: 0 });
    }
    let mut packets = stream.take();
    packets.chunks[0].words[at].write(value);
    loop {
        match packets.try_next() {
            Ok(Some(_)) => {}
            Ok(None) => panic!("no damage found"),
            Err(damaged) => return damaged,
        }
    }
}

#[test]
fn a_damaged_header_is_an_error_with_the_words_around_it() {
    let good = header(Kind::Draw, 5);
    let damaged = damage(7, 0xDEAD_BEEF);
    assert_eq!((damaged.why, damaged.at, damaged.used, damaged.first), ("no packet header", 7, 12, 0));
    assert_eq!(damaged.around, [header(Kind::Pad, 1), good, 3, 1, 1, 0, header(Kind::Pad, 1), 0xDEAD_BEEF, 3, 1, 2, 0]);
    let said = damaged.to_string();
    assert!(said.contains("at word 7 of 12") && said.contains("deadbeef"), "{said}");

    for (value, why) in [
        (0, "no packet header"),
        (MARK << 24 | 0xEE << 16 | 5, "unknown packet kind"),
        (header(Kind::Draw, 0), "the packet is shorter than its header"),
        (header(Kind::Draw, 4), "the packet is shorter than its kind needs"),
        (header(Kind::Draw, 6), "the packet is longer than what was written"),
        (header(Kind::Topology, 5), "the packet is longer than its kind needs"),
        (header(Kind::DrawIndexed, 5), "the packet is shorter than its kind needs"),
        (header(Kind::Draw, LONG), "the packet is shorter than its kind needs"),
        (header(Kind::Pad, 2), "a pad is one word"),
    ] {
        assert_eq!(damage(7, value).why, why, "{value:#x}");
    }
    assert_eq!(damage(1, 5).at, 1);
}

#[test]
fn sixteen_words_are_shown_around_a_damaged_header() {
    let mut stream = Stream::new();
    for topology in 0..40 {
        stream.push(Topology { topology });
    }
    let mut packets = stream.take();
    packets.chunks[0].words[41].write(1);
    let damaged = loop {
        if let Err(damaged) = packets.try_next() {
            break damaged;
        }
    };
    assert_eq!((damaged.at, damaged.first, damaged.around.len(), damaged.around[8]), (41, 33, 16, 1));
}

#[test]
fn a_damaged_count_and_a_lost_note_are_errors() {
    let mut stream = Stream::new();
    stream.constants(false, 0, 0, Some(&[1, 2, 3]));
    let mut packets = stream.take();
    packets.chunks[0].words[5].write(4);
    assert_eq!(packets.try_next().err().unwrap().why, "the packet is shorter than its kind needs");

    stream.table(false, 0, 0x1000, TableNote::Fill(crate::tablefill::Filled { layout: 1, says: 7 }), None);
    let mut packets = stream.take();
    packets.chunks[0].notes[0] = None;
    assert_eq!(packets.try_next().err().unwrap().why, "the table's note is not in its place");
}

#[test]
fn a_look_ahead_sees_what_is_still_to_read_and_takes_nothing() {
    let mut stream = Stream::new();
    let count = CHUNK_NOTES as u64 + 5;
    for i in 0..count {
        stream.push(Topology { topology: i as u32 });
        stream.table(true, 0, i, TableNote::Fill(crate::tablefill::Filled { layout: i, says: 7 }), None);
    }
    let words = stream.words();
    let mut packets = stream.take();
    assert_eq!((packets.words(), packets.chunks.len()), (words, 2));
    assert!(matches!(packets.next(), Some(Packet::Topology(_))));
    let seen: Vec<Kind> = packets.ahead().collect();
    assert_eq!(seen.len() as u64, 2 * count - 1);
    let mut read = Vec::new();
    let mut tables = 0;
    while let Some(packet) = packets.next() {
        read.push(packet.kind());
        if let Packet::Table { handle, note, .. } = packet {
            assert!(matches!(note, TableNote::Fill(filled) if filled.layout == handle && handle == tables));
            tables += 1;
        }
    }
    assert_eq!((read, tables, packets.words()), (seen, count, 0));

    stream.push(Topology { topology: 1 });
    stream.push(Topology { topology: 2 });
    let mut packets = stream.take();
    let second = packets.chunks[0].used - 2;
    packets.chunks[0].words[second].write(0);
    assert_eq!(packets.ahead().count(), 1, "it ends where the reader will stop the process");
    assert!(packets.next().is_some() && packets.try_next().is_err());
}
