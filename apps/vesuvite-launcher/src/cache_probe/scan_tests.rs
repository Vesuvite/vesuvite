//! The check of the payloads against the way it was done before: one seek and one read for every record, in index order.

use std::collections::HashSet;
use std::io::{self, Cursor};

use super::*;
use crate::cache_probe::tests::{encode_header, encode_record_with_crc};

/// The old way, kept as the yardstick.
pub(in crate::cache_probe) fn old_scan_index(idx: &[u8], dat: &mut (impl Read + Seek), dat_len: u64) -> RecordCounts {
    if idx.len() <= HEADER_LEN {
        return RecordCounts::default();
    }
    let mut keys: [HashSet<[u8; 32]>; 4] = Default::default();
    let mut valid_records = 0u64;
    let mut offset = HEADER_LEN;
    let mut buf = vec![0u8; 64 * 1024];
    while offset + RECORD_LEN <= idx.len() {
        let raw = &idx[offset..offset + RECORD_LEN];
        if crc4(&raw[0..52]) != u32::from_le_bytes(raw[52..56].try_into().unwrap()) {
            break;
        }
        let kind = raw[48];
        match kind {
            1 if (1..=5).contains(&raw[49]) => {}
            2..=4 if raw[49] == 0 => {}
            _ => break,
        }
        let dat_offset = u64::from_le_bytes(raw[32..40].try_into().unwrap());
        let len = u32::from_le_bytes(raw[40..44].try_into().unwrap());
        if dat_offset < HEADER_LEN as u64 || len == 0 || (kind == 4 && len != 8) {
            break;
        }
        if dat_offset.checked_add(u64::from(len)).is_none_or(|end| end > dat_len) {
            break;
        }
        let payload_crc = u32::from_le_bytes(raw[44..48].try_into().unwrap());
        if !old_verify(dat, dat_offset, len, payload_crc, &mut buf) {
            break;
        }
        keys[usize::from(kind) - 1].insert(raw[0..32].try_into().unwrap());
        valid_records += 1;
        offset += RECORD_LEN;
    }
    let [pipelines, shared_blobs, aliases, epochs] = keys.map(|keys| keys.len() as u64);
    RecordCounts { pipelines, shared_blobs, aliases, epochs, valid_records, torn_tail_bytes: (idx.len() - offset) as u64 }
}

fn old_verify(dat: &mut (impl Read + Seek), offset: u64, len: u32, expected: u32, buf: &mut [u8]) -> bool {
    if dat.seek(SeekFrom::Start(offset)).is_err() {
        return false;
    }
    let mut remaining = len as usize;
    let mut hasher = blake3::Hasher::new();
    while remaining > 0 {
        let chunk = remaining.min(buf.len());
        if dat.read_exact(&mut buf[..chunk]).is_err() {
            return false;
        }
        hasher.update(&buf[..chunk]);
        remaining -= chunk;
    }
    u32::from_le_bytes(hasher.finalize().as_bytes()[..4].try_into().unwrap()) == expected
}

/// Counts what is read; a read that touches `bad` fails as a whole, and one read gives at most `most` bytes.
struct Counting<'a> {
    dat: Cursor<&'a [u8]>,
    bad: std::ops::Range<u64>,
    most: usize,
    interrupt: bool,
    bytes: u64,
    seeks: u64,
}

impl<'a> Counting<'a> {
    fn new(dat: &'a [u8]) -> Self {
        Self { dat: Cursor::new(dat), bad: 0..0, most: usize::MAX, interrupt: false, bytes: 0, seeks: 0 }
    }
}

impl Read for Counting<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.interrupt = !self.interrupt;
        if self.interrupt {
            return Err(ErrorKind::Interrupted.into());
        }
        let most = buf.len().min(self.most);
        let at = self.dat.position();
        if at < self.bad.end && at + most as u64 > self.bad.start {
            return Err(io::Error::other("a bad sector"));
        }
        let n = self.dat.read(&mut buf[..most])?;
        self.bytes += n as u64;
        Ok(n)
    }
}

impl Seek for Counting<'_> {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.seeks += 1;
        self.dat.seek(to)
    }
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as usize) % n
    }
}

fn dat_of(len: usize) -> Vec<u8> {
    let mut random = Random(len as u64);
    (0..len).map(|_| random.below(256) as u8).collect()
}

fn record(number: usize, dat: &[u8], offset: usize, len: usize) -> [u8; RECORD_LEN] {
    let mut key = [0; 32];
    key[..8].copy_from_slice(&number.to_le_bytes());
    encode_record_with_crc(1, 1, key, offset as u64, len as u32, crc4(&dat[offset..offset + len]))
}

fn index(records: &[[u8; RECORD_LEN]]) -> Vec<u8> {
    let mut idx = encode_header([7; 32], 1).to_vec();
    idx.extend(records.iter().flatten());
    idx
}

/// The counts of both ways, which must be the same, with buffers smaller and larger than the payloads.
fn both(idx: &[u8], dat: &[u8], dat_len: u64) -> RecordCounts {
    let old = old_scan_index(idx, &mut Cursor::new(dat), dat_len);
    for buf_len in [1, 7, 64, 1000, PAYLOAD_BUF_LEN] {
        assert_eq!(scan_index_buffered(idx, &mut Counting::new(dat), dat_len, buf_len), old, "buffer of {buf_len}");
    }
    old
}

#[test]
fn records_that_share_a_payload_are_each_judged_by_their_own_crc() {
    let dat = dat_of(1000);
    let mut records: Vec<_> = (0..6).map(|n| record(n, &dat, 100, 300)).collect();
    assert_eq!(both(&index(&records), &dat, 1000).valid_records, 6);
    records[4] = encode_record_with_crc(1, 1, [9; 32], 100, 300, 1);
    let counts = both(&index(&records), &dat, 1000);
    assert_eq!((counts.valid_records, counts.torn_tail_bytes), (4, 2 * RECORD_LEN as u64));
}

#[test]
fn the_first_bad_record_of_the_index_ends_it_wherever_its_payload_lies() {
    let good = dat_of(1000);
    // In the file: record 3, 0, 4, 1, 2.
    let places = [200, 400, 500, 100, 300];
    let records: Vec<_> = places.iter().enumerate().map(|(n, &at)| record(n, &good, at, 100)).collect();
    let mut idx = index(&records);
    idx.extend([0; 11]);
    for (broken, whole) in [(&[100][..], 3), (&[400], 1), (&[300], 4), (&[100, 300], 3), (&[100, 500], 2), (&[], 5)] {
        let mut dat = good.clone();
        for &at in broken {
            dat[at + 50] ^= 1;
        }
        let counts = both(&idx, &dat, 1000);
        assert_eq!(counts.valid_records, whole, "{broken:?}");
        assert_eq!(counts.torn_tail_bytes, (5 - whole) * RECORD_LEN as u64 + 11);
    }
}

#[test]
fn a_file_shorter_than_it_says_ends_the_records() {
    let dat = dat_of(1000);
    let records = [record(0, &dat, 64, 100), record(1, &dat, 850, 100), record(2, &dat, 300, 100)];
    assert_eq!(both(&index(&records), &dat[..900], 1000).valid_records, 1);
}

/// A file that is cut to `cut` bytes once the first read has returned.
struct CutWhileRead {
    dat: Cursor<Vec<u8>>,
    cut: usize,
}

impl Read for CutWhileRead {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.dat.read(buf)?;
        self.dat.get_mut().truncate(self.cut);
        Ok(n)
    }
}

impl Seek for CutWhileRead {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.dat.seek(to)
    }
}

#[test]
fn a_file_cut_while_it_is_read_ends_the_records_at_the_cut() {
    let dat = dat_of(192);
    let idx = index(&[encode_record_with_crc(2, 0, [1; 32], 64, 64, crc4(&dat[64..128])), record(1, &dat, 128, 64)]);
    let reader = || CutWhileRead { dat: Cursor::new(dat.clone()), cut: 128 };
    let old = old_scan_index(&idx, &mut reader(), 192);
    assert_eq!((old.valid_records, old.pipelines), (1, 0));
    assert_eq!(scan_index_buffered(&idx, &mut reader(), 192, 4096).valid_records, 2, "one pass alone takes the cut end from its buffer");
    assert_eq!(scan_index(&idx, &mut reader(), 192), old);
}

/// A file whose end nobody can find.
struct NoEnd<'a>(Cursor<&'a [u8]>);

impl Read for NoEnd<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.read(buf)
    }
}

impl Seek for NoEnd<'_> {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        if matches!(to, SeekFrom::End(_)) { Err(io::Error::other("no end")) } else { self.0.seek(to) }
    }
}

#[test]
fn a_file_whose_length_cannot_be_asked_again_is_taken_for_nothing() {
    let dat = dat_of(200);
    let counts = scan_index(&index(&[record(0, &dat, 64, 64)]), &mut NoEnd(Cursor::new(&dat)), 200);
    assert_eq!((counts.valid_records, counts.pipelines, counts.torn_tail_bytes), (0, 0, RECORD_LEN as u64));
}

#[test]
fn payloads_that_overlap_are_each_read_whole() {
    let dat = dat_of(3000);
    let places = [(64, 2900), (100, 50), (120, 1500), (64, 40), (1000, 1000), (2960, 40)];
    let mut records: Vec<_> = places.iter().enumerate().map(|(n, &(at, len))| record(n, &dat, at, len)).collect();
    assert_eq!(both(&index(&records), &dat, 3000).valid_records, 6);
    records[2] = encode_record_with_crc(1, 1, [9; 32], 120, 1500, 1);
    assert_eq!(both(&index(&records), &dat, 3000).valid_records, 2);
}

#[test]
fn a_fault_behind_a_payload_is_not_held_against_it() {
    let dat = dat_of(1000);
    let idx = index(&[record(0, &dat, 64, 100), record(1, &dat, 164, 100), record(2, &dat, 264, 100), record(3, &dat, 700, 100)]);
    for bad in [264..265, 300..301, 363..364, 500..501] {
        let reader = || Counting { bad: bad.clone(), ..Counting::new(&dat) };
        let old = old_scan_index(&idx, &mut reader(), 1000);
        assert_eq!(old.valid_records, if bad.start < 364 { 2 } else { 4 });
        for buf_len in [1, 90, 150, 1000] {
            assert_eq!(scan_index_buffered(&idx, &mut reader(), 1000, buf_len), old, "{bad:?}, buffer of {buf_len}");
        }
    }
}

#[test]
fn every_payload_is_read_once_and_forwards() {
    const LEN: usize = 1000;
    let dat = dat_of(HEADER_LEN + 200 * LEN);
    let records: Vec<_> = (0..600).map(|n| record(n, &dat, HEADER_LEN + (n * 77 % 200) * LEN, LEN)).collect();
    let mut reader = Counting::new(&dat);
    let counts = scan_index_buffered(&index(&records), &mut reader, dat.len() as u64, 4096);
    assert_eq!(counts.valid_records, 600);
    assert!(reader.bytes <= dat.len() as u64 + 4096, "{} bytes read of {}", reader.bytes, dat.len());
    assert!(reader.seeks <= 1, "{} seeks", reader.seeks);
}

#[test]
fn gaps_in_the_file_cost_one_seek_each_at_most() {
    let dat = dat_of(100_000);
    let records: Vec<_> = (0..90).map(|n| record(n, &dat, 100 + (n * 7 % 9) * 10_000 + (n % 10) * 100, 100)).collect();
    let mut reader = Counting::new(&dat);
    let counts = scan_index_buffered(&index(&records), &mut reader, dat.len() as u64, 2000);
    assert_eq!(counts.valid_records, 90);
    assert!(reader.bytes <= dat.len() as u64 + 2000, "{} bytes read", reader.bytes);
    assert!(reader.seeks <= 9, "{} seeks", reader.seeks);
}

#[test]
fn nothing_is_read_for_records_behind_a_known_bad_one() {
    let dat = dat_of(100_000);
    let mut records: Vec<_> = (0..90).map(|n| record(n, &dat, 100 + n * 1000, 1000)).collect();
    records[0] = encode_record_with_crc(1, 1, [9; 32], 100, 1000, 1);
    let mut reader = Counting::new(&dat);
    let counts = scan_index_buffered(&index(&records), &mut reader, dat.len() as u64, 4096);
    assert_eq!(counts.valid_records, 0);
    assert!(reader.bytes <= 4096, "{} bytes read", reader.bytes);
}

#[test]
fn random_stores_with_random_faults_count_as_before() {
    let mut random = Random(20_261_229);
    let (mut none, mut some, mut all, mut unreadable) = (0, 0, 0, 0);
    for store in 0..800 {
        let mut dat = dat_of(HEADER_LEN + 8 + random.below(3000));
        let room = dat.len() - HEADER_LEN;
        let mut places: Vec<(usize, usize)> = Vec::new();
        let mut records = Vec::new();
        for _ in 0..1 + random.below(24) {
            let place = match (random.below(4), places.last()) {
                (0, Some(_)) => places[random.below(places.len())],
                (1 | 2, Some(&(at, len))) if at + len + 40 <= dat.len() => (at + len, 1 + random.below(40)),
                _ => {
                    let at = random.below(room);
                    let most = [20, 200, 3000][random.below(3)];
                    (HEADER_LEN + at, 1 + random.below(most.min(room - at)))
                }
            };
            places.push(place);
            let (at, mut len) = place;
            let mut kind = 1 + random.below(4) as u8;
            if kind == 4 {
                if at + 8 <= dat.len() { len = 8 } else { kind = 3 }
            }
            let stored = if kind == 1 { 1 + random.below(5) as u8 } else { 0 };
            let key = [random.below(8) as u8; 32];
            records.push(encode_record_with_crc(kind, stored, key, at as u64, len as u32, crc4(&dat[at..at + len])));
        }
        let mut dat_len = dat.len() as u64;
        let mut bad = 0..0;
        let mut torn = 0;
        for _ in 0..random.below(3) {
            let hit = random.below(records.len());
            let raw = records[hit];
            let (at, len) = (u64::from_le_bytes(raw[32..40].try_into().unwrap()), word(&raw, 40));
            let mut key = [0; 32];
            key.copy_from_slice(&raw[..32]);
            let again = |kind, at, len, crc| encode_record_with_crc(kind, raw[49], key, at, len, crc);
            match random.below(9) {
                0 => records[hit][random.below(56)] ^= 1 << random.below(8),
                1 => records[hit] = again(raw[48], at, len, word(&raw, 44) ^ 1),
                2 => records[hit] = again([0, 5, 2, 1][random.below(4)], at, len, word(&raw, 44)),
                3 => records[hit] = again(raw[48], [0, 63, u64::MAX, dat_len][random.below(4)], len, word(&raw, 44)),
                4 => {
                    let at = random.below(dat.len());
                    dat[at] ^= 1;
                }
                5 => {
                    let gone = random.below(dat.len() / 4);
                    dat.truncate(dat.len() - gone);
                }
                6 => dat_len -= random.below(room / 4 + 1) as u64,
                7 => {
                    let start = (HEADER_LEN + random.below(room)) as u64;
                    bad = start..start + 1 + random.below(20) as u64;
                    unreadable += 1;
                }
                _ => torn = random.below(RECORD_LEN),
            }
        }
        let mut idx = index(&records);
        idx.extend(vec![0xEE; torn]);
        let most = 1 + random.below(500);
        let reader = || Counting { bad: bad.clone(), most, ..Counting::new(&dat) };
        let old = old_scan_index(&idx, &mut reader(), dat_len);
        for buf_len in [1 + random.below(30), 1 + random.below(600), 8192] {
            let new = scan_index_buffered(&idx, &mut reader(), dat_len, buf_len);
            assert_eq!(new, old, "store {store}, buffer of {buf_len}, one read of {most}");
        }
        match old.valid_records as usize {
            0 => none += 1,
            n if n == records.len() => all += 1,
            _ => some += 1,
        }
    }
    println!("stores with no whole record {none}, some {some}, all {all}; with an unreadable place {unreadable}");
    assert!(none >= 20 && some >= 150 && all >= 150 && unreadable >= 40, "{none} {some} {all} {unreadable}");
}
