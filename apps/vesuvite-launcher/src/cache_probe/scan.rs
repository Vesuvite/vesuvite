//! Which records of a store's index are whole: the index is walked first, then every payload it names is read once, forwards.

use std::io::{ErrorKind, Read, Seek, SeekFrom};

use super::{HEADER_LEN, RECORD_LEN, crc4};
use crate::model::RecordCounts;

pub(super) const PAYLOAD_BUF_LEN: usize = 4 * 1024 * 1024;

/// A payload's place in the file, and the number of the record that names it.
type Place = (u64, u32, usize);

pub fn scan_index(idx: &[u8], dat: &mut (impl Read + Seek), dat_len: u64) -> RecordCounts {
    scan_steady(idx, dat, dat_len, PAYLOAD_BUF_LEN)
}

/// A file cut while it was read, by a vesuvite that repairs its store, is read again: what the buffer still held of the end is gone.
fn scan_steady(
    idx: &[u8],
    dat: &mut (impl Read + Seek),
    mut dat_len: u64,
    buf_len: usize,
) -> RecordCounts {
    loop {
        let counts = scan_index_buffered(idx, dat, dat_len, buf_len);
        let now = dat.seek(SeekFrom::End(0)).unwrap_or_else(|error| {
            tracing::warn!(%error, "cache check: the length of the store's data cannot be read, taking none of it for whole");
            0
        });
        if now >= dat_len || counts.valid_records == 0 {
            return counts;
        }
        tracing::warn!(was = dat_len, now, "cache check: the store's data is shorter than before, checking it again");
        dat_len = now;
    }
}

fn scan_index_buffered(
    idx: &[u8],
    dat: &mut (impl Read + Seek),
    dat_len: u64,
    buf_len: usize,
) -> RecordCounts {
    if idx.len() <= HEADER_LEN {
        return RecordCounts::default();
    }
    let records = &idx[HEADER_LEN..];
    let mut places: Vec<Place> = Vec::with_capacity(records.len() / RECORD_LEN);
    for (number, raw) in records.chunks_exact(RECORD_LEN).enumerate() {
        let Some((offset, len)) = payload_place(raw, dat_len) else {
            break;
        };
        places.push((offset, len, number));
    }
    let whole = whole_records(records, places, &mut Forwards::new(dat, buf_len));
    let (valid, torn) = records.split_at(whole * RECORD_LEN);
    let [pipelines, shared_blobs, aliases, epochs] = distinct_keys(valid);
    RecordCounts {
        pipelines,
        shared_blobs,
        aliases,
        epochs,
        valid_records: whole as u64,
        torn_tail_bytes: torn.len() as u64,
    }
}

fn word(raw: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]])
}

/// Where the record's payload lies; `None` if the record itself is bad.
fn payload_place(raw: &[u8], dat_len: u64) -> Option<(u64, u32)> {
    if crc4(&raw[0..52]) != word(raw, 52) {
        return None;
    }
    let (kind, stored_kind) = (raw[48], raw[49]);
    match kind {
        1 if (1..=5).contains(&stored_kind) => {}
        2..=4 if stored_kind == 0 => {}
        _ => return None,
    }
    let offset = u64::from(word(raw, 32)) | (u64::from(word(raw, 36)) << 32);
    let len = word(raw, 40);
    if offset < HEADER_LEN as u64 || len == 0 || (kind == 4 && len != 8) {
        return None;
    }
    let end = offset.checked_add(u64::from(len))?;
    (end <= dat_len).then_some((offset, len))
}

/// How many records from the first on have a whole payload.
fn whole_records(
    records: &[u8],
    mut places: Vec<Place>,
    dat: &mut Forwards<'_, impl Read + Seek>,
) -> usize {
    let mut whole = places.len();
    places.sort_unstable();
    for same in places.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        let (offset, len, first) = same[0];
        if first >= whole {
            continue;
        }
        let found = dat.payload_crc(offset, len);
        let bad = same
            .iter()
            .map(|&(_, _, number)| number)
            .find(|number| found != Some(word(records, number * RECORD_LEN + 44)));
        whole = bad.map_or(whole, |number| whole.min(number));
    }
    whole
}

/// The number of different keys of each kind, 1 to 4.
fn distinct_keys(valid: &[u8]) -> [u64; 4] {
    let mut keys: [Vec<&[u8; 32]>; 4] = Default::default();
    for raw in valid.chunks_exact(RECORD_LEN) {
        let key = raw.first_chunk().expect("a record is longer than its key");
        keys[usize::from(raw[48]) - 1].push(key);
    }
    keys.map(|mut keys| {
        keys.sort_unstable();
        keys.dedup();
        keys.len() as u64
    })
}

/// A file read through one buffer, with a seek only where the wanted bytes do not follow the last ones read.
struct Forwards<'a, R> {
    dat: &'a mut R,
    buf: Vec<u8>,
    start: u64,
    filled: usize,
    file_pos: Option<u64>,
}

impl<'a, R: Read + Seek> Forwards<'a, R> {
    fn new(dat: &'a mut R, buf_len: usize) -> Self {
        Self { dat, buf: vec![0; buf_len], start: 0, filled: 0, file_pos: None }
    }

    /// `None` if the payload cannot be read to its end.
    fn payload_crc(&mut self, offset: u64, len: u32) -> Option<u32> {
        let (mut at, end) = (offset, offset + u64::from(len));
        let mut hasher = blake3::Hasher::new();
        while at < end {
            let left = usize::try_from(end - at).unwrap_or(usize::MAX);
            if at < self.start || at >= self.start + self.filled as u64 {
                self.fill(at, left)?;
            }
            let from = (at - self.start) as usize;
            let to = self.filled.min(from.saturating_add(left));
            hasher.update(&self.buf[from..to]);
            at += (to - from) as u64;
        }
        Some(word(hasher.finalize().as_bytes(), 0))
    }

    /// Fills the buffer from `at` on, with at least one byte; `wanted` bytes belong to the payload, the rest is read ahead.
    fn fill(&mut self, at: u64, wanted: usize) -> Option<()> {
        self.filled = 0;
        let mut got = self.read_at(at, self.buf.len());
        if let Err(error) = &got
            && wanted < self.buf.len()
        {
            // The fault may lie behind this payload, which must not be blamed for it.
            tracing::warn!(at, wanted, %error, "cache check: reading ahead failed, reading the payload alone");
            got = self.read_at(at, wanted);
        }
        let filled = got.ok().filter(|&n| n > 0)?;
        (self.start, self.filled) = (at, filled);
        Some(())
    }

    fn read_at(&mut self, at: u64, most: usize) -> std::io::Result<usize> {
        if self.file_pos.take() != Some(at) {
            self.dat.seek(SeekFrom::Start(at))?;
        }
        loop {
            match self.dat.read(&mut self.buf[..most]) {
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
                Ok(n) => {
                    self.file_pos = Some(at + n as u64);
                    return Ok(n);
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "scan_tests.rs"]
pub(super) mod tests;
