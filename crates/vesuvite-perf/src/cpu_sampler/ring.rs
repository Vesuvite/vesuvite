//! Decoder for the records of one perf ring.

use std::ptr::NonNull;

const RECORD_LOST: u32 = 2;
const RECORD_COMM: u32 = 3;
const RECORD_THROTTLE: u32 = 5;
const RECORD_SAMPLE: u32 = 9;
const WORD: u64 = 8;
const COMM_WORDS: usize = 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Record {
    Sample {
        ip: u64,
        tid: u32,
    },
    Lost {
        count: u64,
    },
    /// The kernel paused the event because it fired too often.
    Throttled,
    /// `tid` can differ from the event's thread when one thread renames another.
    Renamed {
        tid: u32,
        name: String,
    },
}

/// The data area of a ring: a power-of-two number of 8-byte words the kernel writes.
pub(super) struct RingData {
    words: NonNull<u64>,
    mask: u64,
}

impl RingData {
    /// # Safety
    /// `words` must stay readable for `bytes` bytes, a power of two, as long as the value lives.
    pub(super) unsafe fn new(words: NonNull<u64>, bytes: usize) -> Self {
        assert!(bytes.is_power_of_two() && bytes >= WORD as usize);
        Self {
            words,
            mask: bytes as u64 - 1,
        }
    }

    fn word(&self, position: u64) -> u64 {
        // SAFETY: the masked offset is inside the area `new` was promised, and words are aligned.
        unsafe {
            self.words
                .as_ptr()
                .byte_add((position & self.mask & !(WORD - 1)) as usize)
                .read_volatile()
        }
    }

    /// Decodes `[tail, head)`; `Err` names the position of the first record that cannot be valid.
    pub(super) fn decode(
        &self,
        tail: u64,
        head: u64,
        mut emit: impl FnMut(Record),
    ) -> Result<(), u64> {
        let mut at = tail;
        while at != head {
            let left = head.wrapping_sub(at);
            let header = self.word(at);
            let kind = header as u32;
            let size = header >> 48;
            if left > self.mask + 1 || size < WORD || !size.is_multiple_of(WORD) || size > left {
                return Err(at);
            }
            let body = |index: u64| self.word(at.wrapping_add(WORD * (index + 1)));
            let words = size / WORD - 1;
            match kind {
                RECORD_SAMPLE if words >= 2 => emit(Record::Sample {
                    ip: body(0),
                    tid: (body(1) >> 32) as u32,
                }),
                RECORD_LOST if words >= 2 => emit(Record::Lost { count: body(1) }),
                RECORD_THROTTLE => emit(Record::Throttled),
                RECORD_COMM if words >= 2 => {
                    let mut text = [0u8; COMM_WORDS * WORD as usize];
                    for (index, chunk) in text.chunks_exact_mut(WORD as usize).enumerate() {
                        if (index as u64) + 1 < words {
                            chunk.copy_from_slice(&body(index as u64 + 1).to_ne_bytes());
                        }
                    }
                    let end = text.iter().position(|&b| b == 0).unwrap_or(text.len());
                    emit(Record::Renamed {
                        tid: (body(0) >> 32) as u32,
                        name: String::from_utf8_lossy(&text[..end]).into_owned(),
                    });
                }
                RECORD_SAMPLE | RECORD_LOST | RECORD_COMM => return Err(at),
                _ => {}
            }
            at = at.wrapping_add(size);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(kind: u32, bytes: u64) -> u64 {
        u64::from(kind) | bytes << 48
    }

    fn put(ring: &mut [u64], head: &mut u64, record: &[u64]) {
        for word in record {
            let index = (*head / WORD) as usize % ring.len();
            ring[index] = *word;
            *head += WORD;
        }
    }

    fn decode(ring: &mut [u64], tail: u64, head: u64) -> (Vec<Record>, Result<(), u64>) {
        let data = unsafe {
            RingData::new(
                NonNull::new(ring.as_mut_ptr()).unwrap(),
                size_of_val(&*ring),
            )
        };
        let mut records = Vec::new();
        let result = data.decode(tail, head, |record| records.push(record));
        (records, result)
    }

    #[test]
    fn records_that_wrap_the_end_are_decoded_whole() {
        let mut ring = vec![0u64; 16];
        // Two words before the end, so the first sample's last word lands at index 0.
        let tail = 5 * 16 * WORD + 14 * WORD;
        let mut head = tail;
        put(
            &mut ring,
            &mut head,
            &[header(RECORD_SAMPLE, 24), 0xabc, 7 << 32],
        );
        put(&mut ring, &mut head, &[header(RECORD_LOST, 24), 1, 42]);
        let name = |text: &[u8; 8]| u64::from_ne_bytes(*text);
        put(
            &mut ring,
            &mut head,
            &[
                header(RECORD_COMM, 32),
                9 << 32 | 1,
                name(b"render-t"),
                name(b"hread\0\0\0"),
            ],
        );
        put(&mut ring, &mut head, &[header(77, 16), 0]);
        put(
            &mut ring,
            &mut head,
            &[header(RECORD_THROTTLE, 32), 0, 0, 0],
        );
        let (records, result) = decode(&mut ring, tail, head);
        assert_eq!(result, Ok(()));
        assert_eq!(
            records,
            [
                Record::Sample { ip: 0xabc, tid: 7 },
                Record::Lost { count: 42 },
                Record::Renamed {
                    tid: 9,
                    name: "render-thread".into()
                },
                Record::Throttled,
            ]
        );
    }

    #[test]
    fn malformed_sizes_stop_the_decoder() {
        for size in [0, 4, 12, 4096] {
            let mut ring = vec![0u64; 16];
            let mut head = 0;
            put(
                &mut ring,
                &mut head,
                &[header(RECORD_SAMPLE, 24), 1, 0, header(1, size)],
            );
            let (records, result) = decode(&mut ring, 0, head);
            assert_eq!(records, [Record::Sample { ip: 1, tid: 0 }]);
            assert_eq!(result, Err(24), "size {size}");
        }
        let (records, result) = decode(&mut [header(RECORD_SAMPLE, 8); 4], 0, 1024);
        assert!(records.is_empty() && result == Err(0));
    }
}
