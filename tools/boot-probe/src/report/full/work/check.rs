//! What the work on the card is held against: which accesses are allowed, which words must come back. No Vulkan here.

/// Bytes read at each end of a buffer.
pub const END: u64 = 64 << 10;
/// Words in them.
pub const WORDS: usize = END as usize / 4;
/// Where the card writes in the first [`END`] bytes of what the CPU wrote: 1 KiB in the middle of one page of 4 KiB.
pub const WRITTEN_AT: u64 = 4096 + 1536;
pub const WRITTEN: u64 = 1 << 10;
/// What the answers hold before the card wrote them.
pub const UNTOLD: u32 = 0xdead_beef;

const _: () = assert!(WRITTEN_AT / 4096 == (WRITTEN_AT + WRITTEN - 1) / 4096 && WRITTEN_AT.is_multiple_of(16) && END.is_multiple_of(16));

/// A buffer that has its memory.
#[derive(Clone, Debug)]
pub struct Live {
    pub name: &'static str,
    /// The card address asked for, and the one the driver gave.
    pub asked: u64,
    pub given: u64,
    pub len: u64,
    /// Where the CPU has its first byte, in coherent memory.
    pub cpu: Option<u64>,
}

impl Live {
    /// The first byte of the first and of the last [`END`] bytes.
    pub fn ends(&self) -> [u64; 2] {
        [self.given, self.given + self.len - END]
    }
}

/// Bytes the card reads or writes.
pub struct Access<'a> {
    pub what: String,
    pub of: &'a Live,
    pub at: u64,
    pub len: u64,
}

/// Why the card may not do this.
pub fn refusal(access: &Access<'_>) -> Option<String> {
    let Access { what, of, at, len } = access;
    let no = |why: String| Some(format!("{what}: {why}"));
    if of.given != of.asked || of.given == 0 {
        return no(format!("the buffer lies at {:#x} and not at {:#x}", of.given, of.asked));
    }
    if *len == 0 || !at.is_multiple_of(16) || !len.is_multiple_of(16) {
        return no(format!("{len:#x} bytes at {at:#x} are not on 16"));
    }
    match (at.checked_sub(of.given), at.checked_add(*len), of.given.checked_add(of.len)) {
        (Some(_), Some(end), Some(last)) if end <= last => None,
        _ => no(format!("{len:#x} bytes at {at:#x} are not inside {:#x} + {:#x}", of.given, of.len)),
    }
}

/// Word `n` of pattern `which`: no two patterns share a word, and none is 0.
pub const fn word(which: u32, n: u32) -> u32 {
    0xa000_0000 | which << 16 | n
}

/// The [`WORDS`] words of pattern `which`.
pub fn pattern(which: u32) -> Vec<u32> {
    (0..WORDS as u32).map(|n| word(which, n)).collect()
}

/// Pattern `which` with the words the card wrote, of pattern `new`, in their place.
pub fn with_written(which: u32, new: u32) -> Vec<u32> {
    let mut all = pattern(which);
    let first = WRITTEN_AT as usize / 4;
    for (n, place) in all[first..first + WRITTEN as usize / 4].iter_mut().enumerate() {
        *place = word(new, n as u32);
    }
    all
}

/// Every word compared; what is wrong, by the first one.
pub fn compare(got: &[u32], want: &[u32]) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!("{} words and not {}", got.len(), want.len()));
    }
    let wrong = got.iter().zip(want).filter(|(got, want)| got != want).count();
    let Some(first) = got.iter().zip(want).position(|(got, want)| got != want) else { return Ok(()) };
    let what = if got[first] == UNTOLD { ", which the card never wrote" } else { "" };
    Err(format!("{wrong} of {} words wrong, the first at byte {:#x}: {:#010x}{what}, and not {:#010x}", want.len(), first * 4, got[first], want[first]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn live() -> Live {
        Live { name: "x", asked: 0x1000_0000, given: 0x1000_0000, len: 1 << 20, cpu: None }
    }

    #[test]
    fn only_what_lies_whole_in_a_live_buffer_at_its_address_is_allowed() {
        let of = live();
        let asked = |of: &Live, at: u64, len: u64| refusal(&Access { what: "w".into(), of, at, len });
        for at in of.ends() {
            assert_eq!(asked(&of, at, END), None);
        }
        for (at, len) in [(of.given - 16, 32), (of.given + of.len - 16, 32), (of.given + of.len, 16), (of.given + 8, 16), (of.given, 24), (of.given, 0), (u64::MAX - 15, 32)] {
            assert!(asked(&of, at, len).is_some(), "{at:#x} + {len:#x}");
        }
        assert!(asked(&Live { given: 0x2000_0000, ..live() }, 0x2000_0000, 16).unwrap().contains("and not at 0x10000000"));
        assert!(asked(&Live { given: 0, asked: 0, ..live() }, 0, 16).is_some());
    }

    #[test]
    fn no_two_patterns_share_a_word() {
        let mut all: Vec<u32> = (0..20).flat_map(pattern).collect();
        all.sort_unstable();
        all.dedup();
        assert!(all.len() == 20 * WORDS && !all.contains(&0) && !all.contains(&UNTOLD));
    }

    #[test]
    fn one_wrong_byte_anywhere_is_found() {
        let want = with_written(3, 17);
        assert_eq!(compare(&want, &want), Ok(()));
        for at in [0, WRITTEN_AT as usize / 4 - 1, WRITTEN_AT as usize / 4, WORDS - 1] {
            let mut got = want.clone();
            got[at] ^= 0x100;
            assert!(compare(&got, &want).unwrap_err().contains(&format!("1 of 16384 words wrong, the first at byte {:#x}", at * 4)));
        }
        assert!(compare(&want[1..], &want).is_err());
        assert!(compare(&vec![UNTOLD; WORDS], &want).unwrap_err().contains("never wrote"));
    }
}
