//! The check of view heap picks, an option of the compiler under the records interface: a pick at [`FIRST_PAST`] or behind it is
//! counted beside the shaders' loop reports, in the buffer at [`LOOP_REPORT_SLOT`](crate::view_record::LOOP_REPORT_SLOT).
//!
//! Every program that picks has one entry of four words, found by its hash: hash (high, low), times, last index. A run of the program
//! writes the hash, whether its picks are inside or not, so the host sees which programs it checked. Two programs of one entry
//! show in turn, and share a count.

/// The first place behind the title's view pool: its persistent tables lie from here on.
pub const FIRST_PAST: u32 = 327_680;
/// The first dword of the entries: those before are the loop reports.
pub const AT: u32 = 1 << 18;
pub const ENTRIES: u32 = 1 << 16;
pub const WORDS: u32 = 4;
pub const HASH: u32 = 0;
pub const TIMES: u32 = 2;
pub const LAST: u32 = 3;
/// Dwords of the buffer, loop reports included.
pub const BUFFER_DWORDS: u32 = AT + ENTRIES * WORDS;

/// What a shader made with the check has compiled in.
pub const NUMBERS: [u32; 7] = [FIRST_PAST, AT, ENTRIES, WORDS, HASH, TIMES, LAST];

/// The entry of `program`.
pub const fn entry(program: u64) -> u32 {
    let (high, low) = ((program >> 32) as u32, program as u32);
    (low ^ high.wrapping_mul(0x9e37_79b1)) % ENTRIES
}

/// What an entry says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Picks {
    pub program: u64,
    /// Lanes that picked at or behind [`FIRST_PAST`], over all picks of the program.
    pub times: u32,
    /// One of the places they picked, if there are any.
    pub last: u32,
}

/// Entry `at` as it was read; `None` where no program wrote, or two at the same time.
pub fn read(at: u32, words: [u32; WORDS as usize]) -> Option<Picks> {
    let [high, low, times, last] = words;
    let program = u64::from(high) << 32 | u64::from(low);
    (words != [0; WORDS as usize] && entry(program) == at).then_some(Picks { program, times, last })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entry_says_whose_it_is() {
        for program in [0x0123_4567_89ab_cdef, 0xffff_ffff_0000_0000, 7] {
            let at = entry(program);
            assert!(at < ENTRIES);
            let words = [(program >> 32) as u32, program as u32, 3, 400_000];
            assert_eq!(read(at, words), Some(Picks { program, times: 3, last: 400_000 }));
            assert_eq!(read(at ^ 1, words), None, "a word of another program");
        }
        assert_eq!(read(0, [0; 4]), None);
    }
}
