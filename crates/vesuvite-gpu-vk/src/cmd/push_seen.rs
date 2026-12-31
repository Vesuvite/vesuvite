//! The push data of a command buffer as Vulkan has it, followed beside the state that decides what is pushed (`VSV_RECORD_CHECK=1`), and asked at every draw and dispatch that reads records: is each word it reads there, and the one it was given?
//!
//! Everything that pushes tells it: the flush here says its words, and a pass of our own or the upscaler ([`foreign`]) leaves all of it undefined.
//!
//! Words become undefined at the start of a command buffer and by a push under a layout with another push range. A bind takes none: "Binding a pipeline with a layout that is not compatible with the push constant layout does not disturb the push constant values" (Vulkan specification, vkCmdPushConstants). So a pipeline that is bound and never used between two draws is no loss.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, MutexGuard, OnceLock, PoisonError};

use ash::vk::{self, Handle as _};
use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::PipelineId;
use vesuvite_gpu_abi::push_plan::PUSH_WORDS;

use super::state::PushConstantRangeKey;

const WORDS: usize = PUSH_WORDS as usize;

pub(super) static DIFFERS: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.records", "push_differs").what("words a draw or dispatch with records reads that the command buffer does not have as its bind gave them");

/// Draws and dispatches asked, and the words they read.
static ASKED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// They are said at the first one and then once in so many.
const SAID_ONCE_IN: u64 = 1 << 18;

fn asked(compute: bool, words: u32) {
    let [draws, dispatches, all] = &ASKED;
    let (mine, other) = if compute { (dispatches, draws) } else { (draws, dispatches) };
    let words = all.fetch_add(words.into(), Relaxed) + u64::from(words);
    let mine = mine.fetch_add(1, Relaxed) + 1;
    if mine == 1 || mine.is_multiple_of(SAID_ONCE_IN) {
        let other = other.load(Relaxed);
        let (draws, dispatches) = if compute { (other, mine) } else { (mine, other) };
        tracing::info!(target: "vesuvite_gpu_vk::cmd", draws, dispatches, words, push_differs = DIFFERS.get(), "records: push data asked so far");
    }
}

/// Read once, and said once.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = cfg!(test) || std::env::var_os("VSV_RECORD_CHECK").is_some_and(|v| v == "1");
        tracing::info!(target: "vesuvite_gpu_vk::cmd", "records: the check of push data is {} (VSV_RECORD_CHECK)", if on { "on" } else { "off: push_differs says nothing" });
        if on {
            DIFFERS.register();
        }
        on
    })
}

/// Passes of our own that pushed into a command buffer since its list last looked, the newest of each. One table for all threads: a list may go on on another thread than the one its pass was recorded on. It holds open recordings only ([`forget`]).
static FOREIGN: LazyLock<Mutex<HashMap<vk::CommandBuffer, &'static str>>> = LazyLock::new(Mutex::default);

fn passes() -> MutexGuard<'static, HashMap<vk::CommandBuffer, &'static str>> {
    FOREIGN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `who`, a pass of our own or the upscaler, is about to push into `buffer`, whose list the caller has locked.
pub(crate) fn foreign(buffer: vk::CommandBuffer, who: &'static str) {
    if on() {
        passes().insert(buffer, who);
    }
}

/// The recording in `buffer` begins or is over: no pass stands in it.
pub(super) fn forget(buffer: vk::CommandBuffer) {
    if on() {
        passes().remove(&buffer);
    }
}

/// What the command buffer has.
#[derive(Clone, Debug)]
pub(super) struct PushSeen {
    words: [u32; WORDS],
    /// Bit i: word i is defined.
    defined: u64,
    /// The range of the layout they were pushed under.
    range: Option<PushConstantRangeKey>,
    /// Who pushed last, and who made words undefined last.
    by: &'static str,
    undone: &'static str,
}

fn bits(range: &Range<usize>) -> u64 {
    range.clone().fold(0, |bits, word| bits | 1 << word)
}

impl PushSeen {
    pub(super) const NEW: Self = Self { words: [0; WORDS], defined: 0, range: None, by: "nobody", undone: "the start of the command buffer" };

    /// Ahead of any call that asks or tells: passes of our own since the last one.
    fn catch_up(&mut self, buffer: vk::CommandBuffer) {
        if let Some(who) = passes().remove(&buffer) {
            (self.defined, self.range, self.by, self.undone) = (0, None, who, who);
        }
    }

    /// `by` pushed `words` from word `at` on into `buffer`, under a layout with `range`. Words under another range are undefined from here on.
    pub(super) fn pushed(&mut self, buffer: vk::CommandBuffer, range: PushConstantRangeKey, at: usize, words: &[u32], by: &'static str) {
        if !on() {
            return;
        }
        self.catch_up(buffer);
        if self.range != Some(range) {
            if self.range.is_some() {
                self.undone = by;
            }
            (self.defined, self.range) = (0, Some(range));
        }
        let run = at..at + words.len();
        self.words[run.clone()].copy_from_slice(words);
        self.defined |= bits(&run);
        self.by = by;
    }

    /// A draw or dispatch of `pipeline`, of the records interface, reads `runs` in `buffer`, which its bind gave as `wanted`. How many words it does not find.
    pub(super) fn reads(&mut self, buffer: vk::CommandBuffer, pipeline: Option<PipelineId>, compute: bool, wanted: &[u32; WORDS], runs: [Range<usize>; 2]) -> u32 {
        if !on() {
            return 0;
        }
        self.catch_up(buffer);
        let defined = if self.range == Some(PushConstantRangeKey::RECORDS) { self.defined } else { 0 };
        let read = bits(&runs[0]) | bits(&runs[1]);
        asked(compute, read.count_ones());
        let differ = (0..WORDS).filter(|&i| defined >> i & 1 == 0 || self.words[i] != wanted[i]).fold(0u64, |bits, i| bits | 1 << i) & read;
        if differ != 0 {
            let count = DIFFERS.hit();
            if count <= 16 || should_warn_pow2(count) {
                let first = differ.trailing_zeros() as usize;
                tracing::error!(
                    target: "vesuvite_gpu_vk::cmd",
                    count,
                    ?pipeline,
                    compute,
                    words = format_args!("{differ:#x}"),
                    undefined = format_args!("{:#x}", differ & !defined),
                    first,
                    has = format_args!("{:#x}", self.words[first]),
                    wants = format_args!("{:#x}", wanted[first]),
                    last_by = self.by,
                    undone_by = self.undone,
                    buffer = format_args!("{:#x}", buffer.as_raw()),
                    "records: a draw reads push data that is not what its bind gave (the first 16, then at counts that are a power of two)"
                );
            }
        }
        differ.count_ones()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECORDS: PushConstantRangeKey = PushConstantRangeKey::RECORDS;
    const OTHER: PushConstantRangeKey = PushConstantRangeKey { size: 128, ..RECORDS };

    /// Names no list of another test has: the table is one for the process.
    fn buffers<const N: usize>() -> [vk::CommandBuffer; N] {
        static NEXT: AtomicU64 = AtomicU64::new(0x5EE4_0000_0001);
        std::array::from_fn(|_| vk::CommandBuffer::from_raw(NEXT.fetch_add(1, Relaxed)))
    }

    fn words() -> [u32; WORDS] {
        std::array::from_fn(|i| i as u32 + 1)
    }

    /// A list that has pushed all its words.
    fn whole(list: vk::CommandBuffer) -> PushSeen {
        let mut seen = PushSeen::NEW;
        seen.pushed(list, RECORDS, 0, &words(), "records");
        seen
    }

    /// How many of the first eight it does not find.
    fn lost(seen: &mut PushSeen, list: vk::CommandBuffer) -> u32 {
        seen.reads(list, None, false, &words(), [0..8, 0..0])
    }

    #[test]
    fn a_word_that_was_never_pushed_or_is_another_is_found() {
        let ([list], words) = (buffers(), words());
        let mut seen = PushSeen::NEW;
        let mut reads = |seen: &mut PushSeen, runs| seen.reads(list, None, false, &words, runs);
        assert_eq!(reads(&mut seen, [0..4, 60..64]), 8, "nothing was pushed");
        seen.pushed(list, RECORDS, 0, &words[..8], "records");
        seen.pushed(list, RECORDS, 60, &words[60..], "records");
        assert_eq!(reads(&mut seen, [0..8, 60..64]), 0);
        assert_eq!(reads(&mut seen, [0..9, 60..64]), 1, "word 8 was never pushed");
        seen.pushed(list, RECORDS, 2, &[99], "records");
        assert_eq!(reads(&mut seen, [0..8, 60..64]), 1);
    }

    /// The same words under another range are lost all the same, and stay so until each is pushed again.
    #[test]
    fn a_push_under_another_range_takes_all_words_until_they_are_pushed_again() {
        let ([list], words) = (buffers(), words());
        let mut seen = whole(list);
        assert_eq!(lost(&mut seen, list), 0);
        seen.pushed(list, OTHER, 0, &words[..8], "another layout");
        assert_eq!(lost(&mut seen, list), 8);
        assert_eq!(seen.undone, "another layout");
        seen.pushed(list, RECORDS, 2, &words[2..3], "records");
        assert_eq!(lost(&mut seen, list), 7, "one word of eight came back");
        seen.pushed(list, RECORDS, 0, &words, "records");
        assert_eq!(lost(&mut seen, list), 0);
    }

    #[test]
    fn a_pass_of_ours_takes_the_words_of_its_own_command_buffer_only() {
        let [list, other] = buffers();
        let mut seen = whole(list);
        foreign(other, "a detile");
        assert_eq!(lost(&mut seen, list), 0);
        foreign(list, "a clear");
        foreign(other, "a detile");
        assert_eq!(lost(&mut seen, list), 8);
        seen.pushed(list, RECORDS, 2, &words()[2..3], "records");
        assert_eq!((seen.by, seen.undone), ("records", "a clear"));
        forget(other);
        assert_eq!(lost(&mut whole(other), other), 0, "a new recording in the same buffer");
    }

    /// A list goes over threads X, Y, X. The pass recorded on X is found on Y, and X does not find it a second time.
    #[test]
    fn a_pass_of_ours_is_found_once_on_whichever_thread_the_list_goes_on() {
        let [list] = buffers();
        let mut seen = whole(list);
        foreign(list, "a clear");
        std::thread::scope(|threads| {
            threads.spawn(|| {
                assert_eq!(lost(&mut seen, list), 8);
                seen.pushed(list, RECORDS, 0, &words(), "records");
            });
        });
        assert_eq!(lost(&mut seen, list), 0);
    }
}
