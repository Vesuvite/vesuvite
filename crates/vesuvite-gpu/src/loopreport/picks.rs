//! The check of view heap picks ([`vesuvite_gpu_abi::pick_report`]): which programs pick, and which of them behind the title's view pool.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use vesuvite_gpu_abi::pick_report::{AT, ENTRIES, Picks, TIMES, WORDS, read};

/// `1` compiles the check into every shader under records that picks; read once. It stands in those shaders' keys.
const SETTING: &str = "VSV_CHECK_PICKS";

/// Whether shaders under the records interface are made with the check.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os(SETTING).is_some_and(|v| v == "1"))
}

/// The programs found so far, by hash.
#[derive(Default)]
struct Programs(BTreeMap<u64, Behind>);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Behind {
    times: u64,
    last: u32,
}

impl Programs {
    /// Adds an entry the card wrote since the last look; the line it is worth, if its picks lie behind the pool.
    fn add(&mut self, picks: Picks) -> Option<String> {
        let of = self.0.entry(picks.program).or_default();
        if picks.times == 0 {
            return None;
        }
        *of = Behind { times: of.times + u64::from(picks.times), last: picks.last };
        Some(format!("picks: index past the view pool program={:016x} index={} times={}", picks.program, of.last, of.times))
    }

    /// What the run comes to.
    fn sum(&self) -> String {
        let past = self.0.values().filter(|of| of.times > 0).count();
        format!("picks: {past} past the view pool, {} programs that pick ran", self.0.len())
    }
}

static FOUND: Mutex<Programs> = Mutex::new(Programs(BTreeMap::new()));

/// Says what the shaders wrote behind the loop reports since the last look, from the buffer's dwords. Only the counts are taken out:
/// a hash that is cleared while its program runs would leave a count without a name.
pub(super) fn report(buffer: &[AtomicU32]) {
    let mut found = FOUND.lock().unwrap_or_else(|e| e.into_inner());
    let mut torn = 0u32;
    for at in 0..ENTRIES {
        let entry = &buffer[(AT + at * WORDS) as usize..][..WORDS as usize];
        let words = std::array::from_fn(|k| if k == TIMES as usize { entry[k].swap(0, Relaxed) } else { entry[k].load(Relaxed) });
        match read(at, words) {
            Some(picks) => {
                if let Some(line) = found.add(picks) {
                    tracing::error!("{line}");
                }
            }
            None => torn += u32::from(words != [0; WORDS as usize]),
        }
    }
    if torn > 0 {
        tracing::warn!(torn, "picks: entries two programs wrote at the same time; a pick in them has no name");
    }
}

/// The line at the end of the run. No program at all means that nothing was checked.
pub(super) fn end() {
    let found = FOUND.lock().unwrap_or_else(|e| e.into_inner());
    if found.0.is_empty() {
        tracing::warn!("{} (nothing was checked)", found.sum());
    } else {
        tracing::info!("{}", found.sum());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_gpu_abi::pick_report::{FIRST_PAST, entry};

    #[test]
    fn programs_are_counted_and_named_over_several_looks() {
        let mut found = Programs::default();
        assert_eq!(found.sum(), "picks: 0 past the view pool, 0 programs that pick ran");
        let picks = |program, times, last| {
            let words = [(program >> 32) as u32, program as u32, times, last];
            read(entry(program), words).unwrap()
        };
        assert_eq!(found.add(picks(0xAB_0000_0001, 0, 0)), None);
        assert_eq!(found.add(picks(7, 0, 0)), None);
        assert_eq!(found.sum(), "picks: 0 past the view pool, 2 programs that pick ran");
        let line = found.add(picks(7, 3, FIRST_PAST)).unwrap();
        assert_eq!(line, "picks: index past the view pool program=0000000000000007 index=327680 times=3");
        let line = found.add(picks(7, 2, FIRST_PAST + 1)).unwrap();
        assert_eq!(line, "picks: index past the view pool program=0000000000000007 index=327681 times=5");
        assert_eq!(found.add(picks(7, 0, 0)), None, "a later look without one keeps the count");
        assert_eq!(found.sum(), "picks: 1 past the view pool, 2 programs that pick ran");
    }
}
