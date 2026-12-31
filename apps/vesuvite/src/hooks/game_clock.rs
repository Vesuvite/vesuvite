use vesuvite_game::hooks::GameClock;
use vesuvite_loader::PatchOp;

use super::manifest::{self, Absent, HookState};

const FEATURE: &str = "game_clock";
const SWITCH: &str = "VSV_GAME_CLOCK";
const WITHOUT: &str = "the game runs too fast whenever a frame is shorter than the frame-rate cap's (without a cap, shorter than 33 ms)";

/// Whether [`SWITCH`] leaves the title its own clock; `Err` for a value that is neither.
fn titles_own(switch: Option<&str>) -> Result<bool, String> {
    match switch.map(str::trim) {
        None | Some("" | "ours") => Ok(false),
        Some("title") => Ok(true),
        Some(other) => Err(format!("{SWITCH}={other} is neither `ours` nor `title`")),
    }
}

/// Writes the site's replacement, or nothing and `Err` when a byte of the title is another.
///
/// # Safety
/// `base` is the mapped image that `clock` is for, and no thread runs its code yet.
unsafe fn place(clock: &GameClock, base: usize) -> Result<(), String> {
    let new = clock.patched();
    // SAFETY: the caller's; the replacement leaves eax and falls into the same conversion as the title's own code.
    unsafe { vesuvite_loader::patch_all(&[PatchOp::Patch { target: base + clock.rva, old: &clock.bytes, new: &new }]) }
        .map_err(|e| e.to_string())
}

/// Lets the title's game clock follow real time at any frame rate, if it
/// is a build we have the site for (`vesuvite_game::hooks::GameClock`) and
/// `VSV_GAME_CLOCK=title` does not leave the title its own. Call before the
/// title runs.
pub fn game_clock(blake3_hex: &str, base: usize) {
    let switch = std::env::var_os(SWITCH).map(|v| v.to_string_lossy().into_owned());
    let own = titles_own(switch.as_deref()).unwrap_or_else(|e| {
        tracing::warn!("game clock: {e}; taken as `ours`");
        false
    });
    if own {
        tracing::info!("game clock: the title's own ({SWITCH}=title): {WITHOUT}");
        manifest::record(FEATURE, HookState::Absent(Absent::Disabled("VSV_GAME_CLOCK=title")));
        return;
    }
    let Some(clock) = vesuvite_game::hooks::hooks(blake3_hex).and_then(|h| h.game_clock.as_ref()) else {
        tracing::warn!("hook: none for this build (game clock): {WITHOUT}");
        manifest::record(FEATURE, HookState::Absent(Absent::NotThisBuild));
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, no title code runs yet.
    let placed = unsafe { place(clock, base) };
    match &placed {
        Ok(()) => tracing::info!("game clock: follows real time at any frame rate (title+{:#x}, least step 1 ms)", clock.rva),
        Err(e) => tracing::warn!("game clock: not corrected: {e}; {WITHOUT}"),
    }
    manifest::record_result(FEATURE, placed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_title_leaves_the_titles_own_clock() {
        for ours in [None, Some(""), Some("ours"), Some(" ours ")] {
            assert_eq!(titles_own(ours), Ok(false), "{ours:?}");
        }
        assert_eq!(titles_own(Some("title")), Ok(true));
        assert!(titles_own(Some("tilte")).unwrap_err().contains("tilte"));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn the_clocks_rate_is_placed_whole_or_not_at_all() {
        use crate::hooks::title_faults::tests::{placed_only_on_the_titles_bytes, table};
        let clock = table().game_clock.as_ref().unwrap();
        // SAFETY: the mapping holds the site; nothing runs in it.
        let image = placed_only_on_the_titles_bytes(&[(clock.rva, &clock.bytes[..])], |base| unsafe { place(clock, base) });
        let wanted = [
            0xB8, 0xE8, 0x03, 0x00, 0x00, 0xEB, 0x0D, 0x74, 0x12, 0xE8, 0xC7, 0xA1, 0xE0, 0x02, 0x8B, 0x80, 0x10, 0x02, 0x00,
            0x00, 0xC4, 0xE1, 0xFA, 0x2A, 0xC0,
        ];
        assert_eq!(image.read(clock.rva, 25), wanted);
        assert_eq!(image.read(clock.rva - 8, 8), [0; 8], "nothing before the site");
        assert_eq!(image.read(clock.rva + 25, 8), [0; 8], "nothing behind it");
    }

    /// The replaced code, run: 1000 whatever the cap in the settings.
    #[test]
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn the_replaced_code_answers_1000_for_every_cap() {
        let clock = crate::hooks::title_faults::tests::table().game_clock.as_ref().unwrap();
        let mut settings = [0u32; 0x100];
        for cap in [0, 30, 60] {
            settings[0x210 / 4] = cap;
            let mut code = vec![0x48, 0xB8];
            code.extend((settings.as_ptr() as u64).to_le_bytes());
            code.extend(clock.patched());
            code.push(0xC3);
            // SAFETY: a fresh mapping holding `mov rax, settings`, the site and `ret`, which touch rax and xmm0 alone.
            let rate = unsafe {
                let prot = libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC;
                let page = libc::mmap(std::ptr::null_mut(), 4096, prot, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
                assert_ne!(page, libc::MAP_FAILED);
                std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast(), code.len());
                let rate = std::mem::transmute::<*mut libc::c_void, extern "win64" fn() -> f32>(page)();
                libc::munmap(page, 4096);
                rate
            };
            assert_eq!(rate, 1000.0, "cap {cap}");
        }
    }

    /// Nothing else says that a start calls it: `run` needs the title. It reads the source, so a renamed call has to be renamed here.
    #[test]
    fn a_start_places_the_clock_before_the_title_runs() {
        let run = include_str!("../run.rs");
        let line = |text: &str| run.lines().position(|l| l.trim() == text).unwrap_or_else(|| panic!("run.rs has no line `{text}`"));
        assert!(line("crate::hooks::game_clock(&hash, image.base());") < line("crate::hooks::manifest::check_fatal()?;"));
    }
}
