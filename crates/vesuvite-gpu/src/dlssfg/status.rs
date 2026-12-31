//! What the player is told of frame generation, and why it is off although it was asked for.

use vesuvite_core::dlss_files::{FRAME_GENERATION, Missing};

use super::*;

/// Why no picture is generated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum WhyOff {
    /// Nobody asked NVIDIA's library: the title's upscaler is not answered in this run.
    NotReadied,
    OnlyDlss(Generator),
    /// Nobody has tried it there: NVIDIA's file for Windows is another one.
    NotOnWindows,
    NoCamera,
    FileMissing(Missing),
    /// NVIDIA's library does not offer it: its reason.
    NotOffered(String),
    GaveUpFailures,
    GaveUpSwapchain,
    GaveUpMemory,
}

impl WhyOff {
    pub(super) fn text(&self) -> String {
        use vesuvite_core::i18n::{format, text};
        match self {
            Self::NotReadied => text("status.fg_no_dlss").to_owned(),
            Self::OnlyDlss(chosen) => format("status.fg_only_dlss", &[&chosen.name()]),
            Self::NotOnWindows => text("status.fg_not_on_windows").to_owned(),
            Self::NoCamera => text("status.fg_no_camera").to_owned(),
            Self::FileMissing(missing) => {
                let missed = format("status.fg_file_missing", &[&FRAME_GENERATION.name, &missing.folders_text()]);
                let help = text(if missing.windows_files { "status.fg_file_give_linux" } else { "status.fg_file_give" });
                format!("{missed} {help}")
            }
            Self::NotOffered(why) => format("status.not_there", &[why]),
            Self::GaveUpFailures => text("status.fg_off_failures").to_owned(),
            Self::GaveUpSwapchain => text("status.fg_off_swapchain").to_owned(),
            Self::GaveUpMemory => text("status.fg_off_memory").to_owned(),
        }
    }
}

/// Differs whenever [`status`] or [`note`] may say something else.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct StatusKey {
    flags: u32,
    too_slow: Option<(u32, u32)>,
}

/// All the menu's sentences go by.
pub(super) struct Standing<'a> {
    pub(super) asked: u32,
    pub(super) generator: Generator,
    pub(super) most: Result<u32, &'a WhyOff>,
    pub(super) dlss_runs: bool,
    /// Generated to each frame now.
    pub(super) each: u32,
    pub(super) short_of_memory: bool,
    /// Pictures a second: what the screen shows, and what 2x would need.
    pub(super) too_slow: Option<(u32, u32)>,
}

impl Standing<'_> {
    fn now() -> Self {
        let generator = chosen();
        Self {
            asked: ASKED.load(Relaxed),
            generator,
            most: most(generator),
            dlss_runs: crate::dlss::dlss_runs(),
            each: generated_each(),
            short_of_memory: short_of_memory(),
            too_slow: screen_too_slow(),
        }
    }

    pub(super) fn key(&self, gave_up: bool) -> StatusKey {
        let flags = self.asked
            | (self.generator.index() as u32) << 4
            | u32::from(self.most.is_ok()) << 8
            | u32::from(gave_up) << 9
            | u32::from(self.dlss_runs) << 10
            | u32::from(self.short_of_memory) << 11
            | self.each << 12;
        StatusKey { flags, too_slow: self.too_slow }
    }

    /// What was asked for and is not so, in one sentence or two.
    pub(super) fn note(&self) -> Option<String> {
        use vesuvite_core::i18n::{format, text};
        if self.asked == 0 {
            return None;
        }
        match self.most {
            // It lasts for the whole run: switching DLSS on would not help.
            Err(why) => Some(why.text()),
            Ok(_) if !self.dlss_runs => Some(text("status.fg_needs_dlss").to_owned()),
            Ok(_) if self.short_of_memory => Some(text("status.fg_short_of_memory").to_owned()),
            Ok(_) if let Some((shown, needed)) = self.too_slow => Some(format("status.fg_screen_too_slow", &[&shown, &needed])),
            Ok(most) if self.asked > most => Some(format("status.fg_less", &[&(self.asked + 1), &(most + 1)])),
            Ok(_) => None,
        }
    }

    /// What runs, or is about to.
    pub(super) fn running(&self) -> Option<String> {
        use vesuvite_core::i18n::format;
        let count = self.most.ok().filter(|_| self.dlss_runs && !self.short_of_memory).map(|most| self.asked.min(most)).filter(|&count| count != 0)?;
        Some(if self.each == count {
            format("status.fg_dlss_active", &[&(count + 1)])
        } else {
            format("status.fg_next_present", &[&self.generator.name()])
        })
    }
}

/// A few loads, for the open menu to ask at every frame.
pub fn status_key() -> StatusKey {
    let now = Standing::now();
    now.key(GAVE_UP[now.generator.index()].get().is_some())
}

/// Why the choice is not followed, or not wholly; the menu shows it in the help's place, where long sentences have room.
pub fn note() -> Option<String> {
    Standing::now().note()
}

/// The menu's status: [`note`] ahead of what runs. Empty while it is not asked for.
pub fn status() -> String {
    let now = Standing::now();
    now.note().into_iter().chain(now.running()).collect::<Vec<_>>().join(" ")
}

/// Says once for each choice that fewer pictures are generated than were asked for.
pub(super) fn say_less() {
    static SAID: AtomicU32 = AtomicU32::new(0);
    let generator = chosen();
    let there = match (most(generator), OFFERED[generator.index()].get()) {
        (Ok(most), Some(Ok(offered))) => Some((most, *offered)),
        _ => None,
    };
    if let Some(line) = less_line(&SAID, ASKED.load(Relaxed), there) {
        tracing::warn!("{line}");
    }
}

pub(super) fn less_line(said: &AtomicU32, asked: u32, there: Option<(u32, u32)>) -> Option<String> {
    let Some((most, offered)) = there else {
        // Said again when a generator that can is chosen again.
        said.store(0, Relaxed);
        return None;
    };
    (said.swap(asked, Relaxed) != asked && asked > most).then(|| {
        format!("frame generation: {}x was asked for, limited to {}x when available: NVIDIA's library offers at most {offered} generated to each frame here, vesuvite makes at most {MOST_MADE}", asked + 1, most + 1)
    })
}
