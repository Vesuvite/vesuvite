//! The one place that decides which upscaler answers the title and at what render size, and says it in the menu and the log (FSR-SPEC.md, section 6).

use super::*;

/// FSR answers where nothing is set, on an NVIDIA card without DLSS. Off until the list for the RTX 4090 in FSR-SPEC.md, section 8, is through.
const FSR_BY_DEFAULT_ON_NVIDIA: bool = false;

const PERFORMANCE: f32 = 0.5;
const QUALITY: f32 = 2.0 / 3.0;

const AT_RESET: &str = "upscaler: the settings' choice taken at the title's frame reset";

/// Which upscalers can answer in this run, and whose card it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ready {
    pub dlss: bool,
    pub fsr: bool,
    pub ditto: bool,
    pub nvidia: bool,
    pub fsr_by_default: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Why {
    /// The settings name it and it is there.
    Asked,
    /// The settings name one that is not there.
    Missing,
    Unset,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Choice {
    pub upscaler: u32,
    /// Each side of the render size as a part of the output's.
    pub scale: f32,
    pub(super) why: Why,
}

/// Snapshot of settings, readiness and the resolved choice taken together.
#[derive(Clone, Copy, Debug)]
pub(super) struct Picked {
    pub(super) asked: Option<u32>,
    pub(super) ready: Ready,
    pub(super) choice: Choice,
}

pub(super) fn pick() -> Picked {
    let asked = asked_by_settings();
    let scale = Some(ASKED_SCALE.load(Relaxed)).filter(|bits| *bits != NO_SCALE).map(f32::from_bits);
    let ready = Ready::now();
    let choice = ready.choose(asked, scale);
    Picked { asked, ready, choice }
}

impl Ready {
    /// As this run stands; nothing is there once the upscaler's hooks are given up.
    pub fn now() -> Self {
        let hooked = NOT_USED.get().is_none();
        Self {
            dlss: hooked && BACKEND_READY.load(Relaxed),
            fsr: hooked && crate::fsr::ready(crate::ffx::Library::Amd),
            ditto: hooked && crate::fsr::ready(crate::ffx::Library::Ditto),
            nvidia: nvidia(),
            fsr_by_default: FSR_BY_DEFAULT_ON_NVIDIA,
        }
    }

    pub(super) fn has(&self, upscaler: u32) -> bool {
        match upscaler {
            DLSS => self.dlss,
            FSR => self.fsr,
            DITTO => self.ditto,
            _ => true,
        }
    }

    /// What answers for a setting of the upscaler and of the render size, each none where nothing is set.
    pub fn choose(&self, asked: Option<u32>, scale: Option<f32>) -> Choice {
        let (upscaler, why) = match asked {
            Some(asked) if self.has(asked) => (asked, Why::Asked),
            Some(_) => (OWN, Why::Missing),
            None if self.dlss => (DLSS, Why::Unset),
            None if self.fsr && self.nvidia && self.fsr_by_default => (FSR, Why::Unset),
            None => (OWN, Why::Unset),
        };
        let scale = scale.unwrap_or(if upscaler == FSR { QUALITY } else { PERFORMANCE });
        Choice { upscaler, scale, why }
    }
}

fn nvidia() -> bool {
    static NVIDIA: OnceLock<bool> = OnceLock::new();
    crate::backend::backend().is_some_and(|b| *NVIDIA.get_or_init(|| b.capabilities().is_nvidia))
}

/// The key of the menu's text for an upscaler nobody has set.
pub fn default_key() -> &'static str {
    default_key_for(&Ready::now())
}

/// The render size while none is set, as a part of the output's, under what the settings make run.
pub fn default_scale() -> f64 {
    f64::from(Ready::now().choose(asked_by_settings(), None).scale)
}

fn default_key_for(ready: &Ready) -> &'static str {
    match (Ready { dlss: false, ..*ready }).choose(None, None).upscaler {
        FSR => "menu.default.dlss_or_fsr",
        _ => "menu.default.dlss_or_own",
    }
}

/// What the words need besides the choice.
#[derive(Clone, Debug, Default)]
pub(super) struct Reasons {
    /// Why no upscaler is used at all.
    pub(super) not_used: Option<String>,
    /// The sentence on DLSS's missing file, where it applies.
    pub(super) file: Option<String>,
    /// Why the one the settings name, or DLSS where they name none, is not there.
    pub(super) missing: Option<String>,
    pub(super) version: Option<String>,
    /// Why FSR withdrew at runtime after startup preparation succeeded.
    pub(super) fsr_failed: Option<String>,
}

impl Reasons {
    fn now(asked: Option<u32>) -> Self {
        let missing_of = |u: u32| u.checked_sub(1).and_then(|i| MISSING[i as usize].get().cloned());
        let fsr_failed = crate::fsr::withdrawn_reason();
        Self {
            not_used: NOT_USED.get().cloned(),
            file: file_note_for(asked),
            missing: match asked.unwrap_or(DLSS) {
                FSR => fsr_failed
                    .clone()
                    .or_else(|| missing_of(FSR))
                    .or_else(|| reset_hooks_missing().map(str::to_owned)),
                other => missing_of(other),
            },
            version: crate::fsr::version(crate::ffx::Library::Amd),
            fsr_failed,
        }
    }

    fn why_missing(&self) -> &str {
        let why = self.missing.as_deref().or(self.not_used.as_deref());
        why.unwrap_or_else(|| vesuvite_core::i18n::text("status.not_readied"))
    }
}

/// What the menu says: the note stands in the help's place and has room for sentences, the line for one.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Words {
    pub(super) note: Option<String>,
    pub(super) line: String,
}

pub(super) fn words(asked: Option<u32>, ready: &Ready, why: &Reasons) -> Words {
    use vesuvite_core::i18n::{format, text};
    let choice = ready.choose(asked, None);
    let mut note: Vec<String> = why.file.iter().cloned().collect();
    let mut line = Vec::new();
    if choice.why == Why::Missing && note.is_empty() {
        note.push(format("status.upscaler_missing", &[&name(asked.unwrap_or(OWN)), &why.why_missing()]));
    } else if let Some(not_used) = &why.not_used {
        line.push(format("status.not_there", &[not_used]));
    }
    match choice.upscaler {
        OWN if choice.why == Why::Asked => {}
        OWN => line.insert(0, text("status.own_answers").to_owned()),
        DLSS => line.push(text("status.dlss_answers").to_owned()),
        FSR => line.push(match &why.version {
            Some(version) => format("status.fsr_version_answers", &[version]),
            None => text("status.fsr_answers").to_owned(),
        }),
        _ => line.push(match crate::fsr::version(crate::ffx::Library::Ditto) {
            Some(version) => format("status.ditto_version_answers", &[&version]),
            None => text("status.ditto_answers").to_owned(),
        }),
    }
    if choice.upscaler == OWN
        && choice.why == Why::Unset
        && ready.nvidia
        && ready.fsr_by_default
        && let Some(fsr_why) = &why.fsr_failed
    {
        note.push(format("status.upscaler_missing", &[&name(FSR), fsr_why]));
    }
    let offered = choice.upscaler == OWN && choice.why == Why::Unset && ready.fsr;
    if offered {
        note.push(text("status.fsr_can_be_chosen").to_owned());
    }
    if (offered || choice.upscaler == FSR) && !ready.nvidia {
        note.push(text("status.fsr_untested").to_owned());
    }
    Words { note: (!note.is_empty()).then(|| note.join(" ")), line: line.join(" ") }
}

pub(super) fn words_now() -> Words {
    let asked = asked_by_settings();
    words(asked, &Ready::now(), &Reasons::now(asked))
}

/// The log's reason, and whether it is a warning.
pub(super) fn reason(asked: Option<u32>, ready: &Ready, why: &Reasons) -> (bool, String) {
    let choice = ready.choose(asked, None);
    let mut said = match choice.why {
        Why::Asked => "the settings name it".to_owned(),
        Why::Missing => format!("{} is not there: {}", name(asked.unwrap_or(OWN)), why.why_missing()),
        Why::Unset if choice.upscaler == DLSS => "nothing is set, and DLSS is there".to_owned(),
        Why::Unset => format!("nothing is set, and DLSS is not there: {}", why.why_missing()),
    };
    let fsr_failed = choice.upscaler == OWN
        && choice.why == Why::Unset
        && ready.nvidia
        && ready.fsr_by_default
        && why.fsr_failed.is_some();
    if let Some(fsr_why) = why.fsr_failed.as_deref().filter(|_| fsr_failed) {
        said.push_str(&format!("; FSR is not there: {fsr_why}"));
    }
    let offered = choice.upscaler == OWN && choice.why == Why::Unset && ready.fsr;
    if offered {
        said.push_str("; FSR 3.1.4 can be chosen");
    }
    let untested = !ready.nvidia && (offered || choice.upscaler == FSR);
    if untested {
        said.push_str("; FSR is untested on this maker's cards");
    }
    (choice.why == Why::Missing || fsr_failed || (untested && choice.upscaler == FSR), said)
}

/// One line for each new choice; `taken`: at the title's frame reset, and other than before.
pub(super) fn say_picked(taken: bool, picked: &Picked) {
    static SAID: Mutex<Option<(Option<u32>, Choice)>> = Mutex::new(None);
    let (asked, ready, choice) = (picked.asked, picked.ready, picked.choice);
    let new = SAID.lock().unwrap_or_else(|e| e.into_inner()).replace((asked, choice)) != Some((asked, choice));
    let (runs, scale) = (name(choice.upscaler), choice.scale);
    if choice.upscaler == DLSS {
        // Word for word the line DLSS has always had, and only where it had it.
        if taken {
            tracing::info!(upscaler = runs, scale, "{AT_RESET}");
        }
        return;
    }
    if !new && !taken {
        return;
    }
    let (warns, why) = reason(asked, &ready, &Reasons::now(asked));
    let asked = asked.map_or("nothing", name);
    let what = if taken { AT_RESET } else { "upscaler: the settings' choice" };
    if warns && new {
        tracing::warn!(upscaler = runs, scale, asked, why, "{what}");
    } else {
        tracing::info!(upscaler = runs, scale, asked, why, "{what}");
    }
}

/// Says a setting changed in play that no frame reset will take, as what runs stays the same.
pub(super) fn say_if_settled() {
    let picked = pick();
    if NOT_USED.get().is_some() || (!crate::fsr::retry_wished() && TAKEN.load(Relaxed) == pack(picked.choice)) {
        say_picked(false, &picked);
    }
}

#[cfg(test)]
mod tests;
