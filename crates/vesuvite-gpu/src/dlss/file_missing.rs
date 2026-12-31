//! What the player is told while Linux's DLSS file is missing.

#[allow(unused_imports)]
use super::*;

use vesuvite_core::dlss_files::{Missing, UPSCALER};

static FILE_MISSING: OnceLock<Missing> = OnceLock::new();
static SAID: Said = Said::new();

/// What of the missing file the log has said.
struct Said {
    warned: AtomicBool,
    informed: AtomicBool,
}

impl Said {
    const fn new() -> Self {
        Self { warned: AtomicBool::new(false), informed: AtomicBool::new(false) }
    }

    /// A warning while the player chose DLSS, an info line while it is only the default, each once.
    fn level(&self, asked: u32) -> Option<tracing::Level> {
        let (said, level) = match asked {
            DLSS => (&self.warned, tracing::Level::WARN),
            DEFAULT => (&self.informed, tracing::Level::INFO),
            _ => return None,
        };
        (!said.swap(true, Relaxed)).then_some(level)
    }
}

/// Keeps that the file is missing, says so in the log and gives the sentence.
pub(super) fn file_is_missing(missing: Missing) -> String {
    let missing = FILE_MISSING.get_or_init(|| missing);
    say_file_missing();
    text(missing)
}

pub(super) fn say_file_missing() {
    let Some(missing) = FILE_MISSING.get() else { return };
    match SAID.level(ASKED_UPSCALER.load(Relaxed)) {
        Some(tracing::Level::WARN) => tracing::warn!("{}", text(missing)),
        Some(_) => tracing::info!("{}", text(missing)),
        None => {}
    }
}

fn text(missing: &Missing) -> String {
    let mut said =
        vesuvite_core::i18n::format("status.dlss_file_missing", &[&UPSCALER.name, &missing.folders_text()]);
    if missing.windows_files {
        said.push(' ');
        said.push_str(vesuvite_core::i18n::text("status.dlss_windows_files"));
    }
    said
}

/// The sentence for the menu while `asked` chooses DLSS or default and its file is missing.
pub(super) fn file_note_for(asked: Option<u32>) -> Option<String> {
    note_for(asked.unwrap_or(DEFAULT), FILE_MISSING.get())
}

fn note_for(asked: u32, missing: Option<&Missing>) -> Option<String> {
    missing.filter(|_| matches!(asked, DLSS | DEFAULT)).map(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn missing(windows_files: bool) -> Missing {
        Missing { folders: vec!["/opt/vesuvite/dlss".into(), "/data/vesuvite/dlss".into()], windows_files }
    }

    #[test]
    fn the_sentence_names_the_file_the_folders_in_order_and_windows_files_only_when_there() {
        let plain = text(&missing(false));
        assert!(plain.contains("libnvidia-ngx-dlss.so.<version>"), "{plain}");
        assert!(plain.contains("/opt/vesuvite/dlss, /data/vesuvite/dlss"), "{plain}");
        assert!(!plain.contains(".dll"), "{plain}");
        let windows = text(&missing(true));
        assert!(windows.starts_with(&plain) && windows.contains("nvngx_dlss*.dll"), "{windows}");
    }

    #[test]
    fn the_menu_tells_it_for_dlss_chosen_or_default_and_not_for_another_upscaler() {
        for asked in [DLSS, DEFAULT] {
            assert!(note_for(asked, Some(&missing(false))).is_some());
            assert_eq!(note_for(asked, None), None);
        }
        for asked in [OWN, FSR, DITTO] {
            assert_eq!(note_for(asked, Some(&missing(false))), None);
        }
    }

    #[test]
    fn the_log_warns_once_for_a_choice_and_informs_once_for_the_default() {
        let said = Said::new();
        assert_eq!(said.level(FSR), None);
        assert_eq!(said.level(DEFAULT), Some(tracing::Level::INFO));
        assert_eq!(said.level(DEFAULT), None);
        assert_eq!(said.level(DLSS), Some(tracing::Level::WARN));
        assert_eq!(said.level(DLSS), None);
    }
}
