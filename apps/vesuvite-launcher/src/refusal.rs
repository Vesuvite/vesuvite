//! A start the game refused: it ends with [`vesuvite_core::EXIT_START_REFUSED`] and says why, in the player's language, as its last plain line on stderr. The launcher shows that line and has no reasons of its own.

use crate::model::{ExitInfo, LogLevel, LogLine, LogStream};

pub const MISSING: &str = "The game did not start and gave no reason.";

pub fn is_refusal(exit: &ExitInfo) -> bool {
    exit.code == Some(i32::from(vesuvite_core::EXIT_START_REFUSED))
}

/// Whether `line` can be the sentence, if no such line follows: those of the log carry a level.
pub fn may_be_sentence(line: &LogLine) -> bool {
    line.stream == LogStream::Stderr && line.level == LogLevel::Plain && !line.text.trim().is_empty()
}

/// The sentence among `lines`, or [`MISSING`].
pub fn sentence<'a>(lines: impl DoubleEndedIterator<Item = &'a LogLine>) -> &'a str {
    lines.rev().find(|line| may_be_sentence(line)).map_or(MISSING, |line| line.text.trim())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(stream: LogStream, text: &str) -> LogLine {
        let level = if stream == LogStream::Stderr { crate::prewarm::level_of(text) } else { LogLevel::Plain };
        LogLine { stream, level, text: text.into() }
    }

    #[test]
    fn only_the_code_of_a_refused_start_is_one() {
        let exit = |code| ExitInfo { code, success: false, killed_by_launcher: false };
        assert!(is_refusal(&exit(Some(78))));
        assert!(![None, Some(1), Some(139)].map(exit).iter().any(is_refusal));
    }

    #[test]
    fn the_last_plain_line_on_stderr_is_the_sentence() {
        let err = |text| line(LogStream::Stderr, text);
        let lines = [
            err("a driver's own words"),
            err("2026-12-29T07:00:00Z ERROR vesuvite_gpu: start refused"),
            err("Ba\u{15f}lat\u{131}lam\u{131}yor: bellek yok."),
            err("2026-12-29T07:00:01Z  INFO vesuvite: ended"),
            err("  "),
            line(LogStream::Stdout, "console        Series X"),
        ];
        assert_eq!(sentence(lines.iter()), "Ba\u{15f}lat\u{131}lam\u{131}yor: bellek yok.");
        assert_eq!(sentence(lines[1..2].iter().chain(&lines[3..])), MISSING);
    }
}
