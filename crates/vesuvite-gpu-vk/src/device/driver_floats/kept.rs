//! The answer to the start check, kept between starts: it belongs to the card, the driver and the check, and shaders are keyed by it, so a start on a busy PC must not lose it.
use super::confirm::Failed;
use vesuvite_gpu_abi::{BackendError, DriverFloats};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

static FOLDER: OnceLock<PathBuf> = OnceLock::new();

/// Names the folder answers are kept in, before the first backend is made. A program that names none asks at every start.
pub fn keep_driver_answers_in(folder: PathBuf) {
    if let Err(late) = FOLDER.set(folder) {
        let kept = FOLDER.get().expect("set before");
        if *kept != late {
            tracing::warn!(kept = %kept.display(), late = %late.display(), "driver answers: a second folder was named, the first stands");
        }
    }
}

pub(super) fn folder() -> Option<&'static Path> {
    FOLDER.get().map(PathBuf::as_path)
}

/// Whose answer it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Asked {
    pub vendor: u32,
    pub device: u32,
    pub driver: String,
    pub pipelines: [u8; 16],
    /// The check's shader and the number of its inputs.
    pub check: [u8; 32],
}

impl Asked {
    fn head(&self) -> String {
        let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        format!("vesuvite driver floats 1\ncard {:04x}:{:04x}\ndriver {:?}\npipelines {}\ncheck {}\n", self.vendor, self.device, self.driver, hex(&self.pipelines), hex(&self.check))
    }

    fn file(&self, folder: &Path) -> PathBuf {
        folder.join(format!("floats-{:04x}-{:04x}.txt", self.vendor, self.device))
    }

    /// The kept answer; none when there is no file or it is another driver's or check's. An error is a file nobody could have written whole.
    pub fn read(&self, folder: &Path) -> Result<Option<DriverFloats>, String> {
        let path = self.file(folder);
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let damaged = || format!("{}: not a kept answer", path.display());
        let (head, answer) = text.split_once("answer ").ok_or_else(damaged)?;
        if head != self.head() {
            return Ok(None);
        }
        let bits = answer.strip_suffix('\n').and_then(|a| a.parse().ok()).ok_or_else(damaged)?;
        DriverFloats::from_bits(bits).map(Some).ok_or_else(damaged)
    }

    /// Written beside the file and moved over it, so that a reader never sees half of one.
    pub fn write(&self, folder: &Path, answer: DriverFloats) -> Result<(), String> {
        let path = self.file(folder);
        let new = path.with_extension(format!("new.{}", std::process::id()));
        std::fs::write(&new, format!("{}answer {}\n", self.head(), answer.bits())).and_then(|()| std::fs::rename(&new, &path)).map_err(|e| {
            let _ = std::fs::remove_file(&new);
            format!("{}: {e}", path.display())
        })
    }
}

/// Where a start's answer comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Answer {
    Kept(DriverFloats),
    /// The device's own, now or on the second try.
    Given(DriverFloats),
    /// No try brought one, with every reason, and none of them left anything on the card.
    Open(Vec<String>),
}

/// How often a device without a kept answer is asked.
const TRIES: usize = 2;

/// An error is a check that may still run: neither a second one nor an answer in its place.
pub(super) fn settle(kept: Option<DriverFloats>, mut ask: impl FnMut() -> Result<DriverFloats, Failed>) -> Result<Answer, BackendError> {
    if let Some(kept) = kept {
        return Ok(Answer::Kept(kept));
    }
    let mut why = Vec::new();
    for _ in 0..TRIES {
        match ask() {
            Ok(facts) => return Ok(Answer::Given(facts)),
            Err(Failed::Again(reason)) => why.push(reason),
            Err(Failed::End(error)) => return Err(error),
        }
    }
    Ok(Answer::Open(why))
}

#[cfg(test)]
mod tests {
    use super::*;

    const HALVES: DriverFloats = DriverFloats { int_casts: false, half_rounding: true };

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!("vesuvite-driver-floats-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn asked() -> Asked {
        Asked { vendor: 0x10de, device: 0x2684, driver: "620.85.02".into(), pipelines: [7; 16], check: [9; 32] }
    }

    #[test]
    fn every_answer_comes_back_for_its_card_driver_and_check_alone() {
        let folder = Folder::new("own");
        assert_eq!(asked().read(&folder.0), Ok(None), "nothing kept yet");
        for answer in [DriverFloats::ALL, HALVES, DriverFloats::NONE] {
            asked().write(&folder.0, answer).unwrap();
            assert_eq!(asked().read(&folder.0), Ok(Some(answer)));
        }
        let others = [
            Asked { vendor: 0x1002, ..asked() },
            Asked { device: 0x2685, ..asked() },
            Asked { driver: "620.86".into(), ..asked() },
            Asked { driver: "620.85.02\nanswer 3".into(), ..asked() },
            Asked { pipelines: [8; 16], ..asked() },
            Asked { check: [1; 32], ..asked() },
        ];
        for other in others {
            assert_eq!(other.read(&folder.0), Ok(None), "{other:?}");
        }
    }

    #[test]
    fn a_damaged_file_is_named_and_never_believed() {
        let folder = Folder::new("damaged");
        asked().write(&folder.0, DriverFloats::ALL).unwrap();
        let path = asked().file(&folder.0);
        let whole = std::fs::read_to_string(&path).unwrap();
        for text in [String::new(), whole[..20].into(), whole.trim_end().into(), whole.replace("answer 3", "answer 4"), whole.replace("answer 3", "answer x")] {
            std::fs::write(&path, &text).unwrap();
            assert!(asked().read(&folder.0).is_err(), "{text:?}");
        }
    }

    #[test]
    fn a_kept_answer_spares_the_card_and_a_missed_one_is_asked_twice() {
        assert_eq!(settle(Some(HALVES), || panic!("the card is left alone")), Ok(Answer::Kept(HALVES)));
        let mut tries = 0;
        let mut busy_then = |last: Result<DriverFloats, String>| {
            tries = 0;
            let answer = settle(None, || {
                tries += 1;
                if tries == 1 { Err(Failed::Again("busy".into())) } else { last.clone().map_err(Failed::Again) }
            });
            (answer, tries)
        };
        assert_eq!(busy_then(Ok(DriverFloats::NONE)), (Ok(Answer::Given(DriverFloats::NONE)), 2), "a real no is an answer");
        assert_eq!(busy_then(Err("still busy".into())), (Ok(Answer::Open(vec!["busy".into(), "still busy".into()])), 2));
    }
}
