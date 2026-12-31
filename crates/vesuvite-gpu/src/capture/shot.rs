//! One named picture of the next frame shown, whole and at full size (a scene's `shot` step).
//!
//! The hand-over is ported from PengVIn (`crates/pengvin-runtime/src/route/scene.rs`, GPL-3.0).

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use super::*;

enum Asked {
    Idle,
    Wanted(PathBuf),
    /// Being read back, or its asker gave up on it.
    Taking,
    Taken(Result<PathBuf, String>),
}

/// The hand-over between who asks and the present that takes it.
struct Shot {
    /// Whether `asked` is [`Asked::Wanted`]: all a present reads when no shot is asked for.
    wanted: AtomicBool,
    asked: Mutex<Asked>,
}

impl Shot {
    const fn new() -> Self {
        Self { wanted: AtomicBool::new(false), asked: Mutex::new(Asked::Idle) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Asked> {
        self.asked.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn ask(&self, path: PathBuf) {
        *self.lock() = Asked::Wanted(path);
        self.wanted.store(true, Ordering::Release);
    }

    fn answer(&self) -> Option<Result<PathBuf, String>> {
        let mut asked = self.lock();
        match std::mem::replace(&mut *asked, Asked::Idle) {
            Asked::Taken(result) => Some(result),
            other => {
                *asked = other;
                None
            }
        }
    }

    /// The shot asked for, if any: from here on it is this present's alone. One asked for later is the next present's.
    fn claim(&self) -> Option<ShotClaim<'_>> {
        if !self.wanted.load(Ordering::Acquire) {
            return None;
        }
        let mut asked = self.lock();
        if !self.wanted.swap(false, Ordering::AcqRel) {
            return None;
        }
        let Asked::Wanted(path) = std::mem::replace(&mut *asked, Asked::Taking) else { return None };
        Some(ShotClaim { shot: self, path: Some(path) })
    }
}

/// A shot that one present is to take. Dropped untaken it is asked for again, unless another was meanwhile.
pub(crate) struct ShotClaim<'a> {
    shot: &'a Shot,
    path: Option<PathBuf>,
}

impl ShotClaim<'_> {
    fn answers(&self, with: Asked) -> bool {
        let mut asked = self.shot.lock();
        let still = matches!(*asked, Asked::Taking);
        if still {
            *asked = with;
        }
        still
    }

    fn take(mut self, shoot: impl FnOnce(&Path) -> Result<(), String>) {
        let Some(path) = self.path.take() else { return };
        let result = shoot(&path).map(|()| path);
        self.answers(Asked::Taken(result));
    }
}

impl Drop for ShotClaim<'_> {
    fn drop(&mut self) {
        if let Some(path) = self.path.take()
            && self.answers(Asked::Wanted(path))
        {
            self.shot.wanted.store(true, Ordering::Release);
        }
    }
}

static SHOT: Shot = Shot::new();

/// Asks for the next frame shown to be written to `path` as a PNG, without the layer's own panels.
pub fn shoot(path: PathBuf) {
    SHOT.ask(path);
}

/// The picture asked for with [`shoot`], once: where it is, or why there is none. `None` until then.
pub fn shot() -> Option<Result<PathBuf, String>> {
    SHOT.answer()
}

/// What one present is to be read back for, decided once and ahead of everything it does.
pub(crate) struct Readback {
    /// The frame is on a list of frames to keep.
    listed: bool,
    pub(crate) shot: Option<ShotClaim<'static>>,
}

impl Readback {
    pub(crate) fn any(&self) -> bool {
        self.listed || self.shot.is_some()
    }
}

pub(crate) fn readback_of(frame: u64) -> Readback {
    Readback { listed: wanted(frame) || listed(frame), shot: SHOT.claim() }
}

/// At a present whose back buffer is in the common layout: takes the shot.
pub(crate) fn take_shot(
    shot: ShotClaim<'_>,
    host: &crate::host::Host,
    image: vesuvite_gpu_abi::ImageId,
    width: u32,
    height: u32,
    format: vesuvite_gpu_abi::DxgiFormat,
) {
    shot.take(|path| {
        // A picture left from before must not pass for this one.
        if let Err(e) = std::fs::remove_file(path)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            return Err(format!("{}: {e}", path.display()));
        }
        if !capture_image_to_path(host, image, width, height, format, "shot", path) {
            return Err(format!("the frame ({width}x{height}, format {}) was not read back", format.0));
        }
        match std::fs::metadata(path) {
            Ok(m) if m.len() > 0 => {
                if crate::texprobe::on() {
                    crate::texprobe::at_shot(host, path);
                }
                Ok(())
            }
            Ok(_) => Err(format!("{}: empty", path.display())),
            Err(e) => Err(format!("{}: not written: {e}", path.display())),
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shot_is_taken_once_and_answered_once() {
        let shot = Shot::new();
        assert!(shot.claim().is_none(), "nothing was asked for");
        assert_eq!(shot.answer(), None);
        shot.ask("/a.png".into());
        assert_eq!(shot.answer(), None, "not taken yet");
        shot.claim().expect("asked for").take(|path| {
            assert_eq!(path, Path::new("/a.png"));
            assert_eq!(shot.answer(), None, "being taken");
            Ok(())
        });
        assert!(shot.claim().is_none(), "taken once");
        assert_eq!(shot.answer(), Some(Ok("/a.png".into())));
        assert_eq!(shot.answer(), None);
        shot.ask("/b.png".into());
        shot.claim().expect("asked for").take(|_| Err("no room".into()));
        assert_eq!(shot.answer(), Some(Err("no room".into())));
    }

    #[test]
    fn a_claim_that_comes_to_nothing_is_asked_for_again_but_not_over_a_newer_one() {
        let shot = Shot::new();
        shot.ask("/a.png".into());
        let claim = shot.claim();
        assert!(claim.is_some() && shot.claim().is_none(), "one present alone");
        drop(claim);
        let claim = shot.claim().expect("asked for again");
        shot.ask("/b.png".into());
        drop(claim);
        shot.claim().expect("the newer").take(|path| {
            assert_eq!(path, Path::new("/b.png"));
            Ok(())
        });
        assert!(shot.claim().is_none());
    }
}
