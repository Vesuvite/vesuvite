//! What the noting backend does for a present: a swapchain of six pictures with tokens, a generator, and a card that is through with what was sent when the test says so.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

use vesuvite_gpu_abi::*;

/// What goes wrong, until the test says otherwise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Wrong {
    /// An acquire beside a held picture finds none.
    pub(super) no_second: bool,
    /// The generator's call answers an error.
    pub(super) evaluate: bool,
    pub(super) create: bool,
    /// The card has no memory for the generator.
    pub(super) no_memory: bool,
    /// The card has no memory for frame generation's pictures of this format.
    pub(super) no_memory_for: Option<u32>,
    /// A submission with a list that shows or generates is refused.
    pub(super) submit: bool,
    /// Of a list that generates: a recording call was refused.
    pub(super) poison: bool,
    /// Presents answer that the swapchain is out of date, until it is resized.
    pub(super) out_of_date: bool,
    pub(super) wish: bool,
    /// The caller is told that a present is well, and the driver refuses it behind that.
    pub(super) late: bool,
    /// An acquire beside a held picture finds the swapchain out of date.
    pub(super) stale_second: bool,
    /// The live swapchain is an HDR10 one, whatever is asked for.
    pub(super) hdr10: bool,
    /// No command list can be made any more.
    pub(super) no_list: bool,
    /// A list that generates finds the device lost: the card may have it or not.
    pub(super) lost: bool,
    /// Every list from here on does.
    pub(super) lost_all: bool,
}

#[derive(Default)]
struct Now {
    on: bool,
    wrong: Wrong,
    pictures: Vec<ImageId>,
    /// Token to picture.
    held: BTreeMap<u32, usize>,
    acquires: u32,
    wished: u32,
    said: Vec<String>,
    /// Lists that generate.
    generating: Vec<CmdListHandle>,
    /// Calls of the generator in each list since it was sent last, and the most one list had.
    in_list: BTreeMap<u32, usize>,
    most_in_a_list: usize,
    calls: Vec<FrameGenEvalDesc>,
    made: Vec<FrameGenCreateDesc>,
    /// Destroyed since the start.
    gone: Vec<String>,
    submits: u64,
    answers: PresentAnswers,
    /// Of the planes drawn since they were asked for: 0 is a picture without HDR.
    flags: Vec<u32>,
    through: Option<u64>,
}

/// What the test does when a word of [`Stage::take`] was said, once and on the thread that said it.
type Meanwhile = (&'static str, Box<dyn FnOnce() + Send>);

/// Off until [`Stage::opens`]: without it the backend has no swapchain, as before.
#[derive(Default)]
pub(super) struct Stage(Mutex<Now>, Mutex<Vec<Meanwhile>>);

fn unsupported<T>() -> BackendResult<T> {
    Err(BackendError::Unsupported("mock".into()))
}

fn refuses<T>(what: &str) -> BackendResult<T> {
    Err(BackendError::Other(format!("{what} is refused")))
}

impl Stage {
    fn now(&self) -> MutexGuard<'_, Now> {
        self.0.lock().unwrap()
    }

    pub(super) fn opens(&self, pictures: Vec<ImageId>) {
        *self.now() = Now { on: true, pictures, ..Now::default() };
    }

    /// Has the next call named `what` (submit, acquire, present) stop behind its work and run `run`, with nothing held.
    pub(super) fn stops_at(&self, what: &'static str, run: impl FnOnce() + Send + 'static) {
        self.1.lock().unwrap().push((what, Box::new(run)));
    }

    fn did(&self, what: &str) {
        let stops = {
            let mut all = self.1.lock().unwrap();
            all.iter().position(|(at, _)| *at == what).map(|i| all.remove(i).1)
        };
        if let Some(run) = stops {
            run();
        }
    }

    pub(super) fn goes_wrong(&self, wrong: Wrong) {
        self.now().wrong = wrong;
    }

    /// The card stands still behind `submits` submissions, or keeps up with all.
    pub(super) fn through(&self, submits: Option<u64>) {
        self.now().through = submits;
    }

    pub(super) fn submits(&self) -> u64 {
        self.now().submits
    }

    /// What the swapchain and the queue were told since the last call.
    pub(super) fn take(&self) -> Vec<String> {
        std::mem::take(&mut self.now().said)
    }

    pub(super) fn calls(&self) -> Vec<FrameGenEvalDesc> {
        std::mem::take(&mut self.now().calls)
    }

    pub(super) fn most_calls_in_a_list(&self) -> usize {
        self.now().most_in_a_list
    }

    pub(super) fn made(&self) -> Vec<FrameGenCreateDesc> {
        self.now().made.clone()
    }

    pub(super) fn gone(&self) -> Vec<String> {
        self.now().gone.clone()
    }

    pub(super) fn pictures(&self) -> Vec<ImageId> {
        self.now().pictures.clone()
    }

    pub(super) fn shows(&self, image: ImageId) -> bool {
        self.now().pictures.contains(&image)
    }

    pub(super) fn held(&self) -> usize {
        self.now().held.len()
    }

    pub(super) fn destroyed(&self, what: String) {
        self.now().gone.push(what);
    }

    pub(super) fn submit(&self, lists: &[CmdListHandle]) -> BackendResult<()> {
        let mut now = self.now();
        if now.on {
            let ours = now.said.iter().any(|s| lists.iter().any(|l| s.starts_with("bind") && s.ends_with(&format!(" {}", l.index()))));
            if now.wrong.submit && (ours || lists.iter().any(|l| now.generating.contains(l))) {
                return refuses("the submission");
            }
            if now.wrong.lost_all || now.wrong.lost && lists.iter().any(|l| now.generating.contains(l)) {
                return Err(BackendError::DeviceLost("mock".into()));
            }
            let names: Vec<_> = lists.iter().map(|l| l.index().to_string()).collect();
            now.said.push(format!("submit {}", names.join(" ")));
        }
        for list in lists {
            now.in_list.remove(&list.index());
        }
        now.submits += 1;
        if now.on && lists.iter().any(|l| now.generating.contains(l)) {
            now.said.push("generate".into());
        }
        drop(now);
        self.did("submit");
        Ok(())
    }

    /// Serials of the graphics line: sent, and through.
    pub(super) fn serials(&self) -> [u64; 2] {
        let now = self.now();
        if now.on { [now.submits, now.through.unwrap_or(now.submits)] } else { [0; 2] }
    }

    pub(super) fn create(&self) -> BackendResult<SwapchainHandle> {
        if self.now().on { Ok(SwapchainHandle::from_parts(1, 1)) } else { unsupported() }
    }

    pub(super) fn resize(&self) -> BackendResult<()> {
        let mut now = self.now();
        if !now.on {
            return unsupported();
        }
        now.said.push("resize".into());
        if !now.held.is_empty() && now.wished > 0 {
            return refuses("a resize beside a held picture");
        }
        // As the real one without a wish: a picture still held goes with the swapchain it is of.
        now.held.clear();
        now.wrong.out_of_date = false;
        Ok(())
    }

    pub(super) fn wish(&self, images: u32) -> BackendResult<()> {
        let mut now = self.now();
        if now.wrong.wish && images > 0 {
            return refuses("the wish");
        }
        if now.wished != images {
            now.said.push(format!("wish {images}"));
            now.wished = images;
        }
        Ok(())
    }

    pub(super) fn acquire(&self) -> BackendResult<(u32, ImageId)> {
        let mut now = self.now();
        if !now.on {
            return unsupported();
        }
        if now.wrong.stale_second && !now.held.is_empty() {
            return Err(BackendError::Driver { code: -1_000_001_004, message: "mock: out of date".into() });
        }
        if now.wrong.no_second && !now.held.is_empty() {
            return refuses("a second picture");
        }
        let free = (0..now.pictures.len()).find(|i| !now.held.values().any(|h| h == i)).expect("a free picture");
        now.acquires += 1;
        // As the real tokens: none is an index, and none comes again.
        let token = now.acquires << 8 | free as u32;
        now.held.insert(token, free);
        now.said.push(format!("acquire {free}"));
        let picture = now.pictures[free];
        drop(now);
        self.did("acquire");
        Ok((token, picture))
    }

    pub(super) fn bind(&self, token: u32, cmd: CmdListHandle) -> BackendResult<()> {
        let mut now = self.now();
        let Some(&picture) = now.held.get(&token) else { return refuses("a stale token") };
        now.said.push(format!("bind {picture} {}", cmd.index()));
        Ok(())
    }

    pub(super) fn present(&self, token: u32) -> BackendResult<PresentStatus> {
        let mut now = self.now();
        let Some(picture) = now.held.remove(&token) else { return refuses("a stale token") };
        now.said.push(format!("present {picture}"));
        let status = if now.wrong.out_of_date { PresentStatus::OutOfDate } else { PresentStatus::Ok };
        drop(now);
        self.did("present");
        Ok(status)
    }

    pub(super) fn present_counted(&self, token: u32, shows: Shows) -> BackendResult<PresentStatus> {
        let status = self.present(token)?;
        let mut now = self.now();
        let refused = now.wrong.late || status == PresentStatus::OutOfDate;
        let answers = &mut now.answers;
        match (shows, refused) {
            (Shows::Uncounted, _) => {}
            (Shows::Real, false) => answers.real += 1,
            (Shows::Real, true) => answers.real_refused += 1,
            (Shows::Generated, false) => answers.generated += 1,
            (Shows::Generated, true) => answers.generated_refused += 1,
        }
        Ok(status)
    }

    pub(super) fn is_hdr10(&self) -> bool {
        self.now().wrong.hdr10
    }

    pub(super) fn drew(&self, flags: u32) {
        self.now().flags.push(flags);
    }

    pub(super) fn flags(&self) -> Vec<u32> {
        std::mem::take(&mut self.now().flags)
    }

    pub(super) fn answers(&self) -> PresentAnswers {
        self.now().answers
    }

    pub(super) fn no_memory_for(&self) -> Option<u32> {
        self.now().wrong.no_memory_for
    }

    pub(super) fn makes(&self, cmd: CmdListHandle, desc: &FrameGenCreateDesc) -> BackendResult<FrameGenHandle> {
        let mut now = self.now();
        if now.wrong.no_memory {
            return Err(BackendError::OutOfMemory("the generator".into()));
        }
        if now.wrong.create {
            return refuses("a feature");
        }
        now.generating.push(cmd);
        now.made.push(*desc);
        Ok(FrameGenHandle::from_parts(now.made.len() as u32, 1))
    }

    pub(super) fn generates(&self, cmd: CmdListHandle, eval: &FrameGenEvalDesc) -> BackendResult<()> {
        let mut now = self.now();
        now.generating.push(cmd);
        let calls = now.in_list.entry(cmd.index()).or_default();
        *calls += 1;
        let calls = *calls;
        now.most_in_a_list = now.most_in_a_list.max(calls);
        if now.wrong.evaluate {
            return refuses("the call");
        }
        now.calls.push(*eval);
        Ok(())
    }

    pub(super) fn has_lists(&self) -> BackendResult<()> {
        if self.now().wrong.no_list { refuses("a list") } else { Ok(()) }
    }

    pub(super) fn poisoned(&self, cmd: CmdListHandle) -> bool {
        let now = self.now();
        now.wrong.poison && now.generating.contains(&cmd)
    }
}
