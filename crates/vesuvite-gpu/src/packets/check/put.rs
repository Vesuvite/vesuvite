//! Who put a top level at a title address, for the check of late packets: a packet that finds one where its call found nothing is right only if the build or copy goes to the card before the packet's list, and only if the packet was recorded after the lists had run ahead of it (`rt`'s `Plan::go_ahead`).

use std::cell::RefCell;
use std::sync::{Arc, Mutex, OnceLock};

use super::told::{Case, Explained, Kind, differs, explained};
use super::{Ran, Sheet, locked, on};
use crate::object::This;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum How {
    Build,
    Copy,
}

/// The number of the title's submission and the list's place in it; none until the recording is submitted.
pub(super) type Sent = Arc<OnceLock<(u64, usize)>>;

/// The title's build or copy that this thread records.
struct Putting {
    how: How,
    sheet: Arc<Sheet>,
    recording: u64,
    /// The first number of packets recorded after the lists began to run ahead of it; none if none did.
    ahead: Option<u64>,
}

thread_local! {
    static PUTTING: RefCell<Option<Putting>> = const { RefCell::new(None) };
}

/// What this thread puts at title addresses is by one build or copy while this lives.
pub(crate) struct Puts(());

impl Drop for Puts {
    fn drop(&mut self) {
        PUTTING.take();
    }
}

/// The title's list `list` is about to record a build or copy: before the lists run ahead of it.
#[inline]
pub(crate) fn puts(how: How, list: This) -> Option<Puts> {
    if on() { begins(how, list) } else { None }
}

#[cold]
fn begins(how: How, list: This) -> Option<Puts> {
    let (sheet, recording) = crate::list::sheet_of(list)?;
    PUTTING.set(Some(Putting { how, sheet, recording, ahead: None }));
    Some(Puts(()))
}

/// Every list that holds packets is about to run ahead of this thread's build or copy.
#[inline]
pub(crate) fn runs_ahead() {
    if on() {
        let ahead = crate::list::numbered_apart();
        PUTTING.with_borrow_mut(|putting| {
            if let Some(putting) = putting {
                putting.ahead = Some(ahead);
            }
        });
    }
}

#[derive(Clone)]
struct Put {
    how: How,
    list: u64,
    recording: u64,
    /// The list's packets before it.
    packet: u64,
    sent: Sent,
    ahead: Option<u64>,
}

impl Put {
    fn now() -> Option<Self> {
        PUTTING.with_borrow(|putting| {
            let Putting { how, sheet, recording, ahead } = putting.as_ref()?;
            let packet = locked(&sheet.ran).packet;
            Some(Self { how: *how, list: sheet.list, recording: *recording, packet, sent: sheet.sent(), ahead: *ahead })
        })
    }

    /// Whether it goes to the card before what `reader` is; none if neither is sent.
    fn before(&self, reader: &Reader) -> Option<bool> {
        if self.recording == reader.recording {
            return Some(self.packet < reader.packet);
        }
        match (self.sent.get(), reader.sent.get()) {
            (Some(put), Some(read)) => Some(put < read),
            (Some(_), None) => Some(true),
            (None, Some(_)) => Some(false),
            (None, None) => None,
        }
    }

    fn text(&self, reader: &Reader) -> String {
        let how = match self.how {
            How::Build => "build",
            How::Copy => "copy",
        };
        let sent = if self.before(reader) == Some(true) { "sent earlier" } else { "sent later or not yet" };
        format!("a {how} in list {}, recording {}, {sent}", self.list, self.recording)
    }
}

/// The builds and copies that put one thing at an address: the first, and the later ones that left it as it was, up to one that is sent.
#[derive(Clone, Default)]
pub(super) struct By(Arc<Mutex<Vec<Put>>>);

impl By {
    /// By what this thread records.
    pub(super) fn now() -> Self {
        Self(Arc::new(Mutex::new(Put::now().into_iter().collect())))
    }

    pub(super) fn again(&self) {
        if let Some(put) = Put::now() {
            let mut puts = locked(&self.0);
            if puts.iter().all(|put| put.sent.get().is_none()) {
                puts.push(put);
            }
        }
    }
}

/// The packet that found it.
struct Reader {
    recording: u64,
    packet: u64,
    /// The number it was recorded at.
    epoch: u64,
    sent: Sent,
}

/// A packet's lookup that found what its call could not.
pub(super) struct Found {
    by: By,
    reader: Reader,
    place: String,
    field: String,
    run: String,
    address: u64,
}

enum Judged {
    Explained(String),
    Differs(Kind, String),
}

impl Found {
    pub(super) fn new(by: By, sheet: &Sheet, ran: &Ran, field: String, run: String, address: u64) -> Self {
        let reader = Reader { recording: ran.recording, packet: ran.packet, epoch: ran.epoch, sent: sheet.sent() };
        Self { by, reader, place: sheet.place(ran), field, run, address }
    }

    /// None while neither list is sent.
    fn judge(&self) -> Option<Judged> {
        let puts = locked(&self.by.0);
        let Some(first) = puts.first() else { return Some(Judged::Differs(Kind::Structure, "no build or copy of the title's".into())) };
        let missed = match first.ahead {
            None => Some("no list ran ahead of it"),
            Some(ahead) if self.reader.epoch < ahead => Some("the packet was recorded before the lists ran ahead of it, and did not run then"),
            Some(_) => None,
        };
        if let Some(missed) = missed {
            return Some(Judged::Differs(Kind::NotAhead, format!("{}; {missed}", first.text(&self.reader))));
        }
        if let Some(put) = puts.iter().find(|put| put.before(&self.reader) == Some(true)) {
            return Some(Judged::Explained(put.text(&self.reader)));
        }
        let known = puts.iter().all(|put| put.before(&self.reader).is_some());
        known.then(|| Judged::Differs(Kind::Structure, first.text(&self.reader)))
    }

    /// Counted and said for what it is, each address of a list once if it differs; back if that shows only as the lists are sent.
    pub(super) fn tell(self, ran: &mut Ran) -> Option<Self> {
        let Some(judged) = self.judge() else { return Some(self) };
        let Self { place, field, run, address, .. } = self;
        let case = |by: String| Case { place, field, call: "nothing".into(), run: format!("{run}, put there by {by}"), address };
        match judged {
            Judged::Explained(by) => explained(Explained::TopAppeared, || case(by)),
            Judged::Differs(kind, by) => {
                if ran.told.insert((kind, address)) {
                    differs(kind, || case(by));
                }
            }
        }
        None
    }
}
