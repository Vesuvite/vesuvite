//! A list as a job of the list workers ([`crate::workers`]): once enough of an open one waits a worker goes after the title ([`follow`]), and its Close hands over what no job is about for. Its submission takes back what no worker has begun and waits for the rest.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::work::{Cause, Stage, Work, list_of, settle_counted};
use super::releases;
use super::{List, This, count, timeline};
use crate::packets::check;
use crate::workers::{self, Job, Ran};

/// The packets of one recording of a list, open or closed. There is one job of a recording at a time ([`super::waiting::Job`]), so its number names it. Whoever settles that recording first leaves the job nothing, and so does a reset or release.
pub(super) struct ListJob {
    work: Arc<Work>,
    serial: u64,
}

impl ListJob {
    fn now(work: &Arc<Work>) -> Self {
        Self { work: work.clone(), serial: work.serial() }
    }

    pub(super) fn of(work: &Arc<Work>) -> Arc<Self> {
        Arc::new(Self::now(work))
    }
}

impl Job for ListJob {
    fn number(&self) -> u64 {
        self.serial
    }

    fn run(&self, on_worker: bool) -> Ran {
        let cause = if on_worker { Cause::Worker } else { Cause::Submission };
        let ran = settle_counted(&self.work, self.serial, cause);
        if on_worker {
            releases::empty();
        }
        if ran { Ran::Did } else { Ran::Nothing }
    }

    fn failed(&self, why: &str, until: Instant) {
        self.work.failed(self.serial, why, until);
    }

    fn what(&self) -> String {
        self.work.named(self.serial)
    }
}

/// Many packets of an open list wait ([`Work::append`]): a worker goes after them. Never where late packets are checked, which run as late as can be.
#[cold]
pub(super) fn follow(work: &Arc<Work>) {
    if check::on() || !workers::hand(ListJob::of(work)) {
        work.unfollowed();
    }
}

/// The title closed `list`, for whose packets no job is about: a worker runs them, or without workers this thread, now; where late packets are checked, its submission does.
pub(super) fn run_closed(list: &List) {
    if check::on() {
        return;
    }
    let job = ListJob::of(&list.work);
    let serial = job.serial;
    if !workers::hand(job) {
        settle_counted(&list.work, serial, Cause::Close);
        releases::empty();
    }
}

/// Everything recorded so far into the title's `lists` is in their host lists on return, for their submission: what nobody has begun runs here, in the submission's order, and what a worker runs is waited for. Where late packets are checked, all of them begin here and the last list's first.
pub(crate) fn settle_submitted(lists: &[This]) {
    let mut lists: Vec<&List> = lists.iter().filter_map(|&this| list_of(this)).collect();
    let checked = check::on();
    if checked {
        check::submission(&lists.iter().filter_map(|list| list.work.sheet.as_ref()).collect::<Vec<_>>());
        lists.reverse();
        for list in lists.iter().filter(|list| list.work.stage() == Stage::Closed) {
            workers::hand(ListJob::of(&list.work));
        }
    }
    let sent = workers::on().then(|| timeline::ns(Instant::now()));
    let queued: Vec<u64> = lists.iter().filter(|list| list.work.stage() == Stage::Closed).map(|list| list.work.serial()).collect();
    if !queued.is_empty() {
        workers::first(&queued);
        workers::help(&queued);
    }
    let mut waited = Duration::ZERO;
    for list in &lists {
        let began = matches!(list.work.stage(), Stage::Closed | Stage::Claimed).then(Instant::now);
        // A worker may have taken the job and not begun: this run is the job's then, and breaks as it would.
        let ran = if sent.is_some() {
            workers::run_here(&ListJob::now(&list.work)) == Some(Ran::Did)
        } else {
            settle_counted(&list.work, list.work.serial(), Cause::Submission)
        };
        let wait = began.filter(|_| !ran).map_or(Duration::ZERO, |began| began.elapsed());
        waited += wait;
        if let Some(sent) = sent {
            timeline::sent(&list.work, sent, wait);
        }
    }
    if !waited.is_zero() {
        count::waited(waited);
    }
    for sheet in lists.iter().filter_map(|list| list.work.sheet.as_ref()) {
        sheet.submitted();
    }
    releases::empty();
}

/// [`settle_submitted`] of one list.
#[cfg(test)]
pub(crate) fn settle(this: This) {
    settle_submitted(&[this]);
}
