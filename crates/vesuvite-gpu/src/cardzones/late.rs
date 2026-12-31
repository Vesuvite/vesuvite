//! What lies between the clock reading of a send ([`Sending`]) and the first work of its lists on the card: the hand-over to the submit thread, our own work there (tables, assembling), and from the driver's call on the driver and the card. Told apart for submissions sent late, before which the card ran dry. With `VSV_CARD_TIMES` only.

use super::*;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// A job of the submit thread's, in ticks of the graphics queue's clock.
#[derive(Clone, Copy)]
struct Job {
    /// The timeline values it signals: those of the submissions joined in it.
    first: u64,
    last: u64,
    taken: u64,
    called: u64,
    /// How long the driver's call took.
    call: u64,
}

const JOBS: usize = 4096;
static DONE: Mutex<VecDeque<Job>> = Mutex::new(VecDeque::new());

/// The submit thread takes a job: the time, if it is wanted.
pub(crate) fn taken() -> Option<Instant> {
    times().then(Instant::now)
}

/// The driver has the job `taken` at that time, which signals the `joined` values up to `last`.
pub(crate) fn given_to_driver(taken: Option<Instant>, last: u64, joined: u64) {
    let Some(taken) = taken else { return };
    let Some((called, call)) = crate::backend::backend().and_then(|b| b.last_driver_call()) else { return };
    let Some((clock, hz)) = queue_clock(crate::queues::GRAPHICS) else { return };
    let now = Instant::now();
    let ticks = |t: Duration| (t.as_nanos() * u128::from(hz) / 1_000_000_000) as u64;
    let at = |then: Instant| clock.saturating_sub(ticks(now.saturating_duration_since(then)));
    note(Job { first: last.saturating_sub(joined.saturating_sub(1)), last, taken: at(taken), called: at(called), call: ticks(call) });
}

fn note(job: Job) {
    let mut done = DONE.lock().unwrap_or_else(|e| e.into_inner());
    if done.len() == JOBS {
        done.pop_front();
    }
    done.push_back(job);
}

/// The job that signalled `value`; none if it did not go through the submit thread or its times were not read.
fn job_of(value: u64) -> Option<Job> {
    let done = DONE.lock().unwrap_or_else(|e| e.into_inner());
    let at = done.partition_point(|j| j.last < value);
    done.get(at).copied().filter(|j| value != 0 && j.first <= value)
}

/// The time from sends to the card's first work, by what it was.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Way {
    n: u64,
    handover: u64,
    ours: u64,
    card: u64,
    call: u64,
    /// Submissions whose job is not known, and their time.
    unread: u64,
    unread_ticks: u64,
}

impl Way {
    /// The stretch `[from, to)` before the first work of a submission sent as `sent`.
    pub(super) fn add(&mut self, sent: &Sending, from: u64, to: u64) {
        if to <= from {
            return;
        }
        self.n += 1;
        let Some(job) = job_of(sent.value) else {
            self.unread += 1;
            self.unread_ticks += to - from;
            return;
        };
        let taken = job.taken.clamp(from, to);
        let called = job.called.clamp(taken, to);
        self.handover += taken - from;
        self.ours += called - taken;
        self.card += to - called;
        self.call += job.call;
    }

    fn said(&self, hz: u64, frames: f64) -> String {
        let ms = |ticks: u64| ticks as f64 * 1e3 / hz as f64 / frames;
        format!(
            "n={:.2} handover={:.3} our_work={:.3} driver_and_card={:.3} not_read={:.2}/{:.3} the_drivers_calls={:.3}",
            self.n as f64 / frames,
            ms(self.handover),
            ms(self.ours),
            ms(self.card),
            self.unread as f64 / frames,
            ms(self.unread_ticks),
            ms(self.call),
        )
    }
}

/// The report's line; none without a submission.
pub(super) fn line(late: &Way, others: &Way, hz: u64, frames: f64) -> Option<String> {
    (late.n + others.n > 0).then(|| {
        format!(
            "sent_to_card (VSV_CARD_TIMES), ms per frame over {frames:.0} frames, the time submissions stood sent and not begun: late [{}] others [{}]",
            late.said(hz, frames),
            others.said(hz, frames)
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stretch_is_split_at_the_jobs_two_times_and_each_tick_goes_to_one_part() {
        // Values no other test's submission has.
        const V: u64 = u64::MAX - 100;
        note(Job { first: V, last: V + 1, taken: 120, called: 150, call: 7 });
        let sent = |value| Sending { value, ..Sending::default() };
        let mut way = Way::default();
        way.add(&sent(V), 100, 200);
        way.add(&sent(V + 1), 130, 140);
        assert_eq!(way, Way { n: 2, handover: 20, ours: 40, card: 50, call: 14, unread: 0, unread_ticks: 0 });
        way.add(&sent(V + 2), 0, 5);
        way.add(&sent(0), 0, 5);
        way.add(&sent(V), 5, 5);
        assert_eq!((way.n, way.unread, way.unread_ticks), (4, 2, 10));
        let line = line(&way, &Way::default(), 1000, 2.0).expect("a line");
        assert!(line.contains("late [n=2.00 handover=10.000 our_work=20.000 driver_and_card=25.000 not_read=1.00/5.000"), "{line}");
    }
}
