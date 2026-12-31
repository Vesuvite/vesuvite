use std::fmt;
use std::sync::Arc;

use crate::desc::QueueKind;
use crate::handles::FenceHandle;

pub trait ReservationBook: Send + Sync + 'static {
    fn book_id(&self) -> u64;
    fn commit(&self, line: u8, serials: &[u64], tracked: Option<(FenceHandle, u64)>);
    fn cancel(&self, line: u8, serial: u64);
}

#[must_use = "a SubmitReservation must be committed by queue_submit_reserved or dropped (cancels)"]
pub struct SubmitReservation {
    book: Option<Arc<dyn ReservationBook>>,
    book_id: u64,
    line: u8,
    queue: QueueKind,
    serial: u64,
    made: std::time::Instant,
}

impl SubmitReservation {
    pub fn new(book: Arc<dyn ReservationBook>, queue: QueueKind, line: u8, serial: u64) -> Self {
        let book_id = book.book_id();
        Self {
            book: Some(book),
            book_id,
            line,
            queue,
            serial,
            made: std::time::Instant::now(),
        }
    }

    pub fn queue(&self) -> QueueKind {
        self.queue
    }

    pub fn line(&self) -> u8 {
        self.line
    }

    pub fn serial(&self) -> u64 {
        self.serial
    }

    /// How long ago the sending thread took it, right ahead of handing its submission over.
    pub fn age(&self) -> std::time::Duration {
        self.made.elapsed()
    }

    pub fn book_id(&self) -> u64 {
        self.book_id
    }

    pub fn into_commit_parts(mut self) -> (Arc<dyn ReservationBook>, u8, u64) {
        let book = self.book.take().expect("SubmitReservation already disarmed");
        (book, self.line, self.serial)
    }
}

impl Drop for SubmitReservation {
    fn drop(&mut self) {
        if let Some(book) = self.book.take() {
            book.cancel(self.line, self.serial);
        }
    }
}

impl fmt::Debug for SubmitReservation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubmitReservation")
            .field("book_id", &self.book_id)
            .field("queue", &self.queue)
            .field("line", &self.line)
            .field("serial", &self.serial)
            .field("armed", &self.book.is_some())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::backend::{BackendError, BackendResult};

    #[derive(Default)]
    struct MockBook {
        id: u64,
        committed: Mutex<Vec<(u8, Vec<u64>, Option<(FenceHandle, u64)>)>>,
        cancelled: Mutex<Vec<(u8, u64)>>,
    }

    impl ReservationBook for MockBook {
        fn book_id(&self) -> u64 {
            self.id
        }

        fn commit(&self, line: u8, serials: &[u64], tracked: Option<(FenceHandle, u64)>) {
            self.committed
                .lock()
                .unwrap()
                .push((line, serials.to_vec(), tracked));
        }

        fn cancel(&self, line: u8, serial: u64) {
            self.cancelled.lock().unwrap().push((line, serial));
        }
    }

    fn simulate_submit_reserved(
        expected_book_id: u64,
        expected_line: u8,
        reserved: Vec<SubmitReservation>,
        signals: &[(FenceHandle, u64)],
    ) -> BackendResult<()> {
        if reserved.is_empty() {
            return Ok(());
        }
        for r in &reserved {
            if r.book_id() != expected_book_id || r.line() != expected_line {
                return Err(BackendError::InvalidHandle("foreign reservation"));
            }
        }
        let mut book: Option<Arc<dyn ReservationBook>> = None;
        let mut serials = Vec::with_capacity(reserved.len());
        for r in reserved {
            let (b, line, serial) = r.into_commit_parts();
            assert_eq!(line, expected_line);
            if book.is_none() {
                book = Some(b);
            }
            serials.push(serial);
        }
        serials.sort_unstable();
        if let Some(book) = book {
            book.commit(expected_line, &serials, signals.last().copied());
        }
        Ok(())
    }

    #[test]
    fn submit_reservation_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<SubmitReservation>();
    }

    #[test]
    fn drop_cancels_armed_reservation() {
        let book = Arc::new(MockBook { id: 7, ..Default::default() });
        let r = SubmitReservation::new(Arc::clone(&book) as Arc<dyn ReservationBook>, QueueKind::Copy, 2, 11);
        assert_eq!(r.book_id(), 7);
        assert_eq!(r.queue(), QueueKind::Copy);
        assert_eq!(r.line(), 2);
        assert_eq!(r.serial(), 11);
        drop(r);
        assert_eq!(*book.cancelled.lock().unwrap(), vec![(2, 11)]);
        assert!(book.committed.lock().unwrap().is_empty());
    }

    #[test]
    fn coalesced_commit_disarms_and_tracks_last_signal() {
        let book = Arc::new(MockBook { id: 42, ..Default::default() });
        let dyn_book: Arc<dyn ReservationBook> = Arc::clone(&book) as Arc<dyn ReservationBook>;
        let r1 = SubmitReservation::new(Arc::clone(&dyn_book), QueueKind::Graphics, 0, 5);
        let r2 = SubmitReservation::new(Arc::clone(&dyn_book), QueueKind::Compute, 0, 3);
        let f1 = FenceHandle::from_raw(1).unwrap();
        let f2 = FenceHandle::from_raw(2).unwrap();
        let sigs = [(f1, 10), (f2, 99)];
        simulate_submit_reserved(42, 0, vec![r1, r2], &sigs).unwrap();
        assert!(book.cancelled.lock().unwrap().is_empty());
        assert_eq!(
            *book.committed.lock().unwrap(),
            vec![(0, vec![3, 5], Some((f2, 99)))]
        );
    }

    #[test]
    fn empty_signals_commits_untracked() {
        let book = Arc::new(MockBook { id: 9, ..Default::default() });
        let r = SubmitReservation::new(Arc::clone(&book) as Arc<dyn ReservationBook>, QueueKind::Graphics, 0, 1);
        simulate_submit_reserved(9, 0, vec![r], &[]).unwrap();
        assert!(book.cancelled.lock().unwrap().is_empty());
        assert_eq!(*book.committed.lock().unwrap(), vec![(0, vec![1], None)]);
    }

    #[test]
    fn foreign_book_or_line_rejects_and_cancels_all_tokens() {
        let book_a = Arc::new(MockBook { id: 1, ..Default::default() });
        let book_b = Arc::new(MockBook { id: 2, ..Default::default() });
        let r_a = SubmitReservation::new(Arc::clone(&book_a) as Arc<dyn ReservationBook>, QueueKind::Graphics, 0, 10);
        let r_b = SubmitReservation::new(Arc::clone(&book_b) as Arc<dyn ReservationBook>, QueueKind::Graphics, 0, 20);
        let err = simulate_submit_reserved(1, 0, vec![r_a, r_b], &[]).unwrap_err();
        assert_eq!(err, BackendError::InvalidHandle("foreign reservation"));
        assert_eq!(*book_a.cancelled.lock().unwrap(), vec![(0, 10)]);
        assert_eq!(*book_b.cancelled.lock().unwrap(), vec![(0, 20)]);

        let r_wrong_line = SubmitReservation::new(Arc::clone(&book_a) as Arc<dyn ReservationBook>, QueueKind::Copy, 2, 30);
        let err = simulate_submit_reserved(1, 0, vec![r_wrong_line], &[]).unwrap_err();
        assert_eq!(err, BackendError::InvalidHandle("foreign reservation"));
        assert_eq!(*book_a.cancelled.lock().unwrap(), vec![(0, 10), (2, 30)]);
    }
}
