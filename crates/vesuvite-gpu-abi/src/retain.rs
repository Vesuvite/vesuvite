use std::any::Any;
use std::collections::HashSet;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FxHashSet<K> = HashSet<K, BuildHasherDefault<FxHasher>>;

pub struct Retained(#[allow(dead_code)] Kept);

enum Kept {
    Owned(#[allow(dead_code)] Box<dyn Any + Send + Sync>),
    Shared(#[allow(dead_code)] Arc<dyn Any + Send + Sync>),
}

impl Retained {
    pub fn new<T: Send + Sync + 'static>(v: T) -> Self {
        Self(Kept::Owned(Box::new(v)))
    }

    /// One more reference, in no box of its own: a frame's lists retain some ten thousands.
    fn shared<T: Send + Sync + 'static>(a: &Arc<T>) -> Self {
        let a: Arc<T> = Arc::clone(a);
        Self(Kept::Shared(a))
    }
}

impl std::fmt::Debug for Retained {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Retained(..)")
    }
}

/// Callback invoked once on drop; `Mutex` makes it `Sync` while `Drop` runs lock-free via `get_mut`.
pub struct OnRelease(Mutex<Option<Box<dyn FnOnce() + Send>>>);

impl OnRelease {
    pub fn new(f: impl FnOnce() + Send + 'static) -> Self {
        Self(Mutex::new(Some(Box::new(f))))
    }

    pub fn cancel(&mut self) {
        let _ = self.0.get_mut().unwrap_or_else(|e| e.into_inner()).take();
    }
}

impl Drop for OnRelease {
    fn drop(&mut self) {
        if let Some(f) = self.0.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            f();
        }
    }
}

impl std::fmt::Debug for OnRelease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OnRelease(..)")
    }
}

/// What a recording starts with room for at most: as much as the last one kept.
const ROOM: usize = 4096;

#[derive(Default)]
struct RetainInner {
    items: Vec<Retained>,
    seen: FxHashSet<usize>,
}

#[derive(Default)]
struct RetainSet {
    inner: Mutex<RetainInner>,
}

#[derive(Default)]
pub struct RecordingRetain {
    inner: Option<Arc<RetainSet>>,
    /// What the last recording kept, and of it by reference.
    last: (usize, usize),
}

impl RecordingRetain {
    pub fn new() -> Self {
        Self::default()
    }

    fn set_mut(&mut self) -> &mut Arc<RetainSet> {
        let (items, seen) = self.last;
        self.inner.get_or_insert_with(|| {
            let inner = RetainInner {
                items: Vec::with_capacity(items.min(ROOM)),
                seen: FxHashSet::with_capacity_and_hasher(seen.min(ROOM), BuildHasherDefault::default()),
            };
            Arc::new(RetainSet { inner: Mutex::new(inner) })
        })
    }

    pub fn retain<T: Send + Sync + 'static>(&mut self, a: &Arc<T>) {
        let ptr = Arc::as_ptr(a) as usize;
        let set = self.set_mut();
        if let Some(unique) = Arc::get_mut(set) {
            let inner = unique.inner.get_mut().unwrap_or_else(|e| e.into_inner());
            if inner.seen.insert(ptr) {
                inner.items.push(Retained::shared(a));
            }
            return;
        }
        let mut guard = set.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.seen.insert(ptr) {
            guard.items.push(Retained::shared(a));
        }
    }

    pub fn retain_owned(&mut self, v: impl Send + Sync + 'static) {
        let set = self.set_mut();
        if let Some(unique) = Arc::get_mut(set) {
            let inner = unique.inner.get_mut().unwrap_or_else(|e| e.into_inner());
            inner.items.push(Retained::new(v));
            return;
        }
        let mut guard = set.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.items.push(Retained::new(v));
    }

    pub fn on_release(&mut self, f: impl FnOnce() + Send + 'static) {
        self.retain_owned(OnRelease::new(f));
    }

    #[must_use = "FlightRef must be attached to an in-flight submit"]
    pub fn flight_ref(&self) -> FlightRef {
        FlightRef(self.inner.as_ref().map(Arc::clone))
    }

    pub fn reset(&mut self) {
        drop(self.take());
    }

    /// Moves out what it keeps; the next recording starts with room for as much.
    #[must_use]
    pub fn take(&mut self) -> Self {
        let inner = self.inner.take();
        if let Some(set) = &inner {
            let kept = set.inner.lock().unwrap_or_else(|e| e.into_inner());
            self.last = (kept.items.len(), kept.seen.len());
        }
        Self { inner, last: self.last }
    }

    pub fn is_empty(&self) -> bool {
        self.inner
            .as_ref()
            .is_none_or(|s| s.inner.lock().unwrap_or_else(|e| e.into_inner()).items.is_empty())
    }

    pub fn len(&self) -> usize {
        self.inner
            .as_ref()
            .map_or(0, |s| s.inner.lock().unwrap_or_else(|e| e.into_inner()).items.len())
    }
}

impl std::fmt::Debug for RecordingRetain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecordingRetain").field("len", &self.len()).finish()
    }
}

#[must_use]
#[derive(Clone, Default)]
pub struct FlightRef(Option<Arc<RetainSet>>);

impl FlightRef {
    pub fn empty() -> Self {
        Self(None)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }
}

impl std::fmt::Debug for FlightRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlightRef").field("active", &self.0.is_some()).finish()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;

    fn assert_send_sync<T: Send + Sync + 'static>() {}

    #[test]
    fn types_are_send_and_sync() {
        assert_send_sync::<Retained>();
        assert_send_sync::<OnRelease>();
        assert_send_sync::<RecordingRetain>();
        assert_send_sync::<FlightRef>();
    }

    #[test]
    fn a_recording_starts_with_room_for_what_the_last_one_kept() {
        let mut rec = RecordingRetain::new();
        let kept: Vec<Arc<u64>> = (0..300).map(Arc::new).collect();
        let room = |rec: &RecordingRetain| {
            let set = rec.inner.as_ref().expect("a set").inner.lock().unwrap();
            (set.items.capacity(), set.seen.capacity())
        };
        kept.iter().for_each(|a| rec.retain(a));
        let taken = rec.take();
        assert!(rec.is_empty());
        assert!(kept.iter().all(|a| Arc::strong_count(a) == 2), "what was taken still keeps them");
        rec.retain(&kept[0]);
        assert_eq!(rec.len(), 1);
        let (items, seen) = room(&rec);
        assert!(items >= 300 && seen >= 300);
        drop(taken);
        assert_eq!((Arc::strong_count(&kept[0]), Arc::strong_count(&kept[1])), (2, 1));
        rec.reset();
        assert!(kept.iter().all(|a| Arc::strong_count(a) == 1));
        rec.retain(&kept[0]);
        rec.reset();
        rec.retain(&kept[0]);
        assert!(room(&rec).0 <= 4, "a small recording asks little room for the next");
    }

    #[test]
    fn retain_deduplicates_arc_by_pointer() {
        let mut rec = RecordingRetain::new();
        let a = Arc::new(42u32);
        let b = Arc::new(42u32);
        assert_eq!(Arc::strong_count(&a), 1);
        rec.retain(&a);
        rec.retain(&a);
        rec.retain(&b);
        assert_eq!(Arc::strong_count(&a), 2);
        assert_eq!(Arc::strong_count(&b), 2);
        assert_eq!(rec.len(), 2);
        rec.reset();
        assert_eq!(Arc::strong_count(&a), 1);
        assert_eq!(Arc::strong_count(&b), 1);
        assert!(rec.is_empty());
    }

    #[test]
    fn replay_keeps_retained_until_all_flights_and_reset_complete() {
        let mut rec = RecordingRetain::new();
        let res = Arc::new(123u64);
        let released = Arc::new(AtomicUsize::new(0));
        let flag = Arc::clone(&released);
        rec.retain(&res);
        rec.on_release(move || {
            flag.fetch_add(1, Ordering::SeqCst);
        });

        let flight1 = rec.flight_ref();
        let flight2 = rec.flight_ref();
        assert_eq!(Arc::strong_count(&res), 2);
        assert_eq!(released.load(Ordering::SeqCst), 0);

        drop(flight1);
        assert_eq!(Arc::strong_count(&res), 2);
        assert_eq!(released.load(Ordering::SeqCst), 0);

        rec.reset();
        assert_eq!(Arc::strong_count(&res), 2);
        assert_eq!(released.load(Ordering::SeqCst), 0);

        drop(flight2);
        assert_eq!(Arc::strong_count(&res), 1);
        assert_eq!(released.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn flights_finishing_before_reset_keep_recording_alive_for_replay() {
        let mut rec = RecordingRetain::new();
        let res = Arc::new(7u8);
        rec.retain(&res);
        let flight = rec.flight_ref();
        drop(flight);
        assert_eq!(Arc::strong_count(&res), 2);
        let replay = rec.flight_ref();
        drop(rec);
        assert_eq!(Arc::strong_count(&res), 2);
        drop(replay);
        assert_eq!(Arc::strong_count(&res), 1);
    }

    #[test]
    fn empty_recording_flight_ref_is_empty() {
        let rec = RecordingRetain::new();
        let f = rec.flight_ref();
        assert!(f.is_empty());
        drop(f);
    }

    #[test]
    fn retain_owned_and_on_release_cancel() {
        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let dropped = Arc::new(AtomicBool::new(false));
        let mut rec = RecordingRetain::new();
        rec.retain_owned(DropFlag(Arc::clone(&dropped)));
        let f = rec.flight_ref();
        rec.reset();
        assert!(!dropped.load(Ordering::SeqCst));
        drop(f);
        assert!(dropped.load(Ordering::SeqCst));

        let fired = Arc::new(AtomicBool::new(false));
        let fired_ref = Arc::clone(&fired);
        let mut cb = OnRelease::new(move || fired_ref.store(true, Ordering::SeqCst));
        cb.cancel();
        drop(cb);
        assert!(!fired.load(Ordering::SeqCst));
    }

    #[test]
    fn retain_covers_unique_fast_path_and_shared_fallback() {
        let mut rec = RecordingRetain::new();
        let a = Arc::new(10u32);
        let b = Arc::new(20u32);
        let owned_pre = Arc::new(AtomicUsize::new(0));
        let owned_post = Arc::new(AtomicUsize::new(0));
        let pre_flag = Arc::clone(&owned_pre);
        let post_flag = Arc::clone(&owned_post);

        rec.retain(&a);
        rec.retain(&a);
        rec.retain_owned(OnRelease::new(move || {
            pre_flag.fetch_add(1, Ordering::SeqCst);
        }));
        assert_eq!(Arc::strong_count(rec.inner.as_ref().unwrap()), 1);
        assert_eq!(Arc::strong_count(&a), 2);
        assert_eq!(rec.len(), 2);

        let flight = rec.flight_ref();
        assert_eq!(Arc::strong_count(rec.inner.as_ref().unwrap()), 2);

        rec.retain(&a);
        rec.retain(&b);
        rec.retain(&b);
        rec.retain_owned(OnRelease::new(move || {
            post_flag.fetch_add(1, Ordering::SeqCst);
        }));
        assert_eq!(Arc::strong_count(&a), 2);
        assert_eq!(Arc::strong_count(&b), 2);
        assert_eq!(rec.len(), 4);

        rec.reset();
        assert_eq!(Arc::strong_count(&a), 2);
        assert_eq!(Arc::strong_count(&b), 2);
        assert_eq!(owned_pre.load(Ordering::SeqCst), 0);
        assert_eq!(owned_post.load(Ordering::SeqCst), 0);

        drop(flight);
        assert_eq!(Arc::strong_count(&a), 1);
        assert_eq!(Arc::strong_count(&b), 1);
        assert_eq!(owned_pre.load(Ordering::SeqCst), 1);
        assert_eq!(owned_post.load(Ordering::SeqCst), 1);
    }
}
