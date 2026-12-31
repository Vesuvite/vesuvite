//! Thin overlay record entry point forwarding to the persistent RGBA8 compositor.

use vesuvite_gpu_abi::{CmdListHandle, DxgiFormat, ImageId};

use crate::host::OwnedBuffer;

/// Records overlay compositing onto `back` (enters and exits COPY_DEST), returning staging guards only on uploads.
pub(crate) fn record(
    cmd: CmdListHandle,
    back: ImageId,
    format: DxgiFormat,
    width: u32,
    height: u32,
    hdr10: bool,
) -> Option<Vec<OwnedBuffer>> {
    super::compose::record(cmd, back, format, width, height, hdr10)
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use vesuvite_gpu_abi::BufferId;

    use crate::overlay::compose::{StagingHandle, StagingRing};

    #[derive(Clone)]
    struct GuardedBuf {
        inner: Arc<GuardInner>,
    }

    struct GuardInner {
        id: BufferId,
        retired: Arc<Mutex<Vec<BufferId>>>,
    }

    impl Drop for GuardInner {
        fn drop(&mut self) {
            self.retired.lock().unwrap().push(self.id);
        }
    }

    impl StagingHandle for GuardedBuf {
        fn is_free(&self) -> bool {
            Arc::strong_count(&self.inner) == 1
        }
    }

    fn make_buf(idx: u32, retired: &Arc<Mutex<Vec<BufferId>>>) -> (BufferId, GuardedBuf) {
        let id = BufferId::from_parts(idx, 1);
        (id, GuardedBuf { inner: Arc::new(GuardInner { id, retired: Arc::clone(retired) }) })
    }

    #[test]
    fn overlay_staging_ring_reuses_free_slots_and_retires_in_flight_via_fence_guard() {
        let retired = Arc::new(Mutex::new(Vec::new()));
        let mut ring: StagingRing<GuardedBuf> = StagingRing::new();

        let (id1, b1) = make_buf(1, &retired);
        let (slot1, reuse1) = ring.pick_and_advance(1024);
        assert_eq!((slot1, reuse1), (0, false));
        assert!(ring.install(slot1, b1.clone(), 1024).is_none());
        let in_flight_1 = b1;

        let (id2, b2) = make_buf(2, &retired);
        let (slot2, reuse2) = ring.pick_and_advance(1024);
        assert_eq!((slot2, reuse2), (1, false));
        assert!(ring.install(slot2, b2.clone(), 1024).is_none());
        let in_flight_2 = b2;

        // Dropping frame 1's fence guard frees slot 0 for zero-allocation reuse.
        drop(in_flight_1);
        let (slot3, reuse3) = ring.pick_and_advance(1024);
        assert_eq!((slot3, reuse3), (0, true));
        assert!(retired.lock().unwrap().is_empty());

        // Taking the 3rd empty slot while slot 1 is in flight leaves slot 0 intact until growth needs it.
        let (id3, b3) = make_buf(3, &retired);
        let (slot4, reuse4) = ring.pick_and_advance(4096);
        assert_eq!((slot4, reuse4), (2, false));
        assert!(ring.install(slot4, b3.clone(), 4096).is_none());
        let in_flight_3 = b3;

        // Growing free undersized slot 0 replaces b1 immediately because its fence guard already dropped.
        let (id4, b4) = make_buf(4, &retired);
        let (slot5, reuse5) = ring.pick_and_advance(4096);
        assert_eq!((slot5, reuse5), (0, false));
        let displaced = ring.install(slot5, b4.clone(), 4096).expect("replaced smaller free buffer");
        drop(displaced);
        assert_eq!(*retired.lock().unwrap(), vec![id1]);
        let in_flight_4 = b4;

        // Overflowing while all 3 slots are in flight defers destruction of displaced b2 until its fence guard drops.
        let (id5, b5) = make_buf(5, &retired);
        let (slot6, reuse6) = ring.pick_and_advance(4096);
        assert_eq!((slot6, reuse6), (1, false));
        let displaced_in_flight = ring.install(slot6, b5, 4096).expect("displaced in-flight slot");
        drop(displaced_in_flight);
        assert_eq!(*retired.lock().unwrap(), vec![id1]);

        drop(in_flight_2);
        assert_eq!(*retired.lock().unwrap(), vec![id1, id2]);

        let leftover = ring.clear();
        drop(leftover);
        assert_eq!(*retired.lock().unwrap(), vec![id1, id2, id5]);

        drop(in_flight_3);
        drop(in_flight_4);
        assert_eq!(*retired.lock().unwrap(), vec![id1, id2, id5, id3, id4]);
    }
}
