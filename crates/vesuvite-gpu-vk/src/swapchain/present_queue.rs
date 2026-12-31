//! The queue a swapchain presents on. A present is processed in issue order with its queue's other work: a picture held back would come out behind the next frame's, which is with the graphics queue already.

use super::*;

/// What decides it, for a swapchain made for `wish`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Offer {
    pub(super) wish: u32,
    /// Family and index of the graphics queue and of the other one.
    pub(super) queues: [(u32, u32); 2],
    pub(super) surface_takes_it: bool,
    /// Fences say when a present lets go of what it used. Without them a retired swapchain waits for the graphics queue, where its presents then must be.
    pub(super) present_fences: bool,
}

/// `Err`: why a swapchain made for a wish stays on the graphics queue.
pub(super) fn present_queue(offer: Offer) -> Result<QueueKind, &'static str> {
    let Offer { wish, queues: [graphics, other], surface_takes_it, present_fences } = offer;
    if wish == 0 {
        return Ok(QueueKind::Graphics);
    }
    match () {
        () if other == graphics => Err("the device has one queue only"),
        // The pictures belong to one family at a time.
        () if other.0 != graphics.0 => Err("the second queue is of another family"),
        () if !surface_takes_it => Err("the surface takes no presents from it"),
        () if !present_fences => Err("there are no present fences"),
        () => Ok(QueueKind::Compute),
    }
}

impl Core {
    pub(super) fn present_queue_for(&self, wish: u32, surface: vk::SurfaceKHR) -> QueueKind {
        let [graphics, other] = [QueueKind::Graphics, QueueKind::Compute].map(|kind| self.device.queue(kind)).map(|slot| (slot.family, slot.index));
        let instance = &self.device.instance;
        let surface_takes_it = wish > 0
            && unsafe { instance.surface_loader.get_physical_device_surface_support(instance.physical_device, other.0, surface) }
                .inspect_err(|error| tracing::warn!(?error, "swapchain: the surface does not say which queues it takes presents from"))
                .unwrap_or(false);
        let offer = Offer { wish, queues: [graphics, other], surface_takes_it, present_fences: self.device.has_swapchain_maint1 };
        present_queue(offer).unwrap_or_else(|why| {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::warn!(why, "swapchain: pictures of frame generation are presented on the graphics queue, a held one may come out behind the next frame's work (said once)");
            }
            QueueKind::Graphics
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: Offer = Offer { wish: 6, queues: [(0, 0), (0, 1)], surface_takes_it: true, present_fences: true };

    #[test]
    fn only_a_wished_swapchain_presents_on_the_second_queue_and_only_where_all_is_there() {
        assert_eq!(present_queue(GOOD), Ok(QueueKind::Compute));
        assert_eq!(present_queue(Offer { wish: 0, ..GOOD }), Ok(QueueKind::Graphics));
        for offer in [
            Offer { queues: [(0, 0); 2], ..GOOD },
            Offer { queues: [(0, 0), (2, 0)], ..GOOD },
            Offer { surface_takes_it: false, ..GOOD },
            Offer { present_fences: false, ..GOOD },
        ] {
            assert!(present_queue(offer).is_err(), "{offer:?}");
        }
    }

    #[test]
    fn every_present_of_a_swapchain_goes_to_the_queue_it_was_made_for() {
        for queue in [QueueKind::Graphics, QueueKind::Compute] {
            let mut state = SwapchainState::new();
            let sc = tests::insert(&mut state, SwapchainEntry { present_queue: queue, ..tests::entry(3, true) });
            state.hold_image(sc, 0, tests::sem(1)).unwrap();
            assert_eq!(state.take_present(sc, 0, 1, true).unwrap().0.unwrap().queue, queue);
        }
    }

    use super::super::tests;
}
