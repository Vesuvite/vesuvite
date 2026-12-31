//! Two pictures of one frame on the card: on headless images, and on a real swapchain of a window in a private Xvfb, whose acquires and presents are the driver's.

use std::cell::Cell;
use std::rc::Rc;

use vesuvite_gpu_abi::{
    BarrierAccess, BarrierLayout, BarrierSync, BufferId, HostBackend, MemoryKind, PlacedSubresourceFootprint, RtvDesc,
    SubresourceFootprint, TextureBarrier, TextureCopyLocation,
};

use super::*;
use crate::card_test::{CardBackend, Sent, order, then_the_host_reads};

mod accepted;
mod xvfb_window;

use accepted::Said;
use xvfb_window::{layers_loaded, resize_window, window_in_xvfb};

const SIDE: u32 = 64;
const LARGEST: u32 = 2048;
const WISH: u32 = 6;
const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];

fn pitch(width: u32) -> u32 {
    (width * 4).next_multiple_of(256)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum On {
    Images,
    Window,
}

struct Card {
    backend: CardBackend,
    on: On,
    /// Presents nobody asked about yet, and what their swapchain said before the first of them.
    posted: Cell<Option<(SwapchainHandle, u64, Said)>>,
    accepted: Cell<u64>,
    out_of_date: Cell<u64>,
    /// Presents for frame generation, which the backend counts.
    counted: Cell<u64>,
    confirmed: Cell<bool>,
    surface_gone: Arc<AtomicBool>,
}

impl Card {
    fn new(on: On) -> Self {
        let surface = match on {
            On::Images => WindowSurfaceDesc::Headless,
            On::Window => WindowSurfaceDesc::SurfaceFactory(window_in_xvfb),
        };
        let backend = CardBackend::new(surface);
        assert_eq!(backend.swapchain_manager().has_present_thread(), on == On::Window, "no surface was made");
        println!("ON {on:?}");
        if on == On::Window {
            // Without it nothing says when a present lets go of what it used.
            let device = &backend.swapchain_manager().core.device;
            let why = if device.instance.has_surface_maintenance1 { "the device did not switch swapchainMaintenance1 on" } else { "the instance offers no VK_EXT_surface_maintenance1" };
            assert!(device.has_swapchain_maint1, "no window swapchain is made without present fences: {why}");
            println!("PRESENT FENCES in use (swapchainMaintenance1 is switched on)");
            println!("LAYERS loaded: {:?}", layers_loaded());
        }
        let card = Self { backend, on, posted: Cell::default(), accepted: Cell::default(), out_of_date: Cell::default(), counted: Cell::default(), confirmed: Cell::default(), surface_gone: Arc::default() };
        card.the_surface_tells_its_end();
        card
    }

    fn the_surface_tells_its_end(&self) {
        let core = &self.manager().core;
        let mut slot = core.surface.lock().unwrap();
        let Some(surface) = slot.surface.as_mut() else { return };
        let surface = Arc::get_mut(surface).expect("no swapchain uses the surface yet");
        let (device, gone) = (Arc::clone(&core.device), Arc::clone(&self.surface_gone));
        let destroy = std::mem::replace(&mut surface.destroy, Box::new(|_| ()));
        surface.destroy = Box::new(move |raw| {
            let alive = device.try_live_read().is_some();
            destroy(raw);
            order::says(if alive { "surface destroyed" } else { "surface NOT destroyed: the device was gone" });
            gone.store(alive, Ordering::SeqCst);
        });
    }

    fn swapchain(&self, wish: u32) -> SwapchainHandle {
        self.backend.swapchain_wish_images(wish).expect("wish");
        self.backend.create_swapchain(SIDE, SIDE, DxgiFormat::R8G8B8A8_UNORM, false).expect("swapchain")
    }

    fn manager(&self) -> &SwapchainManager {
        self.backend.swapchain_manager()
    }

    /// Reads the live entry when everything posted to the present thread is done.
    fn entry<T>(&self, sc: SwapchainHandle, read: impl FnOnce(&SwapchainEntry) -> T) -> T {
        if let Some(thread) = &self.manager().thread {
            thread.sync().expect("the present thread answers");
        }
        read(self.manager().core.lock_state().entry_mut(sc).expect("live"))
    }

    fn granted(&self, sc: SwapchainHandle) -> (u32, u32) {
        self.entry(sc, |e| (e.chains.len() as u32, e.pictures.holdable(e.chains.len() as u32)))
    }

    /// The swapchain has the pictures that `wish` asks for, three without one, as in 0.1.0. The software driver gives a window one more than it is asked for.
    fn has_the_pictures_of(&self, sc: SwapchainHandle, wish: u32) {
        let (least, granted) = (self.entry(sc, |e| e.pictures.surface_min), self.granted(sc).0);
        let asked = wish::images_to_ask(wish, least, 0);
        println!("GRANTED {:?} wish {wish}, the surface's least {least}, asked {asked}, granted {granted}", self.on);
        assert!(granted == asked || (self.software() && granted == asked + 1), "asked for {asked}, granted {granted}");
    }

    fn software(&self) -> bool {
        self.backend.driver().contains("llvmpipe")
    }

    /// Asks what became of the presents so far. An acquire, a resize and the end wait behind them anyway.
    fn all_were_taken(&self) {
        let Some((sc, posted, before)) = self.posted.take() else { return };
        let (taken, out_of_date) = before.then(posted, self.entry(sc, |e| Said::by(e))).unwrap_or_else(|why| panic!("{why}"));
        self.accepted.set(self.accepted.get() + taken);
        self.out_of_date.set(self.out_of_date.get() + out_of_date);
    }

    fn acquire(&self, sc: SwapchainHandle) -> (u32, ImageId) {
        self.all_were_taken();
        self.backend.swapchain_acquire_next(sc).expect("a picture")
    }

    fn present(&self, sc: SwapchainHandle, image: u32, frame: u64) {
        assert_eq!(self.show(sc, image, frame), PresentStatus::Ok);
    }

    /// Posts a present and gives back what was known before it.
    fn show(&self, sc: SwapchainHandle, image: u32, frame: u64) -> PresentStatus {
        if self.on == On::Window {
            let (_, posted, before) = self.posted.get().unwrap_or_else(|| (sc, 0, self.entry(sc, |e| Said::by(e))));
            self.posted.set(Some((sc, posted + 1, before)));
            self.confirmed.set(false);
        }
        self.backend.swapchain_present(sc, image, false, frame).expect("present")
    }

    fn resize(&self, sc: SwapchainHandle, side: u32) -> vesuvite_gpu_abi::BackendResult<()> {
        self.all_were_taken();
        self.backend.resize_swapchain(sc, side, side, DxgiFormat::R8G8B8A8_UNORM, false)
    }

    /// The last present of all is through, says the driver, and which queue it went to. While its swapchain lives.
    fn last_is_confirmed(&self, sc: SwapchainHandle) {
        if self.on == On::Images {
            return;
        }
        self.all_were_taken();
        let (raw, id, wish, queue) = self.entry(sc, |e| (e.vk_swapchain.expect("windowed"), e.last_present_id, e.pictures.wish, e.present_queue));
        println!("SHOWN the last present went to the queue {queue:?}");
        assert!(wish == 0 || queue == QueueKind::Compute || self.software(), "a card has a second queue");
        let answer = self.manager().core.present_wait.as_ref().map(|wait| unsafe { wait.wait_for_present(raw, id, 2_000_000_000) });
        let said = accepted::confirmed(answer, id, self.software());
        println!("{}", said.as_ref().unwrap_or_else(|e| e));
        assert!(said.is_ok(), "the last present is not confirmed");
        order::says("the last present was asked about");
        self.confirmed.set(true);
    }

    /// The picture can be copied and has a format [`Copied::expect`] knows; else nothing of it is recorded, and the test has shown nothing.
    fn must_be_copyable(&self, image: ImageId) {
        let entry = self.manager().core.resources.get_image(image).expect("a registered picture");
        let known = [(vk::Format::R8G8B8A8_UNORM, DxgiFormat::R8G8B8A8_UNORM), (vk::Format::B8G8R8A8_UNORM, DxgiFormat::B8G8R8A8_UNORM)];
        let copied = entry.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC);
        if !copied || !known.contains(&(entry.vk_format, entry.desc.format)) {
            println!("NOT SHOWN {:?}: pictures of usage {:?}, format {:?}", self.on, entry.usage, entry.vk_format);
            panic!("not shown: the pictures cannot be copied and read");
        }
    }

    /// Red unless every present was taken, the last one confirmed, and the device destroyed behind a wait that says it is idle.
    fn finish(self) {
        println!("FINISH {:?}", self.on);
        self.all_were_taken();
        if self.on == On::Window {
            let answers = self.backend.swapchain_answers();
            println!("SHOWN the driver took {} presents and {} of frame generation, {} were out of date", self.accepted.get(), answers.real + answers.generated, self.out_of_date.get());
            assert!(self.confirmed.get(), "nobody asked about the last present");
            assert_eq!((answers.real + answers.generated, answers.real_refused + answers.generated_refused), (self.counted.get(), 0));
        }
        let Self { backend, on, surface_gone, .. } = self;
        let instance_gone = backend.finish(|backend| {
            order::last_fence();
            let (manager, device) = (backend.swapchain_manager(), backend.test_device());
            manager.stop_present_thread();
            order::says("the present thread and the one that asks about presents have ended");
            if !manager.quiesce_for_shutdown() {
                return Err("the swapchains are not known to be done".into());
            }
            order::says("swapchains destroyed");
            let idle = unsafe { device.raw.device_wait_idle() };
            if idle.is_err() || device.diag.is_device_lost() {
                return Err(format!("the device is not idle: {idle:?}"));
            }
            order::says("the device is idle");
            backend.shutdown();
            if !device.is_destroyed() || device.diag.is_device_lost() {
                return Err("the device was not destroyed, or was lost".into());
            }
            order::says("device destroyed");
            Ok(())
        });
        assert!(instance_gone, "the instance was not destroyed");
        assert!(on == On::Images || surface_gone.load(Ordering::SeqCst), "the surface was not destroyed");
    }
}

/// A picture's copy in memory the test reads. Every submission that writes it holds an [`Rc`] of it, so it is freed behind the last wait or not at all.
struct Copied<'a> {
    card: &'a Card,
    buffer: BufferId,
    /// What the last list drawn into it copied: format, width, height.
    drawn: std::cell::Cell<Option<(DxgiFormat, u32, u32)>>,
}

impl<'a> Copied<'a> {
    fn new(card: &'a Card) -> Rc<Self> {
        let buffer = card.backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, u64::from(pitch(LARGEST) * LARGEST), false, false);
        Rc::new(Self { card, buffer: buffer.expect("read-back buffer"), drawn: Default::default() })
    }

    /// No submission that writes it is unwaited for.
    fn idle(self: &Rc<Self>) -> bool {
        Rc::strong_count(self) == 1
    }

    fn expect(self: &Rc<Self>, colour: [f32; 4], what: &str) {
        assert!(self.idle(), "{what}: the card may still write it");
        let [r, g, b, a] = colour.map(|c| (c * 255.0) as u8);
        let (format, width, height) = self.drawn.take().expect("nothing was drawn");
        let want = match format {
            DxgiFormat::B8G8R8A8_UNORM => [b, g, r, a],
            _ => [r, g, b, a],
        };
        let base = self.card.backend.buffer_mapped_ptr(self.buffer).expect("mapped");
        for y in 0..height as usize {
            // SAFETY: a row of the buffer, which the finished list filled.
            let row = unsafe { std::slice::from_raw_parts(base.add(y * pitch(width) as usize), width as usize * 4) };
            let wrong = row.chunks(4).find(|p| *p != want);
            assert_eq!(wrong, None, "{what}: row {y}, wanted {want:?}");
        }
    }
}

impl Drop for Copied<'_> {
    fn drop(&mut self) {
        self.card.backend.destroy_buffer(self.buffer);
    }
}

/// Clears the acquired picture, copies it back and leaves it ready to be shown.
fn draw(card: &Card, cmd: CmdListHandle, image: ImageId, colour: [f32; 4], to: &Rc<Copied<'_>>) {
    let backend = &card.backend;
    card.must_be_copyable(image);
    assert!(to.idle(), "the card may still write the buffer");
    let desc = backend.image_desc(image);
    let (format, width, height) = (desc.format, desc.width as u32, desc.height);
    assert!(width <= LARGEST && height <= LARGEST, "{width}x{height}");
    to.drawn.set(Some((format, width, height)));
    let turn = |sync: [BarrierSync; 2], access: [BarrierAccess; 2], layout: [BarrierLayout; 2]| {
        let barrier = TextureBarrier {
            sync: sync.map(|s| s.0),
            access: access.map(|a| a.0),
            layout: layout.map(|l| l.0),
            image,
            sub: [0, 1, 0, 1, 0, 1],
            discard: layout[0] == BarrierLayout::UNDEFINED,
        };
        backend.cmd_barrier(cmd, &[], &[barrier], &[]);
    };
    turn(
        [BarrierSync::ALL, BarrierSync::RENDER_TARGET],
        [BarrierAccess::COMMON, BarrierAccess::RENDER_TARGET],
        [BarrierLayout::UNDEFINED, BarrierLayout::RENDER_TARGET],
    );
    let rtv = RtvDesc { format, dimension: 4, mip_slice: 0, first_array_slice: 0, array_size: 1, plane_slice: 0 };
    backend.cmd_clear_rtv(cmd, image, &rtv, colour, &[]);
    turn(
        [BarrierSync::RENDER_TARGET, BarrierSync::COPY],
        [BarrierAccess::RENDER_TARGET, BarrierAccess::COPY_SOURCE],
        [BarrierLayout::RENDER_TARGET, BarrierLayout::COPY_SOURCE],
    );
    let footprint = SubresourceFootprint { format, width, height, depth: 1, row_pitch: pitch(width) };
    let dst = TextureCopyLocation::PlacedFootprint { buffer: to.buffer, footprint: PlacedSubresourceFootprint { offset: 0, footprint } };
    let src = TextureCopyLocation::SubresourceIndex { image, subresource: 0 };
    backend.cmd_copy_texture_region_host(cmd, &dst, [0; 3], &src, None);
    then_the_host_reads(&**backend, cmd, to.buffer, u64::from(footprint.row_pitch * height));
    turn(
        [BarrierSync::COPY, BarrierSync::ALL],
        [BarrierAccess::COPY_SOURCE, BarrierAccess::COMMON],
        [BarrierLayout::COPY_SOURCE, BarrierLayout::DISPLAYED],
    );
}

/// One list that writes every picture named, bound to each before it is sent.
fn send<'a>(card: &Card, sc: SwapchainHandle, pictures: &[(u32, ImageId, [f32; 4], &Rc<Copied<'a>>)]) -> Sent<Vec<Rc<Copied<'a>>>> {
    let backend = &card.backend;
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
    for &(index, image, colour, copied) in pictures {
        draw(card, cmd, image, colour, copied);
        backend.swapchain_bind_writer(sc, index, cmd).expect("bind");
    }
    assert_eq!(backend.cmd_fault(cmd), None);
    backend.close_cmd_list(cmd).expect("close");
    let fence = backend.create_fence(0).expect("fence");
    let written = pictures.iter().map(|&(_, _, _, copied)| Rc::clone(copied)).collect();
    Sent::new(&**backend, "a list and the buffers it writes", cmd, fence, written)
}

fn both(test: impl Fn(Card)) {
    for on in [On::Images, On::Window] {
        test(Card::new(on));
    }
}

#[test]
#[ignore = "hardware: the 4090 through gpu-turn.sh, in a private Xvfb"]
fn pair_one_list_writes_two_pictures_shown_in_order() {
    both(|card| {
        let sc = card.swapchain(WISH);
        let (granted, holdable) = card.granted(sc);
        println!("GRANTED {:?} wished {WISH} granted {granted} holdable {holdable}", card.on);
        assert!(granted >= WISH && holdable >= 2);
        let [first, second] = [Copied::new(&card), Copied::new(&card)];
        // Often enough that every acquire semaphore is used again.
        for frame in 1..=24u64 {
            let (a, image_a) = card.acquire(sc);
            let (b, image_b) = card.acquire(sc);
            assert_ne!((a, image_a), (b, image_b));
            let timelines = card.entry(sc, |e| [a, b].map(|token| e.chains[(token & 0xFF) as usize].timeline));
            let sent = send(&card, sc, &[(a, image_a, RED, &first), (b, image_b, GREEN, &second)]);
            card.present(sc, a, frame);
            card.present(sc, b, frame);
            if card.on == On::Window {
                let shown = card.entry(sc, |e| {
                    let after = |i: usize| match e.acquire_pool[i].wait {
                        AcquireWait::After(timeline, _) => timeline,
                        other => panic!("{other:?}"),
                    };
                    let pool = e.acquire_pool.len();
                    [after(pool - 2), after(pool - 1)]
                });
                assert_eq!(shown, timelines, "frame {frame}: the generated picture goes first");
            }
            drop(sent.done(&*card.backend, || ()));
            first.expect(RED, "the first picture");
            second.expect(GREEN, "the second picture");
        }
        let unwritten = card.manager().core.lock_state().unwritten_presents;
        let (presents, last_id, held) =
            card.entry(sc, |e| (e.presents, e.last_present_id, e.chains.iter().filter(|c| c.held.is_some()).count()));
        println!("SHOWN {:?} presents {presents} last id {last_id} unwritten {unwritten}", card.on);
        assert_eq!((unwritten, held), (0, 0));
        if card.on == On::Window {
            let ids = card.manager().core.present_wait.is_some();
            assert_eq!((presents, last_id), (48, if ids { 48 } else { 0 }));
        }
        card.last_is_confirmed(sc);
        drop((first, second));
        card.finish();
    });
}

#[test]
#[ignore = "hardware: the 4090 through gpu-turn.sh, in a private Xvfb"]
fn pair_second_picture_is_shown_after_the_next_frame_was_sent() {
    both(|card| {
        let sc = card.swapchain(WISH);
        let copies: Vec<_> = (0..3).map(|_| Copied::new(&card)).collect();
        for frame in (1..=16u64).step_by(2) {
            let (a, image_a) = card.acquire(sc);
            let (b, image_b) = card.acquire(sc);
            let one = send(&card, sc, &[(a, image_a, RED, &copies[0])]);
            let two = send(&card, sc, &[(b, image_b, GREEN, &copies[1])]);
            card.present(sc, a, frame);
            let (next, image_next) = card.acquire(sc);
            assert!(next != b && image_next != image_b, "the held picture is nobody else's");
            let three = send(&card, sc, &[(next, image_next, RED, &copies[2])]);
            card.present(sc, b, frame);
            card.present(sc, next, frame + 1);
            [one, two, three].into_iter().for_each(|s| drop(s.done(&*card.backend, || ())));
            copies[0].expect(RED, "the first");
            copies[1].expect(GREEN, "the held one");
            copies[2].expect(RED, "the next frame's");
        }
        assert_eq!(card.manager().core.lock_state().unwritten_presents, 0);
        card.last_is_confirmed(sc);
        drop(copies);
        card.finish();
    });
}

#[test]
#[ignore = "hardware: the 4090 through gpu-turn.sh, in a private Xvfb"]
fn pair_the_wish_changes_while_running_and_a_resize_waits_for_held_pictures() {
    both(|card| {
        let sc = card.swapchain(0);
        card.has_the_pictures_of(sc, 0);
        let [copy, other] = [Copied::new(&card), Copied::new(&card)];
        let frame = |id: u64, to: usize| {
            let (a, image) = card.acquire(sc);
            let sent = send(&card, sc, &[(a, image, RED, [&copy, &other][to])]);
            card.present(sc, a, id);
            sent
        };
        for (step, wish) in [WISH, 0, WISH].into_iter().enumerate() {
            let flying = frame(step as u64 * 10 + 1, 0);
            card.backend.swapchain_wish_images(wish).expect("wish");
            let after = frame(step as u64 * 10 + 2, 1);
            drop(flying.done(&*card.backend, || ()));
            drop(after.done(&*card.backend, || ()));
            card.has_the_pictures_of(sc, wish);
        }
        let (a, image_a) = card.acquire(sc);
        let (b, _) = card.acquire(sc);
        let written = send(&card, sc, &[(a, image_a, RED, &copy)]);
        let resize = || card.resize(sc, SIDE * 2);
        assert!(resize().is_err(), "two pictures are held");
        card.present(sc, a, 98);
        card.present(sc, b, 99);
        resize().expect("resize");
        for old in [a, b] {
            assert!(card.backend.swapchain_present(sc, old, false, 100).is_err(), "a token of before the resize is refused");
        }
        drop(written.done(&*card.backend, || ()));
        copy.expect(RED, "written before the resize");
        let (last, image) = card.acquire(sc);
        let written = send(&card, sc, &[(last, image, GREEN, &other)]);
        card.present(sc, last, 101);
        drop(written.done(&*card.backend, || ()));
        other.expect(GREEN, "the first of the new size");
        card.last_is_confirmed(sc);
        card.acquire(sc);
        // One picture of the new swapchain is still held here: the shutdown takes it.
        drop((copy, other));
        card.finish();
    });
}

#[test]
#[ignore = "hardware: the 4090 through gpu-turn.sh, in a private Xvfb"]
fn pair_an_acquire_that_finds_none_answers_and_the_swapchain_recovers() {
    both(|card| {
        let sc = card.swapchain(WISH);
        let mut held = Vec::new();
        let (error, took) = loop {
            let started = Instant::now();
            match card.backend.swapchain_acquire_next(sc) {
                Ok((index, _)) => held.push(index),
                Err(e) => break (e, started.elapsed()),
            }
            assert!(held.len() <= 8, "more pictures than there are");
        };
        println!("NONE LEFT {:?} after {} held: {error}, {took:?}", card.on, held.len());
        assert!(took < Duration::from_millis(500), "the title waited {took:?}");
        for (at, token) in held.into_iter().enumerate() {
            card.present(sc, token, at as u64 + 1);
        }
        let copy = Copied::new(&card);
        let (index, image) = card.acquire(sc);
        println!("RECOVERED {:?} with picture {index}", card.on);
        let sent = send(&card, sc, &[(index, image, GREEN, &copy)]);
        card.present(sc, index, 20);
        drop(sent.done(&*card.backend, || ()));
        copy.expect(GREEN, "after the held ones were presented");
        // Never written: it goes back through the present's own transition.
        let (unwritten, _) = card.acquire(sc);
        card.present(sc, unwritten, 21);
        assert_eq!(card.entry(sc, |e| e.chains.iter().filter(|c| c.held.is_some()).count()), 0);
        card.last_is_confirmed(sc);
        drop(copy);
        card.finish();
    });
}

/// Frame generation off: one picture a frame, as 0.1.0 shows them.
#[test]
#[ignore = "hardware: the 4090 through gpu-turn.sh, in a private Xvfb"]
fn single_without_a_wish_through_resizes_and_out_of_date() {
    both(|card| {
        let sc = card.backend.create_swapchain(SIDE, SIDE, DxgiFormat::R8G8B8A8_UNORM, false).expect("swapchain");
        card.has_the_pictures_of(sc, 0);
        let copies = [Copied::new(&card), Copied::new(&card)];
        let mut id = 0;
        let mut frame = |colour: [f32; 4]| {
            id += 1;
            let copy = &copies[id as usize % 2];
            let (token, image) = card.acquire(sc);
            let sent = send(&card, sc, &[(token, image, colour, copy)]);
            let status = card.show(sc, token, id);
            drop(sent.done(&*card.backend, || ()));
            copy.expect(colour, "a single picture");
            status
        };
        let resize = |side: u32| card.resize(sc, side).expect("resize");
        for colour in [RED, GREEN, RED, GREEN, RED, GREEN, RED, GREEN] {
            assert_eq!(frame(colour), PresentStatus::Ok);
        }
        for side in [SIDE * 2, SIDE * 2, SIDE] {
            resize(side);
            for colour in [RED, GREEN, RED, GREEN] {
                assert_eq!(frame(colour), PresentStatus::Ok, "after a resize to {side}");
            }
        }
        card.all_were_taken();
        assert_eq!(card.out_of_date.get(), 0, "nobody touched the window yet");
        if card.on == On::Window {
            let mut exercised = false;
            for side in [SIDE * 3, SIDE] {
                resize_window(side);
                let raw = card.manager().raw_swapchain(sc);
                let mut asked = 0;
                for shown in 0..12 {
                    if frame(if shown % 2 == 0 { RED } else { GREEN }) == PresentStatus::OutOfDate {
                        asked += 1;
                        resize(side);
                    }
                }
                let rebuilt = card.manager().raw_swapchain(sc) != raw;
                println!("SHOWN window {side}: out of date at a present {asked} times, rebuilt {rebuilt}");
                exercised |= asked > 0 || rebuilt;
                assert!(asked <= 3, "a resize ends it");
                assert_ne!(frame(RED), PresentStatus::OutOfDate);
                let refused = card.out_of_date.get();
                assert_ne!(frame(GREEN), PresentStatus::OutOfDate);
                card.all_were_taken();
                assert_eq!(card.out_of_date.get(), refused, "the last one was taken");
            }
            if !exercised {
                println!("NOT EXERCISED: no present was out of date and no swapchain was rebuilt");
                panic!("not exercised: the window's size changed and nothing followed");
            }
        }
        card.has_the_pictures_of(sc, 0);
        assert_eq!(card.manager().core.lock_state().unwritten_presents, 0);
        assert_eq!(card.entry(sc, |e| e.chains.iter().filter(|c| c.held.is_some()).count()), 0);
        card.last_is_confirmed(sc);
        drop(copies);
        card.backend.destroy_swapchain(sc);
        card.finish();
    });
}

#[test]
#[ignore = "hardware: the 4090 through gpu-turn.sh, in a private Xvfb"]
fn pair_a_stale_token_is_refused_after_its_index_was_acquired_again() {
    both(|card| {
        let sc = card.swapchain(WISH);
        let copy = Copied::new(&card);
        let list = card.backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
        let (first, _) = card.acquire(sc);
        card.present(sc, first, 1);
        let again = (2..50u64).find_map(|id| {
            let (token, image) = card.acquire(sc);
            if token & 0xFF == first & 0xFF {
                return Some((token, image, id));
            }
            card.present(sc, token, id);
            None
        });
        let (token, image, id) = again.expect("the index comes back");
        assert_ne!(token, first);
        assert!(card.backend.swapchain_present(sc, first, false, id).is_err(), "a stale present is refused");
        assert!(card.backend.swapchain_bind_writer(sc, first, list).is_err(), "a stale writer too");
        let sent = send(&card, sc, &[(token, image, GREEN, &copy)]);
        card.present(sc, token, id);
        drop(sent.done(&*card.backend, || ()));
        copy.expect(GREEN, "the new holder's picture");
        println!("SHOWN {:?} index {} again after {} presents, the stale token was refused", card.on, first & 0xFF, id - 1);
        card.last_is_confirmed(sc);
        card.backend.destroy_cmd_list(list);
        drop(copy);
        card.finish();
    });
}

/// As the game shows a frame with frame generation on: the real picture is held, and the next frame's pictures are acquired meanwhile.
#[test]
#[ignore = "hardware: the 4090 through gpu-turn.sh, in a private Xvfb"]
fn pair_the_real_picture_is_held_while_the_next_ones_are_acquired() {
    use vesuvite_gpu_abi::Shows;
    const FRAMES: u64 = 40;
    let pace = Duration::from_millis(30);
    both(|card| {
        let sc = card.swapchain(WISH);
        let copies = [Copied::new(&card), Copied::new(&card)];
        let shown = |token: u32, frame: u64, shows: Shows| {
            let status = card.backend.swapchain_present_counted(sc, token, frame, shows).expect("present");
            assert_eq!(status, PresentStatus::Ok);
            card.counted.set(card.counted.get() + u64::from(card.on == On::Window));
        };
        let mut longest = Duration::ZERO;
        let mut acquire = || {
            let asked = Instant::now();
            let got = [card.acquire(sc), card.acquire(sc)];
            longest = longest.max(asked.elapsed());
            got
        };
        let mut pair = acquire();
        let start = Instant::now();
        for frame in 1..=FRAMES {
            let [(a, image_a), (b, image_b)] = pair;
            let sent = send(&card, sc, &[(a, image_a, RED, &copies[0]), (b, image_b, GREEN, &copies[1])]);
            shown(a, frame, Shows::Generated);
            shown(b, frame, Shows::Real);
            if frame < FRAMES {
                pair = acquire();
            }
            drop(sent.done(&*card.backend, || ()));
            copies[0].expect(RED, "the generated one");
            copies[1].expect(GREEN, "the real one");
            if frame < FRAMES {
                std::thread::sleep((pace * frame as u32).saturating_sub(start.elapsed()));
            }
        }
        // The last real picture is held here.
        card.resize(sc, SIDE * 2).expect("resize");
        assert_eq!(card.manager().core.lock_state().unwritten_presents, 0);
        if card.on == On::Window {
            let answers = card.backend.swapchain_answers();
            assert_eq!([answers.generated, answers.real, answers.generated_refused, answers.real_refused], [FRAMES, FRAMES, 0, 0]);
            let queue = card.entry(sc, |e| e.present_queue);
            assert!(queue == QueueKind::Compute || card.software(), "a card has a second queue");
            let (pacing, _) = card.backend.swapchain_pacing().expect("a present thread");
            println!("SHOWN on the queue {queue:?}, the longest two acquires {longest:?}, {pacing:?}");
            println!("SHOWN could be seen {:?}, confirmed {:?}", pacing.ready.map(|g| g.told_ms()), pacing.confirmed.map(|g| g.told_ms()));
            assert_eq!(pacing.on_time + pacing.early + pacing.unpaced.iter().sum::<u64>(), FRAMES, "each real picture has one reason");
            assert!(pacing.on_time > 0, "none was held for its time");
        }
        // The driver can be asked about a present only while its swapchain lives: the resize took the one of the forty frames away.
        let (last, image) = card.acquire(sc);
        let sent = send(&card, sc, &[(last, image, RED, &copies[0])]);
        card.present(sc, last, FRAMES + 1);
        drop(sent.done(&*card.backend, || ()));
        copies[0].expect(RED, "the last one");
        card.last_is_confirmed(sc);
        drop(copies);
        card.finish();
    });
}
