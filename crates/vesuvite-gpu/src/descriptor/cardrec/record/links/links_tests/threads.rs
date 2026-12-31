//! Writers, a drain, releases and submissions at once.

use std::sync::atomic::AtomicU32;

use vesuvite_gpu_abi::view_record::{Content, unpack};

use super::*;
use crate::descriptor::cardrec::record::Shows;
use crate::descriptor::cardrec::slots::slots_tests::Defer;
use crate::descriptor::cardrec::test_rig::PLACES;
use crate::descriptor::{key_for, view_of_key};

const AT: u64 = 0x5_C000_0000;
/// Of each kind of source: streamed textures, mip handles, title objects by pointer, memory where objects come and go.
const EACH: u32 = 3;
/// Images of one source.
const VERSIONS: u32 = 1 << 20;

pub(super) fn random(seed: u32) -> impl FnMut(u32) -> u32 {
    let mut state = 0x9E37_79B9_7F4A_7C15 ^ u64::from(seed + 1);
    move |below| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % u64::from(below)) as u32
    }
}

/// The record at `handle` in one load of 32 bytes, as the title's table fills take it. In two halves a write between them gives the number of one view and the key of another.
pub(super) fn loaded_whole(handle: u64) -> [u32; 8] {
    assert!(std::is_x86_feature_detected!("avx"));
    let mut record = [0u32; 8];
    // SAFETY: AVX is there, and the handle is an aligned record.
    unsafe { std::arch::asm!("vmovdqa ymm0, [{}]", "vmovdqu [{}], ymm0", in(reg) handle, in(reg) record.as_mut_ptr(), out("ymm0") _, options(nostack)) };
    record
}

/// The heap of a recording context, which no shader sees and which its own thread ends.
struct Context {
    memory: &'static mut [[u128; 2]],
    start: u64,
}

impl Context {
    const VIEWS: u32 = PLACES;

    fn new(rig: &Rig) -> Self {
        let memory = Box::leak(vec![[0u128; 2]; Self::VIEWS as usize + 1].into_boxed_slice());
        let start = (memory.as_ptr() as u64).next_multiple_of(32);
        rig.all.cpu_heap_made(start, Self::VIEWS);
        Self { memory, start }
    }

    fn at(&self, n: u32) -> u64 {
        self.start + 32 * u64::from(n)
    }

    fn ends_and_begins(&mut self, rig: &Rig) {
        rig.all.cpu_heap_ended(self.start, Self::VIEWS);
        self.memory.fill([u128::MAX; 2]);
        std::thread::yield_now();
        assert!(self.memory.iter().all(|record| *record == [u128::MAX; 2]), "a write into the memory of a heap that ended");
        self.memory.fill([0; 2]);
        rig.all.cpu_heap_made(self.start, Self::VIEWS);
    }
}

struct World {
    rig: Rig,
    /// By source.
    views: Vec<View>,
    refills: Vec<TestRefill>,
    objects: Vec<usize>,
    versions: Vec<AtomicU32>,
    filled: AtomicU32,
    /// By source, whether a texture of its own was sent and noted: a view before that keeps what its place showed, as one texture that moved.
    sent: Vec<AtomicBool>,
}

impl World {
    fn new() -> Self {
        let mut views = Vec::new();
        let mut refills = Vec::new();
        for n in 0..2 * EACH {
            let address = if n < EACH { AT + (u64::from(n) << 20) } else { HANDLE | 0x0001_0000_0900 | u64::from(n) };
            let (refill, view) = TestRefill::unsent(address, 0x5_CFF0_0000 + 32 * u64::from(n), id(n * VERSIONS + 1));
            views.push(view);
            refills.push(refill);
        }
        let objects: Vec<usize> = (0..EACH).map(|n| test_texture_at(AT + (u64::from(16 + n) << 20), &flat(28, UNORDERED)) as usize).collect();
        views.extend(objects.iter().map(|&object| View::Unordered(object, 0, None)));
        views.extend((0..EACH).map(|n| writes(Self::target(n), flat(42, UNORDERED))));
        let versions = views.iter().map(|_| AtomicU32::new(2)).collect();
        let sent = (0..views.len()).map(|source| AtomicBool::new(source >= refills.len())).collect();
        Self { rig: Rig::with(1 << 14).installed(), views, refills, objects, versions, filled: AtomicU32::new(0), sent }
    }

    fn target(n: u32) -> u64 {
        AT + (u64::from(32 + n) << 20)
    }

    fn next_image(&self, source: u32) -> u32 {
        source * VERSIONS + self.versions[source as usize].fetch_add(1, SeqCst)
    }

    /// A list that fills a table from a few places, and ends later: until then every slot shows what it showed, of the view's own source.
    fn list(&self, mut random: impl FnMut(u32) -> u32) {
        let list = self.rig.lists.begin();
        let mut table = Vec::new();
        for _ in 0..4 {
            let place = random(PLACES);
            let Ok((Content::Numbered { number, .. }, key)) = unpack(loaded_whole(self.rig.handle(place))) else { continue };
            let source = self.views.iter().position(|view| view_of_key(key).as_ref() == Some(view)).expect("a view of ours");
            // Before the work-off, which then has the note.
            let sent = self.sent[source].load(SeqCst);
            if self.rig.all.notes.waiting() != 0 {
                self.rig.all.work_off();
            }
            let slot = self.rig.all.test_word(Number(number)) & SLOT_MASK;
            if slot == NULL_SLOT {
                continue;
            }
            let shown = self.rig.card.at(slot);
            let Some(InSlot::Image(ShownId::Image(image))) = &shown else { panic!("slot {slot} of {number} shows {shown:?}") };
            let of = (0..self.views.len() as u32).find(|&s| self.is_of(*image, s));
            let kept = !sent && of.is_some_and(|of| (of as usize) < self.refills.len());
            assert!(of == Some(source as u32) || kept, "{of:?} for {source}: place {place}, number {number}, slot {slot}, whose number is of {:?}", self.rig.all.test_view(Number(number)).and_then(|of| self.views.iter().position(|view| *view == of)));
            table.push((slot, shown));
            self.filled.fetch_add(1, SeqCst);
        }
        if random(4) == 0 {
            std::thread::yield_now();
        }
        for (slot, shown) in table {
            assert_eq!(self.rig.card.at(slot), shown, "slot {slot} was given out under a list that has it");
        }
        let _ = self.rig.lists.end(list);
    }

    fn is_of(&self, image: ImageId, source: u32) -> bool {
        (1..self.versions[source as usize].load(SeqCst)).rev().any(|version| id(source * VERSIONS + version) == image)
    }

    fn writer(&self, seed: u32, steps: u32) {
        let mut below = random(seed);
        let mut context = Context::new(&self.rig);
        for _ in 0..steps {
            let (place, other) = (below(PLACES), below(PLACES));
            match below(20) {
                16 | 17 => {
                    let view = &self.views[below(self.views.len() as u32) as usize];
                    self.rig.all.view(context.at(other), view, Shows::Image, key_for(view), |store| store());
                }
                18 => self.rig.all.copy(context.at(other), self.rig.handle(place)),
                19 if below(8) == 0 => context.ends_and_begins(&self.rig),
                0..=4 => self.rig.write(place, &self.views[below(self.views.len() as u32) as usize]),
                5 => self.rig.write(place, &View::Constant(0x2100_0000 + 256 * u64::from(other), 256)),
                6..=8 => self.rig.copy(place, other),
                9 => self.rig.free(place),
                10 | 11 => self.rig.give_back(place),
                _ => self.list(&mut below),
            }
        }
        self.rig.all.cpu_heap_ended(context.start, Context::VIEWS);
    }

    /// Every hold is checked whole here, which takes longer than a change: so many keys may wait, and no more.
    fn wait_for_work_offs(&self, running: &AtomicU32) {
        while self.rig.all.notes.waiting() > 32 && running.load(SeqCst) != 0 {
            std::thread::yield_now();
        }
    }

    /// The drain sends copies and exchanges handles, and the title's objects get their images.
    fn drain(&self, step: u32) {
        let mut below = random(1000 + step);
        let n = below(3 * EACH);
        match n / EACH {
            0 => self.refills[n as usize].placed_again(id(self.next_image(n))),
            1 => self.refills[n as usize].next(id(self.next_image(n)))(),
            _ => test_show(self.objects[(n - 2 * EACH) as usize] as This, image(self.next_image(n))),
        }
        self.sent[n as usize].store(true, SeqCst);
    }

    /// Streamed memory goes and comes back unsent; an object at an address goes and another comes.
    fn release(&self, step: u32, targets: &mut [Option<usize>]) {
        let mut below = random(2000 + step);
        let n = below(EACH);
        if below(2) == 0 {
            crate::texevents::unmapped((AT + (u64::from(n) << 20)) as usize, 1 << 16);
            return;
        }
        match targets[n as usize].take() {
            Some(target) => test_release(target as This),
            None => {
                let target = test_texture_at(Self::target(n), &flat(42, UNORDERED));
                if below(4) != 0 {
                    test_show(target, image(self.next_image(3 * EACH + n)));
                }
                targets[n as usize] = Some(target as usize);
            }
        }
    }
}

#[test]
fn writers_a_drain_releases_and_submissions_at_once_lose_no_view() {
    if !alone(module_path!(), "writers_a_drain_releases_and_submissions_at_once_lose_no_view") {
        return;
    }
    let world = &World::new();
    let rig = &world.rig;
    let running = &AtomicU32::new(4);
    std::thread::scope(|scope| {
        for seed in 0..4 {
            scope.spawn(move || {
                let _done = Defer(|| {
                    running.fetch_sub(1, SeqCst);
                });
                world.writer(seed, 1500);
            });
        }
        scope.spawn(move || {
            let mut step = 0;
            while running.load(SeqCst) != 0 {
                step += 1;
                world.drain(step);
                world.wait_for_work_offs(running);
            }
        });
        scope.spawn(move || {
            let (mut step, mut targets) = (0, [None; EACH as usize]);
            while running.load(SeqCst) != 0 {
                step += 1;
                world.release(step, &mut targets);
                world.wait_for_work_offs(running);
            }
        });
        while running.load(SeqCst) != 0 {
            crate::frame::begin_for_test();
            rig.submit();
            rig.all.work_off();
        }
    });
    assert!(world.filled.load(SeqCst) > 100, "tables were filled");
    rig.all.work_off();
    let (lost, looked) = rig.all.test_lost();
    assert!(lost.is_empty() && looked > 0, "lost {lost:?} of {looked}");
    let sent = collected(rig);
    for place in 0..PLACES {
        if let Ok((Content::Numbered { slot, .. }, key)) = unpack(rig.words(place)) {
            assert!(world.views.iter().any(|view| key_for(view) == key));
            assert!(sent.contains(&(place, slot)), "place {place} is marked with the slot it ended with");
        }
    }
    rig.settle();
    rig.all_given_back();
    assert_eq!(crate::descriptor::cardrec::slots::full().get(), 0);
}
