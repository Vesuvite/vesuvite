//! What the title's view calls and the two points of a submission cost with final records, on the real card's set. A measurement, for `gpu-turn.sh time`.

use std::sync::Barrier;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Release, SeqCst}};
use std::time::Instant;

use super::view_records::view_records_tests::{null_view, title_view_heap};
use crate::descriptor::cardrec::{before_lists, collect};
use crate::descriptor::{create_cbv, create_heap, create_placed_srv, create_placed_uav, heap};
use crate::object::{This, guid};

/// Views in a recording context of the title's.
const VIEWS: u32 = 3128;
/// A frame of the street, 24 December: constants, raw and structured views, submissions, copies into persistent tables.
const STREET: [u32; 3] = [6248, 6028, 8559];
const NAMES: [&str; 3] = ["constants", "raw", "structured"];
const SUBMISSIONS: u32 = 9;
const COPIES: u32 = 3824;
/// Calls between two looks at the clock.
const BLOCK: u32 = 64;
const FRAMES: u32 = 150;
/// Of these the first ones are not counted.
const WARM: u32 = 30;

/// Bytes of the graphics heap one thread's views walk through, 256 at a step.
const ROOM: u64 = 8 << 20;

fn context() -> u64 {
    // Kind, count, flags and nodes, and no memory of its own behind them.
    let desc = [0u32, VIEWS, 0, 1, 0, 0, 0, 0];
    let iid = guid(0x8efb471d, 0x616c, 0x4f49, [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51]);
    let mut out: This = std::ptr::null();
    assert_eq!(create_heap(std::ptr::null(), desc.as_ptr().cast(), &raw const iid, &raw mut out), 0);
    heap(out).handle(0).expect("a first place")
}

/// The `n`-th view of a kind, of memory at `at`, written at `handle`.
fn write(kind: usize, at: u64, handle: u64) {
    let null: This = std::ptr::null();
    if kind == 0 {
        return create_cbv(null, &[at as u32, (at >> 32) as u32, 256, 0], handle);
    }
    let mut resource = [0u32; 14];
    (resource[0], resource[4]) = (1, 0x1_0000);
    let mut desc = [0u32; 16];
    let unordered = kind == 2 && handle & 32 != 0;
    let words = match (kind, unordered) {
        (1, _) => [39, 1, 0x1688, 0, 0, 0, 64, 0, 1, 0],
        (_, false) => [0, 1, 0x1688, 0, 0, 0, 5, 48, 0, 0],
        (_, true) => [0, 1, 0, 0, 5, 48, 0, 0, 0, 0],
    };
    desc[..10].copy_from_slice(&words);
    (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
    if unordered { create_placed_uav(null, &resource, &desc, handle) } else { create_placed_srv(null, &resource, &desc, handle) }
}

fn load() -> String {
    std::fs::read_to_string("/proc/loadavg").unwrap_or_default().split(' ').next().unwrap_or("?").to_owned()
}

/// `-- --ignored --exact host::linux::view_cost_tests::what_views_and_points_cost --nocapture`, with vesuvite-gpu and vesuvite-gpu-vk optimised.
#[test]
#[ignore = "a time, and needs the card"]
fn what_views_and_points_cost() {
    let backend = vesuvite_gpu_vk::VulkanBackend::new_for_title(vesuvite_gpu_vk::instance::WindowSurfaceDesc::Headless).expect("a Vulkan device");
    crate::backend::install_backend(Box::new(backend));
    let persistent = title_view_heap(1 << 16) + 32 * 40_000;
    let submission = AtomicU64::new(0);
    for threads in [1u32, 8] {
        let load_before = load();
        let (start, end) = (Barrier::new(threads as usize + 1), Barrier::new(threads as usize + 1));
        let written = AtomicU32::new(0);
        let (nanos, closing) = ([const { AtomicU64::new(0) }; 3], AtomicU64::new(0));
        let mut points = [Vec::new(), Vec::new()];
        std::thread::scope(|scope| {
            for thread in 0..threads {
                let (start, end, written, nanos, closing) = (&start, &end, &written, &nanos, &closing);
                scope.spawn(move || {
                    let context = context();
                    let room = vesuvite_gpu_abi::graphics_heap::FED.at + 0x100_0000 + ROOM * u64::from(thread);
                    let mut calls = 0u64;
                    for frame in 0..FRAMES {
                        start.wait();
                        let mut left = STREET.map(|all| all / threads);
                        while left.iter().any(|&n| n != 0) {
                            for (kind, left) in left.iter_mut().enumerate() {
                                let now = BLOCK.min(*left);
                                let began = Instant::now();
                                for _ in 0..now {
                                    calls += 1;
                                    write(kind, room + calls * 256 % ROOM, context + 32 * (calls * 7 % u64::from(VIEWS)));
                                }
                                if frame >= WARM {
                                    nanos[kind].fetch_add(began.elapsed().as_nanos() as u64, SeqCst);
                                }
                                *left -= now;
                                written.fetch_add(now, Release);
                            }
                            let began = Instant::now();
                            crate::descriptor::cardrec::list_closed();
                            if frame >= WARM {
                                closing.fetch_add(began.elapsed().as_nanos() as u64, SeqCst);
                            }
                        }
                        end.wait();
                    }
                });
            }
            let all = STREET.iter().map(|all| all / threads * threads).sum::<u32>();
            for frame in 0..FRAMES {
                written.store(0, SeqCst);
                start.wait();
                let mut took = [0; 2];
                for n in 1..=SUBMISSIONS {
                    while written.load(Acquire) < all / SUBMISSIONS * n {
                        std::hint::spin_loop();
                    }
                    for k in 0..COPIES / SUBMISSIONS {
                        let place = u64::from(n * COPIES / SUBMISSIONS + k);
                        crate::descriptor::write_mip_view(persistent + 32 * place, null_view(frame << 16 | k));
                    }
                    let number = submission.fetch_add(1, SeqCst) + 1;
                    let began = Instant::now();
                    let mut patches = collect(number);
                    took[0] += began.elapsed().as_nanos() as u64;
                    let began = Instant::now();
                    before_lists(&mut patches);
                    took[1] += began.elapsed().as_nanos() as u64;
                    drop(patches.sent());
                }
                end.wait();
                if frame >= WARM {
                    points.iter_mut().zip(took).for_each(|(all, took)| all.push(took));
                }
            }
        });
        let frames = u64::from(FRAMES - WARM);
        for ((name, all), nanos) in NAMES.iter().zip(STREET).zip(&nanos) {
            println!("{threads} threads, {name}: {} ns a call", nanos.load(SeqCst) / (frames * u64::from(all / threads * threads)));
        }
        println!("{threads} threads, ends of lists: {:.1} us a frame", closing.load(SeqCst) as f64 / frames as f64 / 1000.0);
        for (name, took) in ["point 1", "point 2"].iter().zip(&mut points) {
            took.sort_unstable();
            println!("{threads} threads, {name}: {:.1} us a frame in the middle, best {:.1}", took[took.len() / 2] as f64 / 1000.0, took[0] as f64 / 1000.0);
        }
        println!("{threads} threads, load {load_before} before, {} after", load());
    }
    crate::descriptor::cardrec::report::report_end();
}
