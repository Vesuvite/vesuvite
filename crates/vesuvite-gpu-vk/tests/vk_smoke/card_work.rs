//! The backend tells a list's watch of each command, and the timestamps the watch asks for stand around the real one.

use std::sync::Mutex;

use vesuvite_gpu_abi::{BarrierAsk, CardWork, CardWorkWatch, CopyEnd, ImageId, QueryPoolHandle};

use super::multipass_barriers::{CS_P1, CS_P2, card_buffer, compute_pso, dispatch_cs, rt_discard_barrier, uav_to_srv};
use super::*;

const SIDE: u32 = 4096;
const SLOTS: u32 = 64;

/// Asks for a timestamp ahead of everything it is told of.
struct Told {
    pool: QueryPoolHandle,
    work: Mutex<Vec<CardWork>>,
}

impl CardWorkWatch for Told {
    fn begins(&self, work: CardWork) -> Option<(QueryPoolHandle, u32)> {
        let mut told = self.work.lock().unwrap();
        told.push(work);
        Some((self.pool, told.len() as u32 - 1))
    }

    fn ends(&self) -> Option<(QueryPoolHandle, u32)> {
        Some((self.pool, self.work.lock().unwrap().len() as u32))
    }
}

/// What `record` recorded, each with the ticks from its timestamp to the next one.
fn rows(backend: &VulkanBackend, record: impl FnOnce(CmdListHandle)) -> Vec<(CardWork, u64)> {
    let pool = backend.create_host_read_timestamps(SLOTS).expect("timestamps");
    let told = Arc::new(Told { pool, work: Mutex::default() });
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
    assert!(backend.cmd_watch_work(cmd, Arc::clone(&told) as Arc<dyn CardWorkWatch>));
    record(cmd);
    assert_eq!(backend.cmd_fault(cmd), None);
    // The fence outlives the read, which asks it whether the submit is done.
    let fence = backend.create_fence(0).expect("fence");
    backend.close_cmd_list(cmd).expect("close");
    backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)]).expect("submit");
    assert!(backend.fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS).expect("wait"));
    assert_eq!(Arc::strong_count(&told), 1, "a closed list lets go of its watch");
    let work = std::mem::take(&mut *told.work.lock().unwrap());
    let mut stamps = vec![0u64; work.len() + 1];
    assert!(backend.read_timestamps(pool, 0, &mut stamps), "every timestamp was written");
    backend.destroy_fence(fence);
    assert!(stamps.iter().all(|&t| t != 0) && stamps.is_sorted(), "{stamps:?}");
    work.into_iter().zip(stamps.windows(2).map(|t| t[1] - t[0])).collect()
}

fn big_target(backend: &VulkanBackend) -> ImageId {
    let desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        width: u64::from(SIDE),
        height: SIDE,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R32G32B32A32_FLOAT,
        sample_desc: SampleDesc::default(),
        flags: FLAG_ALLOW_RENDER_TARGET,
        ..ResourceDesc::default()
    };
    // Only a placed image still changes its layout, when it takes its memory over: an image of its own stays in GENERAL.
    let (bytes, _) = backend.resource_allocation_info(&desc);
    let heap = backend.create_heap(MemoryKind::Card, MemoryPool::Textures, bytes, true).expect("heap");
    backend.create_placed_image(heap, 0, &desc, BarrierLayout::UNDEFINED.0, &[], None).expect("target")
}

#[test]
fn vk_a_barrier_between_two_dispatches_is_a_row_of_its_own() {
    let Some(backend) = records::shared() else { return };
    let first = compute_pso(backend, CS_P1, 0x31, "card_work_p1");
    let second = compute_pso(backend, CS_P2, 0x32, "card_work_p2");
    let (a, b) = (card_buffer(backend, 4 * 4096), card_buffer(backend, 4 * 4096));
    let va = |b| backend.buffer_gpu_address(b);
    let told = rows(backend, |cmd| {
        dispatch_cs(backend, cmd, first, [va(a), 0], &[]);
        backend.cmd_dispatch(cmd, 64, 1, 1);
        backend.cmd_barrier(cmd, &[], &[], &[uav_to_srv(a)]);
        dispatch_cs(backend, cmd, second, [va(a), va(b)], &[]);
        backend.cmd_dispatch(cmd, 64, 1, 1);
        backend.cmd_barrier(cmd, &[], &[], &[uav_to_srv(b)]);
    });
    let kinds: Vec<CardWork> = told.iter().map(|&(work, _)| work).collect();
    let [CardWork::Dispatch, CardWork::Barrier(between), CardWork::Dispatch, CardWork::Barrier(last)] = kinds[..] else {
        panic!("{kinds:?}");
    };
    assert_eq!((between.layouts, between.image), (0, None));
    assert_eq!(last.layouts, 0, "a barrier held back to the list's end is told of ahead of the closing timestamp");
}

#[test]
fn vk_a_large_clear_and_its_layout_change_are_not_in_the_shaders_row() {
    let Some(backend) = records::shared() else { return };
    let shader = compute_pso(backend, CS_P1, 0x33, "card_work_clear");
    let (buffer, target) = (card_buffer(backend, 4 * 4096), big_target(backend));
    let rtv = RtvDesc { format: DxgiFormat::R32G32B32A32_FLOAT, dimension: 4, mip_slice: 0, first_array_slice: 0, array_size: 1, plane_slice: 0 };
    // A clear by rectangles writes every pixel; a whole one may only write the target's metadata.
    let half = SIDE as i32 / 2;
    let halves = [Rect { left: 0, top: 0, right: half, bottom: SIDE as i32 }, Rect { left: half, top: 0, right: SIDE as i32, bottom: SIDE as i32 }];
    let told = rows(backend, |cmd| {
        dispatch_cs(backend, cmd, shader, [backend.buffer_gpu_address(buffer), 0], &[]);
        backend.cmd_dispatch(cmd, 1, 1, 1);
        backend.cmd_barrier(cmd, &[], &[rt_discard_barrier(target)], &[]);
        backend.cmd_clear_rtv(cmd, target, &rtv, [0.1, 0.2, 0.3, 0.4], &halves);
        dispatch_cs(backend, cmd, shader, [backend.buffer_gpu_address(buffer), 0], &[]);
        backend.cmd_dispatch(cmd, 1, 1, 1);
    });
    let kinds: Vec<CardWork> = told.iter().map(|&(work, _)| work).collect();
    let [CardWork::Dispatch, CardWork::Barrier(layout), CardWork::ClearColor(cleared), CardWork::Dispatch] = kinds[..] else {
        panic!("{kinds:?}");
    };
    assert_eq!((cleared.width, cleared.height, cleared.format), (SIDE, SIDE, "R32G32B32A32_SFLOAT"));
    assert_eq!((layout.layouts, layout.image, layout.all_commands), (1, Some(cleared), true), "taking memory over waits for all commands");
    let ticks: Vec<u64> = told.iter().map(|&(_, t)| t).collect();
    eprintln!("ticks of dispatch, layout change, clear, dispatch: {ticks:?}");
    assert!(ticks[2] > ticks[0], "256 MiB of clear outlast one group ahead of it: {ticks:?}");
}

/// Everything a watch hears, in order.
#[derive(Debug, PartialEq)]
enum Heard {
    Asked(BarrierAsk),
    Copies(CopyEnd, CopyEnd),
    Work(CardWork),
}

#[derive(Default)]
struct Listens(Mutex<Vec<Heard>>);

impl CardWorkWatch for Listens {
    fn begins(&self, work: CardWork) -> Option<(QueryPoolHandle, u32)> {
        self.0.lock().unwrap().push(Heard::Work(work));
        None
    }

    fn asked(&self, ask: BarrierAsk) {
        self.0.lock().unwrap().push(Heard::Asked(ask));
    }

    fn copies(&self, to: CopyEnd, from: CopyEnd) {
        self.0.lock().unwrap().push(Heard::Copies(to, from));
    }

    fn ends(&self) -> Option<(QueryPoolHandle, u32)> {
        None
    }
}

#[test]
fn vk_a_watch_hears_who_asked_for_each_barrier_and_what_each_copy_moves() {
    let Some(backend) = records::shared() else { return };
    let shader = compute_pso(backend, CS_P1, 0x35, "card_work_asks");
    let (a, b) = (card_buffer(backend, 4 * 4096), card_buffer(backend, 4 * 4096));
    let told = Arc::new(Listens::default());
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
    assert!(backend.cmd_watch_work(cmd, Arc::clone(&told) as Arc<dyn CardWorkWatch>));
    dispatch_cs(backend, cmd, shader, [backend.buffer_gpu_address(a), 0], &[]);
    backend.cmd_dispatch(cmd, 64, 1, 1);
    // Two asks, which one command answers.
    backend.cmd_barrier(cmd, &[], &[], &[uav_to_srv(a)]);
    let all = GlobalBarrier { sync: [BarrierSync::ALL.0; 2], access: [BarrierAccess::COMMON.0; 2] };
    backend.cmd_barrier(cmd, &[all], &[], &[]);
    backend.cmd_copy_buffer_regions(cmd, b, a, &[CopyBufferRegion { dst_offset: 256, src_offset: 0, size: 64 }, CopyBufferRegion { dst_offset: 0, src_offset: 512, size: 128 }]);
    // The backend's own barrier stands behind this write.
    backend.cmd_write_buffer_immediate(cmd, b, 0, 7, true);
    assert_eq!(backend.cmd_fault(cmd), None);
    let fence = backend.create_fence(0).expect("fence");
    backend.close_cmd_list(cmd).expect("close");
    backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)]).expect("submit");
    assert!(backend.fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS).expect("wait"));
    backend.destroy_fence(fence);
    let heard = std::mem::take(&mut *told.0.lock().unwrap());
    let end = |buffer, at, bytes| CopyEnd::Buffer { buffer, at, bytes };
    let ask = |all_commands| Heard::Asked(BarrierAsk { own: None, all_commands });
    let merged = heard.iter().position(|h| matches!(h, Heard::Work(CardWork::Barrier(_)))).expect("a barrier command");
    assert_eq!(heard[..merged], [Heard::Work(CardWork::Dispatch), ask(false), ask(true)], "each ask ahead of the one command");
    assert_eq!(
        heard[merged + 1..merged + 4],
        [
            Heard::Copies(end(b, 256, 64), end(a, 0, 64)),
            Heard::Copies(end(b, 0, 128), end(a, 512, 128)),
            Heard::Work(CardWork::CopyBuffer { bytes: 192 }),
        ]
    );
    let own: Vec<_> = heard[merged + 4..].iter().filter_map(|h| if let Heard::Asked(ask) = h { ask.own } else { None }).collect();
    assert!(!own.is_empty() && own.iter().all(|place| *place == "WriteImmediate"), "{heard:?}");
    let barriers = heard.iter().filter(|h| matches!(h, Heard::Work(CardWork::Barrier(_)))).count();
    assert!(barriers >= 2, "{heard:?}");
}

/// Run by hand: what being told and stamped costs a list of small dispatches with a barrier behind each.
#[test]
#[ignore = "a measurement, not a check"]
fn vk_measure_the_cost_of_a_watched_list() {
    const PAIRS: u32 = 1500;
    let Some(backend) = records::shared() else { return };
    let shader = compute_pso(backend, CS_P1, 0x34, "card_work_cost");
    let buffer = card_buffer(backend, 4 * 4096);
    let fence = backend.create_fence(0).expect("fence");
    let mut best = [[u128::MAX; 2]; 2];
    let mut step = u32::MAX;
    for round in 0..20u64 {
        for (watched, best) in best.iter_mut().enumerate() {
            let pool = backend.create_host_read_timestamps(2 * PAIRS + 2).expect("timestamps");
            let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
            if watched == 1 {
                assert!(backend.cmd_watch_work(cmd, Arc::new(Told { pool, work: Mutex::default() })));
            }
            dispatch_cs(backend, cmd, shader, [backend.buffer_gpu_address(buffer), 0], &[]);
            let start = std::time::Instant::now();
            for _ in 0..PAIRS {
                backend.cmd_dispatch(cmd, 1, 1, 1);
                backend.cmd_barrier(cmd, &[], &[], &[uav_to_srv(buffer)]);
            }
            best[0] = best[0].min(start.elapsed().as_nanos());
            backend.close_cmd_list(cmd).expect("close");
            let start = std::time::Instant::now();
            let value = round * 2 + watched as u64 + 1;
            backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, value)]).expect("submit");
            assert!(backend.fence_wait_cpu(fence, value, FENCE_TIMEOUT_NS).expect("wait"));
            best[1] = best[1].min(start.elapsed().as_nanos());
            if watched == 1 {
                let mut at = vec![0u64; 2 * PAIRS as usize + 1];
                assert!(backend.read_timestamps(pool, 0, &mut at));
                step = at.iter().fold(step, |step, &t| step.min(t.trailing_zeros()));
            }
        }
    }
    let stamps = f64::from(2 * PAIRS);
    let [[cpu, card], [cpu_told, card_told]] = best.map(|b| b.map(|ns| ns as f64));
    eprintln!("per timestamp: {:.0} ns to record, {:.0} ns more on the card; all are multiples of {} ticks", (cpu_told - cpu) / stamps, (card_told - card) / stamps, 1u64 << step.min(63));
}
