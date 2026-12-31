//! A frame-shaped CPU load for comparing thread placements on a two-CCD host: `placement_load [policies] [seconds] [shared writes per unit] [steps per unit]`.
//!
//! The default steps give a recorder about 23 ms a frame in a `gpu-test` build on a 7900X (several times as many are needed in `--release`). The thread mix is `cpu-gap.veprof`'s last 11 s, scaled to a 40 ms frame. It says nothing about the title's own data sharing or waits.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Barrier, Condvar, Mutex};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Group {
    Recorder,
    Submit,
    Job,
    Audio,
    Ours,
    Background,
}

/// (group, threads, units of about 0.1 ms CPU per frame, whether the frame waits for them)
const MIX: [(Group, usize, u64, bool); 7] = [
    (Group::Recorder, 8, 230, true),
    (Group::Submit, 2, 53, true),
    (Group::Job, 8, 95, true),
    (Group::Job, 5, 42, false),
    (Group::Audio, 1, 220, false),
    (Group::Ours, 3, 40, false),
    (Group::Background, 1, 250, false),
];
const GROUPS: [Group; 6] =
    [Group::Recorder, Group::Submit, Group::Job, Group::Audio, Group::Ours, Group::Background];

fn pin(mask: u64) {
    // SAFETY: `cpu_set_t` is plain data and `set` is valid for the size given.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        (0..64).filter(|c| mask >> c & 1 == 1).for_each(|c| libc::CPU_SET(c, &mut set));
        assert_eq!(libc::sched_setaffinity(0, std::mem::size_of_val(&set), &set), 0);
    }
}

fn l3_domains() -> Vec<u64> {
    let mut out: Vec<u64> = Vec::new();
    for cpu in 0..64 {
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list");
        let Ok(list) = std::fs::read_to_string(path) else { continue };
        let mask = list.trim().split(',').fold(0u64, |all, part| {
            let (a, b) = part.split_once('-').unwrap_or((part, part));
            (a.parse::<u32>().unwrap()..=b.parse().unwrap()).fold(all, |m, c| m | 1 << c)
        });
        if !out.contains(&mask) {
            out.push(mask);
        }
    }
    out
}

/// The processors `policy` gives `group`: `old` is one CCD for the whole title, `new` is `vesuvite_hle`'s `placement::ccd` split.
fn mask_of(policy: &str, group: Group, ccds: &[u64]) -> u64 {
    let all = ccds.iter().fold(0, |a, b| a | b);
    let (first, rest) = (ccds[0], all & !ccds[0]);
    let hot = matches!(group, Group::Recorder | Group::Submit);
    match (policy, group) {
        ("free", _) => all,
        ("old", Group::Background) => all,
        ("old", _) => first,
        ("hard", _) => if hot { first } else { rest },
        ("new", Group::Background) => all,
        ("new", Group::Ours) => first,
        ("new", _) => if hot { first } else { all },
        ("hot-any", _) => if hot { all } else { rest },
        _ => panic!("unknown policy {policy}"),
    }
}

/// Memory every thread of the frame reads and the lines recorders write together.
struct Shared {
    table: Vec<u64>,
    lines: Vec<Line>,
}

#[repr(align(64))]
struct Line(AtomicU64);

/// One unit of work: private and shared reads, some arithmetic, and `writes` writes to shared lines.
fn unit(private: &mut [u64], shared: &Shared, seed: &mut u64, steps: u32, writes: u32) {
    let every = if writes == 0 { u32::MAX } else { (steps / writes).max(1) };
    for i in 0..steps {
        *seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
        let r = (*seed >> 33) as usize;
        let p = r % private.len();
        private[p] = private[p].wrapping_add(shared.table[(r ^ private[p] as usize) % shared.table.len()]);
        if writes != 0 && i % every == 0 {
            shared.lines[r % shared.lines.len()].0.fetch_add(1, Relaxed);
        }
    }
}

struct Turn {
    frame: Mutex<u64>,
    more: Condvar,
}

fn schedstat() -> (u64, u64) {
    let text = std::fs::read_to_string("/proc/thread-self/schedstat").expect("schedstat");
    let mut f = text.split_whitespace().map(|v| v.parse::<u64>().unwrap());
    (f.next().unwrap(), f.next().unwrap())
}

fn run(policy: &str, ccds: &[u64], seconds: f64, steps: u32, writes: u32) {
    let shared = Arc::new(Shared {
        table: (0..2 << 20).collect(),
        lines: (0..64).map(|_| Line(AtomicU64::new(0))).collect(),
    });
    let turn = Arc::new(Turn { frame: Mutex::new(0), more: Condvar::new() });
    let stop = Arc::new(AtomicBool::new(false));
    let waited: usize = MIX.iter().filter(|m| m.3).map(|m| m.1).sum();
    let ready = Arc::new(Barrier::new(MIX.iter().map(|m| m.1).sum::<usize>() + 1));
    let done = Arc::new((Mutex::new((0usize, 0usize)), Condvar::new()));
    let recorders: usize = MIX.iter().filter(|m| m.0 == Group::Recorder).map(|m| m.1).sum();
    let threads: Vec<_> = MIX
        .iter()
        .flat_map(|&(group, n, units, waits)| (0..n).map(move |k| (group, k, units, waits)))
        .map(|(group, k, units, waits)| {
            let (shared, turn, stop, ready, done) =
                (shared.clone(), turn.clone(), stop.clone(), ready.clone(), done.clone());
            let mask = mask_of(policy, group, ccds);
            std::thread::spawn(move || {
                pin(mask);
                let mut private = vec![1u64; 64 << 10];
                let mut seed = (k as u64 + 1) * 977 + group as u64;
                let writes = if matches!(group, Group::Recorder | Group::Submit) { writes } else { writes / 8 };
                ready.wait();
                let (run0, wait0) = schedstat();
                let mut seen = 0;
                loop {
                    {
                        let mut frame = turn.frame.lock().unwrap();
                        while *frame == seen && !stop.load(Relaxed) {
                            frame = turn.more.wait(frame).unwrap();
                        }
                        if stop.load(Relaxed) {
                            break;
                        }
                        seen = *frame;
                    }
                    for u in 0..units {
                        unit(&mut private, &shared, &mut seed, steps, writes);
                        if u % 20 == 19 && group != Group::Background {
                            std::thread::sleep(std::time::Duration::from_micros(20));
                        }
                    }
                    if waits {
                        let mut d = done.0.lock().unwrap();
                        d.0 += 1;
                        d.1 += usize::from(group == Group::Recorder);
                        done.1.notify_all();
                    }
                }
                let (run1, wait1) = schedstat();
                (group, run1 - run0, wait1 - wait0)
            })
        })
        .collect();
    ready.wait();
    let (mut frames, mut recorded, mut total) = (0u64, Vec::new(), Vec::new());
    let start = Instant::now();
    while start.elapsed().as_secs_f64() < seconds {
        let at = Instant::now();
        *done.0.lock().unwrap() = (0, 0);
        *turn.frame.lock().unwrap() += 1;
        turn.more.notify_all();
        let mut d = done.0.lock().unwrap();
        while d.1 < recorders {
            d = done.1.wait(d).unwrap();
        }
        recorded.push(at.elapsed().as_secs_f64() * 1e3);
        while d.0 < waited {
            d = done.1.wait(d).unwrap();
        }
        total.push(at.elapsed().as_secs_f64() * 1e3);
        frames += 1;
    }
    stop.store(true, Relaxed);
    turn.more.notify_all();
    let stats: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    let at = |v: &mut Vec<f64>, q: f64| {
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * q) as usize]
    };
    print!(
        "{policy:<11} recorded p50={:5.1} p95={:5.1} frame p50={:5.1} p95={:5.1} |",
        at(&mut recorded, 0.5), at(&mut recorded, 0.95), at(&mut total, 0.5), at(&mut total, 0.95)
    );
    for g in GROUPS {
        let (r, w) = stats.iter().filter(|s| s.0 == g).fold((0, 0), |a, s| (a.0 + s.1, a.1 + s.2));
        print!(" {g:?} {:.0}/{:.0}", r as f64 / 1e6 / frames as f64, w as f64 / 1e6 / frames as f64);
    }
    println!(" (ran/queued ms per frame, group total)");
}

pub fn main() {
    let args: Vec<String> = std::env::args().collect();
    let policies = args.get(1).map_or("old,new,hard,hot-any,free", |s| s.as_str());
    let seconds = args.get(2).map_or(3.0, |s| s.parse().expect("seconds"));
    let writes = args.get(3).map_or(300, |s| s.parse().expect("shared writes per unit"));
    let steps = args.get(4).map_or(5_000, |s| s.parse().expect("steps per unit"));
    let ccds = l3_domains();
    assert!(ccds.len() > 1, "the host has one L3 domain: there is nothing to compare");
    println!("load {}", std::fs::read_to_string("/proc/loadavg").unwrap_or_default().trim());
    for policy in policies.split(',') {
        run(policy, &ccds, seconds, steps, writes);
    }
}
