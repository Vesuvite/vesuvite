//! Returning LDS adds at addresses that differ from lane to lane: what every lane gets back and what stays in memory, against the console's lane by lane adds.
use std::collections::BTreeMap;

use super::workgroup_oracle::run_workgroup;
use super::*;
use crate::v2::host::AddressLoopReason;
use crate::ResourceType;
use crate::v2::ir::{Address, DescKind, EffectId, MemSpace, ResourceProvenance, TableBounds};

/// Where each lane's inputs lie in the one view the program reads: its bucket, whether it takes part, what it adds.
const INPUT: [i32; 3] = [0x1000, 0x2000, 0x3000];
/// The first counter's byte address, over one result word for each lane.
const COUNTERS: u16 = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Added {
    One,
    /// One value for the whole wave.
    Wave,
    /// Each lane's own, below 32.
    Small,
    /// Each lane's own, any 32 bits.
    Any,
}

#[derive(Clone, Copy, Debug)]
struct Case {
    lanes: u32,
    /// The bits of a byte address that may differ.
    address: u32,
    added: Added,
    counters: u32,
}

struct Inputs {
    bucket: Vec<u32>,
    on: Vec<bool>,
    added: Vec<u32>,
    before: Vec<u32>,
}

/// `if on[lane] { out[lane] = ds_add_rtn(counters[bucket[lane] & address], added) }`, the add `times` in a row and each with its own `out`.
fn module(c: Case, times: u32) -> Module {
    let mut b = Build::cs(Width::W64, [c.lanes, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k = |b: &mut Build, x: u32| b.value(0, Ty::U32, Op::Bits(u64::from(x)));
    let (zero, two) = (k(&mut b, 0), k(&mut b, 2));
    let own = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let entry = ResourceProvenance::Table { slot: 0, index: zero, kind: ResourceType::Srv, bounds: TableBounds::Header };
    let inputs = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(entry));
    let [bucket, on, any] = INPUT.map(|at| {
        let from = Address::Offset { index: None, offset: Some(own), soffset: None, constant: at };
        let load = b.effect(0, |after| {
            let mut op = lds_load(after, own);
            if let Op::Mem(a) = &mut op {
                (a.space, a.address, a.descriptor) = (MemSpace::Buffer, from.clone(), Some(inputs));
            }
            op
        });
        b.value(0, Ty::U32, Op::Loaded(EffectId(load)))
    });
    let mask = k(&mut b, c.address);
    let address = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[bucket, mask])));
    let added = match c.added {
        Added::One => k(&mut b, 1),
        Added::Wave => b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[any]))),
        Added::Small => {
            let low = k(&mut b, 31);
            b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[any, low])))
        }
        Added::Any => any,
    };
    let bit = b.value(0, Ty::BOOL, cmp_lt(zero, on));
    let taking = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[bit])));
    let adds: Vec<ValueId> = (0..times)
        .map(|_| {
            b.effect(0, |after| {
                let mut op = lds_atomic_add(after, address, added);
                if let Op::Mem(a) = &mut op {
                    a.lanes = ExecMask(taking);
                    a.address = Address::Lds { address, offsets: [COUNTERS, 0] };
                }
                op
            })
        })
        .collect();
    b.effect(0, barrier);
    for (n, add) in (0..).zip(adds) {
        let old = b.value(0, Ty::U32, Op::Loaded(EffectId(add)));
        let first = k(&mut b, 4 * n * c.lanes);
        let out = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[own, first])));
        b.effect(0, |after| lds_store(after, out, old));
    }
    b.m.lds_bytes = u32::from(COUNTERS) + 4 * c.counters;
    b.m.verify().unwrap();
    b.m
}

fn lowered(c: Case) -> (WavePlan, HostModule) {
    lowered_times(c, 1)
}

fn lowered_times(c: Case, times: u32) -> (WavePlan, HostModule) {
    let mut o = options(caps(Width::W32, true));
    o.pair_lanes = true;
    let plan = WavePlan::seal(Wave.lower(on_records(module(c, times)), o).unwrap_or_else(|e| panic!("{c:?}: {e:?}")));
    assert_eq!(plan.guest_route().model, WaveModel::LanePairs, "{c:?}");
    assert_eq!(plan.guest_route().pairs.as_ref().unwrap().coalesced.len(), times as usize, "{c:?}");
    let host = relower(&plan);
    (plan, host)
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
        (self.0 >> 32) as u32
    }

    fn inputs(&mut self, c: Case, shape: u32) -> Inputs {
        let (fixed, share) = (self.next(), [1, 1, 2, 8][self.next() as usize % 4]);
        let bucket = |r: &mut Self, lane: u32| match shape {
            0 => fixed,
            1 => lane.wrapping_mul(4),
            2 => fixed ^ (r.next() & 12),
            _ => r.next(),
        };
        Inputs {
            bucket: (0..c.lanes).map(|l| bucket(self, l)).collect(),
            on: (0..c.lanes).map(|_| self.next() % share == 0).collect(),
            added: (0..c.lanes).map(|_| self.next()).collect(),
            before: (0..c.counters).map(|_| self.next()).collect(),
        }
    }
}

/// What a wave's lanes, one after the other, get from `counters` and leave there.
fn console(c: Case, x: &Inputs, wave: u32, counters: &mut [u32]) -> Vec<u32> {
    let lanes = wave * 64..c.lanes.min(wave * 64 + 64);
    // The first lane of a wave is on: nothing masks the read of the wave's value.
    let shared = x.added[lanes.start as usize];
    lanes
        .map(|l| l as usize)
        .map(|l| {
            let added = match c.added {
                Added::One => 1,
                Added::Wave => shared,
                Added::Small => x.added[l] & 31,
                Added::Any => x.added[l],
            };
            let Some(cell) = counters.get_mut((x.bucket[l] & c.address) as usize >> 2).filter(|_| x.on[l]) else { return 0 };
            std::mem::replace(cell, cell.wrapping_add(added))
        })
        .collect()
}

fn run(host: &HostModule, c: Case, x: &Inputs, seed: u64) -> (Vec<u32>, Vec<u32>) {
    let on: Vec<u32> = x.on.iter().map(|&b| u32::from(b)).collect();
    let global: BTreeMap<u64, u32> = INPUT
        .into_iter()
        .zip([&x.bucket, &on, &x.added])
        .flat_map(|(at, words)| words.iter().enumerate().map(move |(l, &w)| (at as u64 + 4 * l as u64, w)))
        .collect();
    let counters = usize::from(COUNTERS) / 4;
    let mut lds = vec![0; counters];
    lds.extend(&x.before);
    let ran = run_workgroup(host, seed, &lds, &global);
    assert_eq!(ran.races, 0, "{c:?}: unordered accesses of one dword");
    (ran.lds[..counters].to_vec(), ran.lds[counters..].to_vec())
}

const EVERY_ADDED: [Added; 4] = [Added::One, Added::Wave, Added::Small, Added::Any];

#[test]
fn every_lane_gets_what_lane_by_lane_adds_give_it() {
    let mut random = Random(7);
    for added in EVERY_ADDED {
        // Only the last wave adds, so nothing races. 96 and 80 lanes leave it without a high half, 80 and 48 with half of one half.
        // 0x3FF: lanes also meet through unaligned bytes. 40 or 3 counters: some addresses are out of range.
        for lanes in [64, 48, 96, 80] {
            let wave = (lanes - 1) / 64;
            for (address, counters) in [(0x3FC, 256), (0x3FF, 256), (0x3FC, 40), (0x1C, 8), (0x8, 3), (0, 1)] {
                let c = Case { lanes, address, added, counters };
                let (_, host) = lowered(c);
                for shape in 0..4 {
                    for seed in 0..3 {
                        let mut x = random.inputs(c, shape);
                        x.on[..wave as usize * 64].fill(false);
                        let mut left = x.before.clone();
                        let want: Vec<u32> = (0..=wave).flat_map(|w| console(c, &x, w, &mut left)).collect();
                        let (got, memory) = run(&host, c, &x, seed);
                        assert_eq!(got[..want.len()], want, "{c:?} shape {shape} seed {seed}: buckets {:?} on {:?}", x.bucket, x.on);
                        assert_eq!(memory, left, "{c:?} shape {shape} seed {seed}");
                    }
                }
            }
        }
    }
}

#[test]
fn a_second_add_in_a_row_starts_from_every_add_of_the_first() {
    let mut random = Random(23);
    for added in EVERY_ADDED {
        for lanes in [64, 80] {
            let wave = (lanes - 1) / 64;
            for (address, counters) in [(0x3FC, 256), (0xC, 4), (0, 1)] {
                let c = Case { lanes, address, added, counters };
                let (_, host) = lowered_times(c, 2);
                for (shape, seed) in (0..4).flat_map(|shape| (0..3).map(move |seed| (shape, seed))) {
                    let mut x = random.inputs(c, shape);
                    x.on[..wave as usize * 64].fill(false);
                    let mut left = x.before.clone();
                    let want: Vec<u32> = (0..2).flat_map(|_| (0..=wave).flat_map(|w| console(c, &x, w, &mut left)).collect::<Vec<_>>()).collect();
                    let (got, memory) = run(&host, c, &x, seed);
                    assert_eq!((&got[..want.len()], &memory), (&want[..], &left), "{c:?} shape {shape} seed {seed}");
                }
            }
        }
    }
}

#[test]
fn waves_that_race_each_keep_their_lane_order() {
    let mut random = Random(11);
    for lanes in [256, 144] {
        let c = Case { lanes, address: 0x3C, added: Added::One, counters: 16 };
        let (_, host) = lowered(c);
        for seed in 0..12 {
            let x = random.inputs(c, 3);
            let (got, memory) = run(&host, c, &x, seed);
            for (bucket, &before) in x.before.iter().enumerate() {
                let here = |l: &usize| x.on[*l] && (x.bucket[*l] & c.address) as usize >> 2 == bucket;
                let places: Vec<(usize, u32)> = (0..lanes as usize).filter(here).map(|l| (l / 64, got[l].wrapping_sub(before))).collect();
                let mut all: Vec<u32> = places.iter().map(|p| p.1).collect();
                all.sort_unstable();
                assert_eq!(all, (0..places.len() as u32).collect::<Vec<_>>(), "{lanes} lanes, seed {seed}: each place once");
                assert!(places.windows(2).all(|w| w[0].0 != w[1].0 || w[0].1 < w[1].1), "{lanes} lanes, seed {seed}: {places:?}");
                for wave in 0..lanes as usize / 64 + 1 {
                    let own: Vec<u32> = places.iter().filter(|p| p.0 == wave).map(|p| p.1).collect();
                    assert!(own.windows(2).all(|w| w[1] == w[0] + 1), "{lanes} lanes, seed {seed}: another wave between two lanes of wave {wave}: {places:?}");
                }
                assert_eq!(memory[bucket], before.wrapping_add(places.len() as u32));
            }
        }
    }
}

#[test]
fn an_add_loops_over_its_addresses_only_where_ballots_would_be_too_many() {
    let kept = |address, added, counters| {
        let c = Case { lanes: 128, address, added, counters };
        let (plan, host) = lowered(c);
        encode_and_validate(&plan, &format!("{c:?}"));
        assert_eq!(plan.host().lowering_meta.address_loops, host.lowering_meta.address_loops, "{c:?}: the sealed host keeps the record");
        host.lowering_meta.address_loops.iter().map(|l| l.reason).collect::<Vec<_>>()
    };
    for added in [Added::One, Added::Wave, Added::Small] {
        assert_eq!(kept(0x3FC, added, 256), []);
        assert_eq!(kept(0x3FF, added, 256), []);
    }
    // Any address: only the allocation bounds what an in-range lane can differ in.
    assert_eq!(kept(u32::MAX, Added::One, 256), []);
    assert_eq!(kept(0x3FC, Added::Any, 256), [AddressLoopReason::Ballots { address: 8, added: 32 }]);
    assert_eq!(kept(u32::MAX, Added::Any, 256), [AddressLoopReason::Ballots { address: 9, added: 32 }]);
}
