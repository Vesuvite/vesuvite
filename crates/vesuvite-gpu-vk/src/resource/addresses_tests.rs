use ash::vk::Handle as _;

use super::*;

const MB: u64 = 1 << 20;
const AT: u64 = 0x1_59E4_0000;

fn entry(number: u64, size: u64) -> BdaEntry {
    BdaEntry { buffer: vk::Buffer::from_raw(number), size, mapped: None, pool: MemoryPool::AliasPool }
}

/// Address, number and bytes of each.
pub(super) fn index(buffers: &[(u64, u64, u64)]) -> BdaIndex {
    let mut index = BdaIndex::default();
    buffers.iter().for_each(|&(at, number, size)| index.insert(at, entry(number, size)));
    index
}

fn holding(index: &BdaIndex, va: u64, len: u64) -> Option<(u64, u64, bool)> {
    index.holding(va, len).map(|(base, entry, passed)| (base, entry.buffer.as_raw(), passed))
}

/// Every order of three things.
const ORDERS: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

#[test]
fn of_two_buffers_at_one_address_the_one_that_holds_the_range_is_found() {
    // The driver's numbers go by nothing: the long one has the lower and the higher one.
    for (short, long) in [(1, 2), (2, 1)] {
        for made in [[(AT, short, MB), (AT, long, 12 * MB)], [(AT, long, 12 * MB), (AT, short, MB)]] {
            let mut index = index(&made);
            assert_eq!(holding(&index, AT, 12 * MB), Some((AT, long, short > long)), "the whole of the long one");
            assert_eq!(holding(&index, AT + MB, 1), Some((AT, long, false)), "a byte only the long one has");
            assert_eq!(holding(&index, AT + 4, MB), Some((AT, long, short > long)), "it begins inside both and ends behind the short one");
            assert_eq!(holding(&index, AT, MB), Some((AT, short.max(long), false)), "both hold it: the first by today's order");
            assert_eq!([holding(&index, AT, 12 * MB + 1), holding(&index, AT + 1, 12 * MB), holding(&index, AT + 12 * MB, 1), holding(&index, AT - 1, 1)], [None; 4]);
            assert!(index.remove(AT, vk::Buffer::from_raw(long)));
            assert_eq!([holding(&index, AT, 12 * MB), holding(&index, AT + 4, MB)], [None; 2], "the long one is gone");
            assert_eq!(holding(&index, AT, MB), Some((AT, short, false)));
        }
    }
}

#[test]
fn three_buffers_in_every_order_of_making_and_freeing() {
    // Two at one address and one that begins below and holds all.
    let ranges = [(AT, MB), (AT, 12 * MB), (AT - MB, 64 * MB)];
    for numbers in ORDERS {
        for made in ORDERS {
            for freed in ORDERS {
                let mut index = BdaIndex::default();
                let number = |i: usize| numbers[i] as u64 + 1;
                made.iter().for_each(|&i| index.insert(ranges[i].0, entry(number(i), ranges[i].1)));
                let mut live = [true; 3];
                for gone in [None, Some(freed[0]), Some(freed[1]), Some(freed[2])] {
                    if let Some(i) = gone {
                        live[i] = false;
                        assert!(index.remove(ranges[i].0, vk::Buffer::from_raw(number(i))));
                    }
                    for (va, len) in [(AT, 1), (AT, MB), (AT, MB + 1), (AT + 5, MB), (AT, 12 * MB), (AT, 12 * MB + 1), (AT - 1, 2), (AT + 12 * MB, 50 * MB), (AT + 63 * MB, 1), (AT - MB, 64 * MB)] {
                        let holds = |i: &usize| live[*i] && ranges[*i].0 <= va && va + len <= ranges[*i].0 + ranges[*i].1;
                        // Nearest base first, of one base the highest number.
                        let want = (0..3).filter(holds).max_by_key(|&i| (ranges[i].0, number(i)));
                        let found = index.holding(va, len).map(|(base, entry, _)| (base, entry.buffer.as_raw(), entry.size));
                        assert_eq!(found, want.map(|i| (ranges[i].0, number(i), ranges[i].1)), "{len} at {va:#x}, numbers {numbers:?}, made {made:?}, live {live:?}");
                        let most = (0..3).filter(|&i| live[i] && ranges[i].0 <= va && va < ranges[i].0 + ranges[i].1).map(|i| ranges[i].0 + ranges[i].1).max();
                        assert_eq!(index.longest(va).map(|(base, entry)| base + entry.size), most);
                    }
                }
                assert_eq!((index.by_base.len(), index.widest()), (0, 0));
            }
        }
    }
}

/// `BdaIndex::find` as it was until 26 December 2026.
fn by_the_first_byte(index: &BdaIndex, va: u64) -> Option<(u64, BdaEntry)> {
    let widest = index.widest();
    for (&(base, _), entry) in index.by_base.range(..=(va, u64::MAX)).rev() {
        let offset = va - base;
        if offset < entry.size {
            return Some((base, *entry));
        }
        if offset >= widest {
            break;
        }
    }
    None
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// `n` buffers of many sizes behind one another, some with gaps between.
fn apart(random: &mut Random, n: u64) -> Vec<(u64, u64, u64)> {
    let mut at = 0x1_0000_0000;
    let mut all: Vec<_> = (1..=n)
        .map(|number| {
            let class = random.below(28);
            let size = 1 + random.below(1 << class);
            let here = at;
            at += size + if random.below(3) == 0 { random.below(1 << 16) } else { 0 };
            (here, number, size)
        })
        .collect();
    // The driver's numbers do not go by the address.
    for i in (1..all.len()).rev() {
        let j = random.below(i as u64 + 1) as usize;
        let (a, b) = (all[i].1, all[j].1);
        (all[i].1, all[j].1) = (b, a);
    }
    all
}

#[test]
fn where_no_buffers_share_an_address_nothing_changes() {
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let (mut held, mut past, mut nowhere) = (0, 0, 0);
    for _ in 0..200 {
        let all = apart(&mut random, 60);
        let index = index(&all);
        for _ in 0..500 {
            let (at, _, size) = all[random.below(60) as usize];
            let va = at + random.below(size + 200);
            let len = 1 + random.below(size + 200);
            let before = by_the_first_byte(&index, va).map(|(base, entry)| (entry.buffer, va - base, entry.size - (va - base)));
            assert_eq!(range_in(&index, va, len), before, "{len} at {va:#x}");
            assert_eq!(index.find(va), by_the_first_byte(&index, va));
            let whole = index.holding(va, len);
            assert!(whole.is_none_or(|(_, _, passed)| !passed));
            assert_eq!(whole.map(|(base, entry, _)| (entry.buffer, va - base, entry.size - (va - base))), before.filter(|&(_, _, left)| len <= left));
            match (whole, before) {
                (Some(_), _) => held += 1,
                (None, Some(_)) => past += 1,
                (None, None) => nowhere += 1,
            }
        }
    }
    assert!(held > 20_000 && past > 20_000 && nowhere > 2_000, "each kind was met: {held}, {past}, {nowhere}");
}

#[test]
fn a_view_longer_than_every_buffer_gets_the_longest_and_that_is_counted() {
    for (short, long) in [(1, 2), (2, 1)] {
        let index = index(&[(AT, short, MB), (AT, long, 12 * MB)]);
        // Other tests count too: at least so many.
        let before = counts();
        assert_eq!(range_in(&index, AT + 16, 20 * MB), Some((vk::Buffer::from_raw(long), 16, 12 * MB - 16)));
        assert!(counts()[1] > before[1], "cut");
        assert_eq!(range_in(&index, AT, 12 * MB), Some((vk::Buffer::from_raw(long), 0, 12 * MB)));
        assert!(short < long || counts()[0] > before[0], "passed over");
        assert_eq!([range_in(&index, 0, 4), range_in(&index, AT + 12 * MB, 4)], [None; 2]);
    }
}

#[test]
fn a_buffer_of_the_titles_windows_answers_only_for_what_it_holds() {
    let at = vesuvite_gpu_abi::address_map::PIECES.at;
    let title = title_buffers::TitleBuffers::new();
    title.made(at, 1 << 16, vk::Buffer::from_raw(9));
    let all = std::sync::RwLock::new(index(&[(at, 9, 1 << 16), (at, 4, 1 << 20)]));
    let naming = Naming { title: Some(&title), all: all.read().unwrap() };
    assert_eq!(naming.at(at + 4, 1 << 10), Some((vk::Buffer::from_raw(9), 4, (1 << 16) - 4)));
    assert_eq!(naming.at(at, 1 << 20), Some((vk::Buffer::from_raw(4), 0, 1 << 20)));
    assert_eq!([naming.at(at, (1 << 20) + 1), naming.at(at - 1, 1)], [None; 2]);
    assert_eq!(naming.there(at + (1 << 16)).to_string(), format!("1048576 bytes from {at:#x} (buf:alias_pool)"));
    assert_eq!(naming.there(at - 1).to_string(), "no buffer");
}

#[test]
#[ignore = "instructions of a lookup, under `perf stat -e instructions:u`: VSV_TEST_LOOKUP=old|new|none; build with CARGO_PROFILE_GPU_TEST_OPT_LEVEL=3 CARGO_PROFILE_GPU_TEST_DEBUG_ASSERTIONS=false"]
fn what_a_lookup_costs() {
    const TIMES: u64 = 10_000_000;
    let mut random = Random(77);
    let all = apart(&mut random, 3000);
    let index = index(&all);
    let asked: Vec<(u64, u64)> = (0..4096).map(|_| all[random.below(3000) as usize]).map(|(at, _, size)| (at + size / 2, (size - size / 2).max(1))).map(|(va, len)| (va, len.min(256))).collect();
    let way = std::env::var("VSV_TEST_LOOKUP").expect("old, new or none");
    let mut sum = 0u64;
    let start = std::time::Instant::now();
    for i in 0..TIMES {
        let (va, len) = std::hint::black_box(asked[i as usize % 4096]);
        let found = match way.as_str() {
            "old" => by_the_first_byte(&index, va).map(|(base, entry)| (entry.buffer, va - base, entry.size - (va - base))),
            "new" => range_in(&index, va, len),
            "none" => None,
            other => panic!("{other}"),
        };
        sum = sum.wrapping_add(found.map_or(0, |found| found.1));
    }
    println!("{way}: {:.1} ns a lookup among 3000, {sum}", start.elapsed().as_nanos() as f64 / TIMES as f64);
}
