//! The walk against a plain second version, which reads the interface's table bit by bit and shares no code with it.

use super::*;

struct Rng(u64);

impl Rng {
    fn below(&mut self, end: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % end
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }

    fn of<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u64) as usize]
    }
}

struct Case {
    plan: PushPlan,
    roots: Vec<Root>,
    tables: Vec<Vec<Words>>,
    structures: Vec<AtomicU64>,
    k_high: u32,
    checked: bool,
}

const ENDS: [u32; 5] = [4, 16, 64, 100, 480];

impl Case {
    fn record(rng: &mut Rng, k: u64) -> Words {
        let mut record = match rng.below(8) {
            0 => naming(null(rng.0), 0x2b93_0000 + k),
            1 => naming(numbered(rng.of(&[0, 1, 2, 3, 100_000])), rng.of(&[0x2b93_0000 + k, 0x2b93_0000 + k, 0x3000_0000 + k, 0])),
            _ => {
                let size = u64::from(rng.of(&ENDS)) + rng.of(&[0, 0, 1, 2, 4096]) - 1;
                memory(rng.of(&[0x2100_0000, 0x2100_0004, 60 * GIB, 116 * GIB]) + k, size, rng.of(&[0, 1, 4, 48]))
            }
        };
        if rng.one_in(16) {
            let word = rng.below(VIEW_WORDS as u64) as usize;
            record[word] = rng.of(&[0, 1, 1 << 19, u32::MAX, record[word] ^ 1 << 24]);
        }
        if rng.one_in(16) {
            record[4] &= !0xf_ffff;
        } else if rng.one_in(16) {
            record[4] = record[4] & !0xf_ffff | 1;
        }
        record
    }

    fn stage(rng: &mut Rng, side: Side, roots: &[RootWord], in_memory: &[bool; 3], persistent: Option<u8>) -> StagePlan {
        let mut wanted: Vec<Wanted> = (0..rng.below(24))
            .map(|_| {
                let (slot, end) = (rng.below(3) as u8, rng.of(&ENDS));
                let what = if in_memory[usize::from(slot)] {
                    What::Check { end }
                } else {
                    rng.of(&[What::Slot, What::Slot, What::Constant { end }, What::Constant { end }, What::Records, What::TitleAddress, What::CardAddress])
                };
                want(slot, rng.below(12) as u16, what)
            })
            .collect();
        loop {
            match StagePlan::seal(side, roots.to_vec(), wanted.clone(), persistent, 0) {
                Ok(plan) => return plan,
                Err(fault) => assert!(wanted.pop().is_some(), "{fault:?}"),
            }
        }
    }

    fn new(rng: &mut Rng) -> Self {
        let k_high = rng.of(&[0, 0, 2]);
        let k = u64::from(k_high) << 32;
        let constants = 1 + rng.below(5) as u8;
        let words = place_roots([
            (0, RootKind::Table),
            (1, RootKind::Table),
            (2, RootKind::Table),
            (3, RootKind::View),
            (5, RootKind::Constants(constants)),
        ])
        .unwrap();
        let in_memory = [rng.one_in(2), rng.one_in(4), rng.one_in(8)];
        let persistent = in_memory[0].then_some(0);
        let mut stage = |side| Self::stage(rng, side, &words, &in_memory, persistent);
        let compute = PushPlan::join(Some(stage(Side::Compute)), None);
        let (first, pixel) = (stage(Side::First), stage(Side::Pixel));
        let plan = match rng.below(4) {
            0 => compute,
            1 => PushPlan::join(Some(first), None),
            2 => PushPlan::join(None, Some(pixel)),
            _ => PushPlan::join(Some(first), Some(pixel)),
        };
        let mut roots = vec![
            Root::Table(1),
            Root::Table(2),
            Root::Table(3),
            Root::View(rng.of(&[0, 0xfff0, 0x2200_0004, 60 * GIB]), 0),
            Root::None,
            Root::Constants((0..rng.below(u64::from(constants) + 1)).map(|k| 100 + k as u32).collect()),
        ];
        if rng.one_in(8) {
            let slot = rng.below(6) as usize;
            roots[slot] = if rng.one_in(2) { Root::None } else { Root::View(0x2200_0000, 0) };
        }
        if rng.one_in(16) {
            roots.truncate(rng.below(6) as usize);
        }
        Self {
            plan: plan.unwrap(),
            roots,
            tables: (0..rng.of(&[3, 3, 3, 2])).map(|_| (0..rng.of(&[12, 12, 12, 7, 0])).map(|_| Self::record(rng, k)).collect()).collect(),
            structures: [0, 0x7_0000_1000, 0x8_0000_2000, 0].into_iter().map(AtomicU64::new).collect(),
            k_high,
            checked: rng.one_in(3),
        }
    }

    fn fast(&self) -> Result<Said, WalkFault> {
        let tables: Vec<&[Words]> = self.tables.iter().map(Vec::as_slice).collect();
        let rig = Rig { k_high: self.k_high, views: vec![], structures: self.structures.iter().map(|own| AtomicU64::new(own.load(Acquire))).collect() };
        let out = rig.walk(&self.plan, &self.roots, &tables, self.checked)?;
        let ranges = [usize::from(ROOTS_AT)..usize::from(out.first.end), out.pixel.start.into()..out.pixel.end.into()];
        let pushed = ranges.into_iter().flatten().map(|at| (at, out.push[at])).collect();
        Ok(Said { pushed, short: out.short.to_vec(), late: out.late.clone(), counts: counts(&out) })
    }

    /// Word by word, each from the bytes.
    fn slow(&self) -> Result<Said, WalkFault> {
        let k = u64::from(self.k_high) << 32;
        let zeros = 0x2b93_0000 + k;
        let halves = |address: u64| vec![address as u32, (address >> 32) as u32];
        let mut said = Said { pushed: vec![], short: vec![], late: vec![], counts: [0; 5] };
        let stages: Vec<&StagePlan> = self.plan.first.iter().chain(&self.plan.pixel).collect();
        for root in &stages[0].roots {
            let bytes = self.tables.get(usize::from(root.slot)).filter(|table| !table.is_empty());
            let words = match (root.kind, self.roots.get(usize::from(root.slot)).unwrap_or(&Root::None)) {
                (RootKind::Table, Root::Table(_)) if bytes.is_some() => vec![0x2c00_0000],
                (RootKind::Table, set) => {
                    said.counts[4] += u16::from(!matches!(set, Root::Table(_)));
                    vec![0x2b92_0000]
                }
                (RootKind::View, Root::View(0..0x1_0000, _)) => halves(zeros),
                (RootKind::View, Root::View(address, _)) => halves(address + k),
                (RootKind::Constants(count), Root::Constants(set)) => (0..usize::from(count)).map(|k| *set.get(k).unwrap_or(&0)).collect(),
                (kind, _) => {
                    said.counts[4] += 1;
                    if kind == RootKind::View { halves(zeros) } else { vec![0; usize::from(kind.words())] }
                }
            };
            said.push(root.at, words);
        }
        for stage in stages {
            let words: Vec<PlanWord> = stage.words.iter().copied().filter(|word| !(self.checked && stage.persistent == Some(word.slot))).collect();
            for (i, word) in words.iter().enumerate() {
                let again = words[..i].iter().any(|before| (before.slot, before.entry) == (word.slot, word.entry));
                said.word(word, stage.side == Side::Pixel, again, self, k, zeros);
            }
        }
        if said.short.len() > 32 { Err(WalkFault::TooManyShort) } else { Ok(said) }
    }
}

/// What goes out of a walk.
#[derive(Debug, PartialEq)]
struct Said {
    pushed: Vec<(usize, u32)>,
    short: Vec<Short>,
    late: Vec<Late>,
    counts: [u16; 5],
}

impl Said {
    fn push(&mut self, at: u8, words: Vec<u32>) {
        self.pushed.extend(words.into_iter().enumerate().map(|(k, word)| (usize::from(at) + k, word)));
    }

    fn word(&mut self, word: &PlanWord, pixel: bool, again: bool, case: &Case, k: u64, zeros: u64) {
        let PlanWord { slot, entry, what, at } = *word;
        let set = matches!(case.roots.get(usize::from(slot)), Some(Root::Table(_)));
        let record = case.tables.get(usize::from(slot)).filter(|_| set).and_then(|table| table.get(usize::from(entry)));
        let r = record.copied().unwrap_or_default();
        let tagged = r[5] == u32::from_le_bytes(*b"vVIE") && r[3] >> 24 == u32::from(b'E');
        let numbered = tagged && r[3] >> 19 & 1 == 1;
        let sized = tagged && !numbered && r[2] != 0;
        let homeless = sized && r[4] % (1 << 20) == 0;
        let fault = if record.is_none() { Some(2) } else if !tagged { Some(0) } else if homeless { Some(1) } else { None };
        if let Some(fault) = fault.filter(|_| !again) {
            self.counts[fault] += 1;
        }
        let unmade = what == What::Slot && fault.is_none() && r[4] % (1 << 20) == 1 && sized;
        if homeless || unmade {
            self.late.push(Late { pixel, slot, entry, what, at, not_final: homeless });
        }
        let named = if fault.is_none() { u64::from(r[1]) << 32 | u64::from(r[0]) } else { 0 };
        let size = if sized && !homeless { r[2] } else { 0 };
        let own = case.structures.get(r[2] as usize).filter(|_| numbered).map_or(0, |own| own.load(Acquire));
        let halves = |address: u64| vec![address as u32, (address >> 32) as u32];
        let words = match what {
            What::Slot => vec![if !unmade && (numbered || size != 0) { r[4] } else { 0 }],
            What::Records => vec![size / (r[3] % (1 << 19)).max(1)],
            What::TitleAddress if numbered => halves(own),
            What::CardAddress if numbered => {
                self.counts[1] += u16::from(own != 0);
                halves(0)
            }
            What::CardAddress => halves(if size == 0 { 0 } else { named }),
            What::TitleAddress if size != 0 && named < k => {
                self.counts[0] += 1;
                halves(0)
            }
            What::TitleAddress => halves(if size == 0 { 0 } else { named - k }),
            What::Constant { end } | What::Check { end } => {
                let check = matches!(what, What::Check { .. });
                let short = if size == 0 { check && named != zeros } else { size < end };
                if short {
                    let address = if size == 0 { zeros } else { named };
                    self.short.push(Short { at: (!check).then_some(at), slot, entry, address, size, end });
                }
                if check { vec![] } else { halves(if short || size == 0 { zeros } else { named }) }
            }
        };
        self.counts[3] += u16::from(numbered && matches!(what, What::Records | What::Constant { .. } | What::Check { .. }));
        self.push(at, words);
    }
}

#[test]
fn ten_thousand_random_walks_agree_with_the_plain_version_and_with_another_thread() {
    const CASES: usize = 10_000;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let cases: Vec<Case> = (0..CASES).map(|_| Case::new(&mut rng)).collect();
    let here: Vec<_> = cases.iter().map(Case::fast).collect();
    let there = std::thread::scope(|scope| scope.spawn(|| cases.iter().map(Case::fast).collect::<Vec<_>>()).join().unwrap());
    assert!(here == there, "another thread found something else");
    let (mut short, mut late, mut seen, mut faults) = (0, 0, [0; 5], 0);
    for (i, (case, fast)) in cases.iter().zip(&here).enumerate() {
        assert_eq!(*fast, case.slow(), "case {i}: {:?} {:?} {:x?} k {} checked {}", case.plan, case.roots, case.tables, case.k_high, case.checked);
        match fast {
            Ok(said) => {
                short += said.short.len();
                late += said.late.len();
                seen.iter_mut().zip(said.counts).for_each(|(seen, count)| *seen += usize::from(count));
            }
            Err(_) => faults += 1,
        }
    }
    println!("{CASES} walks: {faults} faults, {short} short, {late} late, [bad tags, not final, absent, not memory, unset] = {seen:?}");
    assert!(seen.iter().all(|&count| count > 100) && short > 1000 && late > 1000 && faults < CASES / 4, "the cases miss something");
}
