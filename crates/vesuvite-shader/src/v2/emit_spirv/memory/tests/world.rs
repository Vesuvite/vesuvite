//! One state of the title in records and push words, and a program run on it: what it reads and writes.
use super::super::super::super::wave::build::Build;
use super::super::super::Emitter;
use super::spv_eval::{self, Trace};
use super::*;
use vesuvite_gpu_abi::interface::{NULL_PLACE, VIEW_HEAP_PLACES, host_block};
use vesuvite_gpu_abi::push_plan::{Kind, RootKind, StagePlan, What};
use vesuvite_gpu_abi::pick_report::BUFFER_DWORDS;
use vesuvite_gpu_abi::view_record::{self, Content, LOOP_REPORT_SLOT, VIEW_BYTES, VIEW_WORDS, ZEROS};
use std::cell::RefCell;

/// Entry `.1` of the table at root `.0`; without one, the place of the view heap.
pub(super) type Place = (Option<u8>, u32);

#[derive(Clone, Copy)]
pub(super) enum Shows {
    /// `size` bytes at a card address, read by `stride`.
    Memory { address: u64, size: u32, stride: u32 },
    Image,
}

/// Entry 0 of what is no table: the root view at root parameter 2.
pub(super) const ROOT: Place = (Some(2), 0);

/// Views at their places; every other place is null. Tables 0 and 1 are root parameters 0 and 1.
#[derive(Clone, Default)]
pub(super) struct World {
    pub views: Vec<(Place, Shows)>,
    pub k_high: u32,
}

/// What a run read and wrote: view, byte, and the value of a write.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Did {
    pub reads: Vec<(Place, u64)>,
    pub writes: Vec<(Place, u64, u32)>,
    /// The views read by address.
    pub by_address: Vec<Place>,
    /// Dwords written in the buffer of the loop reports.
    pub reported: Vec<(u64, u32)>,
}

const BLOCK: u64 = 0x3_4000_0100;
const HEAP: u64 = 0x6_0000_0000;
const PADDED: u64 = 0x2000_0000_0000;
const TABLES: [u32; 2] = [0x2C00_0040, 0x2D00_0000];

impl World {
    pub fn of(views: &[(Place, Shows)]) -> Self {
        Self { views: views.to_vec(), k_high: 0 }
    }

    fn shows(&self, place: Place) -> Option<Shows> {
        self.views.iter().find(|(at, _)| *at == place).map(|v| v.1)
    }

    /// The word at byte `byte` of a view, another in every view.
    pub fn word(&self, place: Place, byte: u64) -> u32 {
        let view = self.views.iter().position(|(at, _)| *at == place).unwrap() as u32 + 1;
        view * 0x100_0000 + byte as u32 + 1
    }

    fn range(&self, place: Place) -> (u64, u32) {
        match self.shows(place) {
            Some(Shows::Memory { address, size, .. }) => (address, size),
            _ => (0, 0),
        }
    }

    /// Dword `i` of the storage descriptor of a view, which starts on 16 bytes.
    fn in_descriptor(&self, place: Place, i: u64) -> Option<u64> {
        let (address, size) = self.range(place);
        (4 * i).checked_sub(address % 16).filter(|&byte| byte < u64::from(size))
    }

    /// `n` dwords of a view from byte `byte` on, as a run names what it reads.
    pub fn read(&self, place: Place, byte: u64, n: u64) -> Vec<(Place, u64)> {
        (0..n).map(|k| (place, byte + 4 * k)).collect()
    }

    /// The dwords a load of `n` constants from byte `byte` on reads of a view: whole rows of 16 bytes if it uses two of one, else its own.
    pub fn read_by_rows(&self, place: Place, byte: u64, n: u64) -> Vec<(Place, u64)> {
        let (first, end) = (byte / 4, byte / 4 + n);
        if (first + 1..end).all(|dword| dword % 4 == 0) {
            return self.read(place, byte, n);
        }
        let row = first / 4 * 4;
        self.read(place, 4 * row, end.next_multiple_of(4) - row)
    }

    /// The writes that put `n` dwords of `place` from byte `byte` on into [`OUT`], from byte `at` on; zeros behind the view's end.
    pub fn copied(&self, place: Place, byte: u64, n: u64, at: u64) -> Vec<(Place, u64, u32)> {
        let size = u64::from(self.range(place).1);
        (0..n).map(|k| (OUT, at + 4 * k, if byte + 4 * k < size { self.word(place, byte + 4 * k) } else { 0 })).collect()
    }

    fn dwords(&self, place: Place) -> u64 {
        let (address, size) = self.range(place);
        if size == 0 { 0 } else { (address % 16 + u64::from(size)).div_ceil(4) }
    }

    fn did(&self, t: &Trace, view: impl Fn(u64) -> Option<Place>, read: Vec<(Place, u64)>) -> Did {
        let at = |slot: u64, i: u64| view(slot).and_then(|place| Some((place, self.in_descriptor(place, i)?)));
        let mut by_address: Vec<Place> = read.iter().map(|r| r.0).collect();
        by_address.dedup();
        let mut reads: Vec<_> = t.reads.iter().filter_map(|&(slot, i)| at(slot, i)).chain(read).collect();
        (reads.sort_unstable(), reads.dedup());
        let is_report = |slot: u64| slot == u64::from(LOOP_REPORT_SLOT) && view(slot).is_none();
        let reported = t.writes.iter().filter(|w| is_report(w.0)).map(|&(_, i, word)| (i, word)).collect();
        let writes = t.writes.iter().filter(|w| !is_report(w.0)).map(|&(slot, i, word)| at(slot, i).map(|(place, byte)| (place, byte, word)).expect("a write inside a view")).collect();
        Did { reads, writes, by_address, reported }
    }

    fn run(&self, p: &WavePlan, lane: u64, push: &dyn Fn(u64) -> u32, psb: &dyn Fn(u64) -> Option<u32>, view: &dyn Fn(u64) -> Option<Place>) -> Trace {
        let out = Emitter.encode(p).unwrap_or_else(|e| panic!("{e:?}"));
        checked_and_valid(p, &out);
        let len = |slot| if slot == u64::from(LOOP_REPORT_SLOT) { BUFFER_DWORDS.into() } else { view(slot).map_or(0, |place| self.dwords(place)) };
        let word = |slot, i| view(slot).and_then(|place| Some(self.word(place, self.in_descriptor(place, i)?))).unwrap_or(0xDEAD_0000);
        spv_eval::run(&out.words, &spv_eval::Host { lane, push, psb, null: view_record::NULL_SLOT.into(), len: &len, word: &word, rba2: true })
    }

    fn record(&self, place: Place) -> [u32; VIEW_WORDS] {
        let slot = self.views.iter().position(|(at, _)| *at == place).map_or(0, |view| 4 + 2 * view as u32);
        let content = match self.shows(place) {
            None => Content::Null,
            // A number that a reader of sizes would take for a long view.
            Some(Shows::Image) => Content::Numbered { number: 100_000, slot },
            Some(Shows::Memory { address, size, stride }) => Content::Memory { address: address + self.k(), size: size.into(), stride, slot },
        };
        let mut record = view_record::pack(content, 0).unwrap();
        if !matches!(content, Content::Memory { .. }) {
            record[1] = self.k_high + (ZEROS.at >> 32) as u32;
        }
        record
    }

    fn k(&self) -> u64 {
        u64::from(self.k_high) << 32
    }

    /// Records in the title's tables and the push words of the program's own plan.
    pub fn records(&self, p: &WavePlan, lane: u64) -> Did {
        let plan = p.host().mem_meta.push_plan.as_ref().expect("a sealed plan");
        let view = |slot: u64| self.views.get(usize::try_from(slot.checked_sub(4)?).unwrap() / 2).filter(|_| slot % 2 == 0).map(|v| v.0);
        // The address of constants, where the host checks how long they are.
        let constants = |place: Place, end: u32| {
            let [low, high, size, shape, ..] = self.record(place);
            let memory = shape & view_record::NUMBERED == 0 && size != 0;
            let padded = PADDED + 0x10_0000 * self.views.iter().position(|v| v.0 == place).unwrap_or(0) as u64;
            if memory && size < end { padded } else { u64::from(high) << 32 | u64::from(low) }
        };
        let mut pushed = vec![0u32; 64];
        (pushed[0], pushed[1]) = (BLOCK as u32, (BLOCK >> 32) as u32);
        for root in &plan.roots {
            if root.kind == RootKind::Table {
                pushed[usize::from(root.at)] = TABLES[usize::from(root.slot)];
                continue;
            }
            let (start, size) = self.range(ROOT);
            let start = self.k() + if size == 0 { ZEROS.at } else { start };
            (pushed[usize::from(root.at)], pushed[usize::from(root.at) + 1]) = (start as u32, (start >> 32) as u32);
        }
        for word in &plan.words {
            let place = (Some(word.slot), u32::from(word.entry));
            let at = usize::from(word.at);
            match word.what {
                What::Slot => pushed[at] = self.record(place)[4],
                What::Constant { end } => {
                    let address = constants(place, end);
                    (pushed[at], pushed[at + 1]) = (address as u32, (address >> 32) as u32);
                }
                What::Records => {
                    pushed[at] = match self.shows(place) {
                        Some(Shows::Memory { size, stride, .. }) => size / stride.max(1),
                        _ => 0,
                    };
                }
                What::TitleAddress => {
                    let address = self.range(place).0;
                    (pushed[at], pushed[at + 1]) = (address as u32, (address >> 32) as u32);
                }
                What::Check { .. } => {}
                What::CardAddress => panic!("{word:?}"),
            }
        }
        let table_word = |table: u8, byte: u64| {
            let (entry, word) = ((byte / VIEW_BYTES) as u32, (byte % VIEW_BYTES / 4) as usize);
            let place = (Some(table), entry);
            let checked = plan.words.iter().find(|w| w.what.kind() == Kind::Check && w.slot == table && u32::from(w.entry) == entry);
            match checked {
                Some(check) if word < 2 => (constants(place, check.what.end().unwrap()) >> (32 * word)) as u32,
                _ => self.record(place)[word],
            }
        };
        let read = RefCell::new(Vec::new());
        let psb = |address: u64| {
            if let Some(byte) = address.checked_sub(BLOCK).filter(|&byte| byte < 128) {
                let field = match byte as u32 & !4 {
                    host_block::VIEW_HEAP => HEAP,
                    host_block::ZEROS => ZEROS.at + self.k(),
                    field => panic!("field {field} of the host block"),
                };
                return Some((field >> (8 * (byte & 4))) as u32);
            }
            if let Some(byte) = address.checked_sub(HEAP).filter(|&byte| byte < VIEW_BYTES * u64::from(NULL_PLACE + 1)) {
                let index = (byte / VIEW_BYTES) as u32;
                assert!(index < VIEW_HEAP_PLACES || index == NULL_PLACE, "place {index} is the title's memory");
                return Some(self.record((None, index))[(byte % VIEW_BYTES / 4) as usize]);
            }
            if let Some(byte) = address.checked_sub(PADDED).filter(|&byte| byte >> 20 < self.views.len() as u64) {
                let place = self.views[(byte >> 20) as usize].0;
                let byte = byte & 0xF_FFFF;
                return Some(if byte < u64::from(self.range(place).1) { self.word(place, byte) } else { 0 });
            }
            let at = address.checked_sub(self.k())?;
            if ZEROS.holds(at, 4) {
                return Some(0);
            }
            if let Some(table) = (0..2u8).find(|&t| (0..32 << 16).contains(&at.wrapping_sub(TABLES[usize::from(t)].into()))) {
                return Some(table_word(table, at - u64::from(TABLES[usize::from(table)])));
            }
            self.views.iter().map(|v| v.0).find_map(|place| {
                let (start, size) = self.range(place);
                let byte = at.checked_sub(start).filter(|&byte| byte < u64::from(size))?;
                read.borrow_mut().push((place, byte));
                Some(self.word(place, byte))
            })
        };
        let t = self.run(p, lane, &|i| pushed[i as usize], &psb, &view);
        self.did(&t, view, read.into_inner())
    }
}

/// The module `b` builds, in a [`World`] with this card offset.
pub(super) fn made(b: Build, k_high: u32, edit: impl Fn(&mut Module, &mut V2Options, &mut RouteRequest)) -> WavePlan {
    let m = b.m;
    compute_with(m.values, |into, o, r| {
        (into.blocks, into.regions) = (m.blocks, m.regions);
        settle(into, o, k_high);
        edit(into, o, r);
    })
}

/// Options and root layout of a program in a [`World`].
pub(super) fn settle(m: &mut Module, o: &mut V2Options, k_high: u32) {
    let table = |slot: u8| UserDataEntry { index: slot.into(), slot, root: crate::RootType::Table, dword: 0 };
    m.interface.user_data = vec![table(0), table(1)];
    m.interface.user_data.extend([0, 1].map(|dword| UserDataEntry { index: 2 + dword, slot: 2, root: crate::RootType::Descriptor, dword }));
    m.interface.persistent_table = Some(0);
    o.robust_ssbo_loads = true;
    o.disable_opt = false;
    o.k_high = k_high;
}

pub(super) fn plan(p: &WavePlan) -> &StagePlan {
    p.host().mem_meta.push_plan.as_ref().expect("a sealed plan")
}

/// A raw access of the view `descriptor`; the caller sets what is special about it.
pub(super) fn raw(after: EffectId, op: MemOp, descriptor: ValueId, constant: i32, data: &[ValueId], result: Option<Ty>, edit: impl FnOnce(&mut MemAccess)) -> Op {
    let mut a = MemAccess {
        after,
        op,
        space: MemSpace::Buffer,
        descriptor: Some(descriptor),
        sampler: None,
        address: Address::Offset { index: None, offset: None, soffset: None, constant },
        data: Args::new(data),
        result,
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    };
    edit(&mut a);
    Op::Mem(Box::new(a))
}

pub(super) fn entry(b: &mut Build, slot: u8, entry: u32, kind: ResourceType) -> ValueId {
    let index = b.value(0, Ty::U32, Op::Bits(entry.into()));
    b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot, index, kind, bounds: TableBounds::Header }))
}

pub(super) fn root(b: &mut Build) -> ValueId {
    b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 2, kind: ResourceType::Srv }))
}

/// Where [`store`] writes: entry 40 of table 1.
pub(super) const OUT: Place = (Some(1), 40);
pub(super) const OUT_VIEW: (Place, Shows) = (OUT, Shows::Memory { address: 0x9_0000_0000, size: 4096, stride: 4 });

/// Loads `ty` at byte `constant` of `view` in block 0.
pub(super) fn load(b: &mut Build, view: ValueId, ty: Ty, constant: i32, edit: impl FnOnce(&mut MemAccess)) -> ValueId {
    let load = b.effect(0, |after| raw(after, MemOp::Load, view, constant, &[], Some(ty), edit));
    b.value(0, ty, Op::Loaded(EffectId(load)))
}

/// Writes `value` to byte `at` of [`OUT`] in every lane.
pub(super) fn store(b: &mut Build, value: ValueId, at: i32) {
    let out = entry(b, 1, OUT.1, ResourceType::Uav);
    b.effect(0, |after| raw(after, MemOp::Store, out, at, &[value], None, |_| {}));
}
