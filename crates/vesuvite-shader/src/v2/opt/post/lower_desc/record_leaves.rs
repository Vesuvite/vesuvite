//! Descriptors from the records of the title's tables and view heap (`vesuvite_gpu_abi::view_record`), and from push data by the plan.
//!
//! What stands for a view, in joins too, is word 4 of its record: slot and start. A transient table's entries are pushed, the
//! persistent table and one that does not fit push data are read in memory, a pick reads the view heap. A root view is its card
//! address.
use super::leaves::{Carrier, Part, SlotOf};
use super::places::LeafCx;
use super::range::const_u32;
use super::record_facts::{Spot, part_of};
use super::{owner_of, refuse_at, refused};
use crate::ResourceType;
use crate::v2::contracts::V2Error;
use crate::v2::host::{
    DescFlags, DescRepr, HostModule, constant_entry, fixed_byte, live_dwords, plan_refusal, plan_side, root_words,
};
use crate::v2::ir::{
    Address, Args, CmpOp, DescWord, DescriptorArm, FxMap, FxSet, HostField, HostOp, IntOp, Op, PushKey, ResourceProvenance, Scalar,
    TableBounds, Ty, ValueId,
};
use vesuvite_gpu_abi::interface::{NULL_PLACE, VIEW_HEAP_PLACES};
use vesuvite_gpu_abi::push_plan::{Kind, Wanted, What, tables_left_in_memory};
use vesuvite_gpu_abi::view_record::{DESCRIPTOR_ALIGN, NULL_SLOT, SLOT_MASK, START_SHIFT, WORD_ADDRESS, WORD_SLOT};

const START_MASK: u32 = DESCRIPTOR_ALIGN as u32 - 1;

/// What is cut from word 4 of a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Cut {
    Slot,
    /// The slot of the view's twin, which shows its halves as integers.
    Twin,
    Start,
}

/// What a carrier holds: word 4 of the record, or a part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Held {
    Word,
    Part(Part),
}

/// A place of a table or, without a slot, of the view heap.
type Place = (Option<u8>, u32);

#[derive(Default)]
pub(super) struct RecordLeaves {
    k_high: u32,
    /// The tables read in memory.
    in_memory: FxSet<u8>,
    /// Descriptors nobody needs a slot of.
    addressed: FxSet<ValueId>,
    /// The parts asked of a descriptor, or of one that is chosen from it.
    asked: [FxSet<ValueId>; Part::ALL.len()],
    /// Record words read at entry.
    words: FxMap<(Place, usize), ValueId>,
    /// What stands at entry for a literal place.
    held: FxMap<(Place, Held, DescFlags), ValueId>,
    addresses: FxMap<(u8, u16, DescFlags), ValueId>,
    /// What stands for the entry an index joined from literals names, by slot and index.
    joined: FxMap<(u8, ValueId, Held, DescFlags), ValueId>,
    view_heap: Option<ValueId>,
    zeros: Option<ValueId>,
    roots: FxMap<u8, ValueId>,
    /// By block, or for all blocks if cut from a word read at entry.
    cuts: FxMap<(Option<usize>, ValueId, Cut), ValueId>,
}

impl RecordLeaves {
    pub(super) fn new(host: &HostModule, live: &[bool], k_high: u32) -> Result<Self, V2Error> {
        let asked = Part::ALL.map(|part| asked(host, live, part));
        let (addressed, wanted) = readers(host, live);
        Ok(Self { k_high, in_memory: tables_in_memory(host, wanted)?, addressed, asked, ..Self::default() })
    }

    /// Word `word` of the record at the literal `place`, read once at entry, in memory.
    fn literal_word(&mut self, cx: &mut LeafCx<'_>, place: Place, word: usize) -> Result<ValueId, V2Error> {
        if let Some(&made) = self.words.get(&(place, word)) {
            return Ok(made);
        }
        let op = self.read_op(cx, place, word)?;
        let made = cx.entry_carrier(Ty::U32, Op::Host(op));
        self.words.insert((place, word), made);
        Ok(made)
    }

    fn read_op(&mut self, cx: &mut LeafCx<'_>, (slot, entry): Place, word: usize) -> Result<HostOp, V2Error> {
        Ok(match slot {
            Some(slot) => HostOp::TableWord { slot, entry: near(cx, entry)?, word: word as u8 },
            None => HostOp::HeapWord { base: self.view_heap(cx), index: cx.entry_u32(entry), word: word as u8 },
        })
    }

    /// What a carrier holds of the literal `place`, once at entry.
    fn literal(&mut self, cx: &mut LeafCx<'_>, place: Place, held: Held, flags: DescFlags) -> Result<ValueId, V2Error> {
        if let Some(&made) = self.held.get(&(place, held, flags)) {
            return Ok(made);
        }
        let pushed = place.0.filter(|slot| !self.in_memory.contains(slot));
        // A stride is no word of the plan: it is read in memory, a pushed entry's too. No program of the title is known to need that.
        if let (Some(slot), Held::Part(Part::Stride)) = (pushed, held) {
            tracing::warn!(stage = ?cx.host.module.stage, slot, entry = place.1, "records: stride of a pushed table entry read in memory");
        }
        let key = pushed.and_then(|slot| {
            let (kind, half) = match held {
                Held::Word => (Kind::Slot, 0),
                Held::Part(Part::Stride) => return None,
                Held::Part(Part::Records) => (Kind::Records, 0),
                Held::Part(Part::TitleLow) => (Kind::TitleAddress, 0),
                Held::Part(Part::TitleHigh) => (Kind::TitleAddress, 1),
            };
            Some((slot, kind, half))
        });
        let made = match (key, held) {
            (Some((slot, kind, half)), _) => {
                let entry = near(cx, place.1)?;
                cx.entry_carrier(Ty::U32, Op::Host(HostOp::PushWord { key: PushKey::Plan { slot, entry, kind, half } }))
            }
            (None, Held::Word) => {
                let op = self.read_op(cx, place, WORD_SLOT)?;
                cx.entry_carrier(Ty::U32, Op::Host(op))
            }
            (None, Held::Part(part)) => {
                let mut fault = None;
                let k_high = self.k_high;
                let made = part_of(cx, Spot::Entry, part, k_high, &mut |cx, word| {
                    self.literal_word(cx, place, word).unwrap_or_else(|e| {
                        fault = Some(e);
                        cx.anchor
                    })
                });
                fault.map_or(Ok(made), Err)?
            }
        };
        cx.add_flags(made, flags);
        self.held.insert((place, held, flags), made);
        Ok(made)
    }

    /// What a carrier holds of entry `index` of a table: joined as the index is, where that is one of several literals.
    fn entry(&mut self, cx: &mut LeafCx<'_>, table: (u8, TableBounds), index: ValueId, held: Held, flags: DescFlags) -> Result<ValueId, V2Error> {
        let (slot, bounds) = table;
        if let Some(entry) = const_u32(cx.host, index) {
            // An entry its table does not have is a null view: slot, count and address 0.
            return if matches!(bounds, TableBounds::Static(n) if entry >= n) {
                Ok(cx.entry_u32(NULL_SLOT))
            } else {
                self.literal(cx, (Some(slot), entry), held, flags)
            };
        }
        let key = (slot, index, held, flags);
        if let Some(&made) = self.joined.get(&key) {
            return Ok(made);
        }
        let lost = refuse_at(cx.offset(), refused::COMPUTED_ENTRY);
        let op = cx.host.module.values[index.index()].op.clone();
        let made = cx.unplaced(index, op.clone());
        self.joined.insert(key, made);
        let op = match op {
            Op::Phi(arms) => {
                let block = cx.host.module.blocks.iter().position(|b| b.instructions.contains(&index)).ok_or(lost)?;
                cx.places.put_phi(block, made);
                let arms = arms.into_iter().map(|(edge, arm)| Ok((edge, self.entry(cx, table, arm, held, flags)?)));
                Op::Phi(arms.collect::<Result<_, V2Error>>()?)
            }
            Op::Select { condition, yes, no } => {
                cx.places.put_after(index, made);
                let [yes, no] = [self.entry(cx, table, yes, held, flags)?, self.entry(cx, table, no, held, flags)?];
                Op::Select { condition, yes, no }
            }
            _ => return Err(lost),
        };
        cx.host.module.values[made.index()].op = op;
        cx.add_flags(made, flags);
        Ok(made)
    }

    /// The carrier of `cx.anchor`: its word and the parts its readers ask for, as `held` gives them.
    fn carrier(&mut self, cx: &mut LeafCx<'_>, mut held: impl FnMut(&mut Self, &mut LeafCx<'_>, Held) -> Result<ValueId, V2Error>) -> Result<Carrier, V2Error> {
        let mut carrier = Carrier::of(held(self, cx, Held::Word)?);
        for part in Part::ALL {
            if self.carries(cx.anchor, part) {
                carrier.parts[part as usize] = Some(held(self, cx, Held::Part(part))?);
            }
        }
        Ok(carrier)
    }

    fn view_heap(&mut self, cx: &mut LeafCx<'_>) -> ValueId {
        *self.view_heap.get_or_insert_with(|| cx.at_entry(Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap })))
    }

    /// `cut` of the record word `from`, for all blocks where that is read at entry.
    fn cut(&mut self, cx: &mut LeafCx<'_>, from: ValueId, cut: Cut) -> ValueId {
        let at_entry = cx.places.is_entry_carrier(from);
        let key = ((!at_entry).then(|| cx.places.block()), from, cut);
        if let Some(&made) = self.cuts.get(&key) {
            return made;
        }
        let spot = if at_entry { Spot::Entry } else { Spot::Before(owner_of(cx.host, from)) };
        let int = |cx: &mut LeafCx<'_>, op: IntOp, a: ValueId, k: u32| {
            let k = cx.entry_u32(k);
            spot.make(cx, Ty::U32, Op::Int(op, Args::new(&[a, k])))
        };
        let made = match cut {
            Cut::Slot => int(cx, IntOp::And, from, SLOT_MASK),
            Cut::Twin => {
                let slot = self.cut(cx, from, Cut::Slot);
                int(cx, IntOp::Add, slot, 1)
            }
            Cut::Start => {
                let high = int(cx, IntOp::Lshr, from, START_SHIFT);
                int(cx, IntOp::And, high, START_MASK)
            }
        };
        // What the word's view is known for holds for the slot it is reached by.
        if matches!(cut, Cut::Slot | Cut::Twin) {
            let flags = cx.flags(from);
            cx.add_flags(made, flags);
        }
        self.cuts.insert(key, made);
        made
    }
}

fn near(cx: &LeafCx<'_>, entry: u32) -> Result<u16, V2Error> {
    u16::try_from(entry).map_err(|_| refuse_at(cx.offset(), refused::FAR_ENTRY))
}

impl RecordLeaves {
    /// Type of the carriers of `repr`.
    pub(super) fn word_ty(&self, repr: DescRepr) -> Ty {
        match repr {
            DescRepr::Bda => Ty::U64,
            DescRepr::Slot => Ty::U32,
        }
    }

    /// The carrier of a join's arm that has no descriptor.
    pub(super) fn dead(&mut self, cx: &mut LeafCx<'_>, repr: DescRepr) -> Carrier {
        if repr == DescRepr::Bda {
            // What the host pushes for a root view that is not set.
            let zeros = Op::Host(HostOp::HostBlockAddress { field: HostField::Zeros });
            return Carrier::of(*self.zeros.get_or_insert_with(|| cx.at_entry(Ty::U64, zeros)));
        }
        let word = cx.entry_u32(NULL_SLOT);
        Carrier { word, parts: Part::ALL.map(|part| self.carries(cx.anchor, part).then(|| cx.entry_u32(0))) }
    }

    /// The carrier of `cx.anchor`, entry `index` of the table at root `slot`.
    pub(super) fn table(&mut self, cx: &mut LeafCx<'_>, slot: u8, bounds: TableBounds, index: ValueId, kind: ResourceType) -> Result<Carrier, V2Error> {
        if kind == ResourceType::Sampler {
            return Err(refuse_at(cx.offset(), refused::TABLE_SAMPLER));
        }
        let flags = cx.flags(cx.anchor);
        self.carrier(cx, |leaves, cx, held| {
            let flags = if held == Held::Word { flags } else { DescFlags::NONE };
            leaves.entry(cx, (slot, bounds), index, held, flags)
        })
    }

    /// The carrier of `cx.anchor`, entry `index` of the view or sampler heap.
    pub(super) fn pick(&mut self, cx: &mut LeafCx<'_>, index: ValueId, kind: ResourceType) -> Result<Carrier, V2Error> {
        let (spot, flags) = (Spot::Before(owner_of(cx.host, cx.anchor)), cx.flags(cx.anchor));
        if kind == ResourceType::Sampler {
            // The place in the sampler heap is the slot.
            let word = spot.make(cx, Ty::U32, Op::Host(HostOp::SamplerHeapSlot { index }));
            cx.add_flags(word, flags);
            return Ok(Carrier::of(word));
        }
        if let Some(place) = const_u32(cx.host, index) {
            let place = (None, if place < VIEW_HEAP_PLACES { place } else { NULL_PLACE });
            return self.carrier(cx, |leaves, cx, held| {
                leaves.literal(cx, place, held, if held == Held::Word { flags } else { DescFlags::NONE })
            });
        }
        let (base, places, null) = (self.view_heap(cx), cx.entry_u32(VIEW_HEAP_PLACES), cx.entry_u32(NULL_PLACE));
        let below = Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[index, places]));
        let condition = spot.make(cx, Ty::BOOL, below);
        let index = spot.make(cx, Ty::U32, Op::Select { condition, yes: index, no: null });
        let mut read = |cx: &mut LeafCx<'_>, word: usize| spot.make(cx, Ty::U32, Op::Host(HostOp::HeapWord { base, index, word: word as u8 }));
        let carrier = self.carrier(cx, |leaves, cx, held| {
            Ok(match held {
                Held::Word => read(cx, WORD_SLOT),
                Held::Part(part) => part_of(cx, spot, part, leaves.k_high, &mut read),
            })
        })?;
        cx.add_flags(carrier.word, flags);
        Ok(carrier)
    }

    /// The carrier of `cx.anchor`, the view at root `slot`: its card address. The host answers for the memory behind it.
    pub(super) fn root(&mut self, cx: &mut LeafCx<'_>, slot: u8) -> Carrier {
        let word = *self.roots.entry(slot).or_insert_with(|| {
            let half = |dword: u8| Op::Host(HostOp::PushWord { key: PushKey::Root { slot, dword } });
            let halves = vec![cx.at_entry(Ty::U32, half(0)), cx.at_entry(Ty::U32, half(1))];
            let pair = cx.at_entry(Ty::V(Scalar::U32, 2), Op::Compose(halves));
            cx.entry_carrier(Ty::U64, Op::Bitcast(pair))
        });
        Carrier::of(word)
    }

    /// Whether the carrier of `desc` has `part`.
    pub(super) fn carries(&self, desc: ValueId, part: Part) -> bool {
        self.asked[part as usize].contains(&desc)
    }

    /// Whether every reader of `desc` takes constants by address, so that nobody needs its carrier.
    pub(super) fn only_by_address(&self, desc: ValueId) -> bool {
        self.addressed.contains(&desc)
    }

    /// The card address of the constants `desc` names.
    pub(super) fn constants(&mut self, cx: &mut LeafCx<'_>, desc: ValueId) -> Result<ValueId, V2Error> {
        let (slot, entry) = constant_entry(&cx.host.module, desc).ok_or_else(|| refuse_at(cx.offset(), refused::COMPUTED_ENTRY))?;
        let flags = cx.flags(desc).union(DescFlags::READ_ONLY).union(DescFlags::SHIFT_ZERO);
        if let Some(&made) = self.addresses.get(&(slot, entry, flags)) {
            return Ok(made);
        }
        let halves = if self.in_memory.contains(&slot) {
            let place = (Some(slot), entry.into());
            vec![self.literal_word(cx, place, WORD_ADDRESS)?, self.literal_word(cx, place, WORD_ADDRESS + 1)?]
        } else {
            let half = |half| Op::Host(HostOp::PushWord { key: PushKey::Plan { slot, entry, kind: Kind::Constant, half } });
            vec![cx.at_entry(Ty::U32, half(0)), cx.at_entry(Ty::U32, half(1))]
        };
        let pair = cx.at_entry(Ty::V(Scalar::U32, 2), Op::Compose(halves));
        let made = cx.at_entry(Ty::U64, Op::Bitcast(pair));
        cx.add_flags(made, flags);
        self.addresses.insert((slot, entry, flags), made);
        Ok(made)
    }

    /// The place in set 0.
    pub(super) fn slot(&mut self, cx: &mut LeafCx<'_>, c: Carrier, of: SlotOf) -> ValueId {
        match of {
            SlotOf::View => self.cut(cx, c.word, Cut::Slot),
            SlotOf::Halves => self.cut(cx, c.word, Cut::Twin),
            SlotOf::Sampler => c.word,
        }
    }

    /// Bytes from the storage descriptor's start to the view's; `None` if known to be 0, as for an `unshifted` view.
    pub(super) fn start(&mut self, cx: &mut LeafCx<'_>, c: Carrier, unshifted: bool) -> Option<ValueId> {
        (!unshifted).then(|| self.cut(cx, c.word, Cut::Start))
    }

    pub(super) fn stride(&mut self, cx: &mut LeafCx<'_>, c: Carrier) -> Result<ValueId, V2Error> {
        c.part(Part::Stride).ok_or_else(|| refuse_at(cx.offset(), UNASKED))
    }

    /// The number of records of the raw buffer `c`, as the op of the value that reads it.
    pub(super) fn records(&mut self, cx: &mut LeafCx<'_>, c: Carrier) -> Result<Op, V2Error> {
        // The value itself becomes a copy of the part.
        c.part(Part::Records).map(Op::Bitcast).ok_or_else(|| refuse_at(cx.offset(), UNASKED))
    }

    /// Word `word` of the title's address of `c`, likewise.
    pub(super) fn title_address(&mut self, cx: &mut LeafCx<'_>, c: Carrier, word: u8) -> Result<Op, V2Error> {
        let part = if word == 0 { Part::TitleLow } else { Part::TitleHigh };
        c.part(part).map(Op::Bitcast).ok_or_else(|| refuse_at(cx.offset(), UNASKED))
    }
}

const UNASKED: &str = "a part of a view nobody asked for";

/// The entries `index` may name, if every one of them is a literal.
pub(super) fn literal_entries(host: &HostModule, index: ValueId) -> Option<Vec<u32>> {
    let (mut entries, mut seen, mut work) = (Vec::new(), FxSet::default(), vec![index]);
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        match &host.module.values[v.index()].op {
            Op::Bits(_) => entries.push(const_u32(host, v)?),
            Op::Phi(arms) => work.extend(arms.iter().map(|&(_, arm)| arm)),
            Op::Select { yes, no, .. } => work.extend([*yes, *no]),
            _ => return None,
        }
    }
    Some(entries)
}

/// The part the value `v` asks of a descriptor.
fn asks(host: &HostModule, v: ValueId) -> Option<(ValueId, Part)> {
    match &host.module.values[v.index()].op {
        Op::Mem(a) if a.format.is_none() => match a.address {
            Address::Offset { index: Some(_), .. } => a.descriptor.map(|desc| (desc, Part::Stride)),
            _ => None,
        },
        Op::DescWord { desc, word } => {
            let part = match word {
                DescWord::BufferRecords => Part::Records,
                DescWord::BufferAddress(0) => Part::TitleLow,
                DescWord::BufferAddress(1) => Part::TitleHigh,
                _ => return None,
            };
            Some((*desc, part))
        }
        _ => None,
    }
}

/// The descriptors a live reader asks `part` of, and all they are chosen from.
fn asked(host: &HostModule, live: &[bool], part: Part) -> FxSet<ValueId> {
    let m = &host.module;
    let of_views = |desc: &ValueId| host.mem_meta.desc_repr[desc.index()] == Some(DescRepr::Slot);
    let readers = (0..m.values.len()).filter(|&i| live[i]).filter_map(|i| asks(host, ValueId(i as u32)));
    let mut work: Vec<ValueId> = readers.filter(|&(_, asked)| asked == part).map(|(desc, _)| desc).filter(of_views).collect();
    let mut seen = FxSet::default();
    while let Some(desc) = work.pop() {
        if !seen.insert(desc) {
            continue;
        }
        work.extend(host.high_twin.get(&desc));
        match &m.values[desc.index()].op {
            Op::Select { yes, no, .. } => work.extend([*yes, *no]),
            Op::DescriptorPhi(arms) => work.extend(arms.iter().filter_map(|(_, arm)| match arm {
                DescriptorArm::Bound(desc) => Some(*desc),
                _ => None,
            })),
            _ => {}
        }
    }
    seen
}

/// The descriptors only read as constants by address, and the most the live module may ask of table entries.
fn readers(host: &HostModule, live: &[bool]) -> (FxSet<ValueId>, Vec<Wanted>) {
    let m = &host.module;
    let (mut addressed, mut by_slot, mut wanted) = (FxSet::default(), FxSet::default(), Vec::new());
    let mut of_entries = |desc: ValueId, what: What| {
        if let Op::Descriptor(ResourceProvenance::Table { slot, index, .. }) = m.values[desc.index()].op {
            let entries = literal_entries(host, index).into_iter().flatten().filter_map(|entry| u16::try_from(entry).ok());
            wanted.extend(entries.map(|entry| Wanted { slot, entry, what }));
        }
    };
    for (i, v) in m.values.iter().enumerate().filter(|&(i, _)| live[i]) {
        if let Op::Mem(a) = &v.op
            && let Some(plan) = host.mem_meta.mem_plan.get(&ValueId(i as u32)).filter(|plan| plan.by_address)
            && let (Some(desc), Some(byte)) = (a.descriptor, fixed_byte(m, a))
        {
            let end = 4 * live_dwords(a, plan.live_word_mask, byte).last().map_or(0, |dword| dword + 1);
            of_entries(desc, What::Constant { end });
            addressed.insert(desc);
        } else {
            v.op.for_each_operand(|x| {
                if matches!(m.values[x.index()].ty, Ty::Desc(_)) {
                    by_slot.insert(x);
                }
            });
        }
    }
    for &desc in &by_slot {
        of_entries(desc, What::Slot);
    }
    for (part, what) in [(Part::Records, What::Records), (Part::TitleLow, What::TitleAddress), (Part::TitleHigh, What::TitleAddress)] {
        for desc in asked(host, live, part) {
            of_entries(desc, what);
        }
    }
    addressed.retain(|desc| !by_slot.contains(desc));
    (addressed, wanted)
}

/// The persistent table, and those whose entries do not fit push data.
fn tables_in_memory(host: &HostModule, mut wanted: Vec<Wanted>) -> Result<FxSet<u8>, V2Error> {
    let m = &host.module;
    let refused = |obligation| refuse_at(0, obligation);
    let persistent = m.interface.persistent_table;
    wanted.retain(|w| Some(w.slot) != persistent);
    let side = plan_side(m.stage).ok_or_else(|| refused("no push plan for this stage"))?;
    let roots = root_words(m).map_err(refused)?;
    let left = tables_left_in_memory(side, &roots, &wanted).map_err(|fault| refused(plan_refusal(fault)))?;
    Ok(left.into_iter().chain(persistent).collect())
}
