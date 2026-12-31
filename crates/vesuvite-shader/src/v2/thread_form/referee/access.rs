//! Memory and the other effects of a referee's run.
use super::Oddity;
use super::arith::low;
use super::machine::{Deed, Go, Fault, Machine, Runner, WAVE};
use super::world::{Doing, Place, SHARED, Touch, atomic, commutes, mix, spread};
use crate::v2::ir::{Address, ImageOp, IoAccess, IoOp, LodMode, MemAccess, MemOp, MemSpace, Ty, ValueId};

pub(super) fn shared(a: &MemAccess) -> bool {
    a.space == MemSpace::Lds
}

/// Buffers, images and everything else other groups can see.
pub(super) fn outward(a: &MemAccess) -> bool {
    !matches!(a.space, MemSpace::Lds | MemSpace::Private | MemSpace::CodeConst)
}

/// A load that runs for every lane, whatever its lane set says.
fn for_everyone(a: &MemAccess) -> bool {
    a.space == MemSpace::Scalar || a.space == MemSpace::CodeConst && a.guard.is_none()
}

/// What one lane's access reaches.
enum Spot {
    Bytes { object: u64, at: u64 },
    Texel(Place),
    /// A result made of the operands and, for an image, of all that was written to it.
    Made { of: Option<u64> },
}

/// Who runs an access, for the notes on it.
#[derive(Clone, Copy)]
struct Turn {
    lane: usize,
    /// How often this thread has run the instruction, where that matters.
    count: u32,
    pass: Option<u32>,
    offset: u32,
    watched: bool,
}

impl Machine<'_> {
    fn spots(&self, r: &Runner, a: &MemAccess, k: usize) -> Go<[Option<Spot>; 2]> {
        let m = self.m;
        let number = |v: ValueId| r.wide(&self.plan, m, v, k);
        let view = |space: u64| a.descriptor.map_or(mix(space, 1), |d| self.gather(r, 2, d, k));
        let one = |s: Spot| Ok([Some(s), None]);
        match &a.address {
            Address::Lds { address, offsets } => {
                let at = |i: usize| Spot::Bytes { object: SHARED, at: u64::from((number(*address) as u32).wrapping_add(u32::from(offsets[i]))) };
                Ok([Some(at(0)), pair(m, a).then(|| at(1))])
            }
            Address::Offset { index, offset, soffset, constant } => {
                let sum = [offset, soffset].into_iter().flatten().fold(*constant as u32, |s, &v| s.wrapping_add(number(v) as u32));
                let mut object = view(3 + a.space as u64);
                if a.space == MemSpace::Private {
                    object = mix(object, u64::from(r.thread(k)));
                }
                if let Some(i) = index {
                    object = mix(object, number(*i));
                }
                if a.space == MemSpace::CodeConst {
                    return one(Spot::Made { of: None });
                }
                one(match a.format {
                    Some(_) => Spot::Texel(Place { object: mix(object, 5), at: u64::from(sum) }),
                    None => Spot::Bytes { object, at: u64::from(sum) },
                })
            }
            Address::Pointer { .. } if a.space == MemSpace::CodeConst => one(Spot::Made { of: None }),
            Address::Pointer { address, offset, constant } => {
                let at = number(*address).wrapping_add(offset.map_or(0, number)).wrapping_add(*constant as i64 as u64);
                one(Spot::Bytes { object: 6, at })
            }
            Address::Image { coords, lod, .. } => {
                let object = view(7);
                match a.op {
                    MemOp::Image(ImageOp::Load { mip } | ImageOp::Store { mip }) => {
                        let at = coords.iter().chain(lod.iter().filter(|_| mip)).fold(8, |h, &c| self.gather(r, h, c, k));
                        one(Spot::Texel(Place { object, at }))
                    }
                    MemOp::Load | MemOp::Store | MemOp::Atomic { .. } => {
                        let at = coords.iter().fold(8, |h, &c| self.gather(r, h, c, k));
                        one(Spot::Texel(Place { object, at }))
                    }
                    MemOp::Image(ImageOp::GetResinfo | ImageOp::GetLod) => one(Spot::Made { of: None }),
                    _ => one(Spot::Made { of: Some(object) }),
                }
            }
            Address::None | Address::Ray(_) => one(Spot::Made { of: None }),
            Address::BufferSlot { .. } => Err(Fault::Unknown("a host buffer slot".to_string())),
        }
    }

    fn note(&mut self, r: &Runner, turn: Turn, p: Place, bytes: u8, doing: Doing) {
        if !turn.watched {
            return;
        }
        let thread = r.thread(turn.lane);
        let who = if self.solo() { thread } else { r.wave };
        let t = Touch { who, pass: turn.pass, bytes, doing, offset: turn.offset };
        let mut clashes: Vec<Touch> = Vec::new();
        self.memory.touch(p, t, |o| clashes.push(*o));
        let writes = |x: &Touch| matches!(x.doing, Doing::Write { .. });
        for o in clashes {
            let one_pass = t.pass.is_some() && t.pass == o.pass;
            if !self.solo() {
                // Waves have no order, and neither have the lanes of one store to a buffer or an image.
                if o.who != t.who {
                    self.ran.by_waves.insert(p);
                    self.ran.open.insert(p);
                } else if one_pass && writes(&o) && writes(&t) && p.object != SHARED {
                    self.ran.open.insert(p);
                }
                continue;
            }
            if o.who == t.who {
                continue;
            }
            let one_wave = o.who / WAVE as u32 == t.who / WAVE as u32;
            // Lanes of one store may win in any order, two instructions of their wave may not.
            let waves = self.wave.as_ref().is_some_and(|w| w.ran.by_waves.contains(&p));
            if self.free.contains(&p) && (waves || one_pass || !one_wave) {
                self.ran.excused += 1;
                self.ran.blind += usize::from(one_wave && !one_pass);
                continue;
            }
            // Lanes of one atomic: the values it returns are judged as they are.
            if one_wave && one_pass && !(writes(&o) && writes(&t)) {
                continue;
            }
            let what = if !one_wave { "race of waves" } else if one_pass { "last lane" } else { "order" };
            let place = if p.object == SHARED { format!("shared byte {:#x}", p.at * 4) } else { format!("place {:x}/{:x}", p.object, p.at) };
            let detail = format!("thread {} {} @{:#x} and thread {} {} @{:#x}, {place}, no barrier between", o.who, say(o.doing), o.offset, t.who, say(t.doing), t.offset);
            self.odd(Oddity { what, offset: t.offset as usize, thread, detail });
        }
    }

    /// The word at `p` as this lane finds it.
    fn see(&mut self, r: &Runner, turn: Turn, p: Place, bytes: u8) -> u32 {
        self.note(r, turn, p, bytes, Doing::Read);
        if self.free.contains(&p) {
            // One answer for the wave: its lanes ask in one instruction.
            let h = [p.object, p.at, u64::from(r.wave), u64::from(turn.offset), u64::from(turn.count)].into_iter().fold(9, mix);
            return self.inputs.word(h, mix(p.object, p.at & 15));
        }
        self.memory.read(self.inputs, p)
    }

    fn change(&mut self, r: &Runner, turn: Turn, p: Place, bytes: u8, word: u32) {
        let old = self.memory.read(self.inputs, p);
        let keep = !spread(bytes);
        let new = old & keep | word & !keep;
        self.note(r, turn, p, bytes, Doing::Write { word: word & !keep, silent: new == old });
        self.memory.write(p, new);
    }

    /// Bytes of shared memory an access of `turn` may reach: the guest never sees what the thread form added.
    fn reach(&self, offset: u32) -> u64 {
        let bytes = match &self.wave {
            Some(w) if self.own_shared.binary_search(&offset).is_ok() => w.module.lds_bytes,
            _ => self.m.lds_bytes,
        };
        u64::from(bytes / 4)
    }

    /// The dwords of `bytes` at `at`, or none where shared memory ends before them.
    fn dwords(&self, object: u64, at: u64, bytes: u32, offset: u32) -> Option<std::ops::Range<u64>> {
        let first = at >> 2;
        let last = first + u64::from(bytes.div_ceil(4));
        (object != SHARED || last <= self.reach(offset)).then_some(first..last)
    }

    pub(super) fn access(&mut self, r: &mut Runner, id: ValueId, a: &MemAccess) -> Go<()> {
        let m = self.m;
        let (offset, tag) = (m.values[id.index()].offset as u32, self.plan.tag[id.index()]);
        let pass = if self.solo() {
            None
        } else {
            self.seq += 1;
            Some(self.seq)
        };
        let volatile = m.values[id.index()].op.traits().volatile;
        let watched = self.plan.watched[id.index()];
        let result = a.result.and_then(Ty::bits).unwrap_or(0);
        let bits = if result > 0 { result } else { a.data.as_slice().first().and_then(|d| m.values[d.index()].ty.bits()).unwrap_or(32) };
        let bytes = if a.flags.byte { 1 } else { bits / 8 };
        // Every lane of one load reads what was there before it.
        for k in 0..r.lanes {
            (0..result.div_ceil(32)).for_each(|w| r.put(&self.plan, id, w, k, 0));
            let active = r.bit(&self.plan, a.lanes.0, k);
            let runs = active || !volatile && for_everyone(a);
            if !runs || a.guard.is_some_and(|g| r.word(&self.plan, g, 0, k) & 1 == 0) {
                continue;
            }
            let counts = active && (watched || matches!(a.op, MemOp::Atomic { .. }));
            let count = if counts { r.turn(k, offset) } else { 0 };
            let key = (r.thread(k), offset, count);
            let pass = match &self.wave {
                Some(w) => w.ran.passes.get(&key).copied(),
                None => {
                    if counts && watched {
                        self.ran.passes.extend(pass.map(|p| (key, p)));
                    }
                    pass
                }
            };
            let turn = Turn { lane: k, count: if for_everyone(a) { 0 } else { count }, pass, offset, watched: counts && watched };
            if volatile && !self.ours(offset, a) {
                self.did(r, id, k);
            }
            for (i, spot) in self.spots(r, a, k)?.into_iter().enumerate() {
                let Some(spot) = spot else { continue };
                let part = if pair(m, a) { bytes / 2 } else { bytes };
                let skip = i as u32 * part / 4;
                match a.op {
                    MemOp::Load | MemOp::Image(ImageOp::Load { .. }) => self.load(r, id, turn, &spot, part, skip, result, k),
                    MemOp::Store | MemOp::Image(ImageOp::Store { .. }) => self.store(r, a, turn, &spot, part, skip, k),
                    MemOp::Atomic { op, returns } => {
                        let data: Vec<u64> = a.data.as_slice().iter().map(|&d| r.wide(&self.plan, m, d, k)).collect();
                        let two = bytes == 8;
                        let place = match spot {
                            Spot::Texel(p) => p,
                            Spot::Bytes { object, at } => match self.dwords(object, at, bytes, offset) {
                                Some(d) => Place { object, at: d.start },
                                None => continue,
                            },
                            Spot::Made { .. } => return Err(Fault::Unknown(format!("atomic without a place @{offset:#x}"))),
                        };
                        let high = Place { at: place.at + 1, ..place };
                        self.note(r, turn, place, 0xf, Doing::Atomic { op, returns });
                        let mut old = u64::from(self.memory.read(self.inputs, place));
                        if two {
                            self.note(r, turn, high, 0xf, Doing::Atomic { op, returns });
                            old |= u64::from(self.memory.read(self.inputs, high)) << 32;
                        }
                        // The card gives the lanes of one buffer atomic their turns in any order, so the result is a guess both runs share.
                        let guest_order = place.object == SHARED && !self.free.contains(&place);
                        let new = if guest_order || commutes(op) {
                            atomic(op, if two { 64 } else { 32 }, old, &data)
                        } else {
                            old.wrapping_add(data.iter().fold(mix(10, op as u64), |h, &d| mix(h, d))) & low(if two { 64 } else { 32 })
                        };
                        self.memory.write(place, new as u32);
                        if two {
                            self.memory.write(high, (new >> 32) as u32);
                        }
                        if returns {
                            for w in 0..result.div_ceil(32) {
                                let x = if guest_order {
                                    (old >> (32 * w)) as u32
                                } else {
                                    let h = [place.object, place.at, u64::from(key.0), u64::from(offset), u64::from(count), u64::from(w)].into_iter().fold(11, mix);
                                    self.inputs.word(h, mix(place.object, 11))
                                };
                                r.put(&self.plan, id, w, k, x);
                            }
                        }
                    }
                    MemOp::Image(_) | MemOp::Bvh => {
                        let Spot::Made { of } = spot else { return Err(Fault::Unknown(format!("image operation with a place @{offset:#x}"))) };
                        let seen = of.map_or(0, |o| self.memory.versions.get(&o).copied().unwrap_or(0));
                        let mut h = self.asks(r, id, k, mix(tag, seen));
                        if quad(&a.op) {
                            // The slope comes from the four lanes of the quad.
                            let lane = r.first as usize + k;
                            let there = (lane & !3..(lane & !3) + 4).filter_map(|l| l.checked_sub(r.first as usize)).filter(|&l| l < r.lanes);
                            h = there.fold(h, |h, l| self.asks(r, id, l, h));
                        }
                        self.fill(r, id, h, result, k);
                    }
                }
            }
        }
        Ok(())
    }

    /// Shared memory the thread form added for itself.
    fn ours(&self, offset: u32, a: &MemAccess) -> bool {
        self.solo() && shared(a) && self.own_shared.binary_search(&offset).is_err()
    }

    /// Everything but the order, the lanes and the guard that goes into `id`.
    fn asks(&self, r: &Runner, id: ValueId, k: usize, h: u64) -> u64 {
        let mut h = h;
        self.m.values[id.index()].op.for_each_operand(|o| {
            if !matches!(self.m.values[o.index()].ty, Ty::Effect | Ty::Mask) {
                h = self.gather(r, h, o, k);
            }
        });
        h
    }

    fn fill(&self, r: &mut Runner, id: ValueId, h: u64, bits: u32, k: usize) {
        for w in 0..bits.div_ceil(32) {
            let x = self.inputs.word(mix(h, u64::from(w)), mix(self.plan.tag[id.index()], u64::from(w)));
            r.put(&self.plan, id, w, k, x & low((bits - 32 * w).min(32)) as u32);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn load(&mut self, r: &mut Runner, id: ValueId, turn: Turn, spot: &Spot, bytes: u32, skip: u32, result: u32, k: usize) {
        match *spot {
            Spot::Bytes { object, at } => {
                let Some(dwords) = self.dwords(object, at, bytes, turn.offset) else { return };
                if bytes < 4 {
                    let covers = (low(bytes) as u8) << (at & 3);
                    let word = self.see(r, turn, Place { object, at: dwords.start }, covers & 0xf);
                    r.put(&self.plan, id, 0, k, word >> (8 * (at & 3)) & low(8 * bytes) as u32);
                    return;
                }
                for (w, at) in dwords.enumerate() {
                    let word = self.see(r, turn, Place { object, at }, 0xf);
                    r.put(&self.plan, id, skip + w as u32, k, word);
                }
            }
            Spot::Texel(p) => {
                let state = self.see(r, turn, p, 0xf);
                let h = [p.object, p.at, u64::from(state)].into_iter().fold(self.plan.tag[id.index()], mix);
                self.fill(r, id, h, result, k);
            }
            Spot::Made { .. } => {
                let h = self.asks(r, id, k, self.plan.tag[id.index()]);
                self.fill(r, id, h, result, k);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn store(&mut self, r: &Runner, a: &MemAccess, turn: Turn, spot: &Spot, bytes: u32, skip: u32, k: usize) {
        let Some(&data) = a.data.as_slice().first() else { return };
        match *spot {
            Spot::Bytes { object, at } => {
                let Some(dwords) = self.dwords(object, at, bytes, turn.offset) else { return };
                if bytes < 4 {
                    let covers = (low(bytes) as u8) << (at & 3);
                    let word = r.word(&self.plan, data, 0, k) << (8 * (at & 3));
                    return self.change(r, turn, Place { object, at: dwords.start }, covers & 0xf, word);
                }
                for (w, at) in dwords.enumerate() {
                    let word = r.word(&self.plan, data, skip + w as u32, k);
                    self.change(r, turn, Place { object, at }, 0xf, word);
                }
            }
            Spot::Texel(p) => {
                let state = a.data.as_slice().iter().fold(12 + u64::from(a.dmask), |h, &d| self.gather(r, h, d, k)) as u32;
                let old = self.memory.read(self.inputs, p);
                self.change(r, turn, p, 0xf, state);
                let version = self.memory.versions.entry(p.object).or_insert(0);
                *version ^= mix(p.at, u64::from(old)) ^ mix(p.at, u64::from(state));
            }
            Spot::Made { .. } => {}
        }
    }

    /// Writes down what lane `k` does with `id`.
    fn did(&mut self, r: &Runner, id: ValueId, k: usize) {
        let v = &self.m.values[id.index()];
        let mut words = Vec::new();
        v.op.for_each_operand(|o| {
            let ty = self.m.values[o.index()].ty;
            if !matches!(ty, Ty::Effect | Ty::Mask) {
                let n = if matches!(ty, Ty::Desc(_)) { 2 } else { ty.bits().unwrap_or(32).div_ceil(32) };
                words.extend((0..n).map(|w| r.word(&self.plan, o, w, k)));
            }
        });
        let deed = Deed { offset: v.offset as u32, tag: self.plan.tag[id.index()], words: words.into() };
        self.ran.deeds[r.thread(k) as usize].push(deed);
    }

    pub(super) fn outward(&mut self, r: &mut Runner, id: ValueId, io: &IoAccess) -> Go<()> {
        match &io.op {
            IoOp::GsAllocReq { vertices, primitives } => {
                let counts = [*vertices, *primitives].map(|v| r.word(&self.plan, v, 0, 0));
                self.ran.counts.push((r.thread(0), counts));
            }
            IoOp::Export { .. } => {
                for k in 0..r.lanes {
                    if r.bit(&self.plan, io.lanes.0, k) && io.guard.is_none_or(|g| r.word(&self.plan, g, 0, k) & 1 != 0) {
                        self.did(r, id, k);
                    }
                }
            }
            op => return Err(Fault::Unknown(format!("{op:?} @{:#x}", self.m.values[id.index()].offset))),
        }
        Ok(())
    }
}

fn say(d: Doing) -> &'static str {
    match d {
        Doing::Read => "reads",
        Doing::Write { .. } => "writes",
        Doing::Atomic { .. } => "counts",
    }
}

/// `ds_read2`/`ds_write2`: two elements at two places.
fn pair(m: &crate::v2::ir::Module, a: &MemAccess) -> bool {
    let two = |t: Option<Ty>| matches!(t, Some(Ty::V(_, 2)));
    matches!(a.address, Address::Lds { .. })
        && match a.op {
            MemOp::Load => two(a.result),
            MemOp::Store => two(a.data.as_slice().first().map(|d| m.values[d.index()].ty)),
            _ => false,
        }
}

fn quad(op: &MemOp) -> bool {
    matches!(
        op,
        MemOp::Image(ImageOp::Sample { lod: LodMode::Implicit | LodMode::Bias, .. } | ImageOp::Gather4 { lod: LodMode::Implicit | LodMode::Bias, .. } | ImageOp::GetLod)
    )
}
