#[allow(unused_imports)]
use super::*;
use crate::frame::Reached;
use crate::reclaim::HOST;

/// Bytes of title memory the pieces are made from; what two share counts twice.
pub(super) static USED: crate::ramheld::Most = crate::ramheld::Most::new();

impl State {
    /// The piece holding `address`.
    pub(super) fn at(&self, address: u64) -> Option<(&u64, &Piece)> {
        self.pieces.range(..=address).next_back().filter(|(a, p)| address < **a + p.len.max(UNIT))
    }

    /// Live pieces whose system range meets `[a, b)`, by address.
    pub(super) fn meeting(&self, a: usize, b: usize) -> Vec<u64> {
        let mut found = Vec::new();
        for part in a / REACH..=(b.max(a + 1) - 1) / REACH {
            let Some(there) = self.by_system.get(&part) else { continue };
            found.extend(there.iter().copied().filter(|address| self.pieces.get(address).is_some_and(|p| p.meets(a, b))));
        }
        found.sort_unstable();
        found.dedup();
        found
    }

    /// What waited for lists and submissions that are now done is free again, as far as the last [`crate::frame::reap`] knows.
    /// What went with it, for the caller to drop with no lock held.
    pub(super) fn settle(&mut self) -> Gone {
        let finished = crate::host::submissions().1;
        let reached = std::cell::LazyCell::new(|| Reached::of(&HOST, HOST.completed()));
        let mut gone = Gone::default();
        while self.resting.front().is_some_and(|r| r.started <= finished && reached.covers(&r.ticket)) {
            let Some(over) = self.resting.pop_front() else { break };
            add(SETTLED, 1);
            self.rested.bytes -= over.bytes;
            self.rested.longest = self.rested.longest.max(over.since.elapsed());
            if over.copies == Some(self.batch) {
                self.drop_copies(&over.rest, &mut gone);
            }
            match over.rest {
                Rest::Units(slot, first, n) => {
                    if let Some(free) = self.buffers.get_mut(&slot).and_then(|b| b.free.as_mut()) {
                        give(free, first, n);
                    }
                    gone.buffers.extend(self.second_spare());
                }
                Rest::Own(slot) => gone.buffers.extend(self.take_buffer(slot)),
            }
        }
        NEXT_REST.store(self.resting.front().map_or(u64::MAX, |r| r.started), Ordering::Release);
        gone
    }

    /// The last serial of `reclaim::HOST` that a resting piece holding `address` waits for.
    pub(super) fn rest_at(&self, address: u64) -> Option<u64> {
        let (slot, unit) = (slot_of(address), (address - slot_address(slot_of(address))) / UNIT);
        let holds = |resting: &&Resting| match resting.rest {
            Rest::Units(at, first, n) => at == slot && (u64::from(first)..u64::from(first + n)).contains(&unit),
            Rest::Own(at) => (slot_address(at)..slot_address(at) + resting.bytes).contains(&address),
        };
        self.resting.iter().find(holds).map(|resting| resting.ticket.recording())
    }

    /// The copies still queued into the space of `rest` go: no list is left that reads them. All are the released piece's, as the space has been no other's.
    fn drop_copies(&mut self, rest: &Rest, gone: &mut Gone) {
        let (slot, range) = match *rest {
            Rest::Units(slot, first, n) => (slot, u64::from(first) * UNIT..u64::from(first + n) * UNIT),
            Rest::Own(slot) => (slot, 0..u64::MAX),
        };
        let Some(to) = self.buffers.get(&slot).map(|b| b.resource) else { return };
        let before = gone.copies.len();
        gone.copies.extend(self.copies.extract_if(.., |copy| copy.to == to && range.contains(&copy.at)));
        self.bytes = self.bytes.saturating_sub(gone.copies[before..].iter().map(|copy| copy.len).sum());
        DRAINED.notify_all();
    }

    /// The copies queued go to the submission that has just begun. The space of a released piece they go into rests until that is done too.
    pub(super) fn take_copies(&mut self) -> Vec<crate::host::CopyUp> {
        let copies = std::mem::take(&mut self.copies);
        HAS_COPIES.store(false, Ordering::Release);
        if copies.is_empty() {
            return copies;
        }
        let started = crate::host::submissions().0;
        for resting in self.resting.iter_mut().filter(|resting| resting.copies == Some(self.batch)) {
            resting.started = resting.started.max(started);
        }
        NEXT_REST.store(self.resting.front().map_or(u64::MAX, |r| r.started), Ordering::Release);
        self.batch += 1;
        copies
    }

    /// `object` is made again: if it was not ended since it was made, that
    /// piece is not the title's any more.
    pub(super) fn made_again(&mut self, object: usize) {
        if let Some(&old) = self.by_object.get(&object) {
            self.release(old);
            add(REMADE, 1);
        }
    }

    /// Counts a making over bytes of live pieces ([`made_over`]).
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
    pub(super) fn note_over(&self, object: usize, vtable: usize, system: usize, len: usize, bind: u16) {
        let meeting = self.meeting(system, system + len.max(1));
        if meeting.is_empty() {
            return;
        }
        add(OVER_LIVE, 1);
        let twice: usize = meeting
            .iter()
            .filter_map(|a| self.pieces.get(a))
            .map(|p| (system + len).min(p.system + p.used).saturating_sub(system.max(p.system)))
            .max()
            .unwrap_or(0);
        add(OVER_BYTES, twice as u64);
        #[cfg(feature = "diagnostics")]
        for old in &meeting {
            if let Some(p) = self.pieces.get(old) {
                made_over(*old, p, self.next_id, object, vtable, system, len, bind);
            }
        }
    }

    /// A piece of `len` bytes at `system` (`plen` bytes of room at `slot` + `offset`) entered for `object`: its address and making.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn enter(
        &mut self,
        object: usize,
        slot: u32,
        offset: u64,
        system: usize,
        len: usize,
        bind: u16,
        kind: Kind,
        plen: u64,
    ) -> (u64, u64) {
        let address = slot_address(slot) + offset;
        self.next_id += 1;
        let id = self.next_id;
        USED.add(len as u64);
        let there = self.pieces.insert(
            address,
            Piece {
                id,
                slot,
                offset,
                len: plen,
                system,
                used: len,
                object,
                bind,
                kind,
                written: false,
                copies: None,
                #[cfg(feature = "diagnostics")]
                bound: false,
            },
        );
        if let Some(there) = there {
            USED.sub(there.used as u64);
        }
        stale::live(address, plen, true);
        for part in system / REACH..=(system + len.max(1) - 1) / REACH {
            self.by_system.entry(part).or_default().push(address);
        }
        self.by_object.insert(object, address);
        (address, id)
    }

    /// Whether the piece `id` at `address` is still live.
    fn live(&self, address: u64, id: u64) -> bool {
        self.pieces.get(&address).is_some_and(|p| p.id == id)
    }

    /// `fill` is owed: kept, joined with an owed fill of the same piece whose bytes it touches. False (and not kept) if its piece is gone.
    pub(super) fn owe(&mut self, fill: Owed) -> bool {
        if !self.live(fill.address, fill.id) {
            return false;
        }
        let end = fill.system + fill.len;
        let touching = self
            .owed
            .iter_mut()
            .find(|o| o.address == fill.address && o.id == fill.id && o.system <= end && fill.system <= o.system + o.len);
        match touching {
            Some(o) => {
                let from = o.system.min(fill.system);
                let to = (o.system + o.len).max(end);
                o.at = o.at.min(fill.at);
                o.system = from;
                o.len = to - from;
            }
            None => self.owed.push(fill),
        }
        OWED_LEN.store(self.owed.len(), Ordering::Release);
        true
    }

    /// The fills owed whose pieces are still live; they stay owed until each is queued ([`State::settle_owed`]).
    pub(super) fn owed_now(&mut self) -> Vec<Owed> {
        let mut owed = std::mem::take(&mut self.owed);
        owed.retain(|o| self.live(o.address, o.id));
        self.owed = owed.clone();
        OWED_LEN.store(self.owed.len(), Ordering::Release);
        owed
    }

    /// `copy` into the piece at `address` waits for the next submission, published to `take` by `HAS_COPIES`.
    pub(super) fn queue(&mut self, address: u64, copy: crate::host::CopyUp) {
        if let Some(piece) = self.pieces.get_mut(&address) {
            piece.copies = Some(self.batch);
        }
        self.copies.push(copy);
        HAS_COPIES.store(true, Ordering::Release);
    }

    /// `fill`, owed exactly so, is queued as `copy` before it leaves the owed list, so a submission that reads `OWED_LEN` 0 reads `HAS_COPIES` set; `copy` back if `fill` is not owed so (queued by another retrier, joined with a later fill, or its piece gone).
    pub(super) fn settle_owed(&mut self, fill: Owed, copy: crate::host::CopyUp) -> Result<(), crate::host::CopyUp> {
        let Some(i) = self.owed.iter().position(|o| *o == fill) else { return Err(copy) };
        self.queue(fill.address, copy);
        self.owed.remove(i);
        OWED_LEN.store(self.owed.len(), Ordering::Release);
        Ok(())
    }

    /// The piece at `address` is released: it is no address's, object's or
    /// system copy's any more, no owed fill goes up for it, and its space rests
    /// ([`Resting`]): an ask at its address still finds the buffer. Takes
    /// leaf locks only, waits for nothing and ends nothing.
    pub(super) fn release(&mut self, address: u64) {
        let Some(p) = self.pieces.remove(&address) else { return };
        USED.sub(p.used as u64);
        stale::live(address, p.len, false);
        if !self.owed.is_empty() {
            self.owed.retain(|o| o.address != address || o.id != p.id);
            OWED_LEN.store(self.owed.len(), Ordering::Release);
        }
        for part in p.system / REACH..=(p.system + p.used.max(1) - 1) / REACH {
            if let Some(there) = self.by_system.get_mut(&part) {
                there.retain(|&a| a != address);
                if there.is_empty() {
                    self.by_system.remove(&part);
                }
            }
        }
        if self.by_object.get(&p.object) == Some(&address) {
            self.by_object.remove(&p.object);
        }
        let own = self.buffers.get(&p.slot).is_some_and(|b| b.free.is_none());
        let rest = if own { Rest::Own(p.slot) } else { Rest::Units(p.slot, (p.offset / UNIT) as u32, (p.len / UNIT) as u32) };
        let started = crate::host::submissions().0;
        self.resting.push_back(Resting { started, ticket: crate::frame::ticket(), since: Instant::now(), bytes: p.len, copies: p.copies, rest });
        NEXT_REST.store(self.resting.front().map_or(u64::MAX, |r| r.started), Ordering::Release);
        let rested = &mut self.rested;
        rested.bytes += p.len;
        rested.most = (rested.most.0.max(self.resting.len()), rested.most.1.max(rested.bytes));
    }
}

impl Cuts for State {
    type Made = Made;
    type Cut = Cut;

    fn making(&mut self) -> &mut Option<Making> {
        &mut self.upload_making
    }

    /// `len` bytes of upload memory, cut from the current upload buffer, or
    /// what must be made first. `made`, memory made for an earlier [`Lacks`]
    /// of the same `len`: an upload buffer
    /// replaces the current one only if that still lacks room. What is not
    /// used any more (the made buffer, or the one it replaced) is handed
    /// back, to be let go after the lock.
    fn cut(&mut self, len: u64, made: Option<Made>) -> Result<(Cut, Option<Made>), Lacks> {
        if own_upload(len) {
            return Err(Lacks::Own(len));
        }
        let len16 = len.next_multiple_of(16);
        let spare = if self.upload.as_ref().is_none_or(|a| a.used + len16 > UPLOAD) {
            match made {
                Some(Made::Upload(a)) => self.upload.replace(a).map(Made::Upload),
                _ => return Err(Lacks::Block),
            }
        } else {
            made
        };
        let a = self.upload.as_mut().ok_or(Lacks::Block)?;
        let at = a.used;
        a.used += len16;
        // SAFETY: inside the upload buffer's mapping (`UPLOAD` bytes).
        Ok(((a.buffer.clone(), at, unsafe { a.data.add(at as usize) }), spare))
    }

    fn own(made: Made) -> Option<Cut> {
        match made {
            Made::Own(buffer, data) => Some((buffer, 0, data)),
            Made::Upload(_) => None,
        }
    }

    fn unused(made: &Made) -> bool {
        matches!(made, Made::Upload(a) if a.used == 0)
    }
}
