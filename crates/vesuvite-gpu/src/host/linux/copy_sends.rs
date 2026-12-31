#[allow(unused_imports)]
use super::*;
use crate::texevents::losses::{Loss, lost};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CopyRun {
    to: BufferId,
    at: u64,
    from: BufferId,
    offset: u64,
    len: u64,
}

/// Copies by level: no copy of a level touches bytes another copy of the same level writes, so a level records with no barrier inside and one copy barrier goes between levels.
#[derive(Debug, Default, PartialEq, Eq)]
struct CopyPlan {
    levels: Vec<Vec<CopyRun>>,
    deduped: u64,
    coalesced: u64,
}

/// The memory a copy touches: a buffer of its own, or the alias pool, whose buffers may share any bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Backing {
    Buf(BufferId),
    Pool,
}

#[derive(Clone, Copy, Debug)]
struct Planned {
    to: BufferId,
    pooled: bool,
    from: BufferId,
    offset: u64,
    at: u64,
    len: u64,
}

impl Planned {
    fn written(&self) -> (Backing, u64, u64) {
        if self.pooled {
            (Backing::Pool, 0, u64::MAX)
        } else {
            (Backing::Buf(self.to), self.at, self.at.saturating_add(self.len))
        }
    }

    fn read(&self) -> (Backing, u64, u64) {
        (Backing::Buf(self.from), self.offset, self.offset.saturating_add(self.len))
    }

    /// The bytes written and read, each of its buffer.
    fn sides(&self) -> [Side; 2] {
        [side(self.to, self.at, self.len), side(self.from, self.offset, self.len)]
    }

    fn run(&self) -> CopyRun {
        CopyRun { to: self.to, at: self.at, from: self.from, offset: self.offset, len: self.len }
    }

    fn end(&self) -> u64 {
        self.at.saturating_add(self.len)
    }
}

/// Disjoint byte intervals `(start, end, level)` sorted by `start`, each holding the highest level that touched it.
#[derive(Debug, Default)]
struct IntervalMaxMap {
    intervals: Vec<(u64, u64, u32)>,
}

impl IntervalMaxMap {
    fn clear(&mut self) {
        self.intervals.clear();
    }

    fn max_over(&self, start: u64, end: u64) -> Option<u32> {
        if start >= end || self.intervals.is_empty() {
            return None;
        }
        let mut i = self.intervals.partition_point(|&(_, e, _)| e <= start);
        let mut best: Option<u32> = None;
        while let Some(&(s, _, l)) = self.intervals.get(i) {
            if s >= end {
                break;
            }
            best = Some(best.map_or(l, |b| b.max(l)));
            i += 1;
        }
        best
    }

    fn paint_max(&mut self, start: u64, end: u64, level: u32, scratch: &mut Vec<(u64, u64, u32)>) {
        if start >= end {
            return;
        }
        if let Some(last) = self.intervals.last_mut() {
            if start >= last.1 {
                if start == last.1 && last.2 == level {
                    last.1 = end;
                } else {
                    self.intervals.push((start, end, level));
                }
                return;
            }
        } else {
            self.intervals.push((start, end, level));
            return;
        }
        let lo = self.intervals.partition_point(|&(_, e, _)| e <= start);
        let mut hi = lo;
        while hi < self.intervals.len() && self.intervals[hi].0 < end {
            hi += 1;
        }
        let merge_lo = if lo > 0 && self.intervals[lo - 1].1 == start { lo - 1 } else { lo };
        let merge_hi = if hi < self.intervals.len() && self.intervals[hi].0 == end { hi + 1 } else { hi };
        scratch.clear();
        let mut push_coalesced = |s: u64, e: u64, l: u32| {
            if s >= e {
                return;
            }
            if let Some(prev) = scratch.last_mut()
                && prev.1 == s
                && prev.2 == l
            {
                prev.1 = e;
            } else {
                scratch.push((s, e, l));
            }
        };
        if merge_lo < lo {
            let (s, e, l) = self.intervals[merge_lo];
            push_coalesced(s, e, l);
        }
        let mut cur = start;
        for &(s, e, l) in &self.intervals[lo..hi] {
            if s < start {
                push_coalesced(s, start, l);
            }
            let a = s.max(start);
            let b = e.min(end);
            if cur < a {
                push_coalesced(cur, a, level);
            }
            push_coalesced(a, b, l.max(level));
            cur = b;
            if e > end {
                push_coalesced(end, e, l);
            }
        }
        if cur < end {
            push_coalesced(cur, end, level);
        }
        if merge_hi > hi {
            let (s, e, l) = self.intervals[hi];
            push_coalesced(s, e, l);
        }
        self.intervals.splice(merge_lo..merge_hi, scratch.iter().copied());
    }
}

/// Sorted, merged half-open byte ranges `[from, to)` stored in a flat vector for zero-alloc reuse.
#[derive(Debug, Default)]
struct FlatSpans {
    spans: Vec<(u64, u64)>,
}

impl FlatSpans {
    fn clear(&mut self) {
        self.spans.clear();
    }

    fn covers(&self, from: u64, to: u64) -> bool {
        let i = self.spans.partition_point(|&(a, _)| a <= from);
        i > 0 && self.spans[i - 1].1 >= to
    }

    fn add(&mut self, mut from: u64, mut to: u64) {
        let lo = self.spans.partition_point(|&(_, b)| b < from);
        let mut hi = lo;
        while hi < self.spans.len() && self.spans[hi].0 <= to {
            from = from.min(self.spans[hi].0);
            to = to.max(self.spans[hi].1);
            hi += 1;
        }
        if lo == hi {
            self.spans.insert(lo, (from, to));
        } else {
            self.spans[lo] = (from, to);
            if hi > lo + 1 {
                self.spans.drain(lo + 1..hi);
            }
        }
    }
}

struct PlanSummary {
    level_count: usize,
    deduped: u64,
    coalesced: u64,
}

struct CopyPlannerScratch {
    entries: Vec<Planned>,
    kept: Vec<Planned>,
    order: Vec<usize>,
    candidates: Vec<usize>,
    keep: Vec<bool>,
    new_index: Vec<usize>,
    free: Vec<bool>,
    level: Vec<u32>,
    members: Vec<usize>,
    reads: BufferBytes,
    written: BufferBytes,
    last_reaching_max: FastMap<BufferId, usize>,
    spans: FlatSpans,
    writes: FastMap<Backing, IntervalMaxMap>,
    read_at: FastMap<Backing, IntervalMaxMap>,
    free_maps: Vec<IntervalMaxMap>,
    single_writes: IntervalMaxMap,
    interval_tmp: Vec<(u64, u64, u32)>,
    levels: Vec<Vec<CopyRun>>,
    batcher: CopyRegionBatcher,
}

impl CopyPlannerScratch {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            kept: Vec::new(),
            order: Vec::new(),
            candidates: Vec::new(),
            keep: Vec::new(),
            new_index: Vec::new(),
            free: Vec::new(),
            level: Vec::new(),
            members: Vec::new(),
            reads: BufferBytes::default(),
            written: BufferBytes::default(),
            last_reaching_max: FastMap::default(),
            spans: FlatSpans::default(),
            writes: FastMap::default(),
            read_at: FastMap::default(),
            free_maps: Vec::new(),
            single_writes: IntervalMaxMap::default(),
            interval_tmp: Vec::new(),
            levels: Vec::new(),
            batcher: CopyRegionBatcher::new(),
        }
    }

    fn recycle_maps(&mut self) {
        for (_, mut m) in self.writes.drain() {
            m.clear();
            if self.free_maps.len() < 256 {
                self.free_maps.push(m);
            }
        }
        for (_, mut m) in self.read_at.drain() {
            m.clear();
            if self.free_maps.len() < 256 {
                self.free_maps.push(m);
            }
        }
    }

    fn prepare_levels(&mut self, count: usize) {
        if self.levels.len() < count {
            self.levels.resize_with(count, Vec::new);
        }
        for runs in &mut self.levels[..count] {
            runs.clear();
        }
    }
}

thread_local! {
    static PLANNER_SCRATCH: std::cell::RefCell<CopyPlannerScratch> =
        std::cell::RefCell::new(CopyPlannerScratch::new());
}

/// A copy within one buffer whose source and destination overlap, as memmove-ordered chunks no longer than their distance.
fn split_self_copy(e: Planned, out: &mut Vec<Planned>) {
    let d = e.at.abs_diff(e.offset);
    if d >= e.len {
        out.push(e);
        return;
    }
    let chunk = |start: u64, end: u64| Planned { offset: e.offset + start, at: e.at + start, len: end - start, ..e };
    if e.at < e.offset {
        let mut start = 0;
        while start < e.len {
            let end = start.saturating_add(d).min(e.len);
            out.push(chunk(start, end));
            start = end;
        }
    } else {
        let mut end = e.len;
        while end > 0 {
            let start = end.saturating_sub(d);
            out.push(chunk(start, end));
            end = start;
        }
    }
}

/// Plans `specs` into `scratch.levels[..summary.level_count]`, reusing all scratch buffers across calls.
fn plan_copy_levels_into(specs: &[CopySpec], scratch: &mut CopyPlannerScratch) -> PlanSummary {
    let mut deduped = 0u64;
    scratch.entries.clear();
    scratch.entries.reserve(specs.len().saturating_sub(scratch.entries.capacity()));
    let mut single_dst: Option<BufferId> = None;
    let mut single_dst_ok = true;
    for c in specs {
        if c.len() == 0 {
            deduped += 1;
            continue;
        }
        let dst = c.dst();
        let e = Planned { to: dst.buffer(), pooled: dst.is_pooled(), from: c.src(), offset: c.offset(), at: c.at(), len: c.len() };
        if single_dst_ok {
            if e.pooled || e.to == e.from {
                single_dst_ok = false;
            } else if let Some(prev) = single_dst {
                if prev != e.to {
                    single_dst_ok = false;
                }
            } else {
                single_dst = Some(e.to);
            }
        }
        if e.pooled || e.to != e.from {
            scratch.entries.push(e);
        } else if e.at == e.offset {
            deduped += 1;
        } else {
            split_self_copy(e, &mut scratch.entries);
        }
    }
    if scratch.entries.is_empty() {
        return PlanSummary { level_count: 0, deduped, coalesced: 0 };
    }
    if single_dst_ok {
        return plan_single_dst_into(scratch, deduped);
    }
    plan_general_into(scratch, deduped)
}

/// Fast path when every non-empty copy writes the same unpooled destination buffer and never reads it (e.g. `heap_sends`).
fn plan_single_dst_into(scratch: &mut CopyPlannerScratch, mut deduped: u64) -> PlanSummary {
    let n = scratch.entries.len();
    scratch.order.clear();
    scratch.order.extend(0..n);
    scratch.order.sort_unstable_by_key(|&i| (scratch.entries[i].at, i));
    scratch.keep.clear();
    scratch.keep.resize(n, true);
    scratch.level.clear();
    scratch.level.resize(n, 0);
    let mut last_reaching_max: Option<usize> = None;
    for (i, e) in scratch.entries.iter().enumerate() {
        if e.end() == u64::MAX {
            last_reaching_max = Some(last_reaching_max.map_or(i, |prev| prev.max(i)));
        }
    }
    if let Some(last) = last_reaching_max {
        for (i, e) in scratch.entries.iter().enumerate() {
            if e.end() == e.at && last > i {
                scratch.keep[i] = false;
                deduped += 1;
            }
        }
    }
    let mut top = 0usize;
    let mut k = 0usize;
    while k < n {
        let j = overlap_cluster_end_single(&scratch.order, &scratch.entries, k);
        if j > k + 1 {
            scratch.members.clear();
            for &idx in &scratch.order[k..j] {
                if scratch.keep[idx] {
                    scratch.members.push(idx);
                }
            }
            if scratch.members.len() > 1 {
                scratch.members.sort_unstable_by_key(|&i| std::cmp::Reverse(i));
                scratch.spans.clear();
                let mut surviving = 0usize;
                for m in 0..scratch.members.len() {
                    let i = scratch.members[m];
                    let (at, end) = (scratch.entries[i].at, scratch.entries[i].end());
                    if scratch.spans.covers(at, end) {
                        scratch.keep[i] = false;
                        deduped += 1;
                    } else {
                        scratch.spans.add(at, end);
                        scratch.members[surviving] = i;
                        surviving += 1;
                    }
                }
                scratch.members.truncate(surviving);
                if surviving > 1 {
                    scratch.single_writes.clear();
                    for &i in scratch.members.iter().rev() {
                        let (ws, we) = (scratch.entries[i].at, scratch.entries[i].end());
                        let l = scratch.single_writes.max_over(ws, we).map_or(0, |prev| prev + 1);
                        scratch.level[i] = l;
                        top = top.max(l as usize);
                        scratch.single_writes.paint_max(ws, we, l, &mut scratch.interval_tmp);
                    }
                }
            }
        }
        k = j;
    }
    let level_count = top + 1;
    scratch.prepare_levels(level_count);
    for (i, e) in scratch.entries.iter().enumerate() {
        if scratch.keep[i] {
            scratch.levels[scratch.level[i] as usize].push(e.run());
        }
    }
    let mut coalesced = 0u64;
    for runs in &mut scratch.levels[..level_count] {
        runs.sort_unstable_by_key(|r| (r.from, r.at));
        runs.dedup_by(|next, prev| {
            let joins = prev.from == next.from
                && prev.at.checked_add(prev.len) == Some(next.at)
                && prev.offset.checked_add(prev.len) == Some(next.offset)
                && prev.len.checked_add(next.len).is_some();
            if joins {
                prev.len += next.len;
                coalesced += 1;
            }
            joins
        });
    }
    PlanSummary { level_count, deduped, coalesced }
}

/// General planner for multi-destination, pooled, or read/write-aliasing batches, reusing `scratch`.
fn plan_general_into(scratch: &mut CopyPlannerScratch, mut deduped: u64) -> PlanSummary {
    scratch.reads.clear();
    for e in &scratch.entries {
        let [_, (from, read)] = e.sides();
        scratch.reads.add(from, read);
    }
    scratch.order.clear();
    scratch.order.extend((0..scratch.entries.len()).filter(|&i| !scratch.entries[i].pooled));
    scratch.order.sort_unstable_by_key(|&i| (scratch.entries[i].to, scratch.entries[i].at, i));
    scratch.candidates.clear();
    scratch.candidates.extend(scratch.order.iter().copied().filter(|&i| {
        let [(to, written), _] = scratch.entries[i].sides();
        !scratch.reads.meets(to, written)
    }));
    scratch.keep.clear();
    scratch.keep.resize(scratch.entries.len(), true);
    scratch.last_reaching_max.clear();
    for &i in &scratch.candidates {
        if scratch.entries[i].end() == u64::MAX {
            let last = scratch.last_reaching_max.entry(scratch.entries[i].to).or_insert(i);
            *last = (*last).max(i);
        }
    }
    for &i in &scratch.candidates {
        let e = &scratch.entries[i];
        if e.end() == e.at && scratch.last_reaching_max.get(&e.to).is_some_and(|&last| last > i) {
            scratch.keep[i] = false;
            deduped += 1;
        }
    }
    let mut k = 0;
    while k < scratch.candidates.len() {
        let j = overlap_cluster_end(&scratch.candidates, &scratch.entries, k);
        if j > k + 1 {
            scratch.members.clear();
            scratch.members.extend_from_slice(&scratch.candidates[k..j]);
            scratch.members.sort_unstable_by_key(|&i| std::cmp::Reverse(i));
            scratch.spans.clear();
            for &i in &scratch.members {
                let (at, end) = (scratch.entries[i].at, scratch.entries[i].end());
                if scratch.spans.covers(at, end) {
                    scratch.keep[i] = false;
                    deduped += 1;
                } else {
                    scratch.spans.add(at, end);
                }
            }
        }
        k = j;
    }
    scratch.new_index.clear();
    scratch.new_index.resize(scratch.entries.len(), usize::MAX);
    scratch.kept.clear();
    for (i, e) in scratch.entries.iter().enumerate() {
        if scratch.keep[i] {
            scratch.new_index[i] = scratch.kept.len();
            scratch.kept.push(*e);
        }
    }
    if scratch.kept.is_empty() {
        return PlanSummary { level_count: 0, deduped, coalesced: 0 };
    }
    scratch.written.clear();
    for e in &scratch.kept {
        if !e.pooled {
            let [(to, written), _] = e.sides();
            scratch.written.add(to, written);
        }
    }
    let keep = &scratch.keep;
    scratch.order.retain(|&i| keep[i]);
    for i in &mut scratch.order {
        *i = scratch.new_index[*i];
    }
    scratch.free.clear();
    scratch.free.resize(scratch.kept.len(), false);
    let mut k = 0;
    while k < scratch.order.len() {
        let j = overlap_cluster_end(&scratch.order, &scratch.kept, k);
        if j == k + 1 {
            let [(to, written), (from, read)] = scratch.kept[scratch.order[k]].sides();
            scratch.free[scratch.order[k]] = !scratch.reads.meets(to, written) && !scratch.written.meets(from, read);
        }
        k = j;
    }
    scratch.level.clear();
    scratch.level.resize(scratch.kept.len(), 0);
    scratch.recycle_maps();
    let mut top = 0usize;
    for (i, e) in scratch.kept.iter().enumerate() {
        if scratch.free[i] {
            continue;
        }
        let (wb, ws, we) = e.written();
        let (rb, rs, re) = e.read();
        let over = |map: &FastMap<Backing, IntervalMaxMap>, b: Backing, lo: u64, hi: u64| map.get(&b).and_then(|m| m.max_over(lo, hi));
        let l = [over(&scratch.writes, wb, ws, we), over(&scratch.writes, rb, rs, re), over(&scratch.read_at, wb, ws, we)]
            .into_iter()
            .flatten()
            .max()
            .map_or(0, |l| l + 1);
        scratch.level[i] = l;
        top = top.max(l as usize);
        let free_maps = &mut scratch.free_maps;
        scratch.writes.entry(wb).or_insert_with(|| free_maps.pop().unwrap_or_default()).paint_max(ws, we, l, &mut scratch.interval_tmp);
        scratch.read_at.entry(rb).or_insert_with(|| free_maps.pop().unwrap_or_default()).paint_max(rs, re, l, &mut scratch.interval_tmp);
    }
    let level_count = top + 1;
    scratch.prepare_levels(level_count);
    for (e, &l) in scratch.kept.iter().zip(&scratch.level) {
        scratch.levels[l as usize].push(e.run());
    }
    let mut coalesced = 0u64;
    for runs in &mut scratch.levels[..level_count] {
        runs.sort_unstable_by_key(|r| (r.to, r.from, r.at));
        runs.dedup_by(|next, prev| {
            let joins = prev.to == next.to
                && prev.from == next.from
                && prev.at.checked_add(prev.len) == Some(next.at)
                && prev.offset.checked_add(prev.len) == Some(next.offset)
                && prev.len.checked_add(next.len).is_some();
            if joins {
                prev.len += next.len;
                coalesced += 1;
            }
            joins
        });
    }
    PlanSummary { level_count, deduped, coalesced }
}

/// Plans `specs` (queue order) into levels: drops empty and identity copies and earlier copies later ones cover in bytes nothing reads, then puts each copy one level above every earlier copy it must follow (write after write, read after write, write after read), with alias-pool writes all ordered.
#[cfg(test)]
fn plan_copy_levels(specs: &[CopySpec]) -> CopyPlan {
    PLANNER_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let summary = plan_copy_levels_into(specs, &mut scratch);
        CopyPlan {
            levels: scratch.levels[..summary.level_count].to_vec(),
            deduped: summary.deduped,
            coalesced: summary.coalesced,
        }
    })
}

/// The end of the strict-overlap cluster starting at `order[k]` when every entry targets the same destination buffer.
fn overlap_cluster_end_single(order: &[usize], entries: &[Planned], k: usize) -> usize {
    let mut end = entries[order[k]].end();
    let mut j = k + 1;
    while let Some(&n) = order.get(j)
        && entries[n].at < end
    {
        end = end.max(entries[n].end());
        j += 1;
    }
    j
}

/// The end of the strict-overlap cluster starting at `order[k]`: entries of one destination, each starting before the furthest end so far.
fn overlap_cluster_end(order: &[usize], entries: &[Planned], k: usize) -> usize {
    let first = entries[order[k]];
    let mut end = first.end();
    let mut j = k + 1;
    while let Some(&n) = order.get(j)
        && entries[n].to == first.to
        && entries[n].at < end
    {
        end = end.max(entries[n].end());
        j += 1;
    }
    j
}

/// Reference BTreeMap interval map kept as an independent oracle for `plan_copy_levels_reference`.
#[cfg(test)]
#[derive(Debug, Default)]
struct ReferenceIntervalMaxMap(std::collections::BTreeMap<u64, (u64, u32)>);

#[cfg(test)]
impl ReferenceIntervalMaxMap {
    fn max_over(&self, start: u64, end: u64) -> Option<u32> {
        let before = self.0.range(..start).next_back().and_then(|(_, &(e, l))| (e > start).then_some(l));
        self.0.range(start..end).map(|(_, &(_, l))| l).fold(before, |best, l| best.max(Some(l)))
    }

    fn paint_max(&mut self, start: u64, end: u64, level: u32) {
        if start >= end {
            return;
        }
        let mut hit: Vec<(u64, u64, u32)> = Vec::new();
        if let Some((&s, &(e, l))) = self.0.range(..start).next_back()
            && e > start
        {
            hit.push((s, e, l));
        }
        hit.extend(self.0.range(start..end).map(|(&s, &(e, l))| (s, e, l)));
        for &(s, _, _) in &hit {
            self.0.remove(&s);
        }
        let mut pieces: Vec<(u64, u64, u32)> = Vec::with_capacity(hit.len() * 2 + 1);
        let mut cur = start;
        for &(s, e, l) in &hit {
            if s < start {
                pieces.push((s, start, l));
            }
            let (a, b) = (s.max(start), e.min(end));
            if cur < a {
                pieces.push((cur, a, level));
            }
            pieces.push((a, b, l.max(level)));
            cur = b;
            if e > end {
                pieces.push((end, e, l));
            }
        }
        if cur < end {
            pieces.push((cur, end, level));
        }
        pieces.dedup_by(|next, prev| {
            let joins = prev.1 == next.0 && prev.2 == next.2;
            if joins {
                prev.1 = next.1;
            }
            joins
        });
        if let Some(first) = pieces.first_mut()
            && let Some((&s, &(e, l))) = self.0.range(..first.0).next_back()
            && e == first.0
            && l == first.2
        {
            self.0.remove(&s);
            first.0 = s;
        }
        if let Some(last) = pieces.last_mut()
            && let Some(&(e, l)) = self.0.get(&last.1)
            && l == last.2
        {
            self.0.remove(&last.1);
            last.1 = e;
        }
        for (s, e, l) in pieces {
            self.0.insert(s, (e, l));
        }
    }
}

/// The planner before the cluster-first dedupe, kept as the oracle `plan_copy_levels` must equal.
#[cfg(test)]
fn plan_copy_levels_reference(specs: &[CopySpec]) -> CopyPlan {
    let mut deduped = 0u64;
    let mut entries: Vec<Planned> = Vec::with_capacity(specs.len());
    for c in specs {
        if c.len() == 0 {
            deduped += 1;
            continue;
        }
        let dst = c.dst();
        let e = Planned { to: dst.buffer(), pooled: dst.is_pooled(), from: c.src(), offset: c.offset(), at: c.at(), len: c.len() };
        if e.pooled || e.to != e.from {
            entries.push(e);
        } else if e.at == e.offset {
            deduped += 1;
        } else {
            split_self_copy(e, &mut entries);
        }
    }
    let meet = |a: Side, b: Side| a.0 == b.0 && a.1.0 < b.1.1 && b.1.0 < a.1.1;
    let is_read = |of: &Planned, all: &[Planned]| all.iter().any(|e| meet(e.sides()[1], of.sides()[0]));
    let mut keep = vec![true; entries.len()];
    let mut later: FastMap<BufferId, CopySpans> = FastMap::default();
    for (i, e) in entries.iter().enumerate().rev() {
        if e.pooled || is_read(e, &entries) {
            continue;
        }
        let end = e.at.saturating_add(e.len);
        let spans = later.entry(e.to).or_default();
        if spans.covers(e.at, end) {
            keep[i] = false;
            deduped += 1;
        } else {
            spans.add(e.at, end);
        }
    }
    let all = entries.clone();
    let entries: Vec<Planned> = entries.into_iter().zip(keep).filter_map(|(e, k)| k.then_some(e)).collect();
    if entries.is_empty() {
        return CopyPlan { levels: Vec::new(), deduped, coalesced: 0 };
    }
    let is_written = |of: &Planned| entries.iter().any(|e| !e.pooled && meet(e.sides()[0], of.sides()[1]));
    let mut order: Vec<usize> = (0..entries.len()).filter(|&i| !entries[i].pooled).collect();
    order.sort_unstable_by_key(|&i| (entries[i].to, entries[i].at, i));
    let mut free = vec![false; entries.len()];
    let mut k = 0;
    while k < order.len() {
        let first = entries[order[k]];
        let mut end = first.at.saturating_add(first.len);
        let mut j = k + 1;
        while let Some(&n) = order.get(j)
            && entries[n].to == first.to
            && entries[n].at < end
        {
            end = end.max(entries[n].at.saturating_add(entries[n].len));
            j += 1;
        }
        if j == k + 1 {
            free[order[k]] = !is_read(&first, &all) && !is_written(&first);
        }
        k = j;
    }
    let mut level = vec![0u32; entries.len()];
    let mut writes: FastMap<Backing, ReferenceIntervalMaxMap> = FastMap::default();
    let mut read_at: FastMap<Backing, ReferenceIntervalMaxMap> = FastMap::default();
    for (i, e) in entries.iter().enumerate() {
        if free[i] {
            continue;
        }
        let (wb, ws, we) = e.written();
        let (rb, rs, re) = e.read();
        let over = |map: &FastMap<Backing, ReferenceIntervalMaxMap>, b: Backing, lo: u64, hi: u64| map.get(&b).and_then(|m| m.max_over(lo, hi));
        let l = [over(&writes, wb, ws, we), over(&writes, rb, rs, re), over(&read_at, wb, ws, we)]
            .into_iter()
            .flatten()
            .max()
            .map_or(0, |l| l + 1);
        level[i] = l;
        writes.entry(wb).or_default().paint_max(ws, we, l);
        read_at.entry(rb).or_default().paint_max(rs, re, l);
    }
    let top = level.iter().copied().max().unwrap_or(0) as usize;
    let mut levels: Vec<Vec<CopyRun>> = vec![Vec::new(); top + 1];
    for (e, &l) in entries.iter().zip(&level) {
        levels[l as usize].push(e.run());
    }
    let mut coalesced = 0u64;
    for runs in &mut levels {
        runs.sort_unstable_by_key(|r| (r.to, r.from, r.at));
        runs.dedup_by(|next, prev| {
            let joins = prev.to == next.to
                && prev.from == next.from
                && prev.at.checked_add(prev.len) == Some(next.at)
                && prev.offset.checked_add(prev.len) == Some(next.offset)
                && prev.len.checked_add(next.len).is_some();
            if joins {
                prev.len += next.len;
                coalesced += 1;
            }
            joins
        });
    }
    CopyPlan { levels, deduped, coalesced }
}

pub(super) fn rebase_footprints(copies: &mut [(u32, PlacedSubresourceFootprint)], old_at: u64, new_at: u64) -> bool {
    let mut offsets = Vec::with_capacity(copies.len());
    for &(_, footprint) in copies.iter() {
        let Some(offset) = footprint.offset.checked_sub(old_at).and_then(|delta| delta.checked_add(new_at)) else {
            return false;
        };
        offsets.push(offset);
    }
    for ((_, footprint), offset) in copies.iter_mut().zip(offsets) {
        footprint.offset = offset;
    }
    true
}

struct DrainPlan {
    surviving_uploads: Vec<usize>,
    requeue_uploads: Vec<usize>,
    texture_upload_idxs: Vec<usize>,
    publish_hosts: std::collections::BTreeSet<usize>,
}

/// The hosts a drain transitions: only those whose image already exists, since the submit thread never makes one.
fn made_textures<H>(candidates: impl Iterator<Item = (H, Option<ImageId>)>) -> Vec<(H, ImageId)> {
    candidates.filter_map(|(host, image)| Some((host, image?))).collect()
}

/// Per upload its host, whether its retile failed, and whether it has a copy: a failed host's uploads all go back in order; only a host with a copy among the rest is transitioned and published (a failed or released first read leaves its image unfilled).
fn plan_texture_drain(upload_hosts: &[usize], failed_uploads: &[bool], has_copy: &[bool]) -> DrainPlan {
    let mut failed_hosts = std::collections::BTreeSet::new();
    for (&host, &failed) in upload_hosts.iter().zip(failed_uploads) {
        if failed {
            failed_hosts.insert(host);
        }
    }
    let mut surviving_uploads = Vec::new();
    let mut requeue_uploads = Vec::new();
    let mut seen_textures = std::collections::BTreeSet::new();
    let mut texture_upload_idxs = Vec::new();
    let mut publish_hosts = std::collections::BTreeSet::new();
    for (idx, &host) in upload_hosts.iter().enumerate() {
        if failed_hosts.contains(&host) {
            requeue_uploads.push(idx);
            continue;
        }
        surviving_uploads.push(idx);
        if has_copy[idx] && seen_textures.insert(host) {
            texture_upload_idxs.push(idx);
            publish_hosts.insert(host);
        }
    }
    DrainPlan { surviving_uploads, requeue_uploads, texture_upload_idxs, publish_hosts }
}

impl Host {
    /// Records `specs` as planned (`plan_copy_levels_into`): one copy barrier between levels; returns the regions recorded and their bytes.
    pub(super) fn record_copy_specs(&self, cmd: CmdListHandle, specs: &[CopySpec]) -> (u64, u64) {
        use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, GlobalBarrier};
        if specs.is_empty() {
            return (0, 0);
        }
        let between = GlobalBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_DEST.0 | BarrierAccess::COPY_SOURCE.0],
        };
        let (runs, total_bytes, summary) = PLANNER_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let summary = plan_copy_levels_into(specs, &mut scratch);
            let (mut runs, mut total_bytes) = (0u64, 0u64);
            let mut emit = |dst, src, regions: &[CopyBufferRegion]| {
                self.backend.cmd_copy_buffer_regions(cmd, dst, src, regions);
            };
            let CopyPlannerScratch { levels, batcher, .. } = &mut *scratch;
            for (i, level) in levels[..summary.level_count].iter().enumerate() {
                if i > 0 {
                    batcher.flush(&mut emit);
                    self.backend.cmd_barrier(cmd, &[between], &[], &[]);
                }
                for run in level {
                    batcher.push(
                        run.to,
                        run.from,
                        CopyBufferRegion { dst_offset: run.at, src_offset: run.offset, size: run.len },
                        &mut emit,
                    );
                    total_bytes = total_bytes.saturating_add(run.len);
                }
                runs += level.len() as u64;
            }
            batcher.flush(&mut emit);
            (runs, total_bytes, summary)
        });
        if total_bytes > 0 {
            COPY_BYTES.fetch_add(total_bytes, Ordering::Relaxed);
        }
        if vk_stats_on() {
            let barriers = summary.level_count.saturating_sub(1) as u64;
            if summary.deduped > 0 {
                COPY_STAT_DEDUPED.fetch_add(summary.deduped, Ordering::Relaxed);
            }
            if summary.coalesced > 0 {
                COPY_STAT_COALESCED.fetch_add(summary.coalesced, Ordering::Relaxed);
            }
            if barriers > 0 {
                COPY_STAT_WAW_BARRIERS.fetch_add(barriers, Ordering::Relaxed);
            }
        }
        (runs, total_bytes)
    }

    pub(crate) fn copy_send(&self, _number: u64, copies: &[CopyUp]) {
        use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, GlobalBarrier};
        if copies.is_empty() {
            return;
        }
        let specs = match copies.iter().map(CopySpec::try_from_piece_copy_up).collect::<Result<Vec<_>, _>>() {
            Ok(specs) => specs,
            Err(e) => {
                tracing::error!(error = %e, copies = copies.len(), "host: the copy plan refused copy_send's copies; nothing was sent");
                return;
            }
        };
        let phase_plan = plan_copy_sync(CopySyncInput {
            phase_count: 1,
            sparse_sent: 0,
            sparse_waited: 0,
            prior_gfx_value: 0,
            has_unwaited_copy: self.has_unwaited_copy(),
        });
        let Ok(cmd) = self.acquire_helper_list(QueueKind::Copy) else {
            tracing::warn!("host: copy_send failed to create command list");
            return;
        };
        if phase_plan.leading_waw_barrier {
            let inter_copy = GlobalBarrier {
                sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
                access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_DEST.0],
            };
            self.backend.cmd_barrier(cmd, &[inter_copy], &[], &[]);
        }
        let (cnt, bytes) = self.record_copy_specs(cmd, &specs);
        if cnt == 0 {
            self.give_back_unsent_helper(QueueKind::Copy, cmd);
            return;
        }
        if let Err(e) = self.backend.close_cmd_list(cmd) {
            tracing::warn!(error = %e, "host: copy_send close failed");
            self.backend.destroy_cmd_list(cmd);
            return;
        }
        match self.submit_copy_tracked(cmd, 1, phase_plan.leading_waw_barrier) {
            Ok(Some(submitted)) => {
                let held: Vec<OwnedBuffer> = copies.iter().map(|c| c.from.clone()).collect();
                self.retire_copy_cmd_tracked(submitted, cmd, held);
            }
            Ok(None) => {
                self.discard_closed_unsent(QueueKind::Copy, cmd);
                return;
            }
            Err(e) => {
                tracing::warn!(error = %e, "host: copy_send submit failed");
                self.backend.destroy_cmd_list(cmd);
                return;
            }
        }
        if vk_stats_on() && cnt > 0 {
            COPY_STAT_COPY_SEND_CNT.fetch_add(cnt, Ordering::Relaxed);
            COPY_STAT_COPY_SEND_BYTES.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    pub(super) fn texture_drain(&self, number: u64, drained: crate::texevents::Drained) {
        let mut claim = drained.claim;
        let texture = |u: &crate::texevents::Upload| Arc::as_ptr(&u.hosted) as usize;
        let mut open = batches::batches(drained.uploads, texture, |u| u.hosted.refusals() > 0);
        let mut back: Vec<crate::texevents::Upload> = Vec::new();
        for _ in 0..batches::LISTS {
            let Some(uploads) = open.pop() else { break };
            match batches::halves(self.texture_batch(number, uploads, &mut claim), texture) {
                Ok([first, second]) => open.extend([second, first]),
                Err(one) => {
                    crate::texevents::refused(one.iter(), "a copy the card refuses");
                    back.extend(one);
                }
            }
        }
        for mut upload in back.into_iter().chain(open.into_iter().flatten()).filter(|u| !u.hosted.given_up()) {
            upload.requeue(&mut claim);
        }
    }

    /// Sends `uploads` in one list, or puts them back; those of a list the card's side refused to record, one of whose textures is bad.
    fn texture_batch(
        &self,
        number: u64,
        mut uploads: Vec<crate::texevents::Upload>,
        claim: &mut crate::texevents::DrainClaim,
    ) -> Vec<crate::texevents::Upload> {
        use vesuvite_gpu_abi::{
            BarrierAccess, BarrierLayout, BarrierSync, LegacyBarrier, ResourceState, TextureBarrier,
            TextureCopyLocation,
        };
        let Ok(cmd) = self.acquire_helper_list(QueueKind::Graphics) else {
            tracing::warn!("host: texture_drain failed to create command list; its uploads wait for the next drain");
            for upload in &mut uploads {
                upload.requeue(claim);
            }
            return Vec::new();
        };
        let mut retile_upload_idxs = Vec::new();
        let mut retile_jobs = Vec::new();
        for (upload_idx, upload) in uploads.iter_mut().enumerate() {
            if let Some(job) = upload.retile.take() {
                retile_upload_idxs.push(upload_idx);
                retile_jobs.push(job);
            }
        }
        let ok = crate::retile::record_jobs(self.backend, cmd, &retile_jobs);
        let mut failed_uploads = vec![false; uploads.len()];
        let mut gpu_filled = vec![false; uploads.len()];
        let mut extra_held: Vec<OwnedBuffer> = Vec::new();
        for (job_i, &upload_idx) in retile_upload_idxs.iter().enumerate() {
            if ok.get(job_i) {
                gpu_filled[upload_idx] = true;
                continue;
            }
            if let Some((cpu_buf, cpu_at)) = retile_jobs[job_i].cpu_fallback() {
                if let Some(old) = uploads[upload_idx].buffer() {
                    extra_held.push(old);
                }
                uploads[upload_idx].replace_source(cpu_buf, cpu_at);
            } else {
                failed_uploads[upload_idx] = true;
            }
        }
        let upload_hosts: Vec<usize> =
            uploads.iter().map(|u| Arc::as_ptr(&u.hosted) as usize).collect();
        let has_copy: Vec<bool> = uploads.iter().map(|u| u.copies().is_some()).collect();
        let plan = plan_texture_drain(&upload_hosts, &failed_uploads, &has_copy);
        crate::texevents::refused(plan.requeue_uploads.iter().filter(|&&idx| failed_uploads[idx]).map(|&idx| &uploads[idx]), "a detile neither the card nor the CPU did");
        for &idx in &plan.requeue_uploads {
            if let Some(old) = uploads[idx].buffer() {
                extra_held.push(old);
            }
            if uploads[idx].hosted.given_up() {
                continue;
            }
            // A buffer this list's retile fills is held by the list, not carried: such an upload is read again.
            if failed_uploads[idx] || gpu_filled[idx] {
                uploads[idx].reread(claim);
            } else {
                uploads[idx].requeue(claim);
            }
        }
        let read = crate::texevents::shader_read();
        let textures = made_textures(plan.texture_upload_idxs.iter().map(|&idx| {
            let h = &uploads[idx].hosted;
            (h.clone(), h.made().copied())
        }));
        if plan.surviving_uploads.is_empty() || textures.is_empty() {
            self.give_back_unsent_helper(QueueKind::Graphics, cmd);
        } else {
            let mut init_barriers = Vec::new();
            let mut to_copy = Vec::new();
            for (h, image) in &textures {
                if h.ready() {
                    to_copy.push(LegacyBarrier::ImageTransition {
                        image: *image,
                        subresource: u32::MAX,
                        before: read,
                        after: ResourceState::COPY_DEST.0,
                    });
                } else {
                    // Fresh Vulkan images start in UNDEFINED rather than COPY_DEST.
                    init_barriers.push(TextureBarrier {
                        sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
                        access: [BarrierAccess::COMMON.0, BarrierAccess::COPY_DEST.0],
                        layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::COPY_DEST.0],
                        image: *image,
                        sub: crate::barriers::WHOLE,
                        discard: true,
                    });
                }
            }
            if !init_barriers.is_empty() {
                self.backend.cmd_barrier(cmd, &[], &init_barriers, &[]);
            }
            if !to_copy.is_empty() {
                self.backend.cmd_legacy_barriers(cmd, &to_copy);
            }
            for &idx in &plan.surviving_uploads {
                let upload = &uploads[idx];
                let Some((buffer, copies)) = upload.copies() else { continue };
                let Some(&image) = upload.hosted.made() else {
                    lost(Loss::UploadSkipped, || upload.hosted.said());
                    continue;
                };
                upload.hosted.book().copied(copies.iter().map(|(_, f)| footprint_bytes(f)).sum());
                for (subresource, footprint) in copies {
                    let dst = TextureCopyLocation::SubresourceIndex { image, subresource };
                    let src = TextureCopyLocation::PlacedFootprint { buffer: buffer.id(), footprint };
                    self.backend.cmd_copy_texture_region_host(cmd, &dst, [0, 0, 0], &src, None);
                    COPY_BYTES.fetch_add(footprint_bytes(&footprint), Ordering::Relaxed);
                }
            }
            let to_read: Vec<LegacyBarrier> = textures
                .iter()
                .map(|(_, image)| LegacyBarrier::ImageTransition {
                    image: *image,
                    subresource: u32::MAX,
                    before: ResourceState::COPY_DEST.0,
                    after: read,
                })
                .collect();
            if !to_read.is_empty() {
                self.backend.cmd_legacy_barriers(cmd, &to_read);
            }
            let faulted = self.backend.cmd_fault(cmd).is_some();
            match self.submit_cmd_async(cmd, (uploads, retile_jobs, extra_held), "texture drain") {
                Ok(()) => {
                    for (h, _) in &textures {
                        if plan.publish_hosts.contains(&(Arc::as_ptr(h) as usize)) {
                            h.set_sent(number);
                            h.accepted();
                        }
                    }
                }
                Err((mut uploads, jobs, _)) => {
                    for (job_i, (job, &idx)) in jobs.into_iter().zip(&retile_upload_idxs).enumerate() {
                        if ok.get(job_i) {
                            uploads[idx].retile = Some(job);
                        }
                    }
                    // One that would not close says nothing of its textures.
                    if faulted {
                        let copied: std::collections::BTreeSet<usize> = plan.surviving_uploads.iter().copied().filter(|&idx| has_copy[idx]).collect();
                        return uploads.into_iter().enumerate().filter(|(idx, _)| copied.contains(idx)).map(|(_, u)| u).collect();
                    }
                    for &idx in &plan.surviving_uploads {
                        uploads[idx].requeue(claim);
                    }
                }
            }
        }
        Vec::new()
    }

    pub(super) fn texture_send(&self, number: u64) {
        self.mips_send(number);
        if let Some(drained) = crate::texevents::take() {
            self.texture_drain(number, drained);
        }
    }

    pub(super) fn take_small_sends(&self, number: u64) -> Vec<crate::shadow::OwnedSend> {
        crate::areas::send_written();
        let mut owned = if crate::shadow::owned_sends_waiting() {
            crate::shadow::owned_sends(number)
        } else {
            Vec::new()
        };
        if !owned.is_empty() && owned.iter().all(|s| s.len == 0) {
            owned.clear();
        }
        owned
    }
}

/// Of uploads `(copy's buffer, offset in it, bytes, pooled)` in queue order, those whose bytes no later upload into the same buffer covers whole (a later one holds later bytes); empty ones are dropped, and a pooled copy (which may share memory with other pooled copies) is never dropped as covered.
#[cfg(test)]
fn later_uncovered(sends: impl DoubleEndedIterator<Item = (BufferId, u64, u64, bool)> + ExactSizeIterator) -> Vec<bool> {
    let mut keep = vec![false; sends.len()];
    let mut later: FastMap<BufferId, CopySpans> = FastMap::default();
    for (i, (buffer, at, len, pooled)) in sends.enumerate().rev() {
        if pooled {
            keep[i] = len > 0;
            continue;
        }
        let end = at.saturating_add(len);
        let spans = later.entry(buffer).or_default();
        if len > 0 && !spans.covers(at, end) {
            keep[i] = true;
            spans.add(at, end);
        }
    }
    keep
}

mod batches;
mod mips_send;

#[cfg(test)]
mod texture_upload_tests;

#[cfg(test)]
mod tests {
    use super::*;

    use crate::host::linux::present::fault_latch_tests::LatchBackend;

    const SIZE: usize = 256;

    fn buf(n: u32) -> BufferId {
        BufferId::from_parts(n, 1)
    }

    fn exact(to: u32, from: u32, offset: u64, at: u64, len: u64) -> CopySpec {
        CopySpec::for_test(CopyDst::Exact(buf(to)), buf(from), offset, at, len)
    }

    fn pooled(to: u32, from: u32, offset: u64, at: u64, len: u64) -> CopySpec {
        CopySpec::for_test(CopyDst::Pooled(buf(to)), buf(from), offset, at, len)
    }

    fn run(to: u32, at: u64, from: u32, offset: u64, len: u64) -> CopyRun {
        CopyRun { to: buf(to), at, from: buf(from), offset, len }
    }

    fn unpooled<const N: usize>(sends: [(BufferId, u64, u64); N]) -> Vec<bool> {
        later_uncovered(sends.map(|(buffer, at, len)| (buffer, at, len, false)).into_iter())
    }

    fn memory(ids: &[u32]) -> FastMap<BufferId, Vec<u8>> {
        ids.iter().map(|&i| (buf(i), (0..SIZE).map(|b| (i as usize * 31 + b) as u8).collect())).collect()
    }

    fn run_in_order(specs: &[CopySpec], mem: &mut FastMap<BufferId, Vec<u8>>) {
        for c in specs.iter().filter(|c| c.len() > 0) {
            let (offset, at, len) = (c.offset() as usize, c.at() as usize, c.len() as usize);
            let bytes = mem[&c.src()][offset..offset + len].to_vec();
            mem.get_mut(&c.dst().buffer()).expect("dst")[at..at + len].copy_from_slice(&bytes);
        }
    }

    fn run_by_level(plan: &CopyPlan, mem: &mut FastMap<BufferId, Vec<u8>>) {
        for level in &plan.levels {
            let read: Vec<(BufferId, usize, Vec<u8>)> = level
                .iter()
                .map(|r| (r.to, r.at as usize, mem[&r.from][r.offset as usize..(r.offset + r.len) as usize].to_vec()))
                .collect();
            for (to, at, bytes) in read {
                mem.get_mut(&to).expect("dst")[at..at + bytes.len()].copy_from_slice(&bytes);
            }
        }
    }

    fn same_effect(specs: &[CopySpec], ids: &[u32]) -> CopyPlan {
        let plan = plan_copy_levels(specs);
        let (mut in_order, mut by_level) = (memory(ids), memory(ids));
        run_in_order(specs, &mut in_order);
        run_by_level(&plan, &mut by_level);
        assert!(in_order == by_level, "the levels leave other bytes than the copies in queue order: {specs:?} -> {plan:?}");
        plan
    }

    fn hazard_free(plan: &CopyPlan, pool: &[BufferId]) {
        let meets = |a: u64, al: u64, b: u64, bl: u64| a < b + bl && b < a + al;
        for (n, level) in plan.levels.iter().enumerate() {
            assert!(!level.is_empty(), "level {n} is empty: {plan:?}");
            assert!(level.iter().filter(|r| pool.contains(&r.to)).count() <= 1, "level {n} has two alias-pool writes: {plan:?}");
            for (i, x) in level.iter().enumerate() {
                assert!(!(x.to == x.from && meets(x.at, x.len, x.offset, x.len)), "level {n}: a region reads what it writes: {plan:?}");
                for y in level.iter().skip(i + 1) {
                    assert!(!(x.to == y.to && meets(x.at, x.len, y.at, y.len)), "level {n}: two writes meet: {plan:?}");
                    assert!(!(x.to == y.from && meets(x.at, x.len, y.offset, y.len)), "level {n}: a write meets a read: {plan:?}");
                    assert!(!(y.to == x.from && meets(y.at, y.len, x.offset, x.len)), "level {n}: a read meets a write: {plan:?}");
                }
            }
        }
    }

    #[test]
    fn a_dirty_run_neither_drops_a_whole_upload_nor_another_run() {
        let (a, b) = (BufferId::from_parts(0x7a01, 1), BufferId::from_parts(0x7a02, 1));
        assert_eq!(
            unpooled([(a, 0, 0x30000), (a, 0x10000, 0x10000), (a, 0x20000, 0x10000), (b, 0x10000, 0x10000)]),
            [true, true, true, true],
            "a later run covers part of an earlier whole upload only, and runs apart cover nothing of each other"
        );
    }

    #[test]
    fn an_upload_a_later_one_covers_is_dropped() {
        let a = BufferId::from_parts(0x7a03, 1);
        assert_eq!(unpooled([(a, 0x10000, 0x10000), (a, 0, 0x8000), (a, 0, 0x30000), (a, 0x20000, 0)]), [false, false, true, false]);
        assert_eq!(
            unpooled([(a, 0x8000, 0x10000), (a, 0, 0x10000), (a, 0x10000, 0x10000)]),
            [false, true, true],
            "two later runs that meet cover an earlier one"
        );
    }

    #[test]
    fn take_small_sends_never_dedupes_pooled_writes() {
        let (p, x) = (BufferId::from_parts(0x7a04, 1), BufferId::from_parts(0x7a05, 1));
        let sends = [(p, 0, 64, true), (p, 0, 64, true), (x, 0, 64, false), (x, 0, 64, false), (p, 0, 0, true), (p, 0, 128, true)];
        assert_eq!(
            later_uncovered(sends.into_iter()),
            [true, true, false, true, false, true],
            "a covered pooled write stays (only an empty one goes); an unpooled one a later one covers goes"
        );
    }

    #[test]
    fn interleaved_small_uploads_group_by_destination_and_coalesce() {
        let specs = [exact(1, 9, 0, 0, 64), exact(2, 9, 1024, 0, 64), exact(1, 9, 64, 64, 64), exact(2, 9, 1088, 64, 64), exact(1, 9, 2048, 512, 32)];
        let plan = plan_copy_levels(&specs);
        assert_eq!(plan.deduped, 0);
        assert_eq!(plan.coalesced, 2, "contiguous runs across interleaved destinations coalesce");
        assert_eq!(plan.levels, vec![vec![run(1, 0, 9, 0, 128), run(1, 512, 9, 2048, 32), run(2, 0, 9, 1024, 128)]]);
    }

    #[test]
    fn aliased_buffer_chain_orders_the_read_after_its_write() {
        let specs = [exact(11, 10, 0, 0, 64), exact(12, 11, 0, 0, 64), exact(11, 10, 64, 64, 64)];
        let plan = same_effect(&specs, &[10, 11, 12]);
        assert_eq!((plan.deduped, plan.coalesced), (0, 1));
        assert_eq!(
            plan.levels,
            vec![vec![run(11, 0, 10, 0, 128)], vec![run(12, 0, 11, 0, 64)]],
            "the write the read does not meet joins the first level"
        );
    }

    #[test]
    fn a_to_x_x_to_y_b_to_x_keeps_first_write_and_orders_three_levels() {
        let (a, x, y, b) = (1, 2, 3, 4);
        let specs = [exact(x, a, 0, 0, 64), exact(y, x, 0, 0, 64), exact(x, b, 0, 0, 64)];
        let plan = same_effect(&specs, &[a, x, y, b]);
        assert_eq!(plan.deduped, 0, "X is read, so its first write is not dropped as covered");
        assert_eq!(plan.levels, vec![vec![run(x, 0, a, 0, 64)], vec![run(y, 0, x, 0, 64)], vec![run(x, 0, b, 0, 64)]]);
    }

    #[test]
    fn war_read_interval_retains_pointwise_max_four_copy_regression() {
        let (u, a, x, b, v) = (1, 2, 3, 4, 5);
        let specs = [exact(a, u, 0, 0, 128), exact(a, x, 0, 64, 128), exact(b, x, 0, 0, 64), exact(x, v, 0, 0, 64)];
        let plan = same_effect(&specs, &[u, a, x, b, v]);
        hazard_free(&plan, &[]);
        assert_eq!(
            plan.levels,
            vec![
                vec![run(a, 0, u, 0, 128), run(b, 0, x, 0, 64)],
                vec![run(a, 64, x, 0, 128)],
                vec![run(x, 0, v, 0, 64)],
            ],
            "X's bytes [0, 64) are read at levels 1 and 0: V->X follows the level 1 read"
        );
    }

    #[test]
    fn alias_raise_propagates_to_later_dependents() {
        let (p1, p2, s, t, u, z) = (10, 11, 1, 2, 3, 4);
        let specs = [pooled(p1, s, 0, 0, 64), pooled(p2, t, 0, 0, 64), exact(t, u, 0, 0, 64), exact(z, t, 0, 0, 64)];
        let plan = same_effect(&specs, &[p1, p2, s, t, u, z]);
        hazard_free(&plan, &[buf(p1), buf(p2)]);
        assert_eq!(
            plan.levels,
            vec![vec![run(p1, 0, s, 0, 64)], vec![run(p2, 0, t, 0, 64)], vec![run(t, 0, u, 0, 64)], vec![run(z, 0, t, 0, 64)]],
            "the second pooled write follows the first; the write over its source and the read of that write follow it"
        );
    }

    #[test]
    fn pooled_buffers_share_backing_and_order_without_covered_dedupe() {
        let (p, q, s, t) = (10, 11, 1, 2);
        let specs = [pooled(p, s, 0, 0, 64), pooled(p, t, 0, 0, 64), pooled(q, s, 64, 128, 64)];
        let plan = same_effect(&specs, &[p, q, s, t]);
        assert_eq!(plan.deduped, 0, "a covered pooled write is never dropped");
        assert_eq!(
            plan.levels,
            vec![vec![run(p, 0, s, 0, 64)], vec![run(p, 0, t, 0, 64)], vec![run(q, 128, s, 64, 64)]],
            "pooled writes may share memory, so each follows the one before, even into another buffer"
        );
    }

    #[test]
    fn heap_feed_alias_free_is_single_level_no_barrier() {
        let heap = 20;
        let specs = [exact(heap, 21, 0, 0, 64), exact(heap, 22, 0, 64, 64), exact(heap, 23, 32, 128, 32), exact(heap, 21, 64, 160, 16)];
        let plan = same_effect(&specs, &[heap, 21, 22, 23]);
        assert_eq!((plan.deduped, plan.coalesced), (0, 0));
        assert_eq!(plan.levels.len(), 1, "disjoint feeds from staging into one heap need no barrier");
        assert_eq!(plan.levels[0].len(), 4);
    }

    #[test]
    fn same_level_regions_disjoint_src_dst_union() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for _ in 0..500 {
            let count = 1 + next(12) as usize;
            let specs: Vec<CopySpec> = (0..count)
                .map(|_| {
                    let len = next(17);
                    let (offset, at, from) = (next(64 - len + 1), next(64 - len + 1), 1 + next(4) as u32);
                    if next(5) == 0 {
                        pooled(10 + next(2) as u32, from, offset, at, len)
                    } else {
                        exact(1 + next(4) as u32, from, offset, at, len)
                    }
                })
                .collect();
            let plan = same_effect(&specs, &[1, 2, 3, 4, 10, 11]);
            hazard_free(&plan, &[buf(10), buf(11)]);
        }
    }

    fn rng(mut seed: u64) -> impl FnMut(u64) -> u64 {
        move |n| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        }
    }

    #[test]
    fn plan_copy_levels_matches_reference_on_random_aliasing_specs() {
        let mut next = rng(0x5eed_c0de);
        let pool = [buf(10), buf(11)];
        let ids = [1, 2, 3, 4, 5, 10, 11];
        for case in 0..5_000 {
            let count = next(25) as usize;
            let read_bufs = 1 + next(5);
            let mut placed: Vec<(u32, u64, u64)> = Vec::with_capacity(count);
            let mut specs: Vec<CopySpec> = Vec::with_capacity(count);
            for _ in 0..count {
                let len = if next(8) == 0 { 0 } else { next(48) };
                let (to, at) = if !placed.is_empty() && next(3) == 0 {
                    let (t, a, l) = placed[next(placed.len() as u64) as usize];
                    let anchored = if next(2) == 0 { a + l } else { a + next(l.max(1)) };
                    (t, anchored.min(207))
                } else {
                    (if next(6) == 0 { 10 + next(2) as u32 } else { 1 + next(5) as u32 }, next(208))
                };
                let (from, offset) = if to < 10 && next(10) == 0 { (to, at) } else { (1 + next(read_bufs) as u32, next(208)) };
                placed.push((to, at, len));
                specs.push(if to >= 10 { pooled(to, from, offset, at, len) } else { exact(to, from, offset, at, len) });
            }
            let plan = same_effect(&specs, &ids);
            hazard_free(&plan, &pool);
            assert_eq!(plan, plan_copy_levels_reference(&specs), "case {case}: {specs:?}");
        }
    }

    #[test]
    fn plan_copy_levels_matches_reference_at_the_top_of_the_address_space() {
        let top = u64::MAX;
        let (a, b, c) = (1, 2, 3);
        let read = [exact(a, b, 0, top, 16), exact(a, b, 16, top - 1, 16), exact(c, a, 0, 0, 16)];
        let plan = plan_copy_levels(&read);
        assert_eq!(plan, plan_copy_levels_reference(&read));
        assert_eq!(plan.deduped, 1, "A is read elsewhere, so the write covered later is dropped");
        let over = [exact(a, b, 0, top - 1, 1), exact(a, b, 16, top - 1, 1), exact(c, a, top - 1, 0, 1)];
        let plan = plan_copy_levels(&over);
        assert_eq!(plan, plan_copy_levels_reference(&over));
        assert_eq!(plan.deduped, 0, "bytes a copy reads are never dropped");
        let unread = [exact(a, b, 0, top, 16), exact(a, b, 16, top - 1, 16)];
        let plan = plan_copy_levels(&unread);
        assert_eq!(plan, plan_copy_levels_reference(&unread));
        assert_eq!(plan.deduped, 1, "the empty write at u64::MAX is covered by the later write ending there");

        let mut next = rng(0x70b0_ad5);
        let ats = [top, top - 1, top - 31, top - 64];
        for case in 0..2_000 {
            let count = 1 + next(12) as usize;
            let specs: Vec<CopySpec> = (0..count)
                .map(|_| {
                    let (at, len, from, offset) = (ats[next(4) as usize], 1 + next(95), 1 + next(5) as u32, next(100));
                    if next(6) == 0 { pooled(10 + next(2) as u32, from, offset, at, len) } else { exact(1 + next(3) as u32, from, offset, at, len) }
                })
                .collect();
            assert_eq!(plan_copy_levels(&specs), plan_copy_levels_reference(&specs), "case {case}: {specs:?}");
        }
    }

    #[test]
    #[ignore = "timing probe: run with --ignored --nocapture"]
    fn plan_copy_levels_heap_shape_timing_4600() {
        const COPIES: usize = 4_600;
        const ITERATIONS: u32 = 50;
        let mut next = rng(0x4600_4600);
        let mut cursor = [0u64; 2];
        let specs: Vec<CopySpec> = (0..COPIES)
            .map(|_| {
                let dst = next(2) as usize;
                let len = 64 * (1 + next(8));
                let at = if next(100) < 3 {
                    next(cursor[dst].max(1))
                } else {
                    cursor[dst] += len;
                    cursor[dst] - len
                };
                exact(1 + dst as u32, 100 + next(12) as u32, next(1 << 20), at, len)
            })
            .collect();
        let time = |plan: fn(&[CopySpec]) -> CopyPlan| {
            let start = std::time::Instant::now();
            let mut last = CopyPlan::default();
            for _ in 0..ITERATIONS {
                last = std::hint::black_box(plan(std::hint::black_box(&specs)));
            }
            (start.elapsed().as_nanos() as f64 / (f64::from(ITERATIONS) * COPIES as f64), last)
        };
        let (new_ns, new_plan) = time(plan_copy_levels);
        let (reference_ns, reference_plan) = time(plan_copy_levels_reference);
        assert_eq!(new_plan, reference_plan);
        println!("plan_copy_levels: {new_ns:.1} ns/copy, reference: {reference_ns:.1} ns/copy ({COPIES} copies, {ITERATIONS} iterations)");
    }

    #[test]
    fn self_overlap_split_memmove_both_directions() {
        let x = 1;
        let up = same_effect(&[exact(x, x, 0, 16, 40)], &[x]);
        hazard_free(&up, &[]);
        assert_eq!(
            up.levels,
            vec![vec![run(x, 40, x, 24, 16)], vec![run(x, 24, x, 8, 16)], vec![run(x, 16, x, 0, 8)]],
            "a copy to higher offsets goes back to front"
        );
        let down = same_effect(&[exact(x, x, 16, 0, 40)], &[x]);
        hazard_free(&down, &[]);
        assert_eq!(
            down.levels,
            vec![vec![run(x, 0, x, 16, 16)], vec![run(x, 16, x, 32, 16)], vec![run(x, 32, x, 48, 8)]],
            "a copy to lower offsets goes front to back"
        );
        let apart = same_effect(&[exact(x, x, 0, 32, 16)], &[x]);
        assert_eq!(apart.levels, vec![vec![run(x, 32, x, 0, 16)]], "a copy within a buffer that does not overlap itself stays whole");
    }

    #[test]
    fn identity_self_copy_dropped_as_noop() {
        let plan = same_effect(&[exact(1, 1, 8, 8, 32), exact(2, 3, 0, 0, 16)], &[1, 2, 3]);
        assert_eq!(plan.deduped, 1);
        assert_eq!(plan.levels, vec![vec![run(2, 0, 3, 0, 16)]]);
    }

    #[test]
    fn covered_copy_deduped_only_when_unread() {
        let (x, s, t, y) = (1, 2, 3, 4);
        let unread = same_effect(&[exact(x, s, 0, 0, 64), exact(x, t, 0, 0, 64)], &[x, s, t]);
        assert_eq!(unread.deduped, 1);
        assert_eq!(unread.levels, vec![vec![run(x, 0, t, 0, 64)]]);
        let read = same_effect(&[exact(x, s, 0, 0, 64), exact(y, x, 0, 0, 64), exact(x, t, 0, 0, 64)], &[x, s, t, y]);
        assert_eq!(read.deduped, 0, "X is read in the batch, so its earlier write stays");
        assert_eq!(read.levels.len(), 3);
    }

    #[test]
    fn zero_len_dropped() {
        let plan = plan_copy_levels(&[exact(1, 2, 0, 0, 0), pooled(10, 2, 0, 0, 0)]);
        assert_eq!(plan, CopyPlan { levels: Vec::new(), deduped: 2, coalesced: 0 });
    }

    #[test]
    fn coalesce_within_level_only() {
        let (x, s, y) = (1, 2, 3);
        let joined = same_effect(&[exact(x, s, 0, 0, 64), exact(x, s, 64, 64, 64)], &[x, s]);
        assert_eq!(joined.coalesced, 1);
        assert_eq!(joined.levels, vec![vec![run(x, 0, s, 0, 128)]]);
        let apart = same_effect(&[exact(x, s, 0, 0, 64), exact(y, x, 0, 0, 128), exact(x, s, 64, 64, 64)], &[x, s, y]);
        assert_eq!(apart.coalesced, 0, "contiguous runs in different levels stay apart");
        assert_eq!(apart.levels, vec![vec![run(x, 0, s, 0, 64)], vec![run(y, 0, x, 0, 128)], vec![run(x, 64, s, 64, 64)]]);
    }

    #[test]
    fn interval_max_map_keeps_the_pointwise_max_and_coalesces() {
        let mut map = IntervalMaxMap::default();
        let mut tmp = Vec::new();
        map.paint_max(0, 100, 1, &mut tmp);
        map.paint_max(50, 150, 0, &mut tmp);
        map.paint_max(120, 200, 3, &mut tmp);
        map.paint_max(100, 120, 1, &mut tmp);
        assert_eq!(map.intervals, vec![(0, 120, 1), (120, 200, 3)]);
        let mut map = IntervalMaxMap::default();
        map.paint_max(10, 20, 2, &mut tmp);
        assert_eq!((map.max_over(0, 10), map.max_over(19, 30), map.max_over(20, 30)), (None, Some(2), None));
    }

    #[test]
    fn single_dst_fast_path_matches_reference_on_overlapping_writes_and_reuses_scratch() {
        let heap = 50u32;
        let mut next = rng(0x7f11_c0de);
        let ids = [heap, 60, 61, 62, 63];
        for case in 0..1_000 {
            let count = 1 + next(32) as usize;
            let specs: Vec<CopySpec> = (0..count)
                .map(|_| {
                    let len = if next(8) == 0 { 0 } else { 1 + next(48) };
                    let at = next(200);
                    let from = 60 + next(4) as u32;
                    let offset = next(200);
                    exact(heap, from, offset, at, len)
                })
                .collect();
            let plan = same_effect(&specs, &ids);
            hazard_free(&plan, &[]);
            assert_eq!(plan, plan_copy_levels_reference(&specs), "single-dst case {case}: {specs:?}");
        }
        let specs: Vec<CopySpec> = (0..128u64)
            .map(|i| exact(heap, 60, i * 32, (i % 16) * 16, 24))
            .collect();
        let mut scratch = CopyPlannerScratch::new();
        let first = plan_copy_levels_into(&specs, &mut scratch);
        let entries_ptr = scratch.entries.as_ptr();
        let order_ptr = scratch.order.as_ptr();
        let level_ptr = scratch.level.as_ptr();
        let second = plan_copy_levels_into(&specs, &mut scratch);
        assert_eq!((first.level_count, first.deduped, first.coalesced), (second.level_count, second.deduped, second.coalesced));
        assert_eq!(scratch.entries.as_ptr(), entries_ptr, "entries scratch reused without realloc");
        assert_eq!(scratch.order.as_ptr(), order_ptr, "order scratch reused without realloc");
        assert_eq!(scratch.level.as_ptr(), level_ptr, "level scratch reused without realloc");
    }

    #[test]
    fn try_from_piece_copy_up_guard_rejects_non_pieces_and_dma_refusal_calls_dropped() {
        let up = |class, len| CopyUp {
            class,
            to: BufferId::from_parts(0x7b01, 1),
            from: OwnedBuffer::new(BufferId::from_parts(0x7b02, 1)),
            offset: 8,
            at: 16,
            len,
        };
        for class in [CopyClass::Heap, CopyClass::Object, CopyClass::Taken] {
            assert_eq!(CopySpec::try_from_piece_copy_up(&up(class, 64)), Err(CopyPlanError::UnsupportedCopyUpClass(class)));
        }
        let piece = CopySpec::try_from_piece_copy_up(&up(CopyClass::Pieces, 64)).expect("a piece copy is planned");
        assert_eq!(piece.dst(), CopyDst::Exact(BufferId::from_parts(0x7b01, 1)), "a piece copy writes its own piece buffer");
        assert_eq!(piece.src(), BufferId::from_parts(0x7b02, 1));
        assert_eq!((piece.offset(), piece.at(), piece.len()), (8, 16, 64));
        assert!(!piece.is_small_send());

        let b = LatchBackend::new();
        let host = Host::create_with_backend(b).expect("mock host");
        host.copy_send(0x7b00_0001, &[up(CopyClass::Heap, 64)]);
        assert!(b.discarded().is_empty() && b.submitted().is_empty(), "a refused copy_send takes no list");

        let dropped = uploads_dropped();
        let batch = host.record_and_submit_copy_queue(Uploads::new(vec![up(CopyClass::Heap, 64)], Vec::new(), None));
        assert!(batch.cmd.is_none() && batch.fence_val.is_none() && batch.held.is_empty());
        assert_eq!(b.discarded().len(), 1, "the refused copy list is discarded");
        assert!(b.submitted().is_empty());
        assert!(uploads_dropped() > dropped, "the refused uploads are counted as dropped");
        host.quiesce_for_shutdown();
    }

    #[test]
    fn texture_drain_failure_plan_excludes_failed_hosts_from_set_sent() {
        let mixed = plan_texture_drain(&[10, 20, 30], &[false, true, false], &[true; 3]);
        assert_eq!(mixed.surviving_uploads, vec![0, 2]);
        assert_eq!(mixed.requeue_uploads, vec![1]);
        assert_eq!(mixed.texture_upload_idxs, vec![0, 2]);
        assert_eq!(mixed.publish_hosts.into_iter().collect::<Vec<_>>(), vec![10, 30]);

        let all_failed = plan_texture_drain(&[10, 20], &[true, true], &[true; 2]);
        assert!(all_failed.surviving_uploads.is_empty());
        assert_eq!(all_failed.requeue_uploads, vec![0, 1]);
        assert!(all_failed.texture_upload_idxs.is_empty());
        assert!(all_failed.publish_hosts.is_empty());
    }

    #[test]
    fn texture_drain_skips_unmade_hosts_for_transitions() {
        let a = ImageId::from_parts(0x7801, 1);
        let c = ImageId::from_parts(0x7803, 1);
        let kept = made_textures([(10u32, Some(a)), (20, None), (30, Some(c))].into_iter());
        assert_eq!(kept, vec![(10, a), (30, c)]);
        assert!(made_textures([(20u32, None)].into_iter()).is_empty(), "no made host: no transition, no set_sent");
    }

    #[test]
    fn texture_drain_defers_all_uploads_for_partially_failed_host() {
        let second_failed = plan_texture_drain(&[10, 10, 20], &[false, true, false], &[true; 3]);
        assert_eq!(second_failed.surviving_uploads, vec![2]);
        assert_eq!(second_failed.requeue_uploads, vec![0, 1]);
        assert_eq!(second_failed.texture_upload_idxs, vec![2]);
        assert_eq!(second_failed.publish_hosts.into_iter().collect::<Vec<_>>(), vec![20]);

        let first_failed = plan_texture_drain(&[10, 20, 10], &[true, false, false], &[true; 3]);
        assert_eq!(first_failed.surviving_uploads, vec![1]);
        assert_eq!(first_failed.requeue_uploads, vec![0, 2]);
        assert_eq!(first_failed.texture_upload_idxs, vec![1]);
        assert_eq!(first_failed.publish_hosts.into_iter().collect::<Vec<_>>(), vec![20]);
    }

    #[test]
    fn a_failed_first_read_is_neither_transitioned_nor_published() {
        let plan = plan_texture_drain(&[10, 20, 20, 30], &[false; 4], &[false, false, true, false]);
        assert_eq!(plan.surviving_uploads, vec![0, 1, 2, 3], "uploads with no copy are taken, not retried");
        assert!(plan.requeue_uploads.is_empty());
        assert_eq!(plan.texture_upload_idxs, vec![2], "only a host with a recorded copy is transitioned");
        assert_eq!(
            plan.publish_hosts.into_iter().collect::<Vec<_>>(),
            vec![20],
            "a failed or released first read never reaches set_sent, so its unfilled image is never shown"
        );
    }

    #[test]
    fn rebase_footprints_updates_offsets_and_rejects_underflow_or_overflow() {
        let fp = |offset| PlacedSubresourceFootprint { offset, footprint: Default::default() };
        let mut copies = vec![(0, fp(512)), (1, fp(768))];
        assert!(rebase_footprints(&mut copies, 512, 2048));
        assert_eq!(copies.iter().map(|(_, f)| f.offset).collect::<Vec<_>>(), vec![2048, 2304]);

        let mut underflow = vec![(0, fp(512)), (1, fp(128))];
        assert!(!rebase_footprints(&mut underflow, 512, 1024));
        assert_eq!(underflow.iter().map(|(_, f)| f.offset).collect::<Vec<_>>(), vec![512, 128]);

        let mut overflow = vec![(0, fp(512)), (1, fp(1024))];
        assert!(!rebase_footprints(&mut overflow, 512, u64::MAX - 16));
        assert_eq!(overflow.iter().map(|(_, f)| f.offset).collect::<Vec<_>>(), vec![512, 1024]);
    }
}
