use std::sync::Arc;

use super::{BackRows, OwnedBuffer};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct IntervalSet {
    ranges: Vec<(usize, usize)>,
    prefix: Vec<usize>,
}

impl IntervalSet {
    pub(super) const fn new() -> Self {
        Self { ranges: Vec::new(), prefix: Vec::new() }
    }

    fn from_single(from: usize, to: usize) -> Self {
        Self { ranges: vec![(from, to)], prefix: Vec::new() }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    pub(super) fn len(&self) -> usize {
        self.ranges.len()
    }

    pub(super) fn clear(&mut self) {
        self.ranges.clear();
        self.prefix.clear();
    }

    pub(super) fn iter(&self) -> std::slice::Iter<'_, (usize, usize)> {
        self.ranges.iter()
    }

    pub(super) fn push_raw(&mut self, from: usize, to: usize) {
        if from < to {
            self.ranges.push((from, to));
        }
    }

    fn rebuild_prefix(&mut self) {
        self.prefix.clear();
        if self.ranges.len() <= 1 {
            return;
        }
        self.prefix.reserve(self.ranges.len() + 1);
        let mut acc = 0usize;
        self.prefix.push(0);
        for &(a, b) in &self.ranges {
            acc = acc.saturating_add(b - a);
            self.prefix.push(acc);
        }
    }

    pub(super) fn normalize(&mut self) {
        if self.ranges.len() <= 1 {
            self.prefix.clear();
            return;
        }
        self.ranges.sort_unstable_by_key(|&(a, b)| (a, b));
        let mut w = 0usize;
        for i in 1..self.ranges.len() {
            let (a, b) = self.ranges[i];
            if a <= self.ranges[w].1 {
                if b > self.ranges[w].1 {
                    self.ranges[w].1 = b;
                }
            } else {
                w += 1;
                self.ranges[w] = (a, b);
            }
        }
        self.ranges.truncate(w + 1);
        self.rebuild_prefix();
    }

    pub(super) fn merge_from(&mut self, mut other: Self) {
        if other.ranges.is_empty() {
            return;
        }
        if self.ranges.is_empty() {
            *self = other;
            return;
        }
        self.ranges.append(&mut other.ranges);
        self.normalize();
    }

    pub(super) fn overlaps(&self, from: usize, to: usize) -> bool {
        if from >= to || self.ranges.is_empty() {
            return false;
        }
        let idx = self.ranges.partition_point(|&(_, end)| end <= from);
        idx < self.ranges.len() && self.ranges[idx].0 < to
    }

    pub(super) fn covered_len(&self, from: usize, to: usize) -> usize {
        if from >= to || self.ranges.is_empty() {
            return 0;
        }
        if self.ranges.len() == 1 {
            let (a, b) = self.ranges[0];
            return b.min(to).saturating_sub(a.max(from));
        }
        let first = self.ranges.partition_point(|&(_, end)| end <= from);
        if first >= self.ranges.len() || self.ranges[first].0 >= to {
            return 0;
        }
        let last = self.ranges.partition_point(|&(start, _)| start < to);
        if first + 1 == last {
            let (a, b) = self.ranges[first];
            return b.min(to).saturating_sub(a.max(from));
        }
        let head = self.ranges[first].1 - self.ranges[first].0.max(from);
        let mid = self.prefix[last - 1] - self.prefix[first + 1];
        let tail = self.ranges[last - 1].1.min(to) - self.ranges[last - 1].0;
        head + mid + tail
    }
}

#[derive(Default)]
pub(super) struct FlightAccess {
    gpu_writes: Vec<(usize, IntervalSet)>,
    all_gpu_writes: IntervalSet,
    multi_gpu_writes: IntervalSet,
    title_writes: IntervalSet,
    raw_gpu_writes: Vec<(Arc<crate::shadow::Shadow>, usize, usize)>,
    built: bool,
}

impl FlightAccess {
    pub(super) const fn new() -> Self {
        Self {
            gpu_writes: Vec::new(),
            all_gpu_writes: IntervalSet::new(),
            multi_gpu_writes: IntervalSet::new(),
            title_writes: IntervalSet::new(),
            raw_gpu_writes: Vec::new(),
            built: false,
        }
    }

    pub(super) fn is_built(&self) -> bool {
        self.built
    }

    pub(super) fn is_empty(&self) -> bool {
        self.gpu_writes.is_empty() && self.title_writes.is_empty() && self.raw_gpu_writes.is_empty()
    }

    pub(super) fn len(&self) -> usize {
        self.title_writes.len() + self.gpu_writes.iter().map(|(_, s)| s.len()).sum::<usize>()
    }

    pub(super) fn clear(&mut self) {
        self.gpu_writes.clear();
        self.all_gpu_writes.clear();
        self.multi_gpu_writes.clear();
        self.title_writes.clear();
        self.raw_gpu_writes.clear();
        self.built = false;
    }

    pub(super) fn take_index(&mut self) -> Self {
        Self {
            gpu_writes: std::mem::take(&mut self.gpu_writes),
            all_gpu_writes: std::mem::take(&mut self.all_gpu_writes),
            multi_gpu_writes: std::mem::take(&mut self.multi_gpu_writes),
            title_writes: std::mem::take(&mut self.title_writes),
            raw_gpu_writes: Vec::new(),
            built: std::mem::replace(&mut self.built, false),
        }
    }

    pub(super) fn raw_gpu_writes(&self) -> &[(Arc<crate::shadow::Shadow>, usize, usize)] {
        &self.raw_gpu_writes
    }

    pub(super) fn take_raw_gpu_writes(&mut self) -> Vec<(Arc<crate::shadow::Shadow>, usize, usize)> {
        std::mem::take(&mut self.raw_gpu_writes)
    }

    pub(super) fn drain_pending_writes(&mut self) {
        for (sh, addr, len) in std::mem::take(&mut self.raw_gpu_writes) {
            sh.copy_back_done(&[(addr, addr.saturating_add(len))]);
        }
    }

    pub(super) fn add_staged_gpu_writes(&mut self, writes: Vec<(Arc<crate::shadow::Shadow>, usize, usize)>) {
        if writes.is_empty() {
            return;
        }
        let mut raw = Vec::with_capacity(writes.len());
        for &(ref sh, addr, len) in &writes {
            let end = addr.saturating_add(len);
            if addr < end {
                raw.push((Arc::as_ptr(sh) as usize, addr, end));
            }
        }
        self.raw_gpu_writes.extend(writes);
        self.add_gpu_intervals(raw);
    }

    pub(super) fn index_flight(
        &mut self,
        gpu_writes: &[(Arc<crate::shadow::Shadow>, usize, usize)],
        backs: &[(OwnedBuffer, usize, BackRows)],
        writes: &[(usize, crate::queue::Written, usize)],
    ) {
        if !gpu_writes.is_empty() {
            let mut raw = Vec::with_capacity(gpu_writes.len());
            for (sh, addr, len) in gpu_writes {
                let end = addr.saturating_add(*len);
                if *addr < end {
                    raw.push((Arc::as_ptr(sh) as usize, *addr, end));
                }
            }
            self.add_gpu_intervals(raw);
        }
        let mut added_title = false;
        for &(_, dst, rows) in backs {
            let (start, end) = rows.title_range(dst);
            if start < end {
                self.title_writes.push_raw(start, end);
                added_title = true;
            }
        }
        for &(at, _, n) in writes {
            let end = at.saturating_add(n);
            if at < end {
                self.title_writes.push_raw(at, end);
                added_title = true;
            }
        }
        if added_title {
            self.title_writes.normalize();
        }
        self.built = true;
    }

    pub(super) fn merge_from(&mut self, mut other: Self) {
        if other.is_empty() {
            return;
        }
        if !other.gpu_writes.is_empty() {
            if self.gpu_writes.is_empty() {
                self.gpu_writes = other.gpu_writes;
                self.all_gpu_writes = other.all_gpu_writes;
                self.multi_gpu_writes = other.multi_gpu_writes;
            } else {
                self.merge_sorted_gpu_writes(other.gpu_writes);
                self.rebuild_gpu_union();
            }
        }
        self.title_writes.merge_from(other.title_writes);
        if !other.raw_gpu_writes.is_empty() {
            self.raw_gpu_writes.append(&mut other.raw_gpu_writes);
        }
    }

    pub(super) fn overlaps_shadow_gpu_write(&self, shadow_key: usize, from: usize, to: usize) -> bool {
        if from >= to || self.gpu_writes.is_empty() {
            return false;
        }
        match self.gpu_writes.binary_search_by_key(&shadow_key, |&(k, _)| k) {
            Ok(idx) => self.gpu_writes[idx].1.overlaps(from, to),
            Err(_) => false,
        }
    }

    pub(super) fn overlaps_title_write(&self, owner: Option<usize>, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        if self.title_writes.overlaps(from, to) {
            return true;
        }
        match self.gpu_writes.len() {
            0 => false,
            1 => {
                let (k, ref set) = self.gpu_writes[0];
                owner != Some(k) && set.overlaps(from, to)
            }
            _ => {
                let all_len = self.all_gpu_writes.covered_len(from, to);
                if all_len == 0 {
                    return false;
                }
                let Some(owner_key) = owner else {
                    return true;
                };
                if self.multi_gpu_writes.overlaps(from, to) {
                    return true;
                }
                let own_len = match self.gpu_writes.binary_search_by_key(&owner_key, |&(k, _)| k) {
                    Ok(idx) => self.gpu_writes[idx].1.covered_len(from, to),
                    Err(_) => 0,
                };
                all_len > own_len
            }
        }
    }

    fn group_sorted_gpu_intervals(mut raw: Vec<(usize, usize, usize)>) -> Vec<(usize, IntervalSet)> {
        if raw.is_empty() {
            return Vec::new();
        }
        if raw.len() == 1 {
            let (k, a, b) = raw[0];
            return vec![(k, IntervalSet::from_single(a, b))];
        }
        raw.sort_unstable();
        let mut grouped: Vec<(usize, IntervalSet)> = Vec::new();
        let mut iter = raw.into_iter();
        let (mut cur_key, mut cur_a, mut cur_b) = iter.next().unwrap();
        let mut cur_set = IntervalSet::new();
        for (k, a, b) in iter {
            if k == cur_key {
                if a <= cur_b {
                    if b > cur_b {
                        cur_b = b;
                    }
                } else {
                    cur_set.push_raw(cur_a, cur_b);
                    cur_a = a;
                    cur_b = b;
                }
            } else {
                cur_set.push_raw(cur_a, cur_b);
                cur_set.rebuild_prefix();
                grouped.push((cur_key, cur_set));
                cur_key = k;
                cur_a = a;
                cur_b = b;
                cur_set = IntervalSet::new();
            }
        }
        cur_set.push_raw(cur_a, cur_b);
        cur_set.rebuild_prefix();
        grouped.push((cur_key, cur_set));
        grouped
    }

    fn merge_sorted_gpu_writes(&mut self, other: Vec<(usize, IntervalSet)>) {
        let left = std::mem::take(&mut self.gpu_writes);
        let mut merged = Vec::with_capacity(left.len() + other.len());
        let mut li = left.into_iter().peekable();
        let mut ri = other.into_iter().peekable();
        loop {
            match (li.peek(), ri.peek()) {
                (Some((lk, _)), Some((rk, _))) => match lk.cmp(rk) {
                    std::cmp::Ordering::Less => merged.push(li.next().unwrap()),
                    std::cmp::Ordering::Greater => merged.push(ri.next().unwrap()),
                    std::cmp::Ordering::Equal => {
                        let (k, mut lset) = li.next().unwrap();
                        let (_, rset) = ri.next().unwrap();
                        lset.merge_from(rset);
                        merged.push((k, lset));
                    }
                },
                (Some(_), None) => {
                    merged.extend(li);
                    break;
                }
                (None, Some(_)) => {
                    merged.extend(ri);
                    break;
                }
                (None, None) => break,
            }
        }
        self.gpu_writes = merged;
    }

    fn add_gpu_intervals(&mut self, raw: Vec<(usize, usize, usize)>) {
        if raw.is_empty() {
            return;
        }
        let grouped = Self::group_sorted_gpu_intervals(raw);
        if self.gpu_writes.is_empty() {
            self.gpu_writes = grouped;
        } else {
            self.merge_sorted_gpu_writes(grouped);
        }
        self.rebuild_gpu_union();
    }

    fn rebuild_gpu_union(&mut self) {
        self.all_gpu_writes.clear();
        self.multi_gpu_writes.clear();
        if self.gpu_writes.len() <= 1 {
            return;
        }
        let total: usize = self.gpu_writes.iter().map(|(_, s)| s.len()).sum();
        let mut flat = Vec::with_capacity(total);
        for (_, set) in &self.gpu_writes {
            flat.extend_from_slice(&set.ranges);
        }
        if flat.is_empty() {
            return;
        }
        flat.sort_unstable();
        let (mut cur_a, mut cur_b) = flat[0];
        for &(a, b) in &flat[1..] {
            if a < cur_b {
                self.multi_gpu_writes.push_raw(a, b.min(cur_b));
            }
            if a <= cur_b {
                if b > cur_b {
                    cur_b = b;
                }
            } else {
                self.all_gpu_writes.push_raw(cur_a, cur_b);
                cur_a = a;
                cur_b = b;
            }
        }
        self.all_gpu_writes.push_raw(cur_a, cur_b);
        self.all_gpu_writes.rebuild_prefix();
        self.multi_gpu_writes.normalize();
    }

    #[cfg(test)]
    pub(super) fn push_range_for_test(&mut self, owner: usize, from: usize, to: usize) {
        if from >= to {
            return;
        }
        if owner == 0 {
            self.title_writes.push_raw(from, to);
            self.title_writes.normalize();
        } else {
            self.add_gpu_intervals(vec![(owner, from, to)]);
        }
        self.built = true;
    }

    #[cfg(test)]
    pub(super) fn from_raw_parts_for_test(gpu_writes: &[(usize, usize, usize)], title_writes: &[(usize, usize)]) -> Self {
        let mut out = Self::new();
        let mut raw = Vec::with_capacity(gpu_writes.len());
        for &(key, addr, len) in gpu_writes {
            let end = addr.saturating_add(len);
            if addr < end {
                raw.push((key, addr, end));
            }
        }
        out.add_gpu_intervals(raw);
        for &(addr, len) in title_writes {
            let end = addr.saturating_add(len);
            if addr < end {
                out.title_writes.push_raw(addr, end);
            }
        }
        out.title_writes.normalize();
        out.built = true;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{FlightAccess, IntervalSet};

    struct XorShift64(u64);

    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn range(&mut self, bound: usize) -> usize {
            (self.next() as usize) % bound
        }
    }

    fn linear_shadow_overlap(raw: &[(usize, usize, usize)], key: usize, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        raw.iter().any(|&(k, a, len)| {
            let e = a.saturating_add(len);
            k == key && a < e && from < e && a < to
        })
    }

    fn linear_title_overlap(
        gpu_raw: &[(usize, usize, usize)],
        title_raw: &[(usize, usize)],
        owner: Option<usize>,
        from: usize,
        to: usize,
    ) -> bool {
        if from >= to {
            return false;
        }
        let hit_title = title_raw.iter().any(|&(a, len)| {
            let e = a.saturating_add(len);
            a < e && from < e && a < to
        });
        let hit_gpu = gpu_raw.iter().any(|&(k, a, len)| {
            let e = a.saturating_add(len);
            owner != Some(k) && a < e && from < e && a < to
        });
        hit_title || hit_gpu
    }

    #[test]
    fn access_summary_equals_linear_scan() {
        let mut rng = XorShift64(0x9e37_79b9_7f4a_7c15);
        for _trial in 0..400 {
            let n_shadows = 1 + rng.range(6);
            let keys: Vec<usize> = (1..=n_shadows).map(|i| i * 0x1000).collect();
            let n_gpu = rng.range(24);
            let n_title = rng.range(16);
            let mut gpu_raw = Vec::with_capacity(n_gpu);
            for _ in 0..n_gpu {
                let k = keys[rng.range(n_shadows)];
                let addr = rng.range(256);
                let len = if rng.range(8) == 0 { 0 } else { rng.range(48) };
                gpu_raw.push((k, addr, len));
            }
            let mut title_raw = Vec::with_capacity(n_title);
            for _ in 0..n_title {
                let addr = rng.range(256);
                let len = if rng.range(8) == 0 { 0 } else { rng.range(48) };
                title_raw.push((addr, len));
            }

            let split_g = rng.range(n_gpu + 1);
            let split_t = rng.range(n_title + 1);
            let mut merged = FlightAccess::from_raw_parts_for_test(&gpu_raw[..split_g], &title_raw[..split_t]);
            let other = FlightAccess::from_raw_parts_for_test(&gpu_raw[split_g..], &title_raw[split_t..]);
            merged.merge_from(other);
            let direct = FlightAccess::from_raw_parts_for_test(&gpu_raw, &title_raw);

            for _q in 0..40 {
                let lo = rng.range(280);
                let span = rng.range(64);
                let hi = if rng.range(10) == 0 { lo } else { lo.saturating_add(span) };
                for &k in &keys {
                    let want = linear_shadow_overlap(&gpu_raw, k, lo, hi);
                    assert_eq!(direct.overlaps_shadow_gpu_write(k, lo, hi), want);
                    assert_eq!(merged.overlaps_shadow_gpu_write(k, lo, hi), want);
                    let want_t = linear_title_overlap(&gpu_raw, &title_raw, Some(k), lo, hi);
                    assert_eq!(direct.overlaps_title_write(Some(k), lo, hi), want_t);
                    assert_eq!(merged.overlaps_title_write(Some(k), lo, hi), want_t);
                }
                let want_missing = linear_shadow_overlap(&gpu_raw, 0xdead, lo, hi);
                assert_eq!(direct.overlaps_shadow_gpu_write(0xdead, lo, hi), want_missing);
                assert_eq!(merged.overlaps_shadow_gpu_write(0xdead, lo, hi), want_missing);
                let want_none = linear_title_overlap(&gpu_raw, &title_raw, None, lo, hi);
                assert_eq!(direct.overlaps_title_write(None, lo, hi), want_none);
                assert_eq!(merged.overlaps_title_write(None, lo, hi), want_none);
            }
        }
    }

    #[test]
    fn interval_set_coalesces_adjacent_and_respects_half_open_boundaries() {
        let mut set = IntervalSet::new();
        assert!(set.is_empty());
        set.push_raw(10, 10);
        set.push_raw(20, 10);
        set.push_raw(10, 20);
        set.push_raw(20, 30);
        set.push_raw(50, 60);
        set.push_raw(55, 70);
        set.normalize();
        assert_eq!(set.iter().copied().collect::<Vec<_>>(), vec![(10, 30), (50, 70)]);
        assert!(!set.overlaps(0, 10));
        assert!(set.overlaps(9, 11));
        assert!(set.overlaps(29, 31));
        assert!(!set.overlaps(30, 50));
        assert!(set.overlaps(49, 51));
        assert!(set.overlaps(69, 71));
        assert!(!set.overlaps(70, 90));
        assert!(!set.overlaps(15, 15));
    }
}
