//! One registry for fault and diagnostic counters from every crate: lock-free statics that link themselves on first use.

use std::fmt::{self, Write as _};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};

/// What a counter's count means.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FaultKind {
    /// Something went wrong and the layer fell back; expected 0.
    Fault,
    /// A release invariant failed ([`invariant_failed!`](crate::invariant_failed)); expected 0.
    Invariant,
    /// A plain tally with no expected value.
    Count,
}

impl FaultKind {
    pub const fn label(self) -> &'static str {
        match self {
            FaultKind::Fault => "fault",
            FaultKind::Invariant => "invariant",
            FaultKind::Count => "count",
        }
    }

    pub const fn expects_zero(self) -> bool {
        !matches!(self, FaultKind::Count)
    }
}

/// A named counter, declared as a `static` anywhere and joined to the registry the first time it is counted or registered.
pub struct FaultCounter {
    kind: FaultKind,
    subsystem: &'static str,
    name: &'static str,
    what: &'static str,
    count: AtomicU64,
    linked: AtomicBool,
    next: AtomicPtr<FaultCounter>,
}

static HEAD: AtomicPtr<FaultCounter> = AtomicPtr::new(ptr::null_mut());

impl FaultCounter {
    pub const fn new(kind: FaultKind, subsystem: &'static str, name: &'static str) -> Self {
        Self {
            kind,
            subsystem,
            name,
            what: "",
            count: AtomicU64::new(0),
            linked: AtomicBool::new(false),
            next: AtomicPtr::new(ptr::null_mut()),
        }
    }

    /// The same counter with a plain-words description for tables.
    pub const fn what(mut self, what: &'static str) -> Self {
        self.what = what;
        self
    }

    /// Count `n` and return the new total.
    #[inline]
    pub fn add(&'static self, n: u64) -> u64 {
        let prev = self.count.fetch_add(n, Ordering::Relaxed);
        if prev == 0 {
            self.register();
        }
        prev.wrapping_add(n)
    }

    /// Count one and return the new total (feed it to [`should_warn_pow2`]).
    #[inline]
    pub fn hit(&'static self) -> u64 {
        self.add(1)
    }

    pub fn get(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    pub const fn kind(&self) -> FaultKind {
        self.kind
    }

    pub const fn subsystem(&self) -> &'static str {
        self.subsystem
    }

    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// Join the registry now so snapshots list the counter at 0; idempotent.
    #[cold]
    pub fn register(&'static self) {
        if self.linked.swap(true, Ordering::AcqRel) {
            return;
        }
        let me = ptr::from_ref(self).cast_mut();
        let mut head = HEAD.load(Ordering::Acquire);
        loop {
            self.next.store(head, Ordering::Relaxed);
            match HEAD.compare_exchange_weak(head, me, Ordering::Release, Ordering::Acquire) {
                Ok(_) => return,
                Err(now) => head = now,
            }
        }
    }
}

impl fmt::Debug for FaultCounter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FaultCounter")
            .field("kind", &self.kind)
            .field("subsystem", &self.subsystem)
            .field("name", &self.name)
            .field("count", &self.get())
            .finish()
    }
}

/// Every registered counter, newest first; each appears once.
fn registered() -> impl Iterator<Item = &'static FaultCounter> {
    let mut at = HEAD.load(Ordering::Acquire);
    std::iter::from_fn(move || {
        // SAFETY: only `register` writes these pointers, each from a `&'static FaultCounter`.
        let node: &'static FaultCounter = unsafe { at.as_ref() }?;
        at = node.next.load(Ordering::Acquire);
        Some(node)
    })
}

/// One row of a snapshot: counters sharing a subsystem and name are summed into one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaultEntry {
    pub kind: FaultKind,
    pub subsystem: &'static str,
    pub name: &'static str,
    pub what: &'static str,
    pub count: u64,
}

/// Every registered counter, merged by subsystem and name and sorted by them.
pub fn snapshot() -> Vec<FaultEntry> {
    let mut rows: Vec<FaultEntry> = registered()
        .map(|c| FaultEntry {
            kind: c.kind,
            subsystem: c.subsystem,
            name: c.name,
            what: c.what,
            count: c.get(),
        })
        .collect();
    rows.sort_by(|a, b| (a.subsystem, a.name, a.kind).cmp(&(b.subsystem, b.name, b.kind)));
    rows.dedup_by(|later, kept| {
        if (later.subsystem, later.name) != (kept.subsystem, kept.name) {
            return false;
        }
        kept.count = kept.count.wrapping_add(later.count);
        if kept.what.is_empty() {
            kept.what = later.what;
        }
        true
    });
    rows
}

/// [`snapshot`] without the rows at 0.
pub fn snapshot_nonzero() -> Vec<FaultEntry> {
    let mut rows = snapshot();
    rows.retain(|r| r.count != 0);
    rows
}

/// True on the 1st, 2nd, 4th, 8th, ... hit, so a hot fault is said at once and then ever more rarely.
#[inline]
pub const fn should_warn_pow2(count: u64) -> bool {
    count.is_power_of_two()
}

/// Rows as `subsystem.name=count` separated by spaces, for a periodic stats line; empty when there are none.
pub fn format_compact_line(rows: &[FaultEntry]) -> String {
    let mut line = String::new();
    for r in rows {
        if !line.is_empty() {
            line.push(' ');
        }
        let _ = write!(line, "{}.{}={}", r.subsystem, r.name, r.count);
    }
    line
}

/// Rows as an aligned table with a header, one line each, for the shutdown summary and zip-logs.
pub fn format_table(rows: &[FaultEntry]) -> String {
    let counts: Vec<String> = rows.iter().map(|r| r.count.to_string()).collect();
    let w_sub = rows
        .iter()
        .map(|r| r.subsystem.len())
        .fold("subsystem".len(), usize::max);
    let w_name = rows
        .iter()
        .map(|r| r.name.len())
        .fold("name".len(), usize::max);
    let w_kind = rows
        .iter()
        .map(|r| r.kind.label().len())
        .fold("kind".len(), usize::max);
    let w_count = counts
        .iter()
        .map(String::len)
        .fold("count".len(), usize::max);
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:w_sub$}  {:w_name$}  {:w_kind$}  {:>w_count$}  expected  what",
        "subsystem", "name", "kind", "count"
    );
    for (r, count) in rows.iter().zip(&counts) {
        let expected = if r.kind.expects_zero() { "0" } else { "-" };
        let line = format!(
            "{:w_sub$}  {:w_name$}  {:w_kind$}  {:>w_count$}  {:8}  {}",
            r.subsystem,
            r.name,
            r.kind.label(),
            count,
            expected,
            r.what
        );
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

/// Count a failed release invariant on `counter` and say it as an error on each power-of-two hit; returns the new total.
#[cold]
pub fn invariant_failed(counter: &'static FaultCounter, detail: fmt::Arguments<'_>) -> u64 {
    let nth = counter.hit();
    if should_warn_pow2(nth) {
        let (subsystem, name) = (counter.subsystem, counter.name);
        if tracing::dispatcher::has_been_set() {
            tracing::error!(
                subsystem,
                name,
                nth,
                "{subsystem}: invariant {name} failed: {detail} (expected 0; said at each count that doubles)"
            );
        } else {
            eprintln!("{subsystem}: invariant {name} failed: {detail} (nth={nth}, expected 0)");
        }
    }
    nth
}

/// `invariant_failed!(subsystem, name, "detail {x}", ...)`: count and say a failed release invariant on a per-site X1 counter.
#[macro_export]
macro_rules! invariant_failed {
    ($subsystem:expr, $name:expr, $($detail:tt)+) => {{
        static COUNTER: $crate::faults::FaultCounter =
            $crate::faults::FaultCounter::new($crate::faults::FaultKind::Invariant, $subsystem, $name);
        $crate::faults::invariant_failed(&COUNTER, ::std::format_args!($($detail)+))
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows_of(subsystem: &str) -> Vec<FaultEntry> {
        snapshot()
            .into_iter()
            .filter(|r| r.subsystem == subsystem)
            .collect()
    }

    fn links_of(c: &'static FaultCounter) -> usize {
        registered().filter(|n| ptr::eq(*n, c)).count()
    }

    #[test]
    fn unhit_counter_is_not_listed_until_hit_or_registered() {
        static LAZY: FaultCounter = FaultCounter::new(FaultKind::Fault, "test.lazy", "lazy");
        static EAGER: FaultCounter = FaultCounter::new(FaultKind::Count, "test.lazy", "eager");
        assert_eq!(links_of(&LAZY), 0);
        EAGER.register();
        EAGER.register();
        assert_eq!(links_of(&EAGER), 1);
        assert_eq!(rows_of("test.lazy").len(), 1);
        assert_eq!(LAZY.hit(), 1);
        assert_eq!(LAZY.add(4), 5);
        assert_eq!(links_of(&LAZY), 1);
        let rows = rows_of("test.lazy");
        assert_eq!(
            rows.iter().map(|r| (r.name, r.count)).collect::<Vec<_>>(),
            [("eager", 0), ("lazy", 5)]
        );
    }

    #[test]
    fn concurrent_hits_are_all_counted_and_linked_once() {
        static HOT: FaultCounter = FaultCounter::new(FaultKind::Fault, "test.concurrent", "hot");
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..10_000 {
                        HOT.hit();
                    }
                });
            }
        });
        assert_eq!(HOT.get(), 80_000);
        assert_eq!(links_of(&HOT), 1);
    }

    #[test]
    fn concurrent_registration_links_each_counter_once() {
        static MANY: [FaultCounter; 64] =
            [const { FaultCounter::new(FaultKind::Count, "test.many", "same") }; 64];
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for c in &MANY {
                        c.hit();
                    }
                });
            }
        });
        for c in &MANY {
            assert_eq!(links_of(c), 1);
            assert_eq!(c.get(), 8);
        }
        assert_eq!(
            rows_of("test.many"),
            [FaultEntry {
                kind: FaultKind::Count,
                subsystem: "test.many",
                name: "same",
                what: "",
                count: 8 * 64,
            }]
        );
    }

    #[test]
    fn same_name_from_two_sites_merges_into_one_row() {
        static SITE_A: FaultCounter = FaultCounter::new(FaultKind::Fault, "test.dedup", "dropped");
        static SITE_B: FaultCounter =
            FaultCounter::new(FaultKind::Fault, "test.dedup", "dropped").what("write dropped");
        static OTHER: FaultCounter = FaultCounter::new(FaultKind::Fault, "test.dedup", "other");
        SITE_A.add(2);
        SITE_B.add(3);
        OTHER.hit();
        let rows = rows_of("test.dedup");
        assert_eq!(rows.len(), 2);
        assert_eq!(
            (rows[0].name, rows[0].count, rows[0].what),
            ("dropped", 5, "write dropped")
        );
        assert_eq!((rows[1].name, rows[1].count), ("other", 1));
    }

    #[test]
    fn snapshot_nonzero_drops_rows_at_zero() {
        static ZERO: FaultCounter = FaultCounter::new(FaultKind::Fault, "test.nonzero", "zero");
        static ONE: FaultCounter = FaultCounter::new(FaultKind::Fault, "test.nonzero", "one");
        ZERO.register();
        ONE.hit();
        assert_eq!(rows_of("test.nonzero").len(), 2);
        let nonzero: Vec<_> = snapshot_nonzero()
            .into_iter()
            .filter(|r| r.subsystem == "test.nonzero")
            .collect();
        assert_eq!(nonzero.iter().map(|r| r.name).collect::<Vec<_>>(), ["one"]);
        assert!(snapshot_nonzero().iter().all(|r| r.count != 0));
    }

    #[test]
    fn should_warn_pow2_fires_on_powers_of_two_only() {
        let fired: Vec<u64> = (0..=40).filter(|&n| should_warn_pow2(n)).collect();
        assert_eq!(fired, [1, 2, 4, 8, 16, 32]);
        assert!(should_warn_pow2(1 << 63));
        assert!(!should_warn_pow2(u64::MAX));
    }

    #[test]
    fn compact_line_lists_rows_in_order() {
        let rows = [
            FaultEntry {
                kind: FaultKind::Fault,
                subsystem: "vk.desc",
                name: "slot_overflow",
                what: "",
                count: 3,
            },
            FaultEntry {
                kind: FaultKind::Count,
                subsystem: "loader",
                name: "thunks",
                what: "x",
                count: 12,
            },
        ];
        assert_eq!(
            format_compact_line(&rows),
            "vk.desc.slot_overflow=3 loader.thunks=12"
        );
        assert_eq!(format_compact_line(&[]), "");
    }

    #[test]
    fn table_aligns_columns_and_marks_expected_zero() {
        let rows = [
            FaultEntry {
                kind: FaultKind::Fault,
                subsystem: "vk.desc",
                name: "slot_overflow",
                what: "write dropped",
                count: 3,
            },
            FaultEntry {
                kind: FaultKind::Invariant,
                subsystem: "hle",
                name: "arena",
                what: "",
                count: 1024,
            },
            FaultEntry {
                kind: FaultKind::Count,
                subsystem: "loader",
                name: "thunks",
                what: "",
                count: 7,
            },
        ];
        let want = "\
subsystem  name           kind       count  expected  what
vk.desc    slot_overflow  fault          3  0         write dropped
hle        arena          invariant   1024  0
loader     thunks         count          7  -
";
        assert_eq!(format_table(&rows), want);
        assert_eq!(
            format_table(&[]),
            "subsystem  name  kind  count  expected  what\n"
        );
    }

    #[test]
    fn invariant_failed_counts_each_site_under_its_name() {
        let site =
            |x: u32| crate::invariant_failed!("test.invariant", "site", "value {x} out of range");
        assert_eq!(site(1), 1);
        assert_eq!(site(2), 2);
        let other = crate::invariant_failed!("test.invariant", "site", "another site, same name");
        assert_eq!(other, 1);
        let rows = rows_of("test.invariant");
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].kind, rows[0].count), (FaultKind::Invariant, 3));
    }
}
