use crate::manifest::{Cell, Manifest};
use crate::scan::ZeroExec;
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Dropped,
    Scan,
    Reduce,
    Store,
    ImageWrite,
    Atomic,
    ZeroExec,
    Barrier,
    BarrierTotal,
    Validation,
    SpirvVal,
}

impl Kind {
    pub const ALL: [Kind; 11] = [
        Kind::Dropped,
        Kind::Scan,
        Kind::Reduce,
        Kind::Store,
        Kind::ImageWrite,
        Kind::Atomic,
        Kind::ZeroExec,
        Kind::Barrier,
        Kind::BarrierTotal,
        Kind::Validation,
        Kind::SpirvVal,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Kind::Dropped => "dropped",
            Kind::Scan => "scan",
            Kind::Reduce => "reduce",
            Kind::Store => "store",
            Kind::ImageWrite => "image_write",
            Kind::Atomic => "atomic",
            Kind::ZeroExec => "zero_exec",
            Kind::Barrier => "barrier",
            Kind::BarrierTotal => "barrier_total",
            Kind::Validation => "validation",
            Kind::SpirvVal => "spirv_val",
        }
    }

    pub fn parse(s: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|k| k.name() == s)
    }
}

#[derive(Clone, Debug)]
pub struct Failure {
    pub wave: u32,
    pub hash: u64,
    pub stage: String,
    pub kind: Kind,
    pub detail: String,
    pub allowed: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Allow {
    entries: HashSet<(u64, Kind)>,
}

impl Allow {
    pub fn parse(text: &str) -> Result<Allow, String> {
        let mut entries = HashSet::new();
        for (n, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let mut it = line.split_whitespace();
            let (Some(h), Some(k), None) = (it.next(), it.next(), it.next()) else {
                return Err(format!("allowlist line {}: want `<hash> <kind>`", n + 1));
            };
            let hash = u64::from_str_radix(h, 16).map_err(|e| format!("allowlist line {}: {e}", n + 1))?;
            let kind = Kind::parse(k).ok_or_else(|| format!("allowlist line {}: unknown kind {k:?}", n + 1))?;
            entries.insert((hash, kind));
        }
        Ok(Allow { entries })
    }

    pub fn allows(&self, hash: u64, kind: Kind) -> bool {
        self.entries.contains(&(hash, kind))
    }
}

#[derive(Clone, Debug)]
pub struct Options {
    pub barrier_slack: u32,
    pub barrier_total_pct: Option<f64>,
    pub allow_missing: bool,
    pub gate_dead_latch: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { barrier_slack: 0, barrier_total_pct: None, allow_missing: false, gate_dead_latch: true }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub failures: Vec<Failure>,
}

impl Report {
    pub fn blocking(&self) -> impl Iterator<Item = &Failure> {
        self.failures.iter().filter(|f| !f.allowed)
    }

    pub fn passed(&self) -> bool {
        self.blocking().next().is_none()
    }
}

pub fn check(base: &Manifest, cur: &Manifest, opts: &Options, allow: &Allow) -> Result<Report, String> {
    let mut report = Report::default();
    for &wave in &cur.waves {
        let bi = base
            .wave_index(wave)
            .ok_or_else(|| format!("baseline has no wave {wave} (baseline waves: {:?})", base.waves))?;
        let ci = cur.wave_index(wave).ok_or("wave vanished")?;
        let mut base_bar = 0u64;
        let mut cur_bar = 0u64;
        let mut push = |hash: u64, stage: &str, kind: Kind, detail: String| {
            report.failures.push(Failure {
                wave,
                hash,
                stage: stage.to_string(),
                kind,
                detail,
                allowed: allow.allows(hash, kind),
            });
        };
        for (&hash, brow) in &base.rows {
            let bcell = &brow.cells[bi];
            let Some(crow) = cur.rows.get(&hash) else {
                if !opts.allow_missing && matches!(bcell, Cell::Ok { .. }) {
                    push(hash, &brow.stage, Kind::Dropped, "present in baseline, missing from the corpus".to_string());
                }
                continue;
            };
            let ccell = &crow.cells[ci];
            let (Cell::Ok { valid: bvalid, counts: b }, ccell) = (bcell, ccell) else { continue };
            let Cell::Ok { valid: cvalid, counts: c } = ccell else {
                let why = match ccell {
                    Cell::Err(m) if !m.is_empty() => m.as_str(),
                    _ => "translation failed",
                };
                push(hash, &brow.stage, Kind::Dropped, format!("translated in baseline, now fails: {why}"));
                continue;
            };
            base_bar += u64::from(b.barriers);
            cur_bar += u64::from(c.barriers);
            if *bvalid && !*cvalid {
                push(hash, &brow.stage, Kind::Validation, "in-process SPIR-V validation passed in baseline, now fails".to_string());
            }
            if c.exclusive_scan < b.exclusive_scan {
                push(hash, &brow.stage, Kind::Scan, format!("ExclusiveScan ops {} -> {}", b.exclusive_scan, c.exclusive_scan));
            }
            if b.inclusive_scan > 0 && c.inclusive_scan == 0 {
                push(hash, &brow.stage, Kind::Scan, format!("InclusiveScan ops {} -> 0", b.inclusive_scan));
            }
            let lost_to_zero = [
                (Kind::Reduce, "Reduce ops", b.reduce, c.reduce),
                (Kind::Store, "StorageBuffer stores", b.storage_stores, c.storage_stores),
            ];
            for (kind, what, was, now) in lost_to_zero {
                if was > 0 && now == 0 {
                    push(hash, &brow.stage, kind, format!("{what} {was} -> 0"));
                }
            }
            let lost_any = [
                (Kind::ImageWrite, "OpImageWrite", b.image_writes, c.image_writes),
                (Kind::Atomic, "atomic ops", b.atomics, c.atomics),
            ];
            for (kind, what, was, now) in lost_any {
                if now < was {
                    push(hash, &brow.stage, kind, format!("{what} {was} -> {now}"));
                }
            }
            let (bz, cz) = (b.zero_exec.parts(), c.zero_exec.parts());
            let grown: Vec<String> = (0..bz.len())
                .filter(|&i| cz[i] > bz[i] && (i != ZeroExec::DEAD_LATCH || opts.gate_dead_latch))
                .map(|i| format!("{} {} -> {}", ZeroExec::NAMES[i], bz[i], cz[i]))
                .collect();
            if !grown.is_empty() {
                push(hash, &brow.stage, Kind::ZeroExec, grown.join(", "));
            }
            if c.barriers > b.barriers + opts.barrier_slack {
                push(
                    hash,
                    &brow.stage,
                    Kind::Barrier,
                    format!("OpControlBarrier {} -> {} (slack {})", b.barriers, c.barriers, opts.barrier_slack),
                );
            }
        }
        if let Some(pct) = opts.barrier_total_pct {
            let limit = base_bar as f64 * (1.0 + pct / 100.0);
            if cur_bar as f64 > limit {
                push(0, "-", Kind::BarrierTotal, format!("total OpControlBarrier {base_bar} -> {cur_bar}, over +{pct}%"));
            }
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::Row;
    use crate::scan::Counts;

    const H: u64 = 0xabc;

    fn good() -> Counts {
        Counts {
            exclusive_scan: 2,
            inclusive_scan: 1,
            reduce: 3,
            storage_stores: 4,
            image_writes: 5,
            atomics: 6,
            barriers: 2,
            ..Counts::default()
        }
    }

    fn manifest(cells: Vec<(u64, Cell)>) -> Manifest {
        let mut m = Manifest { waves: vec![32], rows: Default::default() };
        for (h, c) in cells {
            m.rows.insert(h, Row { stage: "Cs".into(), cells: vec![c] });
        }
        m
    }

    fn ok(c: Counts) -> Cell {
        Cell::Ok { valid: true, counts: c }
    }

    fn kinds(base: &Manifest, cur: &Manifest) -> Vec<Kind> {
        let r = check(base, cur, &Options::default(), &Allow::default()).expect("check");
        r.blocking().map(|f| f.kind).collect()
    }

    fn mutate(f: impl FnOnce(&mut Counts)) -> Vec<Kind> {
        let mut c = good();
        f(&mut c);
        kinds(&manifest(vec![(H, ok(good()))]), &manifest(vec![(H, ok(c))]))
    }

    #[test]
    fn identical_manifests_pass() {
        let m = manifest(vec![(H, ok(good())), (1, Cell::Err(String::new()))]);
        assert!(kinds(&m, &m.clone()).is_empty());
    }

    #[test]
    fn improvements_pass() {
        let more = mutate(|c| {
            c.exclusive_scan += 1;
            c.reduce += 1;
            c.storage_stores += 9;
            c.barriers -= 1;
        });
        assert!(more.is_empty());
        let base = manifest(vec![(H, Cell::Err(String::new()))]);
        assert!(kinds(&base, &manifest(vec![(H, ok(good()))])).is_empty());
    }

    #[test]
    fn dropped_hash_fails() {
        let base = manifest(vec![(H, ok(good())), (7, ok(good()))]);
        let cur = manifest(vec![(7, ok(good()))]);
        assert_eq!(kinds(&base, &cur), vec![Kind::Dropped]);
    }

    #[test]
    fn newly_failing_translation_fails() {
        let base = manifest(vec![(H, ok(good()))]);
        let cur = manifest(vec![(H, Cell::Err("boom".into()))]);
        let r = check(&base, &cur, &Options::default(), &Allow::default()).expect("check");
        assert_eq!(r.failures.len(), 1);
        assert!(r.failures[0].detail.contains("boom"));
    }

    #[test]
    fn missing_hash_is_tolerated_for_partial_runs() {
        let base = manifest(vec![(H, ok(good())), (7, ok(good()))]);
        let cur = manifest(vec![(7, ok(good()))]);
        let opts = Options { allow_missing: true, ..Options::default() };
        assert!(check(&base, &cur, &opts, &Allow::default()).expect("check").passed());
    }

    #[test]
    fn lost_exclusive_scan_fails_even_when_only_the_count_drops() {
        assert_eq!(mutate(|c| c.exclusive_scan = 0), vec![Kind::Scan]);
        assert_eq!(mutate(|c| c.exclusive_scan = 1), vec![Kind::Scan]);
    }

    #[test]
    fn lost_inclusive_scan_fails_only_at_zero() {
        assert_eq!(mutate(|c| c.inclusive_scan = 0), vec![Kind::Scan]);
        assert!(mutate(|c| c.inclusive_scan = 1).is_empty());
    }

    #[test]
    fn lost_reduction_fails() {
        assert_eq!(mutate(|c| c.reduce = 0), vec![Kind::Reduce]);
        assert!(mutate(|c| c.reduce = 1).is_empty());
    }

    #[test]
    fn lost_storage_store_fails() {
        assert_eq!(mutate(|c| c.storage_stores = 0), vec![Kind::Store]);
    }

    #[test]
    fn lost_image_write_fails() {
        assert_eq!(mutate(|c| c.image_writes = 0), vec![Kind::ImageWrite]);
        assert_eq!(mutate(|c| c.image_writes = 4), vec![Kind::ImageWrite]);
    }

    #[test]
    fn lost_atomic_fails() {
        assert_eq!(mutate(|c| c.atomics = 0), vec![Kind::Atomic]);
        assert_eq!(mutate(|c| c.atomics = 5), vec![Kind::Atomic]);
    }

    #[test]
    fn new_zero_exec_pattern_fails_per_component() {
        assert_eq!(mutate(|c| c.zero_exec.zero_shift = 2), vec![Kind::ZeroExec]);
        assert_eq!(mutate(|c| c.zero_exec.const_ballot = 1), vec![Kind::ZeroExec]);
        let mut base = good();
        base.zero_exec.const_branch = 3;
        let mut cur = good();
        cur.zero_exec.const_branch = 2;
        assert!(kinds(&manifest(vec![(H, ok(base))]), &manifest(vec![(H, ok(cur))])).is_empty());
        cur.zero_exec.const_branch = 3;
        cur.zero_exec.const_select = 1;
        assert_eq!(kinds(&manifest(vec![(H, ok(base))]), &manifest(vec![(H, ok(cur))])), vec![Kind::ZeroExec]);
    }

    #[test]
    fn default_options_gate_dead_latch() {
        assert!(Options::default().gate_dead_latch);
    }

    #[test]
    fn dead_latch_growth_fails_only_when_gated() {
        let base = manifest(vec![(H, ok(good()))]);
        let mut c = good();
        c.zero_exec.dead_latch = 4;
        let cur = manifest(vec![(H, ok(c))]);
        let ungated = Options { gate_dead_latch: false, ..Options::default() };
        assert!(check(&base, &cur, &ungated, &Allow::default()).expect("check").passed());
        let r = check(&base, &cur, &Options::default(), &Allow::default()).expect("check");
        assert_eq!(r.blocking().map(|f| f.kind).collect::<Vec<_>>(), vec![Kind::ZeroExec]);
        assert!(r.failures[0].detail.contains("dead_latch 0 -> 4"));
    }

    #[test]
    fn barrier_increase_fails_by_default_and_slack_forgives() {
        assert_eq!(mutate(|c| c.barriers += 1), vec![Kind::Barrier]);
        let mut c = good();
        c.barriers += 2;
        let base = manifest(vec![(H, ok(good()))]);
        let cur = manifest(vec![(H, ok(c))]);
        let opts = Options { barrier_slack: 2, ..Options::default() };
        assert!(check(&base, &cur, &opts, &Allow::default()).expect("check").passed());
    }

    #[test]
    fn barrier_total_spike_fails_over_the_percentage() {
        let mut c = good();
        c.barriers = 3;
        let base = manifest(vec![(H, ok(good())), (7, ok(good()))]);
        let cur = manifest(vec![(H, ok(c)), (7, ok(good()))]);
        let opts = Options { barrier_slack: 10, barrier_total_pct: Some(10.0), ..Options::default() };
        let r = check(&base, &cur, &opts, &Allow::default()).expect("check");
        assert_eq!(r.blocking().map(|f| f.kind).collect::<Vec<_>>(), vec![Kind::BarrierTotal]);
        let loose = Options { barrier_slack: 10, barrier_total_pct: Some(50.0), ..Options::default() };
        assert!(check(&base, &cur, &loose, &Allow::default()).expect("check").passed());
    }

    #[test]
    fn validation_regression_fails() {
        let base = manifest(vec![(H, ok(good()))]);
        let cur = manifest(vec![(H, Cell::Ok { valid: false, counts: good() })]);
        assert_eq!(kinds(&base, &cur), vec![Kind::Validation]);
        assert!(kinds(&cur, &cur.clone()).is_empty());
    }

    #[test]
    fn allowlist_downgrades_exact_hash_and_kind_only() {
        let mut c = good();
        c.reduce = 0;
        c.atomics = 0;
        let base = manifest(vec![(H, ok(good()))]);
        let cur = manifest(vec![(H, ok(c))]);
        let allow = Allow::parse("# why\n0abc reduce # known\n").expect("allow");
        let r = check(&base, &cur, &Options::default(), &allow).expect("check");
        assert_eq!(r.failures.len(), 2);
        assert_eq!(r.blocking().map(|f| f.kind).collect::<Vec<_>>(), vec![Kind::Atomic]);
    }

    #[test]
    fn allowlist_rejects_garbage() {
        assert!(Allow::parse("zz reduce").is_err());
        assert!(Allow::parse("abc nonsense").is_err());
        assert!(Allow::parse("abc").is_err());
    }

    #[test]
    fn a_wave_missing_from_the_baseline_is_an_error() {
        let base = manifest(vec![(H, ok(good()))]);
        let mut cur = manifest(vec![(H, ok(good()))]);
        cur.waves = vec![64];
        assert!(check(&base, &cur, &Options::default(), &Allow::default()).is_err());
    }

    #[test]
    fn waves_are_checked_independently() {
        let mut base = Manifest { waves: vec![32, 64], rows: Default::default() };
        base.rows.insert(H, Row { stage: "Cs".into(), cells: vec![ok(good()), ok(good())] });
        let mut c = good();
        c.image_writes = 0;
        let mut cur = base.clone();
        cur.rows.get_mut(&H).expect("row").cells[1] = ok(c);
        let r = check(&base, &cur, &Options::default(), &Allow::default()).expect("check");
        let hit: Vec<(u32, Kind)> = r.blocking().map(|f| (f.wave, f.kind)).collect();
        assert_eq!(hit, vec![(64, Kind::ImageWrite)]);
    }
}
