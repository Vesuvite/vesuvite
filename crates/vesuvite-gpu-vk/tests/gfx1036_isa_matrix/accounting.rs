use super::compare::{CompareResult, MismatchRecord};
use super::manifest::{Manifest, expand_mandatory_ledger, manifest};
use super::types::*;
use std::collections::BTreeMap;

pub const TARGETS: [Target; 4] = [
    Target::RawGfx1036,
    Target::Radv64,
    Target::Radv32,
    Target::Rtx4090_32,
];

const BLOCKED: &str = "blocked by prior target fault";

pub fn collect_all_enabled() -> bool {
    std::env::var("VSV_ISA_MATRIX_COLLECT_ALL").as_deref() == Ok("1")
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TargetCounts {
    pub expected: usize,
    pub executed: usize,
    pub compared: usize,
    pub raw_unsupported: usize,
    pub skipped: usize,
    pub failed: usize,
    pub tolerated_nonzero_ulps: usize,
    pub max_tolerated_ulp: u32,
}

#[derive(Debug)]
pub struct LedgerSummary {
    pub counts_per_target: BTreeMap<Target, TargetCounts>,
    pub passed_cells: usize,
    pub pinned_exclusions: usize,
    pub total_executions: usize,
}

pub struct Ledger {
    rows: BTreeMap<ExecutionKey, Outcome>,
    exclusions: BTreeMap<CellId, Exclusion>,
    faults: BTreeMap<Target, String>,
    mismatches: BTreeMap<ExecutionKey, Vec<MismatchRecord>>,
    tolerated: BTreeMap<Target, (usize, u32)>,
}

fn failure(key: ExecutionKey, detail: impl Into<String>) -> Failure {
    Failure {
        phase: FailurePhase::Compare,
        target: Some(key.target),
        case: Some(key.case_id()),
        detail: detail.into(),
        is_gpu_fault: false,
    }
}

pub fn passed(key: ExecutionKey, outcome: &Outcome) -> bool {
    matches!(outcome, Outcome::Compared)
        || key.target == Target::RawGfx1036
            && matches!(outcome, Outcome::Executed | Outcome::RawIsaUnsupported(_))
}

impl Ledger {
    pub fn new(manifest: &Manifest) -> Self {
        let rows: BTreeMap<_, _> = expand_mandatory_ledger(manifest)
            .into_iter()
            .map(|k| (k, Outcome::Pending))
            .collect();
        let exclusions: BTreeMap<_, _> = manifest
            .entries()
            .iter()
            .filter_map(|e| match e.route {
                Route::Excluded(reason) => Some((e.id, reason)),
                _ => None,
            })
            .collect();
        assert_eq!((rows.len(), exclusions.len()), (17_762, 10));
        Self {
            rows,
            exclusions,
            faults: BTreeMap::new(),
            mismatches: BTreeMap::new(),
            tolerated: BTreeMap::new(),
        }
    }

    pub fn rows(&self) -> &BTreeMap<ExecutionKey, Outcome> {
        &self.rows
    }
    pub fn exclusions(&self) -> &BTreeMap<CellId, Exclusion> {
        &self.exclusions
    }
    pub fn mismatches(&self, key: ExecutionKey) -> &[MismatchRecord] {
        self.mismatches.get(&key).map_or(&[], Vec::as_slice)
    }

    pub fn record_outcome(&mut self, key: ExecutionKey, outcome: Outcome) -> Result<(), Failure> {
        let row = self
            .rows
            .get_mut(&key)
            .ok_or_else(|| failure(key, "unknown execution key"))?;
        if *row != Outcome::Pending {
            return Err(failure(key, format!("duplicate outcome, already {row:?}")));
        }
        if matches!(outcome, Outcome::Pending | Outcome::PinnedExcluded(_)) {
            return Err(failure(
                key,
                "mandatory execution cannot be pending or excluded",
            ));
        }
        if matches!(outcome, Outcome::RawIsaUnsupported(_)) {
            let allowed = key.target == Target::RawGfx1036
                && manifest()
                    .by_id(key.cell)
                    .is_some_and(|e| raw_isa_unsupported_on_gfx1036(&e.key).is_some());
            if !allowed {
                return Err(failure(
                    key,
                    "RawIsaUnsupported is only valid on RawGfx1036 for gfx1036-removed encodings",
                ));
            }
        }
        *row = outcome;
        Ok(())
    }

    pub fn record_comparison(
        &mut self,
        key: ExecutionKey,
        result: &CompareResult,
    ) -> Result<(), Failure> {
        let outcome = if result.mismatches.is_empty() {
            Outcome::Compared
        } else {
            Outcome::Mismatch(format!("{} field mismatches", result.mismatches.len()))
        };
        self.record_outcome(key, outcome)?;
        if !result.mismatches.is_empty() {
            self.mismatches.insert(key, result.mismatches.clone());
        }
        let (n, max) = self.tolerated.entry(key.target).or_default();
        *n += result.tolerated_nonzero_ulps;
        *max = (*max).max(result.max_tolerated_ulp);
        Ok(())
    }

    pub fn record_fp_diagnostic_comparison(
        &mut self,
        key: ExecutionKey,
        fp_reason: &str,
        result: &CompareResult,
    ) -> Result<(), Failure> {
        let detail = if result.mismatches.is_empty() {
            format!("fp_env_mismatch: {fp_reason}")
        } else {
            format!(
                "fp_env_mismatch ({} field mismatches): {fp_reason}",
                result.mismatches.len()
            )
        };
        self.record_outcome(key, Outcome::FpEnvironmentMismatch(detail))?;
        if !result.mismatches.is_empty() {
            self.mismatches.insert(key, result.mismatches.clone());
        }
        let (n, max) = self.tolerated.entry(key.target).or_default();
        *n += result.tolerated_nonzero_ulps;
        *max = (*max).max(result.max_tolerated_ulp);
        Ok(())
    }

    pub fn record_readback_failure(
        &mut self,
        key: ExecutionKey,
        detail: impl Into<String>,
        records: Vec<MismatchRecord>,
    ) -> Result<(), Failure> {
        self.record_outcome(key, Outcome::DispatchedReadbackFailed(detail.into()))?;
        if !records.is_empty() {
            self.mismatches.insert(key, records);
        }
        Ok(())
    }

    pub fn mark_target_faulted(&mut self, target: Target, reason: &str) {
        self.faults
            .entry(target)
            .or_insert_with(|| reason.to_owned());
        for (key, row) in &mut self.rows {
            if key.target == target && *row == Outcome::Pending {
                *row = Outcome::GpuFault(BLOCKED.into());
            }
        }
    }

    pub fn target_fault(&self, target: Target) -> Option<&str> {
        self.faults.get(&target).map(String::as_str)
    }

    pub fn target_counts(&self) -> BTreeMap<Target, TargetCounts> {
        let mut counts = BTreeMap::<Target, TargetCounts>::new();
        for (&key, row) in &self.rows {
            let c = counts.entry(key.target).or_default();
            c.expected += 1;
            c.failed += usize::from(!passed(key, row));
            match row {
                Outcome::RawIsaUnsupported(_) => c.raw_unsupported += 1,
                Outcome::Executed | Outcome::DispatchedReadbackFailed(_) => c.executed += 1,
                Outcome::Compared | Outcome::Mismatch(_) => {
                    c.executed += 1;
                    c.compared += 1;
                }
                Outcome::GpuFault(reason) if reason == BLOCKED => c.skipped += 1,
                Outcome::GpuFault(_) | Outcome::TranslationRefused(_) | Outcome::Unhandled(_) => {}
                Outcome::FpEnvironmentMismatch(_) => c.executed += 1,
                Outcome::UnexpectedSkip(_) | Outcome::PinnedExcluded(_) | Outcome::Pending => {
                    c.skipped += 1
                }
            }
        }
        for (&target, &(n, max)) in &self.tolerated {
            let c = counts.entry(target).or_default();
            c.tolerated_nonzero_ulps = n;
            c.max_tolerated_ulp = max;
        }
        counts
    }

    pub fn cell_passes(&self) -> BTreeMap<CellId, bool> {
        let mut cells = BTreeMap::new();
        for (&key, row) in &self.rows {
            *cells.entry(key.cell).or_insert(true) &= passed(key, row);
        }
        cells
    }

    pub fn finish(&self) -> Result<LedgerSummary, Failure> {
        if let Some((&key, row)) = self.rows.iter().find(|(k, row)| !passed(**k, row)) {
            let mut err = failure(
                key,
                format!("incomplete or failed mandatory execution: {row:?}"),
            );
            err.is_gpu_fault = matches!(row, Outcome::GpuFault(_));
            return Err(err);
        }
        if let Some((&target, reason)) = self.faults.first_key_value() {
            return Err(Failure {
                phase: FailurePhase::Submit,
                target: Some(target),
                case: None,
                detail: reason.clone(),
                is_gpu_fault: true,
            });
        }
        Ok(LedgerSummary {
            counts_per_target: self.target_counts(),
            passed_cells: self.cell_passes().len(),
            pinned_exclusions: self.exclusions.len(),
            total_executions: self.rows.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn complete_except(last: ExecutionKey) -> Ledger {
        let mut ledger = Ledger::new(manifest());
        for key in expand_mandatory_ledger(manifest()) {
            if key != last {
                ledger
                    .record_outcome(
                        key,
                        if key.target == Target::RawGfx1036 {
                            Outcome::Executed
                        } else {
                            Outcome::Compared
                        },
                    )
                    .unwrap();
            }
        }
        ledger
    }

    #[test]
    fn every_required_row_must_pass_exactly_once() {
        let key = *expand_mandatory_ledger(manifest()).last().unwrap();
        let mut ledger = complete_except(key);
        assert!(!ledger.cell_passes()[&key.cell]);
        assert!(ledger.finish().is_err());
        assert!(
            ledger
                .record_outcome(
                    ExecutionKey {
                        cell: CellId(u16::MAX),
                        ..key
                    },
                    Outcome::Compared
                )
                .is_err()
        );
        assert!(
            ledger
                .record_outcome(key, Outcome::PinnedExcluded(Exclusion::Bvh))
                .is_err()
        );
        ledger
            .record_comparison(
                key,
                &CompareResult {
                    tolerated_nonzero_ulps: 3,
                    max_tolerated_ulp: 2,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(ledger.record_outcome(key, Outcome::Compared).is_err());
        let s = ledger.finish().unwrap();
        assert_eq!(
            (s.total_executions, s.passed_cells, s.pinned_exclusions),
            (17762, 1261, 10)
        );
        assert_eq!(s.counts_per_target[&key.target].tolerated_nonzero_ulps, 3);
        assert_eq!(s.counts_per_target[&Target::RawGfx1036].executed, 4860);
    }

    #[test]
    fn failures_cannot_be_hidden_by_other_passes() {
        let key = *expand_mandatory_ledger(manifest()).last().unwrap();
        for outcome in [
            Outcome::UnexpectedSkip("skip".into()),
            Outcome::Mismatch("bits".into()),
            Outcome::Executed,
            Outcome::DispatchedReadbackFailed("frame".into()),
            Outcome::Unhandled("unsupported".into()),
            Outcome::TranslationRefused("refused".into()),
            Outcome::FpEnvironmentMismatch("mode".into()),
            Outcome::GpuFault("lost".into()),
        ] {
            let mut ledger = complete_except(key);
            ledger.record_outcome(key, outcome).unwrap();
            assert!(ledger.finish().is_err());
            assert_eq!(ledger.target_counts()[&key.target].failed, 1);
        }
    }

    #[test]
    fn fault_blocks_only_that_targets_pending_work() {
        let mut ledger = Ledger::new(manifest());
        let key = *ledger.rows.keys().next().unwrap();
        ledger.record_outcome(key, Outcome::Executed).unwrap();
        ledger.mark_target_faulted(key.target, "timeout");
        assert!(ledger.finish().is_err());
        assert_eq!(ledger.target_fault(key.target), Some("timeout"));
        let counts = ledger.target_counts();
        let target = &counts[&key.target];
        assert_eq!(
            (target.executed, target.failed, target.skipped),
            (1, target.expected - 1, target.expected - 1)
        );
        for (&k, row) in ledger.rows() {
            if k == key {
                assert_eq!(*row, Outcome::Executed);
            } else if k.target == key.target {
                assert!(matches!(row, Outcome::GpuFault(_)));
            } else {
                assert_eq!(*row, Outcome::Pending);
            }
        }
    }

    #[test]
    fn duplicate_raw_record_is_rejected() {
        let mut ledger = Ledger::new(manifest());
        let raw_key = expand_mandatory_ledger(manifest())
            .into_iter()
            .find(|k| k.target == Target::RawGfx1036)
            .unwrap();
        ledger.record_outcome(raw_key, Outcome::Executed).unwrap();
        assert!(ledger.record_outcome(raw_key, Outcome::Executed).is_err());
        assert!(
            ledger
                .record_outcome(raw_key, Outcome::DispatchedReadbackFailed("dup".into()))
                .is_err()
        );
        let unknown = ExecutionKey {
            cell: CellId(u16::MAX),
            ..raw_key
        };
        assert!(ledger.record_outcome(unknown, Outcome::Executed).is_err());
    }

    #[test]
    fn dispatched_readback_failed_counts_executed_and_failed() {
        let all = expand_mandatory_ledger(manifest());
        let raw_key = all
            .iter()
            .copied()
            .find(|k| k.target == Target::RawGfx1036)
            .unwrap();
        let vk_key = all
            .iter()
            .copied()
            .find(|k| k.target == Target::Radv64)
            .unwrap();
        let sample_record = MismatchRecord {
            field: "frame.completion".into(),
            lane: 0,
            component: 0,
            ref_bits: Some(u64::from(COMPLETION_SENTINEL)),
            actual_bits: Some(u64::from(POISON_SENTINEL)),
            ulp_delta: None,
            rule: PrecisionRule::ExactBits,
            reason: "poisoned completion".into(),
        };
        for key in [raw_key, vk_key] {
            let mut ledger = complete_except(key);
            ledger
                .record_readback_failure(key, "bad capture frame", vec![sample_record.clone()])
                .unwrap();
            let c = &ledger.target_counts()[&key.target];
            assert_eq!(c.executed, c.expected);
            assert_eq!(c.failed, 1);
            assert_eq!(ledger.mismatches(key).len(), 1);
            assert!(ledger.finish().is_err());

            let mut unhandled = complete_except(key);
            unhandled
                .record_outcome(key, Outcome::Unhandled("pre-dispatch".into()))
                .unwrap();
            let u = &unhandled.target_counts()[&key.target];
            assert_eq!(u.executed, u.expected - 1);
            assert_eq!(u.failed, 1);
        }
    }

    #[test]
    fn raw_isa_unsupported_is_accounted_without_inflating_executed() {
        let m = manifest();
        let mut ledger = Ledger::new(m);
        let mut removed_raw = None;
        let mut removed_vk = None;
        let mut supported_raw = None;
        for key in expand_mandatory_ledger(m) {
            let entry = m.by_id(key.cell).unwrap();
            let removed = raw_isa_unsupported_on_gfx1036(&entry.key);
            if key.target == Target::RawGfx1036 {
                if let Some(reason) = removed {
                    removed_raw.get_or_insert(key);
                    ledger
                        .record_outcome(key, Outcome::RawIsaUnsupported(reason.to_owned()))
                        .unwrap();
                } else {
                    supported_raw.get_or_insert(key);
                    ledger.record_outcome(key, Outcome::Executed).unwrap();
                }
            } else {
                if removed.is_some() {
                    removed_vk.get_or_insert(key);
                }
                ledger.record_outcome(key, Outcome::Compared).unwrap();
            }
        }
        let summary = ledger.finish().unwrap();
        let raw = &summary.counts_per_target[&Target::RawGfx1036];
        assert_eq!(raw.raw_unsupported, 96);
        assert_eq!(raw.executed, 4860 - 96);
        assert_eq!(raw.failed, 0);
        assert_eq!(raw.skipped, 0);
        assert_eq!(raw.expected, 4860);

        let mut fresh = Ledger::new(m);
        assert!(
            fresh
                .record_outcome(
                    removed_vk.unwrap(),
                    Outcome::RawIsaUnsupported("not raw".into())
                )
                .is_err()
        );
        assert!(
            fresh
                .record_outcome(
                    supported_raw.unwrap(),
                    Outcome::RawIsaUnsupported("still supported".into())
                )
                .is_err()
        );
        assert!(
            fresh
                .record_outcome(
                    removed_raw.unwrap(),
                    Outcome::RawIsaUnsupported("removed".into())
                )
                .is_ok()
        );
    }
}
