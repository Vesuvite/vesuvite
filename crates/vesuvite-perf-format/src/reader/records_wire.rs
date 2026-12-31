//! Limits on what a sample says of a draw on records, checked before it is decoded.

use std::mem::size_of;

use super::{DecodeBudget, ReadError, StrictReadLimits, WireValue, bytes_vec_alloc, count_packed_varints_strict, require_bytes, require_varint, vec_extend_delta_bytes, vec_push_delta_bytes, walk_message_strict};
use crate::records::{MAX_NULLS, MAX_PICKED, MAX_PLAN_BYTES, MAX_ROOTS, MAX_TABLE_ENTRIES, PUSH_WORDS, RECORD_WORDS};
use crate::v1;

/// Counts what `val` adds to a list of words, of which `most` are allowed.
fn words(val: WireValue<'_>, have: &mut usize, most: usize, kind: &'static str, limits: &StrictReadLimits, budget: &mut DecodeBudget) -> Result<(), ReadError> {
    let add = match val {
        WireValue::Bytes(packed) => count_packed_varints_strict(packed)?,
        WireValue::Varint(_) => 1,
        _ => return Err(ReadError::CorruptProtobuf(format!("wrong wire type for {kind}"))),
    };
    within(*have, add, most, kind)?;
    budget.charge_mem(vec_extend_delta_bytes(*have, add, size_of::<u32>()), limits)?;
    *have += add;
    Ok(())
}

fn within(have: usize, add: usize, most: usize, kind: &'static str) -> Result<(), ReadError> {
    if have.saturating_add(add) > most {
        return Err(ReadError::LimitExceeded { kind, limit: most as u64 });
    }
    Ok(())
}

pub(super) fn precheck_records(val: WireValue<'_>, limits: &StrictReadLimits, budget: &mut DecodeBudget) -> Result<(), ReadError> {
    let (mut roots, mut push, mut modules, mut own, mut nulls, mut picked, mut tables, mut table_entries) = (0, 0, 0, 0, 0, 0, 0, 0);
    walk_message_strict(require_bytes(val, "PipelineInputSample.records")?, |field, val| match field {
        1 | 2 | 5 | 6 => require_varint(val, "RecordsBindSnapshot scalar"),
        3 => {
            within(roots, 1, MAX_ROOTS, "records_roots_per_sample")?;
            budget.charge_mem(vec_push_delta_bytes(roots, size_of::<v1::RootParameterSnapshot>()), limits)?;
            roots += 1;
            let mut constants = 0;
            walk_message_strict(require_bytes(val, "RecordsBindSnapshot.roots")?, |f, v| match f {
                1..=3 => require_varint(v, "RootParameterSnapshot scalar"),
                4 => words(v, &mut constants, PUSH_WORDS, "constants_per_root", limits, budget),
                _ => Ok(()),
            })
        }
        4 => words(val, &mut push, PUSH_WORDS, "push_words_per_sample", limits, budget),
        7 => {
            within(modules, 1, limits.max_stages_per_sample, "records_modules_per_sample")?;
            budget.charge_mem(vec_push_delta_bytes(modules, size_of::<v1::StageModuleSnapshot>()), limits)?;
            modules += 1;
            walk_message_strict(require_bytes(val, "RecordsBindSnapshot.modules")?, |f, v| match f {
                1 | 5 => require_varint(v, "StageModuleSnapshot scalar"),
                2..=4 => {
                    let bytes = require_bytes(v, "StageModuleSnapshot bytes")?.len();
                    within(0, bytes, MAX_PLAN_BYTES, "push_plan_bytes")?;
                    budget.charge_mem(bytes_vec_alloc(bytes), limits)
                }
                _ => Ok(()),
            })
        }
        8 => words(val, &mut own, MAX_ROOTS, "own_tables_per_sample", limits, budget),
        9 => {
            within(nulls, 1, MAX_NULLS, "records_nulls_per_sample")?;
            budget.charge_mem(vec_push_delta_bytes(nulls, size_of::<v1::RecordsNull>()), limits)?;
            nulls += 1;
            walk_message_strict(require_bytes(val, "RecordsBindSnapshot.nulls")?, |f, v| match f {
                1..=4 => require_varint(v, "RecordsNull scalar"),
                _ => Ok(()),
            })
        }
        10 => {
            within(picked, 1, MAX_PICKED, "records_picked_per_sample")?;
            budget.charge_mem(vec_push_delta_bytes(picked, size_of::<v1::PickedRecord>()), limits)?;
            picked += 1;
            let mut have = 0;
            walk_message_strict(require_bytes(val, "RecordsBindSnapshot.picked")?, |f, v| match f {
                1 => require_varint(v, "PickedRecord.place"),
                2 => words(v, &mut have, RECORD_WORDS, "words_per_record", limits, budget),
                _ => Ok(()),
            })
        }
        11 => {
            within(tables, 1, MAX_ROOTS, "records_tables_per_sample")?;
            budget.charge_mem(vec_push_delta_bytes(tables, size_of::<v1::BoundTable>()), limits)?;
            tables += 1;
            let mut of_this = 0;
            walk_message_strict(require_bytes(val, "RecordsBindSnapshot.tables")?, |f, v| match f {
                1..=3 => require_varint(v, "BoundTable scalar"),
                4 => {
                    within(table_entries, 1, MAX_TABLE_ENTRIES, "records_table_entries_per_sample")?;
                    budget.charge_mem(vec_push_delta_bytes(of_this, size_of::<v1::BoundRecord>()), limits)?;
                    (table_entries, of_this) = (table_entries + 1, of_this + 1);
                    let mut have = 0;
                    walk_message_strict(require_bytes(v, "BoundTable.entries")?, |f, v| match f {
                        1 => require_varint(v, "BoundRecord.entry"),
                        2 => words(v, &mut have, RECORD_WORDS, "words_per_record", limits, budget),
                        _ => Ok(()),
                    })
                }
                _ => Ok(()),
            })
        }
        _ => Ok(()),
    })
}
