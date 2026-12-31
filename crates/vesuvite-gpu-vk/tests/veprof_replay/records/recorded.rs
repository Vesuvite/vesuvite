//! A capture of a draw on records: it holds what the title bound, by the title's places, and none of the lists' own words. Those are made here of the title's root parameters, so the case goes the way of every other one.
//!
//! What the capture holds of the game's own words is judged in [`super::judge`].

use std::borrow::Cow;

use vesuvite_shader::RootType;
use vesuvite_perf_format::v1::{self, BindingSourceKind, RootParameterKind};

use super::super::abi::inline_cap;
use super::super::admit::role_proto;
use super::super::types::{StageRole, TranslatedStageRequirements};

/// `snapshot` as a capture of a list bind would hold it. Words the replay sets itself are 0: tables, addresses of views, the quad mask.
pub fn stage_words<'s>(role: StageRole, r: &TranslatedStageRequirements, sample: &v1::PipelineInputSample, snapshot: &'s v1::StageInputSnapshot) -> Result<Cow<'s, v1::StageInputSnapshot>, String> {
    let Some(records) = &sample.records else { return Ok(Cow::Borrowed(snapshot)) };
    if !snapshot.user_data.is_empty() || snapshot.inline_dwords != 0 {
        return Err(format!("{role:?} of a draw on records holds words of the lists"));
    }
    let mut words = vec![0; r.user_data_dwords as usize];
    for u in r.user_data.iter().filter(|u| u.root == RootType::Constants) {
        let value = constant(records, u.slot, u.dword).map_err(|e| format!("{role:?} user data {}: {e}", u.index))?;
        *words.get_mut(u.index as usize).ok_or_else(|| format!("{role:?} user data {} of {}", u.index, r.user_data_dwords))? = value;
    }
    let inline_dwords = words.len().min(inline_cap(role) as usize) as u32;
    Ok(Cow::Owned(v1::StageInputSnapshot { user_data: words, inline_dwords, ..snapshot.clone() }))
}

/// Constant `dword` of root parameter `slot`. One the title never set reads 0, on lists as on records.
fn constant(records: &v1::RecordsBindSnapshot, slot: u8, dword: u32) -> Result<u32, String> {
    let root = records.roots.iter().find(|r| r.slot == u32::from(slot)).ok_or_else(|| format!("the recording says nothing of root parameter {slot}"))?;
    match RootParameterKind::try_from(root.kind) {
        Ok(RootParameterKind::Unset) => Ok(0),
        Ok(RootParameterKind::Constants) => root.constants.get(dword as usize).copied().ok_or_else(|| format!("constant {dword} of root parameter {slot}, of which the recording holds {}", root.constants.len())),
        Ok(other) => Err(format!("root parameter {slot} holds constants for the program and is {other:?} in the recording")),
        Err(_) => Err(format!("root parameter {slot} is of kind {} in the recording, which nothing is", root.kind)),
    }
}

/// Whether the capture says by name that the title left entry `entry` of table `root_slot` empty for this stage.
pub fn is_named_empty(records: &v1::RecordsBindSnapshot, role: StageRole, root_slot: u8, entry: u32) -> bool {
    let table = BindingSourceKind::TableSrv as i32;
    records.nulls.iter().any(|n| (n.stage, n.source, n.root_slot, n.entry) == (role_proto(role) as i32, table, u32::from(root_slot), entry))
}

#[cfg(test)]
#[path = "recorded_tests.rs"]
mod tests;
