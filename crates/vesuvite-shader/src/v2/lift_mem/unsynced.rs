//! SMEM loads the guest orders after none of the vector stores before them.
use crate::gfx10::{self, Encoding as E, Flow, Instruction};
use crate::v2::ir::FxSet;
use crate::v2::write_order::{OrderEvent, WriteOrder, entry_facts};

/// What `i` does to buffer memory a scalar load may read; image stores never alias a buffer view (F533).
fn event(i: &Instruction) -> Option<OrderEvent> {
    let Some(name) = i.name() else { return Some(OrderEvent::Acquire) };
    match i.encoding {
        E::Sopp => match name {
            "s_nop" | "s_waitcnt" | "s_inst_prefetch" | "s_clause" | "s_sleep" | "s_setprio" | "s_icache_inv" | "s_ttracedata"
            | "s_ttracedata_imm" | "s_round_mode" | "s_denorm_mode" => None,
            n if n == "s_branch" || n.starts_with("s_cbranch_") || n.starts_with("s_endpgm") || n == "s_code_end" => None,
            "s_barrier" => Some(OrderEvent::Sync),
            _ => Some(OrderEvent::Acquire),
        },
        E::Sopk => match name {
            "s_waitcnt_vscnt" => Some(OrderEvent::Sync),
            n if n.starts_with("s_call") || n.starts_with("s_subvector") => Some(OrderEvent::Acquire),
            _ => None,
        },
        E::Smem if name.contains("load") => None,
        E::Mubuf | E::Mtbuf | E::Global | E::Flat | E::Scratch if name.contains("_load_") => None,
        E::Mubuf | E::Mtbuf | E::Global | E::Flat | E::Scratch if name.contains("_store_") => Some(OrderEvent::Write),
        E::Ds if !matches!(i.fields(false), gfx10::Fields::Ds { gds: false, .. }) => Some(OrderEvent::Acquire),
        E::Mimg if name.contains("atomic") => Some(OrderEvent::Acquire),
        E::Smem | E::Mubuf | E::Mtbuf | E::Global | E::Flat | E::Scratch => Some(OrderEvent::Acquire),
        E::Sop1 | E::Sop2 | E::Sopc | E::Vop1 | E::Vop2 | E::Vopc | E::Vop3 | E::Vop3p | E::Vintrp | E::Exp | E::Ds | E::Mimg => None,
    }
}

/// Offsets of the scalar loads of `code` that no path reaches through a vector store and then a `s_waitcnt_vscnt` or
/// `s_barrier`: SMEM is not ordered after vector stores, so nothing entitles such a load to their data. Empty when the
/// program's control flow is not fully known.
pub(super) fn unsynced_loads(code: &[Instruction], len: usize) -> FxSet<usize> {
    let before = |at: usize| code.partition_point(|x| x.offset < at).checked_sub(1).map(|k| &code[k]);
    let mut successors = Vec::with_capacity(code.len());
    for (k, i) in code.iter().enumerate() {
        let index_of = |offset: usize| code.binary_search_by_key(&offset, |x| x.offset).ok();
        let next = code.get(k + 1).filter(|n| n.offset == i.offset + 4 * i.words.len()).map(|_| k + 1);
        let resolved = match gfx10::control(i, len, before) {
            Ok(Flow::Next) if matches!(i.name(), Some("s_swappc_b64" | "s_rfe_b64")) => None,
            Ok(Flow::Next) => next.map(|n| [Some(n), None]),
            Ok(Flow::Stop) if i.name() == Some("s_setpc_b64") => None,
            Ok(Flow::Stop) => Some([None, None]),
            Ok(Flow::Jump(t)) => index_of(t).map(|t| [Some(t), None]),
            Ok(Flow::Branch(t)) => next.zip(index_of(t)).map(|(n, t)| [Some(n), Some(t)]),
            Err(_) => None,
        };
        let Some(to) = resolved else { return FxSet::default() };
        successors.push(to);
    }
    let events: Vec<_> = code.iter().map(event).collect();
    let entry = entry_facts(
        code.len(),
        |k, visit| successors[k].into_iter().flatten().for_each(visit),
        |k, order: WriteOrder| order.then(events[k]),
    );
    let unsynced = code.iter().zip(entry).filter(|(i, order)| i.encoding == E::Smem && *order < WriteOrder::Ordered);
    unsynced.map(|(i, _)| i.offset).collect()
}
