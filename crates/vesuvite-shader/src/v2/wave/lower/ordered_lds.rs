use crate::v2::cfg::{Block, BlockId, Edge, EdgeId, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::ir::{
    Address, Args, BARRIER_WORKGROUP_SEMANTICS, CmpOp, EffectId, ExecMask, HostOp, HostScope,
    IntOp, IoOp, MaskOp, MemOp, MemSpace, Module, Op, Scalar, Ty, Value, ValueId,
};
use crate::v2::schedule::predicate_parts;
use crate::v2::wave::exchange::{ChunkGeometry, ExchangePlan};
use crate::v2::wave::pairs::store_key_shift;
use super::cfg_split::{
    BlockRemapTracker, ensure_not_loop_header_with_break, note_rendezvous_split,
    rewrite_phi_predecessors, splice_serial_node_in_regions,
};
use super::exchange_sites::{LoweringConsts, append_val, bool_and, bool_and_end, bool_not};
use super::region_edits::LoweredRendezvousOutput;
use super::votes::rebuild_effect_chain;

/// The guest lanes host subgroup `chunk` of a split guest wave runs.
fn chunk_lanes(geometry: ChunkGeometry, chunk: u32) -> u64 {
    (u64::MAX >> (64 - geometry.host_lanes)) << (chunk * geometry.host_lanes)
}

/// Blocks one chunk's waterfall adds: `[header, body, elected, joined, continuing, merge]`.
const ORDERED_LDS_BLOCKS: usize = 6;

/// An unguarded workgroup-scope execution + workgroup-memory barrier: it subsumes a subgroup handoff barrier.
pub(super) fn is_workgroup_fence(m: &Module, v: ValueId) -> bool {
    let value = &m.values[v.index()];
    value.guard.is_none()
        && match &value.op {
            Op::Host(HostOp::WorkgroupBarrier { scope: HostScope::Workgroup, semantics, .. }) => {
                semantics & BARRIER_WORKGROUP_SEMANTICS == BARRIER_WORKGROUP_SEMANTICS
            }
            Op::Io(io) => matches!(io.op, IoOp::Barrier { .. }),
            _ => false,
        }
}

/// Lowers each `ordered_lds` store to per-chunk elected subgroup waterfalls fenced by workgroup barriers, in guest lane order.
pub(super) fn lower_split_ordered_lds(
    m: &mut Module,
    ex: &ExchangePlan,
    rv: &mut LoweredRendezvousOutput,
    blocks: &mut BlockRemapTracker,
) -> Result<(), V2Error> {
    if ex.ordered_lds.is_empty() {
        return Ok(());
    }
    let entry_exec = m.blocks[m.entry.0]
        .instructions
        .iter()
        .copied()
        .find(|&id| matches!(m.values[id.index()].op, Op::EntryExec))
        .ok_or_else(|| refuse(Phase::Wave, "split exchange missing EntryExec"))?;
    let chunks = ex.geometry.chunks;
    let mut consts = LoweringConsts::default();
    for &sid in &ex.ordered_lds {
        let orig = m
            .blocks
            .iter()
            .position(|b| b.instructions.contains(&sid))
            .map(BlockId)
            .ok_or_else(|| refuse(Phase::Wave, "ordered LDS store missing from blocks"))?;
        let (cur, added) = ensure_not_loop_header_with_break(m, orig, Some(blocks))?;
        if cur != orig {
            note_rendezvous_split(
                &mut rv.lowered_rendezvous,
                &mut rv.lowered_rendezvous_loops,
                orig,
                &added,
                cur,
            );
        }
        let Op::Mem(a) = &m.values[sid.index()].op else {
            return Err(refuse(Phase::Wave, "ordered LDS store without Mem op"));
        };
        let (Address::Lds { address, offsets }, &[data]) = (&a.address, a.data.as_slice()) else {
            return Err(refuse(Phase::Wave, "ordered LDS store without LDS address and data"));
        };
        if a.space != MemSpace::Lds || a.op != MemOp::Store {
            return Err(refuse(Phase::Wave, "ordered LDS access is not a store"));
        }
        let (address, offsets, prev_eff, access) = (*address, *offsets, a.after.0, (**a).clone());
        let (address_ty, data_ty) = (m.values[address.index()].ty, m.values[data.index()].ty);
        let key_shift = store_key_shift(&access, data_ty);
        let offset = m.values[sid.index()].offset;
        let (masks, guard) = predicate_parts(m, sid);

        let pos = m.blocks[cur.0]
            .instructions
            .iter()
            .position(|&x| x == sid)
            .ok_or_else(|| refuse(Phase::Wave, "ordered LDS store missing from its block"))?;
        let tail_insts = m.blocks[cur.0].instructions.split_off(pos + 1);
        m.blocks[cur.0].instructions.pop();
        let entry_fenced = m.blocks[cur.0].instructions.last() == Some(&prev_eff) && is_workgroup_fence(m, prev_eff);
        let blk_exec = m.blocks[cur.0].exec;
        let orig_term = std::mem::replace(&mut m.blocks[cur.0].terminator, Terminator::Return);
        let base = m.blocks.len();
        for _ in 0..chunks as usize * ORDERED_LDS_BLOCKS {
            m.blocks.push(Block::new(blk_exec, Vec::new(), Terminator::Return));
        }
        let blk = |c: u32, k: usize| BlockId(base + c as usize * ORDERED_LDS_BLOCKS + k);
        let last = blk(chunks - 1, ORDERED_LDS_BLOCKS - 1);
        rewrite_phi_predecessors(m, cur, last, &orig_term);
        let bar_final = ValueId(m.values.len() as u32);
        m.values.push(Value {
            offset,
            ty: Ty::Effect,
            op: Op::Host(HostOp::WorkgroupBarrier {
                after: EffectId(prev_eff),
                slot: None,
                scope: HostScope::Workgroup,
                semantics: BARRIER_WORKGROUP_SEMANTICS,
            }),
            guard: None,
        });
        m.replace_all_uses(sid, bar_final);

        let mut terms: Vec<ValueId> = masks
            .iter()
            .map(|&mk| append_val(m, cur, offset, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[mk]))))
            .collect();
        terms.extend(guard);
        let mut active_base: Option<ValueId> = None;
        for t in terms {
            active_base = Some(match active_base {
                None => t,
                Some(acc) => bool_and_end(m, cur, offset, acc, t),
            });
        }
        let mut actives = Vec::with_capacity(chunks as usize);
        for c in 0..chunks {
            let lanes = consts.bits(m, Ty::Mask, chunk_lanes(ex.geometry, c));
            let in_chunk = append_val(m, cur, offset, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[lanes])));
            actives.push(match active_base {
                Some(b) => bool_and_end(m, cur, offset, b, in_chunk),
                None => in_chunk,
            });
        }

        let edge = |from: BlockId, successor: usize| EdgeId { from, successor };
        let to = |b: BlockId| Edge { to: b, exec: blk_exec };
        let barrier = |after: ValueId, scope: HostScope| {
            Op::Host(HostOp::WorkgroupBarrier { after: EffectId(after), slot: None, scope, semantics: BARRIER_WORKGROUP_SEMANTICS })
        };
        let (mut pre, mut pre_eff) = (cur, prev_eff);
        for c in 0..chunks {
            let [hdr, body, elected, joined, cont, merge] = std::array::from_fn(|k| blk(c, k));
            // A workgroup fence ending `pre` (chunk c > 0's `bar_wg`, or a fenced entry) subsumes the subgroup handoff.
            let bar_in = if c > 0 || entry_fenced {
                pre_eff
            } else {
                append_val(m, pre, offset, Ty::Effect, barrier(pre_eff, HostScope::Subgroup))
            };
            m.blocks[pre.0].terminator = Terminator::Jump(to(hdr));

            let eff_h = append_val(m, hdr, offset, Ty::Effect, Op::Phi(Vec::new()));
            let rem = append_val(m, hdr, offset, Ty::BOOL, Op::Phi(Vec::new()));
            let any = append_val(m, hdr, offset, Ty::BOOL, Op::Host(HostOp::SubgroupAnyBool { pred: rem }));
            m.blocks[hdr.0].terminator = Terminator::If { condition: any, yes: to(body), no: to(merge) };

            let eff_b = append_val(m, body, offset, Ty::Effect, Op::Phi(vec![(edge(hdr, 0), eff_h)]));
            let ballot = append_val(m, body, offset, Ty::V(Scalar::U32, 4), Op::Host(HostOp::SubgroupBallot { pred: rem }));
            let first = append_val(m, body, offset, Ty::U32, Op::Host(HostOp::BallotFindLsb { ballot }));
            let eq = |a: ValueId, b: ValueId| Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[a, b]));
            let (hit, source) = match key_shift {
                // Lanes of one key write the same bytes: the key's highest lane retires them all.
                Some(shift) => {
                    let byte = match offsets[0] {
                        0 => address,
                        k => {
                            let k = consts.bits(m, Ty::U32, u64::from(k));
                            append_val(m, body, offset, Ty::U32, Op::Int(IntOp::Add, Args::new(&[address, k])))
                        }
                    };
                    let shift = consts.bits(m, Ty::U32, u64::from(shift));
                    let key = append_val(m, body, offset, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[byte, shift])));
                    let target = append_val(m, body, offset, Ty::U32, Op::Host(HostOp::SubgroupBroadcast { value: key, lane: first }));
                    let same = append_val(m, body, offset, Ty::BOOL, eq(key, target));
                    let hit = append_val(m, body, offset, Ty::BOOL, bool_and(rem, same));
                    let hits = append_val(m, body, offset, Ty::V(Scalar::U32, 4), Op::Host(HostOp::SubgroupBallot { pred: hit }));
                    (hit, append_val(m, body, offset, Ty::U32, Op::Host(HostOp::BallotFindMsb { ballot: hits })))
                }
                // Lanes may overlap partially: one lane per round, lowest first, so higher lanes land last.
                None => {
                    let me = append_val(m, body, offset, Ty::U32, Op::Host(HostOp::SubgroupLocalId));
                    let mine = append_val(m, body, offset, Ty::BOOL, eq(me, first));
                    (append_val(m, body, offset, Ty::BOOL, bool_and(rem, mine)), first)
                }
            };
            let served_address =
                append_val(m, body, offset, address_ty, Op::Host(HostOp::SubgroupBroadcast { value: address, lane: source }));
            let served_data = append_val(m, body, offset, data_ty, Op::Host(HostOp::SubgroupBroadcast { value: data, lane: source }));
            let elect = append_val(m, body, offset, Ty::BOOL, Op::Host(HostOp::Elect));
            m.blocks[body.0].terminator = Terminator::If { condition: elect, yes: to(elected), no: to(joined) };

            let eff_el = append_val(m, elected, offset, Ty::Effect, Op::Phi(vec![(edge(body, 0), eff_b)]));
            let mut store = access.clone();
            store.after = EffectId(eff_el);
            store.address = Address::Lds { address: served_address, offsets };
            store.data = Args::new(&[served_data]);
            store.lanes = ExecMask(entry_exec);
            store.guard = None;
            let store = if c + 1 == chunks {
                m.values[sid.index()].op = Op::Mem(Box::new(store));
                m.values[sid.index()].guard = None;
                m.blocks[elected.0].instructions.push(sid);
                sid
            } else {
                append_val(m, elected, offset, Ty::Effect, Op::Mem(Box::new(store)))
            };
            m.blocks[elected.0].terminator = Terminator::Jump(to(joined));

            let eff_j = append_val(
                m,
                joined,
                offset,
                Ty::Effect,
                Op::Phi(vec![(edge(elected, 0), store), (edge(body, 1), eff_b)]),
            );
            m.blocks[joined.0].terminator = Terminator::Jump(to(cont));

            let eff_c = append_val(m, cont, offset, Ty::Effect, Op::Phi(vec![(edge(joined, 0), eff_j)]));
            let miss = append_val(m, cont, offset, Ty::BOOL, bool_not(hit));
            let rem_next = append_val(m, cont, offset, Ty::BOOL, bool_and(rem, miss));
            let more = append_val(m, cont, offset, Ty::BOOL, Op::Host(HostOp::SubgroupAnyBool { pred: rem_next }));
            m.blocks[cont.0].terminator = Terminator::If { condition: more, yes: to(hdr), no: to(merge) };
            m.values[eff_h.index()].op = Op::Phi(vec![(edge(pre, 0), bar_in), (edge(cont, 0), eff_c)]);
            m.values[rem.index()].op = Op::Phi(vec![(edge(pre, 0), actives[c as usize]), (edge(cont, 0), rem_next)]);

            let eff_m = append_val(
                m,
                merge,
                offset,
                Ty::Effect,
                Op::Phi(vec![(edge(hdr, 1), eff_h), (edge(cont, 1), eff_c)]),
            );
            let bar_wg = if c + 1 == chunks {
                m.values[bar_final.index()].op = barrier(eff_m, HostScope::Workgroup);
                m.blocks[merge.0].instructions.push(bar_final);
                bar_final
            } else {
                append_val(m, merge, offset, Ty::Effect, barrier(eff_m, HostScope::Workgroup))
            };
            let node = StructuredNode::Loop {
                header: hdr,
                body: vec![
                    StructuredNode::If { header: body, yes: vec![StructuredNode::Block(elected)], no: Vec::new(), merge: joined },
                    StructuredNode::Block(joined),
                    StructuredNode::Continue(cont),
                ],
                exit: Vec::new(),
                continuing: cont,
                merge,
            };
            if !splice_serial_node_in_regions(&mut m.regions, pre, node, merge) {
                return Err(refuse(Phase::Wave, "ordered LDS store block missing from structured regions"));
            }
            (pre, pre_eff) = (merge, bar_wg);
        }
        m.blocks[last.0].instructions.extend(tail_insts);
        m.blocks[last.0].terminator = orig_term;
        let added: Vec<BlockId> = (base..m.blocks.len()).map(BlockId).collect();
        note_rendezvous_split(
            &mut rv.lowered_rendezvous,
            &mut rv.lowered_rendezvous_loops,
            cur,
            &added,
            last,
        );
        blocks.record_split(cur, last, m.blocks.len());
    }
    // A loop-header bridge starts without an effect phi; rebuilding is the identity on every chain built above.
    rebuild_effect_chain(m)
}
