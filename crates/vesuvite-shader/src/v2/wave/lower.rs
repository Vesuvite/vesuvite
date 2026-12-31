//! F: IR->IR host lowering (`HostModule`).
mod ballot_add;
mod cfg_split;
pub(in crate::v2) mod coalesced_add;
mod exchange_sites;
mod fences;
mod lane_pairs;
mod ordered_lds;
mod preserve_mask;
mod region_edits;
mod rendezvous_if;
mod rendezvous_loop;
mod serial_atomics;
mod serial_stores;
mod serial_stores_waterfall;
mod threads;
mod verify;
mod votes;
pub(in crate::v2) mod wave_ops;
#[cfg(test)]
mod tests;
pub(in crate::v2) use verify::{scratch_slot_bytes, scratch_store_bytes, verify_chunk_geometry};
pub use crate::v2::host::{
    HalfOrigin, HostModule, LoweredRendezvousIf, LoweredRendezvousLoop, LoweredSerialAtomic,
    LoweredSerialStore, ScratchBounds, SliceOwner,
};
#[allow(unused_imports)]
pub(in crate::v2) use crate::v2::host::guest_key;

use crate::v2::certify::Remap;
use crate::v2::contracts::{Execution, Phase, V2Error, WaveModel, refuse};
use crate::v2::host::BlockRemap;
#[cfg(test)]
use crate::v2::host::{ChunkGeometry, PostRemap};
use crate::v2::ir::{
    Args, BARRIER_DEVICE_FENCE_SEMANTICS, BARRIER_WORKGROUP_SEMANTICS, CmpOp, FxMap,
    FxSet, HostOp, HostScope, IntOp, LaneOp, MaskOp, MemSpace, Module, Op, ScratchLoadKind,
    ScratchStoreKind, Ty, Value, ValueId,
};
use crate::v2::wave::RoutePlan;
use crate::v2::wave::exchange::{Exchange, KnownMaskSource, known_mask_source};
use self::cfg_split::BlockRemapTracker;
use self::exchange_sites::ensure_effect_chain;
use self::fences::{BarrierInserts, fence_native_lds, insert_barriers};
use self::lane_pairs::{LoweredLanePairsOutput, lower_lane_pairs_tracked};
use self::ordered_lds::lower_split_ordered_lds;
use self::region_edits::LoweredRendezvousOutput;
use self::rendezvous_if::lower_rendezvous;

#[cfg(test)]
pub(in crate::v2) fn clone_module(m: &Module) -> Module {
    Module {
        stage: m.stage,
        guest: m.guest,
        entry: m.entry,
        blocks: m.blocks.clone(),
        values: m.values.clone(),
        regions: m.regions.clone(),
        workgroup_size: m.workgroup_size,
        lds_bytes: m.lds_bytes,
        private_words: m.private_words,
        code_consts: m.code_consts.clone(),
        interface: m.interface.clone(),
    }
}

#[cfg(test)]
pub(in crate::v2) fn lower(
    module: Module,
    execution: &Execution,
    route: &RoutePlan,
) -> Result<HostModule, V2Error> {
    lower_with_remap(module, execution, route).map(|(host, _)| host)
}

pub(in crate::v2) fn lower_with_remap(
    mut module: Module,
    execution: &Execution,
    route: &RoutePlan,
) -> Result<(HostModule, BlockRemap), V2Error> {
    let mut blocks = BlockRemapTracker::new(module.blocks.len());
    let mut rv_out = LoweredRendezvousOutput::default();
    let mut lp_out = LoweredLanePairsOutput::default();
    let mut rewritten = false;
    if execution.model == WaveModel::SplitExchange
        && let Some(ex) = route.exchange.as_ref()
    {
        rewritten = true;
        verify_chunk_geometry(ex.geometry)?;
        if !ex.sites.is_empty() {
            if ex.sites.iter().any(|s| s.exchange.uses_barrier()) {
                ensure_effect_chain(&mut module)?;
            }
            let mut by_block = BarrierInserts::default();
            let mut pre_by_block: FxMap<usize, FxMap<ValueId, Vec<ValueId>>> = FxMap::default();
            let complete_w64 = ex.geometry.guest_lanes == 64 && !ex.geometry.has_partial_last_wave();
            for (site_idx, site) in ex.sites.iter().enumerate() {
                let v = site.value;
                let block = site.block.0;
                let offset = module
                    .values
                    .get(v.index())
                    .ok_or_else(|| refuse(Phase::Wave, "exchange site out of bounds"))?
                    .offset;
                let alloc_store = |m: &mut Module, kind: ScratchStoreKind| {
                    let id = ValueId(m.values.len() as u32);
                    m.values.push(Value {
                        offset,
                        ty: Ty::U32,
                        op: Op::Host(HostOp::ScratchStore { site: site_idx as u32, slot: site.offset, kind }),
                        guard: None,
                    });
                    id
                };
                let alloc_barrier = |m: &mut Module, slot: Option<ValueId>, scope: HostScope, semantics: u32| {
                    fences::alloc_barrier(m, offset, slot, scope, semantics)
                };
                match site.exchange {
                    Exchange::SubgroupAny => {
                        let exec = match &module.values[v.index()].op {
                            Op::Mask(MaskOp::Any, args) if args.as_slice().len() == 1 => args.as_slice()[0],
                            _ => return Err(refuse(Phase::Wave, "SubgroupAny of a non-Any op")),
                        };
                        module.values[v.index()].op = Op::Host(HostOp::SubgroupAny { exec });
                    }
                    Exchange::KnownMask => {
                        let (mop, src) = match &module.values[v.index()].op {
                            Op::Mask(mop, _) => (*mop, known_mask_source(&module, v, complete_w64, |_| true)),
                            _ => return Err(refuse(Phase::Wave, "KnownMask of a non-Mask op")),
                        };
                        let Some(src) = src else {
                            return Err(refuse(Phase::Wave, "KnownMask without known mask source"));
                        };
                        let alloc_pure = |m: &mut Module, pre: &mut Vec<ValueId>, ty: Ty, op: Op| -> ValueId {
                            let id = ValueId(m.values.len() as u32);
                            m.values.push(Value { offset, ty, op, guard: None });
                            pre.push(id);
                            id
                        };
                        match src {
                            KnownMaskSource::Const(k) => {
                                module.values[v.index()].op = match mop {
                                    MaskOp::Half { high } => Op::Bits(if high { k >> 32 } else { k & 0xffff_ffff }),
                                    MaskOp::ToBits => Op::Bits(k),
                                    MaskOp::Any => Op::Bits(u64::from(k != 0)),
                                    MaskOp::Count => Op::Bits(u64::from(k.count_ones())),
                                    MaskOp::FindLsb => Op::Bits(if k == 0 {
                                        u64::from(u32::MAX)
                                    } else {
                                        u64::from(k.trailing_zeros())
                                    }),
                                    _ => return Err(refuse(Phase::Wave, "unsupported KnownMask op")),
                                };
                            }
                            KnownMaskSource::Bits64(x) => {
                                let pair = match (module.values[x.index()].guard.is_none(), module.values[x.index()].op.clone()) {
                                    (true, Op::Bitcast(c)) if module.values[c.index()].guard.is_none() => {
                                        match &module.values[c.index()].op {
                                            Op::Compose(parts)
                                                if parts.len() == 2
                                                    && module.values[parts[0].index()].ty == Ty::U32
                                                    && module.values[parts[1].index()].ty == Ty::U32 =>
                                            {
                                                Some((parts[0], parts[1]))
                                            }
                                            _ => None,
                                        }
                                    }
                                    _ => None,
                                };
                                let mut pre = Vec::new();
                                let new_op = match mop {
                                    MaskOp::ToBits => Op::Bitcast(x),
                                    MaskOp::Half { high } => match pair {
                                        Some((lo, hi)) => Op::Bitcast(if high { hi } else { lo }),
                                        None => Op::Extract { value: x, index: u8::from(high) },
                                    },
                                    MaskOp::Any | MaskOp::Count | MaskOp::FindLsb => {
                                        let (lo, hi) = match pair {
                                            Some(p) => p,
                                            None => (
                                                alloc_pure(&mut module, &mut pre, Ty::U32, Op::Extract { value: x, index: 0 }),
                                                alloc_pure(&mut module, &mut pre, Ty::U32, Op::Extract { value: x, index: 1 }),
                                            ),
                                        };
                                        match mop {
                                            MaskOp::Any => {
                                                let or_id = alloc_pure(&mut module, &mut pre, Ty::U32, Op::Int(IntOp::Or, Args::new(&[lo, hi])));
                                                let zero = alloc_pure(&mut module, &mut pre, Ty::U32, Op::Bits(0));
                                                Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[or_id, zero]))
                                            }
                                            MaskOp::Count => {
                                                let clo = alloc_pure(&mut module, &mut pre, Ty::U32, Op::Int(IntOp::PopCount, Args::new(&[lo])));
                                                let chi = alloc_pure(&mut module, &mut pre, Ty::U32, Op::Int(IntOp::PopCount, Args::new(&[hi])));
                                                Op::Int(IntOp::Add, Args::new(&[clo, chi]))
                                            }
                                            MaskOp::FindLsb => {
                                                let lo_lsb = alloc_pure(&mut module, &mut pre, Ty::U32, Op::Int(IntOp::FindLsb, Args::new(&[lo])));
                                                let hi_lsb = alloc_pure(&mut module, &mut pre, Ty::U32, Op::Int(IntOp::FindLsb, Args::new(&[hi])));
                                                let k32 = alloc_pure(&mut module, &mut pre, Ty::U32, Op::Bits(32));
                                                let hi32 = alloc_pure(&mut module, &mut pre, Ty::U32, Op::Int(IntOp::Add, Args::new(&[hi_lsb, k32])));
                                                let zero = alloc_pure(&mut module, &mut pre, Ty::U32, Op::Bits(0));
                                                let m1 = alloc_pure(&mut module, &mut pre, Ty::U32, Op::Bits(u64::from(u32::MAX)));
                                                let lo_empty = alloc_pure(
                                                    &mut module,
                                                    &mut pre,
                                                    Ty::BOOL,
                                                    Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[lo, zero])),
                                                );
                                                let hi_empty = alloc_pure(
                                                    &mut module,
                                                    &mut pre,
                                                    Ty::BOOL,
                                                    Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[hi, zero])),
                                                );
                                                let hi_r = alloc_pure(
                                                    &mut module,
                                                    &mut pre,
                                                    Ty::U32,
                                                    Op::Select { condition: hi_empty, yes: m1, no: hi32 },
                                                );
                                                Op::Select { condition: lo_empty, yes: hi_r, no: lo_lsb }
                                            }
                                            _ => unreachable!(),
                                        }
                                    }
                                    _ => return Err(refuse(Phase::Wave, "unsupported KnownMask op")),
                                };
                                module.values[v.index()].op = new_op;
                                if !pre.is_empty() {
                                    pre_by_block.entry(block).or_default().insert(v, pre);
                                }
                            }
                        }
                    }
                    Exchange::MaskWords => {
                        let (mop, mask, extra) = match &module.values[v.index()].op {
                            Op::Mask(mop, args) if !args.as_slice().is_empty() => {
                                (*mop, args.as_slice()[0], args.as_slice().get(1).copied())
                            }
                            _ => return Err(refuse(Phase::Wave, "MaskWords of a non-Mask op")),
                        };
                        let store_id = alloc_store(&mut module, ScratchStoreKind::MaskWords { mask });
                        let bar_id = alloc_barrier(&mut module, Some(store_id), HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
                        module.values[v.index()].op = Op::Host(HostOp::ScratchLoad {
                            site: site_idx as u32,
                            slot: store_id,
                            kind: ScratchLoadKind::MaskWords { op: mop, extra },
                        });
                        by_block.entry(block).or_default().insert(v, (Some(store_id), bar_id));
                    }
                    Exchange::LaneScalar { dwords } => {
                        let (src, lane) = match &module.values[v.index()].op {
                            Op::Lane(LaneOp::Read, args) if args.as_slice().len() == 2 => {
                                (args.as_slice()[0], args.as_slice()[1])
                            }
                            _ => return Err(refuse(Phase::Wave, "LaneScalar of a non-Read op")),
                        };
                        let store_id = alloc_store(&mut module, ScratchStoreKind::LaneScalar { src, lane, dwords });
                        let bar_id = alloc_barrier(&mut module, Some(store_id), HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
                        module.values[v.index()].op = Op::Host(HostOp::ScratchLoad {
                            site: site_idx as u32,
                            slot: store_id,
                            kind: ScratchLoadKind::LaneScalar { dwords },
                        });
                        by_block.entry(block).or_default().insert(v, (Some(store_id), bar_id));
                    }
                    Exchange::FirstLane { dwords } => {
                        let src = match &module.values[v.index()].op {
                            Op::Lane(LaneOp::ReadFirst, args) if args.as_slice().len() == 1 => args.as_slice()[0],
                            _ => return Err(refuse(Phase::Wave, "FirstLane of a non-ReadFirst op")),
                        };
                        let exec = module.blocks[block].exec.0;
                        let store_id = alloc_store(&mut module, ScratchStoreKind::FirstLane { src, exec, dwords });
                        let bar_id = alloc_barrier(&mut module, Some(store_id), HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
                        module.values[v.index()].op = Op::Host(HostOp::ScratchLoad {
                            site: site_idx as u32,
                            slot: store_id,
                            kind: ScratchLoadKind::FirstLane { dwords },
                        });
                        by_block.entry(block).or_default().insert(v, (Some(store_id), bar_id));
                    }
                    Exchange::Lanes { dwords } => {
                        let (lop, src, index) = match &module.values[v.index()].op {
                            Op::Lane(LaneOp::Read, args) if args.as_slice().len() == 2 => {
                                (LaneOp::Read, args.as_slice()[0], args.as_slice()[1])
                            }
                            Op::Lane(LaneOp::Bpermute, args) if args.as_slice().len() == 2 => {
                                (LaneOp::Bpermute, args.as_slice()[1], args.as_slice()[0])
                            }
                            Op::Lane(LaneOp::Permute, _) => {
                                return Err(refuse(Phase::Wave, "ds_permute push exchange is not lowered"));
                            }
                            _ => return Err(refuse(Phase::Wave, "Lanes of an unsupported lane op")),
                        };
                        let exec = module.blocks[block].exec.0;
                        let store_id = alloc_store(&mut module, ScratchStoreKind::Lanes { src, exec, dwords });
                        let bar_id = alloc_barrier(&mut module, Some(store_id), HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
                        module.values[v.index()].op = Op::Host(HostOp::ScratchLoad {
                            site: site_idx as u32,
                            slot: store_id,
                            kind: ScratchLoadKind::Lanes { op: lop, src, index, dwords },
                        });
                        by_block.entry(block).or_default().insert(v, (Some(store_id), bar_id));
                    }
                    Exchange::Fenced => {
                        let (scope, semantics) = match &module.values[v.index()].op {
                            Op::Mem(a) if a.space != MemSpace::Lds => {
                                (HostScope::Device, BARRIER_DEVICE_FENCE_SEMANTICS)
                            }
                            Op::Mem(_) => (HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS),
                            _ => return Err(refuse(Phase::Wave, "Fenced of a non-Mem op")),
                        };
                        let bar_id = alloc_barrier(&mut module, None, scope, semantics);
                        by_block.entry(block).or_default().insert(v, (None, bar_id));
                    }
                }
            }
            insert_barriers(&mut module, &by_block)?;
            let mut pre_blocks: Vec<usize> = pre_by_block.keys().copied().collect();
            pre_blocks.sort_unstable();
            for block in pre_blocks {
                let inserts = &pre_by_block[&block];
                let old_insts = std::mem::take(&mut module.blocks[block].instructions);
                let mut new_insts = Vec::with_capacity(old_insts.len() + inserts.values().map(Vec::len).sum::<usize>());
                let mut found = 0usize;
                for id in old_insts {
                    if let Some(pre) = inserts.get(&id) {
                        found += 1;
                        new_insts.extend_from_slice(pre);
                    }
                    new_insts.push(id);
                }
                if found != inserts.len() {
                    return Err(refuse(Phase::Wave, "KnownMask site missing from block"));
                }
                module.blocks[block].instructions = new_insts;
            }
        }
        rv_out = lower_rendezvous(&mut module, ex, route.zero_init_workgroup_memory, &mut blocks)?;
        // After the rendezvous gates every store with its wave's active flag, so visitor waves run empty waterfalls.
        lower_split_ordered_lds(&mut module, ex, &mut rv_out, &mut blocks)?;
    } else if execution.model == WaveModel::LanePairs
        && let Some(pairs) = route.pairs.as_ref()
    {
        rewritten = true;
        lp_out = lower_lane_pairs_tracked(&mut module, pairs, Some(&mut blocks))?;
        if !route.native_lds.fences.is_empty() {
            fence_native_lds(&mut module, &route.native_lds.fences)?;
            lp_out.half_origin.resize(module.values.len(), HalfOrigin { guest: None, owner: SliceOwner::Shared });
        }
    } else if matches!(execution.model, WaveModel::Native(_)) && !route.native_lds.fences.is_empty() {
        rewritten = true;
        fence_native_lds(&mut module, &route.native_lds.fences)?;
    }
    let chunks = if execution.model == WaveModel::SplitExchange {
        module.guest.lanes() / execution.effective.lanes()
    } else {
        1
    };
    let scratch = match (execution.model, execution.remap, route.exchange.as_ref()) {
        (WaveModel::SplitExchange, Remap::SplitScratch { bytes }, Some(x)) => Some(ScratchBounds { geometry: x.geometry, cap: bytes }),
        _ => None,
    };
    let mut host = HostModule {
        module,
        width: execution.effective,
        model: execution.model,
        physical: execution.physical,
        chunks,
        converges: execution.collectives_converge(),
        scratch,
        lowered_rendezvous: rv_out.lowered_rendezvous,
        lowered_rendezvous_loops: rv_out.lowered_rendezvous_loops,
        half_origin: lp_out.half_origin,
        high_twin: lp_out.high_twin,
        lowered_serial_stores: lp_out.lowered_serial_stores,
        lowered_serial_atomics: lp_out.lowered_serial_atomics,
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    };
    let mut coalesced_set: FxSet<ValueId> = FxSet::default();
    let mut bcasts: FxSet<ValueId> = FxSet::default();
    let wave_ops_changed = if execution.model == WaveModel::LanePairs
        && let Some(pairs) = route.pairs.as_ref()
    {
        let lowered_c = coalesced_add::lower_coalesced_adds_tracked(&mut host, pairs, Some(&mut blocks))?;
        coalesced_set = lowered_c.iter().flat_map(|c| [Some(c.host_atomic), c.high_atomic]).flatten().collect();
        bcasts = route.barriers.broadcast_loads(&host.module);
        lane_pairs::lower_per_half_effects_tracked(&mut host, pairs, &coalesced_set, &bcasts, Some(&mut blocks))?;
        wave_ops::lower_wave_ops_tracked(&mut host, Some(&route.barriers), Some(pairs), Some(&mut blocks))?
    } else {
        wave_ops::lower_wave_ops_tracked(&mut host, Some(&route.barriers), None, Some(&mut blocks))?
    };
    host.lowering_meta.single_owner_values = true;
    if rewritten || wave_ops_changed || execution.model == WaveModel::LanePairs || cfg!(any(test, debug_assertions)) {
        lane_pairs::verify_single_owner_postconditions(&host, route.pairs.as_ref(), &coalesced_set, &bcasts)?;
    } else {
        host.verify_host_only()?;
    }
    let remap = blocks.finish(host.module.blocks.len());
    Ok((host, remap))
}
