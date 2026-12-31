//! Seals the push plan: the words the live module still reads, and how far it reads constants. Nothing makes or drops a word afterwards.
use super::PostCtx;
use crate::v2::contracts::{Phase, V2Error, refuse_in_pass};
use crate::v2::host::{HostLivenessOpts, HostModule, HostRemap, addressed_byte, live_dwords, plan_refusal, plan_side, root_words};
use crate::v2::ir::{Address, FxMap, FxSet, HostOp, Module, Op, PushKey, ValueId};
use crate::v2::pass::PassSpec;
use crate::v2::root_reach::far_root_reads;
use vesuvite_gpu_abi::push_plan::{Kind, StagePlan, Wanted, What};
use vesuvite_gpu_abi::view_record::WORD_ADDRESS;

pub(in crate::v2) const SPEC: PassSpec = PassSpec::required("post::push_plan", Phase::Wave);

pub(super) fn wanted(ctx: &PostCtx<'_>) -> bool {
    ctx.options.is_some()
}

pub(super) fn run(host: &mut HostModule, _ctx: &PostCtx<'_>) -> Result<HostRemap, V2Error> {
    let plan = seal(host).map_err(|obligation| refuse_in_pass(Phase::Wave, SPEC.name, obligation))?;
    host.mem_meta.push_plan = Some(plan);
    Ok(HostRemap::identity(host.module.values.len(), host.module.blocks.len()))
}

fn seal(host: &HostModule) -> Result<StagePlan, &'static str> {
    let m = &host.module;
    let live = host.entry_liveness(HostLivenessOpts::EMIT, None);
    let mut ends = constant_ends(host, &live)?;
    let mut words: Vec<Wanted> = Vec::new();
    let mut in_memory: FxSet<(u8, u16)> = FxSet::default();
    for (_, v) in m.values.iter().enumerate().filter(|&(i, _)| live[i]) {
        match v.op {
            Op::Host(HostOp::PushWord { key: PushKey::Plan { slot, entry, kind, .. } }) => {
                let what = match kind {
                    Kind::Slot => What::Slot,
                    Kind::Records => What::Records,
                    Kind::TitleAddress => What::TitleAddress,
                    Kind::CardAddress => What::CardAddress,
                    Kind::Constant if ends.contains_key(&(slot, entry, true)) => continue,
                    Kind::Constant => return Err("an address of constants nobody reads by"),
                    Kind::Check => return Err("a check read as a word"),
                };
                words.push(Wanted { slot, entry, what });
            }
            // Words 0 to 3 also say what a shader reads of the view as data.
            Op::Host(HostOp::TableWord { slot, entry, .. }) => {
                in_memory.insert((slot, entry));
            }
            _ => {}
        }
    }
    let constants = ends.drain().map(|((slot, entry, pushed), end)| {
        let what = if pushed { What::Constant { end } } else { What::Check { end } };
        Wanted { slot, entry, what }
    });
    words.extend(constants);
    let persistent = m.interface.persistent_table.filter(|slot| in_memory.iter().any(|(table, _)| table == slot));
    // An entry of a pushed table read in memory gives its stride, which no word holds.
    let pushed: FxSet<u8> = words.iter().filter(|w| w.what.kind() != Kind::Check).map(|w| w.slot).collect();
    let left = in_memory.iter().filter(|(slot, _)| Some(*slot) != persistent && !pushed.contains(slot)).count();
    let side = plan_side(m.stage).ok_or("no push plan for this stage")?;
    let left = u16::try_from(left).map_err(|_| "more entries read in memory than the plan counts")?;
    let mut plan = StagePlan::seal(side, root_words(m)?, words, persistent, left).map_err(plan_refusal)?;
    plan.far_root_reads = far_root_reads(host, &live)?;
    Ok(plan)
}

/// By entry, and whether its address is pushed: the byte after the last one that is read as constants by address.
pub(in crate::v2) fn constant_ends(host: &HostModule, live: &[bool]) -> Result<FxMap<(u8, u16, bool), u32>, &'static str> {
    let m = &host.module;
    let mut ends: FxMap<(u8, u16, bool), u32> = FxMap::default();
    for (&id, plan) in host.mem_meta.mem_plan.iter().filter(|&(id, plan)| plan.by_address && live[id.index()]) {
        let Op::Mem(a) = &m.values[id.index()].op else { return Err("load by address that is none") };
        let (&Address::Pointer { address, .. }, Some(byte)) = (&a.address, addressed_byte(a)) else {
            return Err("constants by address at no fixed offset");
        };
        let last = live_dwords(a, plan.live_word_mask, byte).last().ok_or("load by address of nothing")?;
        for entry in entries_of(m, address)? {
            let end = ends.entry(entry).or_default();
            *end = (*end).max(4 * (last + 1));
        }
    }
    Ok(ends)
}

/// The entries whose constants the card address `address` may name.
fn entries_of(m: &Module, address: ValueId) -> Result<FxSet<(u8, u16, bool)>, &'static str> {
    let (mut found, mut seen, mut work) = (FxSet::default(), FxSet::default(), vec![address]);
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        match &m.values[v.index()].op {
            Op::Bitcast(x) => work.push(*x),
            Op::Compose(halves) => work.extend(halves.first()),
            Op::Select { yes, no, .. } => work.extend([*yes, *no]),
            Op::Phi(arms) => work.extend(arms.iter().map(|&(_, arm)| arm)),
            Op::Host(HostOp::PushWord { key: PushKey::Plan { slot, entry, kind: Kind::Constant, half: 0 } }) => {
                found.insert((*slot, *entry, true));
            }
            Op::Host(HostOp::TableWord { slot, entry, word }) if usize::from(*word) == WORD_ADDRESS => {
                found.insert((*slot, *entry, false));
            }
            _ => return Err("constants by an address no record gave"),
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests;
