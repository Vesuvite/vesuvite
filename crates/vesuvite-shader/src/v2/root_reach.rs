//! How far a read through a root view can go under records. There a root view is its card address and has no size: what bounds the read is the range of its
//! offset alone, whatever the title's data says.
use super::host::HostModule;
use super::ir::{Address, Op, Ty, ValueId};
use super::opt::post::u32_range_far;
use vesuvite_gpu_abi::push_plan::ROOT_VIEW_TAIL;

/// The byte after the last one that access `v` can reach behind the start of its root view; `None` if `v` is no such access. Constants by address have
/// no offset, their end stands in the plan.
pub(in crate::v2) fn farthest_end(host: &HostModule, v: ValueId) -> Option<u64> {
    let Op::Mem(a) = &host.module.values[v.index()].op else { return None };
    let Address::Pointer { offset: Some(byte), constant, .. } = a.address else { return None };
    // Sub-words are read as their dword, and an access without a result counts as the widest there is.
    let bytes = a.result.and_then(Ty::bits).map_or(16, |bits| u64::from(bits.div_ceil(32)) * 4);
    Some(end_of(host, [byte], constant, bytes))
}

/// The byte after the last one of `bytes` at the sum of `offsets` and `constant`, at the most.
pub(in crate::v2) fn end_of(host: &HostModule, offsets: impl IntoIterator<Item = ValueId>, constant: i32, bytes: u64) -> u64 {
    let Ok(constant) = u32::try_from(constant) else { return u64::MAX };
    offsets.into_iter().map(|v| u64::from(u32_range_far(host, v).hi)).sum::<u64>() + u64::from(constant) + bytes
}

/// The live accesses that can end past [`ROOT_VIEW_TAIL`].
pub(in crate::v2) fn open_reads<'a>(host: &'a HostModule, live: &'a [bool]) -> impl Iterator<Item = ValueId> + 'a {
    (0..host.module.values.len()).filter(|&i| live[i]).map(|i| ValueId(i as u32)).filter(|&v| farthest_end(host, v).is_some_and(|end| end > ROOT_VIEW_TAIL))
}

pub(in crate::v2) fn far_root_reads(host: &HostModule, live: &[bool]) -> Result<u16, &'static str> {
    u16::try_from(open_reads(host, live).count()).map_err(|_| "more reads through root views than the plan counts")
}
