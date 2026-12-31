//! Title memory by address, for the packets that name it so: indirect arguments and the inputs of ray structures.

use vesuvite_gpu_abi::BufferId;

use crate::askwhy::Ask;
use crate::host::HostList;

/// The card address of `[address, address + len)` in its host copy, brought up to date for `list`.
pub(crate) fn host_address(
    list: &HostList,
    address: u64,
    len: u64,
    ask: Ask,
) -> Option<u64> {
    let s = crate::shadow::find(address, len)?;
    s.refresh(list, address, len, ask);
    Some(s.gpu(address))
}

/// [`host_address`] as a buffer and an offset.
pub(crate) fn host_buffer(
    list: &HostList,
    address: u64,
    len: u64,
    ask: Ask,
) -> Option<(BufferId, u64)> {
    let s = crate::shadow::find(address, len)?;
    s.refresh(list, address, len, ask);
    Some((s.buffer, s.offset(address)))
}
