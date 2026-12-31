use vesuvite_gpu_abi::{BarrierAccess, BarrierSync, BufferBarrier, BufferId, CmdListHandle, HostBackend};

/// Behind the copy into a read-back buffer: its first `size` bytes are there for the processor once the list's fence says so. The fence alone orders the work, not the memory.
pub(crate) fn then_the_host_reads(backend: &dyn HostBackend, cmd: CmdListHandle, buffer: BufferId, size: u64) {
    let sync = [BarrierSync::COPY.0, BarrierSync::HOST.0];
    let access = [BarrierAccess::COPY_DEST.0, BarrierAccess::HOST_READ.0];
    backend.cmd_barrier(cmd, &[], &[], &[BufferBarrier { sync, access, buffer, offset: 0, size }]);
}
