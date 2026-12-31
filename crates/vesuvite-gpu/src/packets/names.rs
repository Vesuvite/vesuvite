//! What each kind of packet names that its run may look up in the table of title buffers ([`crate::list::named`]).

use super::kinds::{self, Packet};
use crate::list::named::Name;

/// Gives `name` each address and resource that `packet` names, as it is encoded. Every kind says here what it names: none is left to a rest.
#[inline(always)]
pub(super) fn of(packet: &Packet<'_>, mut name: impl FnMut(Name)) {
    match *packet {
        Packet::Topology(_)
        | Packet::Viewports { .. }
        | Packet::Scissors { .. }
        | Packet::BlendFactor(_)
        | Packet::StencilRef(_)
        | Packet::DepthBounds(_)
        | Packet::QuadMask(_)
        | Packet::Phase(_)
        | Packet::Epoch(_)
        | Packet::Fail(_)
        | Packet::Close(_) => {}
        // Objects that are no buffers.
        Packet::Pipeline(_) | Packet::Heaps { .. } | Packet::BeginQuery(_) | Packet::EndQuery(_) => {}
        // Its views name their buffers where their records are written.
        Packet::Table { .. } => {}
        // Values; a shader that takes one for an address finds no buffer of less than 64 KiB (`crate::memory`).
        Packet::Constants { .. } => {}
        // Looked up among textures alone.
        Packet::Targets { .. } | Packet::ClearColor { .. } | Packet::ClearDepth { .. } => {}
        // What stands bound was named by the packet that bound it, in the same recording.
        Packet::VertexBuffersCleared(_) | Packet::Draw(_) | Packet::DrawIndexed(_) | Packet::Dispatch(_) | Packet::DispatchMesh(_) => {}
        Packet::SyncCache(_) | Packet::SyncWait(_) => {}
        Packet::RootView(&kinds::RootView { address, .. }) => name(Name::At(address)),
        Packet::IndexBuffer(&kinds::IndexBuffer { view }) => {
            if let Some(view) = view {
                name(Name::At(view.address));
            }
        }
        Packet::VertexBuffers { views, .. } => views.iter().for_each(|view| name(Name::At(view.address))),
        Packet::DispatchMeshIndirect(&kinds::DispatchMeshIndirect { address }) => name(Name::At(address)),
        // The records name no address: a signature that binds root arguments or buffers is refused (`list::signature_kind`).
        Packet::ExecuteIndirect(&kinds::ExecuteIndirect { address, counter, .. }) => {
            [address, counter].into_iter().flatten().for_each(|address| name(Name::At(address)));
        }
        Packet::CopyBuffer(&kinds::CopyBuffer { to, from, .. }) => [to, from].into_iter().for_each(|address| name(Name::At(address))),
        Packet::CopyMemory(&kinds::CopyMemory { to, from, .. }) => [to, from].into_iter().for_each(|address| name(Name::At(address))),
        Packet::CopyTexture(&kinds::CopyTexture { to, from, .. }) => {
            [to, from].into_iter().flatten().for_each(|location| {
                let (resource, offset) = location.names();
                name(Name::In(resource, offset));
            });
        }
        Packet::CopyResource(&kinds::CopyResource { to, from }) => [to, from].into_iter().for_each(|resource| name(Name::In(resource, 0))),
        Packet::Resolve(&kinds::Resolve { to, from, .. }) => [to, from].into_iter().for_each(|resource| name(Name::In(resource, 0))),
        Packet::ResolveQueries(&kinds::ResolveQueries { data, offset, .. }) => {
            [data, data.wrapping_add(offset)].into_iter().for_each(|address| name(Name::At(address)));
        }
        Packet::WriteValue32(&kinds::WriteValue32 { address, .. }) => name(Name::At(address)),
        Packet::WriteValue64(&kinds::WriteValue64 { address, .. }) => name(Name::At(address)),
        Packet::WaitValue(&kinds::WaitValue { address, .. }) => name(Name::At(address)),
        Packet::Barriers { barriers } => {
            barriers.unwrap_or(&[]).iter().flat_map(|barrier| barrier.names()).for_each(|resource| name(Name::In(resource, 0)));
        }
        Packet::BarrierGroups { groups, .. } => {
            groups.unwrap_or(&[]).iter().flat_map(|group| group.buffers()).for_each(|(resource, offset)| name(Name::In(resource, offset)));
        }
    }
}
