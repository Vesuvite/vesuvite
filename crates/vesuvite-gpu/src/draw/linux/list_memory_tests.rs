//! Binds of memory a list hands out (`crate::listmem`): the segment's own buffer, at the title's offset.

use super::tests::{MockDrawBackend, RecordedOp};
use super::*;
use vesuvite_gpu_abi::{BufferId, CmdListHandle, DrawCall};

const SEGMENT: u64 = 16 << 20;

fn segment(at: u64, id: u32) -> BufferId {
    let buffer = BufferId::from_parts(id, 1);
    crate::fixed::insert_for_test(buffer, at, at, SEGMENT);
    buffer
}

#[test]
fn root_and_constant_views_of_list_memory_name_the_segment_at_the_titles_address() {
    const AT: u64 = 0x64_0000_0000;
    const ZERO: BdaBuffer = BdaBuffer { addr: 0x5A5A_0000, size_bytes: 64, _pad: 0 };
    let buffer = segment(AT, 0x1a1);
    let list = HostList::new(CmdListHandle::from_parts(0x1a1, 1));
    let mut state = State::default();
    let at = AT + 0x4_0100;
    state.set_view(true, 0, at, 0x200);
    for kind in [RootDescKind::Cbv, RootDescKind::Srv, RootDescKind::Uav] {
        let got = state.resolve_root_desc(&list, true, kind, 0, true, false, ZERO).expect("resolved");
        assert_eq!((got.addr, u64::from(got.size_bytes)), (at, AT + SEGMENT - at), "{kind:?}");
    }
    let copy = state.memo.find(at, 0x200).expect("found").clone();
    assert_eq!((copy.buffer, copy.offset(at)), (buffer, 0x4_0100));
}

#[test]
fn vertex_and_index_buffers_in_list_memory_name_the_segment_at_the_titles_address() {
    const AT: u64 = 0x65_0000_0000;
    segment(AT, 0x1a2);
    let backend = MockDrawBackend::new();
    let list = HostList::new(CmdListHandle::from_parts(0x1a2, 1));
    let mut state = State::default();
    state.set_vertex_buffers(0, &[VertexView { address: AT + 0x1_0000, size: 128, stride: 16 }]);
    state.set_index_buffer(Some(&IndexView { address: AT + 0x2_0200, size: 64, format: 42 }));
    state.enter_list(list.id(), 1);
    assert!(state.prepare_inputs_with(&backend, &list, list.unnamed(), true, 0b1, 1, 1, 1, &mut HostInputEnv));
    let call = DrawCall::DrawIndexed { index_count: 3, instance_count: 1, start_index: 0, base_vertex: 0, start_instance: 0 };
    assert!(state.flush_draw_call(&backend, list.unnamed(), call));
    let ops = backend.take_ops();
    let RecordedOp::RecordDraw(r) = &ops[0] else { panic!("unexpected op: {:?}", ops[0]) };
    let vertices = r.vertex_buffers.as_ref().unwrap().1[0];
    let indices = r.index_buffer.unwrap().unwrap();
    assert_eq!((vertices.buffer_location, vertices.size_in_bytes, vertices.stride_in_bytes), (AT + 0x1_0000, 128, 16));
    assert_eq!((indices.buffer_location, indices.size_in_bytes), (AT + 0x2_0200, 64));
}
