//! The buffer copies behind views that name title memory by address alone, and behind buffer copies, held against the call.

use super::*;
use crate::packets::Packet;
use crate::packets::check::began;
use crate::packets::check::late::Late;
use crate::packets::check::views::Use;
use crate::packets::kinds::{IndexBuffer, RootView};
use crate::shadow::{Peeked, peek};

fn bytes_of(buffer: This) -> (u64, u64) {
    let (at, len) = crate::resource::buffer_bytes(buffer).expect("a buffer");
    (at as u64, len)
}

/// Its next copy is another.
fn again(buffer: This) {
    let (at, len) = bytes_of(buffer);
    crate::shadow::unregister(buffer as usize, at);
    crate::shadow::register(buffer as usize, at, len);
}

fn copy(at: u64, len: u64) -> std::sync::Arc<crate::shadow::Shadow> {
    crate::shadow::find(at, len).expect("a copy")
}

#[test]
fn a_root_views_copy_is_the_one_of_its_call_or_told() {
    let Some(title) = Title::new("views::a_root_views_copy_is_the_one_of_its_call_or_told") else { return };
    let (at, len) = bytes_of(title.buffers[0]);
    let _ = copy(at, len);
    let late = Late::call();
    late.sheet.views(Use::Root, [(at + 256, 1)]);
    let packet = RootView { compute: true, slot: 3, address: at + 256, size: 0 };
    let mut state = crate::draw::State::default();
    let list = crate::host::HostList::new(vesuvite_gpu_abi::CmdListHandle::from_parts(77, 1));
    let zeros = || vesuvite_gpu_abi::BdaBuffer { addr: 0, size_bytes: 0, _pad: 0 };
    late.run(|| {
        began(&Packet::RootView(&packet), 0);
        state.set_view(true, 3, at + 256, 0);
        state.resolve_root_desc(&list, true, vesuvite_shader::emit_spirv::RootDescKind::Srv, 3, false, false, zeros()).expect("resolved");
    });
    no_difference();
    assert!(last_line().0.contains("resolved_views=1,"));

    late.sheet.views(Use::Root, [(at + 256, 1)]);
    again(title.buffers[0]);
    let mut state = crate::draw::State::default();
    late.run(|| {
        began(&Packet::RootView(&packet), 0);
        state.set_view(true, 3, at + 256, 0);
        state.resolve_root_desc(&list, true, vesuvite_shader::emit_spirv::RootDescKind::Srv, 3, false, false, zeros()).expect("resolved");
    });
    one_difference("view_resolves_to_other_bytes", &["(RootView)", "(Root)", "at the call copy 1 at 0x100", "at the run copy 2 at 0x100", &format!("address {:#x}", at + 256)]);
}

#[test]
fn a_view_bound_before_its_buffer_has_a_copy_is_counted_and_makes_none() {
    let Some(title) = Title::new("views::a_view_bound_before_its_buffer_has_a_copy_is_counted_and_makes_none") else { return };
    let (at, len) = bytes_of(title.buffers[1]);
    let late = Late::call();
    late.sheet.views(Use::Input, [(at, 64)]);
    assert!(matches!(peek(at, len), Peeked::Unmade), "asking makes no copy");
    late.run(|| {
        began(&Packet::IndexBuffer(&IndexBuffer { view: None }), 0);
        crate::packets::check::views::viewed(Use::Input, at, Some(&copy(at, 64)));
        crate::packets::check::views::viewed(Use::Input, at + 64, Some(&copy(at, 64)));
    });
    let line = last_line().0;
    assert!(line.contains("resolved_view_whose_buffer_had_no_copy_at_its_call=1,resolved_view_of_no_packet=1,") && line.contains("differences=0 "), "{line}");
}

#[test]
fn a_buffer_copy_on_the_card_takes_the_copies_of_its_call() {
    let Some(mut title) = Title::new("views::a_buffer_copy_on_the_card_takes_the_copies_of_its_call") else { return };
    let [(from, len), (to, _)] = title.buffers.map(bytes_of);
    let (_, _) = (copy(from, len), copy(to, len));
    let call = |title: &mut Title| {
        title.begins(title.heap, title.table(), true, 0);
        // `CopyMemoryToMemoryX`: on the card whatever the list did before.
        method::<extern "win64" fn(This, u64, u64, u64, u32)>(title.list, 60)(title.list, to, from, 64, 0);
        title.closes();
    };
    call(&mut title);
    title.sends();
    no_difference();
    assert!(last_line().0.contains("resolved_views=2,"), "{}", last_line().0);
    call(&mut title);
    again(title.buffers[1]);
    title.sends();
    one_difference("view_resolves_to_other_bytes", &["(CopyMemory)", "(Copy)", &format!("address {to:#x}")]);
}

#[test]
fn a_view_bound_before_its_buffer_was_let_go_of_is_told_by_a_later_draw() {
    let Some(title) = Title::new("views::a_view_bound_before_its_buffer_was_let_go_of_is_told_by_a_later_draw") else { return };
    let (start, len) = bytes_of(title.buffers[0]);
    let (at, _) = (start + 256, copy(start, len));
    let late = Late::call();
    late.sheet.views(Use::Root, [(at + 256, 1)]);
    let bind = |address| RootView { compute: true, slot: 3, address, size: 0 };
    let bound = crate::list::asof::number();
    crate::list::named::let_go(at, at + 8);
    crate::list::named::let_go(at + 256, at + 264);
    let after = crate::list::asof::number();
    assert!(bound < after);
    late.run(|| {
        began(&Packet::RootView(&bind(at + 256)), after);
        crate::packets::check::views::viewed(Use::Root, at + 256, Some(&copy(at + 256, 1)));
    });
    // Bound after it went: what stands there now.
    no_difference();
    late.sheet.views(Use::Root, [(at, 1)]);
    late.run(|| {
        began(&Packet::RootView(&bind(at)), bound);
        began(&Packet::Epoch(&crate::packets::kinds::Epoch { number: after }), after);
        crate::packets::check::views::viewed(Use::Root, at, Some(&copy(at, 1)));
    });
    one_difference("buffer_released_as_named_by_nobody", &["(AskedViews)", &format!("address {at:#x}")]);
}

#[test]
fn a_copy_on_the_card_into_a_buffer_let_go_of_is_told() {
    let Some(mut title) = Title::new("views::a_copy_on_the_card_into_a_buffer_let_go_of_is_told") else { return };
    let [(from, _), (to, _)] = title.buffers.map(bytes_of);
    title.begins(title.heap, title.table(), true, 0);
    method::<extern "win64" fn(This, u64, u64, u64, u32)>(title.list, 60)(title.list, to, from, 64, 0);
    title.closes();
    crate::list::named::let_go(to, to + 8);
    title.sends();
    one_difference("buffer_released_as_named_by_nobody", &["(CopyMemory)", "(AskedViews)", &format!("address {to:#x}")]);
    let line = last_line().0;
    assert!(line.contains("let_go_asked_by_title_memory_copies=0,") && !line.contains("let_go_asked_by_views=0,"), "{line}");
}
