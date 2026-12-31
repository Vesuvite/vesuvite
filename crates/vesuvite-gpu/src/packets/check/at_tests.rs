use super::*;
use crate::packets::check::late::{Late, checking, last_line, no_difference, one_difference};

const AT: u64 = 0x1d_1876_0000;
const TEXTURE: What = [0x2_0025_c35d, 0];

/// The packet's bind finds the texture that came to `AT` since its call.
fn finds(late: &Late, table: &History<u64>) {
    late.run(|| table.looked(AT, Some(TEXTURE)));
}

#[test]
fn a_texture_at_an_address_that_no_view_had_named_at_the_call_is_explained() {
    if !checking("packets::check::at::tests::a_texture_at_an_address_that_no_view_had_named_at_the_call_is_explained") {
        return;
    }
    let late = Late::call();
    for table in [&OBJECTS, &TARGETS] {
        table.changed(AT, Some(TEXTURE));
    }
    crate::resource::view_named(&[3; 14], &std::array::from_fn(|k| if k == 10 { AT as u32 } else if k == 11 { (AT >> 32) as u32 } else { 0 }));
    finds(&late, &OBJECTS);
    finds(&late, &TARGETS);
    no_difference();
    assert!(last_line().0.contains("address_first_named_by_a_view_since_its_call=2"), "{}", last_line().0);
}

#[test]
fn a_texture_at_an_address_that_a_view_named_before_the_call_is_told() {
    if !checking("packets::check::at::tests::a_texture_at_an_address_that_a_view_named_before_the_call_is_told") {
        return;
    }
    NAMED.named(AT);
    let late = Late::call();
    OBJECTS.changed(AT, Some(TEXTURE));
    // Named once more: the first time counts.
    NAMED.named(AT);
    finds(&late, &OBJECTS);
    one_difference("object_at_address", &["at the call nothing", "address 0x1d18760000"]);
}

#[test]
fn a_texture_at_an_address_that_no_view_names_is_told() {
    if !checking("packets::check::at::tests::a_texture_at_an_address_that_no_view_names_is_told") {
        return;
    }
    let late = Late::call();
    TARGETS.changed(AT, Some(TEXTURE));
    NAMED.named(AT + 0x100);
    finds(&late, &TARGETS);
    one_difference("target_at_address", &["at the call nothing"]);
}

#[test]
fn another_texture_at_an_address_first_named_since_the_call_is_told() {
    if !checking("packets::check::at::tests::another_texture_at_an_address_first_named_since_the_call_is_told") {
        return;
    }
    OBJECTS.changed(AT, Some([1, 0]));
    let late = Late::call();
    OBJECTS.changed(AT, Some(TEXTURE));
    NAMED.named(AT);
    finds(&late, &OBJECTS);
    one_difference("object_at_address", &["at the call 0x1", "at the run 0x20025c35d"]);
}
