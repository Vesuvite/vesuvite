//! What a title call hands over is read in the call: later writes to the title's memory do not reach the draw state.

use super::tests::MockDrawBackend;
use super::*;
use crate::descriptor::{TargetRef, cardrec, create_dsv, create_rtv};
use crate::tablefill::{Described, filled, noted};
use vesuvite_gpu_abi::ImageId;

const COLOR_DESC: [u32; 6] = [28, 4, 0, 0, 0, 0];
const DEPTH_DESC: [u32; 6] = [40, 3, 0, 0, 0, 0];

/// A target descriptor slot of the title's.
struct Slot(Box<[u64; 16]>);

impl Slot {
    fn new() -> Self {
        Self(Box::new([0; 16]))
    }

    fn color(&mut self, resource: This) -> u64 {
        let handle = self.0.as_mut_ptr() as u64;
        create_rtv(std::ptr::null(), resource, &COLOR_DESC, handle);
        handle
    }

    fn depth(&mut self, resource: This) -> u64 {
        let handle = self.0.as_mut_ptr() as u64;
        create_dsv(std::ptr::null(), resource, &DEPTH_DESC, handle);
        handle
    }
}

fn texture(address: u64, format: u32, image: ImageId) -> std::sync::Arc<crate::resource::Placed> {
    let mut desc = [0u32; 14];
    (desc[0], desc[2], desc[4], desc[6], desc[7], desc[8], desc[9]) = (3, 0x1_0000, 64, 64, 1 | 1 << 16, format, 1);
    crate::resource::test_hosted_texture(address, &desc, image)
}

fn bound(state: &State) -> (Vec<ImageId>, Option<ImageId>) {
    (state.target_views.iter().map(|v| v.0).collect(), state.depth_view.map(|v| v.0))
}

#[test]
fn targets_rewritten_after_they_were_set_stay_as_the_call_read_them() {
    let (color_image, depth_image) = (ImageId::from_parts(8901, 1), ImageId::from_parts(8902, 1));
    let color = texture(0x9300_0000, 28, color_image);
    let depth = texture(0x9310_0000, 40, depth_image);
    let (mut color_slot, mut depth_slot) = (Slot::new(), Slot::new());
    let targets = [TargetRef::rtv(color_slot.color(color.this()))];
    let depth_target = TargetRef::dsv(depth_slot.depth(depth.this()));
    color_slot.color(std::ptr::null());
    depth_slot.0.fill(0);

    let backend = MockDrawBackend::new();
    let list = HostList::new(CmdListHandle::from_parts(240, 1));
    let mut state = State::default();
    state.set_targets(&list, &targets, depth_target);
    state.apply_targets_with(&backend, &list);
    let want = (vec![color_image], Some(depth_image));
    assert_eq!(bound(&state), want);
    assert_eq!(state.target_resources, [color.this() as usize]);
    assert_eq!(state.depth_resource, depth.this() as usize);

    state.replay(&list);
    assert_eq!(bound(&state), want);
    assert!(!state.targets_lost());
    state.after_foreign(&list);
    assert_eq!(bound(&state), want);
    assert!(!state.targets_lost());
    assert_eq!(list.fault(), None);
}

#[test]
fn null_targets_given_a_resource_after_they_were_set_are_not_lost() {
    let color = texture(0x9320_0000, 28, ImageId::from_parts(8903, 1));
    let depth = texture(0x9330_0000, 40, ImageId::from_parts(8904, 1));
    let (mut color_slot, mut depth_slot) = (Slot::new(), Slot::new());
    let targets = [TargetRef::rtv(color_slot.color(std::ptr::null()))];
    let depth_target = TargetRef::dsv(depth_slot.depth(std::ptr::null()));

    let backend = MockDrawBackend::new();
    let list = HostList::new(CmdListHandle::from_parts(241, 1));
    let mut state = State::default();
    state.set_targets(&list, &targets, depth_target);
    state.apply_targets_with(&backend, &list);
    let (color_handle, depth_handle) = (color_slot.color(color.this()), depth_slot.depth(depth.this()));
    assert!(!state.targets_lost());
    state.replay(&list);
    assert!(!state.targets_lost());
    assert_eq!(bound(&state), (vec![], None));

    state.targets = vec![TargetRef::rtv(color_handle)];
    assert!(state.targets_lost(), "a view that names a resource and is not bound is lost");
    state.targets.clear();
    state.depth = TargetRef::dsv(depth_handle);
    assert!(state.targets_lost());
}

#[test]
fn a_note_taken_at_the_call_describes_the_table_after_the_thread_filled_another() {
    const TABLE: u64 = 0x9340_0000;
    const NEXT: u64 = 0x9340_1000;
    let layouts = [[0u64; 4], [0u64; 4]];
    let [first, next] = [0, 1].map(|i: usize| layouts[i].as_ptr() as u64);
    filled(TABLE, first);
    let note = cardrec::note(TABLE);
    let says = if let cardrec::TableNote::Fill(filled) = &note { filled.says } else { unreachable!("filled") };
    filled(NEXT, next);

    let mut state = State::default();
    state.set_table(false, 0, TABLE, note);
    assert_eq!(state.table_described[0][0], (TABLE, Described::Transient(first), says));
    state.set_table(false, 1, TABLE, cardrec::TableNote::Fill(crate::tablefill::Filled { layout: first, says: 5 }));
    assert_eq!(state.table_described[0][1], (TABLE, Described::Transient(first), 5));
    assert_eq!(noted(NEXT).map(|filled| filled.layout), Some(next), "setting a table takes no note itself");
    assert_eq!(noted(TABLE), None);
}
