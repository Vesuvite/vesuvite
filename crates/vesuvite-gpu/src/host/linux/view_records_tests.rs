//! The view heap at the title's address, for tests alone in their process, and the records of a first submission on the real card.

use vesuvite_gpu_abi::graphics_heap::HELD;

use super::*;
use crate::descriptor::View;
use crate::descriptor::cardrec::shared;

/// [`title_view_heap_as_told`], and the records stand.
pub(in crate::host::linux) fn title_view_heap(count: u32) -> u64 {
    let start = title_view_heap_as_told(count);
    assert!(shared::all().is_some());
    start
}

/// Title memory at the view heap's address, with a hosted heap of `count` descriptors that the records are told of. The title address of place 0.
pub(in crate::host::linux) fn title_view_heap_as_told(count: u32) -> u64 {
    crate::test_pages::map(HELD.at, HELD.len as usize, crate::test_pages::Access::Write);
    let heap = Box::leak(crate::descriptor::test_view_heap_at(HELD.at, count));
    crate::descriptor::test_register(heap);
    shared::heap_made(false, HELD.at, count);
    HELD.at
}

/// A null view whose key is its own by `n`: a record that says which write it is.
pub(in crate::host::linux) fn null_view(n: u32) -> View {
    let mut words = [0; 10];
    (words[1], words[4]) = (4, n);
    View::Shader(0, Some(words))
}

/// The side list of a submission with `patches` alone, sent and waited for.
fn send(host: &Host, submission: u64, patches: Patches) {
    let mut txn = crate::resource::LayoutTxn::new(crate::resource::LayoutTxn::next_id());
    let side = host.record_side_list(submission, Vec::new(), Vec::new(), None, patches, &mut txn, 0);
    let mut side = side.expect("the side list is recorded");
    txn.finish();
    let cmd = side.cmd.take().expect("there are records to send");
    let value = host.submit(QueueKind::Graphics, &[cmd]).expect("sent");
    let mut flight = InFlightSubmit::default();
    host.commit_side_send(&mut side, &mut flight, value, None);
    host.flush_submit_gfx_upto(value).expect("the worker sent it");
    assert!(host.backend.fence_wait_cpu(host.fence, value, 10_000_000_000).expect("the card answers"));
    host.release_helper_list(QueueKind::Graphics, cmd);
}

/// The backend zeroes both buffers ahead of the first submission: the first fill must come behind that, or null records and the null table are zeros. `-- --ignored --exact host::linux::view_records::view_records_tests::the_cards_copy_is_right_from_the_first_submission_on`.
#[test]
#[ignore = "needs the card"]
fn the_cards_copy_is_right_from_the_first_submission_on() {
    let backend = vesuvite_gpu_vk::VulkanBackend::new_for_title(vesuvite_gpu_vk::instance::WindowSurfaceDesc::Headless).expect("a Vulkan device");
    crate::backend::install_backend(Box::new(backend));
    let host = crate::host::host().expect("a host");
    let start = title_view_heap(1 << 16);
    let mut written = 0;
    let mut write = |place: u32| {
        written += 1;
        crate::descriptor::write_mip_view(start + 32 * u64::from(place), null_view(written));
    };
    for submission in 1..=20u32 {
        let mut patches = patch::collect(u64::from(submission));
        (0..300).for_each(|n| write((n * 211 + submission) % (1 << 16)));
        patch::before_lists(&mut patches, |_| false);
        send(host, u64::from(submission), patches);
        if submission == 1 || submission == 20 {
            let found = host.check_view_records().expect("read back");
            println!("submission {submission}: {found:?}");
            assert_eq!((found.faults(), found.places()), (0, (HELD.len as u32 / 32, 0)));
        }
    }
}
