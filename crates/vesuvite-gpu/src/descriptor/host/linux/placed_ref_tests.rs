use vesuvite_gpu_abi::{ResourceDesc, SampleDesc, ViewWrite};
use vesuvite_shader::emit_spirv::HeapImageDims;

use super::mock_backend::MockImageViewBackend;
use super::*;

fn placed_texture_words() -> [u32; 14] {
    let mut words = [0u32; 14];
    words[0] = 3;
    words[2] = 0x1_0000;
    words[4] = 64;
    words[6] = 64;
    words[7] = 1 | (1 << 16);
    words[8] = 28;
    words[9] = 1;
    words
}

#[test]
fn a_placed_views_use_holds_the_texture_it_was_made_of_past_its_eviction() {
    const AT: u64 = 0x5A30_0000_0000;
    let mock: &'static MockImageViewBackend = Box::leak(Box::new(MockImageViewBackend::new(ViewWrite::Written, ViewWrite::Written)));
    mock.set_image_desc(ResourceDesc {
        dimension: 3,
        alignment: 0x1_0000,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat(28),
        sample_desc: SampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags: 0x4,
    });
    let _backend = with_test_backend(mock);
    let words = placed_texture_words();
    let bytes = crate::resource::placed_bytes(&words).expect("placed texture bytes");
    let mut desc = [0u32; 16];
    desc[0] = 28;
    desc[1] = 4;
    desc[10] = AT as u32;
    desc[11] = (AT >> 32) as u32;
    let view = View::Placed(true, words, desc);
    let mut srv_words = [0u32; 10];
    (srv_words[0], srv_words[1], srv_words[5]) = (28, 4, 1);

    let image = ImageId::from_parts(0x5A31, 1);
    let hosted = crate::resource::test_hosted_texture(AT, &words, image);
    let guard = crate::resource::PlacedRef::new(hosted.clone());
    let resolved = PlacedView::new(View::Shader(hosted.this() as usize, Some(srv_words)), Some(guard.clone()));
    let made = make_placed_meta(resolved.clone(), DescHeapHandle(std::num::NonZeroU64::new(1).unwrap()), 0).expect("the view is made");
    let packed = HeapImageDims::pack(64, 64, 1, 1, HeapImageDims::HW_TYPE_2D);
    assert_eq!(made.meta, SlotMeta::Image { words: packed.unwrap(), atomic: true });
    assert_eq!(made.kept.as_ref().and_then(KeptResource::image), Some(image));
    let used = texture_use_with_placed(&view, Some(resolved)).expect("a use of it");
    assert_eq!(used.side.image, Some(image));
    assert!(Arc::ptr_eq(used.placed.as_ref().unwrap().guard().unwrap().as_arc(), &hosted));
    drop((used, made, guard));
    assert_eq!(Arc::strong_count(&hosted), 1);

    let placed = placed_texture_with(&view, true).expect("placed view");
    let guard = placed.guard().expect("it holds its texture").clone();
    assert_eq!(crate::resource::evict_placed(AT, AT + bytes), 1);
    let again = placed_texture_with(&view, true).expect("made again");
    assert!(!Arc::ptr_eq(guard.as_arc(), again.guard().expect("its guard").as_arc()), "another texture at the same address");
    let used = texture_use_with_placed(&view, Some(placed)).expect("a use of the first view");
    assert!(Arc::ptr_eq(used.placed.as_ref().unwrap().guard().unwrap().as_arc(), guard.as_arc()), "the use names the texture of its own view");

    crate::frame::reap();
    let held = Arc::strong_count(guard.as_arc());
    assert!(held >= 2, "the use holds the evicted texture");
    let mut retain = vesuvite_gpu_abi::RecordingRetain::new();
    retain.retain(guard.as_arc());
    let flight = retain.flight_ref();
    retain.reset();
    assert_eq!(Arc::strong_count(guard.as_arc()), held + 1, "what is in flight holds it past the list's reset");
    drop(flight);
    drop(used);
    assert_eq!(Arc::strong_count(guard.as_arc()), held - 1, "and the use lets it go");
    drop(again);
    let _ = crate::resource::evict_placed(AT, AT + bytes);
}
