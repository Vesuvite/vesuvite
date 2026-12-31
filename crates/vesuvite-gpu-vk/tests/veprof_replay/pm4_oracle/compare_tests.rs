use super::super::super::executor::tests::plan;
use super::super::super::types::{BufferSlice, ObservableOutputSpec, ReplayDispatch, Set0SlotBinding, StageCombo, StageRole, TexelViewSpec};
use super::*;

const KEY: &str = "buffer/0";

fn buffer(words: &[u32]) -> TypedOutput {
    TypedOutput {
        key: KEY.into(),
        class: OutputClass::Buffer,
        format: vk::Format::UNDEFINED,
        aspect: vk::ImageAspectFlags::empty(),
        bytes: words.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

fn view(format: Option<vk::Format>, start: usize, end: usize) -> BufferView {
    BufferView { format, start, end }
}

/// Compares `lhs` with `rhs` as buffers both sides wrote whole.
fn compare(lhs: &[u32], rhs: &[u32], views: &[BufferView]) -> OutputComparison {
    let initial = BTreeMap::from([(KEY.to_owned(), vec![0xa5; 4 * lhs.len()])]);
    let views = BTreeMap::from([(KEY.to_owned(), views.to_vec())]);
    compare_readbacks(&[buffer(lhs)], &[buffer(rhs)], &initial, &views).outputs.remove(0)
}

fn kind(a: u32, b: u32) -> DivergentKind {
    match (classify_word(a, b), classify_word(b, a)) {
        (WordClass::Divergent(x), WordClass::Divergent(y)) if x == y => x,
        other => panic!("{a:#x} vs {b:#x}: {other:?}"),
    }
}

#[test]
fn words_accept_only_bounded_differences_between_plausible_floats() {
    let one = 1f32.to_bits();
    assert_eq!(classify_word(5, 5), WordClass::Exact);
    let f32_ulp = |ulp| WordClass::FloatPlausible { reading: FloatReading::F32, ulp };
    assert_eq!(classify_word(one, one + 1), f32_ulp(1));
    assert_eq!(classify_word(one, 1.0005f32.to_bits()), f32_ulp(u64::from(1.0005f32.to_bits() - one)));
    assert_eq!(kind(one, 1.01f32.to_bits()), DivergentKind::FloatDrift);
    assert_eq!(kind(one, (-1f32).to_bits()), DivergentKind::FloatDrift);
    assert_eq!(kind(1e-6f32.to_bits(), 3e-6f32.to_bits()), DivergentKind::AbsToleranceOnly);
    let half_step = WordClass::FloatPlausible { reading: FloatReading::F16Pair, ulp: 1 };
    assert_eq!(classify_word(0x3c00_3c00, 0x3c01_3c00), half_step);
    assert_eq!(kind(0x3c00_3c00, 0x4000_3c00), DivergentKind::FloatDrift);
}

#[test]
fn integers_and_special_float_bits_are_never_float_plausible() {
    for (a, b) in [
        (0, 1),
        (41, 42),
        (1000, 1001),
        (0x000f_ffff, 0x0010_0000),
        (u32::MAX, 0),
        (u32::MAX, 7),
        (1920 << 16 | 1080, 1920 << 16 | 1081),
        (0x0000_3c00, 0x0000_3c01),
        (0, f32::MIN_POSITIVE.to_bits()),
        (0, 1f32.to_bits()),
        (1, 2),
        (0x8000_0001, 0x8000_0002),
    ] {
        assert_eq!(kind(a, b), DivergentKind::Untyped, "{a:#x} vs {b:#x}");
    }
    let one = 1f32.to_bits();
    assert_eq!(kind(0, 0x8000_0000), DivergentKind::SignedZeroBits);
    assert_eq!(kind(f32::NAN.to_bits(), f32::NAN.to_bits() + 1), DivergentKind::NanBits);
    assert_eq!(kind(u32::MAX, u32::MAX - 1), DivergentKind::NanBits);
    assert_eq!(kind(one, f32::NAN.to_bits()), DivergentKind::NonFiniteVsFloat);
    assert_eq!(kind(one, f32::INFINITY.to_bits()), DivergentKind::NonFiniteVsFloat);
    assert_eq!(kind(f32::INFINITY.to_bits(), f32::NEG_INFINITY.to_bits()), DivergentKind::Untyped);
    assert_eq!(classify_word(f32::NAN.to_bits(), f32::NAN.to_bits()), WordClass::Exact);
}

#[test]
fn ragged_buffer_tail_is_divergent_and_counted() {
    let mut c = BufferWordClasses::default();
    c.add(8, &[0, 0, 0x80, 0x3f, 0, 0], &[1, 0, 0x80, 0x3f, 1, 0]);
    assert_eq!((c.exact, c.float_plausible, c.divergent), (0, 1, 1));
    assert_eq!(c.first_divergent, [WordDifference { byte_offset: 12, lhs: 0, rhs: 1 }]);
}

#[test]
fn a_typed_view_judges_its_texels_by_its_own_codec() {
    use vk::Format as F;
    let one = 1f32.to_bits();
    let agree = |format, a: u32, b: u32| compare(&[a], &[b], &[view(Some(format), 0, 4)]).agreement;
    // One float step apart: the heuristic would accept every one of these, whatever the captured format.
    assert_eq!(agree(F::R32_UINT, one, one + 1), Agreement::Divergent);
    assert_eq!(agree(F::R16G16_UINT, 0x3c00_3c00, 0x3c01_3c00), Agreement::Divergent);
    assert_eq!(agree(F::R32_SFLOAT, one, one + 1), Agreement::WithinTolerance);
    assert_eq!(agree(F::R16G16_SFLOAT, 0x3c00_3c00, 0x3c01_3c00), Agreement::WithinTolerance);
    assert_eq!(agree(F::R32_SFLOAT, one, 1.5f32.to_bits()), Agreement::Divergent);
    // One and two codes of a normalized channel, which read as unrelated integers.
    assert_eq!(agree(F::R8G8B8A8_UNORM, 0x40, 0x41), Agreement::WithinTolerance);
    assert_eq!(agree(F::R8G8B8A8_UNORM, 0x40, 0x42), Agreement::Divergent);

    let c = compare(&[one], &[one + 1], &[view(Some(F::R32_UINT), 0, 4)]);
    let b = c.buffer.as_ref().unwrap();
    assert_eq!((b.differing_typed_views[0].format.as_str(), b.untyped_words.float_plausible, b.unviewed_differences), ("R32_UINT", 0, 0));
    assert!(!compare(&[one], &[one + 1], &[view(Some(F::R32_SFLOAT), 0, 4)]).relies_on_float_plausible_words());
    assert!(compare(&[one], &[one + 1], &[view(None, 0, 4)]).relies_on_float_plausible_words());
}

#[test]
fn views_that_disagree_leave_the_strictest_reading_and_only_over_their_own_bytes() {
    use vk::Format as F;
    let one = 1f32.to_bits();
    let (a, b) = ([one, one], [one, one + 1]);
    let agree = |views: &[BufferView]| compare(&a, &b, views).agreement;
    let (untyped, float) = (view(None, 0, 8), view(Some(F::R32_SFLOAT), 0, 8));
    assert_eq!(agree(&[untyped, float]), Agreement::WithinTolerance);
    assert_eq!(agree(&[untyped, float, view(Some(F::R32_UINT), 4, 8)]), Agreement::Divergent);
    assert_eq!(agree(&[untyped, float, view(Some(F::R32_UINT), 0, 4)]), Agreement::WithinTolerance, "the integers are equal");
    // A drift only the absolute bound of the float codec accepts, which the heuristic does not.
    let (small, other) = ([1e-6f32.to_bits()], [3e-6f32.to_bits()]);
    assert_eq!(compare(&small, &other, &[view(Some(F::R32_SFLOAT), 0, 4)]).agreement, Agreement::WithinTolerance);
    assert_eq!(compare(&small, &other, &[view(Some(F::R32_SFLOAT), 0, 4), view(None, 0, 4)]).agreement, Agreement::Divergent);

    let c = compare(&a, &b, &[view(None, 0, 4)]);
    assert_eq!((c.agreement, c.buffer.unwrap().unviewed_differences), (Agreement::Divergent, 1), "no view covers the second word");
    assert_eq!(covered([view(None, 8, 12), view(None, 0, 4), view(None, 2, 8)].iter()), [(0, 12)]);
}

#[test]
fn output_views_carry_the_captured_formats_and_ranges() {
    let mut p = plan(StageCombo::Compute, ReplayDispatch::ComputeDirect { groups: [1; 3] }, Vec::new());
    let raw = |slot, buf_idx, at, len| Set0SlotBinding { slot, storage_buf_idx: Some(buf_idx), storage_buf_offset: at, storage_buf_len: len, ..Default::default() };
    let texel = TexelViewSpec { buf_idx: 0, vk_format_raw: vk::Format::R32_UINT.as_raw(), byte_offset: 16, byte_len: 8 };
    p.set0_slots = vec![raw(4, 0, 0, 16), Set0SlotBinding { uniform_texel_view: Some(texel), ..raw(5, 0, 16, 10) }, raw(6, 1, 0, 4)];
    let slice = BufferSlice { buf_idx: 0, byte_offset: 32, byte_len: 4 };
    p.guest.root_descs.insert((StageRole::Compute, vesuvite_perf_format::v1::BindingSourceKind::RootUav, 0), (slice, 0));
    p.shifts = vec![0; 8];
    p.observable_outputs = vec![ObservableOutputSpec { key: KEY.into(), kind: ObservableOutputKind::Buffer { buf_idx: 0 } }];
    let want = vec![view(None, 0, 16), view(None, 32, 36), view(Some(vk::Format::R32_UINT), 16, 24)];
    assert_eq!(output_views(&p), BTreeMap::from([(KEY.to_owned(), want)]));

    p.shifts[4] = 4;
    p.guest.root_descs.values_mut().for_each(|(_, shift)| *shift = 2);
    let want = vec![view(None, 4, 16), view(None, 34, 36), view(Some(vk::Format::R32_UINT), 16, 24)];
    assert_eq!(output_views(&p), BTreeMap::from([(KEY.to_owned(), want)]), "alignment padding belongs to no view");
}

#[test]
fn a_write_only_one_side_made_is_never_tolerated() {
    let small = 1e-6f32.to_bits();
    let image = |w: u32| TypedOutput { class: OutputClass::StorageImage, format: vk::Format::R32_SFLOAT, aspect: vk::ImageAspectFlags::COLOR, ..buffer(&[w]) };
    let compare = |initial: u32, lhs: u32, rhs: u32| {
        let initial = BTreeMap::from([(KEY.to_owned(), initial.to_le_bytes().to_vec())]);
        compare_readbacks(&[image(lhs)], &[image(rhs)], &initial, &BTreeMap::new()).outputs.remove(0)
    };
    let c = compare(0, small, 0);
    assert_eq!((c.agreement, c.one_sided_write), (Agreement::Divergent, Some(OneSidedWrite { written_by_lhs: true, within_tolerance: true })));
    assert!(c.strict.passed(), "the tiny difference alone passes");
    let c = compare(0, 0, 1f32.to_bits());
    assert_eq!(c.one_sided_write, Some(OneSidedWrite { written_by_lhs: false, within_tolerance: false }));
    assert_eq!((compare(7, small, 0).agreement, compare(7, small, 0).one_sided_write), (Agreement::WithinTolerance, None));
    assert_eq!((compare(0, 0, 0).agreement, compare(0, 0, 0).one_sided_write), (Agreement::Exact, None));
}
