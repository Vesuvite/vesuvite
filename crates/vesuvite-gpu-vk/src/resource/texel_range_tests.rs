use vesuvite_gpu_abi::{DxgiFormat, format_geometry};

use super::*;

/// The 4090's answer.
const NV: TexelStarts = TexelStarts {
    uniform: KindStart { bytes: 16, single_texel: true },
    storage: KindStart { bytes: 16, single_texel: true },
};

fn start(offset: u64, step: u64) -> Result<TexelRange, TexelRangeFault> {
    Err(TexelRangeFault::Start { offset, step })
}

#[test]
fn a_start_goes_by_the_texel_and_a_three_part_texel_by_one_part() {
    for (texel, step) in [(1, 1), (2, 2), (4, 4), (8, 8), (12, 4), (16, 16), (3, 1), (6, 2)] {
        assert_eq!(NV.step(texel), step, "texel of {texel}");
        assert_eq!(TexelStarts::coarse(16).step(texel), 16, "texel of {texel}, no single texel");
    }
    let fine = TexelStarts { uniform: KindStart { bytes: 4, single_texel: true }, storage: KindStart { bytes: 4, single_texel: true } };
    assert_eq!([1, 2, 4, 8, 12, 16].map(|t| fine.step(t)), [1, 2, 4, 4, 4, 4]);
}

#[test]
fn the_stricter_kind_of_view_counts() {
    let one_way = TexelStarts { uniform: NV.uniform, storage: KindStart { bytes: 64, single_texel: false } };
    let other_way = TexelStarts { uniform: one_way.storage, storage: one_way.uniform };
    assert_eq!((one_way.step(2), other_way.step(2)), (64, 64));
}

#[test]
fn the_drivers_answer_is_read_by_kind() {
    let props = ash::vk::PhysicalDeviceTexelBufferAlignmentProperties::default()
        .uniform_texel_buffer_offset_alignment_bytes(16)
        .uniform_texel_buffer_offset_single_texel_alignment(true)
        .storage_texel_buffer_offset_alignment_bytes(64);
    let got = TexelStarts::from_props(&props);
    assert_eq!(got.uniform, KindStart { bytes: 16, single_texel: true });
    assert_eq!(got.storage, KindStart { bytes: 64, single_texel: false });
}

#[test]
fn a_view_keeps_its_start_and_its_number_of_elements() {
    for texel in [1u64, 2, 4, 8, 12, 16] {
        let size = 50 * texel;
        for first in [0u64, 1, 3, 5, 7, 49] {
            for count in [1u64, 2, 5, 43] {
                let left = 50 - first;
                let at = texel_view_range(first * texel, count * texel, size, NV.step(texel), texel, 0).unwrap();
                assert_eq!((at.offset, at.range), (first * texel, count.min(left) * texel), "texel {texel}, {count} from {first}");
                let rest = texel_view_range(first * texel, vk::WHOLE_SIZE, size, NV.step(texel), texel, 0).unwrap();
                assert_eq!((rest.offset, rest.range), (first * texel, left * texel), "texel {texel}, all from {first}");
            }
        }
    }
    // The known case: R16_UINT, 2 bytes past a multiple of 16.
    let known = texel_view_range(0x1dd2, 64, 0x10000, NV.step(2), 2, 0);
    assert_eq!(known, Ok(TexelRange { offset: 0x1dd2, range: 64, left_out: 0 }));
    // A three-part texel may start between two whole ones.
    assert_eq!(texel_view_range(4, 24, 256, NV.step(12), 12, 0), Ok(TexelRange { offset: 4, range: 24, left_out: 0 }));
}

#[test]
fn a_cut_element_at_the_end_is_not_in_the_view() {
    let at = |offset, range, size, texel| texel_view_range(offset, range, size, NV.step(texel), texel, 0).map(|at| at.range);
    assert_eq!(at(4, 1000, 1002, 4), Ok(996));
    assert_eq!(at(4, vk::WHOLE_SIZE, 1002, 4), Ok(996));
    assert_eq!(at(0, 10, 1000, 4), Ok(8));
    let none = |offset, bytes, texel| Err(TexelRangeFault::NoElement { offset, bytes, texel });
    assert_eq!(at(0, 3, 1000, 4), none(0, 3, 4));
    assert_eq!(at(1000, vk::WHOLE_SIZE, 1002, 4), none(1000, 2, 4));
    assert_eq!(at(1004, 16, 1002, 4), none(1004, 0, 4));
}

#[test]
fn without_single_texel_only_the_coarse_starts_are_taken() {
    let step = TexelStarts::coarse(16).step(2);
    assert_eq!(texel_view_range(32, 8, 256, step, 2, 0), Ok(TexelRange { offset: 32, range: 8, left_out: 0 }));
    for offset in [2, 4, 8, 14, 18] {
        assert_eq!(texel_view_range(offset, 8, 256, step, 2, 0), start(offset, 16));
    }
}

#[test]
fn a_start_off_the_texel_is_a_fault_and_never_rounded() {
    for (texel, step) in [(2u64, 2u64), (4, 4), (8, 8), (12, 4), (16, 16)] {
        for off in 1..step {
            assert_eq!(texel_view_range(64 * step + off, 48, 1 << 16, NV.step(texel), texel, 0), start(64 * step + off, step));
        }
    }
    let text = TexelRangeFault::Start { offset: 3, step: 2 }.to_string();
    assert!(text.contains("byte 3") && text.contains("multiple of 2"), "{text}");
}

#[test]
fn elements_past_the_cards_limit_are_told() {
    let at = texel_view_range(2, vk::WHOLE_SIZE, 1 << 20, 2, 2, 100);
    assert_eq!(at, Ok(TexelRange { offset: 2, range: 200, left_out: (1 << 19) - 101 }));
}

#[test]
fn the_texel_sizes_agree_with_the_titles_element_sizes() {
    let depth = |f: vk::Format| vk_format_aspect(f) != vk::ImageAspectFlags::COLOR;
    let mut seen = 0;
    for raw in (1..=65).chain([67, 85, 86, 115, 116, 117, 189, 190]).chain(87..=93) {
        let format = dxgi_to_vk_format_with(DxgiFormat(raw), false, false);
        if depth(format) {
            continue;
        }
        seen += 1;
        let title = u64::from(format_geometry(DxgiFormat(raw)).texel_buffer_stride);
        assert_eq!(vk_format_texel_block_size(format), title, "DXGI format {raw}, {format:?}");
    }
    assert!(seen > 60, "{seen} formats compared");
}
