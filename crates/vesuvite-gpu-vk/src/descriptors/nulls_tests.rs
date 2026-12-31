use super::encode::{DescPayload, descriptor_payload};
use super::geometry::set0_descriptor_type;
use super::nulls::{NULL_WRITES_MAX, NullSources, NullTlas, null_tlas, null_view_writes_from};
use super::raw::ClassicChunk;
use super::*;

const TLAS_MODES: [NullTlas; 3] = [NullTlas::Absent, NullTlas::Accel, NullTlas::Buffer];
const SSBO_ALIGN: u64 = 64;

fn backed() -> NullSources {
    NullSources::Backed(NullResources {
        buffer_id: BufferId::from_parts(7, 1),
        buffer: vk::Buffer::from_raw(0xB0F),
        buffer_va: 0x1_0000,
        buffer_view: vk::BufferView::from_raw(0xB1E),
        image_id: ImageId::from_parts(8, 1),
        image_view: vk::ImageView::from_raw(0x1A6E),
    })
}

fn writes(sources: &NullSources, descbuf: bool, tlas: NullTlas) -> Vec<Set0Write> {
    let (w, len) = null_view_writes_from(sources, descbuf, 1 << 27, tlas, 3);
    w[..len].to_vec()
}

fn tlas_is_accel(tlas: NullTlas) -> bool {
    tlas != NullTlas::Buffer
}

fn expected_bindings(tlas: NullTlas) -> Vec<u32> {
    let mut b = vec![
        BIND_SAMPLED_IMAGE,
        BIND_STORAGE_IMAGE,
        BIND_STORAGE_BUFFER,
        BIND_UNIFORM_TEXEL,
        BIND_STORAGE_TEXEL,
    ];
    if tlas != NullTlas::Absent {
        b.push(BIND_TLAS);
    }
    b
}

fn assert_null_src(src: &Set0Src) {
    match *src {
        Set0Src::Image { view, image_id } => {
            assert_eq!(view, vk::ImageView::null());
            assert_eq!(image_id, None);
        }
        Set0Src::Buffer {
            buffer,
            offset,
            range,
            avail,
            addr,
        } => {
            assert_eq!(buffer, vk::Buffer::null());
            assert_eq!((offset, range, avail, addr), (0, vk::WHOLE_SIZE, 0, 0));
        }
        Set0Src::Texel { view, addr, range, .. } => {
            assert_eq!(view, vk::BufferView::null());
            assert_eq!((addr, range), (0, vk::WHOLE_SIZE));
        }
        Set0Src::Accel { handle, addr } => {
            assert_eq!(handle, vk::AccelerationStructureKHR::null());
            assert_eq!(addr, 0);
        }
        Set0Src::Sampler(_) => panic!("view null carries a sampler"),
    }
}

#[test]
fn null_view_writes_use_vk_null_handles_with_null_descriptor() {
    for descbuf in [false, true] {
        for tlas in TLAS_MODES {
            let w = writes(&NullSources::Descriptor, descbuf, tlas);
            let bindings: Vec<u32> = w.iter().map(|w| w.binding).collect();
            assert_eq!(bindings, expected_bindings(tlas), "descbuf={descbuf} tlas={tlas:?}");
            for write in &w {
                assert_eq!(write.elem, 3);
                assert_null_src(&write.src);
            }
        }
    }
}

#[test]
fn classic_null_writes_pass_vk_null_handles_for_every_binding_class() {
    for tlas in TLAS_MODES {
        let w = writes(&NullSources::Descriptor, false, tlas);
        let mut chunk = ClassicChunk::new();
        let (built, len) = chunk.build(vk::DescriptorSet::null(), &w);
        assert_eq!(len, w.len());
        for (vk_write, write) in built[..len].iter().zip(&w) {
            assert_eq!(vk_write.dst_binding, write.binding);
            assert_eq!(vk_write.dst_array_element, 3);
            assert_eq!(vk_write.descriptor_count, 1);
            let ty = vk_write.descriptor_type;
            let image = || unsafe { *vk_write.p_image_info };
            let buffer = || unsafe { *vk_write.p_buffer_info };
            let texel = || unsafe { *vk_write.p_texel_buffer_view };
            match write.binding {
                BIND_SAMPLED_IMAGE | BIND_STORAGE_IMAGE => {
                    let expect = if write.binding == BIND_SAMPLED_IMAGE {
                        vk::DescriptorType::SAMPLED_IMAGE
                    } else {
                        vk::DescriptorType::STORAGE_IMAGE
                    };
                    assert_eq!(ty, expect);
                    assert_eq!(image().image_view, vk::ImageView::null());
                }
                BIND_UNIFORM_TEXEL | BIND_STORAGE_TEXEL => {
                    let expect = if write.binding == BIND_UNIFORM_TEXEL {
                        vk::DescriptorType::UNIFORM_TEXEL_BUFFER
                    } else {
                        vk::DescriptorType::STORAGE_TEXEL_BUFFER
                    };
                    assert_eq!(ty, expect);
                    assert_eq!(texel(), vk::BufferView::null());
                }
                BIND_STORAGE_BUFFER => {
                    assert_eq!(ty, vk::DescriptorType::STORAGE_BUFFER);
                    let info = buffer();
                    assert_eq!(info.buffer, vk::Buffer::null());
                    assert_eq!((info.offset, info.range), (0, vk::WHOLE_SIZE), "VUID 02999");
                }
                BIND_TLAS if tlas == NullTlas::Buffer => {
                    assert_eq!(ty, vk::DescriptorType::STORAGE_BUFFER);
                    let info = buffer();
                    assert_eq!(info.buffer, vk::Buffer::null());
                    assert_eq!((info.offset, info.range), (0, vk::WHOLE_SIZE));
                }
                BIND_TLAS => {
                    assert_eq!(ty, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR);
                    let accel = unsafe {
                        &*(vk_write.p_next as *const vk::WriteDescriptorSetAccelerationStructureKHR)
                    };
                    assert_eq!(accel.acceleration_structure_count, 1);
                    assert_eq!(
                        unsafe { *accel.p_acceleration_structures },
                        vk::AccelerationStructureKHR::null()
                    );
                }
                b => panic!("unexpected null binding {b}"),
            }
        }
    }
}

#[test]
fn descbuf_null_writes_encode_null_descriptors_for_every_binding_class() {
    for tlas in TLAS_MODES {
        for write in writes(&NullSources::Descriptor, true, tlas) {
            let ty = set0_descriptor_type(write.binding, tlas_is_accel(tlas)).expect("set0 binding");
            let null_address = |a: vk::DescriptorAddressInfoEXT, format: vk::Format| {
                assert_eq!((a.address, a.range, a.format), (0, vk::WHOLE_SIZE, format), "VUID 08938");
            };
            match descriptor_payload(ty, &write.src, true, SSBO_ALIGN) {
                DescPayload::SampledImage(i) => {
                    assert_eq!(write.binding, BIND_SAMPLED_IMAGE);
                    assert_eq!(i.image_view, vk::ImageView::null());
                }
                DescPayload::StorageImage(i) => {
                    assert_eq!(write.binding, BIND_STORAGE_IMAGE);
                    assert_eq!(i.image_view, vk::ImageView::null());
                }
                DescPayload::StorageBuffer(a) => {
                    assert!(write.binding == BIND_STORAGE_BUFFER || write.binding == BIND_TLAS);
                    null_address(a, vk::Format::UNDEFINED);
                }
                DescPayload::UniformTexel(a) => {
                    assert_eq!(write.binding, BIND_UNIFORM_TEXEL);
                    null_address(a, vk::Format::R32_UINT);
                }
                DescPayload::StorageTexel(a) => {
                    assert_eq!(write.binding, BIND_STORAGE_TEXEL);
                    null_address(a, vk::Format::R32_UINT);
                }
                DescPayload::Accel(addr) => {
                    assert_eq!(write.binding, BIND_TLAS);
                    assert_eq!(addr, 0);
                }
                DescPayload::Sampler(_) => panic!("view null encoded as a sampler"),
            }
        }
    }
}

#[test]
fn backed_nulls_are_only_v1_without_null_descriptor() {
    let src = backed();
    for descbuf in [false, true] {
        let w = writes(&src, descbuf, NullTlas::Buffer);
        assert_eq!(w.iter().map(|w| w.binding).collect::<Vec<_>>(), expected_bindings(NullTlas::Buffer));
        for write in &w {
            match write.src {
                Set0Src::Image { view, .. } => assert_eq!(view, vk::ImageView::from_raw(0x1A6E)),
                Set0Src::Buffer { buffer, addr, range, .. } => {
                    assert_eq!((buffer, addr), (vk::Buffer::from_raw(0xB0F), 0x1_0000));
                    assert_eq!(range, NULL_BUFFER_SIZE);
                }
                Set0Src::Texel { view, addr, .. } => {
                    let expect = if descbuf { vk::BufferView::null() } else { vk::BufferView::from_raw(0xB1E) };
                    assert_eq!((view, addr), (expect, 0x1_0000));
                }
                ref other => panic!("unexpected backed null {other:?}"),
            }
        }
    }
}

/// A final set has slots of its own number: its structures are null where that number says so, whatever the other set has.
#[test]
fn the_null_of_a_structure_goes_by_the_slots_asked_for() {
    for (slots, slot, is) in [(1, 0, NullTlas::Accel), (0, 0, NullTlas::Absent), (4, 3, NullTlas::Accel), (4, 4, NullTlas::Absent)] {
        assert_eq!(null_tlas(true, true, slots, slot), is, "{slot} of {slots}");
    }
    let tlas = null_tlas(true, true, 1, 0);
    let (writes, len) = null_view_writes_from(&NullSources::Descriptor, true, u64::from(u32::MAX), tlas, 0);
    assert_eq!((len, writes[len - 1].binding), (NULL_WRITES_MAX, BIND_TLAS));
}
