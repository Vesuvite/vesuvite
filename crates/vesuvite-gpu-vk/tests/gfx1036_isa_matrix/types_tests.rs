use ash::vk;
use vesuvite_shader::gfx10::{self, Encoding, Fields, Instruction, Operand::Scalar};

use super::types::*;
use crate::{asm, manifest::manifest};

#[test]
fn transcendental_precision_is_an_exact_allowlist() {
    use PrecisionRule::*;
    for (ops, rule) in [
        (["rcp", "rsq"], TranscendentalRcpRsq1Ulp),
        (["log", "exp"], TranscendentalLogExp2Ulp),
        (["sin", "cos"], TranscendentalSinCos3Ulp),
    ] {
        for op in ops {
            for ty in ["f16", "f32"] {
                let name = format!("v_{op}_{ty}");
                assert_eq!(PrecisionRule::for_transcendental(&name), rule);
            }
        }
    }
    for name in ["v_rcp_iflag_f32", "v_sqrt_f32"] {
        assert_eq!(PrecisionRule::for_transcendental(name), TranscendentalRcpRsq1Ulp, "{name}");
    }
    for name in [
        "v_sqrt_f16",
        "v_rcp_f32_extra",
        "v_sin_f64",
    ] {
        assert_eq!(PrecisionRule::for_transcendental(name), ExactBits, "{name}");
    }
}

fn decode(words: &[u32], encoding: Encoding, opcode: u16, name: &str) -> Instruction {
    let bytes: Vec<_> = words
        .iter()
        .copied()
        .chain([asm::sopp(asm::op::S_ENDPGM, 0)])
        .flat_map(u32::to_le_bytes)
        .collect();
    let mut decoded = gfx10::decode(&bytes).unwrap().into_iter();
    let inst = decoded.next().unwrap();
    assert_eq!(inst.words, words);
    assert_eq!(inst.encoding, encoding);
    assert_eq!(inst.opcode, opcode);
    assert_eq!(inst.name(), Some(name));
    assert_eq!(decoded.next().unwrap().name(), Some("s_endpgm"));
    assert!(decoded.next().is_none());
    inst
}

#[test]
fn frozen_memory_load_uses_the_pointer_table_descriptor() {
    let v = frozen_vectors().memory;
    assert_eq!(manifest().by_key(&v.key).unwrap().route, Route::Compute);
    assert_eq!(
        (v.table_slot, v.heap_entry, v.heap_slot),
        (RootSlot(3), HeapEntry(32), HeapSlot(1))
    );
    let load = decode(&v.descriptor_load, Encoding::Smem, 0x02, "s_load_dwordx4");
    let descriptor = Scalar {
        code: 24,
        dwords: 4,
    };
    assert!(matches!(load.fields(true), Fields::Smem {
        base: Scalar { code: 8, dwords: 2 }, data: Some(data), offset: 0, ..
    } if data == descriptor));
    let tested = decode(&v.tested, Encoding::Mubuf, 0x0c, &v.key.name);
    assert!(matches!(tested.fields(true), Fields::Buffer {
        rsrc, offen: true, idxen: false, offset: 0, ..
    } if rsrc == descriptor));
    for (i, word) in v.input.into_iter().enumerate() {
        assert_eq!(word, 0x9876_0000 + i as u32);
    }
}

#[test]
fn frozen_sampler_matches_bilinear_texels() {
    let v = frozen_vectors().sampler;
    assert_eq!(manifest().by_key(&v.key).unwrap().route, Route::Compute);
    let tested = decode(&v.tested, Encoding::Mimg, 0x24, &v.key.name);
    assert!(matches!(
        tested.fields(true),
        Fields::Image {
            dim: 1,
            dmask: 1,
            sampler: Some(Scalar {
                code: 32,
                dwords: 4
            }),
            ..
        }
    ));
    assert_eq!(v.sampler, [0x92, 0x0020_0000, 0x0450_0000, 0]);
    for (fx, fy) in [(0.0, 0.0), (0.25, 0.75), (0.5, 0.5), (1.0, 1.0)] {
        let [u, w] = v.uv(fx, fy);
        assert_eq!([u * 16.0 - 4.5, w * 16.0 - 5.5], [fx, fy]);
        let row = |y: usize| v.texels[y * 16 + 4] * (1.0 - fx) + v.texels[y * 16 + 5] * fx;
        assert_eq!(v.expected(fx, fy), row(5) * (1.0 - fy) + row(6) * fy);
    }
}

#[test]
fn frozen_cmpx_selects_even_lanes_for_both_waves() {
    let v = frozen_vectors().exec;
    assert_eq!(manifest().by_key(&v.key).unwrap().route, Route::Compute);
    let tested = decode(&v.tested, Encoding::Vopc, 0xd2, &v.key.name);
    for wave in [Wave::W32, Wave::W64] {
        let Fields::Valu(valu) = tested.fields(wave == Wave::W64) else {
            panic!()
        };
        assert_eq!(
            valu.dst,
            Some(Scalar {
                code: 126,
                dwords: (wave.lanes() / 32) as u8
            })
        );
        let mut mask = 0u64;
        for i in 0..wave.lanes() as usize {
            if v.lhs[i] == v.rhs[i] {
                mask |= 1 << i;
            }
        }
        assert_eq!(mask, v.expected_exec(wave));
    }
    assert_eq!(v.expected_exec(Wave::W32), 0x5555_5555);
    assert_eq!(v.expected_exec(Wave::W64), 0x5555_5555_5555_5555);
    assert_eq!(v.inactive_destination, POISON_SENTINEL);
}

#[test]
fn frozen_vertex_fetch_uses_the_fssm_pair_and_float4_binding() {
    let v = frozen_vectors().fetch;
    assert_eq!(
        manifest().by_key(&v.key).unwrap().route,
        Route::Graphics(HwStage::Vs)
    );
    let tested = decode(&v.tested, Encoding::Sop1, 0x21, &v.key.name);
    let Fields::Sop { src, dst, .. } = tested.fields(true) else {
        panic!()
    };
    assert_eq!(v.fetch_sgpr, 4);
    let pair = Scalar {
        code: v.fetch_sgpr,
        dwords: 2,
    };
    assert_eq!(src, [pair]);
    assert_eq!(dst, Some(pair));
    assert_eq!(v.binding.stride as usize, size_of_val(&v.triangle[0]));
    assert_eq!(v.attribute.binding, v.binding.binding);
    assert_eq!(v.attribute.format, vk::Format::R32G32B32A32_SFLOAT);
}
