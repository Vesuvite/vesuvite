use vesuvite_shader::gfx10::{Fields, Operand};

use super::asm::{self, int, op};
use super::buffer::{capture_words, finish, input, invalid, memory_kernel};
use super::inputs::COLUMN_BYTES;
use super::kernel_gen::{V_IN_OFF, V_TEST_RESULT_BASE, build_seed_vgpr_sentinel};
use super::types::*;

pub fn emit_ds_case(id: CaseId, witness: &Witness) -> Result<Case, Failure> {
    let (mut b, fields) = memory_kernel(id, witness)?;
    let Fields::Ds { dst, data, .. } = fields else {
        return Err(invalid(id, "expected DS instruction"));
    };
    let name = witness.key.name.as_str();
    let directed = id.variant == VariantId::Directed;
    let pair = name.starts_with("ds_read2") || name.starts_with("ds_write2");
    let result_words = match dst {
        Some(Operand::Vector { dwords, .. }) => dwords,
        _ => 0,
    };
    let initial = std::array::from_fn(|i| {
        let sign = if directed && i % 2 == 1 { 0 } else { 1 << 31 };
        sign | 0x1234_6700 | (i as u32 * 0x0001_0001)
    });
    let operand = std::array::from_fn(|i| {
        let lane = i as u32;
        match name {
            "ds_cmpst_rtn_b32" => initial[i] ^ u32::from(directed && i % 2 == 1),
            "ds_max_u32" => 0xef00_0000 | lane,
            "ds_min_u32" => 0x0810_0000 | lane,
            "ds_add_u32" | "ds_add_rtn_u32" if directed => u32::MAX - lane,
            _ => 0x40ac_1200 + lane * 0x0001_0001,
        }
    });
    b.set_lds_bytes(1024);
    input(&mut b, 8, initial);
    input(&mut b, 9, operand);
    if pair || data.len() == 2 {
        input(&mut b, 10, initial.map(|x| !x));
    }
    if pair {
        input(&mut b, 11, initial.map(|x| x.rotate_left(11)));
    }
    if name.ends_with("_d16_hi") && dst.is_some() {
        build_seed_vgpr_sentinel(&mut b, V_TEST_RESULT_BASE);
    }
    let addr = u32::from(V_IN_OFF);
    b.ds(op::DS_WRITE_B32, 0, addr, 8, 0);
    if pair {
        b.ds(op::DS_WRITE_B32, 0, addr, 11, COLUMN_BYTES);
    }
    b.wait_all().barrier();
    let target = match name {
        "ds_swizzle_b32" => {
            let ctrl = if directed {
                (31 << 10) | 31
            } else {
                0x8000 | asm::quad_ctrl([1, 0, 3, 2])
            };
            asm::ds(op::DS_SWIZZLE_B32, 32, 8, 0, ctrl)
        }
        "ds_bpermute_b32" | "ds_permute_b32" => {
            b.vop2(op::V_XOR_B32, 12, int(if directed { 60 } else { 4 }), addr);
            asm::ds(witness.opcode.into(), 32, 12, 8, 0)
        }
        _ => {
            let offset = if pair {
                let distance = if name.contains("st64") {
                    1
                } else {
                    COLUMN_BYTES / 4
                };
                if directed { distance } else { distance << 8 }
            } else if directed && (name.contains("_u16") || name.contains("_b16")) {
                2
            } else {
                0
            };
            asm::ds2(
                witness.opcode.into(),
                if dst.is_some() { 32 } else { 0 },
                addr,
                if data.is_empty() { 0 } else { 9 },
                if data.len() == 2 { 10 } else { 0 },
                offset,
            )
        }
    };
    b.mark_target_pc();
    b.emit_pair(target).wait_all().barrier();
    b.ds(op::DS_READ_B32, 36, addr, 0, 0);
    if pair {
        b.ds(op::DS_READ_B32, 37, addr, 0, COLUMN_BYTES);
    }
    b.wait_all();
    capture_words(&mut b, V_TEST_RESULT_BASE, result_words, "ds.result");
    for plane in 0..=u8::from(pair) {
        b.emit_store_extra(plane, 36 + plane).observe_extra(
            plane,
            &format!("lds.{plane}"),
            ValueKind::Bits32,
            PrecisionRule::ExactBits,
        );
    }
    finish(b, id, witness)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::tests::{cases, synthetic_witness};
    use crate::manifest::manifest;
    use vesuvite_shader::gfx10::Encoding;

    #[test]
    fn ds_round_trip_synchronizes_initialization_target_and_both_planes() {
        let mut count = 0;
        for entry in manifest()
            .entries()
            .iter()
            .filter(|e| e.key.encoding == CensusEncoding::Ds)
        {
            count += 1;
            let witness = synthetic_witness(entry, Encoding::Ds, |op| {
                asm::ds2(op, 32, 8, 9, 10, 0).to_vec()
            });
            for id in cases(entry.id) {
                let c = emit_ds_case(id, &witness).unwrap();
                assert!(c.launch.lds_bytes >= 1024);
                let at = c.target_pc / 4;
                let sync = [asm::sopp(op::S_WAITCNT, 0), asm::sopp(op::S_BARRIER, 0)];
                assert!(c.code[..at].windows(2).any(|s| s == sync));
                assert_eq!(c.code[at + 2..at + 4], sync);
                assert_eq!(
                    c.code[at + 4..at + 6],
                    asm::ds(op::DS_READ_B32, 36, 2, 0, 0)
                );
                let pair = entry.key.name.contains("read2") || entry.key.name.contains("write2");
                assert_eq!(
                    c.observations
                        .iter()
                        .filter(|o| o.id.starts_with("lds."))
                        .count(),
                    if pair { 128 } else { 64 }
                );
                if pair {
                    let scale = if entry.key.name.contains("st64") {
                        256
                    } else {
                        4
                    };
                    let mut offsets =
                        [c.code[at] & 255, (c.code[at] >> 8) & 255].map(|o| o * scale);
                    offsets.sort();
                    assert_eq!(offsets, [0, COLUMN_BYTES]);
                    assert_eq!(
                        c.code[at + 6..at + 8],
                        asm::ds(op::DS_READ_B32, 37, 2, 0, COLUMN_BYTES)
                    );
                }
            }
        }
        assert_eq!(count, 21);
    }
}
