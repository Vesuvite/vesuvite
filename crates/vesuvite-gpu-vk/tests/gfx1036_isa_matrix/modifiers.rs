use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

use vesuvite_shader::gfx10::{Cache, Dpp, Encoding, Fields, Instruction, NULL};

use super::types::{CellKey, CensusEncoding, Failure, FailurePhase, Representative, Wave, Witness};

const VOP3B_NAMES: [&str; 10] = [
    "v_add_co_u32",
    "v_sub_co_u32",
    "v_subrev_co_u32",
    "v_add_co_ci_u32",
    "v_sub_co_ci_u32",
    "v_subrev_co_ci_u32",
    "v_div_scale_f32",
    "v_div_scale_f64",
    "v_mad_u64_u32",
    "v_mad_i64_i32",
];

const MIMG_W0_MOD_MASK: u32 = (0x3 << 1)
    | (0x7 << 3)
    | (1 << 7)
    | (0xf << 8)
    | (1 << 12)
    | (1 << 13)
    | (0x7 << 15)
    | (1 << 25);
const MIMG_W1_MOD_MASK: u32 = (1 << 30) | (1 << 31);
const BUF_W0_MOD_MASK: u32 = (1 << 12) | (1 << 13) | (1 << 14) | (1 << 15) | (1 << 16);
const BUF_W1_MOD_MASK: u32 = (1 << 22) | (1 << 23);
const FLAT_W0_MOD_MASK: u32 = (1 << 12) | (1 << 16) | (1 << 17);

const MIMG_TEXT_FLAGS: [&str; 9] = [
    "a16", "d16", "unorm", "tfe", "lwe", "glc", "slc", "dlc", "r128",
];
const BUF_TEXT_FLAGS: [&str; 7] = ["offen", "idxen", "glc", "slc", "dlc", "lds", "tfe"];
const FLAT_TEXT_FLAGS: [&str; 4] = ["glc", "slc", "dlc", "off"];

#[derive(Default)]
struct TextMemo {
    mimg: HashMap<(u32, u32), Vec<String>>,
    buf: HashMap<(Encoding, bool, u32, u32), Vec<String>>,
    flat: HashMap<(Encoding, u32, bool), Vec<String>>,
}

thread_local! {
    static TEXT_MEMO: RefCell<TextMemo> = RefCell::new(TextMemo::default());
}

pub const fn census_encoding(enc: Encoding) -> CensusEncoding {
    match enc {
        Encoding::Sop2 => CensusEncoding::Sop2,
        Encoding::Sopk => CensusEncoding::Sopk,
        Encoding::Sop1 => CensusEncoding::Sop1,
        Encoding::Sopc => CensusEncoding::Sopc,
        Encoding::Sopp => CensusEncoding::Sopp,
        Encoding::Smem => CensusEncoding::Smem,
        Encoding::Vop2 => CensusEncoding::Vop2,
        Encoding::Vop1 => CensusEncoding::Vop1,
        Encoding::Vopc => CensusEncoding::Vopc,
        Encoding::Vop3 => CensusEncoding::Vop3,
        Encoding::Vop3p => CensusEncoding::Vop3p,
        Encoding::Vintrp => CensusEncoding::Vintrp,
        Encoding::Ds => CensusEncoding::Ds,
        Encoding::Mubuf => CensusEncoding::Mubuf,
        Encoding::Mtbuf => CensusEncoding::Mtbuf,
        Encoding::Mimg => CensusEncoding::Mimg,
        Encoding::Exp => CensusEncoding::Exp,
        Encoding::Flat | Encoding::Global | Encoding::Scratch => CensusEncoding::Flat,
    }
}

pub fn modifier_tokens(inst: &Instruction) -> Vec<String> {
    let w0 = inst.words.first().copied().unwrap_or(0);
    let w1 = inst.words.get(1).copied().unwrap_or(0);
    let enc = census_encoding(inst.encoding);
    let mut tokens = Vec::new();
    match enc {
        CensusEncoding::Vop1 | CensusEncoding::Vop2 | CensusEncoding::Vopc => {
            let s0 = w0 & 0x1ff;
            if s0 == 0xf9 {
                tokens.push("sdwa".to_owned());
                if enc != CensusEncoding::Vopc {
                    if (w1 >> 13) & 1 != 0 {
                        tokens.push("clamp".to_owned());
                    }
                    if (w1 >> 14) & 3 != 0 {
                        tokens.push("omod".to_owned());
                    }
                    if (w1 >> 8) & 7 != 6 {
                        tokens.push("dst_sel".to_owned());
                    }
                }
                if (w1 >> 16) & 7 != 6 {
                    tokens.push("src0_sel".to_owned());
                }
                if (w1 >> 24) & 7 != 6 {
                    tokens.push("src1_sel".to_owned());
                }
                if ((w1 >> 20) & 3) != 0 || ((w1 >> 28) & 3) != 0 {
                    tokens.push("absneg".to_owned());
                }
                if ((w1 >> 19) & 1) != 0 || ((w1 >> 27) & 1) != 0 {
                    tokens.push("sext".to_owned());
                }
            } else if s0 == 0xfa {
                let ctrl = (w1 >> 8) & 0x1ff;
                let kind = match ctrl {
                    0x000..=0x0ff => "dpp16:quad_perm".to_owned(),
                    0x100..=0x10f => "dpp16:row_shl".to_owned(),
                    0x110..=0x11f => "dpp16:row_shr".to_owned(),
                    0x120..=0x12f => "dpp16:row_ror".to_owned(),
                    0x140 => "dpp16:row_mirror".to_owned(),
                    0x141 => "dpp16:row_half_mirror".to_owned(),
                    0x150..=0x15f => "dpp16:row_share".to_owned(),
                    0x160..=0x16f => "dpp16:row_xmask".to_owned(),
                    _ => format!("dpp16:dpp_{ctrl:x}"),
                };
                tokens.push(kind);
                if ((w1 >> 28) & 0xf) != 0xf || ((w1 >> 24) & 0xf) != 0xf {
                    tokens.push("dpp_rowbank_mask".to_owned());
                }
                if (w1 >> 19) & 1 != 0 {
                    tokens.push("bound_ctrl".to_owned());
                }
                if (w1 >> 18) & 1 != 0 {
                    tokens.push("fi".to_owned());
                }
                if (w1 >> 20) & 0xf != 0 {
                    tokens.push("absneg".to_owned());
                }
            } else if s0 == 0xe9 || s0 == 0xea {
                tokens.push("dpp8".to_owned());
            } else if s0 == 0xff
                || (enc == CensusEncoding::Vop2
                    && matches!((w0 >> 25) & 0x3f, 0x2c | 0x2d | 0x37 | 0x38))
            {
                tokens.push("lit".to_owned());
            }
        }
        CensusEncoding::Vop3 => {
            let name = inst.name().unwrap_or("");
            if !VOP3B_NAMES.contains(&name) {
                if (w0 >> 8) & 7 != 0 {
                    tokens.push("abs".to_owned());
                }
                if (w0 >> 11) & 0xf != 0 {
                    tokens.push("opsel".to_owned());
                }
            }
            if (w0 >> 15) & 1 != 0 {
                tokens.push("clamp".to_owned());
            }
            match (w1 >> 27) & 3 {
                1 => tokens.push("omodx2".to_owned()),
                2 => tokens.push("omodx4".to_owned()),
                3 => tokens.push("omodd2".to_owned()),
                _ => {}
            }
            if (w1 >> 29) & 7 != 0 {
                tokens.push("neg".to_owned());
            }
            if (w1 & 0x1ff) == 0xff || ((w1 >> 9) & 0x1ff) == 0xff || ((w1 >> 18) & 0x1ff) == 0xff {
                tokens.push("lit".to_owned());
            }
        }
        CensusEncoding::Vop3p => {
            if (w0 >> 8) & 7 != 0 {
                tokens.push("neg_hi".to_owned());
            }
            if (w0 >> 11) & 7 != 0 {
                tokens.push("opsel".to_owned());
            }
            if (w0 >> 14) & 1 == 0 || ((w1 >> 27) & 3) != 3 {
                tokens.push("opsel_hi_nondefault".to_owned());
            }
            if (w0 >> 15) & 1 != 0 {
                tokens.push("clamp".to_owned());
            }
            if (w1 >> 29) & 7 != 0 {
                tokens.push("neg_lo".to_owned());
            }
        }
        CensusEncoding::Mimg => {
            return memoized_mimg_tokens(inst, w0, w1);
        }
        CensusEncoding::Mubuf | CensusEncoding::Mtbuf => {
            return memoized_buffer_tokens(inst, w0, w1);
        }
        CensusEncoding::Exp => {
            let target = (w0 >> 4) & 0x3f;
            let kind = match target {
                0..=7 => "mrt".to_owned(),
                8 => "mrtz".to_owned(),
                9 => "null".to_owned(),
                12..=16 => "pos".to_owned(),
                20 => "prim".to_owned(),
                32..=63 => "param".to_owned(),
                n => format!("t{n}"),
            };
            tokens.push(kind);
            if (w0 >> 10) & 1 != 0 {
                tokens.push("compr".to_owned());
            }
            if (w0 >> 11) & 1 != 0 {
                tokens.push("done".to_owned());
            }
            if (w0 >> 12) & 1 != 0 {
                tokens.push("vm".to_owned());
            }
        }
        CensusEncoding::Flat => {
            return memoized_flat_tokens(inst, w0, w1);
        }
        CensusEncoding::Sop1 => {
            if (w0 & 0xff) == 0xff {
                tokens.push("lit".to_owned());
            }
        }
        CensusEncoding::Sop2 | CensusEncoding::Sopc => {
            if (w0 & 0xff) == 0xff || ((w0 >> 8) & 0xff) == 0xff {
                tokens.push("lit".to_owned());
            }
        }
        CensusEncoding::Sopk
        | CensusEncoding::Sopp
        | CensusEncoding::Ds
        | CensusEncoding::Smem
        | CensusEncoding::Vintrp => {}
    }
    tokens.sort();
    tokens
}

pub(super) fn modifier_signature(inst: &Instruction) -> u64 {
    let w0 = inst.words.first().copied().unwrap_or(0);
    let w1 = inst.words.get(1).copied().unwrap_or(0);
    let enc = census_encoding(inst.encoding);
    match enc {
        CensusEncoding::Vop1 | CensusEncoding::Vop2 | CensusEncoding::Vopc => {
            let s0 = w0 & 0x1ff;
            if s0 == 0xf9 {
                let mut bits = 1u64 << 60;
                if enc != CensusEncoding::Vopc {
                    bits |= u64::from(((w1 >> 13) & 1) != 0);
                    bits |= u64::from(((w1 >> 14) & 3) != 0) << 1;
                    bits |= u64::from(((w1 >> 8) & 7) != 6) << 2;
                }
                bits |= u64::from(((w1 >> 16) & 7) != 6) << 3;
                bits |= u64::from(((w1 >> 24) & 7) != 6) << 4;
                bits |= u64::from((((w1 >> 20) & 3) != 0) || (((w1 >> 28) & 3) != 0)) << 5;
                bits |= u64::from((((w1 >> 19) & 1) != 0) || (((w1 >> 27) & 1) != 0)) << 6;
                bits
            } else if s0 == 0xfa {
                let ctrl = u64::from((w1 >> 8) & 0x1ff);
                let rowbank = u64::from((((w1 >> 28) & 0xf) != 0xf) || (((w1 >> 24) & 0xf) != 0xf));
                let bound = u64::from(((w1 >> 19) & 1) != 0);
                let fi = u64::from(((w1 >> 18) & 1) != 0);
                let absneg = u64::from(((w1 >> 20) & 0xf) != 0);
                (2u64 << 60) | ctrl | (rowbank << 9) | (bound << 10) | (fi << 11) | (absneg << 12)
            } else if s0 == 0xe9 || s0 == 0xea {
                3u64 << 60
            } else if s0 == 0xff
                || (enc == CensusEncoding::Vop2
                    && matches!((w0 >> 25) & 0x3f, 0x2c | 0x2d | 0x37 | 0x38))
            {
                4u64 << 60
            } else {
                0
            }
        }
        CensusEncoding::Vop3 => {
            let name = inst.name().unwrap_or("");
            let vop3b = VOP3B_NAMES.contains(&name);
            let mut bits = 0u64;
            if !vop3b {
                bits |= u64::from(((w0 >> 8) & 7) != 0);
                bits |= u64::from(((w0 >> 11) & 0xf) != 0) << 1;
            }
            bits |= u64::from(((w0 >> 15) & 1) != 0) << 2;
            bits |= u64::from((w1 >> 27) & 3) << 3;
            bits |= u64::from(((w1 >> 29) & 7) != 0) << 5;
            let lit =
                (w1 & 0x1ff) == 0xff || ((w1 >> 9) & 0x1ff) == 0xff || ((w1 >> 18) & 0x1ff) == 0xff;
            bits | (u64::from(lit) << 6)
        }
        CensusEncoding::Vop3p => {
            let mut bits = 0u64;
            bits |= u64::from(((w0 >> 8) & 7) != 0);
            bits |= u64::from(((w0 >> 11) & 7) != 0) << 1;
            bits |= u64::from(((w0 >> 14) & 1) == 0 || ((w1 >> 27) & 3) != 3) << 2;
            bits |= u64::from(((w0 >> 15) & 1) != 0) << 3;
            bits | (u64::from(((w1 >> 29) & 7) != 0) << 4)
        }
        CensusEncoding::Mimg => {
            u64::from(w0 & MIMG_W0_MOD_MASK) | (u64::from(w1 & MIMG_W1_MOD_MASK) << 32)
        }
        CensusEncoding::Mubuf | CensusEncoding::Mtbuf => {
            let is_inv = u64::from(inst.name().is_some_and(|name| name.ends_with("_inv")));
            u64::from(w0 & BUF_W0_MOD_MASK)
                | (u64::from(w1 & BUF_W1_MOD_MASK) << 32)
                | (is_inv << 63)
        }
        CensusEncoding::Exp => u64::from((w0 >> 4) & 0x1ff),
        CensusEncoding::Flat => {
            let seg = match inst.encoding {
                Encoding::Flat => 0u64,
                Encoding::Global => 1u64,
                Encoding::Scratch => 2u64,
                _ => 3u64,
            };
            let saddr_null = u64::from(((w1 >> 16) & 0x7f) == u32::from(NULL));
            u64::from(w0 & FLAT_W0_MOD_MASK) | (saddr_null << 32) | (seg << 33)
        }
        CensusEncoding::Sop1 => u64::from((w0 & 0xff) == 0xff),
        CensusEncoding::Sop2 | CensusEncoding::Sopc => {
            u64::from((w0 & 0xff) == 0xff || ((w0 >> 8) & 0xff) == 0xff)
        }
        CensusEncoding::Sopk
        | CensusEncoding::Sopp
        | CensusEncoding::Ds
        | CensusEncoding::Smem
        | CensusEncoding::Vintrp => 0,
    }
}

pub fn cell_key_for_inst(inst: &Instruction) -> Result<CellKey, Failure> {
    let Some(name) = inst.name().filter(|name| !name.is_empty()) else {
        return Err(Failure {
            phase: FailurePhase::Extract,
            target: None,
            case: None,
            detail: format!(
                "unknown or unnamed instruction {:?} opcode {:#x} at pc {:#x}",
                inst.encoding, inst.opcode, inst.offset
            ),
            is_gpu_fault: false,
        });
    };
    Ok(CellKey {
        encoding: census_encoding(inst.encoding),
        name: name.to_owned(),
        modifiers: modifier_tokens(inst),
    })
}

pub fn build_representative(witness: &Witness, gen_words: &[u32]) -> Representative {
    let w0 = witness.words.first().copied().unwrap_or(0);
    let inst = Instruction {
        offset: witness.offset,
        encoding: raw_encoding(witness.key.encoding, w0),
        opcode: witness.opcode,
        words: witness.words.clone(),
    };
    let name = inst.name().unwrap_or(witness.key.name.as_str());
    let fields = inst.fields(witness.wave == Wave::W64);
    let mut sources = Vec::new();
    let mut destinations = Vec::new();
    let mut modifier_values = BTreeMap::new();
    match fields {
        Fields::Sop { dst, src, imm } => {
            destinations.extend(dst);
            sources.extend(src);
            if let Some(imm) = imm {
                modifier_values.insert("imm".to_owned(), u32::from(imm));
            }
        }
        Fields::Sopp { imm } => {
            modifier_values.insert("imm".to_owned(), u32::from(imm));
        }
        Fields::Smem {
            data,
            base,
            offset,
            soffset,
            cache,
        } => {
            sources.push(base);
            sources.push(soffset);
            if let Some(data) = data {
                if name.contains("_store_") {
                    sources.push(data);
                } else if name.contains("_atomic_") {
                    sources.push(data);
                    if cache.glc {
                        destinations.push(data);
                    }
                } else {
                    destinations.push(data);
                }
            }
            if offset != 0 {
                modifier_values.insert("offset".to_owned(), offset as u32);
            }
            insert_cache(&mut modifier_values, cache);
        }
        Fields::Valu(valu) => {
            destinations.extend(valu.dst);
            destinations.extend(valu.carry);
            sources.extend(valu.src);
            if valu.abs != 0 {
                modifier_values.insert("abs".to_owned(), u32::from(valu.abs));
            }
            if valu.neg != 0 {
                modifier_values.insert("neg".to_owned(), u32::from(valu.neg));
            }
            if valu.neg_hi != 0 {
                modifier_values.insert("neg_hi".to_owned(), u32::from(valu.neg_hi));
            }
            if valu.opsel != 0 {
                modifier_values.insert("opsel".to_owned(), u32::from(valu.opsel));
            }
            if inst.encoding == Encoding::Vop3p {
                modifier_values.insert("opsel_hi".to_owned(), u32::from(valu.opsel_hi));
            }
            if valu.clamp {
                modifier_values.insert("clamp".to_owned(), 1);
            }
            if valu.omod != 0 {
                modifier_values.insert("omod".to_owned(), u32::from(valu.omod));
            }
            if let Some(sdwa) = valu.sdwa {
                modifier_values.insert("sdwa_dst_sel".to_owned(), u32::from(sdwa.dst_sel));
                modifier_values.insert("sdwa_dst_unused".to_owned(), u32::from(sdwa.dst_unused));
                modifier_values.insert("sdwa_src0_sel".to_owned(), u32::from(sdwa.src_sel[0]));
                modifier_values.insert("sdwa_src1_sel".to_owned(), u32::from(sdwa.src_sel[1]));
                modifier_values.insert("sdwa_sext".to_owned(), u32::from(sdwa.sext));
            }
            match valu.dpp {
                Some(Dpp::Row {
                    ctrl,
                    row_mask,
                    bank_mask,
                    bound_ctrl,
                    fi,
                }) => {
                    modifier_values.insert("dpp_ctrl".to_owned(), u32::from(ctrl));
                    modifier_values.insert("dpp_row_mask".to_owned(), u32::from(row_mask));
                    modifier_values.insert("dpp_bank_mask".to_owned(), u32::from(bank_mask));
                    modifier_values.insert("dpp_bound_ctrl".to_owned(), u32::from(bound_ctrl));
                    modifier_values.insert("dpp_fi".to_owned(), u32::from(fi));
                }
                Some(Dpp::Lanes { sel, fi }) => {
                    modifier_values.insert("dpp8_sel".to_owned(), sel);
                    modifier_values.insert("dpp8_fi".to_owned(), u32::from(fi));
                }
                None => {}
            }
        }
        Fields::Vintrp { dst, src, attr } => {
            destinations.push(dst);
            sources.push(src);
            sources.push(attr);
        }
        Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            gds,
        } => {
            destinations.extend(dst);
            sources.extend(addr);
            sources.extend(data);
            if offset0 != 0 {
                modifier_values.insert("offset0".to_owned(), u32::from(offset0));
            }
            if offset1 != 0 {
                modifier_values.insert("offset1".to_owned(), u32::from(offset1));
            }
            if gds {
                modifier_values.insert("gds".to_owned(), 1);
            }
        }
        Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            offset,
            offen,
            idxen,
            format,
            lds,
            tfe,
            cache,
        } => {
            sources.push(addr);
            sources.push(rsrc);
            sources.push(soffset);
            if let Some(data) = data {
                if name.contains("_store_") {
                    sources.push(data);
                } else if name.contains("_atomic_") {
                    sources.push(data);
                    if cache.glc {
                        destinations.push(data);
                    }
                } else if !lds {
                    destinations.push(data);
                }
            }
            if offset != 0 {
                modifier_values.insert("offset".to_owned(), u32::from(offset));
            }
            if offen {
                modifier_values.insert("offen".to_owned(), 1);
            }
            if idxen {
                modifier_values.insert("idxen".to_owned(), 1);
            }
            if let Some(format) = format {
                modifier_values.insert("format".to_owned(), u32::from(format));
            }
            if lds {
                modifier_values.insert("lds".to_owned(), 1);
            }
            if tfe {
                modifier_values.insert("tfe".to_owned(), 1);
            }
            insert_cache(&mut modifier_values, cache);
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            dmask,
            dim,
            unorm,
            r128,
            a16,
            d16,
            tfe,
            lwe,
            cache,
        } => {
            sources.extend(addr);
            sources.push(rsrc);
            sources.extend(sampler);
            if name.starts_with("image_store") {
                sources.push(data);
            } else if name.starts_with("image_atomic") {
                sources.push(data);
                if cache.glc {
                    destinations.push(data);
                }
            } else {
                destinations.push(data);
            }
            modifier_values.insert("dmask".to_owned(), u32::from(dmask));
            modifier_values.insert("dim".to_owned(), u32::from(dim));
            let nsa = (w0 >> 1) & 3;
            if nsa != 0 {
                modifier_values.insert("nsa".to_owned(), nsa);
            }
            if unorm {
                modifier_values.insert("unorm".to_owned(), 1);
            }
            if r128 {
                modifier_values.insert("r128".to_owned(), 1);
            }
            if a16 {
                modifier_values.insert("a16".to_owned(), 1);
            }
            if d16 {
                modifier_values.insert("d16".to_owned(), 1);
            }
            if tfe {
                modifier_values.insert("tfe".to_owned(), 1);
            }
            if lwe {
                modifier_values.insert("lwe".to_owned(), 1);
            }
            insert_cache(&mut modifier_values, cache);
        }
        Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            offset,
            lds,
            cache,
        } => {
            destinations.extend(dst);
            sources.extend(addr);
            sources.extend(data);
            sources.extend(saddr);
            if offset != 0 {
                modifier_values.insert("offset".to_owned(), i32::from(offset) as u32);
            }
            if lds {
                modifier_values.insert("lds".to_owned(), 1);
            }
            insert_cache(&mut modifier_values, cache);
        }
        Fields::Exp {
            target,
            src,
            compr,
            done,
            vm,
        } => {
            sources.extend(src.into_iter().flatten());
            modifier_values.insert("target".to_owned(), u32::from(target));
            modifier_values.insert("en".to_owned(), w0 & 0xf);
            if compr {
                modifier_values.insert("compr".to_owned(), 1);
            }
            if done {
                modifier_values.insert("done".to_owned(), 1);
            }
            if vm {
                modifier_values.insert("vm".to_owned(), 1);
            }
        }
    }
    Representative {
        witness_hash: witness.hash,
        witness_pc: witness.offset,
        opcode: witness.opcode,
        sources,
        destinations,
        modifier_values,
        generated_words_digest: words_blake3(gen_words),
    }
}

fn memoized_mimg_tokens(inst: &Instruction, w0: u32, w1: u32) -> Vec<String> {
    let cache_key = (w0 & MIMG_W0_MOD_MASK, w1 & MIMG_W1_MOD_MASK);
    TEXT_MEMO.with(|cell| {
        let mut memo = cell.borrow_mut();
        if let Some(cached) = memo.mimg.get(&cache_key) {
            return cached.clone();
        }
        let text = inst.text(false);
        let rest = operand_text(&text);
        let mut tokens = Vec::new();
        if let Some(dim_token) = rest
            .split_once("dim:")
            .and_then(|(_, after)| after.split_whitespace().next())
        {
            let dim = dim_token.strip_prefix("SQ_RSRC_IMG_").unwrap_or(dim_token);
            tokens.push(dim.to_owned());
        }
        if (w0 >> 1) & 3 != 0 {
            tokens.push("nsa".to_owned());
        }
        for flag in MIMG_TEXT_FLAGS {
            if has_word_token(rest, flag) {
                tokens.push(flag.to_owned());
            }
        }
        tokens.push(format!("dmask{:x}", (w0 >> 8) & 0xf));
        tokens.sort();
        memo.mimg.insert(cache_key, tokens.clone());
        tokens
    })
}

fn memoized_buffer_tokens(inst: &Instruction, w0: u32, w1: u32) -> Vec<String> {
    let is_inv = inst.name().is_some_and(|name| name.ends_with("_inv"));
    let cache_key = (
        inst.encoding,
        is_inv,
        w0 & BUF_W0_MOD_MASK,
        w1 & BUF_W1_MOD_MASK,
    );
    TEXT_MEMO.with(|cell| {
        let mut memo = cell.borrow_mut();
        if let Some(cached) = memo.buf.get(&cache_key) {
            return cached.clone();
        }
        let text = inst.text(false);
        let rest = operand_text(&text);
        let mut tokens = Vec::new();
        for flag in BUF_TEXT_FLAGS {
            if has_word_token(rest, flag) {
                tokens.push(flag.to_owned());
            }
        }
        if rest.contains("format:") {
            tokens.push("format".to_owned());
        }
        tokens.sort();
        memo.buf.insert(cache_key, tokens.clone());
        tokens
    })
}

fn memoized_flat_tokens(inst: &Instruction, w0: u32, w1: u32) -> Vec<String> {
    let saddr_null = ((w1 >> 16) & 0x7f) == u32::from(NULL);
    let cache_key = (inst.encoding, w0 & FLAT_W0_MOD_MASK, saddr_null);
    TEXT_MEMO.with(|cell| {
        let mut memo = cell.borrow_mut();
        if let Some(cached) = memo.flat.get(&cache_key) {
            return cached.clone();
        }
        let text = inst.text(false);
        let rest = operand_text(&text);
        let mut tokens = Vec::new();
        for flag in FLAT_TEXT_FLAGS {
            if has_word_token(rest, flag) {
                tokens.push(flag.to_owned());
            }
        }
        tokens.sort();
        memo.flat.insert(cache_key, tokens.clone());
        tokens
    })
}

fn operand_text(text: &str) -> &str {
    text.split_once(' ').map_or("", |(_, rest)| rest)
}

fn has_word_token(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let end = idx + needle.len();
        let left_ok = idx == 0 || !is_word_byte(bytes[idx - 1]);
        let right_ok = end == bytes.len() || !is_word_byte(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn insert_cache(map: &mut BTreeMap<String, u32>, cache: Cache) {
    if cache.glc {
        map.insert("glc".to_owned(), 1);
    }
    if cache.slc {
        map.insert("slc".to_owned(), 1);
    }
    if cache.dlc {
        map.insert("dlc".to_owned(), 1);
    }
}

fn raw_encoding(enc: CensusEncoding, w0: u32) -> Encoding {
    match enc {
        CensusEncoding::Ds => Encoding::Ds,
        CensusEncoding::Exp => Encoding::Exp,
        CensusEncoding::Flat => match (w0 >> 14) & 3 {
            1 => Encoding::Scratch,
            2 => Encoding::Global,
            _ => Encoding::Flat,
        },
        CensusEncoding::Mimg => Encoding::Mimg,
        CensusEncoding::Mtbuf => Encoding::Mtbuf,
        CensusEncoding::Mubuf => Encoding::Mubuf,
        CensusEncoding::Smem => Encoding::Smem,
        CensusEncoding::Sop1 => Encoding::Sop1,
        CensusEncoding::Sop2 => Encoding::Sop2,
        CensusEncoding::Sopc => Encoding::Sopc,
        CensusEncoding::Sopk => Encoding::Sopk,
        CensusEncoding::Sopp => Encoding::Sopp,
        CensusEncoding::Vintrp => Encoding::Vintrp,
        CensusEncoding::Vop1 => Encoding::Vop1,
        CensusEncoding::Vop2 => Encoding::Vop2,
        CensusEncoding::Vop3 => Encoding::Vop3,
        CensusEncoding::Vop3p => Encoding::Vop3p,
        CensusEncoding::Vopc => Encoding::Vopc,
    }
}

fn words_blake3(words: &[u32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    for word in words {
        hasher.update(&word.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use vesuvite_shader::gfx10::{self, Operand};

    use super::*;
    use crate::asm;
    use crate::types::HwStage;

    fn decode_one(words: &[u32]) -> Instruction {
        let bytes: Vec<u8> = words
            .iter()
            .copied()
            .chain([asm::sopp(asm::op::S_ENDPGM, 0)])
            .flat_map(u32::to_le_bytes)
            .collect();
        let mut insts = gfx10::decode(&bytes).expect("decode test instruction");
        assert!(insts.len() >= 2);
        insts.swap_remove(0)
    }

    fn strs(tokens: &[&str]) -> Vec<String> {
        tokens.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn census_encoding_normalizes_global_and_scratch_to_flat() {
        assert_eq!(census_encoding(Encoding::Flat), CensusEncoding::Flat);
        assert_eq!(census_encoding(Encoding::Global), CensusEncoding::Flat);
        assert_eq!(census_encoding(Encoding::Scratch), CensusEncoding::Flat);
        assert_eq!(census_encoding(Encoding::Vop1), CensusEncoding::Vop1);
        assert_eq!(census_encoding(Encoding::Vop2), CensusEncoding::Vop2);
        assert_eq!(census_encoding(Encoding::Vopc), CensusEncoding::Vopc);
        assert_eq!(census_encoding(Encoding::Vop3), CensusEncoding::Vop3);
        assert_eq!(census_encoding(Encoding::Vop3p), CensusEncoding::Vop3p);
        assert_eq!(census_encoding(Encoding::Mimg), CensusEncoding::Mimg);
        assert_eq!(census_encoding(Encoding::Mubuf), CensusEncoding::Mubuf);
        assert_eq!(census_encoding(Encoding::Mtbuf), CensusEncoding::Mtbuf);
        assert_eq!(census_encoding(Encoding::Exp), CensusEncoding::Exp);
        assert_eq!(census_encoding(Encoding::Sop1), CensusEncoding::Sop1);
        assert_eq!(census_encoding(Encoding::Sop2), CensusEncoding::Sop2);
        assert_eq!(census_encoding(Encoding::Sopc), CensusEncoding::Sopc);
        assert_eq!(census_encoding(Encoding::Sopk), CensusEncoding::Sopk);
        assert_eq!(census_encoding(Encoding::Sopp), CensusEncoding::Sopp);
        assert_eq!(census_encoding(Encoding::Smem), CensusEncoding::Smem);
        assert_eq!(census_encoding(Encoding::Ds), CensusEncoding::Ds);
        assert_eq!(census_encoding(Encoding::Vintrp), CensusEncoding::Vintrp);
    }

    #[test]
    fn sdwa_modifiers_cover_vop1_vop2_and_vopc_rules() {
        let sdwa_all =
            (4 << 8) | (1 << 13) | (1 << 14) | (4 << 16) | (1 << 19) | (1 << 20) | (5 << 24);
        let vop2_inst = decode_one(&[asm::vop2(asm::op::V_ADD_F16, 1, 0xf9, 2), sdwa_all]);
        assert_eq!(
            modifier_tokens(&vop2_inst),
            strs(&[
                "absneg", "clamp", "dst_sel", "omod", "sdwa", "sext", "src0_sel", "src1_sel"
            ])
        );

        let sdwa_plain = (6 << 8) | (6 << 16) | (6 << 24);
        let vop2_plain = decode_one(&[asm::vop2(asm::op::V_ADD_F16, 1, 0xf9, 2), sdwa_plain]);
        assert_eq!(modifier_tokens(&vop2_plain), strs(&["sdwa"]));

        let vop1_sdwa = (6 << 8) | (4 << 16);
        let vop1_inst = decode_one(&[asm::vop1(asm::op::V_CVT_F32_F16, 1, 0xf9), vop1_sdwa]);
        assert_eq!(
            modifier_tokens(&vop1_inst),
            strs(&["sdwa", "src0_sel", "src1_sel"])
        );

        let vopc_sdwa = (1 << 15)
            | (1 << 13)
            | (2 << 14)
            | (4 << 8)
            | (6 << 16)
            | (4 << 24)
            | (1 << 27)
            | (2 << 28);
        let vopc_inst = decode_one(&[asm::vopc(asm::op::V_CMP_EQ_U32, 0xf9, 2), vopc_sdwa]);
        assert_eq!(
            modifier_tokens(&vopc_inst),
            strs(&["absneg", "sdwa", "sext", "src1_sel"])
        );
    }

    #[test]
    fn dpp16_covers_all_nine_control_ranges_and_flags() {
        let cases = [
            (0x000u32, "dpp16:quad_perm"),
            (0x0ff, "dpp16:quad_perm"),
            (0x101, "dpp16:row_shl"),
            (0x111, "dpp16:row_shr"),
            (0x121, "dpp16:row_ror"),
            (0x140, "dpp16:row_mirror"),
            (0x141, "dpp16:row_half_mirror"),
            (0x155, "dpp16:row_share"),
            (0x165, "dpp16:row_xmask"),
            (0x142, "dpp16:dpp_142"),
        ];
        for (ctrl, expected) in cases {
            let dpp_w1 = (0xf << 28) | (0xf << 24) | (ctrl << 8) | 1;
            let inst = decode_one(&[asm::vop1(asm::op::V_MOV_B32, 0, 0xfa), dpp_w1]);
            assert_eq!(modifier_tokens(&inst), strs(&[expected]));
        }

        let dpp_flagged =
            (0xe << 28) | (0xf << 24) | (0x1 << 22) | (1 << 19) | (1 << 18) | (0x140 << 8) | 2;
        let flagged = decode_one(&[asm::vop2(asm::op::V_ADD_F32, 0, 0xfa, 3), dpp_flagged]);
        assert_eq!(
            modifier_tokens(&flagged),
            strs(&[
                "absneg",
                "bound_ctrl",
                "dpp16:row_mirror",
                "dpp_rowbank_mask",
                "fi"
            ])
        );
    }

    #[test]
    fn dpp8_and_vop2_literal_rules_match_census() {
        for s0 in [0xe9u32, 0xea] {
            let inst = decode_one(&[asm::vop1(asm::op::V_MOV_B32, 0, s0), 0x0044_3301]);
            assert_eq!(modifier_tokens(&inst), strs(&["dpp8"]));
        }

        let lit_vop1 = decode_one(&[asm::vop1(asm::op::V_MOV_B32, 0, 0xff), 0x3f80_0000]);
        assert_eq!(modifier_tokens(&lit_vop1), strs(&["lit"]));

        for op in [0x2cu32, 0x2d, 0x37, 0x38] {
            let inst = decode_one(&[asm::vop2(op, 0, asm::v(1), 2), 0x3f80_0000]);
            assert_eq!(modifier_tokens(&inst), strs(&["lit"]), "op={op:#x}");
        }

        let madak = decode_one(&[asm::vop2(0x21, 0, asm::v(1), 2), 0x3f80_0000]);
        assert_eq!(madak.name(), Some("v_madak_f32"));
        assert!(modifier_tokens(&madak).is_empty());
    }

    #[test]
    fn vop3_modifiers_and_all_ten_vop3b_exclusions() {
        for (omod_bits, omod_tok) in [(1u32, "omodx2"), (2, "omodx4"), (3, "omodd2")] {
            let w = asm::vop3_mod(
                asm::op::V3_ADD_F32,
                0,
                asm::v(1),
                0xff,
                0,
                0b001,
                0b010,
                0b0001,
                omod_bits,
                true,
            );
            let inst = decode_one(&[w[0], w[1], 0x3f80_0000]);
            assert_eq!(
                modifier_tokens(&inst),
                strs(&["abs", "clamp", "lit", "neg", omod_tok, "opsel"])
            );
        }

        let vop3b_opcodes: [(u16, &str); 10] = [
            (0x30f, "v_add_co_u32"),
            (0x310, "v_sub_co_u32"),
            (0x319, "v_subrev_co_u32"),
            (0x128, "v_add_co_ci_u32"),
            (0x129, "v_sub_co_ci_u32"),
            (0x12a, "v_subrev_co_ci_u32"),
            (0x16d, "v_div_scale_f32"),
            (0x16e, "v_div_scale_f64"),
            (0x176, "v_mad_u64_u32"),
            (0x177, "v_mad_i64_i32"),
        ];
        for (op, expected_name) in vop3b_opcodes {
            let w0 = 0xd400_0000 | (u32::from(op) << 16) | (1 << 15) | (0x7f << 8) | 1;
            let w1 = (1 << 29) | (1 << 27) | (0xff << 18) | (asm::v(2) << 9) | asm::v(1);
            let inst = decode_one(&[w0, w1, 0x1234_5678]);
            assert_eq!(inst.name(), Some(expected_name));
            assert_eq!(
                modifier_tokens(&inst),
                strs(&["clamp", "lit", "neg", "omodx2"]),
                "vop3b {expected_name} must suppress abs/opsel"
            );
        }
    }

    #[test]
    fn vop3p_modifiers_track_opsel_hi_default_and_flags() {
        let default_w0 = (0x33 << 26) | (0x00e << 16) | (1 << 14) | 1;
        let default_w1 = (3 << 27) | (asm::v(3) << 18) | (asm::v(2) << 9) | asm::v(1);
        let plain = decode_one(&[default_w0, default_w1]);
        assert_eq!(plain.name(), Some("v_pk_fma_f16"));
        assert!(modifier_tokens(&plain).is_empty());

        let a14_clear = decode_one(&[default_w0 & !(1 << 14), default_w1]);
        assert_eq!(modifier_tokens(&a14_clear), strs(&["opsel_hi_nondefault"]));

        let all_w0 =
            (0x33 << 26) | (0x020 << 16) | (1 << 15) | (1 << 14) | (0b010 << 11) | (0b001 << 8) | 1;
        let all_w1 =
            (0b100 << 29) | (0b01 << 27) | (asm::v(3) << 18) | (asm::v(2) << 9) | asm::v(1);
        let flagged = decode_one(&[all_w0, all_w1]);
        assert_eq!(flagged.name(), Some("v_fma_mix_f32"));
        assert_eq!(
            modifier_tokens(&flagged),
            strs(&["clamp", "neg_hi", "neg_lo", "opsel", "opsel_hi_nondefault"])
        );
    }

    #[test]
    fn mimg_modifiers_extract_dim_nsa_flags_and_dmask() {
        let dims = [
            "1D",
            "2D",
            "3D",
            "CUBE",
            "1D_ARRAY",
            "2D_ARRAY",
            "2D_MSAA",
            "2D_MSAA_ARRAY",
        ];
        for (dim_idx, dim_name) in dims.iter().enumerate() {
            let w0 = (0x3c << 26) | (0x20 << 18) | (0x7 << 8) | ((dim_idx as u32) << 3);
            let w1 = 0x0001_0000;
            let inst = decode_one(&[w0, w1]);
            assert_eq!(modifier_tokens(&inst), strs(&[dim_name, "dmask7"]));
        }

        let w0 = (0x3c << 26)
            | (1 << 25)
            | (1 << 17)
            | (1 << 16)
            | (1 << 15)
            | (1 << 13)
            | (1 << 12)
            | (0xf << 8)
            | (1 << 7)
            | (1 << 3)
            | (1 << 1);
        let w1 = (1 << 31) | (1 << 30) | (2 << 16) | (4 << 8) | 1;
        let inst_a = decode_one(&[w0, w1, 0x0000_0002]);
        let inst_b = decode_one(&[
            w0,
            (1 << 31) | (1 << 30) | (5 << 16) | (9 << 8) | 7,
            0x0000_0008,
        ]);
        let expected = strs(&[
            "2D", "a16", "d16", "dlc", "dmaskf", "glc", "lwe", "nsa", "r128", "slc", "tfe", "unorm",
        ]);
        assert_eq!(modifier_tokens(&inst_a), expected);
        assert_eq!(modifier_tokens(&inst_b), expected);
        assert_eq!(modifier_signature(&inst_a), modifier_signature(&inst_b));
    }

    #[test]
    fn mubuf_and_mtbuf_modifiers_extract_flags_and_format_token() {
        let mubuf_w0 = (0x38 << 26)
            | (0x0c << 18)
            | (1 << 16)
            | (1 << 15)
            | (1 << 14)
            | (1 << 13)
            | (1 << 12)
            | 16;
        let mubuf_w1 = (128 << 24) | (1 << 23) | (1 << 22) | (2 << 16) | (1 << 8);
        let mubuf = decode_one(&[mubuf_w0, mubuf_w1]);
        assert_eq!(
            modifier_tokens(&mubuf),
            strs(&["dlc", "glc", "idxen", "lds", "offen", "slc", "tfe"])
        );

        let mubuf_fmt_name =
            decode_one(&[(0x38 << 26) | (1 << 13), (254 << 24) | (2 << 16) | (1 << 8)]);
        assert_eq!(mubuf_fmt_name.name(), Some("buffer_load_format_x"));
        assert_eq!(modifier_tokens(&mubuf_fmt_name), strs(&["idxen"]));

        let mtbuf_w0 = (0x3a << 26) | (22 << 19) | (1 << 12);
        let mtbuf_w1 = (128 << 24) | (2 << 16) | (1 << 8);
        let mtbuf = decode_one(&[mtbuf_w0, mtbuf_w1]);
        assert_eq!(mtbuf.name(), Some("tbuffer_load_format_x"));
        assert_eq!(modifier_tokens(&mtbuf), strs(&["format", "offen"]));
    }

    #[test]
    fn exp_modifiers_classify_all_targets_and_flags() {
        let targets = [
            (0u32, "mrt"),
            (7, "mrt"),
            (8, "mrtz"),
            (9, "null"),
            (10, "t10"),
            (12, "pos"),
            (16, "pos"),
            (17, "t17"),
            (20, "prim"),
            (32, "param"),
            (63, "param"),
        ];
        for (tgt, expected) in targets {
            let inst = decode_one(&[0xf800_0000 | (tgt << 4) | 0xf, 0x0302_0100]);
            assert_eq!(modifier_tokens(&inst), strs(&[expected]));
        }

        let flagged = decode_one(&[
            0xf800_0000 | (1 << 12) | (1 << 11) | (1 << 10) | (2 << 4) | 0xf,
            0x0302_0100,
        ]);
        assert_eq!(
            modifier_tokens(&flagged),
            strs(&["compr", "done", "mrt", "vm"])
        );
    }

    #[test]
    fn flat_global_scratch_and_scalar_modifiers_match_census() {
        let global_plain = decode_one(&asm::global(
            asm::op::GLOBAL_LOAD_DWORD,
            0,
            1,
            u32::from(NULL),
            16,
        ));
        assert!(modifier_tokens(&global_plain).is_empty());

        let global_cache = decode_one(&[
            (0x37 << 26) | (0x0c << 18) | (1 << 17) | (1 << 16) | (2 << 14) | (1 << 12) | 16,
            (u32::from(NULL) << 16) | 1,
        ]);
        assert_eq!(modifier_tokens(&global_cache), strs(&["dlc", "glc", "slc"]));

        let scratch_off = decode_one(&[
            (0x37 << 26) | (0x0c << 18) | (1 << 16) | (1 << 14) | 16,
            (4 << 16) | 1,
        ]);
        assert_eq!(scratch_off.encoding, Encoding::Scratch);
        assert_eq!(modifier_tokens(&scratch_off), strs(&["glc", "off"]));

        let sop1_lit = decode_one(&[asm::sop1(asm::op::S_MOV_B32, 0, 0xff), 0x1122_3344]);
        assert_eq!(modifier_tokens(&sop1_lit), strs(&["lit"]));

        let sop1_no_lit = decode_one(&[asm::sop1(asm::op::S_MOV_B32, 0, 1)]);
        assert!(modifier_tokens(&sop1_no_lit).is_empty());

        let sop1_byte1_ff = Instruction {
            offset: 0,
            encoding: Encoding::Sop1,
            opcode: 0xff,
            words: vec![0xbe80_ff01],
        };
        assert!(modifier_tokens(&sop1_byte1_ff).is_empty());

        let sop2_lit0 = decode_one(&[asm::sop2(asm::op::S_ADD_U32, 0, 0xff, 1), 42]);
        let sop2_lit1 = decode_one(&[asm::sop2(asm::op::S_ADD_U32, 0, 1, 0xff), 42]);
        assert_eq!(modifier_tokens(&sop2_lit0), strs(&["lit"]));
        assert_eq!(modifier_tokens(&sop2_lit1), strs(&["lit"]));

        let sopc_lit1 = decode_one(&[asm::sopc(asm::op::S_CMP_EQ_U32, 1, 0xff), 99]);
        assert_eq!(modifier_tokens(&sopc_lit1), strs(&["lit"]));

        let sopk = decode_one(&[0xb000_0005]);
        let sopp = decode_one(&[asm::sopp(asm::op::S_WAITCNT, 0)]);
        let smem = decode_one(&asm::smem(asm::op::S_LOAD_DWORD, 0, 2, 0, u32::from(NULL)));
        let ds = decode_one(&asm::ds(asm::op::DS_READ_B32, 0, 1, 0, 0));
        let vintrp = decode_one(&[(0x32 << 26) | (1 << 18) | 2]);
        for inst in [sopk, sopp, smem, ds, vintrp] {
            assert!(modifier_tokens(&inst).is_empty(), "{inst:?}");
        }
    }

    #[test]
    fn cell_key_for_inst_rejects_unknown_opcode_and_builds_representative() {
        let unknown = Instruction {
            offset: 0x20,
            encoding: Encoding::Sop1,
            opcode: 0x4f,
            words: vec![0xbe80_4f00],
        };
        let err = cell_key_for_inst(&unknown).unwrap_err();
        assert_eq!(err.phase, FailurePhase::Extract);
        assert!(!err.is_gpu_fault);

        let w = asm::vop3_mod(
            asm::op::V3_FMA_F32,
            4,
            asm::v(1),
            asm::INLINE_ONE_F,
            0xff,
            0b001,
            0b100,
            0,
            1,
            true,
        );
        let inst = decode_one(&[w[0], w[1], 0x4040_0000]);
        let key = cell_key_for_inst(&inst).expect("valid key");
        assert_eq!(key.encoding, CensusEncoding::Vop3);
        assert_eq!(key.name, "v_fma_f32");
        assert_eq!(
            key.modifiers,
            strs(&["abs", "clamp", "lit", "neg", "omodx2"])
        );

        let witness = Witness {
            key,
            opcode: inst.opcode,
            words: inst.words.clone(),
            stage: HwStage::Cs,
            wave: Wave::W64,
            hash: 0x0123_4567_89ab_cdef,
            offset: 0x40,
        };
        let gen_words = [w[0], w[1], 0x4040_0000, asm::sopp(asm::op::S_ENDPGM, 0)];
        let rep = build_representative(&witness, &gen_words);
        assert_eq!(rep.witness_hash, 0x0123_4567_89ab_cdef);
        assert_eq!(rep.witness_pc, 0x40);
        assert_eq!(rep.opcode, inst.opcode);
        assert_eq!(
            rep.destinations,
            vec![Operand::Vector { reg: 4, dwords: 1 }]
        );
        assert_eq!(
            rep.sources,
            vec![
                Operand::Vector { reg: 1, dwords: 1 },
                Operand::Const(242),
                Operand::Literal(0x4040_0000),
            ]
        );
        assert_eq!(rep.modifier_values.get("abs"), Some(&1));
        assert_eq!(rep.modifier_values.get("neg"), Some(&4));
        assert_eq!(rep.modifier_values.get("clamp"), Some(&1));
        assert_eq!(rep.modifier_values.get("omod"), Some(&1));
        assert_eq!(rep.generated_words_digest, words_blake3(&gen_words));

        let branch_witness = Witness {
            key: CellKey {
                encoding: CensusEncoding::Sopp,
                name: "s_branch".to_owned(),
                modifiers: Vec::new(),
            },
            opcode: asm::op::S_BRANCH as u16,
            words: vec![asm::sopp(asm::op::S_BRANCH, 0x0040)],
            stage: HwStage::Cs,
            wave: Wave::W32,
            hash: 7,
            offset: 0x100,
        };
        let branch_rep = build_representative(&branch_witness, &branch_witness.words);
        assert_eq!(branch_rep.modifier_values.get("imm"), Some(&0x0040));
    }
}
