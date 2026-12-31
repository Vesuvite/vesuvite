use crate::ledger::PINNED_F76_HASHES;
use crate::parity::{
    CellKey, CellWitness, Counts6, GateId, GateReport, GateStatus, IsaBaseline, IsaCensus, Issue,
    NativeMimgWitness, ShaderId, Severity, SubGateReport, encoding_name, encoding_ord,
    format_words_le_hex, native_key, parse_encoding,
};
use vesuvite_shader::gfx10::{self, Cache, Dpp, Encoding, Fields, Instruction, NULL, Operand};
use vesuvite_shader::native::StageIo;
use vesuvite_shader::{Container, FourCC, HwStage, native_programs};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Mutex;

pub const ISA_BASELINE_SCHEMA: &str = "vesuvite-corpus-isa/v1";
pub const EMPTY_MODIFIERS_SENTINEL: &str = "-";
const PROLOGUE_W0_MASK: u32 = 0xffff_0000;
const PROLOGUE_W0_EXPECTED: u32 = 0xd580_0000;
// Console prologue VOP3 v_nop fixes neg/omod=0, src2=0xFF literal, and VGPR bits on src1/src0.
const PROLOGUE_W1_MASK: u32 = 0xfffe_0100;
const PROLOGUE_W1_EXPECTED: u32 = 0x03fe_0100;
const PROLOGUE_PREFETCH_WORD: u32 = 0xbfa0_0003;

fn swappc_fetch_word(sgpr: u8) -> Option<u32> {
    if sgpr >= 104 || !sgpr.is_multiple_of(2) {
        return None;
    }
    let r = u32::from(sgpr);
    Some(0xbe80_0000 | (r << 16) | (0x21 << 8) | r)
}

pub fn is_console_prologue(insts: &[Instruction], stage: HwStage, fetch_sgpr: Option<u8>) -> bool {
    if insts.len() < 3 {
        return false;
    }
    let is_header_vnop = |inst: &Instruction, expected_offset: usize| -> bool {
        inst.offset == expected_offset
            && inst.encoding == Encoding::Vop3
            && inst.opcode == 0x180
            && inst.name() == Some("v_nop")
            && inst.words.len() == 3
            && (inst.words[0] & PROLOGUE_W0_MASK) == PROLOGUE_W0_EXPECTED
            && (inst.words[1] & PROLOGUE_W1_MASK) == PROLOGUE_W1_EXPECTED
    };
    let is_prefetch3 = |inst: &Instruction, expected_offset: usize| -> bool {
        inst.offset == expected_offset
            && inst.encoding == Encoding::Sopp
            && inst.words.len() == 1
            && inst.words[0] == PROLOGUE_PREFETCH_WORD
    };
    if !is_header_vnop(&insts[0], 0) || !is_header_vnop(&insts[1], 12) {
        return false;
    }
    if is_prefetch3(&insts[2], 24) {
        return true;
    }
    if stage == HwStage::Vs
        && let Some(sgpr) = fetch_sgpr
        && let Some(expected_swappc) = swappc_fetch_word(sgpr)
        && insts.len() >= 4
    {
        let p2 = &insts[2];
        let p3 = &insts[3];
        return p2.offset == 24
            && p2.encoding == Encoding::Sop1
            && p2.name() == Some("s_swappc_b64")
            && p2.words.len() == 1
            && p2.words[0] == expected_swappc
            && is_prefetch3(p3, 28);
    }
    false
}

pub fn literal_pos(inst: &Instruction) -> Option<u8> {
    let w0 = inst.words.first().copied().unwrap_or(0);
    let name = inst.name().unwrap_or("");
    let mask = match inst.encoding {
        Encoding::Vop1 | Encoding::Vopc => u8::from((w0 & 0x1ff) == 0xff),
        Encoding::Vop2 => {
            let mut m = u8::from((w0 & 0x1ff) == 0xff);
            if name.ends_with("mk_f32") || name.ends_with("mk_f16") {
                m |= 1 << 1;
            } else if name.ends_with("ak_f32") || name.ends_with("ak_f16") {
                m |= 1 << 2;
            }
            m
        }
        Encoding::Sop1 => u8::from((w0 & 0xff) == 0xff),
        Encoding::Sop2 | Encoding::Sopc => {
            u8::from((w0 & 0xff) == 0xff) | (u8::from(((w0 >> 8) & 0xff) == 0xff) << 1)
        }
        Encoding::Sopk => u8::from(name == "s_setreg_imm32_b32"),
        Encoding::Vop3 | Encoding::Vop3p => {
            let w1 = inst.words.get(1).copied().unwrap_or(0);
            u8::from((w1 & 0x1ff) == 0xff)
                | (u8::from(((w1 >> 9) & 0x1ff) == 0xff) << 1)
                | (u8::from(((w1 >> 18) & 0x1ff) == 0xff) << 2)
        }
        Encoding::Sopp
        | Encoding::Smem
        | Encoding::Vintrp
        | Encoding::Ds
        | Encoding::Mubuf
        | Encoding::Mtbuf
        | Encoding::Mimg
        | Encoding::Exp
        | Encoding::Flat
        | Encoding::Global
        | Encoding::Scratch => 0,
    };
    (mask != 0).then_some(mask)
}

pub fn nsa_dwords(inst: &Instruction) -> u8 {
    match inst.encoding {
        Encoding::Mimg => ((inst.words.first().copied().unwrap_or(0) >> 1) & 3) as u8,
        _ => 0,
    }
}

fn push_cache_tokens(tokens: &mut Vec<String>, cache: Cache) {
    if cache.dlc {
        tokens.push("dlc".to_string());
    }
    if cache.glc {
        tokens.push("glc".to_string());
    }
    if cache.slc {
        tokens.push("slc".to_string());
    }
}

pub fn canonical_modifiers(inst: &Instruction, wave64: bool) -> String {
    let fields = inst.fields(wave64);
    let name = inst.name().unwrap_or("");
    let mut tokens: Vec<String> = Vec::new();
    match fields {
        Fields::Sop { imm, .. } => {
            if inst.encoding == Encoding::Sopk {
                let raw = imm.unwrap_or(0);
                if matches!(name, "s_getreg_b32" | "s_setreg_b32" | "s_setreg_imm32_b32") {
                    let id = raw & 0x3f;
                    let off = (raw >> 6) & 0x1f;
                    let size = ((raw >> 11) & 0x1f) + 1;
                    tokens.push(format!("hwreg={id}:{off}:{size}"));
                } else if name == "s_version" {
                    tokens.push(format!("ver=0x{raw:04x}"));
                }
            }
        }
        Fields::Sopp { imm } => match name {
            "s_branch" => {}
            n if n.starts_with("s_cbranch_") => {}
            "s_waitcnt" => {
                let vm = (imm & 0xf) | ((imm >> 14) << 4);
                let exp = (imm >> 4) & 7;
                let lgkm = (imm >> 8) & 0x3f;
                if vm != 0x3f {
                    tokens.push(if vm == 0 { "vm=0" } else { "vm=n" }.to_string());
                }
                if exp != 7 {
                    tokens.push(if exp == 0 { "exp=0" } else { "exp=n" }.to_string());
                }
                if lgkm != 0x3f {
                    tokens.push(if lgkm == 0 { "lgkm=0" } else { "lgkm=n" }.to_string());
                }
                if vm == 0x3f && exp == 7 && lgkm == 0x3f {
                    tokens.push("waitcnt=none".to_string());
                }
            }
            "s_waitcnt_depctr" => {
                let va_vdst = (imm >> 12) & 0xf;
                let va_sdst = (imm >> 9) & 0x7;
                let va_ssrc = (imm >> 8) & 1;
                let hold_cnt = (imm >> 7) & 1;
                let rsv = (imm >> 5) & 3;
                let vm_vsrc = (imm >> 2) & 7;
                let va_vcc = (imm >> 1) & 1;
                let sa_sdst = imm & 1;
                if va_vdst != 0xf {
                    tokens.push(if va_vdst == 0 { "va_vdst=0" } else { "va_vdst=n" }.to_string());
                }
                if va_sdst != 7 {
                    tokens.push(if va_sdst == 0 { "va_sdst=0" } else { "va_sdst=n" }.to_string());
                }
                if va_ssrc == 0 {
                    tokens.push("va_ssrc=0".to_string());
                }
                if hold_cnt == 0 {
                    tokens.push("hold_cnt=0".to_string());
                }
                if rsv != 0 {
                    tokens.push(format!("rsv={rsv}"));
                }
                if vm_vsrc != 7 {
                    tokens.push(if vm_vsrc == 0 { "vm_vsrc=0" } else { "vm_vsrc=n" }.to_string());
                }
                if va_vcc == 0 {
                    tokens.push("va_vcc=0".to_string());
                }
                if sa_sdst == 0 {
                    tokens.push("sa_sdst=0".to_string());
                }
                if tokens.is_empty() {
                    tokens.push("depctr=none".to_string());
                }
            }
            "s_sendmsg" | "s_sendmsghalt" => {
                let msg = imm & 0xf;
                let op = (imm >> 4) & 7;
                let stream = (imm >> 8) & 3;
                let hi = imm >> 10;
                tokens.push(format!("sendmsg={msg}:{op}:{stream}"));
                if hi != 0 {
                    tokens.push(format!("sendmsg_hi=0x{hi:x}"));
                }
            }
            "s_clause" => {
                let count = imm & 0x3f;
                let kind = imm >> 6;
                tokens.push(if count == 0 { "clause=0" } else { "clause=n" }.to_string());
                if kind != 0 {
                    tokens.push(format!("clause_kind={kind}"));
                }
            }
            "s_inst_prefetch" => tokens.push(format!("prefetch={imm}")),
            "s_round_mode" | "s_denorm_mode" => tokens.push(format!("mode={imm}")),
            "s_nop" => tokens.push(if imm == 0 { "nop=0" } else { "nop=n" }.to_string()),
            "s_endpgm"
            | "s_barrier"
            | "s_code_end"
            | "s_endpgm_saved"
            | "s_endpgm_ordered_ps_done"
            | "s_wakeup"
            | "s_icache_inv"
            | "s_ttracedata"
            | "s_wait_idle" => {
                if imm != 0 {
                    tokens.push(format!("imm=0x{imm:04x}"));
                }
            }
            _ => tokens.push(format!("imm=0x{imm:04x}")),
        },
        Fields::Smem { soffset, cache, .. } => {
            push_cache_tokens(&mut tokens, cache);
            if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
                tokens.push("soff_reg".to_string());
            }
        }
        Fields::Valu(v) => {
            if v.neg != 0 {
                tokens.push(format!("neg={:x}", v.neg));
            }
            if v.abs != 0 {
                tokens.push(format!("abs={:x}", v.abs));
            }
            if v.neg_hi != 0 {
                tokens.push(format!("neg_hi={:x}", v.neg_hi));
            }
            if v.opsel != 0 {
                tokens.push(format!("opsel={:x}", v.opsel));
            }
            if inst.encoding == Encoding::Vop3p || v.opsel_hi != 0 {
                tokens.push(format!("opsel_hi={:x}", v.opsel_hi));
            }
            if v.clamp {
                tokens.push("clamp".to_string());
            }
            if v.omod != 0 {
                tokens.push(format!("omod={}", v.omod));
            }
            if matches!(v.src.first(), Some(Operand::Attr { high: true, .. })) {
                tokens.push("attr_high".to_string());
            }
            if let Some(sdwa) = v.sdwa {
                let ext = inst.words.get(1).copied().unwrap_or(0);
                let s0_sgpr = (ext >> 23) & 1;
                let s1_sgpr = (ext >> 31) & 1;
                let cmp_sdst = u8::from(inst.encoding == Encoding::Vopc && ((ext >> 15) & 1) == 1);
                tokens.push(format!(
                    "sdwa=d{}:u{}:s{}_{}:x{:x}:g{}_{}:c{}",
                    sdwa.dst_sel,
                    sdwa.dst_unused,
                    sdwa.src_sel[0],
                    sdwa.src_sel[1],
                    sdwa.sext,
                    s0_sgpr,
                    s1_sgpr,
                    cmp_sdst
                ));
            }
            match v.dpp {
                Some(Dpp::Row { ctrl, row_mask, bank_mask, bound_ctrl, fi }) => {
                    tokens.push(format!(
                        "dpp16=0x{ctrl:03x}:rm{row_mask:x}:bm{bank_mask:x}:bc{}:fi{}",
                        u8::from(bound_ctrl),
                        u8::from(fi)
                    ));
                }
                Some(Dpp::Lanes { sel, fi }) => {
                    tokens.push(format!("dpp8=0x{sel:06x}:fi{}", u8::from(fi)));
                }
                None => {}
            }
        }
        Fields::Vintrp { src, .. } => {
            if name == "v_interp_mov_f32"
                && let Operand::Const(p) = src
            {
                tokens.push(format!("param={p}"));
            }
        }
        Fields::Ds { gds, .. } => {
            if gds {
                tokens.push("gds".to_string());
            }
        }
        Fields::Buffer { offen, idxen, format, lds, tfe, cache, .. } => {
            push_cache_tokens(&mut tokens, cache);
            if idxen {
                tokens.push("idxen".to_string());
            }
            if offen {
                tokens.push("offen".to_string());
            }
            if let Some(fmt) = format {
                tokens.push(format!("fmt={fmt}"));
            }
            if lds {
                tokens.push("lds".to_string());
            }
            if tfe {
                tokens.push("tfe".to_string());
            }
        }
        Fields::Image { dmask, dim, unorm, r128, a16, d16, tfe, lwe, cache, .. } => {
            tokens.push(format!("dim={dim}"));
            tokens.push(format!("dmask=0x{dmask:x}"));
            if r128 {
                tokens.push("r128".to_string());
            }
            if unorm {
                tokens.push("unorm".to_string());
            }
            if a16 {
                tokens.push("a16".to_string());
            }
            if d16 {
                tokens.push("d16".to_string());
            }
            if tfe {
                tokens.push("tfe".to_string());
            }
            if lwe {
                tokens.push("lwe".to_string());
            }
            push_cache_tokens(&mut tokens, cache);
        }
        Fields::Flat { saddr, lds, cache, .. } => {
            push_cache_tokens(&mut tokens, cache);
            if lds {
                tokens.push("lds".to_string());
            }
            if matches!(saddr, Some(Operand::Scalar { code, .. }) if code != NULL) {
                tokens.push("saddr_reg".to_string());
            }
        }
        Fields::Exp { target, src, compr, done, vm } => {
            let class = match target {
                0..=7 => "mrt".to_string(),
                8 => "mrtz".to_string(),
                9 => "null".to_string(),
                12..=15 => "pos".to_string(),
                20 => "prim".to_string(),
                32..=63 => "param".to_string(),
                other => format!("target_{other}"),
            };
            tokens.push(format!("target={class}"));
            let mut en = 0u8;
            for (i, ch) in src.iter().enumerate() {
                if ch.is_some() {
                    en |= 1 << i;
                }
            }
            tokens.push(format!("en=0x{en:x}"));
            if compr {
                tokens.push("compr".to_string());
            }
            if done {
                tokens.push("done".to_string());
            }
            if vm {
                tokens.push("vm".to_string());
            }
        }
    }
    tokens.sort_unstable();
    tokens.join(",")
}

pub fn cell_key(inst: &Instruction, wave64: bool) -> CellKey {
    CellKey {
        encoding: inst.encoding,
        opcode: inst.opcode,
        wave: if wave64 { 64 } else { 32 },
        word_len: inst.words.len() as u8,
        literal_pos: literal_pos(inst),
        nsa_dwords: nsa_dwords(inst),
        modifiers: canonical_modifiers(inst, wave64),
    }
}

pub fn format_cell_key(key: &CellKey) -> String {
    let lit = key.literal_pos.map_or_else(|| "-".to_string(), |p| p.to_string());
    format!(
        "cell:{}:0x{:04x}:w{}:len{}:lit{}:nsa{}:{}",
        encoding_name(key.encoding),
        key.opcode,
        key.wave,
        key.word_len,
        lit,
        key.nsa_dwords,
        key.modifiers
    )
}

pub fn extract_mimg_witnesses(insts: &[Instruction]) -> Vec<NativeMimgWitness> {
    let mut out: Vec<NativeMimgWitness> = insts
        .iter()
        .filter(|i| i.encoding == Encoding::Mimg)
        .map(|i| NativeMimgWitness {
            offset: i.offset as u32,
            opcode: i.opcode,
            name: i.name().unwrap_or("?").to_string(),
            words_le_hex: format_words_le_hex(&i.words),
        })
        .collect();
    out.sort();
    out
}

fn merge_witness(map: &mut BTreeMap<CellKey, CellWitness>, cand: CellWitness) {
    match map.get_mut(&cand.key) {
        Some(existing) => {
            existing.count += cand.count;
            let cand_rank = (&cand.words, cand.title_be, cand.digest_le, cand.byte_offset);
            let cur_rank =
                (&existing.words, existing.title_be, existing.digest_le, existing.byte_offset);
            if cand_rank < cur_rank {
                existing.name = cand.name;
                existing.words = cand.words;
                existing.title_be = cand.title_be;
                existing.digest_le = cand.digest_le;
                existing.byte_offset = cand.byte_offset;
            }
        }
        None => {
            map.insert(cand.key.clone(), cand);
        }
    }
}

fn decode_issue(
    id: ShaderId,
    stage: Option<HwStage>,
    code: &str,
    message: String,
) -> Issue {
    Issue {
        gate: GateId::G3Decoder,
        sub_gate: None,
        code: code.to_string(),
        severity: Severity::Error,
        key: Some(native_key(id.title_be)),
        title_be: Some(id.title_be),
        digest_le: Some(id.digest_le),
        wave: None,
        stage,
        message,
    }
}

fn record_decoded_program(
    acc: &mut IsaCensus,
    id: ShaderId,
    stage: HwStage,
    fetch_sgpr: Option<u8>,
    wave64: bool,
    insts: &[Instruction],
) {
    acc.programs += 1;
    let has_prologue = is_console_prologue(insts, stage, fetch_sgpr);
    if has_prologue {
        acc.console_prologue_programs += 1;
        acc.console_prologue_insts += 2;
    }
    if PINNED_F76_HASHES.contains(&id.title_be) {
        acc.f76_mimg_witnesses.insert(id.title_be, (stage, extract_mimg_witnesses(insts)));
    }
    for (idx, inst) in insts.iter().enumerate() {
        acc.occurrences += 1;
        let name = inst.name();
        if let Some(n) = name {
            if !acc.unique_names.contains(n) {
                acc.unique_names.insert(n.to_string());
            }
            let pair_key = (encoding_ord(inst.encoding), n.to_string());
            if !acc.encoding_name_pairs.contains(&pair_key) {
                acc.encoding_name_pairs.insert(pair_key);
            }
        }
        if has_prologue && idx < 2 {
            continue;
        }
        let key = cell_key(inst, wave64);
        let witness = CellWitness {
            key,
            name: name.map(str::to_string),
            words: inst.words.clone(),
            title_be: id.title_be,
            digest_le: id.digest_le,
            byte_offset: inst.offset as u32,
            count: 1,
        };
        merge_witness(&mut acc.witnesses, witness);
    }
}

fn process_record(acc: &mut IsaCensus, id: ShaderId, container: &[u8]) {
    let parsed = match Container::parse(container) {
        Ok(c) => c,
        Err(e) => {
            acc.issues.push(decode_issue(id, None, "native_parse_error", e.to_string()));
            return;
        }
    };
    let Some(dxil) = parsed.part(FourCC::DXIL) else {
        acc.issues.push(decode_issue(
            id,
            None,
            "native_missing_dxil",
            "DXBC container has no DXIL part".to_string(),
        ));
        return;
    };
    let progs = match native_programs(dxil.data) {
        Ok(p) => p,
        Err(e) => {
            acc.issues.push(decode_issue(id, None, "native_parse_error", e.to_string()));
            return;
        }
    };
    let Some(native) = progs
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
    else {
        acc.issues.push(decode_issue(
            id,
            None,
            "native_missing_program",
            "DXIL part has no VS/PS/CS/MS native program".to_string(),
        ));
        return;
    };
    let insts = match gfx10::decode(&native.code) {
        Ok(list) => list,
        Err(e) => {
            acc.issues.push(decode_issue(
                id,
                Some(native.stage),
                "native_decode_error",
                e.to_string(),
            ));
            return;
        }
    };
    let fetch_sgpr = match native.io {
        StageIo::Vs { fetch_sgpr, .. } => fetch_sgpr,
        _ => None,
    };
    record_decoded_program(acc, id, native.stage, fetch_sgpr, native.wave64, &insts);
}

fn merge_census(dst: &mut IsaCensus, src: IsaCensus) {
    dst.programs += src.programs;
    dst.occurrences += src.occurrences;
    dst.console_prologue_insts += src.console_prologue_insts;
    dst.console_prologue_programs += src.console_prologue_programs;
    dst.unique_names.extend(src.unique_names);
    dst.encoding_name_pairs.extend(src.encoding_name_pairs);
    for (_, witness) in src.witnesses {
        merge_witness(&mut dst.witnesses, witness);
    }
    for (hash, entry) in src.f76_mimg_witnesses {
        dst.f76_mimg_witnesses.insert(hash, entry);
    }
    dst.issues.extend(src.issues);
}

pub fn decode_corpus(records: &[(ShaderId, &[u8])], jobs: usize) -> IsaCensus {
    decode_corpus_with(records, jobs, |scope, _worker_idx, job| {
        std::thread::Builder::new().spawn_scoped(scope, job)
    })
}

fn decode_corpus_with<F>(records: &[(ShaderId, &[u8])], jobs: usize, spawn_worker: F) -> IsaCensus
where
    F: for<'scope, 'env> Fn(
        &'scope std::thread::Scope<'scope, 'env>,
        usize,
        Box<dyn FnOnce() + Send + 'scope>,
    ) -> std::io::Result<std::thread::ScopedJoinHandle<'scope, ()>>,
{
    if records.is_empty() {
        return IsaCensus::default();
    }
    let worker_count = jobs.max(1).min(records.len());
    let base = records.len() / worker_count;
    let rem = records.len() % worker_count;
    let mut slices: Vec<&[(ShaderId, &[u8])]> = Vec::with_capacity(worker_count);
    let mut offset = 0usize;
    for w in 0..worker_count {
        let len = base + usize::from(w < rem);
        slices.push(&records[offset..offset + len]);
        offset += len;
    }
    let partials: Mutex<Vec<Option<IsaCensus>>> = Mutex::new(vec![None; worker_count]);
    let mut spawn_issues: Vec<Issue> = Vec::new();
    let mut join_issues: Vec<Issue> = Vec::new();
    let mut spawned_ok: BTreeSet<usize> = BTreeSet::new();
    let mut panicked_workers: BTreeSet<usize> = BTreeSet::new();
    std::thread::scope(|scope| {
        let mut handles: Vec<(usize, usize, std::thread::ScopedJoinHandle<'_, ()>)> =
            Vec::with_capacity(worker_count);
        for (worker_idx, &slice) in slices.iter().enumerate() {
            let partials_ref = &partials;
            let job: Box<dyn FnOnce() + Send + '_> = Box::new(move || {
                let mut local = IsaCensus::default();
                for &(id, bytes) in slice {
                    process_record(&mut local, id, bytes);
                }
                let mut guard = partials_ref.lock().unwrap_or_else(|e| e.into_inner());
                guard[worker_idx] = Some(local);
            });
            match spawn_worker(scope, worker_idx, job) {
                Ok(handle) => {
                    spawned_ok.insert(worker_idx);
                    handles.push((worker_idx, slice.len(), handle));
                }
                Err(io_err) => {
                    spawn_issues.push(Issue::error(
                        GateId::G3Decoder,
                        "decoder_worker_spawn_failed",
                        format!(
                            "decoder worker {worker_idx} failed to spawn ({} records unexecuted): {io_err}",
                            slice.len()
                        ),
                    ));
                }
            }
        }
        for (worker_idx, slice_len, handle) in handles {
            if let Err(payload) = handle.join() {
                panicked_workers.insert(worker_idx);
                let detail = payload
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("non-string panic payload");
                join_issues.push(Issue::error(
                    GateId::G3Decoder,
                    "decoder_worker_panicked",
                    format!(
                        "decoder worker {worker_idx} panicked ({slice_len} records unaccounted): {detail}"
                    ),
                ));
            }
        }
    });
    let mut merged = IsaCensus::default();
    merged.issues.extend(spawn_issues);
    merged.issues.extend(join_issues);
    let slots = partials.into_inner().unwrap_or_else(|e| e.into_inner());
    for (worker_idx, slot) in slots.into_iter().enumerate() {
        match slot {
            Some(part) => merge_census(&mut merged, part),
            None if spawned_ok.contains(&worker_idx) && !panicked_workers.contains(&worker_idx) => {
                merged.issues.push(Issue::error(
                    GateId::G3Decoder,
                    "decoder_worker_transport_error",
                    format!(
                        "decoder worker {worker_idx} exited without returning partial census ({} records unaccounted)",
                        slices[worker_idx].len()
                    ),
                ));
            }
            None => {}
        }
    }
    sort_issues(&mut merged.issues);
    merged
}

fn sort_issues(issues: &mut [Issue]) {
    issues.sort_by(|a, b| {
        a.key
            .cmp(&b.key)
            .then_with(|| a.code.cmp(&b.code))
            .then_with(|| a.message.cmp(&b.message))
    });
}

pub fn render_isa_baseline(census: &IsaCensus) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# schema={ISA_BASELINE_SCHEMA}");
    let _ = writeln!(out, "# programs={}", census.programs);
    let _ = writeln!(out, "# occurrences={}", census.occurrences);
    let _ = writeln!(out, "# unique_names={}", census.unique_names.len());
    let _ = writeln!(out, "# encoding_name_pairs={}", census.encoding_name_pairs.len());
    let _ = writeln!(out, "# cells={}", census.witnesses.len());
    out.push_str("encoding\topcode\twave\tword_len\tliteral_pos\tnsa_dwords\tmodifiers\n");
    for key in census.witnesses.keys() {
        let lit = key.literal_pos.map_or_else(|| "-".to_string(), |p| p.to_string());
        let modifiers = if key.modifiers.is_empty() {
            EMPTY_MODIFIERS_SENTINEL
        } else {
            assert!(
                key.modifiers != EMPTY_MODIFIERS_SENTINEL,
                "ISA cell modifier string collides with empty sentinel {EMPTY_MODIFIERS_SENTINEL:?}"
            );
            assert!(
                !key.modifiers.contains(['\t', '\r', '\n']) && !key.modifiers.ends_with(' '),
                "ISA cell modifier string {:?} contains forbidden whitespace",
                key.modifiers
            );
            key.modifiers.as_str()
        };
        let _ = writeln!(
            out,
            "{}\t0x{:04x}\t{}\t{}\t{}\t{}\t{}",
            encoding_name(key.encoding),
            key.opcode,
            key.wave,
            key.word_len,
            lit,
            key.nsa_dwords,
            modifiers
        );
    }
    out
}

pub fn parse_isa_baseline(text: &str) -> Result<IsaBaseline, String> {
    if text.contains('\r') {
        return Err("isa baseline must use LF line endings".to_string());
    }
    let mut schema: Option<String> = None;
    let mut programs: Option<u64> = None;
    let mut occurrences: Option<u64> = None;
    let mut unique_names: Option<usize> = None;
    let mut encoding_name_pairs: Option<usize> = None;
    let mut declared_cells: Option<usize> = None;
    let mut header_seen = false;
    let mut keys = BTreeSet::new();
    let mut prev_key: Option<CellKey> = None;

    for (line_idx, line) in text.lines().enumerate() {
        let line_no = line_idx + 1;
        if !header_seen {
            if let Some(rest) = line.strip_prefix("# ") {
                let (k, v) = rest
                    .split_once('=')
                    .ok_or_else(|| format!("line {line_no}: malformed metadata header {line:?}"))?;
                match k {
                    "schema" => {
                        if schema.replace(v.to_string()).is_some() {
                            return Err(format!("line {line_no}: duplicate schema header"));
                        }
                    }
                    "programs" => {
                        let parsed = v
                            .parse::<u64>()
                            .map_err(|e| format!("line {line_no}: bad programs {v:?}: {e}"))?;
                        if programs.replace(parsed).is_some() {
                            return Err(format!("line {line_no}: duplicate programs header"));
                        }
                    }
                    "occurrences" => {
                        let parsed = v
                            .parse::<u64>()
                            .map_err(|e| format!("line {line_no}: bad occurrences {v:?}: {e}"))?;
                        if occurrences.replace(parsed).is_some() {
                            return Err(format!("line {line_no}: duplicate occurrences header"));
                        }
                    }
                    "unique_names" => {
                        let parsed = v
                            .parse::<usize>()
                            .map_err(|e| format!("line {line_no}: bad unique_names {v:?}: {e}"))?;
                        if unique_names.replace(parsed).is_some() {
                            return Err(format!("line {line_no}: duplicate unique_names header"));
                        }
                    }
                    "encoding_name_pairs" => {
                        let parsed = v.parse::<usize>().map_err(|e| {
                            format!("line {line_no}: bad encoding_name_pairs {v:?}: {e}")
                        })?;
                        if encoding_name_pairs.replace(parsed).is_some() {
                            return Err(format!(
                                "line {line_no}: duplicate encoding_name_pairs header"
                            ));
                        }
                    }
                    "cells" => {
                        let parsed = v
                            .parse::<usize>()
                            .map_err(|e| format!("line {line_no}: bad cells {v:?}: {e}"))?;
                        if declared_cells.replace(parsed).is_some() {
                            return Err(format!("line {line_no}: duplicate cells header"));
                        }
                    }
                    other => {
                        return Err(format!("line {line_no}: unknown metadata header {other:?}"));
                    }
                }
                continue;
            }
            if line == "encoding\topcode\twave\tword_len\tliteral_pos\tnsa_dwords\tmodifiers" {
                header_seen = true;
                continue;
            }
            return Err(format!("line {line_no}: expected column header, got {line:?}"));
        }
        if line.is_empty() {
            return Err(format!("line {line_no}: unexpected blank line in ISA table"));
        }
        if line.ends_with('\t') || line.ends_with(' ') {
            return Err(format!("line {line_no}: trailing whitespace is forbidden in ISA table"));
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 7 {
            return Err(format!("line {line_no}: expected 7 TSV columns, got {}", cols.len()));
        }
        let encoding = parse_encoding(cols[0])
            .ok_or_else(|| format!("line {line_no}: unknown encoding {:?}", cols[0]))?;
        let hex = cols[1]
            .strip_prefix("0x")
            .ok_or_else(|| format!("line {line_no}: opcode {:?} must start with 0x", cols[1]))?;
        if hex.len() != 4 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(format!(
                "line {line_no}: opcode {:?} must be 4 lowercase hex digits",
                cols[1]
            ));
        }
        let opcode = u16::from_str_radix(hex, 16)
            .map_err(|e| format!("line {line_no}: bad opcode {:?}: {e}", cols[1]))?;
        let wave = cols[2]
            .parse::<u8>()
            .map_err(|e| format!("line {line_no}: bad wave {:?}: {e}", cols[2]))?;
        if wave != 32 && wave != 64 {
            return Err(format!("line {line_no}: wave must be 32 or 64, got {wave}"));
        }
        let word_len = cols[3]
            .parse::<u8>()
            .map_err(|e| format!("line {line_no}: bad word_len {:?}: {e}", cols[3]))?;
        if word_len == 0 || word_len > 8 {
            return Err(format!("line {line_no}: implausible word_len {word_len}"));
        }
        let literal_pos = if cols[4] == "-" {
            None
        } else {
            let v = cols[4]
                .parse::<u8>()
                .map_err(|e| format!("line {line_no}: bad literal_pos {:?}: {e}", cols[4]))?;
            if v == 0 || v > 7 {
                return Err(format!("line {line_no}: literal_pos out of range 1..=7: {v}"));
            }
            Some(v)
        };
        let nsa_dwords = cols[5]
            .parse::<u8>()
            .map_err(|e| format!("line {line_no}: bad nsa_dwords {:?}: {e}", cols[5]))?;
        if nsa_dwords > 3 {
            return Err(format!("line {line_no}: nsa_dwords out of range 0..=3: {nsa_dwords}"));
        }
        if cols[6].is_empty() {
            return Err(format!(
                "line {line_no}: empty modifiers field must be encoded as {EMPTY_MODIFIERS_SENTINEL:?}"
            ));
        }
        let modifiers = if cols[6] == EMPTY_MODIFIERS_SENTINEL {
            String::new()
        } else {
            cols[6].to_string()
        };
        let key = CellKey {
            encoding,
            opcode,
            wave,
            word_len,
            literal_pos,
            nsa_dwords,
            modifiers,
        };
        if let Some(prev) = &prev_key
            && &key <= prev
        {
            return Err(format!(
                "line {line_no}: ISA baseline keys must be strictly sorted and unique"
            ));
        }
        if !keys.insert(key.clone()) {
            return Err(format!("line {line_no}: duplicate CellKey"));
        }
        prev_key = Some(key);
    }

    if !header_seen {
        return Err("isa baseline missing column header".to_string());
    }
    let schema = schema.ok_or_else(|| "isa baseline missing schema header".to_string())?;
    if schema != ISA_BASELINE_SCHEMA {
        return Err(format!("unexpected isa baseline schema {schema:?}"));
    }
    let programs = programs.ok_or_else(|| "isa baseline missing programs header".to_string())?;
    let occurrences =
        occurrences.ok_or_else(|| "isa baseline missing occurrences header".to_string())?;
    let unique_names =
        unique_names.ok_or_else(|| "isa baseline missing unique_names header".to_string())?;
    let encoding_name_pairs = encoding_name_pairs
        .ok_or_else(|| "isa baseline missing encoding_name_pairs header".to_string())?;
    if let Some(expected_cells) = declared_cells
        && keys.len() != expected_cells
    {
        return Err(format!(
            "isa baseline cells header ({expected_cells}) disagrees with row count ({})",
            keys.len()
        ));
    }
    Ok(IsaBaseline { programs, occurrences, unique_names, encoding_name_pairs, keys })
}

pub fn load_isa_baseline(path: &Path) -> Result<IsaBaseline, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("read isa baseline {}: {e}", path.display()))?;
    parse_isa_baseline(&text).map_err(|e| format!("parse isa baseline {}: {e}", path.display()))
}

pub fn write_isa_baseline(census: &IsaCensus, path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    }
    let rendered = render_isa_baseline(census);
    std::fs::write(path, rendered)
        .map_err(|e| format!("write isa baseline {}: {e}", path.display()))
}

pub fn compare_isa_baseline(census: &IsaCensus, baseline: &IsaBaseline) -> Vec<Issue> {
    let mut issues = Vec::new();
    let push_meta = |issues: &mut Vec<Issue>, code: &str, msg: String| {
        issues.push(Issue {
            gate: GateId::G3Decoder,
            sub_gate: Some("g3_isa_baseline".to_string()),
            code: code.to_string(),
            severity: Severity::Error,
            key: None,
            title_be: None,
            digest_le: None,
            wave: None,
            stage: None,
            message: msg,
        });
    };
    if census.programs != baseline.programs {
        push_meta(
            &mut issues,
            "isa_programs_mismatch",
            format!("decoded programs {} != baseline {}", census.programs, baseline.programs),
        );
    }
    if census.occurrences != baseline.occurrences {
        push_meta(
            &mut issues,
            "isa_occurrences_mismatch",
            format!(
                "decoded occurrences {} != baseline {}",
                census.occurrences, baseline.occurrences
            ),
        );
    }
    if census.unique_names.len() != baseline.unique_names {
        push_meta(
            &mut issues,
            "isa_unique_names_mismatch",
            format!(
                "unique opcode names {} != baseline {}",
                census.unique_names.len(),
                baseline.unique_names
            ),
        );
    }
    if census.encoding_name_pairs.len() != baseline.encoding_name_pairs {
        push_meta(
            &mut issues,
            "isa_encoding_name_pairs_mismatch",
            format!(
                "encoding/name pairs {} != baseline {}",
                census.encoding_name_pairs.len(),
                baseline.encoding_name_pairs
            ),
        );
    }
    for key in census.witnesses.keys() {
        if !baseline.keys.contains(key) {
            let w = &census.witnesses[key];
            issues.push(Issue {
                gate: GateId::G3Decoder,
                sub_gate: Some("g3_isa_baseline".to_string()),
                code: "isa_cell_added".to_string(),
                severity: Severity::Error,
                key: Some(format_cell_key(key)),
                title_be: Some(w.title_be),
                digest_le: Some(w.digest_le),
                wave: Some(u32::from(key.wave)),
                stage: None,
                message: format!(
                    "new ISA cell not in baseline: {} (name={:?}, words={})",
                    format_cell_key(key),
                    w.name,
                    format_words_le_hex(&w.words)
                ),
            });
        }
    }
    for key in &baseline.keys {
        if !census.witnesses.contains_key(key) {
            issues.push(Issue {
                gate: GateId::G3Decoder,
                sub_gate: Some("g3_isa_baseline".to_string()),
                code: "isa_cell_missing".to_string(),
                severity: Severity::Error,
                key: Some(format_cell_key(key)),
                title_be: None,
                digest_le: None,
                wave: Some(u32::from(key.wave)),
                stage: None,
                message: format!("baseline ISA cell vanished from corpus: {}", format_cell_key(key)),
            });
        }
    }
    issues
}

pub fn build_gate_report(
    expected_programs: u64,
    census: &IsaCensus,
    baseline: Option<&IsaBaseline>,
    llvm_sub: Option<(SubGateReport, Vec<Issue>)>,
) -> (GateReport, Vec<Issue>) {
    let mut issues = census.issues.clone();
    if let Some(base) = baseline {
        issues.extend(compare_isa_baseline(census, base));
    }
    let mut sub_gates = Vec::new();
    let mut sub_failed = false;
    if let Some((sub, sub_issues)) = llvm_sub {
        if sub.status != GateStatus::Pass {
            sub_failed = true;
        }
        sub_gates.push(sub);
        issues.extend(sub_issues);
    }
    if census.programs > expected_programs {
        issues.push(Issue::error(
            GateId::G3Decoder,
            "decoder_program_count_overflow",
            format!("decoded programs {} exceeds expected {}", census.programs, expected_programs),
        ));
    } else if census.programs < expected_programs && census.issues.is_empty() {
        issues.push(Issue::error(
            GateId::G3Decoder,
            "decoder_unaccounted_programs",
            format!(
                "{} expected program(s) missing from decoder census without recorded error (decoded {} of {})",
                expected_programs - census.programs,
                census.programs,
                expected_programs
            ),
        ));
    }
    let faulted = expected_programs.saturating_sub(census.programs);
    let counts = Counts6 {
        expected: expected_programs,
        executed: census.programs + faulted,
        compared: census.programs,
        refused: 0,
        faulted,
        skipped: 0,
    };
    let violations = issues.len() as u64;
    let passed = counts.balanced() && counts.faulted == 0 && violations == 0 && !sub_failed;
    let mut metrics = BTreeMap::new();
    metrics.insert(
        "scope".to_string(),
        serde_json::Value::String(
            "representative LLVM 23 cross-check over vesuvite-shader reachable CFG decode".to_string(),
        ),
    );
    metrics.insert("programs".to_string(), serde_json::json!(census.programs));
    metrics.insert("occurrences".to_string(), serde_json::json!(census.occurrences));
    metrics.insert(
        "console_prologue_programs".to_string(),
        serde_json::json!(census.console_prologue_programs),
    );
    metrics.insert(
        "console_prologue_insts".to_string(),
        serde_json::json!(census.console_prologue_insts),
    );
    metrics.insert("unique_names".to_string(), serde_json::json!(census.unique_names.len()));
    metrics.insert(
        "encoding_name_pairs".to_string(),
        serde_json::json!(census.encoding_name_pairs.len()),
    );
    metrics.insert("unique_cells".to_string(), serde_json::json!(census.witnesses.len()));
    let report = GateReport {
        gate: GateId::G3Decoder,
        status: if passed { GateStatus::Pass } else { GateStatus::Fail },
        counts,
        violations,
        known_refused: 0,
        known_exclusions: Vec::new(),
        skipped_keys: Vec::new(),
        sub_gates,
        metrics,
    };
    (report, issues)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::parse_corpus;

    fn decode_words(words: &[u32]) -> Vec<Instruction> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        gfx10::decode(&code).expect("decode synthetic words")
    }

    fn decode_single(words: &[u32]) -> Instruction {
        let mut prog = words.to_vec();
        prog.push(0xbf81_0000);
        let insts = decode_words(&prog);
        assert_eq!(insts.len(), 2, "expected 1 inst + s_endpgm for {words:08x?}");
        insts[0].clone()
    }

    #[test]
    fn golden_encodings_produce_strengthened_cell_keys() {
        let sop2_lit_s0 = decode_single(&[0x8000_01ff, 0x1234_5678]);
        let sop2_lit_s1 = decode_single(&[0x8000_ff01, 0x1234_5678]);
        let k_s0 = cell_key(&sop2_lit_s0, false);
        let k_s1 = cell_key(&sop2_lit_s1, false);
        assert_eq!(k_s0.encoding, Encoding::Sop2);
        assert_eq!(k_s0.word_len, 2);
        assert_eq!(k_s0.literal_pos, Some(1));
        assert_eq!(k_s1.literal_pos, Some(2));
        assert_ne!(k_s0, k_s1);

        let vop2_plain = decode_single(&[0x0600_0200]);
        let vop2_lit = decode_single(&[0x0600_02ff, 0x3f80_0000]);
        let k_vp = cell_key(&vop2_plain, false);
        let k_vl = cell_key(&vop2_lit, false);
        assert_eq!(k_vp.word_len, 1);
        assert_eq!(k_vp.literal_pos, None);
        assert_eq!(k_vl.word_len, 2);
        assert_eq!(k_vl.literal_pos, Some(1));
        assert_ne!(k_vp, k_vl);

        let vop2_sdwa = decode_single(&[0x0600_02f9, 0x0606_0400]);
        let k_sdwa = cell_key(&vop2_sdwa, false);
        assert_eq!(k_sdwa.word_len, 2);
        assert_eq!(k_sdwa.literal_pos, None);
        assert!(k_sdwa.modifiers.contains("sdwa="));

        let vop2_dpp16 = decode_single(&[0x0600_02fa, 0xff00_0100]);
        let vop2_dpp8 = decode_single(&[0x0600_02e9, 0xde54_c100]);
        let k_dpp16 = cell_key(&vop2_dpp16, true);
        let k_dpp8 = cell_key(&vop2_dpp8, true);
        assert!(k_dpp16.modifiers.contains("dpp16="));
        assert!(k_dpp8.modifiers.contains("dpp8="));
        assert_ne!(k_dpp16, k_dpp8);

        let vop3_fma_lit = decode_single(&[0xd54b_8100, 0x2402_02ff, 0x3f80_0000]);
        let k_v3 = cell_key(&vop3_fma_lit, true);
        assert_eq!(k_v3.encoding, Encoding::Vop3);
        assert_eq!(k_v3.word_len, 3);
        assert_eq!(k_v3.literal_pos, Some(1));
        assert!(k_v3.modifiers.contains("clamp"));
        assert!(k_v3.modifiers.contains("abs=1"));
        assert!(k_v3.modifiers.contains("neg=1"));

        let vop3p = decode_single(&[0xcc0e_0900, 0x3802_0200]);
        let k_v3p = cell_key(&vop3p, false);
        assert_eq!(k_v3p.encoding, Encoding::Vop3p);
        assert!(k_v3p.modifiers.contains("opsel="));
        assert!(k_v3p.modifiers.contains("opsel_hi="));
        assert!(k_v3p.modifiers.contains("neg_hi="));

        let mimg_plain = decode_single(&[0xf080_0f08, 0x0000_0100]);
        let mimg_nsa = decode_single(&[0xf080_0f0a, 0x0000_0100, 0x0000_0002]);
        let k_mp = cell_key(&mimg_plain, false);
        let k_mn = cell_key(&mimg_nsa, false);
        assert_eq!((k_mp.word_len, k_mp.nsa_dwords), (2, 0));
        assert_eq!((k_mn.word_len, k_mn.nsa_dwords), (3, 1));
        assert!(k_mn.modifiers.contains("dim=1"));
        assert!(k_mn.modifiers.contains("dmask=0xf"));
        assert_ne!(k_mp, k_mn);
    }

    #[test]
    fn cell_key_excludes_regs_offsets_and_literals_but_keeps_semantic_controls() {
        let a_reg = decode_single(&[0x0600_0200]);
        let b_reg = decode_single(&[0x060a_1405]);
        assert_eq!(cell_key(&a_reg, false), cell_key(&b_reg, false));
        assert_ne!(cell_key(&a_reg, false), cell_key(&a_reg, true));

        let a_lit = decode_single(&[0x0600_02ff, 0x1111_1111]);
        let b_lit = decode_single(&[0x0604_06ff, 0x2222_2222]);
        assert_eq!(cell_key(&a_lit, false), cell_key(&b_lit, false));

        let br_a = decode_words(&[0xbf85_0001, 0xbf81_0000, 0xbf81_0000]);
        let br_b = decode_words(&[0xbf85_0002, 0xbf80_0000, 0xbf81_0000, 0xbf81_0000]);
        assert_eq!(cell_key(&br_a[0], true), cell_key(&br_b[0], true));

        let buf_off0 = decode_single(&[0xe030_0000, 0x8000_0000]);
        let buf_off16 = decode_single(&[0xe030_0010, 0x8000_0502]);
        let buf_glc = decode_single(&[0xe030_4000, 0x8000_0000]);
        assert_eq!(cell_key(&buf_off0, false), cell_key(&buf_off16, false));
        assert_ne!(cell_key(&buf_off0, false), cell_key(&buf_glc, false));

        let wc_vm0 = decode_single(&[0xbf8c_3f70]);
        let wc_lgkm0 = decode_single(&[0xbf8c_c07f]);
        let wc_both = decode_single(&[0xbf8c_0070]);
        assert_ne!(cell_key(&wc_vm0, false), cell_key(&wc_lgkm0, false));
        assert_ne!(cell_key(&wc_vm0, false), cell_key(&wc_both, false));

        let sm_emit = decode_single(&[0xbf90_0022]);
        let sm_alloc = decode_single(&[0xbf90_0009]);
        assert_ne!(cell_key(&sm_emit, true), cell_key(&sm_alloc, true));

        let dep_a = decode_single(&[0xbfa3_0f13]);
        let dep_b = decode_single(&[0xbfa3_fffe]);
        assert_ne!(cell_key(&dep_a, true), cell_key(&dep_b, true));

        let cl_0 = decode_single(&[0xbfa1_0000]);
        let cl_3 = decode_single(&[0xbfa1_0003]);
        assert_ne!(cell_key(&cl_0, true), cell_key(&cl_3, true));
    }

    #[test]
    fn atomic_console_prologue_28_byte_and_32_byte_vs_fetch_positive_and_negative_controls() {
        let valid_28 = decode_words(&[
            0xd580_1234,
            0x03fe_5778,
            0x1122_3344,
            0xd580_9abc,
            0x03ff_df00,
            0x5566_7788,
            0xbfa0_0003,
            0xbf81_0000,
        ]);
        assert!(is_console_prologue(&valid_28, HwStage::Cs, None));
        let mut census = IsaCensus::default();
        let id = ShaderId { title_be: 1, digest_le: 2 };
        record_decoded_program(&mut census, id, HwStage::Cs, None, true, &valid_28);
        assert_eq!(census.console_prologue_programs, 1);
        assert_eq!(census.console_prologue_insts, 2);
        assert_eq!(census.occurrences, 4);
        assert_eq!(census.witnesses.len(), 2);
        assert!(!census.witnesses.values().any(|w| w.name.as_deref() == Some("v_nop")));
        assert!(census.witnesses.values().any(|w| w.name.as_deref() == Some("s_inst_prefetch")));

        let valid_32_vs_fetch = decode_words(&[
            0xd580_1234,
            0x03fe_5778,
            0x1122_3344,
            0xd580_9abc,
            0x03ff_df00,
            0x5566_7788,
            0xbe84_2104,
            0xbfa0_0003,
            0xbf81_0000,
        ]);
        assert!(is_console_prologue(&valid_32_vs_fetch, HwStage::Vs, Some(4)));
        assert!(!is_console_prologue(&valid_32_vs_fetch, HwStage::Cs, Some(4)));
        assert!(!is_console_prologue(&valid_32_vs_fetch, HwStage::Ps, Some(4)));
        assert!(!is_console_prologue(&valid_32_vs_fetch, HwStage::Vs, None));
        assert!(!is_console_prologue(&valid_32_vs_fetch, HwStage::Vs, Some(6)));
        let mut census_vs = IsaCensus::default();
        record_decoded_program(&mut census_vs, id, HwStage::Vs, Some(4), false, &valid_32_vs_fetch);
        assert_eq!(census_vs.console_prologue_programs, 1);
        assert_eq!(census_vs.console_prologue_insts, 2);
        assert_eq!(census_vs.witnesses.len(), 3);
        assert!(!census_vs.witnesses.values().any(|w| w.name.as_deref() == Some("v_nop")));
        assert!(census_vs.witnesses.values().any(|w| w.name.as_deref() == Some("s_swappc_b64")));
        assert!(census_vs.witnesses.values().any(|w| w.name.as_deref() == Some("s_inst_prefetch")));

        let bad_32_p3 = decode_words(&[
            0xd580_1234,
            0x03fe_5778,
            0x1122_3344,
            0xd580_9abc,
            0x03ff_df00,
            0x5566_7788,
            0xbe84_2104,
            0xbfa0_0002,
            0xbf81_0000,
        ]);
        assert!(!is_console_prologue(&bad_32_p3, HwStage::Vs, Some(4)));

        let partial = decode_words(&[0xd580_1234, 0x03fe_5778, 0x1122_3344, 0xbfa0_0003, 0xbf81_0000]);
        assert!(!is_console_prologue(&partial, HwStage::Cs, None));
        let mut census_partial = IsaCensus::default();
        record_decoded_program(&mut census_partial, id, HwStage::Cs, None, true, &partial);
        assert_eq!(census_partial.console_prologue_programs, 0);
        assert!(census_partial.witnesses.values().any(|w| w.name.as_deref() == Some("v_nop")));

        let bad_prefetch = decode_words(&[
            0xd580_1234,
            0x03fe_5778,
            0x1122_3344,
            0xd580_9abc,
            0x03ff_df00,
            0x5566_7788,
            0xbfa0_0002,
            0xbf81_0000,
        ]);
        assert!(!is_console_prologue(&bad_prefetch, HwStage::Cs, None));

        let bad_w1_bit8 = decode_words(&[
            0xd580_1234,
            0x03fe_5678,
            0x1122_3344,
            0xd580_9abc,
            0x03ff_df00,
            0x5566_7788,
            0xbfa0_0003,
            0xbf81_0000,
        ]);
        assert!(!is_console_prologue(&bad_w1_bit8, HwStage::Cs, None));

        let bad_w1_neg = decode_words(&[
            0xd580_1234,
            0x23fe_5778,
            0x1122_3344,
            0xd580_9abc,
            0x03ff_df00,
            0x5566_7788,
            0xbfa0_0003,
            0xbf81_0000,
        ]);
        assert!(!is_console_prologue(&bad_w1_neg, HwStage::Cs, None));

        let misplaced = decode_words(&[
            0xd580_1234,
            0x03fe_5778,
            0x1122_3344,
            0xd580_9abc,
            0x03ff_df00,
            0x5566_7788,
            0xbfa0_0003,
            0xd580_0000,
            0x03fe_0100,
            0x99aa_bbcc,
            0xbf81_0000,
        ]);
        assert!(is_console_prologue(&misplaced, HwStage::Cs, None));
        let mut census_mis = IsaCensus::default();
        record_decoded_program(&mut census_mis, id, HwStage::Cs, None, true, &misplaced);
        assert_eq!(census_mis.console_prologue_insts, 2);
        assert!(
            census_mis
                .witnesses
                .values()
                .any(|w| w.name.as_deref() == Some("v_nop") && w.byte_offset == 28)
        );
    }

    #[test]
    fn witness_selection_is_deterministic_and_tie_broken_by_identity_and_offset() {
        let mut a = IsaCensus::default();
        let inst_hi = decode_words(&[0x0604_0600, 0x0600_0200, 0xbf81_0000]);
        let inst_lo = decode_words(&[0x0600_0200, 0xbf81_0000]);
        let id_b = ShaderId { title_be: 20, digest_le: 2 };
        let id_a = ShaderId { title_be: 10, digest_le: 9 };
        record_decoded_program(&mut a, id_b, HwStage::Cs, None, false, &inst_hi);
        record_decoded_program(&mut a, id_a, HwStage::Cs, None, false, &inst_lo);

        let mut b = IsaCensus::default();
        record_decoded_program(&mut b, id_a, HwStage::Cs, None, false, &inst_lo);
        record_decoded_program(&mut b, id_b, HwStage::Cs, None, false, &inst_hi);
        assert_eq!(a, b);

        let add_key = cell_key(&inst_lo[0], false);
        let w = &a.witnesses[&add_key];
        assert_eq!(w.words, vec![0x0600_0200]);
        assert_eq!(w.title_be, 10);
        assert_eq!(w.byte_offset, 0);
        assert_eq!(w.count, 3);
    }

    #[test]
    fn f76_mimg_witness_extraction_records_sorted_hex_fingerprints() {
        let insts = decode_words(&[
            0xf080_0f08,
            0x0000_0100,
            0xbf80_0000,
            0xf080_0f0a,
            0x0000_0100,
            0x0000_0002,
            0xbf81_0000,
        ]);
        let f76_id = ShaderId { title_be: PINNED_F76_HASHES[0], digest_le: 0x1234 };
        let non_f76_id = ShaderId { title_be: 0xdead_beef, digest_le: 0x5678 };
        let mut census = IsaCensus::default();
        record_decoded_program(&mut census, f76_id, HwStage::Cs, None, true, &insts);
        record_decoded_program(&mut census, non_f76_id, HwStage::Cs, None, true, &insts);

        assert_eq!(census.f76_mimg_witnesses.len(), 1);
        let (stage, list) = &census.f76_mimg_witnesses[&PINNED_F76_HASHES[0]];
        assert_eq!(*stage, HwStage::Cs);
        assert_eq!(list.len(), 2);
        assert_eq!(
            list[0],
            NativeMimgWitness {
                offset: 0,
                opcode: 0x20,
                name: "image_sample".to_string(),
                words_le_hex: "f0800f08 00000100".to_string(),
            }
        );
        assert_eq!(
            list[1],
            NativeMimgWitness {
                offset: 12,
                opcode: 0x20,
                name: "image_sample".to_string(),
                words_le_hex: "f0800f0a 00000100 00000002".to_string(),
            }
        );
    }

    #[test]
    fn isa_baseline_tsv_round_trips_and_rejects_malformed_inputs() {
        let insts = decode_words(&[0x0600_0200, 0xf080_0f0a, 0x0000_0100, 0x0000_0002, 0xbf81_0000]);
        let mut census = IsaCensus::default();
        record_decoded_program(
            &mut census,
            ShaderId { title_be: 7, digest_le: 8 },
            HwStage::Ps,
            None,
            true,
            &insts,
        );
        let rendered = render_isa_baseline(&census);
        let parsed = parse_isa_baseline(&rendered).expect("parse rendered baseline");
        assert_eq!(parsed.programs, 1);
        assert_eq!(parsed.occurrences, 3);
        assert_eq!(parsed.unique_names, 3);
        assert_eq!(parsed.encoding_name_pairs, 3);
        assert_eq!(parsed.keys.len(), 3);
        assert!(compare_isa_baseline(&census, &parsed).is_empty());

        let mut modified = parsed.clone();
        modified.programs += 1;
        let extra = CellKey {
            encoding: Encoding::Sopp,
            opcode: 0x0000,
            wave: 32,
            word_len: 1,
            literal_pos: None,
            nsa_dwords: 0,
            modifiers: "nop=0".to_string(),
        };
        modified.keys.insert(extra);
        let diffs = compare_isa_baseline(&census, &modified);
        assert!(diffs.iter().any(|i| i.code == "isa_programs_mismatch"));
        assert!(diffs.iter().any(|i| i.code == "isa_cell_missing"));

        let mut dropped = parsed.clone();
        let first = dropped.keys.iter().next().cloned().unwrap();
        dropped.keys.remove(&first);
        let diffs2 = compare_isa_baseline(&census, &dropped);
        assert!(diffs2.iter().any(|i| i.code == "isa_cell_added"));

        assert!(
            rendered.lines().all(|l| !l.ends_with('\t') && !l.ends_with(' ')),
            "rendered ISA baseline must have zero trailing whitespace"
        );
        assert!(parse_isa_baseline(&rendered.replace('\n', "\r\n")).is_err());
        assert!(parse_isa_baseline(&rendered.replace("vesuvite-corpus-isa/v1", "bad/v0")).is_err());
        assert!(parse_isa_baseline(&rendered.replace("# cells=3", "# cells=2")).is_err());
        let trailing_tab_row = rendered.replace("\t-\n", "\t\n");
        assert_ne!(trailing_tab_row, rendered);
        assert!(parse_isa_baseline(&trailing_tab_row).is_err());
        let dup_row = format!("{rendered}Sopp\t0x0001\t64\t1\t-\t0\t-\n");
        assert!(parse_isa_baseline(&dup_row).is_err());
    }

    #[test]
    #[should_panic(expected = "collides with empty sentinel")]
    fn render_isa_baseline_rejects_literal_dash_modifier() {
        let mut census = IsaCensus::default();
        let key = CellKey {
            encoding: Encoding::Sopp,
            opcode: 0x0001,
            wave: 64,
            word_len: 1,
            literal_pos: None,
            nsa_dwords: 0,
            modifiers: EMPTY_MODIFIERS_SENTINEL.to_string(),
        };
        census.witnesses.insert(
            key.clone(),
            CellWitness {
                key,
                name: Some("s_endpgm".to_string()),
                words: vec![0xbf81_0000],
                title_be: 1,
                digest_le: 2,
                byte_offset: 0,
                count: 1,
            },
        );
        let _ = render_isa_baseline(&census);
    }

    #[test]
    fn real_isa_baseline_file_loads_cleanly_with_no_trailing_whitespace() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("baselines/isa-v1.tsv");
        let text = std::fs::read_to_string(&path).expect("read baselines/isa-v1.tsv");
        assert!(!text.contains('\r'), "baselines/isa-v1.tsv must be pure LF");
        assert!(
            text.lines().all(|l| !l.ends_with('\t') && !l.ends_with(' ')),
            "baselines/isa-v1.tsv must have zero trailing whitespace"
        );
        let baseline = load_isa_baseline(&path).expect("load baselines/isa-v1.tsv");
        assert_eq!(baseline.programs, 19_064);
        assert_eq!(baseline.occurrences, 37_778_341);
        assert_eq!(baseline.unique_names, 385);
        assert_eq!(baseline.encoding_name_pairs, 462);
        assert_eq!(baseline.keys.len(), 2_632);
    }

    #[test]
    fn decode_corpus_handles_worker_spawn_panic_and_transport_errors_without_panicking() {
        let records = [
            (ShaderId { title_be: 1, digest_le: 11 }, b"NOT_DXBC".as_slice()),
            (ShaderId { title_be: 2, digest_le: 12 }, b"NOT_DXBC".as_slice()),
            (ShaderId { title_be: 3, digest_le: 13 }, b"NOT_DXBC".as_slice()),
            (ShaderId { title_be: 4, digest_le: 14 }, b"NOT_DXBC".as_slice()),
        ];

        let partial_spawn_fail = decode_corpus_with(&records, 2, |scope, worker_idx, job| {
            if worker_idx == 1 {
                Err(std::io::Error::other("simulated EAGAIN"))
            } else {
                std::thread::Builder::new().spawn_scoped(scope, job)
            }
        });
        assert_eq!(partial_spawn_fail.programs, 0);
        assert!(
            partial_spawn_fail
                .issues
                .iter()
                .any(|i| i.gate == GateId::G3Decoder && i.code == "decoder_worker_spawn_failed")
        );
        assert_eq!(
            partial_spawn_fail.issues.iter().filter(|i| i.code == "native_parse_error").count(),
            2
        );
        let (rep_partial, issues_partial) =
            build_gate_report(records.len() as u64, &partial_spawn_fail, None, None);
        assert_eq!(rep_partial.status, GateStatus::Fail);
        assert!(rep_partial.counts.balanced());
        assert_eq!(rep_partial.counts.faulted, 4);
        assert_eq!(rep_partial.violations, issues_partial.len() as u64);
        assert_eq!(issues_partial.len(), 3);

        let all_spawn_fail = decode_corpus_with(&records, 2, |_scope, _worker_idx, _job| {
            Err(std::io::Error::other("simulated thread limit"))
        });
        assert_eq!(all_spawn_fail.programs, 0);
        assert_eq!(
            all_spawn_fail.issues.iter().filter(|i| i.code == "decoder_worker_spawn_failed").count(),
            2
        );
        let (rep_all, _) = build_gate_report(records.len() as u64, &all_spawn_fail, None, None);
        assert_eq!(rep_all.status, GateStatus::Fail);
        assert!(rep_all.counts.balanced());
        assert_eq!(rep_all.counts.faulted, 4);
        assert_eq!(rep_all.violations, 2);

        let transport_drop = decode_corpus_with(&records, 2, |scope, worker_idx, job| {
            if worker_idx == 1 {
                drop(job);
                std::thread::Builder::new().spawn_scoped(scope, || {})
            } else {
                std::thread::Builder::new().spawn_scoped(scope, job)
            }
        });
        assert!(
            transport_drop
                .issues
                .iter()
                .any(|i| i.gate == GateId::G3Decoder && i.code == "decoder_worker_transport_error")
        );
        let (rep_drop, _) = build_gate_report(records.len() as u64, &transport_drop, None, None);
        assert_eq!(rep_drop.status, GateStatus::Fail);
        assert!(rep_drop.counts.balanced());
        assert_eq!(rep_drop.counts.faulted, 4);
        assert!(rep_drop.violations >= 1);

        let worker_panic = decode_corpus_with(&records, 2, |scope, worker_idx, job| {
            if worker_idx == 1 {
                drop(job);
                std::thread::Builder::new().spawn_scoped(scope, || panic!("simulated worker panic"))
            } else {
                std::thread::Builder::new().spawn_scoped(scope, job)
            }
        });
        assert!(
            worker_panic
                .issues
                .iter()
                .any(|i| i.gate == GateId::G3Decoder && i.code == "decoder_worker_panicked")
        );
        let (rep_panic, _) = build_gate_report(records.len() as u64, &worker_panic, None, None);
        assert_eq!(rep_panic.status, GateStatus::Fail);
        assert!(rep_panic.counts.balanced());
        assert_eq!(rep_panic.counts.faulted, 4);
        assert!(rep_panic.violations >= 1);

        let single_worker_panic = decode_corpus_with(&records, 1, |scope, _worker_idx, job| {
            drop(job);
            std::thread::Builder::new().spawn_scoped(scope, || panic!("single worker panic"))
        });
        assert!(
            single_worker_panic
                .issues
                .iter()
                .any(|i| i.gate == GateId::G3Decoder && i.code == "decoder_worker_panicked")
        );
        let (rep_single, _) = build_gate_report(records.len() as u64, &single_worker_panic, None, None);
        assert_eq!(rep_single.status, GateStatus::Fail);
        assert!(rep_single.counts.balanced());
        assert_eq!(rep_single.counts.faulted, 4);
        assert!(rep_single.violations >= 1);

        let mut silent_shortfall = IsaCensus::default();
        silent_shortfall.programs = 2;
        let (rep_short, issues_short) = build_gate_report(4, &silent_shortfall, None, None);
        assert_eq!(rep_short.status, GateStatus::Fail);
        assert!(rep_short.counts.balanced());
        assert_eq!(rep_short.counts.compared, 2);
        assert_eq!(rep_short.counts.faulted, 2);
        assert_eq!(rep_short.violations, 1);
        assert_eq!(issues_short[0].code, "decoder_unaccounted_programs");

        let mut overflow = IsaCensus::default();
        overflow.programs = 5;
        let (rep_over, issues_over) = build_gate_report(4, &overflow, None, None);
        assert_eq!(rep_over.status, GateStatus::Fail);
        assert!(!rep_over.counts.balanced());
        assert_eq!(rep_over.violations, 1);
        assert_eq!(issues_over[0].code, "decoder_program_count_overflow");
    }

    #[test]
    fn decode_corpus_records_errors_and_builds_balanced_gate_report() {
        let bad_id = ShaderId { title_be: 0xaa, digest_le: 0xbb };
        let census = decode_corpus(&[(bad_id, b"NOT_DXBC")], 2);
        assert_eq!(census.programs, 0);
        assert_eq!(census.issues.len(), 1);
        assert_eq!(census.issues[0].code, "native_parse_error");

        let (report, issues) = build_gate_report(1, &census, None, None);
        assert_eq!(report.status, GateStatus::Fail);
        assert!(report.counts.balanced());
        assert_eq!(report.counts.faulted, 1);
        assert_eq!(issues.len(), 1);
    }

    #[test]
    #[ignore = "verifies full real local corpus counts and prologues"]
    fn verify_real_corpus_census_invariants() {
        let path = crate::run::default_corpus();
        let data = std::fs::read(path).expect("read real corpus");
        let parsed = parse_corpus(&data, None).expect("parse real corpus");
        let records: Vec<(ShaderId, &[u8])> = parsed
            .shaders
            .iter()
            .map(|&(_, slice)| (ShaderId::from_container_bytes(slice).expect("id"), slice))
            .collect();
        let census = decode_corpus(&records, 6);
        assert_eq!(census.programs, 19_064);
        assert_eq!(census.occurrences, 37_778_341);
        assert_eq!(census.unique_names.len(), 385);
        assert_eq!(census.encoding_name_pairs.len(), 462);
        assert_eq!(census.console_prologue_programs, 19_064);
        assert_eq!(census.console_prologue_insts, 38_128);
        assert_eq!(census.f76_mimg_witnesses.len(), 4);
        assert!(census.issues.is_empty());
        let rendered = render_isa_baseline(&census);
        let round_trip = parse_isa_baseline(&rendered).expect("round-trip real isa baseline");
        assert!(compare_isa_baseline(&census, &round_trip).is_empty());
    }
}
