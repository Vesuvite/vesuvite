use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

use vesuvite_shader::gfx10::{self, Encoding};
use vesuvite_shader::{Container, FourCC, native_programs};

use super::manifest::Manifest;
use super::modifiers::{cell_key_for_inst, census_encoding, modifier_signature};
use super::types::{
    CellKey, Census, CensusEncoding, Exclusion, Failure, FailurePhase, HwStage, ManifestEntry,
    Route, Wave, Witness,
};

pub const CORPUS_MAGIC: &[u8; 8] = b"VICPSHD1";
/// Below the home folder.
pub const DEFAULT_CORPUS_PATH: &str =
    ".cache/vesuvite/cache/pipelines/created-shaders.bin";
pub const EXPECTED_PROGRAMS: usize = 19_064;
pub const EXPECTED_INSTRUCTIONS: usize = 37_778_341;
pub const EXPECTED_CELLS: usize = 1_271;
pub const EXPECTED_PREFETCH_COUNT: usize = 19_064;
pub const EXPECTED_PREFETCH_AT_0X18: usize = 18_724;
pub const EXPECTED_PREFETCH_AT_0X1C: usize = 340;

struct SlotState {
    key: CellKey,
    witness: Witness,
    stage_bits: u8,
}

pub const fn stage_bit(stage: HwStage) -> u8 {
    match stage {
        HwStage::Cs => 0x01,
        HwStage::Vs => 0x02,
        HwStage::Ms => 0x04,
        HwStage::Ps => 0x08,
    }
}

pub fn default_corpus_path() -> PathBuf {
    match std::env::var("VSV_CORPUS_PATH") {
        Ok(path) if !path.is_empty() => PathBuf::from(path),
        _ => PathBuf::from(std::env::var_os("HOME").expect("HOME names the folder of the default shader corpus")).join(DEFAULT_CORPUS_PATH),
    }
}

pub fn extract_default_corpus() -> Result<Census, Failure> {
    let path = default_corpus_path();
    let bytes = std::fs::read(&path).map_err(|err| {
        extract_failure(format!("failed to read corpus {}: {err}", path.display()))
    })?;
    extract_corpus(&bytes)
}

pub fn extract_corpus(bytes: &[u8]) -> Result<Census, Failure> {
    if bytes.len() < CORPUS_MAGIC.len() || &bytes[..CORPUS_MAGIC.len()] != CORPUS_MAGIC {
        return Err(extract_failure(
            "invalid corpus magic: expected 8-byte VICPSHD1 header",
        ));
    }
    let mut seen_blake3: HashSet<[u8; 32]> = HashSet::new();
    let mut seen_hashes: HashSet<u64> = HashSet::new();
    let mut slot_index: HashMap<(CensusEncoding, &'static str, u64), usize> = HashMap::new();
    let mut slots: Vec<SlotState> = Vec::new();
    let mut census = Census::default();
    let mut off = CORPUS_MAGIC.len();
    let mut record_index = 0usize;

    while off < bytes.len() {
        let Some(len_end) = off.checked_add(4).filter(|&end| end <= bytes.len()) else {
            return Err(extract_failure(format!(
                "trailing {} bytes at offset {off:#x} (truncated record length)",
                bytes.len() - off
            )));
        };
        let len = u32::from_le_bytes(bytes[off..len_end].try_into().expect("4 bytes")) as usize;
        let Some(body_end) = len_end.checked_add(len).filter(|&end| end <= bytes.len()) else {
            return Err(extract_failure(format!(
                "record {record_index} at {off:#x} declares length {len} past end of corpus ({} bytes)",
                bytes.len()
            )));
        };
        let record_bytes = &bytes[len_end..body_end];

        let digest = blake3::hash(record_bytes);
        let full_hash = *digest.as_bytes();
        let hash = u64::from_be_bytes(full_hash[..8].try_into().expect("8 bytes"));
        if !seen_blake3.insert(full_hash) {
            return Err(extract_failure(format!(
                "duplicate container blake3 {digest} at record {record_index} (offset {off:#x})"
            )));
        }
        if !seen_hashes.insert(hash) {
            return Err(extract_failure(format!(
                "duplicate container hash {hash:#018x} at record {record_index} (offset {off:#x})"
            )));
        }

        let container = Container::parse(record_bytes).map_err(|err| {
            extract_failure(format!(
                "record {record_index} ({hash:#018x}) failed DXBC parse: {err}"
            ))
        })?;
        if container.size != record_bytes.len() {
            return Err(extract_failure(format!(
                "record {record_index} ({hash:#018x}) has {} trailing bytes after DXBC container",
                record_bytes.len().saturating_sub(container.size)
            )));
        }
        let mut dxil_parts = container.parts.iter().filter(|p| p.fourcc == FourCC::DXIL);
        let dxil = match (dxil_parts.next(), dxil_parts.next()) {
            (Some(part), None) => part,
            (None, _) => {
                return Err(extract_failure(format!(
                    "record {record_index} ({hash:#018x}) missing DXIL part"
                )));
            }
            (Some(_), Some(_)) => {
                return Err(extract_failure(format!(
                    "record {record_index} ({hash:#018x}) has multiple DXIL parts"
                )));
            }
        };
        let programs = native_programs(dxil.data).map_err(|err| {
            extract_failure(format!(
                "record {record_index} ({hash:#018x}) failed native program parse: {err}"
            ))
        })?;
        let [program] = programs.as_slice() else {
            return Err(extract_failure(format!(
                "record {record_index} ({hash:#018x}) has {} native programs, expected 1",
                programs.len()
            )));
        };

        let stage = map_stage(program.stage, record_index, hash)?;
        let stage_mask = stage_bit(stage);
        let wave = if program.wave64 { Wave::W64 } else { Wave::W32 };
        // Decode raw native.code before export patching to match `vesuvite shader --disasm`.
        let insts = gfx10::decode(&program.code).map_err(|err| {
            extract_failure(format!(
                "record {record_index} ({hash:#018x}) failed GFX10 decode: {err}"
            ))
        })?;

        census.programs += 1;
        census.instructions += insts.len();

        for inst in insts {
            let Some(name) = inst.name().filter(|name| !name.is_empty()) else {
                return Err(extract_failure(format!(
                    "unknown or unnamed instruction {:?} opcode {:#x} in record {record_index} ({hash:#018x}) pc {:#x}",
                    inst.encoding, inst.opcode, inst.offset
                )));
            };
            if inst.encoding == Encoding::Vop3
                && name == "v_nop"
                && inst.offset != 0x00
                && inst.offset != 0x0c
            {
                return Err(extract_failure(format!(
                    "header VOP3 v_nop outside 0x00/0x0c in record {record_index} ({hash:#018x}) pc {:#x}",
                    inst.offset
                )));
            }
            if inst.encoding == Encoding::Sopp && name == "s_inst_prefetch" {
                census.prefetch_count += 1;
                if inst.offset == 0x18 {
                    census.prefetch_at_0x18 += 1;
                } else if inst.offset == 0x1c {
                    census.prefetch_at_0x1c += 1;
                }
            }

            let enc = census_encoding(inst.encoding);
            *census.encoding_counts.entry(enc).or_insert(0) += 1;
            let sig = modifier_signature(&inst);
            if let Some(&slot) = slot_index.get(&(enc, name, sig)) {
                let state = &mut slots[slot];
                state.stage_bits |= stage_mask;
                if (hash, inst.offset) < (state.witness.hash, state.witness.offset) {
                    state.witness = Witness {
                        key: state.key.clone(),
                        opcode: inst.opcode,
                        words: inst.words,
                        stage,
                        wave,
                        hash,
                        offset: inst.offset,
                    };
                }
            } else {
                let key = cell_key_for_inst(&inst)?;
                let witness = Witness {
                    key: key.clone(),
                    opcode: inst.opcode,
                    words: inst.words,
                    stage,
                    wave,
                    hash,
                    offset: inst.offset,
                };
                let slot = slots.len();
                slots.push(SlotState {
                    key,
                    witness,
                    stage_bits: stage_mask,
                });
                slot_index.insert((enc, name, sig), slot);
            }
        }

        off = body_end;
        record_index += 1;
    }

    for state in slots {
        *census.stage_bits.entry(state.key.clone()).or_insert(0) |= state.stage_bits;
        match census.witnesses.entry(state.key) {
            Entry::Vacant(vacant) => {
                vacant.insert(state.witness);
            }
            Entry::Occupied(mut occupied) => {
                let current = occupied.get();
                if (state.witness.hash, state.witness.offset) < (current.hash, current.offset) {
                    occupied.insert(state.witness);
                }
            }
        }
    }

    Ok(census)
}

pub fn verify_corpus_against_manifest(census: &Census, manifest: &Manifest) -> Result<(), Failure> {
    if census.programs != EXPECTED_PROGRAMS {
        return Err(extract_failure(format!(
            "program count mismatch: got {}, expected {EXPECTED_PROGRAMS}",
            census.programs
        )));
    }
    if census.instructions != EXPECTED_INSTRUCTIONS {
        return Err(extract_failure(format!(
            "instruction count mismatch: got {}, expected {EXPECTED_INSTRUCTIONS}",
            census.instructions
        )));
    }
    if census.prefetch_count != EXPECTED_PREFETCH_COUNT {
        return Err(extract_failure(format!(
            "prefetch count mismatch: got {}, expected {EXPECTED_PREFETCH_COUNT}",
            census.prefetch_count
        )));
    }
    if census.prefetch_at_0x18 != EXPECTED_PREFETCH_AT_0X18 {
        return Err(extract_failure(format!(
            "prefetch at 0x18 mismatch: got {}, expected {EXPECTED_PREFETCH_AT_0X18}",
            census.prefetch_at_0x18
        )));
    }
    if census.prefetch_at_0x1c != EXPECTED_PREFETCH_AT_0X1C {
        return Err(extract_failure(format!(
            "prefetch at 0x1c mismatch: got {}, expected {EXPECTED_PREFETCH_AT_0X1C}",
            census.prefetch_at_0x1c
        )));
    }
    if !census.encoding_counts.is_empty() {
        let total: usize = census.encoding_counts.values().sum();
        if total != census.instructions {
            return Err(extract_failure(format!(
                "encoding_counts sum {total} disagrees with instructions {}",
                census.instructions
            )));
        }
    }

    for (key, witness) in &census.witnesses {
        if witness.key != *key {
            return Err(extract_failure(format!(
                "witness key {:?} disagrees with map key {key:?}",
                witness.key
            )));
        }
        if key.encoding == CensusEncoding::Vop3
            && key.name == "v_nop"
            && witness.offset != 0x00
            && witness.offset != 0x0c
        {
            return Err(extract_failure(format!(
                "header VOP3 v_nop witness {:?} has non-header pc {:#x}",
                key, witness.offset
            )));
        }
        if key.encoding == CensusEncoding::Flat {
            if !key.name.starts_with("global_load_") {
                return Err(extract_failure(format!(
                    "non-global_load FLAT witness: {key:?}"
                )));
            }
            if witness
                .words
                .first()
                .is_some_and(|&w0| ((w0 >> 14) & 3) != 2)
            {
                return Err(extract_failure(format!(
                    "FLAT witness {key:?} words do not encode GLOBAL segment"
                )));
            }
        }
    }

    let mut manifest_by_key: BTreeMap<&CellKey, &ManifestEntry> = BTreeMap::new();
    for entry in manifest.entries() {
        if manifest_by_key.insert(&entry.key, entry).is_some() {
            return Err(extract_failure(format!(
                "duplicate manifest key {:?}",
                entry.key
            )));
        }
    }

    for entry in manifest.entries() {
        if !census.witnesses.contains_key(&entry.key) {
            return Err(extract_failure(format!(
                "missing corpus witness for manifest key {:?}",
                entry.key
            )));
        }
    }
    for key in census.witnesses.keys() {
        if !manifest_by_key.contains_key(key) {
            return Err(extract_failure(format!(
                "extra corpus witness not in manifest: {key:?}"
            )));
        }
    }
    if census.witnesses.len() != EXPECTED_CELLS {
        return Err(extract_failure(format!(
            "cell count mismatch: got {}, expected {EXPECTED_CELLS}",
            census.witnesses.len()
        )));
    }

    if census.stage_bits.len() != census.witnesses.len() {
        return Err(extract_failure(format!(
            "stage_bits len {} disagrees with witnesses len {}",
            census.stage_bits.len(),
            census.witnesses.len()
        )));
    }
    for (key, witness) in &census.witnesses {
        let bits = census.stage_bits.get(key).copied().unwrap_or(0);
        if (bits & stage_bit(witness.stage)) == 0 {
            return Err(extract_failure(format!(
                "stage_bits for {key:?} lacks witness stage {:?}",
                witness.stage
            )));
        }
    }

    let mut mnemonic_stages: BTreeMap<&str, u8> = BTreeMap::new();
    for (key, &bits) in &census.stage_bits {
        if is_excluded_key(key).is_none() {
            *mnemonic_stages.entry(key.name.as_str()).or_insert(0) |= bits;
        }
    }

    for entry in manifest.entries() {
        let cell_bits = census.stage_bits.get(&entry.key).copied().unwrap_or(0);
        let mnemonic_bits = mnemonic_stages
            .get(entry.key.name.as_str())
            .copied()
            .unwrap_or(0);
        let expected = expected_route(&entry.key, cell_bits, mnemonic_bits)?;
        if entry.route != expected {
            return Err(extract_failure(format!(
                "route drift for {:?}: manifest={:?}, corpus={:?}",
                entry.key, entry.route, expected
            )));
        }
    }

    Ok(())
}

fn is_excluded_key(key: &CellKey) -> Option<Exclusion> {
    if key.encoding == CensusEncoding::Vop3 && key.name == "v_nop" {
        Some(Exclusion::HeaderVnop)
    } else if key.encoding == CensusEncoding::Mimg
        && matches!(
            key.name.as_str(),
            "image_bvh_intersect_ray" | "image_bvh64_intersect_ray"
        )
    {
        Some(Exclusion::Bvh)
    } else {
        None
    }
}

fn expected_route(key: &CellKey, cell_bits: u8, mnemonic_bits: u8) -> Result<Route, Failure> {
    if let Some(reason) = is_excluded_key(key) {
        return Ok(Route::Excluded(reason));
    }
    if (mnemonic_bits & stage_bit(HwStage::Cs)) != 0 {
        return Ok(Route::Compute);
    }
    if (cell_bits & stage_bit(HwStage::Ps)) != 0 {
        return Ok(Route::Graphics(HwStage::Ps));
    }
    if (cell_bits & stage_bit(HwStage::Vs)) != 0 {
        return Ok(Route::Graphics(HwStage::Vs));
    }
    if (cell_bits & stage_bit(HwStage::Ms)) != 0 {
        return Ok(Route::Graphics(HwStage::Ms));
    }
    Err(extract_failure(format!(
        "no valid hardware stage recorded for {key:?}"
    )))
}

fn map_stage(
    stage: vesuvite_shader::HwStage,
    record_index: usize,
    hash: u64,
) -> Result<HwStage, Failure> {
    match stage {
        vesuvite_shader::HwStage::Cs => Ok(HwStage::Cs),
        vesuvite_shader::HwStage::Vs => Ok(HwStage::Vs),
        vesuvite_shader::HwStage::Ms => Ok(HwStage::Ms),
        vesuvite_shader::HwStage::Ps => Ok(HwStage::Ps),
        other => Err(extract_failure(format!(
            "record {record_index} ({hash:#018x}) has unsupported stage {other:?}"
        ))),
    }
}

fn extract_failure(detail: impl Into<String>) -> Failure {
    Failure {
        phase: FailurePhase::Extract,
        target: None,
        case: None,
        detail: detail.into(),
        is_gpu_fault: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::manifest;
    use crate::{asm, container};

    const S_INST_PREFETCH: u32 = 0x20;
    const S_NOP: u32 = 0x00;

    fn pack_corpus(records: &[&[u8]]) -> Vec<u8> {
        let mut out = CORPUS_MAGIC.to_vec();
        for record in records {
            out.extend_from_slice(&(record.len() as u32).to_le_bytes());
            out.extend_from_slice(record);
        }
        out
    }

    fn header_vnop(payload: u32) -> [u32; 3] {
        [0xd580_0000, 0x0000_00ff, payload]
    }

    fn container_hash(bytes: &[u8]) -> u64 {
        u64::from_be_bytes(
            blake3::hash(bytes).as_bytes()[..8]
                .try_into()
                .expect("8 bytes"),
        )
    }

    fn synthetic_valid_census(manifest: &Manifest) -> Census {
        let mut census = Census {
            programs: EXPECTED_PROGRAMS,
            instructions: EXPECTED_INSTRUCTIONS,
            prefetch_count: EXPECTED_PREFETCH_COUNT,
            prefetch_at_0x18: EXPECTED_PREFETCH_AT_0X18,
            prefetch_at_0x1c: EXPECTED_PREFETCH_AT_0X1C,
            witnesses: BTreeMap::new(),
            stage_bits: BTreeMap::new(),
            encoding_counts: BTreeMap::new(),
        };
        for (idx, entry) in manifest.entries().iter().enumerate() {
            let stage = match entry.route {
                Route::Compute | Route::Excluded(_) => HwStage::Cs,
                Route::Graphics(stage) => stage,
            };
            let words = if entry.key.encoding == CensusEncoding::Flat {
                asm::global(
                    asm::op::GLOBAL_LOAD_DWORD,
                    0,
                    1,
                    u32::from(vesuvite_shader::gfx10::NULL),
                    0,
                )
                .to_vec()
            } else {
                Vec::new()
            };
            let offset = if entry.key.encoding == CensusEncoding::Vop3 && entry.key.name == "v_nop"
            {
                0x00
            } else {
                0x20
            };
            census.witnesses.insert(
                entry.key.clone(),
                Witness {
                    key: entry.key.clone(),
                    opcode: 0,
                    words,
                    stage,
                    wave: Wave::W64,
                    hash: idx as u64 + 1,
                    offset,
                },
            );
            census
                .stage_bits
                .insert(entry.key.clone(), stage_bit(stage));
        }
        census
    }

    #[test]
    fn malformed_vicpshd1_records_are_rejected() {
        let valid = container::container(&[asm::sopp(asm::op::S_ENDPGM, 0)], 64, 0);

        assert!(extract_corpus(b"").is_err());
        assert!(extract_corpus(b"VICPSHD").is_err());
        assert!(extract_corpus(b"BADMAGIC").is_err());

        let mut trunc_len = CORPUS_MAGIC.to_vec();
        trunc_len.extend_from_slice(&[0x10, 0x00]);
        assert!(extract_corpus(&trunc_len).is_err());

        let mut trunc_body = CORPUS_MAGIC.to_vec();
        trunc_body.extend_from_slice(&((valid.len() + 16) as u32).to_le_bytes());
        trunc_body.extend_from_slice(&valid);
        assert!(extract_corpus(&trunc_body).is_err());

        let mut overflow_len = CORPUS_MAGIC.to_vec();
        overflow_len.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(extract_corpus(&overflow_len).is_err());

        let mut trailing_after_record = pack_corpus(&[&valid]);
        trailing_after_record.push(0xaa);
        assert!(extract_corpus(&trailing_after_record).is_err());

        let mut trailing_inside_record = valid.clone();
        trailing_inside_record.extend_from_slice(&[0xde, 0xad]);
        assert!(extract_corpus(&pack_corpus(&[&trailing_inside_record])).is_err());

        let duplicate = pack_corpus(&[&valid, &valid]);
        assert!(extract_corpus(&duplicate).is_err());

        let no_dxil = container::dxbc_with_parts(&[]);
        assert!(extract_corpus(&pack_corpus(&[&no_dxil])).is_err());

        let empty_dxil = container::dxbc_with_parts(&[(b"DXIL", &[0u8; 32])]);
        assert!(extract_corpus(&pack_corpus(&[&empty_dxil])).is_err());

        let parsed_valid = Container::parse(&valid).expect("valid container");
        let valid_dxil = parsed_valid.part(FourCC::DXIL).expect("valid DXIL").data;
        let dup_dxil = container::dxbc_with_parts(&[(b"DXIL", valid_dxil), (b"DXIL", valid_dxil)]);
        let err = extract_corpus(&pack_corpus(&[&dup_dxil])).unwrap_err();
        assert_eq!(err.phase, FailurePhase::Extract);
        assert!(err.detail.contains("multiple DXIL parts"));
    }

    #[test]
    fn extract_corpus_selects_canonical_witness_and_tracks_prefetch_and_header_vnop() {
        let mut code_a = Vec::new();
        code_a.extend_from_slice(&header_vnop(0x1111_1111));
        code_a.extend_from_slice(&header_vnop(0x2222_2222));
        code_a.push(asm::sopp(S_INST_PREFETCH, 0));
        code_a.push(asm::vop2(asm::op::V_ADD_F32, 0, asm::v(1), 2));
        code_a.push(asm::vop2(asm::op::V_ADD_F32, 3, asm::v(4), 5));
        code_a.push(asm::sopp(asm::op::S_ENDPGM, 0));
        let rec_a = container::container(&code_a, 64, 0);

        let mut code_b = Vec::new();
        code_b.extend_from_slice(&header_vnop(0x3333_3333));
        code_b.extend_from_slice(&header_vnop(0x4444_4444));
        code_b.push(asm::sopp(S_NOP, 0));
        code_b.push(asm::sopp(S_INST_PREFETCH, 0));
        code_b.push(asm::vop2(asm::op::V_ADD_F32, 6, asm::v(7), 8));
        code_b.push(asm::sopp(asm::op::S_ENDPGM, 0));
        let rec_b = container::container(&code_b, 64, 0);

        let census_ab = extract_corpus(&pack_corpus(&[&rec_a, &rec_b])).expect("extract ab");
        let census_ba = extract_corpus(&pack_corpus(&[&rec_b, &rec_a])).expect("extract ba");

        assert_eq!(census_ab.programs, 2);
        assert_eq!(census_ab.instructions, 12);
        assert_eq!(census_ab.prefetch_count, 2);
        assert_eq!(census_ab.prefetch_at_0x18, 1);
        assert_eq!(census_ab.prefetch_at_0x1c, 1);
        assert_eq!(
            census_ab.encoding_counts.values().sum::<usize>(),
            census_ab.instructions
        );

        let add_key = CellKey {
            encoding: CensusEncoding::Vop2,
            name: "v_add_f32".to_owned(),
            modifiers: Vec::new(),
        };
        let w_ab = census_ab.witnesses.get(&add_key).expect("add witness ab");
        let w_ba = census_ba.witnesses.get(&add_key).expect("add witness ba");
        assert_eq!(w_ab, w_ba);

        let hash_a = container_hash(&rec_a);
        let hash_b = container_hash(&rec_b);
        if hash_a < hash_b {
            assert_eq!((w_ab.hash, w_ab.offset), (hash_a, 0x1c));
        } else {
            assert_eq!((w_ab.hash, w_ab.offset), (hash_b, 0x20));
        }

        let mut bad_vnop = Vec::new();
        bad_vnop.extend_from_slice(&header_vnop(0xaaaa_aaaa));
        bad_vnop.extend_from_slice(&header_vnop(0xbbbb_bbbb));
        bad_vnop.extend_from_slice(&header_vnop(0xcccc_cccc));
        bad_vnop.push(asm::sopp(asm::op::S_ENDPGM, 0));
        let bad_rec = container::container(&bad_vnop, 64, 0);
        let err = extract_corpus(&pack_corpus(&[&bad_rec])).unwrap_err();
        assert_eq!(err.phase, FailurePhase::Extract);
    }

    #[test]
    fn verify_corpus_against_manifest_checks_keys_counts_flat_vnop_and_routes() {
        let m = manifest();
        let base = synthetic_valid_census(m);
        verify_corpus_against_manifest(&base, m).expect("synthetic pinned census passes");

        let first_key = m.entries()[0].key.clone();
        let mut missing = base.clone();
        missing.witnesses.remove(&first_key);
        missing.stage_bits.remove(&first_key);
        assert!(verify_corpus_against_manifest(&missing, m).is_err());

        let extra_key = CellKey {
            encoding: CensusEncoding::Sopp,
            name: "s_trap".to_owned(),
            modifiers: Vec::new(),
        };
        let extra_witness = Witness {
            key: extra_key.clone(),
            opcode: 0x12,
            words: vec![asm::sopp(0x12, 0)],
            stage: HwStage::Cs,
            wave: Wave::W64,
            hash: 99_999,
            offset: 0x20,
        };
        let mut extra = base.clone();
        extra
            .witnesses
            .insert(extra_key.clone(), extra_witness.clone());
        extra
            .stage_bits
            .insert(extra_key.clone(), stage_bit(HwStage::Cs));
        assert!(verify_corpus_against_manifest(&extra, m).is_err());

        let mut swapped = base.clone();
        swapped.witnesses.remove(&first_key);
        swapped.stage_bits.remove(&first_key);
        swapped.witnesses.insert(extra_key.clone(), extra_witness);
        swapped.stage_bits.insert(extra_key, stage_bit(HwStage::Cs));
        assert!(verify_corpus_against_manifest(&swapped, m).is_err());

        let mut bad_programs = base.clone();
        bad_programs.programs -= 1;
        assert!(verify_corpus_against_manifest(&bad_programs, m).is_err());

        let mut bad_instructions = base.clone();
        bad_instructions.instructions -= 1;
        assert!(verify_corpus_against_manifest(&bad_instructions, m).is_err());

        let mut bad_prefetch = base.clone();
        bad_prefetch.prefetch_count -= 1;
        assert!(verify_corpus_against_manifest(&bad_prefetch, m).is_err());

        let mut bad_prefetch_18 = base.clone();
        bad_prefetch_18.prefetch_at_0x18 -= 1;
        bad_prefetch_18.prefetch_at_0x1c += 1;
        assert!(verify_corpus_against_manifest(&bad_prefetch_18, m).is_err());

        let flat_key = m
            .entries()
            .iter()
            .find(|e| e.key.encoding == CensusEncoding::Flat)
            .expect("flat entry")
            .key
            .clone();
        let mut non_global_words = base.clone();
        non_global_words.witnesses.get_mut(&flat_key).unwrap().words =
            vec![(0x37 << 26) | (0x0c << 18), 0];
        assert!(verify_corpus_against_manifest(&non_global_words, m).is_err());

        let mut non_global_name = base.clone();
        let bad_flat_key = CellKey {
            encoding: CensusEncoding::Flat,
            name: "flat_load_dword".to_owned(),
            modifiers: Vec::new(),
        };
        non_global_name.witnesses.remove(&flat_key);
        non_global_name.stage_bits.remove(&flat_key);
        non_global_name.witnesses.insert(
            bad_flat_key.clone(),
            Witness {
                key: bad_flat_key.clone(),
                opcode: 0x0c,
                words: vec![(0x37 << 26) | (0x0c << 18), 0],
                stage: HwStage::Cs,
                wave: Wave::W64,
                hash: 1,
                offset: 0x20,
            },
        );
        non_global_name
            .stage_bits
            .insert(bad_flat_key, stage_bit(HwStage::Cs));
        assert!(verify_corpus_against_manifest(&non_global_name, m).is_err());

        let vnop_key = m
            .entries()
            .iter()
            .find(|e| e.route == Route::Excluded(Exclusion::HeaderVnop))
            .expect("header vnop entry")
            .key
            .clone();
        let mut bad_vnop_pc = base.clone();
        bad_vnop_pc.witnesses.get_mut(&vnop_key).unwrap().offset = 0x18;
        assert!(verify_corpus_against_manifest(&bad_vnop_pc, m).is_err());

        let ps_key = m
            .entries()
            .iter()
            .find(|e| e.route == Route::Graphics(HwStage::Ps))
            .expect("ps entry")
            .key
            .clone();
        let mut route_drift_ps = base.clone();
        *route_drift_ps.stage_bits.get_mut(&ps_key).unwrap() |= stage_bit(HwStage::Cs);
        assert!(verify_corpus_against_manifest(&route_drift_ps, m).is_err());

        let cs_key = m
            .entries()
            .iter()
            .find(|e| e.key.name == "ds_add_u32")
            .expect("compute ds_add_u32 entry")
            .key
            .clone();
        let mut route_drift_cs = base.clone();
        route_drift_cs.witnesses.get_mut(&cs_key).unwrap().stage = HwStage::Ps;
        *route_drift_cs.stage_bits.get_mut(&cs_key).unwrap() = stage_bit(HwStage::Ps);
        assert!(verify_corpus_against_manifest(&route_drift_cs, m).is_err());

        let vs_key = m
            .entries()
            .iter()
            .find(|e| e.key.name == "s_swappc_b64")
            .expect("vs swappc entry")
            .key
            .clone();
        let mut route_drift_vs = base.clone();
        route_drift_vs.witnesses.get_mut(&vs_key).unwrap().stage = HwStage::Ms;
        *route_drift_vs.stage_bits.get_mut(&vs_key).unwrap() = stage_bit(HwStage::Ms);
        assert!(verify_corpus_against_manifest(&route_drift_vs, m).is_err());
    }
}
