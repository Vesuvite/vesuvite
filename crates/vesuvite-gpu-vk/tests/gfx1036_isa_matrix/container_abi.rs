use std::collections::{BTreeMap, BTreeSet};

use vesuvite_shader::gfx10::{self, Fields, Operand};
use vesuvite_shader::native::{self, ExportPatch, NativeProgram, StageIo};
use vesuvite_shader::{Container, FourCC};

use super::container::{LDS_GRANULE, dxbc_with_parts};
use super::resources::{root_user_data, validate_resource_plan, validate_root_user_sgprs};
use super::types::*;

const RECORD: usize = 0x80;
const STAGE: usize = RECORD + 0x54;
const PATCHES: usize = 0x14c;
const PATCH_SIZE: usize = 404;
const GENERIC: u8 = 6;

fn error(detail: impl Into<String>) -> Failure {
    Failure {
        phase: FailurePhase::Generate,
        target: None,
        case: None,
        detail: detail.into(),
        is_gpu_fault: false,
    }
}

fn put32(data: &mut [u8], at: usize, value: u32) {
    data[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put64(data: &mut [u8], at: usize, value: u64) {
    data[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn dxil(payload: &[u8]) -> Vec<u8> {
    let mut fssm = b"FSSM".to_vec();
    fssm.extend(0x101u32.to_le_bytes());
    fssm.extend((payload.len() as u64).to_le_bytes());
    fssm.extend(payload);

    let mut zlib = vec![0x78, 0x01];
    let mut blocks = fssm.chunks(u16::MAX as usize).peekable();
    let (mut a, mut b) = (1u32, 0u32);
    while let Some(block) = blocks.next() {
        let n = block.len() as u16;
        zlib.push(u8::from(blocks.peek().is_none()));
        zlib.extend(n.to_le_bytes());
        zlib.extend((!n).to_le_bytes());
        zlib.extend(block);
        for &byte in block {
            a = (a + u32::from(byte)) % 65521;
            b = (b + a) % 65521;
        }
    }
    zlib.extend(((b << 16) | a).to_be_bytes());
    let mut data = vec![0; 0x18];
    data.extend(b"XDAT");
    for word in [1, 0x24, 0x0d, 0x30, 24 + zlib.len() as u32] {
        data.extend(word.to_le_bytes());
    }
    data.extend(b"XBCH");
    data.extend(3u32.to_le_bytes());
    data.extend((zlib.len() as u64).to_le_bytes());
    data.extend((fssm.len() as u64).to_le_bytes());
    data.extend(zlib);
    data
}

pub(super) fn parse(data: &[u8]) -> Result<NativeProgram, Failure> {
    let malformed = |e: vesuvite_shader::ShaderError| error(format!("generated shader: {e}"));
    let container = Container::parse(data).map_err(malformed)?;
    let part = container
        .part(FourCC::DXIL)
        .ok_or_else(|| error("missing DXIL"))?;
    let [program]: [NativeProgram; 1] = native::native_programs(part.data)
        .map_err(malformed)?
        .try_into()
        .map_err(|_| error("expected exactly one native stage"))?;
    Ok(program)
}

pub(crate) fn apply_export_patches(native: &NativeProgram) -> Vec<u8> {
    let mut code = native.code.clone();
    if let StageIo::Ps { patches, .. } = &native.io {
        for p in patches {
            let at = p.offset as usize * 4;
            for (i, word) in p.code.iter().enumerate() {
                code[at + 4 * i..at + 4 * i + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
    }
    code
}

fn used_entry(
    kind: u8,
    root: u8,
    offset: u32,
    stride: u32,
    dwords: u8,
    user_data: u8,
    slot: u8,
) -> [u8; 20] {
    let mut entry = [0; 20];
    entry[0] = kind;
    entry[1] = root;
    put32(&mut entry, 4, offset);
    put32(&mut entry, 12, stride);
    entry[16..19].copy_from_slice(&[dwords, user_data, slot]);
    entry
}

fn write_roots(
    payload: &mut Vec<u8>,
    plan: &ResourcePlan,
    user_count: u8,
    fetch: Option<u8>,
) -> Result<(), Failure> {
    validate_resource_plan(plan)?;
    validate_root_user_sgprs(plan, user_count)?;
    if fetch.is_some_and(|pair| pair >= 104 || pair % 2 != 0) {
        return Err(error("invalid VS fetch SGPR pair"));
    }
    let layout_at = payload.len();
    let mut used = Vec::new();
    let buffer = |id| {
        plan.buffers
            .iter()
            .find(|b| b.id == id)
            .ok_or_else(|| error(format!("missing {id:?}")))
    };
    for arg in &plan.root_args {
        let (user_data, count) = root_user_data(arg)?;
        if fetch.is_some_and(|pair| pair < user_data + count && user_data < pair + 2) {
            return Err(error("root layout overlaps VS fetch SGPR pair"));
        }
        let (root, slot) = match arg {
            RootArg::Constants { slot, .. } => (0, slot),
            RootArg::BufferBda {
                slot,
                buffer: id,
                kind,
            } => {
                used.push(used_entry(
                    *kind as u8,
                    1,
                    0,
                    buffer(*id)?.stride,
                    4,
                    user_data,
                    slot.0 as u8,
                ));
                (1, slot)
            }
            RootArg::GuestTable { slot, base_entry } => {
                for binding in &plan.table_bindings {
                    let (kind, stride, dwords) = match binding.target {
                        HeapTarget::Buffer(id) => {
                            let b = buffer(id)?;
                            let kind = match b.usage {
                                BufferUsage::OutputUav
                                | BufferUsage::StorageReadWrite
                                | BufferUsage::TypedReadWrite => 3,
                                BufferUsage::InputCbv => 2,
                                _ => 0,
                            };
                            (kind, b.stride, 4)
                        }
                        HeapTarget::Image(id) => {
                            let image = plan
                                .images
                                .iter()
                                .find(|i| i.id == id)
                                .ok_or_else(|| error(format!("missing {id:?}")))?;
                            (if image.storage { 3 } else { 0 }, 0, 8)
                        }
                    };
                    let offset = (binding.entry.0 - base_entry.0) * 8;
                    used.push(used_entry(
                        kind,
                        3,
                        offset,
                        stride,
                        dwords,
                        user_data,
                        slot.0 as u8,
                    ));
                }
                (3, slot)
            }
        };
        let mut row = [0; 20];
        put32(&mut row, 0, root);
        put32(&mut row, 8, u32::from(count));
        row[16..18].copy_from_slice(&[user_data, slot.0 as u8]);
        payload.extend(row);
    }
    let used_at = payload.len();
    put64(payload, RECORD + 0x28, layout_at as u64);
    put64(payload, RECORD + 0x30, used_at as u64);
    put32(payload, RECORD + 0x38, plan.root_args.len() as u32);
    put32(payload, RECORD + 0x3c, used.len() as u32);
    payload.extend(used.into_iter().flatten());
    Ok(())
}

fn write_patches(
    stage: &mut [u8],
    patches: &[ExportPatch],
    code_len: usize,
) -> Result<(), Failure> {
    let size = patches.first().map_or(0, |p| p.code.len());
    put32(stage, 0x148, size as u32);
    for mrt in 0..8 {
        put32(stage, PATCHES + mrt * PATCH_SIZE, u32::MAX);
    }
    let mut mrts = BTreeSet::new();
    let mut sites = BTreeSet::new();
    for patch in patches {
        let start = patch.offset as usize;
        if !(1..=10).contains(&size)
            || patch.code.len() != size
            || start + size > code_len
            || patch.mrt >= 8
            || !mrts.insert(patch.mrt)
            || !(start..start + size).all(|i| sites.insert(i))
        {
            return Err(error(format!("invalid export patch for MRT {}", patch.mrt)));
        }
        let at = PATCHES + usize::from(patch.mrt) * PATCH_SIZE;
        put32(stage, at, patch.offset);
        for (i, &word) in patch.code.iter().enumerate() {
            put32(stage, at + 4 + (9 * 10 + i) * 4, word);
        }
    }
    Ok(())
}

struct IndexedSigRow {
    name: &'static str,
    index: u32,
    sys_val: u32,
    comp: u32,
    reg: u32,
    mask: u8,
}

fn sig_part_indexed(rows: &[IndexedSigRow]) -> Vec<u8> {
    const HEADER: usize = 8;
    const ENTRY: usize = 32;
    let mut names = Vec::new();
    let mut part = Vec::new();
    part.extend_from_slice(&(rows.len() as u32).to_le_bytes());
    part.extend_from_slice(&(HEADER as u32).to_le_bytes());
    for row in rows {
        let name_at = HEADER + ENTRY * rows.len() + names.len();
        names.extend_from_slice(row.name.as_bytes());
        names.push(0);
        part.extend_from_slice(&0u32.to_le_bytes());
        part.extend_from_slice(&(name_at as u32).to_le_bytes());
        part.extend_from_slice(&row.index.to_le_bytes());
        part.extend_from_slice(&row.sys_val.to_le_bytes());
        part.extend_from_slice(&row.comp.to_le_bytes());
        part.extend_from_slice(&row.reg.to_le_bytes());
        part.extend_from_slice(&[row.mask, row.mask, 0, 0]);
        part.extend_from_slice(&0u32.to_le_bytes());
    }
    part.extend_from_slice(&names);
    part
}

#[derive(Default)]
struct Signatures {
    inputs: Vec<IndexedSigRow>,
    outputs: Vec<IndexedSigRow>,
}

fn float4(name: &'static str, index: u32, reg: u32) -> IndexedSigRow {
    IndexedSigRow {
        name,
        index,
        sys_val: 0,
        comp: 3,
        reg,
        mask: 15,
    }
}

fn write_vertex(
    stage: &mut [u8],
    sig: &mut Signatures,
    inputs: &[VertexInput],
    instructions: &[gfx10::Instruction],
    wave64: bool,
) -> Result<(), Failure> {
    let mut locations = BTreeSet::new();
    for attr in inputs.iter().flat_map(|v| &v.attributes) {
        if attr.location >= 32
            || attr.format != ash::vk::Format::R32G32B32A32_SFLOAT
            || !locations.insert(attr.location)
        {
            return Err(error(
                "expected distinct VS float4 attributes at locations 0..32",
            ));
        }
    }
    for (i, loc) in locations.into_iter().enumerate() {
        let at = 0x24 + i * 5;
        stage[at..at + 5].copy_from_slice(&[GENERIC, loc as u8, 15, 4 + 4 * i as u8, 3]);
        sig.inputs.push(float4("TEXCOORD", loc, loc));
    }
    put32(stage, 0xc4, sig.inputs.len() as u32);
    sig.outputs.push(IndexedSigRow {
        sys_val: 1,
        ..float4("SV_Position", 0, 0)
    });
    let mut params = BTreeSet::new();
    for inst in instructions {
        if let Fields::Exp {
            target: target @ 32..=63,
            ..
        } = inst.fields(wave64)
        {
            params.insert(target - 32);
        }
    }
    for (i, param) in params.iter().copied().enumerate() {
        let row = param + 1;
        let at = 0xc8 + 6 * i;
        stage[at..at + 6].copy_from_slice(&[GENERIC, row, param, row, param, 0]);
        sig.outputs
            .push(float4("TEXCOORD", u32::from(param), u32::from(row)));
    }
    put32(stage, 0x188, params.len() as u32);
    Ok(())
}

fn write_pixel(
    stage: &mut [u8],
    sig: &mut Signatures,
    instructions: &[gfx10::Instruction],
    wave64: bool,
) -> Result<(), Failure> {
    let mut attrs = BTreeMap::new();
    let mut targets = BTreeSet::new();
    let mut depth = false;
    for inst in instructions {
        let attr = match inst.fields(wave64) {
            Fields::Vintrp { attr, .. } => Some(attr),
            Fields::Valu(v) => v.src.first().copied(),
            Fields::Exp {
                target: target @ 0..=7,
                ..
            } => {
                targets.insert(target);
                None
            }
            Fields::Exp { target: 8, .. } => {
                depth = true;
                None
            }
            _ => None,
        };
        if let Some(Operand::Attr { index, .. }) = attr {
            if index >= 32 {
                return Err(error("pixel attribute exceeds FSSM limits"));
            }
            let (flat, half) = match inst.name() {
                Some("v_interp_mov_f32") => (1u8, 0u8),
                Some("v_interp_p1_f32" | "v_interp_p2_f32") => (0u8, 0u8),
                Some(
                    "v_interp_p1ll_f16"
                    | "v_interp_p1lv_f16"
                    | "v_interp_p2_f16"
                    | "v_interp_p2_legacy_f16",
                ) => (0u8, 1u8 << 3),
                other => {
                    return Err(error(format!(
                        "unsupported interpolation opcode {} ({other:?})",
                        inst.opcode
                    )));
                }
            };
            *attrs.entry(index).or_insert(0u8) |= flat | half;
        }
    }
    for (i, (&attr, &flags)) in attrs.iter().enumerate() {
        let at = 0x24 + 8 * i;
        stage[at..at + 8].copy_from_slice(&[GENERIC, attr, 15, attr, 0, 0, attr, flags]);
        sig.inputs
            .push(float4("TEXCOORD", u32::from(attr), u32::from(attr)));
    }
    put32(stage, 0x124, attrs.len() as u32);
    if attrs.values().any(|flags| flags & 1 == 0) {
        put32(stage, 0x134, 1 << 1);
    }
    for target in targets {
        sig.outputs.push(IndexedSigRow {
            name: "SV_Target",
            index: u32::from(target),
            sys_val: 64,
            comp: 1,
            reg: u32::from(target),
            mask: 15,
        });
    }
    if depth {
        put32(stage, 0x138, 1);
        sig.outputs.push(IndexedSigRow {
            name: "SV_Depth",
            index: 0,
            sys_val: 65,
            comp: 3,
            reg: u32::MAX,
            mask: 1,
        });
    }
    Ok(())
}

pub fn wrap_compute(
    code: &[u32],
    launch: &Launch,
    resources: &ResourcePlan,
) -> Result<Vec<u8>, Failure> {
    wrap(HwStage::Cs, code, launch, resources, None, &[], &[])
}

pub fn wrap_graphics_stage(
    stage: HwStage,
    code: &[u32],
    launch: &Launch,
    resources: &ResourcePlan,
    fetch_sgpr_pair: Option<u8>,
    vertex_inputs: &[VertexInput],
    export_patches: &[ExportPatch],
) -> Result<Vec<u8>, Failure> {
    if stage == HwStage::Cs
        || stage != HwStage::Vs && (fetch_sgpr_pair.is_some() || !vertex_inputs.is_empty())
        || stage != HwStage::Ps && !export_patches.is_empty()
    {
        return Err(error("incompatible graphics stage metadata"));
    }
    wrap(
        stage,
        code,
        launch,
        resources,
        fetch_sgpr_pair,
        vertex_inputs,
        export_patches,
    )
}

fn wrap(
    stage: HwStage,
    code: &[u32],
    launch: &Launch,
    resources: &ResourcePlan,
    fetch: Option<u8>,
    inputs: &[VertexInput],
    patches: &[ExportPatch],
) -> Result<Vec<u8>, Failure> {
    if code.is_empty()
        || code.len() > (16 << 20) / 4
        || launch.vgpr_count > 256
        || launch.sgpr_count > 255
    {
        return Err(error("invalid FSSM code size or register counts"));
    }
    let (slot, size, expected) = match stage {
        HwStage::Cs => (0x60, 0x34, native::HwStage::Cs),
        HwStage::Vs => (0x28, 0x18c, native::HwStage::Vs),
        HwStage::Ms => (0x48, 0x45c, native::HwStage::Ms),
        HwStage::Ps => (0x30, PATCHES + 8 * PATCH_SIZE, native::HwStage::Ps),
    };
    let code_bytes: Vec<_> = code.iter().copied().flat_map(u32::to_le_bytes).collect();
    let mut p = vec![0; STAGE + size];
    put64(&mut p, 0, 6);
    for at in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        put64(
            &mut p,
            at,
            if at == slot {
                RECORD as u64
            } else {
                0xdead_beef_dead_beef
            },
        );
    }
    let wave64 = launch.guest_wave == Wave::W64;
    let mut flags = u32::from(!wave64) << 5;
    if let Some(pair) = fetch {
        flags |= (u32::from(pair) << 24) | (1 << 2);
        put32(&mut p, RECORD + 0x18, u32::from(pair));
    }
    if stage == HwStage::Ps {
        flags |= u32::from(launch.user_sgpr_count) << 16;
    }
    put32(&mut p, RECORD + 0x14, flags);
    put32(&mut p, RECORD + 0x4c, launch.lds_bytes);
    put32(
        &mut p,
        RECORD + 0x50,
        u32::from(launch.vgpr_count) | (u32::from(launch.sgpr_count) << 20),
    );
    let mut sig = Signatures::default();
    let data = &mut p[STAGE..];
    let threads = launch.threads.into_iter().fold(1, u32::saturating_mul);
    let rsrc2 =
        (u32::from(launch.user_sgpr_count) << 1) | (launch.lds_bytes.div_ceil(LDS_GRANULE) << 15);
    if stage == HwStage::Cs {
        if launch.user_sgpr_count > 16 || launch.lds_bytes > 65536 || !(1..=1024).contains(&threads)
        {
            return Err(error("invalid compute geometry, LDS or user SGPR count"));
        }
        put32(data, 0x24, rsrc2);
        for (i, t) in launch.threads.into_iter().enumerate() {
            put32(data, 0x28 + 4 * i, t);
        }
    } else {
        let insts = gfx10::decode(&code_bytes).map_err(|e| error(format!("graphics ISA: {e}")))?;
        if stage == HwStage::Ps {
            write_pixel(data, &mut sig, &insts, wave64)?;
            write_patches(data, patches, code.len())?;
        } else {
            write_vertex(data, &mut sig, inputs, &insts, wave64)?;
            if fetch.is_some() && sig.inputs.is_empty() {
                return Err(error("fetch shader has no float4 inputs"));
            }
            if stage == HwStage::Ms {
                if !(1..=1024).contains(&threads) {
                    return Err(error("invalid mesh thread count"));
                }
                data[0x448..0x44a].copy_from_slice(&(threads as u16).to_le_bytes());
                data[0x44a..0x450].copy_from_slice(&[3, 0, 1, 0, launch.user_sgpr_count, 2]);
            }
        }
    }
    write_roots(&mut p, resources, launch.user_sgpr_count, fetch)?;
    let code_at = p.len();
    put64(&mut p, RECORD, code_at as u64);
    put64(&mut p, RECORD + 8, code_bytes.len() as u64);
    p.extend_from_slice(&code_bytes);

    let dxil = dxil(&p);
    let isg = sig_part_indexed(&sig.inputs);
    let osg = sig_part_indexed(&sig.outputs);
    let mut parts: Vec<(&[u8; 4], &[u8])> = Vec::new();
    if !sig.inputs.is_empty() {
        parts.push((b"ISG1", &isg));
    }
    if !sig.outputs.is_empty() {
        parts.push((b"OSG1", &osg));
    }
    parts.push((b"DXIL", &dxil));
    let bytes = dxbc_with_parts(&parts);
    let native = parse(&bytes)?;
    let io_ok = match &native.io {
        StageIo::Cs(cs) => cs.threads == launch.threads && cs.rsrc2 == rsrc2,
        StageIo::Vs {
            inputs, fetch_sgpr, ..
        } => *fetch_sgpr == fetch && inputs.len() == sig.inputs.len(),
        StageIo::Ms(ms) => ms.threads == threads && ms.lds_bytes == launch.lds_bytes,
        StageIo::Ps {
            patches: actual, ..
        } => {
            native.ps_user_sgprs() == Some(launch.user_sgpr_count)
                && actual.len() == patches.len()
                && patches.iter().all(|p| actual.contains(p))
        }
        StageIo::None => false,
    };
    if native.code != code_bytes
        || native.wave64 != wave64
        || native.stage != expected
        || native.vgprs != launch.vgpr_count
        || !io_ok
    {
        return Err(error(format!(
            "FSSM {stage:?} round trip disagrees with launch or code"
        )));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asm::{self, Asm};
    use vesuvite_shader::{ResourceType, RootType};

    fn launch(wave: Wave) -> Launch {
        Launch {
            guest_wave: wave,
            threads: [wave.lanes(), 1, 1],
            groups: [1; 3],
            vgpr_count: 64,
            sgpr_count: 48,
            lds_bytes: 0,
            user_sgpr_count: 16,
            float_mode: RAW_FLOAT_MODE,
            dx10_clamp: RAW_DX10_CLAMP,
            ieee_mode: RAW_IEEE_MODE,
        }
    }

    #[test]
    fn variable_layout_and_multi_block_fssm_round_trip_both_waves() {
        let buffer = |id, usage| BufferSpec {
            id: BufferId(id),
            name: String::new(),
            usage,
            stride: 0,
            num_records: 16,
            format: 20,
            oob_select: 3,
            init_bytes: vec![0; 16],
            guard_tail_bytes: 0,
            readback: false,
        };
        let plan = ResourcePlan {
            root_args: vec![
                RootArg::Constants {
                    slot: RootSlot(0),
                    words: vec![0; 4],
                },
                RootArg::BufferBda {
                    slot: RootSlot(1),
                    buffer: BufferId(1),
                    kind: 3,
                },
                RootArg::BufferBda {
                    slot: RootSlot(2),
                    buffer: BufferId(2),
                    kind: 2,
                },
                RootArg::GuestTable {
                    slot: RootSlot(3),
                    base_entry: HeapEntry(TABLE_ENTRY_BASE),
                },
                RootArg::Constants {
                    slot: RootSlot(4),
                    words: vec![1, 2, 3],
                },
            ],
            buffers: vec![
                buffer(1, BufferUsage::OutputUav),
                buffer(2, BufferUsage::InputCbv),
                buffer(3, BufferUsage::StorageReadOnly),
            ],
            table_bindings: vec![HeapTableBinding {
                entry: HeapEntry(TABLE_ENTRY_BASE + 2),
                slot: HeapSlot(LIVE_HEAP_SLOT),
                target: HeapTarget::Buffer(BufferId(3)),
            }],
            ..Default::default()
        };
        let mut code = vec![0xbf80_0000; 32768];
        code.extend(Asm::new().finish());
        for wave in [Wave::W32, Wave::W64] {
            let mut l = launch(wave);
            l.threads = [8, 4, 2];
            l.lds_bytes = 513;
            let bytes = wrap_compute(&code, &l, &plan).unwrap();
            let p = parse(&bytes).unwrap();
            assert_eq!(p.wave64, wave == Wave::W64);
            assert_eq!(
                p.io,
                StageIo::Cs(native::ComputeIo {
                    rsrc2: (16 << 1) | (2 << 15),
                    threads: [8, 4, 2]
                })
            );
            let layout: Vec<_> = p
                .layout
                .iter()
                .map(|r| (r.root, r.slot, r.user_data, r.sgprs))
                .collect();
            assert_eq!(
                layout,
                [
                    (RootType::Constants, 0, 0, 4),
                    (RootType::Descriptor, 1, 4, 2),
                    (RootType::Descriptor, 2, 6, 2),
                    (RootType::Table, 3, 8, 1),
                    (RootType::Constants, 4, 12, 3),
                ]
            );
            let used: Vec<_> = p
                .resources()
                .map(|u| (u.kind, u.root, u.user_data, u.table_offset_dwords))
                .collect();
            assert_eq!(
                used,
                [
                    (ResourceType::Uav, RootType::Descriptor, 4, 0),
                    (ResourceType::Cbv, RootType::Descriptor, 6, 0),
                    (ResourceType::Srv, RootType::Table, 8, 16),
                ]
            );
        }
    }

    #[test]
    fn sparse_roots_preserve_register_holes_and_reject_invalid_slots() {
        let mut plan = ResourcePlan::default();
        plan.root_args.push(RootArg::Constants {
            slot: RootSlot(4),
            words: vec![5],
        });
        let code = Asm::new().finish();
        let mut l = launch(Wave::W32);
        let p = parse(&wrap_compute(&code, &l, &plan).unwrap()).unwrap();
        assert_eq!((p.layout[0].user_data, p.layout[0].sgprs), (12, 1));
        l.user_sgpr_count = 12;
        assert!(wrap_compute(&code, &l, &plan).is_err());
        let bda = RootArg::BufferBda {
            slot: RootSlot(4),
            buffer: BufferId(0),
            kind: 3,
        };
        assert_eq!(root_user_data(&bda).unwrap(), (12, 2));
        for (slot, n) in [(0, 0), (4, 5), (2, 1), (5, 4)] {
            assert!(
                root_user_data(&RootArg::Constants {
                    slot: RootSlot(slot),
                    words: vec![0; n]
                })
                .is_err()
            );
        }
    }

    #[test]
    fn fetch_pair_and_float4_signature_reach_the_native_vertex_record() {
        let v = frozen_vectors().fetch;
        let vertex = VertexInput {
            bindings: vec![v.binding],
            attributes: vec![v.attribute],
            vertex_count: 3,
            ..Default::default()
        };
        let mut asm = Asm::new();
        asm.push(v.tested[0])
            .push2(asm::exp(asm::EXP_PARAM0, [4, 5, 6, 7], 15, false, false))
            .push2(asm::exp(asm::EXP_POS0, [4, 5, 6, 7], 15, true, false));
        let code = asm.finish();
        let build = |pair| {
            wrap_graphics_stage(
                HwStage::Vs,
                &code,
                &launch(Wave::W32),
                &ResourcePlan::default(),
                Some(pair),
                std::slice::from_ref(&vertex),
                &[],
            )
        };
        let bytes = build(v.fetch_sgpr).unwrap();
        let parsed = Container::parse(&bytes).unwrap();
        assert_eq!(
            parsed.part(FourCC::ISG1).unwrap().data,
            sig_part_indexed(&[float4("TEXCOORD", 0, 0)])
        );
        let StageIo::Vs {
            inputs,
            outputs,
            fetch_sgpr,
        } = parse(&bytes).unwrap().io
        else {
            panic!()
        };
        assert_eq!(fetch_sgpr, Some(4));
        assert_eq!(
            inputs,
            [native::VsInput {
                usage: native::Usage::Generic,
                row: 0,
                mask: 15,
                vgpr: 4
            }]
        );
        assert_eq!((outputs[0].param, outputs[0].row), (0, 1));
        assert!(build(5).is_err());
        let resources = ResourcePlan {
            root_args: vec![RootArg::Constants {
                slot: RootSlot(0),
                words: vec![1; 4],
            }],
            ..Default::default()
        };
        assert!(
            wrap_graphics_stage(
                HwStage::Vs,
                &code,
                &launch(Wave::W32),
                &resources,
                Some(2),
                &[vertex],
                &[]
            )
            .is_err()
        );
    }

    #[test]
    fn pixel_patch_keeps_original_code_and_substitutes_full_export() {
        let full = asm::exp(0, [0, 1, 2, 3], 15, true, true);
        let mut asm = Asm::new();
        asm.push(0xc810_0000)
            .push(0xc811_0001)
            .push2([full[0] | (1 << 10), 0x0100]);
        let code = asm.finish();
        let patch = ExportPatch {
            mrt: 0,
            offset: 2,
            code: full.to_vec(),
        };
        let build = |patches: &[ExportPatch]| {
            wrap_graphics_stage(
                HwStage::Ps,
                &code,
                &launch(Wave::W64),
                &ResourcePlan::default(),
                None,
                &[],
                patches,
            )
        };
        let ps = parse(&build(std::slice::from_ref(&patch)).unwrap()).unwrap();
        let StageIo::Ps {
            inputs,
            input_addr,
            patches,
            ..
        } = &ps.io
        else {
            panic!()
        };
        assert_eq!((*input_addr, inputs[0].attr), (2, 0));
        assert_eq!(patches.as_slice(), std::slice::from_ref(&patch));
        assert_eq!(ps.code[8..12], code[2].to_le_bytes());
        assert_eq!(apply_export_patches(&ps)[8..12], full[0].to_le_bytes());
        assert!(build(&[patch.clone(), patch]).is_err());
    }

    #[test]
    fn mesh_launch_encodes_one_triangle() {
        let launch = launch(Wave::W64);
        let code = Asm::new().finish();
        let bytes = wrap_graphics_stage(
            HwStage::Ms,
            &code,
            &launch,
            &ResourcePlan::default(),
            None,
            &[],
            &[],
        )
        .unwrap();
        let StageIo::Ms(ms) = parse(&bytes).unwrap().io else {
            panic!()
        };
        assert_eq!(
            (ms.threads, ms.max_vertices, ms.max_primitives, ms.topology),
            (64, 3, 1, 2)
        );
    }

    #[test]
    fn distinct_varyings_carry_semantic_indices_and_invalid_vintrp_is_rejected() {
        let mut vs_asm = Asm::new();
        vs_asm
            .push(asm::vop1(asm::op::V_MOV_B32, 8, asm::INLINE_ONE_F))
            .push2(asm::exp(asm::EXP_POS0, [8, 8, 8, 8], 15, true, false))
            .push2(asm::exp(asm::EXP_PARAM0, [8, 8, 8, 8], 15, false, false))
            .push2(asm::exp(
                asm::EXP_PARAM0 + 1,
                [8, 8, 8, 8],
                15,
                false,
                false,
            ));
        let vs_code = vs_asm.finish();
        let vs_bytes = wrap_graphics_stage(
            HwStage::Vs,
            &vs_code,
            &launch(Wave::W64),
            &ResourcePlan::default(),
            None,
            &[],
            &[],
        )
        .unwrap();

        let mut ps_asm = Asm::new();
        ps_asm
            .push(0xc800_0400 | (32 << 18))
            .push(0xc801_0401 | (32 << 18))
            .push2(asm::exp(asm::EXP_MRT0, [32, 32, 32, 32], 15, true, true));
        let ps_code = ps_asm.finish();
        let ps_bytes = wrap_graphics_stage(
            HwStage::Ps,
            &ps_code,
            &launch(Wave::W64),
            &ResourcePlan::default(),
            None,
            &[],
            &[],
        )
        .unwrap();

        let translate = |bytes: &[u8]| {
            crate::selector::translate(bytes, Default::default(), 64)
                .unwrap()
                .translated
                .shader
        };
        let vs_spv = translate(&vs_bytes);
        let ps_spv = translate(&ps_bytes);
        let vs_tc: Vec<_> = vs_spv
            .output_semantics
            .iter()
            .filter(|o| o.kind == 0 && o.name == "TEXCOORD")
            .collect();
        assert_eq!(vs_tc.len(), 2);
        assert_eq!(vs_tc[0].index, 0);
        assert_eq!(vs_tc[1].index, 1);
        let ps_tc: Vec<_> = ps_spv
            .input_semantics
            .iter()
            .filter(|i| i.kind == 0 && i.name == "TEXCOORD")
            .collect();
        assert_eq!(ps_tc.len(), 1);
        assert_eq!(ps_tc[0].index, 1);
        let linked = vesuvite_shader::emit_spirv::link_stage_io(
            &vs_spv.spirv,
            &vs_spv.output_semantics,
            &ps_spv.spirv,
            &ps_spv.input_semantics,
        )
        .unwrap();
        if let Some(patched) = linked {
            let loc = patched.windows(4).find_map(|w| {
                (w[0] == ((4 << 16) | 71) && w[1] == ps_tc[0].var_id && w[2] == 30).then_some(w[3])
            });
            assert_eq!(loc, Some(vs_tc[1].location));
        } else {
            assert_eq!(ps_tc[0].location, vs_tc[1].location);
        }

        let mut bad_vintrp = Asm::new();
        bad_vintrp
            .push(0xc803_0000)
            .push2(asm::exp(asm::EXP_MRT0, [0, 0, 0, 0], 15, true, true));
        let err = wrap_graphics_stage(
            HwStage::Ps,
            &bad_vintrp.finish(),
            &launch(Wave::W64),
            &ResourcePlan::default(),
            None,
            &[],
            &[],
        )
        .unwrap_err();
        assert!(err.detail.contains("unsupported interpolation opcode"));
    }
}
