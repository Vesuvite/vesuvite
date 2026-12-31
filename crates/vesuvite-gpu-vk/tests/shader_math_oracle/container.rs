//! Wraps GFX10 compute, mesh, vertex and pixel code in the console FSSM/XBCH/DXBC container `vesuvite_shader` reads.

pub const USER_CONSTANTS: usize = 4;
pub const UAV_SGPR: u32 = 4;
pub const CBV_SGPR: u32 = 6;
pub const LDS_GRANULE: u32 = 512;

const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
const STAGE_SLOTS: [usize; 8] = [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60];
const SLOT_VS: usize = 0x28;
const SLOT_PS: usize = 0x30;
const SLOT_MS: usize = 0x48;
const SLOT_CS: usize = 0x60;
const REC: usize = 0x80;
const STAGE: usize = REC + 0x54;
const VGPRS: u32 = 64;
const ROOT_CONSTANTS: u32 = 0;
const ROOT_DESCRIPTOR: u32 = 1;
const KIND_CBV: u8 = 2;
const KIND_UAV: u8 = 3;
const SV_POSITION: u32 = 1;
const SV_TARGET: u32 = 64;
const COMP_U32: u32 = 1;
const COMP_F32: u32 = 3;
const PS_PATCH_BYTES: usize = 404;
const PS_PATCHES: usize = 8;
const EXPORT_USAGE_GENERIC: u8 = 6;
const PRIMITIVE_PARAM: u8 = 0x80;

struct Frame {
    slot: usize,
    layout: usize,
    used: usize,
    code: usize,
}

const CS_FRAME: Frame = Frame { slot: SLOT_CS, layout: 0x140, used: 0x180, code: 0x200 };
const MS_FRAME: Frame = Frame { slot: SLOT_MS, layout: 0x580, used: 0x5c0, code: 0x600 };
const VS_FRAME: Frame = Frame { slot: SLOT_VS, layout: 0x280, used: 0x2c0, code: 0x300 };
const PS_FRAME: Frame = Frame { slot: SLOT_PS, layout: 0xf00, used: 0xf40, code: 0xf80 };

#[derive(Clone, Copy, Debug)]
pub struct SigRow {
    pub name: &'static str,
    pub sys_val: u32,
    pub comp: u32,
    pub reg: u32,
    pub mask: u8,
}

fn put32(v: &mut [u8], at: usize, x: u32) {
    v[at..at + 4].copy_from_slice(&x.to_le_bytes());
}

fn put64(v: &mut [u8], at: usize, x: u64) {
    v[at..at + 8].copy_from_slice(&x.to_le_bytes());
}

pub(crate) fn adler32(d: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in d {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

pub(crate) fn zlib_stored(d: &[u8]) -> Vec<u8> {
    const MAX_BLOCK: usize = 0xffff;
    let mut z = vec![0x78, 0x01];
    let mut blocks = d.chunks(MAX_BLOCK).peekable();
    if blocks.peek().is_none() {
        z.extend_from_slice(&[0x01, 0x00, 0x00, 0xff, 0xff]);
    }
    while let Some(block) = blocks.next() {
        let n = block.len() as u16;
        z.push(u8::from(blocks.peek().is_none()));
        z.extend_from_slice(&n.to_le_bytes());
        z.extend_from_slice(&(!n).to_le_bytes());
        z.extend_from_slice(block);
    }
    z.extend_from_slice(&adler32(d).to_be_bytes());
    z
}

fn layout_entry(root: u32, sgprs: u32, user_data: u8, slot: u8) -> [u8; 20] {
    let mut e = [0u8; 20];
    put32(&mut e, 0, root);
    put32(&mut e, 8, sgprs);
    e[16] = user_data;
    e[17] = slot;
    e
}

fn used_entry(kind: u8, root: u8, user_data: u8, slot: u8) -> [u8; 20] {
    let mut e = [0u8; 20];
    e[0] = kind;
    e[1] = root;
    e[17] = user_data;
    e[18] = slot;
    e
}

fn payload(f: &Frame, code: &[u32]) -> Vec<u8> {
    let code_bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut p = vec![0u8; f.code + code_bytes.len()];
    put64(&mut p, 0, 6);
    for off in STAGE_SLOTS.into_iter().filter(|&o| o != f.slot) {
        put64(&mut p, off, ABSENT);
    }
    put64(&mut p, f.slot, REC as u64);
    put64(&mut p, REC, f.code as u64);
    put64(&mut p, REC + 0x08, code_bytes.len() as u64);
    put32(&mut p, REC + 0x14, 0);
    put64(&mut p, REC + 0x28, f.layout as u64);
    put64(&mut p, REC + 0x30, f.used as u64);
    put32(&mut p, REC + 0x38, 3);
    put32(&mut p, REC + 0x3c, 2);
    put32(&mut p, REC + 0x50, VGPRS);
    let (layout, used) = (f.layout, f.used);
    p[layout..layout + 20].copy_from_slice(&layout_entry(ROOT_CONSTANTS, USER_CONSTANTS as u32, 0, 0));
    p[layout + 20..layout + 40].copy_from_slice(&layout_entry(ROOT_DESCRIPTOR, 2, UAV_SGPR as u8, 1));
    p[layout + 40..layout + 60].copy_from_slice(&layout_entry(ROOT_DESCRIPTOR, 2, CBV_SGPR as u8, 2));
    p[used..used + 20].copy_from_slice(&used_entry(KIND_UAV, ROOT_DESCRIPTOR as u8, UAV_SGPR as u8, 1));
    p[used + 20..used + 40].copy_from_slice(&used_entry(KIND_CBV, ROOT_DESCRIPTOR as u8, CBV_SGPR as u8, 2));
    p[f.code..].copy_from_slice(&code_bytes);
    p
}

fn fssm(payload: &[u8]) -> Vec<u8> {
    let mut out = b"FSSM".to_vec();
    out.extend_from_slice(&0x101u32.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

fn dxil_part(fssm: &[u8]) -> Vec<u8> {
    let z = zlib_stored(fssm);
    let mut blob = b"XBCH".to_vec();
    blob.extend_from_slice(&3u32.to_le_bytes());
    blob.extend_from_slice(&(z.len() as u64).to_le_bytes());
    blob.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
    blob.extend_from_slice(&z);
    let mut dxil = vec![0u8; 0x30];
    dxil[0x18..0x1c].copy_from_slice(b"XDAT");
    put32(&mut dxil, 0x1c, 1);
    put32(&mut dxil, 0x20, 0x24);
    put32(&mut dxil, 0x24, 0x0d);
    put32(&mut dxil, 0x28, 0x30);
    put32(&mut dxil, 0x2c, blob.len() as u32);
    dxil.extend_from_slice(&blob);
    dxil
}

pub fn dxbc_with_parts(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, data)| 8 + data.len()).sum::<usize>();
    let mut c = b"DXBC".to_vec();
    c.extend_from_slice(&[0u8; 16]);
    c.extend_from_slice(&1u16.to_le_bytes());
    c.extend_from_slice(&0u16.to_le_bytes());
    c.extend_from_slice(&(total as u32).to_le_bytes());
    c.extend_from_slice(&(parts.len() as u32).to_le_bytes());
    let mut at = table;
    for (_, data) in parts {
        c.extend_from_slice(&(at as u32).to_le_bytes());
        at += 8 + data.len();
    }
    for (tag, data) in parts {
        c.extend_from_slice(*tag);
        c.extend_from_slice(&(data.len() as u32).to_le_bytes());
        c.extend_from_slice(data);
    }
    c
}

pub fn sig_part(rows: &[SigRow]) -> Vec<u8> {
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
        part.extend_from_slice(&0u32.to_le_bytes());
        part.extend_from_slice(&row.sys_val.to_le_bytes());
        part.extend_from_slice(&row.comp.to_le_bytes());
        part.extend_from_slice(&row.reg.to_le_bytes());
        part.extend_from_slice(&[row.mask, row.mask, 0, 0]);
        part.extend_from_slice(&0u32.to_le_bytes());
    }
    part.extend_from_slice(&names);
    part
}

pub fn container(code: &[u32], threads: u32, lds_bytes: u32) -> Vec<u8> {
    compute_container(code, threads, lds_bytes, ROOT_CONSTANTS)
}

pub fn table_container(code: &[u32], direct_heap: bool) -> Vec<u8> {
    compute_container(code, 64, 0, if direct_heap { 5 } else { 3 })
}

fn compute_container(code: &[u32], threads: u32, lds_bytes: u32, root: u32) -> Vec<u8> {
    const EIGHT_USER_SGPRS: u32 = 8 << 1;
    let mut p = payload(&CS_FRAME, code);
    if root != ROOT_CONSTANTS {
        let at = CS_FRAME.layout;
        p[at..at + 20].copy_from_slice(&layout_entry(root, 1, 0, 0));
    }
    let lds_units = lds_bytes.div_ceil(LDS_GRANULE);
    put32(&mut p, STAGE + 0x24, EIGHT_USER_SGPRS | (lds_units << 15));
    for (i, t) in [threads, 1, 1].iter().enumerate() {
        put32(&mut p, STAGE + 0x28 + 4 * i, *t);
    }
    dxbc_with_parts(&[(b"DXIL", &dxil_part(&fssm(&p)))])
}

pub fn vs_container(code: &[u32], attribute: bool) -> Vec<u8> {
    let mut p = payload(&VS_FRAME, code);
    let mut rows = vec![SigRow { name: "SV_Position", sys_val: SV_POSITION, comp: COMP_F32, reg: 0, mask: 0x0f }];
    if attribute {
        p[STAGE + 0xc8..STAGE + 0xce].copy_from_slice(&[EXPORT_USAGE_GENERIC, 1, 0, 0, 0, 0]);
        put32(&mut p, STAGE + 0x188, 1);
        rows.push(SigRow { name: "VERTDATA", sys_val: 0, comp: COMP_U32, reg: 1, mask: 0x0f });
    }
    dxbc_with_parts(&[(b"OSG1", &sig_part(&rows)), (b"DXIL", &dxil_part(&fssm(&p)))])
}

#[allow(clippy::too_many_arguments)]
pub fn ms_container(
    code: &[u32],
    threads: u32,
    max_verts: u32,
    max_prims: u32,
    lds_bytes: u32,
    topology: u8,
    vert_uvec4_out: bool,
    prim_uvec4_out: bool,
) -> Vec<u8> {
    const VS_OUTPUTS: usize = 0xc8;
    const VS_OUTPUT_COUNT: usize = 0x188;
    const MS_INFO: usize = 0x448;
    const USER_SGPRS: u8 = 8;
    let mut p = payload(&MS_FRAME, code);
    put32(&mut p, REC + 0x4c, lds_bytes);
    let mut outputs = Vec::new();
    if prim_uvec4_out {
        outputs.push([EXPORT_USAGE_GENERIC, 0, PRIMITIVE_PARAM, 0, 0, 0]);
    }
    if vert_uvec4_out {
        outputs.push([EXPORT_USAGE_GENERIC, 1, 0x01, 0, 0, 0]);
    }
    for (i, entry) in outputs.iter().enumerate() {
        let at = STAGE + VS_OUTPUTS + 6 * i;
        p[at..at + 6].copy_from_slice(entry);
    }
    put32(&mut p, STAGE + VS_OUTPUT_COUNT, outputs.len() as u32);
    let mut info = Vec::new();
    for half in [threads, max_verts, max_prims] {
        info.extend_from_slice(&(half as u16).to_le_bytes());
    }
    info.extend_from_slice(&[USER_SGPRS, topology]);
    p[STAGE + MS_INFO..STAGE + MS_INFO + 8].copy_from_slice(&info);
    let position = SigRow { name: "SV_Position", sys_val: SV_POSITION, comp: COMP_F32, reg: 0, mask: 0x0f };
    let mut osg1 = vec![position];
    if vert_uvec4_out {
        osg1.push(SigRow { name: "VERTDATA", sys_val: 0, comp: COMP_U32, reg: 1, mask: 0x0f });
    }
    let osg1 = sig_part(&osg1);
    let psg1 = sig_part(&[SigRow { name: "PRIMDATA", sys_val: 0, comp: COMP_U32, reg: 0, mask: 0x0f }]);
    let dxil = dxil_part(&fssm(&p));
    let mut parts: Vec<(&[u8; 4], &[u8])> = vec![(b"OSG1", &osg1)];
    if prim_uvec4_out {
        parts.push((b"PSG1", &psg1));
    }
    parts.push((b"DXIL", &dxil));
    dxbc_with_parts(&parts)
}

/// One pixel-shader input `v_interp` of `attr` reads, bound to input signature `row`.
#[derive(Clone, Copy, Debug)]
pub struct PsAttr {
    pub row: u8,
    pub mask: u8,
    pub attr: u8,
    pub flat: bool,
}

pub fn ps_container(code: &[u32], input_addr: u32, db_shader_control: u32) -> Vec<u8> {
    ps_container_with_inputs(code, input_addr, db_shader_control, &[])
}

pub fn ps_container_with_inputs(code: &[u32], input_addr: u32, db_shader_control: u32, inputs: &[PsAttr]) -> Vec<u8> {
    const PS_INPUTS: usize = 0x24;
    const PS_INPUT_COUNT: usize = 0x124;
    const PS_INPUT_ADDR: usize = 0x134;
    const PS_DB_SHADER_CONTROL: usize = 0x138;
    const PS_PATCH_SIZE: usize = 0x148;
    const PS_PATCHES_AT: usize = 0x14c;
    const PS_USER_SGPRS: u32 = 8;
    let mut p = payload(&PS_FRAME, code);
    put32(&mut p, REC + 0x14, PS_USER_SGPRS << 16);
    assert!(inputs.len() <= 32, "a pixel shader lists at most 32 inputs");
    put32(&mut p, STAGE + PS_INPUT_COUNT, inputs.len() as u32);
    for (i, a) in inputs.iter().enumerate() {
        let at = STAGE + PS_INPUTS + 8 * i;
        p[at..at + 8].copy_from_slice(&[EXPORT_USAGE_GENERIC, a.row, a.mask, a.attr, 0, 0, 0, u8::from(a.flat)]);
    }
    put32(&mut p, STAGE + PS_INPUT_ADDR, input_addr);
    put32(&mut p, STAGE + PS_DB_SHADER_CONTROL, db_shader_control);
    put32(&mut p, STAGE + PS_PATCH_SIZE, 0);
    for mrt in 0..PS_PATCHES {
        put32(&mut p, STAGE + PS_PATCHES_AT + mrt * PS_PATCH_BYTES, u32::MAX);
    }
    let osg1 = sig_part(&[SigRow { name: "SV_Target", sys_val: SV_TARGET, comp: COMP_U32, reg: 0, mask: 0x0f }]);
    let dxil = dxil_part(&fssm(&p));
    dxbc_with_parts(&[(b"OSG1", &osg1), (b"DXIL", &dxil)])
}
