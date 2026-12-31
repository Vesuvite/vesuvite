//! Programs of the console and replaced ones, made as the title makes them, for the tests of draws.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::draw::micro_capture_tests::{run_in_isolated_child_with, split_user_group_base_cs_container};
use super::{DROPPED, DropReason};

/// The console stage a [`table_container`] runs as.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ConsoleStage {
    Vertex,
    /// Three vertices and a triangle for each group of 32 threads.
    Mesh,
    Pixel,
    Compute,
}

/// A console container whose program reads a 2D image view from entry 0 of the view table at root parameter 0.
pub(super) fn table_container(stage: ConsoleStage) -> Vec<u8> {
    container(stage, 1)
}

/// [`table_container`] with a table of 100 entries, as long as only the title's persistent one is: under records the program reads it in memory.
pub(super) fn long_table_container(stage: ConsoleStage) -> Vec<u8> {
    container(stage, 100)
}

/// [`table_container`] whose root signature has a table of `entries` entries.
fn container(stage: ConsoleStage, entries: u32) -> Vec<u8> {
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    const RECORD: usize = 0x80;
    const STAGE_DATA: usize = RECORD + 0x54;
    const LAYOUT: usize = 0xf00;
    const USED: usize = 0xf40;
    const CODE: usize = 0xf80;
    const TABLE: u8 = 3;
    const RANGE: usize = 20;
    const WAVE32: u32 = 1 << 5;
    let put32 = |p: &mut [u8], at: usize, v: u32| p[at..at + 4].copy_from_slice(&v.to_le_bytes());
    let put64 = |p: &mut [u8], at: usize, v: u64| p[at..at + 8].copy_from_slice(&v.to_le_bytes());

    // s_mov s1, 0; v_mov v4, 0; v_mov v5, 0; s_load_dwordx8 s[4:11], s[0:1]
    let mut words = vec![0xbe81_0380u32, 0x7e08_0280, 0x7e0a_0280, 0xf40c_0100, 0xfa00_0000];
    if stage == ConsoleStage::Mesh {
        // The root words begin at s8, and v5 is the group's number.
        // s_mov m0, 3 | 1 << 12; s_sendmsg gs_alloc_req; s_mov s9, 0; v_mov v6, 0; v_mov v7, 0; s_load_dwordx8 s[12:19], s[8:9]
        words = vec![0xbefc_03ff, 0x1003, 0xbf90_0009, 0xbe89_0380, 0x7e0c_0280, 0x7e0e_0280, 0xf40c_0304, 0xfa00_0000];
    }
    words.extend_from_slice(match stage {
        // image_load v[0:3], v[6:7], s[12:19]; exp pos0 done; exp prim v0 done
        ConsoleStage::Mesh => &[0xf000_0f08, 0x0003_0006, 0xf800_08cf, 0x0302_0100, 0xf800_0941, 0, 0xbf81_0000],
        // image_load v[0:3], v[4:5], s[4:11]; exp pos0 done
        ConsoleStage::Vertex => &[0xf000_0f08, 0x0001_0004, 0xf800_08cf, 0x0302_0100, 0xbf81_0000],
        // image_load v[0:3], v[4:5], s[4:11]; exp mrt0 done
        ConsoleStage::Pixel => &[0xf000_0f08, 0x0001_0004, 0xf800_080f, 0x0302_0100, 0xbf81_0000],
        // image_store v[0:3], v[4:5], s[4:11]
        ConsoleStage::Compute => &[0xf020_0f08, 0x0001_0004, 0xbf81_0000],
    });
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let mut p = vec![0u8; CODE];
    put64(&mut p, 0, 6);
    for off in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        put64(&mut p, off, ABSENT);
    }
    let (stage_slot, flags, view_kind) = match stage {
        ConsoleStage::Vertex => (0x28, WAVE32, 0),
        ConsoleStage::Mesh => (0x48, WAVE32, 0),
        ConsoleStage::Pixel => (0x30, WAVE32 | 2 << 16, 0),
        ConsoleStage::Compute => (0x60, WAVE32, 3),
    };
    put64(&mut p, stage_slot, RECORD as u64);
    put64(&mut p, RECORD, CODE as u64);
    put64(&mut p, RECORD + 0x08, code.len() as u64);
    put32(&mut p, RECORD + 0x14, flags);
    put64(&mut p, RECORD + 0x28, LAYOUT as u64);
    put64(&mut p, RECORD + 0x30, USED as u64);
    let ranges = if entries > 1 { 2 } else { 1 };
    put32(&mut p, RECORD + 0x38, ranges);
    put32(&mut p, RECORD + 0x3c, 1);
    put32(&mut p, RECORD + 0x50, 8);
    put32(&mut p, LAYOUT, u32::from(TABLE));
    put32(&mut p, LAYOUT + 8, 1);
    if ranges == 2 {
        // The range of the last entry, of the same root parameter.
        put32(&mut p, LAYOUT + RANGE, u32::from(TABLE));
        put32(&mut p, LAYOUT + RANGE + 4, 8 * (entries - 1));
        put32(&mut p, LAYOUT + RANGE + 8, 1);
    }
    p[USED] = view_kind;
    p[USED + 1] = TABLE;
    p[USED + 16] = 8;
    match stage {
        ConsoleStage::Vertex => {}
        ConsoleStage::Mesh => {
            // Threads, most vertices, most triangles; root words; what the primitives are.
            for (i, half) in [32u16, 3, 1, 8 | 2 << 8].into_iter().enumerate() {
                p[STAGE_DATA + 0x448 + 2 * i..][..2].copy_from_slice(&half.to_le_bytes());
            }
        }
        ConsoleStage::Pixel => {
            for mrt in 0..8 {
                put32(&mut p, STAGE_DATA + 0x14c + mrt * 404, u32::MAX);
            }
        }
        ConsoleStage::Compute => {
            put32(&mut p, STAGE_DATA + 0x24, 1 << 1);
            for (i, threads) in [8, 8, 1].into_iter().enumerate() {
                put32(&mut p, STAGE_DATA + 0x28 + i * 4, threads);
            }
        }
    }
    p.extend_from_slice(&code);

    let signature = |name: &[u8], system_value: u32| {
        let mut out: Vec<u8> = [1, 8, 0, 40, 0, system_value, 3, 0].iter().flat_map(|w: &u32| w.to_le_bytes()).collect();
        out.extend_from_slice(&[0x0f, 0x0f, 0, 0, 0, 0, 0, 0]);
        out.extend_from_slice(name);
        out
    };
    let dxil = native_part(&p);
    match stage {
        ConsoleStage::Vertex | ConsoleStage::Mesh => dxbc(&[(b"OSG1", &signature(b"SV_Position\0", 1)), (b"DXIL", &dxil)]),
        ConsoleStage::Pixel => dxbc(&[(b"OSG1", &signature(b"SV_Target\0", 64)), (b"DXIL", &dxil)]),
        ConsoleStage::Compute => dxbc(&[(b"DXIL", &dxil)]),
    }
}

/// `payload` as the console programs of a `DXIL` part, deflated as one stored block.
fn native_part(payload: &[u8]) -> Vec<u8> {
    let mut fssm = b"FSSM".to_vec();
    fssm.extend_from_slice(&0x101u32.to_le_bytes());
    fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    fssm.extend_from_slice(payload);
    let (a, b) = fssm.iter().fold((1u32, 0u32), |(a, b), &x| {
        let a = (a + u32::from(x)) % 65521;
        (a, (b + a) % 65521)
    });
    let n = u16::try_from(fssm.len()).expect("stored deflate block <= 64 KiB");
    let mut z = vec![0x78, 0x01, 0x01];
    z.extend_from_slice(&n.to_le_bytes());
    z.extend_from_slice(&(!n).to_le_bytes());
    z.extend_from_slice(&fssm);
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut blob = b"XBCH".to_vec();
    blob.extend_from_slice(&3u32.to_le_bytes());
    blob.extend_from_slice(&(z.len() as u64).to_le_bytes());
    blob.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
    blob.extend_from_slice(&z);
    let mut part = vec![0u8; 0x18];
    part.extend_from_slice(b"XDAT");
    for v in [1, 0x24, 0x0d, 0x30, blob.len() as u32] {
        part.extend_from_slice(&u32::to_le_bytes(v));
    }
    part.extend_from_slice(&blob);
    part
}

fn dxbc(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header = 32 + 4 * parts.len();
    let total = header + parts.iter().map(|(_, data)| 8 + data.len()).sum::<usize>();
    let mut out = b"DXBC".to_vec();
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(parts.len() as u32).to_le_bytes());
    let mut at = header;
    for (_, data) in parts {
        out.extend_from_slice(&(at as u32).to_le_bytes());
        at += 8 + data.len();
    }
    for (name, data) in parts {
        out.extend_from_slice(*name);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

/// A module that does nothing, with one execution mode, as DXC would lay it out.
fn empty_spirv(execution_model: u32, mode: &[u32]) -> Vec<u8> {
    use vesuvite_shader::emit_spirv::types::{cap, op};
    let mut words = vec![0x0723_0203u32, 0x0001_0600, 0, 16, 0];
    let mut inst = |opcode: u16, ops: &[u32]| {
        words.push((ops.len() as u32 + 1) << 16 | u32::from(opcode));
        words.extend_from_slice(ops);
    };
    inst(op::CAPABILITY, &[cap::SHADER]);
    inst(op::MEMORY_MODEL, &[0, 1]);
    inst(op::ENTRY_POINT, &[execution_model, 3, u32::from_le_bytes(*b"main"), 0]);
    inst(op::EXECUTION_MODE, &[&[3], mode].concat());
    inst(op::TYPE_VOID, &[1]);
    inst(op::TYPE_FUNCTION, &[2, 1]);
    inst(op::FUNCTION, &[1, 3, 0, 2]);
    inst(op::LABEL, &[4]);
    inst(op::RETURN, &[]);
    inst(op::FUNCTION_END, &[]);
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// A replacements folder holding a replacement of the pixel [`table_container`] and one with a group base of the split compute program.
struct ReplacementFolder(PathBuf);

impl ReplacementFolder {
    fn new() -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("vesuvite-mixed-stage-{}-{seq}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("make the replacements folder");
        let folder = Self(dir);
        const FRAGMENT: u32 = 4;
        const COMPUTE: u32 = 5;
        const ORIGIN_UPPER_LEFT: u32 = 7;
        const LOCAL_SIZE: u32 = 17;
        let split = split_user_group_base_cs_container();
        folder.write(&table_container(ConsoleStage::Pixel), "pixel.spv", &empty_spirv(FRAGMENT, &[ORIGIN_UPPER_LEFT]));
        folder.write(&split, "compute.spv", &empty_spirv(COMPUTE, &[LOCAL_SIZE, 64, 1, 1]));
        folder.write(&split, "compute.interface", b"user 0 group-base\n");
        folder
    }

    fn write(&self, container: &[u8], suffix: &str, bytes: &[u8]) {
        let hash = blake3::hash(container).to_hex();
        std::fs::write(self.0.join(format!("{}.{suffix}", &hash[..16])), bytes).expect("write a replacement");
    }
}

impl Drop for ReplacementFolder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `run_in_isolated_child_with`, the child reading its replacements from a [`ReplacementFolder`].
pub(super) fn run_with_replacement(env_key: &str, test_name: &str) -> bool {
    run_with_replacement_and(env_key, test_name, |_| {})
}

/// [`run_with_replacement`] with `setup` run on the child's command as well.
pub(super) fn run_with_replacement_and(env_key: &str, test_name: &str, setup: impl FnOnce(&mut std::process::Command)) -> bool {
    run_in_isolated_child_with(env_key, test_name, |command| {
        setup(command);
        let folder = ReplacementFolder::new();
        command.env("VSV_SHADER_REPLACE", &folder.0);
        folder
    })
}

pub(super) fn drop_counts() -> [u64; DropReason::ALL.len()] {
    std::array::from_fn(|i| DROPPED[i].get())
}

