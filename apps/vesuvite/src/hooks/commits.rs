use vesuvite_loader::PatchOp;
use vesuvite_pe::ImageInfo;

use super::budgets::{find_unique, text_section};
use super::manifest::{self, Absent, HookState};

const ENTITY_BATCH_TRANSFORM_PATTERN: &[Option<u8>] = &[
    Some(0x89), Some(0xd1),
    Some(0x89), Some(0xd7),
    Some(0x4c), Some(0x89), Some(0xc2),
    Some(0x48), Some(0xc1), Some(0xe1), Some(0x06),
    Some(0x48), Some(0x03), Some(0x88), Some(0x90), Some(0x00), Some(0x00), Some(0x00),
    Some(0xe8), None, None, None, None,
    Some(0x48), Some(0x89), Some(0xf1),
    Some(0x89), Some(0xfa),
    Some(0x48), Some(0x83), Some(0xc4), Some(0x28),
    Some(0x5f), Some(0x5e),
    Some(0xe9), None, None, None, None,
    Some(0x90),
    Some(0x48), Some(0x83), Some(0xc4), Some(0x28),
    Some(0x5f), Some(0x5e),
    Some(0xc3),
];

const ENTITY_BATCH_TRANSFORM_OFFSET: usize = 11;
pub(crate) const ENTITY_BATCH_TRANSFORM_OLD: [u8; 7] = [0x48, 0x03, 0x88, 0x90, 0x00, 0x00, 0x00];

const ENTITY_BATCH_ADJUST_Z_PATTERN: &[Option<u8>] = &[
    Some(0x48), Some(0xc1), Some(0xe1), Some(0x06),
    Some(0x48), Some(0x8d), Some(0x4c), Some(0x08), Some(0x20),
    Some(0xc5), Some(0xf9), Some(0x6e), Some(0x49), Some(0x0c),
    Some(0xc5), Some(0xf9), Some(0x7e), Some(0xc8),
    Some(0xc5), Some(0xf2), Some(0x58), Some(0xc8),
    Some(0xc5), Some(0xf9), Some(0x7e), Some(0xca),
    Some(0xf0), Some(0x0f), Some(0xb1), Some(0x51), Some(0x0c),
    Some(0xc5), Some(0xf9), Some(0x6e), Some(0xc8),
    Some(0x75), Some(0xe9),
    Some(0xc3),
];

const ENTITY_BATCH_ADJUST_Z_OFFSET: usize = 9;
const ENTITY_BATCH_ADJUST_Z_OLD: [u8; 5] = [0xc5, 0xf9, 0x6e, 0x49, 0x0c];

const ENTITY_BATCH_COPY_DIST_PATTERN: &[Option<u8>] = &[
    Some(0x48), Some(0x8b), Some(0x92), Some(0x90), Some(0x00), Some(0x00), Some(0x00),
    Some(0x89), Some(0xc0),
    Some(0x48), Some(0xc1), Some(0xe0), Some(0x06),
    Some(0xc5), Some(0xfa), Some(0x2a), Some(0xc1),
    Some(0xc4), Some(0xe3), Some(0x79), Some(0x1d), Some(0xc0), Some(0x03),
    Some(0xc4), Some(0xe3), Some(0x79), Some(0x15), Some(0x44), Some(0x02), Some(0x3c), Some(0x00),
    Some(0xeb), Some(0xb3),
];

const ENTITY_BATCH_COPY_DIST_OFFSET: usize = 23;
const ENTITY_BATCH_COPY_DIST_OLD: [u8; 8] = [0xc4, 0xe3, 0x79, 0x15, 0x44, 0x02, 0x3c, 0x00];

pub(crate) fn jmp_abs_stub(target: usize) -> [u8; 14] {
    let mut stub = [0u8; 14];
    stub[..6].copy_from_slice(&[0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
    stub[6..14].copy_from_slice(&(target as u64).to_le_bytes());
    stub
}

extern "win64" fn on_entity_batch_commit(at: usize, len: usize) {
    vesuvite_gpu::note_entity_batch_commit(at, len);
}

#[unsafe(naked)]
extern "C" fn entity_batch_transform_trampoline() {
    core::arch::naked_asm!(
        ".byte 0x48, 0x03, 0x88, 0x90, 0x00, 0x00, 0x00",
        "push rbp",
        "mov rbp, rsp",
        "pushfq",
        "push rax",
        "push rcx",
        "push rdx",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "and rsp, -16",
        "sub rsp, 0x80",
        "movups [rsp + 0x20], xmm0",
        "movups [rsp + 0x30], xmm1",
        "movups [rsp + 0x40], xmm2",
        "movups [rsp + 0x50], xmm3",
        "movups [rsp + 0x60], xmm4",
        "movups [rsp + 0x70], xmm5",
        "mov edx, 0x30",
        "call {cb}",
        "movups xmm0, [rsp + 0x20]",
        "movups xmm1, [rsp + 0x30]",
        "movups xmm2, [rsp + 0x40]",
        "movups xmm3, [rsp + 0x50]",
        "movups xmm4, [rsp + 0x60]",
        "movups xmm5, [rsp + 0x70]",
        "lea rsp, [rbp - 0x40]",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rdx",
        "pop rcx",
        "pop rax",
        "popfq",
        "pop rbp",
        "ret",
        cb = sym on_entity_batch_commit,
    );
}

#[unsafe(naked)]
extern "C" fn entity_batch_adjust_z_trampoline() {
    core::arch::naked_asm!(
        ".byte 0xc5, 0xf9, 0x6e, 0x49, 0x0c",
        ".byte 0xc5, 0xf9, 0x7e, 0xc8",
        ".byte 0xc5, 0xf2, 0x58, 0xc8",
        ".byte 0xc5, 0xf9, 0x7e, 0xca",
        ".byte 0xf0, 0x0f, 0xb1, 0x51, 0x0c",
        ".byte 0xc5, 0xf9, 0x6e, 0xc8",
        ".byte 0x75, 0xe9",
        "push rbp",
        "mov rbp, rsp",
        "pushfq",
        "push rax",
        "push rcx",
        "push rdx",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "and rsp, -16",
        "sub rsp, 0x80",
        "movups [rsp + 0x20], xmm0",
        "movups [rsp + 0x30], xmm1",
        "movups [rsp + 0x40], xmm2",
        "movups [rsp + 0x50], xmm3",
        "movups [rsp + 0x60], xmm4",
        "movups [rsp + 0x70], xmm5",
        "add rcx, 0x0c",
        "mov edx, 4",
        "call {cb}",
        "movups xmm0, [rsp + 0x20]",
        "movups xmm1, [rsp + 0x30]",
        "movups xmm2, [rsp + 0x40]",
        "movups xmm3, [rsp + 0x50]",
        "movups xmm4, [rsp + 0x60]",
        "movups xmm5, [rsp + 0x70]",
        "lea rsp, [rbp - 0x40]",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rdx",
        "pop rcx",
        "pop rax",
        "popfq",
        "pop rbp",
        "add rsp, 8",
        "ret",
        cb = sym on_entity_batch_commit,
    );
}

#[unsafe(naked)]
extern "C" fn entity_batch_copy_dist_trampoline() {
    core::arch::naked_asm!(
        ".byte 0xc4, 0xe3, 0x79, 0x15, 0x44, 0x02, 0x3c, 0x00",
        "push rbp",
        "mov rbp, rsp",
        "pushfq",
        "push rax",
        "push rcx",
        "push rdx",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "and rsp, -16",
        "sub rsp, 0x80",
        "movups [rsp + 0x20], xmm0",
        "movups [rsp + 0x30], xmm1",
        "movups [rsp + 0x40], xmm2",
        "movups [rsp + 0x50], xmm3",
        "movups [rsp + 0x60], xmm4",
        "movups [rsp + 0x70], xmm5",
        "lea rcx, [rdx + rax + 0x3c]",
        "mov edx, 2",
        "call {cb}",
        "movups xmm0, [rsp + 0x20]",
        "movups xmm1, [rsp + 0x30]",
        "movups xmm2, [rsp + 0x40]",
        "movups xmm3, [rsp + 0x50]",
        "movups xmm4, [rsp + 0x60]",
        "movups xmm5, [rsp + 0x70]",
        "lea rsp, [rbp - 0x40]",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rdx",
        "pop rcx",
        "pop rax",
        "popfq",
        "pop rbp",
        "ret",
        cb = sym on_entity_batch_commit,
    );
}

pub(crate) struct CommitSites {
    pub entity_batch_transform: Option<usize>,
    pub entity_batch_adjust_z: Option<usize>,
    pub entity_batch_copy_dist: Option<usize>,
}

pub(crate) fn find_commit_sites(text_va: usize, text: &[u8]) -> CommitSites {
    CommitSites {
        entity_batch_transform: find_unique(text, ENTITY_BATCH_TRANSFORM_PATTERN)
            .map(|o| text_va + o + ENTITY_BATCH_TRANSFORM_OFFSET),
        entity_batch_adjust_z: find_unique(text, ENTITY_BATCH_ADJUST_Z_PATTERN)
            .map(|o| text_va + o + ENTITY_BATCH_ADJUST_Z_OFFSET),
        entity_batch_copy_dist: find_unique(text, ENTITY_BATCH_COPY_DIST_PATTERN)
            .map(|o| text_va + o + ENTITY_BATCH_COPY_DIST_OFFSET),
    }
}

pub fn commit_hooks(base: usize, info: &ImageInfo) {
    let features = ["entity_batch_transform", "entity_batch_adjust_z", "entity_batch_copy_dist"];
    let Some((text_va, text)) = text_section(base, info) else {
        for feature in features {
            manifest::record(feature, HookState::Absent(Absent::NotThisBuild));
        }
        return;
    };
    let sites = find_commit_sites(text_va, text);
    let hooks: [(&'static str, Option<usize>, &[u8], usize); 3] = [
        (
            features[0],
            sites.entity_batch_transform,
            &ENTITY_BATCH_TRANSFORM_OLD,
            entity_batch_transform_trampoline as *const () as usize,
        ),
        (
            features[1],
            sites.entity_batch_adjust_z,
            &ENTITY_BATCH_ADJUST_Z_OLD,
            entity_batch_adjust_z_trampoline as *const () as usize,
        ),
        (
            features[2],
            sites.entity_batch_copy_dist,
            &ENTITY_BATCH_COPY_DIST_OLD,
            entity_batch_copy_dist_trampoline as *const () as usize,
        ),
    ];
    let mut placed = 0usize;
    for (feature, site, old, trampoline) in hooks {
        let Some(target) = site else {
            manifest::record(feature, HookState::Absent(Absent::NotThisBuild));
            continue;
        };
        let stub = jmp_abs_stub(trampoline);
        let ops = [PatchOp::CallStub { target, old, stub: &stub }];
        // SAFETY: the site is found in the title's mapped .text, whose bytes the op compares first, and no title code runs yet.
        let res = unsafe { vesuvite_loader::patch_all(&ops) };
        match &res {
            Ok(()) => placed += 1,
            Err(e) => tracing::warn!("hook: {feature} at {target:#x} not placed: {e}"),
        }
        manifest::record_result(feature, res);
    }
    tracing::debug!("hook: placed {placed}/3 catalogued commit hooks");
}
