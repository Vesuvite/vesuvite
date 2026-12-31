use vesuvite_loader::PatchOp;
use vesuvite_pe::ImageInfo;

use super::manifest::{self, Absent, HookState};

const BUDGETS_PATTERN: &[Option<u8>] = &[
    Some(0x48), Some(0x83), Some(0xec), Some(0x28), Some(0xe8), None, None, None, None,
    Some(0x84), Some(0xc0), Some(0xb8), Some(0x00), Some(0x00), Some(0x50), Some(0x40),
    Some(0xb9), Some(0x00), Some(0x00), Some(0xf0), Some(0x73), Some(0xba), Some(0x00),
    Some(0x00), Some(0x60), Some(0x0f), Some(0x41), Some(0xb9), Some(0x00), Some(0x00),
    Some(0x00), Some(0x01), Some(0x41), Some(0xba), Some(0x00), Some(0x00), Some(0x00),
    Some(0x04), Some(0x41), Some(0xb8), Some(0x00), Some(0x00), Some(0x80), Some(0x0c),
    Some(0x49), Some(0xbb), Some(0x00), Some(0x00), Some(0xc0), Some(0x85), Some(0x01),
    Some(0x00), Some(0x00), Some(0x00), Some(0x48), Some(0x0f), Some(0x45), Some(0xc8),
    Some(0xb8), Some(0x00), Some(0x00), Some(0x00), Some(0x06), Some(0x4d), Some(0x0f),
    Some(0x45), Some(0xd1), Some(0x41), Some(0xb9), Some(0x00), Some(0x00), Some(0x90),
    Some(0xf8), Some(0x48), Some(0x0f), Some(0x45), Some(0xd0), Some(0xb8), Some(0x00),
    Some(0x00), Some(0x40), Some(0x06), Some(0x4d), Some(0x0f), Some(0x45), Some(0xd9),
    Some(0x4c), Some(0x0f), Some(0x45), Some(0xc0), Some(0x45), Some(0x31), Some(0xc9),
    Some(0x48), Some(0x89), Some(0x15), None, None, None, None,
    Some(0x4c), Some(0x89), Some(0x15), None, None, None, None,
    Some(0x48), Some(0xc7), Some(0x05), None, None, None, None, Some(0x00), Some(0x00), Some(0x80), Some(0x00),
    Some(0x48), Some(0x89), Some(0x0d), None, None, None, None,
    Some(0x48), Some(0xc7), Some(0x05), None, None, None, None, Some(0x00), Some(0x00), Some(0x00), Some(0x05),
    Some(0x48), Some(0x89), Some(0x05), None, None, None, None,
    Some(0x4c), Some(0x89), Some(0x15), None, None, None, None,
    Some(0x48), Some(0xc7), Some(0x05), None, None, None, None, Some(0x00), Some(0x00), Some(0x10), Some(0x00),
    Some(0x4c), Some(0x89), Some(0x1d), None, None, None, None,
    Some(0x4c), Some(0x89), Some(0x0d), None, None, None, None,
    Some(0x4c), Some(0x89), Some(0x0d), None, None, None, None,
    Some(0x4c), Some(0x89), Some(0x05), None, None, None, None,
    Some(0x48), Some(0x83), Some(0xc4), Some(0x28), Some(0xc3),
];

const CLAMP_BATCH_PATTERN: &[Option<u8>] = &[
    Some(0xe8), None, None, None, None,
    Some(0x48), Some(0x89), Some(0xc6),
    Some(0xe8), None, None, None, None,
    Some(0x48), Some(0x29), Some(0xc6),
    Some(0x48), Some(0x89), Some(0xf1),
    Some(0xe8), None, None, None, None,
    Some(0x48), Some(0x85), Some(0xc0),
    Some(0x0f), Some(0x84), None, None, None, None,
    Some(0x48), Some(0x89), Some(0xc6),
    Some(0x31), Some(0xc0),
    Some(0x48), Some(0x8d), Some(0x4c), Some(0x24), Some(0x34),
];

const CLAMP_BATCH_OFFSET: usize = 13;
const CLAMP_BATCH_OLD: [u8; 6] = [0x48, 0x29, 0xc6, 0x48, 0x89, 0xf1];
pub(crate) const CLAMP_BATCH_STUB: [u8; 13] = [
    0x31, 0xc9,
    0x48, 0x29, 0xc6,
    0x48, 0x0f, 0x42, 0xf1,
    0x48, 0x89, 0xf1,
    0xc3,
];

const SUBPAGE_JAE_PATTERN: &[Option<u8>] = &[
    Some(0x48), Some(0x8b), Some(0x05), None, None, None, None,
    Some(0x48), Some(0x3b), Some(0x05), None, None, None, None,
    Some(0x74), Some(0x62),
    Some(0xb9), Some(0x01), Some(0x00), Some(0x00), Some(0x00),
    Some(0xe8), None, None, None, None,
    Some(0x3d), Some(0xff), Some(0xff), Some(0x1f), Some(0x00),
    Some(0x74), Some(0x51),
    Some(0x89), Some(0xc3),
];

const SUBPAGE_JAE_OFFSET: usize = 14;
const SUBPAGE_JAE_OLD: [u8; 2] = [0x74, 0x62];
const SUBPAGE_JAE_NEW: [u8; 2] = [0x73, 0x62];

const CLAMP_FREE_PATTERN: &[Option<u8>] = &[
    Some(0x56), Some(0x57), Some(0x48), Some(0x83), Some(0xec), Some(0x28),
    Some(0xe8), None, None, None, None,
    Some(0x48), Some(0x89), Some(0xc6),
    Some(0xe8), None, None, None, None,
    Some(0x48), Some(0x29), Some(0xc6),
    Some(0xe8), None, None, None, None,
    Some(0xb9), Some(0x07), Some(0x00), Some(0x00), Some(0x00),
    Some(0x48), Some(0x89), Some(0xc7),
    Some(0xe8), None, None, None, None,
    Some(0x48), Some(0x29), Some(0xc7),
    Some(0x48), Some(0x89), Some(0xf8),
    Some(0x48), Some(0xc1), Some(0xf8), Some(0x3f),
    Some(0xc4), Some(0xe2), Some(0xf8), Some(0xf2), Some(0xc7),
    Some(0x48), Some(0x39), Some(0xf0),
    Some(0x48), Some(0x0f), Some(0x42), Some(0xf0),
    Some(0x48), Some(0x89), Some(0xf0),
];

const CLAMP_FREE_OFFSET: usize = 55;
const CLAMP_FREE_OLD: [u8; 10] = [0x48, 0x39, 0xf0, 0x48, 0x0f, 0x42, 0xf0, 0x48, 0x89, 0xf0];
pub(crate) const CLAMP_FREE_STUB: [u8; 20] = [
    0x31, 0xff,
    0x48, 0x85, 0xf6,
    0x48, 0x0f, 0x48, 0xf7,
    0x48, 0x39, 0xf0,
    0x48, 0x0f, 0x42, 0xf0,
    0x48, 0x89, 0xf0,
    0xc3,
];

const OFF_RDX_DISP: usize = 96;
const OFF_RCX_DISP: usize = 121;
const OFF_R11_DISP: usize = 164;
const OFF_R8_DISP: usize = 185;

pub(super) fn detour_op<'a>(
    base: usize,
    f: &'a vesuvite_game::hooks::Function,
    hook: usize,
    original: &'a std::sync::atomic::AtomicUsize,
) -> PatchOp<'a> {
    PatchOp::Detour { target: base + f.rva, displaced: f.entry, rip_relative: f.rip_relative, hook, original }
}

pub(crate) fn find_unique(haystack: &[u8], pattern: &[Option<u8>]) -> Option<usize> {
    let first = pattern.first().and_then(|b| *b)?;
    if haystack.len() < pattern.len() {
        return None;
    }
    let last = haystack.len() - pattern.len();
    let mut found = None;
    let mut i = 0usize;
    while i <= last {
        let Some(rel) = memchr::memchr(first, &haystack[i..=last]) else {
            break;
        };
        let pos = i + rel;
        let matches = pattern
            .iter()
            .enumerate()
            .all(|(k, b)| b.is_none_or(|v| haystack[pos + k] == v));
        if matches {
            if found.is_some() {
                return None;
            }
            found = Some(pos);
        }
        i = pos + 1;
    }
    found
}

fn rip_target(site_va: usize, buf: &[u8], disp_off: usize) -> Option<usize> {
    let disp = i32::from_le_bytes(buf.get(disp_off..disp_off + 4)?.try_into().ok()?);
    let next_ip = site_va.checked_add(disp_off + 4)?;
    Some(next_ip.wrapping_add_signed(disp as isize))
}

pub(crate) fn extract_live_budget_targets(
    text_va: usize,
    text: &[u8],
) -> Option<(usize, usize)> {
    let off = find_unique(text, BUDGETS_PATTERN)?;
    let site = text_va + off;
    let slice = &text[off..off + BUDGETS_PATTERN.len()];
    let stream_table = rip_target(site, slice, OFF_RCX_DISP)?;
    let entry1 = rip_target(site, slice, OFF_RDX_DISP)?;
    let entry2 = rip_target(site, slice, OFF_R8_DISP)?;
    if entry1 != stream_table.wrapping_add(8) || entry2 != stream_table.wrapping_add(16) {
        return None;
    }
    let page_pool_budget = rip_target(site, slice, OFF_R11_DISP)?;
    Some((page_pool_budget, stream_table))
}

pub(crate) fn find_shrink_safety_sites(
    text_va: usize,
    text: &[u8],
) -> (Option<usize>, Option<usize>, Option<usize>) {
    let clamp_batch = find_unique(text, CLAMP_BATCH_PATTERN).map(|o| text_va + o + CLAMP_BATCH_OFFSET);
    let subpage_jae = find_unique(text, SUBPAGE_JAE_PATTERN).map(|o| text_va + o + SUBPAGE_JAE_OFFSET);
    let clamp_free = find_unique(text, CLAMP_FREE_PATTERN).map(|o| text_va + o + CLAMP_FREE_OFFSET);
    (clamp_batch, subpage_jae, clamp_free)
}

pub(crate) fn text_section(base: usize, info: &ImageInfo) -> Option<(usize, &'static [u8])> {
    let sec = info.sections.iter().find(|s| s.name == ".text")?;
    let va = base.checked_add(sec.rva as usize)?;
    let len = sec.virtual_size as usize;
    if len == 0 {
        return None;
    }
    Some((va, unsafe { std::slice::from_raw_parts(va as *const u8, len) }))
}

pub fn live_budgets(base: usize, info: &ImageInfo) {
    let Some((text_va, text)) = text_section(base, info) else {
        manifest::record("budgets_shrink_safety", HookState::Absent(Absent::NotThisBuild));
        manifest::record("live_budgets", HookState::Absent(Absent::NotThisBuild));
        return;
    };
    let shrink_safe = shrink_safety(text_va, text);
    if let Some((page_pool_budget, stream_table)) = extract_live_budget_targets(text_va, text) {
        vesuvite_gpu::cardmem::register_live_budget(vesuvite_gpu::cardmem::LiveBudgetSlots {
            page_pool_budget,
            stream_table,
            shrink_safe,
        });
        manifest::record("live_budgets", HookState::Armed);
        tracing::debug!(
            "hook: live budgets registered (pool={page_pool_budget:#x}, table={stream_table:#x}, shrink_safe={shrink_safe})"
        );
    } else {
        manifest::record("live_budgets", HookState::Absent(Absent::NotThisBuild));
        tracing::debug!("hook: live budgets pattern not found in .text (no-op)");
    }
}

/// The three sites that make a shrinking budget safe patched in one batch: all or none, so a partial patch never leaves a budget that can shrink under the title. True when all three are in place.
fn shrink_safety(text_va: usize, text: &[u8]) -> bool {
    let (Some(batch), Some(subpage), Some(free)) = find_shrink_safety_sites(text_va, text) else {
        tracing::debug!("hook: shrink-safety sites not all found in .text (budgets are not shrunk)");
        manifest::record("budgets_shrink_safety", HookState::Absent(Absent::NotThisBuild));
        return false;
    };
    let ops = [
        PatchOp::CallStub { target: batch, old: &CLAMP_BATCH_OLD, stub: &CLAMP_BATCH_STUB },
        PatchOp::Patch { target: subpage, old: &SUBPAGE_JAE_OLD, new: &SUBPAGE_JAE_NEW },
        PatchOp::CallStub { target: free, old: &CLAMP_FREE_OLD, stub: &CLAMP_FREE_STUB },
    ];
    // SAFETY: the sites are found in the title's mapped .text, whose bytes each op compares first, and no title code runs yet.
    let res = unsafe { vesuvite_loader::patch_all(&ops) };
    if let Err(e) = &res {
        tracing::warn!("hook: budgets shrink safety not patched: {e}");
    }
    manifest::record_result("budgets_shrink_safety", res)
}
