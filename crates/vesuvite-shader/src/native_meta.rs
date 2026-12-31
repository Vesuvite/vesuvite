//! Xbox FSSM dynamic-heap and dynamic-table metadata decoder (XBSC_UsedResourceInfo byte 19 and passthrough Type 7).

use crate::native::{ResourceType, RootType, UsedResource};

const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
const RECORD_PASSTHROUGH: usize = 0x70;
const RECORD_META_END: usize = 0x78;
const MAX_PASSTHROUGH_STEPS: usize = 64;
const PASSTHROUGH_NODE_BYTES: usize = 24;
const PASSTHROUGH_TYPE_COMBINED_DESC_LOAD: u32 = 7;
const COMBINED_DESC_ENTRY_BYTES: usize = 16;
const USED_ENTRY_BYTES: usize = 20;
const USED_FLAG_DYNAMICALLY_INDEXED: u8 = 1 << 2;
const USED_FLAG_LOCAL_ROOTSIG: u8 = 1 << 3;
const ROOT_TYPE_TABLE: u8 = 3;
const RESOURCE_TYPE_SRV: u8 = 0;
const RESOURCE_TYPE_SAMPLER: u8 = 1;
const RESOURCE_TYPE_CBV: u8 = 2;
const RESOURCE_TYPE_UAV: u8 = 3;

/// Synthetic RootType::Other tag carrying encoded FSSM dynamic heap metadata inside NativeProgram::used.
pub const FSSM_META_ROOT: u32 = 0x4653_534D;
pub const FSSM_META_KIND: u8 = 0xFE;
pub const FSSM_META_USER_DATA: u8 = u8::MAX;
pub const FSSM_META_SLOT: u8 = u8::MAX;

pub const META_FLAG_KNOWN: u32 = 1 << 0;
pub const META_FLAG_UAV_ANY: u32 = 1 << 1;
pub const META_FLAG_UAV_IMAGE: u32 = 1 << 2;
pub const META_FLAG_READ_BUFFER: u32 = 1 << 3;
pub const META_FLAG_READ_IMAGE: u32 = 1 << 4;
pub const META_FLAG_DYNAMIC_TABLE_UAV: u32 = 1 << 5;
pub const META_FLAG_DYNAMIC_TABLE_READ: u32 = 1 << 6;

/// Decoded Xbox FSSM dynamic-heap (Type 7) and dynamic-table (byte 19) access flags; defaults fail-closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FssmDynamicHeapAccess {
    pub known: bool,
    pub uav_any: bool,
    pub uav_image: bool,
    pub read_buffer: bool,
    pub read_image: bool,
    pub dynamic_table_mask: u64,
    pub dynamic_table_read: bool,
    pub dynamic_table_uav: bool,
    /// Pixel records: the user-SGPR count of the FSSM flags, PRIM_MASK being `s[count]`; carried in the sentinel's `dwords` byte as count + 1.
    pub ps_user_sgprs: Option<u8>,
}

impl FssmDynamicHeapAccess {
    pub const FAIL_CLOSED: Self = Self {
        known: false,
        uav_any: true,
        uav_image: true,
        read_buffer: true,
        read_image: true,
        dynamic_table_mask: u64::MAX,
        dynamic_table_read: true,
        dynamic_table_uav: true,
        ps_user_sgprs: None,
    };

    pub const NONE: Self = Self {
        known: true,
        uav_any: false,
        uav_image: false,
        read_buffer: false,
        read_image: false,
        dynamic_table_mask: 0,
        dynamic_table_read: false,
        dynamic_table_uav: false,
        ps_user_sgprs: None,
    };

    pub const fn to_flags(self) -> u32 {
        let mut bits = 0u32;
        if self.known {
            bits |= META_FLAG_KNOWN;
        }
        if self.uav_any {
            bits |= META_FLAG_UAV_ANY;
        }
        if self.uav_image {
            bits |= META_FLAG_UAV_IMAGE;
        }
        if self.read_buffer {
            bits |= META_FLAG_READ_BUFFER;
        }
        if self.read_image {
            bits |= META_FLAG_READ_IMAGE;
        }
        if self.dynamic_table_uav {
            bits |= META_FLAG_DYNAMIC_TABLE_UAV;
        }
        if self.dynamic_table_read {
            bits |= META_FLAG_DYNAMIC_TABLE_READ;
        }
        bits
    }

    pub const fn from_parts(flags: u32, dynamic_table_mask: u64) -> Self {
        if (flags & META_FLAG_KNOWN) == 0 {
            return Self::FAIL_CLOSED;
        }
        Self {
            known: true,
            uav_any: (flags & META_FLAG_UAV_ANY) != 0,
            uav_image: (flags & META_FLAG_UAV_IMAGE) != 0,
            read_buffer: (flags & META_FLAG_READ_BUFFER) != 0,
            read_image: (flags & META_FLAG_READ_IMAGE) != 0,
            dynamic_table_mask,
            dynamic_table_read: (flags & META_FLAG_DYNAMIC_TABLE_READ) != 0,
            dynamic_table_uav: (flags & META_FLAG_DYNAMIC_TABLE_UAV) != 0,
            ps_user_sgprs: None,
        }
    }

    pub const fn is_meta_sentinel(u: &UsedResource) -> bool {
        matches!(
            (u.kind, u.root, u.user_data, u.slot),
            (
                ResourceType::Other(FSSM_META_KIND),
                RootType::Other(FSSM_META_ROOT),
                FSSM_META_USER_DATA,
                FSSM_META_SLOT,
            )
        )
    }

    pub const fn to_used_sentinel(self) -> UsedResource {
        UsedResource {
            kind: ResourceType::Other(FSSM_META_KIND),
            root: RootType::Other(FSSM_META_ROOT),
            table_offset_dwords: self.dynamic_table_mask as u32,
            lower_bound: (self.dynamic_table_mask >> 32) as u32,
            stride: self.to_flags(),
            dwords: match self.ps_user_sgprs {
                Some(count) => count.saturating_add(1),
                None => 0,
            },
            user_data: FSSM_META_USER_DATA,
            slot: FSSM_META_SLOT,
        }
    }

    /// A count of 255 saturates to 254 in the sentinel; both are far past the last user SGPR and refused at raise.
    pub fn from_used_slice(used: &[UsedResource]) -> Option<Self> {
        let u = used.iter().rev().find(|u| Self::is_meta_sentinel(u))?;
        let mask = u64::from(u.table_offset_dwords) | (u64::from(u.lower_bound) << 32);
        Some(Self {
            ps_user_sgprs: u.dwords.checked_sub(1),
            ..Self::from_parts(u.stride, mask)
        })
    }
}

impl Default for FssmDynamicHeapAccess {
    fn default() -> Self {
        Self::FAIL_CLOSED
    }
}

/// Decodes XBSC_UsedResourceInfo byte 19 flags across a 20-byte-strided table into (dynamic_table_mask, dynamic_table_read, dynamic_table_uav).
pub fn parse_used_table_flags(used_bytes: &[u8]) -> (u64, bool, bool) {
    let mut dynamic_table_mask = 0u64;
    let mut dynamic_table_read = false;
    let mut dynamic_table_uav = false;
    for e in used_bytes.chunks_exact(USED_ENTRY_BYTES) {
        let resource_type = e[0];
        let root_type = e[1];
        let table_offset_dwords = u32::from_le_bytes([e[4], e[5], e[6], e[7]]);
        let orig_slot = e[18];
        let flags = e[19];
        let dynamically_indexed = (flags & USED_FLAG_DYNAMICALLY_INDEXED) != 0;
        let local_rootsig = (flags & USED_FLAG_LOCAL_ROOTSIG) != 0;
        if local_rootsig || root_type != ROOT_TYPE_TABLE || resource_type == RESOURCE_TYPE_SAMPLER {
            continue;
        }
        let is_writable = resource_type == RESOURCE_TYPE_UAV
            || (resource_type != RESOURCE_TYPE_SRV && resource_type != RESOURCE_TYPE_CBV);
        if orig_slot >= 64 {
            dynamic_table_read = true;
            dynamic_table_uav |= is_writable;
            continue;
        }
        if dynamically_indexed || (table_offset_dwords & 7) != 0 {
            dynamic_table_mask |= 1u64 << orig_slot;
            dynamic_table_read = true;
            dynamic_table_uav |= is_writable;
        }
    }
    (dynamic_table_mask, dynamic_table_read, dynamic_table_uav)
}

fn read_u32_le(data: &[u8], off: usize) -> Option<u32> {
    let slice = data.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(data: &[u8], off: usize) -> Option<u64> {
    let slice = data.get(off..off.checked_add(8)?)?;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn ptr_checked(payload: &[u8], off: usize) -> Result<Option<usize>, ()> {
    let v = read_u64_le(payload, off).ok_or(())?;
    if v == 0 || v == ABSENT {
        return Ok(None);
    }
    let p = usize::try_from(v).map_err(|_| ())?;
    if p > payload.len() {
        return Err(());
    }
    Ok(Some(p))
}

/// Decodes FSSM passthrough Type 7 CombinedDescriptorLoadInfo from record_start + 0x70; returns FAIL_CLOSED on any malformed or truncated list.
pub fn parse_fssm_passthrough_heap_access(payload: &[u8], record_start: u64) -> FssmDynamicHeapAccess {
    let Ok(base) = usize::try_from(record_start) else {
        return FssmDynamicHeapAccess::FAIL_CLOSED;
    };
    if base.checked_add(RECORD_META_END).is_none_or(|end| end > payload.len()) {
        return FssmDynamicHeapAccess::FAIL_CLOSED;
    }
    let Ok(mut cur) = ptr_checked(payload, base + RECORD_PASSTHROUGH) else {
        return FssmDynamicHeapAccess::FAIL_CLOSED;
    };
    let mut acc = FssmDynamicHeapAccess::NONE;
    let mut steps = 0usize;
    while let Some(node) = cur {
        if steps >= MAX_PASSTHROUGH_STEPS
            || node.checked_add(PASSTHROUGH_NODE_BYTES).is_none_or(|end| end > payload.len())
        {
            return FssmDynamicHeapAccess::FAIL_CLOSED;
        }
        steps += 1;
        let Ok(nxt) = ptr_checked(payload, node) else {
            return FssmDynamicHeapAccess::FAIL_CLOSED;
        };
        let Ok(dp) = ptr_checked(payload, node + 8) else {
            return FssmDynamicHeapAccess::FAIL_CLOSED;
        };
        if nxt == Some(node) {
            return FssmDynamicHeapAccess::FAIL_CLOSED;
        }
        let Some(dsz) = read_u32_le(payload, node + 16) else {
            return FssmDynamicHeapAccess::FAIL_CLOSED;
        };
        let Some(ptype) = read_u32_le(payload, node + 20) else {
            return FssmDynamicHeapAccess::FAIL_CLOSED;
        };
        if ptype == PASSTHROUGH_TYPE_COMBINED_DESC_LOAD && dsz > 0 {
            let Some(dp_off) = dp else {
                return FssmDynamicHeapAccess::FAIL_CLOSED;
            };
            let dsz_usize = dsz as usize;
            if (dsz_usize % COMBINED_DESC_ENTRY_BYTES) != 0 {
                return FssmDynamicHeapAccess::FAIL_CLOSED;
            }
            let Some(entries) = payload.get(dp_off..dp_off.saturating_add(dsz_usize)) else {
                return FssmDynamicHeapAccess::FAIL_CLOSED;
            };
            if entries.len() != dsz_usize {
                return FssmDynamicHeapAccess::FAIL_CLOSED;
            }
            for e in entries.chunks_exact(COMBINED_DESC_ENTRY_BYTES) {
                let kind = e[4];
                let rcls = e[5];
                let rkind = e[6];
                match kind {
                    1 => continue,
                    2 => {}
                    _ => return FssmDynamicHeapAccess::FAIL_CLOSED,
                }
                match (rcls, rkind) {
                    (3, 14) => {}
                    (1, 1..=9) => {
                        acc.uav_any = true;
                        acc.uav_image = true;
                        acc.read_buffer = true;
                        acc.read_image = true;
                    }
                    (1, 10..=13 | 15) => {
                        acc.uav_any = true;
                        acc.read_buffer = true;
                        acc.read_image = true;
                    }
                    (0 | 2, 1..=9) => acc.read_image = true,
                    (0 | 2, 10..=13 | 15 | 16) => acc.read_buffer = true,
                    _ => return FssmDynamicHeapAccess::FAIL_CLOSED,
                }
            }
        }
        cur = nxt;
    }
    acc
}

/// Combines FSSM passthrough Type 7 direct-heap metadata and XBSC_UsedResourceInfo byte 19 dynamic-table flags.
pub fn parse_fssm_dynamic_heap_access(
    payload: &[u8],
    record_start: u64,
    used_bytes: &[u8],
) -> FssmDynamicHeapAccess {
    let mut acc = parse_fssm_passthrough_heap_access(payload, record_start);
    if !acc.known || used_bytes.len() % USED_ENTRY_BYTES != 0 {
        return FssmDynamicHeapAccess::FAIL_CLOSED;
    }
    let (mask, dyn_read, dyn_uav) = parse_used_table_flags(used_bytes);
    acc.dynamic_table_mask = mask;
    acc.dynamic_table_read = dyn_read;
    acc.dynamic_table_uav = dyn_uav;
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put_u64(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    fn payload_with_type7(entries: &[(u8, u8, u8)]) -> Vec<u8> {
        let record_start = 0x80usize;
        let node_off = 0x100usize;
        let data_off = 0x140usize;
        let total = data_off + entries.len() * COMBINED_DESC_ENTRY_BYTES;
        let mut payload = vec![0u8; total.max(0x180)];
        put_u64(&mut payload, record_start + RECORD_PASSTHROUGH, node_off as u64);
        put_u64(&mut payload, node_off, 0);
        put_u64(&mut payload, node_off + 8, data_off as u64);
        put_u32(&mut payload, node_off + 16, (entries.len() * COMBINED_DESC_ENTRY_BYTES) as u32);
        put_u32(&mut payload, node_off + 20, PASSTHROUGH_TYPE_COMBINED_DESC_LOAD);
        for (i, &(kind, rcls, rkind)) in entries.iter().enumerate() {
            let e = data_off + i * COMBINED_DESC_ENTRY_BYTES;
            payload[e + 4] = kind;
            payload[e + 5] = rcls;
            payload[e + 6] = rkind;
        }
        payload
    }

    fn used_entry(res_type: u8, root_type: u8, table_off: u32, slot: u8, flags: u8) -> [u8; 20] {
        let mut e = [0u8; 20];
        e[0] = res_type;
        e[1] = root_type;
        e[4..8].copy_from_slice(&table_off.to_le_bytes());
        e[16] = 8;
        e[18] = slot;
        e[19] = flags;
        e
    }

    #[test]
    fn empty_passthrough_is_known_with_no_dynamic_access() {
        let mut payload = vec![0u8; 0x100];
        assert_eq!(parse_fssm_passthrough_heap_access(&payload, 0x80), FssmDynamicHeapAccess::NONE);
        put_u64(&mut payload, 0x80 + RECORD_PASSTHROUGH, ABSENT);
        assert_eq!(parse_fssm_passthrough_heap_access(&payload, 0x80), FssmDynamicHeapAccess::NONE);
    }

    #[test]
    fn type7_distinguishes_read_buffer_read_image_uav_and_sampler() {
        let p_buf = payload_with_type7(&[(2, 0, 12), (2, 2, 13), (2, 3, 14), (1, 1, 2)]);
        let a_buf = parse_fssm_passthrough_heap_access(&p_buf, 0x80);
        assert!(a_buf.known);
        assert!(a_buf.read_buffer);
        assert!(!a_buf.read_image);
        assert!(!a_buf.uav_any);
        assert!(!a_buf.uav_image);

        let p_img = payload_with_type7(&[(2, 0, 2), (2, 3, 14)]);
        let a_img = parse_fssm_passthrough_heap_access(&p_img, 0x80);
        assert!(a_img.known);
        assert!(!a_img.read_buffer);
        assert!(a_img.read_image);
        assert!(!a_img.uav_any);
        assert!(!a_img.uav_image);

        let p_uav_buf = payload_with_type7(&[(2, 1, 12)]);
        let a_uav_buf = parse_fssm_passthrough_heap_access(&p_uav_buf, 0x80);
        assert!(a_uav_buf.known);
        assert!(a_uav_buf.uav_any);
        assert!(!a_uav_buf.uav_image);
        assert!(a_uav_buf.read_buffer);
        assert!(a_uav_buf.read_image);

        let p_uav_img = payload_with_type7(&[(2, 1, 2)]);
        let a_uav_img = parse_fssm_passthrough_heap_access(&p_uav_img, 0x80);
        assert!(a_uav_img.known);
        assert!(a_uav_img.uav_any);
        assert!(a_uav_img.uav_image);
        assert!(a_uav_img.read_buffer);
        assert!(a_uav_img.read_image);

        let p_srv_accel = payload_with_type7(&[(2, 0, 16)]);
        let a_srv_accel = parse_fssm_passthrough_heap_access(&p_srv_accel, 0x80);
        assert!(a_srv_accel.known && a_srv_accel.read_buffer && !a_srv_accel.read_image && !a_srv_accel.uav_any);
    }

    #[test]
    fn type7_bound_kind_is_skipped_without_marking_heap_access() {
        let payload = payload_with_type7(&[(1, 0, 2), (1, 1, 12), (1, 4, 99), (1, 3, 2)]);
        assert_eq!(parse_fssm_passthrough_heap_access(&payload, 0x80), FssmDynamicHeapAccess::NONE);
    }

    #[test]
    fn type7_unmodeled_entry_kind_fails_closed() {
        for kind in [0u8, 3, 255] {
            let payload = payload_with_type7(&[(2, 0, 12), (kind, 0, 12)]);
            assert_eq!(
                parse_fssm_passthrough_heap_access(&payload, 0x80),
                FssmDynamicHeapAccess::FAIL_CLOSED,
                "kind {kind}"
            );
            assert_eq!(
                parse_fssm_dynamic_heap_access(&payload, 0x80, &[]),
                FssmDynamicHeapAccess::FAIL_CLOSED,
                "kind {kind}"
            );
        }
    }

    #[test]
    fn type7_unmodeled_resource_class_or_kind_fails_closed() {
        let cases: [(u8, u8); 14] = [
            (4, 12),
            (255, 2),
            (3, 2),
            (3, 13),
            (3, 15),
            (0, 0),
            (0, 14),
            (0, 17),
            (2, 99),
            (1, 0),
            (1, 14),
            (1, 16),
            (1, 17),
            (2, 0),
        ];
        for (rcls, rkind) in cases {
            let payload = payload_with_type7(&[(2, rcls, rkind)]);
            assert_eq!(
                parse_fssm_passthrough_heap_access(&payload, 0x80),
                FssmDynamicHeapAccess::FAIL_CLOSED,
                "rcls {rcls} rkind {rkind}"
            );
            assert_eq!(
                parse_fssm_dynamic_heap_access(&payload, 0x80, &[]),
                FssmDynamicHeapAccess::FAIL_CLOSED,
                "rcls {rcls} rkind {rkind}"
            );
        }
    }

    #[test]
    fn truncated_used_table_fails_closed() {
        let payload = payload_with_type7(&[(2, 0, 12)]);
        let mut bytes = used_entry(RESOURCE_TYPE_SRV, ROOT_TYPE_TABLE, 0, 1, 0).to_vec();
        assert!(parse_fssm_dynamic_heap_access(&payload, 0x80, &bytes).known);
        bytes.push(0);
        assert_eq!(parse_fssm_dynamic_heap_access(&payload, 0x80, &bytes), FssmDynamicHeapAccess::FAIL_CLOSED);
    }

    #[test]
    fn truncated_cyclic_or_malformed_passthrough_fails_closed() {
        let short = vec![0u8; 0x70];
        assert_eq!(parse_fssm_passthrough_heap_access(&short, 0), FssmDynamicHeapAccess::FAIL_CLOSED);

        let mut oob_head = vec![0u8; 0x100];
        put_u64(&mut oob_head, RECORD_PASSTHROUGH, 0x200);
        assert_eq!(parse_fssm_passthrough_heap_access(&oob_head, 0), FssmDynamicHeapAccess::FAIL_CLOSED);

        let mut self_loop = vec![0u8; 0x100];
        put_u64(&mut self_loop, RECORD_PASSTHROUGH, 0x80);
        put_u64(&mut self_loop, 0x80, 0x80);
        assert_eq!(parse_fssm_passthrough_heap_access(&self_loop, 0), FssmDynamicHeapAccess::FAIL_CLOSED);

        let mut cycle2 = vec![0u8; 0x120];
        put_u64(&mut cycle2, RECORD_PASSTHROUGH, 0x80);
        put_u64(&mut cycle2, 0x80, 0xa0);
        put_u64(&mut cycle2, 0xa0, 0x80);
        assert_eq!(parse_fssm_passthrough_heap_access(&cycle2, 0), FssmDynamicHeapAccess::FAIL_CLOSED);

        let mut bad_dsz = payload_with_type7(&[(2, 0, 12)]);
        put_u32(&mut bad_dsz, 0x100 + 16, 12);
        assert_eq!(parse_fssm_passthrough_heap_access(&bad_dsz, 0x80), FssmDynamicHeapAccess::FAIL_CLOSED);

        let mut null_dp = payload_with_type7(&[(2, 0, 12)]);
        put_u64(&mut null_dp, 0x100 + 8, 0);
        assert_eq!(parse_fssm_passthrough_heap_access(&null_dp, 0x80), FssmDynamicHeapAccess::FAIL_CLOSED);

        let mut oob_dp = payload_with_type7(&[(2, 0, 12)]);
        put_u32(&mut oob_dp, 0x100 + 16, 0x400);
        assert_eq!(parse_fssm_passthrough_heap_access(&oob_dp, 0x80), FssmDynamicHeapAccess::FAIL_CLOSED);
    }

    #[test]
    fn used_byte19_tracks_dynamic_tables_and_skips_static_local_and_samplers() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&used_entry(RESOURCE_TYPE_SRV, ROOT_TYPE_TABLE, 16, 1, 0));
        bytes.extend_from_slice(&used_entry(
            RESOURCE_TYPE_SRV,
            ROOT_TYPE_TABLE,
            0,
            2,
            USED_FLAG_DYNAMICALLY_INDEXED | USED_FLAG_LOCAL_ROOTSIG,
        ));
        bytes.extend_from_slice(&used_entry(
            RESOURCE_TYPE_SAMPLER,
            ROOT_TYPE_TABLE,
            0,
            3,
            USED_FLAG_DYNAMICALLY_INDEXED,
        ));
        assert_eq!(parse_used_table_flags(&bytes), (0, false, false));

        bytes.extend_from_slice(&used_entry(
            RESOURCE_TYPE_SRV,
            ROOT_TYPE_TABLE,
            0,
            4,
            USED_FLAG_DYNAMICALLY_INDEXED,
        ));
        assert_eq!(parse_used_table_flags(&bytes), (1u64 << 4, true, false));

        bytes.extend_from_slice(&used_entry(RESOURCE_TYPE_CBV, ROOT_TYPE_TABLE, 4, 6, 0));
        assert_eq!(parse_used_table_flags(&bytes), ((1u64 << 4) | (1u64 << 6), true, false));

        bytes.extend_from_slice(&used_entry(
            RESOURCE_TYPE_UAV,
            ROOT_TYPE_TABLE,
            0,
            9,
            USED_FLAG_DYNAMICALLY_INDEXED,
        ));
        assert_eq!(parse_used_table_flags(&bytes), ((1u64 << 4) | (1u64 << 6) | (1u64 << 9), true, true));

        let high_slot = used_entry(RESOURCE_TYPE_UAV, ROOT_TYPE_TABLE, 0, 64, 0);
        assert_eq!(parse_used_table_flags(&high_slot), (0, true, true));
    }

    #[test]
    fn sentinel_round_trips_through_used_slice() {
        let meta = FssmDynamicHeapAccess {
            known: true,
            uav_any: false,
            uav_image: false,
            read_buffer: true,
            read_image: true,
            dynamic_table_mask: (1u64 << 2) | (1u64 << 55),
            dynamic_table_read: true,
            dynamic_table_uav: false,
            ps_user_sgprs: Some(17),
        };
        let used = vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 8,
                dwords: 8,
                user_data: 0,
                slot: 1,
            },
            meta.to_used_sentinel(),
        ];
        assert_eq!(FssmDynamicHeapAccess::from_used_slice(&used), Some(meta));
        assert_eq!(FssmDynamicHeapAccess::from_used_slice(&used[..1]), None);
    }

    #[test]
    fn sentinel_round_trips_the_pixel_user_sgpr_count() {
        for count in [None, Some(0), Some(8), Some(105), Some(254)] {
            let meta = FssmDynamicHeapAccess { ps_user_sgprs: count, ..FssmDynamicHeapAccess::NONE };
            assert_eq!(FssmDynamicHeapAccess::from_used_slice(&[meta.to_used_sentinel()]), Some(meta));
        }
        let closed = FssmDynamicHeapAccess { ps_user_sgprs: Some(6), ..FssmDynamicHeapAccess::FAIL_CLOSED };
        assert_eq!(FssmDynamicHeapAccess::from_used_slice(&[closed.to_used_sentinel()]), Some(closed));
        let saturated = FssmDynamicHeapAccess { ps_user_sgprs: Some(255), ..FssmDynamicHeapAccess::NONE };
        let back = FssmDynamicHeapAccess::from_used_slice(&[saturated.to_used_sentinel()]).unwrap();
        assert_eq!(back.ps_user_sgprs, Some(254));
    }

    #[test]
    fn multi_node_passthrough_walks_past_other_types() {
        let mut payload = vec![0u8; 0x200];
        let record_start = 0x40usize;
        let node1 = 0xc0usize;
        let node2 = 0xe0usize;
        let data_off = 0x120usize;
        put_u64(&mut payload, record_start + RECORD_PASSTHROUGH, node1 as u64);
        put_u64(&mut payload, node1, node2 as u64);
        put_u64(&mut payload, node1 + 8, 0);
        put_u32(&mut payload, node1 + 16, 0);
        put_u32(&mut payload, node1 + 20, 3);
        put_u64(&mut payload, node2, 0);
        put_u64(&mut payload, node2 + 8, data_off as u64);
        put_u32(&mut payload, node2 + 16, 16);
        put_u32(&mut payload, node2 + 20, PASSTHROUGH_TYPE_COMBINED_DESC_LOAD);
        payload[data_off + 4] = 2;
        payload[data_off + 5] = 0;
        payload[data_off + 6] = 15;
        let acc = parse_fssm_passthrough_heap_access(&payload, record_start as u64);
        assert!(acc.known && acc.read_buffer && !acc.read_image && !acc.uav_any);
    }
}
