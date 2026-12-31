use std::collections::{BTreeMap, BTreeSet};

use super::descriptors::encode_vsharp;
use super::linear_image::validate_texels;
use super::types::*;

pub(super) fn invalid(detail: impl Into<String>) -> Failure {
    Failure {
        phase: FailurePhase::ValidateResource,
        target: None,
        case: None,
        detail: detail.into(),
        is_gpu_fault: false,
    }
}

pub fn root_user_data(arg: &RootArg) -> Result<(u8, u8), Failure> {
    match arg {
        RootArg::Constants {
            slot: RootSlot(slot @ (0 | 4)),
            words,
        } if (1..=4).contains(&words.len()) => {
            Ok((if *slot == 0 { 0 } else { 12 }, words.len() as u8))
        }
        RootArg::BufferBda {
            slot: RootSlot(1), ..
        } => Ok((4, 2)),
        RootArg::BufferBda {
            slot: RootSlot(2), ..
        } => Ok((6, 2)),
        RootArg::GuestTable {
            slot: RootSlot(3), ..
        } => Ok((8, 1)),
        RootArg::BufferBda {
            slot: RootSlot(4), ..
        } => Ok((12, 2)),
        _ => Err(invalid(
            "unsupported root slot, argument type or dword count",
        )),
    }
}

pub fn validate_root_user_sgprs(plan: &ResourcePlan, user_sgpr_count: u8) -> Result<(), Failure> {
    for arg in &plan.root_args {
        let (user_data, count) = root_user_data(arg)?;
        if user_data + count > user_sgpr_count {
            return Err(invalid(format!(
                "root layout s{}..s{} exceeds declared {user_sgpr_count} user SGPRs",
                user_data,
                user_data + count
            )));
        }
    }
    Ok(())
}

pub fn validate_resource_plan(plan: &ResourcePlan) -> Result<(), Failure> {
    let mut buffers = BTreeMap::new();
    for b in &plan.buffers {
        if buffers.insert(b.id, b).is_some() {
            return Err(invalid(format!("duplicate {:?}", b.id)));
        }
        if b.init_bytes.is_empty() && b.guard_tail_bytes == 0 {
            return Err(invalid(format!("{:?}: empty buffer allocation", b.id)));
        }
        encode_vsharp(0, b)?;
    }
    let buffer = |id: BufferId| {
        buffers
            .get(&id)
            .copied()
            .ok_or_else(|| invalid(format!("missing {id:?}")))
    };
    let mut images = BTreeSet::new();
    for image in &plan.images {
        if !images.insert(image.id) {
            return Err(invalid(format!("duplicate {:?}", image.id)));
        }
        validate_texels(image)?;
    }
    let mut samplers = BTreeSet::new();
    for sampler in &plan.samplers {
        if !samplers.insert(sampler.id) {
            return Err(invalid(format!("duplicate {:?}", sampler.id)));
        }
    }
    let mut roots = BTreeSet::new();
    let mut base = None;
    let valid_entry = TABLE_ENTRY_BASE..vesuvite_shader::emit::SLOT_STRIDES_COUNT;
    for arg in &plan.root_args {
        root_user_data(arg)?;
        let slot = match arg {
            RootArg::Constants { slot, .. } => slot,
            RootArg::BufferBda {
                slot,
                buffer: id,
                kind,
            } => {
                buffer(*id)?;
                if !matches!(kind, 0 | 2 | 3) {
                    return Err(invalid(format!("unknown BDA kind {kind} in {slot:?}")));
                }
                slot
            }
            RootArg::GuestTable { slot, base_entry } => {
                if !valid_entry.contains(&base_entry.0) {
                    return Err(invalid(format!("invalid table base {base_entry:?}")));
                }
                base = Some(*base_entry);
                slot
            }
        };
        if !roots.insert(*slot) {
            return Err(invalid(format!("invalid or overlapping {slot:?}")));
        }
    }
    let mut entries = BTreeSet::new();
    let mut slots = BTreeSet::new();
    for binding in &plan.table_bindings {
        let HeapTableBinding {
            entry,
            slot,
            target,
        } = *binding;
        if !valid_entry.contains(&entry.0)
            || !entries.insert(entry)
            || base.is_none_or(|first| entry < first)
        {
            return Err(invalid(format!("unreachable or duplicate {entry:?}")));
        }
        if !(LIVE_HEAP_SLOT..TITLE_NULL_SLOT).contains(&slot.0) || !slots.insert(slot) {
            return Err(invalid(format!("reserved or aliased {slot:?}")));
        }
        match target {
            HeapTarget::Buffer(id) => {
                buffer(id)?;
            }
            HeapTarget::Image(id) if !images.contains(&id) => {
                return Err(invalid(format!("missing {id:?}")));
            }
            HeapTarget::Image(_) => {}
        }
    }
    for check in &plan.buffer_checks {
        validate_access(buffer(check.buffer)?, check)?;
    }
    for access in &plan.direct_checks {
        let start = i128::from(access.base_offset) + i128::from(access.signed_offset);
        physical_range(buffer(access.buffer)?, start, access.width_bytes)?;
    }
    Ok(())
}

// Widen before adding signed offsets so neither u64 wrap nor early unsigned conversion hides an escape.
fn physical_range(spec: &BufferSpec, start: i128, bytes: u32) -> Result<(), Failure> {
    let end = start + i128::from(bytes);
    let capacity = spec.init_bytes.len() as i128 + i128::from(spec.guard_tail_bytes);
    if bytes == 0 || start < 0 || end > capacity {
        return Err(invalid(format!(
            "{:?}: byte range [{start}, {end}) outside {capacity}-byte BO or empty",
            spec.id
        )));
    }
    Ok(())
}

fn validate_smem_access(
    spec: &BufferSpec,
    check: &BufferAccessCheck,
    dwords: u32,
) -> Result<(), Failure> {
    if dwords == 0 {
        return Err(invalid("invalid SMEM buffer access width"));
    }
    if !(0..=1_048_575).contains(&check.inst_offset) {
        return Err(invalid(format!(
            "{:?}: SMEM buffer inst_offset {} outside unsigned 20-bit range",
            spec.id, check.inst_offset
        )));
    }
    let effective = i128::from(check.soffset) + i128::from(check.inst_offset);
    let aligned = effective & !3;
    let limit = i128::from(check.num_records) * i128::from(check.stride.max(1));
    for k in 0..dwords {
        let dword_start = aligned + i128::from(k) * 4;
        if dword_start >= limit {
            break;
        }
        physical_range(spec, dword_start, 4).map_err(|mut err| {
            err.detail = format!("smem dword {k}: {}", err.detail);
            err
        })?;
    }
    Ok(())
}

fn validate_access(spec: &BufferSpec, check: &BufferAccessCheck) -> Result<(), Failure> {
    if check.swizzle_enable || check.add_tid_enable {
        return Err(invalid(format!(
            "{:?}: SWIZZLE_ENABLE or ADD_TID_ENABLE",
            spec.id
        )));
    }
    if (check.stride, check.num_records, check.oob_select)
        != (spec.stride, spec.num_records, spec.oob_select)
    {
        return Err(invalid(format!(
            "{:?}: access check disagrees with V#",
            spec.id
        )));
    }
    if check.soffset > u64::from(u32::MAX) {
        return Err(invalid(format!(
            "{:?}: soffset {} exceeds 32-bit SGPR range",
            spec.id, check.soffset
        )));
    }
    let (formatted_dwords, count, bytes) = match check.granularity {
        AccessGranularity::SmemPerDword(dwords) => {
            return validate_smem_access(spec, check, dwords);
        }
        AccessGranularity::AllOrNothing(n) if n != 0 => (None, 1, n),
        AccessGranularity::Formatted {
            opcode_dwords,
            payload_bytes,
        } if opcode_dwords != 0 && payload_bytes != 0 => (Some(opcode_dwords), 1, payload_bytes),
        AccessGranularity::PerDword(n) if n != 0 => (None, n, 4),
        _ => return Err(invalid("invalid buffer access width")),
    };
    if !(0..=4095).contains(&check.inst_offset) {
        return Err(invalid(format!(
            "{:?}: buffer inst_offset {} outside unsigned 12-bit range",
            spec.id, check.inst_offset
        )));
    }
    let mut active = check.active_mask;
    while active != 0 {
        let lane = active.trailing_zeros() as usize;
        active &= active - 1;
        let (&index, &voffset) = check
            .lane_indices
            .get(lane)
            .zip(check.lane_voffsets.get(lane))
            .ok_or_else(|| {
                invalid(format!(
                    "{:?}: missing address for active lane {lane}",
                    spec.id
                ))
            })?;
        let voffset_u = i128::from(u64::from(voffset as u32));
        let field = voffset_u + i128::from(check.inst_offset);
        let offset = i128::from(check.soffset) + field;
        for k in 0..count {
            let component = i128::from(k) * 4;
            let end = component + i128::from(bytes);
            let suppressed = match (spec.oob_select, formatted_dwords) {
                (0, Some(_)) => index >= spec.num_records || field >= i128::from(spec.stride),
                (0, None) => index >= spec.num_records || field + end > i128::from(spec.stride),
                (1, _) => index >= spec.num_records,
                (3, Some(opcode_dwords)) => {
                    let fits_bytes = offset + end <= i128::from(spec.num_records);
                    let fits_dwords = offset + component + i128::from(opcode_dwords)
                        <= i128::from(spec.num_records);
                    if fits_bytes != fits_dwords {
                        return Err(invalid(format!(
                            "{:?}: lane {lane} ambiguous formatted mode-3 payload boundary",
                            spec.id
                        )));
                    }
                    !fits_bytes
                }
                (3, None) => offset + end > i128::from(spec.num_records),
                _ => return Err(invalid("unchecked OOB_SELECT")),
            };
            if suppressed {
                // All later components have the same index and a larger end offset.
                break;
            }
            let start = offset + i128::from(index) * i128::from(spec.stride) + component;
            physical_range(spec, start, bytes).map_err(|mut err| {
                err.detail = format!("lane {lane} unit {k}: {}", err.detail);
                err
            })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use AccessGranularity::*;

    fn fixture(mode: u8, stride: u32, records: u32, capacity: usize) -> ResourcePlan {
        let buffer = BufferId(1);
        ResourcePlan {
            buffers: vec![BufferSpec {
                id: buffer,
                name: String::new(),
                usage: BufferUsage::StorageReadOnly,
                stride,
                num_records: records,
                format: 20,
                oob_select: mode,
                init_bytes: vec![0; capacity],
                guard_tail_bytes: 0,
                readback: false,
            }],
            buffer_checks: vec![BufferAccessCheck {
                buffer,
                soffset: 0,
                inst_offset: 0,
                stride,
                num_records: records,
                oob_select: mode,
                swizzle_enable: false,
                add_tid_enable: false,
                granularity: AllOrNothing(4),
                lane_indices: vec![0],
                lane_voffsets: vec![0],
                active_mask: 1,
            }],
            ..Default::default()
        }
    }

    #[test]
    fn structured_soffset_can_escape_even_when_the_record_fits() {
        let mut p = fixture(0, 4, 1, 4096);
        p.buffer_checks[0].soffset = 4096;
        assert!(validate_resource_plan(&p).is_err());
        p.buffers[0].guard_tail_bytes = 4;
        validate_resource_plan(&p).unwrap();
        p.buffer_checks[0].soffset = u64::from(u32::MAX);
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].inst_offset = 1;
        validate_resource_plan(&p).unwrap();
        p.buffer_checks[0].soffset = u64::from(u32::MAX) + 1;
        assert!(validate_resource_plan(&p).is_err());
    }

    #[test]
    fn index_only_does_not_suppress_offen_or_negative_fields() {
        let mut p = fixture(1, 4, 1, 4096);
        p.buffer_checks[0].lane_voffsets[0] = 4096;
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].lane_indices[0] = 1;
        validate_resource_plan(&p).unwrap();
        p.buffer_checks[0].lane_indices[0] = 0;
        p.buffer_checks[0].lane_voffsets[0] = -1;
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].soffset = 1;
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].soffset = 0;
        p.buffer_checks[0].inst_offset = 1;
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].lane_voffsets[0] = 0;
        p.buffer_checks[0].lane_indices[0] = 1;
        p.buffer_checks[0].inst_offset = 4095;
        validate_resource_plan(&p).unwrap();
        p.buffer_checks[0].inst_offset = 4096;
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].inst_offset = -1;
        assert!(validate_resource_plan(&p).is_err());
    }

    #[test]
    fn raw_exact_end_is_live_and_x4_suppresses_only_the_last_two_dwords() {
        let mut p = fixture(3, 0, 12, 12);
        p.buffer_checks[0].soffset = 4;
        p.buffer_checks[0].granularity = AllOrNothing(8);
        validate_resource_plan(&p).unwrap();
        p.buffers[0].init_bytes.pop();
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].granularity = AllOrNothing(16);
        validate_resource_plan(&p).unwrap();
        p.buffer_checks[0].granularity = PerDword(4);
        assert!(validate_resource_plan(&p).is_err());
        p.buffers[0].init_bytes.push(0);
        validate_resource_plan(&p).unwrap();
        p.buffers[0].init_bytes.truncate(4);
        p.buffer_checks[0].granularity = PerDword(1);
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].lane_voffsets[0] = -1;
        validate_resource_plan(&p).unwrap();

        let mut huge = fixture(3, 0, 0x9000_0000, 16);
        huge.buffer_checks[0].lane_voffsets[0] = i32::MIN;
        assert!(validate_resource_plan(&huge).is_err());
    }

    #[test]
    fn formatted_mode0_checks_start_and_mode3_rejects_ambiguous_boundary() {
        let mut mode0 = fixture(0, 16, 1, 16);
        mode0.buffer_checks[0].inst_offset = 12;
        mode0.buffer_checks[0].granularity = Formatted {
            opcode_dwords: 4,
            payload_bytes: 16,
        };
        assert!(validate_resource_plan(&mode0).is_err());
        mode0.buffers[0].init_bytes.resize(28, 0);
        validate_resource_plan(&mode0).unwrap();
        mode0.buffers[0].init_bytes.resize(16, 0);
        mode0.buffer_checks[0].inst_offset = 16;
        validate_resource_plan(&mode0).unwrap();

        let mut mode3_x_fmt62 = fixture(3, 0, 1, 32);
        mode3_x_fmt62.buffer_checks[0].granularity = Formatted {
            opcode_dwords: 1,
            payload_bytes: 8,
        };
        let err = validate_resource_plan(&mode3_x_fmt62).unwrap_err();
        assert!(err.detail.contains("ambiguous formatted mode-3"));
        mode3_x_fmt62.buffers[0].num_records = 8;
        mode3_x_fmt62.buffer_checks[0].num_records = 8;
        validate_resource_plan(&mode3_x_fmt62).unwrap();
        mode3_x_fmt62.buffers[0].num_records = 1;
        mode3_x_fmt62.buffer_checks[0].num_records = 1;
        mode3_x_fmt62.buffer_checks[0].inst_offset = 1;
        validate_resource_plan(&mode3_x_fmt62).unwrap();

        let mut mode3_xyzw_fmt75 = fixture(3, 0, 12, 32);
        mode3_xyzw_fmt75.buffer_checks[0].granularity = Formatted {
            opcode_dwords: 4,
            payload_bytes: 16,
        };
        let err = validate_resource_plan(&mode3_xyzw_fmt75).unwrap_err();
        assert!(err.detail.contains("ambiguous formatted mode-3"));
        mode3_xyzw_fmt75.buffers[0].num_records = 16;
        mode3_xyzw_fmt75.buffer_checks[0].num_records = 16;
        validate_resource_plan(&mode3_xyzw_fmt75).unwrap();
        mode3_xyzw_fmt75.buffers[0].num_records = 12;
        mode3_xyzw_fmt75.buffer_checks[0].num_records = 12;
        mode3_xyzw_fmt75.buffer_checks[0].inst_offset = 12;
        validate_resource_plan(&mode3_xyzw_fmt75).unwrap();
    }

    #[test]
    fn rejects_unsupported_controls_and_missing_active_lane_data() {
        for p in [fixture(2, 4, 1, 4), fixture(3, 4, 4, 4)] {
            assert!(validate_resource_plan(&p).is_err());
        }
        let mut p = fixture(0, 4, 1, 4);
        p.buffer_checks[0].swizzle_enable = true;
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].swizzle_enable = false;
        p.buffer_checks[0].add_tid_enable = true;
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].add_tid_enable = false;
        p.buffer_checks[0].active_mask = 1 << 63;
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].lane_indices.resize(64, 0);
        p.buffer_checks[0].lane_voffsets.resize(64, 0);
        validate_resource_plan(&p).unwrap();
    }

    #[test]
    fn structured_lane_address_includes_index_stride_and_signed_offset() {
        let mut p = fixture(0, 16, 3, 31);
        let c = &mut p.buffer_checks[0];
        c.lane_indices = vec![0, 1];
        c.lane_voffsets = vec![-1, 7];
        c.inst_offset = 1;
        c.granularity = PerDword(4);
        validate_resource_plan(&p).unwrap();
        p.buffer_checks[0].active_mask = 3;
        let err = validate_resource_plan(&p).unwrap_err();
        assert!(err.detail.contains("lane 1 unit 1"));
        p.buffers[0].init_bytes.push(0);
        validate_resource_plan(&p).unwrap();
        p.buffer_checks[0].num_records = 1;
        assert!(validate_resource_plan(&p).is_err());
    }

    #[test]
    fn smem_checks_aligned_dword_starts_and_unsigned_offsets() {
        let mut p = fixture(3, 0, 5, 4);
        let c = &mut p.buffer_checks[0];
        c.granularity = SmemPerDword(1);
        c.inst_offset = 4;
        c.lane_indices.clear();
        c.lane_voffsets.clear();
        c.active_mask = 0;
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].inst_offset = 7;
        assert!(validate_resource_plan(&p).is_err());
        p.buffers[0].guard_tail_bytes = 4;
        validate_resource_plan(&p).unwrap();
        p.buffers[0].guard_tail_bytes = 0;
        p.buffers[0].num_records = 4;
        p.buffer_checks[0].num_records = 4;
        p.buffer_checks[0].inst_offset = 4;
        validate_resource_plan(&p).unwrap();

        let mut p = fixture(3, 0, 8, 7);
        let c = &mut p.buffer_checks[0];
        c.granularity = SmemPerDword(2);
        c.soffset = 8;
        c.inst_offset = -4;
        assert!(validate_resource_plan(&p).is_err());
        p.buffers[0].init_bytes.push(0);
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].soffset = 1_048_576;
        p.buffer_checks[0].inst_offset = -1;
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].soffset = 4;
        p.buffer_checks[0].inst_offset = 0;
        validate_resource_plan(&p).unwrap();
        p.buffer_checks[0].soffset = 0;
        p.buffer_checks[0].inst_offset = 1_048_575;
        validate_resource_plan(&p).unwrap();
        p.buffer_checks[0].inst_offset = 1_048_576;
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].inst_offset = 0;
        p.buffer_checks[0].soffset = u64::from(u32::MAX) + 1;
        assert!(validate_resource_plan(&p).is_err());
        p.buffer_checks[0].soffset = 0;
        p.buffer_checks[0].granularity = SmemPerDword(0);
        assert!(validate_resource_plan(&p).is_err());

        let mut p = fixture(0, 16, 2, 31);
        p.buffer_checks[0].granularity = SmemPerDword(2);
        p.buffer_checks[0].inst_offset = 28;
        assert!(validate_resource_plan(&p).is_err());
        p.buffers[0].init_bytes.push(0);
        validate_resource_plan(&p).unwrap();
    }

    #[test]
    fn empty_buffers_fail_resource_validation() {
        let mut p = fixture(3, 0, 0, 0);
        p.buffer_checks.clear();
        let err = validate_resource_plan(&p).unwrap_err();
        assert_eq!(err.phase, FailurePhase::ValidateResource);
        p.buffers[0].guard_tail_bytes = 4;
        validate_resource_plan(&p).unwrap();
    }

    #[test]
    fn direct_offsets_are_signed_and_cannot_wrap() {
        let mut p = fixture(3, 0, 4, 4);
        for (base_offset, signed_offset, valid) in [
            (1, -1, true),
            (0, -1, false),
            (1, 0, false),
            (u64::MAX, 1, false),
            (u64::MAX - 2, 0, false),
            (0, i64::MIN, false),
        ] {
            p.direct_checks = vec![DirectAccessCheck {
                buffer: BufferId(1),
                base_offset,
                signed_offset,
                width_bytes: 4,
            }];
            assert_eq!(validate_resource_plan(&p).is_ok(), valid);
        }
    }

    #[test]
    fn duplicate_ids_and_dangling_accesses_fail_validation() {
        let mut p = fixture(3, 0, 4, 4);
        p.buffers.push(p.buffers[0].clone());
        assert!(validate_resource_plan(&p).is_err());
        p.buffers.pop();
        p.images.push(ImageSpec {
            id: ImageId(1),
            name: String::new(),
            shape: ImageShape::Dim2D,
            format: ImageFormat::R32Uint,
            width: 1,
            height: 1,
            depth_or_layers: 1,
            mips: 1,
            storage: false,
            canonical_texels: vec![0; 4],
            readback: false,
        });
        p.samplers.push(SamplerSpec {
            id: SamplerId(1),
            words: SAMPLER_POINT_POINT_CLAMP,
            is_ps: false,
            linear_filter: false,
            compare: false,
        });
        validate_resource_plan(&p).unwrap();
        p.images.push(p.images[0].clone());
        assert!(validate_resource_plan(&p).is_err());
        p.images.pop();
        p.samplers.push(p.samplers[0].clone());
        assert!(validate_resource_plan(&p).is_err());
        p.samplers.pop();
        p.buffer_checks[0].buffer = BufferId(2);
        assert!(validate_resource_plan(&p).is_err());
    }

    #[test]
    fn roots_entries_and_live_slots_do_not_alias() {
        let mut p = fixture(3, 0, 4, 4);
        let entry = HeapEntry(TABLE_ENTRY_BASE);
        p.root_args.push(RootArg::GuestTable {
            slot: RootSlot(3),
            base_entry: entry,
        });
        let binding = HeapTableBinding {
            entry,
            slot: HeapSlot(LIVE_HEAP_SLOT),
            target: HeapTarget::Buffer(BufferId(1)),
        };
        p.table_bindings.push(binding);
        validate_resource_plan(&p).unwrap();
        for slot in [0, TITLE_NULL_SLOT, HEAP_NULL_SLOT] {
            p.table_bindings[0].slot = HeapSlot(slot);
            assert!(validate_resource_plan(&p).is_err());
        }
        p.table_bindings[0] = binding;
        p.table_bindings.push(HeapTableBinding {
            entry: HeapEntry(entry.0 + 1),
            ..binding
        });
        assert!(validate_resource_plan(&p).is_err());
        p.table_bindings[1].slot = HeapSlot(2);
        validate_resource_plan(&p).unwrap();
        p.table_bindings[1].entry = entry;
        assert!(validate_resource_plan(&p).is_err());
        p.table_bindings.pop();
        p.root_args.push(RootArg::GuestTable {
            slot: RootSlot(3),
            base_entry: entry,
        });
        assert!(validate_resource_plan(&p).is_err());
    }
}
