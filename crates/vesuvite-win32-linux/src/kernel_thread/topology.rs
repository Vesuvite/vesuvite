use super::*;

pub(super) fn thread_object_for_handle(h: *mut c_void) -> Option<Arc<ThreadObject>> {
    if h as usize == CURRENT_THREAD_HANDLE {
        return Some(current_thread_object());
    }
    let entry = handles::get_wait(h as usize)?;
    match &entry.kind {
        WaitKind::Thread(obj) => Some(Arc::clone(obj)),
        _ => None,
    }
}

pub(super) fn tid_for_thread_handle(h: *mut c_void) -> Option<u32> {
    if h as usize == CURRENT_THREAD_HANDLE {
        return Some(current_tid());
    }
    thread_object_for_handle(h).map(|obj| obj.tid.load(Ordering::Acquire))
}

pub(super) fn online_cpu_count() -> u32 {
    sched_probe().process_mask.count_ones().max(1)
}

pub(crate) fn query_topology() -> (Vec<CoreTopology>, Vec<CacheTopology>) {
    let probe = sched_probe();
    (probe.cores.clone(), probe.caches.clone())
}

pub(crate) fn build_logical_processor_info_ex(relation: u32) -> Vec<u8> {
    let probe = sched_probe();
    let (cores, caches) = (&probe.cores, &probe.caches);
    let all_mask = probe.online_mask;
    let active_count = all_mask.count_ones() as u8;
    let mut out = Vec::new();

    if relation == RELATION_PROCESSOR_CORE || relation == RELATION_ALL {
        for core in cores {
            let mut rec = [0u8; 48];
            rec[0..4].copy_from_slice(&RELATION_PROCESSOR_CORE.to_le_bytes());
            rec[4..8].copy_from_slice(&48u32.to_le_bytes());
            rec[8] = u8::from(core.mask.count_ones() > 1);
            rec[9] = core.efficiency_class;
            rec[30..32].copy_from_slice(&1u16.to_le_bytes());
            rec[32..40].copy_from_slice(&core.mask.to_le_bytes());
            rec[40..42].copy_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&rec);
        }
    }

    if relation == RELATION_NUMA_NODE || relation == RELATION_ALL {
        let mut rec = [0u8; 48];
        rec[0..4].copy_from_slice(&RELATION_NUMA_NODE.to_le_bytes());
        rec[4..8].copy_from_slice(&48u32.to_le_bytes());
        rec[32..40].copy_from_slice(&all_mask.to_le_bytes());
        rec[40..42].copy_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&rec);
    }

    if relation == RELATION_CACHE || relation == RELATION_ALL {
        for cache in caches {
            let mut rec = [0u8; 56];
            rec[0..4].copy_from_slice(&RELATION_CACHE.to_le_bytes());
            rec[4..8].copy_from_slice(&56u32.to_le_bytes());
            rec[8] = cache.level;
            rec[9] = cache.associativity;
            rec[10..12].copy_from_slice(&cache.line_size.to_le_bytes());
            rec[12..16].copy_from_slice(&cache.size_bytes.to_le_bytes());
            rec[16..20].copy_from_slice(&cache.cache_type.to_le_bytes());
            rec[38..40].copy_from_slice(&1u16.to_le_bytes());
            rec[40..48].copy_from_slice(&cache.mask.to_le_bytes());
            rec[48..50].copy_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&rec);
        }
    }

    if relation == RELATION_PROCESSOR_PACKAGE || relation == RELATION_ALL {
        let mut rec = [0u8; 48];
        rec[0..4].copy_from_slice(&RELATION_PROCESSOR_PACKAGE.to_le_bytes());
        rec[4..8].copy_from_slice(&48u32.to_le_bytes());
        rec[30..32].copy_from_slice(&1u16.to_le_bytes());
        rec[32..40].copy_from_slice(&all_mask.to_le_bytes());
        rec[40..42].copy_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&rec);
    }

    if relation == RELATION_GROUP || relation == RELATION_ALL {
        let mut rec = [0u8; 80];
        rec[0..4].copy_from_slice(&RELATION_GROUP.to_le_bytes());
        rec[4..8].copy_from_slice(&80u32.to_le_bytes());
        rec[8..10].copy_from_slice(&1u16.to_le_bytes());
        rec[10..12].copy_from_slice(&1u16.to_le_bytes());
        rec[32] = active_count;
        rec[33] = active_count;
        rec[72..80].copy_from_slice(&all_mask.to_le_bytes());
        out.extend_from_slice(&rec);
    }

    out
}

pub(crate) unsafe extern "win64" fn get_logical_processor_information_ex(
    relationship: u32,
    buffer: *mut u8,
    return_length: *mut u32,
) -> i32 {
    if return_length.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let bytes = build_logical_processor_info_ex(relationship);
    let needed = bytes.len() as u32;
    let avail = unsafe { *return_length };
    unsafe { *return_length = needed };
    if buffer.is_null() || avail < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len()) };
    1
}
