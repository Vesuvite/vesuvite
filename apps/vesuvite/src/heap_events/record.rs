use super::*;

/// In place of `gpupool_record48_rebuild_q(set)`: whether it writes a
/// record is read at entry; then the function, and the record it wrote, by
/// the index it returns (passed back).
pub(super) extern "win64" fn record_rebuilt(set: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "win64" fn(usize) -> u64 = unsafe { original(RECORD_REBUILD) };
    if !heapfeed::on() {
        return original(set);
    }
    let Some((t, image)) = TABLE.get() else {
        return original(set);
    };
    let r = &t.record_pool;
    // SAFETY: the set the title passed, alive for this call.
    let writes = set != 0 && unsafe { load::<i64>(set + r.rebuild_at) } < 0;
    let result = original(set);
    if writes {
        // SAFETY: the title's global, the pool's descriptor (read only when
        // not 0): its records' base and stride.
        unsafe {
            let pool: usize = global(image + r.pool);
            if pool != 0 {
                let records: usize = load(pool + r.records_at);
                let stride = load::<u32>(pool + r.stride_at) as usize;
                let index = (result & r.index_mask) as usize;
                if records != 0 {
                    heapfeed::written(records + index * stride, r.record, Event::RecordPool);
                }
            }
        }
    }
    result
}

/// In place of `drawpacket_build(item, model, a, b, e)` (the fifth on the
/// stack, passed on there): the function, then the item's 92-byte draw
/// record, which it writes on every path after its write-backs.
pub(super) extern "win64" fn drawpacket_built(item: usize, model: usize, a: u64, b: u64, e: u64) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "win64" fn(usize, usize, u64, u64, u64) -> u64 = unsafe { original(DRAWPACKET_BUILD) };
    if !heapfeed::on() {
        return original(item, model, a, b, e);
    }
    let result = original(item, model, a, b, e);
    if item != 0
        && let Some((t, _)) = TABLE.get()
    {
        // SAFETY: the item the title passed; its caller uses it after the
        // call, so it is alive at the return.
        let record: usize = unsafe { load(item + t.draw_record_at) };
        if record != 0 {
            heapfeed::written(record, t.draw_record, Event::WriteBack);
        }
        let f = t.draw_packet;
        // SAFETY: as above; the function has filled these fields or left them 0.
        heapfeed::on_card::packet(|| unsafe {
            let args_count = load::<u32>(item + f.args_count_at) as usize;
            let in_block = load::<u32>(item + f.flags_at) & f.in_block != 0;
            let entries_bytes = if in_block { args_count * 16 } else { load::<u32>(item + f.entries_bytes_at) as usize };
            heapfeed::on_card::Packet {
                args: load(item + f.args_at),
                args_count,
                entries: load(item + f.entries_at),
                entries_bytes,
                entry: if in_block { 16 } else { 12 },
                view: load(item + f.view_at),
            }
        });
    }
    result
}

/// The drawpacket item of `entity` for `view` with sub-item 0, as the
/// title's `pass_entity_view_item_find(entity, view, 0)` finds it; 0 if it
/// has none.
///
/// # Safety
/// `entity` is an entity the title's list for the view names, alive while
/// the view's finish job runs, laid out as `t` says.
pub(super) unsafe fn view_item(t: &HeapEvents, entity: usize, view: u32) -> usize {
    let v = &t.view_items;
    // SAFETY: by the contract: the entity's count of items and their
    // addresses, each item's key read only when the address is not 0.
    unsafe {
        let count = (load::<u32>(entity + v.item_count_at) as usize).min(v.items_most);
        for i in 0..count {
            let item: usize = load(entity + v.items_at + size_of::<u64>() * i);
            if item == 0 {
                continue;
            }
            let key: u32 = load(item + v.item_key_at);
            if key >> v.view_shift == view && (key >> v.sub_shift) & v.sub_mask == 0 {
                return item;
            }
        }
    }
    0
}

/// The key of `object` in the frame's instance map as the finish job forms
/// it, with the pool index `pool` (the object's own, or another for the
/// test below); `None` when the pool has no descriptor (the job would fault
/// there, it does not turn).
///
/// # Safety
/// `object` is 0 or an object the view's list names, laid out as `v` says,
/// in an image at `image`.
pub(super) unsafe fn instance_key(v: &ViewItems, image: usize, object: usize, pool: usize) -> Option<u32> {
    if object == 0 {
        return Some(0x1FFFF);
    }
    // SAFETY: by the contract: the pools' table is the title's, each
    // descriptor's fields read only when it is not 0.
    unsafe {
        let descriptor: usize = global(image + v.pools + size_of::<u64>() * (pool & 0x1F));
        if descriptor == 0 {
            return None;
        }
        let base: usize = load(descriptor);
        let stride = load::<u32>(descriptor + v.pool_stride_at) as usize;
        let generations: usize = load(descriptor + v.pool_generations_at);
        if stride == 0 || generations == 0 || object < base {
            return None;
        }
        let index = ((object - base) / stride) as u32 & 0x1FFFF;
        let generation: u32 = load(generations + size_of::<u32>() * index as usize);
        Some(index | (pool as u32 & 0x1F) << 17 | (generation << 5) & 0xFFC0_0000)
    }
}

/// Whether the frame's instance map holds `key`, probed as its inserter
/// probes it (a group with an empty control byte ends the search).
///
/// # Safety
/// The map's globals are the title's, as `v` says, in an image at `image`.
pub(super) unsafe fn map_holds(v: &ViewItems, image: usize, key: u32) -> bool {
    // SAFETY: by the contract: the map's count and groups, each group read
    // only inside the count.
    unsafe {
        let groups_n = global::<u32>(image + v.map);
        let groups: usize = global(image + v.map + size_of::<u64>());
        if groups_n == 0 || groups == 0 || !groups_n.is_power_of_two() {
            return false;
        }
        let mut h = key ^ key >> 16;
        h = h.wrapping_mul(0x85EB_CA6B);
        h ^= h >> 13;
        h = h.wrapping_mul(0xC2B2_AE35);
        h ^= h >> 16;
        let tag = (h & 0x7F) as u8;
        let mut group = (h >> 7) & (groups_n - 1);
        for _ in 0..groups_n {
            let at = groups + v.map_group * group as usize;
            let mut empty = false;
            for i in 0..16 {
                let control: u8 = load(at + i);
                if control == tag && load::<u32>(at + 16 + 8 * i) == key {
                    return true;
                }
                empty |= control == 0x80;
            }
            if empty {
                return false;
            }
            group = (group + 1) & (groups_n - 1);
        }
        false
    }
}

/// How often the finish job was spared an object its map does not hold.
pub(super) static UNHELD: AtomicU64 = AtomicU64::new(0);

/// Calls the finish job `original` for `vis`, but first asks the frame's
/// instance map for every object of the view's list as the job will: the
/// job's own probe has no end, so one object the map does not hold keeps it
/// turning and the frame never begins (the stall reporter's "no frame
/// begun", then the title's watchdog). Such entries are left out of the
/// list the job reads (a list of our own, the title's put back at the
/// return), so their objects are not drawn in this view this frame, and
/// each case is told with what the map and the object say. Costs a hash
/// probe per entry; the list is untouched when every object is held.
///
/// # Safety
/// `vis` is the view the title passed to its finish job, at the job's entry.
pub(super) unsafe fn without_unheld(vis: usize, original: extern "win64" fn(usize) -> u64) -> u64 {
    let Some(&(ref t, image)) = TABLE.get() else {
        return original(vis);
    };
    let v = &t.view_items;
    if vis == 0 || v.map == 0 {
        return original(vis);
    }
    // SAFETY: the view the title passed and its list, which only its job
    // reads while it runs; each entry, object and entity as the job reads
    // them; the list's globals written back before the return.
    unsafe {
        let view = load::<i32>(vis + v.view_at);
        if view < 0 {
            return original(vis);
        }
        let list = image + v.lists + v.list_stride * view as usize;
        let count = global::<u32>(list + v.count_at) as usize;
        let entries: usize = global(list + v.entries_at);
        if entries == 0 || count == 0 {
            return original(vis);
        }
        if count > WALK_GUARD {
            walk_guard_passed("a view's list for its instance map", count, WALK_GUARD);
        }
        let unheld = |i: usize| -> Option<(usize, u32, usize)> {
            let entry = entries + v.entry * i;
            let entity: usize = load(entry + v.entry_entity_at);
            if entity != 0 && load::<u8>(entity + v.skip_at) & v.skip_bit != 0 {
                return None;
            }
            let object: usize = load(entry + v.entry_object_at);
            let pool = if object == 0 { 0 } else { load::<u8>(object + v.pool_at) as usize };
            let key = instance_key(v, image, object, pool)?;
            (!map_holds(v, image, key)).then_some((object, key, pool))
        };
        let Some(first) = (0..count).find(|&i| unheld(i).is_some()) else {
            return original(vis);
        };
        // Eight-byte words, as aligned as the title's entries.
        let words = v.entry / size_of::<u64>();
        let mut kept: Vec<u64> = Vec::with_capacity(count * words);
        let mut left = 0;
        for i in 0..count {
            let entry = entries + v.entry * i;
            if i >= first
                && let Some((object, key, pool)) = unheld(i)
            {
                left += 1;
                let n = UNHELD.fetch_add(1, Ordering::Relaxed);
                if n < 32 || n.is_power_of_two() {
                    let entity: usize = load(entry + v.entry_entity_at);
                    // The test of the bulk inserter, which takes the pool's
                    // index from a 4-bit field: does the map hold the object
                    // under the index's low four bits?
                    let low = instance_key(v, image, object, pool & 0xF).is_some_and(|k| map_holds(v, image, k));
                    tracing::warn!(
                        "view finish: the frame's instance map does not hold the object of entry {i} of view \
                         {view}'s {count} (object {object:#x}, pool {pool}, key {key:#010x}, entity \
                         {entity:#x}, has an item: {}); held under pool {}: {low}; map {} groups, {} entries; \
                         left out so the finish job does not turn for ever (case {})",
                        view_item(t, entity, view as u32) != 0,
                        pool & 0xF,
                        global::<u32>(image + v.map),
                        global::<u32>(image + v.map + 4),
                        n + 1,
                    );
                }
                continue;
            }
            kept.extend_from_slice(std::slice::from_raw_parts(entry as *const u64, words));
        }
        let entries_at = (list + v.entries_at) as *mut usize;
        let count_at = (list + v.count_at) as *mut u32;
        entries_at.write_volatile(kept.as_ptr() as usize);
        count_at.write_volatile((count - left) as u32);
        let result = original(vis);
        entries_at.write_volatile(entries);
        count_at.write_volatile(count as u32);
        result
    }
}

/// Each instance-list range (address, bytes) of a view's entities, in the list's order (`entities`; 0 none): `item_of` an entity's item (0 none), `lists_of` an item's ranges into the buffer; only ranges identical to those just told are not told again.
pub(super) fn view_lists(
    entities: impl IntoIterator<Item = usize>,
    mut item_of: impl FnMut(usize) -> usize,
    mut lists_of: impl FnMut(usize, &mut Vec<(usize, usize)>),
    mut tell: impl FnMut(usize, usize),
) {
    let (mut entity_was, mut item) = (0, 0);
    let (mut lists, mut told) = (Vec::new(), Vec::new());
    for entity in entities {
        if entity == 0 {
            continue;
        }
        if entity != entity_was {
            entity_was = entity;
            item = item_of(entity);
        }
        if item == 0 {
            continue;
        }
        lists.clear();
        lists_of(item, &mut lists);
        if lists == told {
            continue;
        }
        for &(at, bytes) in &lists {
            tell(at, bytes);
        }
        std::mem::swap(&mut lists, &mut told);
    }
}

/// In place of `frameheap_view_finish_fill_items(vis)`: the function, then each item's per-LOD instance lists, final now, for every entity of the view's CPU-path list, each list whole ([`view_lists`]).
pub(super) extern "win64" fn view_finished(vis: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "win64" fn(usize) -> u64 = unsafe { original(VIEW_FINISH) };
    // SAFETY: the view the title passed, at the entry of its finish job.
    let result = unsafe { without_unheld(vis, original) };
    if !heapfeed::on() {
        return result;
    }
    let Some((t, image)) = TABLE.get() else {
        return result;
    };
    if vis == 0 {
        return result;
    }
    let v = &t.view_items;
    // SAFETY: the view the title passed, alive at the return (its finish
    // job goes on with it); the view's list of CPU-path instances, which the
    // function has just walked and no other thread changes while the view's
    // job runs; each entity and item as the function read them.
    unsafe {
        let view = load::<i32>(vis + v.view_at);
        if view < 0 {
            return result;
        }
        let list = image + v.lists + v.list_stride * view as usize;
        let count = global::<u32>(list + v.count_at) as usize;
        let entries: usize = global(list + v.entries_at);
        if entries == 0 {
            return result;
        }
        // The whole list, as the function walked it: past the guard is an error, not a stop.
        if count > WALK_GUARD {
            walk_guard_passed("a view's list for its instance lists", count, WALK_GUARD);
        }
        view_lists(
            (0..count).map(|i| load::<usize>(entries + v.entry * i + v.entry_entity_at)),
            |entity| view_item(t, entity, view as u32),
            |item, lists| {
                let record: usize = load(item + t.draw_record_at);
                if record == 0 {
                    return;
                }
                let bytes = load::<u32>(record + v.record_count_at) as usize * v.list_entry;
                for lod in 0..v.lods {
                    let lod_list: usize = load(item + v.lod_lists_at + size_of::<u64>() * lod);
                    if lod_list != 0 && bytes != 0 {
                        lists.push((lod_list, bytes));
                    }
                }
            },
            |at, bytes| heapfeed::written(at, bytes, Event::InstanceLists),
        );
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn told(entities: &[usize], item_of: impl Fn(usize) -> usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        view_lists(
            entities.iter().copied(),
            item_of,
            |item, lists| lists.extend([(item * 0x100, 0x40), (item * 0x100 + 0x80, 0x40)]),
            |at, bytes| out.push((at, bytes)),
        );
        out
    }

    #[test]
    fn every_entity_of_the_list_is_told_and_no_entity_is_left_out() {
        assert_eq!(told(&[1, 0, 2, 3], |e| e), [(0x100, 0x40), (0x180, 0x40), (0x200, 0x40), (0x280, 0x40), (0x300, 0x40), (0x380, 0x40)]);
    }

    #[test]
    fn only_the_ranges_just_told_are_not_told_again() {
        assert_eq!(told(&[1, 1, 2, 2], |_| 5), [(0x500, 0x40), (0x580, 0x40)]);
        assert_eq!(told(&[1, 2, 1], |e| e).len(), 6);
    }

    #[test]
    fn an_entity_without_an_item_tells_nothing_and_its_neighbours_still_tell() {
        assert_eq!(told(&[1, 9, 1], |e| if e == 9 { 0 } else { e }), [(0x100, 0x40), (0x180, 0x40)]);
    }
}
