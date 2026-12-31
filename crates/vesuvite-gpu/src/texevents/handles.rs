#[allow(unused_imports)]
use super::*;

/// The title gave the placed chunk `[start, start + len)` (window-B
/// address) back to the pager (`crate::streamed::released`).
pub(crate) fn released(start: usize, len: usize) {
    let gone = release(start as u64, len as u64, RELEASES);
    crate::list::pager_released(crate::list::Lay::ViewedInChunk, start as u64, len as u64, gone as usize);
}

/// GPU memory `[at, at + len)` of the streaming allocator's arena went
/// back (`crate::pager`: a release of GPU chunks, or the mip code's unmap).
/// Called with the allocator's lock held: this takes
/// two locks of its own, and, to name the lists that hold packets then, that of their registry.
pub fn unmapped(at: usize, len: usize) {
    let gone = release(at as u64, len as u64, UNMAPS);
    crate::list::pager_released(crate::list::Lay::ViewedInBlock, at as u64, len as u64, gone as usize);
}

/// The mip handle `handle` was released (`crate::mips::release`): its entry leaves, and the records that name it are told.
pub(crate) fn handle_released(handle: u64) {
    let _ = release(handle, 1, HANDLE_RELEASES);
}

/// `hosted`, the texture of the entry at `at` (or one waiting behind it), will never be sent (counted by who finds it): one that never was leaves the registry, and the records that name it are told: they show the one that waited behind it, or null until the next texture there. One sent before stays as it is.
pub(crate) fn give_up(at: u64, hosted: &Arc<Hosted>) {
    if !copy_sent(hosted) && registry().forget_texture(at, hosted) {
        told(at);
    }
}

/// The mip handle `handle` (`crate::mips`) shows `hosted`, of `shape`, of
/// description `key` from title level `first` on, from now on (its
/// exchange, queued behind the texture's copies under the ops queue's
/// lock). `hosted` may be the entry of other handles already, or one that
/// left the registry and is kept (`crate::mips`, the kept textures): it is
/// in the registry again.
///
/// What a record finds at the handle ([`find`]) is the entry's texture. A
/// storage worker exchanges at any time, a drain's among them: after the
/// drain took the queued ops (`Host::mips_send`) the new texture's copies go
/// ahead of the next submission's lists, not this one's. So a texture no
/// drain has sent ([`Hosted::set_sent`]) does not replace the entry: it waits
/// behind it ([`AddrShard`]'s `waiting`), and records go on showing the
/// entry's texture until the drain that sends the new texture's copies makes
/// it the entry ([`handle_sent`]).
///
/// A texture already sent (a kept one drained before) replaces the entry
/// at once, and those waiting before it are passed over; so does any
/// texture at a handle with no entry yet (its first: no older texture to
/// show; a record shows it once it is sent).
pub(crate) fn handle_shows(handle: u64, key: [u32; 14], first: u32, shape: Arc<Shape>, hosted: Arc<Hosted>) {
    let serial = SERIAL.fetch_add(1, Relaxed);
    let frame = crate::frame::current();
    let replaced = {
        let mut shard = registry().addr_bucket(handle).lock.write().unwrap_or_else(|e| e.into_inner());
        let waits = hosted.sent.load(Relaxed) == 0 && shard.entries.contains_key(&handle);
        hosted.enter();
        let entry = Entry {
            key,
            first,
            serial,
            kind: LEVELS,
            shape,
            hosted,
            hash: None,
            frame,
            #[cfg(feature = "diagnostics")]
            chain: Default::default(),
        };
        if waits {
            shard.waiting.entry(handle).or_default().push(entry);
            add(HANDLE_WAITED, 1);
            false
        } else {
            if let Some(old) = shard.insert_entry(handle, entry) {
                old.hosted.leave();
            }
            if let Some(passed) = shard.waiting.remove(&handle) {
                add(HANDLE_PASSED, passed.len() as u64);
                for e in passed {
                    e.hosted.leave();
                }
            }
            true
        }
    };
    if replaced {
        told(handle);
    }
}

/// A drain sent `hosted`'s copies ahead of its submission's lists
/// (`Host::mips_send`, after [`Hosted::set_sent`]): if it waits behind the
/// handle's entry ([`handle_shows`]), it is the entry from now on, which the
/// records that name the handle are told, and those that waited
/// before it, exchanged earlier and never shown, are passed over. One
/// that waits behind it stays, for the drain that sends it.
pub(crate) fn handle_sent(handle: u64, hosted: &Arc<Hosted>) {
    {
        let mut shard = registry().addr_bucket(handle).lock.write().unwrap_or_else(|e| e.into_inner());
        let Some(waiting) = shard.waiting.get_mut(&handle) else { return };
        let Some(at) = waiting.iter().position(|e| Arc::ptr_eq(&e.hosted, hosted)) else { return };
        let mut ahead: Vec<Entry> = waiting.drain(..=at).collect();
        if waiting.is_empty() {
            shard.waiting.remove(&handle);
        }
        let Some(entry) = ahead.pop() else { return };
        add(HANDLE_PASSED, ahead.len() as u64);
        for e in ahead {
            e.hosted.leave();
        }
        let Some(shown) = shard.entries.get_mut(&handle) else {
            entry.hosted.leave();
            return;
        };
        std::mem::replace(shown, entry).hosted.leave();
        add(HANDLE_SENT, 1);
    }
    told(handle);
}

/// `len` bytes of the upload memory the registry's copies are cut from: the
/// buffer, the offset in it, where the CPU writes them (`crate::mips`).
#[track_caller]
pub(crate) fn upload_memory(len: u64) -> Option<(HostBuffer, u64, *mut u8)> {
    cut_upload(len)
}

/// The memory `[start, start + len)` holds no texture any more: the entries
/// starting there leave the registry, their queued uploads are dropped,
/// and the records that name them are told. The entries removed.
pub(super) fn release(start: u64, len: u64, why: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    add(why, 1);
    let end = start.saturating_add(len);
    let reg = registry();
    let mut removed = 0u64;
    let evict = |s: usize| {
        let gone = reg.evict_shard(s, start, end, || {
            with_queue(|q| q.drop_uploads(|a| (start..end).contains(&a) && addr_shard_idx(a) == s));
            nudge_reader();
        });
        for &a in &gone {
            told(a);
        }
        gone.len() as u64
    };
    if len == 1 {
        removed += evict(addr_shard_idx(start));
    } else {
        for s in 0..ADDR_SHARDS {
            removed += evict(s);
        }
    }
    add(REMOVED, removed);
    #[cfg(feature = "diagnostics")]
    if reg.prev_entry_meets(start, end) {
        add(OVERLAP_LEFT, 1);
    }
    removed
}

/// A write of the layer's own into title memory `[at, at + len)`
/// (`crate::watch::writing`): an entry whose range it meets is counted and
/// uploaded again at the next drain. `at` may be the pager's CPU window.
pub(crate) fn ours(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let reg = registry();
    let mut queued = false;
    for from in [Some(at), crate::streamed::alias(at)].into_iter().flatten() {
        let (start, end) = (from as u64, (from as u64).saturating_add(len as u64));
        let hit = reg.meeting(start, end);
        for a in hit {
            let bucket = reg.addr_bucket(a);
            let shard = bucket.lock.read().unwrap_or_else(|e| e.into_inner());
            let Some(e) = shard.entries.get(&a) else { continue };
            add(OWN_WRITES, 1);
            #[cfg(feature = "diagnostics")]
            follow(
                OWN_WRITE,
                (a, e.serial),
                None,
                crate::frame::current(),
                format!("write {start:#x}+{:#x}", end - start),
            );
            e.hosted.queued.fetch_add(1, Relaxed);
            let late = Late::new(e.hosted.clone(), e.shape.clone(), a);
            with_queue(|q| {
                q.push_upload(late, crate::frame::current());
                bucket.queued_uploads.fetch_add(1, Ordering::Release);
            });
            queued = true;
        }
    }
    if queued {
        wake_reader();
    }
}
