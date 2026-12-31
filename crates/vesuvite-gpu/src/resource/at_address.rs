#[allow(unused_imports)]
use super::*;
use crate::packets::check::at as check;

/// [`create_at_address`] at a handle (`crate::mips`).
///
/// A mip handle: the title's `tex_create_d3d_resource` asks for an object
/// at the texture's memory for a class that is always in place. Such a
/// texture has no resource object, like every other mip texture: the
/// title's paths to one test for it. Success, with none.
///
/// A loaded handle: a resource object whose host copy is the handle's own
/// texture, so the title's lists use it (copies, barriers, the states its
/// uses need) as any object's. It has no memory: nothing reads or uploads
/// one for it ([`texture_memory`] has none; it counts as written by the
/// host, so no sweep takes it), and its GPU address is the
/// handle. The handle's texture is the layer's own
/// ([`HostTexture::rest`]): the title's barriers of the object are not
/// passed to it, and it is in its resting state when any list that names
/// it runs (its upload's drain goes ahead of every list of the submission
/// that first could; `crate::mips` counts a layout that writes).
pub(super) fn at_handle(handle: u64, desc: ResourceDesc, layout: u32, clear: *const c_void, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let (texture, rest, hosted) = match crate::mips::object_asked(handle, &words, layout) {
        crate::mips::AtHandle::Mip => {
            if !out.is_null() {
                // SAFETY: the title's out pointer.
                unsafe { out.write(std::ptr::null()) };
            }
            return S_OK;
        }
        crate::mips::AtHandle::Refused => return E_OUTOFMEMORY,
        crate::mips::AtHandle::Loaded(texture, rest, hosted) => (texture, rest, hosted),
    };
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let mut resource = new_resource(desc, DEFAULT, 0, Backing::Handle(handle), COMMON, clear, &[]);
    let host = std::sync::Arc::new(HostTexture::at_handle(texture, rest));
    host.mark_always_dirty();
    let side = (host, None);
    resource.host.cell.made(&side, Some(hosted));
    *resource.host.made.get_mut().unwrap_or_else(|e| e.into_inner()) = Some(side);
    resource.host.made_ready.store(true, std::sync::atomic::Ordering::Release);
    resource.host.host_written.store(true, std::sync::atomic::Ordering::Relaxed);
    // (Refused, the object is dropped here, and names the handle no more.)
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

/// Texture objects the title created at an address of its own
/// ([`create_at_address`]), by address while they live. A texture leaves
/// the table before it is freed.
pub(super) static ADDRESSED: std::sync::Mutex<std::collections::BTreeMap<u64, Vec<usize>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// A title texture whose memory starts at an address ([`textures_at`]).
pub(crate) struct AtAddress {
    /// The resource (an object the title created there, or one
    /// [`texture_at`] made for placed views there); a key only once the
    /// lock that found it is let go.
    pub(crate) resource: This,
    /// Made by [`texture_at`] for placed views (else the title's object).
    pub(crate) placed: bool,
    pub(crate) desc: ResourceDesc,
    /// Its host copy if one is made (asking is not a use).
    pub(crate) host: Option<std::sync::Arc<HostTexture>>,
}

/// The textures the title fills ([`fills`]) whose memory starts at
/// `address`: those it created there itself and those placed views there
/// are shown through ([`texture_at`], one per description). For the video
/// planes' write-back (`crate::texevents`): draws sample a plane through a
/// view the title placed at its address, so through the second kind.
pub(crate) fn textures_at_held(address: u64) -> Vec<(AtAddress, Option<PlacedRef>)> {
    let at = |this: This, placed: bool| {
        let r = resource(this);
        let host = r.host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|(h, _)| h.clone());
        AtAddress { resource: this, placed, desc: r.desc, host }
    };
    let placed = placed_at(address);
    let mut found: Vec<(AtAddress, Option<PlacedRef>)> = placed
        .into_iter()
        .map(|p| {
            let entry = at(p.this(), true);
            (entry, Some(p))
        })
        .collect();
    // An object whose host copy is being made is waited for with the table let go: whoever asks what lies at an address, under `cardrec`'s lock too, waits for the table.
    let host_now = |this: This| match resource(this).host.made.try_lock() {
        Ok(made) => Some(made.as_ref().map(|(host, _)| host.clone())),
        Err(std::sync::TryLockError::Poisoned(made)) => Some(made.into_inner().as_ref().map(|(host, _)| host.clone())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    };
    let objects = loop {
        let addressed = ADDRESSED.lock().unwrap_or_else(|e| e.into_inner());
        let objects = addressed.get(&address).into_iter().flatten().map(|&r| {
            let resource = r as This;
            Some((AtAddress { resource, placed: false, desc: self::resource(resource).desc, host: host_now(resource)? }, None))
        });
        if let Some(objects) = objects.collect::<Option<Vec<_>>>() {
            break objects;
        }
        drop(addressed);
        std::thread::sleep(std::time::Duration::from_micros(50));
    };
    found.extend(objects);
    found.retain(|(t, _)| fills(&t.desc));
    for (t, _) in &found {
        if let Some(host) = &t.host {
            host.bump_mutation_gen();
        }
    }
    found
}

pub(crate) fn textures_at(address: u64) -> Vec<AtAddress> {
    textures_at_held(address).into_iter().map(|(t, _)| t).collect()
}

/// What title texture object has its memory at `address`, if any: one the
/// title created there ([`create_at_address`]), or one the host writes
/// (target, depth, unordered access) wherever its memory is. A placed view
/// of such memory shows that object's contents, whose events are the
/// object's (`crate::texevents`).
pub(crate) fn object_at(address: u64) -> Option<ObjectAt> {
    if target_at(address).is_some() {
        return Some(ObjectAt::HostWritten);
    }
    let addressed = ADDRESSED.lock().unwrap_or_else(|e| e.into_inner());
    let found = addressed.get(&address).and_then(|objects| objects.first()).copied();
    check::OBJECTS.looked(address, found.map(standing));
    found.map(|_| ObjectAt::Created)
}

pub(crate) fn target_at(address: u64) -> Option<This> {
    target_named(address, |this| this)
}

/// Diagnostics: what is known of the textures whose memory starts at
/// `address` (and of `viewed`, the resource a slot's view names): the
/// title's objects there, a texture the host writes there, the textures
/// made for placed views there; each with its description, how it came to
/// be, whether its contents come from the title's events and its host copy
/// is fed, whether the host wrote it, and its maps and unmaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_at(address: u64, viewed: Option<This>) -> String {
    use std::fmt::Write;
    let one = |this: This| {
        let r = resource(this);
        let d = &r.desc;
        // (Not asked through `hosted`: looking is no use.)
        let fed = r.host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|(h, _)| h.fed());
        let host = match fed {
            None => "none",
            Some(true) => "fed",
            Some(false) => "not fed",
        };
        format!(
            "{this:?} {}x{}x{} format {} levels {} flags {:#x} ({}; {}), contents {}, host copy {host}, the host wrote \
             it {}, {}",
            d.width,
            d.height,
            d.depth_or_array_size,
            d.format,
            d.mip_levels,
            d.flags,
            creation(this).name(),
            if fills(d) { "the title fills it" } else { "the host writes it" },
            if evented(this) { "from the title's events" } else { "not from the title's events" },
            crate::texture::host_wrote(this as usize),
            crate::texevents::seen(this),
        )
    };
    let mut out = String::new();
    let _ = write!(
        out,
        "{}",
        match object_at(address) {
            Some(ObjectAt::Created) => "the title's object lies there",
            Some(ObjectAt::HostWritten) => "a texture the host writes lies there",
            None => "no texture object lies there",
        }
    );
    // The viewed texture and the title's objects under their tables' locks
    // (a texture leaves them before it is freed); the textures for placed
    // views are kept for the run.
    if let Some(v) = viewed {
        let all = textures();
        if all.contains(&(v as usize)) {
            let _ = write!(out, "; the slot's view names {}", one(v));
        }
    }
    {
        let addressed = ADDRESSED.lock().unwrap_or_else(|e| e.into_inner());
        for &o in addressed.get(&address).into_iter().flatten().filter(|&&o| Some(o as This) != viewed) {
            let _ = write!(out, "; object {}", one(o as This));
        }
    }
    for p in placed_at(address).iter().map(|p| p.this()).filter(|&p| Some(p) != viewed) {
        let _ = write!(out, "; for placed views {}", one(p));
    }
    out
}

/// What [`object_at`] says for `address` may be another answer from now
/// on (with the title's texture events, and with `crate::formatviews`: a
/// view there in another format may be a view of another texture, or of
/// none): the change is told (`crate::descriptor::stage`), and the
/// numbers of the views there are asked again (`crate::descriptor::cardrec`).
/// Called after the change, with no table of textures locked.
pub(super) fn object_changed(address: u64) {
    crate::descriptor::stage::changed(address, address + 1);
    crate::descriptor::cardrec::changed(crate::descriptor::cardrec::now::Key::At(address));
}
