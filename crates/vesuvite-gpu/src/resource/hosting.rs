#[allow(unused_imports)]
use super::*;
use crate::packets::check::at as check;

/// The layouts of a host texture's subresources ([`HostTexture::layouts`]):
/// one for all, or one each (by subresource index: mip, then slice, then
/// plane) once the title named some apart.
pub(super) struct Layouts {
    pub(super) all: u32,
    pub(super) each: Vec<u32>,
    pub(super) staged: Option<(u64, u32, Vec<u32>)>,
}

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
pub(crate) type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds, on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
pub(super) struct Hosted {
    /// What readers that hold no pointer of the title see of it.
    pub(super) cell: std::sync::Arc<ObjectCell>,
    /// The host copy (and twin) once made. Taken out again only when the
    /// title releases the resource.
    pub(super) made: std::sync::Mutex<Option<Made>>,
    pub(super) made_ready: std::sync::atomic::AtomicBool,
    /// The layout (a `D3D12_BARRIER_LAYOUT`; for a creation with a legacy
    /// state, the layout of that state) and clear value the title created
    /// the texture with.
    pub(super) layout: u32,
    pub(super) clear: Option<[u32; 5]>,
    /// The host refused to make it: not tried again.
    pub(super) refused: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    pub(super) placed: std::sync::atomic::AtomicBool,
    /// Its contents come from the title's events (`crate::texevents`). Its
    /// host copy is filled whole from title memory when it is made (the
    /// last event left the memory as it is) and again at each event (an
    /// Unmap after a write lock, the video write-back).
    /// Set at the creation of a texture object the title fills, and for a
    /// texture [`texture_at`] makes for views placed at such an object's
    /// memory.
    pub(super) evented: std::sync::atomic::AtomicBool,
    /// The host wrote it by a copy or resolve (`crate::texture::host_written`):
    /// its contents are on the host, not in title memory.
    pub(super) host_written: std::sync::atomic::AtomicBool,
    /// The title wrote it by a lock although its contents are the host's
    /// (its flags, or `host_written`): from that Unmap on its lock writes
    /// are its content events (`crate::texevents` `lock_written`), and a host
    /// copy made after one is filled from its memory. It stays the host's
    /// otherwise.
    pub(super) locked: std::sync::atomic::AtomicBool,
    /// The title released it, and it waits for lists: it is in no table that finds a texture by the address of its memory ([`Resource::leaves_address`]).
    pub(super) left: std::sync::atomic::AtomicBool,
    /// The formats the title's own castable list names (device 0x3f8,
    /// [`create_committed3`]): its host copy is made castable to them too
    /// (`crate::formatviews`).
    pub(super) casts: Box<[u32]>,
}

/// How a title texture came to be, for the texture events' counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Creation {
    /// The title's object at an address of its own (device 0x428): its
    /// initial data is tiled there before the call.
    Address,
    /// A committed resource (0x3f8): memory of ours, zeros until the title
    /// writes it through a Map.
    Committed,
    /// Placed in a heap (memory of ours).
    Heap,
    /// Made by [`texture_at`] for views placed at an object's memory.
    PlacedView,
}

impl Creation {
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Creation::Address => "the title's object at an address",
            Creation::Committed => "committed",
            Creation::Heap => "placed in a heap",
            Creation::PlacedView => "made for placed views at an object's memory",
        }
    }
}

/// How `this` (a texture) came to be.
pub(crate) fn creation(this: This) -> Creation {
    let r = resource(this);
    match r.backing {
        Backing::Committed(_) => Creation::Committed,
        Backing::Placed { .. } => Creation::Heap,
        Backing::Address(_) if r.host.placed.load(std::sync::atomic::Ordering::Relaxed) => Creation::PlacedView,
        // (An object at a loaded handle is the title's object at its
        // texture's place; it has no memory and no events.)
        Backing::Address(_) | Backing::Handle(_) => Creation::Address,
    }
}

/// Whether `this` takes its contents from the title's texture events
/// ([`Hosted::evented`]).
pub(crate) fn evented(this: This) -> bool {
    !this.is_null() && resource(this).host.evented.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether `this` is one of the title's own texture objects at an address
/// ([`ADDRESSED`]): the textures [`textures_at`] its memory gives are those
/// its events reach.
pub(crate) fn addressed(this: This) -> bool {
    !this.is_null() && matches!(resource(this).backing, Backing::Address(_)) && creation(this) == Creation::Address
}

/// A texture object the title fills was created (`kind`): its contents come
/// from the title's texture events from now on ([`Hosted::evented`]).
/// The textures [`texture_at`] made for placed views at the memory of the
/// title's own object take theirs from the same events: the creation is the
/// first, so those with a host copy are filled now.
pub(super) fn evented_from_creation(this: This, kind: Creation) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return;
    }
    crate::texevents::object_created(this, kind);
    if !fills(&r.desc) {
        return;
    }
    r.host.evented.store(true, Relaxed);
    if kind != Creation::Address {
        return;
    }
    let address = r.data() as u64;
    let size = footprint(&r.desc).map_or(0, |f| f.size);
    for placed in placed_at(address) {
        let p = placed.this();
        if !within(p, size) {
            continue;
        }
        resource(p).host.evented.store(true, Relaxed);
        if let Some(host) = host_copy_made(p) {
            host.bump_mutation_gen();
            crate::texevents::object_made(p, &host, Some(placed));
        }
    }
}

/// Whether placed texture `placed` lies within `size` bytes of its start.
pub(super) fn within(placed: This, size: u64) -> bool {
    footprint(&resource(placed).desc).is_some_and(|f| f.size <= size)
}

/// For the memory line: host copies of title textures made since the
/// start.
pub(crate) static COPIES_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Every title texture alive (not buffers), by address: for the statements
/// that find a texture by address after the fact ([`host_copy_stated`]) and
/// the memory line. A texture leaves the table before it is freed.
pub(super) static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

pub(super) fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
pub(super) static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other's contents are the title memory's, which
/// nothing writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light.
/// With `crate::formatviews` such a view of a pair its table casts is a
/// view of the written texture itself ([`cast_named`]), and has no texture of
/// its own.
pub(crate) fn alias_of(this: This) -> Option<This> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one_texture(&r.desc) {
        return None;
    }
    target_named(r.data() as u64, |other| same_shape(&resource(other).desc, &r.desc).then_some(other))?
}

/// [`alias_of`] for the texture made for views of description `desc` placed at `address`, by these alone: the texture the host writes there, as `take` takes it under the table's lock ([`target_named`]).
pub(crate) fn alias_at<T>(address: u64, desc: &[u32; 14], take: impl FnOnce(This) -> T) -> Option<T> {
    // SAFETY: 56 bytes in the description's layout.
    let desc = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if !fills(&desc) || !one_texture(&desc) {
        return None;
    }
    target_named(address, |other| same_shape(&resource(other).desc, &desc).then(|| take(other)))?
}

/// Whether `d` describes a texture of a counted level chain and layers
/// and one sample (a level count of 0 asks for a full chain: not counted
/// here).
pub(super) fn one_texture(d: &ResourceDesc) -> bool {
    d.dimension != BUFFER && d.mip_levels >= 1 && d.depth_or_array_size >= 1 && d.sample_count <= 1
}

/// Whether a texture the host writes, described by `written`, and a view's
/// texture placed in its memory, described by `read`, have the same
/// dimension, size, levels and layers and uncompressed texels of one width
/// ([`alias_of`], [`cast_named`]).
pub(super) fn same_shape(written: &ResourceDesc, read: &ResourceDesc) -> bool {
    const DEPTH: u32 = 0x2;
    one_texture(written)
        && written.dimension == read.dimension
        && written.width == read.width
        && written.height == read.height
        && written.mip_levels == read.mip_levels
        && written.depth_or_array_size == read.depth_or_array_size
        && written.flags & DEPTH == 0
        && target_format(written.format) == written.format
        && element(written.format).is_some_and(|e| e.1 == 1 && Some(e) == element(read.format))
}

/// Why a shader view placed in the memory of a texture the host writes, in
/// a format the pair table casts that texture's format to
/// (`crate::formatviews`), is left to the copy ([`cast_named`], [`castable`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Left {
    /// A shape [`alias_of`] would not take either.
    Shape,
    /// The texture's host copy is not castable to the format (made before
    /// the rule, without the host's answer, or refused).
    NotCastable,
}

/// The title texture the host writes at `address`, as `take` takes it under
/// the table's lock: a texture leaves the table before it is freed, so `take`
/// may follow the pointer, and nobody after it. Reads only.
pub(crate) fn target_named<T>(address: u64, take: impl FnOnce(This) -> T) -> Option<T> {
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let found = targets.get(&address).copied();
    check::TARGETS.looked(address, found.map(standing));
    found.map(|this| take(this as This))
}

/// For a shader view placed at `address` with the resource description
/// `desc` (words), in `format` (the view's): the title texture the host
/// writes there, if the pair table casts its format to `format`
/// (`crate::formatviews`). `Ok`: that texture, as `take` takes it
/// ([`target_named`]), of the shape [`alias_of`] takes: the view is a view of
/// it if its host copy turns out [`castable`]. `Err`: why the view is left to
/// the copy. `None`: no such pair at that address. Reads only.
pub(crate) fn cast_named<T>(
    address: u64,
    desc: &[u32; 14],
    format: u32,
    take: impl FnOnce(This) -> T,
) -> Option<Result<T, Left>> {
    // SAFETY: 56 bytes in the description's layout.
    let read = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    target_named(address, |written| {
        let w = &resource(written).desc;
        if !crate::formatviews::pair(w.format, format) {
            None
        } else if !fills(&read) || !one_texture(&read) || !same_shape(w, &read) {
            Some(Err(Left::Shape))
        } else {
            Some(Ok(take(written)))
        }
    })?
}

/// Whether views in `format` may be made of the host copy `copy`: known only
/// once it is made.
pub(crate) fn castable(copy: &HostTexture, format: u32) -> bool {
    copy.casts().contains(&format)
}

/// The host copy of `written`, which [`cast_named`] gave for a view in
/// `format`, made now if it is not; or why the view is left to the copy.
pub(crate) fn cast_made(written: This, format: u32) -> Result<std::sync::Arc<HostTexture>, Left> {
    // shortcut: as for `alias_of`'s answer, the texture is used after the
    // table's lock is let go: the title releases a texture only after the
    // lists that name it ran, and rewrites the views placed at it.
    match hosted(written, true) {
        Some((copy, _)) if castable(&copy, format) => Ok(copy),
        _ => Err(Left::NotCastable),
    }
}

/// [`cast_made`] for whoever holds nothing of `written`, which had cell `cell` as it was found: whether its host copy, made now if it is not, can be seen in `format`. `false` if it is gone.
pub(crate) fn cast_made_of(written: This, cell: CellId, format: u32) -> bool {
    let all = textures();
    all.contains(&(written as usize)) && resource(written).host.cell.id() == cell && cast_made(written, format).is_ok()
}

/// Whether `this` is a texture [`texture_at`] made for views placed in
/// memory (not a title object).
pub(crate) fn made_for_views(this: This) -> bool {
    !this.is_null() && resource(this).host.placed.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
pub(super) fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether `this`, a texture the title released, left its address: what the title says of that memory is of something else.
#[cfg(feature = "diagnostics")]
pub(crate) fn left_its_address(this: This) -> bool {
    resource(this).host.left.load(std::sync::atomic::Ordering::Acquire)
}

/// Whether the title fills texture `this` itself ([`fills`]).
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether `this` is a texture that stands and that the host renders to or writes. Any address, any thread.
pub(crate) fn host_writes(this: This) -> bool {
    let all = textures();
    all.contains(&(this as usize)) && !fills(&resource(this).desc)
}

/// The title wrote texture `this`, one the host writes or wrote, by a lock:
/// its lock writes are its content events from now on ([`Hosted::locked`]).
/// Whether this is the first.
pub(crate) fn follow_locks(this: This) -> bool {
    !this.is_null() && !resource(this).host.locked.swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Why a lock's write of texture `this` cannot go into its host copy, if
/// it cannot: a depth texture (the host copies whole subresources of depth
/// only, and one shaders also write has a colour twin the copy would miss;
/// the title locks none for writing) or one of several samples (no copy
/// from a buffer reaches it).
pub(crate) fn lock_excluded(this: This) -> Option<&'static str> {
    const DEPTH: u32 = 0x2;
    let d = &resource(this).desc;
    if d.flags & DEPTH != 0 {
        Some("depth")
    } else if d.sample_count > 1 {
        Some("multisampled")
    } else {
        None
    }
}

/// Texture `this`'s description as a line names it: dimension, width x
/// height x depth or layers, levels, format, flags, samples.
pub(crate) fn shape(this: This) -> String {
    let d = &resource(this).desc;
    let dimension = match d.dimension {
        2 => "1D",
        3 => "2D",
        TEXTURE_3D => "3D",
        _ => "?",
    };
    format!(
        "{dimension} {}x{}x{} levels {} format {} flags {:#x} samples {}",
        d.width, d.height, d.depth_or_array_size, d.mip_levels, d.format, d.flags, d.sample_count
    )
}

/// Resource `at` as the check of late packets tells it from others at its address.
pub(super) fn standing(at: usize) -> check::What {
    [at as u64, 0]
}

/// For the check of late packets: the host image of texture `this`, if it has one; none if it is no texture that stands. It makes none.
pub(crate) fn standing_image(this: This) -> Option<Option<vesuvite_gpu_abi::ImageId>> {
    textures().contains(&(this as usize)).then(|| hosted(this, false).map(|(host, _)| host.image))
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be; host copies are made on first use).
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && !r.host.made_ready.load(std::sync::atomic::Ordering::Acquire)
        && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none()
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
pub(super) fn hosted(this: This, make: bool) -> Option<Made> {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // In the layout the title created it with, as the host has that
        // layout (`crate::barriers`): the title's barriers of it start
        // there.
        let layout = crate::barriers::made_in(r.host.layout, r.desc.flags & 6 == 6);
        // A title's object at an address may be a member of the alias
        // pool, placed in its heap (`crate::poolheap`).
        let at = match r.backing {
            Backing::Address(at) if !r.host.placed.load(Relaxed) => at as usize,
            _ => 0,
        };
        let Some(made_host) = host_texture(&r.desc, layout, clear, Some(&r.host.casts), at) else {
            r.host.refused.store(true, Relaxed);
            r.host.cell.refused();
            return None;
        };
        let (texture, casts, pool_heap) = made_host;
        if let Some(b) = crate::backend::backend() {
            b.set_image_debug_name(
                texture,
                &format!(
                    "title texture {this:p} {}x{} f{} flags {:#x}{}",
                    r.desc.width,
                    r.desc.height,
                    r.desc.format,
                    r.desc.flags,
                    crate::object::title_name(this).map(|n| format!(" \"{n}\"")).unwrap_or_default()
                ),
            );
        }
        let twin = twin_texture(this, r.host.cell.id(), &r.desc, texture);
        // One line per depth texture with unordered access: its address is
        // the one target dumps and the captured frame's list of commands
        // name.
        if r.desc.flags & 6 == 6 {
            tracing::debug!(
                resource = ?this,
                desc = ?r.desc,
                twin = twin.is_some(),
                "depth textures: one with unordered access made"
            );
        }
        let mut host = HostTexture::new(texture, layout);
        let is_placed = r.host.placed.load(std::sync::atomic::Ordering::Acquire) || pool_heap.is_some();
        host.set_placed(is_placed);
        host.pool_heap = pool_heap;
        if r.host.host_written.load(std::sync::atomic::Ordering::Acquire) {
            host.mark_always_dirty();
        }
        host.filled = fills(&r.desc);
        if !casts.is_empty() {
            use crate::formatviews::{N, add};
            add(N::Made, 1);
            add(N::Alive, 1);
            add(N::AliveBytes, host.bytes);
            host.casts = casts;
        }
        COPIES_MADE.fetch_add(1, Relaxed);
        let host = std::sync::Arc::new(host);
        // A texture of the title's events: filled whole from title memory
        // now (what its last event left there), ahead of the next
        // submission, and fed from then on. Under the lock: a thread that
        // asks for the host copy finds it fed once its upload is queued.
        // So is one the host writes that the title wrote by a lock.
        if r.host.evented.load(Relaxed) || r.host.locked.load(Relaxed) {
            if r.host.placed.load(Relaxed) {
                if let Some(guard) = placed_guard(r.data() as u64, this) {
                    host.bump_mutation_gen();
                    crate::texevents::object_made(this, &host, Some(guard));
                }
            } else {
                host.bump_mutation_gen();
                crate::texevents::object_made(this, &host, None);
            }
        }
        let side = (host, twin);
        let stands = r.host.cell.made(&side, None);
        // Also of one that ended meanwhile: its drop, which waits for the table of textures, retires what lies here behind the lists' fences.
        *made = Some(side);
        r.host.made_ready.store(true, std::sync::atomic::Ordering::Release);
        if !stands {
            return None;
        }
    }
    made.clone()
}

/// The title stated the memory of texture `resource` written (`crate::texevents` `feed`), and it has no host copy: if the title's view heap has a view that waits for one, it is made now, and its making fills it from the statement. Whether it was. Expects: as [`host_copy_if`].
pub(crate) fn host_copy_stated(resource: This) -> bool {
    host_copy_if(resource, 0, |_| true)
}

/// A view of texture `resource` was written while it had no host copy (`crate::descriptor` `left_to_submission`). If it still waits for one, the copy is made now where the title fills the texture and has stated it written, as at the statement ([`host_copy_stated`]), and where more than [`MOST_WAITING`] places wait. Expects: as [`host_copy_if`].
pub(crate) fn host_copy_viewed(resource: This) {
    let stated = |this| title_fills(this) && crate::texevents::object_told(this);
    if !host_copy_if(resource, 0, stated) && host_copy_if(resource, MOST_WAITING, |_| true) {
        MADE_BY_MANY.hit();
    }
}

/// A texture with more views waiting for its host copy than this is in use for all we know.
const MOST_WAITING: usize = 64;

pub(crate) static MADE_BY_MANY: vesuvite_core::faults::FaultCounter = vesuvite_core::faults::FaultCounter::new(vesuvite_core::faults::FaultKind::Count, "gpu.cardrec", "made_by_many_views")
    .what("texture objects whose image was made because more than 64 places of the view heap had a view of them");

/// Makes the host copy if more than `most` places of the title's view heap wait for it and the texture is `wanted`. `resource` may be gone by now (whoever found it holds nothing of it): it is looked up under the table's lock, which a texture leaves before it is freed, and `wanted` follows it there. Expects: no lock held that a question about a view takes (`cardrec::now`).
fn host_copy_if(resource: This, most: usize, wanted: impl FnOnce(This) -> bool) -> bool {
    // Asked with the table let go: a question under lock C takes it.
    let cell = textures().contains(&(resource as usize)).then(|| self::resource(resource).host.cell.id());
    let Some(cell) = cell.filter(|&cell| crate::descriptor::cardrec::object_waits(cell, most)) else { return false };
    let all = textures();
    all.contains(&(resource as usize))
        && self::resource(resource).host.cell.id() == cell
        && host_waits(resource)
        && wanted(resource)
        && hosted(resource, true).is_some()
}

/// What a report says of a texture object that stands.
pub(crate) struct Standing {
    /// Of its memory, if it lies in the title's.
    pub(crate) address: Option<u64>,
    pub(crate) format: u32,
    /// [`title_fills`], and whether the title stated its bytes.
    pub(crate) title_fills: bool,
    pub(crate) stated: bool,
}

/// Texture `of`, whose cell was `cell`; `None` if it is gone. Any address: takes the textures' table, and makes nothing.
pub(crate) fn object_stands(of: This, cell: CellId) -> Option<Standing> {
    let all = textures();
    let stands = all.contains(&(of as usize)) && resource(of).host.cell.id() == cell;
    stands.then(|| Standing {
        address: texture_memory(of).map(|(at, _)| at as u64),
        format: resource(of).desc.format,
        title_fills: title_fills(of),
        stated: crate::texevents::object_told(of),
    })
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(feature = "diagnostics")]
pub(crate) fn host_made(this: This) -> Option<vesuvite_gpu_abi::ImageId> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, false)?;
    Some(host.image)
}
