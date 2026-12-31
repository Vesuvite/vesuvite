#[allow(unused_imports)]
use super::*;

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// where the title's barriers take the depth texture into the unordered
/// access layout and out of it (`crate::barriers`, `HostList::twin_in`,
/// `twin_out`). Its textures are the layer's own: they rest in the
/// unordered access state, and each copy brackets them in its list.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied directly under
/// `VK_KHR_maintenance8` and through a buffer otherwise, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::twin_out`). Unordered access views of a multisampled
/// texture stay null.
pub(crate) struct Twin {
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Whether the depth texture has a stencil plane, so `colour` twins that plane alone.
    pub(crate) has_stencil: bool,
    pub(crate) through: Option<vesuvite_gpu_abi::BufferId>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
    /// Whether an unordered access view was made of the colour twin, and of
    /// the depth plane's: a plane no view writes holds nothing of the title's.
    pub(super) asked: [std::sync::atomic::AtomicBool; 2],
    /// Which of the depth texture and `colour` holds the stencil.
    pub(crate) stencil: super::stencil_home::StencilHome,
    /// Counted as shown by a placed view with no word to it ([`Self::shown_untold`]).
    pub(super) untold: std::sync::atomic::AtomicBool,
}

/// Not a fault: base-3 says nothing to the twin there either.
pub(crate) static SHOWN_UNTOLD: vesuvite_core::faults::FaultCounter = vesuvite_core::faults::FaultCounter::new(vesuvite_core::faults::FaultKind::Count, "gpu.twin", "placed_shown_untold")
    .what("depth textures with a placed view in the view heap that writes their depth or stencil, shown to shaders while no bind of a program that writes images had used one: what a shader writes through it by index alone is not brought back to the texture. Each texture once; whether a shader ever does, nobody knows");

impl Twin {
    /// Whether the title was given a view writing the depth plane's twin, so
    /// `HostList::twin_out` may draw it into the plane.
    pub(crate) fn plane_asked(&self) -> bool {
        self.plane.is_some() && self.asked[1].load(std::sync::atomic::Ordering::Acquire)
    }

    /// A writable view of the depth texture is made: on the colour twin, or on the plane's ([`Self::ask_plane`]).
    pub(crate) fn ask_colour(&self) {
        self.asked[0].store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// The depth plane's twin for a view writing it, noted as asked first.
    pub(crate) fn ask_plane(&self) -> Option<vesuvite_gpu_abi::ImageId> {
        let plane = self.plane.as_ref()?;
        self.asked[1].store(true, std::sync::atomic::Ordering::Release);
        Some(plane.image)
    }

    /// Shaders have a writable view of the depth texture, which writes its image `written` ([`Self::colour`], the plane's, or the texture's own): marks what the title's barriers bring from the twins to the texture.
    pub(crate) fn note_written_by_views(&self, written: vesuvite_gpu_abi::ImageId) {
        self.ask_colour();
        if written != self.colour.image {
            self.ask_plane();
        } else if self.has_stencil {
            self.stencil.note_viewed();
        }
    }

    /// A slot shows shaders the placed `view`, which writes the image `written` ([`Self::note_written_by_views`]). The twin is told only by a bind that uses the view for a stage that writes images: marked without a write behind it, a barrier would bring a depth plane's twin that nobody wrote over a valid plane. Counted if nobody told it before.
    pub(crate) fn shown_untold(&self, written: vesuvite_gpu_abi::ImageId, view: &crate::descriptor::View) {
        use std::sync::atomic::Ordering::Relaxed;
        let told = if written != self.colour.image { self.plane_asked() } else { !self.has_stencil || self.stencil.viewed() };
        if told || self.untold.swap(true, Relaxed) {
            return;
        }
        let count = SHOWN_UNTOLD.hit();
        if vesuvite_core::faults::should_warn_pow2(count)
            && let crate::descriptor::View::Placed(_, resource, desc) = view
        {
            let plane = if written != self.colour.image { "depth" } else { "stencil" };
            tracing::info!(address = format_args!("{:#x}", crate::descriptor::host::placed_address(desc)), format = resource[8], size = ?[resource[4], resource[6]], plane, view_format = desc[0], count, "depth twins: a placed view writes a depth texture and no bind has used it, what shaders write through it by index alone is not brought back (gpu.twin placed_shown_untold; each texture once, said at each count that doubles)");
        }
    }

    /// Whether today's path was told of a writable view of the colour twin, and of the depth plane's.
    #[cfg(test)]
    pub(crate) fn test_asked(&self) -> [bool; 2] {
        self.asked.each_ref().map(|a| a.load(std::sync::atomic::Ordering::Relaxed))
    }

    #[cfg(test)]
    pub(crate) fn test_twin(
        colour: std::sync::Arc<HostTexture>,
        has_stencil: bool,
        plane: Option<std::sync::Arc<HostTexture>>,
    ) -> std::sync::Arc<Self> {
        Self::test_twin_of(None, colour, has_stencil, plane)
    }

    /// [`Self::test_twin`] of the title texture of `cell`.
    #[cfg(test)]
    pub(crate) fn test_twin_of(
        cell: Option<super::CellId>,
        colour: std::sync::Arc<HostTexture>,
        has_stencil: bool,
        plane: Option<std::sync::Arc<HostTexture>>,
    ) -> std::sync::Arc<Self> {
        TWINS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::sync::Arc::new(Self {
            colour,
            has_stencil,
            through: None,
            plane,
            asked: Default::default(),
            untold: Default::default(),
            stencil: super::stencil_home::StencilHome::new(0, cell, has_stencil),
        })
    }
}

impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        if let (Some(buf), Some(host)) = (self.through.take(), crate::host::host()) {
            host.retire_buffer(buf);
        }
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it).
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A depth texture's host copy and the twin its stencil may be in.
pub(crate) type TrackedStencil = (std::sync::Arc<HostTexture>, std::sync::Arc<Twin>);

/// The host copy and twin of title texture `this` if its stencil is in either of the two and one state says in which ([`super::stencil_home`]).
pub(crate) fn tracked_stencil(this: This) -> Option<TrackedStencil> {
    if !depth_and_unordered(this) {
        return None;
    }
    let (host, twin) = host_side(this)?;
    twin.filter(|t| t.stencil.tracked()).map(|t| (host, t))
}

/// Whether a stencil twin needs a staging buffer: without `VK_KHR_maintenance8` stencil and colour do not copy directly.
pub(crate) const fn should_allocate_through_buffer(has_stencil: bool, has_maintenance8: bool) -> bool {
    has_stencil && !has_maintenance8
}

pub(super) fn to_abi_desc(d: &ResourceDesc) -> vesuvite_gpu_abi::ResourceDesc {
    vesuvite_gpu_abi::ResourceDesc {
        dimension: d.dimension,
        alignment: d.alignment,
        width: d.width,
        height: d.height,
        depth_or_array_size: d.depth_or_array_size,
        mip_levels: d.mip_levels,
        format: vesuvite_gpu_abi::DxgiFormat(d.format),
        sample_desc: vesuvite_gpu_abi::SampleDesc {
            count: d.sample_count,
            quality: d.sample_quality,
        },
        layout: d.layout,
        flags: d.flags,
    }
}

trait TwinOps {
    type Texture;

    fn create_image(&self, desc: &vesuvite_gpu_abi::ResourceDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::ImageId>;
    fn set_image_debug_name(&self, image: vesuvite_gpu_abi::ImageId, name: &str);
    fn own_texture(&self, image: vesuvite_gpu_abi::ImageId, rest: u32) -> Self::Texture;
    fn has_maintenance8(&self) -> bool;
    fn stencil_through_bytes(&self, depth: vesuvite_gpu_abi::ImageId) -> u64;
    fn uav_buffer(&self, size: u64) -> Option<vesuvite_gpu_abi::BufferId>;
    fn retire_buffer(&self, buf: vesuvite_gpu_abi::BufferId);
}

struct HostTwinOps<'a>(&'a crate::host::Host);

impl TwinOps for HostTwinOps<'_> {
    type Texture = std::sync::Arc<HostTexture>;

    fn create_image(&self, desc: &vesuvite_gpu_abi::ResourceDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::ImageId> {
        self.0.backend().create_image(
            vesuvite_gpu_abi::MemoryPool::Textures,
            desc,
            crate::barriers::LAYOUT_UNORDERED_ACCESS,
            &[],
            None,
        )
    }

    fn set_image_debug_name(&self, image: vesuvite_gpu_abi::ImageId, name: &str) {
        self.0.backend().set_image_debug_name(image, name);
    }

    fn own_texture(&self, image: vesuvite_gpu_abi::ImageId, rest: u32) -> Self::Texture {
        std::sync::Arc::new(HostTexture::own(image, rest))
    }

    fn has_maintenance8(&self) -> bool {
        self.0.backend().capabilities().has_maintenance8
    }

    fn stencil_through_bytes(&self, depth: vesuvite_gpu_abi::ImageId) -> u64 {
        let backend = self.0.backend();
        let of = backend.image_desc(depth);
        let mips = if of.mip_levels == 0 {
            of.width.max(u64::from(of.height)).max(1).ilog2() + 1
        } else {
            u32::from(of.mip_levels)
        };
        let planes = mips * u32::from(of.depth_or_array_size.max(1));
        let mut scratch = vec![vesuvite_gpu_abi::PlacedSubresourceFootprint::default(); planes as usize];
        backend.copyable_footprints(&of, planes, planes, 0, &mut scratch).max(256)
    }

    fn uav_buffer(&self, size: u64) -> Option<vesuvite_gpu_abi::BufferId> {
        self.0.uav_buffer(vesuvite_gpu_abi::MemoryPool::Textures, size)
    }

    fn retire_buffer(&self, buf: vesuvite_gpu_abi::BufferId) {
        self.0.retire_buffer(buf);
    }
}

struct ThroughGuard<'a, O: TwinOps> {
    ops: &'a O,
    buf: Option<vesuvite_gpu_abi::BufferId>,
}

impl<O: TwinOps> Drop for ThroughGuard<'_, O> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.ops.retire_buffer(buf);
        }
    }
}

fn validate_twin_desc(desc: &ResourceDesc) -> Option<(u32, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const ONE_PLANE: [u32; 2] = [39, 53];
    const WITH_STENCIL: [u32; 2] = [19, 44];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    Some((typeless, stencil))
}

fn make_twin<O: TwinOps>(
    ops: &O,
    desc: &ResourceDesc,
    depth: vesuvite_gpu_abi::ImageId,
    typeless: u32,
    stencil: bool,
) -> Option<(O::Texture, Option<vesuvite_gpu_abi::BufferId>, Option<O::Texture>)> {
    use std::sync::atomic::Ordering::Relaxed;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    const R8_TYPELESS: u32 = 60;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let abi_d = to_abi_desc(&d);
    let image = match ops.create_image(&abi_d) {
        Ok(img) => img,
        Err(e) => {
            tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        }
    };
    ops.set_image_debug_name(image, &format!("depth twin {}x{} f{}", d.width, d.height, d.format));
    // Wrap immediately so any later failure drops and retires the colour image.
    let colour = ops.own_texture(image, UNORDERED_ACCESS);
    let mut through = ThroughGuard { ops, buf: None };
    if should_allocate_through_buffer(stencil, ops.has_maintenance8()) {
        let bytes = ops.stencil_through_bytes(depth);
        let Some(buffer) = ops.uav_buffer(bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        through.buf = Some(buffer);
    }
    let plane = if stencil {
        d.format = if (118..=120).contains(&desc.format) { 53 } else { 39 };
        let abi_p = to_abi_desc(&d);
        match ops.create_image(&abi_p) {
            Ok(img) => {
                ops.set_image_debug_name(img, &format!("depth plane twin {}x{} f{}", d.width, d.height, d.format));
                Some(ops.own_texture(img, UNORDERED_ACCESS))
            }
            Err(e) => {
                tracing::warn!(error = %e, desc = ?d, "no stencil plane twin for a depth texture");
                TWINS[1].fetch_add(1, Relaxed);
                return None;
            }
        }
    } else {
        None
    };
    Some((colour, through.buf.take(), plane))
}

/// The twin of title texture `title`, of `cell`, described by `desc`, whose host copy is `depth`; none for a texture that needs none.
pub(super) fn twin_texture(title: This, cell: super::CellId, desc: &ResourceDesc, depth: vesuvite_gpu_abi::ImageId) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    let (typeless, stencil) = validate_twin_desc(desc)?;
    let host = crate::host::host()?;
    let (colour, through, plane) = make_twin(&HostTwinOps(host), desc, depth, typeless, stencil)?;
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour,
        has_stencil: stencil,
        through,
        plane,
        asked: Default::default(),
        untold: Default::default(),
        stencil: super::stencil_home::StencilHome::new(
            title as usize,
            Some(cell),
            stencil && desc.mip_levels == 1 && desc.depth_or_array_size <= 1,
        ),
    }))
}

#[cfg(test)]
mod tests {
    use super::{HostTexture, ResourceDesc, TWINS, Twin, TwinOps, make_twin, should_allocate_through_buffer, validate_twin_desc};
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::Ordering::Relaxed;

    struct TrackedTexture {
        id: vesuvite_gpu_abi::ImageId,
        destroyed: Rc<RefCell<Vec<vesuvite_gpu_abi::ImageId>>>,
    }

    impl Drop for TrackedTexture {
        fn drop(&mut self) {
            self.destroyed.borrow_mut().push(self.id);
        }
    }

    struct MockTwinOps {
        next_img: Cell<u32>,
        fail_image_call: Option<u32>,
        has_maintenance8: bool,
        uav_buf: Option<vesuvite_gpu_abi::BufferId>,
        destroyed_images: Rc<RefCell<Vec<vesuvite_gpu_abi::ImageId>>>,
        retired_buffers: RefCell<Vec<vesuvite_gpu_abi::BufferId>>,
    }

    impl MockTwinOps {
        fn new(has_maintenance8: bool, uav_buf: Option<vesuvite_gpu_abi::BufferId>, fail_image_call: Option<u32>) -> Self {
            Self {
                next_img: Cell::new(0),
                fail_image_call,
                has_maintenance8,
                uav_buf,
                destroyed_images: Rc::new(RefCell::new(Vec::new())),
                retired_buffers: RefCell::new(Vec::new()),
            }
        }
    }

    impl TwinOps for MockTwinOps {
        type Texture = TrackedTexture;

        fn create_image(&self, _desc: &vesuvite_gpu_abi::ResourceDesc) -> vesuvite_gpu_abi::BackendResult<vesuvite_gpu_abi::ImageId> {
            let n = self.next_img.get() + 1;
            self.next_img.set(n);
            if self.fail_image_call == Some(n) {
                return Err(vesuvite_gpu_abi::BackendError::Other("injected image creation failure".into()));
            }
            Ok(vesuvite_gpu_abi::ImageId::from_parts(0x8000 + n, 1))
        }

        fn set_image_debug_name(&self, _image: vesuvite_gpu_abi::ImageId, _name: &str) {}

        fn own_texture(&self, image: vesuvite_gpu_abi::ImageId, _rest: u32) -> Self::Texture {
            TrackedTexture { id: image, destroyed: Rc::clone(&self.destroyed_images) }
        }

        fn has_maintenance8(&self) -> bool {
            self.has_maintenance8
        }

        fn stencil_through_bytes(&self, _depth: vesuvite_gpu_abi::ImageId) -> u64 {
            4096
        }

        fn uav_buffer(&self, _size: u64) -> Option<vesuvite_gpu_abi::BufferId> {
            self.uav_buf
        }

        fn retire_buffer(&self, buf: vesuvite_gpu_abi::BufferId) {
            self.retired_buffers.borrow_mut().push(buf);
        }
    }

    fn stencil_depth_desc() -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 45,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 6,
        }
    }

    fn twin(plane: bool) -> Twin {
        TWINS[0].fetch_add(1, Relaxed);
        let texture = |n| Arc::new(HostTexture::own(vesuvite_gpu_abi::ImageId::from_parts(n, 1), 0x8));
        Twin {
            colour: texture(0x7a01),
            has_stencil: plane,
            through: None,
            plane: plane.then(|| texture(0x7a02)),
            asked: Default::default(),
            untold: Default::default(),
            stencil: crate::resource::stencil_home::StencilHome::new(0, None, plane),
        }
    }

    #[test]
    fn maintenance8_skips_the_stencil_staging_buffer() {
        assert!(!should_allocate_through_buffer(true, true));
        assert!(should_allocate_through_buffer(true, false));
        assert!(!should_allocate_through_buffer(false, false));
        assert!(!should_allocate_through_buffer(false, true));
    }

    #[test]
    fn a_stencil_twin_without_a_staging_buffer_stays_a_stencil_twin() {
        let stencil = twin(true);
        let single = twin(false);
        assert!(stencil.through.is_none() && single.through.is_none());
        assert!(stencil.has_stencil);
        assert!(!single.has_stencil);
    }

    #[test]
    fn a_plane_no_view_writes_is_not_asked() {
        let t = twin(true);
        assert!(!t.plane_asked());
        assert_eq!(t.ask_plane(), t.plane.as_ref().map(|p| p.image));
        assert!(t.plane_asked());
    }

    #[test]
    fn a_twin_without_a_plane_is_never_asked() {
        let t = twin(false);
        assert_eq!(t.ask_plane(), None);
        assert!(!t.plane_asked());
    }

    #[test]
    fn uav_buffer_failure_drops_colour_twin_and_returns_none() {
        let desc = stencil_depth_desc();
        let (typeless, stencil) = validate_twin_desc(&desc).expect("D24S8 with depth+UAV is a stencil twin");
        assert!(stencil);
        let ops = MockTwinOps::new(false, None, None);
        let failed_before = TWINS[1].load(Relaxed);
        let res = make_twin(&ops, &desc, vesuvite_gpu_abi::ImageId::from_parts(0x9000, 1), typeless, stencil);
        assert!(res.is_none());
        assert_eq!(*ops.destroyed_images.borrow(), vec![vesuvite_gpu_abi::ImageId::from_parts(0x8001, 1)]);
        assert!(ops.retired_buffers.borrow().is_empty());
        assert!(TWINS[1].load(Relaxed) > failed_before);
    }

    #[test]
    fn stencil_plane_failure_drops_colour_and_through_and_fails_closed() {
        let desc = stencil_depth_desc();
        let (typeless, stencil) = validate_twin_desc(&desc).expect("D24S8 with depth+UAV is a stencil twin");
        let through_buf = vesuvite_gpu_abi::BufferId::from_parts(0x9100, 1);
        let ops = MockTwinOps::new(false, Some(through_buf), Some(2));
        let failed_before = TWINS[1].load(Relaxed);
        let res = make_twin(&ops, &desc, vesuvite_gpu_abi::ImageId::from_parts(0x9000, 1), typeless, stencil);
        assert!(res.is_none(), "stencil plane creation error must fail closed");
        assert_eq!(*ops.destroyed_images.borrow(), vec![vesuvite_gpu_abi::ImageId::from_parts(0x8001, 1)]);
        assert_eq!(*ops.retired_buffers.borrow(), vec![through_buf]);
        assert!(TWINS[1].load(Relaxed) > failed_before);
    }

    #[test]
    fn stencil_twin_success_keeps_colour_through_and_plane() {
        let desc = stencil_depth_desc();
        let (typeless, stencil) = validate_twin_desc(&desc).expect("D24S8 with depth+UAV is a stencil twin");
        let through_buf = vesuvite_gpu_abi::BufferId::from_parts(0x9101, 1);
        let ops = MockTwinOps::new(false, Some(through_buf), None);
        let (colour, through, plane) =
            make_twin(&ops, &desc, vesuvite_gpu_abi::ImageId::from_parts(0x9000, 1), typeless, stencil).expect("twin created");
        assert_eq!(colour.id, vesuvite_gpu_abi::ImageId::from_parts(0x8001, 1));
        assert_eq!(through, Some(through_buf));
        assert_eq!(plane.as_ref().map(|p| p.id), Some(vesuvite_gpu_abi::ImageId::from_parts(0x8002, 1)));
        assert!(ops.destroyed_images.borrow().is_empty());
        assert!(ops.retired_buffers.borrow().is_empty());
    }
}
