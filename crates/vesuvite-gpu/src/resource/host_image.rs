#[allow(unused_imports)]
use super::*;
use vesuvite_core::faults::{FaultCounter, FaultKind};

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) static LAYOUT_TXN_OVERLAP: FaultCounter =
    FaultCounter::new(FaultKind::Invariant, "gpu.layout", "txn_overlap")
        .what("overlapping LayoutTxn on a HostTexture");

static LAYOUT_TXN_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

struct LayoutDelta {
    phase: u32,
    tex: std::sync::Arc<HostTexture>,
    range: vesuvite_gpu_abi::ResolvedRange,
    layout: u32,
    replayed: bool,
}

pub(crate) struct LayoutTxn {
    id: u64,
    deltas: Vec<LayoutDelta>,
    touched: Vec<std::sync::Arc<HostTexture>>,
    accepted: Option<u32>,
    next_replay: usize,
    phases_monotonic: bool,
    last_staged_phase: Option<u32>,
    stencils: super::stencil_home::StagedStencils,
    finished: bool,
}

impl LayoutTxn {
    pub(crate) fn next_id() -> u64 {
        LAYOUT_TXN_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn new(id: u64) -> Self {
        Self {
            id,
            deltas: Vec::new(),
            touched: Vec::new(),
            accepted: None,
            next_replay: 0,
            phases_monotonic: true,
            last_staged_phase: None,
            stencils: Default::default(),
            finished: false,
        }
    }

    pub(crate) fn stage(&mut self, tex: &std::sync::Arc<HostTexture>, phase: u32, sub: [u32; 6], layout: u32) {
        tex.stage(self, phase, sub, layout);
    }

    /// The list of `phase` leaves the stencil of `twin`'s depth texture in the images `holds`.
    pub(crate) fn stage_stencil(&mut self, phase: u32, twin: &std::sync::Arc<Twin>, holds: u8) {
        self.stencils.stage(phase, twin, holds);
    }

    pub(crate) fn discard_phase(&mut self, phase: u32) {
        self.deltas.retain(|d| d.phase != phase || d.replayed);
        self.next_replay = self.next_replay.min(self.deltas.len());
        self.last_staged_phase = self.deltas.last().map(|d| d.phase);
    }

    pub(crate) fn accept_through(&mut self, phase: u32) {
        self.stencils.accept_through(phase);
        if self.phases_monotonic {
            while self.next_replay < self.deltas.len() {
                let delta = &mut self.deltas[self.next_replay];
                if delta.phase > phase {
                    break;
                }
                if !delta.replayed {
                    delta.tex.apply_committed(&delta.range, delta.layout);
                    delta.replayed = true;
                }
                self.next_replay += 1;
            }
        } else {
            for delta in &mut self.deltas {
                if !delta.replayed && delta.phase <= phase {
                    delta.tex.apply_committed(&delta.range, delta.layout);
                    delta.replayed = true;
                }
            }
        }
        self.accepted = Some(self.accepted.map_or(phase, |prev| prev.max(phase)));
    }

    pub(crate) fn finish(mut self) {
        for tex in self.touched.drain(..) {
            tex.clear_staged(self.id);
        }
        self.deltas.clear();
        self.next_replay = 0;
        self.finished = true;
    }
}

impl Drop for LayoutTxn {
    fn drop(&mut self) {
        if !self.finished {
            for tex in self.touched.drain(..) {
                tex.clear_staged(self.id);
            }
            self.deltas.clear();
            self.next_replay = 0;
            if !std::thread::panicking() {
                debug_assert!(self.finished, "LayoutTxn dropped without finish()");
            }
        }
    }
}

fn is_whole_range(range: &vesuvite_gpu_abi::ResolvedRange, shape: &vesuvite_gpu_abi::ImageShape) -> bool {
    let whole = vesuvite_gpu_abi::ResolvedRange::whole(shape);
    range.mips == whole.mips && range.layers == whole.layers && range.guest_planes == whole.guest_planes
}

fn apply_range(
    shape: &vesuvite_gpu_abi::ImageShape,
    all: &mut u32,
    each: &mut Vec<u32>,
    range: &vesuvite_gpu_abi::ResolvedRange,
    layout: u32,
) {
    if is_whole_range(range, shape) {
        *all = layout;
        each.clear();
        return;
    }
    if each.is_empty() {
        if *all == layout {
            return;
        }
        *each = vec![*all; shape.subresources().max(1) as usize];
    }
    for idx in range.indices(shape) {
        if let Some(cell) = each.get_mut(idx as usize) {
            *cell = layout;
        }
    }
    if each.iter().all(|&l| l == layout) {
        *all = layout;
        each.clear();
    }
}

fn layouts_entries(shape: &vesuvite_gpu_abi::ImageShape, all: u32, each: &[u32]) -> Vec<([u32; 6], u32)> {
    if each.is_empty() {
        return vec![(crate::barriers::WHOLE, all)];
    }
    let count = if shape.host_aspects == vesuvite_gpu_abi::HostAspects::DepthStencil
        && shape.guest_planes == 2
        && !shape.split_ds_layouts
    {
        (shape.mips.max(1).saturating_mul(shape.layers.max(1)) as usize).min(each.len())
    } else {
        each.len()
    };
    each[..count].iter().enumerate().map(|(i, &layout)| ([i as u32, 0, 0, 0, 0, 0], layout)).collect()
}

const fn is_write_or_common_layout(layout: u32) -> bool {
    matches!(layout, 0 | 2 | 3 | 4 | 8 | 10 | 20 | 23 | 26 | 29)
}

impl HostTexture {
    pub(super) fn new(image: vesuvite_gpu_abi::ImageId, layout: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let (bytes, shape, flags) = if let Some(b) = crate::backend::backend() {
            let desc = b.image_desc(image);
            let (bytes, _) = b.resource_allocation_info(&desc);
            let shape = vesuvite_gpu_abi::ImageShape::of(&desc, b.capabilities().separate_depth_stencil_layouts);
            (bytes, shape, desc.flags)
        } else {
            let shape = vesuvite_gpu_abi::ImageShape {
                mips: 1,
                layers: 1,
                guest_planes: 1,
                host_aspects: vesuvite_gpu_abi::HostAspects::Color,
                split_ds_layouts: false,
            };
            (0, shape, 0)
        };
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            layouts: std::sync::Mutex::new(Layouts { all: layout, each: Vec::new(), staged: None }),
            shape,
            image,
            bytes,
            flags,
            filled: false,
            fed: std::sync::atomic::AtomicBool::new(false),
            on_card: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            list_wrote: std::sync::atomic::AtomicBool::new(false),
            casts: Box::default(),
            cast_viewed: std::sync::atomic::AtomicBool::new(false),
            rest: None,
            pool_heap: None,
            mutation_gen: std::sync::atomic::AtomicU64::new(1),
            always_dirty: std::sync::atomic::AtomicBool::new(false),
            placed: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn test_image(image: vesuvite_gpu_abi::ImageId) -> HostTexture {
        Self::new(image, 0)
    }

    #[cfg(test)]
    pub(crate) fn test_with_shape(
        image: vesuvite_gpu_abi::ImageId,
        shape: vesuvite_gpu_abi::ImageShape,
        layout: u32,
    ) -> std::sync::Arc<HostTexture> {
        Self::test_with_shape_and_flags(image, shape, layout, 0, false)
    }

    #[cfg(test)]
    pub(crate) fn test_with_shape_and_flags(
        image: vesuvite_gpu_abi::ImageId,
        shape: vesuvite_gpu_abi::ImageShape,
        layout: u32,
        flags: u32,
        placed: bool,
    ) -> std::sync::Arc<HostTexture> {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        std::sync::Arc::new(HostTexture {
            layouts: std::sync::Mutex::new(Layouts { all: layout, each: Vec::new(), staged: None }),
            shape,
            image,
            bytes: 0,
            flags,
            filled: false,
            fed: std::sync::atomic::AtomicBool::new(false),
            on_card: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            list_wrote: std::sync::atomic::AtomicBool::new(false),
            casts: Box::default(),
            cast_viewed: std::sync::atomic::AtomicBool::new(false),
            rest: None,
            pool_heap: None,
            mutation_gen: std::sync::atomic::AtomicU64::new(1),
            always_dirty: std::sync::atomic::AtomicBool::new(false),
            placed,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn mutation_gen(&self) -> u64 {
        self.mutation_gen.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn bump_mutation_gen(&self) -> u64 {
        self.mutation_gen.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1
    }

    pub(crate) fn mark_always_dirty(&self) {
        self.always_dirty.store(true, std::sync::atomic::Ordering::Release);
        self.bump_mutation_gen();
    }

    #[allow(dead_code)]
    pub(crate) fn is_always_dirty(&self) -> bool {
        self.always_dirty.load(std::sync::atomic::Ordering::Acquire)
    }

    #[allow(dead_code)]
    pub(crate) fn is_placed(&self) -> bool {
        self.placed || self.pool_heap.is_some()
    }

    pub(crate) fn set_placed(&mut self, placed: bool) {
        self.placed = placed;
    }

    #[allow(dead_code)]
    pub(crate) fn is_cache_eligible(&self) -> bool {
        const TARGET_DEPTH_UNORDERED: u32 = 0x7;
        (self.flags() & TARGET_DEPTH_UNORDERED) == 0
            && !self.is_placed()
            && self.rest.is_none()
            && !self.is_always_dirty()
    }

    #[cfg(test)]
    pub(crate) fn committed_snapshot(&self) -> Vec<u32> {
        let layouts = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        let total = self.shape.subresources().max(1) as usize;
        if layouts.each.is_empty() {
            vec![layouts.all; total]
        } else {
            layouts.each.clone()
        }
    }

    pub(super) fn own(image: vesuvite_gpu_abi::ImageId, rest: u32) -> HostTexture {
        let mut own = HostTexture::new(image, crate::barriers::LAYOUT_COMMON);
        own.rest = Some(rest);
        own
    }

    pub(super) fn at_handle(image: vesuvite_gpu_abi::ImageId, rest: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let mut own = HostTexture::own(image, rest);
        HOST_TEXTURES[1].fetch_sub(own.bytes, Relaxed);
        own.bytes = 0;
        own
    }

    pub(crate) fn rest(&self) -> Option<u32> {
        self.rest
    }

    /// The layout each of its subresources has after the lists submitted
    /// so far ([`HostTexture::layouts`]), as barrier ranges: the whole
    /// texture, or each subresource by its index.
    pub(crate) fn layouts(&self) -> Vec<([u32; 6], u32)> {
        let layouts = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        layouts_entries(&self.shape, layouts.all, &layouts.each)
    }

    pub(crate) fn on_card(&self) -> bool {
        self.on_card.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn set_on_card(&self) {
        self.on_card.store(true, std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn layouts_in(&self, txn: Option<&LayoutTxn>) -> Vec<([u32; 6], u32)> {
        let layouts = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = txn
            && let Some((id, s_all, ref s_each)) = layouts.staged
            && id == t.id
        {
            return layouts_entries(&self.shape, s_all, s_each);
        }
        layouts_entries(&self.shape, layouts.all, &layouts.each)
    }

    pub(crate) fn stage(self: &std::sync::Arc<Self>, txn: &mut LayoutTxn, phase: u32, sub: [u32; 6], layout: u32) {
        if is_write_or_common_layout(layout) {
            self.bump_mutation_gen();
        }
        let range = vesuvite_gpu_abi::ResolvedRange::resolve_raw(sub, &self.shape);
        let first_touch = {
            let mut layouts = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
            let Layouts { all, each, staged } = &mut *layouts;
            let (first_touch, s_all, s_each) = match staged.as_mut() {
                Some((id, s_all, s_each)) => {
                    if *id != txn.id {
                        LAYOUT_TXN_OVERLAP.hit();
                        debug_assert_eq!(*id, txn.id, "overlapping LayoutTxn on HostTexture");
                        *id = txn.id;
                        *s_all = *all;
                        s_each.clear();
                        s_each.extend_from_slice(each);
                        (true, s_all, s_each)
                    } else {
                        (false, s_all, s_each)
                    }
                }
                None => {
                    let (_, s_all, s_each) = staged.insert((txn.id, *all, each.clone()));
                    (true, s_all, s_each)
                }
            };
            apply_range(&self.shape, s_all, s_each, &range, layout);
            first_touch
        };
        if first_touch {
            txn.touched.push(std::sync::Arc::clone(self));
        }
        if let Some(prev) = txn.last_staged_phase
            && phase < prev
        {
            txn.phases_monotonic = false;
        }
        txn.last_staged_phase = Some(phase);
        txn.deltas.push(LayoutDelta {
            phase,
            tex: std::sync::Arc::clone(self),
            range,
            layout,
            replayed: false,
        });
    }

    fn apply_committed(&self, range: &vesuvite_gpu_abi::ResolvedRange, layout: u32) {
        if is_write_or_common_layout(layout) {
            self.bump_mutation_gen();
        }
        let mut layouts = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        let Layouts { all, each, .. } = &mut *layouts;
        apply_range(&self.shape, all, each, range, layout);
    }

    fn clear_staged(&self, txn_id: u64) {
        let mut layouts = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        if layouts.staged.as_ref().is_some_and(|(id, _, _)| *id == txn_id) {
            layouts.staged = None;
        }
    }

    #[allow(dead_code)]
    pub(crate) fn stated(&self, sub: [u32; 6], layout: u32) {
        let range = vesuvite_gpu_abi::ResolvedRange::resolve_raw(sub, &self.shape);
        self.apply_committed(&range, layout);
    }

    pub(crate) fn image_shape(&self) -> vesuvite_gpu_abi::ImageShape {
        self.shape
    }

    /// The formats outside its family it was made castable to
    /// ([`HostTexture::casts`]).
    pub(crate) fn casts(&self) -> &[u32] {
        &self.casts
    }

    /// A view in one of its castable formats was made of it: counted once.
    pub(crate) fn note_cast_view(&self) {
        if !self.cast_viewed.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::formatviews::add(crate::formatviews::N::AliveViewed, 1);
        }
    }

    /// The host texture's resource flags ([`HostTexture::flags`]).
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    /// Whether its contents come from title memory: the host GPU neither
    /// renders to it nor writes it (no target, depth or unordered access
    /// flag), as `crate::texture::title_written` asks the texture.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn title_written(&self) -> bool {
        const TARGET_DEPTH_UNORDERED: u32 = 0x7;
        self.flags & TARGET_DEPTH_UNORDERED == 0
    }

    /// Whether its contents go up at the title's events ([`HostTexture::fed`]).
    pub(crate) fn fed(&self) -> bool {
        self.fed.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Its contents go up at the title's events from now on; whether they
    /// did before.
    pub(crate) fn feed(&self) -> bool {
        self.bump_mutation_gen();
        self.fed.swap(true, std::sync::atomic::Ordering::Relaxed)
    }

    /// Diagnostics: a list records it in a write state ([`HostTexture::list_wrote`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_list_write(&self) {
        self.list_wrote.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Diagnostics: whether a list recorded it in a write state since the
    /// last ask.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn take_list_write(&self) -> bool {
        self.list_wrote.swap(false, std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if !self.casts.is_empty() {
            use crate::formatviews::{N, sub};
            sub(N::Alive, 1);
            sub(N::AliveBytes, self.bytes);
            if self.cast_viewed.load(Relaxed) {
                sub(N::AliveViewed, 1);
            }
        }
        if let Some(host) = crate::host::host() {
            host.retire_image(self.image);
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (until [`evict_placed`] takes it out), for the memory lines.
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64
}

#[cfg(test)]
mod r4a_h_layout_txn_tests {
    use super::*;
    use vesuvite_gpu_abi::{CmdListHandle, DxgiFormat, HostAspects, ImageId, ImageShape, format_geometry};

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn ref_vk_emission_indices(sub: [u32; 6], shape: &ImageShape) -> Vec<u32> {
        let mips = shape.mips.max(1);
        let layers = shape.layers.max(1);
        let eff_planes = match shape.host_aspects {
            HostAspects::Color | HostAspects::Depth => 1,
            HostAspects::DepthStencil => shape.guest_planes.max(1),
        };
        let per_plane = mips * layers;
        let resolve_plane_span = |first_plane: u32, num_planes: u32| -> std::ops::Range<u32> {
            match shape.host_aspects {
                HostAspects::Color | HostAspects::Depth => 0..1,
                HostAspects::DepthStencil => {
                    if eff_planes == 2 && num_planes == 1 && shape.split_ds_layouts {
                        if first_plane == 0 { 0..1 } else { 1..2 }
                    } else {
                        0..eff_planes
                    }
                }
            }
        };
        let (mip_range, layer_range, plane_range) = if sub[1] == 0 {
            if sub[0] == u32::MAX {
                (0..mips, 0..layers, 0..eff_planes)
            } else {
                let idx = sub[0];
                let plane = idx / per_plane;
                let rem = idx % per_plane;
                let mip = rem % mips;
                let layer = (rem / mips).min(layers - 1);
                (mip..(mip + 1), layer..(layer + 1), resolve_plane_span(plane, 1))
            }
        } else {
            let m0 = sub[0].min(mips - 1);
            let m_rem = mips - m0;
            let m_len = if sub[1] == u32::MAX { m_rem } else { sub[1].min(m_rem) };
            let l0 = sub[2].min(layers - 1);
            let l_rem = layers - l0;
            let l_len = if sub[3] == 0 || sub[3] == u32::MAX { l_rem } else { sub[3].min(l_rem) };
            (m0..(m0 + m_len), l0..(l0 + l_len), resolve_plane_span(sub[4], sub[5]))
        };
        let mut out = Vec::new();
        for p in plane_range {
            for l in layer_range.clone() {
                for m in mip_range.clone() {
                    out.push(p * per_plane + l * mips + m);
                }
            }
        }
        out
    }

    #[test]
    fn resource_element_matches_abi_format_geometry_all_256() {
        for fmt in 0u32..=300 {
            let got = crate::resource::element(fmt);
            let want = format_geometry(DxgiFormat(fmt))
                .element
                .map(|b| (u64::from(b.bytes), u64::from(b.dim)));
            assert_eq!(got, want, "format {fmt}");
        }
    }

    #[test]
    fn t4a_1_journal_matches_emission_model_10k_random_sequences() {
        let layout_pool = [
            crate::barriers::LAYOUT_UNDEFINED,
            crate::barriers::LAYOUT_COMMON,
            1,
            2,
            crate::barriers::LAYOUT_UNORDERED_ACCESS,
            4,
            5,
            6,
            crate::barriers::LAYOUT_COPY_SOURCE,
            crate::barriers::LAYOUT_COPY_DEST,
        ];
        let val_pool = [0u32, 1, 2, 3, 4, 5, 11, 23, u32::MAX - 1, u32::MAX];
        let shapes = [
            ImageShape { mips: 4, layers: 3, guest_planes: 1, host_aspects: HostAspects::Color, split_ds_layouts: false },
            ImageShape { mips: 4, layers: 3, guest_planes: 1, host_aspects: HostAspects::Color, split_ds_layouts: true },
            ImageShape { mips: 3, layers: 2, guest_planes: 1, host_aspects: HostAspects::Depth, split_ds_layouts: false },
            ImageShape { mips: 3, layers: 2, guest_planes: 1, host_aspects: HostAspects::Depth, split_ds_layouts: true },
            ImageShape { mips: 4, layers: 3, guest_planes: 2, host_aspects: HostAspects::DepthStencil, split_ds_layouts: false },
            ImageShape { mips: 4, layers: 3, guest_planes: 2, host_aspects: HostAspects::DepthStencil, split_ds_layouts: true },
            ImageShape { mips: 3, layers: 2, guest_planes: 1, host_aspects: HostAspects::DepthStencil, split_ds_layouts: false },
            ImageShape { mips: 3, layers: 2, guest_planes: 1, host_aspects: HostAspects::DepthStencil, split_ds_layouts: true },
        ];

        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let overlap_before = LAYOUT_TXN_OVERLAP.get();
        let mut split_false_runs = 0u64;
        let mut split_true_runs = 0u64;

        for seq in 0..10_000u64 {
            let shape = shapes[(xorshift64(&mut rng) as usize) % shapes.len()];
            if shape.split_ds_layouts {
                split_true_runs += 1;
            } else {
                split_false_runs += 1;
            }
            let init_layout = layout_pool[(xorshift64(&mut rng) as usize) % layout_pool.len()];
            let tex = HostTexture::test_with_shape(ImageId::from_parts(1 + (seq as u32), 1), shape, init_layout);
            let total = shape.subresources() as usize;
            let pre_txn_model = vec![init_layout; total];
            let mut committed_model = pre_txn_model.clone();
            let mut staged_model = pre_txn_model.clone();

            let mut txn = LayoutTxn::new(seq + 1);
            let steps = 1 + (xorshift64(&mut rng) as usize % 6);
            let accept_upto = (xorshift64(&mut rng) as u32) % (steps as u32 + 1);

            for phase in 0..steps as u32 {
                let mut pick = || {
                    if xorshift64(&mut rng) % 4 == 0 {
                        xorshift64(&mut rng) as u32
                    } else {
                        val_pool[(xorshift64(&mut rng) as usize) % val_pool.len()]
                    }
                };
                let sub = [pick(), pick(), pick(), pick(), pick(), pick()];
                let next_layout = layout_pool[(xorshift64(&mut rng) as usize) % layout_pool.len()];
                let covered = ref_vk_emission_indices(sub, &shape);
                for &idx in &covered {
                    staged_model[idx as usize] = next_layout;
                }
                tex.stage(&mut txn, phase, sub, next_layout);
                assert_eq!(tex.committed_snapshot(), pre_txn_model, "seq={seq} phase={phase} staged must not commit");

                let mut reconstructed = vec![u32::MAX - 123; total];
                for (entry_sub, entry_layout) in tex.layouts_in(Some(&txn)) {
                    for idx in ref_vk_emission_indices(entry_sub, &shape) {
                        assert_eq!(reconstructed[idx as usize], u32::MAX - 123, "seq={seq} duplicate layout entry");
                        reconstructed[idx as usize] = entry_layout;
                    }
                }
                assert_eq!(reconstructed, staged_model, "seq={seq} phase={phase} staged view mismatch");

                if phase < accept_upto {
                    for &idx in &covered {
                        committed_model[idx as usize] = next_layout;
                    }
                }
            }

            if accept_upto > 0 {
                txn.accept_through(accept_upto - 1);
                txn.accept_through(accept_upto - 1);
            }
            txn.finish();

            assert_eq!(tex.committed_snapshot(), committed_model, "seq={seq} committed snapshot mismatch");
            let mut committed_from_layouts = vec![u32::MAX - 123; total];
            for (entry_sub, entry_layout) in tex.layouts() {
                for idx in ref_vk_emission_indices(entry_sub, &shape) {
                    assert_eq!(committed_from_layouts[idx as usize], u32::MAX - 123, "seq={seq} duplicate committed entry");
                    committed_from_layouts[idx as usize] = entry_layout;
                }
            }
            assert_eq!(committed_from_layouts, committed_model, "seq={seq} committed layouts() mismatch");
        }
        assert!(split_false_runs > 4_000 && split_true_runs > 4_000);
        assert_eq!(LAYOUT_TXN_OVERLAP.get(), overlap_before);
    }

    #[test]
    fn t4a_4_copyback_behind_reads_post_list_staged_view() {
        let shape = ImageShape {
            mips: 1,
            layers: 1,
            guest_planes: 1,
            host_aspects: HostAspects::Color,
            split_ds_layouts: true,
        };
        let multi_mip = ImageShape { mips: 2, ..shape };
        let tex_needs_bracket = HostTexture::test_with_shape(ImageId::from_parts(401, 1), shape, 6);
        let tex_now_common = HostTexture::test_with_shape(ImageId::from_parts(402, 1), shape, 2);
        let tex_undef =
            HostTexture::test_with_shape(ImageId::from_parts(403, 1), shape, crate::barriers::LAYOUT_UNDEFINED);
        let tex_partial = HostTexture::test_with_shape(ImageId::from_parts(404, 1), multi_mip, 6);

        let list = crate::host::HostList::new(CmdListHandle::from_parts(401, 1));
        list.stated(&tex_needs_bracket, crate::barriers::WHOLE, 2, true);
        list.stated(&tex_now_common, crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON, false);
        list.stated(&tex_partial, [0, 0, 0, 0, 0, 0], 2, true);

        let mut txn = LayoutTxn::new(LayoutTxn::next_id());
        list.layouts_submitted(&mut txn, 1);

        let mut moved = Vec::new();
        let sources = [&tex_needs_bracket, &tex_now_common, &tex_undef, &tex_partial];
        let (to, from) = crate::copyback::bracket_sources(&sources, &mut moved, &mut txn, 2);

        assert_eq!(to.len(), 4, "post-list RT, UNDEFINED, and both mips of partial need brackets; post-list COMMON does not");
        assert_eq!(from.len(), 4);
        assert_eq!(to[0].image, tex_needs_bracket.image);
        assert_eq!(to[0].layout, [2, crate::barriers::LAYOUT_COPY_SOURCE]);
        assert_eq!(from[0].layout, [crate::barriers::LAYOUT_COPY_SOURCE, 2]);
        assert_eq!(to[1].image, tex_undef.image);
        assert_eq!(to[1].layout, [crate::barriers::LAYOUT_UNDEFINED, crate::barriers::LAYOUT_COPY_SOURCE]);
        assert_eq!(from[1].layout, [crate::barriers::LAYOUT_COPY_SOURCE, crate::barriers::LAYOUT_COMMON]);
        assert_eq!(to[2].image, tex_partial.image);
        assert_eq!(to[2].sub, [0, 0, 0, 0, 0, 0]);
        assert_eq!(to[2].layout, [2, crate::barriers::LAYOUT_COPY_SOURCE]);
        assert_eq!(to[3].image, tex_partial.image);
        assert_eq!(to[3].sub, [1, 0, 0, 0, 0, 0]);
        assert_eq!(to[3].layout, [6, crate::barriers::LAYOUT_COPY_SOURCE]);
        assert_eq!(moved.len(), 3);

        assert_eq!(tex_needs_bracket.committed_snapshot(), vec![6]);
        assert_eq!(tex_now_common.committed_snapshot(), vec![2]);
        assert_eq!(tex_undef.committed_snapshot(), vec![crate::barriers::LAYOUT_UNDEFINED]);
        assert_eq!(tex_partial.committed_snapshot(), vec![6, 6]);
        assert_eq!(tex_undef.layouts_in(Some(&txn)), vec![(crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON)]);

        txn.discard_phase(2);
        txn.accept_through(2);
        txn.finish();

        assert_eq!(tex_needs_bracket.committed_snapshot(), vec![2]);
        assert_eq!(tex_now_common.committed_snapshot(), vec![crate::barriers::LAYOUT_COMMON]);
        assert_eq!(tex_undef.committed_snapshot(), vec![crate::barriers::LAYOUT_UNDEFINED]);
        assert_eq!(tex_partial.committed_snapshot(), vec![2, 6]);

        let mut txn2 = LayoutTxn::new(LayoutTxn::next_id());
        let mut moved2 = Vec::new();
        let (to2, _) = crate::copyback::bracket_sources(&[&tex_undef], &mut moved2, &mut txn2, 2);
        assert_eq!(to2.len(), 1);
        txn2.accept_through(2);
        txn2.finish();
        assert_eq!(tex_undef.committed_snapshot(), vec![crate::barriers::LAYOUT_COMMON]);
    }

    #[test]
    fn layout_txn_cursor_advances_monotonically_and_handles_out_of_order_fallback() {
        let shape = ImageShape {
            mips: 1,
            layers: 1,
            guest_planes: 1,
            host_aspects: HostAspects::Color,
            split_ds_layouts: true,
        };
        let t0 = HostTexture::test_with_shape(ImageId::from_parts(501, 1), shape, 0);
        let t1 = HostTexture::test_with_shape(ImageId::from_parts(502, 1), shape, 0);
        let t2 = HostTexture::test_with_shape(ImageId::from_parts(503, 1), shape, 0);

        let mut txn = LayoutTxn::new(LayoutTxn::next_id());
        t0.stage(&mut txn, 0, crate::barriers::WHOLE, 2);
        t1.stage(&mut txn, 1, crate::barriers::WHOLE, 3);
        t2.stage(&mut txn, 2, crate::barriers::WHOLE, 6);
        assert!(txn.phases_monotonic);
        assert_eq!(txn.next_replay, 0);

        txn.accept_through(0);
        assert_eq!(txn.next_replay, 1);
        assert_eq!(t0.committed_snapshot(), vec![2]);
        assert_eq!(t1.committed_snapshot(), vec![0]);

        txn.discard_phase(2);
        assert_eq!(txn.next_replay, 1);
        txn.accept_through(2);
        assert_eq!(txn.next_replay, 2);
        assert_eq!(t1.committed_snapshot(), vec![3]);
        assert_eq!(t2.committed_snapshot(), vec![0]);
        txn.finish();

        let mut ooo = LayoutTxn::new(LayoutTxn::next_id());
        t0.stage(&mut ooo, 2, crate::barriers::WHOLE, 7);
        t1.stage(&mut ooo, 1, crate::barriers::WHOLE, 8);
        assert!(!ooo.phases_monotonic);
        ooo.accept_through(1);
        assert_eq!(t1.committed_snapshot(), vec![8]);
        assert_eq!(t0.committed_snapshot(), vec![2]);
        ooo.accept_through(2);
        assert_eq!(t0.committed_snapshot(), vec![7]);
        ooo.finish();
    }
}
