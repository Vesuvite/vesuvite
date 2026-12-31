//! Persistent RGBA8 overlay image compositor with staging-buffer ring reuse and premultiplied blend pass.

use std::cell::Cell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use vesuvite_gpu_abi::{
    BarrierAccess, BarrierLayout, BarrierSync, CmdListHandle, DxgiFormat, HostBackend, ImageId, MemoryKind, MemoryPool,
    PlacedSubresourceFootprint, Rect, ResourceDesc, RtvDesc, SampleDesc, SubresourceFootprint, TextureBarrier,
    TextureCopyLocation,
};

use crate::host::OwnedBuffer;

use super::ui::geom::IRect;
use super::ui::surface::{self, Frame, OutputKey, Surface};
use super::{Content, LAYERS, Layer, Panel, SLOTS};

pub const LAYER_COUNT: usize = 5;
pub const STAGING_DEPTH: usize = 3;

const Z_ORDER: [Layer; LAYER_COUNT] = [Layer::Hud, Layer::Badge, Layer::Hint, Layer::Top, Layer::Menu];
const TEXTURE_DATA_PITCH_ALIGNMENT: u64 = 256;
const RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
const RESOURCE_FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;
const RTV_DIMENSION_TEXTURE2D: u32 = 4;
const CORNER_INSET: u32 = 16;

/// Trait abstracting staging-buffer reuse readiness so tests can substitute fence-tracked handles.
pub(super) trait StagingHandle {
    fn is_free(&self) -> bool;
}

impl StagingHandle for OwnedBuffer {
    fn is_free(&self) -> bool {
        self.strong_count() == 1
    }
}

/// Three-deep per-layer upload ring that reuses slots once in-flight GPU guards drop.
pub(super) struct StagingRing<B = OwnedBuffer> {
    slots: [Option<(B, u64)>; STAGING_DEPTH],
    next: usize,
}

impl<B> Default for StagingRing<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B> StagingRing<B> {
    pub(super) const fn new() -> Self {
        Self { slots: [None, None, None], next: 0 }
    }

    pub(super) fn slot(&self, idx: usize) -> Option<&B> {
        self.slots[idx].as_ref().map(|(b, _)| b)
    }

    pub(super) fn mark_used(&mut self, slot: usize) {
        self.next = (slot + 1) % STAGING_DEPTH;
    }

    pub(super) fn install(&mut self, slot: usize, buf: B, cap: u64) -> Option<B> {
        self.next = (slot + 1) % STAGING_DEPTH;
        self.slots[slot].replace((buf, cap)).map(|(old, _)| old)
    }

    pub(super) fn evict(&mut self, slot: usize) -> Option<B> {
        self.slots[slot].take().map(|(old, _)| old)
    }

    pub(super) fn clear(&mut self) -> [Option<B>; STAGING_DEPTH] {
        self.next = 0;
        std::array::from_fn(|i| self.slots[i].take().map(|(b, _)| b))
    }
}

impl<B: StagingHandle> StagingRing<B> {
    /// Inspects the ring for `needed` bytes without mutating cursor state.
    pub(super) fn pick(&self, needed: u64) -> (usize, bool) {
        for step in 0..STAGING_DEPTH {
            let idx = (self.next + step) % STAGING_DEPTH;
            if let Some((buf, cap)) = &self.slots[idx]
                && buf.is_free()
                && *cap >= needed
            {
                return (idx, true);
            }
        }
        for step in 0..STAGING_DEPTH {
            let idx = (self.next + step) % STAGING_DEPTH;
            let available = match &self.slots[idx] {
                None => true,
                Some((buf, _)) => buf.is_free(),
            };
            if available {
                return (idx, false);
            }
        }
        (self.next, false)
    }

    /// Selects a ring slot for `needed` bytes, preferring a free slot with sufficient capacity.
    #[cfg(test)]
    pub(super) fn pick_and_advance(&mut self, needed: u64) -> (usize, bool) {
        let (idx, reuse) = self.pick(needed);
        self.next = (idx + 1) % STAGING_DEPTH;
        (idx, reuse)
    }
}

/// Owns the persistent full-output overlay image and destroys it on drop once all GPU references drop.
#[derive(Debug)]
struct ImageGuard(ImageId);

impl Drop for ImageGuard {
    fn drop(&mut self) {
        if let Some(backend) = crate::backend::backend() {
            backend.destroy_image(self.0);
        }
    }
}

/// Reference-counted lifetime handle for the persistent overlay image held across async frame-generation presents.
#[derive(Clone, Debug)]
pub struct OverlayImageHandle(Arc<ImageGuard>);

impl OverlayImageHandle {
    #[allow(dead_code)]
    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Stack-resident per-layer cache state deferred until command-list submission succeeds.
#[derive(Clone, Copy)]
struct PendingLayerCommit {
    generation: u64,
    displayed_gen: u64,
    rect: Option<IRect>,
}

/// Stack-resident compositor cache update committed only after the recorded command list is accepted for submission.
#[derive(Clone, Copy)]
pub(crate) struct PendingCacheCommit {
    image_id: ImageId,
    key: ComposeKey,
    record_seq: u64,
    layers: [PendingLayerCommit; LAYER_COUNT],
}

/// Stack-resident result of overlay compositing with staging guards, optional new FG image handle, deferred cache commit, sequence, and generations.
#[derive(Default)]
pub(crate) struct FgRecord {
    pub(crate) bufs: Option<Vec<OwnedBuffer>>,
    pub(crate) image: Option<OverlayImageHandle>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) displayed_gens: Option<[u64; LAYER_COUNT]>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) recorded_seq: u64,
    pub(crate) pending_cache: Option<PendingCacheCommit>,
}

struct DeferredImage {
    guard: Arc<ImageGuard>,
    retire_after_seq: u64,
}

const ACTIVE_PRESENT_INLINE: usize = 16;

struct ActivePresents {
    next_seq: u64,
    inline: [u64; ACTIVE_PRESENT_INLINE],
    inline_len: usize,
    overflow: Vec<u64>,
}

impl ActivePresents {
    const fn new() -> Self {
        Self { next_seq: 1, inline: [0; ACTIVE_PRESENT_INLINE], inline_len: 0, overflow: Vec::new() }
    }

    fn enter(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        if self.inline_len < ACTIVE_PRESENT_INLINE {
            self.inline[self.inline_len] = seq;
            self.inline_len += 1;
        } else {
            self.overflow.push(seq);
        }
        seq
    }

    fn leave(&mut self, seq: u64) {
        if let Some(pos) = self.inline[..self.inline_len].iter().position(|&s| s == seq) {
            self.inline_len -= 1;
            self.inline[pos] = self.inline[self.inline_len];
            return;
        }
        if let Some(pos) = self.overflow.iter().position(|&s| s == seq) {
            self.overflow.swap_remove(pos);
        }
    }

    fn min_seq(&self) -> u64 {
        let inline_min = self.inline[..self.inline_len].iter().copied().min().unwrap_or(u64::MAX);
        let overflow_min = self.overflow.iter().copied().min().unwrap_or(u64::MAX);
        inline_min.min(overflow_min)
    }

    fn latest_seq(&self) -> u64 {
        self.next_seq.saturating_sub(1)
    }
}

#[derive(Clone, Copy)]
struct ThreadPresent {
    in_guard: bool,
    seq: u64,
    recorded_seq: u64,
    recorded_gens: Option<[u64; LAYER_COUNT]>,
    pending_cache: Option<PendingCacheCommit>,
}

impl ThreadPresent {
    const fn empty() -> Self {
        Self { in_guard: false, seq: 0, recorded_seq: 0, recorded_gens: None, pending_cache: None }
    }
}

thread_local! {
    static THREAD_PRESENT: Cell<ThreadPresent> = const { Cell::new(ThreadPresent::empty()) };
}

#[cfg(test)]
static ACTIVE_LOCK_OPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn lock_active(active_mutex: &Mutex<ActivePresents>) -> std::sync::MutexGuard<'_, ActivePresents> {
    #[cfg(test)]
    if std::ptr::eq(active_mutex, &ACTIVE_PRESENTS) {
        ACTIVE_LOCK_OPS.fetch_add(1, Ordering::Relaxed);
    }
    active_mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn register_active_present_if_guarded(active_mutex: &Mutex<ActivePresents>) {
    THREAD_PRESENT.with(|cell| {
        let mut cur = cell.get();
        if cur.in_guard && cur.seq == 0 {
            cur.seq = lock_active(active_mutex).enter();
            cell.set(cur);
        }
    });
}

fn thread_in_guard() -> bool {
    THREAD_PRESENT.with(|cell| cell.get().in_guard)
}

fn set_thread_recorded(gens: [u64; LAYER_COUNT], recorded_seq: u64, pending_cache: Option<PendingCacheCommit>) {
    THREAD_PRESENT.with(|cell| {
        let mut cur = cell.get();
        if cur.in_guard {
            cur.recorded_gens = Some(gens);
            cur.recorded_seq = recorded_seq;
            if pending_cache.is_some() {
                cur.pending_cache = pending_cache;
            }
            cell.set(cur);
        }
    });
}

enum CacheCommitOutcome {
    Committed,
    OutOfOrder,
    Ignored,
}

/// Sequence-gated displayed-generation publisher shared by normal and frame-generation presents (0 locks on steady match).
pub(crate) fn publish_displayed_at(recorded_seq: u64, gens: [u64; LAYER_COUNT]) {
    if super::displayed_matches(gens) {
        return;
    }
    let pub_seq = DISPLAY_PUBLISH.lock().unwrap_or_else(|e| e.into_inner());
    if recorded_seq < *pub_seq {
        return;
    }
    super::commit_displayed(gens);
}

fn commit_cache_in(
    state_mutex: &Mutex<ComposeState>,
    pending: PendingCacheCommit,
    publish_gens: Option<[u64; LAYER_COUNT]>,
) -> CacheCommitOutcome {
    let mut state = state_mutex.lock().unwrap_or_else(|e| e.into_inner());
    let same_img = state.image.as_ref().is_some_and(|g| g.0 == pending.image_id);
    let same_surface = state.key.is_some_and(|k| k.output == pending.key.output && k.format == pending.key.format);
    if !same_img || !same_surface {
        return CacheCommitOutcome::Ignored;
    }
    let is_global = std::ptr::eq(state_mutex, &STATE);
    if pending.record_seq < state.last_committed_seq {
        // Out-of-order late writer overwrote newer overlay pixels; invalidate cache and advance publication sequence atomically.
        state.needs_full_clear = true;
        state.reset_layers();
        let inv_seq = RECORD_SEQ.fetch_add(1, Ordering::AcqRel);
        state.last_committed_seq = inv_seq;
        if is_global {
            let mut pub_seq = DISPLAY_PUBLISH.lock().unwrap_or_else(|e| e.into_inner());
            *pub_seq = (*pub_seq).max(inv_seq);
            super::commit_displayed([0; LAYER_COUNT]);
        }
        return CacheCommitOutcome::OutOfOrder;
    }
    state.last_committed_seq = pending.record_seq;
    state.key = Some(pending.key);
    state.needs_full_clear = false;
    for (dst, src) in state.layers.iter_mut().zip(&pending.layers) {
        dst.generation = src.generation;
        dst.displayed_gen = src.displayed_gen;
        dst.rect = src.rect;
    }
    if is_global {
        let mut pub_seq = DISPLAY_PUBLISH.lock().unwrap_or_else(|e| e.into_inner());
        if pending.record_seq >= *pub_seq {
            *pub_seq = pending.record_seq;
            if let Some(gens) = publish_gens {
                super::commit_displayed(gens);
            }
        }
    }
    CacheCommitOutcome::Committed
}

/// Commits deferred GPU overlay cache metadata once a frame-generation submission succeeds, returning whether publication is eligible.
pub(crate) fn commit_fg_cache(pending: Option<PendingCacheCommit>) -> bool {
    match pending {
        None => true,
        Some(commit) => matches!(commit_cache_in(&STATE, commit, None), CacheCommitOutcome::Committed),
    }
}

fn commit_thread_presented() {
    let (gens, recorded_seq, pending_cache) = THREAD_PRESENT.with(|cell| {
        let mut cur = cell.get();
        let gens = cur.recorded_gens.take();
        let recorded_seq = cur.recorded_seq;
        let pending_cache = cur.pending_cache.take();
        if gens.is_some() || pending_cache.is_some() {
            cur.recorded_seq = 0;
            cell.set(cur);
        }
        (gens, recorded_seq, pending_cache)
    });
    if let Some(commit) = pending_cache {
        let _ = commit_cache_in(&STATE, commit, gens);
        return;
    }
    if let Some(gens) = gens {
        publish_displayed_at(recorded_seq, gens);
    }
}

/// RAII scope tracking an active normal swapchain present with zero locks or atomics on hidden frames.
pub struct PresentGuard {
    prev: ThreadPresent,
    _not_send: PhantomData<*const ()>,
}

impl PresentGuard {
    /// Commits overlay layer generations recorded in this present scope once presentation succeeds.
    #[allow(dead_code)]
    pub(crate) fn commit_presented(&mut self) {
        commit_thread_presented();
    }
}

impl Drop for PresentGuard {
    fn drop(&mut self) {
        let finished = THREAD_PRESENT.with(|cell| cell.replace(self.prev));
        if finished.seq != 0 {
            lock_active(&ACTIVE_PRESENTS).leave(finished.seq);
            drain_ready_retirements_in(&STATE, &ACTIVE_PRESENTS, &PENDING_RETIRE, |guard| crate::frame::retire(guard));
        }
    }
}

/// Begins a lock-free normal present scope that lazily registers only if an overlay frame is actually recorded.
pub fn enter_present() -> PresentGuard {
    let prev = THREAD_PRESENT.with(|cell| {
        cell.replace(ThreadPresent { in_guard: true, seq: 0, recorded_seq: 0, recorded_gens: None, pending_cache: None })
    });
    PresentGuard { prev, _not_send: PhantomData }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ComposeKey {
    output: OutputKey,
    format: DxgiFormat,
    hdr_active: bool,
    paper_white_bits: u32,
}

struct LayerState {
    generation: u64,
    displayed_gen: u64,
    rect: Option<IRect>,
    staging: StagingRing<OwnedBuffer>,
    panel_cache: Option<(u64, OutputKey, Arc<Frame>)>,
}

impl LayerState {
    const fn new() -> Self {
        Self { generation: 0, displayed_gen: 0, rect: None, staging: StagingRing::new(), panel_cache: None }
    }
}

/// Persistent GPU compositor state tracking the overlay image, output/HDR identity, scratch surface, and 5 layer slots.
pub struct ComposeState {
    image: Option<Arc<ImageGuard>>,
    has_image: bool,
    needs_full_clear: bool,
    last_committed_seq: u64,
    key: Option<ComposeKey>,
    layers: [LayerState; LAYER_COUNT],
    scratch: Surface,
    pending_retire: Vec<DeferredImage>,
    last_repaint_requested: [Option<(OutputKey, u64)>; LAYER_COUNT],
}

impl Default for ComposeState {
    fn default() -> Self {
        Self::new()
    }
}

impl ComposeState {
    pub const fn new() -> Self {
        Self {
            image: None,
            has_image: false,
            needs_full_clear: false,
            last_committed_seq: 0,
            key: None,
            layers: [const { LayerState::new() }; LAYER_COUNT],
            scratch: Surface { w: 0, h: 0, px: Vec::new() },
            pending_retire: Vec::new(),
            last_repaint_requested: [None; LAYER_COUNT],
        }
    }

    fn reset_layers(&mut self) {
        for layer in &mut self.layers {
            layer.generation = 0;
            layer.displayed_gen = 0;
            layer.rect = None;
        }
    }

    fn reset_image_state(&mut self) {
        self.has_image = false;
        self.needs_full_clear = false;
        self.reset_layers();
    }

    fn clear_on_hide(&mut self) -> (Option<Arc<ImageGuard>>, [[Option<OwnedBuffer>; STAGING_DEPTH]; LAYER_COUNT]) {
        let img = self.image.take();
        self.has_image = false;
        self.needs_full_clear = false;
        self.key = None;
        self.last_repaint_requested = [None; LAYER_COUNT];
        let staging = std::array::from_fn(|i| {
            self.layers[i].generation = 0;
            self.layers[i].displayed_gen = 0;
            self.layers[i].rect = None;
            self.layers[i].panel_cache = None;
            self.layers[i].staging.clear()
        });
        (img, staging)
    }
}

/// Lightweight per-layer descriptor passed into `plan` without touching GPU or mutex state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LayerView {
    pub shown: bool,
    pub generation: u64,
    pub output: OutputKey,
    pub rect: Option<IRect>,
}

/// Planned upload action for one strictly disjoint destination rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UploadPlan {
    pub layer: usize,
    pub layer_mask: u8,
    pub single_layer: Option<usize>,
    pub rect: IRect,
    pub staging_slot: usize,
    pub reuse_staging: bool,
    pub row_pitch: u32,
    pub byte_size: u64,
}

/// Zero-allocation stack-resident plan describing every GPU action needed for the current frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FramePlan {
    pub retire_image: bool,
    pub request_repaint: bool,
    pub repaint_mask: u8,
    pub create_image: bool,
    pub clear_full: bool,
    pub clear_rects: [Option<IRect>; LAYER_COUNT],
    pub clear_count: usize,
    pub uploads: [Option<UploadPlan>; LAYER_COUNT],
    pub upload_count: usize,
    pub blend: bool,
}

/// Computes the 256-byte aligned row pitch and total staging byte size for an RGBA8 upload region.
pub const fn staging_bytes(width: u32, height: u32) -> (u32, u64) {
    let raw = width as u64 * 4;
    let rem = raw % TEXTURE_DATA_PITCH_ALIGNMENT;
    let row_pitch = if rem == 0 { raw } else { raw + (TEXTURE_DATA_PITCH_ALIGNMENT - rem) };
    (row_pitch as u32, row_pitch * height as u64)
}

fn rects_intersect(a: IRect, b: IRect) -> bool {
    !a.is_empty() && !b.is_empty() && a.x < b.right() && b.x < a.right() && a.y < b.bottom() && b.y < a.bottom()
}

fn rect_contains(outer: IRect, inner: IRect) -> bool {
    !outer.is_empty()
        && !inner.is_empty()
        && outer.x <= inner.x
        && outer.y <= inner.y
        && outer.right() >= inner.right()
        && outer.bottom() >= inner.bottom()
}

fn rect_union(a: IRect, b: IRect) -> IRect {
    let x0 = a.x.min(b.x);
    let y0 = a.y.min(b.y);
    let x1 = a.right().max(b.right());
    let y1 = a.bottom().max(b.bottom());
    IRect::new(x0, y0, (x1 - x0).max(0) as u32, (y1 - y0).max(0) as u32)
}

fn compute_plan(
    state: &ComposeState,
    output: OutputKey,
    format: DxgiFormat,
    hdr_active: bool,
    paper_white_bits: u32,
    layers: &[LayerView; LAYER_COUNT],
) -> (FramePlan, [Option<IRect>; LAYER_COUNT], bool) {
    let mut fp = FramePlan::default();
    let mut clipped = [None; LAYER_COUNT];
    if output.width == 0 || output.height == 0 {
        return (fp, clipped, false);
    }
    let surface_changed = state.key.is_some_and(|k| k.output != output || k.format != format);
    let hdr_changed = state
        .key
        .is_some_and(|k| !surface_changed && (k.hdr_active != hdr_active || k.paper_white_bits != paper_white_bits));
    if surface_changed {
        fp.retire_image = state.has_image;
        fp.repaint_mask = (1u8 << LAYER_COUNT) - 1;
        fp.request_repaint = true;
    }
    let mut active = [false; LAYER_COUNT];
    let mut any_active = false;
    for i in 0..LAYER_COUNT {
        let view = layers[i];
        if view.shown && view.output != output {
            fp.repaint_mask |= 1u8 << i;
            fp.request_repaint = true;
            continue;
        }
        if view.shown
            && let Some(r) = view.rect.and_then(|r| r.clip(output.width, output.height))
        {
            clipped[i] = Some(r);
            active[i] = true;
            any_active = true;
        }
    }
    if !any_active {
        if state.has_image {
            fp.retire_image = true;
        }
        return (fp, clipped, surface_changed);
    }
    fp.blend = true;
    let has_image_now = state.has_image && !surface_changed;
    if !has_image_now {
        fp.create_image = true;
        fp.clear_full = true;
    } else if state.needs_full_clear {
        fp.clear_full = true;
    }
    let force_all_dirty = fp.clear_full || hdr_changed;
    let mut vacated = [IRect::default(); LAYER_COUNT];
    let mut vacated_count = 0usize;
    if !fp.clear_full {
        for i in 0..LAYER_COUNT {
            let old_rect = if surface_changed { None } else { state.layers[i].rect };
            if active[i] {
                if let Some(old) = old_rect
                    && Some(old) != clipped[i]
                {
                    vacated[vacated_count] = old;
                    vacated_count += 1;
                }
            } else if let Some(old) = old_rect {
                vacated[vacated_count] = old;
                vacated_count += 1;
            }
        }
    }
    let mut rects = [IRect::default(); LAYER_COUNT];
    let mut rect_count = 0usize;
    for i in 0..LAYER_COUNT {
        if !active[i] {
            continue;
        }
        let r = clipped[i].expect("active layer has clipped rect");
        let old_rect = if surface_changed { None } else { state.layers[i].rect };
        let old_gen = if surface_changed { 0 } else { state.layers[i].generation };
        let changed = force_all_dirty || old_gen != layers[i].generation || old_rect != Some(r);
        let hit_vacated = vacated[..vacated_count].iter().any(|&v| rects_intersect(r, v));
        if changed || hit_vacated {
            rects[rect_count] = r;
            rect_count += 1;
        }
    }
    if rect_count > 0 {
        loop {
            let mut merged = false;
            for u in 0..rect_count {
                for lr in clipped.iter().flatten().copied() {
                    if rects_intersect(rects[u], lr) && !rect_contains(rects[u], lr) {
                        rects[u] = rect_union(rects[u], lr);
                        merged = true;
                    }
                }
            }
            let mut a = 0;
            while a < rect_count {
                let mut b = a + 1;
                while b < rect_count {
                    if rects_intersect(rects[a], rects[b]) {
                        rects[a] = rect_union(rects[a], rects[b]);
                        rect_count -= 1;
                        rects[b] = rects[rect_count];
                        merged = true;
                    } else {
                        b += 1;
                    }
                }
                a += 1;
            }
            if !merged {
                break;
            }
        }
    }
    for &v in &vacated[..vacated_count] {
        if !rects[..rect_count].iter().any(|&u| rect_contains(u, v)) {
            fp.clear_rects[fp.clear_count] = Some(v);
            fp.clear_count += 1;
        }
    }
    for &u in &rects[..rect_count] {
        let mut layer_mask = 0u8;
        for (i, lr) in clipped.iter().enumerate() {
            if lr.is_some_and(|r| rects_intersect(u, r)) {
                layer_mask |= 1u8 << i;
            }
        }
        if layer_mask == 0 {
            continue;
        }
        let primary = layer_mask.trailing_zeros() as usize;
        let single_layer = (layer_mask.count_ones() == 1 && clipped[primary] == Some(u)).then_some(primary);
        let (row_pitch, byte_size) = staging_bytes(u.w, u.h);
        let (staging_slot, reuse_staging) = state.layers[primary].staging.pick(byte_size);
        fp.uploads[fp.upload_count] = Some(UploadPlan {
            layer: primary,
            layer_mask,
            single_layer,
            rect: u,
            staging_slot,
            reuse_staging,
            row_pitch,
            byte_size,
        });
        fp.upload_count += 1;
    }
    (fp, clipped, surface_changed)
}

fn plan_with_hdr(
    state: &mut ComposeState,
    output: OutputKey,
    format: DxgiFormat,
    hdr_active: bool,
    paper_white_bits: u32,
    layers: &[LayerView; LAYER_COUNT],
) -> FramePlan {
    let (fp, clipped, surface_changed) = compute_plan(state, output, format, hdr_active, paper_white_bits, layers);
    if output.width == 0 || output.height == 0 {
        return fp;
    }
    let new_key = ComposeKey { output, format, hdr_active, paper_white_bits };
    if surface_changed || state.key.is_none() || fp.blend {
        state.key = Some(new_key);
    }
    if !fp.blend {
        if fp.retire_image || surface_changed {
            state.has_image = false;
            state.reset_layers();
        }
        return fp;
    }
    if fp.create_image {
        state.has_image = true;
    }
    if surface_changed || fp.clear_full {
        state.reset_layers();
    }
    for (i, lr) in clipped.iter().enumerate() {
        if lr.is_none() {
            state.layers[i].generation = 0;
            state.layers[i].rect = None;
        }
    }
    for up in fp.uploads[..fp.upload_count].iter().flatten() {
        state.layers[up.layer].staging.mark_used(up.staging_slot);
        for (i, lr) in clipped.iter().enumerate() {
            if (up.layer_mask & (1u8 << i)) != 0 {
                state.layers[i].generation = layers[i].generation;
                state.layers[i].rect = *lr;
            }
        }
    }
    fp
}

/// Computes the per-frame compositor plan with zero heap allocations.
pub fn plan(
    state: &mut ComposeState,
    output: OutputKey,
    format: DxgiFormat,
    layers: &[LayerView; LAYER_COUNT],
) -> FramePlan {
    plan_with_hdr(state, output, format, crate::hdr::hdr_active(), crate::hdr::paper_white().to_bits(), layers)
}

static STATE: Mutex<ComposeState> = Mutex::new(ComposeState::new());
static ACTIVE_PRESENTS: Mutex<ActivePresents> = Mutex::new(ActivePresents::new());
static PENDING_RETIRE: AtomicBool = AtomicBool::new(false);
static RECORD_SEQ: AtomicU64 = AtomicU64::new(1);
static DISPLAY_PUBLISH: Mutex<u64> = Mutex::new(0);

/// Maps client-window coordinates to output swapchain pixels, returning None if either size is zero.
pub fn map_client_to_output(cx: f32, cy: f32, client: [u32; 2], out: OutputKey) -> Option<(f32, f32)> {
    if client[0] == 0 || client[1] == 0 || out.width == 0 || out.height == 0 {
        return None;
    }
    Some((cx * out.width as f32 / client[0] as f32, cy * out.height as f32 / client[1] as f32))
}

/// Maps client coordinates into the active output's pixel space using the shown window size.
pub fn client_to_output(cx: f32, cy: f32) -> Option<(f32, f32)> {
    let client = crate::host::shown_client_size()?;
    map_client_to_output(cx, cy, client, surface::output())
}

fn all_hidden_in<S, R>(
    state_mutex: &Mutex<ComposeState>,
    active_mutex: &Mutex<ActivePresents>,
    pending_flag: &AtomicBool,
    is_shown: S,
    mut retire: R,
) where
    S: FnOnce() -> bool,
    R: FnMut(Arc<ImageGuard>),
{
    let (immediate, staging) = {
        let mut state = state_mutex.lock().unwrap_or_else(|e| e.into_inner());
        if is_shown() {
            return;
        }
        let (img, stg) = state.clear_on_hide();
        if std::ptr::eq(state_mutex, &STATE) {
            let hide_seq = RECORD_SEQ.fetch_add(1, Ordering::AcqRel);
            state.last_committed_seq = hide_seq;
            let mut pub_seq = DISPLAY_PUBLISH.lock().unwrap_or_else(|e| e.into_inner());
            *pub_seq = (*pub_seq).max(hide_seq);
            super::commit_displayed([0; LAYER_COUNT]);
        }
        let immediate = img.and_then(|guard| {
            let active = lock_active(active_mutex);
            let retire_after_seq = active.latest_seq();
            if retire_after_seq < active.min_seq() {
                Some(guard)
            } else {
                state.pending_retire.push(DeferredImage { guard, retire_after_seq });
                pending_flag.store(true, Ordering::Release);
                None
            }
        });
        (immediate, stg)
    };
    drop(staging);
    if let Some(guard) = immediate {
        retire(guard);
    }
}

/// Clears compositor state when all layers hide, retiring the overlay image immediately if idle or once overlapping presents exit.
pub(super) fn all_hidden() {
    all_hidden_in(&STATE, &ACTIVE_PRESENTS, &PENDING_RETIRE, super::shown, |guard| crate::frame::retire(guard));
}

fn drain_ready_retirements_in<R>(
    state_mutex: &Mutex<ComposeState>,
    active_mutex: &Mutex<ActivePresents>,
    pending_flag: &AtomicBool,
    mut retire: R,
) where
    R: FnMut(Arc<ImageGuard>),
{
    if !pending_flag.load(Ordering::Acquire) {
        return;
    }
    let mut ready: Vec<Arc<ImageGuard>> = Vec::new();
    {
        let mut state = state_mutex.lock().unwrap_or_else(|e| e.into_inner());
        let min_active = lock_active(active_mutex).min_seq();
        let mut i = 0;
        while i < state.pending_retire.len() {
            if state.pending_retire[i].retire_after_seq < min_active {
                ready.push(state.pending_retire.swap_remove(i).guard);
            } else {
                i += 1;
            }
        }
        pending_flag.store(!state.pending_retire.is_empty(), Ordering::Release);
    }
    for guard in ready {
        retire(guard);
    }
}

/// Commits any recorded normal-present generations without touching compositor locks on hidden frames.
#[doc(hidden)]
pub fn on_presented() {
    commit_thread_presented();
}

fn corner_scale(back_height: u32) -> f32 {
    let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, back_height));
    let stretch = if client_height > 0 { back_height as f32 / client_height as f32 } else { 1.0 };
    corner_scale_of(dpi, stretch)
}

fn corner_scale_of(dpi: u32, stretch: f32) -> f32 {
    const AT_96_DPI: f32 = 0.75;
    ((dpi as f32 / 96.0 * AT_96_DPI * stretch * 8.0).round() / 8.0).clamp(0.5, 4.0)
}

fn raster_panel_frame(layer: Layer, panel: &Panel, output: OutputKey, generation: u64) -> Option<Arc<Frame>> {
    raster_panel_at(layer, panel, output, generation, corner_scale(output.height))
}

/// A notice at the top that is not shown for its size: said once a size of the screen.
fn say_too_large(output: OutputKey) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let (width, height) = (output.width, output.height);
    let size = u64::from(width) << 32 | u64::from(height);
    if SAID.swap(size, Ordering::Relaxed) != size {
        tracing::warn!(width, height, "overlay: what stands at the top of the screen is too large for it at this scale and is NOT shown");
    }
}

fn raster_panel_at(layer: Layer, panel: &Panel, output: OutputKey, generation: u64, corner_scale: f32) -> Option<Arc<Frame>> {
    let (fx, fy) = (output.squeeze.0 as f32 / 4096.0, output.squeeze.1 as f32 / 4096.0);
    let (surf, at) = match layer {
        Layer::Menu => {
            let s = super::scale(panel, output.width, output.height);
            if s == 0 {
                return None;
            }
            let surf = super::squeeze(super::raster(panel, super::Look::menu(s)), fx, fy);
            if surf.w > output.width || surf.h > output.height {
                return None;
            }
            let x = ((output.width - surf.w) / 2) as i32;
            let y = ((output.height - surf.h) / 2) as i32;
            (surf, (x, y))
        }
        Layer::Top => {
            let look = super::Look::corner(corner_scale);
            let (w, h) = super::size(panel, &look);
            let inset = look.px(CORNER_INSET);
            if look.px(w + 2 * CORNER_INSET) > output.width || look.px(h + 2 * CORNER_INSET) > output.height {
                return None;
            }
            let surf = super::squeeze(super::raster(panel, look), fx, fy);
            if surf.w > output.width || surf.h + inset > output.height {
                return None;
            }
            let x = ((output.width - surf.w) / 2) as i32;
            (surf, (x, inset as i32))
        }
        Layer::Hud | Layer::Badge | Layer::Hint => {
            let look = super::Look::corner(corner_scale);
            let (w, h) = super::size(panel, &look);
            let inset = look.px(CORNER_INSET);
            if look.px(w + 2 * CORNER_INSET) > output.width || look.px(h + 2 * CORNER_INSET) > output.height {
                return None;
            }
            let surf = super::squeeze(super::raster(panel, look), fx, fy);
            if surf.w > output.width || surf.h > output.height {
                return None;
            }
            let (x, y) = super::panels::place((surf.w, surf.h), (output.width, output.height), inset);
            (surf, (x as i32, y as i32))
        }
    };
    Some(Arc::new(Frame { output, at, surface: surf, generation }))
}

enum SlotSnap {
    Empty,
    Surface(u64, Arc<Frame>),
    Deferred(u64),
}

fn snapshot_slots() -> [SlotSnap; LAYER_COUNT] {
    std::array::from_fn(|i| {
        if !SLOTS[i].shown.load(Ordering::Acquire) {
            return SlotSnap::Empty;
        }
        let guard = SLOTS[i].panel.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            None => SlotSnap::Empty,
            Some((num, Content::Surface(frame))) => SlotSnap::Surface(*num, Arc::clone(frame)),
            Some((num, Content::Panel(_))) => SlotSnap::Deferred(*num),
        }
    })
}

fn rasterize_deferred(layer: Layer, output: OutputKey) -> Option<(u64, Arc<Frame>)> {
    let content = {
        let guard = SLOTS[layer as usize].panel.lock().unwrap_or_else(|e| e.into_inner());
        guard.clone()
    }?;
    match content {
        (num, Content::Panel(panel)) => {
            let frame = raster_panel_frame(layer, &panel, output, num);
            if frame.is_none() && layer == Layer::Top {
                say_too_large(output);
            }
            frame.map(|f| (num, f))
        }
        (num, Content::Surface(frame)) => Some((num, frame)),
    }
}

fn create_overlay_image(backend: &dyn HostBackend, width: u32, height: u32) -> Option<ImageId> {
    let desc = ResourceDesc {
        dimension: RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: u64::from(width),
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags: RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    };
    backend
        .create_image(MemoryPool::Diagnostics, &desc, BarrierLayout::COMMON.0, &[], None)
        .ok()
}

#[inline]
fn linear_to_pq_channel(nits: f32) -> f32 {
    let y = (nits / 10000.0).clamp(0.0, 1.0);
    let p = y.powf(0.1593017578125);
    ((0.8359375 + p * 18.8515625) / (1.0 + p * 18.6875)).powf(78.84375)
}

/// Converts a premultiplied sRGB RGBA8 pixel to premultiplied ST.2084 PQ RGBA8 matching `present_plane.frag`.
pub(super) fn premul_srgb_to_hdr_pq(px: [u8; 4], paper_white_nits: f32) -> [u8; 4] {
    let a_u8 = px[3];
    if a_u8 == 0 {
        return [0, 0, 0, 0];
    }
    let a_f = f32::from(a_u8);
    let a = a_f / 255.0;
    let sr = (f32::from(px[0]) / a_f).clamp(0.0, 1.0);
    let sg = (f32::from(px[1]) / a_f).clamp(0.0, 1.0);
    let sb = (f32::from(px[2]) / a_f).clamp(0.0, 1.0);
    let lin709_r = sr.powf(2.2);
    let lin709_g = sg.powf(2.2);
    let lin709_b = sb.powf(2.2);
    let lin2020_r = 0.627403915 * lin709_r + 0.329282999 * lin709_g + 0.0433131009 * lin709_b;
    let lin2020_g = 0.0690973029 * lin709_r + 0.919540405 * lin709_g + 0.0113623003 * lin709_b;
    let lin2020_b = 0.0163914002 * lin709_r + 0.0880132988 * lin709_g + 0.895595312 * lin709_b;
    let pq_r = linear_to_pq_channel(lin2020_r * paper_white_nits);
    let pq_g = linear_to_pq_channel(lin2020_g * paper_white_nits);
    let pq_b = linear_to_pq_channel(lin2020_b * paper_white_nits);
    let out_r = ((pq_r * a * 255.0).round() as u32).min(u32::from(a_u8)) as u8;
    let out_g = ((pq_g * a * 255.0).round() as u32).min(u32::from(a_u8)) as u8;
    let out_b = ((pq_b * a * 255.0).round() as u32).min(u32::from(a_u8)) as u8;
    [out_r, out_g, out_b, a_u8]
}

fn composite_frame_onto(scratch: &mut Surface, origin: IRect, frame: &Frame) {
    let fr = frame.rect();
    let x0 = fr.x.max(origin.x);
    let y0 = fr.y.max(origin.y);
    let x1 = fr.right().min(origin.right());
    let y1 = fr.bottom().min(origin.bottom());
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let copy_w = (x1 - x0) as usize;
    let copy_h = (y1 - y0) as usize;
    let src_x = (x0 - fr.x) as usize;
    let src_y = (y0 - fr.y) as usize;
    let dst_x = (x0 - origin.x) as usize;
    let dst_y = (y0 - origin.y) as usize;
    let src_stride = frame.surface.w as usize;
    let dst_stride = scratch.w as usize;
    for row in 0..copy_h {
        let src_row = (src_y + row) * src_stride + src_x;
        let dst_row = (dst_y + row) * dst_stride + dst_x;
        for col in 0..copy_w {
            scratch.blend_over(dst_row + col, frame.surface.px[src_row + col]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_surface_rows(
    dst: *mut u8,
    row_pitch: u32,
    surf: &Surface,
    src_x: usize,
    src_y: usize,
    copy_w: usize,
    copy_h: usize,
    hdr_active: bool,
    paper_white_nits: f32,
) {
    let src_stride = surf.w as usize;
    if !hdr_active {
        let row_bytes = copy_w * 4;
        for row in 0..copy_h {
            let src_start = (src_y + row) * src_stride + src_x;
            let src_ptr = surf.px[src_start..src_start + copy_w].as_ptr().cast::<u8>();
            // SAFETY: staging buffer holds row_pitch * copy_h bytes and copy_w * 4 <= row_pitch.
            unsafe {
                std::ptr::copy_nonoverlapping(src_ptr, dst.add(row * row_pitch as usize), row_bytes);
            }
        }
        return;
    }
    for row in 0..copy_h {
        let src_start = (src_y + row) * src_stride + src_x;
        let dst_row = row * row_pitch as usize;
        for col in 0..copy_w {
            let encoded = premul_srgb_to_hdr_pq(surf.px[src_start + col], paper_white_nits);
            // SAFETY: staging buffer holds row_pitch * copy_h bytes and (col + 1) * 4 <= row_pitch.
            unsafe {
                std::ptr::copy_nonoverlapping(encoded.as_ptr(), dst.add(dst_row + col * 4), 4);
            }
        }
    }
}

fn write_clipped_rows(
    dst: *mut u8,
    row_pitch: u32,
    frame: &Frame,
    clipped: IRect,
    hdr_active: bool,
    paper_white_nits: f32,
) {
    let src_x = (clipped.x - frame.at.0).max(0) as usize;
    let src_y = (clipped.y - frame.at.1).max(0) as usize;
    let copy_w = (clipped.w as usize).min((frame.surface.w as usize).saturating_sub(src_x));
    let copy_h = (clipped.h as usize).min((frame.surface.h as usize).saturating_sub(src_y));
    write_surface_rows(dst, row_pitch, &frame.surface, src_x, src_y, copy_w, copy_h, hdr_active, paper_white_nits);
}

fn overlay_rtv() -> RtvDesc {
    RtvDesc {
        format: DxgiFormat::R8G8B8A8_UNORM,
        dimension: RTV_DIMENSION_TEXTURE2D,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        plane_slice: 0,
    }
}

fn tex_barrier(image: ImageId, sync: [u32; 2], access: [u32; 2], layout: [u32; 2]) -> TextureBarrier {
    TextureBarrier { sync, access, layout, image, sub: crate::barriers::WHOLE, discard: false }
}

enum GuardMode<'a> {
    Normal,
    ForFg(Option<&'a OverlayImageHandle>),
}

/// Records overlay compositing onto `back` (which enters and exits `COPY_DEST`), returning upload guards only on upload frames.
pub(super) fn record(
    cmd: CmdListHandle,
    back: ImageId,
    format: DxgiFormat,
    width: u32,
    height: u32,
    hdr10: bool,
) -> Option<Vec<OwnedBuffer>> {
    let backend = crate::backend::backend()?;
    record_with_slots(
        backend,
        &STATE,
        &ACTIVE_PRESENTS,
        &PENDING_RETIRE,
        cmd,
        back,
        format,
        width,
        height,
        hdr10,
        crate::hdr::paper_white(),
        GuardMode::Normal,
    )
    .bufs
}

/// Records overlay compositing for frame-generation presents, returning staging guards, optional new image handle, and generations.
pub(super) fn record_for_fg(
    cmd: CmdListHandle,
    back: ImageId,
    format: DxgiFormat,
    width: u32,
    height: u32,
    hdr10: bool,
    held_image: Option<&OverlayImageHandle>,
) -> FgRecord {
    let Some(backend) = crate::backend::backend() else {
        return FgRecord::default();
    };
    record_with_slots(
        backend,
        &STATE,
        &ACTIVE_PRESENTS,
        &PENDING_RETIRE,
        cmd,
        back,
        format,
        width,
        height,
        hdr10,
        crate::hdr::paper_white(),
        GuardMode::ForFg(held_image),
    )
}

/// Integration-test hook exercising production `compose::record` for steady-state allocation verification.
#[doc(hidden)]
pub fn record_steady(cmd: CmdListHandle, back: ImageId, format: DxgiFormat, width: u32, height: u32) -> bool {
    record(cmd, back, format, width, height, crate::hdr::hdr_active()).is_some()
}

/// Integration-test hook exercising production `compose::record_for_fg` for steady-state allocation verification.
#[doc(hidden)]
pub fn record_steady_for_fg(
    cmd: CmdListHandle,
    back: ImageId,
    format: DxgiFormat,
    width: u32,
    height: u32,
    held: &mut Option<OverlayImageHandle>,
) -> (bool, bool) {
    let rec = record_for_fg(cmd, back, format, width, height, crate::hdr::hdr_active(), held.as_ref());
    let _ = commit_fg_cache(rec.pending_cache);
    let replaced = rec.image.is_some();
    if let Some(img) = rec.image {
        *held = Some(img);
    }
    (rec.bufs.is_some(), replaced)
}

#[allow(clippy::too_many_arguments)]
fn record_with_slots(
    backend: &dyn HostBackend,
    state_mutex: &Mutex<ComposeState>,
    active_mutex: &Mutex<ActivePresents>,
    pending_flag: &AtomicBool,
    cmd: CmdListHandle,
    back: ImageId,
    format: DxgiFormat,
    width: u32,
    height: u32,
    hdr_active: bool,
    paper_white: f32,
    guard_mode: GuardMode<'_>,
) -> FgRecord {
    if width == 0 || height == 0 {
        return FgRecord::default();
    }
    let output = OutputKey { width, height, squeeze: super::squeeze_of(width, height) };
    surface::set_output(output);
    let mut frames: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
    let mut missed = [false; LAYER_COUNT];
    let mut any_missed = false;
    {
        let mut state = state_mutex.lock().unwrap_or_else(|e| e.into_inner());
        if !super::shown() {
            return FgRecord::default();
        }
        let snaps = snapshot_slots();
        for i in 0..LAYER_COUNT {
            match &snaps[i] {
                SlotSnap::Empty => {
                    state.layers[i].panel_cache = None;
                }
                SlotSnap::Surface(num, f) => {
                    state.layers[i].panel_cache = None;
                    frames[i] = Some((*num, Arc::clone(f)));
                }
                SlotSnap::Deferred(num) => {
                    if let Some((c_num, c_out, cached)) = &state.layers[i].panel_cache
                        && *c_num == *num
                        && *c_out == output
                    {
                        frames[i] = Some((*num, Arc::clone(cached)));
                    } else {
                        missed[i] = true;
                        any_missed = true;
                    }
                }
            }
        }
        if !any_missed {
            return record_frames_locked(
                backend,
                state,
                active_mutex,
                pending_flag,
                cmd,
                back,
                format,
                output,
                hdr_active,
                paper_white,
                &frames,
                guard_mode,
                |guard| crate::frame::retire(guard),
            );
        }
    }
    // Slow path: rasterize changed classic/top panels outside all locks before re-locking and re-snapshotting.
    let mut built: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
    for i in 0..LAYER_COUNT {
        if missed[i] {
            built[i] = rasterize_deferred(LAYERS[i], output);
        }
    }
    let mut state = state_mutex.lock().unwrap_or_else(|e| e.into_inner());
    if !super::shown() {
        return FgRecord::default();
    }
    let snaps = snapshot_slots();
    frames = [None, None, None, None, None];
    for i in 0..LAYER_COUNT {
        match &snaps[i] {
            SlotSnap::Empty => {
                state.layers[i].panel_cache = None;
            }
            SlotSnap::Surface(num, f) => {
                state.layers[i].panel_cache = None;
                frames[i] = Some((*num, Arc::clone(f)));
            }
            SlotSnap::Deferred(num) => {
                if let Some((b_num, f)) = &built[i]
                    && *b_num == *num
                {
                    state.layers[i].panel_cache = Some((*b_num, output, Arc::clone(f)));
                    frames[i] = Some((*b_num, Arc::clone(f)));
                } else if let Some((c_num, c_out, cached)) = &state.layers[i].panel_cache
                    && *c_num == *num
                    && *c_out == output
                {
                    frames[i] = Some((*num, Arc::clone(cached)));
                }
            }
        }
    }
    record_frames_locked(
        backend,
        state,
        active_mutex,
        pending_flag,
        cmd,
        back,
        format,
        output,
        hdr_active,
        paper_white,
        &frames,
        guard_mode,
        |guard| crate::frame::retire(guard),
    )
}

#[allow(clippy::too_many_arguments)]
fn record_frames_locked<R>(
    backend: &dyn HostBackend,
    mut state: std::sync::MutexGuard<'_, ComposeState>,
    active_mutex: &Mutex<ActivePresents>,
    pending_flag: &AtomicBool,
    cmd: CmdListHandle,
    back: ImageId,
    format: DxgiFormat,
    output: OutputKey,
    hdr_active: bool,
    paper_white: f32,
    frames: &[Option<(u64, Arc<Frame>)>; LAYER_COUNT],
    guard_mode: GuardMode<'_>,
    retire: R,
) -> FgRecord
where
    R: FnOnce(Arc<ImageGuard>),
{
    let paper_white_bits = paper_white.to_bits();
    let new_key = ComposeKey { output, format, hdr_active, paper_white_bits };
    let views: [LayerView; LAYER_COUNT] = std::array::from_fn(|i| match &frames[i] {
        Some((num, frame)) => LayerView {
            shown: true,
            generation: *num,
            output: frame.output,
            rect: Some(frame.rect()),
        },
        None => LayerView::default(),
    });
    let (fp, clipped, surface_changed) = compute_plan(&state, output, format, hdr_active, paper_white_bits, &views);
    for (i, &layer) in LAYERS.iter().enumerate() {
        if views[i].shown && views[i].output != output {
            let tag = Some((output, views[i].generation));
            if state.last_repaint_requested[i] != tag {
                state.last_repaint_requested[i] = tag;
                super::request_repaint(layer);
            }
        } else {
            state.last_repaint_requested[i] = None;
            if (fp.repaint_mask & (1u8 << i)) != 0 {
                super::request_repaint(layer);
            }
        }
    }
    let mut immediate_retire: Option<Arc<ImageGuard>> = None;
    if fp.retire_image
        && let Some(old) = state.image.take()
    {
        let active = lock_active(active_mutex);
        let retire_after_seq = active.latest_seq();
        if retire_after_seq < active.min_seq() {
            immediate_retire = Some(old);
        } else {
            state.pending_retire.push(DeferredImage { guard: old, retire_after_seq });
            pending_flag.store(true, Ordering::Release);
        }
    }
    if !fp.blend {
        if surface_changed {
            state.key = Some(new_key);
        }
        if fp.retire_image || surface_changed {
            state.has_image = false;
            state.reset_layers();
        }
        let displayed_gens = [0u64; LAYER_COUNT];
        let read_seq = state.last_committed_seq;
        if matches!(guard_mode, GuardMode::Normal) {
            set_thread_recorded(displayed_gens, read_seq, None);
        }
        drop(state);
        if let Some(old) = immediate_retire {
            retire(old);
        }
        return FgRecord {
            bufs: None,
            image: None,
            displayed_gens: Some(displayed_gens),
            recorded_seq: read_seq,
            pending_cache: None,
        };
    }
    if fp.create_image || state.image.is_none() {
        let Some(id) = create_overlay_image(backend, output.width, output.height) else {
            state.key = Some(new_key);
            state.reset_image_state();
            let displayed_gens = [0u64; LAYER_COUNT];
            let read_seq = state.last_committed_seq;
            if matches!(guard_mode, GuardMode::Normal) {
                set_thread_recorded(displayed_gens, read_seq, None);
            }
            drop(state);
            if let Some(old) = immediate_retire {
                retire(old);
            }
            return FgRecord {
                bufs: None,
                image: None,
                displayed_gens: Some(displayed_gens),
                recorded_seq: read_seq,
                pending_cache: None,
            };
        };
        state.image = Some(Arc::new(ImageGuard(id)));
        state.has_image = true;
        state.needs_full_clear = true;
    }
    register_active_present_if_guarded(active_mutex);
    let defer_commit = matches!(guard_mode, GuardMode::ForFg(_)) || thread_in_guard();
    if !defer_commit || surface_changed || state.key.is_none() {
        state.key = Some(new_key);
    }
    if surface_changed {
        state.reset_layers();
    }
    if !defer_commit && fp.clear_full {
        state.needs_full_clear = false;
        state.reset_layers();
    }
    let overlay_img = state.image.as_ref().expect("overlay image present").0;
    let mut cur_sync = BarrierSync::ALL.0;
    let mut cur_access = BarrierAccess::COMMON.0;
    let mut cur_layout = BarrierLayout::COMMON.0;
    if fp.clear_full || fp.clear_count > 0 {
        let to_rt = [tex_barrier(
            overlay_img,
            [cur_sync, BarrierSync::RENDER_TARGET.0],
            [cur_access, BarrierAccess::RENDER_TARGET.0],
            [cur_layout, BarrierLayout::RENDER_TARGET.0],
        )];
        backend.cmd_barrier(cmd, &[], &to_rt, &[]);
        let rtv = overlay_rtv();
        if fp.clear_full {
            backend.cmd_clear_rtv(cmd, overlay_img, &rtv, [0.0; 4], &[]);
        } else {
            let mut rects = [Rect::default(); LAYER_COUNT];
            for (dst, src) in rects[..fp.clear_count].iter_mut().zip(&fp.clear_rects[..fp.clear_count]) {
                let r = src.expect("clear rect populated");
                *dst = Rect { left: r.x, top: r.y, right: r.right(), bottom: r.bottom() };
            }
            backend.cmd_clear_rtv(cmd, overlay_img, &rtv, [0.0; 4], &rects[..fp.clear_count]);
        }
        cur_sync = BarrierSync::RENDER_TARGET.0;
        cur_access = BarrierAccess::RENDER_TARGET.0;
        cur_layout = BarrierLayout::RENDER_TARGET.0;
    }
    let mut held: Option<Vec<OwnedBuffer>> = None;
    let mut upload_ok = [false; LAYER_COUNT];
    let mut drop_after_lock: [Option<OwnedBuffer>; LAYER_COUNT] = [None, None, None, None, None];
    if fp.upload_count > 0 {
        let to_copy = [tex_barrier(
            overlay_img,
            [cur_sync, BarrierSync::COPY.0],
            [cur_access, BarrierAccess::COPY_DEST.0],
            [cur_layout, BarrierLayout::COPY_DEST.0],
        )];
        backend.cmd_barrier(cmd, &[], &to_copy, &[]);
        let mut bufs = Vec::with_capacity(fp.upload_count);
        for (u_idx, up_opt) in fp.uploads[..fp.upload_count].iter().enumerate() {
            let Some(up) = *up_opt else {
                continue;
            };
            let staging = if up.reuse_staging {
                if let Some(buf) = state.layers[up.layer].staging.slot(up.staging_slot).cloned() {
                    if let Some(ptr) = backend.buffer_mapped_ptr(buf.id()) {
                        state.layers[up.layer].staging.mark_used(up.staging_slot);
                        Some((buf, ptr))
                    } else {
                        drop_after_lock[u_idx] = state.layers[up.layer].staging.evict(up.staging_slot);
                        None
                    }
                } else {
                    None
                }
            } else {
                match backend.create_buffer(MemoryKind::Upload, MemoryPool::Upload, up.byte_size, false, false) {
                    Ok(raw) => {
                        let owned = OwnedBuffer::new(raw);
                        if let Some(ptr) = backend.buffer_mapped_ptr(owned.id()) {
                            drop_after_lock[u_idx] =
                                state.layers[up.layer].staging.install(up.staging_slot, owned.clone(), up.byte_size);
                            Some((owned, ptr))
                        } else {
                            drop_after_lock[u_idx] = Some(owned);
                            None
                        }
                    }
                    Err(_) => None,
                }
            };
            let Some((buf, ptr)) = staging else {
                continue;
            };
            if let Some(single) = up.single_layer {
                let Some((_, frame)) = &frames[single] else {
                    continue;
                };
                write_clipped_rows(ptr, up.row_pitch, frame, up.rect, hdr_active, paper_white);
            } else {
                state.scratch.reset(up.rect.w, up.rect.h);
                for &layer in &Z_ORDER {
                    let idx = layer as usize;
                    if (up.layer_mask & (1u8 << idx)) != 0
                        && let Some((_, frame)) = &frames[idx]
                    {
                        composite_frame_onto(&mut state.scratch, up.rect, frame);
                    }
                }
                write_surface_rows(
                    ptr,
                    up.row_pitch,
                    &state.scratch,
                    0,
                    0,
                    up.rect.w as usize,
                    up.rect.h as usize,
                    hdr_active,
                    paper_white,
                );
            }
            let footprint = PlacedSubresourceFootprint {
                offset: 0,
                footprint: SubresourceFootprint {
                    format: DxgiFormat::R8G8B8A8_UNORM,
                    width: up.rect.w,
                    height: up.rect.h,
                    depth: 1,
                    row_pitch: up.row_pitch,
                },
            };
            backend.cmd_copy_texture_region(
                cmd,
                &TextureCopyLocation::SubresourceIndex { image: overlay_img, subresource: 0 },
                [up.rect.x as u32, up.rect.y as u32, 0],
                &TextureCopyLocation::PlacedFootprint { buffer: buf.id(), footprint },
                None,
            );
            bufs.push(buf);
            upload_ok[u_idx] = true;
        }
        if !bufs.is_empty() {
            held = Some(bufs);
        }
        cur_sync = BarrierSync::COPY.0;
        cur_access = BarrierAccess::COPY_DEST.0;
        cur_layout = BarrierLayout::COPY_DEST.0;
    }
    let mut next_layers: [PendingLayerCommit; LAYER_COUNT] = std::array::from_fn(|i| {
        if surface_changed || fp.clear_full {
            PendingLayerCommit { generation: 0, displayed_gen: 0, rect: None }
        } else {
            PendingLayerCommit {
                generation: state.layers[i].generation,
                displayed_gen: state.layers[i].displayed_gen,
                rect: state.layers[i].rect,
            }
        }
    });
    for (u_idx, up_opt) in fp.uploads[..fp.upload_count].iter().enumerate() {
        let Some(up) = *up_opt else {
            continue;
        };
        for (i, lr) in clipped.iter().enumerate() {
            if (up.layer_mask & (1u8 << i)) == 0 {
                continue;
            }
            if upload_ok[u_idx] {
                next_layers[i].generation = views[i].generation;
                next_layers[i].displayed_gen = frames[i].as_ref().map_or(0, |(_, f)| f.generation);
                next_layers[i].rect = *lr;
            } else if next_layers[i].generation == views[i].generation {
                // Keep previous committed rect intact for future clears while forcing a retry on next frame.
                next_layers[i].generation = 0;
            }
        }
    }
    for (i, lr) in clipped.iter().enumerate() {
        if lr.is_none()
            && let Some(old) = next_layers[i].rect
        {
            let cleared_by_rt =
                fp.clear_full || fp.clear_rects[..fp.clear_count].iter().flatten().any(|&c| rect_contains(c, old));
            let overwritten_by_ok = (0..fp.upload_count)
                .any(|u| upload_ok[u] && fp.uploads[u].is_some_and(|up| rect_contains(up.rect, old)));
            if cleared_by_rt || overwritten_by_ok {
                next_layers[i].generation = 0;
                next_layers[i].displayed_gen = 0;
                next_layers[i].rect = None;
            }
        }
    }
    if !defer_commit {
        for (dst, src) in state.layers.iter_mut().zip(&next_layers) {
            dst.generation = src.generation;
            dst.displayed_gen = src.displayed_gen;
            dst.rect = src.rect;
        }
    }
    let pre_blend = [
        tex_barrier(
            back,
            [BarrierSync::COPY.0, BarrierSync::RENDER_TARGET.0],
            [BarrierAccess::COPY_DEST.0, BarrierAccess::RENDER_TARGET.0],
            [BarrierLayout::COPY_DEST.0, BarrierLayout::RENDER_TARGET.0],
        ),
        tex_barrier(
            overlay_img,
            [cur_sync, BarrierSync::PIXEL_SHADING.0],
            [cur_access, BarrierAccess::SHADER_RESOURCE.0],
            [cur_layout, BarrierLayout::SHADER_RESOURCE.0],
        ),
    ];
    backend.cmd_barrier(cmd, &[], &pre_blend, &[]);
    backend.cmd_present_plane(
        cmd,
        back,
        [output.width, output.height],
        format,
        overlay_img,
        DxgiFormat::R8G8B8A8_UNORM,
        true,
        1.0,
        paper_white,
        0,
    );
    let post_blend = [
        tex_barrier(
            back,
            [BarrierSync::RENDER_TARGET.0, BarrierSync::COPY.0],
            [BarrierAccess::RENDER_TARGET.0, BarrierAccess::COPY_DEST.0],
            [BarrierLayout::RENDER_TARGET.0, BarrierLayout::COPY_DEST.0],
        ),
        tex_barrier(
            overlay_img,
            [BarrierSync::PIXEL_SHADING.0, BarrierSync::ALL.0],
            [BarrierAccess::SHADER_RESOURCE.0, BarrierAccess::COMMON.0],
            [BarrierLayout::SHADER_RESOURCE.0, BarrierLayout::COMMON.0],
        ),
    ];
    backend.cmd_barrier(cmd, &[], &post_blend, &[]);
    let wrote_image = fp.clear_full || fp.clear_count > 0 || upload_ok.iter().any(|&ok| ok);
    let (recorded_seq, pending_cache) = if defer_commit && wrote_image {
        let seq = RECORD_SEQ.fetch_add(1, Ordering::AcqRel);
        (seq, Some(PendingCacheCommit { image_id: overlay_img, key: new_key, record_seq: seq, layers: next_layers }))
    } else {
        (state.last_committed_seq, None)
    };
    let displayed_gens: [u64; LAYER_COUNT] = std::array::from_fn(|i| {
        if next_layers[i].rect.is_some() { next_layers[i].displayed_gen } else { 0 }
    });
    if matches!(guard_mode, GuardMode::Normal) {
        set_thread_recorded(displayed_gens, recorded_seq, pending_cache);
    }
    let img_guard = match guard_mode {
        GuardMode::Normal => None,
        GuardMode::ForFg(held) => state.image.as_ref().and_then(|img| {
            if held.is_some_and(|h| Arc::ptr_eq(&h.0, img)) {
                None
            } else {
                Some(OverlayImageHandle(Arc::clone(img)))
            }
        }),
    };
    drop(state);
    drop(drop_after_lock);
    if let Some(old) = immediate_retire {
        retire(old);
    }
    FgRecord { bufs: held, image: img_guard, displayed_gens: Some(displayed_gens), recorded_seq, pending_cache }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};

    use crate::overlay::ui::surface::Surface;
    use vesuvite_gpu_abi::{
        AccelStructCopyMode, AccelStructHandle, AccelStructInputs, AccelStructLevel, AccelStructPrebuildInfo,
        BackendError, BackendResult, BarrierLayout, Box3d, BufferBarrier, BufferId, CardComparePassDesc,
        CardFetchPassDesc, CbvDesc, ClearValue, CmdListHandle, CmdSigHandle, ComputePipelineDesc, CountPiece,
        CountSum, DescHeapHandle, DescHeapInfo, DescHeapKind, DeviceCapabilities, DsvDesc, DxgiFormat, FenceHandle,
        FrameGenCaps, FrameGenCreateDesc, FrameGenEvalDesc, FrameGenHandle, GlobalBarrier, GraphicsPipelineDesc,
        HeapId, HostBackend, ImageId, IndexBufferView, IndirectClampParams, IndirectKind, LatencyMarkerKind,
        LegacyBarrier, MemoryKind, MemoryPool, PipelineId, PlacedSubresourceFootprint, PresentStatus, QueryKind,
        QueryPoolHandle, QueryRefusals, QueueKind, Rect, ResourceDesc, RtInstancesPassDesc, RtPostbuildInfoKind,
        RtTrianglesPassDesc, RtvDesc, SamplerDesc, SparseBindOp, StreamedAllocInfo, StreamedStats, SwapchainHandle,
        TextureBarrier, TextureCopyLocation, UpscalerCaps, UpscalerCreateDesc, UpscalerEvalDesc, UpscalerHandle,
        VertexBufferView, VideoMemoryInfo, Viewport,
    };

    use super::*;
    use crate::overlay::{Band, Panel, Row, Span, Tone, displayed_generation, take_repaint};

    const OUT_1080: OutputKey = OutputKey { width: 1920, height: 1080, squeeze: (4096, 4096) };
    const OUT_1440: OutputKey = OutputKey { width: 2560, height: 1440, squeeze: (4096, 4096) };
    const FMT_RGBA: DxgiFormat = DxgiFormat::R8G8B8A8_UNORM;
    const FMT_HDR: DxgiFormat = DxgiFormat::R16G16B16A16_FLOAT;

    fn view(generation: u64, out: OutputKey, rect: IRect) -> LayerView {
        LayerView { shown: true, generation, output: out, rect: Some(rect) }
    }

    #[test]
    fn client_to_output_scales_stretched_window_and_rejects_zero() {
        let out = OutputKey { width: 1920, height: 1080, squeeze: (3072, 4096) };
        assert_eq!(map_client_to_output(1280.0, 720.0, [2560, 1440], out), Some((960.0, 540.0)));
        assert_eq!(map_client_to_output(10.0, 10.0, [0, 1080], out), None);
        assert_eq!(
            map_client_to_output(10.0, 10.0, [1920, 1080], OutputKey { width: 0, height: 1080, squeeze: (4096, 4096) }),
            None
        );
    }

    #[test]
    fn plan_covers_show_steady_move_hide_and_output_change() {
        let mut state = ComposeState::new();
        let r_hud = IRect::new(24, 24, 200, 40);
        let r_badge = IRect::new(1552, 24, 344, 56);

        let mut layers = [LayerView::default(); LAYER_COUNT];
        layers[Layer::Hud as usize] = view(1, OUT_1080, r_hud);
        let p1 = plan(&mut state, OUT_1080, FMT_RGBA, &layers);
        assert!(p1.create_image && p1.clear_full && p1.blend && !p1.retire_image && !p1.request_repaint);
        assert_eq!(p1.clear_count, 0);
        assert_eq!(p1.upload_count, 1);
        assert_eq!(p1.uploads[0].unwrap().layer, Layer::Hud as usize);
        assert_eq!(p1.uploads[0].unwrap().rect, r_hud);

        let p2 = plan(&mut state, OUT_1080, FMT_RGBA, &layers);
        assert!(!p2.create_image && !p2.clear_full && p2.blend && !p2.retire_image);
        assert_eq!(p2.clear_count, 0);
        assert_eq!(p2.upload_count, 0);

        let r_hud_moved = IRect::new(1696, 24, 200, 40);
        layers[Layer::Hud as usize] = view(2, OUT_1080, r_hud_moved);
        layers[Layer::Badge as usize] = view(3, OUT_1080, r_badge);
        let p3 = plan(&mut state, OUT_1080, FMT_RGBA, &layers);
        assert!(!p3.create_image && !p3.clear_full && p3.blend);
        assert_eq!(p3.clear_count, 1);
        assert_eq!(p3.clear_rects[0], Some(r_hud));
        assert_eq!(p3.upload_count, 1);
        let merged = p3.uploads[0].unwrap();
        assert_eq!(merged.rect, r_badge);
        assert_eq!(merged.layer_mask, (1u8 << Layer::Hud as usize) | (1u8 << Layer::Badge as usize));
        assert_eq!(merged.single_layer, None);

        layers[Layer::Badge as usize] = LayerView::default();
        let p4 = plan(&mut state, OUT_1080, FMT_RGBA, &layers);
        assert!(p4.blend && !p4.retire_image);
        assert_eq!(p4.clear_count, 1);
        assert_eq!(p4.clear_rects[0], Some(r_badge));
        assert_eq!(p4.upload_count, 1);
        assert_eq!(p4.uploads[0].unwrap().layer, Layer::Hud as usize);
        assert_eq!(p4.uploads[0].unwrap().single_layer, Some(Layer::Hud as usize));

        // Output resize retires the image, requests repaints, and skips stale-output frames.
        let p5 = plan(&mut state, OUT_1440, FMT_RGBA, &layers);
        assert!(p5.retire_image && p5.request_repaint && !p5.create_image && !p5.blend);
        assert_eq!(p5.upload_count, 0);

        // Once the producer repaints for OUT_1440, compose creates a fresh image and uploads.
        layers[Layer::Hud as usize] = view(4, OUT_1440, IRect::new(32, 32, 260, 52));
        let p6 = plan(&mut state, OUT_1440, FMT_RGBA, &layers);
        assert!(p6.create_image && p6.clear_full && p6.blend && !p6.retire_image && !p6.request_repaint);
        assert_eq!(p6.upload_count, 1);

        // Format change retires the image and requests repaints while immediately re-uploading valid frames.
        let p7 = plan(&mut state, OUT_1440, FMT_HDR, &layers);
        assert!(p7.retire_image && p7.request_repaint && p7.create_image && p7.clear_full && p7.blend);
        assert_eq!(p7.upload_count, 1);

        // Hiding the last active layer retires the image and skips blending.
        let empty = [LayerView::default(); LAYER_COUNT];
        let p8 = plan(&mut state, OUT_1440, FMT_HDR, &empty);
        assert!(p8.retire_image && !p8.blend && p8.upload_count == 0 && p8.clear_count == 0);
    }

    #[test]
    fn staging_ring_reuses_free_slot_and_skips_held_slot() {
        let mut state = ComposeState::new();
        let rect = IRect::new(0, 0, 64, 32);
        let (_, needed) = staging_bytes(rect.w, rect.h);

        let b0 = OwnedBuffer::new(BufferId::from_parts(10, 1));
        state.layers[Layer::Hud as usize].staging.install(0, b0.clone(), needed);
        let in_flight = b0;

        let mut layers = [LayerView::default(); LAYER_COUNT];
        layers[Layer::Hud as usize] = view(1, OUT_1080, rect);
        let p1 = plan(&mut state, OUT_1080, FMT_RGBA, &layers);
        let u1 = p1.uploads[0].unwrap();
        assert_eq!(u1.staging_slot, 1);
        assert!(!u1.reuse_staging);

        drop(in_flight);
        layers[Layer::Hud as usize] = view(2, OUT_1080, rect);
        let p2 = plan(&mut state, OUT_1080, FMT_RGBA, &layers);
        let u2 = p2.uploads[0].unwrap();
        assert_eq!(u2.staging_slot, 0);
        assert!(u2.reuse_staging);
    }

    #[derive(Debug, Clone, PartialEq)]
    enum Op {
        CreateImage { pool: MemoryPool, w: u64, h: u32, fmt: DxgiFormat, flags: u32, layout: u32, id: ImageId },
        CreateBuffer { kind: MemoryKind, pool: MemoryPool, size: u64, id: BufferId },
        Barrier(Vec<TextureBarrier>),
        ClearRtv { image: ImageId, rgba: [f32; 4], rects: Vec<Rect> },
        CopyRegion { dst: ImageId, dst_xyz: [u32; 3], src_buf: BufferId, footprint: PlacedSubresourceFootprint },
        PresentPlane {
            back: ImageId,
            size: [u32; 2],
            back_fmt: DxgiFormat,
            src: ImageId,
            src_fmt: DxgiFormat,
            blend: bool,
            exposure_mul: f32,
            paper_white: f32,
            flags: u32,
        },
    }

    struct RecordingFakeBackend {
        ops: Mutex<Vec<Op>>,
        next_img: AtomicU32,
        next_buf: AtomicU32,
        buffers: Mutex<HashMap<BufferId, Box<[u8]>>>,
        fail_create_buffer: AtomicBool,
        fail_map_buffer: AtomicBool,
    }

    impl RecordingFakeBackend {
        fn new() -> Self {
            Self {
                ops: Mutex::new(Vec::new()),
                next_img: AtomicU32::new(100),
                next_buf: AtomicU32::new(200),
                buffers: Mutex::new(HashMap::new()),
                fail_create_buffer: AtomicBool::new(false),
                fail_map_buffer: AtomicBool::new(false),
            }
        }

        fn take_ops(&self) -> Vec<Op> {
            std::mem::take(&mut *self.ops.lock().unwrap())
        }

        fn read_buffer(&self, id: BufferId) -> Vec<u8> {
            self.buffers.lock().unwrap().get(&id).map(|b| b.to_vec()).unwrap_or_default()
        }
    }

    impl HostBackend for RecordingFakeBackend {
        fn capabilities(&self) -> DeviceCapabilities { DeviceCapabilities::default() }
        fn format_supports_rt_uav(&self, _: DxgiFormat) -> bool { false }
        fn format_supports_typed_uav_load(&self, _: DxgiFormat) -> bool { false }
        fn video_memory_info(&self) -> Option<VideoMemoryInfo> { None }
        fn device_removed_reason(&self) -> Option<String> { None }
        fn set_buffer_debug_name(&self, _: BufferId, _: &str) {}
        fn set_image_debug_name(&self, _: ImageId, _: &str) {}
        fn set_pipeline_debug_name(&self, _: PipelineId, _: &str) {}
        fn flush_debug_messages(&self) {}
        fn wait_idle(&self) {}
        fn create_heap(&self, _: MemoryKind, _: MemoryPool, _: u64, _: bool) -> BackendResult<HeapId> { Err(BackendError::Unsupported("mock".into())) }
        fn destroy_heap(&self, _: HeapId) {}
        fn create_buffer(&self, kind: MemoryKind, pool: MemoryPool, size: u64, _: bool, _: bool) -> BackendResult<BufferId> {
            if self.fail_create_buffer.load(Ordering::Acquire) {
                return Err(BackendError::Unsupported("injected create_buffer failure".into()));
            }
            let id = BufferId::from_parts(self.next_buf.fetch_add(1, Ordering::Relaxed), 1);
            self.buffers.lock().unwrap().insert(id, vec![0u8; size as usize].into_boxed_slice());
            self.ops.lock().unwrap().push(Op::CreateBuffer { kind, pool, size, id });
            Ok(id)
        }
        fn create_placed_buffer(&self, _: HeapId, _: u64, _: u64, _: bool) -> BackendResult<BufferId> { Err(BackendError::Unsupported("mock".into())) }
        fn create_reserved_buffer(&self, _: u64, _: u32) -> BackendResult<BufferId> { Err(BackendError::Unsupported("mock".into())) }
        fn destroy_buffer(&self, _: BufferId) {}
        fn buffer_gpu_address(&self, _: BufferId) -> u64 { 0 }
        fn buffer_mapped_ptr(&self, buffer: BufferId) -> Option<*mut u8> {
            if self.fail_map_buffer.load(Ordering::Acquire) {
                return None;
            }
            self.buffers.lock().unwrap().get_mut(&buffer).map(|b| b.as_mut_ptr())
        }
        fn buffer_desc(&self, _: BufferId) -> ResourceDesc { ResourceDesc::default() }
        fn queue_bind_sparse(&self, _: QueueKind, _: &[SparseBindOp], _: Option<(FenceHandle, u64)>, _: Option<(FenceHandle, u64)>) -> BackendResult<()> { Ok(()) }
        fn create_image(&self, pool: MemoryPool, desc: &ResourceDesc, initial_layout: u32, _: &[DxgiFormat], _: Option<ClearValue>) -> BackendResult<ImageId> {
            let id = ImageId::from_parts(self.next_img.fetch_add(1, Ordering::Relaxed), 1);
            self.ops.lock().unwrap().push(Op::CreateImage {
                pool,
                w: desc.width,
                h: desc.height,
                fmt: desc.format,
                flags: desc.flags,
                layout: initial_layout,
                id,
            });
            Ok(id)
        }
        fn create_placed_image(&self, _: HeapId, _: u64, _: &ResourceDesc, _: u32, _: &[DxgiFormat], _: Option<ClearValue>) -> BackendResult<ImageId> { Err(BackendError::Unsupported("mock".into())) }
        fn alloc_streamed_image(&self, _: &ResourceDesc, _: u32, _: bool) -> BackendResult<(ImageId, StreamedAllocInfo)> { Err(BackendError::Unsupported("mock".into())) }
        fn streamed_allocator_stats(&self) -> Option<StreamedStats> { None }
        fn destroy_image(&self, _: ImageId) {}
        fn image_desc(&self, _: ImageId) -> ResourceDesc { ResourceDesc::default() }
        fn resource_allocation_info(&self, _: &ResourceDesc) -> (u64, u64) { (0, 0) }
        fn alias_requirements(&self, _: &ResourceDesc, _: &[DxgiFormat]) -> Option<(u64, u64, u32)> { None }
        fn copyable_footprints(&self, _: &ResourceDesc, _: u32, _: u32, _: u64, _: &mut [PlacedSubresourceFootprint]) -> u64 { 0 }
        fn create_descriptor_heap(&self, _: DescHeapKind, _: u32) -> BackendResult<(DescHeapHandle, DescHeapInfo)> { Err(BackendError::Unsupported("mock".into())) }
        fn clear_final_slots(&self, _slots: &[u32]) {}
        fn destroy_descriptor_heap(&self, _: DescHeapHandle) {}
        fn write_cbv(&self, _: DescHeapHandle, _: u32, _: &CbvDesc) {}
        fn write_srv_accel_struct(&self, _: DescHeapHandle, _: u32, _: u64) -> bool { false }
        fn write_null_srv(&self, _: DescHeapHandle, _: u32, _: u32, _: DxgiFormat) {}
        fn write_null_uav(&self, _: DescHeapHandle, _: u32, _: u32, _: DxgiFormat) {}
        fn write_sampler(&self, _: DescHeapHandle, _: u32, _: &SamplerDesc) {}
        fn create_graphics_pipeline(&self, _: &GraphicsPipelineDesc) -> BackendResult<PipelineId> { Err(BackendError::Unsupported("mock".into())) }
        fn create_compute_pipeline(&self, _: &ComputePipelineDesc) -> BackendResult<PipelineId> { Err(BackendError::Unsupported("mock".into())) }
        fn destroy_pipeline(&self, _: PipelineId) {}
        fn pipeline_cache_set_dir(&self, _: &std::path::Path) {}
        fn pipeline_cache_flush(&self) {}
        fn create_command_signature(&self, _: IndirectKind, _: u32) -> BackendResult<CmdSigHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn destroy_command_signature(&self, _: CmdSigHandle) {}
        fn create_cmd_list(&self, _: QueueKind, _: bool) -> BackendResult<CmdListHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn open_cmd_list(&self, _: CmdListHandle) -> BackendResult<()> { Ok(()) }
        fn close_cmd_list(&self, _: CmdListHandle) -> BackendResult<()> { Ok(()) }
        fn destroy_cmd_list(&self, _: CmdListHandle) {}
        fn create_helper_cmd_list(&self, _: QueueKind) -> BackendResult<CmdListHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn open_helper_cmd_list(&self, _: CmdListHandle) -> BackendResult<()> { Ok(()) }
        fn create_fence(&self, _: u64) -> BackendResult<FenceHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn destroy_fence(&self, _: FenceHandle) {}
        fn fence_completed_value(&self, _: FenceHandle) -> u64 { 0 }
        fn fence_wait_cpu(&self, _: FenceHandle, _: u64, _: u64) -> BackendResult<bool> { Ok(true) }
        fn queue_submit(&self, _: QueueKind, _: &[CmdListHandle], _: &[(FenceHandle, u64)], _: &[(FenceHandle, u64)]) -> BackendResult<()> { Ok(()) }
        fn queue_signal(&self, _: QueueKind, _: FenceHandle, _: u64) -> BackendResult<()> { Ok(()) }
        fn queue_wait(&self, _: QueueKind, _: FenceHandle, _: u64) -> BackendResult<()> { Ok(()) }
        fn queue_clock(&self, _: QueueKind) -> Option<(u64, u64)> { None }
        fn submitted_values(&self) -> [u64; 3] { [0; 3] }
        fn completed_values(&self) -> [u64; 3] { [0; 3] }
        fn cmd_barrier(&self, _: CmdListHandle, _: &[GlobalBarrier], textures: &[TextureBarrier], _: &[BufferBarrier]) {
            self.ops.lock().unwrap().push(Op::Barrier(textures.to_vec()));
        }
        fn cmd_legacy_barriers(&self, _: CmdListHandle, _: &[LegacyBarrier]) {}
        fn cmd_set_render_targets(&self, _: CmdListHandle, _: &[(ImageId, RtvDesc)], _: Option<(ImageId, DsvDesc)>) {}
        fn cmd_clear_rtv(&self, _: CmdListHandle, image: ImageId, _: &RtvDesc, rgba: [f32; 4], rects: &[Rect]) {
            self.ops.lock().unwrap().push(Op::ClearRtv { image, rgba, rects: rects.to_vec() });
        }
        fn cmd_clear_dsv(&self, _: CmdListHandle, _: ImageId, _: &DsvDesc, _: u32, _: f32, _: u8, _: &[Rect]) {}
        fn cmd_set_viewports(&self, _: CmdListHandle, _: &[Viewport]) {}
        fn cmd_set_scissors(&self, _: CmdListHandle, _: &[Rect]) {}
        fn cmd_set_blend_factor(&self, _: CmdListHandle, _: [f32; 4]) {}
        fn cmd_set_stencil_ref(&self, _: CmdListHandle, _: u32) {}
        fn cmd_set_depth_bounds(&self, _: CmdListHandle, _: f32, _: f32) {}
        fn cmd_set_primitive_topology(&self, _: CmdListHandle, _: u32) {}
        fn cmd_set_pipeline(&self, _: CmdListHandle, _: PipelineId) {}
        fn cmd_set_descriptor_heaps(&self, _: CmdListHandle, _: Option<DescHeapHandle>, _: Option<DescHeapHandle>) {}
        fn cmd_set_root_constants(&self, _: CmdListHandle, _: bool, _: u32, _: &[u32], _: u32) {}
        fn cmd_set_vertex_buffers(&self, _: CmdListHandle, _: u32, _: &[VertexBufferView]) {}
        fn cmd_set_index_buffer(&self, _: CmdListHandle, _: Option<IndexBufferView>) {}
        fn cmd_draw_instanced(&self, _: CmdListHandle, _: u32, _: u32, _: u32, _: u32) -> bool { true }
        fn cmd_draw_indexed_instanced(&self, _: CmdListHandle, _: u32, _: u32, _: u32, _: i32, _: u32) -> bool { true }
        fn cmd_dispatch(&self, _: CmdListHandle, _: u32, _: u32, _: u32) {}
        fn cmd_dispatch_mesh(&self, _: CmdListHandle, _: u32, _: u32, _: u32) -> bool { true }
        fn cmd_execute_indirect(&self, _: CmdListHandle, _: CmdSigHandle, _: u32, _: BufferId, _: u64, _: Option<(BufferId, u64)>) {}
        fn cmd_copy_buffer_region(&self, _: CmdListHandle, _: BufferId, _: u64, _: BufferId, _: u64, _: u64) {}
        fn cmd_copy_image_whole(&self, _: CmdListHandle, _: ImageId, _: ImageId) {}
        fn cmd_copy_buffer_whole(&self, _: CmdListHandle, _: BufferId, _: BufferId) {}
        fn cmd_copy_texture_region(&self, _: CmdListHandle, dst: &TextureCopyLocation, dst_xyz: [u32; 3], src: &TextureCopyLocation, _: Option<Box3d>) {
            if let (
                TextureCopyLocation::SubresourceIndex { image, .. },
                TextureCopyLocation::PlacedFootprint { buffer, footprint },
            ) = (*dst, *src)
            {
                self.ops.lock().unwrap().push(Op::CopyRegion { dst: image, dst_xyz, src_buf: buffer, footprint });
            }
        }
        fn cmd_resolve_subresource(&self, _: CmdListHandle, _: ImageId, _: u32, _: ImageId, _: u32, _: DxgiFormat) {}
        fn cmd_write_buffer_immediate(&self, _: CmdListHandle, _: BufferId, _: u64, _: u32, _: bool) {}
        fn create_query_pool(&self, _: QueryKind, _: u32) -> BackendResult<QueryPoolHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn destroy_query_pool(&self, _: QueryPoolHandle) {}
        fn cmd_begin_query(&self, _: CmdListHandle, _: QueryPoolHandle, _: QueryKind, _: u32) {}
        fn cmd_end_query(&self, _: CmdListHandle, _: QueryPoolHandle, _: QueryKind, _: u32) {}
        fn cmd_write_timestamp(&self, _: CmdListHandle, _: QueryPoolHandle, _: u32) {}
        fn cmd_resolve_query_data(&self, _: CmdListHandle, _: QueryPoolHandle, _: QueryKind, _: u32, _: u32, _: BufferId, _: u64) {}
        fn cmd_sum_counts(&self, _: CmdListHandle, _: BufferId, _: &[CountSum], _: &[CountPiece]) -> bool { false }
        fn query_refusals(&self) -> QueryRefusals { QueryRefusals::default() }
        fn cmd_begin_event(&self, _: CmdListHandle, _: &str) {}
        fn cmd_end_event(&self, _: CmdListHandle) {}
        fn cmd_set_marker(&self, _: CmdListHandle, _: &str) {}
        fn cmd_clamp_indirect(&self, _: CmdListHandle, _: &IndirectClampParams, _: u64, _: u64, _: u64, _: u64) {}
        fn cmd_card_compare(&self, _: CmdListHandle, _: &CardComparePassDesc) {}
        fn cmd_card_fetch(&self, _: CmdListHandle, _: &CardFetchPassDesc) {}
        fn cmd_draw_depth_plane(&self, _: CmdListHandle, _: ImageId, _: ImageId, _: DxgiFormat, _: bool) {}
        fn cmd_present_plane(
            &self,
            _: CmdListHandle,
            back: ImageId,
            back_size: [u32; 2],
            back_format: DxgiFormat,
            src: ImageId,
            src_format: DxgiFormat,
            blend: bool,
            exposure_mul: f32,
            paper_white: f32,
            flags: u32,
        ) {
            self.ops.lock().unwrap().push(Op::PresentPlane {
                back,
                size: back_size,
                back_fmt: back_format,
                src,
                src_fmt: src_format,
                blend,
                exposure_mul,
                paper_white,
                flags,
            });
        }
        fn cmd_nis_sharpen(&self, _: CmdListHandle, _: ImageId, _: ImageId, _: DxgiFormat, _: &[u32; 28], _: u32, _: u32, _: bool) -> BackendResult<()> { Ok(()) }
        fn cmd_rt_decode_indices(&self, _: CmdListHandle, _: u32, _: bool, _: u32, _: u64, _: u64) {}
        fn cmd_rt_decode_positions(&self, _: CmdListHandle, _: u32, _: u32, _: u64, _: u64, _: u64) {}
        fn cmd_rt_build_instances(&self, _: CmdListHandle, _: &RtInstancesPassDesc) {}
        fn cmd_rt_copy_triangles(&self, _: CmdListHandle, _: &RtTrianglesPassDesc) {}
        fn cmd_rt_copy_pool(&self, _: CmdListHandle, _: u32, _: u32, _: u32, _: u64) {}
        fn rt_prebuild_info(&self, _: &AccelStructInputs, _: u32) -> BackendResult<AccelStructPrebuildInfo> { Err(BackendError::Unsupported("mock".into())) }
        fn create_accel_struct(&self, _: AccelStructLevel, _: BufferId, _: u64, _: u64) -> BackendResult<AccelStructHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn destroy_accel_struct(&self, _: AccelStructHandle) {}
        fn accel_struct_gpu_address(&self, _: AccelStructHandle) -> u64 { 0 }
        fn cmd_build_accel_struct(&self, _: CmdListHandle, _: AccelStructHandle, _: Option<AccelStructHandle>, _: &AccelStructInputs, _: u32, _: u64, _: Option<(BufferId, u64)>) {}
        fn cmd_copy_accel_struct(&self, _: CmdListHandle, _: AccelStructHandle, _: AccelStructHandle, _: AccelStructCopyMode) {}
        fn cmd_emit_accel_struct_postbuild_info(&self, _: CmdListHandle, _: AccelStructHandle, _: RtPostbuildInfoKind, _: BufferId, _: u64) {}
        fn cmd_write_accel_struct_compacted_sizes(&self, _: CmdListHandle, _: &[AccelStructHandle], _: BufferId, _: u64) {}
        fn hdr_display_info(&self) -> Option<[f32; 3]> { None }
        fn create_swapchain(&self, _: u32, _: u32, _: DxgiFormat, _: bool) -> BackendResult<SwapchainHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn resize_swapchain(&self, _: SwapchainHandle, _: u32, _: u32, _: DxgiFormat, _: bool) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
        fn destroy_swapchain(&self, _: SwapchainHandle) {}
        fn swapchain_acquire_next(&self, _: SwapchainHandle) -> BackendResult<(u32, ImageId)> { Err(BackendError::Unsupported("mock".into())) }
        fn swapchain_bind_writer(&self, _: SwapchainHandle, _: u32, _: CmdListHandle) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
        fn swapchain_present(&self, _: SwapchainHandle, _: u32, _: bool, _: u64) -> BackendResult<PresentStatus> { Err(BackendError::Unsupported("mock".into())) }
        fn swapchain_client_size(&self, _: SwapchainHandle) -> Option<[u32; 2]> { None }
        fn swapchain_dpi(&self, _: SwapchainHandle) -> Option<(u32, u32)> { None }
        fn swapchain_toggle_fullscreen(&self, _: SwapchainHandle) {}
        fn upscaler_prepare(&self) -> UpscalerCaps { UpscalerCaps::default() }
        fn upscaler_create(&self, _: CmdListHandle, _: &UpscalerCreateDesc) -> BackendResult<UpscalerHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn upscaler_evaluate(&self, _: CmdListHandle, _: UpscalerHandle, _: &UpscalerEvalDesc) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
        fn upscaler_destroy(&self, _: UpscalerHandle) {}
        fn framegen_caps(&self) -> FrameGenCaps { FrameGenCaps::default() }
        fn framegen_create(&self, _: CmdListHandle, _: &FrameGenCreateDesc) -> BackendResult<FrameGenHandle> { Err(BackendError::Unsupported("mock".into())) }
        fn framegen_evaluate(&self, _: CmdListHandle, _: FrameGenHandle, _: &FrameGenEvalDesc) -> BackendResult<()> { Err(BackendError::Unsupported("mock".into())) }
        fn framegen_destroy(&self, _: FrameGenHandle) {}
        fn reflex_set_sleep_mode(&self, _: Option<SwapchainHandle>, _: bool, _: bool, _: u32) -> bool { false }
        fn reflex_sleep(&self, _: Option<SwapchainHandle>, _: u64) -> bool { false }
        fn reflex_set_marker(&self, _: Option<SwapchainHandle>, _: u64, _: LatencyMarkerKind) -> bool { false }
    }

    fn verify_layout_chain(ops: &[Op], target: ImageId, expected_start: u32, expected_end: u32) {
        let mut cur = expected_start;
        for op in ops {
            if let Op::Barrier(barriers) = op {
                for b in barriers {
                    if b.image == target {
                        assert_eq!(b.layout[0], cur, "broken barrier chain on {target:?}");
                        cur = b.layout[1];
                    }
                }
            }
        }
        assert_eq!(cur, expected_end, "final layout mismatch on {target:?}");
    }

    fn solid_frame(output: OutputKey, at: (i32, i32), w: u32, h: u32, px: [u8; 4], generation: u64) -> Arc<Frame> {
        let mut surface = Surface::new(w, h);
        surface.px.fill(px);
        Arc::new(Frame { output, at, surface, generation })
    }

    struct TestPresentGuard<'a> {
        prev: ThreadPresent,
        state: &'a Mutex<ComposeState>,
        active: &'a Mutex<ActivePresents>,
        pending: &'a AtomicBool,
        retired: &'a Mutex<Vec<Arc<ImageGuard>>>,
    }

    impl Drop for TestPresentGuard<'_> {
        fn drop(&mut self) {
            let finished = THREAD_PRESENT.with(|cell| cell.replace(self.prev));
            if finished.seq != 0 {
                self.active.lock().unwrap().leave(finished.seq);
                drain_ready_retirements_in(self.state, self.active, self.pending, |g| {
                    self.retired.lock().unwrap().push(g);
                });
            }
        }
    }

    fn enter_test_present<'a>(
        state: &'a Mutex<ComposeState>,
        active: &'a Mutex<ActivePresents>,
        pending: &'a AtomicBool,
        retired: &'a Mutex<Vec<Arc<ImageGuard>>>,
    ) -> TestPresentGuard<'a> {
        let prev = THREAD_PRESENT.with(|cell| {
            cell.replace(ThreadPresent { in_guard: true, seq: 0, recorded_seq: 0, recorded_gens: None, pending_cache: None })
        });
        TestPresentGuard { prev, state, active, pending, retired }
    }

    #[test]
    fn record_emits_blend_preserves_copy_dest_and_clips_upload() {
        let _lock = crate::overlay::perf::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let backend = RecordingFakeBackend::new();
        let state = Mutex::new(ComposeState::new());
        let active = Mutex::new(ActivePresents::new());
        let pending = AtomicBool::new(false);
        let retired: Mutex<Vec<Arc<ImageGuard>>> = Mutex::new(Vec::new());
        let cmd = CmdListHandle::from_parts(1, 1);
        let back = ImageId::from_parts(1, 1);

        // Surface anchored at (-2, 1) with size 4x2 so clipping produces a 2x2 copy at (0, 1).
        let mut surf = Surface::new(4, 2);
        surf.px[2] = [10, 20, 30, 255];
        surf.px[3] = [40, 50, 60, 255];
        surf.px[6] = [70, 80, 90, 255];
        surf.px[7] = [100, 110, 120, 255];
        let frame = Arc::new(Frame { output: OUT_1080, at: (-2, 1), surface: surf, generation: 1 });
        let mut frames: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        frames[Layer::Hud as usize] = Some((1, frame));

        let rec1 = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames,
            GuardMode::Normal,
            |g| retired.lock().unwrap().push(g),
        );
        let held = rec1.bufs.expect("upload frame returns held staging buffers");
        assert_eq!(held.len(), 1);
        let ops = backend.take_ops();
        let overlay_img = match ops[0] {
            Op::CreateImage { pool, w, h, fmt, flags, layout, id } => {
                assert_eq!(pool, MemoryPool::Diagnostics);
                assert_eq!((w, h), (1920, 1080));
                assert_eq!(fmt, DxgiFormat::R8G8B8A8_UNORM);
                assert_eq!(flags, RESOURCE_FLAG_ALLOW_RENDER_TARGET);
                assert_eq!(layout, BarrierLayout::COMMON.0);
                id
            }
            ref other => panic!("expected CreateImage first, got {other:?}"),
        };
        assert!(ops.iter().any(|o| matches!(o, Op::ClearRtv { image, rgba, rects } if *image == overlay_img && *rgba == [0.0; 4] && rects.is_empty())));
        let copy = ops.iter().find_map(|o| match o {
            Op::CopyRegion { dst, dst_xyz, src_buf, footprint } => Some((*dst, *dst_xyz, *src_buf, *footprint)),
            _ => None,
        }).expect("copy recorded");
        assert_eq!(copy.0, overlay_img);
        assert_eq!(copy.1, [0, 1, 0]);
        assert_eq!((copy.3.footprint.width, copy.3.footprint.height, copy.3.footprint.row_pitch), (2, 2, 256));
        let bytes = backend.read_buffer(copy.2);
        assert_eq!(&bytes[0..8], &[10, 20, 30, 255, 40, 50, 60, 255]);
        assert_eq!(&bytes[256..264], &[70, 80, 90, 255, 100, 110, 120, 255]);
        assert!(ops.iter().any(|o| matches!(
            o,
            Op::PresentPlane { back: b, size: [1920, 1080], back_fmt, src, src_fmt, blend: true, exposure_mul, flags: 0, .. }
            if *b == back && *back_fmt == FMT_RGBA && *src == overlay_img && *src_fmt == DxgiFormat::R8G8B8A8_UNORM && (*exposure_mul - 1.0).abs() < 1e-6
        )));
        verify_layout_chain(&ops, back, BarrierLayout::COPY_DEST.0, BarrierLayout::COPY_DEST.0);
        verify_layout_chain(&ops, overlay_img, BarrierLayout::COMMON.0, BarrierLayout::COMMON.0);

        // Steady frame inside an active present lazily registers before referencing the overlay image.
        let p_steady = enter_test_present(&state, &active, &pending, &retired);
        let steady = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames,
            GuardMode::Normal,
            |g| retired.lock().unwrap().push(g),
        );
        assert!(steady.bufs.is_none());
        let ops2 = backend.take_ops();
        assert!(!ops2.iter().any(|o| matches!(o, Op::CreateImage { .. } | Op::CreateBuffer { .. } | Op::ClearRtv { .. } | Op::CopyRegion { .. })));
        assert!(ops2.iter().any(|o| matches!(o, Op::PresentPlane { blend: true, flags: 0, .. })));
        verify_layout_chain(&ops2, back, BarrierLayout::COPY_DEST.0, BarrierLayout::COPY_DEST.0);
        verify_layout_chain(&ops2, overlay_img, BarrierLayout::COMMON.0, BarrierLayout::COMMON.0);

        // Output change during an active present defers image retirement until that present guard drops.
        let resized = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1440,
            false,
            150.0,
            &frames,
            GuardMode::Normal,
            |g| retired.lock().unwrap().push(g),
        );
        assert!(resized.bufs.is_none());
        assert!(retired.lock().unwrap().is_empty(), "image must stay queued while active present holds guard");
        assert!(pending.load(Ordering::Acquire));
        drop(p_steady);
        assert_eq!(retired.lock().unwrap().iter().map(|g| g.0).collect::<Vec<_>>(), vec![overlay_img]);
        assert!(!pending.load(Ordering::Acquire));
        assert!(take_repaint(Layer::Hud));
        let ops3 = backend.take_ops();
        assert!(ops3.is_empty());
        verify_layout_chain(&ops3, back, BarrierLayout::COPY_DEST.0, BarrierLayout::COPY_DEST.0);
        drop(held);
    }

    #[test]
    fn overlapping_presents_defer_image_retirement_until_all_older_presents_exit() {
        let _lock = crate::overlay::perf::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let backend = RecordingFakeBackend::new();
        let state = Mutex::new(ComposeState::new());
        let active = Mutex::new(ActivePresents::new());
        let pending = AtomicBool::new(false);
        let retired: Mutex<Vec<Arc<ImageGuard>>> = Mutex::new(Vec::new());
        let cmd = CmdListHandle::from_parts(1, 1);
        let back = ImageId::from_parts(1, 1);

        let mut frames: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        frames[Layer::Hud as usize] = Some((1, solid_frame(OUT_1080, (16, 16), 8, 8, [200, 100, 50, 255], 1)));

        // Present #1 enters lazily, records image A (registering under STATE), and pauses before submitting.
        let p1 = enter_test_present(&state, &active, &pending, &retired);
        assert_eq!(active.lock().unwrap().min_seq(), u64::MAX, "enter_present must stay lazy before overlay recording");
        let rec1 = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames,
            GuardMode::ForFg(None),
            |g| retired.lock().unwrap().push(g),
        );
        assert!(rec1.bufs.is_some());
        if let Some(commit) = rec1.pending_cache {
            let _ = commit_cache_in(&state, commit, None);
        }
        let fg_guard = rec1.image.expect("initial FG record returns OverlayImageHandle");
        let img_a = fg_guard.0.0;
        assert_ne!(active.lock().unwrap().min_seq(), u64::MAX, "recording inside present guard must lazily register seq");

        // Steady FG record with the same held_image returns None (zero Arc clone / zero Box).
        let rec_steady = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames,
            GuardMode::ForFg(Some(&fg_guard)),
            |g| retired.lock().unwrap().push(g),
        );
        assert!(rec_steady.bufs.is_none());
        assert!(rec_steady.image.is_none(), "steady FG call with matching held_image must return None");

        // Present #2 overlaps Present #1, triggers resize/hide, and exits while Present #1 is still in flight.
        let p2 = enter_test_present(&state, &active, &pending, &retired);
        all_hidden_in(&state, &active, &pending, || false, |g| retired.lock().unwrap().push(g));
        assert!(state.lock().unwrap().image.is_none(), "all_hidden removes image from state immediately");
        assert!(pending.load(Ordering::Acquire));
        drop(p2);
        assert!(retired.lock().unwrap().is_empty(), "Present #2 exit must NOT retire image A while Present #1 is active");
        assert!(pending.load(Ordering::Acquire));

        // Present #3 starts on another thread after image A was removed; Present #1 exit retires image A without waiting for Present #3.
        let (p3_ready_tx, p3_ready_rx) = std::sync::mpsc::channel();
        let (p3_done_tx, p3_done_rx) = std::sync::mpsc::channel();
        let (backend_ref, state_ref, active_ref, pending_ref, retired_ref, frames_ref) =
            (&backend, &state, &active, &pending, &retired, &frames);
        std::thread::scope(|s| {
            s.spawn(move || {
                let p3 = enter_test_present(state_ref, active_ref, pending_ref, retired_ref);
                let _ = record_frames_locked(
                    backend_ref,
                    state_ref.lock().unwrap(),
                    active_ref,
                    pending_ref,
                    cmd,
                    back,
                    FMT_RGBA,
                    OUT_1080,
                    false,
                    150.0,
                    frames_ref,
                    GuardMode::Normal,
                    |g| retired_ref.lock().unwrap().push(g),
                );
                p3_ready_tx.send(()).unwrap();
                p3_done_rx.recv().unwrap();
                drop(p3);
            });
            p3_ready_rx.recv().unwrap();
            drop(p1);
            assert_eq!(retired.lock().unwrap().iter().map(|g| g.0).collect::<Vec<_>>(), vec![img_a]);
            assert!(!pending.load(Ordering::Acquire));
            assert_eq!(Arc::strong_count(&fg_guard.0), 2, "FG handle keeps ImageGuard alive alongside retired copy");
            p3_done_tx.send(()).unwrap();
        });

        // Clear Present #3's image now that all presents have exited, then verify idle immediate retirement.
        all_hidden_in(&state, &active, &pending, || false, |g| retired.lock().unwrap().push(g));
        retired.lock().unwrap().clear();
        assert_eq!(Arc::strong_count(&fg_guard.0), 1);
        drop(fg_guard);

        let rec2 = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames,
            GuardMode::ForFg(None),
            |g| retired.lock().unwrap().push(g),
        );
        assert!(rec2.bufs.is_some());
        let img_b = rec2.image.expect("fresh image handle").0.0;
        all_hidden_in(&state, &active, &pending, || false, |g| retired.lock().unwrap().push(g));
        assert_eq!(retired.lock().unwrap().iter().map(|g| g.0).collect::<Vec<_>>(), vec![img_b]);
        assert!(!pending.load(Ordering::Acquire));
    }

    #[test]
    fn overlapping_layers_blend_in_z_order_and_emit_disjoint_copy_regions() {
        let _lock = crate::overlay::perf::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let backend = RecordingFakeBackend::new();
        let state = Mutex::new(ComposeState::new());
        let active = Mutex::new(ActivePresents::new());
        let pending = AtomicBool::new(false);
        let cmd = CmdListHandle::from_parts(1, 1);
        let back = ImageId::from_parts(1, 1);

        // Hud (bottom): (10,10, 4x4) opaque red; Badge (middle): (12,10, 4x4) 50% blue; Menu (top): (12,12, 4x4) 50% green; Top (disjoint): (100,10, 2x2) white.
        let mut frames: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        frames[Layer::Hud as usize] = Some((1, solid_frame(OUT_1080, (10, 10), 4, 4, [200, 0, 0, 255], 1)));
        frames[Layer::Badge as usize] = Some((2, solid_frame(OUT_1080, (12, 10), 4, 4, [0, 0, 128, 128], 2)));
        frames[Layer::Menu as usize] = Some((3, solid_frame(OUT_1080, (12, 12), 4, 4, [0, 128, 0, 128], 3)));
        frames[Layer::Top as usize] = Some((4, solid_frame(OUT_1080, (100, 10), 2, 2, [255, 255, 255, 255], 4)));

        let rec = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames,
            GuardMode::Normal,
            |_| {},
        );
        let held = rec.bufs;
        assert!(held.is_some());
        let ops = backend.take_ops();
        let copies: Vec<(IRect, BufferId, u32)> = ops
            .iter()
            .filter_map(|op| match op {
                Op::CopyRegion { dst_xyz, src_buf, footprint, .. } => Some((
                    IRect::new(dst_xyz[0] as i32, dst_xyz[1] as i32, footprint.footprint.width, footprint.footprint.height),
                    *src_buf,
                    footprint.footprint.row_pitch,
                )),
                _ => None,
            })
            .collect();
        assert_eq!(copies.len(), 2, "overlapping trio merges into one copy plus one disjoint Top copy");
        assert!(!rects_intersect(copies[0].0, copies[1].0), "emitted copy rects must be strictly pairwise disjoint");

        let (merged_rect, merged_buf, pitch) = copies
            .iter()
            .copied()
            .find(|(r, _, _)| *r == IRect::new(10, 10, 6, 6))
            .expect("merged bounding rect (10,10,6x6) for Hud+Badge+Menu");
        let bytes = backend.read_buffer(merged_buf);
        let px_at = |gx: i32, gy: i32| -> [u8; 4] {
            let lx = (gx - merged_rect.x) as usize;
            let ly = (gy - merged_rect.y) as usize;
            let off = ly * pitch as usize + lx * 4;
            [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]
        };
        // (10,10): Hud only.
        assert_eq!(px_at(10, 10), [200, 0, 0, 255]);
        // (12,10): Badge (50% blue) over Hud (opaque red) preserves Hud red channel.
        assert_eq!(px_at(12, 10), [100, 0, 128, 255]);
        // (12,12): Menu (50% green) over Badge over Hud preserves both lower layers in exact Z-order.
        assert_eq!(px_at(12, 12), [50, 128, 64, 255]);
        // (10,15): Empty corner inside merged bounding box stays transparent black.
        assert_eq!(px_at(10, 15), [0, 0, 0, 0]);
        drop(held);
    }

    #[test]
    fn failed_staging_alloc_and_map_preserve_committed_rect_and_evict_broken_slot() {
        let _lock = crate::overlay::perf::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let backend = RecordingFakeBackend::new();
        let state = Mutex::new(ComposeState::new());
        let active = Mutex::new(ActivePresents::new());
        let pending = AtomicBool::new(false);
        let cmd = CmdListHandle::from_parts(1, 1);
        let back = ImageId::from_parts(1, 1);

        let r1 = IRect::new(20, 20, 8, 8);
        let r2 = IRect::new(200, 20, 16, 16);
        let f1 = solid_frame(OUT_1080, (r1.x, r1.y), r1.w, r1.h, [255, 0, 0, 255], 1);
        crate::overlay::present_surface(Layer::Hud, Arc::clone(&f1));
        let mut frames: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        frames[Layer::Hud as usize] = Some((1, f1));
        let rec1 = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames,
            GuardMode::Normal,
            |_| {},
        );
        let held1 = rec1.bufs;
        assert!(held1.is_some());
        crate::overlay::commit_displayed(rec1.displayed_gens.expect("displayed_gens present"));
        assert_eq!(displayed_generation(Layer::Hud), 1);
        assert_eq!(state.lock().unwrap().layers[Layer::Hud as usize].rect, Some(r1));
        backend.take_ops();

        // Free slot 0, then inject map_buffer failure on reuse: slot 0 must be evicted and committed rect preserved.
        drop(held1);
        backend.fail_map_buffer.store(true, Ordering::Release);
        let f2 = solid_frame(OUT_1080, (r1.x, r1.y), r1.w, r1.h, [0, 255, 0, 255], 2);
        crate::overlay::present_surface(Layer::Hud, Arc::clone(&f2));
        frames[Layer::Hud as usize] = Some((2, f2));
        let rec_fail_map = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames,
            GuardMode::Normal,
            |_| {},
        );
        assert!(rec_fail_map.bufs.is_none());
        crate::overlay::commit_displayed(rec_fail_map.displayed_gens.expect("displayed_gens present"));
        {
            let st = state.lock().unwrap();
            assert!(st.layers[Layer::Hud as usize].staging.slot(0).is_none(), "broken reused slot must be evicted");
            assert_eq!(st.layers[Layer::Hud as usize].rect, Some(r1), "previous committed rect must remain intact");
            assert_eq!(st.layers[Layer::Hud as usize].generation, 1);
            assert_eq!(displayed_generation(Layer::Hud), 1, "failed upload must not advance displayed generation");
        }
        backend.fail_map_buffer.store(false, Ordering::Release);
        backend.take_ops();

        // Inject create_buffer failure while moving Hud to r2: previous committed r1 stays intact.
        backend.fail_create_buffer.store(true, Ordering::Release);
        frames[Layer::Hud as usize] = Some((3, solid_frame(OUT_1080, (r2.x, r2.y), r2.w, r2.h, [0, 0, 255, 255], 3)));
        let rec_fail_alloc = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames,
            GuardMode::Normal,
            |_| {},
        );
        assert!(rec_fail_alloc.bufs.is_none());
        assert_eq!(state.lock().unwrap().layers[Layer::Hud as usize].rect, Some(r1));
        backend.fail_create_buffer.store(false, Ordering::Release);
        backend.take_ops();

        // Hide Hud while another layer stays visible: cmd_clear_rtv must still clear old committed r1 (no ghost pixels).
        frames[Layer::Hud as usize] = None;
        frames[Layer::Top as usize] = Some((4, solid_frame(OUT_1080, (400, 20), 4, 4, [255, 255, 255, 255], 4)));
        let rec_hide = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames,
            GuardMode::Normal,
            |_| {},
        );
        assert!(rec_hide.bufs.is_some());
        crate::overlay::commit_displayed(rec_hide.displayed_gens.expect("displayed_gens present"));
        let ops_hide = backend.take_ops();
        let want_clear = Rect { left: r1.x, top: r1.y, right: r1.right(), bottom: r1.bottom() };
        assert!(ops_hide.iter().any(|op| matches!(op, Op::ClearRtv { rects, .. } if rects.contains(&want_clear))));
        assert_eq!(state.lock().unwrap().layers[Layer::Hud as usize].rect, None);
        assert_eq!(displayed_generation(Layer::Hud), 0);
        crate::overlay::withdraw(Layer::Hud);
    }

    #[test]
    fn output_mismatch_coalesces_repaint_requests_and_resets_on_change_or_hide() {
        let _lock = crate::overlay::perf::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _ = take_repaint(Layer::Menu);
        let backend = RecordingFakeBackend::new();
        let state = Mutex::new(ComposeState::new());
        let active = Mutex::new(ActivePresents::new());
        let pending = AtomicBool::new(false);
        let cmd = CmdListHandle::from_parts(1, 1);
        let back = ImageId::from_parts(1, 1);

        let mut stale_menu: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        stale_menu[Layer::Menu as usize] = Some((1, solid_frame(OUT_1080, (100, 100), 16, 16, [255, 255, 255, 255], 1)));

        // First record() with output mismatch fires request_repaint(Menu) once.
        let rec = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1440,
            false,
            150.0,
            &stale_menu,
            GuardMode::Normal,
            |_| {},
        );
        assert!(rec.bufs.is_none());
        assert!(take_repaint(Layer::Menu), "first record() mismatch must request Menu repaint");

        // Second record() seeing the exact same stale (output, generation) must coalesce and NOT re-request repaint.
        let rec_dup = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1440,
            false,
            150.0,
            &stale_menu,
            GuardMode::Normal,
            |_| {},
        );
        assert!(rec_dup.bufs.is_none());
        assert!(!take_repaint(Layer::Menu), "repeated record() for same stale frame must coalesce repaint");

        // A newer stale generation re-triggers repaint once, then coalesces again.
        stale_menu[Layer::Menu as usize] = Some((2, solid_frame(OUT_1080, (100, 100), 16, 16, [255, 255, 255, 255], 2)));
        let _ = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1440,
            false,
            150.0,
            &stale_menu,
            GuardMode::Normal,
            |_| {},
        );
        assert!(take_repaint(Layer::Menu), "new stale generation must re-request repaint");
        let _ = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1440,
            false,
            150.0,
            &stale_menu,
            GuardMode::Normal,
            |_| {},
        );
        assert!(!take_repaint(Layer::Menu));

        // An output size change re-triggers repaint even when the stale frame generation is unchanged.
        let out_4k = OutputKey { width: 3840, height: 2160, squeeze: (4096, 4096) };
        let _ = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            out_4k,
            false,
            150.0,
            &stale_menu,
            GuardMode::Normal,
            |_| {},
        );
        assert!(take_repaint(Layer::Menu), "new output size must re-request repaint");

        // Paint at OUT_1440, then fully hide so state.key and last_repaint_requested reset.
        let mut fresh_menu: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        fresh_menu[Layer::Menu as usize] = Some((3, solid_frame(OUT_1440, (100, 100), 16, 16, [255, 255, 255, 255], 3)));
        let rec2 = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1440,
            false,
            150.0,
            &fresh_menu,
            GuardMode::Normal,
            |_| {},
        );
        assert!(rec2.bufs.is_some());
        all_hidden_in(&state, &active, &pending, || false, |_| {});
        assert!(state.lock().unwrap().key.is_none());
        let _ = take_repaint(Layer::Menu);

        // Post-all_hidden record() with output mismatch must again request Menu repaint.
        let rec3 = record_frames_locked(
            &backend,
            state.lock().unwrap(),
            &active,
            &pending,
            cmd,
            back,
            FMT_RGBA,
            OUT_1440,
            false,
            150.0,
            &stale_menu,
            GuardMode::Normal,
            |_| {},
        );
        assert!(rec3.bufs.is_none());
        assert!(take_repaint(Layer::Menu), "post-all_hidden record() mismatch must request Menu repaint");
    }

    #[test]
    fn displayed_generation_advances_only_after_compose_uploads_and_blends() {
        let _lock = crate::overlay::perf::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
            let _ = st.clear_on_hide();
            st.pending_retire.clear();
        }
        PENDING_RETIRE.store(false, Ordering::SeqCst);
        crate::overlay::mark_displayed(Layer::Menu, 0);
        let backend = RecordingFakeBackend::new();
        let cmd = CmdListHandle::from_parts(1, 1);
        let back = ImageId::from_parts(1, 1);

        // Publishing a frame to the slot does not advance displayed_generation until compose records and presents it.
        let f7 = solid_frame(OUT_1080, (100, 100), 16, 16, [255, 255, 255, 255], 7);
        crate::overlay::present_surface(Layer::Menu, Arc::clone(&f7));
        assert_eq!(displayed_generation(Layer::Menu), 0, "present_surface alone must not advance displayed_generation");

        let mut frames: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        frames[Layer::Menu as usize] = Some((1, f7));
        {
            let _guard = enter_present();
            let rec1 = record_frames_locked(
                &backend,
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec1.bufs.is_some());
            assert_eq!(displayed_generation(Layer::Menu), 0, "recording alone must not advance displayed_generation");
            on_presented();
            assert_eq!(displayed_generation(Layer::Menu), 7, "on_presented commits displayed_generation to frame.generation");
        }

        // Steady frame keeps displayed_generation at 7.
        {
            let _guard = enter_present();
            let rec_steady = record_frames_locked(
                &backend,
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec_steady.bufs.is_none());
            on_presented();
            assert_eq!(displayed_generation(Layer::Menu), 7);
        }

        // Publishing a newer frame (gen 9) keeps displayed_generation at 7 until compose uploads, blends, and presents it.
        let f9 = solid_frame(OUT_1080, (100, 100), 16, 16, [120, 200, 255, 255], 9);
        crate::overlay::present_surface(Layer::Menu, Arc::clone(&f9));
        assert_eq!(displayed_generation(Layer::Menu), 7);

        frames[Layer::Menu as usize] = Some((2, f9));
        {
            let _guard = enter_present();
            let rec2 = record_frames_locked(
                &backend,
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec2.bufs.is_some());
            assert_eq!(displayed_generation(Layer::Menu), 7, "recording gen 9 alone keeps displayed_generation at 7");
            on_presented();
            assert_eq!(displayed_generation(Layer::Menu), 9);
        }

        // Withdrawing Menu immediately zeroes displayed_generation so stale clicks are rejected.
        crate::overlay::withdraw(Layer::Menu);
        assert_eq!(displayed_generation(Layer::Menu), 0);
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let _ = st.clear_on_hide();
        st.pending_retire.clear();
        PENDING_RETIRE.store(false, Ordering::SeqCst);
    }

    #[test]
    fn hidden_frame_enter_present_takes_zero_active_locks() {
        let _lock = crate::overlay::perf::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for &layer in &LAYERS {
            crate::overlay::withdraw(layer);
        }
        assert!(!crate::overlay::shown());

        let before_hidden = ACTIVE_LOCK_OPS.load(Ordering::SeqCst);
        for _ in 0..100 {
            let guard = enter_present();
            assert!(!crate::overlay::shown());
            on_presented();
            drop(guard);
        }
        assert_eq!(
            ACTIVE_LOCK_OPS.load(Ordering::SeqCst) - before_hidden,
            0,
            "hidden-frame enter_present + on_presented + drop must acquire ACTIVE_PRESENTS 0 times"
        );

        // Verify ACTIVE_LOCK_OPS actually increments when a shown frame records inside enter_present.
        let backend = RecordingFakeBackend::new();
        let state = Mutex::new(ComposeState::new());
        let pending = AtomicBool::new(false);
        let cmd = CmdListHandle::from_parts(1, 1);
        let back = ImageId::from_parts(1, 1);
        let mut frames: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        frames[Layer::Hud as usize] = Some((1, solid_frame(OUT_1080, (16, 16), 8, 8, [200, 100, 50, 255], 1)));
        let before_shown = ACTIVE_LOCK_OPS.load(Ordering::SeqCst);
        {
            let _guard = enter_present();
            let rec = record_frames_locked(
                &backend,
                state.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &pending,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec.bufs.is_some());
        }
        assert_eq!(
            ACTIVE_LOCK_OPS.load(Ordering::SeqCst) - before_shown,
            2,
            "shown frame registers once on record and leaves once on PresentGuard drop"
        );

        // Hidden present on another thread must take 0 ACTIVE_PRESENTS locks even while a visible present holds a deferred retirement.
        let mut global_state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let _ = global_state.clear_on_hide();
        global_state.pending_retire.clear();
        drop(global_state);
        PENDING_RETIRE.store(false, Ordering::SeqCst);
        {
            let _visible_guard = enter_present();
            let rec = record_frames_locked(
                &backend,
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec.bufs.is_some());
            all_hidden_in(&STATE, &ACTIVE_PRESENTS, &PENDING_RETIRE, || false, |_| {});
            assert!(PENDING_RETIRE.load(Ordering::Acquire), "deferred retirement queued while visible present is active");

            let hidden_ops = std::thread::spawn(|| {
                let start = ACTIVE_LOCK_OPS.load(Ordering::SeqCst);
                for _ in 0..32 {
                    let g = enter_present();
                    on_presented();
                    drop(g);
                }
                ACTIVE_LOCK_OPS.load(Ordering::SeqCst) - start
            })
            .join()
            .unwrap();
            assert_eq!(hidden_ops, 0, "hidden frame on_presented must not lock ACTIVE_PRESENTS while deferred retirement is queued");
            assert!(PENDING_RETIRE.load(Ordering::Acquire), "retirement waits for the registered visible guard drop");
        }
        assert!(!PENDING_RETIRE.load(Ordering::Acquire), "registered visible guard drop drains the deferred retirement");
        let mut global_state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let _ = global_state.clear_on_hide();
        global_state.pending_retire.clear();
        PENDING_RETIRE.store(false, Ordering::SeqCst);
    }

    #[test]
    fn failed_present_does_not_advance_displayed_generation() {
        let _lock = crate::overlay::perf::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
            let _ = st.clear_on_hide();
            st.pending_retire.clear();
        }
        PENDING_RETIRE.store(false, Ordering::SeqCst);
        crate::overlay::mark_displayed(Layer::Menu, 0);
        let backend = RecordingFakeBackend::new();
        let cmd = CmdListHandle::from_parts(1, 1);
        let back = ImageId::from_parts(1, 1);

        let f7 = solid_frame(OUT_1080, (100, 100), 16, 16, [255, 255, 255, 255], 7);
        crate::overlay::present_surface(Layer::Menu, Arc::clone(&f7));
        let mut frames: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        frames[Layer::Menu as usize] = Some((1, f7));

        // Drop PresentGuard without calling on_presented() to simulate failed close/bind/submit.
        {
            let _guard = enter_present();
            let rec = record_frames_locked(
                &backend,
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec.bufs.is_some());
            assert!(rec.pending_cache.is_some());
            assert_eq!(displayed_generation(Layer::Menu), 0);
        }
        assert_eq!(displayed_generation(Layer::Menu), 0, "dropped guard without on_presented() must leave displayed_generation at 0");
        on_presented();
        assert_eq!(displayed_generation(Layer::Menu), 0, "stray on_presented() after guard drop must not commit discarded gens");

        // Retry after a discarded list must re-clear and re-upload gen 7 before advancing displayed_generation on success.
        let _ = backend.take_ops();
        {
            let _guard = enter_present();
            let rec = record_frames_locked(
                &backend,
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames,
                GuardMode::Normal,
                |_| {},
            );
            let ops = backend.take_ops();
            assert!(rec.bufs.is_some(), "retry after discarded present must emit a fresh upload");
            assert!(ops.iter().any(|op| matches!(op, Op::CopyRegion { .. })), "retry must copy pixels into the overlay image");
            assert!(ops.iter().any(|op| matches!(op, Op::ClearRtv { .. })), "retry must re-clear after discarded present");
            assert_eq!(displayed_generation(Layer::Menu), 0);
            on_presented();
            assert_eq!(displayed_generation(Layer::Menu), 7);
        }

        // Steady frame after successful present uploads nothing and keeps displayed_generation at 7.
        {
            let _guard = enter_present();
            let rec = record_frames_locked(
                &backend,
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec.bufs.is_none(), "steady frame after committed present skips upload");
            assert!(rec.pending_cache.is_none());
            on_presented();
            assert_eq!(displayed_generation(Layer::Menu), 7);
        }

        // Publish gen 9, fail present (drop without on_presented), then verify retry re-uploads gen 9 and advances on commit.
        let f9 = solid_frame(OUT_1080, (100, 100), 16, 16, [120, 200, 255, 255], 9);
        crate::overlay::present_surface(Layer::Menu, Arc::clone(&f9));
        frames[Layer::Menu as usize] = Some((2, f9));
        {
            let _guard = enter_present();
            let rec = record_frames_locked(
                &backend,
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec.bufs.is_some());
        }
        assert_eq!(displayed_generation(Layer::Menu), 7, "failed present of gen 9 must keep displayed_generation at 7");
        let _ = backend.take_ops();
        {
            let mut guard = enter_present();
            let rec = record_frames_locked(
                &backend,
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames,
                GuardMode::Normal,
                |_| {},
            );
            let ops = backend.take_ops();
            assert!(rec.bufs.is_some(), "retry of discarded gen 9 must re-upload");
            assert!(ops.iter().any(|op| matches!(op, Op::CopyRegion { .. })));
            guard.commit_presented();
            assert_eq!(displayed_generation(Layer::Menu), 9);
        }

        // Uncommitted FG record leaves cache uncommitted so the next FG frame re-uploads; display commits only after swapchain_present.
        let f11 = solid_frame(OUT_1080, (100, 100), 16, 16, [40, 220, 140, 255], 11);
        crate::overlay::present_surface(Layer::Menu, Arc::clone(&f11));
        frames[Layer::Menu as usize] = Some((3, f11));
        let fg_failed = record_frames_locked(
            &backend,
            STATE.lock().unwrap(),
            &ACTIVE_PRESENTS,
            &PENDING_RETIRE,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames,
            GuardMode::ForFg(None),
            |_| {},
        );
        assert!(fg_failed.bufs.is_some() && fg_failed.pending_cache.is_some());
        drop(fg_failed);
        let fg_rec = record_frames_locked(
            &backend,
            STATE.lock().unwrap(),
            &ACTIVE_PRESENTS,
            &PENDING_RETIRE,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames,
            GuardMode::ForFg(None),
            |_| {},
        );
        assert!(fg_rec.bufs.is_some(), "FG retry after dropped uncommitted list must re-upload");
        assert!(commit_fg_cache(fg_rec.pending_cache));
        let fg_gens = fg_rec.displayed_gens.expect("FG record returns displayed_gens");
        assert_eq!(fg_gens[Layer::Menu as usize], 11);
        assert_eq!(displayed_generation(Layer::Menu), 9, "FG record alone must not advance displayed_generation");
        publish_displayed_at(fg_rec.recorded_seq, fg_gens);
        assert_eq!(displayed_generation(Layer::Menu), 11);

        // Concurrent withdraw must stay 0 even if a stale publish_displayed_at arrives afterwards.
        crate::overlay::withdraw(Layer::Menu);
        assert_eq!(displayed_generation(Layer::Menu), 0);
        publish_displayed_at(fg_rec.recorded_seq, fg_gens);
        assert_eq!(displayed_generation(Layer::Menu), 0, "stale publish_displayed_at must not clobber concurrent withdraw");
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let _ = st.clear_on_hide();
        st.pending_retire.clear();
        PENDING_RETIRE.store(false, Ordering::SeqCst);
    }

    #[test]
    fn overlapping_normal_presents_require_b_to_upload_before_a_commits() {
        let _lock = crate::overlay::perf::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
            let _ = st.clear_on_hide();
            st.pending_retire.clear();
        }
        PENDING_RETIRE.store(false, Ordering::SeqCst);
        crate::overlay::mark_displayed(Layer::Menu, 0);
        let backend = Arc::new(RecordingFakeBackend::new());
        let cmd = CmdListHandle::from_parts(1, 1);
        let back = ImageId::from_parts(1, 1);

        // Commit baseline gen 7 first.
        let f7 = solid_frame(OUT_1080, (100, 100), 16, 16, [255, 255, 255, 255], 7);
        crate::overlay::present_surface(Layer::Menu, Arc::clone(&f7));
        let mut frames7: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        frames7[Layer::Menu as usize] = Some((1, f7));
        {
            let _g = enter_present();
            let rec = record_frames_locked(
                backend.as_ref(),
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames7,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec.bufs.is_some());
            on_presented();
            assert_eq!(displayed_generation(Layer::Menu), 7);
        }

        // Publish gen 9; Present A records gen 9 without submitting while Present B records gen 9 concurrently on another thread.
        let f9 = solid_frame(OUT_1080, (100, 100), 16, 16, [120, 200, 255, 255], 9);
        crate::overlay::present_surface(Layer::Menu, Arc::clone(&f9));
        let mut frames9: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        frames9[Layer::Menu as usize] = Some((2, Arc::clone(&f9)));

        let guard_a = enter_present();
        let rec_a = record_frames_locked(
            backend.as_ref(),
            STATE.lock().unwrap(),
            &ACTIVE_PRESENTS,
            &PENDING_RETIRE,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames9,
            GuardMode::Normal,
            |_| {},
        );
        assert!(rec_a.bufs.is_some());
        assert_eq!(displayed_generation(Layer::Menu), 7);

        // Record Present B BEFORE Present A resolves; B must upload gen 9 itself (never skip against A's uncommitted cache).
        let _ = backend.take_ops();
        let backend_b = Arc::clone(&backend);
        let frames9_b = frames9.clone();
        let (b_uploaded, b_copied, b_displayed_before_commit, b_displayed_after_commit) = std::thread::spawn(move || {
            let _guard_b = enter_present();
            let rec_b = record_frames_locked(
                backend_b.as_ref(),
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames9_b,
                GuardMode::Normal,
                |_| {},
            );
            let ops_b = backend_b.take_ops();
            let copied = ops_b.iter().any(|op| matches!(op, Op::CopyRegion { .. }));
            let before = displayed_generation(Layer::Menu);
            on_presented();
            let after = displayed_generation(Layer::Menu);
            (rec_b.bufs.is_some(), copied, before, after)
        })
        .join()
        .unwrap();
        assert!(b_uploaded, "overlapping Present B must upload gen 9 itself before Present A commits");
        assert!(b_copied, "overlapping Present B must emit CopyRegion for gen 9");
        assert_eq!(b_displayed_before_commit, 7);
        assert_eq!(b_displayed_after_commit, 9);

        // Discard Present A without calling on_presented(); B's committed cache must stay valid so Present C is steady.
        drop(guard_a);
        assert_eq!(displayed_generation(Layer::Menu), 9);
        {
            let _guard_c = enter_present();
            let rec_c = record_frames_locked(
                backend.as_ref(),
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames9,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec_c.bufs.is_none(), "steady Present C after B committed skips upload even after A discarded");
            on_presented();
            assert_eq!(displayed_generation(Layer::Menu), 9);
        }

        // Overlapping steady reader A (gen 9) pauses before submit while writer B commits gen 11; late A must not regress displayed_generation back to 9.
        let guard_reader = enter_present();
        let rec_reader = record_frames_locked(
            backend.as_ref(),
            STATE.lock().unwrap(),
            &ACTIVE_PRESENTS,
            &PENDING_RETIRE,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames9,
            GuardMode::Normal,
            |_| {},
        );
        assert!(rec_reader.bufs.is_none() && rec_reader.pending_cache.is_none(), "reader A takes steady path for gen 9");

        let f11 = solid_frame(OUT_1080, (100, 100), 16, 16, [40, 220, 140, 255], 11);
        crate::overlay::present_surface(Layer::Menu, Arc::clone(&f11));
        let mut frames11: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        frames11[Layer::Menu as usize] = Some((3, f11));
        let backend_w = Arc::clone(&backend);
        std::thread::spawn(move || {
            let _guard_w = enter_present();
            let rec_w = record_frames_locked(
                backend_w.as_ref(),
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames11,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec_w.bufs.is_some());
            on_presented();
        })
        .join()
        .unwrap();
        assert_eq!(displayed_generation(Layer::Menu), 11, "writer B commits gen 11");

        // Now late steady reader A submits and runs on_presented(); it must NOT overwrite gen 11 back to gen 9.
        on_presented();
        assert_eq!(displayed_generation(Layer::Menu), 11, "late steady reader must not regress displayed_generation from 11 to 9");
        drop(guard_reader);

        crate::overlay::withdraw(Layer::Menu);
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let _ = st.clear_on_hide();
        st.pending_retire.clear();
        PENDING_RETIRE.store(false, Ordering::SeqCst);
    }

    #[test]
    fn aborted_hdr_paper_white_update_retries_on_next_present() {
        let _lock = crate::overlay::perf::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
            let _ = st.clear_on_hide();
            st.pending_retire.clear();
        }
        PENDING_RETIRE.store(false, Ordering::SeqCst);
        let backend = RecordingFakeBackend::new();
        let cmd = CmdListHandle::from_parts(1, 1);
        let back = ImageId::from_parts(1, 1);
        let f1 = solid_frame(OUT_1080, (32, 32), 16, 16, [200, 120, 80, 220], 1);
        crate::overlay::present_surface(Layer::Hud, Arc::clone(&f1));
        let mut frames: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        frames[Layer::Hud as usize] = Some((1, f1));

        // Commit initial HDR paper_white = 150.0.
        {
            let _g = enter_present();
            let rec = record_frames_locked(
                &backend,
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                true,
                150.0,
                &frames,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec.bufs.is_some());
            on_presented();
        }

        // Record paper_white = 250.0 and discard without on_presented(); committed key must remain 150.0.
        {
            let _g = enter_present();
            let rec = record_frames_locked(
                &backend,
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                true,
                250.0,
                &frames,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec.bufs.is_some(), "paper_white change must re-upload");
        }

        // Next present with paper_white = 250.0 MUST re-upload again rather than reusing stale 150.0 pixels.
        let _ = backend.take_ops();
        {
            let _g = enter_present();
            let rec = record_frames_locked(
                &backend,
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                true,
                250.0,
                &frames,
                GuardMode::Normal,
                |_| {},
            );
            let ops = backend.take_ops();
            assert!(rec.bufs.is_some(), "aborted paper_white update must retry upload on next present");
            assert!(ops.iter().any(|op| matches!(op, Op::CopyRegion { .. })));
            on_presented();
        }

        // Once committed at 250.0, subsequent 250.0 frame is steady (0 uploads).
        {
            let _g = enter_present();
            let rec = record_frames_locked(
                &backend,
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                true,
                250.0,
                &frames,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec.bufs.is_none(), "steady frame after committed paper_white=250.0 skips upload");
            on_presented();
        }

        crate::overlay::withdraw(Layer::Hud);
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let _ = st.clear_on_hide();
        st.pending_retire.clear();
        PENDING_RETIRE.store(false, Ordering::SeqCst);
    }

    #[test]
    fn late_writer_invalidation_blocks_prior_readers_and_fg_publication() {
        let _lock = crate::overlay::perf::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
            let _ = st.clear_on_hide();
            st.pending_retire.clear();
        }
        PENDING_RETIRE.store(false, Ordering::SeqCst);
        crate::overlay::mark_displayed(Layer::Menu, 0);
        let backend = Arc::new(RecordingFakeBackend::new());
        let cmd = CmdListHandle::from_parts(1, 1);
        let back = ImageId::from_parts(1, 1);

        // Commit baseline gen 9.
        let f9 = solid_frame(OUT_1080, (100, 100), 16, 16, [120, 200, 255, 255], 9);
        crate::overlay::present_surface(Layer::Menu, Arc::clone(&f9));
        let mut frames9: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        frames9[Layer::Menu as usize] = Some((1, Arc::clone(&f9)));
        {
            let _g = enter_present();
            let rec = record_frames_locked(
                backend.as_ref(),
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames9,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec.bufs.is_some());
            on_presented();
            assert_eq!(displayed_generation(Layer::Menu), 9);
        }

        // Steady reader R stamps the committed gen 9 sequence before any newer writers record.
        let guard_r = enter_present();
        let rec_r = record_frames_locked(
            backend.as_ref(),
            STATE.lock().unwrap(),
            &ACTIVE_PRESENTS,
            &PENDING_RETIRE,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames9,
            GuardMode::Normal,
            |_| {},
        );
        assert!(rec_r.bufs.is_none() && rec_r.pending_cache.is_none());

        // Record FG writer W1 (gen 11) and newer writer W2 (gen 12); commit W2 first, then commit W1 late (OutOfOrder).
        let f11 = solid_frame(OUT_1080, (100, 100), 16, 16, [40, 220, 140, 255], 11);
        crate::overlay::present_surface(Layer::Menu, Arc::clone(&f11));
        let mut frames11: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        frames11[Layer::Menu as usize] = Some((2, f11));
        let fg_w1 = record_frames_locked(
            backend.as_ref(),
            STATE.lock().unwrap(),
            &ACTIVE_PRESENTS,
            &PENDING_RETIRE,
            cmd,
            back,
            FMT_RGBA,
            OUT_1080,
            false,
            150.0,
            &frames11,
            GuardMode::ForFg(None),
            |_| {},
        );
        assert!(fg_w1.pending_cache.is_some());

        let f12 = solid_frame(OUT_1080, (100, 100), 16, 16, [240, 180, 60, 255], 12);
        crate::overlay::present_surface(Layer::Menu, Arc::clone(&f12));
        let mut frames12: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        frames12[Layer::Menu as usize] = Some((3, f12));
        let backend_w2 = Arc::clone(&backend);
        std::thread::spawn(move || {
            let _g2 = enter_present();
            let rec2 = record_frames_locked(
                backend_w2.as_ref(),
                STATE.lock().unwrap(),
                &ACTIVE_PRESENTS,
                &PENDING_RETIRE,
                cmd,
                back,
                FMT_RGBA,
                OUT_1080,
                false,
                150.0,
                &frames12,
                GuardMode::Normal,
                |_| {},
            );
            assert!(rec2.bufs.is_some());
            on_presented();
        })
        .join()
        .unwrap();
        assert_eq!(displayed_generation(Layer::Menu), 12);

        // Late FG writer W1 must return false from commit_fg_cache, invalidate to 0, and fail publish_displayed_at.
        assert!(!commit_fg_cache(fg_w1.pending_cache), "out-of-order FG writer must not be eligible to publish");
        assert_eq!(displayed_generation(Layer::Menu), 0, "out-of-order late writer clears displayed_generation");
        let w1_gens = fg_w1.displayed_gens.expect("fg_w1 gens");
        publish_displayed_at(fg_w1.recorded_seq, w1_gens);
        assert_eq!(displayed_generation(Layer::Menu), 0, "stale FG recorded_seq cannot restore cleared generation");

        // Pre-invalidation steady reader R finishing now MUST NOT restore gen 9 after W1 invalidated and advanced pub_seq.
        on_presented();
        assert_eq!(displayed_generation(Layer::Menu), 0, "prior steady reader cannot undo late-writer invalidation");
        drop(guard_r);

        crate::overlay::withdraw(Layer::Menu);
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let _ = st.clear_on_hide();
        st.pending_retire.clear();
        PENDING_RETIRE.store(false, Ordering::SeqCst);
    }

    #[test]
    fn hdr_premul_pq_preserves_premul_invariant_and_matches_present_plane_shader() {
        let _lock = crate::overlay::perf::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let paper_white = 200.0f32;
        assert_eq!(premul_srgb_to_hdr_pq([0, 0, 0, 0], paper_white), [0, 0, 0, 0]);
        for a in 0u8..=255 {
            for &(fr, fg, fb) in &[(1.0f32, 1.0, 1.0), (1.0, 0.5, 0.25), (0.0, 0.0, 0.0), (0.3, 0.7, 0.9)] {
                let px = [
                    (f32::from(a) * fr).floor() as u8,
                    (f32::from(a) * fg).floor() as u8,
                    (f32::from(a) * fb).floor() as u8,
                    a,
                ];
                let out = premul_srgb_to_hdr_pq(px, paper_white);
                assert_eq!(out[3], a);
                assert!(out[0] <= out[3] && out[1] <= out[3] && out[2] <= out[3], "premul violated for {px:?} -> {out:?}");
            }
        }

        // At alpha=255, output matches present_plane.frag's BT.709->BT.2020 + ST.2084 PQ math within 1 LSB.
        let ref_shader_pq = |rgb: [u8; 3], nits: f32| -> [u8; 3] {
            let lin709 = rgb.map(|c| (f32::from(c) / 255.0).powf(2.2));
            let lin2020 = [
                0.627403915 * lin709[0] + 0.329282999 * lin709[1] + 0.0433131009 * lin709[2],
                0.0690973029 * lin709[0] + 0.919540405 * lin709[1] + 0.0113623003 * lin709[2],
                0.0163914002 * lin709[0] + 0.0880132988 * lin709[1] + 0.895595312 * lin709[2],
            ];
            lin2020.map(|v| (linear_to_pq_channel(v * nits) * 255.0).round().clamp(0.0, 255.0) as u8)
        };
        for rgb in [[255, 255, 255], [220, 120, 40], [32, 64, 192], [18, 18, 22]] {
            let got = premul_srgb_to_hdr_pq([rgb[0], rgb[1], rgb[2], 255], paper_white);
            let want = ref_shader_pq(rgb, paper_white);
            for ch in 0..3 {
                assert!(got[ch].abs_diff(want[ch]) <= 1, "ch {ch} mismatch for {rgb:?}: got {} want {}", got[ch], want[ch]);
            }
        }

        // Switching HDR active or paper white re-uploads with flags=0 and exposure_mul=1.0 without recreating the image.
        let backend = RecordingFakeBackend::new();
        let state = Mutex::new(ComposeState::new());
        let active = Mutex::new(ActivePresents::new());
        let pending = AtomicBool::new(false);
        let cmd = CmdListHandle::from_parts(1, 1);
        let back = ImageId::from_parts(1, 1);
        let mut frames: [Option<(u64, Arc<Frame>)>; LAYER_COUNT] = [None, None, None, None, None];
        frames[Layer::Hud as usize] = Some((1, solid_frame(OUT_1080, (8, 8), 2, 2, [128, 128, 128, 128], 1)));

        let h1 = record_frames_locked(&backend, state.lock().unwrap(), &active, &pending, cmd, back, FMT_RGBA, OUT_1080, false, 150.0, &frames, GuardMode::Normal, |_| {});
        assert!(h1.bufs.is_some());
        backend.take_ops();

        let h2 = record_frames_locked(&backend, state.lock().unwrap(), &active, &pending, cmd, back, FMT_RGBA, OUT_1080, true, 200.0, &frames, GuardMode::Normal, |_| {});
        assert!(h2.bufs.is_some(), "HDR activation must mark visible layers dirty and re-upload");
        let ops_hdr = backend.take_ops();
        assert!(!ops_hdr.iter().any(|o| matches!(o, Op::CreateImage { .. })), "HDR toggle reuses overlay image");
        let copy = ops_hdr.iter().find_map(|o| match o {
            Op::CopyRegion { src_buf, .. } => Some(*src_buf),
            _ => None,
        }).expect("HDR upload recorded");
        let bytes = backend.read_buffer(copy);
        let want_px = premul_srgb_to_hdr_pq([128, 128, 128, 128], 200.0);
        assert_eq!(&bytes[0..4], &want_px);
        assert!(ops_hdr.iter().any(|o| matches!(
            o,
            Op::PresentPlane { blend: true, exposure_mul, paper_white: pw, flags: 0, .. }
            if (*exposure_mul - 1.0).abs() < 1e-6 && (*pw - 200.0).abs() < 1e-3
        )));
    }

    #[test]
    fn panel_raster_frame_positions_menu_centered_and_top_at_top_center() {
        let panel = Panel {
            columns: 20,
            rows: vec![Row {
                band: Band::Title,
                spans: vec![Span { column: 0, text: "Pipelines 1/2".into(), tone: Tone::Heading }],
            }],
        };
        let menu = raster_panel_frame(Layer::Menu, &panel, OUT_1080, 1).expect("menu frame");
        assert_eq!(menu.at.0, ((OUT_1080.width - menu.surface.w) / 2) as i32);
        assert_eq!(menu.at.1, ((OUT_1080.height - menu.surface.h) / 2) as i32);
        assert!(menu.surface.px.iter().all(|p| p[3] == 255));

        let top = raster_panel_frame(Layer::Top, &panel, OUT_1080, 2).expect("top frame");
        assert_eq!(top.at.0, ((OUT_1080.width - top.surface.w) / 2) as i32);
        assert!(top.at.1 > 0 && top.at.1 < 64);
        assert!(top.surface.px.iter().all(|p| p[3] == 255));
    }

    /// The notice of a full card in every language, at the sizes and scales screens have. `VSV_NOTICE_RENDERS=<folder>` keeps pictures of the longest beside English. Alone in its process, as the language is everybody's.
    #[test]
    fn the_notice_of_a_full_card_fits_every_screen_in_every_language() {
        use super::super::ui::png;
        let name = "overlay::compose::tests::the_notice_of_a_full_card_fits_every_screen_in_every_language";
        if !crate::test_child::run_in_isolated_child_with("VSV_TEST_NOTICE_SIZES", name, |_| ()) {
            return;
        }
        let screens = [(1280, 720, [100, 125, 150]), (1920, 1080, [100, 150, 200]), (2560, 1440, [100, 150, 200]), (3840, 2160, [100, 150, 200])];
        let pictures = std::env::var_os("VSV_NOTICE_RENDERS").map(std::path::PathBuf::from);
        let languages: Vec<&str> = vesuvite_core::i18n::languages().map(|(tag, _)| tag).collect();
        assert_eq!(languages.len(), 10);
        for tag in languages {
            vesuvite_core::i18n::set_language(Some(tag));
            let says = [vesuvite_core::i18n::format("overlay.card_taken", &[&17]), vesuvite_core::i18n::text("overlay.card_taken_way").to_owned()];
            let panel = crate::pipeline::notice_panel(says.each_ref().map(String::as_str));
            let shown: String = panel.rows.iter().flat_map(|row| &row.spans).map(|span| span.text.as_str()).collect();
            let signs = |text: &str| text.chars().filter(|c| *c != ' ').collect::<String>();
            assert_eq!(signs(&shown), signs(&says.concat()), "{tag}: nothing is lost");
            for (width, height, scales) in screens {
                for scale in scales {
                    let out = OutputKey { width, height, squeeze: (4096, 4096) };
                    let frame = raster_panel_at(Layer::Top, &panel, out, 1, corner_scale_of(96 * scale / 100, 1.0));
                    let frame = frame.unwrap_or_else(|| panic!("{tag}: not shown at {width}x{height}, {scale} %"));
                    assert!(frame.at.0 >= 0 && frame.at.0 as u32 + frame.surface.w <= width);
                    if let Some(folder) = pictures.as_ref().filter(|_| ["en", "de", "tr"].contains(&tag)) {
                        let mut picture = png::backdrop(width, height);
                        png::composite_over(&mut picture, width, &frame.surface, frame.at);
                        png::write_rgba(&folder.join(format!("{tag}-{width}x{height}-{scale}.png")), width, height, png::pixels_as_bytes(&picture)).unwrap();
                    }
                }
            }
        }
        let wide = Panel { columns: 200, rows: Vec::new() };
        assert!(raster_panel_at(Layer::Top, &wide, OUT_1080, 1, corner_scale_of(192, 1.0)).is_none(), "one that is too wide is refused, and said by whoever asks");
    }
}
