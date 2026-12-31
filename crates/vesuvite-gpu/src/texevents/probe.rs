#[allow(unused_imports)]
use super::*;

/// What the registry has for a view's record.
pub(crate) struct Known {
    pub(crate) hosted: Arc<Hosted>,
    /// The title level that is the image's level 0, the first the texture holds, and the levels of the title's texture.
    pub(crate) base: u32,
    pub(crate) held: u32,
    pub(crate) mips: u32,
    /// Textures waiting behind it for the drain that sends them.
    pub(crate) waiting: usize,
}

/// The registry's texture for `view`'s record, counting nothing.
pub(crate) fn known(view: &View) -> Option<Known> {
    let View::Placed(false, resource, desc) = view else { return None };
    let (at, key) = (address(desc), crate::resource::placed_desc_key(resource));
    let shard = registry().addr_bucket(at).lock.read().unwrap_or_else(|e| e.into_inner());
    let e = shard.entries.get(&at).filter(|e| e.key == key)?;
    Some(Known {
        hosted: e.hosted.clone(),
        base: e.shape.base,
        held: e.shape.held,
        mips: e.shape.layout.desc.mips,
        waiting: shard.waiting.get(&at).map_or(0, Vec::len),
    })
}

impl Hosted {
    /// The submission its first copy went ahead of (0: none yet).
    pub(crate) fn sent_with(&self) -> u64 {
        self.sent.load(Relaxed)
    }

    /// Whether its image was made (none: nobody asked yet).
    pub(crate) fn image_made(&self) -> Option<bool> {
        self.made.get().map(Option::is_some)
    }
}

/// The smallest level of the texture placed at `view`'s address as the title's memory holds it now, its rows without padding; `None` where that memory is gone or is a handle's.
pub(crate) fn title_smallest(view: &View) -> Option<Vec<u8>> {
    let View::Placed(false, resource, desc) = view else { return None };
    let (at, key) = (address(desc), crate::resource::placed_desc_key(resource));
    if crate::mips::is_handle(at) {
        return None;
    }
    let shape = {
        let shard = registry().addr_bucket(at).lock.read().unwrap_or_else(|e| e.into_inner());
        shard.entries.get(&at).filter(|e| e.key == key)?.shape.clone()
    };
    let level = shape.layout.desc.mips.checked_sub(1)?;
    let (sample, missing) = with_runs(at, shape.size, &shape.runs, Reader::Object, |tiled| sample_of(&shape.layout, tiled, level, level, 0))?;
    sample.filter(|_| missing == 0).map(|s| s.rows)
}

/// Level `level` of slice `slice` of `tiled`, laid out as `layout`, as the sample of the title's level `title_level`.
pub(crate) fn sample_of(layout: &vesuvite_formats::texture::Layout, tiled: &[u8], level: u32, title_level: u32, slice: u32) -> Option<Sample> {
    let m = layout.mips.get(level as usize)?;
    let depth = if layout.desc.dimension == vesuvite_formats::texture::Dimension::Tex3d { m.depth } else { 1 };
    let row_bytes = m.width as usize * layout.desc.element_bytes as usize;
    let mut rows = vec![0; row_bytes * m.height as usize * depth as usize];
    layout.detile(tiled, level, slice, &mut rows, row_bytes, row_bytes * m.height as usize).ok()?;
    Some(Sample { level: title_level, rows })
}
