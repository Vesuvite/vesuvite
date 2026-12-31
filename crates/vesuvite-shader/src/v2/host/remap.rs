use crate::v2::cfg::{BlockId, EdgeId};
use crate::v2::contracts::{Phase, V2Error, refuse};
use crate::v2::ir::{FxMap, ValueId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) enum Image {
    Kept(ValueId),
    Replaced(ValueId),
    Dropped,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::v2) struct PostRemap {
    pub(in crate::v2) images: Vec<Image>,
    old_len: usize,
    new_len: usize,
}

impl PostRemap {
    pub(in crate::v2) fn identity(n: usize) -> Self {
        Self::grown(n, n)
    }

    pub(in crate::v2) fn grown(old_len: usize, new_len: usize) -> Self {
        debug_assert!(new_len >= old_len, "a grown remap never shrinks the arena");
        Self { images: Vec::new(), old_len, new_len }
    }

    fn canonical(images: Vec<Image>, new_len: usize) -> Self {
        let old_len = images.len();
        let kept_in_place = images.iter().enumerate().all(|(i, &im)| im == Image::Kept(ValueId(i as u32)));
        if kept_in_place && new_len >= old_len {
            return Self::grown(old_len, new_len);
        }
        Self { images, old_len, new_len }
    }

    pub(in crate::v2) fn from_compaction(index: &[u32], replaced: &[Option<ValueId>]) -> Self {
        let n = index.len();
        let mut images = vec![Image::Dropped; n];
        let mut state = vec![0u8; n];
        let mut new_len = 0usize;
        for (i, &new) in index.iter().enumerate() {
            if new != u32::MAX {
                images[i] = Image::Kept(ValueId(new));
                state[i] = 2;
                new_len += 1;
            }
        }
        let mut trail = Vec::new();
        for i in 0..n {
            if state[i] == 2 {
                continue;
            }
            trail.clear();
            let mut cur = i;
            let resolved = loop {
                if cur >= n {
                    break Image::Dropped;
                }
                match state[cur] {
                    2 => {
                        break match images[cur] {
                            Image::Kept(new) | Image::Replaced(new) => Image::Replaced(new),
                            Image::Dropped => Image::Dropped,
                        };
                    }
                    1 => break Image::Dropped,
                    _ => {}
                }
                state[cur] = 1;
                trail.push(cur);
                match replaced.get(cur).copied().flatten() {
                    Some(t) if t.index() != cur => cur = t.index(),
                    _ => break Image::Dropped,
                }
            };
            for node in trail.drain(..) {
                images[node] = resolved;
                state[node] = 2;
            }
        }
        Self::canonical(images, new_len)
    }

    pub(in crate::v2) fn is_identity(&self) -> bool {
        self.images.is_empty() && self.old_len == self.new_len
    }

    pub(in crate::v2) fn old_len(&self) -> usize {
        self.old_len
    }

    pub(in crate::v2) fn new_len(&self) -> usize {
        self.new_len
    }

    pub(in crate::v2) fn image(&self, v: ValueId) -> Image {
        if self.images.is_empty() {
            return if v.index() < self.old_len { Image::Kept(v) } else { Image::Dropped };
        }
        self.images.get(v.index()).copied().unwrap_or(Image::Dropped)
    }

    pub(in crate::v2) fn get(&self, v: ValueId) -> Option<ValueId> {
        match self.image(v) {
            Image::Kept(n) | Image::Replaced(n) => Some(n),
            Image::Dropped => None,
        }
    }

    pub(in crate::v2) fn kept(&self, v: ValueId) -> Option<ValueId> {
        match self.image(v) {
            Image::Kept(n) => Some(n),
            _ => None,
        }
    }

    pub(in crate::v2) fn compose(&self, next: &PostRemap) -> Result<PostRemap, V2Error> {
        if next.old_len() != self.new_len {
            return Err(refuse(Phase::Wave, "post remap composed over a different module"));
        }
        if self.is_identity() {
            return Ok(next.clone());
        }
        if next.is_identity() {
            return Ok(self.clone());
        }
        if self.images.is_empty() && next.images.is_empty() {
            return Ok(Self::grown(self.old_len, next.new_len));
        }
        let images = (0..self.old_len as u32)
            .map(|i| match self.image(ValueId(i)) {
                Image::Kept(n) => next.image(n),
                Image::Replaced(n) => match next.image(n) {
                    Image::Kept(m) | Image::Replaced(m) => Image::Replaced(m),
                    Image::Dropped => Image::Dropped,
                },
                Image::Dropped => Image::Dropped,
            })
            .collect();
        Ok(Self::canonical(images, next.new_len))
    }
}

pub(in crate::v2) fn inverse(remap: &PostRemap, new_len: usize) -> Vec<Option<ValueId>> {
    let mut out = vec![None; new_len];
    for i in 0..remap.old_len() {
        if let Some(n) = remap.kept(ValueId(i as u32))
            && let Some(slot) = out.get_mut(n.index())
        {
            *slot = Some(ValueId(i as u32));
        }
    }
    out
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) enum BlockImage {
    Kept(BlockId),
    Split { entry: BlockId, exit: BlockId },
    Dropped,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::v2) struct BlockRemap {
    images: Vec<BlockImage>,
    loop_headers: FxMap<BlockId, Option<BlockId>>,
    edges: FxMap<EdgeId, Option<EdgeId>>,
    old_len: usize,
    new_len: usize,
}

#[allow(dead_code)]
impl BlockRemap {
    pub(in crate::v2) fn identity(n: usize) -> Self {
        Self::grown(n, n)
    }

    pub(in crate::v2) fn grown(old_len: usize, new_len: usize) -> Self {
        debug_assert!(new_len >= old_len, "a grown block remap never shrinks the CFG");
        Self {
            images: Vec::new(),
            loop_headers: FxMap::default(),
            edges: FxMap::default(),
            old_len,
            new_len,
        }
    }

    pub(in crate::v2) fn from_images(images: Vec<BlockImage>, new_len: usize) -> Self {
        let old_len = images.len();
        Self { images, loop_headers: FxMap::default(), edges: FxMap::default(), old_len, new_len }
            .canonical()
    }

    pub(in crate::v2) fn with_loop_header(mut self, old_header: BlockId, new_header: BlockId) -> Self {
        if old_header.0 < self.old_len {
            if self.entry(old_header) == Some(new_header) {
                self.loop_headers.remove(&old_header);
            } else {
                self.loop_headers.insert(old_header, Some(new_header));
            }
        }
        self
    }

    pub(in crate::v2) fn with_dropped_loop_header(mut self, old_header: BlockId) -> Self {
        if old_header.0 < self.old_len {
            if self.entry(old_header).is_none() {
                self.loop_headers.remove(&old_header);
            } else {
                self.loop_headers.insert(old_header, None);
            }
        }
        self
    }

    pub(in crate::v2) fn with_edge(mut self, old: EdgeId, new: EdgeId) -> Self {
        if self.default_edge(old) == Some(new) {
            self.edges.remove(&old);
        } else {
            self.edges.insert(old, Some(new));
        }
        self
    }

    fn canonical(mut self) -> Self {
        let mut loop_headers = std::mem::take(&mut self.loop_headers);
        loop_headers.retain(|&old, new| old.0 < self.old_len && *new != self.entry(old));
        self.loop_headers = loop_headers;
        let mut edges = std::mem::take(&mut self.edges);
        edges.retain(|&old, new| *new != self.default_edge(old));
        self.edges = edges;

        let kept_in_place = self.images.iter().enumerate().all(|(i, &im)| im == BlockImage::Kept(BlockId(i)));
        if kept_in_place && self.new_len >= self.old_len {
            self.images = Vec::new();
        }
        self
    }

    pub(in crate::v2) fn is_identity(&self) -> bool {
        self.images.is_empty()
            && self.loop_headers.is_empty()
            && self.edges.is_empty()
            && self.old_len == self.new_len
    }

    pub(in crate::v2) fn old_len(&self) -> usize {
        self.old_len
    }

    pub(in crate::v2) fn new_len(&self) -> usize {
        self.new_len
    }

    pub(in crate::v2) fn image(&self, b: BlockId) -> BlockImage {
        if self.images.is_empty() {
            return if b.0 < self.old_len { BlockImage::Kept(b) } else { BlockImage::Dropped };
        }
        self.images.get(b.0).copied().unwrap_or(BlockImage::Dropped)
    }

    pub(in crate::v2) fn entry(&self, b: BlockId) -> Option<BlockId> {
        match self.image(b) {
            BlockImage::Kept(n) | BlockImage::Split { entry: n, .. } => Some(n),
            BlockImage::Dropped => None,
        }
    }

    pub(in crate::v2) fn exit(&self, b: BlockId) -> Option<BlockId> {
        match self.image(b) {
            BlockImage::Kept(n) | BlockImage::Split { exit: n, .. } => Some(n),
            BlockImage::Dropped => None,
        }
    }

    fn default_edge(&self, edge: EdgeId) -> Option<EdgeId> {
        self.exit(edge.from).map(|from| EdgeId { from, successor: edge.successor })
    }

    pub(in crate::v2) fn edge(&self, edge: EdgeId) -> Option<EdgeId> {
        if let Some(&mapped) = self.edges.get(&edge) {
            return mapped;
        }
        self.default_edge(edge)
    }

    pub(in crate::v2) fn loop_header(&self, old_header: BlockId) -> Option<BlockId> {
        if let Some(&h) = self.loop_headers.get(&old_header) {
            return h;
        }
        self.entry(old_header)
    }

    pub(in crate::v2) fn compose(&self, next: &BlockRemap) -> Result<BlockRemap, V2Error> {
        if next.old_len() != self.new_len {
            return Err(refuse(Phase::Wave, "block remap composed over a different module"));
        }
        if self.is_identity() {
            return Ok(next.clone());
        }
        if next.is_identity() {
            return Ok(self.clone());
        }
        let images = if self.images.is_empty() && next.images.is_empty() {
            Vec::new()
        } else {
            (0..self.old_len)
                .map(|i| match self.image(BlockId(i)) {
                    BlockImage::Kept(n) => next.image(n),
                    BlockImage::Split { entry, exit } => match (next.entry(entry), next.exit(exit)) {
                        (Some(e), Some(x)) => {
                            if e == x {
                                BlockImage::Kept(e)
                            } else {
                                BlockImage::Split { entry: e, exit: x }
                            }
                        }
                        _ => BlockImage::Dropped,
                    },
                    BlockImage::Dropped => BlockImage::Dropped,
                })
                .collect()
        };
        let mut loop_headers = FxMap::default();
        if !self.loop_headers.is_empty() || !next.loop_headers.is_empty() {
            for i in 0..self.old_len {
                let h = BlockId(i);
                let final_h = match self.loop_headers.get(&h).copied() {
                    Some(None) => None,
                    Some(Some(mid)) => next.loop_header(mid),
                    None => {
                        let Some(mid) = self.entry(h) else { continue };
                        if !next.loop_headers.contains_key(&mid) {
                            continue;
                        }
                        next.loop_header(mid)
                    }
                };
                loop_headers.insert(h, final_h);
            }
        }
        let edges = self.compose_edges(next);
        Ok(Self { images, loop_headers, edges, old_len: self.old_len, new_len: next.new_len }
            .canonical())
    }

    fn compose_edges(&self, next: &Self) -> FxMap<EdgeId, Option<EdgeId>> {
        let mut edges: FxMap<_, _> = self
            .edges
            .iter()
            .map(|(&old, &mid)| (old, mid.and_then(|mid| next.edge(mid))))
            .collect();
        if next.edges.is_empty() {
            return edges;
        }
        if self.images.is_empty() {
            for (&mid, &final_edge) in &next.edges {
                if mid.from.0 < self.old_len {
                    edges.entry(mid).or_insert(final_edge);
                }
            }
            return edges;
        }

        let mut overrides_by_exit: FxMap<_, Vec<_>> = FxMap::default();
        for (&mid, &final_edge) in &next.edges {
            overrides_by_exit.entry(mid.from).or_default().push((mid.successor, final_edge));
        }
        for i in 0..self.old_len {
            let from = BlockId(i);
            if let Some(exit) = self.exit(from)
                && let Some(overrides) = overrides_by_exit.get(&exit)
            {
                for &(successor, final_edge) in overrides {
                    edges.entry(EdgeId { from, successor }).or_insert(final_edge);
                }
            }
        }
        edges
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::v2) struct HostRemap {
    pub values: PostRemap,
    pub blocks: BlockRemap,
}

#[allow(dead_code)]
impl HostRemap {
    pub(in crate::v2) fn identity(values: usize, blocks: usize) -> Self {
        Self { values: PostRemap::identity(values), blocks: BlockRemap::identity(blocks) }
    }

    pub(in crate::v2) fn values_only(values: PostRemap, blocks: usize) -> Self {
        Self { values, blocks: BlockRemap::identity(blocks) }
    }

    pub(in crate::v2) fn grown(
        old_values: usize,
        new_values: usize,
        old_blocks: usize,
        new_blocks: usize,
    ) -> Self {
        Self {
            values: PostRemap::grown(old_values, new_values),
            blocks: BlockRemap::grown(old_blocks, new_blocks),
        }
    }

    pub(in crate::v2) fn is_identity(&self) -> bool {
        self.values.is_identity() && self.blocks.is_identity()
    }

    pub(in crate::v2) fn compose(&self, next: &HostRemap) -> Result<HostRemap, V2Error> {
        Ok(Self {
            values: self.values.compose(&next.values)?,
            blocks: self.blocks.compose(&next.blocks)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_remap_identity_and_growth_are_canonical() {
        let id = BlockRemap::identity(3);
        assert!(id.is_identity());
        assert_eq!((id.old_len(), id.new_len()), (3, 3));
        assert_eq!(id.image(BlockId(0)), BlockImage::Kept(BlockId(0)));
        assert_eq!(id.image(BlockId(2)), BlockImage::Kept(BlockId(2)));
        assert_eq!(id.image(BlockId(3)), BlockImage::Dropped);
        assert_eq!(id.entry(BlockId(1)), Some(BlockId(1)));
        assert_eq!(id.exit(BlockId(1)), Some(BlockId(1)));
        assert_eq!(id.loop_header(BlockId(1)), Some(BlockId(1)));
        let from_kept = BlockRemap::from_images(
            vec![BlockImage::Kept(BlockId(0)), BlockImage::Kept(BlockId(1)), BlockImage::Kept(BlockId(2))],
            3,
        );
        assert_eq!(from_kept, id);
        let grown = BlockRemap::grown(3, 5);
        assert!(!grown.is_identity());
        assert!(grown.images.is_empty() && grown.loop_headers.is_empty());
        assert_eq!(grown.image(BlockId(2)), BlockImage::Kept(BlockId(2)));
        assert_eq!(grown.image(BlockId(3)), BlockImage::Dropped);
        let regrown = grown.compose(&BlockRemap::grown(5, 7)).unwrap();
        assert_eq!(regrown, BlockRemap::grown(3, 7));
        assert_eq!(id.compose(&grown).unwrap(), grown);
        assert_eq!(grown.compose(&BlockRemap::identity(5)).unwrap(), grown);
    }

    #[test]
    fn block_remap_split_drop_and_compose() {
        let r1 = BlockRemap::from_images(
            vec![
                BlockImage::Kept(BlockId(0)),
                BlockImage::Split { entry: BlockId(1), exit: BlockId(3) },
                BlockImage::Dropped,
            ],
            4,
        );
        assert_eq!(r1.entry(BlockId(1)), Some(BlockId(1)));
        assert_eq!(r1.exit(BlockId(1)), Some(BlockId(3)));
        assert_eq!(r1.loop_header(BlockId(1)), Some(BlockId(1)));
        assert_eq!((r1.entry(BlockId(2)), r1.exit(BlockId(2))), (None, None));
        let r2 = BlockRemap::from_images(
            vec![
                BlockImage::Kept(BlockId(0)),
                BlockImage::Split { entry: BlockId(1), exit: BlockId(4) },
                BlockImage::Dropped,
                BlockImage::Split { entry: BlockId(2), exit: BlockId(3) },
            ],
            5,
        );
        let both = r1.compose(&r2).unwrap();
        assert_eq!(both.image(BlockId(0)), BlockImage::Kept(BlockId(0)));
        assert_eq!(both.image(BlockId(1)), BlockImage::Split { entry: BlockId(1), exit: BlockId(3) });
        assert_eq!(both.image(BlockId(2)), BlockImage::Dropped);
        let drop_exit = BlockRemap::from_images(
            vec![
                BlockImage::Kept(BlockId(0)),
                BlockImage::Kept(BlockId(1)),
                BlockImage::Dropped,
                BlockImage::Dropped,
            ],
            2,
        );
        assert_eq!(r1.compose(&drop_exit).unwrap().image(BlockId(1)), BlockImage::Dropped);
        let merge_back = BlockRemap::from_images(
            vec![
                BlockImage::Kept(BlockId(0)),
                BlockImage::Kept(BlockId(1)),
                BlockImage::Dropped,
                BlockImage::Kept(BlockId(1)),
            ],
            2,
        );
        assert_eq!(r1.compose(&merge_back).unwrap().image(BlockId(1)), BlockImage::Kept(BlockId(1)));
        assert!(r1.compose(&BlockRemap::identity(3)).is_err());
    }

    fn edge(from: usize, successor: usize) -> EdgeId {
        EdgeId { from: BlockId(from), successor }
    }

    #[test]
    fn block_remap_edge_overrides_default_exit_and_canonicalizes() {
        let identity = BlockRemap::identity(2);
        let redirected = identity.clone().with_edge(edge(0, 1), edge(1, 0));
        assert!(!redirected.is_identity());
        assert_eq!(redirected.edge(edge(0, 1)), Some(edge(1, 0)));
        assert_eq!(redirected.edge(edge(0, 0)), Some(edge(0, 0)));
        assert_eq!(redirected.with_edge(edge(0, 1), edge(0, 1)), identity);

        let split = BlockRemap::from_images(
            vec![BlockImage::Split { entry: BlockId(0), exit: BlockId(1) }, BlockImage::Dropped],
            2,
        );
        assert_eq!(split.edge(edge(0, 2)), Some(edge(1, 2)));
        assert_eq!(split.edge(edge(1, 0)), None);
        assert_eq!(split.clone().with_edge(edge(0, 2), edge(1, 2)), split);
        assert_eq!(
            split.with_edge(edge(0, 2), edge(0, 0)).edge(edge(0, 2)),
            Some(edge(0, 0))
        );
    }

    #[test]
    fn block_remap_composes_edge_overrides_for_shared_exits() {
        let first = BlockRemap::from_images(
            vec![
                BlockImage::Split { entry: BlockId(0), exit: BlockId(3) },
                BlockImage::Kept(BlockId(3)),
                BlockImage::Dropped,
            ],
            4,
        )
        .with_edge(edge(0, 1), edge(2, 3))
        .with_edge(edge(0, 2), edge(3, 1));
        let next = BlockRemap::grown(4, 5)
            .with_edge(edge(3, 1), edge(4, 0))
            .with_edge(edge(2, 3), edge(1, 0));
        let composed = first.compose(&next).unwrap();
        assert_eq!(composed.edge(edge(0, 1)), Some(edge(1, 0)));
        assert_eq!(composed.edge(edge(0, 2)), Some(edge(4, 0)));
        assert_eq!(composed.edge(edge(1, 1)), Some(edge(4, 0)));
        assert_eq!(composed.edge(edge(1, 0)), Some(edge(3, 0)));
        assert_eq!(composed.edge(edge(2, 3)), None);

        let drop_entry = BlockRemap::from_images(
            vec![
                BlockImage::Dropped,
                BlockImage::Kept(BlockId(0)),
                BlockImage::Kept(BlockId(1)),
                BlockImage::Kept(BlockId(2)),
            ],
            3,
        );
        let composed = first.compose(&drop_entry).unwrap();
        assert_eq!(composed.image(BlockId(0)), BlockImage::Dropped);
        assert_eq!(composed.edge(edge(0, 2)), Some(edge(2, 1)));
    }

    #[test]
    fn block_remap_composes_edge_drops_and_restored_defaults() {
        let first = BlockRemap::grown(3, 4).with_edge(edge(1, 0), edge(3, 1));
        let grown = BlockRemap::grown(4, 5).with_edge(edge(3, 1), edge(4, 0));
        let composed = first.compose(&grown).unwrap();
        assert!(composed.images.is_empty());
        assert_eq!(composed.edge(edge(1, 0)), Some(edge(4, 0)));
        assert_eq!(composed.edge(edge(3, 1)), None);

        let shrink = BlockRemap::from_images(
            vec![
                BlockImage::Kept(BlockId(0)),
                BlockImage::Kept(BlockId(1)),
                BlockImage::Kept(BlockId(2)),
                BlockImage::Dropped,
            ],
            3,
        );
        let dropped = first.compose(&shrink).unwrap();
        assert!(!dropped.is_identity());
        assert_eq!(dropped.exit(BlockId(1)), Some(BlockId(1)));
        assert_eq!(dropped.edge(edge(1, 0)), None);
        let inherited_drop = BlockRemap::grown(2, 3).compose(&dropped).unwrap();
        assert_eq!(inherited_drop.edge(edge(1, 0)), None);

        let redirect = BlockRemap::grown(3, 4)
            .with_edge(edge(1, 0), edge(3, 0))
            .with_edge(edge(1, 1), edge(3, 0));
        let chained = dropped.compose(&redirect).unwrap();
        assert_eq!(chained.edge(edge(1, 0)), None);
        assert_eq!(chained.edge(edge(1, 1)), Some(edge(3, 0)));
        assert_eq!(chained, first.compose(&shrink.compose(&redirect).unwrap()).unwrap());

        let restore = shrink.with_edge(edge(3, 1), edge(1, 0));
        assert_eq!(first.compose(&restore).unwrap(), BlockRemap::identity(3));
    }

    #[test]
    fn block_remap_loop_header_overrides_and_composition() {
        let base = BlockRemap::grown(2, 4).with_loop_header(BlockId(1), BlockId(3));
        assert!(!base.is_identity());
        assert_eq!(base.entry(BlockId(1)), Some(BlockId(1)));
        assert_eq!(base.loop_header(BlockId(1)), Some(BlockId(3)));
        let redundant = BlockRemap::identity(2).with_loop_header(BlockId(1), BlockId(1));
        assert!(redundant.is_identity());
        let rename = BlockRemap::from_images(
            vec![
                BlockImage::Kept(BlockId(0)),
                BlockImage::Kept(BlockId(1)),
                BlockImage::Dropped,
                BlockImage::Kept(BlockId(2)),
            ],
            3,
        );
        let composed = base.compose(&rename).unwrap();
        assert_eq!(composed.loop_header(BlockId(1)), Some(BlockId(2)));
        assert_eq!(composed.entry(BlockId(1)), Some(BlockId(1)));
        let next_override = BlockRemap::grown(3, 5).with_loop_header(BlockId(2), BlockId(4));
        let triple = composed.compose(&next_override).unwrap();
        assert_eq!(triple.loop_header(BlockId(1)), Some(BlockId(4)));
        let via_rhs = BlockRemap::identity(2).compose(&BlockRemap::grown(2, 3).with_loop_header(BlockId(1), BlockId(2))).unwrap();
        assert_eq!(via_rhs.loop_header(BlockId(1)), Some(BlockId(2)));
        let drop_hdr = BlockRemap::from_images(
            vec![
                BlockImage::Kept(BlockId(0)),
                BlockImage::Kept(BlockId(1)),
                BlockImage::Dropped,
                BlockImage::Dropped,
            ],
            2,
        );
        let dropped = base.compose(&drop_hdr).unwrap();
        assert!(!dropped.is_identity());
        assert_eq!(dropped.entry(BlockId(1)), Some(BlockId(1)));
        assert_eq!(dropped.loop_header(BlockId(1)), None);
    }

    #[test]
    fn block_remap_dropped_loop_header_survives_compose() {
        let base = BlockRemap::grown(2, 4).with_loop_header(BlockId(1), BlockId(3));
        let drop_hdr = BlockRemap::from_images(
            vec![
                BlockImage::Kept(BlockId(0)),
                BlockImage::Kept(BlockId(1)),
                BlockImage::Dropped,
                BlockImage::Dropped,
            ],
            2,
        );
        let dropped = base.compose(&drop_hdr).unwrap();
        assert_eq!(dropped.entry(BlockId(1)), Some(BlockId(1)));
        assert_eq!(dropped.loop_header(BlockId(1)), None);

        let rename = BlockRemap::from_images(vec![BlockImage::Kept(BlockId(0)), BlockImage::Kept(BlockId(2))], 3);
        let left_assoc = dropped.compose(&rename).unwrap();
        let right_assoc = base.compose(&drop_hdr.compose(&rename).unwrap()).unwrap();
        assert_eq!(left_assoc, right_assoc);
        assert_eq!(left_assoc.entry(BlockId(1)), Some(BlockId(2)));
        assert_eq!(left_assoc.loop_header(BlockId(1)), None);

        let drop_entry = BlockRemap::from_images(vec![BlockImage::Kept(BlockId(0)), BlockImage::Dropped], 1);
        let both_dropped = dropped.compose(&drop_entry).unwrap();
        assert!(both_dropped.loop_headers.is_empty());
        assert_eq!(both_dropped.entry(BlockId(1)), None);
        assert_eq!(both_dropped.loop_header(BlockId(1)), None);

        let explicit_drop = BlockRemap::identity(2).with_dropped_loop_header(BlockId(1));
        assert!(!explicit_drop.is_identity());
        let via_default = BlockRemap::grown(2, 2).compose(&explicit_drop).unwrap();
        assert_eq!(via_default.entry(BlockId(1)), Some(BlockId(1)));
        assert_eq!(via_default.loop_header(BlockId(1)), None);
        let after_rename = via_default.compose(&rename).unwrap();
        assert_eq!(after_rename.entry(BlockId(1)), Some(BlockId(2)));
        assert_eq!(after_rename.loop_header(BlockId(1)), None);
    }

    #[test]
    fn host_remap_compose_combines_values_and_blocks() {
        let id = HostRemap::identity(4, 3);
        assert!(id.is_identity());
        let h1 = HostRemap::grown(4, 6, 3, 4);
        assert!(!h1.is_identity());
        let v2 = PostRemap::from_compaction(&[0, u32::MAX, 1, 2, 3, 4], &[None, Some(ValueId(0)), None, None, None, None]);
        let b2 = BlockRemap::from_images(
            vec![
                BlockImage::Kept(BlockId(0)),
                BlockImage::Split { entry: BlockId(1), exit: BlockId(4) },
                BlockImage::Kept(BlockId(2)),
                BlockImage::Kept(BlockId(3)),
            ],
            5,
        )
        .with_loop_header(BlockId(1), BlockId(4));
        let h2 = HostRemap { values: v2, blocks: b2 };
        let both = h1.compose(&h2).unwrap();
        assert_eq!(both.values.image(ValueId(1)), Image::Replaced(ValueId(0)));
        assert_eq!(both.values.image(ValueId(3)), Image::Kept(ValueId(2)));
        assert_eq!(both.blocks.image(BlockId(1)), BlockImage::Split { entry: BlockId(1), exit: BlockId(4) });
        assert_eq!(both.blocks.loop_header(BlockId(1)), Some(BlockId(4)));
        assert_eq!(id.compose(&h1).unwrap(), h1);
        assert_eq!(HostRemap::values_only(PostRemap::identity(4), 3), id);
        assert!(h1.compose(&HostRemap::identity(4, 4)).is_err());
        assert!(h1.compose(&HostRemap::identity(6, 3)).is_err());
    }
}
