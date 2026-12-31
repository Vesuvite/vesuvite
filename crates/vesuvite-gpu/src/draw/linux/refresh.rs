#[allow(unused_imports)]
use super::*;

/// What refreshing a view on a list made of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refresh {
    /// Up to date on the list and recorded under its key, so a cached slot of it needs no refresh again.
    Cached,
    /// Up to date on the list for this draw only.
    Drawable,
    /// No host copy backs the view, so a slot made of it earlier must not be drawn.
    Failed,
}

impl Refresh {
    /// A refresh that completed: recordable only under a real key.
    fn keyed(key: u64) -> Self {
        if key != 0 { Refresh::Cached } else { Refresh::Drawable }
    }

    /// This refresh, no longer cacheable without a key.
    fn under(self, key: u64) -> Self {
        if self == Refresh::Cached && key == 0 { Refresh::Drawable } else { self }
    }
}

impl State {
    pub(super) fn refresh_view(&mut self, list: &HostList, key: u64, view: &crate::descriptor::View, stores: bool) -> Refresh {
        use crate::descriptor::View;
        match view {
            View::Sampler(_)
            | View::ConsoleSampler(_)
            | View::Constant(0, _)
            | View::Constant(_, 0)
            | View::Shader(0, _)
            | View::Unordered(0, _, _) => return Refresh::Cached,
            _ => {}
        }
        if key != 0 && self.has_refreshed(key, stores) {
            return Refresh::Cached;
        }
        let _t = DumpTimer::start(&DUMP_REFRESH_VIEW_NS);
        let dumping = _t.0.is_some();
        if dumping {
            DUMP_REFRESH_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        if let View::Constant(addr, size) = view {
            dump_count(dumping, DumpCount::RefreshConstant, 1);
            if let Some(s) = self.memo.find(*addr, u64::from(*size)) {
                let len = u64::from(*size).min(s.left(*addr));
                if len > 0 {
                    s.refresh(list, *addr, len, Ask::sized(Who::TableCbv, len));
                }
            }
            if key != 0 {
                self.seen_refresh.insert(key, true);
            }
            return Refresh::keyed(key);
        }
        if let Some((shadow, addr, len)) = crate::descriptor::host::buffer_copy(view) {
            dump_count(dumping, DumpCount::RefreshBuffer, 1);
            let uav = refresh_copy(list, view, &shadow, addr, len, stores, None);
            if key != 0 {
                self.seen_refresh.insert(key, !uav || stores);
            }
            return Refresh::keyed(key);
        }
        let kind = if matches!(view, View::Placed(..)) { DumpCount::RefreshPlaced } else { DumpCount::RefreshTexture };
        dump_count(dumping, kind, 1);
        let placed = crate::descriptor::host::placed_texture(view);
        let shown = placed.as_ref().map_or(view, crate::descriptor::host::PlacedView::view);
        let refreshed = match shown {
            View::Shader(r, _) | View::Unordered(r, _, _) if *r != 0 => {
                let side = crate::descriptor::host::TextureSide::of(shown, placed.is_some());
                refresh_texture(list, shown, placed.as_ref().and_then(crate::descriptor::host::PlacedView::guard), &side)
            }
            View::Placed(_, resource, _) if resource[0] != 1 && crate::texevents::takes(view) => Refresh::Cached,
            _ => Refresh::Failed,
        }
        .under(key);
        if refreshed == Refresh::Cached {
            self.seen_refresh.insert(key, true);
        }
        refreshed
    }

    /// Whether what the list refreshed for record `key` is enough for a stage that stores, or with `stores` false for one that reads.
    #[inline]
    pub(super) fn has_refreshed(&self, key: u64, stores: bool) -> bool {
        self.seen_refresh.get(&key).is_some_and(|&done| done || !stores)
    }
}

#[cfg(test)]
impl State {
    /// Has `list` use the view recorded at `handle`, as a bind of a table that holds it does.
    pub(crate) fn test_use_view(&mut self, list: &HostList, handle: u64) {
        let (key, view) = crate::descriptor::view_with_key(handle, false);
        let used = self.refresh_view(list, key, &view.expect("a view"), true);
        assert_ne!(used, Refresh::Failed);
    }
}

/// Refreshes `len` bytes at `addr` of `shadow` for a buffer view, a table's unless `who` asks, noting a store view's writes: whether the view is unordered.
pub(super) fn refresh_copy(
    list: &HostList,
    view: &crate::descriptor::View,
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    addr: u64,
    len: u64,
    stores: bool,
    who: Option<Who>,
) -> bool {
    use crate::descriptor::View;
    let uav = matches!(view, View::Unordered(..) | View::Placed(true, ..));
    let who = who.unwrap_or(if uav { Who::TableUav } else { Who::TableSrv });
    if shadow.only_held() {
        shadow.owned_use(list, addr, len, Ask::sized(who, len));
    } else {
        shadow.refresh(list, addr, len, Ask::sized(who, len));
    }
    if uav && stores {
        shadow.gpu_writes(list, addr, len);
    } else {
        crate::heapfeed::history::list_reads(addr, len);
    }
    uav
}

/// Has `list` use the host copy `side` names for texture view `shown`: cached when that use is complete enough to skip next time, failed when no copy backs the view.
pub(super) fn refresh_texture(
    list: &HostList,
    shown: &crate::descriptor::View,
    guard: Option<&crate::resource::PlacedRef>,
    side: &crate::descriptor::host::TextureSide,
) -> Refresh {
    refresh_texture_with(list, shown, guard, side, crate::texture::alias)
}

/// [`refresh_texture`] with `alias_fn` for the copy into a texture made for placed views: `side.alias` goes into `shown`'s.
pub(super) fn refresh_texture_with(
    list: &HostList,
    shown: &crate::descriptor::View,
    guard: Option<&crate::resource::PlacedRef>,
    side: &crate::descriptor::host::TextureSide,
    alias_fn: impl FnOnce(&HostList, This, This) -> bool,
) -> Refresh {
    use crate::descriptor::View;
    if let Some(guard) = guard {
        list.retain_arc(guard.as_arc());
    }
    match shown {
        View::Shader(r, _) if *r != 0 => {
            let this = *r as This;
            if let Some(source) = side.alias
                && !alias_fn(list, this, source as This)
            {
                return Refresh::Failed;
            }
            let Some(copy) = &side.copy else { return Refresh::Failed };
            list.uses(this, copy, 0x40 | 0x80);
            if let Some(twin) = &side.twin {
                list.stencil_shader_reads(copy, twin, side.shows_twin);
            }
            if side.alias.is_none() { Refresh::Cached } else { Refresh::Drawable }
        }
        View::Unordered(r, _, words) if *r != 0 => {
            let Some(copy) = &side.copy else { return Refresh::Failed };
            list.uses(*r as This, copy, 0x8);
            if let Some(twin) = &side.twin {
                list.holds_twin(twin);
                if twin.stencil.tracked() && crate::resource::stencil_home::uav_names_stencil(words.as_ref()) {
                    list.stencil_shader_writes(copy, twin);
                }
                return Refresh::Drawable;
            }
            Refresh::Cached
        }
        _ => Refresh::Failed,
    }
}

#[cfg(test)]
mod refresh_outcome_tests {

    use super::*;
    use vesuvite_gpu_abi::CmdListHandle;

    #[test]
    fn texture_view_with_no_host_copy_fails_its_refresh() {
        let list = HostList::new(CmdListHandle::from_parts(0x7e58, 1));
        let missing = crate::descriptor::host::TextureSide::default();
        for shown in [crate::descriptor::View::Shader(0x5D00_0000, None), crate::descriptor::View::Unordered(0x5D00_0000, 0, None)] {
            assert_eq!(refresh_texture(&list, &shown, None, &missing), Refresh::Failed, "{shown:?}");
        }
    }

    #[test]
    fn a_keyless_refresh_is_drawable_but_never_cached() {
        assert_eq!(Refresh::keyed(7), Refresh::Cached);
        assert_eq!(Refresh::keyed(0), Refresh::Drawable);
        assert_eq!(Refresh::Cached.under(0), Refresh::Drawable);
        assert_eq!(Refresh::Cached.under(7), Refresh::Cached);
        assert_eq!(Refresh::Failed.under(0), Refresh::Failed);
        assert_eq!(Refresh::Drawable.under(7), Refresh::Drawable);
    }

    #[test]
    fn placed_buffer_without_shadow_backing_fails_refresh_and_is_not_cached() {
        let mut state = State::default();
        let list = HostList::new(CmdListHandle::from_parts(0x7e59, 1));
        let mut resource = [0u32; 14];
        resource[0] = 1;
        resource[4] = 256;
        let mut desc = [0u32; 16];
        desc[10] = 0x1000;
        desc[11] = 0x7e59;
        for unordered in [false, true] {
            let view = crate::descriptor::View::Placed(unordered, resource, desc);
            let key = 42 + u64::from(unordered);
            assert_eq!(state.refresh_view(&list, key, &view, false), Refresh::Failed);
            assert!(!state.seen_refresh.contains_key(&key));
        }
    }

    #[test]
    fn aliased_shader_texture_fails_refresh_when_alias_copy_fails() {
        let list = HostList::new(CmdListHandle::from_parts(0x7e5a, 1));
        let shape = vesuvite_gpu_abi::ImageShape {
            mips: 1,
            layers: 1,
            guest_planes: 1,
            host_aspects: vesuvite_gpu_abi::HostAspects::Color,
            split_ds_layouts: false,
        };
        let copy = crate::resource::HostTexture::test_with_shape(
            vesuvite_gpu_abi::ImageId::from_parts(0x7e5a, 1),
            shape,
            crate::barriers::LAYOUT_COMMON,
        );
        let side = crate::descriptor::host::TextureSide {
            cast: false,
            image: Some(copy.image),
            copy: Some(std::sync::Arc::clone(&copy)),
            twin: None,
            shows_twin: false,
            alias: Some(0x5D00_1000),
        };
        let shown = crate::descriptor::View::Shader(0x5D00_2000, None);
        let refs_before = std::sync::Arc::strong_count(&copy);
        let mut saw_pair = None;
        let failed = refresh_texture_with(&list, &shown, None, &side, |_, dst, src| {
            saw_pair = Some((dst as usize, src as usize));
            false
        });
        assert_eq!(failed, Refresh::Failed);
        assert_eq!(saw_pair, Some((0x5D00_2000, 0x5D00_1000)));
        assert_eq!(std::sync::Arc::strong_count(&copy), refs_before);

        let ok = refresh_texture_with(&list, &shown, None, &side, |_, _, _| true);
        assert_eq!(ok, Refresh::Drawable);
        assert!(std::sync::Arc::strong_count(&copy) > refs_before);
    }
}
