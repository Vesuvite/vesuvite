#[allow(unused_imports)]
use super::*;

impl State {
    pub(super) fn set_again(&mut self, list: &HostList) {
        self.bound_pipeline = [None; 2];
        self.vb_bound = None;
        self.ib_bound = None;
        self.vb_shadows.clear();
        self.ib_shadow = None;
        if self.topology != 0 {
            self.set_topology(list, self.topology);
        }
        if let Some(backend) = crate::backend::backend() {
            backend.cmd_set_render_targets(list.recording().cmd(), &self.target_views, self.depth_view);
        }
        if !self.viewports.is_empty() {
            viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            scissors(list, &self.scissors);
        }
        if let Some(factor) = self.blend_factor {
            blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil_ref {
            stencil_ref(list, reference);
        }
        if let Some((min, max)) = self.depth_bounds {
            depth_bounds(list, min, max);
        }
    }

    pub(super) fn roots_ref(&self, compute: bool) -> &[Root] {
        if compute { &self.compute_roots } else { &self.graphics_roots }
    }

    pub(super) fn view_heap(&self) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
    }

    pub(super) fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    pub(super) fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => {
                self.heap_of(*handle).map_or(0, |heap| (handle - heap.start) as u32)
            }
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            _ => 0,
        }
    }

    pub(super) fn structure_view_address(&self, compute: bool, slot: u8, dword: u32) -> Option<u64> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        crate::descriptor::view(table + u64::from(dword) * 4)
            .as_ref()
            .and_then(crate::bvh::structure_view)
    }
}
