#[allow(unused_imports)]
use super::*;

pub(super) const RENDER_TARGET: u32 = 0x4;
pub(super) const DEPTH_WRITE: u32 = 0x10;
pub(super) const DEPTH_READ: u32 = 0x20;

pub(super) fn linux_depth_state(
    backend: &dyn vesuvite_gpu_abi::HostBackend,
    image: vesuvite_gpu_abi::ImageId,
    desc: Option<&vesuvite_gpu_abi::DsvDesc>,
) -> u32 {
    const ONE_PLANE: [u32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.format.0 == 0 { backend.image_desc(image).format.0 } else { desc.format.0 };
    let mut needed = 1u32;
    if !ONE_PLANE.contains(&format) {
        needed |= 2;
    }
    if desc.flags & needed == needed { DEPTH_READ } else { DEPTH_WRITE }
}

pub(crate) fn viewports(list: &HostList, viewports: &[Viewport]) {
    if let Some(backend) = crate::backend::backend() {
        backend.cmd_set_viewports(list.unnamed(), viewports);
    }
}

pub(crate) fn scissors(list: &HostList, rects: &[Rect]) {
    if let Some(backend) = crate::backend::backend() {
        backend.cmd_set_scissors(list.unnamed(), rects);
    }
}

#[cfg(test)]
thread_local! {
    static EMITS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn emit_count() -> u32 {
    EMITS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn emit_reset() {
    EMITS.with(|c| c.set(0));
}

#[cfg(test)]
fn count_emit() {
    EMITS.with(|c| c.set(c.get() + 1));
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    #[cfg(test)]
    count_emit();
    if let Some(backend) = crate::backend::backend() {
        backend.cmd_set_blend_factor(list.unnamed(), factor.copied().unwrap_or([0.0; 4]));
    }
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(test)]
    count_emit();
    if let Some(backend) = crate::backend::backend() {
        backend.cmd_set_stencil_ref(list.unnamed(), reference);
    }
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(test)]
    count_emit();
    if let Some(backend) = crate::backend::backend() {
        if backend.capabilities().depth_bounds {
            backend.cmd_set_depth_bounds(list.unnamed(), min, max);
        }
    }
}
