//! A Vulkan driver made of answers, for tests without a card: it makes handles, lends memory of the process and writes down what is recorded.
//!
//! What it does not know it does not have: `ash` then stops at the call and names it. It runs nothing, so it says nothing about pictures.

use std::cell::Cell;
use std::ffi::{CStr, c_char};

use ash::vk;

use crate::VulkanBackend;
use crate::instance::WindowSurfaceDesc;

/// A function of the driver without its signature.
macro_rules! erased {
    ($f:expr) => {{
        let f = $f;
        // SAFETY: function pointers are of one size; the caller casts it back by its name.
        unsafe { std::mem::transmute::<_, unsafe extern "system" fn()>(f) }
    }};
}

mod answers;
mod calls;

pub(crate) use calls::said;

thread_local! {
    static HERE: Cell<bool> = const { Cell::new(false) };
}

/// The mock's entry while [`backend`] makes one on this thread.
pub(crate) fn entry() -> Option<ash::Entry> {
    // SAFETY: the mock answers for every name it gives out.
    HERE.get().then(|| unsafe { ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: of_instance }) })
}

/// A whole backend above the mock.
pub(crate) fn backend() -> VulkanBackend {
    HERE.set(true);
    let made = VulkanBackend::new(WindowSurfaceDesc::Headless);
    HERE.set(false);
    made.unwrap_or_else(|e| panic!("the mock driver answers too little for a backend: {e}"))
}

fn find(name: &CStr) -> vk::PFN_vkVoidFunction {
    let name = name.to_str().ok()?;
    match name {
        "vkGetInstanceProcAddr" => Some(erased!(of_instance as vk::PFN_vkGetInstanceProcAddr)),
        "vkGetDeviceProcAddr" => Some(erased!(of_device as vk::PFN_vkGetDeviceProcAddr)),
        _ => answers::find(name).or_else(|| calls::find(name)),
    }
}

unsafe extern "system" fn of_instance(_: vk::Instance, name: *const c_char) -> vk::PFN_vkVoidFunction {
    // SAFETY: a name of the caller's, ended by 0.
    find(unsafe { CStr::from_ptr(name) })
}

unsafe extern "system" fn of_device(_: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
    // SAFETY: as above.
    find(unsafe { CStr::from_ptr(name) })
}
