//! A window in the private Xvfb that the test's script started, and in no other display.

use std::ffi::{c_char, c_int, c_uint, c_ulong, c_void};
use std::sync::Mutex;

use ash::vk::{self, Handle};

use super::SIDE;

type Dpy = *mut c_void;

static WINDOW: Mutex<Option<(usize, c_ulong)>> = Mutex::new(None);

/// Number and process of the Xvfb on the display that `x-number.sh` drew for this test (`X_NUMBER`, 200 to 299): of no other server, a desktop's among them.
fn the_scripts_own_server() -> Result<(u32, u32), String> {
    let var = |name: &str| std::env::var(name).ok();
    let told = var("X_NUMBER").ok_or("X_NUMBER is not set: run it through soft.sh or card-run-xvfb.sh")?;
    let number = told.parse::<u32>().ok().filter(|n| (200..300).contains(n)).ok_or(format!("X_NUMBER is {told:?}"))?;
    let (display, wayland) = (var("DISPLAY"), var("WAYLAND_DISPLAY"));
    if display != Some(format!(":{number}")) || wayland.is_some() {
        return Err(format!("DISPLAY is {display:?} and WAYLAND_DISPLAY {wayland:?}, the number drawn is {number}"));
    }
    let read = |path: String| std::fs::read_to_string(&path).map(|s| s.trim().to_owned()).map_err(|e| format!("{path}: {e}"));
    let holder = read(format!("/tmp/.X{number}-lock"))?;
    let process = holder.parse::<u32>().map_err(|e| format!("the lock file of :{number} says {holder:?}: {e}"))?;
    match read(format!("/proc/{process}/comm"))? {
        name if name == "Xvfb" => Ok((number, process)),
        name => Err(format!(":{number} is held by {name:?}, process {process}")),
    }
}

/// The layers of Vulkan in this process. One of gamescope would take the surface away from the driver.
pub(super) fn layers_loaded() -> Vec<String> {
    let maps = std::fs::read_to_string("/proc/self/maps").expect("the libraries of this process");
    let mut layers: Vec<_> = maps.lines().filter_map(|l| l.rsplit('/').next()).filter(|f| f.contains(".so") && f.to_lowercase().contains("layer")).map(str::to_owned).collect();
    layers.sort();
    layers.dedup();
    assert!(!maps.to_lowercase().contains("gamescope"), "a library of gamescope is loaded: {layers:?}");
    layers
}

pub(super) fn window_in_xvfb(instance: u64) -> Option<u64> {
    let (number, process) = the_scripts_own_server().unwrap_or_else(|why| panic!("not the private Xvfb: {why}"));
    // SAFETY: Xlib's own signatures; library, connection and window live as long as the process, as the surface needs them.
    let surface = unsafe {
        let x: &'static libloading::Library = Box::leak(Box::new(libloading::Library::new("libX11.so.6").expect("libX11")));
        let threads = x.get::<unsafe extern "C" fn() -> c_int>(b"XInitThreads").expect("XInitThreads")();
        assert_ne!(threads, 0, "Xlib takes no threads");
        let dpy = x.get::<unsafe extern "C" fn(*const c_char) -> Dpy>(b"XOpenDisplay").expect("XOpenDisplay")(std::ptr::null());
        assert!(!dpy.is_null(), ":{number} does not let us in");
        let root = x.get::<unsafe extern "C" fn(Dpy) -> c_ulong>(b"XDefaultRootWindow").expect("XDefaultRootWindow")(dpy);
        type Create = unsafe extern "C" fn(Dpy, c_ulong, c_int, c_int, c_uint, c_uint, c_uint, c_ulong, c_ulong) -> c_ulong;
        let window = x.get::<Create>(b"XCreateSimpleWindow").expect("XCreateSimpleWindow")(dpy, root, 0, 0, SIDE, SIDE, 0, 0, 0);
        x.get::<unsafe extern "C" fn(Dpy, c_ulong) -> c_int>(b"XMapWindow").expect("XMapWindow")(dpy, window);
        x.get::<unsafe extern "C" fn(Dpy, c_int) -> c_int>(b"XSync").expect("XSync")(dpy, 0);
        *WINDOW.lock().unwrap() = Some((dpy as usize, window));
        let entry = Box::leak(Box::new(ash::Entry::load().expect("the loader")));
        let instance = ash::Instance::load(entry.static_fn(), vk::Instance::from_raw(instance));
        let loader = ash::khr::xlib_surface::Instance::new(entry, &instance);
        let info = vk::XlibSurfaceCreateInfoKHR::default().dpy(dpy.cast()).window(window);
        loader.create_xlib_surface(&info, None).expect("a surface")
    };
    println!("SURFACE an Xlib window in the private Xvfb :{number}, process {process}");
    Some(surface.as_raw())
}

/// Gives the test's window another size behind the swapchain's back, as a player does.
pub(super) fn resize_window(side: u32) {
    let (dpy, window) = WINDOW.lock().unwrap().expect("a window");
    // SAFETY: Xlib's own signatures, on the connection and window of `window_in_xvfb`.
    unsafe {
        let x = libloading::Library::new("libX11.so.6").expect("libX11");
        let resize = x.get::<unsafe extern "C" fn(Dpy, c_ulong, c_uint, c_uint) -> c_int>(b"XResizeWindow").expect("XResizeWindow");
        resize(dpy as Dpy, window, side, side);
        x.get::<unsafe extern "C" fn(Dpy, c_int) -> c_int>(b"XSync").expect("XSync")(dpy as Dpy, 0);
    }
}
