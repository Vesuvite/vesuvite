#[allow(unused_imports)]
use super::*;
use vesuvite_gpu_abi::UpscalerKind;

pub(super) const FFX_DEPTH_INFINITE: u32 = 1 << 4;
const FFX_DYNAMIC_RESOLUTION: u32 = 1 << 6;

pub(super) fn header_type(desc: *const u8) -> u64 {
    // SAFETY: the title passes a description with its header type first.
    unsafe { desc.cast::<u64>().read_unaligned() }
}

pub(super) fn read<T: Copy>(desc: *const u8, offset: usize) -> T {
    // SAFETY: field offset matches `ffx_upscale.h` layout.
    unsafe { desc.add(offset).cast::<T>().read_unaligned() }
}

pub(super) static CONTEXT_REFUSED: vesuvite_core::faults::FaultCounter = vesuvite_core::faults::FaultCounter::new(
    vesuvite_core::faults::FaultKind::Fault,
    "gpu.upscaler",
    "context_refused",
)
.what("a FidelityFX context of the title's that nothing answers");

/// The context flags FSR's shaders are not built for, each by its name; none if they fit.
pub(super) fn fsr_flag_misfit(flags: u32) -> Option<String> {
    const FITS: u32 = FFX_HDR | FFX_DEPTH_INVERTED | FFX_DEPTH_INFINITE | FFX_AUTO_EXPOSURE | FFX_DYNAMIC_RESOLUTION;
    let mut said = Vec::new();
    for (flag, name) in [(FFX_HDR, "HIGH_DYNAMIC_RANGE"), (FFX_DEPTH_INVERTED, "DEPTH_INVERTED")] {
        if flags & flag == 0 {
            said.push(format!("without {name} ({flag:#x})"));
        }
    }
    for (flag, name) in [
        (FFX_DISPLAY_RESOLUTION_MV, "DISPLAY_RESOLUTION_MOTION_VECTORS"),
        (FFX_MV_JITTERED, "MOTION_VECTORS_JITTER_CANCELLATION"),
    ] {
        if flags & flag != 0 {
            said.push(format!("with {name} ({flag:#x})"));
        }
    }
    let unknown = flags & !(FITS | FFX_DISPLAY_RESOLUTION_MV | FFX_MV_JITTERED);
    if unknown != 0 {
        said.push(format!("with flags not known here ({unknown:#x})"));
    }
    (!said.is_empty()).then(|| said.join(", "))
}

/// Said and counted; the title gets a handle that answers nothing.
fn refuse_context(upscaler: u32, why: &str) -> (Option<UpscalerKind>, u32) {
    let nth = CONTEXT_REFUSED.hit();
    if vesuvite_core::faults::should_warn_pow2(nth) {
        tracing::warn!(nth, upscaler = name(upscaler), why, "upscaler: refused the title's FidelityFX context; nothing answers it");
    }
    (None, FFX_ERROR)
}

/// `ffxCreateContext(context, description, allocator)` for the active upscaler.
pub extern "win64" fn create_context(context: *mut *mut c_void, desc: *const u8, _alloc: *const c_void) -> u32 {
    let _zone = vesuvite_tracy::zone!("upscaler: create context");
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != CREATE_UPSCALE {
        once_unknown("create", header_type(desc));
        return FFX_UNKNOWN_DESCTYPE;
    }
    let flags: u32 = read(desc, 0x10);
    let upscaler = upscaler_of(taken());
    let fsr_gen = crate::fsr::generation();
    let mut fsr = None;
    let (kind, code) = match upscaler {
        DLSS => (Some(UpscalerKind::Dlss), FFX_OK),
        FSR if crate::fsr::withdrawn() => {
            let why = crate::fsr::withdrawn_reason().unwrap_or_else(|| "FSR stopped answering".to_owned());
            refuse_context(FSR, &why)
        }
        FSR => match fsr_flag_misfit(flags) {
            None => (Some(UpscalerKind::Fsr), FFX_OK),
            Some(misfit) => {
                let why = format!("no FSR shaders for a context {misfit}");
                let answer = refuse_context(FSR, &why);
                fsr_withdraw(fsr_gen, &why);
                answer
            }
        },
        DITTO => {
            let (made, code) = crate::fsr::create(crate::ffx::Library::Ditto, desc);
            fsr = Some(made);
            (None, code)
        }
        own => refuse_context(own, "the title's own upscaler was chosen"),
    };
    let ctx = Context {
        flags,
        max_render: [read(desc, 0x14), read(desc, 0x18)],
        max_upscale: [read(desc, 0x1C), read(desc, 0x20)],
        feature: Mutex::new(None),
        dispatches: AtomicU64::new(0),
        refused: Mutex::new(None),
        fsr_state: Mutex::new(FsrState::new(fsr_gen)),
        kind,
        fsr,
    };
    tracing::info!(
        upscaler = name(upscaler),
        flags = format_args!("{:#x}", ctx.flags),
        hdr = ctx.flags & FFX_HDR != 0,
        depth_inverted = ctx.flags & FFX_DEPTH_INVERTED != 0,
        auto_exposure = ctx.flags & FFX_AUTO_EXPOSURE != 0,
        max_render = format_args!("{}x{}", ctx.max_render[0], ctx.max_render[1]),
        max_upscale = format_args!("{}x{}", ctx.max_upscale[0], ctx.max_upscale[1]),
        "upscaler: the title made its FidelityFX context"
    );
    // SAFETY: valid title output slot for the context handle.
    unsafe { context.write(Box::into_raw(Box::new(ctx)).cast()) };
    code
}

/// `ffxDestroyContext(context, allocator)`.
pub extern "win64" fn destroy_context(context: *mut *mut c_void, _alloc: *const c_void) -> u32 {
    if context.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: valid title slot holding the handle written by `create_context`.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: handle created by `create_context` and destroyed once.
    drop(unsafe { Box::from_raw(ctx.cast::<Context>()) });
    // SAFETY: valid title slot.
    unsafe { context.write(std::ptr::null_mut()) };
    tracing::debug!("upscaler: the title destroyed its FidelityFX context");
    FFX_OK
}

/// FSR's Halton sequence (`ffx_fsr3upscaler.cpp`).
pub(super) fn halton(index: i32, base: i32) -> f32 {
    let (mut f, mut result) = (1.0f32, 0.0f32);
    let mut current = index;
    while current > 0 {
        f /= base as f32;
        result += f * (current % base) as f32;
        current = (current as f32 / base as f32).floor() as i32;
    }
    result
}

/// `ffxQuery(context, description)` answered by DittoSR's runtime or, for DLSS and FSR, here.
pub extern "win64" fn query(context: *mut *mut c_void, desc: *mut u8) -> u32 {
    if desc.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: title slot holding the handle written by `create_context`.
    let ctx = if context.is_null() { std::ptr::null_mut() } else { unsafe { context.read() } };
    if !ctx.is_null() {
        // SAFETY: live context created by `create_context`.
        let ctx = unsafe { &*ctx.cast::<Context>() };
        if let Some(fsr) = &ctx.fsr
            && let Some(code) = crate::fsr::query(fsr, desc)
        {
            let i = match header_type(desc) {
                QUERY_PHASE_COUNT => 0,
                QUERY_JITTER_OFFSET => 1,
                _ => 2,
            };
            QUERIES[i].fetch_add(1, Relaxed);
            return code;
        }
    }
    let desc = desc.cast_const();
    match header_type(desc) {
        QUERY_PHASE_COUNT => {
            QUERIES[0].fetch_add(1, Relaxed);
            let render: u32 = read(desc, 0x10);
            let display: u32 = read(desc, 0x14);
            let out: *mut i32 = read(desc, 0x18);
            if render == 0 || out.is_null() {
                return FFX_PARAMETER;
            }
            let count = (8.0f32 * (display as f32 / render as f32).powf(2.0)) as i32;
            // SAFETY: valid title out pointer.
            unsafe { out.write(count) };
            FFX_OK
        }
        QUERY_JITTER_OFFSET => {
            QUERIES[1].fetch_add(1, Relaxed);
            let index: i32 = read(desc, 0x10);
            let count: i32 = read(desc, 0x14);
            let (x, y): (*mut f32, *mut f32) = (read(desc, 0x18), read(desc, 0x20));
            if count <= 0 || x.is_null() || y.is_null() {
                return FFX_PARAMETER;
            }
            let i = index.rem_euclid(count) + 1;
            // SAFETY: valid title out pointers.
            unsafe {
                x.write(halton(i, 2) - 0.5);
                y.write(halton(i, 3) - 0.5);
            }
            FFX_OK
        }
        QUERY_GPU_MEMORY => {
            QUERIES[2].fetch_add(1, Relaxed);
            let out: *mut u64 = read(desc, 0x10);
            if out.is_null() {
                return FFX_PARAMETER;
            }
            // SAFETY: `FfxApiEffectMemoryUsage` out struct (total, aliasable).
            unsafe {
                out.write_unaligned(0);
                out.add(1).write_unaligned(0);
            }
            FFX_OK
        }
        other => {
            QUERIES[3].fetch_add(1, Relaxed);
            once_unknown("query", other);
            FFX_UNKNOWN_DESCTYPE
        }
    }
}

pub(super) fn once_unknown(call: &str, kind: u64) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!(call, kind = format_args!("{kind:#x}"), "upscaler: a FidelityFX description of a kind not answered (said once)");
    }
}

pub(super) fn once_failed(what: &str, result: u32) {
    FAILED.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::error!(
            what,
            result = %result_text(result),
            "DLSS: a call failed; the title's upscaled picture is not written (said once; counted)"
        );
    }
}
