#[allow(unused_imports)]
use super::*;
use vesuvite_gpu_abi::{UpscalerCamera, UpscalerKind};

static EXPOSURE_FAILED: vesuvite_core::faults::FaultCounter = vesuvite_core::faults::FaultCounter::new(
    vesuvite_core::faults::FaultKind::Fault,
    "gpu.dlss",
    "exposure_input_failed",
)
.what("DLSS dispatch refused: supplied exposure image failed alias or had no host image");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExposurePlan {
    Auto,
    /// Neither a texture nor auto exposure: FSR reads 0, which counts as 1.
    Zero,
    Texture { image: vesuvite_gpu_abi::ImageId, auto_exposure: bool },
    Refused,
}

fn plan_exposure(
    resource: This,
    ctx_flags: u32,
    resolve: impl FnOnce(This) -> Option<vesuvite_gpu_abi::ImageId>,
) -> ExposurePlan {
    match optional_input_image_with(resource, resolve) {
        OptionalInput::Absent => ExposurePlan::Auto,
        OptionalInput::Ready(image) => ExposurePlan::Texture {
            image,
            auto_exposure: ctx_flags & FFX_AUTO_EXPOSURE != 0,
        },
        OptionalInput::Failed => ExposurePlan::Refused,
    }
}

static FSR_REFUSED: vesuvite_core::faults::FaultCounter =
    vesuvite_core::faults::FaultCounter::new(vesuvite_core::faults::FaultKind::Fault, "gpu.fsr", "dispatch_refused")
        .what("FSR dispatch refused: nothing was recorded, and the next one starts the history anew");

static FSR_MASK_FAILED: vesuvite_core::faults::FaultCounter =
    vesuvite_core::faults::FaultCounter::new(vesuvite_core::faults::FaultKind::Fault, "gpu.fsr", "mask_input_failed")
        .what("FSR dispatch refused: a mask was given but failed alias or had no host image");

static UNANSWERED: vesuvite_core::faults::FaultCounter =
    vesuvite_core::faults::FaultCounter::new(vesuvite_core::faults::FaultKind::Fault, "gpu.upscaler", "dispatch_unanswered")
        .what("a dispatch of a FidelityFX context that nothing answers");

#[derive(Clone, Copy, PartialEq, Eq)]
enum RefusalKind {
    Permanent,
    Backend,
    Passing,
}

fn fsr_error_kind(err: &vesuvite_gpu_abi::BackendError) -> RefusalKind {
    if matches!(err, vesuvite_gpu_abi::BackendError::Unsupported(_)) || err.is_for_good() {
        RefusalKind::Permanent
    } else {
        RefusalKind::Backend
    }
}

fn record_fsr_failure(ctx: &Context, reason: &str, kind: RefusalKind, rescue: bool) {
    if rescue {
        return;
    }
    let withdraw = {
        let mut s = ctx.fsr_state.lock().unwrap_or_else(|e| e.into_inner());
        s.black = s.black.saturating_add(1);
        if kind != RefusalKind::Passing {
            s.hard = s.hard.saturating_add(1);
        }
        let hit = kind == RefusalKind::Permanent
            || s.hard >= crate::fsr::UNWRITTEN_LIMIT
            || s.black >= crate::fsr::PASSING_LIMIT;
        hit.then_some(s.generation)
    };
    if let Some(generation) = withdraw {
        fsr_withdraw(generation, reason);
    }
}

fn refuse_fsr_with(ctx: &Context, why: std::fmt::Arguments<'_>, reason: &str, kind: RefusalKind, rescue: bool) {
    SKIPPED.fetch_add(1, Relaxed);
    let nth = FSR_REFUSED.hit();
    if vesuvite_core::faults::should_warn_pow2(nth) {
        tracing::warn!(nth, why = %why, "FSR: refused a dispatch; the title's upscaled picture is not written");
    }
    record_fsr_failure(ctx, reason, kind, rescue);
}

fn refuse_fsr(ctx: &Context, why: &str, kind: RefusalKind, rescue: bool) {
    refuse_fsr_with(ctx, format_args!("{why}"), why, kind, rescue);
}

enum FsrCreateFail {
    Failed { log: String, reason: String, kind: RefusalKind },
    Waiting(String),
}

/// Why FSR cannot run at these sizes and this motion vector scale; `upscale` with 0x0 resolved.
fn fsr_misfit(ctx: &Context, render: [u32; 2], upscale: [u32; 2], scale: [f32; 2]) -> Option<&'static str> {
    let empty = |size: [u32; 2]| size.contains(&0);
    let beyond = |size: [u32; 2], most: [u32; 2]| size[0] > most[0] || size[1] > most[1];
    if empty(render) {
        Some("a side of the render size is 0")
    } else if beyond(render, ctx.max_render) {
        Some("the render size is more than the context's maximum")
    } else if empty(upscale) {
        Some("a side of the output size is 0")
    } else if beyond(upscale, ctx.max_upscale) {
        Some("the output size is more than the context's maximum")
    } else if !scale.iter().all(|s| s.is_finite()) {
        Some("the motion vector scale is not finite")
    } else {
        None
    }
}

/// FSR's exposure: under auto exposure the title's is not even looked at.
fn plan_fsr_exposure(
    resource: This,
    ctx_flags: u32,
    resolve: impl FnOnce(This) -> Option<vesuvite_gpu_abi::ImageId>,
) -> ExposurePlan {
    if ctx_flags & FFX_AUTO_EXPOSURE != 0 {
        return ExposurePlan::Auto;
    }
    match optional_input_image_with(resource, resolve) {
        OptionalInput::Absent => ExposurePlan::Zero,
        OptionalInput::Ready(image) => ExposurePlan::Texture { image, auto_exposure: false },
        OptionalInput::Failed => ExposurePlan::Refused,
    }
}

/// FSR's masks, reactive before transparency; err names the mask that has no image of ours.
fn fsr_masks(list: &crate::host::HostList, desc: *const u8) -> Result<[Option<vesuvite_gpu_abi::ImageId>; 2], &'static str> {
    let mut masks = [None; 2];
    for (mask, (offset, input)) in masks.iter_mut().zip([(0xD8, "reactive mask"), (0x108, "transparency mask")]) {
        let resource = read::<usize>(desc, offset) as This;
        *mask = match optional_input_image_with(resource, |res| input_image(list, res)) {
            OptionalInput::Absent => None,
            OptionalInput::Ready(image) => Some(image),
            OptionalInput::Failed => {
                SKIPPED.fetch_add(1, Relaxed);
                if FSR_MASK_FAILED.hit() == 1 {
                    tracing::warn!(
                        input,
                        resource = format_args!("{:#x}", resource as usize),
                        "FSR: refused a dispatch because a mask it was given failed alias or had no host image (said once; counted)"
                    );
                }
                return Err(input);
            }
        };
    }
    Ok(masks)
}

/// In render pixels, before any switch of the upscaler's.
fn title_jitter(desc: *const u8) -> [f32; 2] {
    [read(desc, 0x168), read(desc, 0x16C)]
}

/// The title's own words: `VSV_DLSS_JITTER` turns the upscaler's jitter only.
fn for_frame_generation(desc: *const u8, ctx_flags: u32, reset: bool) -> crate::dlssfg::Dispatched {
    crate::dlssfg::Dispatched {
        depth: read::<usize>(desc, 0x48) as This,
        vectors: read::<usize>(desc, 0x78) as This,
        render: [read(desc, 0x178), read(desc, 0x17C)],
        upscale: [read(desc, 0x180), read(desc, 0x184)],
        vectors_scale: [read(desc, 0x170), read(desc, 0x174)],
        jitter: title_jitter(desc),
        reset,
        planes: [read(desc, 0x19C), read(desc, 0x1A0)],
        fov: read(desc, 0x1A4),
        depth_inverted: ctx_flags & FFX_DEPTH_INVERTED != 0,
        vectors_jittered: ctx_flags & FFX_MV_JITTERED != 0,
        vectors_at_output: ctx_flags & FFX_DISPLAY_RESOLUTION_MV != 0,
    }
}

fn title_camera(desc: *const u8) -> UpscalerCamera {
    UpscalerCamera {
        near: read(desc, 0x19C),
        far: read(desc, 0x1A0),
        fov: read(desc, 0x1A4),
        metres: read(desc, 0x1A8),
    }
}

/// A picture of the title's as the title describes it, told from our tables alone: DLSS looks at no mask, so one may point anywhere.
struct Picture(This);

impl std::fmt::Display for Picture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.is_null() {
            return f.write_str("not given");
        }
        match crate::resource::standing_extent(self.0) {
            Some(Some((_, _, words))) => write!(f, "{}x{} format {}", words[4], words[6], words[8]),
            Some(None) => f.write_str("given, no texture of a known layout"),
            None if crate::shadow::is_buffer(self.0 as usize) => f.write_str("given, no texture of a known layout"),
            None => f.write_str("given, not known to us"),
        }
    }
}

/// All the title gives an upscaler, once a run; `passed`: the jitter behind `VSV_DLSS_JITTER`.
fn say_first(ctx: &Context, desc: *const u8, passed: [f32; 2]) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if SAID.load(Relaxed) || SAID.swap(true, Relaxed) {
        return;
    }
    let picture = |offset: usize| Picture(read::<usize>(desc, offset) as This);
    let (jitter, scale) = (title_jitter(desc), read::<[f32; 2]>(desc, 0x170));
    let (render, upscale) = (read::<[u32; 2]>(desc, 0x178), read::<[u32; 2]>(desc, 0x180));
    let camera = title_camera(desc);
    tracing::info!(
        upscaler = ctx.name(),
        context_flags = format_args!("{:#x}", ctx.flags),
        max_render = format_args!("{}x{}", ctx.max_render[0], ctx.max_render[1]),
        max_upscale = format_args!("{}x{}", ctx.max_upscale[0], ctx.max_upscale[1]),
        list = format_args!("{:#x}", read::<usize>(desc, 0x10)),
        color = %picture(0x18),
        depth = %picture(0x48),
        motion_vectors = %picture(0x78),
        exposure = %picture(0xA8),
        reactive = %picture(0xD8),
        transparency = %picture(0x108),
        output = %picture(0x138),
        jitter = format_args!("{} {}", jitter[0], jitter[1]),
        jitter_passed = format_args!("{} {}", passed[0], passed[1]),
        motion_scale = format_args!("{} {}", scale[0], scale[1]),
        render = format_args!("{}x{}", render[0], render[1]),
        upscale = format_args!("{}x{}", upscale[0], upscale[1]),
        sharpen = read::<u8>(desc, 0x188),
        sharpness = read::<f32>(desc, 0x18C),
        frame_ms = read::<f32>(desc, 0x190),
        pre_exposure = read::<f32>(desc, 0x194),
        reset = read::<u8>(desc, 0x198),
        near = camera.near,
        far = camera.far,
        fov = camera.fov,
        metres = camera.metres,
        flags = format_args!("{:#x}", read::<u32>(desc, 0x1AC)),
        "upscaler: the title's first upscaler dispatch"
    );
}

/// `ffxDispatch(context, description)` answered by the upscaler the context was made for.
pub extern "win64" fn dispatch(context: *mut *mut c_void, desc: *const u8) -> u32 {
    let _zone = vesuvite_tracy::zone!("upscaler: evaluate");
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != DISPATCH_UPSCALE {
        once_unknown("dispatch", header_type(desc));
        return FFX_UNKNOWN_DESCTYPE;
    }
    // SAFETY: title slot holding the handle written by `create_context`.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: live context created by `create_context`.
    let ctx = unsafe { &*ctx.cast::<Context>() };
    if ctx.kind.is_none() && ctx.fsr.is_none() {
        let nth = UNANSWERED.hit();
        if vesuvite_core::faults::should_warn_pow2(nth) {
            tracing::warn!(nth, "upscaler: refused a dispatch of a FidelityFX context that nothing answers");
        }
        return FFX_ERROR;
    }
    let (by_dlss, by_fsr) = (ctx.kind == Some(UpscalerKind::Dlss), ctx.kind == Some(UpscalerKind::Fsr));
    let mut rescue = false;
    if by_fsr {
        let generation = ctx.fsr_state.lock().unwrap_or_else(|e| e.into_inner()).generation;
        if crate::fsr::is_withdrawn(generation) {
            if !crate::fsr::reset_stuck() {
                ctx.dispatches.fetch_add(1, Relaxed);
                SKIPPED.fetch_add(1, Relaxed);
                return FFX_ERROR;
            }
            let tick = {
                let mut s = ctx.fsr_state.lock().unwrap_or_else(|e| e.into_inner());
                let tick = s.rescue_tick;
                s.rescue_tick = tick.wrapping_add(1);
                tick
            };
            if !tick.is_multiple_of(crate::fsr::RESCUE_STRIDE) {
                ctx.dispatches.fetch_add(1, Relaxed);
                SKIPPED.fetch_add(1, Relaxed);
                return FFX_ERROR;
            }
            rescue = true;
        }
    }
    let title_list = read::<usize>(desc, 0x10) as This;
    let resource = |offset: usize| read::<usize>(desc, offset) as This;
    let (color, depth, vectors, exposure, out) =
        (resource(0x18), resource(0x48), resource(0x78), resource(0xA8), resource(0x138));
    let mut jitter = title_jitter(desc);
    let negate_jitter = by_dlss && BACKEND_NEGATE_JITTER.load(Relaxed);
    if negate_jitter {
        jitter = [-jitter[0], -jitter[1]];
    }
    let scale: [f32; 2] = [read(desc, 0x170), read(desc, 0x174)];
    let render: [u32; 2] = [read(desc, 0x178), read(desc, 0x17C)];
    let mut upscale: [u32; 2] = [read(desc, 0x180), read(desc, 0x184)];
    if by_fsr && upscale == [0, 0] {
        upscale = ctx.max_upscale;
    }
    let frame_ms: f32 = read(desc, 0x190);
    let camera = title_camera(desc);
    let pre_exposure: f32 = read(desc, 0x194);
    let reset = read::<u8>(desc, 0x198) != 0;
    let dispatch_flags: u32 = read(desc, 0x1AC);
    if dispatch_flags != 0 && ctx.fsr.is_none() {
        static SAID: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
        if !SAID[usize::from(by_fsr)].swap(true, Relaxed) {
            let name = ctx.name();
            tracing::warn!(flags = format_args!("{dispatch_flags:#x}"), "{name}: a dispatch has FidelityFX flags {name} has no input for (said once)");
        }
    }
    for (i, v) in render.iter().chain(&upscale).enumerate() {
        SIZES[i].store(*v, Relaxed);
    }
    {
        let mut j = JITTER.lock().unwrap_or_else(|e| e.into_inner());
        let j = j.get_or_insert([f32::MAX, f32::MIN, f32::MAX, f32::MIN]);
        *j = [j[0].min(jitter[0]), j[1].max(jitter[0]), j[2].min(jitter[1]), j[3].max(jitter[1])];
    }
    say_first(ctx, desc, jitter);
    #[cfg(feature = "diagnostics")]
    asked(
        Asked {
            resources: [color, depth, vectors, exposure, out].map(|r| r as usize),
            sizes: [render[0], render[1], upscale[0], upscale[1]],
            reset,
            sound: [pre_exposure.is_finite() && pre_exposure > 0.0, frame_ms.is_finite() && frame_ms > 0.0],
        },
        pre_exposure,
        frame_ms,
    );
    if let Some(fsr) = &ctx.fsr {
        return crate::fsr::dispatch(fsr, ctx.flags, desc, title_list);
    }
    let Some(backend) = crate::backend::backend().filter(|_| by_fsr || BACKEND_READY.load(Relaxed)) else {
        if by_fsr {
            refuse_fsr(ctx, "there is no backend", RefusalKind::Permanent, rescue);
        }
        return FFX_ERROR;
    };
    let dispatch = ctx.dispatches.fetch_add(1, Relaxed).wrapping_add(1);
    if by_fsr && let Some(why) = fsr_misfit(ctx, render, upscale, scale) {
        refuse_fsr(
            ctx,
            &format!(
                "{why}: render {}x{} of {}x{}, output {}x{} of {}x{}, motion vector scale {} {}",
                render[0], render[1], ctx.max_render[0], ctx.max_render[1],
                upscale[0], upscale[1], ctx.max_upscale[0], ctx.max_upscale[1],
                scale[0], scale[1],
            ),
            RefusalKind::Passing,
            rescue,
        );
        return FFX_ERROR;
    }
    let mut code = FFX_ERROR;
    let mut ran = false;
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        let rec = list.recording();
        let found = (
            input_image(list, color),
            input_image(list, depth),
            input_image(list, vectors),
            output_image(list, out),
        );
        let (Some(color), Some(depth), Some(vectors), Some(out)) = found else {
            if by_fsr {
                let lacks = [("colour", found.0), ("depth", found.1), ("motion vectors", found.2), ("output", found.3)]
                    .into_iter()
                    .filter_map(|(what, image)| image.is_none().then_some(what))
                    .collect::<Vec<_>>();
                refuse_fsr(ctx, &format!("no host image for {}", lacks.join(", ")), RefusalKind::Passing, rescue);
                return;
            }
            SKIPPED.fetch_add(1, Relaxed);
            return;
        };
        let resolve = |res| input_image(list, res);
        let plan = if by_fsr {
            plan_fsr_exposure(exposure, ctx.flags, resolve)
        } else {
            plan_exposure(exposure, ctx.flags, resolve)
        };
        let (exposure, auto_exposure) = match plan {
            ExposurePlan::Zero => {
                NO_EXPOSURE.fetch_add(1, Relaxed);
                (None, false)
            }
            ExposurePlan::Refused if by_fsr => {
                refuse_fsr(ctx, "the exposure given failed alias or had no host image", RefusalKind::Passing, rescue);
                return;
            }
            ExposurePlan::Auto => {
                NO_EXPOSURE.fetch_add(1, Relaxed);
                (None, true)
            }
            ExposurePlan::Texture { image, auto_exposure } => (Some(image), auto_exposure),
            ExposurePlan::Refused => {
                SKIPPED.fetch_add(1, Relaxed);
                let nth = EXPOSURE_FAILED.hit();
                if vesuvite_core::faults::should_warn_pow2(nth) {
                    tracing::warn!(
                        nth,
                        exposure = format_args!("{:#x}", exposure as usize),
                        "DLSS: refused dispatch because supplied exposure image failed alias or had no host image"
                    );
                }
                return;
            }
        };
        let [reactive, transparency] = if by_fsr {
            match fsr_masks(list, desc) {
                Ok(masks) => masks,
                Err(input) => {
                    record_fsr_failure(ctx, &format!("{input} failed alias or had no host image"), RefusalKind::Passing, rescue);
                    return;
                }
            }
        } else {
            // Not resolved for DLSS, which reads none: one without a picture of ours must not refuse its dispatch.
            [None, None]
        };
        let wanted_render = [ctx.max_render[0].max(render[0]), ctx.max_render[1].max(render[1])];
        let mut made_here = false;
        let (feature, old, create_fail) = {
            let mut slot = ctx.feature.lock().unwrap_or_else(|e| e.into_inner());
            let fits = slot.as_ref().is_some_and(|f| {
                f.output == upscale
                    && render[0] <= f.render[0]
                    && render[1] <= f.render[1]
                    && (f.auto_exposure || !auto_exposure)
            });
            let asked = (wanted_render, upscale, auto_exposure);
            let mut refused = ctx.refused.lock().unwrap_or_else(|e| e.into_inner());
            if fits {
                (slot.clone(), None, None)
            } else if !by_fsr && refused.as_ref().is_some_and(|r| r.key == asked) {
                (None, slot.take(), None)
            } else {
                let (try_now, seen, skip_why) = if by_fsr {
                    if rescue {
                        (true, 1, None)
                    } else {
                        match refused.as_mut() {
                            Some(r) if r.key == asked => {
                                r.seen = r.seen.saturating_add(1);
                                (r.seen.is_power_of_two(), r.seen, Some(r.why.clone()))
                            }
                            _ => {
                                *refused = None;
                                (true, 1, None)
                            }
                        }
                    }
                } else {
                    (true, 1, None)
                };
                if !try_now {
                    (None, slot.take(), Some(FsrCreateFail::Waiting(skip_why.unwrap_or_default())))
                } else {
                    made_here = true;
                    let create_desc = vesuvite_gpu_abi::UpscalerCreateDesc {
                        kind: if by_fsr { UpscalerKind::Fsr } else { UpscalerKind::Dlss },
                        render_width: wanted_render[0],
                        render_height: wanted_render[1],
                        output_width: upscale[0],
                        output_height: upscale[1],
                        hdr: ctx.flags & FFX_HDR != 0,
                        depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
                        auto_exposure,
                        mv_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                        depth_infinite: ctx.flags & FFX_DEPTH_INFINITE != 0,
                        mv_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                        preset: if by_fsr { 0 } else { preset() },
                    };
                    let (made, fail) = match backend.upscaler_create(rec.cmd(), &create_desc) {
                        Ok(handle) => {
                            CREATED.fetch_add(1, Relaxed);
                            *refused = None;
                            (
                                Some(Feature { handle, history: History::default(), render: wanted_render, output: upscale, auto_exposure }),
                                None,
                            )
                        }
                        Err(e) if by_fsr => {
                            let reason = e.to_string();
                            let kind = fsr_error_kind(&e);
                            if !rescue {
                                *refused = Some(RefusedCreate { key: asked, seen, why: reason.clone() });
                            }
                            (None, Some(FsrCreateFail::Failed { log: format!("the backend made no FSR context: {e}"), reason, kind }))
                        }
                        Err(_) => {
                            once_failed("creating the feature", FFX_ERROR);
                            *refused = Some(RefusedCreate { key: asked, seen: 1, why: String::new() });
                            (None, None)
                        }
                    };
                    let feature = made.map(Arc::new);
                    let old = std::mem::replace(&mut *slot, feature.clone());
                    (feature, old, fail)
                }
            }
        };
        drop(old);
        let Some(feature) = feature else {
            if made_here {
                state.after_foreign(list);
            }
            match create_fail {
                Some(FsrCreateFail::Failed { log, reason, kind }) => refuse_fsr_with(ctx, format_args!("{log}"), &reason, kind, rescue),
                Some(FsrCreateFail::Waiting(reason)) => {
                    refuse_fsr_with(ctx, format_args!("the backend made no FSR context of these sizes before: {reason}"), &reason, RefusalKind::Backend, rescue)
                }
                None => {}
            }
            return;
        };
        if feature.history.skipped(dispatch) && !reset {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 3 {
                tracing::info!(
                    dispatch,
                    "{}: history restarted, the upscaler did not get the dispatch before this one (said 3 times at most)",
                    ctx.name()
                );
            }
        }
        let reset = feature.history.needs_reset(dispatch, reset);
        let eval_desc = vesuvite_gpu_abi::UpscalerEvalDesc {
            color,
            depth,
            motion_vectors: vectors,
            output: out,
            exposure,
            render_size: render,
            jitter,
            mv_scale: if by_fsr { scale } else { [if scale[0] == 0.0 { 1.0 } else { scale[0] }, if scale[1] == 0.0 { 1.0 } else { scale[1] }] },
            reset,
            sharpness: if by_fsr { crate::sharpen::strength() } else { 0.0 },
            pre_exposure: if pre_exposure == 0.0 { 1.0 } else { pre_exposure },
            reactive,
            transparency,
            frame_ms,
            camera,
        };
        let eval_res = backend.upscaler_evaluate(rec.cmd(), feature.handle, &eval_desc);
        feature.history.evaluated(dispatch, if eval_res.is_ok() { 1 } else { 0xBAD0_0000 });
        state.after_foreign(list);
        list.hold(Box::new(feature));
        match eval_res {
            Ok(()) => {
                EVALUATED.fetch_add(1, Relaxed);
                RESETS.fetch_add(u64::from(reset), Relaxed);
                code = FFX_OK;
                if by_fsr {
                    if !rescue {
                        let mut s = ctx.fsr_state.lock().unwrap_or_else(|e| e.into_inner());
                        s.black = 0;
                        s.hard = 0;
                    }
                } else if by_dlss {
                    crate::sharpen::record(rec.cmd(), out, ctx.flags & FFX_HDR != 0);
                    crate::dlssfg::dispatched(list, || for_frame_generation(desc, ctx.flags, reset));
                }
            }
            Err(e) if by_fsr => refuse_fsr_with(ctx, format_args!("the backend recorded nothing: {e}"), &e.to_string(), fsr_error_kind(&e), rescue),
            Err(_) => once_failed("evaluating", FFX_ERROR),
        }
    });
    if !ran && by_fsr {
        refuse_fsr(ctx, &format!("the list the title named ({:#x}) has no host list", title_list as usize), RefusalKind::Passing, rescue);
    } else if !ran {
        SKIPPED.fetch_add(1, Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                list = format_args!("{:#x}", title_list as usize),
                "DLSS: a dispatch recorded nothing; the list the title named has no host list, and the output keeps \
                 what it had (said once; counted)"
            );
        }
    }
    code
}

#[cfg(test)]
mod guard_tests;

#[cfg(test)]
#[test]
fn a_negated_jitter_of_the_upscaler_leaves_frame_generation_the_titles_own() {
    let mut desc = [0u32; 0x1B0 / 4];
    (desc[0x168 / 4], desc[0x16C / 4]) = (0.25f32.to_bits(), (-0.125f32).to_bits());
    let was = BACKEND_NEGATE_JITTER.swap(true, Relaxed);
    let given = for_frame_generation(desc.as_ptr().cast(), 0, false);
    BACKEND_NEGATE_JITTER.store(was, Relaxed);
    assert_eq!(given.jitter, [0.25, -0.125]);
}

#[cfg(test)]
mod exposure_tests {
    use super::*;
    use vesuvite_gpu_abi::ImageId;

    const IMG: ImageId = ImageId::from_parts(77, 1);

    #[test]
    fn absent_exposure_allows_auto_exposure() {
        let mut resolve_called = false;
        let plan = plan_exposure(std::ptr::null(), 0, |_| {
            resolve_called = true;
            Some(IMG)
        });
        assert_eq!(plan, ExposurePlan::Auto);
        assert!(!resolve_called);
    }

    #[test]
    fn supplied_exposure_uses_texture_when_resolved() {
        let exp = 0x3000usize as This;
        assert_eq!(
            plan_exposure(exp, 0, |_| Some(IMG)),
            ExposurePlan::Texture { image: IMG, auto_exposure: false }
        );
        assert_eq!(
            plan_exposure(exp, FFX_AUTO_EXPOSURE, |_| Some(IMG)),
            ExposurePlan::Texture { image: IMG, auto_exposure: true }
        );
    }

    #[test]
    fn supplied_exposure_with_failed_alias_refuses_dispatch_instead_of_auto_exposure() {
        let exp = 0x3000usize as This;
        let src = 0x4000usize as This;
        let mut used = false;
        let plan = plan_exposure(exp, 0, |r| {
            input_image_with(
                r,
                |_| Some(src),
                |_, _| false,
                |_, _| used = true,
                |_| Some(IMG),
            )
        });
        assert_eq!(plan, ExposurePlan::Refused);
        assert!(!used);

        let missing_host = plan_exposure(exp, FFX_AUTO_EXPOSURE, |r| {
            input_image_with(r, |_| None, |_, _| true, |_, _| {}, |_| None)
        });
        assert_eq!(missing_host, ExposurePlan::Refused);
    }
}
