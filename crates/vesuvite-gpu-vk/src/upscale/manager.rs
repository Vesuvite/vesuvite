use super::*;
use vesuvite_gpu_abi::UpscalerKind;

impl UpscaleManager {
    pub fn new(
        device: Arc<VkDevice>,
        resources: Arc<ResourceStore>,
        swapchain: Arc<SwapchainManager>,
        cmd: Arc<CmdManager>,
    ) -> Self {
        let low_latency = LowLatency2::load(&device);
        Self {
            device,
            resources,
            swapchain,
            cmd,
            ngx: OnceLock::new(),
            low_latency,
            torn_down: AtomicBool::new(false),
            upscalers: Mutex::new(SlotTable::new()),
            framegens: Mutex::new(SlotTable::new()),
        }
    }

    /// Taken ahead of the first look at a handle or a picture and dropped behind the last share of one: until then no shutdown frees what they name.
    fn alive(&self, what: &str) -> BackendResult<DeviceLiveGuard<'_>> {
        self.device.try_live_read().ok_or_else(|| BackendError::DeviceLost(format!("{what}: device shut down")))
    }

    fn ngx_probe(&self) -> &NgxProbe {
        self.ngx.get_or_init(|| probe_ngx(&self.device))
    }

    #[cfg(test)]
    pub(super) fn ngx_probed(&self) -> bool {
        self.ngx.get().is_some()
    }

    pub(super) fn build_ngx_image_resource(
        &self,
        id: ImageId,
        read_write: bool,
    ) -> BackendResult<NgxResourceVk> {
        let entry = self
            .resources
            .get_image(id)
            .ok_or(BackendError::InvalidHandle("image"))?;
        let aspect = if entry.aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let image_view = self.resources.get_or_create_image_view(
            id,
            vk::ImageViewType::TYPE_2D,
            entry.vk_format,
            aspect,
            0,
            1,
            0,
            1,
            vk::ComponentMapping::default(),
        )?;
        Ok(NgxResourceVk {
            image_view_info: NgxImageViewInfoVk {
                image_view,
                image: entry.image,
                subresource_range: vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                format: entry.vk_format,
                width: entry.desc.width as u32,
                height: entry.desc.height,
            },
            res_type: NGX_RESOURCE_VK_TYPE_IMAGEVIEW,
            read_write,
        })
    }

    pub fn upscaler_prepare(&self) -> UpscalerCaps {
        let probe = self.ngx_probe();
        let no_fsr = fsr3::missing(&self.device.caps, switched_off());
        let fsr = no_fsr.is_none();
        let fsr_version = fsr.then(|| fsr3::VERSION.into());
        let fsr_reason = no_fsr.map(Into::into);
        if let Some(ngx) = probe.runtime.as_ref() {
            UpscalerCaps {
                dlss: ngx.dlss_available,
                fsr,
                reason: if ngx.dlss_available {
                    None
                } else {
                    ngx.dlss_reason.clone()
                },
                fsr_version,
                fsr_reason,
                dlss_file_unfound: ngx.dlss_file_unfound,
            }
        } else {
            UpscalerCaps {
                dlss: false,
                fsr,
                reason: probe.reason.clone(),
                fsr_version,
                fsr_reason,
                dlss_file_unfound: false,
            }
        }
    }

    pub fn upscaler_create(
        &self,
        cmd: CmdListHandle,
        desc: &UpscalerCreateDesc,
    ) -> BackendResult<UpscalerHandle> {
        let _alive = self.alive("upscaler_create")?;
        if desc.kind == UpscalerKind::Fsr {
            let context = fsr3::Fsr3Context::new(&self.device, &self.resources, &self.cmd, desc)?;
            let mut table = self.upscalers.lock().unwrap_or_else(|e| e.into_inner());
            let (index, generation) = table.insert(UpscalerState::Fsr(context));
            return Ok(UpscalerHandle::from_parts(index, generation));
        }
        self.cmd.end_rendering_and_invalidate(cmd, "DLSS setup");
        let probe = self.ngx_probe();
        let Some(ngx) = probe.runtime.as_ref().filter(|n| n.dlss_available) else {
            let reason = probe
                .runtime
                .as_ref()
                .and_then(|n| n.dlss_reason.clone())
                .or_else(|| probe.reason.clone())
                .unwrap_or_else(|| "NVIDIA Vulkan NGX DLSS unavailable".into());
            return Err(BackendError::Unsupported(reason));
        };
        let vk_cmd = self
            .cmd
            .raw_cmd_buf(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;

        let _guard = NgxProcess::lock();
        let mut params = std::ptr::null_mut();
        let alloc_res = unsafe { (ngx.allocate)(&mut params) };
        if !ngx_succeeded(alloc_res) || params.is_null() {
            return Err(BackendError::Driver {
                code: i64::from(alloc_res),
                message: format!("NGX AllocateParameters failed ({alloc_res:#x})"),
            });
        }

        let map = ParamMap {
            params,
            layout: ngx.layout,
        };
        let quality = perf_quality(desc.render_width as f32 / desc.output_width.max(1) as f32);
        let mut flags = DLSS_MV_LOW_RES;
        if desc.hdr {
            flags |= DLSS_IS_HDR;
        }
        if desc.mv_jittered {
            flags |= DLSS_MV_JITTERED;
        }
        if desc.depth_inverted {
            flags |= DLSS_DEPTH_INVERTED;
        }
        if desc.auto_exposure {
            flags |= DLSS_AUTO_EXPOSURE;
        }

        map.set_u32(c"CreationNodeMask", 1);
        map.set_u32(c"VisibilityNodeMask", 1);
        map.set_u32(c"Width", desc.render_width);
        map.set_u32(c"Height", desc.render_height);
        map.set_u32(c"OutWidth", desc.output_width);
        map.set_u32(c"OutHeight", desc.output_height);
        map.set_i32(c"PerfQualityValue", quality);
        map.set_i32(c"DLSS.Feature.Create.Flags", flags);
        map.set_i32(c"DLSS.Enable.Output.Subrects", 0);
        map.set_i32(c"FreeMemOnReleaseFeature", 1);
        for hint in [
            c"DLSS.Hint.Render.Preset.DLAA",
            c"DLSS.Hint.Render.Preset.Quality",
            c"DLSS.Hint.Render.Preset.Balanced",
            c"DLSS.Hint.Render.Preset.Performance",
            c"DLSS.Hint.Render.Preset.UltraPerformance",
            c"DLSS.Hint.Render.Preset.UltraQuality",
        ] {
            map.set_u32(hint, desc.preset);
        }

        let mut handle = std::ptr::null_mut();
        self.device.note_foreign_commands("NGX, making a feature");
        let create_res =
            unsafe { (ngx.create)(vk_cmd, NGX_FEATURE_SUPER_SAMPLING, params, &mut handle) };
        if !ngx_succeeded(create_res) || handle.is_null() {
            unsafe { (ngx.destroy)(params) };
            return Err(BackendError::Driver {
                code: i64::from(create_res),
                message: format!("NGX CreateFeature(SuperSampling) failed ({create_res:#x})"),
            });
        }

        let mut table = self.upscalers.lock().unwrap_or_else(|e| e.into_inner());
        let (index, generation) = table.insert(UpscalerState::Ngx { handle, params });
        Ok(UpscalerHandle::from_parts(index, generation))
    }

    /// The context behind `handle`, where that is one of FSR's.
    #[cfg(test)]
    pub(super) fn fsr_context(&self, handle: UpscalerHandle) -> Option<Arc<fsr3::Fsr3Context>> {
        let table = self.upscalers.lock().unwrap_or_else(|e| e.into_inner());
        match table.get(handle.index(), handle.generation())? {
            UpscalerState::Fsr(context) => Some(Arc::clone(context)),
            UpscalerState::Ngx { .. } => None,
        }
    }

    pub fn upscaler_evaluate(
        &self,
        cmd: CmdListHandle,
        handle: UpscalerHandle,
        eval: &UpscalerEvalDesc,
    ) -> BackendResult<()> {
        let _alive = self.alive("upscaler_evaluate")?;
        let fsr = match self.upscalers.lock().unwrap_or_else(|e| e.into_inner()).get(handle.index(), handle.generation()) {
            None => return Err(BackendError::InvalidHandle("upscaler")),
            Some(UpscalerState::Fsr(context)) => Some(Arc::clone(context)),
            Some(UpscalerState::Ngx { .. }) => None,
        };
        if let Some(context) = fsr {
            return context.record(&self.cmd, cmd, eval);
        }
        self.cmd.end_rendering_and_invalidate(cmd, "DLSS upscaling");
        let Some(ngx) = self
            .ngx_probe()
            .runtime
            .as_ref()
            .filter(|n| n.dlss_available)
        else {
            return Err(BackendError::Unsupported(
                "NVIDIA Vulkan NGX DLSS unavailable".into(),
            ));
        };
        let vk_cmd = self
            .cmd
            .raw_cmd_buf(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;

        let color_res = self.build_ngx_image_resource(eval.color, false)?;
        let output_res = self.build_ngx_image_resource(eval.output, true)?;
        let depth_res = self.build_ngx_image_resource(eval.depth, false)?;
        let mv_res = self.build_ngx_image_resource(eval.motion_vectors, false)?;
        let exposure_res = match eval.exposure {
            Some(img) => Some(self.build_ngx_image_resource(img, false)?),
            None => None,
        };

        let table = self.upscalers.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&UpscalerState::Ngx { handle: feat_handle, params: feat_params }) =
            table.get(handle.index(), handle.generation())
        else {
            return Err(BackendError::InvalidHandle("upscaler"));
        };
        drop(table);

        let _guard = NgxProcess::lock();
        let map = ParamMap {
            params: feat_params,
            layout: ngx.layout,
        };
        map.set_ptr(c"Color", (&raw const color_res).cast());
        map.set_ptr(c"Output", (&raw const output_res).cast());
        map.set_ptr(c"Depth", (&raw const depth_res).cast());
        map.set_ptr(c"MotionVectors", (&raw const mv_res).cast());
        map.set_ptr(
            c"ExposureTexture",
            exposure_res
                .as_ref()
                .map_or(std::ptr::null(), |r| (r as *const NgxResourceVk).cast()),
        );
        map.set_f32(c"Jitter.Offset.X", eval.jitter[0]);
        map.set_f32(c"Jitter.Offset.Y", eval.jitter[1]);
        map.set_f32(
            c"MV.Scale.X",
            if eval.mv_scale[0] == 0.0 {
                1.0
            } else {
                eval.mv_scale[0]
            },
        );
        map.set_f32(
            c"MV.Scale.Y",
            if eval.mv_scale[1] == 0.0 {
                1.0
            } else {
                eval.mv_scale[1]
            },
        );
        map.set_i32(c"Reset", i32::from(eval.reset));
        map.set_f32(c"Sharpness", eval.sharpness);
        map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", eval.render_size[0]);
        map.set_u32(
            c"DLSS.Render.Subrect.Dimensions.Height",
            eval.render_size[1],
        );
        map.set_f32(
            c"DLSS.Pre.Exposure",
            if eval.pre_exposure == 0.0 {
                1.0
            } else {
                eval.pre_exposure
            },
        );
        map.set_f32(c"DLSS.Exposure.Scale", 1.0);

        self.device.note_foreign_commands("NGX super sampling");
        let eval_res =
            unsafe { (ngx.evaluate)(vk_cmd, feat_handle, feat_params, std::ptr::null()) };
        if !ngx_succeeded(eval_res) {
            return Err(BackendError::Driver {
                code: i64::from(eval_res),
                message: format!("NGX EvaluateFeature(SuperSampling) failed ({eval_res:#x})"),
            });
        }
        Ok(())
    }

    pub fn upscaler_destroy(&self, handle: UpscalerHandle) {
        // Where the device is ending, `destroy_vk_children` frees it.
        let Some(_alive) = self.device.try_live_read() else { return };
        let removed = {
            let mut table = self.upscalers.lock().unwrap_or_else(|e| e.into_inner());
            table.remove(handle.index(), handle.generation())
        };
        let ngx = self.ngx.get().and_then(|probe| probe.runtime.as_ref());
        if let (Some(UpscalerState::Ngx { handle, params }), Some(ngx)) = (removed, ngx) {
            let _guard = NgxProcess::lock();
            unsafe {
                let _ = (ngx.release)(handle);
                let _ = (ngx.destroy)(params);
            }
        }
    }

    pub fn framegen_caps(&self) -> FrameGenCaps {
        let probe = self.ngx_probe();
        if let Some(ngx) = probe.runtime.as_ref() {
            if ngx.dlss_fg_available && self.device.has_optical_flow {
                return FrameGenCaps {
                    dlss_max_generated: ngx.dlss_fg_max_generated,
                    fsr_supported: false,
                    dlss_file_unfound: false,
                    reason: None,
                };
            }
            return FrameGenCaps {
                dlss_max_generated: 0,
                fsr_supported: false,
                dlss_file_unfound: ngx.dlss_fg_file_unfound,
                reason: ngx
                    .dlss_fg_reason
                    .clone()
                    .or_else(|| Some("DLSS Frame Generation unavailable".into())),
            };
        }
        FrameGenCaps {
            dlss_max_generated: 0,
            fsr_supported: false,
            dlss_file_unfound: false,
            reason: Some(
                probe
                    .reason
                    .clone()
                    .unwrap_or_else(|| "no NVIDIA Vulkan NGX / VK_NV_optical_flow".into()),
            ),
        }
    }

    pub fn framegen_create(
        &self,
        cmd: CmdListHandle,
        desc: &FrameGenCreateDesc,
    ) -> BackendResult<FrameGenHandle> {
        let _alive = self.alive("framegen_create")?;
        self.cmd.end_rendering_and_invalidate(cmd, "frame generation setup");
        let probe = self.ngx_probe();
        let Some(ngx) = probe
            .runtime
            .as_ref()
            .filter(|n| n.dlss_fg_available && self.device.has_optical_flow)
        else {
            let reason = probe
                .runtime
                .as_ref()
                .and_then(|n| n.dlss_fg_reason.clone())
                .or_else(|| probe.reason.clone())
                .unwrap_or_else(|| "no NVIDIA Vulkan NGX / VK_NV_optical_flow".into());
            return Err(BackendError::Unsupported(reason));
        };
        let vk_cmd = self
            .cmd
            .raw_cmd_buf(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;

        let _guard = NgxProcess::lock();
        let mut params = std::ptr::null_mut();
        let alloc_res = unsafe { (ngx.allocate)(&mut params) };
        if !ngx_succeeded(alloc_res) || params.is_null() {
            return Err(BackendError::Driver {
                code: i64::from(alloc_res),
                message: format!("NGX AllocateParameters(FG) failed ({alloc_res:#x})"),
            });
        }

        let map = ParamMap {
            params,
            layout: ngx.layout,
        };
        framegen::set_create(&map, desc);

        let mut handle = std::ptr::null_mut();
        self.device.note_foreign_commands("NGX, making a feature");
        let create_res =
            unsafe { (ngx.create)(vk_cmd, NGX_FEATURE_FRAME_GENERATION, params, &mut handle) };
        if !ngx_succeeded(create_res) || handle.is_null() {
            unsafe { (ngx.destroy)(params) };
            return Err(BackendError::Driver {
                code: i64::from(create_res),
                message: format!("NGX CreateFeature(FrameGeneration) failed ({})", ngx::ngx_result_text(create_res)),
            });
        }

        let mut table = self.framegens.lock().unwrap_or_else(|e| e.into_inner());
        let (index, generation) = table.insert(FrameGenState {
            handle,
            params,
            desc: *desc,
        });
        Ok(FrameGenHandle::from_parts(index, generation))
    }

    pub fn framegen_evaluate(
        &self,
        cmd: CmdListHandle,
        handle: FrameGenHandle,
        eval: &FrameGenEvalDesc,
    ) -> BackendResult<()> {
        let _alive = self.alive("framegen_evaluate")?;
        self.cmd.end_rendering_and_invalidate(cmd, "frame generation");
        let Some(ngx) = self
            .ngx_probe()
            .runtime
            .as_ref()
            .filter(|n| n.dlss_fg_available && self.device.has_optical_flow)
        else {
            return Err(BackendError::Unsupported(
                "no NVIDIA Vulkan NGX / VK_NV_optical_flow".into(),
            ));
        };
        let vk_cmd = self
            .cmd
            .raw_cmd_buf(cmd)
            .ok_or(BackendError::InvalidHandle("cmd_list"))?;

        let pictures = framegen::Pictures {
            backbuffer: self.build_ngx_image_resource(eval.backbuffer, false)?,
            depth: self.build_ngx_image_resource(eval.depth, false)?,
            motion_vectors: self.build_ngx_image_resource(eval.motion_vectors, false)?,
            output: self.build_ngx_image_resource(eval.output, true)?,
            hudless: eval.hudless.map(|image| self.build_ngx_image_resource(image, false)).transpose()?,
        };

        let table = self.framegens.lock().unwrap_or_else(|e| e.into_inner());
        let state = table
            .get(handle.index(), handle.generation())
            .ok_or(BackendError::InvalidHandle("framegen"))?;
        let feat_handle = state.handle;
        let feat_params = state.params;
        let desc = state.desc;
        drop(table);
        framegen::check(&desc, eval, &pictures)?;

        let _guard = NgxProcess::lock();
        let map = ParamMap {
            params: feat_params,
            layout: ngx.layout,
        };
        framegen::set_evaluate(&map, &desc, eval, &pictures);

        self.device.note_foreign_commands("NGX frame generation");
        #[cfg(test)]
        let mark = crate::card_test::report::NvidiasCall::begins();
        let eval_res =
            unsafe { (ngx.evaluate)(vk_cmd, feat_handle, feat_params, std::ptr::null()) };
        #[cfg(test)]
        drop(mark);
        if !ngx_succeeded(eval_res) {
            return Err(BackendError::Driver {
                code: i64::from(eval_res),
                message: format!("NGX EvaluateFeature(FrameGeneration) failed ({})", ngx::ngx_result_text(eval_res)),
            });
        }
        Ok(())
    }

    pub fn framegen_destroy(&self, handle: FrameGenHandle) {
        // Where the device is ending, `destroy_vk_children` frees it.
        let Some(_alive) = self.device.try_live_read() else { return };
        let removed = {
            let mut table = self.framegens.lock().unwrap_or_else(|e| e.into_inner());
            table.remove(handle.index(), handle.generation())
        };
        let ngx = self.ngx.get().and_then(|probe| probe.runtime.as_ref());
        if let (Some(state), Some(ngx)) = (removed, ngx) {
            let _guard = NgxProcess::lock();
            unsafe {
                let _ = (ngx.release)(state.handle);
                let _ = (ngx.destroy)(state.params);
            }
        }
    }

    pub fn reflex_set_sleep_mode(
        &self,
        swapchain: Option<SwapchainHandle>,
        low_latency: bool,
        boost: bool,
        min_interval_us: u32,
    ) -> bool {
        let Some(ll) = self.low_latency.as_ref() else {
            return false;
        };
        let Some(vk_sc) = swapchain.and_then(|sc| self.swapchain.raw_swapchain(sc)) else {
            return false;
        };
        let info = vk::LatencySleepModeInfoNV::default()
            .low_latency_mode(low_latency)
            .low_latency_boost(boost)
            .minimum_interval_us(min_interval_us);
        let res = unsafe { (ll.set_sleep_mode)(self.device.raw.handle(), vk_sc, &info) };
        res == vk::Result::SUCCESS
    }

    pub fn reflex_sleep(&self, swapchain: Option<SwapchainHandle>, _frame_id: u64) -> bool {
        let Some(ll) = self.low_latency.as_ref() else {
            return false;
        };
        let Some(vk_sc) = swapchain.and_then(|sc| self.swapchain.raw_swapchain(sc)) else {
            return false;
        };
        let value = ll.sleep_counter.fetch_add(1, Ordering::Relaxed) + 1;
        let info = vk::LatencySleepInfoNV::default()
            .signal_semaphore(ll.sleep_sem)
            .value(value);
        let res = unsafe { (ll.sleep)(self.device.raw.handle(), vk_sc, &info) };
        if res != vk::Result::SUCCESS {
            return false;
        }
        let sems = [ll.sleep_sem];
        let vals = [value];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&sems)
            .values(&vals);
        unsafe { self.device.raw.wait_semaphores(&wait_info, u64::MAX) }.is_ok()
    }

    pub fn reflex_set_marker(
        &self,
        swapchain: Option<SwapchainHandle>,
        frame_id: u64,
        kind: LatencyMarkerKind,
    ) -> bool {
        let Some(ll) = self.low_latency.as_ref() else {
            return false;
        };
        let Some(vk_sc) = swapchain.and_then(|sc| self.swapchain.raw_swapchain(sc)) else {
            return false;
        };
        let marker = match kind {
            LatencyMarkerKind::SimulationStart => vk::LatencyMarkerNV::SIMULATION_START,
            LatencyMarkerKind::SimulationEnd => vk::LatencyMarkerNV::SIMULATION_END,
            LatencyMarkerKind::SubmitStart => vk::LatencyMarkerNV::RENDERSUBMIT_START,
            LatencyMarkerKind::SubmitEnd => vk::LatencyMarkerNV::RENDERSUBMIT_END,
            LatencyMarkerKind::PresentStart => vk::LatencyMarkerNV::PRESENT_START,
            LatencyMarkerKind::PresentEnd => vk::LatencyMarkerNV::PRESENT_END,
        };
        let info = vk::SetLatencyMarkerInfoNV::default()
            .present_id(frame_id)
            .marker(marker);
        unsafe { (ll.set_marker)(self.device.raw.handle(), vk_sc, &info) };
        true
    }
}

#[cfg(test)]
mod kind_tests {
    use super::*;
    use vesuvite_gpu_abi::HostBackend;

    #[test]
    fn fsr_is_there_without_ngx_and_a_context_it_cannot_make_is_refused_with_its_reason() {
        let made = crate::VulkanBackend::new(crate::instance::WindowSurfaceDesc::Headless);
        let Some(backend) = crate::device_gate::require_device(made) else { return };
        let no_list = CmdListHandle::from_parts(0x7_f5c0, 1);
        let fsr = UpscalerCreateDesc { kind: UpscalerKind::Fsr, ..UpscalerCreateDesc::default() };
        let refused = backend.upscaler_create(no_list, &fsr);
        assert!(matches!(&refused, Err(BackendError::Unsupported(why)) if why.contains("0x01")), "{refused:?}");
        let caps = backend.upscaler_prepare();
        assert_eq!((caps.fsr, caps.fsr_version.as_deref(), caps.fsr_reason), (true, Some("3.1.4"), None));
        assert_eq!(caps.dlss, caps.reason.is_none(), "`reason` stays DLSS's");
    }
    #[test]
    fn a_handle_of_ngx_goes_to_ngx_and_a_missing_one_nowhere() {
        let made = crate::VulkanBackend::new(crate::instance::WindowSurfaceDesc::Headless);
        let Some(backend) = crate::device_gate::require_device(made) else { return };
        let manager = backend.test_upscale();
        if manager.ngx_probe().runtime.is_some() {
            return crate::device_gate::nothing_to_check("NGX is here, and would be handed a feature that is none");
        }
        let (index, generation) = manager.upscalers.lock().expect("whole").insert(UpscalerState::Ngx { handle: std::ptr::null_mut(), params: std::ptr::null_mut() });
        let handle = UpscalerHandle::from_parts(index, generation);
        let no_list = CmdListHandle::from_parts(0x7_f5c0, 1);
        let no_picture = ImageId::from_parts(0x7_f5c1, 1);
        let eval = UpscalerEvalDesc {
            color: no_picture,
            depth: no_picture,
            motion_vectors: no_picture,
            output: no_picture,
            exposure: None,
            render_size: [1; 2],
            jitter: [0.0; 2],
            mv_scale: [1.0; 2],
            reset: false,
            sharpness: 0.0,
            pre_exposure: 1.0,
            reactive: None,
            transparency: None,
            frame_ms: 16.0,
            camera: vesuvite_gpu_abi::UpscalerCamera { near: 0.1, far: 1000.0, fov: 1.0, metres: 1.0 },
        };
        assert!(matches!(backend.upscaler_evaluate(no_list, handle, &eval), Err(BackendError::Unsupported(_))));
        backend.upscaler_destroy(handle);
        assert!(matches!(backend.upscaler_evaluate(no_list, handle, &eval), Err(BackendError::InvalidHandle("upscaler"))));
    }
}
