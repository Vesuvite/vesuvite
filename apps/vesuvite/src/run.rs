use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

pub(crate) fn run(
    exe: &Path,
    title_info: crate::vk_startup::TitleInfo,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Option<Console>,
    stream_budget: Option<u64>,
    card_budget: Option<u64>,
    title_args: &[String],
    scene: Option<crate::scene::Scene>,
) -> Result<()> {
    use std::sync::Arc;
    use vesuvite_hle::{HleResolver, HostPolicy};
    use vesuvite_loader::{BindReport, UnimplementedPolicy};

    // A title that relaunched itself: the old process must be gone first.
    let _ = vesuvite_hle::modules::lifecycle::wait_for_previous();
    crate::hooks::boot_clock();
    #[cfg(target_os = "linux")]
    {
        vesuvite_win32_linux::kernel_mem::init_vma_hook();
        vesuvite_win32_linux::set_decommit_defer_hook(|at, len, run| vesuvite_gpu::title_memory_decommit(at as u64, len as u64, run));
    }
    let force_headless = std::env::var("VSV_HEADLESS").ok().as_deref() == Some("1");
    let cfg = vesuvite_core::Config::load()?;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = vesuvite_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex();
    let build = vesuvite_game::identify(&hash);
    match build {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }

    let title_dir = title_info.dir.as_path();
    let startup_env = crate::vk_startup::StartupEnv::from_process();
    let vk_startup = startup_for_run(&cfg, &title_info, &startup_env)?;
    vk_startup.install()?;
    println!("{}", vk_startup.describe());
    let title = title_info.title;
    let images = cfg.cache_subdir("images")?;
    // DirectStorage's decoded results, beside the translations.
    vesuvite_hle::modules::dstorage::use_cache(cfg.cache_subdir("dstorage")?);
    let image = vesuvite_loader::load(&prepared, &images)?;
    // The title's watchdog is fed while a draw or dispatch waits for its
    // pipeline (`vesuvite_gpu::pipeline`, "wait for every pipeline").
    if let Some(heartbeat) = vesuvite_loader::watchdog_heartbeat(image.base(), &prepared.original_hash) {
        vesuvite_hle::modules::d3d12x::feed_watchdog_at(heartbeat);
    }
    quiet_title_watchdog(image.base(), &prepared.original_hash);
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: one run's memory map).
    drop(prepared);
    vesuvite_hle::runtime::set_main_image(image.base());
    vesuvite_hle::runtime::set_image_path(image.base(), exe);
    crate::prof_flags::register_guest_image(&exe.file_name().unwrap_or_default().to_string_lossy(), &image);
    vesuvite_hle::modules::kernel::set_title_args(exe, title_args);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let storage = match &scene {
        Some(scene) => scene.storage(),
        None => cfg.data_subdir(&format!("{:08X}/storage", title.id))?,
    };
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    vesuvite_hle::modules::files::mount_at('G', title_dir);
    let temp = crate::headless::own_data(&cfg).data_subdir(&format!("{:08X}/temp", title.id))?;
    vesuvite_hle::modules::files::mount_at('T', &temp);
    vesuvite_hle::runtime::set_title(vesuvite_hle::runtime::Title { storage, ..title });
    // The command line's console, else the one chosen in the settings menu
    // (kept beside the settings file), else Series X.
    let chosen = vesuvite_hle::settings::chosen_console(&vesuvite_hle::runtime::title().settings_file());
    vesuvite_hle::settings::console_from_command_line(console.is_some());
    let console = console.unwrap_or(if chosen == Some(true) { Console::SeriesS } else { Console::SeriesX });
    vesuvite_hle::console::set(match console {
        Console::SeriesX => vesuvite_hle::console::Console::SeriesX,
        Console::SeriesS => vesuvite_hle::console::Console::SeriesS,
    });
    println!("console        {}", vesuvite_hle::console::current().name());
    vesuvite_hle::cardmem::ask(card_budget.map(|mb| mb << 20));
    let registry = vesuvite_loader::global_registry();
    let mut startup_txn = registry.begin_startup_load();
    let dlls = vesuvite_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        crate::prof_flags::register_guest_image(&name, &dll);
        startup_txn.stage_mapped(name.clone(), title_dir.join(&name), dll);
    }
    startup_txn.begin_binding();

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let txn_resolver = startup_txn.resolver(&resolver);
    let with_dlls = vesuvite_hle::modules::bink::SkipMovies {
        inner: &txn_resolver,
    };
    let mut show = |name: &str, report: BindReport| print_bind_report(name, report);
    startup_txn.bind_all(&with_dlls, policy, &mut show)?;
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    show(&exe_name, startup_txn.bind_image(&image, &with_dlls, policy)?);
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    vesuvite_win32_linux::start_infra(vesuvite_win32_linux::InfraOptions { wsi: wants_display(force_headless) })?;
    vesuvite_hle::modules::lifecycle::install_process_end()?;
    #[cfg(target_os = "linux")]
    vesuvite_hle::modules::lifecycle::set_title_detach(vesuvite_loader::linux::threads::detach_title_images);
    vesuvite_gpu::shader_interface::read_at_start()?;
    // Before the driver is loaded: it maps memory of its own.
    #[cfg(target_os = "linux")]
    for (_, keep) in crate::hooks::title_ranges() {
        keep().map_err(crate::ending::taken)?;
    }
    // `main` did it there, before anything else.
    #[cfg(windows)]
    crate::own_addresses::kept().map_err(crate::ending::taken)?;
    println!("address map    {} (GiB)", vesuvite_hle::address_map::line());
    tracing::info!("address map, GiB: {}", vesuvite_hle::address_map::line());
    let (store_handle, has_gpl) = {
        #[cfg(target_os = "linux")]
        let surface_desc = if wants_display(force_headless) {
            vesuvite_gpu_vk::instance::WindowSurfaceDesc::SurfaceFactory(create_linux_surface)
        } else {
            vesuvite_gpu_vk::instance::WindowSurfaceDesc::Headless
        };
        #[cfg(windows)]
        let surface_desc = {
            vesuvite_gpu::tdr::log();
            if wants_display(force_headless) {
                vesuvite_gpu_vk::instance::WindowSurfaceDesc::LazyWin32(vesuvite_gpu::attach_title_window)
            } else {
                vesuvite_gpu_vk::instance::WindowSurfaceDesc::Headless
            }
        };
        vesuvite_gpu_vk::keep_driver_answers_in(cfg.cache_subdir("driver")?);
        let vk = vesuvite_gpu_vk::VulkanBackend::new_for_title(surface_desc)
            .map_err(crate::ending::no_backend)?;
        let store_handle = vk.pipeline_binary_store_handle();
        let has_gpl = vesuvite_gpu_abi::HostBackend::capabilities(&vk).graphics_pipeline_library;
        vesuvite_gpu::install_backend(Box::new(vk));
        println!("{}", vesuvite_gpu::fixed::graphics_heap_at_start());
        crate::hooks::list_memory_at_start()?;
        let ram = vesuvite_gpu::fixed::ram_is_the_way();
        let areas = vesuvite_gpu::areas::at_start().map_err(if ram { crate::ending::no_title_memory } else { crate::ending::no_areas })?;
        if ram {
            vesuvite_gpu::pieces::ram_can_be_had().map_err(crate::ending::no_title_memory)?;
        }
        // Said once all of it is there.
        println!("{areas}");
        #[cfg(windows)]
        for line in [crate::hooks::in_ram_line(), Some(vesuvite_gpu::titleslab::START_LINE)].into_iter().flatten() {
            println!("{line}");
            tracing::warn!("{line}");
        }
        println!("{}", vesuvite_gpu::fixed::alias_pool_at_start()?);
        // Behind all memory the start takes at addresses of the title's: this makes the final set, and only then it is known whether the start stands.
        println!("{}", vesuvite_gpu::shader_interface::stands()?);
        (store_handle, has_gpl)
    };
    crate::faults_summary::arm(temp.with_file_name("faults.log"));
    // Armed after the Vulkan driver loads and after faults_summary so glibc runs it before both exit handlers.
    #[cfg(target_os = "linux")]
    if let Err(err) = vesuvite_loader::linux::threads::arm_exit_tripwire(
        vesuvite_hle::modules::lifecycle::is_on_coordinator_thread,
        tripwire_claim_and_arm,
        tripwire_end_claimed,
    ) {
        let (won, _) = vesuvite_win32_linux::claim_and_arm_exit_watchdog(std::time::Duration::from_secs(10), 1);
        vesuvite_core::invariant_failed!("loader.exit", "tripwire_register_failed", "err={}", err);
        eprintln!("vesuvite: failed to arm exit tripwire ({err}); ending process cleanly");
        if won {
            vesuvite_hle::modules::lifecycle::end_claimed_process_and_park(vesuvite_hle::modules::lifecycle::EndRequest {
                code: 1,
                reason: "tripwire registration failed",
                why: vesuvite_hle::modules::lifecycle::EndWhy::Terminate,
            });
        }
        loop {
            std::thread::park();
        }
    }
    // Native PlayStation button prompts (Cross / Circle / Square / Triangle / L1-R2 / Touchpad)
    // and PC Keyboard key-cap prompts:
    //   VSV_PROMPTS=auto (default), chosen once at start:
    //     VSV_CONTROLS=mnk                      -> keyboard key caps
    //     a DualSense/DS4 pad is connected       -> PlayStation prompts
    //     VSV_CONTROLS=pad, or an XInput pad    -> stock Xbox prompts
    //     no controller at all                   -> keyboard key caps
    //   VSV_PROMPTS=playstation|ps|dualsense: force PlayStation prompts
    //   VSV_PROMPTS=keys|keycaps|keyboard|kb: force PC keyboard key-cap prompts
    //   VSV_PROMPTS=xbox: keep stock Xbox prompts
    {
        let prompts_env = std::env::var("VSV_PROMPTS").ok();
        let env_lc = prompts_env.as_deref().map(|s| s.trim().to_ascii_lowercase());
        let style = match env_lc.as_deref() {
            Some("xbox") => None,
            Some("playstation" | "ps" | "dualsense") => Some(vesuvite_game::prompts::Style::PlayStation),
            Some("keys" | "keycaps" | "keyboard" | "kb") => Some(vesuvite_game::prompts::Style::KeyCaps),
            _ => auto_prompt_style(),
        };
        #[cfg(windows)]
        if let Some(style) = style {
            let label = match style {
                vesuvite_game::prompts::Style::PlayStation => "PlayStation symbols",
                vesuvite_game::prompts::Style::KeyCaps => "Keyboard key caps",
            };
            
            if style == vesuvite_game::prompts::Style::KeyCaps
                && vesuvite_hle::modules::gameinput::mouse::mnk_enabled()
            {
                vesuvite_game::prompts::use_bound_keys(
                    vesuvite_hle::modules::gameinput::mouse::bound_keys(),
                );
            }
            
            if let Some(b) = build {
                let placed = unsafe { vesuvite_game::prompts::hook::install(&image, b.key_prompts, style) };
                match &placed {
                    Ok(()) => println!("prompts        {label}: hook placed"),
                    Err(refused) => println!("prompts        {label}: {refused}"),
                }
                crate::hooks::manifest::record_result("prompts", placed);
            }
        }
        #[cfg(not(windows))]
        let _ = style;
        vesuvite_hle::modules::gameinput::install_dualsense_triggers();
    }
    // Reserve a virtual-only cushion below 4 GiB before the host D3D12 device
    // (e.g. AMD `amdxc64.dll`) is created, so the title's 32-bit descriptor
    // heap reservation always fits.
    vesuvite_hle::modules::xmem::reserve_low4g_cushion();
    // Release DualSense adaptive triggers and stop pad rumble if `run` returns
    // normally or unwinds after startup.
    struct PadReleaseGuard;
    impl Drop for PadReleaseGuard {
        fn drop(&mut self) {
            vesuvite_hle::modules::gameinput::shutdown();
        }
    }
    let _pad_release = PadReleaseGuard;
    // Which processors title threads run on, before anything starts one.
    vesuvite_hle::modules::placement::start();
    // The settings file before the hooks that read it.
    vesuvite_hle::settings::load(vesuvite_hle::runtime::title().settings_file());
    if let Some(res) = vesuvite_hle::settings::requested_resolution() {
        let series_s = matches!(console, Console::SeriesS);
        if matches!(res, (3440, 1440) | (5120, 1440)) {
            let legacy = if vesuvite_hle::modules::d3d12x::virtual_hud() {
                anyhow::ensure!(!series_s, "experimental virtual HUD requires Series X");
                let size = vesuvite_hle::modules::d3d12x::selected_virtual_size(res)
                    .context("HUD dimensions exceed supported texture limits")?;
                crate::hud_virtual::install(image.base(), &hash, &original, res)?;
                size
            } else {
                (3840, 2160)
            };
            // SAFETY: the mapped image is live and no title thread has started.
            unsafe { crate::hooks::ultrawide_output(&hash, image.base(), series_s, res, legacy)? };
            let _ = vesuvite_core::NATIVE_OUTPUT.set(res);
            println!("resolution     native SDR display mode {}x{}", res.0, res.1);
        } else {
            crate::hooks::ui_pool_for_resolution(&hash, image.base(), series_s, res);
        }
    } else if matches!(console, Console::SeriesS) {
        vesuvite_hle::modules::d3d12x::set_default_present_cap(1920, 1080);
    }
    drop(original);
    vesuvite_loader::report_crashes();
    vesuvite_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    vesuvite_hle::modules::kernel::report_host_aborts();
    vesuvite_hle::runtime::use_console_timers();
    // Every thread's stack when the title stops for good (the stall observer).
    vesuvite_hle::modules::d3d12x::stacks_at_stall(vesuvite_loader::dump_stacks);
    #[cfg(feature = "diagnostics")]
    diagnostics();
    // Before any hook: it aims the title's instructions at moved arrays, and a detour's copy of some would not follow.
    crate::subrender::recording_threads(&hash, image.base()).map_err(anyhow::Error::msg)?;
    bvh_builder(&image, &hash)?;
    crate::hooks::constant_uploads(&hash, image.base());
    crate::hooks::audio_mix_unlock(&hash, image.base());
    crate::hooks::geometry_ranges(&hash, image.base());
    crate::hooks::ultra_light(&hash, image.base());
    crate::hooks::capacities(&hash, image.base());
    crate::pieces::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::stream_pager(&hash, image.base(), stream_budget.map(|mb| mb << 20)).map_err(anyhow::Error::msg)?;
    crate::hooks::live_budgets(image.base(), image.info());
    crate::hooks::commit_hooks(image.base(), image.info());
    crate::mips::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::streamed_final(&hash, image.base());
    crate::hooks::render_phases(&hash, image.base());
    crate::hooks::render_phases_create(&hash, image.base());
    crate::hooks::reflex(&hash, image.base());
    crate::hooks::boot_order(&hash, image.base());
    crate::hooks::global_tables(&hash, image.base());
    crate::hooks::descriptor_tables(&hash, image.base());
    crate::hooks::wcheap_final(&hash, image.base());
    dlss(&hash, &image)?;
    if vesuvite_hle::modules::d3d12x::virtual_hud()
        && let Some(mode) = vesuvite_game::hooks::hooks(&hash).and_then(|hooks| hooks.upscaler_mode)
        && let Some(&output) = vesuvite_core::NATIVE_OUTPUT.get()
        && crate::hooks::frame_reset_for_hud(image.base(), &mode)
    {
        crate::hud_virtual::configure_live(image.base(), image.base() + mode.reset_request, output);
    }
    crate::hooks::view_pool_free(&hash, image.base());
    crate::hooks::stream_band_choice(&hash, image.base());
    crate::hooks::settings(&hash, image.base());
    crate::hooks::game_clock(&hash, image.base());
    #[cfg(target_os = "linux")]
    match vesuvite_game::hooks::hooks(&hash).and_then(|h| h.sound_sleeps.as_ref()) {
        Some(at) => vesuvite_hle::modules::waits::sound_sleeps(at),
        None => tracing::warn!("sound: the title's sound threads are not known for this build: its sound can stutter on a busy PC"),
    }
    crate::hooks::first_person(&hash, image.base());
    crate::hooks::rain_height_range(&hash, image.base());
    // The mouse on the world map (build 1.0.2.1 only), before the title runs.
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { vesuvite_hle::mapmouse::install(image.base()) };
    crate::copyback::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    #[cfg(feature = "diagnostics")]
    crate::hooks::mip_counts(&hash, image.base());
    #[cfg(feature = "diagnostics")]
    crate::hooks::speech(&hash, image.base());
    crate::hooks::video_planes(&hash, image.base());
    crate::heap_events::heap_events(&hash, image.base());
    // Direct 1:1 mouse camera (`VSV_MOUSE_CAMERA=direct`), before the title runs.
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { vesuvite_hle::mousehook::install(image.base()) };
    // Keyboard driving and the vehicle camera auto-center switch (both opt-in).
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { vesuvite_hle::vehicle::install(&hash, image.base()) };
    if let Some(scene) = scene {
        // SAFETY: the mapped title image; no title thread runs yet.
        unsafe { crate::scene::install(scene, &hash, &image) }.context("the scene cannot run; the title was not started")?;
    }
    for feature in ["mapmouse", "mousehook", "vehicle", "dualsense_triggers"] {
        crate::hooks::manifest::record(feature, crate::hooks::manifest::HookState::Unreported);
    }
    print!("{}", crate::hooks::manifest::report());
    crate::hooks::manifest::check_fatal()?;
    anyhow::ensure!(
        vesuvite_gpu::heapfeed::on(),
        "the title was not started: its heap events' hooks are not all in (`heap_events` above), so its graphics heap could not be kept on the card"
    );
    // Without room the preparation goes on in the game with no limit at all.
    crate::translate::prepare::room_or_refused()?;
    crate::translate::prepare::maybe_prewarm_run_sharded(&vk_startup, &store_handle, has_gpl, title_dir)?;
    drop(store_handle);
    let late = LateDlls {
        registry: Arc::clone(registry),
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
    };
    vesuvite_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, print_bind_report)
            .map_err(|e| format!("{e:#}"))
    }));
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe {
        Arc::new(image).spawn_main(startup_txn, vesuvite_hle::modules::placement::title_thread)?
    };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    #[cfg(target_os = "linux")]
    {
        vesuvite_hle::modules::lifecycle::end_process_and_park_after(
            vesuvite_hle::modules::lifecycle::EndRequest {
                code: code as i32,
                reason: "title main returned",
                why: vesuvite_hle::modules::lifecycle::EndWhy::TitleExit,
            },
            || {
                println!("title exited with {code}");
            },
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        println!("title exited with {code}");
        crate::faults_summary::emit("title exited");
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn tripwire_claim_and_arm(code: i32) -> bool {
    vesuvite_win32_linux::claim_and_arm_exit_watchdog(std::time::Duration::from_secs(10), code).0
}

#[cfg(target_os = "linux")]
fn tripwire_end_claimed(code: i32) -> ! {
    vesuvite_hle::modules::lifecycle::end_claimed_process_and_park(vesuvite_hle::modules::lifecycle::EndRequest {
        code,
        reason: "raw exit() tripwire",
        why: vesuvite_hle::modules::lifecycle::EndWhy::Terminate,
    })
}

fn wants_display(force_headless: bool) -> bool {
    #[cfg(target_os = "linux")]
    {
        let has_display = std::env::var_os("WAYLAND_DISPLAY").is_some()
            || std::env::var_os("WAYLAND_SOCKET").is_some()
            || std::env::var_os("DISPLAY").is_some();
        has_display && !force_headless
    }
    #[cfg(not(target_os = "linux"))]
    {
        !force_headless
    }
}

fn startup_for_run(
    cfg: &vesuvite_core::Config,
    title_info: &crate::vk_startup::TitleInfo,
    env: &crate::vk_startup::StartupEnv,
) -> Result<crate::vk_startup::VkStartup> {
    crate::vk_startup::VkStartup::resolve(cfg, Some(title_info), env)
}

#[cfg(test)]
mod run_startup_tests {
    use super::{menu_choices_with_cfg, startup_for_run};
    use crate::vk_startup::{
        PipelinesProvenance, StartupEnv, TitleInfo, reset_title_info_reads, title_info_reads,
    };

    #[test]
    fn run_startup_reads_title_info_once_across_menu_choices_and_startup() {
        let root = std::env::temp_dir().join(format!(
            "vesuvite-run-startup-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let game_dir = root.join("game");
        std::fs::create_dir_all(&game_dir).expect("create game dir");
        std::fs::write(
            game_dir.join("MicrosoftGame.config"),
            "<Game><TitleId>4B4E0864</TitleId><PersistentLocalStorage><SizeMB>128</SizeMB></PersistentLocalStorage></Game>",
        )
        .expect("write manifest");

        let cfg = vesuvite_core::Config {
            game_dir: Some(game_dir.clone()),
            cache_dir: root.join("cache"),
            data_dir: root.join("data"),
        };
        let custom_pipelines = root.join("title-pipelines");
        let settings_path = cfg.data_dir.join("4B4E0864").join("settings.ini");
        std::fs::create_dir_all(settings_path.parent().unwrap()).expect("create settings dir");
        std::fs::write(
            &settings_path,
            format!("pipeline_cache_dir = {}\n", custom_pipelines.display()),
        )
        .expect("write settings.ini");

        reset_title_info_reads();
        let title_info = TitleInfo::read(&game_dir);
        let (stream, card) = menu_choices_with_cfg(&cfg, &title_info, Some(2048), Some(4096));
        let startup =
            startup_for_run(&cfg, &title_info, &StartupEnv::default()).expect("startup_for_run");
        assert_eq!(title_info_reads(), 1);
        assert_eq!((stream, card), (Some(2048), Some(4096)));
        assert!(title_info.manifest_present);
        assert_eq!(title_info.dir, game_dir);
        assert_eq!(title_info.title.id, 0x4B4E_0864);
        assert_eq!(title_info.title.storage_bytes, 128 << 20);
        assert_eq!(startup.pipelines, std::path::absolute(&custom_pipelines).unwrap());
        assert_eq!(startup.provenance, PipelinesProvenance::Settings(settings_path));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_manifest_run_and_prepare_resolve_identical_cache_dir_ignoring_fallback_settings() {
        let root = std::env::temp_dir().join(format!(
            "vesuvite-run-prepare-missing-manifest-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let game_dir = root.join("game-no-manifest");
        std::fs::create_dir_all(&game_dir).expect("create game dir");

        let cfg = vesuvite_core::Config {
            game_dir: Some(game_dir.clone()),
            cache_dir: root.join("cache"),
            data_dir: root.join("data"),
        };
        let fallback_pipelines = root.join("fallback-00000000-pipelines");
        let fallback_settings = cfg.data_dir.join("00000000").join("settings.ini");
        std::fs::create_dir_all(fallback_settings.parent().unwrap())
            .expect("create fallback settings dir");
        std::fs::write(
            &fallback_settings,
            format!(
                "pipeline_cache_dir = {}\nkeep_graphics_pipelines = on\n",
                fallback_pipelines.display()
            ),
        )
        .expect("write fallback settings.ini");

        let title_info = TitleInfo::read(&game_dir);
        assert!(!title_info.manifest_present);
        assert_eq!(title_info.title.id, 0);

        let run_default =
            startup_for_run(&cfg, &title_info, &StartupEnv::default()).expect("run default");
        let (_, prepare_title, prepare_default) =
            crate::translate::prepare::resolve_prepare_startup(
                Some(game_dir.clone()),
                &cfg,
                &StartupEnv::default(),
            )
            .expect("prepare default");
        assert!(prepare_title.is_none());
        assert_eq!(run_default, prepare_default);
        assert_eq!(run_default.pipelines, cfg.cache_dir.join("pipelines"));
        assert_eq!(run_default.provenance, PipelinesProvenance::Default);
        assert!(!run_default.keep_graphics_pipelines);

        let env_pipelines = root.join("env-pipelines");
        let env = StartupEnv {
            pipeline_cache_dir: Some(env_pipelines.as_os_str().to_os_string()),
            keep_graphics_pipelines: None,
            headless: false,
        };
        let run_env = startup_for_run(&cfg, &title_info, &env).expect("run env");
        let (_, _, prepare_env) = crate::translate::prepare::resolve_prepare_startup(
            Some(game_dir),
            &cfg,
            &env,
        )
        .expect("prepare env");
        assert_eq!(run_env, prepare_env);
        assert_eq!(run_env.pipelines, std::path::absolute(&env_pipelines).unwrap());
        assert_eq!(run_env.provenance, PipelinesProvenance::Env);

        let _ = std::fs::remove_dir_all(&root);
    }
}

/// The title's calls into the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`) go to `vesuvite_gpu::bvh`, which answers the prebuild with the host's
/// sizes and the build, rehydrate and copy calls with host structures alone (the prebuild with
/// the DLL's own when the host has no ray tracing), and the title's structure memory is the
/// layer's buffers (`crate::hooks::bvh_memory`). Only if all four imports are there and both
/// memory functions are detoured; else no import is touched (a detour placed runs the function
/// as it was), and nothing builds the title's structures.
fn bvh_builder(image: &vesuvite_loader::LoadedImage, hash: &str) -> Result<()> {
    use vesuvite_hle::bvh;
    const DLL: &str = "xboxbvhbuilder";
    const PREBUILD: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@";
    let imports = [
        (PREBUILD, bvh::prebuild as *const () as usize),
        ("?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::build as *const () as usize),
        ("?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::rehydrate as *const () as usize),
        ("?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@", bvh::copy as *const () as usize),
    ];
    // All four first: one missing, or bound to nothing (the prebuild's is called without host
    // ray tracing), leaves every slot as it was.
    let bound = |symbol: &str| image.bound_import(DLL, symbol).is_some_and(|(_, at)| at != 0);
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| !bound(symbol)) {
        tracing::warn!("hook: none for the ray-tracing structure builder: no bound import {missing}");
        return Ok(());
    }
    if !crate::hooks::bvh_memory(hash, image.base()) {
        tracing::warn!("hook: none for the ray-tracing structure builder: its structure memory's functions are not detoured");
        return Ok(());
    }
    let mut console_prebuild = 0;
    for (symbol, entry) in imports {
        let original = image.hook_import(DLL, symbol, entry)?;
        if symbol == PREBUILD {
            console_prebuild = original.unwrap_or(0);
        }
        tracing::debug!("hook: {symbol} (host ray tracing)");
    }
    bvh::now_hooked(console_prebuild);
    Ok(())
}

/// Unless `VSV_UPSCALER=off` (or `0`): the title's FidelityFX upscaler is answered
/// by DLSS, FSR or DittoSR (`vesuvite_gpu::dlss`, `vesuvite_gpu::fsr`): the four
/// FidelityFX imports go to the layer and the title's upscaler pick is
/// detoured to the FidelityFX path. Everything is checked first (the build's
/// hooks, the imports, NGX, AMD's runtime and DittoSR's on the host device);
/// each one missing is said, and with none the title is left as it is.
fn dlss(hash: &str, image: &vesuvite_loader::LoadedImage) -> Result<()> {
    use vesuvite_hle::dlss;
    const DLL: &str = "amd_fidelityfx_loader_xbox";
    let mode = vesuvite_game::hooks::hooks(hash).and_then(|h| h.upscaler_mode);
    if !dlss::wanted() {
        if let Some(mode) = mode {
            crate::hooks::upscaler_mode_pick_only(image.base(), &mode);
        }
        return Ok(());
    }
    let not_used = |why: &str| {
        println!("dlss           not used: {why}");
        dlss::not_used(why);
        if let Some(mode) = mode {
            crate::hooks::upscaler_mode_pick_only(image.base(), &mode);
        }
    };
    let Some(mode) = mode else {
        println!("dlss           not used: no hooks for this build (the upscaler's pick)");
        dlss::not_used("no hooks for this build (the upscaler's pick)");
        return Ok(());
    };
    let imports = [
        ("ffxCreateContext", dlss::create_context as *const () as usize),
        ("ffxDestroyContext", dlss::destroy_context as *const () as usize),
        ("ffxDispatch", dlss::dispatch as *const () as usize),
        ("ffxQuery", dlss::query as *const () as usize),
    ];
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| image.bound_import(DLL, symbol).is_none()) {
        not_used(&format!("no import {missing}"));
        return Ok(());
    }
    // Each upscaler readied by itself: one missing leaves the other.
    let mut ready = false;
    let (amd, ditto) = (vesuvite_hle::ffx::Library::Amd, vesuvite_hle::ffx::Library::Ditto);
    let fsr = match dlss::fsr_hooks_missing_for(mode.reset_request) {
        Some(why) => Err(why.to_owned()),
        None => vesuvite_hle::fsr::prepare(amd),
    };
    for (upscaler, name, prepared) in [
        (dlss::DLSS, "DLSS", dlss::prepare()),
        (dlss::FSR, "FSR", fsr),
        (dlss::DITTO, "DittoSR", vesuvite_hle::fsr::prepare(ditto)),
    ] {
        match prepared {
            Ok(line) => {
                println!("dlss           {name}: {line}");
                ready = true;
            }
            Err(why) => {
                println!("dlss           {name} not there: {why}");
                dlss::missing(upscaler, &why);
            }
        }
    }
    if !ready {
        not_used("neither DLSS, FSR nor DittoSR is there");
        return Ok(());
    }
    // The imports first: only the FidelityFX path calls them, and it is not
    // taken until the pick is detoured. The console's FidelityFX code is
    // never called.
    for (symbol, entry) in imports {
        image.hook_import(DLL, symbol, entry)?;
        tracing::debug!("hook: {symbol} (VSV_UPSCALER)");
    }
    if crate::hooks::upscaler_mode(image.base(), &mode) {
        // Frame generation goes by the upscaler dispatch's inputs.
        crate::hooks::camera_source(hash, image.base());
        // Each generator's answer: NGX's where DLSS's prepare made it
        // ready, AMD's where its runtime loads (`vesuvite_hle::fsr::prepare`).
        for line in vesuvite_hle::dlssfg::prepare() {
            println!("dlss           {line}");
        }
    }
    Ok(())
}

/// The debugging aids (README): scheduled stack dumps.
#[cfg(feature = "diagnostics")]
fn diagnostics() {
    vesuvite_loader::dump_stacks_on_schedule();
    vesuvite_hle::modules::audio::timing_probe();
}

/// DLLs the host or our runtime provide are never taken from the title.
fn title_dll(host: &vesuvite_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !vesuvite_hle::registry().iter().any(|m| m.serves(dll))
}

fn print_bind_report(name: &str, report: vesuvite_loader::BindReport) {
    vesuvite_core::say!(
        "bound          {name}: {} hle, {} host, {} title, {} missing",
        report.hle,
        report.host,
        report.title,
        report.missing.len()
    );
    for m in &report.missing {
        vesuvite_core::say!("  missing      {}!{}", m.dll, m.symbol);
    }
}

/// Title DLLs loaded dynamically via `LoadLibrary`, backed by `ModuleRegistry` transactions.
struct LateDlls {
    registry: std::sync::Arc<vesuvite_loader::ModuleRegistry>,
    host: vesuvite_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: vesuvite_loader::UnimplementedPolicy,
}

impl LateDlls {
    fn load(
        &self,
        file: &str,
        mut show: impl FnMut(&str, vesuvite_loader::BindReport),
    ) -> Result<Option<usize>> {
        self.registry.hold_loader_lock(|| {
            if let Some(base) = self.registry.image_named(file) {
                return Ok(Some(base));
            }
            if let Some(base) = unsafe { self.registry.attach_staged_in_active_txn(file)? } {
                return Ok(Some(base));
            }
            let mut txn = self.registry.begin_load()?;
            let wanted = |dll: &str| {
                title_dll(&self.host, dll)
                    && self.registry.image_named(dll).is_none()
                    && !self.registry.has_staged_in_active_txn(dll)
            };
            let new = vesuvite_loader::load_title_dll(
                file,
                &self.title_dir,
                &self.cache_dir,
                &wanted,
            )?;
            if new.is_empty() {
                txn.commit();
                return Ok(None);
            }
            for (name, dll) in new {
                println!(
                    "title dll      {name} at {:#x} (loaded by the title)",
                    dll.base()
                );
                txn.stage_mapped(name.clone(), self.title_dir.join(&name), dll);
            }
            txn.begin_binding();
            let hle = vesuvite_hle::HleResolver::new(self.host.clone());
            let txn_resolver = txn.resolver(&hle);
            let resolver = vesuvite_hle::modules::bink::SkipMovies {
                inner: &txn_resolver,
            };
            txn.bind_all(&resolver, self.policy, &mut show)?;
            unsafe { txn.attach_all()? };
            let base = txn.target_base();
            txn.commit();
            Ok(base)
        })
    }
}

#[cfg(target_os = "linux")]
fn create_linux_surface(vk_instance: u64) -> Option<u64> {
    use std::ffi::{c_char, c_void};
    type CreateWindowExAFn = unsafe extern "win64" fn(
        u32,
        *const c_char,
        *const c_char,
        u32,
        i32,
        i32,
        i32,
        i32,
        usize,
        usize,
        usize,
        *mut c_void,
    ) -> usize;
    type DestroyWindowFn = unsafe extern "win64" fn(usize) -> i32;

    let create_addr = vesuvite_win32_linux::wsi_sdl3::resolve("CreateWindowExA")?;
    let create_fn: CreateWindowExAFn = unsafe { std::mem::transmute(create_addr) };
    let hwnd = unsafe {
        create_fn(
            0,
            c"VESUVITE".as_ptr(),
            c"VESUVITE".as_ptr(),
            0,
            0,
            0,
            1920,
            1080,
            0,
            0,
            0,
            std::ptr::null_mut(),
        )
    };
    if hwnd == 0 {
        return None;
    }
    let surface = vesuvite_win32_linux::wsi_sdl3::create_vulkan_surface(hwnd, vk_instance);
    if surface.is_none()
        && let Some(destroy_addr) = vesuvite_win32_linux::wsi_sdl3::resolve("DestroyWindow")
    {
        let destroy_fn: DestroyWindowFn = unsafe { std::mem::transmute(destroy_addr) };
        unsafe { destroy_fn(hwnd) };
        return None;
    }
    vesuvite_win32_linux::wsi_sdl3::mark_present_window(hwnd);
    apply_startup_display_mode(hwnd);
    surface
}

/// `VSV_DISPLAY_MODE=borderless` (also set from the settings menu): the presented window starts as borderless fullscreen.
#[cfg(target_os = "linux")]
fn apply_startup_display_mode(hwnd: usize) {
    use vesuvite_win32_linux::wsi_sdl3::{DisplayMode, display_mode_from_env, set_fullscreen};
    match display_mode_from_env() {
        Ok(Some(DisplayMode::Borderless)) => {
            let applied = set_fullscreen(hwnd, true);
            tracing::info!(applied, "display mode: borderless fullscreen at start");
            if !applied {
                eprintln!("VSV_DISPLAY_MODE=borderless: the window manager refused borderless fullscreen; staying windowed");
            }
        }
        Ok(Some(DisplayMode::Windowed) | None) => {}
        Err(value) => eprintln!("VSV_DISPLAY_MODE={value}: not windowed or borderless; staying windowed"),
    }
}

/// The prompt style `VSV_PROMPTS=auto` picks, once at start: key caps when
/// mouse & keyboard is asked for (`VSV_CONTROLS=mnk`) or no controller is
/// connected, PlayStation symbols for a DualSense/DS4, else the stock Xbox
/// prompts (`None`).
fn auto_prompt_style() -> Option<vesuvite_game::prompts::Style> {
    use vesuvite_hle::modules::gameinput::{self, mouse::ControlsMode};
    let mode = gameinput::mouse::controls_mode();
    let style = pick_prompt_style(
        mode,
        gameinput::playstation_pad_present,
        gameinput::xinput_pad_present,
    );
    tracing::info!(
        controls = match mode {
            ControlsMode::Mnk => "mnk",
            ControlsMode::Pad => "pad",
            ControlsMode::Auto => "auto",
        },
        style = match style {
            Some(vesuvite_game::prompts::Style::KeyCaps) => "key caps",
            Some(vesuvite_game::prompts::Style::PlayStation) => "PlayStation",
            None => "Xbox",
        },
        "prompts: VSV_PROMPTS=auto picked the button style"
    );
    style
}

/// [`auto_prompt_style`]'s choice; the pad checks are asked only when needed
/// (an empty XInput slot is slow to answer).
fn pick_prompt_style(
    mode: vesuvite_hle::modules::gameinput::mouse::ControlsMode,
    playstation_pad: impl FnOnce() -> bool,
    xinput_pad: impl FnOnce() -> bool,
) -> Option<vesuvite_game::prompts::Style> {
    use vesuvite_game::prompts::Style;
    use vesuvite_hle::modules::gameinput::mouse::ControlsMode;
    if mode == ControlsMode::Mnk {
        Some(Style::KeyCaps)
    } else if playstation_pad() {
        Some(Style::PlayStation)
    } else if mode == ControlsMode::Pad || xinput_pad() {
        None
    } else {
        Some(Style::KeyCaps)
    }
}

#[cfg(test)]
mod prompt_style_tests {
    use super::pick_prompt_style;
    use vesuvite_game::prompts::Style;
    use vesuvite_hle::modules::gameinput::mouse::ControlsMode;

    #[test]
    fn mouse_and_keyboard_asked_for_shows_key_caps_even_with_pads() {
        assert_eq!(pick_prompt_style(ControlsMode::Mnk, || true, || true), Some(Style::KeyCaps));
    }

    #[test]
    fn playstation_pad_shows_playstation_symbols() {
        assert_eq!(pick_prompt_style(ControlsMode::Auto, || true, || false), Some(Style::PlayStation));
        assert_eq!(pick_prompt_style(ControlsMode::Pad, || true, || false), Some(Style::PlayStation));
    }

    #[test]
    fn xbox_pad_or_pad_mode_keeps_xbox_prompts() {
        assert_eq!(pick_prompt_style(ControlsMode::Auto, || false, || true), None);
        assert_eq!(pick_prompt_style(ControlsMode::Pad, || false, || false), None);
    }

    #[test]
    fn no_controller_shows_key_caps() {
        assert_eq!(pick_prompt_style(ControlsMode::Auto, || false, || false), Some(Style::KeyCaps));
    }

    #[test]
    fn mnk_never_asks_about_pads() {
        let style = pick_prompt_style(
            ControlsMode::Mnk,
            || panic!("PlayStation check asked"),
            || panic!("XInput check asked"),
        );
        assert_eq!(style, Some(Style::KeyCaps));
    }
}

/// The start options chosen in the settings menu (its own file beside the
/// title's settings file, `vesuvite_hle::settings`): each variable the
/// environment does not set is set from it, each budget the command line
/// does not give is taken from it. Also reads NVIDIA's shader heap for the
/// menu. Run before anything reads them (the advisor, the mods, the title).
pub(crate) fn menu_choices(
    title_info: &crate::vk_startup::TitleInfo,
    stream: Option<u64>,
    card: Option<u64>,
) -> (Option<u64>, Option<u64>) {
    #[cfg(windows)]
    vesuvite_hle::settings::shader_heap_is(crate::nvprofile::query_heap_mb("vesuvite.exe"));
    let Ok(cfg) = vesuvite_core::Config::load() else { return (stream, card) };
    menu_choices_with_cfg(&cfg, title_info, stream, card)
}

fn menu_choices_with_cfg(
    cfg: &vesuvite_core::Config,
    title_info: &crate::vk_startup::TitleInfo,
    stream: Option<u64>,
    card: Option<u64>,
) -> (Option<u64>, Option<u64>) {
    let Ok(storage) = cfg.data_subdir(&format!("{:08X}/storage", title_info.title.id)) else {
        return (stream, card);
    };
    let settings = storage.with_file_name("settings.ini");
    let value = |key: &str| vesuvite_hle::settings::menu_value(&settings, key);
    let vars: [(&str, &'static str, fn(&str) -> Option<&'static str>); 14] = [
        ("controls", "VSV_CONTROLS", |v| match v {
            "mnk" => Some("mnk"),
            "pad" => Some("pad"),
            _ => None,
        }),
        ("prompts", "VSV_PROMPTS", |v| match v {
            "xbox" => Some("xbox"),
            "playstation" => Some("playstation"),
            "keys" => Some("keys"),
            _ => None,
        }),
        ("ds_triggers", "VSV_DS_TRIGGERS", |v| match v {
            "0" => Some("0"),
            "1" => Some("1"),
            _ => None,
        }),
        ("mfg_unlocker", "VSV_MFG_UNLOCKER", |v| (v == "1").then_some("1")),
        ("fg_backend", "VSV_FG_BACKEND", |v| (v == "streamline").then_some("streamline")),
        ("perf_overlay", "VSV_PERF_OVERLAY", |v| match v {
            "mini" => Some("mini"),
            "1" | "medium" => Some("medium"),
            _ => None,
        }),
        ("advisor", "VSV_NO_ADVISOR", |v| (v == "0").then_some("1")),
        ("stretch", "VSV_STRETCH", |v| (v == "1").then_some("1")),
        ("display_mode", "VSV_DISPLAY_MODE", |v| (v == "borderless").then_some("borderless")),
        ("panel_corner", "VSV_PANEL_CORNER", |v| match v {
            "top-right" => Some("top-right"),
            "bottom-left" => Some("bottom-left"),
            "bottom-right" => Some("bottom-right"),
            _ => None,
        }),
        ("panel_opacity", "VSV_PANEL_OPACITY", |v| match v {
            "0" => Some("0"),
            "25" => Some("25"),
            "75" => Some("75"),
            "100" => Some("100"),
            _ => None,
        }),
        ("panel_small_detail", "VSV_PANEL_SMALL_DETAIL", |v| (v == "0").then_some("0")),
        ("panel_scale", "VSV_PANEL_SCALE", |v| match v {
            "50" => Some("50"),
            "60" => Some("60"),
            "70" => Some("70"),
            "80" => Some("80"),
            "90" => Some("90"),
            "110" => Some("110"),
            "120" => Some("120"),
            "130" => Some("130"),
            "140" => Some("140"),
            "150" => Some("150"),
            _ => None,
        }),
        ("panel_color", "VSV_PANEL_COLOR", |v| match v {
            "plum" => Some("plum"),
            "graphite" => Some("graphite"),
            "navy" => Some("navy"),
            "petrol" => Some("petrol"),
            "forest" => Some("forest"),
            "wine" => Some("wine"),
            "violet" => Some("violet"),
            "brown" => Some("brown"),
            "midnight" => Some("midnight"),
            _ => None,
        }),
    ];
    for (key, var, to) in vars {
        if std::env::var_os(var).is_some() {
            continue;
        }
        if let Some(to) = value(key).as_deref().and_then(to) {
            // SAFETY: at the start, before any thread of ours reads the environment.
            unsafe { std::env::set_var(var, to) };
            vesuvite_hle::settings::set_by_menu(var);
            println!("settings       menu: {var}={to}");
        }
    }
    let budget = |key: &str| value(key).and_then(|v| crate::parse_budget_mb(&v).ok());
    (stream.or_else(|| budget("stream_budget")), card.or_else(|| budget("card_budget")))
}
/// `VSV_TITLE_WATCHDOG=0`: the title's watchdog is told to quit. It ends
/// the process when its heartbeat has not changed for 30 one-second ticks,
/// by writing to address 0 (`+0x23cf683`, which reads as a crash); vesuvite
/// feeds the heartbeat while a draw waits for its pipeline, but a stall
/// elsewhere (stream-in, a long driver call) still trips it. In
/// VIctory-NVIDIA every run on an RTX 5060 Laptop that ended at
/// `+0x23cf683` had stood 30 s with its frames stopped first. The flag is
/// set again every half second, as the title may clear it while it starts.
/// Off by default: with it a real hang stays a hang instead of ending.
fn quiet_title_watchdog(base: usize, hash: &blake3::Hash) {
    if !std::env::var("VSV_TITLE_WATCHDOG").is_ok_and(|v| v.trim() == "0") {
        return;
    }
    let Some(flag) = vesuvite_loader::watchdog_quit_flag(base, hash) else {
        eprintln!("VSV_TITLE_WATCHDOG=0: the title's watchdog is not where it is in 1.0.2.1; left alone");
        return;
    };
    eprintln!("VSV_TITLE_WATCHDOG=0: the title's 30 s watchdog is told to quit");
    let started = std::thread::Builder::new().name("vesuvite-watchdog-off".to_owned()).spawn(move || loop {
        // SAFETY: a byte of the image's writable data (the flag the
        // watchdog reads), found by `watchdog_quit_flag`.
        let byte = unsafe { &*(flag as *const std::sync::atomic::AtomicU8) };
        byte.fetch_or(1, std::sync::atomic::Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(500));
    });
    if let Err(error) = started {
        eprintln!("VSV_TITLE_WATCHDOG=0: the title's watchdog could not be told to quit: {error}");
    }
}

#[cfg(all(test, target_os = "linux"))]
mod loader_rollback_tests {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::path::{Path, PathBuf};
    use std::rc::Rc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Mutex};

    use vesuvite_loader::{
        DLL_PROCESS_ATTACH, DLL_PROCESS_DETACH, ImportResolver, ModuleRegistry, ModuleState,
        Provenance, Resolution, UnimplementedPolicy,
    };
    use vesuvite_pe::ImportSymbol;

    static TEST_SERIAL: Mutex<()> = Mutex::new(());
    static THREAD_NOTIFY_LOG: Mutex<Option<Arc<Mutex<Vec<(usize, u32)>>>>> = Mutex::new(None);

    type DllMainDispatch = Rc<dyn Fn(usize, u32) -> i32>;

    thread_local! {
        static DLL_MAIN_HOOK: RefCell<Option<DllMainDispatch>> = const { RefCell::new(None) };
    }

    unsafe extern "win64" fn test_dll_main(hinst: usize, reason: u32, _reserved: usize) -> i32 {
        if reason == 2 || reason == 3 {
            if let Some(log) = THREAD_NOTIFY_LOG
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
            {
                log.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push((hinst, reason));
            }
        }
        let hook = DLL_MAIN_HOOK.with(|slot| slot.borrow().clone());
        match hook {
            Some(cb) => cb(hinst, reason),
            None => 1,
        }
    }

    struct ThreadNotifyGuard;

    impl ThreadNotifyGuard {
        fn install(log: Arc<Mutex<Vec<(usize, u32)>>>) -> Self {
            *THREAD_NOTIFY_LOG.lock().unwrap_or_else(|e| e.into_inner()) = Some(log);
            Self
        }
    }

    impl Drop for ThreadNotifyGuard {
        fn drop(&mut self) {
            *THREAD_NOTIFY_LOG.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    struct HookGuard(Option<DllMainDispatch>);

    impl HookGuard {
        fn install(cb: impl Fn(usize, u32) -> i32 + 'static) -> Self {
            let prev = DLL_MAIN_HOOK.with(|slot| slot.borrow_mut().replace(Rc::new(cb)));
            Self(prev)
        }
    }

    impl Drop for HookGuard {
        fn drop(&mut self) {
            let prev = self.0.take();
            DLL_MAIN_HOOK.with(|slot| *slot.borrow_mut() = prev);
        }
    }

    struct HostHookResolver;

    impl ImportResolver for HostHookResolver {
        fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
            if dll.eq_ignore_ascii_case("test_host.dll")
                && matches!(symbol, ImportSymbol::Name { name, .. } if name == "dll_main_entry")
            {
                return Resolution::Found {
                    address: test_dll_main as *const () as usize,
                    provenance: Provenance::Host,
                };
            }
            Resolution::Missing
        }
    }

    fn readable(addr: usize) -> bool {
        let mut byte = 0u8;
        let local = libc::iovec {
            iov_base: (&mut byte as *mut u8).cast::<c_void>(),
            iov_len: 1,
        };
        let remote = libc::iovec {
            iov_base: addr as *mut c_void,
            iov_len: 1,
        };
        unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) == 1 }
    }

    fn page_mapped(addr: usize) -> bool {
        let page = addr & !0xfff;
        let mut vec = 0u8;
        let rc = unsafe { libc::mincore(page as *mut c_void, 4096, &mut vec) };
        if rc == 0 {
            return true;
        }
        std::io::Error::last_os_error().raw_os_error() != Some(libc::ENOMEM)
    }

    fn vma_is_rx(addr: usize) -> bool {
        let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
            return true;
        };
        for line in maps.lines() {
            let mut parts = line.split_whitespace();
            let Some(range) = parts.next() else { continue };
            let Some(perms) = parts.next() else { continue };
            let Some((s, e)) = range.split_once('-') else { continue };
            let (Ok(start), Ok(end)) = (usize::from_str_radix(s, 16), usize::from_str_radix(e, 16))
            else {
                continue;
            };
            if start <= addr && addr < end {
                return perms.starts_with("r-x");
            }
        }
        false
    }

    fn stub_unmapped(addr: usize) -> bool {
        if !page_mapped(addr) {
            return true;
        }
        if !readable(addr) {
            return !page_mapped(addr);
        }
        if vma_is_rx(addr) {
            return false;
        }
        let mut buf = [0u8; 22];
        let local = libc::iovec {
            iov_base: buf.as_mut_ptr().cast::<c_void>(),
            iov_len: buf.len(),
        };
        let remote = libc::iovec {
            iov_base: addr as *mut c_void,
            iov_len: buf.len(),
        };
        if unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) }
            != buf.len() as isize
        {
            return !page_mapped(addr);
        }
        !(buf[0..2] == [0x48, 0xB9] && buf[10..12] == [0x48, 0xB8] && buf[20..22] == [0xFF, 0xE0])
    }

    fn put_u16(buf: &mut [u8], at: usize, v: u16) {
        buf[at..at + 2].copy_from_slice(&v.to_le_bytes());
    }

    fn put_u32(buf: &mut [u8], at: usize, v: u32) {
        buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put_u64(buf: &mut [u8], at: usize, v: u64) {
        buf[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }

    enum TestExport<'a> {
        Code(&'a str, u32),
        Forward(&'a str, &'a str),
    }

    fn build_test_dll(
        dll_name: &str,
        imports: &[(&str, &[&str])],
        export: Option<(&str, u32)>,
        hook_dllmain: bool,
    ) -> Vec<u8> {
        build_test_dll_ex(
            dll_name,
            imports,
            export.map(|(n, v)| TestExport::Code(n, v)),
            hook_dllmain,
        )
    }

    fn build_test_dll_ex(
        dll_name: &str,
        imports: &[(&str, &[&str])],
        export: Option<TestExport<'_>>,
        hook_dllmain: bool,
    ) -> Vec<u8> {
        const TEXT_RVA: u32 = 0x1000;
        const TEXT_RAW: usize = 0x400;
        const RDATA_RVA: u32 = 0x2000;
        const RDATA_RAW: usize = 0x600;
        const RDATA_SIZE: usize = 0x400;
        let mut buf = vec![0u8; RDATA_RAW + RDATA_SIZE];

        buf[0..2].copy_from_slice(b"MZ");
        put_u32(&mut buf, 0x3C, 0x80);
        buf[0x80..0x84].copy_from_slice(b"PE\0\0");
        put_u16(&mut buf, 0x84, 0x8664);
        put_u16(&mut buf, 0x86, 2);
        put_u16(&mut buf, 0x94, 0xF0);
        put_u16(&mut buf, 0x96, 0x2022);

        let opt = 0x98;
        put_u16(&mut buf, opt, 0x020B);
        put_u32(&mut buf, opt + 0x10, TEXT_RVA);
        put_u64(&mut buf, opt + 0x18, 0x0001_8000_0000);
        put_u32(&mut buf, opt + 0x20, 0x1000);
        put_u32(&mut buf, opt + 0x24, 0x200);
        put_u16(&mut buf, opt + 0x30, 6);
        put_u32(&mut buf, opt + 0x38, 0x3000);
        put_u32(&mut buf, opt + 0x3C, 0x400);
        put_u16(&mut buf, opt + 0x44, 3);
        put_u16(&mut buf, opt + 0x46, 0x0160);
        put_u32(&mut buf, opt + 0x6C, 16);

        let sec0 = 0x188;
        buf[sec0..sec0 + 8].copy_from_slice(b".text\0\0\0");
        put_u32(&mut buf, sec0 + 8, 0x200);
        put_u32(&mut buf, sec0 + 12, TEXT_RVA);
        put_u32(&mut buf, sec0 + 16, 0x200);
        put_u32(&mut buf, sec0 + 20, TEXT_RAW as u32);
        put_u32(&mut buf, sec0 + 36, 0x6000_0020);

        let sec1 = sec0 + 40;
        buf[sec1..sec1 + 8].copy_from_slice(b".rdata\0\0");
        put_u32(&mut buf, sec1 + 8, RDATA_SIZE as u32);
        put_u32(&mut buf, sec1 + 12, RDATA_RVA);
        put_u32(&mut buf, sec1 + 16, RDATA_SIZE as u32);
        put_u32(&mut buf, sec1 + 20, RDATA_RAW as u32);
        put_u32(&mut buf, sec1 + 36, 0x4000_0040);

        if hook_dllmain {
            buf[TEXT_RAW..TEXT_RAW + 6].copy_from_slice(&[0xFF, 0x25, 0xFA, 0x0F, 0x00, 0x00]);
        } else {
            buf[TEXT_RAW..TEXT_RAW + 6].copy_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
        }

        if let Some(TestExport::Code(_, ret_val)) = export {
            let mut code = [0xB8, 0, 0, 0, 0, 0xC3];
            code[1..5].copy_from_slice(&ret_val.to_le_bytes());
            buf[TEXT_RAW + 0x20..TEXT_RAW + 0x26].copy_from_slice(&code);
        }

        let mut cursor = 0usize;
        let alloc = |cursor: &mut usize, len: usize, align: usize| -> usize {
            let aligned = (*cursor + align - 1) & !(align - 1);
            *cursor = aligned + len;
            aligned
        };

        if !imports.is_empty() {
            let mut iat_offs = Vec::with_capacity(imports.len());
            for (_, syms) in imports {
                iat_offs.push(alloc(&mut cursor, (syms.len() + 1) * 8, 8));
            }
            let mut ilt_offs = Vec::with_capacity(imports.len());
            for (_, syms) in imports {
                ilt_offs.push(alloc(&mut cursor, (syms.len() + 1) * 8, 8));
            }
            let desc_off = alloc(&mut cursor, (imports.len() + 1) * 20, 4);
            let mut dll_rvas = Vec::with_capacity(imports.len());
            let mut hint_rvas = Vec::with_capacity(imports.len());
            for (imp_dll, syms) in imports {
                let name_off = alloc(&mut cursor, imp_dll.len() + 1, 1);
                buf[RDATA_RAW + name_off..RDATA_RAW + name_off + imp_dll.len()]
                    .copy_from_slice(imp_dll.as_bytes());
                dll_rvas.push(RDATA_RVA + name_off as u32);
                let mut sym_rvas = Vec::with_capacity(syms.len());
                for sym in *syms {
                    let h_off = alloc(&mut cursor, 2 + sym.len() + 1, 2);
                    put_u16(&mut buf, RDATA_RAW + h_off, 0);
                    buf[RDATA_RAW + h_off + 2..RDATA_RAW + h_off + 2 + sym.len()]
                        .copy_from_slice(sym.as_bytes());
                    sym_rvas.push(RDATA_RVA + h_off as u32);
                }
                hint_rvas.push(sym_rvas);
            }
            for (i, _) in imports.iter().enumerate() {
                for (j, &hrva) in hint_rvas[i].iter().enumerate() {
                    put_u64(&mut buf, RDATA_RAW + iat_offs[i] + j * 8, hrva as u64);
                    put_u64(&mut buf, RDATA_RAW + ilt_offs[i] + j * 8, hrva as u64);
                }
                let d = RDATA_RAW + desc_off + i * 20;
                put_u32(&mut buf, d, RDATA_RVA + ilt_offs[i] as u32);
                put_u32(&mut buf, d + 12, dll_rvas[i]);
                put_u32(&mut buf, d + 16, RDATA_RVA + iat_offs[i] as u32);
            }
            put_u32(&mut buf, opt + 0x70 + 8, RDATA_RVA + desc_off as u32);
            put_u32(&mut buf, opt + 0x70 + 12, ((imports.len() + 1) * 20) as u32);
        }

        if let Some(exp) = export {
            let exp_name = match exp {
                TestExport::Code(name, _) | TestExport::Forward(name, _) => name,
            };
            let dir_off = alloc(&mut cursor, 40, 4);
            let funcs_off = alloc(&mut cursor, 4, 4);
            let names_off = alloc(&mut cursor, 4, 4);
            let ords_off = alloc(&mut cursor, 2, 2);
            let dll_off = alloc(&mut cursor, dll_name.len() + 1, 1);
            let sym_off = alloc(&mut cursor, exp_name.len() + 1, 1);
            buf[RDATA_RAW + dll_off..RDATA_RAW + dll_off + dll_name.len()]
                .copy_from_slice(dll_name.as_bytes());
            buf[RDATA_RAW + sym_off..RDATA_RAW + sym_off + exp_name.len()]
                .copy_from_slice(exp_name.as_bytes());
            let func_rva = match exp {
                TestExport::Code(_, _) => TEXT_RVA + 0x20,
                TestExport::Forward(_, target) => {
                    let fwd_off = alloc(&mut cursor, target.len() + 1, 1);
                    buf[RDATA_RAW + fwd_off..RDATA_RAW + fwd_off + target.len()]
                        .copy_from_slice(target.as_bytes());
                    RDATA_RVA + fwd_off as u32
                }
            };
            put_u32(&mut buf, RDATA_RAW + funcs_off, func_rva);
            put_u32(&mut buf, RDATA_RAW + names_off, RDATA_RVA + sym_off as u32);
            put_u16(&mut buf, RDATA_RAW + ords_off, 0);
            let d = RDATA_RAW + dir_off;
            put_u32(&mut buf, d + 12, RDATA_RVA + dll_off as u32);
            put_u32(&mut buf, d + 16, 1);
            put_u32(&mut buf, d + 20, 1);
            put_u32(&mut buf, d + 24, 1);
            put_u32(&mut buf, d + 28, RDATA_RVA + funcs_off as u32);
            put_u32(&mut buf, d + 32, RDATA_RVA + names_off as u32);
            put_u32(&mut buf, d + 36, RDATA_RVA + ords_off as u32);
            put_u32(&mut buf, opt + 0x70, RDATA_RVA + dir_off as u32);
            put_u32(&mut buf, opt + 0x70 + 4, (cursor - dir_off) as u32);
        }

        let reloc_off = alloc(&mut cursor, 8, 4);
        assert!(cursor <= RDATA_SIZE, "test PE .rdata overflow");
        put_u32(&mut buf, RDATA_RAW + reloc_off, TEXT_RVA);
        put_u32(&mut buf, RDATA_RAW + reloc_off + 4, 8);
        put_u32(&mut buf, opt + 0x70 + 5 * 8, RDATA_RVA + reloc_off as u32);
        put_u32(&mut buf, opt + 0x70 + 5 * 8 + 4, 8);

        buf
    }

    fn temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-r5c3-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test temp dir");
        dir
    }

    fn load_into_registry(
        registry: &Arc<ModuleRegistry>,
        dir: &Path,
        file: &str,
        stubs_out: Option<&Mutex<Vec<(String, Vec<usize>)>>>,
    ) -> anyhow::Result<Option<usize>> {
        registry.hold_loader_lock(|| {
            if let Some(base) = registry.image_named(file) {
                return Ok(Some(base));
            }
            if let Some(base) = unsafe { registry.attach_staged_in_active_txn(file)? } {
                return Ok(Some(base));
            }
            let mut txn = registry.begin_load()?;
            let wanted = |dll: &str| {
                !dll.eq_ignore_ascii_case("test_host.dll")
                    && !dll.eq_ignore_ascii_case("missing.dll")
                    && registry.image_named(dll).is_none()
                    && !registry.has_staged_in_active_txn(dll)
            };
            let new = vesuvite_loader::load_title_dll(file, dir, dir, &wanted)?;
            if new.is_empty() {
                txn.commit();
                return Ok(None);
            }
            for (name, dll) in new {
                txn.stage_mapped(name.clone(), dir.join(&name), dll);
            }
            txn.begin_binding();
            let resolver = txn.resolver(&HostHookResolver);
            let mut noop = |_: &str, _: vesuvite_loader::BindReport| {};
            txn.bind_all(&resolver, UnimplementedPolicy::ReturnZero, &mut noop)?;
            if let Some(out) = stubs_out {
                out.lock()
                    .unwrap()
                    .push((file.to_owned(), txn.stub_bases()));
            }
            unsafe { txn.attach_all()? };
            let base = txn.target_base();
            txn.commit();
            Ok(base)
        })
    }

    fn unload_committed(registry: &Arc<ModuleRegistry>) {
        let committed = registry.snapshot();
        for (_, img) in committed.into_iter().rev() {
            registry.forget_image(img.base());
            unsafe {
                img.detach();
                img.unload();
            }
        }
    }

    #[test]
    fn late_load_bind_failure_rolls_back_registry_and_stubs() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("bind-fail");
        let dep_bytes = build_test_dll("dep.dll", &[("missing.dll", &["MissingFn"])], None, false);
        let bad_bytes = build_test_dll("bad.dll", &[("missing.dll", &["BadFn"])], None, false);
        let dep_prep = vesuvite_loader::prepare(&dep_bytes).expect("prepare dep");
        let mut bad_prep = vesuvite_loader::prepare(&bad_bytes).expect("prepare bad");
        bad_prep.info.imports[0].entries[0].iat_slot_rva = bad_prep.info.size_of_image;

        let dep = vesuvite_loader::load(&dep_prep, &dir).expect("map dep");
        let bad = vesuvite_loader::load(&bad_prep, &dir).expect("map bad");
        let dep_base = dep.base();
        let bad_base = bad.base();

        let registry = ModuleRegistry::new();
        let stub_base = {
            let mut txn = registry.begin_load().expect("begin_load");
            txn.stage_mapped("dep.dll".into(), dir.join("dep.dll"), dep.clone());
            txn.stage_mapped("bad.dll".into(), dir.join("bad.dll"), bad.clone());
            assert_eq!(registry.module_state(dep_base), Some(ModuleState::Mapping));
            assert_eq!(registry.image_named("dep.dll"), None);
            assert_eq!(registry.image_path(dep_base), None);
            assert!(registry.snapshot().is_empty());

            txn.begin_binding();
            assert_eq!(registry.module_state(dep_base), Some(ModuleState::Binding));
            assert_eq!(registry.image_named("dep.dll"), None);
            assert!(registry.snapshot().is_empty());

            let resolver = txn.resolver(&HostHookResolver);
            let report = txn
                .bind_image(&dep, &resolver, UnimplementedPolicy::ReturnZero)
                .expect("dep bind should succeed");
            assert_eq!(report.missing.len(), 1);
            let stubs = txn.stub_bases();
            assert_eq!(stubs.len(), 1);
            let stub_base = stubs[0];
            assert!(!stub_unmapped(stub_base), "sealed stubs should be readable before rollback");
            assert!(readable(dep_base));
            assert!(readable(bad_base));

            let err = txn.bind_image(&bad, &resolver, UnimplementedPolicy::ReturnZero);
            assert!(err.is_err(), "bad.dll out-of-image IAT slot must fail bind");
            stub_base
        };

        assert!(stub_unmapped(stub_base), "rolled-back stub mapping must be unmapped");
        assert!(!readable(dep_base), "rolled-back dep image must be unmapped");
        assert!(!readable(bad_base), "rolled-back bad image must be unmapped");
        assert_eq!(registry.image_named("dep.dll"), None);
        assert_eq!(registry.image_named("bad.dll"), None);
        assert_eq!(registry.image_path(dep_base), None);
        assert!(registry.snapshot().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nested_child_rolls_back_with_outer() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("nested-child");
        std::fs::write(
            dir.join("outer.dll"),
            build_test_dll(
                "outer.dll",
                &[
                    ("test_host.dll", &["dll_main_entry"]),
                    ("missing.dll", &["OuterMissing"]),
                ],
                None,
                true,
            ),
        )
        .expect("write outer");
        std::fs::write(
            dir.join("child.dll"),
            build_test_dll(
                "child.dll",
                &[
                    ("test_host.dll", &["dll_main_entry"]),
                    ("missing.dll", &["ChildMissing"]),
                ],
                None,
                true,
            ),
        )
        .expect("write child");

        let registry = ModuleRegistry::new();
        let stubs = Arc::new(Mutex::new(Vec::<(String, Vec<usize>)>::new()));
        let outer_base = Arc::new(AtomicUsize::new(0));
        let child_base = Arc::new(AtomicUsize::new(0));
        let events = Arc::new(Mutex::new(Vec::<(String, u32)>::new()));
        let known_names = Arc::new(Mutex::new(HashMap::<usize, String>::new()));

        let reg_cb = Arc::clone(&registry);
        let dir_cb = dir.clone();
        let stubs_cb = Arc::clone(&stubs);
        let outer_cb = Arc::clone(&outer_base);
        let child_cb = Arc::clone(&child_base);
        let events_cb = Arc::clone(&events);
        let names_cb = Arc::clone(&known_names);

        let _guard = HookGuard::install(move |hinst, reason| {
            let name = if reason == DLL_PROCESS_ATTACH {
                let n = reg_cb
                    .image_path(hinst)
                    .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
                    .unwrap_or_default();
                names_cb.lock().unwrap().insert(hinst, n.clone());
                n
            } else {
                assert_eq!(reg_cb.image_path(hinst), None);
                names_cb.lock().unwrap().get(&hinst).cloned().unwrap_or_default()
            };
            events_cb.lock().unwrap().push((name.clone(), reason));
            if reason == DLL_PROCESS_ATTACH && name == "outer.dll" {
                outer_cb.store(hinst, Ordering::Release);
                let cb = load_into_registry(&reg_cb, &dir_cb, "child.dll", Some(&stubs_cb))
                    .expect("nested child load")
                    .expect("child base");
                child_cb.store(cb, Ordering::Release);
                return 0;
            }
            1
        });

        let res = load_into_registry(&registry, &dir, "outer.dll", Some(&stubs));
        assert!(res.is_err(), "outer DllMain returned FALSE");

        let ob = outer_base.load(Ordering::Acquire);
        let cb = child_base.load(Ordering::Acquire);
        assert_ne!(ob, 0);
        assert_ne!(cb, 0);
        assert!(!readable(ob));
        assert!(!readable(cb));

        let recorded_stubs = stubs.lock().unwrap().clone();
        assert_eq!(recorded_stubs.len(), 2);
        for (_, bases) in recorded_stubs {
            for sb in bases {
                assert!(stub_unmapped(sb), "nested stub mapping must be unmapped");
            }
        }

        let detaches: Vec<String> = events
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, r)| *r == DLL_PROCESS_DETACH)
            .map(|(n, _)| n.clone())
            .collect();
        assert_eq!(detaches, vec!["child.dll", "outer.dll"]);
        assert_eq!(registry.image_named("outer.dll"), None);
        assert_eq!(registry.image_named("child.dll"), None);
        assert!(registry.snapshot().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn grandchild_importing_outer_attaching_rolls_back() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("grandchild");
        std::fs::write(
            dir.join("outer.dll"),
            build_test_dll(
                "outer.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                Some(("outer_export", 42)),
                true,
            ),
        )
        .expect("write outer");
        std::fs::write(
            dir.join("child.dll"),
            build_test_dll(
                "child.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                None,
                true,
            ),
        )
        .expect("write child");
        std::fs::write(
            dir.join("grandchild.dll"),
            build_test_dll(
                "grandchild.dll",
                &[
                    ("test_host.dll", &["dll_main_entry"]),
                    ("outer.dll", &["outer_export"]),
                    ("missing.dll", &["GcMissing"]),
                ],
                None,
                true,
            ),
        )
        .expect("write grandchild");

        let registry = ModuleRegistry::new();
        let stubs = Arc::new(Mutex::new(Vec::<(String, Vec<usize>)>::new()));
        let bases = Arc::new(Mutex::new(Vec::<(String, usize)>::new()));
        let detaches = Arc::new(Mutex::new(Vec::<String>::new()));
        let gc_called_outer = Arc::new(Mutex::new(Vec::<u32>::new()));
        let known_names = Arc::new(Mutex::new(HashMap::<usize, String>::new()));

        let reg_cb = Arc::clone(&registry);
        let dir_cb = dir.clone();
        let stubs_cb = Arc::clone(&stubs);
        let bases_cb = Arc::clone(&bases);
        let detaches_cb = Arc::clone(&detaches);
        let called_cb = Arc::clone(&gc_called_outer);
        let names_cb = Arc::clone(&known_names);

        let _guard = HookGuard::install(move |hinst, reason| {
            if reason == DLL_PROCESS_DETACH {
                assert_eq!(reg_cb.image_path(hinst), None);
                let name = names_cb
                    .lock()
                    .unwrap()
                    .get(&hinst)
                    .cloned()
                    .unwrap_or_default();
                detaches_cb.lock().unwrap().push(name.clone());
                if name == "grandchild.dll" {
                    let iat_fn: extern "win64" fn() -> u32 = unsafe {
                        let ptr = ((hinst + 0x2010) as *const usize).read_volatile();
                        std::mem::transmute(ptr)
                    };
                    called_cb.lock().unwrap().push(iat_fn());
                }
                return 1;
            }
            let name = reg_cb
                .image_path(hinst)
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
                .unwrap_or_default();
            names_cb.lock().unwrap().insert(hinst, name.clone());
            bases_cb.lock().unwrap().push((name.clone(), hinst));
            match name.as_str() {
                "outer.dll" => {
                    let _ = load_into_registry(&reg_cb, &dir_cb, "child.dll", Some(&stubs_cb))
                        .expect("load child")
                        .expect("child base");
                    0
                }
                "child.dll" => {
                    let _ = load_into_registry(&reg_cb, &dir_cb, "grandchild.dll", Some(&stubs_cb))
                        .expect("load grandchild")
                        .expect("grandchild base");
                    1
                }
                "grandchild.dll" => {
                    let iat_fn: extern "win64" fn() -> u32 = unsafe {
                        let ptr = ((hinst + 0x2010) as *const usize).read_volatile();
                        std::mem::transmute(ptr)
                    };
                    called_cb.lock().unwrap().push(iat_fn());
                    1
                }
                _ => 1,
            }
        });

        let res = load_into_registry(&registry, &dir, "outer.dll", Some(&stubs));
        assert!(res.is_err());

        assert_eq!(*gc_called_outer.lock().unwrap(), vec![42, 42]);
        assert_eq!(
            *detaches.lock().unwrap(),
            vec!["grandchild.dll", "child.dll", "outer.dll"]
        );
        for (_, b) in bases.lock().unwrap().iter() {
            assert!(!readable(*b), "rolled-back image must be unmapped");
        }
        for (_, sb_list) in stubs.lock().unwrap().iter() {
            for &sb in sb_list {
                assert!(stub_unmapped(sb), "rolled-back stub must be unmapped");
            }
        }
        assert!(registry.snapshot().is_empty());
        assert_eq!(registry.image_named("outer.dll"), None);
        assert_eq!(registry.image_named("child.dll"), None);
        assert_eq!(registry.image_named("grandchild.dll"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn joined_child_visible_to_same_thread_not_to_snapshot() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("visibility");
        std::fs::write(
            dir.join("outer.dll"),
            build_test_dll(
                "outer.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                None,
                true,
            ),
        )
        .expect("write outer");
        std::fs::write(
            dir.join("child.dll"),
            build_test_dll(
                "child.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                None,
                true,
            ),
        )
        .expect("write child");

        let registry = ModuleRegistry::new();
        let entered = Arc::new(Barrier::new(2));
        let checked = Arc::new(Barrier::new(2));
        let child_base = Arc::new(AtomicUsize::new(0));

        let reg_obs = Arc::clone(&registry);
        let ent_obs = Arc::clone(&entered);
        let chk_obs = Arc::clone(&checked);
        let cb_obs = Arc::clone(&child_base);
        let observer = std::thread::spawn(move || {
            ent_obs.wait();
            let cb = cb_obs.load(Ordering::Acquire);
            assert_ne!(cb, 0);
            assert_eq!(reg_obs.image_named("outer.dll"), None);
            assert_eq!(reg_obs.image_named("child.dll"), None);
            assert_eq!(reg_obs.image_path(cb), None);
            assert!(reg_obs.snapshot().is_empty());
            chk_obs.wait();
        });

        let reg_cb = Arc::clone(&registry);
        let dir_cb = dir.clone();
        let ent_cb = Arc::clone(&entered);
        let chk_cb = Arc::clone(&checked);
        let cb_cb = Arc::clone(&child_base);
        let _guard = HookGuard::install(move |hinst, reason| {
            let name = reg_cb
                .image_path(hinst)
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
                .unwrap_or_default();
            if reason == DLL_PROCESS_ATTACH && name == "outer.dll" {
                let cb = load_into_registry(&reg_cb, &dir_cb, "child.dll", None)
                    .expect("load child")
                    .expect("child base");
                cb_cb.store(cb, Ordering::Release);
                assert_eq!(reg_cb.image_named("child.dll"), Some(cb));
                assert_eq!(reg_cb.module_state(cb), Some(ModuleState::Attaching));
                assert!(reg_cb.snapshot().is_empty());
                ent_cb.wait();
                chk_cb.wait();
            }
            1
        });

        let ob = load_into_registry(&registry, &dir, "outer.dll", None)
            .expect("outer load")
            .expect("outer base");
        observer.join().expect("observer thread");

        let cb = child_base.load(Ordering::Acquire);
        assert_eq!(registry.module_state(ob), Some(ModuleState::Ready));
        assert_eq!(registry.module_state(cb), Some(ModuleState::Ready));
        assert_eq!(registry.image_named("outer.dll"), Some(ob));
        assert_eq!(registry.image_named("child.dll"), Some(cb));
        assert_eq!(registry.snapshot().len(), 2);

        unload_committed(&registry);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dllmain_sees_itself_attaching() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("self-attaching");
        std::fs::write(
            dir.join("self_check.dll"),
            build_test_dll(
                "self_check.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                None,
                true,
            ),
        )
        .expect("write self_check");

        let registry = ModuleRegistry::new();
        let saw_self = Arc::new(Mutex::new(false));
        let reg_cb = Arc::clone(&registry);
        let saw_cb = Arc::clone(&saw_self);
        let _guard = HookGuard::install(move |hinst, reason| {
            if reason == DLL_PROCESS_ATTACH {
                assert_eq!(reg_cb.image_named("self_check.dll"), Some(hinst));
                assert!(reg_cb.image_path(hinst).is_some());
                assert_eq!(reg_cb.module_state(hinst), Some(ModuleState::Attaching));
                assert!(reg_cb.snapshot().is_empty());
                *saw_cb.lock().unwrap() = true;
            }
            1
        });

        let base = load_into_registry(&registry, &dir, "self_check.dll", None)
            .expect("self_check load")
            .expect("base");
        assert!(*saw_self.lock().unwrap());
        assert_eq!(registry.module_state(base), Some(ModuleState::Ready));
        assert_eq!(registry.snapshot().len(), 1);

        unload_committed(&registry);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reentrant_committed_only_child_rolls_back_with_outer() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("committed-only-child");
        std::fs::write(
            dir.join("base_committed.dll"),
            build_test_dll(
                "base_committed.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                Some(("base_fn", 77)),
                true,
            ),
        )
        .expect("write base_committed");
        std::fs::write(
            dir.join("outer_fail.dll"),
            build_test_dll(
                "outer_fail.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                None,
                true,
            ),
        )
        .expect("write outer_fail");
        std::fs::write(
            dir.join("committed_only_child.dll"),
            build_test_dll(
                "committed_only_child.dll",
                &[
                    ("test_host.dll", &["dll_main_entry"]),
                    ("base_committed.dll", &["base_fn"]),
                    ("missing.dll", &["ChildUnresolved"]),
                ],
                None,
                true,
            ),
        )
        .expect("write committed_only_child");

        let registry = ModuleRegistry::new();
        let committed_base = load_into_registry(&registry, &dir, "base_committed.dll", None)
            .expect("load base_committed")
            .expect("committed base");
        assert_eq!(registry.module_state(committed_base), Some(ModuleState::Ready));
        assert_eq!(registry.snapshot().len(), 1);

        let stubs = Arc::new(Mutex::new(Vec::<(String, Vec<usize>)>::new()));
        let outer_base = Arc::new(AtomicUsize::new(0));
        let child_base = Arc::new(AtomicUsize::new(0));
        let detaches = Arc::new(Mutex::new(Vec::<String>::new()));
        let child_call_result = Arc::new(AtomicUsize::new(0));
        let known_names = Arc::new(Mutex::new(HashMap::<usize, String>::new()));

        let reg_cb = Arc::clone(&registry);
        let dir_cb = dir.clone();
        let stubs_cb = Arc::clone(&stubs);
        let outer_cb = Arc::clone(&outer_base);
        let child_cb = Arc::clone(&child_base);
        let detaches_cb = Arc::clone(&detaches);
        let call_cb = Arc::clone(&child_call_result);
        let names_cb = Arc::clone(&known_names);

        let _guard = HookGuard::install(move |hinst, reason| {
            if reason == DLL_PROCESS_DETACH {
                assert_eq!(reg_cb.image_path(hinst), None);
                let name = names_cb
                    .lock()
                    .unwrap()
                    .get(&hinst)
                    .cloned()
                    .unwrap_or_default();
                detaches_cb.lock().unwrap().push(name);
                return 1;
            }
            let name = reg_cb
                .image_path(hinst)
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
                .unwrap_or_default();
            names_cb.lock().unwrap().insert(hinst, name.clone());
            if name == "outer_fail.dll" {
                outer_cb.store(hinst, Ordering::Release);
                let cb = load_into_registry(
                    &reg_cb,
                    &dir_cb,
                    "committed_only_child.dll",
                    Some(&stubs_cb),
                )
                .expect("load child")
                .expect("child base");
                child_cb.store(cb, Ordering::Release);
                assert_eq!(reg_cb.module_state(cb), Some(ModuleState::Attaching));
                assert_eq!(reg_cb.snapshot().len(), 1);
                return 0;
            }
            if name == "committed_only_child.dll" {
                let iat_fn: extern "win64" fn() -> u32 = unsafe {
                    let ptr = ((hinst + 0x2010) as *const usize).read_volatile();
                    std::mem::transmute(ptr)
                };
                call_cb.store(iat_fn() as usize, Ordering::Release);
            }
            1
        });

        let res = load_into_registry(&registry, &dir, "outer_fail.dll", Some(&stubs));
        assert!(res.is_err());

        assert_eq!(child_call_result.load(Ordering::Acquire), 77);
        assert_eq!(
            *detaches.lock().unwrap(),
            vec!["committed_only_child.dll", "outer_fail.dll"]
        );
        assert!(!readable(outer_base.load(Ordering::Acquire)));
        assert!(!readable(child_base.load(Ordering::Acquire)));
        for (_, sb_list) in stubs.lock().unwrap().iter() {
            for &sb in sb_list {
                assert!(stub_unmapped(sb));
            }
        }
        assert!(readable(committed_base));
        assert_eq!(registry.image_named("outer_fail.dll"), None);
        assert_eq!(registry.image_named("committed_only_child.dll"), None);
        assert_eq!(registry.image_named("base_committed.dll"), Some(committed_base));
        assert_eq!(registry.snapshot().len(), 1);

        unload_committed(&registry);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detach_load_cannot_commit_dependency_on_rolling_back_image() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("detach-load");
        std::fs::write(
            dir.join("rb_outer.dll"),
            build_test_dll(
                "rb_outer.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                Some(("outer_fn", 99)),
                true,
            ),
        )
        .expect("write rb_outer");
        std::fs::write(
            dir.join("rb_child.dll"),
            build_test_dll(
                "rb_child.dll",
                &[
                    ("test_host.dll", &["dll_main_entry"]),
                    ("missing.dll", &["ChildMiss"]),
                ],
                None,
                true,
            ),
        )
        .expect("write rb_child");
        std::fs::write(
            dir.join("rb_detach_dep.dll"),
            build_test_dll(
                "rb_detach_dep.dll",
                &[
                    ("test_host.dll", &["dll_main_entry"]),
                    ("rb_outer.dll", &["outer_fn"]),
                    ("missing.dll", &["DetachMiss"]),
                ],
                None,
                true,
            ),
        )
        .expect("write rb_detach_dep");
        std::fs::write(
            dir.join("rb_after.dll"),
            build_test_dll(
                "rb_after.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                None,
                true,
            ),
        )
        .expect("write rb_after");

        let registry = ModuleRegistry::new();
        let stubs = Arc::new(Mutex::new(Vec::<(String, Vec<usize>)>::new()));
        let outer_base = Arc::new(AtomicUsize::new(0));
        let child_base = Arc::new(AtomicUsize::new(0));
        let known_names = Arc::new(Mutex::new(HashMap::<usize, String>::new()));
        let detach_load_rejected = Arc::new(Mutex::new(false));
        let detach_dep_attached = Arc::new(Mutex::new(false));

        let reg_cb = Arc::clone(&registry);
        let dir_cb = dir.clone();
        let stubs_cb = Arc::clone(&stubs);
        let outer_cb = Arc::clone(&outer_base);
        let child_cb = Arc::clone(&child_base);
        let names_cb = Arc::clone(&known_names);
        let rejected_cb = Arc::clone(&detach_load_rejected);
        let dep_att_cb = Arc::clone(&detach_dep_attached);

        let _guard = HookGuard::install(move |hinst, reason| {
            if reason == DLL_PROCESS_DETACH {
                let name = names_cb
                    .lock()
                    .unwrap()
                    .get(&hinst)
                    .cloned()
                    .unwrap_or_default();
                if name == "rb_child.dll" {
                    let ob = outer_cb.load(Ordering::Acquire);
                    assert_eq!(reg_cb.module_state(ob), Some(ModuleState::RollingBack));
                    assert_eq!(reg_cb.module_state(hinst), Some(ModuleState::RollingBack));
                    assert_eq!(reg_cb.image_named("rb_outer.dll"), None);
                    assert_eq!(reg_cb.image_named("rb_child.dll"), None);
                    assert_eq!(reg_cb.image_path(ob), None);
                    assert_eq!(reg_cb.image_path(hinst), None);
                    assert!(
                        vesuvite_loader::linux::mmap::find_loaded_image_by_name("rb_outer.dll")
                            .is_none()
                    );
                    assert!(reg_cb.begin_load().is_err());
                    let attempt =
                        load_into_registry(&reg_cb, &dir_cb, "rb_detach_dep.dll", Some(&stubs_cb));
                    assert!(attempt.is_err());
                    *rejected_cb.lock().unwrap() = true;
                }
                return 1;
            }
            let name = reg_cb
                .image_path(hinst)
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
                .unwrap_or_default();
            names_cb.lock().unwrap().insert(hinst, name.clone());
            if name == "rb_outer.dll" {
                outer_cb.store(hinst, Ordering::Release);
                let cb = load_into_registry(&reg_cb, &dir_cb, "rb_child.dll", Some(&stubs_cb))
                    .expect("load child")
                    .expect("child base");
                child_cb.store(cb, Ordering::Release);
                return 0;
            }
            if name == "rb_detach_dep.dll" {
                *dep_att_cb.lock().unwrap() = true;
            }
            1
        });

        let res = load_into_registry(&registry, &dir, "rb_outer.dll", Some(&stubs));
        assert!(res.is_err());
        assert!(*detach_load_rejected.lock().unwrap());
        assert!(!*detach_dep_attached.lock().unwrap());
        assert!(!readable(outer_base.load(Ordering::Acquire)));
        assert!(!readable(child_base.load(Ordering::Acquire)));
        for (_, sb_list) in stubs.lock().unwrap().iter() {
            for &sb in sb_list {
                assert!(stub_unmapped(sb));
            }
        }
        assert!(registry.snapshot().is_empty());
        assert_eq!(registry.image_named("rb_detach_dep.dll"), None);

        let after_base = load_into_registry(&registry, &dir, "rb_after.dll", None)
            .expect("load after rollback")
            .expect("after base");
        assert_eq!(registry.module_state(after_base), Some(ModuleState::Ready));
        unload_committed(&registry);
        let _ = std::fs::remove_dir_all(&dir);
    }

    unsafe extern "win64" fn noop_win64_thread(_param: *mut c_void) -> u32 {
        0
    }

    fn run_win64_thread_roundtrip() {
        let done = Arc::new(Barrier::new(2));
        let done_exit = Arc::clone(&done);
        let _thread = vesuvite_loader::linux::threads::spawn_win64_thread(
            noop_win64_thread,
            std::ptr::null_mut(),
            0,
            false,
            Some(Box::new(move || {
                done_exit.wait();
            })),
        )
        .expect("spawn_win64_thread");
        done.wait();
    }

    #[test]
    fn joined_dll_not_notified_on_other_thread_before_commit() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("thread-notify-gate");
        for name in ["th_committed.dll", "th_outer.dll", "th_child.dll"] {
            std::fs::write(
                dir.join(name),
                build_test_dll(name, &[("test_host.dll", &["dll_main_entry"])], None, true),
            )
            .expect("write dll");
        }

        let registry = ModuleRegistry::new();
        let notify_log = Arc::new(Mutex::new(Vec::<(usize, u32)>::new()));
        let _notify_guard = ThreadNotifyGuard::install(Arc::clone(&notify_log));

        let committed_base = load_into_registry(&registry, &dir, "th_committed.dll", None)
            .expect("load committed")
            .expect("committed base");

        let entered = Arc::new(Barrier::new(2));
        let checked = Arc::new(Barrier::new(2));
        let outer_base = Arc::new(AtomicUsize::new(0));
        let child_base = Arc::new(AtomicUsize::new(0));
        let known_names = Arc::new(Mutex::new(HashMap::<usize, String>::new()));

        let ent_worker = Arc::clone(&entered);
        let chk_worker = Arc::clone(&checked);
        let worker = std::thread::spawn(move || {
            ent_worker.wait();
            run_win64_thread_roundtrip();
            chk_worker.wait();
        });

        {
            let reg_cb = Arc::clone(&registry);
            let dir_cb = dir.clone();
            let ent_cb = Arc::clone(&entered);
            let chk_cb = Arc::clone(&checked);
            let outer_cb = Arc::clone(&outer_base);
            let child_cb = Arc::clone(&child_base);
            let names_cb = Arc::clone(&known_names);
            let _guard = HookGuard::install(move |hinst, reason| {
                if reason != DLL_PROCESS_ATTACH {
                    return 1;
                }
                let name = reg_cb
                    .image_path(hinst)
                    .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
                    .unwrap_or_default();
                names_cb.lock().unwrap().insert(hinst, name.clone());
                if name == "th_outer.dll" {
                    outer_cb.store(hinst, Ordering::Release);
                    let cb = load_into_registry(&reg_cb, &dir_cb, "th_child.dll", None)
                        .expect("load child")
                        .expect("child base");
                    child_cb.store(cb, Ordering::Release);
                    ent_cb.wait();
                    chk_cb.wait();
                    return 0;
                }
                1
            });

            let res = load_into_registry(&registry, &dir, "th_outer.dll", None);
            assert!(res.is_err());
        }
        worker.join().expect("worker join");

        let ob = outer_base.load(Ordering::Acquire);
        let cb = child_base.load(Ordering::Acquire);
        assert_ne!(ob, 0);
        assert_ne!(cb, 0);
        assert!(!readable(ob));
        assert!(!readable(cb));

        let pre_commit_events = notify_log.lock().unwrap().clone();
        assert!(pre_commit_events.contains(&(committed_base, 2)));
        assert!(pre_commit_events.contains(&(committed_base, 3)));
        assert!(!pre_commit_events.iter().any(|(b, _)| *b == ob || *b == cb));

        notify_log.lock().unwrap().clear();
        run_win64_thread_roundtrip();
        let post_rollback_events = notify_log.lock().unwrap().clone();
        assert_eq!(
            post_rollback_events,
            vec![(committed_base, 2), (committed_base, 3)]
        );

        notify_log.lock().unwrap().clear();
        let outer2_base = Arc::new(AtomicUsize::new(0));
        let child2_base = Arc::new(AtomicUsize::new(0));
        {
            let reg_cb = Arc::clone(&registry);
            let dir_cb = dir.clone();
            let o2_cb = Arc::clone(&outer2_base);
            let c2_cb = Arc::clone(&child2_base);
            let _guard = HookGuard::install(move |hinst, reason| {
                if reason != DLL_PROCESS_ATTACH {
                    return 1;
                }
                let name = reg_cb
                    .image_path(hinst)
                    .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
                    .unwrap_or_default();
                if name == "th_outer.dll" {
                    o2_cb.store(hinst, Ordering::Release);
                    let cb = load_into_registry(&reg_cb, &dir_cb, "th_child.dll", None)
                        .expect("load child commit")
                        .expect("child base");
                    c2_cb.store(cb, Ordering::Release);
                }
                1
            });
            let loaded = load_into_registry(&registry, &dir, "th_outer.dll", None)
                .expect("commit outer")
                .expect("outer2 base");
            assert_eq!(loaded, outer2_base.load(Ordering::Acquire));
        }

        let o2 = outer2_base.load(Ordering::Acquire);
        let c2 = child2_base.load(Ordering::Acquire);
        run_win64_thread_roundtrip();
        let post_commit_events = notify_log.lock().unwrap().clone();
        assert_eq!(
            post_commit_events,
            vec![
                (committed_base, 2),
                (o2, 2),
                (c2, 2),
                (c2, 3),
                (o2, 3),
                (committed_base, 3),
            ]
        );

        unload_committed(&registry);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn forwarder_respects_txn_visibility() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("forwarder-vis");
        std::fs::write(
            dir.join("fwd_hub.dll"),
            build_test_dll_ex(
                "fwd_hub.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                Some(TestExport::Forward("fwd_to_target", "fwd_target.secret_fn")),
                true,
            ),
        )
        .expect("write fwd_hub");
        std::fs::write(
            dir.join("fwd_target.dll"),
            build_test_dll_ex(
                "fwd_target.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                Some(TestExport::Code("secret_fn", 123)),
                true,
            ),
        )
        .expect("write fwd_target");
        std::fs::write(
            dir.join("fwd_batch_dep.dll"),
            build_test_dll_ex(
                "fwd_batch_dep.dll",
                &[],
                Some(TestExport::Code("batch_fn", 321)),
                false,
            ),
        )
        .expect("write fwd_batch_dep");
        std::fs::write(
            dir.join("fwd_batch_mid.dll"),
            build_test_dll_ex(
                "fwd_batch_mid.dll",
                &[("fwd_batch_dep.dll", &["batch_fn"])],
                Some(TestExport::Forward("mid_fn", "fwd_batch_dep.batch_fn")),
                false,
            ),
        )
        .expect("write fwd_batch_mid");
        std::fs::write(
            dir.join("fwd_batch_user.dll"),
            build_test_dll(
                "fwd_batch_user.dll",
                &[("fwd_batch_mid.dll", &["mid_fn"])],
                None,
                false,
            ),
        )
        .expect("write fwd_batch_user");

        let registry = ModuleRegistry::new();
        let hub_base = load_into_registry(&registry, &dir, "fwd_hub.dll", None)
            .expect("load hub")
            .expect("hub base");
        let hub_img = registry
            .snapshot()
            .into_iter()
            .find(|(_, img)| img.base() == hub_base)
            .map(|(_, img)| img)
            .expect("hub image");
        assert_eq!(hub_img.export("fwd_to_target"), None);

        let mapped_pre_stage =
            vesuvite_loader::load_title_dll("fwd_target.dll", &dir, &dir, &|dll| {
                !dll.eq_ignore_ascii_case("test_host.dll")
            })
            .expect("map pre-stage");
        assert_eq!(mapped_pre_stage.len(), 1);
        let (_, target_img) = mapped_pre_stage.into_iter().next().unwrap();
        let target_base = target_img.base();
        let target_info = target_img.info().clone();
        let secret_sym = ImportSymbol::Name {
            hint: 0,
            name: "secret_fn".to_owned(),
        };

        assert!(vesuvite_loader::linux::mmap::find_loaded_image_by_name("fwd_target.dll").is_none());
        assert_eq!(hub_img.export("fwd_to_target"), None);
        assert_eq!(
            vesuvite_loader::linux::mmap::lookup_export(target_base, &target_info, &secret_sym),
            None
        );

        let mut txn = registry.begin_load().expect("begin target txn");
        txn.stage_mapped(
            "fwd_target.dll".to_owned(),
            dir.join("fwd_target.dll"),
            target_img.clone(),
        );
        assert_eq!(hub_img.export("fwd_to_target"), None);
        txn.begin_binding();
        assert_eq!(hub_img.export("fwd_to_target"), None);
        let resolver = txn.resolver(&HostHookResolver);
        let mut noop = |_: &str, _: vesuvite_loader::BindReport| {};
        txn.bind_all(&resolver, UnimplementedPolicy::ReturnZero, &mut noop)
            .expect("bind target");

        let entered = Arc::new(Barrier::new(2));
        let checked = Arc::new(Barrier::new(2));
        let hub_obs = hub_img.clone();
        let info_obs = target_info.clone();
        let ent_obs = Arc::clone(&entered);
        let chk_obs = Arc::clone(&checked);
        let observer = std::thread::spawn(move || {
            let sym = ImportSymbol::Name {
                hint: 0,
                name: "secret_fn".to_owned(),
            };
            ent_obs.wait();
            assert!(
                vesuvite_loader::linux::mmap::find_loaded_image_by_name("fwd_target.dll").is_none()
            );
            assert_eq!(hub_obs.export("fwd_to_target"), None);
            assert_eq!(
                vesuvite_loader::linux::mmap::lookup_export(target_base, &info_obs, &sym),
                None
            );
            chk_obs.wait();
        });

        let owner_saw = Arc::new(AtomicUsize::new(0));
        {
            let hub_cb = hub_img.clone();
            let ent_cb = Arc::clone(&entered);
            let chk_cb = Arc::clone(&checked);
            let saw_cb = Arc::clone(&owner_saw);
            let _guard = HookGuard::install(move |_hinst, reason| {
                if reason == DLL_PROCESS_ATTACH {
                    let addr = hub_cb
                        .export("fwd_to_target")
                        .expect("owning thread sees forwarder while Attaching");
                    let f: extern "win64" fn() -> u32 = unsafe { std::mem::transmute(addr) };
                    saw_cb.store(f() as usize, Ordering::Release);
                    ent_cb.wait();
                    chk_cb.wait();
                }
                1
            });
            unsafe { txn.attach_all() }.expect("attach target");
        }
        observer.join().expect("observer join");
        assert_eq!(owner_saw.load(Ordering::Acquire), 123);

        txn.commit();

        let hub_after = hub_img.clone();
        let after_thread = std::thread::spawn(move || {
            let addr = hub_after
                .export("fwd_to_target")
                .expect("other thread sees forwarder after commit");
            let f: extern "win64" fn() -> u32 = unsafe { std::mem::transmute(addr) };
            assert_eq!(f(), 123);
        });
        after_thread.join().expect("after thread join");

        let user_base = load_into_registry(&registry, &dir, "fwd_batch_user.dll", None)
            .expect("load batch forwarder user")
            .expect("user base");
        let iat_fn: extern "win64" fn() -> u32 = unsafe {
            let ptr = ((user_base + 0x2000) as *const usize).read_volatile();
            std::mem::transmute(ptr)
        };
        assert_eq!(iat_fn(), 321);

        unload_committed(&registry);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reentrant_load_of_staged_batch_sibling_does_not_remap() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("reentrant-sibling");
        std::fs::write(
            dir.join("batch_a.dll"),
            build_test_dll(
                "batch_a.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                Some(("a_fn", 11)),
                true,
            ),
        )
        .expect("write batch_a");
        std::fs::write(
            dir.join("batch_b.dll"),
            build_test_dll(
                "batch_b.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                Some(("b_value", 55)),
                true,
            ),
        )
        .expect("write batch_b");
        std::fs::write(
            dir.join("batch_d.dll"),
            build_test_dll(
                "batch_d.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                Some(("d_value", 88)),
                true,
            ),
        )
        .expect("write batch_d");
        std::fs::write(
            dir.join("batch_c.dll"),
            build_test_dll(
                "batch_c.dll",
                &[
                    ("test_host.dll", &["dll_main_entry"]),
                    ("batch_b.dll", &["b_value"]),
                    ("batch_d.dll", &["d_value"]),
                ],
                None,
                true,
            ),
        )
        .expect("write batch_c");
        std::fs::write(
            dir.join("batch_root.dll"),
            build_test_dll(
                "batch_root.dll",
                &[
                    ("test_host.dll", &["dll_main_entry"]),
                    ("batch_a.dll", &["a_fn"]),
                    ("batch_b.dll", &["b_value"]),
                    ("batch_d.dll", &["d_value"]),
                ],
                None,
                true,
            ),
        )
        .expect("write batch_root");

        let registry = ModuleRegistry::new();

        let b_attach_count = Arc::new(AtomicUsize::new(0));
        let d_attach_count = Arc::new(AtomicUsize::new(0));
        let b_returned_base = Arc::new(AtomicUsize::new(0));
        let b_seen_hinst = Arc::new(AtomicUsize::new(0));
        let d_seen_hinst = Arc::new(AtomicUsize::new(0));
        let c_called_b = Arc::new(AtomicUsize::new(0));
        let c_called_d = Arc::new(AtomicUsize::new(0));
        let attach_order = Arc::new(Mutex::new(Vec::<String>::new()));
        let detach_order = Arc::new(Mutex::new(Vec::<String>::new()));
        let known_names = Arc::new(Mutex::new(HashMap::<usize, String>::new()));
        let fail_root = Arc::new(Mutex::new(true));

        let run_once = |should_fail_root: bool| {
            b_attach_count.store(0, Ordering::Release);
            d_attach_count.store(0, Ordering::Release);
            b_returned_base.store(0, Ordering::Release);
            b_seen_hinst.store(0, Ordering::Release);
            d_seen_hinst.store(0, Ordering::Release);
            c_called_b.store(0, Ordering::Release);
            c_called_d.store(0, Ordering::Release);
            attach_order.lock().unwrap().clear();
            detach_order.lock().unwrap().clear();
            known_names.lock().unwrap().clear();
            *fail_root.lock().unwrap() = should_fail_root;

            let reg_cb = Arc::clone(&registry);
            let dir_cb = dir.clone();
            let b_cnt_cb = Arc::clone(&b_attach_count);
            let d_cnt_cb = Arc::clone(&d_attach_count);
            let b_ret_cb = Arc::clone(&b_returned_base);
            let b_hinst_cb = Arc::clone(&b_seen_hinst);
            let d_hinst_cb = Arc::clone(&d_seen_hinst);
            let c_b_cb = Arc::clone(&c_called_b);
            let c_d_cb = Arc::clone(&c_called_d);
            let att_cb = Arc::clone(&attach_order);
            let det_cb = Arc::clone(&detach_order);
            let names_cb = Arc::clone(&known_names);
            let fail_cb = Arc::clone(&fail_root);

            let _guard = HookGuard::install(move |hinst, reason| {
                if reason == DLL_PROCESS_DETACH {
                    let name = names_cb
                        .lock()
                        .unwrap()
                        .get(&hinst)
                        .cloned()
                        .unwrap_or_default();
                    det_cb.lock().unwrap().push(name);
                    return 1;
                }
                let name = reg_cb
                    .image_path(hinst)
                    .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
                    .unwrap_or_default();
                names_cb.lock().unwrap().insert(hinst, name.clone());
                att_cb.lock().unwrap().push(name.clone());
                match name.as_str() {
                    "batch_a.dll" => {
                        assert_eq!(reg_cb.image_named("batch_b.dll"), None);
                        assert_eq!(reg_cb.image_named("batch_d.dll"), None);
                        assert!(reg_cb.has_staged_in_active_txn("batch_b.dll"));
                        assert!(reg_cb.has_staged_in_active_txn("batch_d.dll"));
                        let bb = load_into_registry(&reg_cb, &dir_cb, "batch_b.dll", None)
                            .expect("reentrant load staged batch_b")
                            .expect("batch_b base");
                        b_ret_cb.store(bb, Ordering::Release);
                        assert_eq!(reg_cb.image_named("batch_b.dll"), Some(bb));
                        assert_eq!(reg_cb.image_named("batch_d.dll"), None);
                        let _ = load_into_registry(&reg_cb, &dir_cb, "batch_c.dll", None)
                            .expect("load batch_c importing batch_b and staged batch_d")
                            .expect("batch_c base");
                        1
                    }
                    "batch_b.dll" => {
                        b_cnt_cb.fetch_add(1, Ordering::AcqRel);
                        b_hinst_cb.store(hinst, Ordering::Release);
                        1
                    }
                    "batch_d.dll" => {
                        d_cnt_cb.fetch_add(1, Ordering::AcqRel);
                        d_hinst_cb.store(hinst, Ordering::Release);
                        1
                    }
                    "batch_c.dll" => {
                        let b_fn: extern "win64" fn() -> u32 = unsafe {
                            let ptr = ((hinst + 0x2010) as *const usize).read_volatile();
                            std::mem::transmute(ptr)
                        };
                        let d_fn: extern "win64" fn() -> u32 = unsafe {
                            let ptr = ((hinst + 0x2020) as *const usize).read_volatile();
                            std::mem::transmute(ptr)
                        };
                        c_b_cb.store(b_fn() as usize, Ordering::Release);
                        c_d_cb.store(d_fn() as usize, Ordering::Release);
                        1
                    }
                    "batch_root.dll" => i32::from(!*fail_cb.lock().unwrap()),
                    _ => 1,
                }
            });

            load_into_registry(&registry, &dir, "batch_root.dll", None)
        };

        let rb_res = run_once(true);
        assert!(rb_res.is_err());
        assert_eq!(b_attach_count.load(Ordering::Acquire), 1);
        assert_eq!(d_attach_count.load(Ordering::Acquire), 1);
        assert_eq!(
            b_returned_base.load(Ordering::Acquire),
            b_seen_hinst.load(Ordering::Acquire)
        );
        assert_eq!(c_called_b.load(Ordering::Acquire), 55);
        assert_eq!(c_called_d.load(Ordering::Acquire), 88);
        assert_eq!(
            *attach_order.lock().unwrap(),
            vec![
                "batch_a.dll",
                "batch_b.dll",
                "batch_d.dll",
                "batch_c.dll",
                "batch_root.dll",
            ]
        );
        assert_eq!(
            *detach_order.lock().unwrap(),
            vec![
                "batch_root.dll",
                "batch_c.dll",
                "batch_d.dll",
                "batch_b.dll",
                "batch_a.dll",
            ]
        );
        assert!(!readable(b_seen_hinst.load(Ordering::Acquire)));
        assert!(!readable(d_seen_hinst.load(Ordering::Acquire)));
        assert!(registry.snapshot().is_empty());

        let ok_res = run_once(false).expect("commit batch_root").expect("root base");
        assert_ne!(ok_res, 0);
        assert_eq!(b_attach_count.load(Ordering::Acquire), 1);
        assert_eq!(d_attach_count.load(Ordering::Acquire), 1);
        assert_eq!(
            b_returned_base.load(Ordering::Acquire),
            b_seen_hinst.load(Ordering::Acquire)
        );
        assert_eq!(c_called_b.load(Ordering::Acquire), 55);
        assert_eq!(c_called_d.load(Ordering::Acquire), 88);
        assert_eq!(registry.snapshot().len(), 5);
        assert_eq!(
            registry.image_named("batch_b.dll"),
            Some(b_seen_hinst.load(Ordering::Acquire))
        );
        assert_eq!(
            registry.image_named("batch_d.dll"),
            Some(d_seen_hinst.load(Ordering::Acquire))
        );

        unload_committed(&registry);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn child_promoting_staged_sibling_preserves_attach_order_and_rolls_back() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("child-promotes-staged-sibling");
        std::fs::write(
            dir.join("sib_a.dll"),
            build_test_dll(
                "sib_a.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                Some(("a_fn", 11)),
                true,
            ),
        )
        .expect("write sib_a");
        std::fs::write(
            dir.join("sib_b.dll"),
            build_test_dll(
                "sib_b.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                Some(("b_fn", 22)),
                true,
            ),
        )
        .expect("write sib_b");
        std::fs::write(
            dir.join("sib_c.dll"),
            build_test_dll(
                "sib_c.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                None,
                true,
            ),
        )
        .expect("write sib_c");
        std::fs::write(
            dir.join("sib_root.dll"),
            build_test_dll(
                "sib_root.dll",
                &[
                    ("test_host.dll", &["dll_main_entry"]),
                    ("sib_a.dll", &["a_fn"]),
                    ("sib_b.dll", &["b_fn"]),
                ],
                None,
                true,
            ),
        )
        .expect("write sib_root");

        let registry = ModuleRegistry::new();
        let attach_order = Arc::new(Mutex::new(Vec::<String>::new()));
        let detach_order = Arc::new(Mutex::new(Vec::<String>::new()));
        let known_names = Arc::new(Mutex::new(HashMap::<usize, String>::new()));
        let c_base = Arc::new(AtomicUsize::new(0));
        let b_base = Arc::new(AtomicUsize::new(0));
        let fail_c = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fail_root = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let a_saw_b_after_c_fail = Arc::new(std::sync::atomic::AtomicBool::new(true));

        let run_case = |should_fail_c: bool, should_fail_root: bool| {
            attach_order.lock().unwrap().clear();
            detach_order.lock().unwrap().clear();
            known_names.lock().unwrap().clear();
            c_base.store(0, Ordering::Release);
            b_base.store(0, Ordering::Release);
            fail_c.store(should_fail_c, Ordering::Release);
            fail_root.store(should_fail_root, Ordering::Release);
            a_saw_b_after_c_fail.store(true, Ordering::Release);

            let reg_cb = Arc::clone(&registry);
            let dir_cb = dir.clone();
            let att_cb = Arc::clone(&attach_order);
            let det_cb = Arc::clone(&detach_order);
            let names_cb = Arc::clone(&known_names);
            let c_base_cb = Arc::clone(&c_base);
            let b_base_cb = Arc::clone(&b_base);
            let fail_c_cb = Arc::clone(&fail_c);
            let fail_root_cb = Arc::clone(&fail_root);
            let a_saw_b_cb = Arc::clone(&a_saw_b_after_c_fail);

            let _guard = HookGuard::install(move |hinst, reason| {
                if reason == DLL_PROCESS_DETACH {
                    let name = names_cb
                        .lock()
                        .unwrap()
                        .get(&hinst)
                        .cloned()
                        .unwrap_or_default();
                    det_cb.lock().unwrap().push(name);
                    return 1;
                }
                let name = reg_cb
                    .image_path(hinst)
                    .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
                    .unwrap_or_default();
                names_cb.lock().unwrap().insert(hinst, name.clone());
                att_cb.lock().unwrap().push(name.clone());
                match name.as_str() {
                    "sib_a.dll" => {
                        let c_res = load_into_registry(&reg_cb, &dir_cb, "sib_c.dll", None);
                        if fail_c_cb.load(Ordering::Acquire) {
                            assert!(c_res.is_err());
                            assert_eq!(reg_cb.image_named("sib_c.dll"), None);
                            a_saw_b_cb.store(
                                reg_cb.image_named("sib_b.dll").is_some(),
                                Ordering::Release,
                            );
                        } else {
                            assert!(c_res.is_ok());
                        }
                        1
                    }
                    "sib_c.dll" => {
                        c_base_cb.store(hinst, Ordering::Release);
                        let bb = load_into_registry(&reg_cb, &dir_cb, "sib_b.dll", None)
                            .expect("child promotes staged sibling B")
                            .expect("sib_b base");
                        b_base_cb.store(bb, Ordering::Release);
                        i32::from(!fail_c_cb.load(Ordering::Acquire))
                    }
                    "sib_b.dll" => {
                        b_base_cb.store(hinst, Ordering::Release);
                        1
                    }
                    "sib_root.dll" => i32::from(!fail_root_cb.load(Ordering::Acquire)),
                    _ => 1,
                }
            });

            load_into_registry(&registry, &dir, "sib_root.dll", None)
        };

        let r1 = run_case(false, true);
        assert!(r1.is_err());
        assert_eq!(
            *attach_order.lock().unwrap(),
            vec!["sib_a.dll", "sib_c.dll", "sib_b.dll", "sib_root.dll"]
        );
        assert_eq!(
            *detach_order.lock().unwrap(),
            vec!["sib_root.dll", "sib_b.dll", "sib_c.dll", "sib_a.dll"]
        );
        assert!(!readable(c_base.load(Ordering::Acquire)));
        assert!(!readable(b_base.load(Ordering::Acquire)));
        assert!(registry.snapshot().is_empty());

        let r2 = run_case(true, true);
        assert!(r2.is_err());
        assert!(
            !a_saw_b_after_c_fail.load(Ordering::Acquire),
            "promoted sibling B must not stay Attaching after child C fails"
        );
        assert!(!readable(c_base.load(Ordering::Acquire)));
        assert!(!readable(b_base.load(Ordering::Acquire)));
        assert_eq!(
            *attach_order.lock().unwrap(),
            vec!["sib_a.dll", "sib_c.dll", "sib_b.dll", "sib_b.dll", "sib_root.dll"]
        );
        assert_eq!(
            *detach_order.lock().unwrap(),
            vec!["sib_b.dll", "sib_c.dll", "sib_root.dll", "sib_b.dll", "sib_a.dll"]
        );
        assert!(registry.snapshot().is_empty());

        let r3 = run_case(true, false).expect("root commits after catching C failure").expect("root base");
        assert_ne!(r3, 0);
        assert!(!readable(c_base.load(Ordering::Acquire)));
        assert!(readable(b_base.load(Ordering::Acquire)));
        assert_eq!(registry.snapshot().len(), 3);
        assert_eq!(registry.image_named("sib_c.dll"), None);
        assert_eq!(registry.image_named("sib_b.dll"), Some(b_base.load(Ordering::Acquire)));

        unload_committed(&registry);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn promoted_sibling_failure_after_loading_child_detaches_in_reverse_order() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let dir = temp_dir("promoted-sibling-fails-after-child");
        std::fs::write(
            dir.join("pf_a.dll"),
            build_test_dll(
                "pf_a.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                Some(("a_fn", 11)),
                true,
            ),
        )
        .expect("write pf_a");
        std::fs::write(
            dir.join("pf_b.dll"),
            build_test_dll(
                "pf_b.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                Some(("b_fn", 22)),
                true,
            ),
        )
        .expect("write pf_b");
        std::fs::write(
            dir.join("pf_c.dll"),
            build_test_dll(
                "pf_c.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                None,
                true,
            ),
        )
        .expect("write pf_c");
        std::fs::write(
            dir.join("pf_d.dll"),
            build_test_dll(
                "pf_d.dll",
                &[("test_host.dll", &["dll_main_entry"])],
                None,
                true,
            ),
        )
        .expect("write pf_d");
        std::fs::write(
            dir.join("pf_root.dll"),
            build_test_dll(
                "pf_root.dll",
                &[
                    ("test_host.dll", &["dll_main_entry"]),
                    ("pf_a.dll", &["a_fn"]),
                    ("pf_b.dll", &["b_fn"]),
                ],
                None,
                true,
            ),
        )
        .expect("write pf_root");

        let registry = ModuleRegistry::new();
        let attach_order = Arc::new(Mutex::new(Vec::<String>::new()));
        let detach_order = Arc::new(Mutex::new(Vec::<String>::new()));
        let known_names = Arc::new(Mutex::new(HashMap::<usize, String>::new()));
        let b_base = Arc::new(AtomicUsize::new(0));
        let c_base = Arc::new(AtomicUsize::new(0));
        let d_base = Arc::new(AtomicUsize::new(0));
        let d_unmapped_before_c_resumes = Arc::new(std::sync::atomic::AtomicBool::new(false));

        let reg_cb = Arc::clone(&registry);
        let dir_cb = dir.clone();
        let att_cb = Arc::clone(&attach_order);
        let det_cb = Arc::clone(&detach_order);
        let names_cb = Arc::clone(&known_names);
        let b_base_cb = Arc::clone(&b_base);
        let c_base_cb = Arc::clone(&c_base);
        let d_base_cb = Arc::clone(&d_base);
        let d_unmapped_cb = Arc::clone(&d_unmapped_before_c_resumes);

        let _guard = HookGuard::install(move |hinst, reason| {
            if reason == DLL_PROCESS_DETACH {
                let name = names_cb
                    .lock()
                    .unwrap()
                    .get(&hinst)
                    .cloned()
                    .unwrap_or_default();
                det_cb.lock().unwrap().push(name);
                return 1;
            }
            let name = reg_cb
                .image_path(hinst)
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()))
                .unwrap_or_default();
            names_cb.lock().unwrap().insert(hinst, name.clone());
            att_cb.lock().unwrap().push(name.clone());
            match name.as_str() {
                "pf_a.dll" => {
                    let _ = load_into_registry(&reg_cb, &dir_cb, "pf_c.dll", None);
                    1
                }
                "pf_c.dll" => {
                    c_base_cb.store(hinst, Ordering::Release);
                    let b_res = load_into_registry(&reg_cb, &dir_cb, "pf_b.dll", None);
                    assert!(b_res.is_err());
                    let db = d_base_cb.load(Ordering::Acquire);
                    assert_ne!(db, 0);
                    d_unmapped_cb.store(!readable(db), Ordering::Release);
                    assert_eq!(reg_cb.image_named("pf_d.dll"), None);
                    assert_eq!(reg_cb.image_named("pf_b.dll"), None);
                    1
                }
                "pf_b.dll" => {
                    b_base_cb.store(hinst, Ordering::Release);
                    let db = load_into_registry(&reg_cb, &dir_cb, "pf_d.dll", None)
                        .expect("B loads child D before failing")
                        .expect("pf_d base");
                    d_base_cb.store(db, Ordering::Release);
                    0
                }
                "pf_d.dll" => {
                    d_base_cb.store(hinst, Ordering::Release);
                    1
                }
                _ => 1,
            }
        });

        let res = load_into_registry(&registry, &dir, "pf_root.dll", None);
        assert!(res.is_err());
        assert!(
            d_unmapped_before_c_resumes.load(Ordering::Acquire),
            "D must already be detached and unmapped before LoadLibrary(B) returns failure to C"
        );
        assert_eq!(
            *attach_order.lock().unwrap(),
            vec!["pf_a.dll", "pf_c.dll", "pf_b.dll", "pf_d.dll"]
        );
        assert_eq!(
            *detach_order.lock().unwrap(),
            vec!["pf_d.dll", "pf_b.dll", "pf_c.dll", "pf_a.dll"]
        );
        assert!(!readable(d_base.load(Ordering::Acquire)));
        assert!(!readable(b_base.load(Ordering::Acquire)));
        assert!(!readable(c_base.load(Ordering::Acquire)));
        assert!(registry.snapshot().is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stub_unmapped_rejects_prot_none_and_rx_stub() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED);
        let addr = ptr as usize;
        unsafe {
            let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 22);
            slice[0..2].copy_from_slice(&[0x48, 0xB9]);
            slice[10..12].copy_from_slice(&[0x48, 0xB8]);
            slice[20..22].copy_from_slice(&[0xFF, 0xE0]);
            assert_eq!(libc::mprotect(ptr, 4096, libc::PROT_READ | libc::PROT_EXEC), 0);
        }
        assert!(readable(addr));
        assert!(!stub_unmapped(addr), "live r-x stub must not count as unmapped");

        assert_eq!(unsafe { libc::mprotect(ptr, 4096, libc::PROT_NONE) }, 0);
        assert!(!readable(addr), "PROT_NONE page fails process_vm_readv");
        assert!(!stub_unmapped(addr), "PROT_NONE mapping still exists and must not count as unmapped");

        assert_eq!(unsafe { libc::munmap(ptr, 4096) }, 0);
        assert!(stub_unmapped(addr), "munmapped page must report unmapped");
    }
}
