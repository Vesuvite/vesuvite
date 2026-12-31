use std::collections::VecDeque;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tracing_subscriber::EnvFilter;

use crate::model::{
    APP_NAME, Action, AppModel, BannerKind, CacheProbeInput, CacheReadiness, Choice, CommandSpec,
    ConsoleProfile, EngineFingerprint, EngineProbe, EntryCategory, Event, EventSink, FolderVerdict,
    GameState, VesuvitePaths, LaunchPrefs, LauncherState, LogLevel, LogLine, PendingLaunch,
    PendingPrewarmCompletion, PendingReloadRebase, PickPurpose, PipelineScope, PlayerSettings,
    PreflightIssue, PrewarmAttempt, PrewarmJob, PrewarmProgress, PrewarmStamp, Probe, Provenance,
    QuickPatchField, ReportJob, ReportOptions, Screen, SettingsDraft, SettingsTab,
    ShaderReplaceFlavor, Sink, SubmittedSettings, SubmittedSettingsKind, TitleFolder, Toast, Tone,
    UiLocal,
};
use crate::repaint::{RepaintInputs, Wake};
use crate::report::{BundleRequest, Redactor};
use crate::runner::{ChildHandle, JobKind};
use crate::{
    cache_probe, cli, engine_fp, gpu_probe, launcher_state, prewarm, refusal, repaint, report, runner,
    settings_io, theme, title, ui, veprof,
};

pub(crate) const CHECKING_SHADERS: &str = "Checking shaders before launch\u{2026}";
const TOAST_LIFETIME: Duration = Duration::from_millis(3400);
const FRAME_STATS_INTERVAL: Duration = Duration::from_secs(10);
const ATTEMPT_CHECKPOINT_INTERVAL: Duration = Duration::from_secs(10);
const BUSY_REPROBE_INTERVAL: Duration = Duration::from_secs(1);
const PROF_SUMMARY_TIMEOUT: Duration = Duration::from_secs(60);
const SETTINGS_FLUSH_TIMEOUT: Duration = Duration::from_secs(2);
const SHUTDOWN_REAP_TIMEOUT: Duration = Duration::from_secs(3);
const MAX_PREVIEW_HITS: usize = 24;
const MAX_FALLBACK_LOGS: usize = 5;

struct RepaintSink {
    tx: Mutex<Sender<Event>>,
    prewarm_lines: Arc<Mutex<VecDeque<LogLine>>>,
    ctx: egui::Context,
}

impl EventSink for RepaintSink {
    fn send(&self, event: Event) {
        let wake = repaint::wake_for(&event);
        match event {
            Event::GameLine(_) => return,
            Event::PrewarmLine(line) => {
                let was_empty = {
                    let mut q = self
                        .prewarm_lines
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let empty = q.is_empty();
                    while q.len() >= prewarm::MAX_LOG_RING {
                        q.pop_front();
                    }
                    q.push_back(line);
                    empty
                };
                if !was_empty {
                    return;
                }
            }
            other => {
                if let Ok(tx) = self.tx.lock() {
                    let _ = tx.send(other);
                }
            }
        }
        match wake {
            Wake::Now => self.ctx.request_repaint(),
            Wake::Within(d) => self.ctx.request_repaint_after(d),
            Wake::Never => {}
        }
    }
}

enum InternalEvent {
    OldStoresRemoved(Result<usize, String>),
    StateSaveFailed(String),
}

enum SettingsJob {
    Load {
        generation: u64,
        title_id: u32,
        settings_ini: PathBuf,
        menu_style_ini: PathBuf,
    },
    Save {
        generation: u64,
        title_id: u32,
        settings_ini: PathBuf,
        menu_style_ini: PathBuf,
        loaded: Box<PlayerSettings>,
        draft: Box<PlayerSettings>,
        ini_changed: bool,
        launch_changed: bool,
    },
    Barrier(Sender<()>),
}

struct SettingsWorker {
    tx: Sender<SettingsJob>,
}

impl SettingsWorker {
    fn spawn(sink: Sink) -> Self {
        let (tx, rx) = mpsc::channel::<SettingsJob>();
        let _ = thread::Builder::new()
            .name("vesuvite-settings".to_owned())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    match job {
                        SettingsJob::Load {
                            generation,
                            title_id,
                            settings_ini,
                            menu_style_ini,
                        } => {
                            let result = settings_io::load(&settings_ini, &menu_style_ini)
                                .map(Box::new)
                                .map_err(|e| e.to_string());
                            sink.send(Event::SettingsLoaded {
                                generation,
                                title_id,
                                result,
                            });
                        }
                        SettingsJob::Save {
                            generation,
                            title_id,
                            settings_ini,
                            menu_style_ini,
                            loaded,
                            draft,
                            ini_changed,
                            launch_changed,
                        } => {
                            let result =
                                settings_io::save(&settings_ini, &menu_style_ini, &loaded, &draft)
                                    .map_err(|e| e.to_string());
                            sink.send(Event::SettingsSaved {
                                generation,
                                title_id,
                                result,
                                ini_changed,
                                launch_changed,
                            });
                        }
                        SettingsJob::Barrier(done) => {
                            let _ = done.send(());
                        }
                    }
                }
            });
        Self { tx }
    }

    fn enqueue(&self, job: SettingsJob) -> bool {
        self.tx.send(job).is_ok()
    }

    fn flush(&self, timeout: Duration) -> bool {
        let (done_tx, done_rx) = mpsc::channel();
        if self.tx.send(SettingsJob::Barrier(done_tx)).is_err() {
            return false;
        }
        done_rx.recv_timeout(timeout).is_ok()
    }
}

enum SaveSyncError {
    Conflict {
        disk_seq: u64,
        disk_run_id: u64,
        disk_stamp: Option<PrewarmStamp>,
        disk_attempt: Option<PrewarmAttempt>,
    },
    Other(String),
}

enum SyncSaveSlot {
    Pending,
    Committed(Result<(), SaveSyncError>),
    TimedOut,
}

enum StateJob {
    Save {
        dir: PathBuf,
        state: Box<LauncherState>,
    },
    SaveSync {
        dir: PathBuf,
        state: Box<LauncherState>,
        expected_seq: u64,
        expected_run_id: u64,
        gate: Arc<(Mutex<SyncSaveSlot>, Condvar)>,
    },
    Barrier(Sender<()>),
}

struct StateWorker {
    tx: Sender<StateJob>,
}

impl StateWorker {
    fn spawn(internal: InternalTx) -> Self {
        let (tx, rx) = mpsc::channel::<StateJob>();
        let _ = thread::Builder::new()
            .name("vesuvite-state".to_owned())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    match job {
                        StateJob::Save { dir, state } => {
                            if let Err(err) = launcher_state::save(&dir, &state) {
                                internal.send(InternalEvent::StateSaveFailed(err.to_string()));
                            }
                        }
                        StateJob::SaveSync {
                            dir,
                            state,
                            expected_seq,
                            expected_run_id,
                            gate,
                        } => {
                            let (lock, cv) = &*gate;
                            {
                                let slot = lock.lock().unwrap_or_else(|e| e.into_inner());
                                if matches!(*slot, SyncSaveSlot::TimedOut) {
                                    continue;
                                }
                            }
                            let prepared = launcher_state::prepare_save_strict(
                                &dir,
                                &state,
                                expected_seq,
                                expected_run_id,
                            )
                            .map_err(|err| match err {
                                launcher_state::StrictSaveError::Conflict {
                                    disk_seq,
                                    disk_run_id,
                                    disk_stamp,
                                    disk_attempt,
                                } => SaveSyncError::Conflict {
                                    disk_seq,
                                    disk_run_id,
                                    disk_stamp,
                                    disk_attempt,
                                },
                                launcher_state::StrictSaveError::Io(e) => {
                                    SaveSyncError::Other(e.to_string())
                                }
                            });
                            let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
                            match *slot {
                                SyncSaveSlot::Pending => {
                                    let res = prepared.and_then(|prep| {
                                        launcher_state::commit_prepared(prep)
                                            .map_err(|e| SaveSyncError::Other(e.to_string()))
                                    });
                                    *slot = SyncSaveSlot::Committed(res);
                                    cv.notify_all();
                                }
                                SyncSaveSlot::TimedOut => {
                                    if let Ok(prep) = prepared {
                                        launcher_state::abort_prepared(prep);
                                    }
                                }
                                SyncSaveSlot::Committed(_) => {}
                            }
                        }
                        StateJob::Barrier(done) => {
                            let _ = done.send(());
                        }
                    }
                }
            });
        Self { tx }
    }

    fn enqueue(&self, job: StateJob) {
        let _ = self.tx.send(job);
    }

    fn save_sync(
        &self,
        dir: PathBuf,
        state: LauncherState,
        expected_seq: u64,
        expected_run_id: u64,
        timeout: Duration,
    ) -> Result<(), SaveSyncError> {
        let gate = Arc::new((Mutex::new(SyncSaveSlot::Pending), Condvar::new()));
        if self
            .tx
            .send(StateJob::SaveSync {
                dir,
                state: Box::new(state),
                expected_seq,
                expected_run_id,
                gate: Arc::clone(&gate),
            })
            .is_err()
        {
            return Err(SaveSyncError::Other("state worker disconnected".to_owned()));
        }
        let (lock, cv) = &*gate;
        let deadline = Instant::now() + timeout;
        let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match std::mem::replace(&mut *slot, SyncSaveSlot::Pending) {
                SyncSaveSlot::Committed(res) => return res,
                SyncSaveSlot::TimedOut => {
                    *slot = SyncSaveSlot::TimedOut;
                    return Err(SaveSyncError::Other(
                        "timed out saving launcher state".to_owned(),
                    ));
                }
                SyncSaveSlot::Pending => {}
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                *slot = SyncSaveSlot::TimedOut;
                return Err(SaveSyncError::Other(
                    "timed out saving launcher state".to_owned(),
                ));
            }
            let (guard, wait_res) = cv
                .wait_timeout(slot, rem)
                .unwrap_or_else(|e| e.into_inner());
            slot = guard;
            if wait_res.timed_out() && matches!(*slot, SyncSaveSlot::Pending) {
                *slot = SyncSaveSlot::TimedOut;
                return Err(SaveSyncError::Other(
                    "timed out saving launcher state".to_owned(),
                ));
            }
        }
    }

    fn flush(&self, timeout: Duration) -> bool {
        let (done_tx, done_rx) = mpsc::channel();
        if self.tx.send(StateJob::Barrier(done_tx)).is_err() {
            return false;
        }
        done_rx.recv_timeout(timeout).is_ok()
    }
}

#[derive(Clone)]
struct InternalTx {
    tx: Arc<Mutex<Sender<InternalEvent>>>,
    ctx: egui::Context,
}

impl InternalTx {
    fn send(&self, event: InternalEvent) {
        if let Ok(tx) = self.tx.lock() {
            let _ = tx.send(event);
        }
        self.ctx.request_repaint();
    }
}

type PathInputs = (Option<PathBuf>, Option<PathBuf>, Option<PathBuf>);

pub fn run() -> eframe::Result<()> {
    let state_dir = launcher_state::state_dir(&|k| std::env::var_os(k));
    let log_to_file = init_tracing(state_dir.as_deref());
    vesuvite_core::old_name::warn_old_env(log_to_file);
    if let Err(err) = vesuvite_core::old_name::migrate_on_startup(log_to_file) {
        eprintln!("{err}");
        return Err(eframe::Error::AppCreation(Box::new(err)));
    }

    let options = eframe::NativeOptions {
        // Keep vsync disabled so occluded Wayland/Hyprland windows do not stall in eglSwapBuffers.
        vsync: false,
        viewport: egui::ViewportBuilder::default()
            .with_inner_size(theme::size::WINDOW)
            .with_min_inner_size(theme::size::WINDOW_MIN)
            .with_title(APP_NAME)
            .with_app_id("vesuvite"),
        ..Default::default()
    };

    eframe::run_native(
        APP_NAME,
        options,
        Box::new(move |cc| {
            theme::install(&cc.egui_ctx);
            Ok(Box::new(App::new(cc, state_dir)))
        }),
    )
}

fn init_tracing(state_dir: Option<&Path>) -> bool {
    let filter = EnvFilter::try_from_env("VESUVITE_LOG")
        .or_else(|_| EnvFilter::try_from_default_env())
        .unwrap_or_else(|_| EnvFilter::new("info"));

    let log_file = state_dir.and_then(|dir| {
        fs::create_dir_all(dir).ok()?;
        File::create(launcher_state::log_file(dir)).ok()
    });

    if let Some(file) = log_file {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_ansi(false)
            .with_writer(Mutex::new(file))
            .try_init();
        true
    } else {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_ansi(false)
            .try_init();
        false
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PrewarmJobIdentity {
    pipelines_dir: PathBuf,
    pipeline_cache_uuid_hex: String,
    driver_info: String,
    env_fingerprint: String,
    catalog_len: u64,
    catalog_modified_unix: u64,
    engine: EngineFingerprint,
    scope: PipelineScope,
}

impl PrewarmJobIdentity {
    fn capture(
        model: &AppModel,
        title: &TitleFolder,
        launched_env: &crate::model::EnvProfile,
        program: &Path,
    ) -> Self {
        let (pipelines_dir, _) = cli::pipelines_dir(
            launched_env,
            Some(title),
            model.settings.ready(),
            &model.paths.cache_dir,
        );
        let (pipeline_cache_uuid_hex, driver_info) = gpu_identity(model);
        let (catalog_len, catalog_modified_unix) = model
            .cache
            .ready()
            .filter(|c| c.pipelines_dir == pipelines_dir)
            .and_then(|c| c.catalog)
            .map_or((0, 0), |f| (f.len, f.modified_unix));
        let engine = engine_fp::fingerprint(
            &EngineProbe {
                vesuvite_exe: Some(cli::absolutize(program)),
                shader_replace: cli::shader_replace_probe_source(launched_env),
                seed: model
                    .cache
                    .ready()
                    .filter(|c| c.engine_selection_gen == model.engine_selection_gen)
                    .map(|c| c.engine.clone()),
            },
            engine_fp::global_memo(),
        );
        Self {
            pipelines_dir,
            pipeline_cache_uuid_hex,
            driver_info,
            env_fingerprint: launched_env.fingerprint(),
            catalog_len,
            catalog_modified_unix,
            engine,
            scope: PipelineScope::effective_from_launched_env(
                launched_env,
                PipelineScope::is_linux_or_wine_host(),
            ),
        }
    }

    fn apply_to_attempt(&self, attempt: &mut PrewarmAttempt) {
        attempt.pipelines_dir = self.pipelines_dir.clone();
        attempt.pipeline_cache_uuid_hex = self.pipeline_cache_uuid_hex.clone();
        attempt.env_fingerprint = self.env_fingerprint.clone();
        attempt.catalog_len = self.catalog_len;
        attempt.catalog_modified_unix = self.catalog_modified_unix;
        attempt.engine = Some(self.engine.clone());
        attempt.scope = Some(self.scope);
    }
}

pub struct App {
    model: AppModel,
    local: UiLocal,
    rx: Receiver<Event>,
    prewarm_lines: Arc<Mutex<VecDeque<LogLine>>>,
    sink: Sink,
    ctx: egui::Context,
    prepare: Option<ChildHandle>,
    prepare_identity: Option<PrewarmJobIdentity>,
    last_attempt_checkpoint: Option<(u64, u64, Option<PipelineScope>)>,
    last_attempt_checkpoint_at: Option<Instant>,
    busy_reprobe_at: Option<Instant>,
    prewarm_lease: Option<launcher_state::PrewarmLease>,
    game: Option<ChildHandle>,
    state_dir: Option<PathBuf>,
    internal_rx: Receiver<InternalEvent>,
    internal_tx: InternalTx,
    cache_probe_in_flight: Arc<AtomicBool>,
    cache_probe_pending: Arc<Mutex<Option<(u64, CacheProbeInput)>>>,
    settings_worker: SettingsWorker,
    settings_flush_timeout: Duration,
    state_worker: StateWorker,
    current_exe: PathBuf,
    base_cfg: vesuvite_core::Config,
    last_path_inputs: PathInputs,
    frame_stats_since: Instant,
    frames_since_log: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PrewarmCompletionCommit {
    pub stamp: PrewarmStamp,
    pub summary: crate::model::PrewarmSummary,
    pub expected_seq: u64,
    pub expected_run_id: u64,
    pub check_locks: bool,
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum Effect {
    ProbeGpu,
    ProbeCache { check_locks: bool },
    ScheduleBusyReprobe,
    LoadSettings,
    SaveSettings(SettingsDraft),
    SaveState,
    CommitPrewarmCompletion(Box<PrewarmCompletionCommit>),
    SpawnPrepare,
    SpawnGame { record: bool },
    Kill(JobKind),
    SetPrewarmLowPriority,
    Pick(PickPurpose),
    BuildBundle(ReportOptions),
    PreviewRedaction,
    ScanCaptures { generation: u64, dir: PathBuf },
    LoadProfile { file: PathBuf, baseline: bool },
    ExportPerfetto,
    OpenFolder(PathBuf),
    Copy(String),
    RemoveOldStores,
    InspectTitle(PathBuf),
    Recompute,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn push_toast(model: &mut AppModel, tone: Tone, text: impl Into<String>) {
    model.toasts.push((
        Toast {
            tone,
            text: text.into(),
        },
        Instant::now(),
    ));
}

fn active_console(model: &AppModel) -> ConsoleProfile {
    match model.settings.ready().map(|s| &s.console) {
        Some(Choice::Known(profile)) => *profile,
        _ => ConsoleProfile::default(),
    }
}

fn jobs_running(model: &AppModel) -> bool {
    model.game_running() || model.prewarm_running()
}

fn title_can_continue(model: &AppModel) -> bool {
    model.title.as_ref().is_some_and(TitleFolder::can_continue)
}

fn path_inputs(state: &LauncherState) -> PathInputs {
    (
        state.vesuvite_override.clone(),
        state.cache_dir_override.clone(),
        state.data_dir_override.clone(),
    )
}

fn game_command(
    model: &AppModel,
    record: bool,
    unix: u64,
) -> Option<(CommandSpec, Option<PathBuf>)> {
    let title = model.title.as_ref()?;
    let veprof = (record || model.state.launch.record_veprof).then(|| {
        let dir = cli::captures_dir(&model.paths, &model.env, &model.state.launch);
        cli::veprof_path(&dir, unix)
    });
    let console = Some(active_console(model));
    let mut spec = cli::run_command(
        &model.paths,
        &model.env,
        title,
        &model.state.launch,
        console,
        veprof.as_deref(),
    )?;
    cli::apply_capture_identity(&mut spec, model.gpu.ready());
    Some((spec, veprof))
}

fn toasts_for_load_outcome(outcome: &launcher_state::LoadOutcome) -> Vec<Toast> {
    match outcome {
        launcher_state::LoadOutcome::Recovered { backup, .. } => {
            let name = backup.file_name().map_or_else(
                || backup.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            );
            vec![Toast {
                tone: Tone::Warning,
                text: format!("Launcher settings were reset after a read error (backup: {name})."),
            }]
        }
        launcher_state::LoadOutcome::Migrated { notices } => notices
            .iter()
            .map(|text| Toast {
                tone: Tone::Info,
                text: text.clone(),
            })
            .collect(),
        launcher_state::LoadOutcome::Fresh | launcher_state::LoadOutcome::Loaded => Vec::new(),
    }
}

fn veprof_pick_initial_dir(model: &AppModel) -> PathBuf {
    model
        .state
        .last_veprof
        .as_deref()
        .and_then(Path::parent)
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| cli::captures_dir(&model.paths, &model.env, &model.state.launch))
}

fn current_profile_pending(model: &AppModel) -> bool {
    matches!(model.profiler.current, Some(Probe::Pending))
}

fn open_current_profile(model: &mut AppModel, path: PathBuf) -> Vec<Effect> {
    if current_profile_pending(model) {
        return Vec::new();
    }
    model.state.last_veprof = Some(path.clone());
    model.profiler.current = Some(Probe::Pending);
    model.profiler.last_export = None;
    vec![
        Effect::SaveState,
        Effect::LoadProfile {
            file: path,
            baseline: false,
        },
    ]
}

fn request_capture_scan(model: &AppModel, local: &mut UiLocal) -> Option<Effect> {
    let dir = cli::captures_dir(&model.paths, &model.env, &model.state.launch);
    if local.captures.loading && local.captures.dir == dir {
        local.captures.rescan = true;
        return None;
    }
    if local.captures.dir != dir {
        local.captures.files.clear();
        local.captures.dir = dir.clone();
    }
    local.captures.generation = local.captures.generation.saturating_add(1);
    local.captures.loading = true;
    local.captures.rescan = false;
    local.captures.error = None;
    Some(Effect::ScanCaptures {
        generation: local.captures.generation,
        dir,
    })
}

fn clear_captures_state(local: &mut UiLocal) {
    local.captures.dir.clear();
    local.captures.files.clear();
    local.captures.loading = false;
    local.captures.rescan = false;
    local.captures.error = None;
}

fn reconcile_captures_dir(model: &AppModel, local: &mut UiLocal) -> Option<Effect> {
    let current_dir = cli::captures_dir(&model.paths, &model.env, &model.state.launch);
    if local.captures.dir == current_dir {
        return None;
    }
    if local.captures.generation == 0 && local.captures.files.is_empty() && !local.captures.loading {
        return None;
    }
    if model.screen == Screen::Report {
        request_capture_scan(model, local)
    } else {
        clear_captures_state(local);
        None
    }
}

fn sync_visible_captures_scan(model: &AppModel, local: &mut UiLocal) -> Option<Effect> {
    if model.screen != Screen::Report {
        return None;
    }
    let dir = cli::captures_dir(&model.paths, &model.env, &model.state.launch);
    if local.captures.dir == dir && local.captures.generation > 0 {
        return None;
    }
    request_capture_scan(model, local)
}

fn run_capture_scan_with(
    generation: u64,
    dir: PathBuf,
    sink: Sink,
    spawn: impl FnOnce(Box<dyn FnOnce() + Send + 'static>) -> std::io::Result<()>,
) {
    let scan_dir = dir.clone();
    let scan_sink = Arc::clone(&sink);
    let task = Box::new(move || {
        let result = veprof::scan_captures(&scan_dir).map_err(|e| e.to_string());
        scan_sink.send(Event::CapturesScanned {
            generation,
            dir: scan_dir,
            result,
        });
    });
    if let Err(err) = spawn(task) {
        tracing::warn!(%err, dir = %dir.display(), "failed to spawn capture scan thread");
        sink.send(Event::CapturesScanned {
            generation,
            dir,
            result: Err(format!("could not start capture scan: {err}")),
        });
    }
}

fn spawn_capture_scan(generation: u64, dir: PathBuf, sink: Sink) {
    run_capture_scan_with(generation, dir, sink, |task| {
        thread::Builder::new()
            .name("vesuvite-captures".to_owned())
            .spawn(task)
            .map(|_| ())
    });
}

fn run_profile_load_with(
    paths: VesuvitePaths,
    file: PathBuf,
    baseline: bool,
    sink: Sink,
    spawn: impl FnOnce(Box<dyn FnOnce() + Send + 'static>) -> std::io::Result<()>,
) {
    let load_sink = Arc::clone(&sink);
    let task = Box::new(move || {
        let result = veprof::load(&paths, &file, None);
        load_sink.send(Event::Profile { baseline, result });
    });
    if let Err(err) = spawn(task) {
        tracing::warn!(%err, baseline, "failed to spawn profile load thread");
        sink.send(Event::Profile {
            baseline,
            result: Err(format!("could not start profile load: {err}")),
        });
    }
}

fn spawn_profile_load(paths: VesuvitePaths, file: PathBuf, baseline: bool, sink: Sink) {
    run_profile_load_with(paths, file, baseline, sink, |task| {
        thread::Builder::new()
            .name("vesuvite-prof-load".to_owned())
            .spawn(task)
            .map(|_| ())
    });
}

fn start_prewarm(model: &mut AppModel, from_play: bool) -> Vec<Effect> {
    if model.game_running() {
        push_toast(
            model,
            Tone::Warning,
            "Stop the game before preparing shaders.",
        );
        return Vec::new();
    }
    if model.prewarm_running() || model.paths.vesuvite_exe.is_none() || !title_can_continue(model) {
        return Vec::new();
    }
    let from_home_cold = from_play
        || (model.screen == Screen::Home
            && matches!(
                model.cache.ready().map(|c| &c.readiness),
                Some(CacheReadiness::NeedsSetup { .. } | CacheReadiness::DriverChanged { .. })
            ));
    model.screen = Screen::Shaders;
    if from_home_cold {
        push_toast(
            model,
            Tone::Compiling,
            "Opening one-time shader setup before launch...",
        );
    }
    vec![Effect::SpawnPrepare]
}

fn start_game(model: &mut AppModel, record: bool) -> Vec<Effect> {
    let label = model.title.as_ref().map_or_else(
        || crate::model::PLACEHOLDER_TITLE.to_owned(),
        TitleFolder::label,
    );
    let profile = active_console(model).title();
    let text = if record || model.state.launch.record_veprof {
        format!("Launching {label} ({profile}) with recording...")
    } else {
        format!("Launching {label} ({profile})...")
    };
    push_toast(model, Tone::Warm, text);
    vec![Effect::SpawnGame { record }]
}

fn settings_transaction_active(model: &AppModel) -> bool {
    model.pending_settings_saves > 0 || model.pending_settings_reload.is_some()
}

pub(crate) fn settings_busy(model: &AppModel) -> bool {
    matches!(model.settings, Probe::Pending) || settings_transaction_active(model)
}

fn reject_title_change(model: &mut AppModel) -> bool {
    if !settings_transaction_active(model) {
        return false;
    }
    push_toast(
        model,
        Tone::Info,
        "Saving settings — wait a moment before changing folders",
    );
    true
}

fn reject_settings_write(model: &mut AppModel) -> bool {
    let message = if settings_transaction_active(model) {
        "Saving settings — please wait."
    } else if model.settings_disk_uncertain {
        "Reload settings before saving."
    } else {
        return false;
    };
    push_toast(model, Tone::Info, message);
    true
}

fn commit_settings_save(
    model: &mut AppModel,
    local: &mut UiLocal,
    draft: SettingsDraft,
    kind: SubmittedSettingsKind,
) -> Vec<Effect> {
    let launch_changed = model.state.launch != draft.launch_draft;
    local.budget_text.clear();
    if model.title.is_none() {
        if !launch_changed {
            return Vec::new();
        }
        model.state.launch = draft.launch_draft;
        local.settings_draft = None;
        recompute(model);
        push_toast(model, Tone::Warm, "Settings saved.");
        return vec![Effect::SaveState, Effect::Recompute];
    }

    model.settings_gen = model.settings_gen.wrapping_add(1);
    model.submitted_settings = Some(SubmittedSettings {
        generation: model.settings_gen,
        draft_rev: draft.draft_rev,
        kind,
        submitted_settings: draft.draft.clone(),
        submitted_launch: launch_changed.then(|| draft.launch_draft.clone()),
    });
    model.pending_settings_saves = 1;
    vec![Effect::SaveSettings(draft)]
}

fn start_settings_reload(model: &mut AppModel, submitted_rev: u64, kind: SubmittedSettingsKind) -> Effect {
    model.settings_gen = model.settings_gen.wrapping_add(1);
    model.pending_settings_reload = Some(PendingReloadRebase {
        generation: model.settings_gen,
        submitted_rev,
        kind,
    });
    Effect::LoadSettings
}

fn rebase_settings_draft(
    local: &mut UiLocal,
    settings: &PlayerSettings,
    launch: &LaunchPrefs,
    kind: SubmittedSettingsKind,
    submitted_rev: u64,
    saved: bool,
) {
    let Some(draft) = local.settings_draft.as_mut() else {
        return;
    };
    match kind {
        SubmittedSettingsKind::QuickPatch(QuickPatchField::Console)
            if draft.draft.console == draft.loaded.console =>
        {
            draft.draft.console = settings.console.clone();
        }
        SubmittedSettingsKind::QuickPatch(QuickPatchField::Hud)
            if draft.draft.hud == draft.loaded.hud =>
        {
            draft.draft.hud = settings.hud.clone();
        }
        SubmittedSettingsKind::ResetAll | SubmittedSettingsKind::Save
            if (saved || kind == SubmittedSettingsKind::ResetAll)
                && draft.draft_rev == submitted_rev =>
        {
            local.settings_draft = None;
            return;
        }
        _ => {}
    }
    draft.loaded = settings.clone();
    draft.launch_loaded = launch.clone();
}

fn queue_launch(model: &mut AppModel, req: PendingLaunch) -> Vec<Effect> {
    let was_none = model.pending_launch.is_none();
    model.pending_launch = Some(req);
    if was_none {
        let msg = if model.pending_settings_saves > 0 {
            "Finishing settings save before launch\u{2026}"
        } else {
            "Loading settings before launch\u{2026}"
        };
        push_toast(model, Tone::Info, msg);
    }
    Vec::new()
}

fn cache_pending_for_play(model: &AppModel) -> bool {
    matches!(model.cache, Probe::Pending)
        || model
            .cache
            .ready()
            .is_some_and(|c| c.engine_selection_gen != model.engine_selection_gen)
}

fn reset_finished_prewarm_if_not_ready(model: &mut AppModel) {
    if matches!(model.prewarm, PrewarmJob::Finished { .. })
        && !matches!(
            model.cache.ready().map(|c| &c.readiness),
            Some(CacheReadiness::Ready)
        )
    {
        model.prewarm = PrewarmJob::Idle;
    }
}

fn dispatch_launch(model: &mut AppModel, req: PendingLaunch) -> Vec<Effect> {
    match req {
        PendingLaunch::Play => {
            if cache_pending_for_play(model) {
                model.pending_launch = Some(PendingLaunch::Play);
                return vec![Effect::ProbeCache {
                    check_locks: !jobs_running(model),
                }];
            }
            match ui::home::play_action(model) {
                None => Vec::new(),
                Some(Action::StartPrewarm) => start_prewarm(model, true),
                Some(_) => {
                    let cached_ready = match &model.cache {
                        Probe::Ready(report) => Some(report.engine.clone()),
                        Probe::Failed(_) | Probe::Pending => None,
                    };
                    if let Some(cached_engine) = cached_ready {
                        let vesuvite_exe = model.paths.vesuvite_exe.clone();
                        if let Some(vesuvite_exe) = vesuvite_exe.as_deref()
                            && (!cached_engine.digest.is_empty() || vesuvite_exe.exists())
                        {
                            let live = engine_fp::fingerprint(
                                &EngineProbe {
                                    vesuvite_exe: Some(cli::absolutize(vesuvite_exe)),
                                    shader_replace: cli::shader_replace_probe_source(&model.env),
                                    seed: Some(cached_engine.clone()),
                                },
                                engine_fp::global_memo(),
                            );
                            if !live.same_executable(&cached_engine) {
                                let live_readable = live.is_readable();
                                let live_flavor = live
                                    .vesuvite
                                    .as_ref()
                                    .map_or(ShaderReplaceFlavor::Unknown, |l| {
                                        l.shader_replace_flavor
                                    });
                                if let Probe::Ready(cache) = &mut model.cache {
                                    cache.engine = live;
                                }
                                if live_flavor != ShaderReplaceFlavor::Unknown {
                                    model.preflight = cli::preflight_with_flavor(
                                        &model.paths,
                                        &model.env,
                                        &[],
                                        live_flavor,
                                    );
                                }
                                recompute(model);
                                reset_finished_prewarm_if_not_ready(model);
                                if !live_readable {
                                    push_toast(
                                        model,
                                        Tone::Warning,
                                        "Could not verify the game runtime before launch.",
                                    );
                                    return vec![Effect::ProbeCache {
                                        check_locks: !jobs_running(model),
                                    }];
                                }
                                match ui::home::play_action(model) {
                                    None => {
                                        push_toast(
                                            model,
                                            Tone::Warning,
                                            "Required shader replacement folder is missing for this runtime.",
                                        );
                                        return vec![Effect::ProbeCache {
                                            check_locks: !jobs_running(model),
                                        }];
                                    }
                                    Some(Action::StartPrewarm) => {
                                        let mut fx = start_prewarm(model, true);
                                        fx.push(Effect::ProbeCache {
                                            check_locks: !jobs_running(model),
                                        });
                                        return fx;
                                    }
                                    Some(_) => {}
                                }
                            }
                        }
                    } else if matches!(model.cache, Probe::Failed(_)) {
                        let stamped_engine = model
                            .state
                            .prewarm_stamp
                            .as_ref()
                            .map(|st| st.engine.clone());
                        if let Some(stamped) = stamped_engine {
                            let Some(expected) = stamped else {
                                return start_prewarm(model, true);
                            };
                            let vesuvite_exe = model.paths.vesuvite_exe.clone();
                            if let Some(vesuvite_exe) = vesuvite_exe.as_deref()
                                && (!expected.digest.is_empty() || vesuvite_exe.exists())
                            {
                                let live = engine_fp::fingerprint(
                                    &EngineProbe {
                                        vesuvite_exe: Some(cli::absolutize(vesuvite_exe)),
                                        shader_replace: cli::shader_replace_probe_source(&model.env),
                                        seed: Some(expected.clone()),
                                    },
                                    engine_fp::global_memo(),
                                );
                                if !live.is_readable() {
                                    push_toast(
                                        model,
                                        Tone::Warning,
                                        "Could not verify the game runtime before launch.",
                                    );
                                    return vec![Effect::ProbeCache {
                                        check_locks: !jobs_running(model),
                                    }];
                                }
                                if !live.same_executable(&expected) {
                                    let mut fx = start_prewarm(model, true);
                                    fx.push(Effect::ProbeCache {
                                        check_locks: !jobs_running(model),
                                    });
                                    return fx;
                                }
                            }
                        }
                    }
                    start_game(model, false)
                }
            }
        }
        PendingLaunch::PlayAnyway => {
            model.pending_launch = None;
            if ui::home::play_action(model).is_none() {
                return Vec::new();
            }
            start_game(model, false)
        }
        PendingLaunch::PlayRecording => {
            model.pending_launch = None;
            if ui::home::play_action(model).is_none() {
                return Vec::new();
            }
            start_game(model, true)
        }
        PendingLaunch::StartPrewarm => {
            model.pending_launch = None;
            start_prewarm(model, false)
        }
    }
}

fn request_launch(model: &mut AppModel, req: PendingLaunch) -> Vec<Effect> {
    match req {
        PendingLaunch::Play | PendingLaunch::PlayAnyway | PendingLaunch::PlayRecording => {
            if ui::home::play_action(model).is_none() {
                return Vec::new();
            }
        }
        PendingLaunch::StartPrewarm => {
            if model.game_running() {
                push_toast(
                    model,
                    Tone::Warning,
                    "Stop the game before preparing shaders.",
                );
                return Vec::new();
            }
            if model.prewarm_running()
                || model.paths.vesuvite_exe.is_none()
                || !title_can_continue(model)
            {
                return Vec::new();
            }
        }
    }
    if settings_busy(model) {
        queue_launch(model, req)
    } else if req == PendingLaunch::Play && cache_pending_for_play(model) {
        let was_none = model.pending_launch.is_none();
        model.pending_launch = Some(PendingLaunch::Play);
        if was_none {
            push_toast(model, Tone::Info, CHECKING_SHADERS);
        }
        vec![Effect::ProbeCache {
            check_locks: !jobs_running(model),
        }]
    } else {
        dispatch_launch(model, req)
    }
}

pub(crate) fn apply_title(
    model: &mut AppModel,
    local: &mut UiLocal,
    folder: TitleFolder,
) -> Vec<Effect> {
    if reject_title_change(model) {
        return Vec::new();
    }
    let selected = folder.selected.clone();
    local.typed_folder = selected.display().to_string();
    local.settings_draft = None;
    local.budget_text.clear();
    model.settings_disk_uncertain = false;
    model.uncertain_reload_rebase = None;
    model.submitted_settings = None;
    model.pending_launch = None;
    model.settings_gen = model.settings_gen.wrapping_add(1);
    let can_continue = folder.can_continue();
    model.title = Some(folder);
    if can_continue {
        model.state.title_folder = Some(selected);
        model.settings = Probe::Pending;
        model.cache = Probe::Pending;
        recompute(model);
        let check_locks = !jobs_running(model);
        vec![
            Effect::SaveState,
            Effect::LoadSettings,
            Effect::ProbeCache { check_locks },
            Effect::Recompute,
        ]
    } else {
        recompute(model);
        vec![Effect::Recompute]
    }
}

pub fn reduce(model: &mut AppModel, local: &mut UiLocal, action: Action) -> Vec<Effect> {
    match action {
        Action::Navigate(screen) => {
            model.screen = screen;
            if screen == Screen::Report {
                request_capture_scan(model, local).into_iter().collect()
            } else {
                Vec::new()
            }
        }
        Action::OpenSettingsTab(tab) => {
            model.screen = Screen::Settings;
            local.settings_tab = tab;
            Vec::new()
        }
        Action::PickTitleFolder | Action::UseTypedFolder(_) if reject_title_change(model) => {
            Vec::new()
        }
        Action::PickTitleFolder => vec![Effect::Pick(PickPurpose::TitleFolder)],
        Action::UseTypedFolder(path) => {
            if path.as_os_str().is_empty() {
                return Vec::new();
            }
            local.typed_folder = path.display().to_string();
            vec![Effect::InspectTitle(path)]
        }
        Action::ContinueFromSetup => {
            let Some(title) = model.title.as_ref().filter(|t| t.can_continue()) else {
                return Vec::new();
            };
            let path_text = title.selected.display().to_string();
            model.screen = Screen::Home;
            push_toast(
                model,
                Tone::Warm,
                format!("Selected local folder: {path_text}"),
            );
            recompute(model);
            vec![Effect::SaveState, Effect::Recompute]
        }
        Action::SaveSettings(_)
        | Action::ResetAllSettings
        | Action::ResetSettingsCategory(_)
        | Action::SetConsole(_)
        | Action::SetHud(_)
            if reject_settings_write(model) =>
        {
            Vec::new()
        }
        Action::SetConsole(_) | Action::SetHud(_) => {
            let Some(loaded) = model.settings.ready() else {
                return Vec::new();
            };
            let mut draft = SettingsDraft {
                loaded: loaded.clone(),
                draft: loaded.clone(),
                launch_loaded: model.state.launch.clone(),
                launch_draft: model.state.launch.clone(),
                draft_rev: 0,
            };
            let field = match action {
                Action::SetConsole(profile) => {
                    draft.draft.console = Choice::Known(profile);
                    QuickPatchField::Console
                }
                Action::SetHud(mode) => {
                    draft.draft.hud = Choice::Known(mode);
                    QuickPatchField::Hud
                }
                _ => unreachable!(),
            };
            commit_settings_save(model, local, draft, SubmittedSettingsKind::QuickPatch(field))
        }
        Action::Play => request_launch(model, PendingLaunch::Play),
        Action::PlayAnyway => request_launch(model, PendingLaunch::PlayAnyway),
        Action::PlayRecording => request_launch(model, PendingLaunch::PlayRecording),
        Action::StopGame => {
            if !model.game_running() {
                return Vec::new();
            }
            local.stop_armed_until = None;
            vec![Effect::Kill(JobKind::Game)]
        }
        Action::StartPrewarm => request_launch(model, PendingLaunch::StartPrewarm),
        Action::PausePrewarm | Action::CancelPrewarm => {
            if !model.prewarm_running() {
                if model.pending_launch == Some(PendingLaunch::StartPrewarm) {
                    model.pending_launch = None;
                }
                return Vec::new();
            }
            vec![Effect::Kill(JobKind::Prepare)]
        }
        Action::ResumePrewarm => request_launch(model, PendingLaunch::StartPrewarm),
        Action::PrewarmToBackground => {
            if let PrewarmJob::Running { background, .. } = &mut model.prewarm {
                *background = true;
                push_toast(model, Tone::Info, "Continuing shader setup in background.");
                return vec![Effect::SetPrewarmLowPriority];
            }
            Vec::new()
        }
        Action::RefreshCache => vec![Effect::ProbeCache {
            check_locks: !jobs_running(model),
        }],
        Action::RecheckGpu => {
            model.gpu = Probe::Pending;
            model.dismissed.retain(|b| *b != BannerKind::GpuNotReady);
            recompute(model);
            vec![Effect::ProbeGpu, Effect::Recompute]
        }
        Action::SaveSettings(draft) => {
            commit_settings_save(model, local, draft, SubmittedSettingsKind::Save)
        }
        Action::ResetSettingsCategory(tab) => {
            ui::settings::ensure_draft(model, local);
            if let Some(draft) = local.settings_draft.as_mut() {
                draft.draft.reset_category(tab);
                if tab == SettingsTab::Advanced && model.dev() {
                    draft.launch_draft = LaunchPrefs::default();
                    local.budget_text.clear();
                }
                draft.draft_rev = draft.draft_rev.wrapping_add(1);
                push_toast(model, Tone::Info, "Category reset. Save changes to apply defaults.");
            }
            Vec::new()
        }
        Action::ResetAllSettings => {
            ui::settings::ensure_draft(model, local);
            let Some(draft) = local.settings_draft.as_mut() else {
                return Vec::new();
            };
            draft.draft = PlayerSettings::default();
            draft.launch_draft = LaunchPrefs::default();
            draft.draft_rev = draft.draft_rev.wrapping_add(1);
            let reset = draft.clone();
            commit_settings_save(model, local, reset, SubmittedSettingsKind::ResetAll)
        }
        Action::RetryReloadSettings => {
            if !model.settings_disk_uncertain || settings_transaction_active(model) || model.title.is_none() {
                return Vec::new();
            }
            let (rev, kind) = model.uncertain_reload_rebase.take()
                .map_or((0, SubmittedSettingsKind::Save), |r| (r.submitted_rev, r.kind));
            vec![start_settings_reload(model, rev, kind)]
        }
        Action::SetDeveloperMode(enabled) => {
            model.state.developer_mode = enabled;
            let msg = if enabled {
                "Developer Mode enabled \u{2014} engineering diagnostics & CLI telemetry revealed across all 6 screens."
            } else {
                "Player Mode active \u{2014} calm everyday layout restored."
            };
            push_toast(model, Tone::Info, msg);
            recompute(model);
            vec![Effect::SaveState, Effect::Recompute]
        }
        Action::SetVesuviteOverride(override_path) => {
            model.state.vesuvite_override = override_path;
            model.engine_selection_gen = model.engine_selection_gen.saturating_add(1);
            model.pending_prewarm_completion = None;
            if matches!(model.prewarm, PrewarmJob::Finished { .. }) {
                model.prewarm = PrewarmJob::Idle;
            }
            model.cache = Probe::Pending;
            recompute(model);
            vec![
                Effect::SaveState,
                Effect::Recompute,
                Effect::ProbeCache {
                    check_locks: !jobs_running(model),
                },
            ]
        }
        Action::PickCacheDir => vec![Effect::Pick(PickPurpose::CacheDir)],
        Action::RemoveOldStores => {
            if jobs_running(model) {
                push_toast(
                    model,
                    Tone::Warning,
                    "Wait for active shader setup or gameplay to finish before removing old folders.",
                );
                return Vec::new();
            }
            vec![Effect::RemoveOldStores]
        }
        Action::CreateBundle(options) => {
            if !options.anything() || matches!(model.report, ReportJob::Building { .. }) {
                return Vec::new();
            }
            model.report = ReportJob::Building {
                step: "Starting\u{2026}".to_owned(),
            };
            vec![Effect::BuildBundle(options)]
        }
        Action::PreviewRedaction => vec![Effect::PreviewRedaction],
        Action::RefreshCaptures => request_capture_scan(model, local).into_iter().collect(),
        Action::OpenCapture(path) => {
            let current_dir = cli::captures_dir(&model.paths, &model.env, &model.state.launch);
            if local.captures.dir != current_dir {
                if model.screen == Screen::Report {
                    return request_capture_scan(model, local).into_iter().collect();
                }
                clear_captures_state(local);
                return Vec::new();
            }
            if path.parent() != Some(current_dir.as_path())
                || !local.captures.files.iter().any(|p| p == &path)
            {
                return Vec::new();
            }
            open_current_profile(model, path)
        }
        Action::PickVeprof => {
            if current_profile_pending(model) {
                return Vec::new();
            }
            vec![Effect::Pick(PickPurpose::Veprof)]
        }
        Action::PickBaselineVeprof => vec![Effect::Pick(PickPurpose::BaselineVeprof)],
        Action::ClearBaseline => {
            model.profiler.baseline = None;
            local.profiler_diff = false;
            Vec::new()
        }
        Action::ExportPerfetto => {
            if !matches!(model.profiler.current, Some(Probe::Ready(_))) {
                return Vec::new();
            }
            vec![Effect::ExportPerfetto]
        }
        Action::OpenFolder(path) => vec![Effect::OpenFolder(path)],
        Action::Copy { label, text } => {
            let msg = if text.len() <= 64 {
                format!("Copied {label}: {text}")
            } else {
                format!("Copied {label}.")
            };
            push_toast(model, Tone::Info, msg);
            vec![Effect::Copy(text)]
        }
        Action::DismissBanner(kind) => {
            if !model.dismissed.contains(&kind) {
                model.dismissed.push(kind);
            }
            recompute(model);
            Vec::new()
        }
        Action::Toast(toast) => {
            model.toasts.push((toast, Instant::now()));
            Vec::new()
        }
    }
}

pub fn apply(model: &mut AppModel, local: &mut UiLocal, event: Event) -> Vec<Effect> {
    match event {
        Event::Gpu(Ok(report)) => {
            model.gpu = Probe::Ready(report);
            let mut backfilled = false;
            if let Some(attempt) = model.state.prewarm_attempt.as_mut()
                && attempt.pipeline_cache_uuid_hex.is_empty()
                && let Some(gpu) = model.gpu.ready()
                && !gpu.chosen.pipeline_cache_uuid_hex.is_empty()
            {
                attempt.pipeline_cache_uuid_hex = gpu.chosen.pipeline_cache_uuid_hex.clone();
                backfilled = true;
            }
            recompute(model);
            let mut effects = vec![
                Effect::ProbeCache {
                    check_locks: !jobs_running(model),
                },
                Effect::Recompute,
            ];
            if backfilled {
                bump_prewarm_seq(&mut model.state);
                effects.push(Effect::SaveState);
            }
            for fx in try_resolve_pending_completion(model) {
                if !effects.contains(&fx) {
                    effects.push(fx);
                }
            }
            effects
        }
        Event::Gpu(Err(err)) => {
            model.gpu = Probe::Failed(err);
            recompute(model);
            let mut effects = vec![
                Effect::ProbeCache {
                    check_locks: !jobs_running(model),
                },
                Effect::Recompute,
            ];
            for fx in try_resolve_pending_completion(model) {
                if !effects.contains(&fx) {
                    effects.push(fx);
                }
            }
            effects
        }
        Event::Cache(report) => {
            if report.engine_selection_gen != model.engine_selection_gen {
                return Vec::new();
            }
            let mut backfilled = false;
            if let Some(attempt) = model.state.prewarm_attempt.as_mut()
                && (attempt.pipelines_dir.as_os_str().is_empty()
                    || report.pipelines_dir == attempt.pipelines_dir)
                && let Some(cat) = report.catalog
            {
                if attempt.catalog_len == 0 && cat.len > 0 {
                    attempt.catalog_len = cat.len;
                    backfilled = true;
                }
                if attempt.catalog_modified_unix == 0 && cat.modified_unix > 0 {
                    attempt.catalog_modified_unix = cat.modified_unix;
                    backfilled = true;
                }
            }
            model.cache = Probe::Ready(report);
            recompute(model);
            reset_finished_prewarm_if_not_ready(model);
            if matches!(model.prewarm, PrewarmJob::Paused { .. }) {
                let saved = ui::prewarm::v3_store_saved(model);
                if let PrewarmJob::Paused { v3_store, .. } = &mut model.prewarm {
                    *v3_store = saved;
                }
            }
            let mut effects = vec![Effect::Recompute];
            if backfilled {
                bump_prewarm_seq(&mut model.state);
                effects.push(Effect::SaveState);
            }
            for fx in try_resolve_pending_completion(model) {
                if !effects.contains(&fx) {
                    effects.push(fx);
                }
            }
            if !settings_busy(model) && matches!(model.pending_launch, Some(PendingLaunch::Play)) {
                model.pending_launch = None;
                for fx in dispatch_launch(model, PendingLaunch::Play) {
                    if !effects.contains(&fx) {
                        effects.push(fx);
                    }
                }
            }
            effects
        }
        Event::Picked(purpose, maybe_path) => {
            if purpose == PickPurpose::TitleFolder && reject_title_change(model) {
                return Vec::new();
            }
            let Some(path) = maybe_path else {
                return Vec::new();
            };
            match purpose {
                PickPurpose::TitleFolder => {
                    local.typed_folder = path.display().to_string();
                    vec![Effect::InspectTitle(path)]
                }
                PickPurpose::CacheDir => {
                    model.state.cache_dir_override = Some(path.clone());
                    model.paths.cache_dir = path.clone();
                    model.paths.cache_from = Provenance::Launcher;
                    let (new_pipelines_dir, _) = cli::pipelines_dir(
                        &model.env,
                        model.title.as_ref(),
                        model.settings.ready(),
                        &model.paths.cache_dir,
                    );
                    if model
                        .pending_prewarm_completion
                        .as_ref()
                        .is_some_and(|p| p.pipelines_dir != new_pipelines_dir)
                    {
                        model.pending_prewarm_completion = None;
                    }
                    push_toast(
                        model,
                        Tone::Warm,
                        format!("Shader cache folder updated to {}", path.display()),
                    );
                    recompute(model);
                    vec![
                        Effect::SaveState,
                        Effect::Recompute,
                        Effect::ProbeCache {
                            check_locks: !jobs_running(model),
                        },
                    ]
                }
                PickPurpose::Veprof => open_current_profile(model, path),
                PickPurpose::BaselineVeprof => {
                    model.profiler.baseline = Some(Probe::Pending);
                    local.profiler_diff = true;
                    vec![Effect::LoadProfile {
                        file: path,
                        baseline: true,
                    }]
                }
            }
        }
        Event::SettingsLoaded {
            generation,
            title_id,
            result,
        } => {
            if generation != model.settings_gen
                || model.title.as_ref().map(TitleFolder::title_id) != Some(title_id)
            {
                return Vec::new();
            }
            let rebase = model.pending_settings_reload.take_if(|r| r.generation == generation);
            match result {
                Ok(loaded) => {
                    let loaded = *loaded;
                    let prev_pipelines = model.cache.ready().map(|c| c.pipelines_dir.clone());
                    model.settings_disk_uncertain = false;
                    if let Some(r) = rebase.or(model.uncertain_reload_rebase.take()) {
                        rebase_settings_draft(local, &loaded, &model.state.launch, r.kind, r.submitted_rev, false);
                    } else if local.settings_draft.as_ref().is_some_and(|d| !d.dirty()) {
                        local.settings_draft = None;
                    }
                    model.settings = Probe::Ready(loaded.clone());
                    recompute(model);
                    let (new_pipelines, _) = cli::pipelines_dir(
                        &model.env,
                        model.title.as_ref(),
                        Some(&loaded),
                        &model.paths.cache_dir,
                    );
                    let need_reprobe = prev_pipelines.as_ref().map_or(
                        loaded.pipeline_cache_dir.is_some() && !matches!(model.gpu, Probe::Pending),
                        |p| *p != new_pipelines,
                    );
                    let launch_fx = if !settings_busy(model)
                        && let Some(req) = model.pending_launch.take()
                    {
                        dispatch_launch(model, req)
                    } else {
                        Vec::new()
                    };
                    let launching = launch_fx
                        .iter()
                        .any(|e| matches!(e, Effect::SpawnGame { .. } | Effect::SpawnPrepare));
                    let mut follow = Vec::new();
                    if need_reprobe {
                        follow.push(Effect::ProbeCache {
                            check_locks: !jobs_running(model) && !launching,
                        });
                    }
                    if let Some(scan) = reconcile_captures_dir(model, local) {
                        follow.push(scan);
                    }
                    follow.extend(launch_fx);
                    follow
                }
                Err(err) => {
                    model.settings_disk_uncertain = true;
                    model.uncertain_reload_rebase = rebase.or(model.uncertain_reload_rebase);
                    let had_pending = model.pending_launch.take().is_some();
                    model.settings = Probe::Failed(err.clone());
                    if had_pending {
                        push_toast(
                            model,
                            Tone::Error,
                            format!("Could not load settings before launch: {err}"),
                        );
                    }
                    recompute(model);
                    Vec::new()
                }
            }
        }
        Event::SettingsSaved {
            generation,
            title_id,
            result,
            ini_changed,
            launch_changed,
        } => {
            if generation != model.settings_gen
                || model.title.as_ref().map(TitleFolder::title_id) != Some(title_id)
            {
                return Vec::new();
            }
            let Some(sub) = model.submitted_settings.take_if(|s| s.generation == generation) else {
                return Vec::new();
            };
            model.pending_settings_saves = 0;
            match result {
                Ok(_) => {
                    let mut follow = Vec::new();
                    if let Some(launch) = sub.submitted_launch {
                        model.state.launch = launch;
                        follow.push(Effect::SaveState);
                    }
                    let saved = sub.submitted_settings;
                    let pipelines_changed = model.settings.ready().is_some_and(|s| {
                        s.pipeline_cache_dir != saved.pipeline_cache_dir
                    });
                    rebase_settings_draft(local, &saved, &model.state.launch, sub.kind, sub.draft_rev, true);
                    model.settings = Probe::Ready(saved);
                    recompute(model);
                    follow.push(Effect::Recompute);
                    if pipelines_changed {
                        follow.push(Effect::ProbeCache { check_locks: !jobs_running(model) });
                    }
                    if let Some(scan) = reconcile_captures_dir(model, local) {
                        follow.push(scan);
                    }
                    if ini_changed {
                        follow.push(start_settings_reload(model, sub.draft_rev, sub.kind));
                    }
                    if ini_changed || launch_changed {
                        push_toast(model, Tone::Warm, "Settings saved.");
                    }
                    if !settings_busy(model)
                        && let Some(req) = model.pending_launch.take()
                    {
                        follow.extend(dispatch_launch(model, req));
                    }
                    follow
                }
                Err(err) => {
                    model.pending_launch = None;
                    model.settings_disk_uncertain = true;
                    push_toast(
                        model,
                        Tone::Error,
                        format!("Could not save settings: {err}"),
                    );
                    vec![start_settings_reload(model, sub.draft_rev, sub.kind)]
                }
            }
        }
        Event::PrewarmStarted { pid: _ } => {
            model.prewarm_log.clear();
            model.pending_prewarm_completion = None;
            model.prewarm = PrewarmJob::Running {
                progress: PrewarmProgress::default(),
                started: Instant::now(),
                background: false,
            };
            let attempt = new_prewarm_attempt(model);
            clear_matching_stamp(&mut model.state, &attempt.pipelines_dir);
            model.state.prewarm_attempt = Some(attempt);
            bump_prewarm_seq(&mut model.state);
            recompute(model);
            vec![Effect::SaveState]
        }
        Event::PrewarmLine(line) => {
            if model.prewarm_log.len() >= prewarm::MAX_LOG_RING {
                model.prewarm_log.pop_front();
            }
            model.prewarm_log.push_back(line);
            Vec::new()
        }
        Event::PrewarmProgress(mut progress) => {
            if let PrewarmJob::Running {
                progress: slot,
                started,
                ..
            } = &mut model.prewarm
            {
                progress.elapsed = started.elapsed();
                if progress
                    .v3_store_dir
                    .as_deref()
                    .is_some_and(prewarm::is_temp_shard_store_dir)
                {
                    (progress.v3_store_dir, progress.v3_store_identity) =
                        sanitize_v3_store(slot.v3_store_dir.clone(), slot.v3_store_identity);
                }
                *slot = progress;
                let (done, total) = slot.prepared_total();
                record_attempt_progress(
                    &mut model.state,
                    done,
                    total,
                    slot.v3_store_dir.as_deref(),
                    slot.v3_store_identity,
                    slot.realized_scope,
                );
            }
            Vec::new()
        }
        Event::PrewarmExited { exit, summary } => {
            let check_locks = !model.game_running();
            let (done, total, v3_dir, v3_id, realized_scope) = match &model.prewarm {
                PrewarmJob::Running { progress, .. } => {
                    let (d, t) = progress.prepared_total();
                    (
                        d,
                        t,
                        progress.v3_store_dir.clone(),
                        progress.v3_store_identity,
                        progress.realized_scope,
                    )
                }
                _ => (0, 0, None, None, None),
            };
            let (v3_dir, v3_id) = sanitize_v3_store(v3_dir, v3_id);
            if exit.killed_by_launcher {
                let progress = match &model.prewarm {
                    PrewarmJob::Running { progress, .. } => progress.clone(),
                    _ => PrewarmProgress::default(),
                };
                record_attempt_progress(
                    &mut model.state,
                    done,
                    total,
                    v3_dir.as_deref(),
                    v3_id,
                    realized_scope,
                );
                let opened_v3 = progress.v3_store_dir.is_some();
                let confirmed_v3 = opened_v3 && ui::prewarm::v3_store_saved(model);
                let toast_msg = if confirmed_v3 {
                    ui::prewarm::cancel_toast(true)
                } else if opened_v3 {
                    ui::prewarm::CANCEL_CHECKING_TOAST
                } else {
                    ui::prewarm::cancel_toast(false)
                };
                model.prewarm = PrewarmJob::Paused {
                    progress,
                    v3_store: confirmed_v3,
                };
                bump_prewarm_seq(&mut model.state);
                push_toast(model, Tone::Warning, toast_msg);
                recompute(model);
                return vec![
                    Effect::SaveState,
                    Effect::ProbeCache { check_locks },
                    Effect::Recompute,
                ];
            }

            if exit.success
                && let Some(resolved_summary) =
                    summary.as_ref().filter(|s| s.failed == 0).cloned()
            {
                let attempt = model.state.prewarm_attempt.as_ref();
                let pipelines_dir = if !resolved_summary.pipelines_dir.as_os_str().is_empty() {
                    resolved_summary.pipelines_dir.clone()
                } else if let Some(dir) = attempt
                    .map(|a| &a.pipelines_dir)
                    .filter(|d| !d.as_os_str().is_empty())
                {
                    dir.clone()
                } else {
                    cli::pipelines_dir(
                        &model.env,
                        model.title.as_ref(),
                        model.settings.ready(),
                        &model.paths.cache_dir,
                    )
                    .0
                };
                let (fallback_uuid, driver_info) = gpu_identity(model);
                let pipeline_cache_uuid_hex = attempt
                    .map(|a| a.pipeline_cache_uuid_hex.as_str())
                    .filter(|u| !u.is_empty())
                    .map_or(fallback_uuid, str::to_owned);
                let env_fingerprint = attempt
                    .map(|a| a.env_fingerprint.as_str())
                    .filter(|fp| !fp.is_empty())
                    .map_or_else(|| model.env.fingerprint(), str::to_owned);
                let fallback_catalog = model
                    .cache
                    .ready()
                    .filter(|c| {
                        attempt.is_none_or(|a| {
                            a.pipelines_dir.as_os_str().is_empty()
                                || c.pipelines_dir == a.pipelines_dir
                        })
                    })
                    .and_then(|c| c.catalog);
                let catalog_len = attempt
                    .map(|a| a.catalog_len)
                    .filter(|&len| len > 0)
                    .unwrap_or_else(|| fallback_catalog.map_or(0, |f| f.len));
                let catalog_modified_unix = attempt
                    .map(|a| a.catalog_modified_unix)
                    .filter(|&ts| ts > 0)
                    .unwrap_or_else(|| fallback_catalog.map_or(0, |f| f.modified_unix));
                let (attempt_v3_dir, attempt_v3_id) = sanitize_v3_store(
                    attempt.and_then(|a| a.v3_store_dir.clone()),
                    attempt.and_then(|a| a.v3_store_identity),
                );
                let v3_store_dir = v3_dir.clone().or(attempt_v3_dir);
                let v3_store_identity = v3_id.or(attempt_v3_id);
                let scope = realized_scope
                    .or_else(|| attempt.and_then(|a| a.scope))
                    .or_else(|| Some(effective_desired_scope(model)));
                model.cache_probe_gen = model.cache_probe_gen.saturating_add(1);
                model.pending_prewarm_completion = Some(PendingPrewarmCompletion {
                    summary: resolved_summary,
                    pipelines_dir,
                    pipeline_cache_uuid_hex,
                    driver_info,
                    env_fingerprint,
                    catalog_len,
                    catalog_modified_unix,
                    v3_store_dir,
                    v3_store_identity,
                    min_probe_gen: model.cache_probe_gen,
                    engine: attempt.and_then(|a| a.engine.clone()),
                    engine_selection_gen: model.engine_selection_gen,
                    scope,
                });
                model.prewarm = PrewarmJob::Idle;
                record_attempt_progress(
                    &mut model.state,
                    done,
                    total,
                    v3_dir.as_deref(),
                    v3_id,
                    realized_scope,
                );
                bump_prewarm_seq(&mut model.state);
                recompute(model);
                return vec![
                    Effect::SaveState,
                    Effect::ProbeCache { check_locks },
                    Effect::Recompute,
                ];
            }

            let failed_items = summary.as_ref().map_or(0, |s| s.failed);
            let refused = refusal::is_refusal(&exit)
                .then(|| refusal::sentence(model.prewarm_log.iter()).to_owned());
            let error = refused
                .or_else(|| {
                    let mut lines = model.prewarm_log.iter().rev();
                    lines.find(|l| l.level == LogLevel::Error).map(|l| l.text.clone())
                })
                .unwrap_or_else(|| {
                    if failed_items > 0 {
                        format!("{failed_items} shaders failed during preparation")
                    } else if exit.success && summary.is_none() {
                        "shader setup exited without a completion summary".to_owned()
                    } else if let Some(code) = exit.code {
                        format!("exit code {code}")
                    } else {
                        "shader setup stopped unexpectedly".to_owned()
                    }
                });
            model.prewarm = PrewarmJob::Failed {
                error,
                summary,
                exit: Some(exit),
            };
            record_attempt_progress(
                &mut model.state,
                done,
                total,
                v3_dir.as_deref(),
                v3_id,
                realized_scope,
            );
            bump_prewarm_seq(&mut model.state);
            recompute(model);
            vec![
                Effect::SaveState,
                Effect::ProbeCache { check_locks },
                Effect::Recompute,
            ]
        }
        Event::GameStarted { pid, veprof } => {
            model.game = GameState::Running {
                pid,
                started: Instant::now(),
                veprof,
            };
            model.start_refusal = None;
            model.dismissed.retain(|b| !matches!(b, BannerKind::GameCrashed | BannerKind::StartRefused(_)));
            local.stop_armed_until = None;
            recompute(model);
            Vec::new()
        }
        Event::GameLine(_line) => Vec::new(),
        Event::StartRefused(sentence) => {
            model.start_refusal = Some(sentence);
            Vec::new()
        }
        Event::GameExited { exit } => {
            let veprof = match &model.game {
                GameState::Running { veprof, .. } => veprof.clone(),
                _ => None,
            };
            model.game = GameState::Exited { exit, veprof };
            local.stop_armed_until = None;
            recompute(model);
            let mut effects = vec![
                Effect::ProbeCache {
                    check_locks: !model.prewarm_running(),
                },
                Effect::Recompute,
            ];
            if let Some(scan) = request_capture_scan(model, local) {
                effects.push(scan);
            }
            effects
        }
        Event::LaunchAborted {
            for_prewarm,
            reason,
        } => {
            model.pending_launch = None;
            if for_prewarm {
                if !model.prewarm_running() {
                    model.prewarm = PrewarmJob::Failed {
                        error: reason.clone(),
                        summary: None,
                        exit: None,
                    };
                }
            } else if !model.game_running() {
                model.game = GameState::FailedToStart(reason.clone());
            }
            push_toast(model, Tone::Error, reason);
            recompute(model);
            Vec::new()
        }
        Event::ReportStep(step) => {
            if matches!(model.report, ReportJob::Building { .. }) {
                model.report = ReportJob::Building { step };
            }
            Vec::new()
        }
        Event::ReportDone(Ok(outcome)) => {
            model.state.last_bundle = Some(outcome.path.clone());
            let toast = ui::report_view::success_toast(&outcome);
            model.report = ReportJob::Done(outcome);
            push_toast(model, Tone::Warm, toast);
            vec![Effect::SaveState]
        }
        Event::ReportDone(Err(err)) => {
            model.report = ReportJob::Failed(err);
            Vec::new()
        }
        Event::RedactionPreview(hits) => {
            model.redaction_preview = hits;
            Vec::new()
        }
        Event::CapturesScanned {
            generation,
            dir,
            result,
        } => {
            let current_dir = cli::captures_dir(&model.paths, &model.env, &model.state.launch);
            if dir != current_dir {
                if local.captures.dir != current_dir {
                    if model.screen == Screen::Report {
                        return request_capture_scan(model, local).into_iter().collect();
                    }
                    clear_captures_state(local);
                }
                return Vec::new();
            }
            if !local.captures.loading
                || generation != local.captures.generation
                || dir != local.captures.dir
            {
                return Vec::new();
            }
            local.captures.loading = false;
            match result {
                Ok(files) => {
                    local.captures.files = files;
                    local.captures.error = None;
                }
                Err(err) => {
                    local.captures.files.clear();
                    local.captures.error = Some(err);
                }
            }
            if local.captures.rescan {
                local.captures.rescan = false;
                return request_capture_scan(model, local).into_iter().collect();
            }
            Vec::new()
        }
        Event::Profile { baseline, result } => {
            let probe = match result {
                Ok(loaded) => Probe::Ready(loaded),
                Err(err) => Probe::Failed(err),
            };
            if baseline {
                model.profiler.baseline = Some(probe);
            } else {
                model.profiler.current = Some(probe);
            }
            Vec::new()
        }
        Event::PerfettoExported(result) => {
            match &result {
                Ok(path) => {
                    let name = path.file_name().map_or_else(
                        || path.display().to_string(),
                        |n| n.to_string_lossy().into_owned(),
                    );
                    push_toast(
                        model,
                        Tone::Warm,
                        format!("Exported {name} via vesuvite prof export."),
                    );
                }
                Err(err) => {
                    push_toast(model, Tone::Error, format!("Perfetto export failed: {err}"));
                }
            }
            model.profiler.last_export = Some(result);
            Vec::new()
        }
    }
}

pub(crate) fn prefer_v3_mode(model: &AppModel) -> Option<bool> {
    if let Some(val) = model.env.get("VSV_VK_PIPELINE_BINARY") {
        let s = val.to_string_lossy();
        let t = s.trim();
        if t == "0"
            || t.eq_ignore_ascii_case("false")
            || t.eq_ignore_ascii_case("off")
            || t.eq_ignore_ascii_case("no")
        {
            return Some(false);
        }
    }
    model
        .gpu
        .ready()
        .map(|g| g.chosen.supports_pipeline_binary())
}

fn finalize_prewarm_completion(
    model: &mut AppModel,
    commit: PrewarmCompletionCommit,
) -> Vec<Effect> {
    model.state.prewarm_stamp = Some(commit.stamp);
    model.state.prewarm_attempt = None;
    bump_prewarm_seq(&mut model.state);
    model.prewarm = PrewarmJob::Finished {
        summary: commit.summary,
    };
    recompute(model);
    let stamp_scope = model.state.prewarm_stamp.as_ref().and_then(|s| s.scope);
    let desired_scope = effective_desired_scope(model);
    let scope_insufficient = matches!(
        (stamp_scope, desired_scope),
        (Some(PipelineScope::Bounded), PipelineScope::Full)
    );
    let ready = !scope_insufficient
        && model
            .cache
            .ready()
            .is_none_or(|c| c.readiness == CacheReadiness::Ready);
    if ready {
        push_toast(
            model,
            Tone::Warm,
            "Shaders ready \u{2014} future launches will start instantly.",
        );
    } else if scope_insufficient {
        push_toast(
            model,
            Tone::Info,
            "Bounded shader setup finished; full setup is still needed for the current setting.",
        );
    }
    vec![
        Effect::ProbeCache {
            check_locks: commit.check_locks,
        },
        Effect::Recompute,
    ]
}

fn summary_fully_persisted_for_v3(summary: &crate::model::PrewarmSummary) -> bool {
    [
        &summary.compute,
        &summary.pre_rast,
        &summary.frag,
        &summary.stage_libs,
        &summary.drawn,
    ]
    .iter()
    .all(|p| p.persisted >= p.compiled)
}

fn try_resolve_pending_completion(model: &mut AppModel) -> Vec<Effect> {
    let Some(mut pending) = model.pending_prewarm_completion.take() else {
        return Vec::new();
    };
    if pending.engine_selection_gen != model.engine_selection_gen {
        model.prewarm = PrewarmJob::Idle;
        recompute(model);
        return Vec::new();
    }
    if pending.pipeline_cache_uuid_hex.is_empty() || pending.driver_info.is_empty() {
        let (uuid, drv) = gpu_identity(model);
        if pending.pipeline_cache_uuid_hex.is_empty() && !uuid.is_empty() {
            pending.pipeline_cache_uuid_hex = uuid;
        }
        if pending.driver_info.is_empty() && !drv.is_empty() {
            pending.driver_info = drv;
        }
    }
    let matching_report = model.cache.ready().filter(|c| {
        pending.pipelines_dir.as_os_str().is_empty() || c.pipelines_dir == pending.pipelines_dir
    });
    if matching_report.is_none() {
        let (active_pipelines_dir, _) = cli::pipelines_dir(
            &model.env,
            model.title.as_ref(),
            model.settings.ready(),
            &model.paths.cache_dir,
        );
        if !pending.pipelines_dir.as_os_str().is_empty()
            && active_pipelines_dir != pending.pipelines_dir
            && model.cache.ready().is_some_and(|c| {
                c.engine_selection_gen == model.engine_selection_gen
                    && c.pipelines_dir == active_pipelines_dir
                    && c.probe_gen >= pending.min_probe_gen
            })
        {
            model.prewarm = PrewarmJob::Idle;
            recompute(model);
            return Vec::new();
        }
        model.pending_prewarm_completion = Some(pending);
        return Vec::new();
    }
    let report = matching_report.unwrap().clone();
    if report.engine_selection_gen != model.engine_selection_gen {
        model.pending_prewarm_completion = Some(pending);
        return Vec::new();
    }
    if report.probe_gen < pending.min_probe_gen {
        model.pending_prewarm_completion = Some(pending);
        return Vec::new();
    }
    if !report.locks_checked
        || cache_probe::is_busy_for_target(&report, pending.v3_store_dir.as_deref())
    {
        model.pending_prewarm_completion = Some(pending);
        return vec![Effect::ScheduleBusyReprobe];
    }
    match report.catalog.filter(|c| c.len > 0) {
        Some(cat) => {
            if pending.catalog_len == 0 && cat.len > 0 {
                pending.catalog_len = cat.len;
            }
            if pending.catalog_modified_unix == 0 && cat.modified_unix > 0 {
                pending.catalog_modified_unix = cat.modified_unix;
            }
        }
        None => {
            model.state.prewarm_attempt = None;
            bump_prewarm_seq(&mut model.state);
            model.prewarm = PrewarmJob::Idle;
            push_toast(
                model,
                Tone::Info,
                "No shader catalog found yet \u{2014} launch the game once to record shaders.",
            );
            recompute(model);
            return vec![Effect::SaveState, Effect::Recompute];
        }
    }
    if summary_total_work(&pending.summary) == 0 {
        model.state.prewarm_attempt = None;
        bump_prewarm_seq(&mut model.state);
        model.prewarm = PrewarmJob::Idle;
        push_toast(
            model,
            Tone::Info,
            "Shader catalog had no shaders ready to prepare yet.",
        );
        recompute(model);
        return vec![Effect::SaveState, Effect::Recompute];
    }
    let gpu_done = !matches!(model.gpu, Probe::Pending)
        && (!pending.pipeline_cache_uuid_hex.is_empty() || matches!(model.gpu, Probe::Failed(_)));
    let catalog_done = pending.catalog_len > 0 && pending.catalog_modified_unix > 0;
    if !gpu_done || !catalog_done {
        model.pending_prewarm_completion = Some(pending);
        return Vec::new();
    }
    let prefer_v3 = prefer_v3_mode(model);
    if prefer_v3 != Some(false)
        && (pending.v3_store_dir.is_none()
            || pending.v3_store_identity.is_none()
            || !summary_fully_persisted_for_v3(&pending.summary))
    {
        model.prewarm = PrewarmJob::Idle;
        recompute(model);
        return vec![Effect::SaveState, Effect::Recompute];
    }
    if !pending
        .engine
        .as_ref()
        .is_some_and(|e| e.same_executable(&report.engine))
    {
        model.prewarm = PrewarmJob::Idle;
        recompute(model);
        return vec![Effect::SaveState, Effect::Recompute];
    }
    let gpu = model.gpu.ready().map(|g| &g.chosen);
    let gpu_uuid = gpu.map(|g| g.pipeline_cache_uuid_hex.as_str());
    let expected_drv = gpu.and_then(|g| cache_probe::expected_driver_suffixes(g, &model.env));
    let candidate_stamp = PrewarmStamp {
        pipeline_cache_uuid_hex: pending.pipeline_cache_uuid_hex.clone(),
        driver_info: pending.driver_info.clone(),
        env_fingerprint: pending.env_fingerprint.clone(),
        catalog_len: pending.catalog_len,
        catalog_modified_unix: pending.catalog_modified_unix,
        finished_unix: now_unix(),
        pipelines_dir: pending.pipelines_dir.clone(),
        v3_store_dir: pending.v3_store_dir.clone(),
        v3_store_identity: pending.v3_store_identity,
        engine: pending.engine.clone(),
        shader_gen: cache_probe::capture_shader_generation(&report, gpu_uuid, expected_drv.as_deref()),
        scope: pending.scope,
    };
    let verified = cache_probe::classify_for_scope(
        &report,
        gpu_uuid,
        &pending.env_fingerprint,
        Some(&candidate_stamp),
        None,
        prefer_v3,
        expected_drv.as_deref(),
        candidate_stamp.scope,
    );
    if verified == CacheReadiness::Busy {
        model.pending_prewarm_completion = Some(pending);
        return vec![Effect::ScheduleBusyReprobe];
    }
    if verified != CacheReadiness::Ready {
        model.prewarm = PrewarmJob::Idle;
        recompute(model);
        return vec![Effect::SaveState, Effect::Recompute];
    }
    vec![Effect::CommitPrewarmCompletion(Box::new(
        PrewarmCompletionCommit {
            stamp: candidate_stamp,
            summary: pending.summary,
            expected_seq: model.state.prewarm_seq,
            expected_run_id: model.state.prewarm_run_id,
            check_locks: !model.game_running(),
        },
    ))]
}

fn bump_prewarm_seq(state: &mut LauncherState) {
    state.prewarm_seq = state.prewarm_seq.saturating_add(1);
}

fn clear_matching_stamp(state: &mut LauncherState, pipelines_dir: &Path) {
    if !pipelines_dir.as_os_str().is_empty()
        && state
            .prewarm_stamp
            .as_ref()
            .is_some_and(|s| s.pipelines_dir == pipelines_dir)
    {
        state.prewarm_stamp = None;
    }
}

fn summary_total_work(summary: &crate::model::PrewarmSummary) -> u64 {
    summary
        .compute
        .total
        .saturating_add(summary.pre_rast.total)
        .saturating_add(summary.frag.total)
        .saturating_add(summary.stage_libs.total)
        .saturating_add(summary.drawn.total)
}

fn gpu_identity(model: &AppModel) -> (String, String) {
    model.gpu.ready().map_or_else(
        || (String::new(), String::new()),
        |g| {
            let drv = if g.chosen.driver_info.is_empty() {
                g.chosen.driver_version.clone()
            } else {
                g.chosen.driver_info.clone()
            };
            (g.chosen.pipeline_cache_uuid_hex.clone(), drv)
        },
    )
}

fn should_checkpoint_attempt(
    attempt: Option<&PrewarmAttempt>,
    last_saved: Option<(u64, u64, Option<PipelineScope>)>,
    last_saved_at: Option<Instant>,
    now: Instant,
) -> bool {
    attempt_checkpoint_remaining(attempt, last_saved, last_saved_at, now)
        .is_some_and(|rem| rem.is_zero())
}

fn attempt_checkpoint_remaining(
    attempt: Option<&PrewarmAttempt>,
    last_saved: Option<(u64, u64, Option<PipelineScope>)>,
    last_saved_at: Option<Instant>,
    now: Instant,
) -> Option<Duration> {
    let attempt = attempt?;
    if attempt.total == 0 {
        return None;
    }
    let snapshot = (attempt.done, attempt.total, attempt.scope);
    if last_saved == Some(snapshot) {
        return None;
    }
    Some(match last_saved_at {
        None => Duration::ZERO,
        Some(t) => ATTEMPT_CHECKPOINT_INTERVAL.saturating_sub(now.saturating_duration_since(t)),
    })
}

fn new_prewarm_attempt(model: &AppModel) -> PrewarmAttempt {
    let (pipelines_dir, _) = cli::pipelines_dir(
        &model.env,
        model.title.as_ref(),
        model.settings.ready(),
        &model.paths.cache_dir,
    );
    let pipeline_cache_uuid_hex = model
        .gpu
        .ready()
        .map_or_else(String::new, |g| g.chosen.pipeline_cache_uuid_hex.clone());
    let (catalog_len, catalog_modified_unix) = model
        .cache
        .ready()
        .filter(|c| c.pipelines_dir == pipelines_dir)
        .and_then(|c| c.catalog)
        .map_or((0, 0), |f| (f.len, f.modified_unix));
    PrewarmAttempt {
        pipelines_dir,
        pipeline_cache_uuid_hex,
        env_fingerprint: model.env.fingerprint(),
        catalog_len,
        catalog_modified_unix,
        started_unix: now_unix(),
        done: 0,
        total: 0,
        v3_store_dir: None,
        v3_store_identity: None,
        engine: model
            .cache
            .ready()
            .filter(|c| c.engine_selection_gen == model.engine_selection_gen)
            .map(|c| c.engine.clone()),
        scope: Some(effective_desired_scope(model)),
    }
}

fn effective_desired_scope(model: &AppModel) -> PipelineScope {
    model
        .state
        .launch
        .pipeline_scope
        .effective(&model.env, PipelineScope::is_linux_or_wine_host())
}

fn sanitize_v3_store(
    dir: Option<PathBuf>,
    id: Option<crate::model::StoreIdentity>,
) -> (Option<PathBuf>, Option<crate::model::StoreIdentity>) {
    if dir.as_deref().is_some_and(prewarm::is_temp_shard_store_dir) {
        (None, None)
    } else {
        (dir, id)
    }
}

fn sanitize_loaded_launcher_state(state: &mut LauncherState) {
    if let Some(attempt) = state.prewarm_attempt.as_mut()
        && attempt
            .v3_store_dir
            .as_deref()
            .is_some_and(prewarm::is_temp_shard_store_dir)
    {
        attempt.v3_store_dir = None;
        attempt.v3_store_identity = None;
    }
    if let Some(stamp) = state.prewarm_stamp.as_mut()
        && stamp
            .v3_store_dir
            .as_deref()
            .is_some_and(prewarm::is_temp_shard_store_dir)
    {
        stamp.v3_store_dir = None;
        stamp.v3_store_identity = None;
    }
}

fn record_attempt_progress(
    state: &mut LauncherState,
    done: u64,
    total: u64,
    v3_store_dir: Option<&Path>,
    v3_store_identity: Option<crate::model::StoreIdentity>,
    realized_scope: Option<PipelineScope>,
) {
    let (v3_store_dir, v3_store_identity) =
        if v3_store_dir.is_some_and(prewarm::is_temp_shard_store_dir) {
            (None, None)
        } else {
            (v3_store_dir, v3_store_identity)
        };
    let mut changed = false;
    if let Some(attempt) = state.prewarm_attempt.as_mut() {
        if let Some(scope) = realized_scope
            && attempt.scope != Some(scope)
        {
            attempt.scope = Some(scope);
            changed = true;
        }
        if let Some(dir) = v3_store_dir
            && attempt.v3_store_dir.as_deref() != Some(dir)
        {
            attempt.v3_store_dir = Some(dir.to_path_buf());
            changed = true;
        }
        if let Some(id) = v3_store_identity
            && attempt.v3_store_identity != Some(id)
        {
            attempt.v3_store_identity = Some(id);
            changed = true;
        }
        if total > 0 {
            let clamped = done.min(total);
            if attempt.done != clamped || attempt.total != total {
                attempt.done = clamped;
                attempt.total = total;
                changed = true;
            }
        }
    }
    if changed {
        bump_prewarm_seq(state);
    }
}

pub fn recompute(model: &mut AppModel) {
    let base_env = cli::env_profile(&model.paths, &model.inherited_vesuvite_env);
    model.env =
        cli::env_with_settings_pipelines(&base_env, model.title.as_ref(), model.settings.ready());

    let gpu = model.gpu.ready().map(|g| &g.chosen);
    let gpu_uuid = gpu.map(|g| g.pipeline_cache_uuid_hex.clone());
    let expected_drv = gpu.and_then(|g| cache_probe::expected_driver_suffixes(g, &model.env));
    let env_fp = model.env.fingerprint();
    let prefer_v3 = prefer_v3_mode(model);
    let desired_scope = effective_desired_scope(model);
    let stamp = model.state.prewarm_stamp.clone();
    if let Probe::Ready(cache) = &mut model.cache {
        cache.readiness = cache_probe::classify_for_scope(
            cache,
            gpu_uuid.as_deref(),
            &env_fp,
            stamp.as_ref(),
            model.state.prewarm_attempt.as_ref(),
            prefer_v3,
            expected_drv.as_deref(),
            Some(desired_scope),
        );
    }

    model.resolved_cli = game_command(model, false, now_unix())
        .map(|(spec, _)| cli::render_cli(&spec, cfg!(windows)));

    let mut banners = Vec::new();
    let mut push_banner = |kind: BannerKind| {
        if !banners.contains(&kind) {
            banners.push(kind);
        }
    };

    for issue in &model.preflight {
        match issue {
            PreflightIssue::VesuviteMissing { .. } => push_banner(BannerKind::VesuviteMissing),
            PreflightIssue::ShaderReplaceMissing { .. } => {
                push_banner(BannerKind::ShaderReplaceMissing)
            }
            PreflightIssue::CacheInsideRepo(_) | PreflightIssue::DataInsideRepo(_) => {}
        }
    }

    match &model.gpu {
        Probe::Failed(_) => push_banner(BannerKind::GpuNotReady),
        Probe::Ready(report) if !report.chosen.meets_minimum() => {
            push_banner(BannerKind::GpuNotReady);
        }
        _ => {}
    }

    if let GameState::Exited { exit, .. } = &model.game
        && !exit.success
        && !exit.killed_by_launcher
    {
        push_banner(if refusal::is_refusal(exit) {
            let sentence = model.start_refusal.as_deref().unwrap_or(refusal::MISSING);
            BannerKind::StartRefused(sentence.to_owned())
        } else {
            BannerKind::GameCrashed
        });
    }

    if let Probe::Ready(cache) = &model.cache
        && matches!(cache.readiness, CacheReadiness::DriverChanged { .. })
    {
        push_banner(BannerKind::DriverChanged);
    }

    if let Some(title) = &model.title
        && title.verdict == FolderVerdict::NoManifest
    {
        push_banner(BannerKind::NoManifest);
    }

    model.banners = banners;
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>, state_dir: Option<PathBuf>) -> Self {
        let (tx, rx) = mpsc::channel::<Event>();
        let prewarm_lines = Arc::new(Mutex::new(VecDeque::new()));
        let sink: Sink = Arc::new(RepaintSink {
            tx: Mutex::new(tx),
            prewarm_lines: Arc::clone(&prewarm_lines),
            ctx: cc.egui_ctx.clone(),
        });
        let (itx, internal_rx) = mpsc::channel::<InternalEvent>();
        let internal_tx = InternalTx {
            tx: Arc::new(Mutex::new(itx)),
            ctx: cc.egui_ctx.clone(),
        };

        let mut toasts = Vec::new();
        let (mut state, outcome) = match &state_dir {
            Some(dir) => launcher_state::load(dir),
            None => (
                LauncherState {
                    version: launcher_state::STATE_VERSION,
                    ..LauncherState::default()
                },
                launcher_state::LoadOutcome::Fresh,
            ),
        };
        sanitize_loaded_launcher_state(&mut state);
        if let launcher_state::LoadOutcome::Recovered { backup, error } = &outcome {
            tracing::warn!(%error, backup = %backup.display(), "recovered corrupt launcher state");
        }
        let now = Instant::now();
        toasts.extend(
            toasts_for_load_outcome(&outcome)
                .into_iter()
                .map(|toast| (toast, now)),
        );

        let current_exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("vesuvite-launcher"));
        let (base_cfg, cfg_failed) = match vesuvite_core::Config::load() {
            Ok(cfg) => (cfg, false),
            Err(err) => {
                tracing::warn!(%err, "failed to load default vesuvite directories");
                (vesuvite_core::Config::default(), true)
            }
        };
        let env_lookup = |k: &str| std::env::var_os(k);
        let (_, looked) = cli::find_vesuvite(&current_exe, state.vesuvite_override.as_deref());
        let paths = cli::resolve_paths(&state, &base_cfg, &env_lookup, &current_exe);
        let inherited = cli::inherited_vesuvite_env(std::env::vars_os());
        let title = state.title_folder.as_deref().map(title::inspect_folder);
        let typed_folder = title
            .as_ref()
            .map(|t| t.selected.display().to_string())
            .or_else(|| state.title_folder.as_ref().map(|p| p.display().to_string()))
            .unwrap_or_default();
        let screen = if title.as_ref().is_some_and(TitleFolder::can_continue) {
            Screen::Home
        } else {
            Screen::Setup
        };
        let settings = if title.is_some() {
            Probe::Pending
        } else {
            Probe::Ready(PlayerSettings::default())
        };
        let base_env = cli::env_profile(&paths, &inherited);
        let env = cli::env_with_settings_pipelines(&base_env, title.as_ref(), settings.ready());
        let mut preflight = cli::preflight(&paths, &env, &looked);
        if cfg_failed {
            toasts.push((
                Toast {
                    tone: Tone::Error,
                    text: "Could not determine user folders; set VSV_CACHE_DIR and VSV_DATA_DIR."
                        .to_owned(),
                },
                Instant::now(),
            ));
            if !preflight
                .iter()
                .any(|p| matches!(p, PreflightIssue::VesuviteMissing { .. }))
            {
                preflight.push(PreflightIssue::VesuviteMissing { looked });
            }
        }
        let last_path_inputs = path_inputs(&state);

        let model = AppModel {
            screen,
            state,
            paths,
            env,
            inherited_vesuvite_env: inherited,
            preflight,
            title,
            gpu: Probe::Pending,
            cache: Probe::Pending,
            settings,
            settings_gen: 1,
            cache_probe_gen: 0,
            engine_selection_gen: 0,
            pending_settings_saves: 0,
            submitted_settings: None,
            pending_settings_reload: None,
            uncertain_reload_rebase: None,
            settings_disk_uncertain: false,
            pending_launch: None,
            pending_prewarm_completion: None,
            prewarm: PrewarmJob::Idle,
            prewarm_log: Default::default(),
            game: GameState::Idle,
            start_refusal: None,
            report: ReportJob::Idle,
            redaction_preview: Vec::new(),
            profiler: Default::default(),
            banners: Vec::new(),
            toasts,
            resolved_cli: None,
            dismissed: Vec::new(),
        };
        let local = UiLocal {
            typed_folder,
            ..UiLocal::default()
        };

        let settings_worker = SettingsWorker::spawn(Arc::clone(&sink));
        let state_worker = StateWorker::spawn(internal_tx.clone());
        let mut app = Self {
            model,
            local,
            rx,
            prewarm_lines,
            sink,
            ctx: cc.egui_ctx.clone(),
            prepare: None,
            prepare_identity: None,
            last_attempt_checkpoint: None,
            last_attempt_checkpoint_at: None,
            busy_reprobe_at: None,
            prewarm_lease: None,
            game: None,
            state_dir,
            internal_rx,
            internal_tx,
            cache_probe_in_flight: Arc::new(AtomicBool::new(false)),
            cache_probe_pending: Arc::new(Mutex::new(None)),
            settings_worker,
            settings_flush_timeout: SETTINGS_FLUSH_TIMEOUT,
            state_worker,
            current_exe,
            base_cfg,
            last_path_inputs,
            frame_stats_since: Instant::now(),
            frames_since_log: 0,
        };
        app.execute_effects(vec![
            Effect::ProbeGpu,
            Effect::LoadSettings,
            Effect::Recompute,
        ]);
        app
    }

    fn effective_state_dir(&self) -> PathBuf {
        self.state_dir
            .clone()
            .unwrap_or_else(|| std::env::temp_dir().join("vesuvite"))
    }

    fn children_active(&self) -> bool {
        self.prepare.is_some() || self.game.is_some() || jobs_running(&self.model)
    }

    fn refresh_paths_if_needed(&mut self) {
        let current = path_inputs(&self.model.state);
        if current == self.last_path_inputs {
            return;
        }
        let prev_vesuvite = self.model.paths.vesuvite_exe.clone();
        let env_lookup = |k: &str| std::env::var_os(k);
        let (_, looked) =
            cli::find_vesuvite(&self.current_exe, self.model.state.vesuvite_override.as_deref());
        self.model.paths = cli::resolve_paths(
            &self.model.state,
            &self.base_cfg,
            &env_lookup,
            &self.current_exe,
        );
        let base_env = cli::env_profile(&self.model.paths, &self.model.inherited_vesuvite_env);
        self.model.env = cli::env_with_settings_pipelines(
            &base_env,
            self.model.title.as_ref(),
            self.model.settings.ready(),
        );
        let detected_flavor = if self.model.paths.vesuvite_exe == prev_vesuvite {
            self.model
                .cache
                .ready()
                .filter(|c| c.engine_selection_gen == self.model.engine_selection_gen)
                .and_then(|c| c.engine.vesuvite.as_ref())
                .map_or(ShaderReplaceFlavor::Unknown, |l| l.shader_replace_flavor)
        } else {
            ShaderReplaceFlavor::Unknown
        };
        self.model.preflight = cli::preflight_with_flavor(
            &self.model.paths,
            &self.model.env,
            &looked,
            detected_flavor,
        );
        self.last_path_inputs = current;
    }

    fn spawn_cache_probe(&mut self, check_locks: bool) {
        let (pipelines_dir, pipelines_from) = cli::pipelines_dir(
            &self.model.env,
            self.model.title.as_ref(),
            self.model.settings.ready(),
            &self.model.paths.cache_dir,
        );
        let engine_seed = self
            .model
            .state
            .prewarm_stamp
            .as_ref()
            .and_then(|s| s.engine.clone())
            .or_else(|| {
                self.model
                    .state
                    .prewarm_attempt
                    .as_ref()
                    .and_then(|a| a.engine.clone())
            })
            .or_else(|| {
                self.model
                    .cache
                    .ready()
                    .filter(|c| c.engine_selection_gen == self.model.engine_selection_gen)
                    .map(|c| c.engine.clone())
            });
        let input = CacheProbeInput {
            pipelines_dir,
            shaders_dir: self.model.paths.cache_dir.join("shaders"),
            pipelines_from,
            gpu_uuid_hex: self
                .model
                .gpu
                .ready()
                .map(|g| g.chosen.pipeline_cache_uuid_hex.clone()),
            env_fingerprint: self.model.env.fingerprint(),
            stamp: self.model.state.prewarm_stamp.clone(),
            attempt: self.model.state.prewarm_attempt.clone(),
            check_locks: check_locks && !self.children_active(),
            engine: Some(EngineProbe {
                vesuvite_exe: self.model.paths.vesuvite_exe.as_deref().map(cli::absolutize),
                shader_replace: cli::shader_replace_probe_source(&self.model.env),
                seed: engine_seed,
            }),
            engine_selection_gen: self.model.engine_selection_gen,
        };
        self.model.cache_probe_gen = self.model.cache_probe_gen.saturating_add(1);
        let probe_gen = self.model.cache_probe_gen;
        *self
            .cache_probe_pending
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some((probe_gen, input));

        if self
            .cache_probe_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let in_flight = Arc::clone(&self.cache_probe_in_flight);
            let pending = Arc::clone(&self.cache_probe_pending);
            let sink = Arc::clone(&self.sink);
            let _ = thread::Builder::new()
                .name("vesuvite-cache".to_owned())
                .spawn(move || {
                    loop {
                        let next = pending.lock().unwrap_or_else(|e| e.into_inner()).take();
                        let Some((gen_id, req)) = next else {
                            in_flight.store(false, Ordering::Release);
                            let has_more =
                                pending.lock().unwrap_or_else(|e| e.into_inner()).is_some();
                            if has_more
                                && in_flight
                                    .compare_exchange(
                                        false,
                                        true,
                                        Ordering::AcqRel,
                                        Ordering::Acquire,
                                    )
                                    .is_ok()
                            {
                                continue;
                            }
                            break;
                        };
                        let mut report = cache_probe::probe(&req);
                        report.probe_gen = gen_id;
                        sink.send(Event::Cache(report));
                    }
                });
        }
    }

    fn execute_effects(&mut self, effects: Vec<Effect>) {
        for effect in effects {
            self.execute_effect(effect);
        }
    }

    fn execute_effect(&mut self, effect: Effect) {
        match effect {
            Effect::ProbeGpu => {
                let filter = self
                    .model
                    .env
                    .get("VSV_VK_DEVICE")
                    .map(|v| v.to_string_lossy().into_owned());
                let sink = Arc::clone(&self.sink);
                let _ = thread::Builder::new()
                    .name("vesuvite-gpu".to_owned())
                    .spawn(move || {
                        let result = gpu_probe::probe(filter.as_deref()).map_err(|e| e.to_string());
                        sink.send(Event::Gpu(result));
                    });
            }
            Effect::ProbeCache { check_locks } => {
                self.spawn_cache_probe(check_locks);
            }
            Effect::LoadSettings => {
                let Some(title) = self.model.title.as_ref() else {
                    self.model.settings = Probe::Ready(PlayerSettings::default());
                    recompute(&mut self.model);
                    return;
                };
                let generation = self.model.settings_gen;
                let title_id = title.title_id();
                let settings_ini = title.settings_ini(&self.model.paths.data_dir);
                let menu_style_ini = title.menu_style_ini(&self.model.paths.data_dir);
                if !self.settings_worker.enqueue(SettingsJob::Load {
                    generation,
                    title_id,
                    settings_ini,
                    menu_style_ini,
                }) {
                    self.sink.send(Event::SettingsLoaded {
                        generation,
                        title_id,
                        result: Err("settings worker is unavailable".to_owned()),
                    });
                }
            }
            Effect::SaveSettings(draft) => {
                let ini_changed = draft.loaded != draft.draft;
                let launch_changed = draft.launch_loaded != draft.launch_draft;
                let Some(title) = self.model.title.as_ref() else {
                    self.model.pending_settings_saves =
                        self.model.pending_settings_saves.saturating_sub(1);
                    if launch_changed {
                        push_toast(&mut self.model, Tone::Warm, "Settings saved.");
                    }
                    return;
                };
                let generation = self.model.settings_gen;
                let title_id = title.title_id();
                let settings_ini = title.settings_ini(&self.model.paths.data_dir);
                let menu_style_ini = title.menu_style_ini(&self.model.paths.data_dir);
                if !self.settings_worker.enqueue(SettingsJob::Save {
                    generation,
                    title_id,
                    settings_ini,
                    menu_style_ini,
                    loaded: Box::new(draft.loaded),
                    draft: Box::new(draft.draft),
                    ini_changed,
                    launch_changed,
                }) {
                    self.sink.send(Event::SettingsSaved {
                        generation,
                        title_id,
                        result: Err("settings worker is unavailable".to_owned()),
                        ini_changed,
                        launch_changed,
                    });
                }
            }
            Effect::SaveState => {
                let Some(dir) = self.state_dir.clone() else {
                    return;
                };
                self.state_worker.enqueue(StateJob::Save {
                    dir,
                    state: Box::new(self.model.state.clone()),
                });
            }
            Effect::ScheduleBusyReprobe => {
                self.busy_reprobe_at = Some(Instant::now() + BUSY_REPROBE_INTERVAL);
                self.ctx.request_repaint_after(BUSY_REPROBE_INTERVAL);
            }
            Effect::CommitPrewarmCompletion(commit) => {
                let commit = *commit;
                if let Some(dir) = self.state_dir.clone() {
                    let mut next_state = self.model.state.clone();
                    next_state.prewarm_stamp = Some(commit.stamp.clone());
                    next_state.prewarm_attempt = None;
                    bump_prewarm_seq(&mut next_state);
                    match self.state_worker.save_sync(
                        dir,
                        next_state,
                        commit.expected_seq,
                        commit.expected_run_id,
                        SETTINGS_FLUSH_TIMEOUT,
                    ) {
                        Ok(()) => {
                            let follow = finalize_prewarm_completion(&mut self.model, commit);
                            self.execute_effects(follow);
                        }
                        Err(SaveSyncError::Conflict {
                            disk_seq,
                            disk_run_id,
                            disk_stamp,
                            disk_attempt,
                        }) => {
                            self.model.state.prewarm_seq = disk_seq;
                            self.model.state.prewarm_run_id = disk_run_id;
                            self.model.state.prewarm_stamp = disk_stamp;
                            self.model.state.prewarm_attempt = disk_attempt;
                            sanitize_loaded_launcher_state(&mut self.model.state);
                            self.model.prewarm = PrewarmJob::Idle;
                            recompute(&mut self.model);
                            self.execute_effect(Effect::ProbeCache {
                                check_locks: commit.check_locks,
                            });
                        }
                        Err(SaveSyncError::Other(msg)) => {
                            self.model.prewarm = PrewarmJob::Failed {
                                error: format!("could not save shader setup completion: {msg}"),
                                summary: Some(commit.summary),
                                exit: None,
                            };
                            recompute(&mut self.model);
                        }
                    }
                } else {
                    let follow = finalize_prewarm_completion(&mut self.model, commit);
                    self.execute_effects(follow);
                }
            }
            Effect::SpawnPrepare => {
                if self.prepare.is_some() || self.game.is_some() {
                    return;
                }
                if !self.settings_worker.flush(self.settings_flush_timeout) {
                    tracing::warn!("timed out waiting for pending settings before shader setup");
                    self.sink.send(Event::LaunchAborted {
                        for_prewarm: true,
                        reason: "Could not finish saving settings before launch.".to_owned(),
                    });
                    return;
                }
                let Some(title) = self.model.title.as_ref() else {
                    return;
                };
                let inherited_rust_log = self
                    .model
                    .inherited_vesuvite_env
                    .iter()
                    .find(|(k, _)| k == "RUST_LOG")
                    .map(|(_, v)| v.as_os_str());
                let Some(spec) = cli::prepare_command_with_rust_log(
                    &self.model.paths,
                    &self.model.env,
                    title,
                    &self.model.state.launch,
                    inherited_rust_log,
                ) else {
                    return;
                };
                let lease = if let Some(dir) = self.state_dir.as_deref() {
                    match launcher_state::try_acquire_prewarm_lease(dir) {
                        Ok(Some(lease)) => Some(lease),
                        Ok(None) => {
                            self.model.prewarm = PrewarmJob::Failed {
                                error: "shader setup is already running in another launcher"
                                    .to_owned(),
                                summary: None,
                                exit: None,
                            };
                            recompute(&mut self.model);
                            return;
                        }
                        Err(err) => {
                            self.model.prewarm = PrewarmJob::Failed {
                                error: format!(
                                    "could not lock shader setup state before launch: {err}"
                                ),
                                summary: None,
                                exit: None,
                            };
                            recompute(&mut self.model);
                            return;
                        }
                    }
                } else {
                    None
                };
                let state_dir = self.effective_state_dir();
                let log_file = runner::log_file_for(
                    &self.model.paths,
                    &state_dir,
                    JobKind::Prepare,
                    now_unix(),
                );
                let identity =
                    PrewarmJobIdentity::capture(&self.model, title, &spec.env, &spec.program);
                let prev_stamp = self.model.state.prewarm_stamp.clone();
                let prev_attempt = self.model.state.prewarm_attempt.clone();
                let prev_seq = self.model.state.prewarm_seq;
                let prev_run_id = self.model.state.prewarm_run_id;
                let mut durable_attempt = new_prewarm_attempt(&self.model);
                identity.apply_to_attempt(&mut durable_attempt);
                clear_matching_stamp(&mut self.model.state, &durable_attempt.pipelines_dir);
                self.model.state.prewarm_attempt = Some(durable_attempt);
                self.model.state.prewarm_run_id = launcher_state::fresh_prewarm_run_id();
                bump_prewarm_seq(&mut self.model.state);
                let committed_seq = self.model.state.prewarm_seq;
                let committed_run_id = self.model.state.prewarm_run_id;
                if let Some(dir) = self.state_dir.clone()
                    && let Err(err) = self.state_worker.save_sync(
                        dir,
                        self.model.state.clone(),
                        prev_seq,
                        prev_run_id,
                        SETTINGS_FLUSH_TIMEOUT,
                    )
                {
                    match err {
                        SaveSyncError::Conflict {
                            disk_seq,
                            disk_run_id,
                            disk_stamp,
                            disk_attempt,
                        } => {
                            self.model.state.prewarm_seq = disk_seq;
                            self.model.state.prewarm_run_id = disk_run_id;
                            self.model.state.prewarm_stamp = disk_stamp;
                            self.model.state.prewarm_attempt = disk_attempt;
                            sanitize_loaded_launcher_state(&mut self.model.state);
                            recompute(&mut self.model);
                            self.execute_effect(Effect::ProbeCache {
                                check_locks: !self.model.game_running(),
                            });
                            self.model.prewarm = PrewarmJob::Failed {
                                error: "shader setup state was updated by another launcher \u{2014} state refreshed, click Try Again to retry".to_owned(),
                                summary: None,
                                exit: None,
                            };
                        }
                        SaveSyncError::Other(msg) => {
                            self.model.state.prewarm_stamp = prev_stamp;
                            self.model.state.prewarm_attempt = prev_attempt;
                            self.model.state.prewarm_seq = prev_seq;
                            self.model.state.prewarm_run_id = prev_run_id;
                            self.model.prewarm = PrewarmJob::Failed {
                                error: format!(
                                    "could not save shader setup state before launch: {msg}"
                                ),
                                summary: None,
                                exit: None,
                            };
                        }
                    }
                    return;
                }
                match runner::spawn(
                    JobKind::Prepare,
                    &spec,
                    Some(log_file),
                    None,
                    Arc::clone(&self.sink),
                ) {
                    Ok(handle) => {
                        self.prewarm_lease = lease;
                        self.prepare_identity = Some(identity);
                        self.prepare = Some(handle);
                    }
                    Err(err) => {
                        let mut rollback_state = self.model.state.clone();
                        rollback_state.prewarm_stamp = prev_stamp;
                        rollback_state.prewarm_attempt = prev_attempt;
                        rollback_state.prewarm_seq = committed_seq.saturating_add(1);
                        rollback_state.prewarm_run_id = launcher_state::fresh_prewarm_run_id();
                        if let Some(dir) = self.state_dir.clone() {
                            match self.state_worker.save_sync(
                                dir,
                                rollback_state.clone(),
                                committed_seq,
                                committed_run_id,
                                SETTINGS_FLUSH_TIMEOUT,
                            ) {
                                Ok(()) => {
                                    self.model.state = rollback_state;
                                }
                                Err(SaveSyncError::Conflict {
                                    disk_seq,
                                    disk_run_id,
                                    disk_stamp,
                                    disk_attempt,
                                }) => {
                                    self.model.state.prewarm_seq = disk_seq;
                                    self.model.state.prewarm_run_id = disk_run_id;
                                    self.model.state.prewarm_stamp = disk_stamp;
                                    self.model.state.prewarm_attempt = disk_attempt;
                                    sanitize_loaded_launcher_state(&mut self.model.state);
                                }
                                Err(SaveSyncError::Other(_)) => {}
                            }
                        } else {
                            self.model.state = rollback_state;
                        }
                        drop(lease);
                        self.model.prewarm = PrewarmJob::Failed {
                            error: format!("could not start shader setup: {err}"),
                            summary: None,
                            exit: None,
                        };
                        recompute(&mut self.model);
                    }
                }
            }
            Effect::SpawnGame { record } => {
                if self.game.is_some() || self.prepare.is_some() {
                    return;
                }
                if !self.settings_worker.flush(self.settings_flush_timeout) {
                    tracing::warn!("timed out waiting for pending settings before game launch");
                    self.sink.send(Event::LaunchAborted {
                        for_prewarm: false,
                        reason: "Could not finish saving settings before launch.".to_owned(),
                    });
                    return;
                }
                let unix = now_unix();
                let Some((spec, veprof)) = game_command(&self.model, record, unix) else {
                    return;
                };
                let state_dir = self.effective_state_dir();
                let log_file =
                    runner::log_file_for(&self.model.paths, &state_dir, JobKind::Game, unix);
                match runner::spawn(
                    JobKind::Game,
                    &spec,
                    Some(log_file),
                    veprof,
                    Arc::clone(&self.sink),
                ) {
                    Ok(handle) => {
                        self.game = Some(handle);
                    }
                    Err(err) => {
                        self.model.game = GameState::FailedToStart(err.to_string());
                    }
                }
            }
            Effect::Kill(kind) => match kind {
                JobKind::Prepare => {
                    if let Some(handle) = self.prepare.as_ref() {
                        let _ = handle.kill();
                    }
                }
                JobKind::Game => {
                    if let Some(handle) = self.game.as_ref() {
                        let _ = handle.kill();
                    }
                }
            },
            Effect::SetPrewarmLowPriority => {
                if let Some(handle) = self.prepare.as_ref()
                    && let Err(err) = handle.set_low_priority()
                {
                    tracing::warn!(%err, "failed to lower background prewarm priority");
                }
            }
            Effect::Pick(purpose) => {
                let initial_dir = match purpose {
                    PickPurpose::TitleFolder => self
                        .model
                        .title
                        .as_ref()
                        .map(|t| t.selected.clone())
                        .or_else(|| self.model.state.title_folder.clone()),
                    PickPurpose::CacheDir => Some(self.model.paths.cache_dir.clone()),
                    PickPurpose::Veprof | PickPurpose::BaselineVeprof => {
                        Some(veprof_pick_initial_dir(&self.model))
                    }
                };
                let sink = Arc::clone(&self.sink);
                let _ = thread::Builder::new()
                    .name("vesuvite-pick".to_owned())
                    .spawn(move || {
                        let picked = run_file_dialog(purpose, initial_dir.as_deref());
                        sink.send(Event::Picked(purpose, picked));
                    });
            }
            Effect::BuildBundle(options) => {
                let paths = self.model.paths.clone();
                let env = self.model.env.clone();
                let title = self.model.title.clone();
                let state_dir = self.effective_state_dir();
                let sink = Arc::clone(&self.sink);
                let _ = thread::Builder::new()
                    .name("vesuvite-bundle".to_owned())
                    .spawn(move || {
                        let req =
                            build_bundle_request(options, &paths, &env, title.as_ref(), &state_dir);
                        let outcome = report::build_bundle(req, &sink);
                        sink.send(Event::ReportDone(outcome));
                    });
            }
            Effect::PreviewRedaction => {
                let paths = self.model.paths.clone();
                let title = self.model.title.clone();
                let state_dir = self.effective_state_dir();
                let sink = Arc::clone(&self.sink);
                let _ = thread::Builder::new()
                    .name("vesuvite-redact".to_owned())
                    .spawn(move || {
                        let hits = collect_redaction_preview(&paths, title.as_ref(), &state_dir);
                        sink.send(Event::RedactionPreview(hits));
                    });
            }
            Effect::ScanCaptures { generation, dir } => {
                spawn_capture_scan(generation, dir, Arc::clone(&self.sink));
            }
            Effect::LoadProfile { file, baseline } => {
                spawn_profile_load(
                    self.model.paths.clone(),
                    file,
                    baseline,
                    Arc::clone(&self.sink),
                );
            }
            Effect::ExportPerfetto => {
                let Some(Probe::Ready(profile)) = &self.model.profiler.current else {
                    return;
                };
                let file = profile.file.clone();
                let paths = self.model.paths.clone();
                let sink = Arc::clone(&self.sink);
                let _ = thread::Builder::new()
                    .name("vesuvite-prof-export".to_owned())
                    .spawn(move || {
                        let result = veprof::export_perfetto(&paths, &file);
                        sink.send(Event::PerfettoExported(result));
                    });
            }
            Effect::OpenFolder(path) => {
                let _ = thread::Builder::new()
                    .name("vesuvite-open-folder".to_owned())
                    .spawn(move || {
                        if let Err(err) = runner::open_in_file_manager(&path) {
                            tracing::warn!(%err, path = %path.display(), "failed to open folder");
                        }
                    });
            }
            Effect::Copy(text) => {
                self.ctx.copy_text(text);
            }
            Effect::RemoveOldStores => {
                let Some(report) = self.model.cache.ready().cloned() else {
                    return;
                };
                let internal = self.internal_tx.clone();
                let _ = thread::Builder::new()
                    .name("vesuvite-clean-old".to_owned())
                    .spawn(move || {
                        let result =
                            cache_probe::remove_old_dirs(&report).map_err(|e| e.to_string());
                        internal.send(InternalEvent::OldStoresRemoved(result));
                    });
            }
            Effect::InspectTitle(path) => {
                let folder = title::inspect_folder(&path);
                let follow = apply_title(&mut self.model, &mut self.local, folder);
                self.execute_effects(follow);
            }
            Effect::Recompute => {
                self.refresh_paths_if_needed();
                recompute(&mut self.model);
            }
        }
    }

    fn drain_internal(&mut self) {
        let mut follow = Vec::new();
        while let Ok(ev) = self.internal_rx.try_recv() {
            match ev {
                InternalEvent::OldStoresRemoved(Ok(removed)) => {
                    let suffix = if removed == 1 { "" } else { "s" };
                    push_toast(
                        &mut self.model,
                        Tone::Warm,
                        format!("Removed {removed} stale shader folder{suffix}."),
                    );
                    follow.push(Effect::ProbeCache {
                        check_locks: !self.children_active(),
                    });
                }
                InternalEvent::OldStoresRemoved(Err(err)) => {
                    push_toast(
                        &mut self.model,
                        Tone::Error,
                        format!("Could not remove stale folders: {err}"),
                    );
                    follow.push(Effect::ProbeCache {
                        check_locks: !self.children_active(),
                    });
                }
                InternalEvent::StateSaveFailed(err) => {
                    tracing::warn!(%err, "failed to persist launcher state");
                }
            }
        }
        self.execute_effects(follow);
    }

    fn drain_prewarm_lines(&mut self) {
        let drained: Vec<LogLine> = {
            let mut q = self
                .prewarm_lines
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if q.is_empty() {
                return;
            }
            q.drain(..).collect()
        };
        for line in drained {
            let _ = apply(&mut self.model, &mut self.local, Event::PrewarmLine(line));
        }
    }

    fn backfill_prepare_identity(&mut self, event: &Event) {
        let Some(id) = self.prepare_identity.as_mut() else {
            return;
        };
        match event {
            Event::Gpu(Ok(report)) => {
                if id.pipeline_cache_uuid_hex.is_empty()
                    && !report.chosen.pipeline_cache_uuid_hex.is_empty()
                {
                    id.pipeline_cache_uuid_hex = report.chosen.pipeline_cache_uuid_hex.clone();
                }
                if id.driver_info.is_empty() {
                    let drv = if report.chosen.driver_info.is_empty() {
                        &report.chosen.driver_version
                    } else {
                        &report.chosen.driver_info
                    };
                    if !drv.is_empty() {
                        id.driver_info = drv.clone();
                    }
                }
            }
            Event::Cache(report) => {
                if report.engine_selection_gen != self.model.engine_selection_gen {
                    return;
                }
                if (id.pipelines_dir.as_os_str().is_empty()
                    || report.pipelines_dir == id.pipelines_dir)
                    && let Some(cat) = report.catalog
                {
                    if id.catalog_len == 0 && cat.len > 0 {
                        id.catalog_len = cat.len;
                    }
                    if id.catalog_modified_unix == 0 && cat.modified_unix > 0 {
                        id.catalog_modified_unix = cat.modified_unix;
                    }
                }
            }
            _ => {}
        }
    }

    fn apply_event_in_app(&mut self, event: Event) -> Vec<Effect> {
        let is_prewarm_started = matches!(event, Event::PrewarmStarted { .. });
        let is_prewarm_exited = matches!(event, Event::PrewarmExited { .. });
        if let Event::Cache(report) = &event
            && report.engine_selection_gen == self.model.engine_selection_gen
            && let Some(flavor) = report
                .engine
                .vesuvite
                .as_ref()
                .map(|l| l.shader_replace_flavor)
                .filter(|f| *f != ShaderReplaceFlavor::Unknown)
        {
            let (_, looked) =
                cli::find_vesuvite(&self.current_exe, self.model.state.vesuvite_override.as_deref());
            self.model.preflight =
                cli::preflight_with_flavor(&self.model.paths, &self.model.env, &looked, flavor);
        }
        self.backfill_prepare_identity(&event);
        match &event {
            Event::PrewarmStarted { .. } => {
                self.last_attempt_checkpoint = None;
                self.last_attempt_checkpoint_at = None;
            }
            Event::PrewarmExited { .. } => {
                self.prepare = None;
                self.last_attempt_checkpoint = None;
                self.last_attempt_checkpoint_at = None;
                self.drain_prewarm_lines();
            }
            Event::GameExited { .. } => self.game = None,
            _ => {}
        }
        let prev_stamp = is_prewarm_started
            .then(|| self.model.state.prewarm_stamp.clone())
            .flatten();
        let captured_id = if is_prewarm_exited {
            self.prepare_identity.take()
        } else {
            None
        };
        let effects = apply(&mut self.model, &mut self.local, event);
        if is_prewarm_started
            && let Some(id) = self.prepare_identity.as_ref()
            && let Some(attempt) = self.model.state.prewarm_attempt.as_mut()
        {
            id.apply_to_attempt(attempt);
            let target_dir = attempt.pipelines_dir.clone();
            self.model.state.prewarm_stamp = prev_stamp;
            clear_matching_stamp(&mut self.model.state, &target_dir);
            recompute(&mut self.model);
        }
        if let Some(id) = captured_id.as_ref() {
            if !id.driver_info.is_empty() {
                if matches!(self.model.prewarm, PrewarmJob::Finished { .. })
                    && let Some(stamp) = self.model.state.prewarm_stamp.as_mut()
                {
                    stamp.driver_info = id.driver_info.clone();
                } else if let Some(pending) = self.model.pending_prewarm_completion.as_mut() {
                    pending.driver_info = id.driver_info.clone();
                }
            }
            if let Some(pending) = self.model.pending_prewarm_completion.as_mut()
                && pending.engine.is_none()
            {
                pending.engine = Some(id.engine.clone());
            }
        }
        effects
    }

    fn shutdown(&mut self) {
        // Kill and reap only prepare-pipelines on exit so the v3 binary store lock is released; leave the game running.
        if let Some(handle) = self.prepare.take()
            && !handle.kill_and_wait(SHUTDOWN_REAP_TIMEOUT)
        {
            tracing::warn!("timed out waiting for prepare-pipelines to exit on shutdown");
        }
        let _ = self.settings_worker.flush(self.settings_flush_timeout);
        while let Ok(event) = self.rx.try_recv() {
            let _ = self.apply_event_in_app(event);
        }
        self.drain_prewarm_lines();
        if let Some(dir) = self.state_dir.clone() {
            self.state_worker.enqueue(StateJob::Save {
                dir,
                state: Box::new(self.model.state.clone()),
            });
            let _ = self.state_worker.flush(SETTINGS_FLUSH_TIMEOUT);
        }
        self.prewarm_lease = None;
    }
}

impl Drop for App {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        while let Ok(event) = self.rx.try_recv() {
            let effects = self.apply_event_in_app(event);
            self.execute_effects(effects);
        }
        if self.prepare.is_none() && self.model.pending_prewarm_completion.is_none() {
            self.prewarm_lease = None;
        }
        self.drain_prewarm_lines();
        self.drain_internal();

        self.model
            .toasts
            .retain(|(_, at)| at.elapsed() < TOAST_LIFETIME);

        if let PrewarmJob::Running {
            progress, started, ..
        } = &mut self.model.prewarm
        {
            progress.elapsed = started.elapsed();
        }

        if let Some(effect) = sync_visible_captures_scan(&self.model, &mut self.local) {
            self.execute_effect(effect);
        }

        let mut actions = Vec::new();
        ui::show(ctx, &self.model, &mut self.local, &mut actions);
        for action in actions {
            let effects = reduce(&mut self.model, &mut self.local, action);
            self.execute_effects(effects);
        }
        if let Some(effect) = sync_visible_captures_scan(&self.model, &mut self.local) {
            self.execute_effect(effect);
        }

        self.frames_since_log = self.frames_since_log.saturating_add(1);
        let stats_elapsed = self.frame_stats_since.elapsed();
        if stats_elapsed >= FRAME_STATS_INTERVAL {
            let secs = stats_elapsed.as_secs_f64();
            let fps = f64::from(self.frames_since_log) / secs.max(f64::EPSILON);
            tracing::debug!(
                frames = self.frames_since_log,
                elapsed_s = format_args!("{secs:.2}"),
                fps = format_args!("{fps:.2}"),
                "launcher frame rate"
            );
            self.frame_stats_since = Instant::now();
            self.frames_since_log = 0;
        }

        let now_after = Instant::now();
        if self.model.prewarm_running()
            && should_checkpoint_attempt(
                self.model.state.prewarm_attempt.as_ref(),
                self.last_attempt_checkpoint,
                self.last_attempt_checkpoint_at,
                now_after,
            )
            && let Some(attempt) = self.model.state.prewarm_attempt.as_ref()
        {
            self.last_attempt_checkpoint = Some((attempt.done, attempt.total, attempt.scope));
            self.last_attempt_checkpoint_at = Some(now_after);
            bump_prewarm_seq(&mut self.model.state);
            self.execute_effect(Effect::SaveState);
        }
        if self.model.pending_prewarm_completion.is_none() {
            self.busy_reprobe_at = None;
        } else if self.busy_reprobe_at.is_some_and(|at| now_after >= at) {
            self.busy_reprobe_at = None;
            if !self.model.game_running() {
                self.execute_effect(Effect::ProbeCache { check_locks: true });
            }
        }
        if self.local.stop_armed_until.is_some_and(|u| now_after >= u) {
            self.local.stop_armed_until = None;
        }
        let stop_armed_remaining = self
            .local
            .stop_armed_until
            .and_then(|u| u.checked_duration_since(now_after));
        let checkpoint_remaining = self
            .model
            .prewarm_running()
            .then(|| {
                attempt_checkpoint_remaining(
                    self.model.state.prewarm_attempt.as_ref(),
                    self.last_attempt_checkpoint,
                    self.last_attempt_checkpoint_at,
                    now_after,
                )
            })
            .flatten();
        let busy_reprobe_remaining = self
            .busy_reprobe_at
            .map(|at| at.saturating_duration_since(now_after));
        let timer_remaining = match (checkpoint_remaining, busy_reprobe_remaining) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let (focused, minimized) = ctx.input(|i| (i.focused, i.viewport().minimized == Some(true)));
        let inputs = RepaintInputs {
            animating: self.model.prewarm_running() && self.model.screen == Screen::Shaders,
            game_running: self.model.game_running(),
            toasts: !self.model.toasts.is_empty(),
            focused,
            minimized,
            stop_armed_remaining,
            checkpoint_remaining: timer_remaining,
        };
        if let Some(delay) = repaint::cadence(&inputs) {
            ctx.request_repaint_after(delay);
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.shutdown();
    }
}

fn run_file_dialog(purpose: PickPurpose, initial_dir: Option<&Path>) -> Option<PathBuf> {
    let mut dialog = rfd::FileDialog::new();
    if let Some(dir) = initial_dir.filter(|d| d.is_dir()) {
        dialog = dialog.set_directory(dir);
    }
    match purpose {
        PickPurpose::TitleFolder => dialog
            .set_title("Select Local Scarlett Folder")
            .pick_folder(),
        PickPurpose::CacheDir => dialog.set_title("Select Shader Cache Folder").pick_folder(),
        PickPurpose::Veprof => dialog
            .set_title("Select .veprof Recording")
            .add_filter("Vesuvite profile", &["veprof"])
            .pick_file(),
        PickPurpose::BaselineVeprof => dialog
            .set_title("Select Baseline .veprof Recording")
            .add_filter("Vesuvite profile", &["veprof"])
            .pick_file(),
    }
}

fn newest_logs(dir: &Path, limit: usize) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found: Vec<(SystemTime, PathBuf)> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let is_log = path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("log"));
            let meta = entry.metadata().ok()?;
            let modified = meta.modified().unwrap_or(UNIX_EPOCH);
            (is_log && meta.is_file()).then_some((modified, path))
        })
        .collect();
    found.sort_by(|a, b| b.cmp(a));
    found.into_iter().take(limit).map(|(_, p)| p).collect()
}

fn build_bundle_request(
    options: ReportOptions,
    paths: &crate::model::VesuvitePaths,
    env: &crate::model::EnvProfile,
    title: Option<&TitleFolder>,
    state_dir: &Path,
) -> BundleRequest {
    let zip_logs = cli::zip_logs_command(paths, env);
    let mut extra_files = Vec::new();

    if let Some(title) = title {
        let tid = format!("{:08X}", title.title_id());
        let menu_ini = title.menu_style_ini(&paths.data_dir);
        if menu_ini.is_file() {
            extra_files.push((
                format!("{tid}/menu_style.ini"),
                menu_ini,
                EntryCategory::Settings,
            ));
        }
        if paths.vesuvite_root.is_none() {
            let settings_ini = title.settings_ini(&paths.data_dir);
            if settings_ini.is_file() {
                extra_files.push((
                    format!("{tid}/settings.ini"),
                    settings_ini,
                    EntryCategory::Settings,
                ));
            }
        }
    }

    let launcher_log = launcher_state::log_file(state_dir);
    if launcher_log.is_file() {
        extra_files.push((
            "logs/vesuvite-launcher.log".to_owned(),
            launcher_log,
            EntryCategory::Logs,
        ));
    }

    if paths.vesuvite_root.is_none() {
        for log_path in newest_logs(&state_dir.join("logs"), MAX_FALLBACK_LOGS) {
            if let Some(name) = log_path.file_name().and_then(|n| n.to_str()) {
                extra_files.push((format!("logs/{name}"), log_path, EntryCategory::Logs));
            }
        }
    }

    let prof_summary_json = if options.include_prof_summary {
        options.include_veprof.as_deref().and_then(|file| {
            let args = veprof::summary_args(file, None);
            let spec = cli::prof_command(paths, &args)?;
            let cap = runner::run_capture(&spec, PROF_SUMMARY_TIMEOUT).ok()?;
            cap.exit.success.then_some(cap.stdout)
        })
    } else {
        None
    };

    let fallback_out_dir = paths.logs_dir().unwrap_or_else(|| state_dir.join("logs"));
    let redactor = Redactor::of_this_process();

    let active_title_id = title.map(|t| format!("{:08X}", t.title_id()));

    BundleRequest {
        options,
        zip_logs,
        active_title_id,
        extra_files,
        prof_summary_json,
        fallback_out_dir,
        redactor,
    }
}

fn collect_redaction_preview(
    paths: &crate::model::VesuvitePaths,
    title: Option<&TitleFolder>,
    state_dir: &Path,
) -> Vec<crate::model::RedactionHit> {
    let redactor = Redactor::of_this_process();
    let mut candidates: Vec<(String, PathBuf)> = Vec::new();

    if let Some(logs_dir) = paths.logs_dir() {
        for path in newest_logs(&logs_dir, MAX_FALLBACK_LOGS) {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                candidates.push((format!("logs/{name}"), path));
            }
        }
    }
    let launcher_log = launcher_state::log_file(state_dir);
    if launcher_log.is_file() {
        candidates.push(("logs/vesuvite-launcher.log".to_owned(), launcher_log));
    }
    for path in newest_logs(&state_dir.join("logs"), MAX_FALLBACK_LOGS) {
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            candidates.push((format!("logs/{name}"), path));
        }
    }
    if let Some(title) = title {
        let tid = format!("{:08X}", title.title_id());
        let settings_ini = title.settings_ini(&paths.data_dir);
        if settings_ini.is_file() {
            candidates.push((format!("{tid}/settings.ini"), settings_ini));
        }
        let menu_ini = title.menu_style_ini(&paths.data_dir);
        if menu_ini.is_file() {
            candidates.push((format!("{tid}/menu_style.ini"), menu_ini));
        }
    }

    let mut out = Vec::new();
    for (entry, path) in candidates {
        if out.len() >= MAX_PREVIEW_HITS {
            break;
        }
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        let text = report::decode_text(&bytes);
        let remaining = MAX_PREVIEW_HITS - out.len();
        out.extend(redactor.hits(&entry, &text, remaining));
    }
    out
}

#[cfg(test)]
#[path = "app_refusal_tests.rs"]
mod refusal_tests;

#[cfg(test)]
#[path = "app_wait_tests.rs"]
mod wait_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        BundleOutcome, BundleSource, CacheModeCaps, CacheReport, DriverCacheFile, DriverCacheKind,
        ExitInfo, FileFacts, FrameGroupStats, HudMode, LoadedProfile, LogLine, LogStream,
        PLAYER_BANLIST, PhaseCounts, PhaseProgress, PrewarmPhase, PrewarmSummary, RedactionHit,
        SettingsTab, SetupReason, SummaryReport, TitleManifest, TopShadersReport,
    };
    use crate::ui::fixtures::{Harness, model_fixture, model_with_readiness};
    use crate::ui::render_for_test;
    use std::ffi::OsString;

    fn sample_summary(pipelines_dir: PathBuf, failed: u64) -> PrewarmSummary {
        PrewarmSummary {
            compute: PhaseCounts {
                total: 10,
                compiled: 10,
                persisted: 10,
                aliased: 0,
                skipped: 0,
            },
            failed,
            pipelines_dir,
            provenance: "default".to_owned(),
            ms: Some(1234),
            ..PrewarmSummary::default()
        }
    }

    fn sample_profile(path: &str, fps: f64) -> LoadedProfile {
        let mut summary = SummaryReport::default();
        summary.header.finished = true;
        summary.steady_tail = FrameGroupStats {
            fps,
            frame_ms_p50: 1000.0 / fps,
            frame_ms_p95: 14.0,
            frame_ms_p99: 16.0,
            frame_ms_max: 22.0,
            ..FrameGroupStats::default()
        };
        LoadedProfile {
            file: PathBuf::from(path),
            summary,
            top: TopShadersReport::default(),
        }
    }

    #[test]
    fn prewarm_exit_success_writes_stamp_and_marks_ready_after_probe() {
        let mut model = model_with_readiness(CacheReadiness::NeedsSetup {
            reason: SetupReason::NeverPrepared,
        });
        let mut local = UiLocal::default();
        recompute(&mut model);
        let expected_fp = model.env.fingerprint();
        let pipelines_dir = model.paths.cache_dir.join("pipelines");

        let store_dir = model.cache.ready().unwrap().stores[0].path.clone();
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 42 });
        assert!(model.prewarm_running());
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(store_dir);
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));

        let effects = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: ExitInfo {
                    code: Some(0),
                    success: true,
                    killed_by_launcher: false,
                },
                summary: Some(sample_summary(pipelines_dir.clone(), 0)),
            },
        );
        assert!(effects.contains(&Effect::SaveState));
        assert!(effects.contains(&Effect::ProbeCache { check_locks: true }));
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(model.pending_prewarm_completion.is_some());

        let mut post_probe: CacheReport = model.cache.ready().cloned().unwrap();
        post_probe.probe_gen = model.cache_probe_gen;
        let probe_fx = apply(&mut model, &mut local, Event::Cache(post_probe));
        assert!(commit_effects(&mut model, &probe_fx));
        assert!(matches!(model.prewarm, PrewarmJob::Finished { .. }));

        let stamp = model.state.prewarm_stamp.clone().expect("stamp written");
        assert_eq!(
            stamp.pipeline_cache_uuid_hex,
            "0123456789abcdef0123456789abcdef"
        );
        assert_eq!(stamp.env_fingerprint, expected_fp);
        assert_eq!(stamp.pipelines_dir, pipelines_dir);
        assert!(stamp.finished_unix > 0);
        assert_eq!(stamp.scope, Some(effective_desired_scope(&model)));
        assert_eq!(model.state.prewarm_attempt, None);

        let mut probed: CacheReport = model.cache.ready().cloned().unwrap();
        let expected_drv = model
            .gpu
            .ready()
            .and_then(|g| cache_probe::expected_driver_suffixes(&g.chosen, &model.env));
        probed.readiness = cache_probe::classify_for_scope(
            &probed,
            Some(&stamp.pipeline_cache_uuid_hex),
            &model.env.fingerprint(),
            Some(&stamp),
            None,
            prefer_v3_mode(&model),
            expected_drv.as_deref(),
            Some(effective_desired_scope(&model)),
        );
        assert_eq!(probed.readiness, CacheReadiness::Ready);

        let _ = apply(&mut model, &mut local, Event::Cache(probed));
        assert_eq!(
            model.cache.ready().map(|c| &c.readiness),
            Some(&CacheReadiness::Ready)
        );
    }

    fn complete_prepare(
        model: &mut AppModel,
        local: &mut UiLocal,
        realized: Option<PipelineScope>,
    ) -> PrewarmStamp {
        recompute(model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let store_dir = model.cache.ready().unwrap().stores[0].path.clone();
        let _ = apply(model, local, Event::PrewarmStarted { pid: 42 });
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(store_dir);
        prog.v3_store_identity = Some(fixture_v3_identity());
        prog.realized_scope = realized;
        let _ = apply(model, local, Event::PrewarmProgress(prog));
        if let Some(scope) = realized {
            let attempt = model.state.prewarm_attempt.as_ref().expect("attempt");
            assert_eq!(
                attempt.scope,
                Some(scope),
                "realized scope reaches the attempt"
            );
        }
        let _ = apply(
            model,
            local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        let mut post_probe: CacheReport = model.cache.ready().cloned().unwrap();
        post_probe.probe_gen = model.cache_probe_gen;
        let probe_fx = apply(model, local, Event::Cache(post_probe));
        assert!(commit_effects(model, &probe_fx), "completion committed");
        model.state.prewarm_stamp.clone().expect("stamp written")
    }

    fn readiness_for_scope(model: &mut AppModel, scope: PipelineScope) -> CacheReadiness {
        model.state.launch.pipeline_scope = scope;
        recompute(model);
        cache_readiness(model)
    }

    fn never_prepared_model() -> AppModel {
        model_with_readiness(CacheReadiness::NeedsSetup {
            reason: SetupReason::NeverPrepared,
        })
    }

    #[test]
    fn bounded_prepare_persists_bounded_stamp_that_full_request_rejects() {
        let linux = PipelineScope::is_linux_or_wine_host();
        let mut model = never_prepared_model();
        let mut local = UiLocal::default();
        let stamp = complete_prepare(&mut model, &mut local, Some(PipelineScope::Bounded));
        assert_eq!(stamp.scope, Some(PipelineScope::Bounded));
        let env_changed = CacheReadiness::NeedsSetup {
            reason: SetupReason::EnvChanged,
        };
        for scope in [PipelineScope::Default, PipelineScope::Full] {
            assert_eq!(
                readiness_for_scope(&mut model, scope),
                env_changed,
                "{scope:?}"
            );
        }
        let bounded_want = if linux {
            CacheReadiness::Ready
        } else {
            env_changed.clone()
        };
        assert_eq!(
            readiness_for_scope(&mut model, PipelineScope::Bounded),
            bounded_want
        );
        assert_eq!(
            readiness_for_scope(&mut model, PipelineScope::Default),
            env_changed
        );
    }

    #[test]
    fn mid_run_switch_to_full_persists_bounded_stamp_without_ready_toast() {
        let mut model = never_prepared_model();
        let mut local = UiLocal::default();
        model.state.launch.pipeline_scope = PipelineScope::Bounded;
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let store_dir = model.cache.ready().unwrap().stores[0].path.clone();
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 99 });

        let mut progress = progress_with(4, 4);
        progress.v3_store_dir = Some(store_dir);
        progress.v3_store_identity = Some(fixture_v3_identity());
        progress.realized_scope = Some(PipelineScope::Bounded);
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(progress));

        model.state.launch.pipeline_scope = PipelineScope::Full;
        recompute(&mut model);

        let exit_fx = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        assert!(exit_fx.iter().any(|fx| matches!(fx, Effect::ProbeCache { .. })));

        let mut report = model.cache.ready().unwrap().clone();
        report.probe_gen = model.cache_probe_gen;
        let probe_fx = apply(&mut model, &mut local, Event::Cache(report));
        model.toasts.clear();
        assert!(
            commit_effects(&mut model, &probe_fx),
            "bounded prepare should still commit its stamp"
        );
        assert_eq!(
            model.state.prewarm_stamp.as_ref().and_then(|s| s.scope),
            Some(PipelineScope::Bounded)
        );
        assert_eq!(
            cache_readiness(&model),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EnvChanged,
            }
        );
        assert!(
            !model
                .toasts
                .iter()
                .any(|(t, _)| t.text.contains("Shaders ready")),
            "unexpected Shaders ready toast: {:?}",
            model.toasts
        );
        assert!(
            model
                .toasts
                .iter()
                .any(|(t, _)| t.tone == Tone::Info && t.text.contains("Bounded")),
            "expected info toast for bounded completion under Full scope: {:?}",
            model.toasts
        );
        for (toast, _) in &model.toasts {
            for banned in crate::model::PLAYER_BANLIST {
                assert!(
                    !toast.text.contains(banned),
                    "toast {:?} contains banned token {:?}",
                    toast.text,
                    banned
                );
            }
        }
    }

    #[test]
    fn full_prepare_stamp_satisfies_every_scope() {
        let mut model = never_prepared_model();
        let mut local = UiLocal::default();
        model.state.launch.pipeline_scope = PipelineScope::Bounded;
        let stamp = complete_prepare(&mut model, &mut local, Some(PipelineScope::Full));
        assert_eq!(stamp.scope, Some(PipelineScope::Full));
        for scope in PipelineScope::ALL {
            assert_eq!(
                readiness_for_scope(&mut model, scope),
                CacheReadiness::Ready,
                "{scope:?}"
            );
        }
    }

    #[test]
    fn legacy_engine_prepare_falls_back_to_requested_effective_scope() {
        for requested in PipelineScope::ALL {
            let mut model = never_prepared_model();
            let mut local = UiLocal::default();
            model.state.launch.pipeline_scope = requested;
            recompute(&mut model);
            let want = effective_desired_scope(&model);
            let stamp = complete_prepare(&mut model, &mut local, None);
            assert_eq!(stamp.scope, Some(want), "requested {requested:?}");
            assert_eq!(
                cache_readiness(&model),
                CacheReadiness::Ready,
                "{requested:?}"
            );
        }
    }

    #[test]
    fn legacy_attempt_without_scope_falls_back_to_requested_effective_scope() {
        let mut model = never_prepared_model();
        let mut local = UiLocal::default();
        model.state.launch.pipeline_scope = PipelineScope::Bounded;
        recompute(&mut model);
        let want = effective_desired_scope(&model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let store_dir = model.cache.ready().unwrap().stores[0].path.clone();
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 7 });
        model.state.prewarm_attempt.as_mut().expect("attempt").scope = None;
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(store_dir);
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        assert_eq!(
            model
                .pending_prewarm_completion
                .as_ref()
                .and_then(|p| p.scope),
            Some(want)
        );
    }

    #[test]
    fn job_identity_scope_tracks_launched_preload_env() {
        let mut model = model_fixture();
        recompute(&mut model);
        let linux = PipelineScope::is_linux_or_wine_host();
        let title = model.title.clone().expect("title");
        let program = PathBuf::from("/opt/vesuvite/bin/vesuvite");
        let cases = [
            (None, PipelineScope::Full),
            (Some("1"), PipelineScope::Full),
            (
                Some("0"),
                if linux {
                    PipelineScope::Bounded
                } else {
                    PipelineScope::Full
                },
            ),
        ];
        for (value, want) in cases {
            let mut env = model.env.clone();
            if let Some(v) = value {
                env.set("VSV_PRELOAD_PIPELINES", v, Provenance::Launcher);
            }
            let identity = PrewarmJobIdentity::capture(&model, &title, &env, &program);
            assert_eq!(identity.scope, want, "{value:?}");
            let mut attempt = PrewarmAttempt::default();
            identity.apply_to_attempt(&mut attempt);
            assert_eq!(attempt.scope, Some(want), "{value:?}");
        }
    }

    #[test]
    fn migrated_load_outcome_surfaces_info_toasts() {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-test-migration-toast-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            launcher_state::state_file(&dir),
            r#"{"version": 1, "launch": {"full_corpus_prewarm": true}}"#,
        )
        .unwrap();
        let (_, outcome) = launcher_state::load(&dir);
        let _ = fs::remove_dir_all(&dir);
        let launcher_state::LoadOutcome::Migrated { notices } = &outcome else {
            panic!("expected Migrated, got {outcome:?}");
        };
        assert!(!notices.is_empty());
        let toasts = toasts_for_load_outcome(&outcome);
        assert_eq!(toasts.len(), notices.len());
        for (toast, notice) in toasts.iter().zip(notices) {
            assert_eq!(toast.tone, Tone::Info);
            assert_eq!(&toast.text, notice);
        }
        assert!(toasts.iter().any(|t| t.text.contains("Full corpus")));

        let many = launcher_state::LoadOutcome::Migrated {
            notices: vec!["first".to_owned(), "second".to_owned()],
        };
        let texts: Vec<String> = toasts_for_load_outcome(&many)
            .into_iter()
            .map(|t| t.text)
            .collect();
        assert_eq!(texts, ["first", "second"]);

        let recovered = launcher_state::LoadOutcome::Recovered {
            backup: PathBuf::from("/state/launcher.json.corrupt-1"),
            error: "bad json".to_owned(),
        };
        let toasts = toasts_for_load_outcome(&recovered);
        assert_eq!(toasts.len(), 1);
        assert_eq!(toasts[0].tone, Tone::Warning);
        assert!(toasts[0].text.contains("launcher.json.corrupt-1"));

        for quiet in [
            launcher_state::LoadOutcome::Fresh,
            launcher_state::LoadOutcome::Loaded,
        ] {
            assert!(toasts_for_load_outcome(&quiet).is_empty());
        }
    }

    fn fixture_v3_identity() -> crate::model::StoreIdentity {
        crate::model::StoreIdentity {
            created_unix: 1_700_000_000,
            file_id: None,
        }
    }

    fn commit_effects(model: &mut AppModel, effects: &[Effect]) -> bool {
        let mut committed = false;
        for fx in effects {
            if let Effect::CommitPrewarmCompletion(commit) = fx {
                let _ = finalize_prewarm_completion(model, (**commit).clone());
                committed = true;
            }
        }
        committed
    }

    fn progress_with(done: u64, total: u64) -> PrewarmProgress {
        let mut progress = PrewarmProgress {
            scheduled: true,
            current: Some(PrewarmPhase::Frag),
            ..PrewarmProgress::default()
        };
        progress.phases[2] = PhaseProgress { done, total };
        progress
    }

    fn cache_readiness(model: &AppModel) -> CacheReadiness {
        model.cache.ready().expect("cache probed").readiness.clone()
    }

    fn exit_info(code: Option<i32>, success: bool, killed_by_launcher: bool) -> ExitInfo {
        ExitInfo {
            code,
            success,
            killed_by_launcher,
        }
    }

    #[test]
    fn prewarm_started_records_attempt_and_saves_state() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);

        let effects = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 1 });
        assert!(effects.contains(&Effect::SaveState));

        let attempt = model
            .state
            .prewarm_attempt
            .clone()
            .expect("attempt recorded");
        assert_eq!(
            attempt.pipelines_dir,
            model.paths.cache_dir.join("pipelines")
        );
        assert_eq!(
            attempt.pipeline_cache_uuid_hex,
            "0123456789abcdef0123456789abcdef"
        );
        assert_eq!(attempt.env_fingerprint, model.env.fingerprint());
        assert_eq!(
            (attempt.catalog_len, attempt.catalog_modified_unix),
            (65536, 1_700_000_050)
        );
        assert!(attempt.started_unix > 0);
        assert_eq!((attempt.done, attempt.total), (0, 0));
        assert_eq!(
            cache_readiness(&model),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::Incomplete { progress: None },
            }
        );
    }

    #[test]
    fn prewarm_progress_updates_attempt_in_memory_without_saving() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 1 });

        let effects = apply(
            &mut model,
            &mut local,
            Event::PrewarmProgress(progress_with(7, 40)),
        );
        assert!(effects.is_empty());
        let attempt = model.state.prewarm_attempt.as_ref().expect("attempt kept");
        assert_eq!((attempt.done, attempt.total), (7, 40));
    }

    #[test]
    fn cancel_mid_prewarm_keeps_attempt_and_reports_incomplete_progress() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 1 });
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmProgress(progress_with(15, 30)),
        );

        let effects = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(None, false, true),
                summary: None,
            },
        );
        assert!(effects.contains(&Effect::SaveState));
        let attempt = model.state.prewarm_attempt.as_ref().expect("attempt kept");
        assert_eq!((attempt.done, attempt.total), (15, 30));
        assert_eq!(model.state.prewarm_stamp, None);
        assert_eq!(
            cache_readiness(&model),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::Incomplete {
                    progress: Some((15, 30)),
                },
            }
        );
    }

    #[test]
    fn cancel_before_any_progress_keeps_zero_counts() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 1 });
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(None, false, true),
                summary: None,
            },
        );
        let attempt = model.state.prewarm_attempt.as_ref().expect("attempt kept");
        assert_eq!((attempt.done, attempt.total), (0, 0));
        assert_eq!(
            cache_readiness(&model),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::Incomplete { progress: None },
            }
        );
    }

    #[test]
    fn clean_success_clears_attempt_and_marks_ready() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let store_dir = model.cache.ready().unwrap().stores[0].path.clone();
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 1 });
        let mut prog = progress_with(30, 30);
        prog.v3_store_dir = Some(store_dir);
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));

        let effects = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        assert!(effects.contains(&Effect::ProbeCache { check_locks: true }));
        let mut post_probe = model.cache.ready().cloned().unwrap();
        post_probe.probe_gen = model.cache_probe_gen;
        let probe_fx = apply(&mut model, &mut local, Event::Cache(post_probe));
        assert!(commit_effects(&mut model, &probe_fx));
        assert_eq!(model.state.prewarm_attempt, None);
        let stamp = model.state.prewarm_stamp.as_ref().expect("stamp written");
        assert!(stamp.v3_store_identity.is_some());
        assert_eq!(cache_readiness(&model), CacheReadiness::Ready);
    }

    #[test]
    fn failed_exit_keeps_attempt_and_saves_state() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 1 });
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmProgress(progress_with(3, 9)),
        );
        let effects = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(1), false, false),
                summary: None,
            },
        );
        assert!(matches!(model.prewarm, PrewarmJob::Failed { .. }));
        assert!(effects.contains(&Effect::SaveState));
        let attempt = model.state.prewarm_attempt.as_ref().expect("attempt kept");
        assert_eq!((attempt.done, attempt.total), (3, 9));
        assert_eq!(model.state.prewarm_stamp, None);

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 2 });
        let effects = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 2)),
            },
        );
        assert!(matches!(model.prewarm, PrewarmJob::Failed { .. }));
        assert!(effects.contains(&Effect::SaveState));
        assert!(model.state.prewarm_attempt.is_some());
        assert_eq!(model.state.prewarm_stamp, None);
    }

    #[test]
    fn prewarm_line_flood_keeps_log_ring_bounded() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();

        for i in 0..100_000 {
            let _ = apply(
                &mut model,
                &mut local,
                Event::PrewarmLine(LogLine {
                    stream: LogStream::Stderr,
                    level: LogLevel::Info,
                    text: format!("line {i}"),
                }),
            );
        }
        assert_eq!(model.prewarm_log.len(), prewarm::MAX_LOG_RING);
        assert!(model.prewarm_log.capacity() <= 2 * prewarm::MAX_LOG_RING);
        assert_eq!(
            model.prewarm_log.back().map(|l| l.text.as_str()),
            Some("line 99999")
        );
    }

    #[test]
    fn user_cancel_becomes_paused_with_v3_flag() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 7 });
        let mut progress = PrewarmProgress {
            scheduled: true,
            current: Some(PrewarmPhase::Frag),
            v3_store_dir: Some(PathBuf::from("/var/tmp/store")),
            ..PrewarmProgress::default()
        };
        progress.phases[0] = PhaseProgress {
            done: 10,
            total: 10,
        };
        progress.phases[2] = PhaseProgress { done: 5, total: 20 };
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(progress));

        let cancel_fx = reduce(&mut model, &mut local, Action::CancelPrewarm);
        assert_eq!(cancel_fx, vec![Effect::Kill(JobKind::Prepare)]);

        let exit_fx = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: ExitInfo {
                    code: None,
                    success: false,
                    killed_by_launcher: true,
                },
                summary: None,
            },
        );
        assert!(exit_fx.contains(&Effect::ProbeCache { check_locks: true }));
        match &model.prewarm {
            PrewarmJob::Paused {
                v3_store, progress, ..
            } => {
                assert!(!*v3_store);
                assert_eq!(progress.done_total(), (15, 30));
            }
            other => panic!("expected Paused, got {other:?}"),
        }
        assert!(
            model
                .toasts
                .last()
                .is_some_and(|(t, _)| t.text == ui::prewarm::CANCEL_CHECKING_TOAST)
        );

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 10 });
        let zero_progress_v3 = PrewarmProgress {
            scheduled: true,
            current: Some(PrewarmPhase::Compute),
            v3_store_dir: Some(PathBuf::from("/var/tmp/unverified-v3")),
            ..PrewarmProgress::default()
        };
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(zero_progress_v3));
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: ExitInfo {
                    code: None,
                    success: false,
                    killed_by_launcher: true,
                },
                summary: None,
            },
        );
        assert!(
            model
                .toasts
                .last()
                .is_some_and(|(t, _)| t.text == ui::prewarm::CANCEL_CHECKING_TOAST)
        );

        let store_path = model.cache.ready().unwrap().stores[0].path.clone();
        let store_mtime = model.cache.ready().unwrap().stores[0].idx.unwrap().modified_unix;
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 9 });
        model.state.prewarm_attempt.as_mut().unwrap().started_unix = store_mtime;
        let mut confirmed_progress = PrewarmProgress {
            scheduled: true,
            current: Some(PrewarmPhase::Frag),
            v3_store_dir: Some(store_path),
            ..PrewarmProgress::default()
        };
        confirmed_progress.phases[0] = PhaseProgress {
            done: 10,
            total: 10,
        };
        confirmed_progress.phases[2] = PhaseProgress { done: 5, total: 20 };
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(confirmed_progress));
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: ExitInfo {
                    code: None,
                    success: false,
                    killed_by_launcher: true,
                },
                summary: None,
            },
        );
        assert!(matches!(
            model.prewarm,
            PrewarmJob::Paused { v3_store: true, .. }
        ));
        assert!(
            model
                .toasts
                .last()
                .is_some_and(|(t, _)| t.text == ui::prewarm::cancel_toast(true))
        );

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 8 });
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: ExitInfo {
                    code: None,
                    success: false,
                    killed_by_launcher: true,
                },
                summary: None,
            },
        );
        assert!(matches!(
            model.prewarm,
            PrewarmJob::Paused {
                v3_store: false,
                ..
            }
        ));
        assert!(
            model
                .toasts
                .last()
                .is_some_and(|(t, _)| t.text == ui::prewarm::cancel_toast(false))
        );
    }

    #[test]
    fn game_crash_adds_banner_but_user_stop_does_not() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();

        let _ = apply(
            &mut model,
            &mut local,
            Event::GameStarted {
                pid: 100,
                veprof: None,
            },
        );
        assert!(model.game_running());
        let _ = apply(
            &mut model,
            &mut local,
            Event::GameExited {
                exit: ExitInfo {
                    code: Some(139),
                    success: false,
                    killed_by_launcher: false,
                },
            },
        );
        assert!(model.banners.contains(&BannerKind::GameCrashed));

        let _ = apply(
            &mut model,
            &mut local,
            Event::GameStarted {
                pid: 101,
                veprof: None,
            },
        );
        assert!(!model.banners.contains(&BannerKind::GameCrashed));
        let stop_fx = reduce(&mut model, &mut local, Action::StopGame);
        assert_eq!(stop_fx, vec![Effect::Kill(JobKind::Game)]);
        let _ = apply(
            &mut model,
            &mut local,
            Event::GameExited {
                exit: ExitInfo {
                    code: None,
                    success: false,
                    killed_by_launcher: true,
                },
            },
        );
        assert!(!model.banners.contains(&BannerKind::GameCrashed));
    }

    #[test]
    fn play_routes_to_shaders_when_cold() {
        let mut model = model_with_readiness(CacheReadiness::NeedsSetup {
            reason: SetupReason::NeverPrepared,
        });
        let mut local = UiLocal::default();

        let fx = reduce(&mut model, &mut local, Action::Play);
        assert_eq!(model.screen, Screen::Shaders);
        assert_eq!(fx, vec![Effect::SpawnPrepare]);
        assert!(
            model
                .toasts
                .iter()
                .any(|(t, _)| { t.text == "Opening one-time shader setup before launch..." })
        );
    }

    #[test]
    fn start_prewarm_refused_while_game_running() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        let _ = apply(
            &mut model,
            &mut local,
            Event::GameStarted {
                pid: 55,
                veprof: None,
            },
        );

        let fx = reduce(&mut model, &mut local, Action::StartPrewarm);
        assert!(fx.is_empty());
        assert_eq!(model.screen, Screen::Home);
        assert!(!model.toasts.is_empty());
    }

    fn combined_save(model: &mut AppModel, local: &mut UiLocal) -> SettingsDraft {
        ui::settings::ensure_draft(model, local);
        let draft = local.settings_draft.as_mut().unwrap();
        draft.draft.console = Choice::Known(ConsoleProfile::SeriesS);
        draft.launch_draft.card_budget_mb = Some(8192);
        draft.draft_rev += 1;
        let draft = draft.clone();
        local.budget_text = "8192".to_owned();
        let before = model.state.launch.clone();
        let fx = reduce(model, local, Action::SaveSettings(draft.clone()));
        assert_eq!(fx, vec![Effect::SaveSettings(draft.clone())]);
        assert_eq!(local.settings_draft.as_ref(), Some(&draft));
        assert!(local.budget_text.is_empty());
        assert_eq!(model.state.launch, before);
        assert_eq!(model.settings.ready(), Some(&draft.loaded));
        assert_eq!(model.pending_settings_saves, 1);
        draft
    }

    fn finish_save(
        model: &mut AppModel,
        local: &mut UiLocal,
        result: Result<usize, String>,
    ) -> Vec<Effect> {
        let sub = model.submitted_settings.as_ref().unwrap();
        let event = Event::SettingsSaved {
            generation: sub.generation,
            title_id: model.title.as_ref().unwrap().title_id(),
            result,
            ini_changed: model.settings.ready() != Some(&sub.submitted_settings),
            launch_changed: sub.submitted_launch.is_some(),
        };
        apply(model, local, event)
    }

    fn finish_load(
        model: &mut AppModel,
        local: &mut UiLocal,
        result: Result<PlayerSettings, String>,
    ) -> Vec<Effect> {
        let event = Event::SettingsLoaded {
            generation: model.settings_gen,
            title_id: model.title.as_ref().unwrap().title_id(),
            result: result.map(Box::new),
        };
        apply(model, local, event)
    }

    #[test]
    fn save_settings_clears_draft_and_commits_launch_only_on_success() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        let submitted = combined_save(&mut model, &mut local);
        let fx = finish_save(&mut model, &mut local, Ok(1));
        assert!(local.settings_draft.is_none());
        assert_eq!(model.state.launch, submitted.launch_draft);
        assert!(fx.contains(&Effect::SaveState));
        assert!(fx.contains(&Effect::LoadSettings));
        let cli = model.resolved_cli.as_deref().unwrap_or("");
        assert!(cli.contains("--console series-s"), "{cli}");
        assert!(cli.contains("--card-budget 8192"), "{cli}");
    }

    #[test]
    fn dev_mode_toggle_persists() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        assert!(!model.dev());

        let fx_on = reduce(&mut model, &mut local, Action::SetDeveloperMode(true));
        assert!(model.dev());
        assert!(fx_on.contains(&Effect::SaveState));

        let fx_off = reduce(&mut model, &mut local, Action::SetDeveloperMode(false));
        assert!(!model.dev());
        assert!(fx_off.contains(&Effect::SaveState));
    }

    #[test]
    fn cache_probe_disables_lock_check_while_children_run() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();

        assert_eq!(
            reduce(&mut model, &mut local, Action::RefreshCache),
            vec![Effect::ProbeCache { check_locks: true }]
        );

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 10 });
        assert_eq!(
            reduce(&mut model, &mut local, Action::RefreshCache),
            vec![Effect::ProbeCache { check_locks: false }]
        );
        let gpu_report = model.gpu.ready().cloned().unwrap();
        let gpu_fx = apply(&mut model, &mut local, Event::Gpu(Ok(gpu_report)));
        assert!(gpu_fx.contains(&Effect::ProbeCache { check_locks: false }));

        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: ExitInfo {
                    code: Some(0),
                    success: true,
                    killed_by_launcher: false,
                },
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        let _ = apply(
            &mut model,
            &mut local,
            Event::GameStarted {
                pid: 20,
                veprof: None,
            },
        );
        assert_eq!(
            reduce(&mut model, &mut local, Action::RefreshCache),
            vec![Effect::ProbeCache { check_locks: false }]
        );
    }

    #[test]
    fn pick_none_keeps_previous_folder() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        let before = model.title.clone();
        let before_state = model.state.title_folder.clone();

        let fx = apply(
            &mut model,
            &mut local,
            Event::Picked(PickPurpose::TitleFolder, None),
        );
        assert!(fx.is_empty());
        assert_eq!(model.title, before);
        assert_eq!(model.state.title_folder, before_state);
    }

    #[test]
    fn full_lifecycle_onboarding_prewarm_play_and_console_cli() {
        let mut model = model_fixture();
        model.screen = Screen::Setup;
        model.title = None;
        model.state.title_folder = None;
        let mut local = UiLocal::default();

        let selected = PathBuf::from("/mnt/nvme/scarlett-title");
        let fx = reduce(
            &mut model,
            &mut local,
            Action::UseTypedFolder(selected.clone()),
        );
        assert_eq!(fx, vec![Effect::InspectTitle(selected.clone())]);

        let folder = TitleFolder {
            selected: selected.clone(),
            title_dir: selected.join("game"),
            exe: Some(selected.join("game").join("game_scarlett_master.exe")),
            manifest: Some(TitleManifest {
                title_id: 0xCAFE_1234,
                title_id_text: Some("CAFE1234".to_owned()),
                store_id: "9TESTSTORE00".to_owned(),
                display_name: Some("Local Scarlett Title".to_owned()),
                executable: Some("game_scarlett_master.exe".to_owned()),
                pls_mb: 64,
            }),
            verdict: FolderVerdict::Valid,
        };
        let title_fx = apply_title(&mut model, &mut local, folder);
        assert!(title_fx.contains(&Effect::SaveState));
        assert!(title_fx.contains(&Effect::LoadSettings));
        assert!(title_fx.contains(&Effect::ProbeCache { check_locks: true }));

        let load_gen = model.settings_gen;
        let _ = apply(
            &mut model,
            &mut local,
            Event::SettingsLoaded {
                generation: load_gen,
                title_id: 0xCAFE_1234,
                result: Ok(Box::new(PlayerSettings::default())),
            },
        );

        let cont_fx = reduce(&mut model, &mut local, Action::ContinueFromSetup);
        assert_eq!(model.screen, Screen::Home);
        assert!(cont_fx.contains(&Effect::SaveState));

        let mut cold_cache = model_fixture().cache.ready().cloned().unwrap();
        cold_cache.engine = readable_runtime(&mut model);
        cold_cache.readiness = CacheReadiness::NeedsSetup {
            reason: SetupReason::NeverPrepared,
        };
        cold_cache.catalog = Some(FileFacts {
            len: 8192,
            modified_unix: 1_700_000_200,
        });
        let _ = apply(&mut model, &mut local, Event::Cache(cold_cache));

        assert_eq!(
            reduce(&mut model, &mut local, Action::Play),
            vec![Effect::SpawnPrepare]
        );
        assert_eq!(model.screen, Screen::Shaders);

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 1 });
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmLine(LogLine {
                stream: LogStream::Stderr,
                level: LogLevel::Info,
                text: "preparing shaders".to_owned(),
            }),
        );
        assert_eq!(model.prewarm_log.len(), 1);

        assert_eq!(
            reduce(&mut model, &mut local, Action::PrewarmToBackground),
            vec![Effect::SetPrewarmLowPriority]
        );
        assert!(matches!(
            model.prewarm,
            PrewarmJob::Running {
                background: true,
                ..
            }
        ));

        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: ExitInfo {
                    code: None,
                    success: false,
                    killed_by_launcher: true,
                },
                summary: None,
            },
        );
        assert!(matches!(model.prewarm, PrewarmJob::Paused { .. }));

        assert_eq!(
            reduce(&mut model, &mut local, Action::ResumePrewarm),
            vec![Effect::SpawnPrepare]
        );
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 2 });
        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(model_fixture().cache.ready().unwrap().stores[0].path.clone());
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: ExitInfo {
                    code: Some(0),
                    success: true,
                    killed_by_launcher: false,
                },
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        let mut ready_cache = model.cache.ready().cloned().unwrap();
        ready_cache.probe_gen = model.cache_probe_gen;
        let fx = apply(&mut model, &mut local, Event::Cache(ready_cache));
        assert!(commit_effects(&mut model, &fx));
        assert!(matches!(model.prewarm, PrewarmJob::Finished { .. }));
        let _ = reduce(&mut model, &mut local, Action::Navigate(Screen::Home));

        for (profile, label) in [
            (ConsoleProfile::SeriesS, "--console series-s"),
            (ConsoleProfile::SeriesX, "--console series-x"),
        ] {
            let fx = reduce(&mut model, &mut local, Action::SetConsole(profile));
            assert!(matches!(fx.as_slice(), [Effect::SaveSettings(_)]));
            assert!(finish_save(&mut model, &mut local, Ok(1)).contains(&Effect::LoadSettings));
            let disk = model.settings.ready().unwrap().clone();
            finish_load(&mut model, &mut local, Ok(disk));
            let cli = model.resolved_cli.as_deref().unwrap();
            assert!(cli.contains(label), "{cli}");
        }

        let play_fx = reduce(&mut model, &mut local, Action::Play);
        assert_eq!(play_fx, vec![Effect::SpawnGame { record: false }]);
        let requested_veprof = PathBuf::from("/tmp/vesuvite-1700000000.veprof");
        let start_fx = apply(
            &mut model,
            &mut local,
            Event::GameStarted {
                pid: 99,
                veprof: Some(requested_veprof.clone()),
            },
        );
        assert!(start_fx.is_empty());
        assert!(model.game_running());
        assert!(matches!(
            &model.game,
            GameState::Running { pid: 99, veprof: Some(path), .. } if path == &requested_veprof
        ));
        assert_eq!(model.state.last_veprof, None);

        let pick_fx = apply(
            &mut model,
            &mut local,
            Event::Picked(PickPurpose::Veprof, Some(requested_veprof.clone())),
        );
        assert_eq!(model.state.last_veprof, Some(requested_veprof.clone()));
        assert_eq!(
            pick_fx,
            vec![
                Effect::SaveState,
                Effect::LoadProfile {
                    file: requested_veprof,
                    baseline: false,
                },
            ]
        );
    }

    #[test]
    fn prepare_and_run_share_identical_cache_env_fingerprint() {
        let mut model = model_fixture();
        model.state.launch.pipeline_scope = crate::model::PipelineScope::Full;
        model.inherited_vesuvite_env.push((
            "VSV_SHADER_REPLACE".to_owned(),
            OsString::from("/opt/vesuvite/shader-replace-spv"),
        ));
        recompute(&mut model);

        let title = model.title.as_ref().unwrap();
        let prep = cli::prepare_command(&model.paths, &model.env, title, &model.state.launch)
            .expect("prepare spec");
        let run = cli::run_command(
            &model.paths,
            &model.env,
            title,
            &model.state.launch,
            Some(active_console(&model)),
            None,
        )
        .expect("run spec");

        assert_eq!(prep.env.fingerprint(), run.env.fingerprint());
        assert!(prep.env.get("VSV_SHADER_REPLACE").is_some());
        for key in ["VSV_CACHE_DIR", "VSV_DATA_DIR", "VSV_SHADER_REPLACE"] {
            assert_eq!(prep.env.get(key), run.env.get(key), "mismatch for {key}");
        }
        assert_eq!(
            prep.env.get("VSV_PRELOAD_PIPELINES"),
            Some(&OsString::from("1"))
        );
        assert_eq!(
            run.env.get("VSV_PRELOAD_PIPELINES"),
            Some(&OsString::from("1"))
        );
    }

    #[test]
    fn prepare_and_run_emit_identical_preload_pipelines_for_every_scope() {
        let linux = PipelineScope::is_linux_or_wine_host();
        let preload = |env: &crate::model::EnvProfile| {
            env.get_var("VSV_PRELOAD_PIPELINES")
                .map(|v| (v.value.clone(), v.provenance.clone()))
        };
        for scope in PipelineScope::ALL {
            for inherited in [None, Some("0"), Some("1")] {
                let ctx = format!("{scope:?} / env {inherited:?}");
                let mut model = model_fixture();
                model.state.launch.pipeline_scope = scope;
                if let Some(v) = inherited {
                    model
                        .inherited_vesuvite_env
                        .push(("VSV_PRELOAD_PIPELINES".to_owned(), OsString::from(v)));
                }
                recompute(&mut model);

                let title = model.title.as_ref().unwrap();
                let prep = cli::prepare_command(&model.paths, &model.env, title, &model.state.launch)
                    .expect("prepare spec");
                let (run, _) = game_command(&model, false, 1_700_000_000).expect("run spec");

                assert_eq!(prep.env.fingerprint(), run.env.fingerprint(), "{ctx}");
                assert_eq!(preload(&prep.env), preload(&run.env), "{ctx}");
                let expected = match (inherited, scope) {
                    (Some(v), _) => Some((OsString::from(v), Provenance::Env)),
                    (None, PipelineScope::Full) => {
                        Some((OsString::from("1"), Provenance::Launcher))
                    }
                    (None, PipelineScope::Bounded) => {
                        Some((OsString::from("0"), Provenance::Launcher))
                    }
                    (None, PipelineScope::Default) => None,
                };
                assert_eq!(preload(&run.env), expected, "{ctx}");

                let launched_prep = PipelineScope::effective_from_launched_env(&prep.env, linux);
                let launched_run = PipelineScope::effective_from_launched_env(&run.env, linux);
                assert_eq!(launched_prep, launched_run, "{ctx}");
                assert_eq!(launched_prep, effective_desired_scope(&model), "{ctx}");
            }
        }
    }

    #[test]
    fn report_bundle_and_profiler_events_update_state() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();

        let opts = ReportOptions {
            include_logs: true,
            include_settings: true,
            include_veprof: None,
            include_prof_summary: false,
        };
        let fx = reduce(&mut model, &mut local, Action::CreateBundle(opts.clone()));
        assert_eq!(fx, vec![Effect::BuildBundle(opts)]);
        assert!(matches!(model.report, ReportJob::Building { .. }));

        let _ = apply(
            &mut model,
            &mut local,
            Event::ReportStep("Redacting...".to_owned()),
        );
        assert_eq!(
            model.report,
            ReportJob::Building {
                step: "Redacting...".to_owned()
            }
        );

        let outcome = BundleOutcome {
            path: PathBuf::from("/opt/vesuvite/logs/vesuvite-logs-123.zip"),
            source: BundleSource::ZipLogs {
                original: PathBuf::from("/opt/vesuvite/logs/vesuvite-logs-123.zip"),
            },
            entries: Vec::new(),
            excluded: Vec::new(),
            total_redactions: 4,
        };
        let done_fx = apply(&mut model, &mut local, Event::ReportDone(Ok(outcome)));
        assert_eq!(done_fx, vec![Effect::SaveState]);
        assert_eq!(
            model.state.last_bundle,
            Some(PathBuf::from("/opt/vesuvite/logs/vesuvite-logs-123.zip"))
        );

        let _ = apply(
            &mut model,
            &mut local,
            Event::RedactionPreview(vec![RedactionHit {
                entry: "logs/game.log".to_owned(),
                line_no: 7,
                raw: "/home/alex/file".to_owned(),
                redacted: "/home/<user>/file".to_owned(),
                spans: vec![(6, 10)],
            }]),
        );
        assert_eq!(model.redaction_preview.len(), 1);

        let cur_path = PathBuf::from("/tmp/cur.veprof");
        let base_path = PathBuf::from("/tmp/base.veprof");
        let cur_fx = apply(
            &mut model,
            &mut local,
            Event::Picked(PickPurpose::Veprof, Some(cur_path.clone())),
        );
        assert!(cur_fx.contains(&Effect::LoadProfile {
            file: cur_path,
            baseline: false
        }));
        let base_fx = apply(
            &mut model,
            &mut local,
            Event::Picked(PickPurpose::BaselineVeprof, Some(base_path.clone())),
        );
        assert!(local.profiler_diff);
        assert_eq!(
            base_fx,
            vec![Effect::LoadProfile {
                file: base_path,
                baseline: true
            }]
        );

        let _ = apply(
            &mut model,
            &mut local,
            Event::Profile {
                baseline: false,
                result: Ok(sample_profile("/tmp/cur.veprof", 95.0)),
            },
        );
        let _ = apply(
            &mut model,
            &mut local,
            Event::Profile {
                baseline: true,
                result: Ok(sample_profile("/tmp/base.veprof", 80.0)),
            },
        );
        assert!(matches!(model.profiler.current, Some(Probe::Ready(_))));
        assert!(matches!(model.profiler.baseline, Some(Probe::Ready(_))));

        assert_eq!(
            reduce(&mut model, &mut local, Action::ExportPerfetto),
            vec![Effect::ExportPerfetto]
        );
        let _ = apply(
            &mut model,
            &mut local,
            Event::PerfettoExported(Ok(PathBuf::from("/tmp/cur-perfetto.json"))),
        );
        assert!(matches!(model.profiler.last_export, Some(Ok(_))));

        let _ = reduce(&mut model, &mut local, Action::ClearBaseline);
        assert!(model.profiler.baseline.is_none());
        assert!(!local.profiler_diff);
        assert!(model.toasts.iter().all(|(t, _)| !t.text.is_empty()));
    }

    #[test]
    fn prewarm_failure_captures_last_error_line() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 5 });
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmLine(LogLine {
                stream: LogStream::Stderr,
                level: LogLevel::Error,
                text: "ERROR vulkan pipeline creation failed".to_owned(),
            }),
        );
        let fx = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: ExitInfo {
                    code: Some(1),
                    success: false,
                    killed_by_launcher: false,
                },
                summary: None,
            },
        );
        assert!(fx.contains(&Effect::ProbeCache { check_locks: true }));
        match &model.prewarm {
            PrewarmJob::Failed { error, exit, .. } => {
                assert!(error.contains("vulkan pipeline creation failed"));
                assert_eq!(exit.and_then(|e| e.code), Some(1));
            }
            other => panic!("expected Failed, got {other:?}"),
        }
    }

    #[test]
    fn cache_dir_override_and_misc_actions() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();

        let fx = apply(
            &mut model,
            &mut local,
            Event::Picked(
                PickPurpose::CacheDir,
                Some(PathBuf::from("/mnt/fast/cache")),
            ),
        );
        assert_eq!(
            model.state.cache_dir_override,
            Some(PathBuf::from("/mnt/fast/cache"))
        );
        assert_eq!(model.paths.cache_dir, PathBuf::from("/mnt/fast/cache"));
        assert_eq!(model.paths.cache_from, Provenance::Launcher);
        assert!(fx.contains(&Effect::SaveState));
        assert!(fx.contains(&Effect::ProbeCache { check_locks: true }));

        let vesuvite_fx = reduce(
            &mut model,
            &mut local,
            Action::SetVesuviteOverride(Some(PathBuf::from("/custom/vesuvite"))),
        );
        assert_eq!(
            model.state.vesuvite_override,
            Some(PathBuf::from("/custom/vesuvite"))
        );
        assert!(vesuvite_fx.contains(&Effect::SaveState));

        let copy_fx = reduce(
            &mut model,
            &mut local,
            Action::Copy {
                label: "key".to_owned(),
                text: "VSV_LOG".to_owned(),
            },
        );
        assert_eq!(copy_fx, vec![Effect::Copy("VSV_LOG".to_owned())]);

        let _ = reduce(
            &mut model,
            &mut local,
            Action::DismissBanner(BannerKind::NoManifest),
        );
        assert!(model.dismissed.contains(&BannerKind::NoManifest));

        assert_eq!(
            reduce(&mut model, &mut local, Action::RemoveOldStores),
            vec![Effect::RemoveOldStores]
        );
    }

    #[test]
    fn shutdown_kills_prepare_and_persists_state() {
        let dir =
            std::env::temp_dir().join(format!("vesuvite-test-app-shutdown-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let spec = if cfg!(windows) {
            crate::model::CommandSpec {
                program: PathBuf::from("cmd"),
                args: vec![
                    OsString::from("/C"),
                    OsString::from("ping -n 30 127.0.0.1 >NUL"),
                ],
                env: crate::model::EnvProfile::default(),
                cwd: None,
            }
        } else {
            crate::model::CommandSpec {
                program: PathBuf::from("sh"),
                args: vec![OsString::from("-c"), OsString::from("sleep 30")],
                env: crate::model::EnvProfile::default(),
                cwd: None,
            }
        };

        let ctx = egui::Context::default();
        let (tx, rx) = mpsc::channel::<Event>();
        let prewarm_lines = Arc::new(Mutex::new(VecDeque::new()));
        let sink: Sink = Arc::new(RepaintSink {
            tx: Mutex::new(tx),
            prewarm_lines: Arc::clone(&prewarm_lines),
            ctx: ctx.clone(),
        });
        let (itx, internal_rx) = mpsc::channel::<InternalEvent>();
        let internal_tx = InternalTx {
            tx: Arc::new(Mutex::new(itx)),
            ctx: ctx.clone(),
        };
        let handle = runner::spawn(JobKind::Prepare, &spec, None, None, Arc::clone(&sink))
            .expect("spawn sleeper");

        let mut model = model_fixture();
        model.state.developer_mode = true;
        let last_path_inputs = path_inputs(&model.state);
        let settings_worker = SettingsWorker::spawn(Arc::clone(&sink));
        let state_worker = StateWorker::spawn(internal_tx.clone());
        let mut app = App {
            model,
            local: UiLocal::default(),
            rx,
            prewarm_lines,
            sink,
            ctx,
            prepare: Some(handle),
            prepare_identity: None,
            last_attempt_checkpoint: None,
            last_attempt_checkpoint_at: None,
            busy_reprobe_at: None,
            prewarm_lease: None,
            game: None,
            state_dir: Some(dir.clone()),
            internal_rx,
            internal_tx,
            cache_probe_in_flight: Arc::new(AtomicBool::new(false)),
            cache_probe_pending: Arc::new(Mutex::new(None)),
            settings_worker,
            settings_flush_timeout: SETTINGS_FLUSH_TIMEOUT,
            state_worker,
            current_exe: PathBuf::from("vesuvite-launcher"),
            base_cfg: vesuvite_core::Config::default(),
            last_path_inputs,
            frame_stats_since: Instant::now(),
            frames_since_log: 0,
        };

        app.shutdown();
        assert!(app.prepare.is_none());
        assert!(
            matches!(app.model.prewarm, PrewarmJob::Paused { .. }),
            "expected prepare child to be killed and drained into Paused on shutdown, got {:?}",
            app.model.prewarm
        );
        assert!(app.rx.try_recv().is_err());

        let (loaded, outcome) = launcher_state::load(&dir);
        assert_eq!(outcome, launcher_state::LoadOutcome::Loaded);
        assert!(loaded.developer_mode);
        assert!(loaded.prewarm_attempt.is_some());

        drop(app);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn launch_anyway_on_cold_cache_starts_game_and_respects_hard_blocks() {
        let mut model = model_with_readiness(CacheReadiness::NeedsSetup {
            reason: SetupReason::NeverPrepared,
        });
        let mut local = UiLocal::default();

        let actions = Harness::new().click_text(&model, &mut local, "Launch Anyway");
        assert_eq!(actions, vec![Action::PlayAnyway]);

        let mut effects = Vec::new();
        for action in actions {
            effects.extend(reduce(&mut model, &mut local, action));
        }
        assert_eq!(effects, vec![Effect::SpawnGame { record: false }]);
        assert_eq!(model.screen, Screen::Home);

        let mut no_vesuvite = model_with_readiness(CacheReadiness::NeedsSetup {
            reason: SetupReason::NeverPrepared,
        });
        no_vesuvite.paths.vesuvite_exe = None;
        assert!(reduce(&mut no_vesuvite, &mut local, Action::PlayAnyway).is_empty());

        let mut preflight_err = model_with_readiness(CacheReadiness::NeedsSetup {
            reason: SetupReason::NeverPrepared,
        });
        preflight_err.preflight = vec![PreflightIssue::ShaderReplaceMissing { looked: Vec::new() }];
        assert!(reduce(&mut preflight_err, &mut local, Action::PlayAnyway).is_empty());

        let mut running = model_with_readiness(CacheReadiness::NeedsSetup {
            reason: SetupReason::NeverPrepared,
        });
        running.prewarm = PrewarmJob::Running {
            progress: PrewarmProgress::default(),
            started: Instant::now(),
            background: false,
        };
        assert!(reduce(&mut running, &mut local, Action::PlayAnyway).is_empty());
    }

    #[test]
    fn prefer_v3_mode_respects_gpu_extension_and_env_override() {
        let mut model = model_fixture();
        assert_eq!(prefer_v3_mode(&model), Some(true));

        model
            .env
            .set("VSV_VK_PIPELINE_BINARY", "0", Provenance::Env);
        assert_eq!(prefer_v3_mode(&model), Some(false));

        model
            .env
            .set("VSV_VK_PIPELINE_BINARY", "1", Provenance::Env);
        if let Probe::Ready(gpu) = &mut model.gpu {
            gpu.chosen.pipeline_binary_capable = false;
            gpu.chosen.extensions = vec![("VK_KHR_pipeline_binary", true)];
        }
        assert_eq!(prefer_v3_mode(&model), Some(false));

        model.gpu = Probe::Pending;
        assert_eq!(prefer_v3_mode(&model), None);

        model
            .env
            .set("VSV_VK_PIPELINE_BINARY", "0", Provenance::Env);
        assert_eq!(prefer_v3_mode(&model), Some(false));
    }

    #[test]
    fn recompute_requires_matching_driver_cache_mode_suffixes() {
        let mut model = model_fixture();
        model.inherited_vesuvite_env.clear();
        let uuid = "0123456789abcdef0123456789abcdef".to_owned();
        if let Probe::Ready(gpu) = &mut model.gpu {
            gpu.chosen.driver = crate::model::DriverKind::NvidiaProprietary;
            gpu.chosen.pipeline_binary_capable = false;
            gpu.chosen.cache_mode_caps = CacheModeCaps {
                descbuf: true,
                gpl_lto: true,
                ..CacheModeCaps::default()
            };
        }
        if let Probe::Ready(cache) = &mut model.cache {
            cache.stores.clear();
            cache.active_store = None;
            cache.driver_caches.clear();
            cache.catalog = Some(FileFacts {
                len: 65536,
                modified_unix: 1_700_000_050,
            });
        }
        recompute(&mut model);

        let expected_drv = model
            .gpu
            .ready()
            .and_then(|g| cache_probe::expected_driver_suffixes(&g.chosen, &model.env))
            .expect("expected driver suffixes for non-pbin GPU");
        assert_eq!(
            expected_drv,
            vec!["descbuf".to_owned(), "lto".to_owned(), "drv".to_owned()]
        );
        let wrong_drv_suffixes = vec!["drv".to_owned()];

        let make_file = |kind: DriverCacheKind, suffixes: Vec<String>| DriverCacheFile {
            kind,
            uuid_hex: uuid.clone(),
            suffixes,
            facts: FileFacts {
                len: 4096,
                modified_unix: 1_700_000_100,
            },
            header_valid: true,
            warmed_build_hex: None,
        };

        if let Probe::Ready(cache) = &mut model.cache {
            cache.driver_caches = vec![make_file(DriverCacheKind::WarmedNames, wrong_drv_suffixes)];
        }
        recompute(&mut model);
        assert_eq!(
            model.cache.ready().map(|c| &c.readiness),
            Some(&CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            })
        );

        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        model.state.prewarm_stamp = Some(PrewarmStamp {
            pipeline_cache_uuid_hex: uuid.clone(),
            driver_info: "580.95.05".to_owned(),
            env_fingerprint: model.env.fingerprint(),
            catalog_len: 65536,
            catalog_modified_unix: 1_700_000_050,
            finished_unix: 1_700_000_100,
            pipelines_dir: pipelines_dir.clone(),
            v3_store_dir: None,
            v3_store_identity: None,
            engine: Some(EngineFingerprint::test_fixture(
                "ui-fixture",
                ShaderReplaceFlavor::Standard,
            )),
            shader_gen: None,
            scope: None,
        });
        recompute(&mut model);
        assert_eq!(
            model.cache.ready().map(|c| &c.readiness),
            Some(&CacheReadiness::NeedsSetup {
                reason: SetupReason::CacheMissing,
            })
        );

        if let Probe::Ready(cache) = &mut model.cache {
            cache.driver_caches = vec![make_file(
                DriverCacheKind::PipelineCache,
                expected_drv.clone(),
            )];
        }
        recompute(&mut model);
        assert_eq!(
            model.cache.ready().map(|c| &c.readiness),
            Some(&CacheReadiness::NeedsSetup {
                reason: SetupReason::CacheMissing,
            })
        );

        if let Probe::Ready(cache) = &mut model.cache {
            cache.driver_caches = vec![make_file(DriverCacheKind::WarmedNames, expected_drv)];
        }
        recompute(&mut model);
        assert_eq!(
            model.cache.ready().map(|c| &c.readiness),
            Some(&CacheReadiness::Ready)
        );

        model.state.prewarm_stamp = None;
        recompute(&mut model);
        assert_eq!(
            model.cache.ready().map(|c| &c.readiness),
            Some(&CacheReadiness::NeedsSetup {
                reason: SetupReason::Incomplete { progress: None },
            })
        );

        model
            .inherited_vesuvite_env
            .push(("VSV_VK_PIPELINE_CACHE".to_owned(), OsString::from("1")));
        recompute(&mut model);
        let expected_mem = model
            .gpu
            .ready()
            .and_then(|g| cache_probe::expected_driver_suffixes(&g.chosen, &model.env))
            .expect("expected application-managed suffixes");
        assert_eq!(expected_mem, vec!["descbuf".to_owned(), "lto".to_owned()]);

        if let Probe::Ready(cache) = &mut model.cache {
            cache.driver_caches = vec![
                make_file(DriverCacheKind::WarmedNames, expected_mem.clone()),
                make_file(DriverCacheKind::PipelineCache, vec!["descbuf".to_owned()]),
            ];
        }
        recompute(&mut model);
        assert_eq!(
            model.cache.ready().map(|c| &c.readiness),
            Some(&CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            })
        );

        model.state.prewarm_stamp = Some(PrewarmStamp {
            pipeline_cache_uuid_hex: uuid.clone(),
            driver_info: "580.95.05".to_owned(),
            env_fingerprint: model.env.fingerprint(),
            catalog_len: 65536,
            catalog_modified_unix: 1_700_000_050,
            finished_unix: 1_700_000_100,
            pipelines_dir,
            v3_store_dir: None,
            v3_store_identity: None,
            engine: Some(EngineFingerprint::test_fixture(
                "ui-fixture",
                ShaderReplaceFlavor::Standard,
            )),
            shader_gen: None,
            scope: None,
        });
        recompute(&mut model);
        assert_eq!(
            model.cache.ready().map(|c| &c.readiness),
            Some(&CacheReadiness::NeedsSetup {
                reason: SetupReason::CacheMissing,
            })
        );

        if let Probe::Ready(cache) = &mut model.cache {
            cache.driver_caches = vec![make_file(DriverCacheKind::PipelineCache, expected_mem)];
        }
        recompute(&mut model);
        assert_eq!(
            model.cache.ready().map(|c| &c.readiness),
            Some(&CacheReadiness::Ready)
        );

        model.state.prewarm_stamp = None;
        recompute(&mut model);
        assert_eq!(
            model.cache.ready().map(|c| &c.readiness),
            Some(&CacheReadiness::NeedsSetup {
                reason: SetupReason::Incomplete { progress: None },
            })
        );
    }

    #[test]
    fn recompute_rejects_bare_warmed_names_and_accepts_fingerprinted_drv_cache() {
        let root = std::env::temp_dir().join(format!(
            "vesuvite-test-warmed-names-fp-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let pipelines_dir = root.join("pipelines");
        fs::create_dir_all(&pipelines_dir).unwrap();

        let uuid = "0123456789abcdef0123456789abcdef".to_owned();
        let build_hex = "0123456789abcdef".repeat(4);
        let fp_hex = "0123456789abcdef0123456789abcdef";
        let drv_path = pipelines_dir.join(format!("vk-warmed-names-{uuid}-descbuf-lto-drv.txt"));
        fs::write(pipelines_dir.join("created-pipelines.bin"), vec![0u8; 64]).unwrap();

        let mut model = model_fixture();
        let mut local = UiLocal::default();
        model.inherited_vesuvite_env.clear();
        model.paths.cache_dir = root.clone();
        if let Probe::Ready(gpu) = &mut model.gpu {
            gpu.chosen.driver = crate::model::DriverKind::NvidiaProprietary;
            gpu.chosen.pipeline_binary_capable = false;
            gpu.chosen.cache_mode_caps = CacheModeCaps {
                descbuf: true,
                gpl_lto: true,
                ..CacheModeCaps::default()
            };
        }
        recompute(&mut model);

        let env_fp = model.env.fingerprint();
        let test_engine =
            EngineFingerprint::test_fixture("drv-cache-test", ShaderReplaceFlavor::Standard);
        let probe_now = |stamp: Option<PrewarmStamp>| {
            let mut report = cache_probe::probe(&CacheProbeInput {
                pipelines_dir: pipelines_dir.clone(),
                shaders_dir: root.join("shaders"),
                pipelines_from: Provenance::Default,
                gpu_uuid_hex: Some(uuid.clone()),
                env_fingerprint: env_fp.clone(),
                stamp,
                attempt: None,
                check_locks: false,
                engine: None,
                engine_selection_gen: 0,
            });
            report.engine = test_engine.clone();
            report
        };

        fs::write(&drv_path, format!("#build={build_hex}\n#v=2\npipe_1\n")).unwrap();
        let bare_report = probe_now(None);
        assert_eq!(bare_report.driver_caches.len(), 1);
        assert!(!bare_report.driver_caches[0].header_valid);
        let catalog = bare_report.catalog.expect("catalog");
        let _ = apply(&mut model, &mut local, Event::Cache(bare_report));
        assert_eq!(
            model.cache.ready().map(|c| &c.readiness),
            Some(&CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            })
        );

        model.state.prewarm_stamp = Some(PrewarmStamp {
            pipeline_cache_uuid_hex: uuid.clone(),
            driver_info: "580.95.05".to_owned(),
            env_fingerprint: model.env.fingerprint(),
            catalog_len: catalog.len,
            catalog_modified_unix: catalog.modified_unix,
            finished_unix: catalog.modified_unix,
            pipelines_dir: pipelines_dir.clone(),
            v3_store_dir: None,
            v3_store_identity: None,
            engine: Some(test_engine.clone()),
            shader_gen: None,
            scope: None,
        });
        recompute(&mut model);
        assert_eq!(
            model.cache.ready().map(|c| &c.readiness),
            Some(&CacheReadiness::NeedsSetup {
                reason: SetupReason::CacheMissing,
            })
        );

        fs::write(
            &drv_path,
            format!("#build={build_hex}\n#v=2\npipe_1\t{fp_hex}\n"),
        )
        .unwrap();
        let fp_report = probe_now(model.state.prewarm_stamp.clone());
        assert_eq!(fp_report.driver_caches.len(), 1);
        assert!(fp_report.driver_caches[0].header_valid);
        let _ = apply(&mut model, &mut local, Event::Cache(fp_report));
        assert_eq!(
            model.cache.ready().map(|c| &c.readiness),
            Some(&CacheReadiness::Ready)
        );

        model.state.prewarm_stamp = None;
        recompute(&mut model);
        assert_eq!(
            model.cache.ready().map(|c| &c.readiness),
            Some(&CacheReadiness::NeedsSetup {
                reason: SetupReason::Incomplete { progress: None },
            })
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn stale_settings_loaded_with_older_generation_is_ignored() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        let old_gen = model.settings_gen;
        let old_title_id = model.title.as_ref().unwrap().title_id();

        let new_title = TitleFolder {
            selected: PathBuf::from("/mnt/nvme/other-title"),
            title_dir: PathBuf::from("/mnt/nvme/other-title"),
            exe: Some(PathBuf::from(
                "/mnt/nvme/other-title/game_scarlett_master.exe",
            )),
            manifest: Some(TitleManifest {
                title_id: 0xDEAD_BEEF,
                title_id_text: Some("DEADBEEF".to_owned()),
                store_id: "9TEST0000002".to_owned(),
                display_name: Some("Other Local Title".to_owned()),
                executable: Some("game_scarlett_master.exe".to_owned()),
                pls_mb: 128,
            }),
            verdict: FolderVerdict::Valid,
        };
        let _ = apply_title(&mut model, &mut local, new_title);
        assert!(model.settings_gen > old_gen);
        assert!(matches!(model.settings, Probe::Pending));

        let stale_settings = PlayerSettings {
            console: Choice::Known(ConsoleProfile::SeriesS),
            ..PlayerSettings::default()
        };
        let _ = apply(
            &mut model,
            &mut local,
            Event::SettingsLoaded {
                generation: old_gen,
                title_id: old_title_id,
                result: Ok(Box::new(stale_settings)),
            },
        );
        assert!(matches!(model.settings, Probe::Pending));

        let fresh_settings = PlayerSettings {
            console: Choice::Known(ConsoleProfile::SeriesX),
            hud: Choice::Known(HudMode::Compact),
            ..PlayerSettings::default()
        };
        let current_gen = model.settings_gen;
        let _ = apply(
            &mut model,
            &mut local,
            Event::SettingsLoaded {
                generation: current_gen,
                title_id: 0xDEAD_BEEF,
                result: Ok(Box::new(fresh_settings.clone())),
            },
        );
        assert_eq!(model.settings.ready(), Some(&fresh_settings));

        let before_edit_gen = model.settings_gen;
        let _ = reduce(
            &mut model,
            &mut local,
            Action::SetConsole(ConsoleProfile::SeriesS),
        );
        assert!(model.settings_gen > before_edit_gen);
        let _ = apply(
            &mut model,
            &mut local,
            Event::SettingsLoaded {
                generation: before_edit_gen,
                title_id: 0xDEAD_BEEF,
                result: Ok(Box::new(fresh_settings)),
            },
        );
        assert_eq!(model.settings.ready().unwrap().console, Choice::Known(ConsoleProfile::SeriesX));
        finish_save(&mut model, &mut local, Ok(1));
        assert_eq!(model.settings.ready().unwrap().console, Choice::Known(ConsoleProfile::SeriesS));
    }

    #[test]
    fn settings_worker_preserves_fifo_order_and_play_waits_for_pending_save() {
        let root = std::env::temp_dir().join(format!(
            "vesuvite-test-settings-fifo-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let data_dir = root.join("data");
        let title_dir = root.join("title");
        fs::create_dir_all(&data_dir).unwrap();
        fs::create_dir_all(&title_dir).unwrap();

        let ctx = egui::Context::default();
        let (tx, rx) = mpsc::channel::<Event>();
        let prewarm_lines = Arc::new(Mutex::new(VecDeque::new()));
        let sink: Sink = Arc::new(RepaintSink {
            tx: Mutex::new(tx),
            prewarm_lines: Arc::clone(&prewarm_lines),
            ctx: ctx.clone(),
        });
        let (itx, internal_rx) = mpsc::channel::<InternalEvent>();
        let internal_tx = InternalTx {
            tx: Arc::new(Mutex::new(itx)),
            ctx: ctx.clone(),
        };

        let mut model = model_fixture();
        model.paths.data_dir = data_dir.clone();
        model.paths.vesuvite_root = Some(root.clone());
        #[cfg(unix)]
        let fake_vesuvite = {
            use std::os::unix::fs::PermissionsExt;
            let script = root.join("fake-vesuvite");
            fs::write(&script, "#!/bin/sh\nexit 0\n").unwrap();
            let mut perms = fs::metadata(&script).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&script, perms).unwrap();
            script
        };
        #[cfg(windows)]
        let fake_vesuvite = std::env::var_os("COMSPEC")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows\System32\cmd.exe"));
        model.paths.vesuvite_exe = Some(fake_vesuvite);
        if let Some(t) = model.title.as_mut() {
            t.selected = title_dir.clone();
            t.title_dir = title_dir.clone();
            t.exe = Some(title_dir.join(crate::model::KNOWN_EXE));
        }
        let title = model.title.as_ref().unwrap().clone();
        let settings_ini = title.settings_ini(&data_dir);
        let menu_style_ini = title.menu_style_ini(&data_dir);

        let last_path_inputs = path_inputs(&model.state);
        let settings_worker = SettingsWorker::spawn(Arc::clone(&sink));
        let state_worker = StateWorker::spawn(internal_tx.clone());
        let mut app = App {
            model,
            local: UiLocal::default(),
            rx,
            prewarm_lines,
            sink,
            ctx,
            prepare: None,
            prepare_identity: None,
            last_attempt_checkpoint: None,
            last_attempt_checkpoint_at: None,
            busy_reprobe_at: None,
            prewarm_lease: None,
            game: None,
            state_dir: Some(root.join("state")),
            internal_rx,
            internal_tx,
            cache_probe_in_flight: Arc::new(AtomicBool::new(false)),
            cache_probe_pending: Arc::new(Mutex::new(None)),
            settings_worker,
            settings_flush_timeout: SETTINGS_FLUSH_TIMEOUT,
            state_worker,
            current_exe: PathBuf::from("vesuvite-launcher"),
            base_cfg: vesuvite_core::Config::default(),
            last_path_inputs,
            frame_stats_since: Instant::now(),
            frames_since_log: 0,
        };

        let mut saved_before_start = 0usize;
        for profile in [ConsoleProfile::SeriesS, ConsoleProfile::SeriesX] {
            let effects = reduce(&mut app.model, &mut app.local, Action::SetConsole(profile));
            app.execute_effects(effects);
            let saved = app.rx.recv_timeout(SETTINGS_FLUSH_TIMEOUT).unwrap();
            assert!(matches!(saved, Event::SettingsSaved { result: Ok(_), .. }));
            saved_before_start += 1;
            let effects = app.apply_event_in_app(saved);
            app.execute_effects(effects);
            let loaded = app.rx.recv_timeout(SETTINGS_FLUSH_TIMEOUT).unwrap();
            assert!(matches!(loaded, Event::SettingsLoaded { result: Ok(_), .. }));
            let effects = app.apply_event_in_app(loaded);
            app.execute_effects(effects);
            assert_eq!(active_console(&app.model), profile);
        }

        let fx3 = reduce(
            &mut app.model,
            &mut app.local,
            Action::SetHud(HudMode::Detailed),
        );
        app.execute_effects(fx3);

        app.execute_effect(Effect::SpawnGame { record: false });

        let on_disk = settings_io::load(&settings_ini, &menu_style_ini).expect("load flushed ini");
        assert_eq!(on_disk.console, Choice::Known(ConsoleProfile::SeriesX));
        assert_eq!(on_disk.hud, Choice::Known(HudMode::Detailed));

        let mut saw_game_started = false;
        while let Ok(ev) = app.rx.try_recv() {
            match ev {
                Event::SettingsSaved { .. } if !saw_game_started => saved_before_start += 1,
                Event::GameStarted { .. } => {
                    saw_game_started = true;
                    break;
                }
                _ => {}
            }
        }
        assert_eq!(saved_before_start, 3);
        assert!(saw_game_started);

        if let Some(handle) = app.game.take() {
            let _ = handle.kill_and_wait(Duration::from_secs(2));
        }
        drop(app);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn settings_relative_pipeline_cache_dir_flows_into_env_cli_and_commands() {
        let mut model = model_fixture();
        if let Probe::Ready(settings) = &mut model.settings {
            settings.pipeline_cache_dir = Some("rel-pipelines".to_owned());
        }
        recompute(&mut model);

        let val = model
            .env
            .get("VSV_PIPELINE_CACHE_DIR")
            .expect("relative pipeline_cache_dir injected into model.env");
        let abs = Path::new(val);
        assert!(abs.is_absolute(), "expected absolute path, got {abs:?}");
        assert!(abs.ends_with("rel-pipelines"), "got {abs:?}");

        let title = model.title.as_ref().unwrap();
        let prep = cli::prepare_command(&model.paths, &model.env, title, &model.state.launch)
            .expect("prepare spec");
        let run = cli::run_command(
            &model.paths,
            &model.env,
            title,
            &model.state.launch,
            Some(active_console(&model)),
            None,
        )
        .expect("run spec");

        assert_eq!(prep.env.get("VSV_PIPELINE_CACHE_DIR"), Some(val));
        assert_eq!(run.env.get("VSV_PIPELINE_CACHE_DIR"), Some(val));
        assert_eq!(prep.env.fingerprint(), model.env.fingerprint());
        assert_eq!(run.env.fingerprint(), model.env.fingerprint());

        let cli_text = model.resolved_cli.as_deref().unwrap_or("");
        assert!(
            cli_text.contains(&abs.display().to_string()),
            "resolved CLI missing absolutized pipeline dir:\n{cli_text}"
        );

        if let Probe::Ready(settings) = &mut model.settings {
            settings.pipeline_cache_dir = None;
        }
        recompute(&mut model);
        assert_eq!(model.env.get("VSV_PIPELINE_CACHE_DIR"), None);
    }

    fn readable_runtime(model: &mut AppModel) -> EngineFingerprint {
        model.paths.vesuvite_exe = Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"));
        let engine = engine_fp::fingerprint(
            &EngineProbe {
                vesuvite_exe: model.paths.vesuvite_exe.clone(),
                shader_replace: cli::shader_replace_probe_source(&model.env),
                seed: None,
            },
            engine_fp::global_memo(),
        );
        assert!(engine.is_readable());
        engine
    }

    fn playable_fixture() -> AppModel {
        let mut model = model_fixture();
        let engine = readable_runtime(&mut model);
        if let Probe::Ready(cache) = &mut model.cache {
            cache.engine = engine;
        }
        stamp_fixture_ready(&mut model);
        assert_eq!(cache_readiness(&model), CacheReadiness::Ready);
        model
    }

    fn stamp_fixture_ready(model: &mut AppModel) {
        recompute(model);
        model.state.prewarm_stamp = Some(PrewarmStamp {
            pipeline_cache_uuid_hex: "0123456789abcdef0123456789abcdef".to_owned(),
            driver_info: "580.95.05".to_owned(),
            env_fingerprint: model.env.fingerprint(),
            catalog_len: 65536,
            catalog_modified_unix: 1_700_000_050,
            finished_unix: 1_700_000_100,
            pipelines_dir: model.paths.cache_dir.join("pipelines"),
            v3_store_dir: None,
            v3_store_identity: None,
            engine: model.cache.ready().map(|c| c.engine.clone()),
            shader_gen: None,
            scope: None,
        });
        recompute(model);
    }

    #[test]
    fn play_while_settings_pending_queues_and_launches_with_loaded_console() {
        let mut model = playable_fixture();
        let mut local = UiLocal::default();
        let title_id = model.title.as_ref().unwrap().title_id();
        model.settings = Probe::Pending;
        model.settings_gen = 7;

        let queued_fx = reduce(&mut model, &mut local, Action::Play);
        assert!(queued_fx.is_empty());
        assert_eq!(model.pending_launch, Some(PendingLaunch::Play));

        let loaded = PlayerSettings {
            console: Choice::Known(ConsoleProfile::SeriesS),
            ..PlayerSettings::default()
        };
        let fx = apply(
            &mut model,
            &mut local,
            Event::SettingsLoaded {
                generation: 7,
                title_id,
                result: Ok(Box::new(loaded)),
            },
        );
        assert_eq!(model.pending_launch, None);
        assert!(fx.contains(&Effect::SpawnGame { record: false }));

        let title = model.title.as_ref().unwrap();
        let spec = cli::run_command(
            &model.paths,
            &model.env,
            title,
            &model.state.launch,
            Some(active_console(&model)),
            None,
        )
        .expect("run spec");
        let rendered = cli::render_cli(&spec, false);
        assert!(rendered.contains("--console series-s"), "{rendered}");
        assert!(
            model
                .resolved_cli
                .as_deref()
                .unwrap_or("")
                .contains("--console series-s")
        );

        model.settings = Probe::Pending;
        model.settings_gen = 8;
        let _ = reduce(&mut model, &mut local, Action::Play);
        assert_eq!(model.pending_launch, Some(PendingLaunch::Play));

        let err_fx = apply(
            &mut model,
            &mut local,
            Event::SettingsLoaded {
                generation: 8,
                title_id,
                result: Err("permission denied".to_owned()),
            },
        );
        assert!(err_fx.is_empty());
        assert_eq!(model.pending_launch, None);
        assert!(
            model
                .toasts
                .last()
                .is_some_and(|(t, _)| t.tone == Tone::Error && t.text.contains("permission denied"))
        );
    }

    #[test]
    fn play_while_save_pending_waits_and_aborts_on_save_failure() {
        let mut model = playable_fixture();
        let mut local = UiLocal::default();
        let title_id = model.title.as_ref().unwrap().title_id();

        let _ = reduce(
            &mut model,
            &mut local,
            Action::SetConsole(ConsoleProfile::SeriesS),
        );
        let gen1 = model.settings_gen;
        assert_eq!(model.pending_settings_saves, 1);

        let play_fx = reduce(&mut model, &mut local, Action::Play);
        assert!(play_fx.is_empty());
        assert_eq!(model.pending_launch, Some(PendingLaunch::Play));

        let settled_fx = apply(
            &mut model,
            &mut local,
            Event::SettingsSaved {
                generation: gen1,
                title_id,
                result: Ok(1),
                ini_changed: true,
                launch_changed: false,
            },
        );
        assert_eq!(model.pending_settings_saves, 0);
        assert_eq!(model.pending_launch, Some(PendingLaunch::Play));
        assert!(settled_fx.contains(&Effect::LoadSettings));
        assert!(!settled_fx.contains(&Effect::SpawnGame { record: false }));
        let disk = model.settings.ready().unwrap().clone();
        let loaded_fx = finish_load(&mut model, &mut local, Ok(disk));
        assert_eq!(model.pending_launch, None);
        assert!(loaded_fx.contains(&Effect::SpawnGame { record: false }));

        let _ = reduce(
            &mut model,
            &mut local,
            Action::SetConsole(ConsoleProfile::SeriesX),
        );
        let gen2 = model.settings_gen;
        assert_eq!(model.pending_settings_saves, 1);

        let queued_fx = reduce(&mut model, &mut local, Action::Play);
        assert!(queued_fx.is_empty());
        assert_eq!(model.pending_launch, Some(PendingLaunch::Play));

        let failed_fx = apply(
            &mut model,
            &mut local,
            Event::SettingsSaved {
                generation: gen2,
                title_id,
                result: Err("disk full".to_owned()),
                ini_changed: true,
                launch_changed: false,
            },
        );
        assert_eq!(model.pending_settings_saves, 0);
        assert_eq!(model.pending_launch, None);
        assert!(!failed_fx.contains(&Effect::SpawnGame { record: false }));
        assert!(
            model
                .toasts
                .last()
                .is_some_and(|(t, _)| t.tone == Tone::Error && t.text.contains("disk full"))
        );

        let reload_gen = model.settings_gen;
        let reload_fx = apply(
            &mut model,
            &mut local,
            Event::SettingsLoaded {
                generation: reload_gen,
                title_id,
                result: Ok(Box::new(PlayerSettings::default())),
            },
        );
        assert!(!reload_fx.contains(&Effect::SpawnGame { record: false }));
    }

    #[test]
    fn barrier_timeout_aborts_launch_without_spawning_child() {
        let root = std::env::temp_dir().join(format!(
            "vesuvite-test-barrier-timeout-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let title_dir = root.join("title");
        fs::create_dir_all(&title_dir).unwrap();

        let ctx = egui::Context::default();
        let (tx, rx) = mpsc::channel::<Event>();
        let prewarm_lines = Arc::new(Mutex::new(VecDeque::new()));
        let sink: Sink = Arc::new(RepaintSink {
            tx: Mutex::new(tx),
            prewarm_lines: Arc::clone(&prewarm_lines),
            ctx: ctx.clone(),
        });
        let (itx, internal_rx) = mpsc::channel::<InternalEvent>();
        let internal_tx = InternalTx {
            tx: Arc::new(Mutex::new(itx)),
            ctx: ctx.clone(),
        };

        let (stalled_tx, stalled_rx) = mpsc::channel::<SettingsJob>();
        let settings_worker = SettingsWorker { tx: stalled_tx };
        let state_worker = StateWorker::spawn(internal_tx.clone());

        let mut model = model_fixture();
        model.paths.vesuvite_root = Some(root.clone());
        #[cfg(unix)]
        let fake_vesuvite = {
            use std::os::unix::fs::PermissionsExt;
            let script = root.join("fake-vesuvite");
            fs::write(&script, "#!/bin/sh\nexit 0\n").unwrap();
            let mut perms = fs::metadata(&script).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&script, perms).unwrap();
            script
        };
        #[cfg(windows)]
        let fake_vesuvite = std::env::var_os("COMSPEC")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows\System32\cmd.exe"));
        model.paths.vesuvite_exe = Some(fake_vesuvite);
        if let Some(t) = model.title.as_mut() {
            t.selected = title_dir.clone();
            t.title_dir = title_dir.clone();
            t.exe = Some(title_dir.join(crate::model::KNOWN_EXE));
        }

        let last_path_inputs = path_inputs(&model.state);
        let mut app = App {
            model,
            local: UiLocal::default(),
            rx,
            prewarm_lines,
            sink,
            ctx,
            prepare: None,
            prepare_identity: None,
            last_attempt_checkpoint: None,
            last_attempt_checkpoint_at: None,
            busy_reprobe_at: None,
            prewarm_lease: None,
            game: None,
            state_dir: Some(root.join("state")),
            internal_rx,
            internal_tx,
            cache_probe_in_flight: Arc::new(AtomicBool::new(false)),
            cache_probe_pending: Arc::new(Mutex::new(None)),
            settings_worker,
            settings_flush_timeout: Duration::from_millis(25),
            state_worker,
            current_exe: PathBuf::from("vesuvite-launcher"),
            base_cfg: vesuvite_core::Config::default(),
            last_path_inputs,
            frame_stats_since: Instant::now(),
            frames_since_log: 0,
        };

        app.execute_effect(Effect::SpawnGame { record: false });
        assert!(app.game.is_none());
        let ev_game = app.rx.try_recv().expect("LaunchAborted for game");
        assert!(matches!(
            &ev_game,
            Event::LaunchAborted {
                for_prewarm: false,
                reason,
            } if reason.contains("Could not finish saving settings before launch")
        ));
        let _ = apply(&mut app.model, &mut app.local, ev_game);
        assert!(matches!(
            &app.model.game,
            GameState::FailedToStart(msg) if msg.contains("Could not finish saving settings before launch")
        ));

        app.execute_effect(Effect::SpawnPrepare);
        assert!(app.prepare.is_none());
        let ev_prep = app.rx.try_recv().expect("LaunchAborted for prewarm");
        assert!(matches!(
            &ev_prep,
            Event::LaunchAborted {
                for_prewarm: true,
                reason,
            } if reason.contains("Could not finish saving settings before launch")
        ));
        let _ = apply(&mut app.model, &mut app.local, ev_prep);
        assert!(matches!(
            &app.model.prewarm,
            PrewarmJob::Failed { error, .. } if error.contains("Could not finish saving settings before launch")
        ));

        drop(stalled_rx);
        drop(app);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn headless_full_app_render_has_zero_banned_terms_in_player_mode() {
        let mut model = model_fixture();
        model.state.developer_mode = false;
        recompute(&mut model);

        let screens = [Screen::Setup, Screen::Home, Screen::Shaders, Screen::Report];
        for screen in screens {
            model.screen = screen;
            let mut local = UiLocal::default();
            let (texts, _) = render_for_test(&model, &mut local, egui::vec2(1440.0, 1800.0));
            let joined = texts.join("\n");
            for term in PLAYER_BANLIST {
                assert!(
                    !joined.contains(term),
                    "banned term {term:?} leaked on {screen:?}:\n{joined}"
                );
            }
        }

        model.screen = Screen::Settings;
        for tab in [
            SettingsTab::Performance,
            SettingsTab::Display,
            SettingsTab::Controls,
            SettingsTab::Overlay,
            SettingsTab::Advanced,
        ] {
            let mut local = UiLocal {
                settings_tab: tab,
                ..UiLocal::default()
            };
            let (texts, _) = render_for_test(&model, &mut local, egui::vec2(1440.0, 1800.0));
            let joined = texts.join("\n");
            for term in PLAYER_BANLIST {
                assert!(
                    !joined.contains(term),
                    "banned term {term:?} leaked on Settings::{tab:?}:\n{joined}"
                );
            }
        }
    }

    #[test]
    fn build_bundle_request_collects_active_title_controls_without_menu_style_attachment() {
        struct NoopSink;
        impl crate::model::EventSink for NoopSink {
            fn send(&self, _event: Event) {}
        }

        let dir = std::env::temp_dir().join(format!(
            "vesuvite-controls-active-title-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let root = dir.join("vesuvite-root");
        let bin = root.join("bin");
        let vesuvite_exe = bin.join(cli::vesuvite_file_name());
        let data_dir = dir.join("data");
        let state_dir = dir.join("state");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::create_dir_all(&data_dir).unwrap();
        std::fs::create_dir_all(&state_dir).unwrap();
        std::fs::write(&vesuvite_exe, b"").unwrap();

        let other_dir = root.join("data").join("AABB1122");
        let active_dir = root.join("data").join("CAFE1234");
        std::fs::create_dir_all(&other_dir).unwrap();
        std::fs::create_dir_all(&active_dir).unwrap();
        std::fs::write(other_dir.join("controls.ini"), b"other=1\n").unwrap();
        std::fs::write(active_dir.join("controls.ini"), b"active=1\n").unwrap();
        std::fs::write(bin.join("controls.ini"), b"bin=1\n").unwrap();

        let paths = crate::model::VesuvitePaths {
            vesuvite_exe: Some(vesuvite_exe),
            vesuvite_root: Some(root.clone()),
            cache_dir: dir.join("cache"),
            cache_from: Provenance::Launcher,
            data_dir: data_dir.clone(),
            data_from: Provenance::Launcher,
        };
        let env = cli::env_profile(&paths, &[]);
        let title = TitleFolder {
            selected: dir.join("pkg"),
            title_dir: dir.join("pkg"),
            exe: Some(dir.join("pkg").join("game_scarlett_master.exe")),
            manifest: Some(TitleManifest {
                title_id: 0xCAFE_1234,
                title_id_text: Some("CAFE1234".to_owned()),
                store_id: "TESTSTORE".to_owned(),
                display_name: Some("Local Title".to_owned()),
                executable: Some("game_scarlett_master.exe".to_owned()),
                pls_mb: 64,
            }),
            verdict: FolderVerdict::Valid,
        };
        let req = build_bundle_request(
            ReportOptions {
                include_logs: false,
                include_settings: true,
                include_veprof: None,
                include_prof_summary: false,
            },
            &paths,
            &env,
            Some(&title),
            &state_dir,
        );
        assert!(req.extra_files.is_empty());
        assert_eq!(req.active_title_id.as_deref(), Some("CAFE1234"));

        let sink: crate::model::Sink = Arc::new(NoopSink);
        let outcome = report::build_bundle(req, &sink).unwrap();
        let bytes = std::fs::read(&outcome.path).unwrap();
        let entries = report::read_store_zip(&bytes).unwrap();
        let controls = entries
            .iter()
            .find(|(name, _)| name == "controls.ini")
            .expect("controls.ini must be collected");
        assert_eq!(controls.1, b"active=1\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn repaint_sink_drops_game_lines_and_bounds_prewarm_lines_without_draining() {
        let ctx = egui::Context::default();
        let (tx, rx) = mpsc::channel::<Event>();
        let prewarm_lines = Arc::new(Mutex::new(VecDeque::new()));
        let sink = RepaintSink {
            tx: Mutex::new(tx),
            prewarm_lines: Arc::clone(&prewarm_lines),
            ctx: ctx.clone(),
        };

        for i in 0..100_000 {
            sink.send(Event::GameLine(LogLine {
                stream: LogStream::Stdout,
                level: LogLevel::Plain,
                text: format!("game {i}"),
            }));
            sink.send(Event::PrewarmLine(LogLine {
                stream: LogStream::Stderr,
                level: LogLevel::Info,
                text: format!("prewarm {i}"),
            }));
        }

        assert!(rx.try_recv().is_err());
        let _ = ctx.run(egui::RawInput::default(), |_| {});
        assert_eq!(ctx.repaint_causes().len(), 1);
        {
            let mut q = prewarm_lines.lock().unwrap();
            assert_eq!(q.len(), prewarm::MAX_LOG_RING);
            assert_eq!(q.back().map(|l| l.text.as_str()), Some("prewarm 99999"));
            q.clear();
        }
        sink.send(Event::PrewarmLine(LogLine {
            stream: LogStream::Stderr,
            level: LogLevel::Info,
            text: "after drain".to_owned(),
        }));
        let _ = ctx.run(egui::RawInput::default(), |_| {});
        assert_eq!(ctx.repaint_causes().len(), 1);
    }

    #[test]
    fn late_gpu_and_cache_probes_after_cancel_backfill_attempt_and_mark_incomplete() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);

        let resolved_gpu = model.gpu.ready().cloned().unwrap();
        let resolved_cache = model.cache.ready().cloned().unwrap();
        model.gpu = Probe::Pending;
        model.cache = Probe::Pending;

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 88 });
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmProgress(progress_with(12, 30)),
        );
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(None, false, true),
                summary: None,
            },
        );
        assert!(!model.prewarm_running());

        let gpu_fx = apply(&mut model, &mut local, Event::Gpu(Ok(resolved_gpu)));
        assert!(gpu_fx.contains(&Effect::SaveState));
        let mut resolved_cache = resolved_cache;
        resolved_cache.probe_gen = model.cache_probe_gen;
        let cache_fx = apply(&mut model, &mut local, Event::Cache(resolved_cache));
        assert!(cache_fx.contains(&Effect::SaveState));
        let attempt = model.state.prewarm_attempt.as_ref().expect("attempt kept");
        assert_eq!(
            attempt.pipeline_cache_uuid_hex,
            "0123456789abcdef0123456789abcdef"
        );
        assert_eq!((attempt.catalog_len, attempt.catalog_modified_unix), (65536, 1_700_000_050));
        assert_eq!(
            cache_readiness(&model),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::Incomplete {
                    progress: Some((12, 30)),
                },
            }
        );
    }

    #[test]
    fn prewarm_exit_zero_work_without_catalog_does_not_stamp_or_announce_ready() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        let mut report = model.cache.ready().cloned().unwrap();
        report.catalog = None;
        report.readiness = CacheReadiness::NoCatalog;
        model.cache = Probe::Ready(report);
        recompute(&mut model);

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 99 });
        let zero_summary = PrewarmSummary {
            pipelines_dir: model.paths.cache_dir.join("pipelines"),
            provenance: "default".to_owned(),
            ..PrewarmSummary::default()
        };
        let effects = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(zero_summary),
            },
        );
        assert!(effects.contains(&Effect::SaveState));
        assert!(effects.contains(&Effect::ProbeCache { check_locks: true }));
        assert_eq!(model.state.prewarm_stamp, None);
        let mut post_probe = model.cache.ready().cloned().unwrap();
        post_probe.probe_gen = model.cache_probe_gen;
        let _ = apply(&mut model, &mut local, Event::Cache(post_probe));
        assert_eq!(model.state.prewarm_attempt, None);
        assert!(matches!(model.prewarm, PrewarmJob::Idle));
        assert_eq!(cache_readiness(&model), CacheReadiness::NoCatalog);
        assert!(
            model
                .toasts
                .iter()
                .any(|(t, _)| t.text.contains("No shader catalog found yet"))
        );
        assert!(
            model
                .toasts
                .iter()
                .all(|(t, _)| !t.text.contains("Shaders ready"))
        );
    }

    #[test]
    fn prewarm_exit_zero_work_with_stale_cached_catalog_does_not_stamp_or_announce_ready() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        assert!(model.cache.ready().and_then(|c| c.catalog).is_some());

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 100 });
        let zero_summary = PrewarmSummary {
            pipelines_dir: model.paths.cache_dir.join("pipelines"),
            provenance: "default".to_owned(),
            ..PrewarmSummary::default()
        };
        let effects = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(zero_summary),
            },
        );
        assert!(effects.contains(&Effect::SaveState));
        assert!(effects.contains(&Effect::ProbeCache { check_locks: true }));
        assert_eq!(model.state.prewarm_stamp, None);
        let mut post_probe = model.cache.ready().cloned().unwrap();
        post_probe.catalog = None;
        post_probe.probe_gen = model.cache_probe_gen;
        let _ = apply(&mut model, &mut local, Event::Cache(post_probe));
        assert_eq!(model.state.prewarm_attempt, None);
        assert!(matches!(model.prewarm, PrewarmJob::Idle));
        assert!(
            model
                .toasts
                .iter()
                .all(|(t, _)| !t.text.contains("Shaders ready"))
        );
    }

    #[test]
    fn prewarm_started_in_other_cache_dir_preserves_existing_stamp() {
        let mut model = model_fixture();
        stamp_fixture_ready(&mut model);
        let original_stamp = model.state.prewarm_stamp.clone().expect("stamp A");
        let mut local = UiLocal::default();

        let dir_b = PathBuf::from("/mnt/other/cache-b");
        let _ = apply(
            &mut model,
            &mut local,
            Event::Picked(PickPurpose::CacheDir, Some(dir_b)),
        );
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 101 });
        assert_eq!(model.state.prewarm_stamp.as_ref(), Some(&original_stamp));
    }

    #[test]
    fn cancel_in_other_cache_dir_does_not_mutate_existing_stamp_driver_info() {
        let ctx = egui::Context::default();
        let (tx, rx) = mpsc::channel::<Event>();
        let prewarm_lines = Arc::new(Mutex::new(VecDeque::new()));
        let sink: Sink = Arc::new(RepaintSink {
            tx: Mutex::new(tx),
            prewarm_lines: Arc::clone(&prewarm_lines),
            ctx: ctx.clone(),
        });
        let (itx, internal_rx) = mpsc::channel::<InternalEvent>();
        let internal_tx = InternalTx {
            tx: Arc::new(Mutex::new(itx)),
            ctx: ctx.clone(),
        };

        let mut model = model_fixture();
        stamp_fixture_ready(&mut model);
        model.state.prewarm_stamp.as_mut().unwrap().driver_info = "Driver-A".to_owned();
        let original_stamp = model.state.prewarm_stamp.clone().expect("stamp A");
        let last_path_inputs = path_inputs(&model.state);
        let settings_worker = SettingsWorker::spawn(Arc::clone(&sink));
        let state_worker = StateWorker::spawn(internal_tx.clone());
        let mut app = App {
            model,
            local: UiLocal::default(),
            rx,
            prewarm_lines,
            sink,
            ctx,
            prepare: None,
            prepare_identity: Some(PrewarmJobIdentity {
                pipelines_dir: PathBuf::from("/mnt/other/cache-b/pipelines"),
                pipeline_cache_uuid_hex: "0123456789abcdef0123456789abcdef".to_owned(),
                driver_info: "Driver-B".to_owned(),
                env_fingerprint: "fp-b".to_owned(),
                catalog_len: 1024,
                catalog_modified_unix: 1_700_000_099,
                engine: EngineFingerprint::default(),
                scope: PipelineScope::Full,
            }),
            last_attempt_checkpoint: None,
            last_attempt_checkpoint_at: None,
            busy_reprobe_at: None,
            prewarm_lease: None,
            game: None,
            state_dir: None,
            internal_rx,
            internal_tx,
            cache_probe_in_flight: Arc::new(AtomicBool::new(false)),
            cache_probe_pending: Arc::new(Mutex::new(None)),
            settings_worker,
            settings_flush_timeout: SETTINGS_FLUSH_TIMEOUT,
            state_worker,
            current_exe: PathBuf::from("vesuvite-launcher"),
            base_cfg: vesuvite_core::Config::default(),
            last_path_inputs,
            frame_stats_since: Instant::now(),
            frames_since_log: 0,
        };

        let _ = app.apply_event_in_app(Event::PrewarmStarted { pid: 202 });
        let _ = app.apply_event_in_app(Event::PrewarmExited {
            exit: exit_info(None, false, true),
            summary: None,
        });

        assert_eq!(app.model.state.prewarm_stamp.as_ref(), Some(&original_stamp));
    }

    #[test]
    fn clean_exit_before_probes_resolve_waits_for_identity_then_stamps_ready() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let resolved_gpu = model.gpu.ready().cloned().unwrap();
        let resolved_cache = model.cache.ready().cloned().unwrap();
        let pipelines_dir = resolved_cache.pipelines_dir.clone();
        let store_dir = resolved_cache.stores[0].path.clone();

        model.gpu = Probe::Pending;
        model.cache = Probe::Pending;
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 303 });
        model.state.prewarm_attempt.as_mut().unwrap().engine = Some(resolved_cache.engine.clone());
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(store_dir);
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));
        let exit_fx = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir.clone(), 0)),
            },
        );
        assert!(exit_fx.contains(&Effect::ProbeCache { check_locks: true }));
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(model.pending_prewarm_completion.is_some());
        assert!(
            model
                .toasts
                .iter()
                .all(|(t, _)| !t.text.contains("Shaders ready"))
        );

        let mut resolved_cache = resolved_cache;
        resolved_cache.probe_gen = model.cache_probe_gen;
        let cache_fx = apply(&mut model, &mut local, Event::Cache(resolved_cache));
        assert!(cache_fx.contains(&Effect::SaveState));
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(model.pending_prewarm_completion.is_some());

        let gpu_fx = apply(&mut model, &mut local, Event::Gpu(Ok(resolved_gpu)));
        assert!(commit_effects(&mut model, &gpu_fx));
        assert!(model.pending_prewarm_completion.is_none());
        assert_eq!(model.state.prewarm_attempt, None);
        let stamp = model.state.prewarm_stamp.as_ref().expect("complete stamp");
        assert_eq!(stamp.catalog_len, 65536);
        assert_eq!(stamp.catalog_modified_unix, 1_700_000_050);
        assert_eq!(
            stamp.pipeline_cache_uuid_hex,
            "0123456789abcdef0123456789abcdef"
        );
        assert!(matches!(model.prewarm, PrewarmJob::Finished { .. }));
        assert_eq!(cache_readiness(&model), CacheReadiness::Ready);
    }

    #[cfg(unix)]
    #[test]
    fn spawn_prepare_persists_attempt_and_clears_matching_stamp_before_child_runs() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!(
            "vesuvite-test-prespawn-durable-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let state_dir = dir.join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let observed = dir.join("observed-state.json");
        let script = dir.join("fake-vesuvite.sh");
        fs::write(
            &script,
            format!(
                "#!/bin/sh\ncp '{}' '{}'\n",
                launcher_state::state_file(&state_dir).display(),
                observed.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let ctx = egui::Context::default();
        let (tx, rx) = mpsc::channel::<Event>();
        let prewarm_lines = Arc::new(Mutex::new(VecDeque::new()));
        let sink: Sink = Arc::new(RepaintSink {
            tx: Mutex::new(tx),
            prewarm_lines: Arc::clone(&prewarm_lines),
            ctx: ctx.clone(),
        });
        let (itx, internal_rx) = mpsc::channel::<InternalEvent>();
        let internal_tx = InternalTx {
            tx: Arc::new(Mutex::new(itx)),
            ctx: ctx.clone(),
        };

        let mut model = model_fixture();
        model.paths.vesuvite_exe = Some(script);
        model.paths.vesuvite_root = Some(dir.clone());
        model.paths.cache_dir = dir.join("cache");
        stamp_fixture_ready(&mut model);
        launcher_state::save(&state_dir, &model.state).unwrap();
        let last_path_inputs = path_inputs(&model.state);
        let settings_worker = SettingsWorker::spawn(Arc::clone(&sink));
        let state_worker = StateWorker::spawn(internal_tx.clone());
        let mut app = App {
            model,
            local: UiLocal::default(),
            rx,
            prewarm_lines,
            sink,
            ctx,
            prepare: None,
            prepare_identity: None,
            last_attempt_checkpoint: None,
            last_attempt_checkpoint_at: None,
            busy_reprobe_at: None,
            prewarm_lease: None,
            game: None,
            state_dir: Some(state_dir.clone()),
            internal_rx,
            internal_tx,
            cache_probe_in_flight: Arc::new(AtomicBool::new(false)),
            cache_probe_pending: Arc::new(Mutex::new(None)),
            settings_worker,
            settings_flush_timeout: SETTINGS_FLUSH_TIMEOUT,
            state_worker,
            current_exe: PathBuf::from("vesuvite-launcher"),
            base_cfg: vesuvite_core::Config::default(),
            last_path_inputs,
            frame_stats_since: Instant::now(),
            frames_since_log: 0,
        };

        app.execute_effect(Effect::SpawnPrepare);
        assert!(app.prepare.is_some());
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut exited = false;
        while Instant::now() < deadline {
            if let Ok(ev) = app.rx.recv_timeout(Duration::from_millis(50))
                && matches!(ev, Event::PrewarmExited { .. })
            {
                exited = true;
                break;
            }
        }
        assert!(exited, "child script exited");
        app.prepare = None;

        let raw = fs::read_to_string(&observed).expect("child observed saved state");
        let parsed: LauncherState = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed.prewarm_stamp, None);
        assert!(parsed.prewarm_attempt.is_some());

        drop(app);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn spawn_prepare_aborts_without_spawning_when_state_save_fails() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!(
            "vesuvite-test-prespawn-save-fail-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let blocked_state_dir = dir.join("not-a-directory");
        fs::write(&blocked_state_dir, "blocker").unwrap();
        let ran_marker = dir.join("child-ran");
        let script = dir.join("fake-vesuvite.sh");
        fs::write(
            &script,
            format!("#!/bin/sh\ntouch '{}'\n", ran_marker.display()),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let ctx = egui::Context::default();
        let (tx, rx) = mpsc::channel::<Event>();
        let prewarm_lines = Arc::new(Mutex::new(VecDeque::new()));
        let sink: Sink = Arc::new(RepaintSink {
            tx: Mutex::new(tx),
            prewarm_lines: Arc::clone(&prewarm_lines),
            ctx: ctx.clone(),
        });
        let (itx, internal_rx) = mpsc::channel::<InternalEvent>();
        let internal_tx = InternalTx {
            tx: Arc::new(Mutex::new(itx)),
            ctx: ctx.clone(),
        };

        let mut model = model_fixture();
        model.paths.vesuvite_exe = Some(script);
        model.paths.vesuvite_root = Some(dir.clone());
        stamp_fixture_ready(&mut model);
        let original_stamp = model.state.prewarm_stamp.clone();
        let last_path_inputs = path_inputs(&model.state);
        let settings_worker = SettingsWorker::spawn(Arc::clone(&sink));
        let state_worker = StateWorker::spawn(internal_tx.clone());
        let mut app = App {
            model,
            local: UiLocal::default(),
            rx,
            prewarm_lines,
            sink,
            ctx,
            prepare: None,
            prepare_identity: None,
            last_attempt_checkpoint: None,
            last_attempt_checkpoint_at: None,
            busy_reprobe_at: None,
            prewarm_lease: None,
            game: None,
            state_dir: Some(blocked_state_dir),
            internal_rx,
            internal_tx,
            cache_probe_in_flight: Arc::new(AtomicBool::new(false)),
            cache_probe_pending: Arc::new(Mutex::new(None)),
            settings_worker,
            settings_flush_timeout: SETTINGS_FLUSH_TIMEOUT,
            state_worker,
            current_exe: PathBuf::from("vesuvite-launcher"),
            base_cfg: vesuvite_core::Config::default(),
            last_path_inputs,
            frame_stats_since: Instant::now(),
            frames_since_log: 0,
        };

        app.execute_effect(Effect::SpawnPrepare);
        assert!(app.prepare.is_none());
        assert!(!ran_marker.exists());
        assert_eq!(app.model.state.prewarm_stamp, original_stamp);
        assert_eq!(app.model.state.prewarm_attempt, None);
        assert!(matches!(app.model.prewarm, PrewarmJob::Failed { .. }));

        drop(app);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pending_completion_exits_running_and_clears_when_cache_dir_switches() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let old_pipelines = model.paths.cache_dir.join("pipelines");
        model.cache = Probe::Pending;

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 404 });
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(old_pipelines, 0)),
            },
        );
        assert!(!model.prewarm_running());
        assert!(matches!(model.prewarm, PrewarmJob::Idle));
        assert!(model.pending_prewarm_completion.is_some());

        let new_cache_dir = PathBuf::from("/mnt/other/cache-switched");
        let _ = apply(
            &mut model,
            &mut local,
            Event::Picked(PickPurpose::CacheDir, Some(new_cache_dir)),
        );
        assert!(model.pending_prewarm_completion.is_none());
        assert!(!model.prewarm_running());
    }

    #[test]
    fn clean_exit_with_failed_gpu_probe_on_v2_does_not_write_empty_uuid_stamp() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        model
            .inherited_vesuvite_env
            .push(("VSV_VK_PIPELINE_BINARY".to_owned(), OsString::from("0")));
        model.gpu = Probe::Failed("no vulkan".to_owned());
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 505 });
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(model.pending_prewarm_completion.is_some());
        let mut post_probe = model.cache.ready().cloned().unwrap();
        post_probe.probe_gen = model.cache_probe_gen;
        let _ = apply(&mut model, &mut local, Event::Cache(post_probe));
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(model.pending_prewarm_completion.is_none());
        assert!(matches!(model.prewarm, PrewarmJob::Idle));
        assert!(
            model
                .toasts
                .iter()
                .all(|(t, _)| !t.text.contains("Shaders ready"))
        );
    }

    #[test]
    fn stale_cache_report_for_old_folder_does_not_discard_new_folder_completion() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let dir_b = PathBuf::from("/mnt/other/cache-dir-b");
        let pipelines_b = dir_b.join("pipelines");
        let _ = apply(
            &mut model,
            &mut local,
            Event::Picked(PickPurpose::CacheDir, Some(dir_b)),
        );

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 606 });
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(model.cache.ready().unwrap().stores[0].path.clone());
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_b.clone(), 0)),
            },
        );
        assert!(model.pending_prewarm_completion.is_some());
        assert_eq!(model.state.prewarm_stamp, None);

        let mut report_b = model.cache.ready().cloned().unwrap();
        report_b.pipelines_dir = pipelines_b.clone();
        report_b.probe_gen = model.cache_probe_gen;
        let fx = apply(&mut model, &mut local, Event::Cache(report_b));
        assert!(commit_effects(&mut model, &fx));
        assert!(model.pending_prewarm_completion.is_none());
        let stamp = model.state.prewarm_stamp.as_ref().expect("stamp for dir B");
        assert_eq!(stamp.pipelines_dir, pipelines_b);
        assert_eq!(cache_readiness(&model), CacheReadiness::Ready);
    }

    #[test]
    fn failed_gpu_probe_with_epoch_only_v3_store_does_not_stamp_ready() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        model.gpu = Probe::Failed("no vulkan".to_owned());
        if let Probe::Ready(report) = &mut model.cache {
            report.stores[0].records.pipelines = 0;
            report.stores[0].records.epochs = 1;
            report.stores[0].records.valid_records = 1;
        }
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 707 });
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(model.pending_prewarm_completion.is_some());
        let mut post_probe = model.cache.ready().cloned().unwrap();
        post_probe.probe_gen = model.cache_probe_gen;
        let _ = apply(&mut model, &mut local, Event::Cache(post_probe));
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(model.pending_prewarm_completion.is_none());
        assert!(matches!(model.prewarm, PrewarmJob::Idle));
        assert_ne!(cache_readiness(&model), CacheReadiness::Ready);
        assert!(
            model
                .toasts
                .iter()
                .all(|(t, _)| !t.text.contains("Shaders ready"))
        );
    }

    #[test]
    fn clean_exit_with_missing_cache_artifacts_does_not_stamp_or_announce_ready() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 808 });
        let exit_fx = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        assert!(exit_fx.contains(&Effect::ProbeCache { check_locks: true }));
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(matches!(model.prewarm, PrewarmJob::Idle));

        let mut empty_probe = model.cache.ready().cloned().unwrap();
        empty_probe.active_store = None;
        empty_probe.stores.clear();
        empty_probe.driver_caches.clear();
        empty_probe.probe_gen = model.cache_probe_gen;
        let _ = apply(&mut model, &mut local, Event::Cache(empty_probe));
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(model.pending_prewarm_completion.is_none());
        assert!(matches!(model.prewarm, PrewarmJob::Idle));
        assert!(
            model
                .toasts
                .iter()
                .all(|(t, _)| !t.text.contains("Shaders ready"))
        );
    }

    #[test]
    fn pre_exit_cache_probe_cannot_discard_or_prematurely_stamp_completion() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        model.cache_probe_gen = 5;

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 909 });
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        assert_eq!(model.cache_probe_gen, 6);
        assert!(model.pending_prewarm_completion.is_some());

        let mut stale_empty = model.cache.ready().cloned().unwrap();
        stale_empty.active_store = None;
        stale_empty.stores.clear();
        stale_empty.probe_gen = 5;
        let _ = apply(&mut model, &mut local, Event::Cache(stale_empty));
        assert!(model.pending_prewarm_completion.is_some());
        assert_eq!(model.state.prewarm_stamp, None);

        let mut stale_populated = model_fixture().cache.ready().cloned().unwrap();
        stale_populated.probe_gen = 5;
        let _ = apply(&mut model, &mut local, Event::Cache(stale_populated));
        assert!(model.pending_prewarm_completion.is_some());
        assert_eq!(model.state.prewarm_stamp, None);

        let mut real_post_empty = model_fixture().cache.ready().cloned().unwrap();
        real_post_empty.active_store = None;
        real_post_empty.stores.clear();
        real_post_empty.probe_gen = 6;
        let _ = apply(&mut model, &mut local, Event::Cache(real_post_empty));
        assert!(model.pending_prewarm_completion.is_none());
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(matches!(model.prewarm, PrewarmJob::Idle));
    }

    #[test]
    fn busy_post_exit_probe_preserves_pending_completion_until_unlocked_probe() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 910 });
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(model.cache.ready().unwrap().stores[0].path.clone());
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        assert!(model.pending_prewarm_completion.is_some());

        let mut busy_probe = model.cache.ready().cloned().unwrap();
        busy_probe.busy = true;
        busy_probe.probe_gen = model.cache_probe_gen;
        let busy_fx = apply(&mut model, &mut local, Event::Cache(busy_probe));
        assert!(busy_fx.contains(&Effect::ScheduleBusyReprobe));
        assert!(model.pending_prewarm_completion.is_some());
        assert_eq!(model.state.prewarm_stamp, None);

        let mut ready_probe = model_fixture().cache.ready().cloned().unwrap();
        ready_probe.probe_gen = model.cache_probe_gen;
        let ready_fx = apply(&mut model, &mut local, Event::Cache(ready_probe));
        assert!(commit_effects(&mut model, &ready_fx));
        assert!(model.pending_prewarm_completion.is_none());
        assert!(model.state.prewarm_stamp.is_some());
        assert!(matches!(model.prewarm, PrewarmJob::Finished { .. }));
        assert_eq!(cache_readiness(&model), CacheReadiness::Ready);
    }

    #[test]
    fn completion_bound_to_v3_store_dir_rejects_sibling_store_when_target_empty() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let target_store_dir = pipelines_dir.join("pipeline-binaries/cccc3333dddd4444");

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 911 });
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(target_store_dir.clone());
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );

        let mut post_probe = model.cache.ready().cloned().unwrap();
        let mut empty_target = post_probe.stores[0].clone();
        empty_target.dir_name = "cccc3333dddd4444".to_owned();
        empty_target.path = target_store_dir;
        empty_target.records.pipelines = 0;
        empty_target.records.valid_records = 0;
        post_probe.stores.push(empty_target);
        post_probe.probe_gen = model.cache_probe_gen;
        let _ = apply(&mut model, &mut local, Event::Cache(post_probe));
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(model.pending_prewarm_completion.is_none());
        assert!(matches!(model.prewarm, PrewarmJob::Idle));
    }

    #[test]
    fn state_worker_save_sync_timeout_preserves_rollback_on_disk() {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-test-savesync-timeout-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut model = model_fixture();
        stamp_fixture_ready(&mut model);
        let prior_state = model.state.clone();
        launcher_state::save(&dir, &prior_state).unwrap();

        let mut invalidated_state = prior_state.clone();
        invalidated_state.prewarm_stamp = None;
        invalidated_state.prewarm_attempt = Some(new_prewarm_attempt(&model));
        invalidated_state.prewarm_seq = prior_state.prewarm_seq + 1;
        invalidated_state.prewarm_run_id = launcher_state::fresh_prewarm_run_id();

        let ctx = egui::Context::default();
        let (itx, _internal_rx) = mpsc::channel::<InternalEvent>();
        let worker = StateWorker::spawn(InternalTx {
            tx: Arc::new(Mutex::new(itx)),
            ctx,
        });

        let res = worker.save_sync(
            dir.clone(),
            invalidated_state,
            prior_state.prewarm_seq,
            prior_state.prewarm_run_id,
            Duration::ZERO,
        );
        assert!(matches!(res, Err(SaveSyncError::Other(_))));
        assert!(worker.flush(Duration::from_secs(2)));

        let (loaded, outcome) = launcher_state::load(&dir);
        assert_eq!(outcome, launcher_state::LoadOutcome::Loaded);
        assert_eq!(loaded.prewarm_stamp, prior_state.prewarm_stamp);
        assert_eq!(loaded.prewarm_attempt, None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn attempt_checkpoint_remaining_schedules_one_shot_until_saved() {
        let t0 = Instant::now();
        let attempt = PrewarmAttempt {
            done: 5,
            total: 40,
            scope: Some(PipelineScope::Bounded),
            ..PrewarmAttempt::default()
        };
        assert_eq!(
            attempt_checkpoint_remaining(
                Some(&attempt),
                Some((1, 40, Some(PipelineScope::Bounded))),
                Some(t0),
                t0 + Duration::from_secs(4),
            ),
            Some(Duration::from_secs(6))
        );
        assert_eq!(
            attempt_checkpoint_remaining(
                Some(&attempt),
                Some((5, 40, Some(PipelineScope::Bounded))),
                Some(t0),
                t0 + Duration::from_secs(4),
            ),
            None
        );
        assert_eq!(
            attempt_checkpoint_remaining(
                Some(&attempt),
                Some((5, 40, Some(PipelineScope::Full))),
                Some(t0),
                t0 + Duration::from_secs(4),
            ),
            Some(Duration::from_secs(6))
        );
        assert_eq!(
            attempt_checkpoint_remaining(
                Some(&attempt),
                Some((1, 40, Some(PipelineScope::Bounded))),
                Some(t0),
                t0 + ATTEMPT_CHECKPOINT_INTERVAL,
            ),
            Some(Duration::ZERO)
        );
    }

    #[test]
    fn prewarm_started_clears_existing_stamp_so_cancel_cannot_fall_back() {
        let mut model = model_fixture();
        stamp_fixture_ready(&mut model);
        assert_eq!(cache_readiness(&model), CacheReadiness::Ready);
        let mut local = UiLocal::default();

        let start_fx = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 77 });
        assert!(start_fx.contains(&Effect::SaveState));
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(model.state.prewarm_attempt.is_some());

        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmProgress(progress_with(5, 20)),
        );
        let cancel_fx = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(None, false, true),
                summary: None,
            },
        );
        assert!(cancel_fx.contains(&Effect::SaveState));
        assert_eq!(model.state.prewarm_stamp, None);
        assert_eq!(
            cache_readiness(&model),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::Incomplete {
                    progress: Some((5, 20)),
                },
            }
        );
    }

    #[test]
    fn prewarm_exit_success_without_summary_does_not_stamp_or_clear_attempt() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 11 });
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmProgress(progress_with(12, 30)),
        );

        let effects = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: None,
            },
        );
        assert!(effects.contains(&Effect::SaveState));
        assert!(effects.contains(&Effect::ProbeCache { check_locks: true }));
        assert!(effects.contains(&Effect::Recompute));
        assert_eq!(model.state.prewarm_stamp, None);
        let attempt = model.state.prewarm_attempt.as_ref().expect("attempt kept");
        assert_eq!((attempt.done, attempt.total), (12, 30));
        match &model.prewarm {
            PrewarmJob::Failed {
                error,
                summary,
                exit,
            } => {
                assert!(
                    error.contains("without a completion summary"),
                    "unexpected error: {error}"
                );
                assert!(summary.is_none());
                assert_eq!(exit.map(|e| e.success), Some(true));
            }
            other => panic!("expected PrewarmJob::Failed, got {other:?}"),
        }
        assert_eq!(
            cache_readiness(&model),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::Incomplete {
                    progress: Some((12, 30)),
                },
            }
        );
    }

    #[test]
    fn prewarm_stamp_uses_launch_identity_despite_mid_run_env_and_cache_dir_change() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);

        let launch_pipelines = model.paths.cache_dir.join("pipelines");
        let launch_fp = model.env.fingerprint();
        let launch_gpu = model.gpu.ready().cloned().unwrap();
        let launch_cache = model.cache.ready().cloned().unwrap();

        model.gpu = Probe::Pending;
        model.cache = Probe::Pending;
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 33 });
        let initial_attempt = model.state.prewarm_attempt.as_ref().unwrap();
        assert_eq!(initial_attempt.pipelines_dir, launch_pipelines);
        assert_eq!(initial_attempt.env_fingerprint, launch_fp);
        assert!(initial_attempt.pipeline_cache_uuid_hex.is_empty());
        assert_eq!(initial_attempt.catalog_len, 0);
        model.state.prewarm_attempt.as_mut().unwrap().engine = Some(launch_cache.engine.clone());

        let gpu_fx = apply(&mut model, &mut local, Event::Gpu(Ok(launch_gpu)));
        assert!(gpu_fx.contains(&Effect::SaveState));
        let cache_fx = apply(&mut model, &mut local, Event::Cache(launch_cache.clone()));
        assert!(cache_fx.contains(&Effect::SaveState));
        let backfilled = model.state.prewarm_attempt.as_ref().unwrap();
        assert_eq!(
            backfilled.pipeline_cache_uuid_hex,
            "0123456789abcdef0123456789abcdef"
        );
        assert_eq!(
            (backfilled.catalog_len, backfilled.catalog_modified_unix),
            (65536, 1_700_000_050)
        );

        let new_cache_dir = PathBuf::from("/mnt/other/cache-moved");
        let _ = apply(
            &mut model,
            &mut local,
            Event::Picked(PickPurpose::CacheDir, Some(new_cache_dir.clone())),
        );
        model
            .inherited_vesuvite_env
            .push(("VSV_VK_PIPELINE_CACHE".to_owned(), OsString::from("1")));
        recompute(&mut model);
        assert_ne!(model.env.fingerprint(), launch_fp);
        assert_eq!(model.paths.cache_dir, new_cache_dir);

        let mut summary = sample_summary(PathBuf::new(), 0);
        summary.pipelines_dir = PathBuf::new();
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(launch_cache.stores[0].path.clone());
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(summary),
            },
        );
        let mut launch_cache = launch_cache;
        launch_cache.probe_gen = model.cache_probe_gen;
        let fx = apply(&mut model, &mut local, Event::Cache(launch_cache));
        assert!(commit_effects(&mut model, &fx));

        let stamp = model.state.prewarm_stamp.as_ref().expect("stamp written");
        assert_eq!(stamp.pipelines_dir, launch_pipelines);
        assert_eq!(stamp.env_fingerprint, launch_fp);
        assert_eq!(
            stamp.pipeline_cache_uuid_hex,
            "0123456789abcdef0123456789abcdef"
        );
        assert_eq!((stamp.catalog_len, stamp.catalog_modified_unix), (65536, 1_700_000_050));
    }

    #[test]
    fn should_checkpoint_attempt_throttles_and_detects_progress() {
        let t0 = Instant::now();
        assert!(!should_checkpoint_attempt(None, None, None, t0));

        let mut attempt = PrewarmAttempt {
            done: 0,
            total: 0,
            ..PrewarmAttempt::default()
        };
        assert!(!should_checkpoint_attempt(Some(&attempt), None, None, t0));

        attempt.done = 5;
        attempt.total = 40;
        assert!(should_checkpoint_attempt(Some(&attempt), None, None, t0));
        assert!(!should_checkpoint_attempt(
            Some(&attempt),
            Some((5, 40, None)),
            Some(t0),
            t0 + Duration::from_secs(20),
        ));

        attempt.done = 10;
        assert!(!should_checkpoint_attempt(
            Some(&attempt),
            Some((5, 40, None)),
            Some(t0),
            t0 + Duration::from_secs(9),
        ));
        assert!(should_checkpoint_attempt(
            Some(&attempt),
            Some((5, 40, None)),
            Some(t0),
            t0 + ATTEMPT_CHECKPOINT_INTERVAL,
        ));
    }

    #[test]
    fn shutdown_drains_queued_prewarm_progress_and_exit_before_saving_state() {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-test-app-shutdown-drain-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let ctx = egui::Context::default();
        let (tx, rx) = mpsc::channel::<Event>();
        let prewarm_lines = Arc::new(Mutex::new(VecDeque::new()));
        let sink: Sink = Arc::new(RepaintSink {
            tx: Mutex::new(tx),
            prewarm_lines: Arc::clone(&prewarm_lines),
            ctx: ctx.clone(),
        });
        let (itx, internal_rx) = mpsc::channel::<InternalEvent>();
        let internal_tx = InternalTx {
            tx: Arc::new(Mutex::new(itx)),
            ctx: ctx.clone(),
        };

        let mut model = model_fixture();
        recompute(&mut model);
        let last_path_inputs = path_inputs(&model.state);
        let settings_worker = SettingsWorker::spawn(Arc::clone(&sink));
        let state_worker = StateWorker::spawn(internal_tx.clone());
        let mut app = App {
            model,
            local: UiLocal::default(),
            rx,
            prewarm_lines: Arc::clone(&prewarm_lines),
            sink: Arc::clone(&sink),
            ctx,
            prepare: None,
            prepare_identity: None,
            last_attempt_checkpoint: None,
            last_attempt_checkpoint_at: None,
            busy_reprobe_at: None,
            prewarm_lease: None,
            game: None,
            state_dir: Some(dir.clone()),
            internal_rx,
            internal_tx,
            cache_probe_in_flight: Arc::new(AtomicBool::new(false)),
            cache_probe_pending: Arc::new(Mutex::new(None)),
            settings_worker,
            settings_flush_timeout: SETTINGS_FLUSH_TIMEOUT,
            state_worker,
            current_exe: PathBuf::from("vesuvite-launcher"),
            base_cfg: vesuvite_core::Config::default(),
            last_path_inputs,
            frame_stats_since: Instant::now(),
            frames_since_log: 0,
        };

        sink.send(Event::PrewarmStarted { pid: 505 });
        sink.send(Event::PrewarmLine(LogLine {
            stream: LogStream::Stderr,
            level: LogLevel::Info,
            text: "compiling shaders".to_owned(),
        }));
        sink.send(Event::PrewarmProgress(progress_with(18, 40)));
        sink.send(Event::PrewarmExited {
            exit: exit_info(None, false, true),
            summary: None,
        });

        app.shutdown();

        assert!(matches!(app.model.prewarm, PrewarmJob::Paused { .. }));
        assert_eq!(app.model.prewarm_log.len(), 1);
        assert!(prewarm_lines.lock().unwrap().is_empty());

        let (loaded, outcome) = launcher_state::load(&dir);
        assert_eq!(outcome, launcher_state::LoadOutcome::Loaded);
        let saved_attempt = loaded
            .prewarm_attempt
            .expect("prewarm attempt saved from drained events");
        assert_eq!((saved_attempt.done, saved_attempt.total), (18, 40));
        assert_eq!(loaded.prewarm_stamp, None);

        drop(app);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v3_completion_without_run_bound_store_cannot_certify_sibling_store() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 912 });
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmProgress(progress_with(10, 10)),
        );
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        assert!(model.pending_prewarm_completion.is_some());

        let mut post_probe = model.cache.ready().cloned().unwrap();
        post_probe.probe_gen = model.cache_probe_gen;
        let _ = apply(&mut model, &mut local, Event::Cache(post_probe));
        assert!(model.pending_prewarm_completion.is_none());
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(matches!(model.prewarm, PrewarmJob::Idle));
        assert_ne!(cache_readiness(&model), CacheReadiness::Ready);
        assert!(
            model
                .toasts
                .iter()
                .all(|(t, _)| !t.text.contains("Shaders ready"))
        );
    }

    #[test]
    fn busy_post_exit_probe_without_catalog_preserves_pending_completion() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let store_dir = model.cache.ready().unwrap().stores[0].path.clone();

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 913 });
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(store_dir);
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        assert!(model.pending_prewarm_completion.is_some());

        let mut busy_no_cat = model.cache.ready().cloned().unwrap();
        busy_no_cat.busy = true;
        busy_no_cat.catalog = None;
        busy_no_cat.probe_gen = model.cache_probe_gen;
        let busy_fx = apply(&mut model, &mut local, Event::Cache(busy_no_cat));
        assert!(busy_fx.contains(&Effect::ScheduleBusyReprobe));
        assert!(model.pending_prewarm_completion.is_some());
        assert!(model.state.prewarm_attempt.is_some());
        assert_eq!(model.state.prewarm_stamp, None);

        let mut ready_probe = model_fixture().cache.ready().cloned().unwrap();
        ready_probe.probe_gen = model.cache_probe_gen;
        let ready_fx = apply(&mut model, &mut local, Event::Cache(ready_probe));
        assert!(commit_effects(&mut model, &ready_fx));
        assert!(model.pending_prewarm_completion.is_none());
        assert!(model.state.prewarm_stamp.is_some());
        assert!(matches!(model.prewarm, PrewarmJob::Finished { .. }));
        assert_eq!(cache_readiness(&model), CacheReadiness::Ready);
    }

    #[cfg(unix)]
    #[test]
    fn spawn_prepare_aborts_on_prewarm_seq_conflict_without_spawning() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!(
            "vesuvite-test-prespawn-seq-conflict-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let state_dir = dir.join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let ran_marker = dir.join("child-ran");
        let script = dir.join("fake-vesuvite.sh");
        fs::write(
            &script,
            format!("#!/bin/sh\ntouch '{}'\n", ran_marker.display()),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let ctx = egui::Context::default();
        let (tx, rx) = mpsc::channel::<Event>();
        let prewarm_lines = Arc::new(Mutex::new(VecDeque::new()));
        let sink: Sink = Arc::new(RepaintSink {
            tx: Mutex::new(tx),
            prewarm_lines: Arc::clone(&prewarm_lines),
            ctx: ctx.clone(),
        });
        let (itx, internal_rx) = mpsc::channel::<InternalEvent>();
        let internal_tx = InternalTx {
            tx: Arc::new(Mutex::new(itx)),
            ctx: ctx.clone(),
        };

        let mut model = model_fixture();
        model.paths.vesuvite_exe = Some(script);
        model.paths.vesuvite_root = Some(dir.clone());
        stamp_fixture_ready(&mut model);
        model.state.prewarm_seq = 5;
        model.state.prewarm_run_id = 55;
        launcher_state::save(&state_dir, &model.state).unwrap();
        let disk_stamp = model.state.prewarm_stamp.clone();

        model.state.prewarm_seq = 1;
        model.state.prewarm_run_id = 11;
        let last_path_inputs = path_inputs(&model.state);
        let settings_worker = SettingsWorker::spawn(Arc::clone(&sink));
        let state_worker = StateWorker::spawn(internal_tx.clone());
        let mut app = App {
            model,
            local: UiLocal::default(),
            rx,
            prewarm_lines,
            sink,
            ctx,
            prepare: None,
            prepare_identity: None,
            last_attempt_checkpoint: None,
            last_attempt_checkpoint_at: None,
            busy_reprobe_at: None,
            prewarm_lease: None,
            game: None,
            state_dir: Some(state_dir.clone()),
            internal_rx,
            internal_tx,
            cache_probe_in_flight: Arc::new(AtomicBool::new(false)),
            cache_probe_pending: Arc::new(Mutex::new(None)),
            settings_worker,
            settings_flush_timeout: SETTINGS_FLUSH_TIMEOUT,
            state_worker,
            current_exe: PathBuf::from("vesuvite-launcher"),
            base_cfg: vesuvite_core::Config::default(),
            last_path_inputs,
            frame_stats_since: Instant::now(),
            frames_since_log: 0,
        };

        app.execute_effect(Effect::SpawnPrepare);
        assert!(app.prepare.is_none());
        assert!(!ran_marker.exists());
        assert!(matches!(app.model.prewarm, PrewarmJob::Failed { .. }));
        assert_eq!(app.model.state.prewarm_seq, 5);
        assert_eq!(app.model.state.prewarm_run_id, 55);
        assert_eq!(app.model.state.prewarm_stamp, disk_stamp);

        let (loaded, outcome) = launcher_state::load(&state_dir);
        assert_eq!(outcome, launcher_state::LoadOutcome::Loaded);
        assert_eq!(loaded.prewarm_seq, 5);
        assert_eq!(loaded.prewarm_run_id, 55);
        assert_eq!(loaded.prewarm_stamp, disk_stamp);
        assert_eq!(loaded.prewarm_attempt, None);

        app.execute_effect(Effect::SpawnPrepare);
        assert!(app.prepare.is_some());
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut exited = false;
        while Instant::now() < deadline {
            if let Ok(ev) = app.rx.recv_timeout(Duration::from_millis(50))
                && matches!(ev, Event::PrewarmExited { .. })
            {
                exited = true;
                break;
            }
        }
        assert!(exited, "retry after conflict refresh spawned and exited");
        app.prepare = None;
        assert!(ran_marker.exists());
        assert_eq!(app.model.state.prewarm_seq, 6);
        assert_ne!(app.model.state.prewarm_run_id, 55);

        drop(app);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn partially_persisted_v3_run_cannot_certify_shaders_ready() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let store_dir = model.cache.ready().unwrap().stores[0].path.clone();

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 920 });
        let mut prog = progress_with(100, 100);
        prog.v3_store_dir = Some(store_dir);
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));
        let mut partial_summary = sample_summary(pipelines_dir, 0);
        partial_summary.compute.total = 100;
        partial_summary.compute.compiled = 100;
        partial_summary.compute.persisted = 1;
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(partial_summary),
            },
        );
        let mut post_probe = model.cache.ready().cloned().unwrap();
        post_probe.probe_gen = model.cache_probe_gen;
        let fx = apply(&mut model, &mut local, Event::Cache(post_probe));
        assert!(!commit_effects(&mut model, &fx));
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(matches!(model.prewarm, PrewarmJob::Idle));
        assert_ne!(cache_readiness(&model), CacheReadiness::Ready);
    }

    #[test]
    fn sibling_locked_store_does_not_block_unlocked_target_completion() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let target_store = model.cache.ready().unwrap().stores[0].clone();

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 921 });
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(target_store.path.clone());
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );

        let mut report = model.cache.ready().cloned().unwrap();
        let mut locked_sibling = target_store.clone();
        locked_sibling.dir_name = "ffff0000eeee1111".to_owned();
        locked_sibling.path = report
            .pipelines_dir
            .join("pipeline-binaries/ffff0000eeee1111");
        locked_sibling.locked = Some(true);
        report.stores[0].locked = Some(false);
        report.stores.push(locked_sibling);
        report.busy = true;
        report.probe_gen = model.cache_probe_gen;

        let fx = apply(&mut model, &mut local, Event::Cache(report));
        assert!(commit_effects(&mut model, &fx));
        assert!(model.pending_prewarm_completion.is_none());
        assert!(model.state.prewarm_stamp.is_some());
        assert!(matches!(model.prewarm, PrewarmJob::Finished { .. }));
        assert_eq!(cache_readiness(&model), CacheReadiness::Ready);
    }

    #[test]
    fn zero_work_with_existing_catalog_does_not_claim_catalog_missing() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 922 });
        let zero_summary = PrewarmSummary {
            pipelines_dir: model.paths.cache_dir.join("pipelines"),
            provenance: "default".to_owned(),
            ..PrewarmSummary::default()
        };
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(zero_summary),
            },
        );
        let mut post_probe = model.cache.ready().cloned().unwrap();
        post_probe.probe_gen = model.cache_probe_gen;
        let _ = apply(&mut model, &mut local, Event::Cache(post_probe));
        assert_eq!(model.state.prewarm_stamp, None);
        assert_eq!(model.state.prewarm_attempt, None);
        assert!(
            model
                .toasts
                .iter()
                .all(|(t, _)| !t.text.contains("No shader catalog found yet"))
        );
        assert!(
            model
                .toasts
                .iter()
                .all(|(t, _)| !t.text.contains("Shaders ready"))
        );
    }

    #[test]
    fn spawn_failure_rollback_restores_prior_owner_without_displacing_active_run() {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-test-rollback-owner-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let state_dir = dir.join("state");
        fs::create_dir_all(&state_dir).unwrap();

        let mut owner_a = model_fixture();
        let run_a = launcher_state::fresh_prewarm_run_id();
        owner_a.state.prewarm_seq = 2;
        owner_a.state.prewarm_run_id = run_a;
        owner_a.state.prewarm_stamp = None;
        owner_a.state.prewarm_attempt = Some(PrewarmAttempt {
            pipelines_dir: owner_a.paths.cache_dir.join("pipelines"),
            done: 15,
            total: 100,
            ..PrewarmAttempt::default()
        });
        launcher_state::save(&state_dir, &owner_a.state).unwrap();

        let ctx = egui::Context::default();
        let (tx, rx) = mpsc::channel::<Event>();
        let prewarm_lines = Arc::new(Mutex::new(VecDeque::new()));
        let sink: Sink = Arc::new(RepaintSink {
            tx: Mutex::new(tx),
            prewarm_lines: Arc::clone(&prewarm_lines),
            ctx: ctx.clone(),
        });
        let (itx, internal_rx) = mpsc::channel::<InternalEvent>();
        let internal_tx = InternalTx {
            tx: Arc::new(Mutex::new(itx)),
            ctx: ctx.clone(),
        };

        let mut model_b = model_fixture();
        model_b.state = launcher_state::load(&state_dir).0;
        model_b.paths.vesuvite_exe = Some(dir.join("definitely-missing-vesuvite-binary"));
        model_b.paths.vesuvite_root = Some(dir.clone());
        let last_path_inputs = path_inputs(&model_b.state);
        let settings_worker = SettingsWorker::spawn(Arc::clone(&sink));
        let state_worker = StateWorker::spawn(internal_tx.clone());
        let mut app_b = App {
            model: model_b,
            local: UiLocal::default(),
            rx,
            prewarm_lines,
            sink,
            ctx,
            prepare: None,
            prepare_identity: None,
            last_attempt_checkpoint: None,
            last_attempt_checkpoint_at: None,
            busy_reprobe_at: None,
            prewarm_lease: None,
            game: None,
            state_dir: Some(state_dir.clone()),
            internal_rx,
            internal_tx,
            cache_probe_in_flight: Arc::new(AtomicBool::new(false)),
            cache_probe_pending: Arc::new(Mutex::new(None)),
            settings_worker,
            settings_flush_timeout: SETTINGS_FLUSH_TIMEOUT,
            state_worker,
            current_exe: PathBuf::from("vesuvite-launcher"),
            base_cfg: vesuvite_core::Config::default(),
            last_path_inputs,
            frame_stats_since: Instant::now(),
            frames_since_log: 0,
        };

        let lease_a = launcher_state::try_acquire_prewarm_lease(&state_dir)
            .unwrap()
            .expect("owner A holds active prewarm lease");

        app_b.execute_effect(Effect::SpawnPrepare);
        assert!(app_b.prepare.is_none());
        assert!(matches!(app_b.model.prewarm, PrewarmJob::Failed { .. }));

        let (loaded, outcome) = launcher_state::load(&state_dir);
        assert_eq!(outcome, launcher_state::LoadOutcome::Loaded);
        assert_eq!(loaded.prewarm_seq, 2);
        assert_eq!(loaded.prewarm_run_id, run_a);
        assert_eq!(loaded.prewarm_attempt, owner_a.state.prewarm_attempt);

        owner_a.state.prewarm_seq = 3;
        owner_a.state.prewarm_attempt.as_mut().unwrap().done = 50;
        launcher_state::save(&state_dir, &owner_a.state).unwrap();
        let (after_a, _) = launcher_state::load(&state_dir);
        assert_eq!(after_a.prewarm_attempt.as_ref().unwrap().done, 50);

        drop(lease_a);
        app_b.model.state = after_a.clone();
        app_b.execute_effect(Effect::SpawnPrepare);
        assert!(app_b.prepare.is_none());
        assert!(matches!(app_b.model.prewarm, PrewarmJob::Failed { .. }));
        let (rolled_back, _) = launcher_state::load(&state_dir);
        assert_eq!(rolled_back.prewarm_attempt, after_a.prewarm_attempt);
        assert_eq!(rolled_back.prewarm_stamp, after_a.prewarm_stamp);
        assert!(rolled_back.prewarm_seq > 4);
        assert_ne!(rolled_back.prewarm_run_id, 0);

        let mut stale_provisional = after_a.clone();
        stale_provisional.prewarm_seq = 4;
        stale_provisional.prewarm_run_id = launcher_state::fresh_prewarm_run_id();
        stale_provisional.prewarm_attempt.as_mut().unwrap().done = 0;
        launcher_state::save(&state_dir, &stale_provisional).unwrap();
        let (after_stale, _) = launcher_state::load(&state_dir);
        assert_eq!(after_stale.prewarm_seq, rolled_back.prewarm_seq);
        assert_eq!(after_stale.prewarm_run_id, rolled_back.prewarm_run_id);
        assert_eq!(after_stale.prewarm_attempt.as_ref().unwrap().done, 50);

        drop(app_b);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn displaced_completion_write_conflicts_and_does_not_announce_ready() {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-test-displaced-completion-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let state_dir = dir.join("state");
        fs::create_dir_all(&state_dir).unwrap();

        let run_a = launcher_state::fresh_prewarm_run_id();
        let run_b = launcher_state::fresh_prewarm_run_id();

        let ctx = egui::Context::default();
        let (tx, rx) = mpsc::channel::<Event>();
        let prewarm_lines = Arc::new(Mutex::new(VecDeque::new()));
        let sink: Sink = Arc::new(RepaintSink {
            tx: Mutex::new(tx),
            prewarm_lines: Arc::clone(&prewarm_lines),
            ctx: ctx.clone(),
        });
        let (itx, internal_rx) = mpsc::channel::<InternalEvent>();
        let internal_tx = InternalTx {
            tx: Arc::new(Mutex::new(itx)),
            ctx: ctx.clone(),
        };

        let mut model_a = model_fixture();
        recompute(&mut model_a);
        let pipelines_dir = model_a.paths.cache_dir.join("pipelines");
        let store_dir = model_a.cache.ready().unwrap().stores[0].path.clone();
        model_a.state.prewarm_seq = 2;
        model_a.state.prewarm_run_id = run_a;
        let last_path_inputs = path_inputs(&model_a.state);
        let settings_worker = SettingsWorker::spawn(Arc::clone(&sink));
        let state_worker = StateWorker::spawn(internal_tx.clone());
        let mut app_a = App {
            model: model_a,
            local: UiLocal::default(),
            rx,
            prewarm_lines,
            sink,
            ctx,
            prepare: None,
            prepare_identity: None,
            last_attempt_checkpoint: None,
            last_attempt_checkpoint_at: None,
            busy_reprobe_at: None,
            prewarm_lease: None,
            game: None,
            state_dir: Some(state_dir.clone()),
            internal_rx,
            internal_tx,
            cache_probe_in_flight: Arc::new(AtomicBool::new(false)),
            cache_probe_pending: Arc::new(Mutex::new(None)),
            settings_worker,
            settings_flush_timeout: SETTINGS_FLUSH_TIMEOUT,
            state_worker,
            current_exe: PathBuf::from("vesuvite-launcher"),
            base_cfg: vesuvite_core::Config::default(),
            last_path_inputs,
            frame_stats_since: Instant::now(),
            frames_since_log: 0,
        };

        let mut disk_b = app_a.model.state.clone();
        disk_b.prewarm_seq = 3;
        disk_b.prewarm_run_id = run_b;
        disk_b.prewarm_stamp = None;
        disk_b.prewarm_attempt = Some(PrewarmAttempt {
            pipelines_dir: pipelines_dir.clone(),
            done: 5,
            total: 40,
            ..PrewarmAttempt::default()
        });
        launcher_state::save(&state_dir, &disk_b).unwrap();

        let commit = PrewarmCompletionCommit {
            stamp: PrewarmStamp {
                pipeline_cache_uuid_hex: "0123456789abcdef0123456789abcdef".to_owned(),
                driver_info: "580.95.05".to_owned(),
                env_fingerprint: app_a.model.env.fingerprint(),
                catalog_len: 65536,
                catalog_modified_unix: 1_700_000_050,
                finished_unix: 1_700_000_200,
                pipelines_dir: pipelines_dir.clone(),
                v3_store_dir: Some(store_dir),
                v3_store_identity: Some(fixture_v3_identity()),
                engine: Some(EngineFingerprint::test_fixture(
                    "ui-fixture",
                    ShaderReplaceFlavor::Standard,
                )),
                shader_gen: None,
                scope: None,
            },
            summary: sample_summary(pipelines_dir, 0),
            expected_seq: 2,
            expected_run_id: run_a,
            check_locks: true,
        };
        app_a.execute_effect(Effect::CommitPrewarmCompletion(Box::new(commit)));

        assert!(matches!(app_a.model.prewarm, PrewarmJob::Idle));
        assert_eq!(app_a.model.state.prewarm_stamp, None);
        assert_eq!(app_a.model.state.prewarm_run_id, run_b);
        assert_eq!(app_a.model.state.prewarm_attempt, disk_b.prewarm_attempt);
        assert!(
            app_a
                .model
                .toasts
                .iter()
                .all(|(t, _)| !t.text.contains("Shaders ready"))
        );

        let (loaded, _) = launcher_state::load(&state_dir);
        assert_eq!(loaded.prewarm_seq, 3);
        assert_eq!(loaded.prewarm_run_id, run_b);
        assert_eq!(loaded.prewarm_stamp, None);
        assert_eq!(loaded.prewarm_attempt, disk_b.prewarm_attempt);

        drop(app_a);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn completion_rejects_store_replaced_between_exit_and_post_probe() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let store_dir = model.cache.ready().unwrap().stores[0].path.clone();

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 930 });
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(store_dir);
        prog.v3_store_identity = Some(crate::model::StoreIdentity {
            created_unix: 1_700_000_000,
            file_id: Some((1, 100)),
        });
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );

        let mut replaced_probe = model.cache.ready().cloned().unwrap();
        replaced_probe.stores[0].file_id = Some((1, 200));
        replaced_probe.probe_gen = model.cache_probe_gen;
        let fx = apply(&mut model, &mut local, Event::Cache(replaced_probe));
        assert!(!commit_effects(&mut model, &fx));
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(matches!(model.prewarm, PrewarmJob::Idle));
        assert_ne!(cache_readiness(&model), CacheReadiness::Ready);
    }

    #[test]
    fn unchecked_post_exit_probe_while_game_running_never_certifies_completion() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let store_dir = model.cache.ready().unwrap().stores[0].path.clone();

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 931 });
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(store_dir);
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );

        let mut unchecked_probe = model.cache.ready().cloned().unwrap();
        unchecked_probe.locks_checked = false;
        unchecked_probe.stores[0].locked = None;
        unchecked_probe.busy = false;
        unchecked_probe.probe_gen = model.cache_probe_gen;
        let fx = apply(&mut model, &mut local, Event::Cache(unchecked_probe));
        assert!(fx.contains(&Effect::ScheduleBusyReprobe));
        assert!(!commit_effects(&mut model, &fx));
        assert!(model.pending_prewarm_completion.is_some());
        assert_eq!(model.state.prewarm_stamp, None);

        let mut checked_probe = model_fixture().cache.ready().cloned().unwrap();
        checked_probe.probe_gen = model.cache_probe_gen;
        let checked_fx = apply(&mut model, &mut local, Event::Cache(checked_probe));
        assert!(commit_effects(&mut model, &checked_fx));
        assert!(model.pending_prewarm_completion.is_none());
        assert!(model.state.prewarm_stamp.is_some());
        assert_eq!(cache_readiness(&model), CacheReadiness::Ready);
    }

    fn engine_fp_with_digest(tag: &str) -> EngineFingerprint {
        EngineFingerprint::test_fixture(tag, ShaderReplaceFlavor::Unknown)
    }

    #[test]
    fn completed_prepare_commits_stamp_with_launched_engine() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        stamp_fixture_ready(&mut model);
        let engine_old = engine_fp_with_digest("engine-old");
        let engine_new = engine_fp_with_digest("engine-new");
        model.state.prewarm_stamp.as_mut().unwrap().engine = Some(engine_old);
        if let Probe::Ready(cache) = &mut model.cache {
            cache.engine = engine_new.clone();
        }
        recompute(&mut model);
        assert_eq!(
            cache_readiness(&model),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EngineUpdated,
            }
        );

        assert_eq!(
            reduce(&mut model, &mut local, Action::Play),
            vec![Effect::SpawnPrepare]
        );
        assert_eq!(model.screen, Screen::Shaders);

        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let store_dir = model.cache.ready().unwrap().stores[0].path.clone();
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 940 });
        assert_eq!(
            model
                .state
                .prewarm_attempt
                .as_ref()
                .and_then(|a| a.engine.as_ref()),
            Some(&engine_new)
        );
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(store_dir);
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        assert_eq!(
            model
                .pending_prewarm_completion
                .as_ref()
                .and_then(|p| p.engine.as_ref()),
            Some(&engine_new)
        );

        let mut post_probe = model.cache.ready().cloned().unwrap();
        post_probe.engine = engine_new.clone();
        post_probe.probe_gen = model.cache_probe_gen;
        let fx = apply(&mut model, &mut local, Event::Cache(post_probe));
        assert!(commit_effects(&mut model, &fx));
        assert_eq!(
            model
                .state
                .prewarm_stamp
                .as_ref()
                .and_then(|s| s.engine.as_ref()),
            Some(&engine_new)
        );
        assert_eq!(model.state.prewarm_attempt, None);
        assert!(matches!(model.prewarm, PrewarmJob::Finished { .. }));
        assert_eq!(cache_readiness(&model), CacheReadiness::Ready);
    }

    #[test]
    fn engine_changed_during_prepare_does_not_commit_ready() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        let engine_a = EngineFingerprint::test_fixture("engine-a", ShaderReplaceFlavor::Standard);
        let engine_b = EngineFingerprint::test_fixture("engine-b", ShaderReplaceFlavor::Standard);
        assert!(!engine_a.same_cache_compat(&engine_b));
        assert!(!engine_a.same_executable(&engine_b));
        if let Probe::Ready(cache) = &mut model.cache {
            cache.engine = engine_a.clone();
        }
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let store_dir = model.cache.ready().unwrap().stores[0].path.clone();

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 941 });
        assert_eq!(
            model
                .state
                .prewarm_attempt
                .as_ref()
                .and_then(|a| a.engine.as_ref()),
            Some(&engine_a)
        );
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(store_dir);
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        assert_eq!(
            model
                .pending_prewarm_completion
                .as_ref()
                .and_then(|p| p.engine.as_ref()),
            Some(&engine_a)
        );

        let mut post_probe = model.cache.ready().cloned().unwrap();
        post_probe.engine = engine_b;
        post_probe.probe_gen = model.cache_probe_gen;
        let fx = apply(&mut model, &mut local, Event::Cache(post_probe));
        assert!(!commit_effects(&mut model, &fx));
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(model.pending_prewarm_completion.is_none());
        assert!(matches!(model.prewarm, PrewarmJob::Idle));
        assert_eq!(
            model
                .state
                .prewarm_attempt
                .as_ref()
                .and_then(|a| a.engine.as_ref()),
            Some(&engine_a)
        );
        assert_eq!(
            cache_readiness(&model),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EngineUpdated,
            }
        );
        assert!(
            model
                .toasts
                .iter()
                .all(|(t, _)| !t.text.contains("Shaders ready"))
        );
    }

    #[test]
    fn prewarm_started_keeps_spawn_engine_on_attempt() {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-test-spawn-engine-attempt-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let vesuvite_bin = dir.join(cli::vesuvite_file_name());
        fs::write(&vesuvite_bin, b"fake-vesuvite-binary-v1").unwrap();

        let ctx = egui::Context::default();
        let (tx, rx) = mpsc::channel::<Event>();
        let prewarm_lines = Arc::new(Mutex::new(VecDeque::new()));
        let sink: Sink = Arc::new(RepaintSink {
            tx: Mutex::new(tx),
            prewarm_lines: Arc::clone(&prewarm_lines),
            ctx: ctx.clone(),
        });
        let (itx, internal_rx) = mpsc::channel::<InternalEvent>();
        let internal_tx = InternalTx {
            tx: Arc::new(Mutex::new(itx)),
            ctx: ctx.clone(),
        };

        let mut model = model_fixture();
        model.paths.vesuvite_exe = Some(vesuvite_bin.clone());
        model.paths.vesuvite_root = Some(dir.clone());
        recompute(&mut model);
        let title = model.title.clone().expect("fixture title");
        let launched_env = model.env.clone();
        let captured = PrewarmJobIdentity::capture(&model, &title, &launched_env, &vesuvite_bin);
        let spawn_engine = captured.engine.clone();
        assert!(
            spawn_engine
                .vesuvite
                .as_ref()
                .is_some_and(|f| f.blake3_hex.len() == 64 && f.blake3_hex != "unreadable")
        );

        let other_engine = engine_fp_with_digest("later-binary-v2");
        assert!(!spawn_engine.same_executable(&other_engine));
        model.cache = Probe::Pending;
        let last_path_inputs = path_inputs(&model.state);
        let settings_worker = SettingsWorker::spawn(Arc::clone(&sink));
        let state_worker = StateWorker::spawn(internal_tx.clone());
        let mut app = App {
            model,
            local: UiLocal::default(),
            rx,
            prewarm_lines,
            sink,
            ctx,
            prepare: None,
            prepare_identity: Some(captured),
            last_attempt_checkpoint: None,
            last_attempt_checkpoint_at: None,
            busy_reprobe_at: None,
            prewarm_lease: None,
            game: None,
            state_dir: None,
            internal_rx,
            internal_tx,
            cache_probe_in_flight: Arc::new(AtomicBool::new(false)),
            cache_probe_pending: Arc::new(Mutex::new(None)),
            settings_worker,
            settings_flush_timeout: SETTINGS_FLUSH_TIMEOUT,
            state_worker,
            current_exe: PathBuf::from("vesuvite-launcher"),
            base_cfg: vesuvite_core::Config::default(),
            last_path_inputs,
            frame_stats_since: Instant::now(),
            frames_since_log: 0,
        };

        let _ = app.apply_event_in_app(Event::PrewarmStarted { pid: 942 });
        assert_eq!(
            app.model
                .state
                .prewarm_attempt
                .as_ref()
                .and_then(|a| a.engine.as_ref()),
            Some(&spawn_engine)
        );

        let mut later_report = model_fixture().cache.ready().cloned().unwrap();
        later_report.engine = other_engine;
        let _ = app.apply_event_in_app(Event::Cache(later_report));
        assert_eq!(
            app.prepare_identity.as_ref().map(|id| &id.engine),
            Some(&spawn_engine)
        );
        assert_eq!(
            app.model
                .state
                .prewarm_attempt
                .as_ref()
                .and_then(|a| a.engine.as_ref()),
            Some(&spawn_engine)
        );

        drop(app);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn play_while_cache_pending_waits_and_routes_legacy_stamp_to_prewarm() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        stamp_fixture_ready(&mut model);
        model.state.prewarm_stamp.as_mut().unwrap().engine = None;
        let probed_report = model.cache.ready().cloned().unwrap();
        model.cache = Probe::Pending;
        recompute(&mut model);

        let play_fx = reduce(&mut model, &mut local, Action::Play);
        assert_eq!(model.pending_launch, Some(PendingLaunch::Play));
        assert!(!play_fx.iter().any(|fx| matches!(fx, Effect::SpawnGame { .. })));
        assert!(play_fx.contains(&Effect::ProbeCache { check_locks: true }));

        let mut anyway_model = model.clone();
        let anyway_fx = reduce(&mut anyway_model, &mut local, Action::PlayAnyway);
        assert_eq!(anyway_fx, vec![Effect::SpawnGame { record: false }]);
        assert_eq!(anyway_model.pending_launch, None);

        let mut fresh_report = probed_report;
        fresh_report.engine = engine_fp_with_digest("current-binary");
        fresh_report.engine_selection_gen = model.engine_selection_gen;
        let cache_fx = apply(&mut model, &mut local, Event::Cache(fresh_report));
        assert_eq!(model.pending_launch, None);
        assert_eq!(
            cache_readiness(&model),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EngineUpdated,
            }
        );
        assert_eq!(model.screen, Screen::Shaders);
        assert!(cache_fx.contains(&Effect::SpawnPrepare));
        assert!(!cache_fx.iter().any(|fx| matches!(fx, Effect::SpawnGame { .. })));
    }

    #[test]
    fn play_rechecks_updated_binary_on_disk_and_routes_to_prewarm() {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-test-play-recheck-binary-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let vesuvite_bin = dir.join(cli::vesuvite_file_name());
        fs::write(&vesuvite_bin, b"vesuvite-binary-v1").unwrap();

        let mut model = model_fixture();
        let mut local = UiLocal::default();
        model.paths.vesuvite_exe = Some(vesuvite_bin.clone());
        model.paths.vesuvite_root = Some(dir.clone());
        stamp_fixture_ready(&mut model);
        let fp_v1 = engine_fp::fingerprint(
            &EngineProbe {
                vesuvite_exe: Some(cli::absolutize(&vesuvite_bin)),
                shader_replace: cli::shader_replace_source(&model.paths, &model.env),
                seed: None,
            },
            engine_fp::global_memo(),
        );
        model.state.prewarm_stamp.as_mut().unwrap().engine = Some(fp_v1.clone());
        if let Probe::Ready(cache) = &mut model.cache {
            cache.engine = fp_v1;
            cache.engine_selection_gen = model.engine_selection_gen;
        }
        recompute(&mut model);
        assert_eq!(cache_readiness(&model), CacheReadiness::Ready);

        fs::write(&vesuvite_bin, b"vesuvite-binary-v2-longer").unwrap();

        let play_fx = reduce(&mut model, &mut local, Action::Play);
        assert_eq!(
            cache_readiness(&model),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EngineUpdated,
            }
        );
        assert_eq!(model.screen, Screen::Shaders);
        assert!(play_fx.contains(&Effect::SpawnPrepare));
        assert!(!play_fx.iter().any(|fx| matches!(fx, Effect::SpawnGame { .. })));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn superseded_post_exit_report_after_vesuvite_override_cannot_commit_readiness() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        let engine_a = engine_fp_with_digest("engine-a");
        if let Probe::Ready(cache) = &mut model.cache {
            cache.engine = engine_a.clone();
        }
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let store_dir = model.cache.ready().unwrap().stores[0].path.clone();
        let mut report_a = model.cache.ready().cloned().unwrap();

        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 950 });
        let mut prog = progress_with(10, 10);
        prog.v3_store_dir = Some(store_dir);
        prog.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(prog));
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        let gen_a = model.engine_selection_gen;
        let probe_gen_a = model.cache_probe_gen;
        assert!(model.pending_prewarm_completion.is_some());

        let ov_fx = reduce(
            &mut model,
            &mut local,
            Action::SetVesuviteOverride(Some(PathBuf::from("/opt/vesuvite-b/bin/vesuvite"))),
        );
        assert!(model.engine_selection_gen > gen_a);
        assert!(model.pending_prewarm_completion.is_none());
        assert!(matches!(model.cache, Probe::Pending));
        assert!(ov_fx.contains(&Effect::ProbeCache { check_locks: true }));

        report_a.engine = engine_a;
        report_a.probe_gen = probe_gen_a;
        report_a.engine_selection_gen = gen_a;
        let stale_fx = apply(&mut model, &mut local, Event::Cache(report_a));
        assert!(stale_fx.is_empty());
        assert!(!commit_effects(&mut model, &stale_fx));
        assert_eq!(model.state.prewarm_stamp, None);
        assert!(matches!(model.cache, Probe::Pending));
        assert_ne!(
            model.cache.ready().map(|c| &c.readiness),
            Some(&CacheReadiness::Ready)
        );
    }

    #[test]
    fn finished_prewarm_resets_to_idle_when_fresh_report_reports_engine_updated() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        let engine_v1 = engine_fp_with_digest("engine-v1");
        let engine_v2 = engine_fp_with_digest("engine-v2");
        stamp_fixture_ready(&mut model);
        model.state.prewarm_stamp.as_mut().unwrap().engine = Some(engine_v1.clone());
        if let Probe::Ready(cache) = &mut model.cache {
            cache.engine = engine_v1;
        }
        recompute(&mut model);
        assert_eq!(cache_readiness(&model), CacheReadiness::Ready);

        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        model.prewarm = PrewarmJob::Finished {
            summary: sample_summary(pipelines_dir, 0),
        };

        let mut fresh_report = model.cache.ready().cloned().unwrap();
        fresh_report.engine = engine_v2;
        fresh_report.engine_selection_gen = model.engine_selection_gen;
        let _ = apply(&mut model, &mut local, Event::Cache(fresh_report));
        assert!(matches!(model.prewarm, PrewarmJob::Idle));
        assert_eq!(
            cache_readiness(&model),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EngineUpdated,
            }
        );
    }

    #[test]
    fn immediate_play_recording_clears_queued_play() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        stamp_fixture_ready(&mut model);
        let ready_report = model.cache.ready().cloned().unwrap();
        model.cache = Probe::Pending;

        let queued = reduce(&mut model, &mut local, Action::Play);
        assert!(!queued.contains(&Effect::SpawnGame { record: false }));
        assert_eq!(model.pending_launch, Some(PendingLaunch::Play));

        let rec = reduce(&mut model, &mut local, Action::PlayRecording);
        assert!(rec.contains(&Effect::SpawnGame { record: true }));
        assert_eq!(model.pending_launch, None);

        let after_probe = apply(&mut model, &mut local, Event::Cache(ready_report));
        assert!(!after_probe.contains(&Effect::SpawnGame { record: false }));
    }

    #[test]
    fn live_play_flavor_switch_with_missing_shader_folder_blocks_prepare() {
        let root = std::env::temp_dir().join(format!(
            "vesuvite-live-flavor-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let bin_dir = root.join("bin");
        let spv_dir = root.join("shader-replace-spv");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(&spv_dir).unwrap();
        let vesuvite_exe = bin_dir.join("vesuvite");
        std::fs::write(&vesuvite_exe, b"bin shader-replace-spv end").unwrap();
        std::fs::write(spv_dir.join("a.spv"), b"spv-1").unwrap();

        let mut model = model_fixture();
        let mut local = UiLocal::default();
        model.paths.vesuvite_exe = Some(vesuvite_exe.clone());
        model.env = crate::model::EnvProfile::default();
        let engine_v1 = engine_fp::fingerprint(
            &EngineProbe {
                vesuvite_exe: Some(cli::absolutize(&vesuvite_exe)),
                shader_replace: cli::shader_replace_probe_source(&model.env),
                seed: None,
            },
            engine_fp::global_memo(),
        );
        stamp_fixture_ready(&mut model);
        model.state.prewarm_stamp.as_mut().unwrap().engine = Some(engine_v1.clone());
        if let Probe::Ready(cache) = &mut model.cache {
            cache.engine = engine_v1;
        }
        recompute(&mut model);
        assert_eq!(cache_readiness(&model), CacheReadiness::Ready);

        std::fs::write(&vesuvite_exe, b"bin shader-replace-spv-diag end").unwrap();

        let fx = reduce(&mut model, &mut local, Action::Play);
        assert!(!fx.contains(&Effect::SpawnPrepare), "{fx:?}");
        assert!(!fx.contains(&Effect::SpawnGame { record: false }), "{fx:?}");
        assert!(
            model
                .preflight
                .iter()
                .any(|i| matches!(i, PreflightIssue::ShaderReplaceMissing { .. })),
            "{:?}",
            model.preflight
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn live_play_rebuilt_standard_binary_routes_to_prepare() {
        let scratch = ScratchDir::new("live-rebuilt-standard");
        let bin_dir = scratch.0.join("bin");
        let spv_dir = scratch.0.join("shader-replace-spv");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(&spv_dir).unwrap();
        let vesuvite_exe = bin_dir.join("vesuvite");
        std::fs::write(&vesuvite_exe, b"bin shader-replace-spv v1").unwrap();
        std::fs::write(spv_dir.join("a.spv"), b"spv-1").unwrap();

        let mut model = model_fixture();
        let mut local = UiLocal::default();
        model.paths.vesuvite_exe = Some(vesuvite_exe.clone());
        model.env = crate::model::EnvProfile::default();
        let engine_v1 = engine_fp::fingerprint(
            &EngineProbe {
                vesuvite_exe: Some(cli::absolutize(&vesuvite_exe)),
                shader_replace: cli::shader_replace_probe_source(&model.env),
                seed: None,
            },
            engine_fp::global_memo(),
        );
        stamp_fixture_ready(&mut model);
        model.state.prewarm_stamp.as_mut().unwrap().engine = Some(engine_v1.clone());
        if let Probe::Ready(cache) = &mut model.cache {
            cache.engine = engine_v1;
        }
        recompute(&mut model);
        assert_eq!(cache_readiness(&model), CacheReadiness::Ready);

        std::fs::write(&vesuvite_exe, b"bin shader-replace-spv v2").unwrap();

        let fx = reduce(&mut model, &mut local, Action::Play);
        assert_eq!(
            cache_readiness(&model),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EngineUpdated,
            }
        );
        assert_eq!(model.screen, Screen::Shaders);
        assert!(fx.contains(&Effect::SpawnPrepare), "{fx:?}");
        assert!(!fx.contains(&Effect::SpawnGame { record: false }), "{fx:?}");
    }

    #[test]
    fn live_play_rebuilt_diagnostics_binary_routes_to_prepare() {
        let scratch = ScratchDir::new("live-rebuilt-diag");
        let bin_dir = scratch.0.join("bin");
        let spv_dir = scratch.0.join("shader-replace-spv-diag");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(&spv_dir).unwrap();
        let vesuvite_exe = bin_dir.join("vesuvite");
        std::fs::write(&vesuvite_exe, b"bin shader-replace-spv-diag v1").unwrap();
        std::fs::write(spv_dir.join("a.spv"), b"spv-1").unwrap();

        let mut model = model_fixture();
        let mut local = UiLocal::default();
        model.paths.vesuvite_exe = Some(vesuvite_exe.clone());
        model.env = crate::model::EnvProfile::default();
        let engine_v1 = engine_fp::fingerprint(
            &EngineProbe {
                vesuvite_exe: Some(cli::absolutize(&vesuvite_exe)),
                shader_replace: cli::shader_replace_probe_source(&model.env),
                seed: None,
            },
            engine_fp::global_memo(),
        );
        stamp_fixture_ready(&mut model);
        model.state.prewarm_stamp.as_mut().unwrap().engine = Some(engine_v1.clone());
        if let Probe::Ready(cache) = &mut model.cache {
            cache.engine = engine_v1;
        }
        recompute(&mut model);
        assert_eq!(cache_readiness(&model), CacheReadiness::Ready);

        std::fs::write(&vesuvite_exe, b"bin shader-replace-spv-diag v2").unwrap();

        let fx = reduce(&mut model, &mut local, Action::Play);
        assert_eq!(
            cache_readiness(&model),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EngineUpdated,
            }
        );
        assert_eq!(model.screen, Screen::Shaders);
        assert!(fx.contains(&Effect::SpawnPrepare), "{fx:?}");
        assert!(!fx.contains(&Effect::SpawnGame { record: false }), "{fx:?}");
    }

    #[test]
    fn live_play_failed_cache_rebuilt_standard_binary_routes_to_prepare() {
        let scratch = ScratchDir::new("live-failed-rebuilt-standard");
        let bin_dir = scratch.0.join("bin");
        let spv_dir = scratch.0.join("shader-replace-spv");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(&spv_dir).unwrap();
        let vesuvite_exe = bin_dir.join("vesuvite");
        std::fs::write(&vesuvite_exe, b"bin shader-replace-spv v1").unwrap();
        std::fs::write(spv_dir.join("a.spv"), b"spv-1").unwrap();

        let mut model = model_fixture();
        let mut local = UiLocal::default();
        model.paths.vesuvite_exe = Some(vesuvite_exe.clone());
        model.env = crate::model::EnvProfile::default();
        let engine_v1 = engine_fp::fingerprint(
            &EngineProbe {
                vesuvite_exe: Some(cli::absolutize(&vesuvite_exe)),
                shader_replace: cli::shader_replace_probe_source(&model.env),
                seed: None,
            },
            engine_fp::global_memo(),
        );
        stamp_fixture_ready(&mut model);
        model.state.prewarm_stamp.as_mut().unwrap().engine = Some(engine_v1);
        model.cache = Probe::Failed("probe failed".to_owned());
        recompute(&mut model);

        std::fs::write(&vesuvite_exe, b"bin shader-replace-spv v2").unwrap();

        let fx = reduce(&mut model, &mut local, Action::Play);
        assert_eq!(model.screen, Screen::Shaders);
        assert!(fx.contains(&Effect::SpawnPrepare), "{fx:?}");
        assert!(!fx.contains(&Effect::SpawnGame { record: false }), "{fx:?}");
    }

    struct ScratchDir(PathBuf);

    impl ScratchDir {
        fn new(tag: &str) -> Self {
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "vesuvite-app-{tag}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).expect("create scratch dir");
            Self(dir)
        }
    }

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn veprof_preview_and_launch_share_resolution() {
        const FROZEN_UNIX: u64 = 1_700_000_123;
        let scratch = ScratchDir::new("veprof-preview");
        let missing_custom = scratch.0.join("nested").join("custom captures");

        let mut model = model_fixture();
        let mut local = UiLocal::default();
        if let Probe::Ready(settings) = &mut model.settings {
            settings.console = Choice::Known(ConsoleProfile::SeriesS);
        }
        model.state.launch.record_veprof = true;
        model.state.launch.veprof_dir = Some(missing_custom.clone());
        recompute(&mut model);

        let (preview_spec, preview_veprof) =
            game_command(&model, false, FROZEN_UNIX).expect("preview spec");
        let (launch_spec, launch_veprof) =
            game_command(&model, true, FROZEN_UNIX).expect("launch spec");
        assert_eq!(preview_spec, launch_spec);
        assert_eq!(preview_veprof, launch_veprof);

        let expected_dir = cli::absolutize(&missing_custom);
        let expected_veprof = cli::veprof_path(&expected_dir, FROZEN_UNIX);
        assert_eq!(preview_veprof, Some(expected_veprof.clone()));
        assert!(!missing_custom.exists(), "preview/resolution must not mkdir");

        let rendered_frozen = cli::render_cli(&preview_spec, cfg!(windows));
        assert!(rendered_frozen.contains("--console series-s"), "{rendered_frozen}");
        assert!(rendered_frozen.contains("--veprof-dir"), "{rendered_frozen}");
        assert!(rendered_frozen.contains("--veprof"), "{rendered_frozen}");
        assert!(
            rendered_frozen.contains("vesuvite-1700000123.veprof"),
            "{rendered_frozen}"
        );
        assert!(!rendered_frozen.contains("session.veprof"), "{rendered_frozen}");

        let resolved_cli = model.resolved_cli.as_deref().expect("resolved_cli");
        assert!(!resolved_cli.contains("session.veprof"), "{resolved_cli}");
        assert!(resolved_cli.contains("--veprof-dir"), "{resolved_cli}");
        assert!(resolved_cli.contains("vesuvite-"), "{resolved_cli}");
        assert!(resolved_cli.contains("--console series-s"), "{resolved_cli}");

        assert_eq!(
            preview_spec.env.get("VSV_VEPROF_DIR"),
            Some(&expected_dir.clone().into_os_string())
        );
        assert_eq!(
            preview_spec.env.get("VESUVITE_PROF_UUID"),
            Some(&OsString::from("0123456789abcdef0123456789abcdef"))
        );
        assert_eq!(
            preview_spec.env.get("VESUVITE_PROF_GPU"),
            Some(&OsString::from("NVIDIA GeForce RTX 4090"))
        );
        assert_eq!(
            preview_spec.env.get("VESUVITE_PROF_DRIVER"),
            Some(&OsString::from("580.95.5.0"))
        );
        assert_eq!(
            preview_spec.env.get("VESUVITE_PROF_API"),
            Some(&OsString::from("1.4.0"))
        );
        assert_eq!(preview_spec.env.fingerprint(), model.env.fingerprint());

        model.state.launch.record_veprof = false;
        recompute(&mut model);
        let (plain_spec, plain_veprof) =
            game_command(&model, false, FROZEN_UNIX).expect("plain spec");
        assert_eq!(plain_veprof, None);
        assert!(!plain_spec.args.iter().any(|a| a == "--veprof"));
        assert!(plain_spec.args.iter().any(|a| a == "--veprof-dir"));
        assert_eq!(
            model.resolved_cli,
            Some(cli::render_cli(&plain_spec, cfg!(windows)))
        );

        let (rec_spec, rec_veprof) = game_command(&model, true, FROZEN_UNIX).expect("record spec");
        assert_eq!(rec_veprof, Some(expected_veprof.clone()));
        assert!(rec_spec.args.iter().any(|a| a == "--veprof"));
        assert_eq!(rec_spec.env.get("VESUVITE_PROF_UUID"), plain_spec.env.get("VESUVITE_PROF_UUID"));
        assert!(!missing_custom.exists(), "launch resolution must not mkdir");

        assert_eq!(veprof_pick_initial_dir(&model), expected_dir);
        let existing_selected = scratch.0.join("picked").join("existing.veprof");
        model.state.last_veprof = Some(existing_selected.clone());
        assert_eq!(veprof_pick_initial_dir(&model), scratch.0.join("picked"));

        let start_fx = apply(
            &mut model,
            &mut local,
            Event::GameStarted {
                pid: 77,
                veprof: Some(expected_veprof.clone()),
            },
        );
        assert!(start_fx.is_empty());
        assert_eq!(model.state.last_veprof, Some(existing_selected));
        assert!(matches!(
            &model.game,
            GameState::Running { pid: 77, veprof: Some(p), .. } if p == &expected_veprof
        ));
    }

    #[test]
    fn veprof_scan_rejects_stale_and_open_uses_profile_effect() {
        let scratch = ScratchDir::new("veprof-scan");
        let dir_a = scratch.0.join("dir-a");
        let dir_b = scratch.0.join("dir-b");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();
        let abs_a = cli::absolutize(&dir_a);
        let abs_b = cli::absolutize(&dir_b);
        let file_a1 = abs_a.join("vesuvite-1700000001.veprof");
        let file_b1 = abs_b.join("vesuvite-1700000010.veprof");
        let file_b2 = abs_b.join("vesuvite-1700000020.veprof");
        let base_file = scratch.0.join("baseline.veprof");
        fs::write(&file_a1, b"a1").unwrap();
        fs::write(&file_b1, b"b1").unwrap();
        fs::write(&file_b2, b"b2").unwrap();

        let mut model = model_fixture();
        let mut local = UiLocal::default();
        model.state.launch.veprof_dir = Some(dir_a.clone());
        recompute(&mut model);

        let nav_fx = reduce(&mut model, &mut local, Action::Navigate(Screen::Report));
        assert_eq!(
            nav_fx,
            vec![Effect::ScanCaptures {
                generation: 1,
                dir: abs_a.clone(),
            }]
        );
        assert!(!nav_fx.iter().any(|fx| matches!(fx, Effect::ProbeCache { .. })));
        assert!(local.captures.loading);
        assert!(!local.captures.rescan);
        assert_eq!(local.captures.generation, 1);
        assert_eq!(local.captures.dir, abs_a);
        assert_eq!(model.state.last_veprof, None);
        assert_eq!(sync_visible_captures_scan(&model, &mut local), None);

        assert!(reduce(&mut model, &mut local, Action::RefreshCaptures).is_empty());
        assert!(local.captures.rescan);
        let exit_fx = apply(
            &mut model,
            &mut local,
            Event::GameExited {
                exit: exit_info(Some(0), true, false),
            },
        );
        assert!(exit_fx.contains(&Effect::ProbeCache { check_locks: true }));
        assert!(
            !exit_fx
                .iter()
                .any(|fx| matches!(fx, Effect::ScanCaptures { .. }))
        );
        assert_eq!(local.captures.generation, 1);
        assert!(local.captures.rescan);

        let trail_fx = apply(
            &mut model,
            &mut local,
            Event::CapturesScanned {
                generation: 1,
                dir: abs_a.clone(),
                result: Ok(vec![file_a1.clone()]),
            },
        );
        assert_eq!(local.captures.files, vec![file_a1.clone()]);
        assert!(local.captures.loading);
        assert!(!local.captures.rescan);
        assert_eq!(local.captures.generation, 2);
        assert_eq!(
            trail_fx,
            vec![Effect::ScanCaptures {
                generation: 2,
                dir: abs_a.clone(),
            }]
        );
        assert_eq!(model.state.last_veprof, None);

        model.state.launch.veprof_dir = Some(dir_b.clone());
        let switch_fx = sync_visible_captures_scan(&model, &mut local);
        assert_eq!(
            switch_fx,
            Some(Effect::ScanCaptures {
                generation: 3,
                dir: abs_b.clone(),
            })
        );
        assert!(local.captures.files.is_empty(), "dir change clears old files");
        assert_eq!(local.captures.dir, abs_b);
        assert_eq!(local.captures.generation, 3);
        assert!(local.captures.loading);
        assert_eq!(sync_visible_captures_scan(&model, &mut local), None);

        let stale_gen_fx = apply(
            &mut model,
            &mut local,
            Event::CapturesScanned {
                generation: 2,
                dir: abs_a.clone(),
                result: Ok(vec![file_a1.clone()]),
            },
        );
        assert!(stale_gen_fx.is_empty());
        assert!(local.captures.loading);
        assert!(local.captures.files.is_empty());

        let stale_dir_fx = apply(
            &mut model,
            &mut local,
            Event::CapturesScanned {
                generation: 3,
                dir: abs_a.clone(),
                result: Ok(vec![file_a1.clone()]),
            },
        );
        assert!(stale_dir_fx.is_empty());
        assert!(local.captures.loading);
        assert!(local.captures.files.is_empty());

        let (tx, rx) = mpsc::channel::<Event>();
        let sink: Sink = Arc::new(Mutex::new(tx));
        spawn_capture_scan(3, abs_b.clone(), Arc::clone(&sink));
        let scanned = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("background capture scan event");
        let done_fx = apply(&mut model, &mut local, scanned);
        assert!(done_fx.is_empty());
        assert!(!local.captures.loading);
        assert_eq!(local.captures.error, None);
        assert_eq!(local.captures.files.len(), 2);
        assert!(local.captures.files.contains(&file_b1));
        assert!(local.captures.files.contains(&file_b2));
        assert_eq!(model.state.last_veprof, None);
        assert!(!local.report_form.veprof);

        let dup_fx = apply(
            &mut model,
            &mut local,
            Event::CapturesScanned {
                generation: 3,
                dir: abs_b.clone(),
                result: Err("duplicate".to_owned()),
            },
        );
        assert!(dup_fx.is_empty());
        assert_eq!(local.captures.error, None);

        let refresh_fx = reduce(&mut model, &mut local, Action::RefreshCaptures);
        assert_eq!(
            refresh_fx,
            vec![Effect::ScanCaptures {
                generation: 4,
                dir: abs_b.clone(),
            }]
        );
        run_capture_scan_with(4, abs_b.clone(), Arc::clone(&sink), |_| {
            Err(std::io::Error::other("spawn denied"))
        });
        let failed_scan = rx
            .recv_timeout(Duration::from_secs(1))
            .expect("scan spawn error event");
        let _ = apply(&mut model, &mut local, failed_scan);
        assert!(!local.captures.loading);
        assert!(local.captures.files.is_empty());
        assert!(
            local
                .captures
                .error
                .as_deref()
                .is_some_and(|e| e.contains("spawn denied"))
        );

        let reload_fx = reduce(&mut model, &mut local, Action::RefreshCaptures);
        assert_eq!(
            reload_fx,
            vec![Effect::ScanCaptures {
                generation: 5,
                dir: abs_b.clone(),
            }]
        );
        let _ = apply(
            &mut model,
            &mut local,
            Event::CapturesScanned {
                generation: 5,
                dir: abs_b.clone(),
                result: Ok(vec![file_b2.clone(), file_b1.clone()]),
            },
        );

        assert!(
            reduce(&mut model, &mut local, Action::OpenCapture(file_a1.clone())).is_empty(),
            "non-member path must be rejected"
        );
        assert_eq!(model.state.last_veprof, None);
        assert_eq!(model.profiler.current, None);

        model.profiler.last_export = Some(Ok(PathBuf::from("/tmp/old-perfetto.json")));
        let open_fx = reduce(&mut model, &mut local, Action::OpenCapture(file_b2.clone()));
        assert_eq!(
            open_fx,
            vec![
                Effect::SaveState,
                Effect::LoadProfile {
                    file: file_b2.clone(),
                    baseline: false,
                },
            ]
        );
        assert_eq!(model.state.last_veprof, Some(file_b2.clone()));
        assert_eq!(model.profiler.current, Some(Probe::Pending));
        assert_eq!(model.profiler.last_export, None);
        assert!(!local.report_form.veprof);

        assert!(reduce(&mut model, &mut local, Action::OpenCapture(file_b1.clone())).is_empty());
        assert!(reduce(&mut model, &mut local, Action::PickVeprof).is_empty());
        assert!(
            apply(
                &mut model,
                &mut local,
                Event::Picked(PickPurpose::Veprof, Some(file_b1.clone())),
            )
            .is_empty()
        );
        assert_eq!(model.state.last_veprof, Some(file_b2.clone()));

        assert_eq!(
            reduce(&mut model, &mut local, Action::PickBaselineVeprof),
            vec![Effect::Pick(PickPurpose::BaselineVeprof)]
        );
        let base_fx = apply(
            &mut model,
            &mut local,
            Event::Picked(PickPurpose::BaselineVeprof, Some(base_file.clone())),
        );
        assert_eq!(
            base_fx,
            vec![Effect::LoadProfile {
                file: base_file.clone(),
                baseline: true,
            }]
        );
        assert_eq!(model.profiler.baseline, Some(Probe::Pending));
        assert!(local.profiler_diff);

        run_profile_load_with(
            model.paths.clone(),
            file_b2.clone(),
            false,
            Arc::clone(&sink),
            |_| Err(std::io::Error::other("load spawn denied")),
        );
        let failed_load = rx
            .recv_timeout(Duration::from_secs(1))
            .expect("profile load spawn error event");
        let _ = apply(&mut model, &mut local, failed_load);
        assert!(matches!(
            &model.profiler.current,
            Some(Probe::Failed(err)) if err.contains("load spawn denied")
        ));
        assert_eq!(model.profiler.baseline, Some(Probe::Pending));

        let retry_fx = reduce(&mut model, &mut local, Action::OpenCapture(file_b1.clone()));
        assert_eq!(
            retry_fx,
            vec![
                Effect::SaveState,
                Effect::LoadProfile {
                    file: file_b1.clone(),
                    baseline: false,
                },
            ]
        );
        assert_eq!(model.state.last_veprof, Some(file_b1.clone()));
        assert_eq!(model.profiler.current, Some(Probe::Pending));

        let _ = apply(
            &mut model,
            &mut local,
            Event::Profile {
                baseline: true,
                result: Ok(sample_profile(base_file.to_str().unwrap(), 60.0)),
            },
        );
        let _ = apply(
            &mut model,
            &mut local,
            Event::Profile {
                baseline: false,
                result: Ok(sample_profile(file_b1.to_str().unwrap(), 90.0)),
            },
        );
        assert!(matches!(model.profiler.baseline, Some(Probe::Ready(_))));
        assert!(matches!(model.profiler.current, Some(Probe::Ready(_))));
    }

    #[test]
    fn captures_dir_change_rejects_late_scan_and_old_open() {
        let scratch = ScratchDir::new("captures-dir-drift");
        let dir_a = scratch.0.join("dir-a");
        let dir_b = scratch.0.join("dir-b");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();
        let abs_a = cli::absolutize(&dir_a);
        let abs_b = cli::absolutize(&dir_b);
        let file_a1 = abs_a.join("vesuvite-1700000001.veprof");
        let file_b1 = abs_b.join("vesuvite-1700000002.veprof");
        fs::write(&file_a1, b"a1").unwrap();
        fs::write(&file_b1, b"b1").unwrap();

        let mut model = playable_fixture();
        let mut local = UiLocal::default();
        model.state.launch.veprof_dir = Some(dir_a.clone());
        recompute(&mut model);

        let nav_fx = reduce(&mut model, &mut local, Action::Navigate(Screen::Report));
        assert_eq!(
            nav_fx,
            vec![Effect::ScanCaptures {
                generation: 1,
                dir: abs_a.clone(),
            }]
        );
        let _ = apply(
            &mut model,
            &mut local,
            Event::CapturesScanned {
                generation: 1,
                dir: abs_a.clone(),
                result: Ok(vec![file_a1.clone()]),
            },
        );
        assert_eq!(local.captures.files, vec![file_a1.clone()]);

        let _ = reduce(&mut model, &mut local, Action::RefreshCaptures);
        assert_eq!(local.captures.generation, 2);
        model.state.launch.veprof_dir = Some(dir_b.clone());

        let late_fx = apply(
            &mut model,
            &mut local,
            Event::CapturesScanned {
                generation: 2,
                dir: abs_a.clone(),
                result: Ok(vec![file_a1.clone()]),
            },
        );
        assert_eq!(
            late_fx,
            vec![Effect::ScanCaptures {
                generation: 3,
                dir: abs_b.clone(),
            }]
        );
        assert!(local.captures.files.is_empty());
        assert_eq!(local.captures.dir, abs_b);
        assert!(local.captures.loading);

        local.captures.dir = abs_a.clone();
        local.captures.files = vec![file_a1.clone()];
        local.captures.loading = false;
        let stale_open_fx = reduce(&mut model, &mut local, Action::OpenCapture(file_a1.clone()));
        assert!(!stale_open_fx
            .iter()
            .any(|fx| matches!(fx, Effect::LoadProfile { .. })));
        assert_eq!(
            stale_open_fx,
            vec![Effect::ScanCaptures {
                generation: 4,
                dir: abs_b.clone(),
            }]
        );
        assert!(local.captures.files.is_empty());
        assert_eq!(model.state.last_veprof, None);
        assert_eq!(model.profiler.current, None);

        let _ = apply(
            &mut model,
            &mut local,
            Event::CapturesScanned {
                generation: 4,
                dir: abs_b.clone(),
                result: Ok(vec![file_b1.clone()]),
            },
        );
        assert_eq!(local.captures.files, vec![file_b1.clone()]);

        local.captures.files.push(file_a1.clone());
        let wrong_parent_fx = reduce(&mut model, &mut local, Action::OpenCapture(file_a1.clone()));
        assert!(wrong_parent_fx.is_empty());
        assert_eq!(model.state.last_veprof, None);
        assert_eq!(model.profiler.current, None);

        ui::settings::ensure_draft(&model, &mut local);
        let mut draft = local.settings_draft.clone().unwrap();
        draft.launch_draft.veprof_dir = Some(dir_a.clone());
        draft.draft_rev += 1;
        let _ = reduce(&mut model, &mut local, Action::SaveSettings(draft));
        let saved_fx = finish_save(&mut model, &mut local, Ok(0));
        assert!(saved_fx.contains(&Effect::ScanCaptures {
            generation: 5,
            dir: abs_a.clone(),
        }));
        assert!(local.captures.files.is_empty());
        assert_eq!(local.captures.dir, abs_a);

        let post_save_old_open = reduce(&mut model, &mut local, Action::OpenCapture(file_b1));
        assert!(post_save_old_open.is_empty());
        assert_eq!(model.state.last_veprof, None);
        assert_eq!(model.profiler.current, None);
    }

    fn temp_shard_store(model: &AppModel) -> PathBuf {
        model
            .paths
            .cache_dir
            .join(".prepare-shards-4242")
            .join("shard-0")
            .join("store")
            .join("pipeline-binaries")
            .join("0123456789abcdef")
    }

    fn temp_identity() -> crate::model::StoreIdentity {
        crate::model::StoreIdentity {
            created_unix: 1_800_000_000,
            file_id: Some((7, 9)),
        }
    }

    #[test]
    fn prewarm_progress_with_temp_shard_store_never_pollutes_attempt() {
        let mut model = model_fixture();
        let mut local = UiLocal::default();
        recompute(&mut model);
        let real_dir = model.cache.ready().unwrap().stores[0].path.clone();
        let temp_dir = temp_shard_store(&model);
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 7 });

        let mut first = progress_with(1, 10);
        first.v3_store_dir = Some(temp_dir.clone());
        first.v3_store_identity = Some(temp_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(first));
        let attempt = model.state.prewarm_attempt.as_ref().expect("attempt");
        assert_eq!(attempt.v3_store_dir, None);
        assert_eq!(attempt.v3_store_identity, None);
        let PrewarmJob::Running { progress, .. } = &model.prewarm else {
            panic!("prewarm still running");
        };
        assert_eq!(progress.v3_store_dir, None);
        assert_eq!(progress.v3_store_identity, None);

        let mut real = progress_with(2, 10);
        real.v3_store_dir = Some(real_dir.clone());
        real.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(real));

        let mut later = progress_with(5, 10);
        later.v3_store_dir = Some(temp_dir);
        later.v3_store_identity = Some(temp_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(later));
        let attempt = model.state.prewarm_attempt.as_ref().expect("attempt");
        assert_eq!(attempt.v3_store_dir.as_deref(), Some(real_dir.as_path()));
        assert_eq!(attempt.v3_store_identity, Some(fixture_v3_identity()));
        let PrewarmJob::Running { progress, .. } = &model.prewarm else {
            panic!("prewarm still running");
        };
        assert_eq!(progress.v3_store_dir.as_deref(), Some(real_dir.as_path()));
        assert_eq!(progress.v3_store_identity, Some(fixture_v3_identity()));
    }

    #[test]
    fn prewarm_exit_never_carries_temp_shard_store_into_completion_or_stamp() {
        let mut model = model_with_readiness(CacheReadiness::NeedsSetup {
            reason: SetupReason::NeverPrepared,
        });
        let mut local = UiLocal::default();
        recompute(&mut model);
        let pipelines_dir = model.paths.cache_dir.join("pipelines");
        let temp_dir = temp_shard_store(&model);
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 9 });
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmProgress(progress_with(10, 10)),
        );
        if let PrewarmJob::Running { progress, .. } = &mut model.prewarm {
            progress.v3_store_dir = Some(temp_dir.clone());
            progress.v3_store_identity = Some(temp_identity());
        }
        let attempt = model.state.prewarm_attempt.as_mut().expect("attempt");
        attempt.v3_store_dir = Some(temp_dir.clone());
        attempt.v3_store_identity = Some(temp_identity());
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir.clone(), 0)),
            },
        );
        let pending = model
            .pending_prewarm_completion
            .as_ref()
            .expect("pending completion");
        assert_eq!(pending.v3_store_dir, None);
        assert_eq!(pending.v3_store_identity, None);

        let mut model = model_with_readiness(CacheReadiness::NeedsSetup {
            reason: SetupReason::NeverPrepared,
        });
        let mut local = UiLocal::default();
        recompute(&mut model);
        let real_dir = model.cache.ready().unwrap().stores[0].path.clone();
        let _ = apply(&mut model, &mut local, Event::PrewarmStarted { pid: 10 });
        let mut real = progress_with(10, 10);
        real.v3_store_dir = Some(real_dir.clone());
        real.v3_store_identity = Some(fixture_v3_identity());
        let _ = apply(&mut model, &mut local, Event::PrewarmProgress(real));
        if let PrewarmJob::Running { progress, .. } = &mut model.prewarm {
            progress.v3_store_dir = Some(temp_dir.clone());
            progress.v3_store_identity = Some(temp_identity());
        }
        let _ = apply(
            &mut model,
            &mut local,
            Event::PrewarmExited {
                exit: exit_info(Some(0), true, false),
                summary: Some(sample_summary(pipelines_dir, 0)),
            },
        );
        let pending = model
            .pending_prewarm_completion
            .as_ref()
            .expect("pending completion");
        assert_eq!(pending.v3_store_dir.as_deref(), Some(real_dir.as_path()));
        assert_eq!(pending.v3_store_identity, Some(fixture_v3_identity()));

        let mut post_probe: CacheReport = model.cache.ready().cloned().unwrap();
        post_probe.probe_gen = model.cache_probe_gen;
        let probe_fx = apply(&mut model, &mut local, Event::Cache(post_probe));
        assert!(
            commit_effects(&mut model, &probe_fx),
            "completion committed"
        );
        let stamp = model.state.prewarm_stamp.clone().expect("stamp written");
        assert_eq!(stamp.v3_store_dir.as_deref(), Some(real_dir.as_path()));
        assert_eq!(stamp.v3_store_identity, Some(fixture_v3_identity()));
    }

    #[test]
    fn sanitize_loaded_launcher_state_strips_temp_shard_stores() {
        let temp_dir = PathBuf::from("/cache/.prepare-shards-1/shard-2/store/pipeline-binaries/ab");
        let real_dir = PathBuf::from("/cache/pipeline-binaries/ab");
        let mut state = LauncherState {
            prewarm_attempt: Some(PrewarmAttempt {
                v3_store_dir: Some(temp_dir.clone()),
                v3_store_identity: Some(temp_identity()),
                done: 3,
                total: 9,
                ..PrewarmAttempt::default()
            }),
            prewarm_stamp: Some(PrewarmStamp {
                pipeline_cache_uuid_hex: "0123456789abcdef0123456789abcdef".to_owned(),
                driver_info: String::new(),
                env_fingerprint: "fp".to_owned(),
                catalog_len: 1,
                catalog_modified_unix: 2,
                finished_unix: 3,
                pipelines_dir: PathBuf::from("/cache/pipelines"),
                v3_store_dir: Some(PathBuf::from(
                    r"C:\cache\.prepare-shards-1\shard-0\store\pipeline-binaries\ab",
                )),
                v3_store_identity: Some(temp_identity()),
                engine: None,
                shader_gen: None,
                scope: None,
            }),
            ..LauncherState::default()
        };
        sanitize_loaded_launcher_state(&mut state);
        let attempt = state.prewarm_attempt.as_ref().unwrap();
        assert_eq!(attempt.v3_store_dir, None);
        assert_eq!(attempt.v3_store_identity, None);
        assert_eq!((attempt.done, attempt.total), (3, 9));
        let stamp = state.prewarm_stamp.as_ref().unwrap();
        assert_eq!(stamp.v3_store_dir, None);
        assert_eq!(stamp.v3_store_identity, None);
        assert_eq!(stamp.finished_unix, 3);

        state.prewarm_attempt.as_mut().unwrap().v3_store_dir = Some(real_dir.clone());
        state.prewarm_attempt.as_mut().unwrap().v3_store_identity = Some(fixture_v3_identity());
        state.prewarm_stamp.as_mut().unwrap().v3_store_dir = Some(real_dir.clone());
        state.prewarm_stamp.as_mut().unwrap().v3_store_identity = Some(fixture_v3_identity());
        let before = state.clone();
        sanitize_loaded_launcher_state(&mut state);
        assert_eq!(state, before);

        assert_eq!(
            sanitize_v3_store(Some(temp_dir), Some(temp_identity())),
            (None, None)
        );
        assert_eq!(
            sanitize_v3_store(Some(real_dir.clone()), Some(fixture_v3_identity())),
            (Some(real_dir), Some(fixture_v3_identity()))
        );
    }
}
