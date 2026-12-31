use std::time::Duration;

use crate::model::Event;

// Compensate for egui's ~16.7 ms predicted_frame_time subtraction so effective wakeup is ~33 ms (~30 fps).
pub const CADENCE_ANIMATING_FOCUSED: Duration = Duration::from_millis(50);
pub const CADENCE_ANIMATING_UNFOCUSED: Duration = Duration::from_millis(1000);
pub const CADENCE_GAME_RUNNING: Duration = Duration::from_secs(1);
pub const CADENCE_TOASTS: Duration = Duration::from_millis(250);
pub const PREWARM_LINE_COALESCE: Duration = Duration::from_millis(500);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RepaintInputs {
    pub animating: bool,
    pub game_running: bool,
    pub toasts: bool,
    pub focused: bool,
    pub minimized: bool,
    pub stop_armed_remaining: Option<Duration>,
    pub checkpoint_remaining: Option<Duration>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wake {
    Now,
    Within(Duration),
    Never,
}

pub fn cadence(i: &RepaintInputs) -> Option<Duration> {
    if i.minimized {
        return None;
    }
    let mut best: Option<Duration> = None;
    let mut consider = |d: Duration| {
        best = Some(match best {
            Some(cur) => cur.min(d),
            None => d,
        });
    };
    if i.animating {
        consider(if i.focused {
            CADENCE_ANIMATING_FOCUSED
        } else {
            CADENCE_ANIMATING_UNFOCUSED
        });
    }
    if i.game_running {
        consider(CADENCE_GAME_RUNNING);
    }
    if i.toasts {
        consider(CADENCE_TOASTS);
    }
    if let Some(rem) = i.stop_armed_remaining.filter(|d| !d.is_zero()) {
        consider(rem);
    }
    if let Some(rem) = i.checkpoint_remaining {
        consider(rem.max(Duration::from_millis(1)));
    }
    best
}

pub fn wake_for(event: &Event) -> Wake {
    match event {
        Event::GameLine(_) => Wake::Never,
        Event::PrewarmLine(_) => Wake::Within(PREWARM_LINE_COALESCE),
        _ => Wake::Now,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::model::{
        CacheReadiness, CacheReport, ExitInfo, LogLevel, LogLine, LogStream, PickPurpose,
        PlayerSettings, PrewarmProgress, Provenance,
    };

    fn sample_line() -> LogLine {
        LogLine {
            stream: LogStream::Stdout,
            level: LogLevel::Info,
            text: "line".to_owned(),
        }
    }

    fn sample_exit() -> ExitInfo {
        ExitInfo {
            code: Some(0),
            success: true,
            killed_by_launcher: false,
        }
    }

    #[test]
    fn cadence_minimized_always_none() {
        for animating in [false, true] {
            for game_running in [false, true] {
                for toasts in [false, true] {
                    for focused in [false, true] {
                        let inputs = RepaintInputs {
                            animating,
                            game_running,
                            toasts,
                            focused,
                            minimized: true,
                            stop_armed_remaining: Some(Duration::from_millis(500)),
                            checkpoint_remaining: Some(Duration::from_secs(5)),
                        };
                        assert_eq!(cadence(&inputs), None, "minimized must suppress repaints: {inputs:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn cadence_truth_table() {
        assert_eq!(cadence(&RepaintInputs::default()), None);
        assert_eq!(
            cadence(&RepaintInputs {
                focused: true,
                ..Default::default()
            }),
            None
        );
        assert_eq!(
            cadence(&RepaintInputs {
                animating: true,
                focused: true,
                ..Default::default()
            }),
            Some(Duration::from_millis(50))
        );
        assert_eq!(
            cadence(&RepaintInputs {
                animating: true,
                focused: false,
                ..Default::default()
            }),
            Some(Duration::from_millis(1000))
        );
        assert_eq!(
            cadence(&RepaintInputs {
                animating: true,
                toasts: true,
                focused: false,
                ..Default::default()
            }),
            Some(Duration::from_millis(250))
        );
        assert_eq!(
            cadence(&RepaintInputs {
                game_running: true,
                focused: true,
                ..Default::default()
            }),
            Some(Duration::from_millis(1000))
        );
        assert_eq!(
            cadence(&RepaintInputs {
                game_running: true,
                focused: false,
                ..Default::default()
            }),
            Some(Duration::from_millis(1000))
        );
        assert_eq!(
            cadence(&RepaintInputs {
                toasts: true,
                focused: true,
                ..Default::default()
            }),
            Some(Duration::from_millis(250))
        );
        assert_eq!(
            cadence(&RepaintInputs {
                toasts: true,
                focused: false,
                ..Default::default()
            }),
            Some(Duration::from_millis(250))
        );
        assert_eq!(
            cadence(&RepaintInputs {
                animating: true,
                game_running: true,
                toasts: true,
                focused: true,
                minimized: false,
                stop_armed_remaining: None,
                checkpoint_remaining: None,
            }),
            Some(Duration::from_millis(50))
        );
    }

    #[test]
    fn cadence_unfocused_rate_floor() {
        for animating in [false, true] {
            for game_running in [false, true] {
                for toasts in [false, true] {
                    let inputs = RepaintInputs {
                        animating,
                        game_running,
                        toasts,
                        focused: false,
                        minimized: false,
                        stop_armed_remaining: None,
                        checkpoint_remaining: None,
                    };
                    let got = cadence(&inputs);
                    if let Some(d) = got {
                        let floor = if toasts {
                            Duration::from_millis(250)
                        } else {
                            Duration::from_millis(1000)
                        };
                        assert!(
                            d >= floor,
                            "unfocused cadence {d:?} faster than floor {floor:?} for {inputs:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn wake_for_all_event_classes() {
        assert_eq!(wake_for(&Event::GameLine(sample_line())), Wake::Never);
        assert_eq!(
            wake_for(&Event::PrewarmLine(sample_line())),
            Wake::Within(Duration::from_millis(500))
        );
        assert_eq!(
            wake_for(&Event::PrewarmProgress(PrewarmProgress::default())),
            Wake::Now
        );
        assert_eq!(wake_for(&Event::PrewarmStarted { pid: 100 }), Wake::Now);
        assert_eq!(
            wake_for(&Event::PrewarmExited {
                exit: sample_exit(),
                summary: None,
            }),
            Wake::Now
        );
        assert_eq!(
            wake_for(&Event::GameStarted {
                pid: 200,
                veprof: None,
            }),
            Wake::Now
        );
        assert_eq!(
            wake_for(&Event::GameExited {
                exit: sample_exit(),
            }),
            Wake::Now
        );
        assert_eq!(
            wake_for(&Event::Cache(CacheReport {
                pipelines_dir: PathBuf::from("/tmp/pipelines"),
                pipelines_from: Provenance::Default,
                catalog: None,
                stores: Vec::new(),
                active_store: None,
                old_dirs: Vec::new(),
                driver_caches: Vec::new(),
                journal: crate::model::JournalSnapshot::default(),
                busy: false,
                locks_checked: true,
                total_bytes: 0,
                readiness: CacheReadiness::NoCatalog,
                probe_gen: 0,
                engine: crate::model::EngineFingerprint::default(),
                engine_selection_gen: 0,
            })),
            Wake::Now
        );
        assert_eq!(wake_for(&Event::Gpu(Err("probe failed".to_owned()))), Wake::Now);
        assert_eq!(wake_for(&Event::Picked(PickPurpose::TitleFolder, None)), Wake::Now);
        assert_eq!(
            wake_for(&Event::SettingsLoaded {
                generation: 1,
                title_id: 0,
                result: Ok(Box::new(PlayerSettings::default())),
            }),
            Wake::Now
        );
        assert_eq!(
            wake_for(&Event::SettingsSaved {
                generation: 1,
                title_id: 0,
                result: Ok(0),
                ini_changed: false,
                launch_changed: false,
            }),
            Wake::Now
        );
        assert_eq!(
            wake_for(&Event::LaunchAborted {
                for_prewarm: false,
                reason: "aborted".to_owned(),
            }),
            Wake::Now
        );
        assert_eq!(wake_for(&Event::ReportStep("step".to_owned())), Wake::Now);
        assert_eq!(wake_for(&Event::ReportDone(Err("err".to_owned()))), Wake::Now);
        assert_eq!(wake_for(&Event::RedactionPreview(Vec::new())), Wake::Now);
        assert_eq!(
            wake_for(&Event::Profile {
                baseline: false,
                result: Err("err".to_owned()),
            }),
            Wake::Now
        );
        assert_eq!(
            wake_for(&Event::PerfettoExported(Err("err".to_owned()))),
            Wake::Now
        );
    }

    #[test]
    fn egui_effective_repaint_delay_compensates_predicted_frame_time() {
        let focused_inputs = RepaintInputs {
            animating: true,
            focused: true,
            ..Default::default()
        };
        let focused_delay = cadence(&focused_inputs).expect("focused animating cadence");
        let focused_ctx = egui::Context::default();
        for _ in 0..3 {
            let _ = focused_ctx.run(egui::RawInput::default(), |_| {});
        }
        let focused_out = focused_ctx.run(egui::RawInput::default(), |ctx| {
            ctx.request_repaint_after(focused_delay);
        });
        let focused_root = focused_out
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .expect("focused root viewport output");
        assert!(
            focused_root.repaint_delay >= Duration::from_millis(30),
            "expected effective focused repaint_delay >= 30ms (~30 fps), got {:?}",
            focused_root.repaint_delay
        );

        let unfocused_inputs = RepaintInputs {
            animating: true,
            focused: false,
            ..Default::default()
        };
        let unfocused_delay = cadence(&unfocused_inputs).expect("unfocused animating cadence");
        let unfocused_ctx = egui::Context::default();
        for _ in 0..3 {
            let _ = unfocused_ctx.run(egui::RawInput::default(), |_| {});
        }
        let unfocused_out = unfocused_ctx.run(egui::RawInput::default(), |ctx| {
            ctx.request_repaint_after(unfocused_delay);
        });
        let unfocused_root = unfocused_out
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .expect("unfocused root viewport output");
        assert!(
            unfocused_root.repaint_delay >= Duration::from_millis(900),
            "expected effective unfocused repaint_delay >= 900ms, got {:?}",
            unfocused_root.repaint_delay
        );
    }

    #[test]
    fn cadence_respects_stop_armed_remaining_and_ignores_zero() {
        let with_deadline = RepaintInputs {
            game_running: true,
            stop_armed_remaining: Some(Duration::from_millis(400)),
            ..Default::default()
        };
        assert_eq!(cadence(&with_deadline), Some(Duration::from_millis(400)));

        let with_zero = RepaintInputs {
            game_running: true,
            stop_armed_remaining: Some(Duration::ZERO),
            ..Default::default()
        };
        assert_eq!(cadence(&with_zero), Some(CADENCE_GAME_RUNNING));

        let minimized = RepaintInputs {
            game_running: true,
            stop_armed_remaining: Some(Duration::from_millis(400)),
            minimized: true,
            ..Default::default()
        };
        assert_eq!(cadence(&minimized), None);
    }

    #[test]
    fn cadence_schedules_background_checkpoint_when_idle_on_home() {
        let dirty_bg = RepaintInputs {
            checkpoint_remaining: Some(Duration::from_secs(6)),
            ..Default::default()
        };
        assert_eq!(cadence(&dirty_bg), Some(Duration::from_secs(6)));

        let zero_cp = RepaintInputs {
            checkpoint_remaining: Some(Duration::ZERO),
            ..Default::default()
        };
        assert_eq!(cadence(&zero_cp), Some(Duration::from_millis(1)));
    }
}
