use std::path::PathBuf;

use egui::{
    Align, CornerRadius, Frame, Layout, Margin, Rect, RichText, Sense, Stroke, TextEdit, Vec2,
    pos2, vec2,
};

use crate::model::{
    Action, AppModel, FolderVerdict, GpuInfo, LEGAL_NOTE, Probe, TitleFolder, Tone, UiLocal,
};
use crate::theme::{self, ButtonKind, color, size};
use crate::ui::art;

const NO_RUNTIME_BODY: &str =
    "Install a Vulkan 1.3 driver for your graphics card, then check again.";

pub fn step1_status(model: &AppModel) -> (Tone, &'static str) {
    match model.title.as_ref().map(|t| &t.verdict) {
        Some(FolderVerdict::Valid) => (Tone::Warm, "Local title folder verified"),
        Some(FolderVerdict::NoManifest) => (
            Tone::Warning,
            "Local folder readable (using default storage settings)",
        ),
        Some(FolderVerdict::InsideRepo { .. }) => (
            Tone::Error,
            "Folder cannot be inside the Vesuvite source directory",
        ),
        Some(FolderVerdict::MissingExecutable) => {
            (Tone::Error, "No game executable found in this folder")
        }
        Some(FolderVerdict::Unreadable(_)) => (Tone::Error, "This folder cannot be read"),
        None => (
            Tone::Neutral,
            "Choose the folder containing your local Scarlett title",
        ),
    }
}

enum GpuState<'a> {
    Pending,
    Ready(&'a GpuInfo),
    BelowMinimum(&'a GpuInfo),
    Failed(&'a str),
}

fn gpu_state(model: &AppModel) -> GpuState<'_> {
    match &model.gpu {
        Probe::Pending => GpuState::Pending,
        Probe::Failed(message) => GpuState::Failed(message),
        Probe::Ready(report) if report.chosen.meets_minimum() => GpuState::Ready(&report.chosen),
        Probe::Ready(report) => GpuState::BelowMinimum(&report.chosen),
    }
}

fn title_ok(model: &AppModel) -> bool {
    model.title.as_ref().is_some_and(TitleFolder::can_continue)
}

pub fn continue_enabled(model: &AppModel) -> bool {
    title_ok(model) && matches!(gpu_state(model), GpuState::Ready(_))
}

fn gpu_failed(model: &AppModel) -> bool {
    matches!(
        gpu_state(model),
        GpuState::Failed(_) | GpuState::BelowMinimum(_)
    )
}

pub fn show(ui: &mut egui::Ui, model: &AppModel, local: &mut UiLocal, out: &mut Vec<Action>) {
    super::column(ui, size::FOCUS_COL_W, |ui| {
        masthead(ui, model);
        ui.add_space(24.0);
        if matches!(
            model.title.as_ref().map(|t| &t.verdict),
            Some(FolderVerdict::InsideRepo { .. })
        ) {
            let action = theme::banner(
                ui,
                Tone::Error,
                "Choose a folder outside the Vesuvite program directory",
                "so your game files stay separate.",
                Some("Browse Another Folder\u{2026}"),
            );
            if action.is_some_and(|r| r.clicked()) {
                out.push(Action::PickTitleFolder);
            }
            ui.add_space(16.0);
        }
        folder_card(ui, model, local, out);
        ui.add_space(20.0);
        gpu_card(ui, model, out);
        ui.add_space(16.0);
        details(ui, model, local);
        ui.add_space(24.0);
        footer(ui, model, out);
        ui.add_space(size::PAGE_PAD);
    });
}

fn masthead(ui: &mut egui::Ui, model: &AppModel) {
    let (tone, _) = step1_status(model);
    ui.horizontal(|ui| {
        let (mark, _) = ui.allocate_exact_size(Vec2::splat(40.0), Sense::hover());
        art::prism(ui.painter(), mark.center(), 40.0);
        ui.add_space(8.0);
        ui.vertical(|ui| {
            theme::heading(ui, 32.0, "Welcome to Vesuvite");
            ui.label(
                RichText::new(
                    "Select your local Scarlett folder to get started \u{2014} takes under 30 seconds.",
                )
                .font(theme::sans(14.0))
                .color(color::CALCITE_300),
            );
        });
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let step_color = if tone == Tone::Error {
                color::OXIDE_300
            } else {
                color::VES_300
            };
            ui.label(
                RichText::new("1. Local Folder  \u{2014}  2. GPU Check")
                    .font(theme::sans(12.0))
                    .color(step_color),
            );
        });
    });
}

fn mirror_selected_folder(ui: &egui::Ui, model: &AppModel, local: &mut UiLocal) {
    let Some(title) = &model.title else {
        return;
    };
    let selected = title.selected.display().to_string();
    let key = ui.id().with("mirrored_folder");
    let last: Option<String> = ui.data(|d| d.get_temp(key));
    if last.as_deref() != Some(selected.as_str()) {
        local.typed_folder = selected.clone();
        ui.data_mut(|d| d.insert_temp(key, selected));
    }
}

fn folder_card(ui: &mut egui::Ui, model: &AppModel, local: &mut UiLocal, out: &mut Vec<Action>) {
    let (tone, status) = step1_status(model);
    let border = match tone {
        Tone::Warning | Tone::Error => Some(tone),
        _ => None,
    };
    mirror_selected_folder(ui, model, local);
    theme::card(ui, border, true, |ui| {
        ui.set_width(ui.available_width());
        theme::eyebrow(ui, "STEP 1 OF 2");
        theme::heading(ui, 16.0, "Point to Your Local Scarlett Folder");
        ui.label(
            RichText::new(LEGAL_NOTE)
                .font(theme::sans(13.0))
                .color(color::CALCITE_300),
        );
        ui.add_space(12.0);

        ui.horizontal(|ui| {
            let id = ui.id().with("typed_folder");
            let field_w = (ui.available_width() - 164.0 - ui.spacing().item_spacing.x).max(120.0);
            let edit = TextEdit::singleline(&mut local.typed_folder)
                .id(id)
                .font(theme::mono(13.0))
                .hint_text("Paste or type the folder path")
                .margin(Margin {
                    left: 40,
                    right: 12,
                    top: 13,
                    bottom: 13,
                })
                .desired_width(field_w);
            let response = ui.add(edit);
            art::folder(
                ui.painter(),
                Rect::from_center_size(
                    pos2(response.rect.left() + 20.0, response.rect.center().y),
                    vec2(16.0, 14.0),
                ),
                color::CALCITE_500,
            );
            let entered = response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            let typed = local.typed_folder.trim().to_owned();
            if entered && !typed.is_empty() {
                out.push(Action::UseTypedFolder(PathBuf::from(typed)));
            }
            if theme::button(
                ui,
                ButtonKind::Secondary,
                "Browse Folder\u{2026}",
                vec2(164.0, size::H_MD),
                true,
            )
            .clicked()
            {
                out.push(Action::PickTitleFolder);
            }
        });

        let typed = local.typed_folder.trim();
        let selected = model
            .title
            .as_ref()
            .map(|t| t.selected.display().to_string());
        if !typed.is_empty() && selected.as_deref() != Some(typed) {
            ui.add_space(8.0);
            if theme::button(
                ui,
                ButtonKind::Secondary,
                "Use This Path",
                vec2(0.0, size::H_SM),
                true,
            )
            .clicked()
            {
                out.push(Action::UseTypedFolder(PathBuf::from(typed)));
            }
        }

        ui.add_space(12.0);
        status_line(ui, tone, status);
    });
}

fn status_line(ui: &mut egui::Ui, tone: Tone, text: &str) {
    let (fg, _, _) = theme::tone_colors(tone);
    ui.horizontal(|ui| {
        let (icon, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
        let painter = ui.painter();
        match tone {
            Tone::Warm => art::check(painter, icon.center(), 12.0, color::VES_400),
            Tone::Warning | Tone::Error => art::warning(painter, icon, fg),
            _ => {
                painter.circle_filled(icon.center(), 3.0, color::CALCITE_500);
            }
        }
        ui.label(RichText::new(text).font(theme::sans(13.0)).color(fg));
    });
}

fn boxed(
    ui: &mut egui::Ui,
    fill: egui::Color32,
    border: egui::Color32,
    add: impl FnOnce(&mut egui::Ui),
) {
    Frame::new()
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(size::R_CONTROL))
        .inner_margin(Margin::same(16))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui);
        });
}

fn gpu_card(ui: &mut egui::Ui, model: &AppModel, out: &mut Vec<Action>) {
    theme::card(ui, None, true, |ui| {
        ui.set_width(ui.available_width());
        theme::eyebrow(ui, "STEP 2 OF 2");
        theme::heading(ui, 16.0, "Automatic Hardware Check");
        ui.add_space(8.0);
        match gpu_state(model) {
            GpuState::Pending => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(
                        RichText::new("Checking your graphics card\u{2026}")
                            .font(theme::sans(14.0))
                            .color(color::CALCITE_300),
                    );
                });
            }
            GpuState::Ready(gpu) => ready_box(ui, gpu),
            GpuState::BelowMinimum(gpu) => {
                let detail = format!(
                    "Found {} with {}. Vulkan 1.3 or newer is required.",
                    gpu.name,
                    gpu.vulkan_label()
                );
                failed_box(ui, model, &detail, out);
            }
            GpuState::Failed(message) => {
                let detail = if model.dev() {
                    format!("{NO_RUNTIME_BODY} ({message})")
                } else {
                    NO_RUNTIME_BODY.to_owned()
                };
                failed_box(ui, model, &detail, out);
            }
        }
    });
}

fn driver_note(gpu: &GpuInfo) -> Option<(Tone, &'static str)> {
    use crate::model::{DeviceKind, DriverKind};
    if gpu.driver == DriverKind::Lavapipe || gpu.device_kind == DeviceKind::Cpu {
        return Some((
            Tone::Warning,
            "This is a software renderer, so expect very low frame rates.",
        ));
    }
    if gpu.driver == DriverKind::MesaRadv {
        return Some((Tone::Info, "Using the open-source AMD driver (Mesa)."));
    }
    None
}

fn ready_box(ui: &mut egui::Ui, gpu: &GpuInfo) {
    boxed(ui, color::VES_900, color::VES_500, |ui| {
        ui.horizontal(|ui| {
            let (badge, _) = ui.allocate_exact_size(Vec2::splat(24.0), Sense::hover());
            ui.painter()
                .circle_filled(badge.center(), 12.0, color::VES_500);
            art::check(ui.painter(), badge.center(), 12.0, color::OBSIDIAN_950);
            ui.add_space(4.0);
            ui.vertical(|ui| {
                ui.label(
                    RichText::new(format!("GPU Ready \u{2014} {}", gpu.name))
                        .font(theme::sans(15.0))
                        .color(color::CALCITE_50)
                        .strong(),
                );
                ui.label(
                    RichText::new(format!("{} ready for smooth gameplay", gpu.vulkan_label()))
                        .font(theme::sans(13.0))
                        .color(color::VES_300),
                );
            });
        });
    });
    if let Some((tone, note)) = driver_note(gpu) {
        ui.add_space(8.0);
        ui.label(
            RichText::new(note)
                .font(theme::sans(12.5))
                .color(theme::tone_colors(tone).0),
        );
    }
}

fn failed_box(ui: &mut egui::Ui, model: &AppModel, detail: &str, out: &mut Vec<Action>) {
    let _ = model;
    boxed(ui, color::OXIDE_900, color::OXIDE_400, |ui| {
        ui.horizontal(|ui| {
            let (icon, _) = ui.allocate_exact_size(Vec2::splat(24.0), Sense::hover());
            art::warning(ui.painter(), icon, color::OXIDE_300);
            ui.add_space(4.0);
            ui.vertical(|ui| {
                ui.label(
                    RichText::new("No compatible graphics driver found")
                        .font(theme::sans(15.0))
                        .color(color::CALCITE_50)
                        .strong(),
                );
                ui.label(
                    RichText::new(detail)
                        .font(theme::sans(13.0))
                        .color(color::OXIDE_300),
                );
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if theme::button(
                    ui,
                    ButtonKind::Secondary,
                    "Check Again",
                    vec2(0.0, size::H_SM),
                    true,
                )
                .clicked()
                {
                    out.push(Action::RecheckGpu);
                }
            });
        });
    });
}

fn details(ui: &mut egui::Ui, model: &AppModel, local: &mut UiLocal) {
    let dev = model.dev();
    let api = model
        .gpu
        .ready()
        .map_or_else(|| "Vulkan".to_owned(), |r| r.chosen.vulkan_label());
    let summary = if dev {
        "Auto-expanded in Developer Mode".to_owned()
    } else {
        format!("{api} \u{00B7} Manifest \u{00B7} Storage paths")
    };
    let open = local.setup_details_open;
    let clicked = theme::disclosure(
        ui,
        open,
        dev,
        "Technical details",
        "Technical details",
        &summary,
    );
    if clicked && !dev {
        local.setup_details_open = !open;
    }
    if !(open || dev) {
        return;
    }
    theme::recessed(ui, |ui| {
        ui.set_width(ui.available_width());
        let blocked = match model.title.as_ref().map(|t| &t.verdict) {
            Some(FolderVerdict::InsideRepo { root }) => Some(root.display().to_string()),
            _ => None,
        };
        check_tile(
            ui,
            "ensure_outside_repo()",
            if blocked.is_some() { "BLOCKED" } else { "PASS" },
            if blocked.is_some() {
                Tone::Error
            } else {
                Tone::Warm
            },
            blocked
                .as_deref()
                .unwrap_or("No .vesuvite-root ancestor detected"),
        );
        let manifest = model.title.as_ref().and_then(|t| t.manifest.as_ref());
        let manifest_text = match manifest {
            Some(m) => format!(
                "TitleId: {} \u{00B7} StoreId: {} \u{00B7} PLS: {} MiB",
                m.title_id_text
                    .clone()
                    .unwrap_or_else(|| format!("{:08X}", m.title_id)),
                m.store_id,
                m.pls_mb
            ),
            None => {
                "TitleId: 00000000 \u{00B7} StoreId: None (fallback) \u{00B7} PLS: 0 MiB".to_owned()
            }
        };
        check_tile(
            ui,
            "MicrosoftGame.config XML",
            if manifest.is_some() {
                "VERIFIED"
            } else {
                "FALLBACK"
            },
            if manifest.is_some() {
                Tone::Warm
            } else {
                Tone::Warning
            },
            &manifest_text,
        );

        if let Some(report) = model.gpu.ready() {
            ui.add_space(8.0);
            theme::eyebrow(
                ui,
                &format!(
                    "{} EXTENSION CHECKLIST \u{00B7} {}",
                    report.chosen.vulkan_label().to_uppercase(),
                    report.chosen.wave_label()
                ),
            );
            for (name, present) in &report.chosen.extensions {
                theme::kv_row(
                    ui,
                    name,
                    if *present { "PASS" } else { "UNAVAILABLE" },
                    true,
                );
            }
        }

        ui.add_space(8.0);
        theme::eyebrow(ui, "STORAGE PATHS");
        theme::kv_row(
            ui,
            "Cache",
            &format!(
                "{} ({})",
                model.paths.cache_dir.display(),
                model.paths.cache_from.label()
            ),
            true,
        );
        theme::kv_row(
            ui,
            "Data",
            &format!(
                "{} ({})",
                model.paths.data_dir.display(),
                model.paths.data_from.label()
            ),
            true,
        );
        if let Some(cache) = model.cache.ready() {
            theme::kv_row(
                ui,
                "Pipelines",
                &format!(
                    "{} ({})",
                    cache.pipelines_dir.display(),
                    cache.pipelines_from.label()
                ),
                true,
            );
        }
    });
}

fn check_tile(ui: &mut egui::Ui, title: &str, tag: &str, tone: Tone, detail: &str) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(title)
                .font(theme::mono(12.0))
                .color(color::CALCITE_50),
        );
        theme::dev_pill(ui, tone, tag);
    });
    ui.label(
        RichText::new(detail)
            .font(theme::mono(11.0))
            .color(color::CALCITE_500),
    );
    ui.add_space(6.0);
}

fn footer(ui: &mut egui::Ui, model: &AppModel, out: &mut Vec<Action>) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("You can change this folder or adjust graphics anytime in Settings.")
                .font(theme::sans(12.0))
                .color(color::CALCITE_500),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let enabled = continue_enabled(model);
            if theme::button(
                ui,
                ButtonKind::Primary,
                "Continue to Vesuvite \u{2192}",
                vec2(260.0, size::H_LG),
                enabled,
            )
            .clicked()
            {
                out.push(Action::ContinueFromSetup);
            }
            if title_ok(model)
                && gpu_failed(model)
                && theme::button(
                    ui,
                    ButtonKind::Ghost,
                    "Continue anyway",
                    vec2(0.0, size::H_LG),
                    true,
                )
                .clicked()
            {
                out.push(Action::ContinueFromSetup);
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{DeviceKind, DriverKind, PLAYER_BANLIST, Screen};
    use crate::ui::fixtures::{Harness, model_fixture};
    use crate::ui::render_for_test;

    fn setup_model() -> AppModel {
        let mut model = model_fixture();
        model.screen = Screen::Setup;
        model
    }

    fn with_verdict(verdict: FolderVerdict) -> AppModel {
        let mut model = setup_model();
        if let Some(title) = &mut model.title {
            title.verdict = verdict;
        }
        model
    }

    fn shown(model: &AppModel) -> String {
        let mut local = UiLocal::default();
        render_for_test(model, &mut local, vec2(1440.0, 1800.0))
            .0
            .join("\n")
    }

    fn weak_gpu(model: &mut AppModel, api: (u32, u32, u32)) {
        if let Probe::Ready(report) = &mut model.gpu {
            report.chosen.api_version = api;
        }
    }

    #[test]
    fn step1_status_matrix() {
        let cases = [
            (
                FolderVerdict::Valid,
                Tone::Warm,
                "Local title folder verified",
            ),
            (
                FolderVerdict::NoManifest,
                Tone::Warning,
                "Local folder readable (using default storage settings)",
            ),
            (
                FolderVerdict::InsideRepo {
                    root: "/opt/vesuvite".into(),
                },
                Tone::Error,
                "Folder cannot be inside the Vesuvite source directory",
            ),
            (
                FolderVerdict::MissingExecutable,
                Tone::Error,
                "No game executable found in this folder",
            ),
            (
                FolderVerdict::Unreadable("denied".to_owned()),
                Tone::Error,
                "This folder cannot be read",
            ),
        ];
        for (verdict, tone, copy) in cases {
            assert_eq!(step1_status(&with_verdict(verdict)), (tone, copy));
        }
        let mut none = setup_model();
        none.title = None;
        assert_eq!(
            step1_status(&none),
            (
                Tone::Neutral,
                "Choose the folder containing your local Scarlett title"
            )
        );
    }

    #[test]
    fn continue_enabled_matrix() {
        assert!(continue_enabled(&setup_model()));
        assert!(continue_enabled(&with_verdict(FolderVerdict::NoManifest)));
        assert!(!continue_enabled(&with_verdict(
            FolderVerdict::InsideRepo {
                root: "/opt/vesuvite".into()
            }
        )));
        let mut no_exe = setup_model();
        if let Some(t) = &mut no_exe.title {
            t.exe = None;
            t.verdict = FolderVerdict::MissingExecutable;
        }
        assert!(!continue_enabled(&no_exe));
        let mut no_title = setup_model();
        no_title.title = None;
        assert!(!continue_enabled(&no_title));
        let mut pending = setup_model();
        pending.gpu = Probe::Pending;
        assert!(!continue_enabled(&pending));
        let mut failed = setup_model();
        failed.gpu = Probe::Failed("none".to_owned());
        assert!(!continue_enabled(&failed));
        let mut old = setup_model();
        weak_gpu(&mut old, (1, 2, 0));
        assert!(!continue_enabled(&old));
    }

    #[test]
    fn renders_masthead_legal_copy_and_ready_gpu() {
        let text = shown(&setup_model());
        for needle in [
            "Welcome to Vesuvite",
            "Vesuvite does not include or distribute game files.",
            "STEP 1 OF 2",
            "Point to Your Local Scarlett Folder",
            "Browse Folder\u{2026}",
            "Local title folder verified",
            "STEP 2 OF 2",
            "Automatic Hardware Check",
            "GPU Ready \u{2014} NVIDIA GeForce RTX 4090",
            "Vulkan 1.4 ready for smooth gameplay",
            "Technical details",
            "Vulkan 1.4 \u{00B7} Manifest \u{00B7} Storage paths",
            "You can change this folder or adjust graphics anytime in Settings.",
            "Continue to Vesuvite \u{2192}",
        ] {
            assert!(text.contains(needle), "missing {needle:?} in\n{text}");
        }
        assert!(!text.contains("Continue anyway"));
        for term in PLAYER_BANLIST {
            assert!(!text.contains(term), "banned {term:?} in\n{text}");
        }
    }

    #[test]
    fn browse_and_continue_emit_actions() {
        let model = setup_model();
        let mut local = UiLocal::default();
        let out = Harness::new().click_text(&model, &mut local, "Browse Folder\u{2026}");
        assert_eq!(out, vec![Action::PickTitleFolder]);
        let out = Harness::new().click_text(&model, &mut local, "Continue to Vesuvite \u{2192}");
        assert_eq!(out, vec![Action::ContinueFromSetup]);
    }

    #[test]
    fn disabled_continue_does_not_emit() {
        let mut model = setup_model();
        model.gpu = Probe::Pending;
        let mut local = UiLocal::default();
        let out = Harness::new().click_text(&model, &mut local, "Continue to Vesuvite \u{2192}");
        assert!(out.is_empty(), "{out:?}");
    }

    #[test]
    fn typed_path_can_be_used() {
        let model = setup_model();
        let mut local = UiLocal::default();
        let mut harness = Harness::new();
        let mut sink = Vec::new();
        harness.frame(&model, &mut local, Vec::new(), &mut sink);
        assert_eq!(local.typed_folder, "/mnt/nvme/scarlett-title");
        local.typed_folder = "/mnt/nvme/another-title".to_owned();
        let out = harness.click_text(&model, &mut local, "Use This Path");
        assert_eq!(
            out,
            vec![Action::UseTypedFolder(PathBuf::from(
                "/mnt/nvme/another-title"
            ))]
        );
    }

    #[test]
    fn inside_repo_shows_guidance_banner() {
        let model = with_verdict(FolderVerdict::InsideRepo {
            root: "/opt/vesuvite".into(),
        });
        let text = shown(&model);
        assert!(text.contains("Choose a folder outside the Vesuvite program directory"));
        assert!(text.contains("so your game files stay separate."));
        assert!(text.contains("Folder cannot be inside the Vesuvite source directory"));
        let mut local = UiLocal::default();
        let out = Harness::new().click_text(&model, &mut local, "Browse Another Folder\u{2026}");
        assert_eq!(out, vec![Action::PickTitleFolder]);
    }

    #[test]
    fn gpu_failure_offers_recheck_and_explicit_continue() {
        for apply in [
            (|m: &mut AppModel| m.gpu = Probe::Failed("no device".to_owned())) as fn(&mut AppModel),
            |m| weak_gpu(m, (1, 1, 0)),
        ] {
            let mut model = setup_model();
            apply(&mut model);
            let text = shown(&model);
            assert!(
                text.contains("No compatible graphics driver found"),
                "{text}"
            );
            assert!(text.contains("Check Again"));
            assert!(text.contains("Continue anyway"));
            assert!(!text.contains("GPU Ready"));
            let mut local = UiLocal::default();
            let out = Harness::new().click_text(&model, &mut local, "Check Again");
            assert_eq!(out, vec![Action::RecheckGpu]);
            let out = Harness::new().click_text(&model, &mut local, "Continue anyway");
            assert_eq!(out, vec![Action::ContinueFromSetup]);
        }
    }

    #[test]
    fn pending_gpu_shows_checking_copy() {
        let mut model = setup_model();
        model.gpu = Probe::Pending;
        let text = shown(&model);
        assert!(text.contains("Checking your graphics card\u{2026}"));
        assert!(!text.contains("Continue anyway"));
    }

    #[test]
    fn honest_driver_notes() {
        let mut radv = setup_model();
        if let Probe::Ready(report) = &mut radv.gpu {
            report.chosen.driver = DriverKind::MesaRadv;
            report.chosen.name = "AMD Radeon RX 7900 XTX".to_owned();
        }
        assert!(shown(&radv).contains("Using the open-source AMD driver (Mesa)."));
        let mut soft = setup_model();
        if let Probe::Ready(report) = &mut soft.gpu {
            report.chosen.driver = DriverKind::Lavapipe;
            report.chosen.device_kind = DeviceKind::Cpu;
        }
        assert!(shown(&soft).contains("software renderer"));
    }

    #[test]
    fn technical_details_stay_hidden_until_opened() {
        let model = setup_model();
        let closed = shown(&model);
        assert!(!closed.contains("MicrosoftGame.config"));
        assert!(!closed.contains("ensure_outside_repo"));

        let mut local = UiLocal {
            setup_details_open: true,
            ..UiLocal::default()
        };
        let opened = render_for_test(&model, &mut local, vec2(1440.0, 1800.0))
            .0
            .join("\n");
        for needle in [
            "ensure_outside_repo()",
            "PASS",
            "MicrosoftGame.config XML",
            "VERIFIED",
            "TitleId: 12345678",
            "VK_EXT_descriptor_buffer",
            "STORAGE PATHS",
            "/var/tmp/vesuvite-cache",
        ] {
            assert!(opened.contains(needle), "missing {needle:?} in\n{opened}");
        }

        let mut dev = setup_model();
        dev.state.developer_mode = true;
        let forced = shown(&dev);
        assert!(forced.contains("Auto-expanded in Developer Mode"));
        assert!(forced.contains("MicrosoftGame.config XML"));
    }

    #[test]
    fn no_manifest_uses_fallback_tile() {
        let mut model = with_verdict(FolderVerdict::NoManifest);
        if let Some(t) = &mut model.title {
            t.manifest = None;
        }
        let mut local = UiLocal {
            setup_details_open: true,
            ..UiLocal::default()
        };
        let text = render_for_test(&model, &mut local, vec2(1440.0, 1800.0))
            .0
            .join("\n");
        assert!(text.contains("FALLBACK"));
        assert!(text.contains("StoreId: None (fallback)"));
    }
}
