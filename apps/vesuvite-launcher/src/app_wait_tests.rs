//! What the window says while a press on Play waits.

use super::*;
use crate::ui::fixtures::model_fixture;
use crate::ui::render_for_test;

const LOADING: &str = "Loading settings before launch";
const CHECKING: &str = "Checking shaders before launch";

fn shown(model: &AppModel) -> String {
    render_for_test(model, &mut UiLocal::default(), egui::vec2(1440.0, 1800.0)).0.join("\n")
}

/// The words of the last toast, and the window once the toasts are gone.
fn said(model: &AppModel) -> (String, String) {
    let mut later = model.clone();
    later.toasts.clear();
    (model.toasts.last().map(|(toast, _)| toast.text.clone()).unwrap_or_default(), shown(&later))
}

#[test]
fn play_names_the_shader_check_while_only_that_runs() {
    let (mut model, mut local) = (model_fixture(), UiLocal::default());
    model.cache = Probe::Pending;
    let _ = reduce(&mut model, &mut local, Action::Play);
    assert_eq!(model.pending_launch, Some(PendingLaunch::Play));
    let (toast, window) = said(&model);
    assert!(toast.contains(CHECKING), "{toast}");
    assert!(window.contains(CHECKING) && !window.contains(LOADING), "{window}");
}

#[test]
fn play_names_the_settings_only_until_they_are_loaded() {
    let (mut model, mut local) = (model_fixture(), UiLocal::default());
    let settings = model.settings.ready().cloned().expect("settings");
    model.settings = Probe::Pending;
    model.cache = Probe::Pending;
    let _ = reduce(&mut model, &mut local, Action::Play);
    let (toast, window) = said(&model);
    assert!(toast.contains(LOADING), "{toast}");
    assert!(window.contains(LOADING) && !window.contains(CHECKING), "{window}");

    let loaded = Event::SettingsLoaded {
        generation: model.settings_gen,
        title_id: model.title.as_ref().expect("title").title_id(),
        result: Ok(Box::new(settings)),
    };
    let _ = apply(&mut model, &mut local, loaded);
    assert_eq!(model.pending_launch, Some(PendingLaunch::Play));
    let (_, window) = said(&model);
    assert!(window.contains(CHECKING) && !window.contains(LOADING), "{window}");
}
