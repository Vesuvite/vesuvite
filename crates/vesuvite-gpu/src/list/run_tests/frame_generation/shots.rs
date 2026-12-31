//! A screenshot: decided once for a present. Our panels are missing in the frame that is read back, and in no other.

use vesuvite_gpu_abi::BarrierLayout;

use super::*;

struct Shots {
    log: Log,
    title: ImageId,
    path: std::path::PathBuf,
}

/// Whether our panels were drawn, and whether the shot was answered.
#[derive(Debug, PartialEq, Eq)]
struct Did {
    panels: bool,
    answered: bool,
}

impl Shots {
    fn set_up(name: &str) -> Option<Self> {
        let log = isolated(&format!("frame_generation::shots::{name}"))?;
        log.done.store(1 << 40, std::sync::atomic::Ordering::Release);
        log.opens_stage(SIZE);
        crate::overlay::show(crate::overlay::Panel { columns: 8, rows: Vec::new() });
        assert!(crate::overlay::shown());
        let title = crate::resource::host_resource(texture(RGBA8, 1)).expect("made");
        Some(Self { log, title, path: std::env::temp_dir().join(format!("vesuvite-shot-{}.png", std::process::id())) })
    }

    fn presents(&self) -> Did {
        let host = crate::host::host().unwrap();
        host.present_image(self.title, SIZE[0], SIZE[1], DxgiFormat::R8G8B8A8_UNORM, 1);
        let said = self.log.stage.take();
        let first = said.iter().find(|s| s.starts_with("bind")).map(|s| s.rsplit(' ').next().unwrap().parse().unwrap()).unwrap_or_else(|| panic!("{said:?}"));
        // The panels are copied into the picture behind the planes.
        let to_copy = format!("{:?}", [BarrierLayout::RENDER_TARGET.0, BarrierLayout::COPY_DEST.0]);
        let panels = self.log.take(CmdListHandle::from_parts(first, 1)).iter().any(|s| s.starts_with("barrier") && s.contains(&to_copy));
        Did { panels, answered: crate::capture::shot().is_some() }
    }
}

const PLAIN: Did = Did { panels: true, answered: false };
const SHOT: Did = Did { panels: false, answered: true };

#[test]
fn a_shot_asked_for_during_the_present_is_the_next_ones_and_costs_this_one_no_panels() {
    let Some(shots) = Shots::set_up("a_shot_asked_for_during_the_present_is_the_next_ones_and_costs_this_one_no_panels") else { return };
    assert_eq!(shots.presents(), PLAIN);
    crate::capture::shoot(shots.path.clone());
    assert_eq!([shots.presents(), shots.presents()], [SHOT, PLAIN]);
    let path = shots.path.clone();
    shots.log.stage.stops_at("acquire", move || crate::capture::shoot(path));
    assert_eq!([shots.presents(), shots.presents(), shots.presents()], [PLAIN, SHOT, PLAIN]);
}

#[test]
fn a_shot_that_cannot_be_taken_costs_no_panels_and_is_taken_later() {
    let Some(shots) = Shots::set_up("a_shot_that_cannot_be_taken_costs_no_panels_and_is_taken_later") else { return };
    // The presents' own lists are there from here on.
    assert!((0..4).all(|_| shots.presents() == PLAIN));
    crate::capture::shoot(shots.path.clone());
    shots.log.stage.goes_wrong(Wrong { no_list: true, ..Wrong::default() });
    assert_eq!([shots.presents(), shots.presents()], [PLAIN, PLAIN]);
    shots.log.stage.goes_wrong(Wrong::default());
    assert_eq!([shots.presents(), shots.presents()], [SHOT, PLAIN]);
}
