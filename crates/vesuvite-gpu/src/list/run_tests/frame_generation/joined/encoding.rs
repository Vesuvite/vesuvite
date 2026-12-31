//! What the title says of a plane's colours goes with it to the swapchain's pictures and to the generator, whatever it is stored in.

use super::*;

const SDR: u32 = 0;
const HDR10: u32 = 12;
const RGB10A2: u32 = 24;
const HDR_DISPLAY: &[(&str, &str)] = &[("VSV_HDR", "1")];

impl Title {
    fn window(&self, hdr10: bool) {
        self.log.stage.goes_wrong(Wrong { hdr10, ..Wrong::default() });
    }

    /// A frame of `planes`, and how each was taken over: into the title's own picture, then into the generated one.
    fn taken(&self, planes: &[(This, u32)]) -> (Did, Vec<u32>) {
        self.log.stage.flags();
        (self.tagged_frame(planes), self.log.stage.flags())
    }
}

#[test]
fn every_source_is_changed_for_the_window_it_is_shown_in_alike_in_both_pictures() {
    let Some(title) = Title::set_up("encoding::every_source_is_changed_for_the_window_it_is_shown_in_alike_in_both_pictures", true, HDR_DISPLAY) else { return };
    assert!(crate::hdr::display_info().is_some(), "an HDR display is advertised");
    let (eight, ten) = (texture(RGBA8, 1), texture(RGB10A2, 1));
    assert_eq!(title.taken(&[(eight, SDR)]).0, ALONE, "the first has no inputs");
    for (source, name, [in_sdr, in_hdr10]) in [((eight, SDR), "SDR 8 bits", [0, 2]), ((ten, SDR), "SDR 10 bits", [0, 2]), ((ten, HDR10), "PQ 10 bits", [4, 1])] {
        title.window(false);
        assert_eq!(title.taken(&[source]), (ANEW, vec![in_sdr]), "{name}, SDR window, alone");
        for (hdr10, wanted) in [(false, in_sdr), (true, in_hdr10), (false, in_sdr)] {
            title.window(hdr10);
            assert_eq!(title.taken(&[source]), (PAIR, vec![wanted; 2]), "{name}, HDR10 window: {hdr10}");
        }
    }
    let made: Vec<bool> = title.log.stage.made().iter().map(|made| made.hdr).collect();
    assert_eq!(made, [false, false, true], "the generator is told the source's encoding and not the window's");
}

#[test]
fn another_encoding_in_the_same_format_starts_history_anew_with_a_feature_made_for_it() {
    let Some(title) = Title::set_up("encoding::another_encoding_in_the_same_format_starts_history_anew_with_a_feature_made_for_it", true, HDR_DISPLAY) else { return };
    let ten = texture(RGB10A2, 1);
    assert_eq!([SDR; 3].map(|space| title.tagged_frame(&[(ten, space)])), [ALONE, ANEW, PAIR]);
    for (nth, space) in [HDR10, SDR, HDR10].into_iter().enumerate() {
        title.queue.submits(&[title.list(SIZE, |_| ()).0]);
        title.queue.presents_tagged(&[(ten, space)]);
        let (did, calls, _) = title.did();
        assert_eq!((did, calls[0].reset), (ANEW, true));
        assert_eq!(title.tagged_frame(&[(ten, space)]), PAIR);
        let made = title.log.stage.made();
        assert_eq!((made.len(), made[nth + 1].hdr), (nth + 2, space == HDR10));
        assert!(made.iter().all(|made| made.color_format == DxgiFormat::R10G10B10A2_UNORM));
    }
}

#[test]
fn a_plane_over_the_base_goes_by_its_own_encoding_and_pq_is_left_out_of_an_sdr_window() {
    let Some(title) = Title::set_up("encoding::a_plane_over_the_base_goes_by_its_own_encoding_and_pq_is_left_out_of_an_sdr_window", true, HDR_DISPLAY) else { return };
    let (scene, interface, ten) = (texture(RGB10A2, 1), texture(RGBA8, 1), texture(RGB10A2, 1));
    let planes = [(interface, SDR), (scene, HDR10)];
    assert_eq!([title.tagged_frame(&planes), title.tagged_frame(&planes)], [ALONE, ANEW]);
    let twice = |flags: &[u32]| (PAIR, flags.repeat(2));
    for (over, in_sdr, in_hdr10) in [((interface, SDR), &[4, 0][..], [1, 2]), ((ten, SDR), &[4, 0], [1, 2]), ((ten, HDR10), &[4], [1, 1])] {
        title.window(false);
        assert_eq!(title.taken(&[(scene, HDR10), over]), twice(in_sdr));
        title.window(true);
        assert_eq!(title.taken(&[(scene, HDR10), over]), twice(&in_hdr10));
    }
}

/// The mock has the window change under the first picture, which the real swapchain answers with a refused token.
#[test]
fn each_picture_is_composed_for_the_window_as_it_was_acquired() {
    let Some(title) = Title::set_up("encoding::each_picture_is_composed_for_the_window_as_it_was_acquired", true, HDR_DISPLAY) else { return };
    title.going();
    let log = title.log;
    title.log.stage.stops_at("acquire", move || log.stage.stops_at("acquire", move || log.stage.goes_wrong(Wrong { hdr10: true, ..Wrong::default() })));
    assert_eq!(title.taken(&[(title.shown, SDR)]), (PAIR, vec![2, 0]), "the title's own was acquired second and is drawn first");
}

#[test]
fn sdr_in_an_sdr_window_is_drawn_as_ever_command_by_command() {
    let Some(title) = Title::set_up("encoding::sdr_in_an_sdr_window_is_drawn_as_ever_command_by_command", false, &[]) else { return };
    let interface = texture(RGBA8, 1);
    title.queue.submits(&[title.list(SIZE, |_| ()).0]);
    title.log.stage.take();
    title.queue.presents_planes(&[title.shown, interface]);
    let said = title.did().2;
    let did = title.log.take(CmdListHandle::from_parts(writer(&said), 1));
    let back = title.log.stage.pictures()[0];
    let [scene, interface] = [title.shown, interface].map(|this| crate::resource::host_resource(this).expect("made"));
    let rgba8 = DxgiFormat::R8G8B8A8_UNORM;
    let draw = |from: ImageId, blend: bool| format!("present_plane {:?}", (back, SIZE, rgba8, rgba8, blend, 1.0f32, 150.0f32, 0u32, from));
    let draws: Vec<_> = did.iter().filter(|s| s.starts_with("present_plane")).cloned().collect();
    assert_eq!(draws, [draw(scene, false), draw(interface, true)]);
    let kinds: Vec<_> = did.iter().map(|s| s.split(' ').next().unwrap()).collect();
    assert_eq!(kinds, ["barrier", "present_plane", "barrier", "barrier", "present_plane", "barrier", "barrier", "close"]);
}
