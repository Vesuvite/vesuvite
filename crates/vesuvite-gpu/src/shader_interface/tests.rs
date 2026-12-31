use super::*;

#[test]
fn switches_that_choose_nothing_end_the_start_where_they_ask_for_lists_or_name_no_value() {
    let asks = |interface: Option<&str>, lists: Option<&str>| asks_for_no_lists(interface.map(OsStr::new), lists.map(OsStr::new));
    for interface in [None, Some("records")] {
        assert_eq!([None, Some("off"), Some("")].map(|lists| asks(interface, lists)), [Ok(()), Ok(()), Ok(())]);
        assert_eq!(asks(interface, Some("on")), Err("VSV_LISTS=on is no longer supported; slot lists were removed".into()));
    }
    assert_eq!(asks(Some("lists"), None), Err("VSV_SHADER_INTERFACE=lists is no longer supported; slot lists were removed".into()));
    for other in ["", "1", "Lists", "Records", "records "] {
        let why = asks(Some(other), None).unwrap_err();
        assert!(why.contains(SETTING) && why.contains(&format!("{other:?}")), "{why}");
    }
}

#[test]
fn position_fetch_switched_off_ends_the_start_by_name() {
    assert_eq!([None, Some("1"), Some("")].map(positions_asked), [Ok(()), Ok(()), Ok(())]);
    for off in ["0", "off", " No "] {
        assert!(positions_asked(Some(off)).is_err_and(|why| why.starts_with(&format!("VSV_RT_POSITION_FETCH={off} "))));
    }
}

#[test]
fn a_start_without_position_fetch_is_refused_as_a_switch() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_SHADER_INTERFACE", "shader_interface::tests::a_start_without_position_fetch_is_refused_as_a_switch", |child| {
        child.env_remove(SETTING).env_remove(LISTS).env(POSITIONS, "0");
    }) {
        return;
    }
    crate::test_log::listen();
    assert!(read_at_start().is_err_and(|refused| refused.kind == RefusalKind::Switch && refused.detail.contains(POSITIONS)));
    let said = crate::test_log::lines_with("start refused");
    assert!(said.len() == 1 && said[0].starts_with("ERROR") && said[0].contains("VSV_RT_POSITION_FETCH=0"), "{said:?}");
}

#[test]
fn a_switch_that_is_gone_is_said_and_no_other() {
    assert_eq!(gone(|_| false), None);
    assert_eq!(gone(|name| name == SETTING), None);
    assert_eq!(gone(|name| name == "VSV_RECORDS_ALL").as_deref(), Some("VSV_RECORDS_ALL set, which this build no longer has: ignored"));
    for name in ["VSV_RECORDS_TAKE", "VSV_LIST_BORDERS", "VSV_COPY_MEMO", "VSV_PICKS_AT_BIND", "VSV_ROOT_VIEW_SIZES", LISTS] {
        assert!(gone(|set| set == name).is_some_and(|why| why.starts_with(&format!("{name} set"))));
    }
    assert!(gone(|_| true).is_some_and(|why| why.starts_with("VSV_RECORDS_ALL and VSV_RECORDS_UNCOMPARED and VSV_RECORDS_TAKE and VSV_LIST_BORDERS and VSV_COPY_MEMO and VSV_PICKS_AT_BIND and VSV_ROOT_VIEW_SIZES and VSV_LISTS set")));
}

#[test]
fn a_compare_is_one_in_64_or_1024_and_any_other_value_is_an_error_that_names_it() {
    assert_eq!([None, Some("64"), Some("1024")].map(|v| compare_asked(v.map(OsStr::new))), [Ok(1024), Ok(64), Ok(1024)]);
    for other in ["", "0", "1", "512", "1024 "] {
        let why = compare_asked(Some(OsStr::new(other))).unwrap_err();
        assert!(why.contains(COMPARE) && why.contains(&format!("{other:?}")), "{why}");
    }
}

fn alone(name: &str, interface: Option<&'static str>, lists: Option<&'static str>) -> bool {
    crate::test_child::run_in_isolated_child_with("VSV_TEST_SHADER_INTERFACE", &format!("shader_interface::tests::{name}"), |child| {
        for (switch, value) in [(SETTING, interface), (LISTS, lists)] {
            _ = match value {
                Some(value) => child.env(switch, value),
                None => child.env_remove(switch),
            };
        }
    }) && {
        crate::test_log::listen();
        true
    }
}

/// What a start refused for `why` leaves behind: one count and one line in the log.
#[track_caller]
fn left_nothing_behind(refused: &StartRefused, kind: RefusalKind, why: &str) {
    assert!(refused.kind == kind && refused.detail.contains(why) && !refused.player_message().is_empty(), "{refused:?}");
    assert!(crate::pipeline::interface::run().is_err());
    assert_eq!(no_records_counted(), 1);
    let said = crate::test_log::lines_with("start refused: cannot run records");
    assert!(said.len() == 1 && said[0].starts_with("ERROR") && said[0].contains(why), "{said:?}");
}

#[test]
fn a_card_that_cannot_run_records_ends_the_start() {
    if !alone("a_card_that_cannot_run_records_ends_the_start", None, None) {
        return;
    }
    assert_eq!(read_at_start(), Ok(()));
    assert!(settle(None).is_ok(), "one that can goes on");
    let refused = settle(Some("no bufferDeviceAddressCaptureReplay")).unwrap_err();
    left_nothing_behind(&refused, RefusalKind::Addresses, "CaptureReplay");
    assert_eq!(stands(), Err(refused.clone()), "and so does whoever asks later");
    assert_eq!(crate::pipeline::interface::as_asked(), Err(refused), "a preparation is refused as the game is");
}

#[test]
fn a_card_without_placed_maps_ends_the_start() {
    if !alone("a_card_without_placed_maps_ends_the_start", None, Some("off")) {
        return;
    }
    assert_eq!(read_at_start(), Ok(()));
    assert_eq!(crate::test_log::lines_with("VSV_LISTS set, which this build no longer has").len(), 1);
    left_nothing_behind(&settle(Some("no VK_EXT_map_memory_placed")).unwrap_err(), RefusalKind::PlacedMaps, "placed");
}

fn no_records_counted() -> u64 {
    vesuvite_core::faults::snapshot().iter().find(|row| row.name == "no_records").map_or(0, |row| row.count)
}

/// As where a driver gives every address and nobody makes them: Windows, today.
#[test]
fn a_card_that_gives_the_addresses_is_not_enough_where_the_buffers_have_no_memory_there() {
    assert_eq!(lacks(true, true), None);
    assert_eq!([(false, true), (true, false), (false, false)].map(|(areas, lists)| lacks(areas, lists).is_some()), [true; 3]);
    if !alone("a_card_that_gives_the_addresses_is_not_enough_where_the_buffers_have_no_memory_there", Some("records"), None) {
        return;
    }
    crate::backend::install_backend(Box::new(crate::pipeline::prepare::tests::StatefulHostBackend::new(std::sync::Arc::default(), true)));
    assert_eq!(read_at_start(), Ok(()));
    assert_eq!(settle(None), Ok(()));
    assert!(!crate::areas::made() && !crate::listmem::made());
    left_nothing_behind(&stands().unwrap_err(), RefusalKind::TitleMemory, "neither the title's buffers");
}

/// Nobody made a device: the run's own question finds it out, and not the card's answer at the start.
#[test]
fn a_run_that_finds_it_out_later_ends_the_start_as_loud() {
    if !alone("a_run_that_finds_it_out_later_ends_the_start_as_loud", Some("records"), None) {
        return;
    }
    assert_eq!((read_at_start(), settle(None)), (Ok(()), Ok(())));
    left_nothing_behind(&stands().unwrap_err(), RefusalKind::Device, "no device");
}

#[test]
fn a_start_that_asks_for_lists_ends_and_says_why() {
    if !alone("a_start_that_asks_for_lists_ends_and_says_why", Some("lists"), None) {
        return;
    }
    assert!(read_at_start().is_err_and(|refused| refused.kind == RefusalKind::Switch && refused.detail.contains("slot lists were removed")));
    let said = crate::test_log::lines_with("no longer supported");
    assert!(said.len() == 1 && said[0].starts_with("ERROR"), "{said:?}");
}

#[test]
fn a_start_that_asks_for_lists_beside_records_ends_and_says_why() {
    if !alone("a_start_that_asks_for_lists_beside_records_ends_and_says_why", None, Some("on")) {
        return;
    }
    assert!(read_at_start().is_err_and(|refused| refused.kind == RefusalKind::Switch && refused.detail.contains("VSV_LISTS=on")));
    let said = crate::test_log::lines_with("no longer supported");
    assert!(said.len() == 1 && said[0].starts_with("ERROR"), "{said:?}");
}

#[test]
fn a_start_that_asks_for_records_gets_what_every_start_gets_and_a_warning() {
    if !alone("a_start_that_asks_for_records_gets_what_every_start_gets_and_a_warning", Some("records"), None) {
        return;
    }
    assert_eq!(read_at_start(), Ok(()));
    let said = crate::test_log::lines_with("chooses nothing any more");
    assert!(said.len() == 1 && said[0].starts_with("WARN") && said[0].contains("VSV_SHADER_INTERFACE=records"), "{said:?}");
}
