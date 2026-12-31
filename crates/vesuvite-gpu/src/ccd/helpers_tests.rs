use super::*;

#[test]
fn a_value_is_one_of_three_or_refused_by_name() {
    let asked = |value: &str| asked(Some(OsStr::new(value)));
    assert_eq!(["title", " other ", "all", ""].map(asked), [Ok(Some(On::Title)), Ok(Some(On::Other)), Ok(Some(On::All)), Ok(None)]);
    assert_eq!(super::asked(None), Ok(None));
    for value in ["half", "Title", "both", "0", "title,other"] {
        assert!(asked(value).is_err_and(|why| why.contains(&format!("{value:?}"))), "{value:?}");
    }
}

#[test]
fn each_value_names_one_half_or_both() {
    let halves = Halves { frame: 0x3_f03f, background: 0xfc_0fc0, process: 0xff_ffff };
    assert_eq!([On::Title, On::Other, On::All].map(|on| on.mask(halves)), [0x3_f03f, 0xfc_0fc0, 0xff_ffff]);
}

#[cfg(target_os = "linux")]
mod in_a_process {
    use super::super::super::{confine, held_by, placement_decided, roles, set_split};
    use super::super::*;
    use crate::workers::tests::Said;

    const NAME: &str = "ccd::helpers::tests::in_a_process::the_setting_binds_the_list_workers_whenever_they_start_and_no_other_thread";
    const THREADS: usize = 3;

    /// The processors of each list worker, once all run.
    fn helpers() -> Vec<u64> {
        let all = crate::test_child::within_waits(60_000, |_| {
            std::thread::sleep(std::time::Duration::from_millis(1));
            Some(workers().alive.clone()).filter(|alive| alive.len() == THREADS)
        });
        all.expect("each worker says that it runs").into_iter().map(|tid| held_by(tid).expect("it runs")).collect()
    }

    /// Starts them as the device's making does, from a thread that may run on `narrow` alone: workers that nobody binds are told from ones bound to every processor.
    fn start(narrow: u64) {
        let started = std::thread::spawn(move || {
            confine(0, narrow).expect("a processor of this process");
            crate::workers::count()
        });
        assert_eq!(started.join().unwrap(), THREADS);
    }

    fn holds(role: roles::Role) -> u64 {
        std::thread::spawn(move || {
            roles::noticed(role);
            held_by(0).unwrap()
        })
        .join()
        .unwrap()
    }

    fn case(value: Option<&str>, split: bool, late: bool) {
        let all = held_by(0).expect("this thread runs");
        assert!(all.count_ones() >= 4, "too few processors to tell halves apart: {}", listed(all));
        let frame = (0..64).filter(|cpu| all >> cpu & 1 == 1).take(all.count_ones() as usize / 2).fold(0, |half, cpu| half | 1u64 << cpu);
        let (other, narrow) = (all & !frame, 1 << (63 - all.leading_zeros()));
        if !late {
            start(narrow);
            assert_eq!(helpers(), [narrow; THREADS], "nothing is decided yet");
        }
        if split {
            set_split(frame, other, all);
        }
        let said = Said::default();
        tracing::subscriber::with_default(said.clone(), placement_decided);
        if late {
            start(narrow);
        }
        let want = match value {
            Some("title") if split => frame,
            Some("other") if split => other,
            Some("all") if split => all,
            _ => narrow,
        };
        assert_eq!(helpers(), [want; THREADS], "asked for {}", listed(want));
        // The frame's own threads go where they always do, and nobody else moves.
        let bound = if split { frame } else { all };
        assert_eq!([roles::Role::Recorder, roles::Role::Render, roles::Role::Submit].map(holds), [bound; 3]);
        assert_eq!((holds(roles::Role::Audio), held_by(0)), (all, Some(all)));
        let said = said.0.lock().unwrap();
        match value {
            Some(value @ ("title" | "other" | "all")) if !split => assert!(said.len() == 1 && said[0].contains(&format!("VSV_HELPERS_ON={value} has no effect")), "{said:?}"),
            Some("half") => assert!(said.len() == 1 && said[0].contains("VSV_HELPERS_ON is refused") && said[0].contains("half"), "{said:?}"),
            _ => assert!(said.is_empty(), "{said:?}"),
        }
        drop(said);
        crate::workers::stop();
    }

    #[test]
    fn the_setting_binds_the_list_workers_whenever_they_start_and_no_other_thread() {
        const CASE: &str = "VSV_TEST_HELPERS_CASE";
        if let Ok(of) = std::env::var(CASE) {
            assert!(crate::test_child::run_in_isolated_child_with("VSV_TEST_HELPERS_ON", NAME, |_| ()), "this is the child");
            return case(std::env::var(ENV).ok().as_deref(), !of.contains("whole"), of.contains("late"));
        }
        for value in [None, Some("title"), Some("other"), Some("all"), Some("half")] {
            for of in ["early", "late", "whole early", "whole late"] {
                let child = crate::test_child::run_in_isolated_child_with("VSV_TEST_HELPERS_ON", NAME, |child| {
                    child.env(CASE, of).env("VSV_LIST_WORKERS", THREADS.to_string()).env_remove(ENV);
                    value.into_iter().for_each(|value| {
                        child.env(ENV, value);
                    });
                });
                assert!(!child);
            }
        }
    }

    #[test]
    fn a_worker_that_is_not_bound_where_it_was_asked_is_an_error() {
        std::thread::spawn(|| {
            let (tid, before) = (crate::os::current_tid(), held_by(0).unwrap());
            let absent = 1u64 << 63;
            assert_eq!(before & absent, 0, "a processor this host lacks");
            let lowest = before & before.wrapping_neg();
            let said = Said::default();
            tracing::subscriber::with_default(said.clone(), || {
                bind(tid, absent);
                assert_eq!(held_by(0), Some(before));
                // The system takes this one and leaves out what is not there.
                bind(tid, lowest | absent);
            });
            assert_eq!(held_by(0), Some(lowest));
            let said = said.0.lock().unwrap();
            assert!(said.len() == 2 && said.iter().all(|said| said.contains("a list worker is not bound where") && said.contains("63")), "{said:?}");
        })
        .join()
        .unwrap();
    }
}
