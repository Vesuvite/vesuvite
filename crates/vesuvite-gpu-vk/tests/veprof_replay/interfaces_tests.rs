use ash::vk;

use super::super::diff::{OutputClass, TypedOutput};
use super::super::records::hand_made::{self, HandMade};
use super::super::session_coverage::SessionPipeline;
use super::report::*;
use super::verdict::*;
use super::*;

fn output(key: &str, bytes: &[u8]) -> TypedOutput {
    TypedOutput { key: key.into(), class: OutputClass::Buffer, format: vk::Format::UNDEFINED, aspect: vk::ImageAspectFlags::empty(), bytes: bytes.to_vec() }
}

fn ran(bytes: &[u8]) -> RunOutput {
    RunOutput {
        picks: Vec::new(),
        clipped: None,
        output_blake3: String::new(),
        total_output_bytes: bytes.len() as u64,
        changed_from_baseline: true,
        loop_report_zero: true,
        faults_zero: true,
        outputs: vec![output("a", &[9; 4]), output("b", bytes)],
        gpu_time: None,
        shaded: Some(1),
        untouched: Vec::new(),
        written_bytes: bytes.len() as u64,
    }
}

fn unasked() -> Result<[RunOutput; 3], String> {
    panic!("the lists agree with themselves, so nothing runs group by group")
}

fn twice(run: RunOutput) -> [RunOutput; 2] {
    [run.clone(), run]
}

const SAME: &[u8] = &[1, 2, 3, 4];

#[test]
fn one_bit_in_one_output_is_reported_where_it_is() {
    assert_eq!(judge(&twice(ran(SAME)), &twice(ran(SAME)), unasked), Verdict::Equal);
    for at in 0..4 {
        let mut other = SAME.to_vec();
        other[at] ^= 1;
        let what = Difference { output: "b".into(), first_byte: at, bytes: 1, of: 4 };
        for records in [twice(ran(&other)), [ran(SAME), ran(&other)]] {
            assert_eq!(judge(&twice(ran(SAME)), &records, unasked), Verdict::Differs { what: what.clone(), groups_alone: false });
        }
    }
}

#[test]
fn a_program_that_repeats_twice_by_luck_is_asked_again() {
    let runs = |unlike_at: usize| {
        let mut n = 2;
        verdict::unlike(&ran(SAME), 3, || {
            n += 1;
            Ok(ran(if n == unlike_at { &[1, 2, 4, 3] } else { SAME }))
        })
        .unwrap()
        .map(|(n, run)| (n, run.outputs[1].bytes.clone()))
    };
    assert_eq!((runs(3), runs(5), runs(6)), (Some((3, vec![1, 2, 4, 3])), Some((5, vec![1, 2, 4, 3])), None));
    assert!(verdict::unlike(&ran(SAME), 1, || Err("no card".into())).is_err());
}

#[test]
fn outputs_of_another_shape_differ() {
    let a = [output("a", SAME)];
    let mut formats = a.clone();
    formats[0].format = vk::Format::R32_UINT;
    for b in [vec![], vec![output("b", SAME)], vec![output("a", &SAME[..3])], formats.to_vec()] {
        assert!(difference(&a, &b).is_some(), "{b:?}");
    }
    assert_eq!(difference(&a, &a), None);
}

#[test]
fn a_case_that_did_nothing_is_empty_and_never_equal() {
    let nothing = |change: fn(&mut RunOutput)| {
        let mut run = ran(SAME);
        change(&mut run);
        judge(&twice(run.clone()), &twice(run), unasked)
    };
    for verdict in [nothing(|r| r.shaded = Some(0)), nothing(|r| r.shaded = None), nothing(|r| r.changed_from_baseline = false)] {
        assert!(matches!(verdict, Verdict::Empty { .. }) && !verdict.proves(), "{verdict:?}");
    }
    let empty = RunOutput { shaded: Some(0), ..ran(SAME) };
    assert!(matches!(judge(&twice(empty), &twice(ran(&[0; 4])), unasked), Verdict::Differs { .. }), "a difference is not hidden by an empty result");
}

#[test]
fn only_a_single_writer_makes_a_race() {
    let lists = [ran(SAME), ran(&[4, 3, 2, 1])];
    let own = difference(&lists[0].outputs, &lists[1].outputs).unwrap();
    let of = |alone: Result<[RunOutput; 3], String>| judge(&lists, &twice(ran(SAME)), || alone);
    assert_eq!(of(Ok([ran(SAME), ran(SAME), ran(SAME)])), Verdict::Race { lists: own.clone(), writers: None });
    assert!(matches!(of(Ok([ran(SAME), ran(SAME), ran(&[0; 4])])), Verdict::Differs { groups_alone: true, .. }));
    assert!(matches!(of(Ok([ran(SAME), ran(&[0; 4]), ran(SAME)])), Verdict::Unsettled { .. }));
    assert!(matches!(of(Err("draws have no groups".into())), Verdict::Unsettled { lists, .. } if lists == own));
}

#[test]
fn a_run_that_reports_loop_caps_or_faults_proves_nothing() {
    for bad in [RunOutput { loop_report_zero: false, ..ran(SAME) }, RunOutput { faults_zero: false, ..ran(SAME) }] {
        assert!(matches!(judge(&twice(bad.clone()), &twice(ran(SAME)), unasked), Verdict::Failed { .. }));
        assert!(matches!(judge(&twice(ran(SAME)), &twice(bad), unasked), Verdict::Failed { .. }));
    }
}

fn id(name: &str) -> (CaseId, String) {
    let id = CaseId(format!("sweep0:{name}"));
    let stable = stable_name("a.veprof", &id);
    (id, stable)
}

const MESH: &str = "ms.8f690b0f5dbbce02+ps.271a87c54ac648a5";
const OTHER: &str = "cs.565cc0b300000000";
const SLOW: &str = "cs.0000000000000005";

fn session() -> SessionPipelines {
    let pipeline = |tuple: &str, gpu_ms| SessionPipeline { tuple: tuple.into(), stages: Vec::new(), gpu_ms };
    SessionPipelines { pipelines: vec![pipeline(SLOW, 3.0), pipeline(OTHER, 1.0)], not_pipelines: Vec::new() }
}

#[test]
fn listed_pairs_go_first_then_one_sample_of_every_pipeline_by_card_time() {
    let ids: Vec<_> = [format!("{OTHER}#0"), format!("{OTHER}#1"), format!("{SLOW}#0"), format!("{SLOW}#7"), format!("{MESH}#3")].iter().map(|n| id(n)).collect();
    let first = hashes_by_line("# the street\n| `8f690b0f5dbbce02` + `271a87c54ac648a5` | 385 |\n");
    let names: Vec<String> = order(&ids, &first, Some(&session())).into_iter().map(|c| c.0.split_once(':').unwrap().1.to_owned()).collect();
    assert_eq!(names, [format!("{MESH}#3"), format!("{SLOW}#0"), format!("{OTHER}#0"), format!("{SLOW}#7"), format!("{OTHER}#1")]);
}

#[test]
fn a_case_keeps_its_name_when_the_captures_come_in_another_order() {
    let named = |tag: &str| stable_name("a.veprof", &CaseId(format!("{tag}:{MESH}#3")));
    assert_eq!(named("sweep0"), named("sweep4"));
    assert_eq!(tuple_of(&named("sweep0")), MESH);
    assert_eq!(programs(MESH).collect::<Vec<_>>(), [0x8f69_0b0f_5dbb_ce02, 0x271a_87c5_4ac6_48a5]);
}

#[test]
fn a_cut_off_turn_keeps_its_lines_and_a_broken_line_stops_the_next() {
    let path = std::env::temp_dir().join(format!("interfaces-{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&path);
    assert!(read(&path).unwrap().is_empty());
    let line = Line { shaded: Some(5), notes: vec!["n".into()], ..Line::bare("a:x#0".into(), Verdict::NotRun { why: "w".into() }) };
    append(&path, &line).unwrap();
    let timed = Line { ms: Some([1.0, 2.0]), ..Line::bare("a:x#0".into(), Verdict::Equal) };
    append(&path, &timed).unwrap();
    assert_eq!(read(&path).unwrap(), BTreeMap::from([("a:x#0".into(), timed)]), "the last line of a case counts");
    std::fs::write(&path, "{\"case\":").unwrap();
    assert!(read(&path).unwrap_err().contains("line 1"));
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn the_summary_counts_only_proof_and_says_what_it_does_not_know() {
    let line = |name: &str, verdict| (id(name).1.clone(), Line::bare(id(name).1, verdict));
    let lines = BTreeMap::from([
        line(&format!("{SLOW}#0"), Verdict::Equal),
        line(&format!("{OTHER}#0"), Verdict::Empty { why: "nothing was shaded".into() }),
        line(&format!("{MESH}#0"), Verdict::NotRun { why: "entry 5 of table 1".into() }),
        line(&format!("{MESH}#1"), Verdict::NotRun { why: "entry 17 of table 1".into() }),
    ]);
    let against = Against { captured: 9, waiting: 5, drawn: Some(BTreeSet::from([5, 6])), session: Some(session()) };
    let text = summary(&lines, &against);
    for part in ["2 ran, 2 not run, 5 waiting, of 9 captured", "proven: 1 of 2 (50.0%)", "3.000 of 4.000 ms (75.0%)", "2  not run: entry <n> of table <n>", "EMPTY: nothing was shaded"] {
        assert!(text.contains(part), "{part:?} in\n{text}");
    }
    let blind = summary(&lines, &Against::default());
    assert!(blind.contains("their share is unknown") && blind.contains("no timed session"), "{blind}");
}

#[test]
fn settings_name_the_results_file_and_refuse_what_they_do_not_know() {
    let with = |vars: &[(&str, &str)]| {
        let vars: Vec<(String, String)> = vars.iter().map(|&(k, v)| (k.into(), v.into())).collect();
        Config::parse(move |name| vars.iter().find(|v| v.0 == name).map(|v| v.1.clone()), |path| Ok(match path {
            "empty" => String::new(),
            "held" => String::from("# why\n00000000000000a1 Ms 3 000000000000beef open\n# 00000000000000a2 Vs 3 explained\n"),
            _ => MESH.into(),
        }))
    };
    assert!(with(&[]).unwrap_err().contains(ENV_OUT));
    let plain = with(&[(ENV_OUT, "o")]).unwrap();
    assert_eq!((plain.mode, plain.cases, plain.first.len(), plain.drawn), (Mode::Run, 40, 0, None));
    assert_eq!(with(&[(ENV_OUT, "o"), (ENV_MODE, "compile")]).unwrap().mode, Mode::Compile);
    assert_eq!(with(&[(ENV_OUT, "o"), (ENV_CHECK_PICKS, "pixel")]).unwrap().check_picks, CheckPicks { first: false, pixel: true });
    assert!(with(&[(ENV_OUT, "o"), (ENV_CHECK_PICKS, "1")]).is_err());
    let full = with(&[(ENV_OUT, "o"), ("VSV_VEPROF_FORM", "old"), (ENV_MODE, "time"), (ENV_CASES, "3"), (ENV_FIRST, "f"), (ENV_DRAWN, "d")]).unwrap();
    assert_eq!((full.mode, full.cases, full.first, full.drawn.unwrap().len()), (Mode::Time, 3, vec![programs(MESH).collect::<Vec<_>>()], 2));
    assert_eq!(with(&[(ENV_OUT, "o"), (ENV_HELD, "held")]).unwrap().held, BTreeSet::from([0xa1]), "the program alone, and no struck line");
    assert_eq!(with(&[(ENV_OUT, "o"), (ENV_LET_THROUGH, "a62abba7a1c35478")]).unwrap().let_through, Some(0xa62a_bba7_a1c3_5478));
    for bad in [(ENV_LET_THROUGH, "a62abba7"), (ENV_LET_THROUGH, "a62abba7a1c35478,8157a974717876a9"), (ENV_LET_THROUGH, ""), (ENV_HELD, "empty"), (ENV_MODE, "both"), (ENV_CASES, "0"), (ENV_SECONDS, "soon"), (ENV_FIRST, "empty")] {
        assert!(with(&[(ENV_OUT, "o"), bad]).is_err(), "{bad:?}");
    }
}

#[test]
fn an_output_the_capture_already_held_starts_anew_in_both_forms_and_its_neighbours_stay() {
    let mut made = hand_made::race();
    let own = made.lists.buffers[0].bytes.len();
    made.lists.buffers[0].bytes.fill(3);
    made.lists.buffers[0].bytes.extend([5; 8]);
    let forms = Forms { lists: made.lists.clone(), records: made.records(), depth: None, notes: Vec::new(), first_outputs: Vec::new() };
    let anew = forms.started_anew(&["out".into()]).unwrap();
    for plan in [&anew.lists, &anew.records] {
        let (written, beside) = plan.buffers[0].bytes.split_at(own);
        assert!(written.iter().all(|&b| b == 0) && beside == [5; 8]);
    }
    assert!(forms.started_anew(&["another".into()]).is_none());
    assert!(anew.started_anew(&["out".into()]).is_none(), "zeros are no other start");
}

#[test]
fn an_image_starts_from_a_pattern_only_where_nothing_read_from_it_can_become_an_address() {
    let mut made = hand_made::pair();
    made.lists.observable_outputs[0].kind = ObservableOutputKind::StorageImage { tex_idx: 0 };
    let forms = |views: bool| {
        let mut records = made.records();
        records.records.as_mut().unwrap().has_root_views = views;
        Forms { lists: made.lists.clone(), records, depth: None, notes: Vec::new(), first_outputs: Vec::new() }
    };
    for (views, byte) in [(true, 0), (false, PATTERN)] {
        let anew = forms(views).started_anew(&["color/0".into()]).unwrap();
        for plan in [&anew.lists, &anew.records] {
            assert!(plan.textures[0].subresources[0].bytes.iter().all(|&b| b == byte));
        }
    }
}

fn old(dev: &TargetDevice) -> On<'_> {
    On { lists: Some(dev), records: dev }
}

/// The same modules through the engine's own device and pipelines: every kind of view by its slot in the final set, a compute program as a shader object and a linked draw.
#[test]
#[ignore = "needs an RTX 4090; run it with gpu-turn.sh"]
fn hand_made_modules_give_known_bytes_in_the_games_form() {
    let store = std::env::temp_dir().join(format!("hand-made-{}.store", std::process::id()));
    let dev = ReplayHost::open_in_game_form(&store, ", hand-made modules").unwrap_or_else(|e| panic!("{e}"));
    dev.records_ground().unwrap_or_else(|e| panic!("{e}"));
    let on = On { lists: None, records: &dev };
    let run = |made: &HandMade| run_both(on, &Forms { lists: made.records(), records: made.records(), depth: None, notes: Vec::new(), first_outputs: Vec::new() }, ReportMemory::AsOthers);
    // The second round finds null wherever the first had its views.
    for round in 0..2 {
        for (name, made) in [("every kind", hand_made::every_kind()), ("mesh and pixel", hand_made::pair())] {
            let (verdict, seen) = run(&made).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(seen.outputs[0].bytes == made.expected, "{name}, round {round}: other bytes than expected");
            assert!(matches!(verdict, Verdict::Ran { .. }), "{name}: {verdict:?}");
            println!("{name}, round {round}: {} bytes as expected, counted {:?}, in {}", made.expected.len(), seen.shaded, dev.form_name());
        }
    }
    let mut moved = hand_made::every_kind();
    moved.lists.buffers[0].bytes[128 + 16] ^= 1;
    assert_ne!(run(&moved).unwrap().1.outputs[0].bytes, hand_made::every_kind().expected, "other data in one constant shows");
    drop(dev);
    std::fs::remove_dir_all(&store).unwrap_or_else(|e| panic!("{}: {e}", store.display()));
}

/// The card's half of the proof, in one process because the records' memory has one address.
#[test]
#[ignore = "needs an RTX 4090; run it with gpu-turn.sh"]
fn hand_made_modules_give_known_bytes_on_the_card() {
    let dev = ReplayHost::open_rtx4090().unwrap_or_else(|e| panic!("{e}"));
    dev.records_ground().unwrap_or_else(|e| panic!("{e}"));
    let forms = |made: &HandMade| Forms { lists: made.records(), records: made.records(), depth: None, notes: Vec::new(), first_outputs: Vec::new() };
    for (name, made) in [("every kind", hand_made::every_kind()), ("mesh and pixel", hand_made::pair())] {
        let (verdict, seen) = run_both(old(&dev), &forms(&made), ReportMemory::AsOthers).unwrap_or_else(|e| panic!("{name}: {e}"));
        let got = &seen.outputs[0].bytes;
        let wrong = got.chunks(4).zip(made.expected.chunks(4)).position(|(a, b)| a != b);
        let word = |b: &[u8], at: usize| u32::from_le_bytes(b[4 * at..4 * at + 4].try_into().unwrap());
        assert!(wrong.is_none(), "{name}: word {wrong:?} is {:#x?}, not {:#x?}", wrong.map(|w| word(got, w)), wrong.map(|w| word(&made.expected, w)));
        assert_eq!((got.len(), verdict), (made.expected.len(), Verdict::Equal), "{name}");
        println!("{name}: {} bytes as expected, {:?} invocations", got.len(), seen.shaded);
    }

    let race = hand_made::race();
    let (verdict, _) = run_both(old(&dev), &forms(&race), ReportMemory::AsOthers).unwrap_or_else(|e| panic!("race: {e}"));
    println!("race: {verdict:?}");
    assert!(verdict.proves(), "{verdict:?}");
    let plan = race.records();
    let bundle = build(&dev, &plan, vk::PipelineCreateFlags::DISPATCH_BASE).unwrap();
    let alone = run_plan_from(&dev, &plan, &bundle, Start { groups_alone: true, count: true, ..Start::default() }).unwrap();
    assert_eq!(alone.outputs[0].bytes, race.expected, "one group at a time appends in order");

    // Other data in one constant: the comparison sees it.
    let mut moved = hand_made::every_kind();
    moved.lists.buffers[0].bytes[128 + 16] ^= 1;
    let seen = run_both(old(&dev), &Forms { records: moved.records(), ..forms(&hand_made::every_kind()) }, ReportMemory::AsOthers).unwrap().0;
    assert_eq!(seen, Verdict::Differs { what: Difference { output: "out".into(), first_byte: 12, bytes: 1, of: hand_made::every_kind().expected.len() }, groups_alone: false });
}

/// Each kind of word the host lays, wrong by itself: the comparison sees every one.
#[test]
#[ignore = "needs an RTX 4090; run it with gpu-turn.sh"]
fn one_wrong_word_of_a_record_or_of_the_push_data_shows() {
    use super::super::records::plan::{Place, RecordsForm, View, Word};
    let dev = ReplayHost::open_rtx4090().unwrap_or_else(|e| panic!("{e}"));
    dev.records_ground().unwrap_or_else(|e| panic!("{e}"));
    let on = |place: Place| match place {
        Place::Buffer { idx, at } => Place::Buffer { idx, at: at + 16 },
        Place::Zeros => Place::Zeros,
    };
    let moved = |of: &mut View| match of {
        View::Memory { place, .. } => *place = on(*place),
        other => panic!("{other:?} is no memory"),
    };
    let first = |form: &mut RecordsForm, is: &dyn Fn(&Word) -> bool, change: &dyn Fn(&mut Word)| change(form.push.values_mut().find(|w| is(w)).expect("a word of the kind"));
    let plants: [(&str, &dyn Fn(&mut RecordsForm)); 7] = [
        ("a pushed slot is null", &|f| first(f, &|w| matches!(w, Word::Slot(View::Memory { .. })), &|w| *w = Word::Slot(View::Null))),
        ("a pushed address is 16 bytes on", &|f| for w in f.push.values_mut() {
            match w {
                Word::Low(p) | Word::High(p) => *p = on(*p),
                _ => {}
            }
        }),
        ("a pushed number is one more", &|f| first(f, &|w| matches!(w, Word::Plain(77)), &|w| *w = Word::Plain(78))),
        ("the address in a table's record is 16 bytes on", &|f| moved(&mut f.tables.get_mut(&0).unwrap()[5])),
        ("a count of records is one more", &|f| first(f, &|w| matches!(w, Word::Plain(3)), &|w| *w = Word::Plain(4))),
        ("a record of a table shows nothing", &|f| f.tables.get_mut(&0).unwrap()[700] = View::Null),
        ("a picked record shows nothing", &|f| *f.picks.values_mut().next().unwrap() = View::Null),
    ];
    let seen: Vec<(&str, bool)> = plants
        .iter()
        .map(|(name, plant)| {
            let made = hand_made::every_kind();
            let mut wrong = made.records();
            plant(wrong.records.as_mut().unwrap());
            let forms = Forms { lists: made.records(), records: wrong, depth: None, notes: Vec::new(), first_outputs: Vec::new() };
            let (verdict, _) = run_both(old(&dev), &forms, ReportMemory::AsOthers).unwrap_or_else(|e| panic!("{name}: {e}"));
            println!("{name}: {verdict:?}");
            (*name, matches!(verdict, Verdict::Differs { .. }))
        })
        .collect();
    assert!(seen.iter().all(|s| s.1), "not seen: {:?}", seen.iter().filter(|s| !s.1).collect::<Vec<_>>());
}

#[test]
fn one_writer_at_a_time_settles_a_race_only_where_the_lists_repeat_and_the_records_agree() {
    let own = Difference { output: "b".into(), first_byte: 0, bytes: 1, of: 4 };
    let other = &[1, 2, 3, 5];
    let say = |lists: [RunOutput; 2], records: [RunOutput; 2]| writers::judge_place(&own, 4, &lists, &records);
    assert_eq!(say(twice(ran(SAME)), twice(ran(SAME))), Ok(()));
    assert!(matches!(say([ran(SAME), ran(other)], twice(ran(SAME))), Err(Verdict::Unsettled { .. })));
    assert!(matches!(say(twice(ran(SAME)), [ran(SAME), ran(other)]), Err(Verdict::Differs { groups_alone: false, .. })));
    let capped = RunOutput { loop_report_zero: false, ..ran(SAME) };
    assert!(matches!(say(twice(ran(SAME)), [ran(SAME), capped]), Err(Verdict::Failed { .. })));
}

/// Both forms cut one loop off at the same turn, so equal outputs show nothing of it.
#[test]
fn a_program_with_loops_nobody_watched_is_not_called_equal() {
    use super::super::types::Loops;
    let forms = |lists: Loops, records: Loops| {
        let made = hand_made::every_kind();
        let mut forms = Forms { lists: made.lists.clone(), records: made.records(), depth: None, notes: Vec::new(), first_outputs: Vec::new() };
        for (plan, loops) in [(&mut forms.lists, lists), (&mut forms.records, records)] {
            plan.stages[0].set_loops(loops);
        }
        forms
    };
    let (none, blind, watched) = (Loops::default(), Loops { any: true, reported: false }, Loops { any: true, reported: true });
    for good in [none, watched] {
        assert!(forms(good, none).loops_watched() && forms(good, watched).loops_watched());
        assert!(!forms(good, blind).loops_watched() && !forms(blind, good).loops_watched());
    }
    let equal = judge(&twice(ran(SAME)), &twice(ran(SAME)), unasked);
    assert_eq!(equal.clone().with_loops(true), Verdict::Equal);
    let blind = equal.with_loops(false);
    assert_eq!((blind.name(), blind.proves(), blind.agrees(), blind.is_fault()), ("LOOPS NOT WATCHED", false, true, false));
    let race = Verdict::Race { lists: Difference { output: "b".into(), first_byte: 0, bytes: 1, of: 4 }, writers: None };
    assert_eq!(race.with_loops(false), Verdict::LoopsNotWatched { otherwise: "race".into() });
    let mut other = SAME.to_vec();
    other[0] ^= 1;
    let differs = judge(&twice(ran(SAME)), &twice(ran(&other)), unasked);
    assert_eq!(differs.clone().with_loops(false), differs, "a difference is said first");

    let line = |name: String, verdict| (id(&name).1.clone(), Line::bare(id(&name).1, verdict));
    let lines = BTreeMap::from([line(format!("{SLOW}#0"), blind.clone()), line(format!("{OTHER}#0"), Verdict::Equal)]);
    let text = summary(&lines, &Against::default());
    assert!(text.contains("loops not watched in 1 cases") && text.contains("programs proven: 1;"), "{text}");
    let written = serde_json::to_string(&lines[&id(&format!("{SLOW}#0")).1]).unwrap();
    assert_eq!(serde_json::from_str::<Line>(&written).unwrap().verdict, blind);
}
