use super::*;

fn roots() -> Vec<RootWord> {
    place_roots([(3, RootKind::Constants(5)), (0, RootKind::Table), (1, RootKind::Table), (2, RootKind::View)]).unwrap()
}

fn want(slot: u8, entry: u16, what: What) -> Wanted {
    Wanted { slot, entry, what }
}

fn slots(slot: u8, count: u16) -> Vec<Wanted> {
    (0..count).map(|entry| want(slot, entry, What::Slot)).collect()
}

fn mixed() -> Vec<Wanted> {
    vec![
        want(1, 9, What::Slot),
        want(1, 4, What::TitleAddress),
        want(1, 4, What::Constant { end: 16 }),
        want(0, 7, What::Check { end: 64 }),
        want(1, 4, What::Slot),
        want(1, 5, What::CardAddress),
        want(1, 4, What::Records),
    ]
}

fn sealed(side: Side) -> StagePlan {
    StagePlan::seal(side, roots(), mixed(), Some(0), 0).unwrap()
}

#[test]
fn root_words_stand_in_signature_order_behind_the_host_words() {
    let at: Vec<_> = roots().iter().map(|root| (root.slot, root.at)).collect();
    assert_eq!(at, [(0, 4), (1, 5), (2, 6), (3, 8)]);
    assert_eq!(place_roots([]), Ok(vec![]));
}

#[test]
fn the_first_stage_and_compute_go_up_from_the_roots_and_pixels_end_at_the_last_word() {
    let places = |side| sealed(side).words.iter().map(|word| (word.slot, word.entry, word.what.kind(), word.at)).collect::<Vec<_>>();
    let expected = |from: u8| {
        vec![
            (0, 7, Kind::Check, 0),
            (1, 4, Kind::Slot, from),
            (1, 4, Kind::Constant, from + 1),
            (1, 4, Kind::Records, from + 3),
            (1, 4, Kind::TitleAddress, from + 4),
            (1, 5, Kind::CardAddress, from + 6),
            (1, 9, Kind::Slot, from + 8),
        ]
    };
    assert_eq!(places(Side::First), expected(13));
    assert_eq!(places(Side::Compute), expected(13));
    assert_eq!(places(Side::Pixel), expected(55));
}

#[test]
fn a_word_is_found_by_what_it_says_and_by_nothing_else() {
    let plan = sealed(Side::First);
    assert_eq!(plan.place(1, 4, Kind::TitleAddress), Some(17));
    assert_eq!(plan.place(1, 9, Kind::Slot), Some(21));
    assert_eq!(plan.place(0, 7, Kind::Check), None, "no word");
    assert_eq!((plan.place(1, 9, Kind::Records), plan.place(2, 4, Kind::Slot)), (None, None));
}

#[test]
fn asking_twice_gives_one_word_up_to_the_largest_end_in_any_order() {
    let asked = [
        want(1, 4, What::Constant { end: 48 }),
        want(1, 3, What::Slot),
        want(1, 4, What::Constant { end: 256 }),
        want(1, 3, What::Slot),
        want(1, 4, What::Constant { end: 16 }),
    ];
    let seal = |wanted| StagePlan::seal(Side::First, roots(), wanted, None, 0).unwrap();
    let plan = seal(asked.to_vec());
    assert_eq!(plan.words.iter().map(|word| word.what).collect::<Vec<_>>(), [What::Slot, What::Constant { end: 256 }]);
    assert_eq!(plan, seal(asked.into_iter().rev().collect()));
}

#[test]
fn each_stage_holds_what_its_side_of_the_split_holds_and_not_a_word_more() {
    let seal = |side, count| StagePlan::seal(side, roots(), slots(1, count), None, 0);
    for (side, most) in [(Side::First, 32 - 13), (Side::Pixel, 64 - 32), (Side::Compute, 64 - 13)] {
        let full = seal(side, most).unwrap();
        let ends = (full.words[0].at, full.words.last().unwrap().at);
        assert_eq!(ends, if side == Side::Pixel { (32, 63) } else { (13, 12 + most as u8) });
        assert_eq!(seal(side, most + 1), Err(PlanFault::TooManyWords { side, roots_end: 13, words: usize::from(most) + 1 }));
    }
}

#[test]
fn a_pixel_stage_whose_roots_pass_the_split_is_refused_though_its_own_words_fit() {
    let long = place_roots([(0, RootKind::Table), (1, RootKind::Constants(28))]).unwrap();
    let seal = |side| StagePlan::seal(side, long.clone(), slots(0, 1), None, 0);
    assert_eq!(seal(Side::Pixel), Err(PlanFault::TooManyWords { side: Side::Pixel, roots_end: 33, words: 1 }));
    assert!(seal(Side::Compute).is_ok());
    assert_eq!(tables_left_in_memory(Side::First, &long, &slots(0, 1)), Err(PlanFault::TooManyWords { side: Side::First, roots_end: 33, words: 0 }));
}

#[test]
fn the_last_table_stays_in_memory_whole_and_no_table_more_than_needed() {
    let roots = place_roots((0..4).map(|slot| (slot, RootKind::Table))).unwrap();
    let left = |side, wanted: &[Wanted]| tables_left_in_memory(side, &roots, wanted).unwrap();
    let mut wanted = [slots(0, 13), slots(1, 12), slots(2, 1)].concat();
    assert_eq!(left(Side::First, &wanted), [2, 1], "the last of 26 words first, though it alone does not make room");
    assert_eq!(left(Side::Pixel, &wanted), []);
    wanted.extend(slots(0, 13));
    wanted.push(want(3, 0, What::Check { end: 16 }));
    assert_eq!(left(Side::First, &wanted), [2, 1], "an entry asked for twice counts once, and a check has no word to save");

    wanted.retain(|wanted| wanted.slot == 0);
    wanted.extend([want(1, 2, What::Check { end: 32 }), want(2, 0, What::Check { end: 16 })]);
    let plan = StagePlan::seal(Side::First, roots.clone(), wanted, None, 13).unwrap();
    assert_eq!((plan.left_in_memory, count(&plan.words)), (13, 13));
}

#[test]
fn every_rule_broken_once_is_refused() {
    type Break = fn(&mut StagePlan);
    let broken: [(Break, PlanFault); 17] = [
        (|p| (p.roots[0].slot, p.roots[1].slot) = (1, 0), PlanFault::RootOrder { slot: 0 }),
        (|p| p.roots[1].slot = 0, PlanFault::RootOrder { slot: 0 }),
        (|p| p.roots[2].at = 7, PlanFault::RootPlace { slot: 2, at: 7 }),
        (|p| p.roots[3].kind = RootKind::Constants(0), PlanFault::NoConstants { slot: 3 }),
        (|p| p.roots[3].kind = RootKind::Constants(57), PlanFault::RootsTooLong { slot: 3 }),
        (|p| p.roots[3].kind = RootKind::Constants(16), PlanFault::TooManyWords { side: Side::First, roots_end: 24, words: 9 }),
        (|p| (p.words[2].what, p.words[4].what) = (What::TitleAddress, What::Constant { end: 16 }), PlanFault::WordOrder { slot: 1, entry: 4 }),
        (|p| p.words[2] = p.words[1], PlanFault::WordOrder { slot: 1, entry: 4 }),
        (|p| p.words[6].at = 22, PlanFault::WordPlace { slot: 1, entry: 9, at: 22 }),
        (|p| p.words[0].at = 13, PlanFault::WordPlace { slot: 0, entry: 7, at: 13 }),
        (|p| p.words[2].what = What::Constant { end: 0 }, PlanFault::End { slot: 1, entry: 4, end: 0 }),
        (|p| p.words[2].what = What::Constant { end: 65_537 }, PlanFault::End { slot: 1, entry: 4, end: 65_537 }),
        (|p| p.words[0].what = What::Check { end: 0 }, PlanFault::End { slot: 0, entry: 7, end: 0 }),
        (|p| p.words[6].slot = 2, PlanFault::NoTable { slot: 2 }),
        (|p| p.persistent = Some(3), PlanFault::NoTable { slot: 3 }),
        (|p| p.persistent = Some(1), PlanFault::HalfInMemory { slot: 1 }),
        (|p| (p.words[0].slot, p.words[0].entry) = (1, 3), PlanFault::HalfInMemory { slot: 1 }),
    ];
    assert_eq!(sealed(Side::First).check(), Ok(()));
    for (index, (change, fault)) in broken.into_iter().enumerate() {
        let mut plan = sealed(Side::First);
        change(&mut plan);
        assert_eq!(plan.check(), Err(fault), "rule {index}");
        let mut bytes = Vec::new();
        plan.encode(&mut bytes);
        assert_eq!(StagePlan::decode(&bytes), None, "rule {index}");
        assert_eq!(PushPlan::join(Some(plan), None), Err(JoinFault::Plan(Side::First, fault)), "rule {index}");
    }
    let mut last = sealed(Side::First);
    last.words[2].what = What::Constant { end: 65_536 };
    assert_eq!(last.check(), Ok(()));
}

#[test]
fn a_plan_comes_back_from_its_bytes_and_from_no_others() {
    for side in [Side::First, Side::Pixel, Side::Compute] {
        for persistent in [None, Some(0)] {
            let plan = StagePlan { far_root_reads: 513, ..StagePlan::seal(side, roots(), mixed(), persistent, 300).unwrap() };
            let mut bytes = vec![0xAA];
            plan.encode(&mut bytes);
            let bytes = &bytes[1..];
            assert_eq!(StagePlan::decode(bytes), Some(plan.clone()));
            assert_eq!(StagePlan::decode(&[bytes, &[0]].concat()), None, "a byte too many");
            for len in 0..bytes.len() {
                assert_eq!(StagePlan::decode(&bytes[..len]), None, "cut at {len}");
            }
            for at in 0..bytes.len() {
                for bit in 0..8 {
                    let mut damaged = bytes.to_vec();
                    damaged[at] ^= 1 << bit;
                    let Some(other) = StagePlan::decode(&damaged) else { continue };
                    let mut again = Vec::new();
                    other.encode(&mut again);
                    assert!(other != plan && again == damaged, "byte {at} bit {bit}");
                }
            }
        }
    }
    let huge = [&[1u8, 0, 0, 0, 0, 0, 0][..], &[0xFF; 8]].concat();
    assert_eq!(StagePlan::decode(&huge), None, "counts no plan has");
}

#[test]
fn stages_join_as_they_are_beside_any_partner() {
    let pixel = StagePlan::seal(Side::Pixel, roots(), slots(1, 32), Some(0), 0).unwrap();
    for wanted in [vec![], slots(1, 19), mixed()] {
        let first = StagePlan::seal(Side::First, roots(), wanted, Some(0), 0).unwrap();
        let joined = PushPlan::join(Some(first.clone()), Some(pixel.clone())).unwrap();
        assert_eq!(joined, PushPlan { first: Some(first.clone()), pixel: Some(pixel.clone()) });
        assert!(PushPlan::join(Some(first), None).is_ok());
    }
    assert!(PushPlan::join(None, Some(pixel)).is_ok());
    assert!(PushPlan::join(Some(sealed(Side::Compute)), None).is_ok());
}

#[test]
fn stages_that_do_not_belong_together_are_refused() {
    let (first, pixel, compute) = (sealed(Side::First), sealed(Side::Pixel), sealed(Side::Compute));
    let join = |a: &StagePlan, b: &StagePlan| PushPlan::join(Some(a.clone()), Some(b.clone()));
    assert_eq!(PushPlan::join(None, None), Err(JoinFault::NoStage));
    assert_eq!(join(&pixel, &first), Err(JoinFault::WrongSide(Side::Pixel)));
    assert_eq!(join(&compute, &pixel), Err(JoinFault::WrongSide(Side::Compute)));
    assert_eq!(join(&first, &first), Err(JoinFault::WrongSide(Side::First)));

    let persistent = |table| StagePlan::seal(Side::Pixel, roots(), vec![], table, 0).unwrap();
    assert_eq!(join(&first, &persistent(Some(1))), Err(JoinFault::Persistent));
    assert!(join(&first, &persistent(None)).is_ok(), "a stage that reads none agrees with any");

    let shorter = place_roots([(0, RootKind::Table), (1, RootKind::Table), (2, RootKind::View)]).unwrap();
    let other = StagePlan::seal(Side::Pixel, shorter, vec![], None, 0).unwrap();
    assert_eq!(join(&first, &other), Err(JoinFault::Roots), "a list that is only the start of the other's");
}

#[test]
fn a_root_parameter_is_found_with_its_words() {
    let plan = sealed(Side::Compute);
    for root in roots() {
        assert_eq!(plan.root(root.slot), Some(&root));
        let words = u32::from(root.kind.words());
        assert!((0..words).all(|dword| root.word(dword) == Some(root.at + dword as u8)));
        assert_eq!((root.word(words), root.word(u32::MAX)), (None, None));
    }
    assert_eq!(plan.root(u8::MAX), None);
}

/// Shaders take the bits from [`CARD_ADDRESS_BITS`] up for 0, so a head that sets one of them, or has no upper word, is found.
#[test]
fn a_head_that_is_no_card_address_is_found() {
    assert!(head_is_card_address(&[u32::MAX, 0x00ff_ffff]));
    assert!(head_is_card_address(&[0, 0, u32::MAX]));
    assert!(!head_is_card_address(&[0, 0x0100_0000]));
    assert!(!head_is_card_address(&[0, 0x8000_0000]));
    assert!(!head_is_card_address(&[0]));
}
