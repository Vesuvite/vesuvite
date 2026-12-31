use super::restructure::Restructure;
use super::*;
use StructuredNode as N;

fn g(terms: &[GuestTerm]) -> Vec<GuestBlock> {
    terms
        .iter()
        .map(|&term| GuestBlock {
            term,
            terminal: false,
        })
        .collect()
}
fn iff(yes: usize, no: usize) -> GuestTerm {
    GuestTerm::If { yes, no }
}
use GuestTerm::{Jump, Stop};

#[test]
fn flag_inputs_follow_only_paths_that_read_the_assignment() {
    use FlagInput::{Constant, Mixed};
    let block = |kind, term| LBlock {
        kind,
        term,
        origin: 0,
    };
    let mut layout = Layout {
        blocks: vec![
            block(Kind::Guest(0), Term::If { yes: 1, no: 2 }),
            block(Kind::Set(0), Term::Jump(5)),
            block(Kind::Guest(1), Term::If { yes: 3, no: 4 }),
            block(Kind::Set(1), Term::Jump(5)),
            block(Kind::Set(2), Term::Jump(5)),
            block(Kind::Dispatch(0), Term::If { yes: 6, no: 7 }),
            block(Kind::Dispatch(1), Term::If { yes: 8, no: 9 }),
            block(Kind::Guest(2), Term::Jump(0)),
            block(Kind::Guest(3), Term::Return),
            block(Kind::Guest(4), Term::Return),
        ],
        regions: Vec::new(),
        sets: vec![
            vec![(0, true), (1, true)],
            vec![(0, true), (1, false)],
            vec![(0, false)],
        ],
    };
    let inputs = layout.flag_inputs().unwrap();
    assert_eq!(inputs[&(5, 0)], Mixed);
    assert_eq!(inputs[&(5, 1)], Mixed);
    assert_eq!(inputs[&(6, 1)], Mixed);
    assert!(!inputs.contains_key(&(7, 1)));

    layout.sets[1].push((1, true));
    let inputs = layout.flag_inputs().unwrap();
    assert_eq!(inputs[&(5, 1)], Constant(true));
    assert_eq!(inputs[&(6, 1)], Constant(true));

    layout.sets[2].push((0, true));
    assert!(layout.flag_inputs().is_none());
}

/// Every forward edge goes to a later block and every block is owned exactly once.
fn check(layout: &Layout) {
    fn count(nodes: &[N], seen: &mut Vec<usize>) {
        for node in nodes {
            match node {
                N::Block(b) | N::Break(b) | N::Continue(b) | N::Return(b) => seen[b.0] += 1,
                N::If {
                    header, yes, no, ..
                } => {
                    seen[header.0] += 1;
                    count(yes, seen);
                    count(no, seen);
                }
                N::Loop {
                    header, body, exit, ..
                } => {
                    seen[header.0] += 1;
                    count(body, seen);
                    count(exit, seen);
                }
                N::Switch { .. } => panic!("guest code has no switch"),
            }
        }
    }
    let mut seen = vec![0; layout.blocks.len()];
    count(&layout.regions, &mut seen);
    assert!(seen.iter().all(|&c| c == 1), "{seen:?} {layout:?}");
    for (i, b) in layout.blocks.iter().enumerate() {
        for t in b.term.targets() {
            assert!(
                t > i || matches!(b.term, Term::Continue(_)),
                "{i}->{t} {layout:?}"
            );
        }
    }
}

#[test]
fn if_else_merges_in_the_parent() {
    let l = structure(&g(&[iff(1, 2), Jump(3), Jump(3), Stop])).unwrap();
    check(&l);
    let [N::If { yes, no, merge, .. }, N::Return(end)] = &l.regions[..] else {
        panic!("{l:?}")
    };
    assert_eq!(merge, end);
    assert_eq!((yes.len(), no.len()), (1, 1));
}

#[test]
fn if_then_has_an_empty_arm() {
    let l = structure(&g(&[iff(1, 2), Jump(2), Stop])).unwrap();
    check(&l);
    let [N::If { yes, no, .. }, N::Return(_)] = &l.regions[..] else {
        panic!("{l:?}")
    };
    assert_eq!((yes.len(), no.len()), (1, 0));
}

#[test]
fn nested_ifs_sharing_a_merge_get_their_own() {
    let l = structure(&g(&[iff(1, 3), iff(2, 3), Jump(3), Stop])).unwrap();
    check(&l);
    let [N::If { yes, merge, .. }, N::Return(end)] = &l.regions[..] else {
        panic!("{l:?}")
    };
    assert_eq!(merge, end);
    let [N::If { merge: inner, .. }, N::Block(j)] = &yes[..] else {
        panic!("{l:?}")
    };
    assert_eq!(inner, j);
    assert_eq!(l.blocks[j.0].kind, Kind::Merge);
}

#[test]
fn do_while_loop_has_break_and_continue_blocks() {
    let l = structure(&g(&[Jump(1), iff(1, 2), Stop])).unwrap();
    check(&l);
    let [
        N::Block(_),
        N::Loop {
            header,
            body,
            continuing,
            merge,
            exit,
        },
        N::Return(end),
    ] = &l.regions[..]
    else {
        panic!("{l:?}")
    };
    assert!(exit.is_empty());
    assert_eq!(merge, end);
    assert_eq!(l.blocks[header.0].kind, Kind::LoopHead);
    assert_eq!(l.blocks[continuing.0].term, Term::Continue(header.0));
    assert_eq!(body.last(), Some(&N::Continue(*continuing)));
    let N::If { yes, no, .. } = &body[0] else {
        panic!("{l:?}")
    };
    assert!(yes.is_empty());
    assert!(matches!(no[..], [N::Break(b)] if l.blocks[b.0].term == Term::Break(end.0)));
}

#[test]
fn loop_at_entry_gets_a_fresh_entry_block() {
    let l = structure(&g(&[iff(0, 1), Stop])).unwrap();
    check(&l);
    assert_eq!(l.blocks[0].kind, Kind::Merge);
    assert_eq!(l.blocks[1].kind, Kind::LoopHead);
    assert!(l.preds()[0].is_empty());
}

#[test]
fn while_loop_with_inner_break() {
    let l = structure(&g(&[Jump(1), iff(2, 4), iff(4, 3), Jump(1), Stop])).unwrap();
    check(&l);
    assert!(matches!(l.regions[1], N::Loop { .. }));
}

#[test]
fn early_return_from_loop_to_terminal_block() {
    let mut guest = g(&[Jump(1), iff(2, 4), iff(1, 3), Jump(4), Stop]);
    guest[4].terminal = true;
    let l = structure(&guest).unwrap();
    check(&l);
    assert!(l.blocks.iter().any(|b| b.kind == Kind::Return));
}

fn sets(l: &Layout) -> usize {
    l.blocks
        .iter()
        .filter(|b| matches!(b.kind, Kind::Set(_)))
        .count()
}
fn dispatches(l: &Layout) -> usize {
    l.blocks
        .iter()
        .filter(|b| matches!(b.kind, Kind::Dispatch(_)))
        .count()
}
fn loops(nodes: &[N], out: &mut Vec<usize>) {
    for node in nodes {
        match node {
            N::If { yes, no, .. } => {
                loops(yes, out);
                loops(no, out);
            }
            N::Loop {
                header, body, exit, ..
            } => {
                out.push(header.0);
                loops(body, out);
                loops(exit, out);
            }
            _ => {}
        }
    }
}

#[test]
fn two_exit_loop_funnels_through_a_latch_and_exit_dispatch() {
    let l = structure(&g(&[Jump(1), iff(2, 4), iff(1, 3), Jump(5), Jump(5), Stop])).unwrap();
    check(&l);
    let mut hs = Vec::new();
    loops(&l.regions, &mut hs);
    assert_eq!(hs.len(), 1);
    assert_eq!(dispatches(&l), 2, "latch + one exit flag");
    assert_eq!(sets(&l), 3, "repeat + two exits");
}

#[test]
fn three_exit_loop_dispatches_on_two_flags() {
    let l = structure(&g(&[
        Jump(1),
        iff(2, 5),
        iff(3, 6),
        iff(1, 7),
        Stop,
        Jump(4),
        Jump(4),
        Jump(4),
    ]))
    .unwrap();
    check(&l);
    assert_eq!(dispatches(&l), 3, "latch + two exit flags");
    assert_eq!(
        l.sets.iter().filter(|s| s.len() == 3).count(),
        4,
        "three exits + repeat"
    );
}

#[test]
fn exit_past_the_parent_loop_lands_in_it_first() {
    let l = structure(&g(&[
        Jump(1),
        Jump(2),
        iff(2, 3),
        iff(5, 4),
        iff(1, 6),
        Stop,
        Jump(5),
    ]))
    .unwrap();
    check(&l);
    let mut hs = Vec::new();
    loops(&l.regions, &mut hs);
    assert_eq!(hs.len(), 2);
}

#[test]
fn two_entry_cycle_gets_an_entry_dispatch() {
    let l = structure(&g(&[iff(1, 2), Jump(2), iff(1, 3), Stop])).unwrap();
    check(&l);
    let mut hs = Vec::new();
    loops(&l.regions, &mut hs);
    assert_eq!(hs.len(), 1);
    let Some(N::Loop { body, .. }) = l.regions.iter().find(|n| matches!(n, N::Loop { .. })) else {
        panic!("{l:?}")
    };
    assert!(
        matches!(&body[0], N::If { header, .. } if matches!(l.blocks[header.0].kind, Kind::Dispatch(_))),
        "{l:?}"
    );
}

#[test]
fn shared_tail_across_arms_dispatches_once() {
    let l = structure(&g(&[
        iff(1, 2),
        iff(3, 4),
        iff(3, 4),
        Jump(4),
        Jump(5),
        Stop,
    ]))
    .unwrap();
    check(&l);
    assert_eq!(dispatches(&l), 1);
    assert_eq!(sets(&l), 4);
}

#[test]
fn jump_across_a_sibling_merge() {
    let l = structure(&g(&[
        iff(1, 4),
        iff(2, 6),
        Jump(3),
        Jump(5),
        Jump(5),
        Jump(6),
        Stop,
    ]))
    .unwrap();
    check(&l);
    assert_eq!(dispatches(&l), 1);
}

/// Corpus 24da8a76ee9d2bda: a cycle entered at its head from one arm and at its latch from another.
#[test]
fn cycle_entered_at_its_latch_from_a_sibling_arm() {
    let mut guest = g(&[
        iff(1, 15),
        iff(12, 2),
        iff(3, 5),
        Jump(11),
        iff(11, 5),
        iff(6, 10),
        iff(7, 10),
        iff(8, 10),
        iff(9, 10),
        Jump(10),
        Jump(11),
        iff(12, 4),
        iff(13, 14),
        Jump(14),
        Jump(15),
        Stop,
    ]);
    guest[15].terminal = true;
    let l = structure(&guest).unwrap_or_else(|e| panic!("{e:?}"));
    check(&l);
}

#[test]
fn early_return_inside_an_arm_needs_no_flag() {
    let mut guest = g(&[iff(1, 3), iff(4, 2), Jump(3), Jump(4), Stop]);
    guest[4].terminal = true;
    let l = structure(&guest).unwrap();
    check(&l);
    assert_eq!(dispatches(&l), 0);
}

#[test]
fn loop_without_exit_breaks_on_a_never_assigned_flag() {
    for terms in [
        &[Jump(1), Jump(1)][..],
        &[Jump(1), iff(2, 1), Jump(1), Stop],
    ] {
        let l = structure(&g(terms)).unwrap_or_else(|e| panic!("{e:?}"));
        check(&l);
        let Some(N::Loop { merge, .. }) = l.regions.iter().find(|n| matches!(n, N::Loop { .. }))
        else {
            panic!("{l:?}")
        };
        assert_eq!(l.blocks[merge.0].term, Term::Return);
        assert_eq!(l.regions.last(), Some(&N::Return(*merge)));
        let [e] = l.preds()[merge.0][..] else {
            panic!("{l:?}")
        };
        let flag = l.blocks.iter().find_map(|b| match (b.kind, b.term) {
            (Kind::Dispatch(f), Term::If { yes, .. })
                if l.blocks[yes].term == Term::Break(merge.0) =>
            {
                Some(f)
            }
            _ => None,
        });
        assert!(
            flag.is_some_and(|f| l.sets.iter().flatten().all(|&(x, _)| x != f)),
            "{e:?} {l:?}"
        );
    }
}

#[test]
fn repeat_paths_assign_the_exit_flags() {
    let l = structure(&g(&[Jump(1), iff(2, 4), iff(1, 3), Jump(5), Jump(5), Stop])).unwrap();
    let flags: Vec<u32> = l
        .blocks
        .iter()
        .filter_map(|b| match b.kind {
            Kind::Dispatch(f) => Some(f),
            _ => None,
        })
        .collect();
    for set in &l.sets {
        for f in &flags {
            assert!(set.iter().any(|(x, _)| x == f), "{set:?} misses flag {f}");
        }
    }
}

#[test]
fn loop_merging_into_an_if_merge_gets_its_own_merge() {
    let l = structure(&g(&[iff(1, 3), Jump(2), iff(2, 3), Stop])).unwrap();
    check(&l);
    let [N::If { yes, merge, .. }, N::Return(end)] = &l.regions[..] else {
        panic!("{l:?}")
    };
    assert_eq!(merge, end);
    let [N::Block(_), N::Loop { merge: lm, .. }, N::Block(j)] = &yes[..] else {
        panic!("{l:?}")
    };
    assert_eq!(lm, j);
}

/// Two branch ladders reaching each of `k` chained tails, so the root branch has `k` continuations.
fn ladders(k: usize) -> Vec<GuestBlock> {
    let (a, b, t) = (1, 1 + k, 1 + 2 * k);
    let mut terms = vec![iff(a, b)];
    for base in [a, b] {
        for i in 0..k {
            terms.push(if i + 1 < k {
                iff(t + i, base + i + 1)
            } else {
                Jump(t + i)
            });
        }
    }
    terms.extend((0..k).map(|i| Jump(t + i + 1)));
    terms.push(Stop);
    g(&terms)
}

/// Before index-bit dispatch and folded assignments, `k = 40` took 780 flags, 2,618 blocks and 23,621 assignments.
#[test]
fn crossing_tails_grow_linearly() {
    let k = 40;
    let l = structure(&ladders(k)).unwrap();
    check(&l);
    let mut flags: Vec<u32> = l.sets.iter().flatten().map(|s| s.0).collect();
    flags.sort_unstable();
    flags.dedup();
    let assigns: usize = l.sets.iter().map(Vec::len).sum();
    assert!(flags.len() <= k, "{} flags", flags.len());
    assert!(l.blocks.len() <= 16 * k, "{} blocks", l.blocks.len());
    assert!(assigns <= 24 * k, "{assigns} assignments");
}

#[test]
fn index_bits_select_every_target() {
    for k in 2..=9 {
        let guest = g(&vec![Stop; k + 1]);
        let targets: Vec<usize> = (1..=k).collect();
        let mut r = Restructure::new(&guest);
        let (head, base) = r.dispatch(&targets, 0, None);
        assert_eq!(r.flags, Restructure::index_bits(k));
        for (j, &want) in targets.iter().enumerate() {
            let set = Restructure::assign(base, k, j);
            let mut x = head;
            while let (Kind::Dispatch(f), GuestTerm::If { yes, no }) =
                (r.nodes[x].kind, r.nodes[x].term)
            {
                let v = set.iter().find(|s| s.0 == f).unwrap().1;
                x = if v { yes } else { no };
            }
            assert_eq!(x, want, "k={k} j={j}");
        }
    }
}

/// `DEFRAG_SCAN` (22338086ea4c5364): two nested loops whose inner loop also breaks past the outer latch.
#[test]
fn nested_loop_break_past_the_outer_latch() {
    let l = structure(&g(&[
        iff(12, 1),
        iff(12, 2),
        Jump(3),
        iff(8, 4),
        iff(8, 5),
        iff(7, 6),
        Jump(7),
        Jump(8),
        iff(11, 9),
        iff(3, 10),
        iff(2, 11),
        Jump(12),
        iff(23, 13),
        iff(23, 14),
        Jump(15),
        iff(19, 16),
        iff(18, 17),
        Jump(18),
        Jump(19),
        iff(22, 20),
        iff(15, 21),
        iff(14, 22),
        Jump(23),
        Stop,
    ]))
    .unwrap_or_else(|e| panic!("{e:?}"));
    check(&l);
}

/// The inner loop's exit dispatch has no continuation in the outer body: one arm is the outer
/// latch, the other leaves both loops, so it merges in front of the outer continue block.
#[test]
fn inner_break_past_the_outer_latch_merges_before_its_continue() {
    let l = structure(&g(&[Jump(1), Jump(2), iff(5, 3), iff(2, 4), iff(1, 5), Stop]))
        .unwrap_or_else(|e| panic!("{e:?}"));
    check(&l);
    let Some(N::Loop {
        body, continuing, ..
    }) = l.regions.iter().find(|n| matches!(n, N::Loop { .. }))
    else {
        panic!("{l:?}")
    };
    let [N::Block(_), N::Loop { .. }, N::If { merge, .. }, N::Block(j), N::Continue(c)] = &body[..]
    else {
        panic!("{l:?}")
    };
    assert_eq!((merge, c), (j, continuing));
    assert_eq!(l.blocks[j.0].term, Term::Jump(continuing.0));
}

#[test]
fn crossing_tails_never_chain_assignments() {
    let l = structure(&ladders(12)).unwrap();
    check(&l);
    for b in &l.blocks {
        if let (Kind::Set(_), Term::Jump(t)) = (b.kind, b.term) {
            assert!(!matches!(l.blocks[t].kind, Kind::Set(_)), "{l:?}");
        }
    }
}
