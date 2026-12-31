//! Copies of compacted sizes that the title asks for at one address again and again, in lists that run later: against the same calls with every packet run at once.

use super::*;
use crate::rt::PostedSize;

/// Which list's packets run first once the title has made all its calls.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Runs {
    /// Each packet in its call.
    AtOnce,
    Forward,
    Backward,
    /// Backward, each list on a thread of its own.
    Threads,
}

const LISTS: usize = 3;
/// The title's calls, in order: a copy of 8 bytes in one of its lists, a build that asks for its size there, or a free of that memory.
enum Call {
    Copy(usize),
    Build(usize),
    Free,
}

/// The first list stays open over every change; the size each copy takes, none: the bytes there.
const CALLS: [(Call, Option<usize>); 12] = [
    (Call::Build(0), None),
    (Call::Copy(0), Some(0)),
    (Call::Build(1), None),
    (Call::Copy(1), Some(1)),
    (Call::Copy(0), Some(1)),
    (Call::Free, None),
    (Call::Copy(2), None),
    (Call::Copy(0), None),
    (Call::Build(2), None),
    (Call::Copy(1), Some(2)),
    (Call::Copy(0), Some(2)),
    (Call::Copy(2), Some(2)),
];

fn made(log: Log, title: Title, sizes: &[PostedSize; 3], runs: Runs) -> Vec<Said> {
    const AT: u64 = 128;
    let from = title.address(1) + AT;
    crate::rt::released(from as usize, 8);
    log.number_from(5_000);
    let lists: [TitleList; LISTS] = std::array::from_fn(|_| TitleList::new());
    let mut wanted: [Vec<(u64, usize)>; LISTS] = Default::default();
    for (n, (call, size)) in CALLS.iter().enumerate() {
        match call {
            Call::Build(size) => sizes[*size].build(from),
            Call::Free => crate::rt::released(from as usize, 8),
            Call::Copy(list) => {
                let to = 64 * n as u64;
                copy_buffer_region(lists[*list].0, title.buffers[0], to, title.buffers[1], AT, 8);
                wanted[*list].extend(size.map(|size| (title.address(0) + to, sizes[size].address())));
                if runs == Runs::AtOnce {
                    settle(lists[*list].0);
                }
            }
        }
    }
    if runs != Runs::AtOnce {
        assert_eq!(pending().map(|lists| lists.serials().count()), Some(LISTS), "no call made a list run");
        assert!(sizes.iter().all(|size| size.holders() > 0), "what was replaced or freed stays for the lists");
    }
    match runs {
        Runs::AtOnce => {}
        Runs::Forward => lists.iter().for_each(|list| settle(list.0)),
        Runs::Backward => lists.iter().rev().for_each(|list| settle(list.0)),
        Runs::Threads => {
            for list in lists.iter().rev() {
                let list = list.0 as usize;
                std::thread::spawn(move || settle(list as This)).join().expect("the list runs");
            }
        }
    }
    let said: Vec<Said> = lists.iter().map(|list| said(log, &list.work().lock())).collect();
    for (list, wanted) in lists.iter().zip(&wanted) {
        let rec = list.work().lock();
        let writes: Vec<(u64, usize)> = crate::host::deferred_writes_for_test(rec.host_list().expect("a host list"))
            .into_iter()
            .map(|(to, what, bytes)| match what {
                Written::Mapped(from) if bytes == 8 => (to as u64, from),
                what => panic!("{what:?} of {bytes} bytes"),
            })
            .collect();
        assert_eq!(&writes, wanted, "{runs:?}");
    }
    let counts = crate::rt::take_moves().sizes;
    assert_eq!(counts.kept, 0, "{runs:?}: every list has run");
    let behind = if runs == Runs::AtOnce { (0, 0) } else { (5, 2) };
    assert_eq!((counts.old, counts.early), behind, "{runs:?}: what stands at the run would have been another answer");
    assert!(sizes.iter().all(|size| size.holders() > 0), "{runs:?}: a list that copies a size holds it until the card has run it");
    drop(lists);
    assert_eq!([sizes[0].holders(), sizes[1].holders()], [0; 2], "{runs:?}");
    said
}

#[test]
fn copies_of_a_size_asked_for_again_at_its_address_take_the_one_of_their_call() {
    let Some(log) = isolated("sizes::copies_of_a_size_asked_for_again_at_its_address_take_the_one_of_their_call") else { return };
    let title = Title::new();
    let sizes = [PostedSize::new(1024), PostedSize::new(2048), PostedSize::new(4096)];
    let at_once = made(log, title, &sizes, Runs::AtOnce);
    for said in &at_once {
        println!("{said:?}");
    }
    for runs in [Runs::Forward, Runs::Backward, Runs::Threads] {
        assert_eq!(made(log, title, &sizes, runs), at_once, "{runs:?}");
    }
    let counted = crate::rt::take_moves();
    assert_eq!((counted.moved, counted.released), (0, 0));
}
