use std::process::{Command, Output};

use super::*;

/// Set in a process of a test's own: how many of its starts find a range taken.
const TAKEN: &str = "VSV_TEST_ADDRESSES_TAKEN";
/// Beside it: the last of the starts stays for a minute and says its number.
const STAYS: &str = "VSV_TEST_ADDRESSES_STAYS";
const WHY: &str = "the title's test range is taken";
/// Each a filter for the test program too, that no test matches.
const ARGUMENTS: [&str; 6] = [
    "two words",
    "say \"hi there\"",
    "C:\\a folder\\",
    "back\\\\\"slash",
    "",
    "ümläut & 100% ^ 'x'",
];

#[test]
fn three_restarts_at_the_most_and_none_by_a_count_nobody_can_read() {
    assert_eq!(next(None), Some(1));
    for (before, then) in [
        ("0", Some(1)),
        ("1", Some(2)),
        ("2", Some(3)),
        ("3", None),
        ("4", None),
        ("", None),
        ("many", None),
        ("-1", None),
    ] {
        assert_eq!(next(Some(OsStr::new(before))), then, "{before}");
    }
}

/// What `main` does with it, in a process of its own: each start has the range taken until it was started anew as often as the test wants.
#[test]
fn a_start_in_a_process_of_its_own() {
    let Ok(taken) = std::env::var(TAKEN) else {
        return;
    };
    let before: u32 = std::env::var(RESTARTS).map_or(0, |count| count.parse().unwrap());
    let kept = keep(|| {
        if before < taken.parse().unwrap() {
            Err(WHY.into())
        } else {
            Ok(())
        }
    });
    match kept {
        Ok(None) => {
            assert!(
                std::env::var_os(RESTARTS).is_none(),
                "what this process starts counts from the beginning"
            );
            let args: Vec<_> = std::env::args().skip(1).collect();
            println!(
                "started after {before}: {args:?} in {:?}",
                std::env::current_dir().unwrap()
            );
            eprintln!("on stderr after {before}");
            if std::env::var_os(STAYS).is_some() {
                // By then the one before it has tied it.
                std::thread::sleep(std::time::Duration::from_secs(1));
                println!("stays: {}", std::process::id());
                std::thread::sleep(std::time::Duration::from_secs(60));
            }
            std::process::exit(37);
        }
        Ok(Some(code)) => std::process::exit(code),
        Err(why) => {
            println!("refused after {before}: {why}");
            std::process::exit(78);
        }
    }
}

fn started(taken: u32) -> (Option<i32>, String, String) {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            "own_addresses::tests::a_start_in_a_process_of_its_own",
            "--nocapture",
        ])
        .args(ARGUMENTS);
    let Output {
        status,
        stdout,
        stderr,
    } = command
        .env(TAKEN, taken.to_string())
        .env_remove(RESTARTS)
        .current_dir(std::env::temp_dir())
        .output()
        .unwrap();
    (
        status.code(),
        String::from_utf8(stdout).unwrap(),
        String::from_utf8(stderr).unwrap(),
    )
}

#[test]
fn a_range_taken_once_starts_vesuvite_again_as_it_was_and_passes_its_code_on() {
    let (code, out, err) = started(1);
    assert_eq!(code, Some(37), "{out}{err}");
    let args: Vec<_> = [
        "--exact",
        "own_addresses::tests::a_start_in_a_process_of_its_own",
        "--nocapture",
    ]
    .into_iter()
    .chain(ARGUMENTS)
    .collect();
    let folder = std::env::temp_dir().canonicalize().unwrap();
    let said = out
        .lines()
        .find_map(|line| line.split_once("started after 1: "))
        .expect(&out)
        .1;
    let (had, folder_had) = said.rsplit_once(" in ").unwrap();
    assert_eq!(had, format!("{args:?}"));
    assert!(
        folder_had
            .trim_matches('"')
            .ends_with(folder.file_name().unwrap().to_str().unwrap()),
        "{folder_had}"
    );
    assert_eq!(
        out.matches("vesuvite starts itself again").count(),
        1,
        "one line: {out}"
    );
    assert!(
        out.contains("(1 of at most 3)") && !out.contains(WHY),
        "{out}"
    );
    assert!(
        err.contains(WHY) && err.contains("on stderr after 1"),
        "the log says what lay there: {err}"
    );
}

#[test]
fn a_range_that_is_free_starts_nothing() {
    let (code, out, err) = started(0);
    assert_eq!(code, Some(37), "{out}{err}");
    assert!(
        out.contains("started after 0") && !out.contains("again"),
        "{out}"
    );
}

#[test]
fn a_range_that_stays_taken_is_refused_after_three_restarts() {
    let (code, out, err) = started(u32::MAX);
    assert_eq!(code, Some(78), "{out}{err}");
    let restarts: Vec<_> = (1..=3)
        .map(|n| out.contains(&format!("({n} of at most 3)")))
        .collect();
    assert_eq!(
        (restarts, out.matches("vesuvite starts itself again").count()),
        (vec![true; 3], 3),
        "{out}"
    );
    assert!(out.contains(&format!("refused after 3: {WHY}")), "{out}");
    assert_eq!(err.matches(WHY).count(), 3, "each in the log: {err}");
}

/// The rule for every system's build; `tests/own_addresses.rs` sees it in the program itself, on Windows.
#[test]
fn main_keeps_the_ranges_before_it_does_anything_that_loads() {
    let main = include_str!("../main.rs")
        .split_once("\nfn main() ")
        .unwrap()
        .1;
    let before = main
        .split_once("own_addresses::at_start()")
        .expect("main keeps the ranges")
        .0;
    let mut calls: Vec<&str> = before
        .lines()
        .map(str::trim)
        .filter(|line| !line.starts_with("//") && !line.starts_with("#[") && line.contains('('))
        .collect();
    assert!(
        calls
            .pop()
            .is_some_and(|line| line.starts_with("if matches!(&cli.command, Command::Run")),
        "asked for a run of the title alone"
    );
    assert_eq!(
        calls,
        ["heap_walk::offer();", "let cli = Cli::parse();"],
        "whatever comes here may load a library or take memory where the title's must lie"
    );
}

#[cfg(windows)]
mod on_windows {
    use vesuvite_gpu::address_map::{
        ALIAS_POOL, BUFFER_AREAS, BUFFER_HEAP, LIST_MEMORY, PIECES, STREAMED,
    };
    use vesuvite_gpu::graphics_heap::{ROOM, TitleRange};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    use super::super::windows::{kept, reserve, tie, what_lies_in};
    use super::*;

    const CHILD: &str = "VSV_TEST_REAL_RANGES";

    /// Runs `test` again in a process of its own, as addresses exist once in a process; false in the one that asks.
    fn on_its_own(test: &str) -> bool {
        if std::env::var_os(CHILD).is_some() {
            return true;
        }
        // Another start draws other addresses, as vesuvite's own restart does.
        for left in (0..=MOST).rev() {
            let out = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    &format!("own_addresses::tests::on_windows::{test}"),
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let said = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            if left > 0 && said.contains("the process lies there itself") {
                continue;
            }
            assert!(out.status.success() && said.contains("1 passed"), "{said}");
            return false;
        }
        unreachable!()
    }

    fn free(range: TitleRange) {
        let what = what_lies_in(range);
        assert_eq!(
            what, "nothing lies there any more",
            "the process lies there itself"
        );
    }

    fn commit(at: u64) -> bool {
        // SAFETY: pages of a range this process reserved for the test.
        unsafe { !VirtualAlloc(at as *const _, 1 << 16, MEM_COMMIT, PAGE_READWRITE).is_null() }
    }

    #[test]
    fn areas_lists_and_streamed_memory_take_pages_and_the_placeholders_do_not() {
        if !on_its_own("areas_lists_and_streamed_memory_take_pages_and_the_placeholders_do_not") {
            return;
        }
        for (range, _) in crate::hooks::title_ranges() {
            free(range);
        }
        assert!(kept().is_err(), "a run without the ranges is refused");
        reserve().unwrap();
        assert_eq!(kept(), Ok(()));
        for range in [BUFFER_AREAS, LIST_MEMORY, STREAMED, PIECES] {
            for at in [range.at, range.end() - (1 << 16)] {
                assert!(commit(at), "{at:#x}: {}", std::io::Error::last_os_error());
                // SAFETY: just given memory, and taken from it again.
                unsafe {
                    (at as *mut u64).write_volatile(at);
                    assert_eq!((at as *const u64).read_volatile(), at);
                    assert_ne!(VirtualFree(at as *mut _, 1 << 16, MEM_DECOMMIT), 0);
                }
            }
        }
        for range in [
            ROOM,
            ALIAS_POOL,
            TitleRange {
                at: BUFFER_HEAP.at,
                len: 1 << 20,
            },
        ] {
            assert!(
                !commit(range.at),
                "{:#x} is kept as a placeholder",
                range.at
            );
        }
    }

    #[test]
    fn a_range_that_is_taken_is_named_with_what_lies_there() {
        if !on_its_own("a_range_that_is_taken_is_named_with_what_lies_there") {
            return;
        }
        for (range, _) in crate::hooks::title_ranges() {
            free(range);
        }
        let at = LIST_MEMORY.at + (2 << 20);
        // SAFETY: free addresses, held to the end of the process.
        let there = unsafe {
            VirtualAlloc(
                at as *const _,
                3 << 16,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert_eq!(there as u64, at);
        let why = reserve().unwrap_err();
        assert!(
            why.contains(&format!(
                "list memory, {:#x}+{:#x}",
                LIST_MEMORY.at, LIST_MEMORY.len
            )),
            "{why}"
        );
        assert!(
            why.ends_with(&format!(
                "private memory at {at:#x}+0x30000, 0x30000 of it committed"
            )),
            "{why}"
        );
        assert!(kept().is_err());
    }

    /// The one that waits holds the job, so its end, however it comes, is this drop.
    #[test]
    fn the_process_started_ends_with_the_one_that_waits_for_it() {
        const WAITS: &str = "VSV_TEST_WAITS";
        if std::env::var_os(WAITS).is_some() {
            std::thread::sleep(std::time::Duration::from_secs(60));
            std::process::exit(5);
        }
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "own_addresses::tests::on_windows::the_process_started_ends_with_the_one_that_waits_for_it"])
            .env(WAITS, "1")
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let tied = tie(&child).unwrap();
        assert!(child.try_wait().unwrap().is_none(), "it runs");
        let began = std::time::Instant::now();
        drop(tied);
        assert_ne!(child.wait().unwrap().code(), Some(5));
        assert!(began.elapsed().as_secs() < 30, "ended, not run out");
    }

    /// A process by its number, asked whether it has ended.
    struct Other(std::os::windows::io::OwnedHandle);

    impl Other {
        fn said_by(mut from: impl std::io::Read, before: &str) -> Self {
            use std::os::windows::io::FromRawHandle;
            use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE, PROCESS_TERMINATE};
            let mut said = String::new();
            let mut byte = [0];
            let id = loop {
                assert_eq!(from.read(&mut byte).unwrap(), 1, "it ended without its number: {said}");
                said.push(char::from(byte[0]));
                if byte[0] == b'\n' && let Some(id) = said.lines().last().and_then(|line| line.split_once(before)) {
                    break id.1.trim().parse().unwrap();
                }
            };
            // SAFETY: a handle of our own, owned at once.
            unsafe {
                let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE | PROCESS_TERMINATE, 0, id);
                assert!(!handle.is_null(), "{}", std::io::Error::last_os_error());
                Self(std::os::windows::io::OwnedHandle::from_raw_handle(handle))
            }
        }

        fn ends_within(&self, seconds: u32) -> bool {
            use std::os::windows::io::AsRawHandle;
            // SAFETY: a handle this struct owns.
            unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(self.0.as_raw_handle(), seconds * 1000) == 0 }
        }
    }

    #[test]
    fn the_first_of_three_ended_by_force_ends_the_third() {
        let mut first = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "own_addresses::tests::a_start_in_a_process_of_its_own", "--nocapture"])
            .env(TAKEN, "2")
            .env(STAYS, "1")
            .env_remove(RESTARTS)
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let third = Other::said_by(first.stdout.take().unwrap(), "stays: ");
        assert!(!third.ends_within(1) && first.try_wait().unwrap().is_none(), "all three run");
        first.kill().unwrap();
        assert!(third.ends_within(5), "the third goes on without the first");
        let mut code = 0;
        // SAFETY: a handle the test owns.
        assert_ne!(unsafe { windows_sys::Win32::System::Threading::GetExitCodeProcess(std::os::windows::io::AsRawHandle::as_raw_handle(&third.0), &mut code) }, 0);
        assert_ne!(code, 37, "it was ended, and did not come to its own end");
    }

    /// The title starts `vesuvite` anew and ends: the new one is no part of the chain.
    #[test]
    fn what_a_tied_process_starts_itself_goes_on_after_it() {
        const PART: &str = "VSV_TEST_STARTS_ANEW";
        let again = |part: &str| {
            let mut command = Command::new(std::env::current_exe().unwrap());
            command.args(["--exact", "own_addresses::tests::on_windows::what_a_tied_process_starts_itself_goes_on_after_it", "--nocapture"]).env(PART, part);
            command
        };
        match std::env::var(PART).as_deref() {
            Ok("title") => {
                std::thread::sleep(std::time::Duration::from_secs(1));
                let new = again("new").stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).spawn().unwrap();
                println!("anew: {}", new.id());
                std::process::exit(0);
            }
            Ok(_) => {
                std::thread::sleep(std::time::Duration::from_secs(20));
                std::process::exit(0);
            }
            Err(_) => {}
        }
        let mut title = again("title").stdout(std::process::Stdio::piped()).spawn().unwrap();
        let tied = tie(&title).unwrap();
        let new = Other::said_by(title.stdout.take().unwrap(), "anew: ");
        assert!(title.wait().unwrap().success());
        drop(tied);
        assert!(!new.ends_within(2), "the new one went with the old");
        // SAFETY: a process of this test's, which nobody waits for.
        unsafe { windows_sys::Win32::System::Threading::TerminateProcess(std::os::windows::io::AsRawHandle::as_raw_handle(&new.0), 0) };
    }
}
