//! `vesuvite.exe` itself, without the title: whether the first thing it does is to keep the title's addresses. Needs no graphics driver.
#![cfg(windows)]

use std::process::Command;

fn vesuvite() -> std::path::PathBuf {
    std::env::var_os("VSV_TEST_EXE").map_or_else(|| env!("CARGO_BIN_EXE_vesuvite").into(), Into::into)
}

fn u32_at(bytes: &[u8], at: usize) -> usize {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize
}

/// Without it Windows fills the address space from the bottom, and mimalloc's first arena, 1 GiB made before `main` runs, lies over the graphics heap's addresses at 0x2001_0000 in every start: no restart helps there.
#[test]
fn the_program_has_high_entropy_addresses() {
    const HIGH_ENTROPY_VA: u16 = 0x20;
    let bytes = std::fs::read(vesuvite()).unwrap();
    let header = u32_at(&bytes, 0x3c);
    assert_eq!(&bytes[header..header + 4], b"PE\0\0");
    let optional = header + 24;
    assert_eq!(
        bytes[optional..optional + 2],
        [0x0b, 0x02],
        "a 64-bit program"
    );
    let characteristics = u16::from_le_bytes([bytes[optional + 70], bytes[optional + 71]]);
    assert_ne!(characteristics & HIGH_ENTROPY_VA, 0, "{characteristics:#x}");
}

/// A game that is not there ends the run after its first steps.
fn run(args: &[&str]) -> (Option<i32>, String) {
    let own = std::env::temp_dir().join(format!(
        "vesuvite-own-addresses-{}-{}",
        std::process::id(),
        args.len()
    ));
    std::fs::create_dir_all(&own).unwrap();
    let out = Command::new(vesuvite())
        .args(args)
        .current_dir(&own)
        .env("VSV_CACHE_DIR", own.join("cache"))
        .env("VSV_DATA_DIR", own.join("data"))
        .env_remove("VSV_LOG")
        .output()
        .unwrap();
    std::fs::remove_dir_all(&own).unwrap();
    (
        out.status.code(),
        format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ),
    )
}

#[test]
fn the_ranges_are_kept_before_the_process_loads_a_library() {
    let (code, said) = run(&["run", "no such game.exe", "--execute"]);
    assert_eq!(code, Some(1), "{said}");
    assert!(
        said.contains("reading no such game.exe"),
        "it went on to the game: {said}"
    );
    assert!(
        said.contains("were kept before this process loaded a library"),
        "{said}"
    );
}

#[test]
fn a_command_that_starts_no_title_keeps_nothing() {
    let (code, said) = run(&["run", "no such game.exe"]);
    assert_eq!(code, Some(1), "{said}");
    assert!(!said.contains("addresses"), "{said}");
}
