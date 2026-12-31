use vesuvite_gpu_abi::address_map::BUFFER_AREAS;

use super::*;

const LEN: usize = 2 << 20;

/// Ranges of the areas' that no other test of this crate names.
const fn range(n: usize) -> usize {
    BUFFER_AREAS.at as usize + n * 2 * LEN
}

fn there(at: usize) -> There {
    os::there(at, LEN).expect("the system says")
}

#[cfg(unix)]
fn open(at: usize) {
    assert_eq!(unsafe { libc::mprotect(at as *mut _, LEN, libc::PROT_READ | libc::PROT_WRITE) }, 0);
}

#[cfg(windows)]
fn open(at: usize) {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
    assert_eq!(unsafe { VirtualAlloc(at as *const _, LEN, MEM_COMMIT, PAGE_READWRITE) } as usize, at);
}

#[test]
fn addresses_nobody_has_are_reserved_for_the_try_and_free_again_after_it() {
    let at = range(0);
    assert_eq!(there(at), There::Nothing);
    let mine = TryRange::get(at, LEN).expect("free");
    assert_eq!((mine.ptr() as usize, there(at)), (at, There::Reserved));
    drop(mine);
    assert_eq!(there(at), There::Nothing);
}

#[test]
fn addresses_the_start_holds_are_used_and_stay_reserved() {
    let at = range(1);
    os::reserve(at, LEN).expect("free");
    let theirs = TryRange::get(at, LEN).expect("held");
    assert_eq!(theirs.ptr() as usize, at);
    drop(theirs);
    assert_eq!(there(at), There::Reserved);
    os::free(at, LEN).expect("ours");
}

#[test]
fn memory_of_somebody_elses_is_refused_with_what_it_is_and_left_alone() {
    let at = range(2);
    os::reserve(at, LEN).expect("free");
    open(at);
    let bytes = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
    bytes.fill(0x5a);
    let error = TryRange::get(at, LEN).expect_err("taken");
    assert!(error.contains(&format!("{at:#x}")) && matches!(there(at), There::Taken(what) if error.contains(&what)), "{error}");
    assert!(bytes.iter().all(|&b| b == 0x5a));
    os::free(at, LEN).expect("ours");
}

#[test]
fn a_range_held_in_part_is_refused() {
    let at = range(3);
    os::reserve(at, LEN / 2).expect("free");
    let error = TryRange::get(at, LEN).expect_err("half of it").to_string();
    assert!(error.contains("a reservation of 0x100000 bytes"), "{error}");
    os::free(at, LEN / 2).expect("ours");
}

#[cfg(unix)]
#[test]
fn only_nameless_private_addresses_without_access_are_a_reservation() {
    let line = |access: &str, rest: &str| format!("1000-3000 {access} 00000000 00:00 0 {rest}\n");
    for (maps, there) in [
        (line("---p", ""), There::Reserved),
        ("1000-2000 ---p 00000000 00:00 0\n2000-3000 ---p 00000000 00:00 0\n".into(), There::Reserved),
        ("0-1000 rw-p 00000000 00:00 0\n3000-4000 rw-p 00000000 00:00 0\n".into(), There::Nothing),
    ] {
        assert_eq!(os::in_maps(&maps, 0x1000, 0x2000), Ok(there), "{maps}");
    }
    for maps in [line("rw-p", ""), line("---s", ""), line("---p", "/usr/lib/a.so")] {
        assert!(matches!(os::in_maps(&maps, 0x1000, 0x2000), Ok(There::Taken(_))), "{maps}");
    }
    assert!(os::in_maps("nonsense", 0x1000, 0x2000).is_err());
}
