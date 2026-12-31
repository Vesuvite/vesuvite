//! The stop file, shown on llvmpipe: there before a case it ends it before anything, and one that appears ends it at its next submission.

use std::path::Path;

use super::card_case::{STOP_FILE, STOPPED_EXIT};
use super::*;

/// Planted (`stop`, llvmpipe alone, as every planted fault): the file appears once the card has read a page.
pub(super) fn planted_after(read: usize) {
    if read == 1 && planted().as_deref() == Some("stop") {
        std::fs::write(std::env::var_os(STOP_FILE).expect("a stop file is named"), "planted").expect("written");
    }
}

/// One rehearsed case with `stop` as its stop file; its status and what it said.
fn case(stop: &Path, fault: Option<&str>) -> (Option<i32>, String) {
    let mut child = card_case::child("50");
    child
        .args(["--exact", "shared_ram::case_in_a_process_of_its_own", "--nocapture", "--test-threads=1"])
        .env(CASE, "cpu_to_card")
        .env(REHEARSAL, "1")
        .env("VSV_TEST_ISOLATED", "1")
        .env("VSV_PLACED_MAPS", "off")
        .env(STOP_FILE, stop)
        .env_remove(FAULT)
        .envs(fault.map(|fault| (FAULT, fault)));
    let out = child.output().expect("the case's process");
    (out.status.code(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

#[test]
fn a_stop_file_ends_a_case_before_its_next_submission_with_its_own_code() {
    if !device_gate::llvmpipe_alone() {
        return device_gate::nothing_to_check("the stop file is shown on llvmpipe alone");
    }
    let stop = std::env::temp_dir().join(format!("vesuvite-stop-{}", std::process::id()));
    let _ = std::fs::remove_file(&stop);

    let (code, said) = case(&stop, None);
    assert_eq!(code, Some(0), "no file, the case runs: {said}");
    assert!(said.contains("case done") && !said.contains("STOPPED by"), "{said}");

    std::fs::write(&stop, "there").expect("written");
    let (code, said) = case(&stop, None);
    assert_eq!(code, Some(STOPPED_EXIT), "{said}");
    assert!(said.contains("nothing is under way") && !said.contains("IMPORTED") && !said.contains("case done"), "nothing of the case ran: {said}");

    std::fs::remove_file(&stop).expect("removed");
    let (code, said) = case(&stop, Some("stop"));
    assert_eq!(code, Some(STOPPED_EXIT), "{said}");
    assert!(said.contains("IMPORTED") && said.contains("STOPPED by") && said.contains("nothing is under way"), "it ran until the file appeared: {said}");
    assert!(!said.contains("case done") && !said.contains("panicked"), "{said}");
    std::fs::remove_file(&stop).expect("removed");
}
