//! A test whose environment differs runs in a child process and says there whether it ran.

use super::*;

const SET0_CHILD_ENV: &str = "VSV_VK_SET0_CHILD";
const SET0_CHILD_MARKER: &str = "SET0_CHILD_RESULT=";
const SET0_CHILD_SKIP: &str = "skip: ";

#[must_use]
#[derive(Debug, PartialEq, Eq)]
pub(super) enum ChildOutcome {
    Ran,
    Skipped(String),
}

impl ChildOutcome {
    /// Whether the child ran its body; one that could not goes through `skip` with its reason.
    #[track_caller]
    pub(super) fn ran(self) -> bool {
        match self {
            Self::Ran => true,
            Self::Skipped(why) => {
                device_gate::skip(why);
                false
            }
        }
    }
}

// Env-dependent set0 cases run in a child process so no test mutates this process's environment.
pub(super) fn run_set0_child(child: &str, envs: &[(&str, &str)], removes: &[&str]) -> ChildOutcome {
    let mut cmd = std::process::Command::new(std::env::current_exe().expect("current_exe"));
    cmd.args(["--exact", child, "--ignored", "--nocapture", "--test-threads=1"])
        .env(SET0_CHILD_ENV, child);
    for key in removes {
        cmd.env_remove(key);
    }
    let out = cmd.envs(envs.iter().copied()).output().expect("spawn set0 child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "set0 child {child} {envs:?} failed ({}):\nstdout:\n{stdout}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.lines().any(|l| l.trim() == "running 1 test"),
        "set0 child filter {child} did not select exactly one test:\n{stdout}"
    );
    for line in String::from_utf8_lossy(&out.stderr).lines().filter(|l| l.starts_with("SKIPPED ")) {
        eprintln!("{line}");
    }
    let tag = stdout.lines().find_map(|l| l.split_once(SET0_CHILD_MARKER).map(|(_, tag)| tag.trim()));
    match tag.and_then(|t| t.strip_prefix(SET0_CHILD_SKIP)) {
        Some(why) => ChildOutcome::Skipped(why.to_owned()),
        None if tag == Some("ran") => ChildOutcome::Ran,
        None => panic!("set0 child {child} reported {tag:?}:\n{stdout}"),
    }
}

pub(super) fn set0_child_active(child: &str) -> bool {
    std::env::var(SET0_CHILD_ENV).as_deref() == Ok(child)
}

pub(super) fn set0_child_done(outcome: ChildOutcome) {
    match outcome {
        ChildOutcome::Ran => println!("{SET0_CHILD_MARKER}ran"),
        ChildOutcome::Skipped(why) => println!("{SET0_CHILD_MARKER}{SET0_CHILD_SKIP}{why}"),
    }
}
