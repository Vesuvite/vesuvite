//! Shared plumbing for every vesuvite crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.

pub mod config;
pub mod dlss_files;
pub mod faults;
pub mod i18n;
pub mod log_queue;
pub mod logging;
pub mod old_name;
pub mod pad;
pub mod policy;
pub mod redact;
pub mod switch;
pub mod thread_counts;
#[cfg(target_arch = "x86_64")]
pub mod wc;

pub use config::Config;
pub use faults::{FaultCounter, FaultEntry, FaultKind, should_warn_pow2};
pub use policy::{PolicyError, ensure_outside_repo};

/// What a process of ours ends with whose start was refused, with one sentence for the player as its last plain line on stderr: `EX_CONFIG` of `sysexits.h`, which nothing else here ends with. The launcher goes by it.
pub const EXIT_START_REFUSED: u8 = 78;

/// Native ultrawide output selected and verified by the runner before GPU startup.
pub static NATIVE_OUTPUT: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
