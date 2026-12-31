//! Hooks in the title's own code, placed before it runs: the table for
//! the build is `vesuvite_game::hooks`, the detours are the loader's, and
//! what a hook learns goes to the graphics side.

mod boot_order;
mod budgets;
mod commits;
mod display;
mod frame;
mod game_clock;
mod heaps;
pub(crate) mod manifest;
mod pager;
#[cfg(test)]
mod tests;
mod title_faults;

pub use boot_order::*;
pub use budgets::live_budgets;
pub use commits::commit_hooks;
pub use display::*;
pub use frame::*;
pub use game_clock::*;
pub use heaps::*;
pub use pager::*;
pub use title_faults::*;
