//! Runs a translated module on the CPU, one lane alone, and hands everything it does to the outside to a [`World`].
//!
//! Control flow and memory follow `crates/vesuvite-shader/src/v2/emit_spirv/memory/tests/spv_eval.rs`, the arithmetic
//! `crates/vesuvite-shader/tests/support/spv_eval.rs`, the inputs `tables/cpucheck.py` of the parity work.
//!
//! What it cannot see: anything between lanes (a value read from another lane is the lane's own, a derivative is 0,
//! shared memory another lane would have filled is 0), float contraction, the driver, and values SPIR-V leaves
//! undefined, which are picked once here (a shift past the width takes the low bits, a division by 0 gives ones,
//! a conversion saturates, an unwritten variable reads 0).
pub mod arith;
pub mod eval;
mod float;
mod group;
mod image;
pub mod made_up;
mod memory;
pub mod module;
pub mod sweep;
pub mod value;
pub mod world;

pub use eval::{Outcome, Steps, run};
pub use module::{Module, NotFollowed, parse};
pub use world::{Access, Atomic, Image, Input, Place, View, World};

#[cfg(test)]
mod arith_tests;
#[cfg(test)]
mod eval_tests;
#[cfg(test)]
mod fixture;
#[cfg(test)]
mod outside_tests;
