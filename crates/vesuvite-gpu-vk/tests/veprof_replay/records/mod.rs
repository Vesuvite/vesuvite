//! A captured case under the records interface, from captures made under the lists.

pub mod captured;
pub mod ground;
pub mod judge;
pub mod own;
pub mod plan;
pub mod recorded;
pub mod requirements;
pub mod starts;
pub mod switches;
pub mod translate;

#[cfg(test)]
mod addresses_tests;
#[cfg(test)]
pub mod fixture;
#[cfg(test)]
pub mod hand_made;
#[cfg(test)]
mod memory_tests;
