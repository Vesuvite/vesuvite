//! A title list's calls as packets. A list method copies what its arguments point to into the list's [`Stream`]; whoever runs the list later reads the packets back in order ([`stream::Taken`]).
//!
//! A packet carries what must be known at the call. What must be *done* at the call (tallies, the taking of a thread's notes, `sfence`) stays in the method.

pub(crate) mod check;
pub(crate) mod kinds;
mod names;
pub(crate) mod stream;

pub(crate) use kinds::{Kind, Packet, given};
pub(crate) use stream::{Packets, Stream, Taken};

#[cfg(test)]
mod tests;
