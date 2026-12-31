//! What an entry of a table shows, and what the title's call finds that a bind would resolve it to.

use vesuvite_gpu_abi::ImageId;

use super::told::Skipped;
use crate::shadow::Shadow;

/// What an entry of a table resolves to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Backing {
    Image(ImageId),
    /// Title memory in the copy with the number `copy`, from `offset` on; `len` is 0 for constants and for views by address alone, whose record or packet says it.
    Buffer { copy: u64, offset: u64, len: u64 },
    /// Constants copied into a buffer of their own, as their address or size is off the card's grid or no copy has them.
    Copied,
    /// Constants that the card itself copies ahead of the draw, as the CPU may not have their bytes.
    CopiedOnCard,
    /// Of a record: title memory that the card reads at this address, where the title has it; or an address at which no copy of today's has the record's memory.
    Card(u64),
    /// The ray structure with this number, as a slot shows it.
    Structure(u64),
    /// A null view, and why.
    Null(&'static str),
}

impl Backing {
    pub(crate) fn buffer(shadow: &Shadow, address: u64, len: u64) -> Self {
        Self::Buffer { copy: shadow.id(), offset: address.wrapping_sub(shadow.span().0), len }
    }

    pub(super) fn same(self, other: Self) -> bool {
        matches!((self, other), (Self::Null(_), Self::Null(_))) || self == other
    }

    pub(super) fn is_null(self) -> bool {
        matches!(self, Self::Null(_))
    }

    pub(super) fn said(self) -> String {
        match self {
            Self::Image(image) => format!("{image:?}"),
            Self::Buffer { copy, offset, len: 0 } => format!("copy {copy} at {offset:#x}"),
            Self::Buffer { copy, offset, len } => format!("{len:#x} bytes of copy {copy} at {offset:#x}"),
            Self::Copied => "constants copied into a buffer of their own".into(),
            Self::CopiedOnCard => "constants copied by the card ahead of the draw".into(),
            Self::Card(card) => format!("card address {card:#x}"),
            Self::Structure(number) => format!("ray structure {number:#x}"),
            Self::Null(why) => format!("null ({why})"),
        }
    }
}

/// What the call finds that a bind would resolve an entry to.
pub(crate) enum Would {
    Is(Backing),
    /// Something, with no number yet, by the reason given: only a null is another answer.
    Something(Skipped),
    Not(Skipped),
}
