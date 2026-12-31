//! What the card's bytes of a range say beside the CPU's.

/// The classes of the report. All but [`Class::Same`] are named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum Class {
    /// As the CPU saw them at the bind.
    Same,
    /// The title wrote them after the bind, and the card had the newer ones: right, if the console's card would too.
    TitleWrote,
    /// The right bytes came only after the draw.
    Late,
    /// An entry of a table in memory is another record than the bind read there.
    RecordRewritten,
    /// The title memory has another copy by now than the one the record names.
    CopyReplaced,
    /// A list was declared to write them, so the CPU cannot say.
    CardsOwn,
    /// The CPU had no bytes to compare with.
    NoCpuBytes,
    /// Neither the bytes of the bind nor today's, at both looks.
    Never,
    /// As the last, with no room for a second look.
    NotLookedAgain,
    /// A slot shows another buffer, or other bytes of it, than its record says.
    WrongDescriptor,
    /// A push word is not what the record it comes from says.
    PushDiffers,
    /// A slot word says another start inside the descriptor than its view's address has.
    WrongStart,
}

impl Class {
    pub(super) const ALL: [Self; 12] = [
        Self::Same,
        Self::TitleWrote,
        Self::Late,
        Self::RecordRewritten,
        Self::CopyReplaced,
        Self::CardsOwn,
        Self::NoCpuBytes,
        Self::Never,
        Self::NotLookedAgain,
        Self::WrongDescriptor,
        Self::PushDiffers,
        Self::WrongStart,
    ];

    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Same => "same",
            Self::TitleWrote => "title_wrote_after_bind",
            Self::Late => "upload_late",
            Self::RecordRewritten => "record_rewritten",
            Self::CopyReplaced => "copy_replaced",
            Self::CardsOwn => "cards_own",
            Self::NoCpuBytes => "no_cpu_bytes",
            Self::Never => "never_equal",
            Self::NotLookedAgain => "not_looked_again",
            Self::WrongDescriptor => "wrong_descriptor",
            Self::PushDiffers => "push_differs",
            Self::WrongStart => "wrong_start",
        }
    }
}

/// One range once its list has left the card.
pub(super) struct Look<'a> {
    /// It is an entry of a table in memory.
    pub(super) table: bool,
    pub(super) card: &'a [u8],
    /// The CPU's bytes at the bind, and now.
    pub(super) bind: Option<&'a [u8]>,
    pub(super) now: Option<&'a [u8]>,
    pub(super) cards_own: bool,
    pub(super) replaced: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Judged {
    Is(Class),
    /// The card had older bytes, or wrong ones: a later look at the same place tells.
    Again,
}

pub(super) fn first(look: &Look<'_>) -> Judged {
    let &Look { table, card, bind, now, cards_own, replaced } = look;
    Judged::Is(match bind {
        Some(bind) if bind == card => Class::Same,
        Some(_) if table => Class::RecordRewritten,
        _ if replaced => Class::CopyReplaced,
        _ if cards_own => Class::CardsOwn,
        None => Class::NoCpuBytes,
        Some(_) if now == Some(card) => Class::TitleWrote,
        Some(_) => return Judged::Again,
    })
}

/// `card`: the same place as a later list found it.
pub(super) fn second(card: &[u8], bind: Option<&[u8]>, now: Option<&[u8]>) -> Class {
    if bind == Some(card) || now == Some(card) { Class::Late } else { Class::Never }
}

/// The first 4 bytes that differ: which of the words, and both values.
pub(super) fn first_difference(card: &[u8], cpu: &[u8]) -> Option<(usize, u32, u32)> {
    let words = |bytes: &[u8]| -> Vec<u32> { bytes.chunks(4).map(|b| b.iter().rev().fold(0, |word, &byte| word << 8 | u32::from(byte))).collect() };
    let (card, cpu) = (words(card), words(cpu));
    (0..card.len().min(cpu.len())).find(|&n| card[n] != cpu[n]).map(|n| (n, card[n], cpu[n]))
}
