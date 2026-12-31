//! What is wrong with one slot that names a texture, worked out from what its record, our books and the card say.

/// What a slot shows in the final set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Shows {
    /// The run has none.
    NoRecords,
    Null,
    /// The texture its record names.
    Named,
    /// Another one.
    Other,
}

/// What is known of a slot's texture.
#[derive(Clone, Copy, Debug)]
pub(super) struct Facts {
    pub(super) shows: Shows,
    /// The registry has a texture for the record.
    pub(super) known: bool,
    /// Its image: refused by the card (`Some(false)`), made, or not asked for yet.
    pub(super) made: Option<bool>,
    /// A drain sent its first copy.
    pub(super) sent: bool,
    /// Everything the title gave for it was zero; none: nothing came.
    pub(super) source_zero: Option<bool>,
    /// Bits by level, from the card: read as zeros, and read at all.
    pub(super) card: Option<(u32, u32)>,
    /// Bit of the smallest level.
    pub(super) smallest: u32,
    /// The smallest level's bytes against what the title gave: the same or not, and whether the title's were zero.
    pub(super) compared: Option<(bool, bool)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Verdict {
    /// The texture is on the card, and the slot does not show it.
    SlotNull,
    SlotOther,
    /// The card has nothing of it: no change of the handle was ever complete.
    NoTexture,
    ImageRefused,
    NotSent,
    /// Sent, and zeros on the card where the title's bytes were not.
    ZeroOnCard,
    DiffersOnCard,
    /// Zeros, as the title gave them.
    ZeroFromTitle,
    /// The smallest level is right, a larger one reads as zeros.
    ZeroLevels,
    NamesNothing,
    NotRead,
    Ok,
}

impl Verdict {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Verdict::SlotNull => "slot_null",
            Verdict::SlotOther => "slot_other",
            Verdict::NoTexture => "no_texture",
            Verdict::ImageRefused => "image_refused",
            Verdict::NotSent => "not_sent",
            Verdict::ZeroOnCard => "zero_on_card",
            Verdict::DiffersOnCard => "differs_on_card",
            Verdict::ZeroFromTitle => "zero_from_title",
            Verdict::ZeroLevels => "zero_levels",
            Verdict::NamesNothing => "names_nothing",
            Verdict::NotRead => "not_read",
            Verdict::Ok => "ok",
        }
    }

    /// Whether a material that reads the slot draws something the title did not mean.
    pub(super) const fn wrong(self) -> bool {
        !matches!(self, Verdict::Ok | Verdict::ZeroFromTitle | Verdict::NotRead)
    }
}

pub(super) fn verdict(f: &Facts) -> Verdict {
    if !f.known {
        return Verdict::NoTexture;
    }
    if f.made == Some(false) {
        return Verdict::ImageRefused;
    }
    if !f.sent {
        return Verdict::NotSent;
    }
    match f.shows {
        Shows::NoRecords | Shows::Null => return Verdict::SlotNull,
        Shows::Other => return Verdict::SlotOther,
        Shows::Named => {}
    }
    let Some((zero, read)) = f.card else { return Verdict::NotRead };
    if read & f.smallest == 0 {
        return Verdict::NotRead;
    }
    let smallest_zero = zero & f.smallest != 0;
    match f.compared {
        Some((_, true)) if smallest_zero => return Verdict::ZeroFromTitle,
        Some((false, _)) => return if smallest_zero { Verdict::ZeroOnCard } else { Verdict::DiffersOnCard },
        Some((true, _)) => {}
        None if smallest_zero => {
            return if f.source_zero == Some(true) { Verdict::ZeroFromTitle } else { Verdict::ZeroOnCard };
        }
        None => {}
    }
    if zero != 0 { Verdict::ZeroLevels } else { Verdict::Ok }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: Facts = Facts {
        shows: Shows::Named,
        known: true,
        made: Some(true),
        sent: true,
        source_zero: Some(false),
        card: Some((0, 0b111)),
        smallest: 0b100,
        compared: Some((true, false)),
    };

    #[test]
    fn a_good_an_empty_and_a_zero_filled_texture_are_told_apart() {
        assert_eq!(verdict(&GOOD), Verdict::Ok);
        let empty = Facts { card: Some((0b111, 0b111)), compared: None, source_zero: None, ..GOOD };
        assert_eq!(verdict(&empty), Verdict::ZeroOnCard, "never filled");
        let lost = Facts { card: Some((0b111, 0b111)), compared: Some((false, false)), ..GOOD };
        assert_eq!(verdict(&lost), Verdict::ZeroOnCard, "the title gave bytes, the card has none");
        let zeros = Facts { card: Some((0b111, 0b111)), compared: Some((true, true)), source_zero: Some(true), ..GOOD };
        assert_eq!(verdict(&zeros), Verdict::ZeroFromTitle, "the title gave zeros");
        assert_eq!(verdict(&Facts { compared: None, ..zeros }), Verdict::ZeroFromTitle);
        assert_eq!(verdict(&Facts { compared: Some((false, false)), ..GOOD }), Verdict::DiffersOnCard);
        assert_eq!(verdict(&Facts { card: Some((0b001, 0b111)), ..GOOD }), Verdict::ZeroLevels);
    }

    #[test]
    fn a_slot_is_judged_before_the_bytes_of_its_texture() {
        for shows in [Shows::Null, Shows::NoRecords] {
            assert_eq!(verdict(&Facts { shows, ..GOOD }), Verdict::SlotNull);
        }
        assert_eq!(verdict(&Facts { shows: Shows::Other, ..GOOD }), Verdict::SlotOther);
        assert_eq!(verdict(&Facts { known: false, shows: Shows::Null, ..GOOD }), Verdict::NoTexture);
        assert_eq!(verdict(&Facts { made: Some(false), shows: Shows::Null, ..GOOD }), Verdict::ImageRefused);
        assert_eq!(verdict(&Facts { sent: false, shows: Shows::Null, ..GOOD }), Verdict::NotSent);
        assert_eq!(verdict(&Facts { card: None, ..GOOD }), Verdict::NotRead);
        assert_eq!(verdict(&Facts { card: Some((0, 0b011)), ..GOOD }), Verdict::NotRead, "the smallest level was not read");
    }

    #[test]
    fn only_what_draws_wrong_is_called_wrong() {
        let wrong = [Verdict::SlotNull, Verdict::SlotOther, Verdict::NoTexture, Verdict::ImageRefused, Verdict::NotSent, Verdict::ZeroOnCard, Verdict::DiffersOnCard, Verdict::ZeroLevels, Verdict::NamesNothing];
        assert!(wrong.iter().all(|v| v.wrong()));
        assert!([Verdict::Ok, Verdict::ZeroFromTitle, Verdict::NotRead].iter().all(|v| !v.wrong()));
    }
}
