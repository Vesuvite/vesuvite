//! What a streamed texture lost on its way to the card, or a slot on its way to its texture, counted in every build.
//!
//! Each [`Loss`] is a counter of the fault registry (`gpu.texture.*`): the periodic `faults:` line carries its total whenever one moved, the summary at the end lists them all, and the first [`SAID`] of each kind (then one at each doubling, so a loading screen cannot use them all up) are said with the texture's name and the reason.

use vesuvite_core::faults::{FaultCounter, FaultKind};

/// The lines said per kind; past them one at each total that doubles.
pub(crate) const SAID: u64 = 8;

macro_rules! losses {
    ($($(#[$doc:meta])* $name:ident: $kind:ident, $tag:literal, $what:literal;)*) => {
        /// How a texture or a slot lost what it was to show.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum Loss {
            $($(#[$doc])* $name,)*
        }

        impl Loss {
            pub(crate) const ALL: &'static [Loss] = &[$(Loss::$name),*];
        }

        const ABOUT: [&str; Loss::ALL.len()] = [$($what),*];

        static COUNTERS: [FaultCounter; Loss::ALL.len()] =
            [$(FaultCounter::new(FaultKind::$kind, "gpu.texture", $tag).what($what)),*];
    };
}

losses! {
    ImageNotMade: Fault, "image_not_made", "a texture's image the card refused; it is never asked for again";
    UploadSkipped: Fault, "upload_skipped", "an upload or card copy whose image does not exist";
    WorkRetried: Fault, "work_retried", "handle work (uploads, copies, exchanges) a drain could not send, put back for the next one";
    ShownUnfilled: Fault, "shown_unfilled", "a handle's texture shown with nothing ever copied into it";
    NoUploadMemory: Fault, "no_upload_memory", "levels dropped because no upload memory was to be had";
    NotDetiled: Fault, "not_detiled", "levels dropped because they could not be detiled";
    PiecesMissing: Fault, "pieces_missing", "a handle's texture shown with levels that no read or copy brought";
    GivenUp: Fault, "given_up", "a texture whose copy is never sent: refused again and again, or no bytes to send; what names it is null";
    ChangeLost: Fault, "change_lost", "a handle's new level set given up because its texture cannot be described";
    NoLayout: Fault, "no_layout", "a placed view with no known console layout";
    NotDescribed: Fault, "not_described", "a placed view whose host texture or footprints cannot be described";
    ReadFailed: Fault, "read_failed", "a placed texture's bytes that could not be read";
    EventLost: Fault, "event_lost", "a title event whose bytes never reached the texture it fills";
    BoundNull: Fault, "bound_null", "a slot a drawn material names that is null though its texture is on the card";
    BoundUnplaced: Count, "bound_unplaced", "slots a drawn material names whose record still names no memory hundreds of frames later: the title gave the texture no levels, or its view was never written again";
    BoundUntold: Count, "bound_null_untold", "null slots of bound materials that at a second look still nothing explains: the record or its view is gone, it is no texture's, or the registry has no such texture";
    BoundObjectNoImage: Count, "bound_null_object_no_image", "null slots of bound materials whose view is of a texture object, or of one made for placed views, that has no image at a second look either";
    BoundObjectNull: Count, "bound_null_object_has_image", "null slots of bound materials whose view is of a texture object, or of one made for placed views, that has an image at a second look too: the slot should show it";
    BoundNullSettled: Count, "bound_null_settled", "null slots of bound materials that one look left unexplained or on a texture object, and the next no more";
    ReadReleased: Count, "read_released", "a placed texture's bytes the title released while they were read";
    PagesMissing: Count, "pages_missing", "a placed texture read with pages not there, shown as zeros";
    SourceZero: Count, "source_zero", "uploads whose bytes from the title are all zero";
}

/// Counts `n` of `loss`, and says the first few with what `what` tells of them.
#[cold]
pub(crate) fn lost_n(loss: Loss, n: u64, what: impl FnOnce() -> String) {
    if n == 0 {
        return;
    }
    let counter = &COUNTERS[loss as usize];
    let nth = counter.add(n);
    let before = nth - n;
    if before >= SAID && nth.ilog2() == before.ilog2() {
        return;
    }
    let (name, about, what) = (counter.name(), ABOUT[loss as usize], what());
    if counter.kind().expects_zero() {
        tracing::warn!("texture loss {name} ({nth}): {what} [{about}; said {SAID} times, then at each doubling; the total is gpu.texture.{name} in the faults line]");
    } else {
        tracing::info!("texture loss {name} ({nth}): {what} [{about}; said {SAID} times, then at each doubling; the total is gpu.texture.{name} in the faults line]");
    }
}

/// One of `loss` ([`lost_n`]).
#[cold]
pub(crate) fn lost(loss: Loss, what: impl FnOnce() -> String) {
    lost_n(loss, 1, what);
}

/// The total of `loss` since the start.
pub(crate) fn total(loss: Loss) -> u64 {
    COUNTERS[loss as usize].get()
}

/// A texture's size, levels and format, for a line.
pub(crate) fn brief(desc: &[u32; 14]) -> String {
    let (slices, mips) = (desc[7] & 0xFFFF, desc[7] >> 16);
    format!("{}x{}x{slices} levels {mips} format {}", desc[4], desc[6], desc[8])
}

/// Whether every byte is 0: ends at the first that is not, so it costs nothing on a texture that holds something.
pub(crate) fn all_zero(bytes: &[u8]) -> bool {
    let (head, words, tail) = bytemuck_u64(bytes);
    head.iter().all(|&b| b == 0) && words.iter().all(|&w| w == 0) && tail.iter().all(|&b| b == 0)
}

fn bytemuck_u64(bytes: &[u8]) -> (&[u8], &[u64], &[u8]) {
    // SAFETY: every bit pattern is a u64, and `align_to` gives an aligned middle.
    unsafe { bytes.align_to::<u64>() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_loss_is_counted_in_every_build_and_named_only_at_first() {
        let before = total(Loss::EventLost);
        let mut named = 0;
        for _ in 0..1000 {
            lost(Loss::EventLost, || {
                named += 1;
                "a test".into()
            });
        }
        assert_eq!(total(Loss::EventLost) - before, 1000);
        assert!((1..=SAID + 10).contains(&named), "the first few, then one a doubling: {named}");
        lost_n(Loss::EventLost, 0, || panic!("nothing was lost"));
        assert!(vesuvite_core::faults::snapshot_nonzero().iter().any(|r| r.subsystem == "gpu.texture" && r.name == "event_lost"));
    }

    #[test]
    fn every_loss_has_its_own_counter() {
        let names: std::collections::BTreeSet<_> = COUNTERS.iter().map(FaultCounter::name).collect();
        assert_eq!(names.len(), Loss::ALL.len());
        assert_eq!(COUNTERS[Loss::BoundNull as usize].name(), "bound_null");
    }

    #[test]
    fn all_zero_finds_one_byte_anywhere() {
        assert!(all_zero(&[]));
        for len in [1, 7, 8, 9, 4096, 4099] {
            let mut b = vec![0u8; len];
            assert!(all_zero(&b), "{len}");
            for at in [0, len / 2, len - 1] {
                b[at] = 1;
                assert!(!all_zero(&b), "{len} at {at}");
                b[at] = 0;
            }
        }
    }
}
