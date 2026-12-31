//! Bytes the CPU wrote to memory only the card has (`crate::areas`), sent there in the submissions' order.

use super::uploads::{OWNED_SENDS, OWNED_WAITING};
use super::*;

/// The submission that took `send` never ran. True if its bytes go with the next one: those of [`send_to_fixed`], which the title's memory has still.
pub(crate) fn never_ran(send: &OwnedSend) -> bool {
    send.range.as_deref().is_some_and(|range| crate::areas::send_again(send.copy.start + send.dst_offset, send.len, range))
}

/// Sends the `len` title bytes at `at`, inside the memory of `shadow` ([`Shadow::fixed`]) and readable, ahead of the next submission's lists; `range` is held until the send is done. False if no upload memory could be made: nothing is sent.
pub(crate) fn send_to_fixed(shadow: &Arc<Shadow>, at: u64, len: u64, range: Arc<dyn std::any::Any + Send + Sync>) -> bool {
    debug_assert!(shadow.offset_in(at).is_some() && shadow.left(at) >= len);
    let mut made: Option<crate::staging::Made> = None;
    loop {
        let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
        let want = match sends.staging.cut_from(len, &mut made) {
            Ok(piece) => {
                // SAFETY: the upload memory's mapping holds `len` bytes at least, and the caller's are readable.
                unsafe { std::ptr::copy_nonoverlapping(at as *const u8, piece.data, len as usize) };
                let crate::staging::Piece { buffer: upload, offset, arena, .. } = piece;
                sends.sends.push(OwnedSend { copy: shadow.clone(), upload, offset, dst_offset: at - shadow.start, len, arena, range: Some(range) });
                OWNED_WAITING.store(true, Ordering::Release);
                drop(sends);
                drop(made);
                return true;
            }
            Err(want) => want,
        };
        drop(sends);
        drop(made.take());
        match want.make() {
            Some(m) => made = Some(m),
            None => return false,
        }
    }
}
