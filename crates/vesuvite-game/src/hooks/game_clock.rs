/// The least step of the title's game clock (`apps/vesuvite` `hooks/game_clock.rs`).
///
/// The clock advances by the real time since the last frame, held between a least step and 1/15 s. The least step (f32 seconds,
/// title+0x684_9844) is 1 / `target_fps`, stored at every apply of the settings; `target_fps` (title+0x224_1FD0) answers the
/// frame-rate cap, else refresh / sync interval, else 30. A frame shorter than the least step still advances the clock by all of it,
/// so without a cap the game runs up to twice as fast at 60 frames a second. With 1000 as the answer the least step is 1 ms.
/// It has two callers, both the clock's: the timers' start (title+0x224_118B) and that apply (title+0x224_35D9).
///
/// The site and its replacement are PengVIn's (GPL-3.0, `crates/pengvin-game/src/frame_rate.rs`, `Kind::SimRate`).
#[derive(Debug, Clone, Copy)]
pub struct GameClock {
    /// Offset in the image of `cmp dword [rax+210h], 0` in `target_fps`, up to the conversion of the cap to a float.
    pub rva: usize,
    pub bytes: [u8; 25],
}

impl GameClock {
    /// The frames a second the clock is told.
    pub const RATE: u32 = 1000;

    /// `mov eax, 1000; jmp` to the `vcvtsi2ss xmm0, xmm0, rax` that ends the site; the bytes jumped over stay.
    pub fn patched(&self) -> [u8; 25] {
        let mut new = self.bytes;
        new[0] = 0xB8;
        new[1..5].copy_from_slice(&Self::RATE.to_le_bytes());
        new[5..7].copy_from_slice(&[0xEB, 0x0D]);
        new
    }
}
