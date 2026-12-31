/// Two mistakes of the title at the quality "ultra" (3) of global
/// illumination, which no console offers (`apps/vesuvite`
/// `hooks/title_faults.rs` `ultra_light`). Both come from its table of
/// four rows of 0x100 bytes, one for each quality (title+0x6B4_D760).
#[derive(Debug, Clone, Copy)]
pub struct UltraLight {
    /// Offset in the image of `mov r15d, [limit]` in the function that makes
    /// the light probes' targets (title+0x1EE_7BC0, run by each frame reset).
    /// It takes the smaller of the limit and the row's distance between probes
    /// (+0: 32, 32, 32, 8 pixels) and at its end (title+0x1EE_A8C7) stores the
    /// result in the limit's own cell. After "ultra" the limit is 8 for good:
    /// at any other quality the title then believes in a finer grid (it
    /// compares the two distances, title+0x53C_8F10) and makes sixteen times as
    /// many probes. The load becomes [`Self::LIMIT_CONST`]; the
    /// cell stays the result for its readers.
    pub limit_load: usize,
    pub limit_load_bytes: [u8; 7],
    /// Offset in the image of the limit's cell, [`Self::LIMIT`] in the image.
    pub limit: usize,
    /// Offsets in the image of three pairs of floats of the row for "ultra"
    /// (+0x80, +0x90, +0xA0), for the rays of opaque, see-through and water
    /// surfaces. A pair is where a ramp over the angle between view and
    /// reflected ray begins and ends (0 to 1). The title makes the ramp's
    /// factor 1 / (end - begin) from it (title+0x358_EB9D, each frame) and
    /// `CS_RayBudgeting_Cull` takes `clamp(ramp) * 3` as the most rays a
    /// surface gets: 3 is one for each pixel, 0 one for four. The
    /// row for "ultra" has 1 and 1: the factor is infinite, the ramp NaN, the
    /// clamp 0, so "ultra" casts the fewest rays of all. Four other pairs
    /// are checked for this case in the same function, these three are not
    /// (and the check's own answer, 1 and 2, would give 0 as well).
    pub ramps: [usize; 3],
}

impl UltraLight {
    /// The limit as the image has it, in pixels.
    pub const LIMIT: u32 = 32;
    /// `mov r15d, 32; nop`.
    pub const LIMIT_CONST: [u8; 7] = [0x41, 0xBF, Self::LIMIT as u8, 0x00, 0x00, 0x00, 0x90];
    /// A pair as the row for "ultra" has it: 1 and 1.
    pub const RAMP: [u8; 8] = pair(1.0, 1.0);
    /// The pair of the title's own row for "high": 0 and 0.25.
    pub const RAMP_HIGH: [u8; 8] = pair(0.0, 0.25);
}

const fn pair(begin: f32, end: f32) -> [u8; 8] {
    let (b, e) = (begin.to_le_bytes(), end.to_le_bytes());
    [b[0], b[1], b[2], b[3], e[0], e[1], e[2], e[3]]
}
