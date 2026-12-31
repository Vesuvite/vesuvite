use super::*;

/// The title's allocator of places in its lists of skinned geometry, and
/// the race in the function that makes a slot's places as large as they
/// must be (`apps/vesuvite` `hooks/title_faults.rs` `geometry_ranges`).
///
/// An entity that is drawn from geometry computed on the card (the code
/// beside it names `standard_vehicle_2lyr_compute`) has a slot, a record of
/// 48 bytes: +0 and +2 the numbers of its two nodes, +0xC and +0xE their
/// sizes as set, +0x16 and +0x14 the first and the second count of places in a bit
/// map, +0x10 where they begin. A node is
/// 20 bytes: +0 and +2 its neighbours by address, +4 and +6 its neighbours in
/// the free list, +8 its place, +0xC its size; the numbers are 16 bits wide,
/// 0xFFFF is none.
///
/// [`Self::grow`] compares both sizes with what is needed and calls a
/// function that frees and one that allocates. Each takes [`Self::lock`] for
/// itself; the comparison, and the time between the two, have no lock. When two
/// threads grow one slot, both free it and then both allocate it: the second
/// writes over a node that is in use. Its old neighbours still name it, its
/// place is never given back, and a later free follows what is left of the
/// links; one of them, sign extended from 0xFFFF, is used as an index in
/// title+0x262_68F0. All four helpers have no caller but [`Self::grow`].
///
/// The lock is taken around the whole function instead. It counts its owner's
/// calls, so the helpers take it again; nothing they call takes another lock,
/// and the function's one caller (title+0x82_CD41) holds none that the helpers
/// were not already called under, so no new order of locks arises. The one
/// place that takes two (title+0xAD_4FE0) takes this one last.
#[derive(Debug, Clone, Copy)]
pub struct GeometryRanges {
    /// `(entity, size, holder) -> list entry or 0`: `entity+0x54` and
    /// `holder+4` are the slot's number (the caller passes `entity+0x50` as
    /// the holder), `size` what the first node must hold, the signed bytes
    /// `entity+0x15B`, `+0x15C` and `+0x15D` the two counts and the second
    /// node's size.
    pub grow: Function,
    /// The title's lock functions, `(lock)`: their first bytes are compared
    /// before they are called.
    pub acquire: Function,
    pub release: Function,
    /// Offsets in the image of the lock object and of the pointers to the
    /// slots and to the nodes.
    pub lock: usize,
    pub slots: usize,
    pub nodes: usize,
    /// In the test whether a neighbour is a free node (title+0xAD_52D0): the
    /// comparison with the head of the free list and the `je` to "no". The
    /// free nodes are those from the first free one up to the head; the end of
    /// the list is the number after it. The test refuses the two
    /// ends and lets every number above them through, 0xFFFF as well, and the
    /// free then joins with node 65,535, 1.3 MB past the array's start. With
    /// `jbe` every number from the head on is refused.
    ///
    /// Only lists that are broken already bring 0xFFFF here, so nothing does
    /// while the lock holds. If it comes, the refusal makes it louder, not
    /// harmless: the free then puts the node into the free list, or joins it
    /// with its other neighbour, and both write to the refused neighbour as if
    /// there were one. They sign extend 0xFFFF, so the write goes to
    /// nodes + 0x13_FFFF_FFEC (80 GiB on), most likely a page fault:
    /// title+0xAD_5212 and 0xAD_5222 (put in), 0xAD_533C and 0xAD_5390
    /// (joined with the one before or after). A crash at one of these
    /// addresses says that the lists were broken before it.
    pub free_test: usize,
    pub free_test_bytes: [u8; 9],
}

impl GeometryRanges {
    /// [`Self::free_test_bytes`] with `jbe` in place of `je`.
    pub const fn free_test_patched(&self) -> [u8; 9] {
        let mut code = self.free_test_bytes;
        code[7] = 0x76;
        code
    }
}
