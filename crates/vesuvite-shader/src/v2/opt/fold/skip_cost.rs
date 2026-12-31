//! Which of the console's skip branches are worth a branch on the card.
//!
//! A flat block costs every wave its whole arithmetic, whether a lane wants it or not. Its fetches cost little that way: they wait beside those of
//! other blocks, where a branch puts one wait behind the other. A dispatch may be few waves that do nothing but wait, a ray march in a loop, so
//! there a block with fetches stays flat; a pixel shader fills the card, and skipped work always counts. In a vertex or mesh stage the one large
//! block is the whole vertex, which every wave needs: there a branch only costs.
//! Measured on an RTX 4090: `docs/engineering-lessons.md`, "Dropping the console's skip branches".

use super::*;

/// Arithmetic of a block from which on skipping it pays for the branch.
const WORK: usize = 48;

/// Whether the branch over the blocks `region` stays, `in_loop` if it is taken again and again. One over a barrier never does here: an empty wave
/// has to meet it where the proofs allow that.
pub(super) fn worth_a_branch(m: &Module, region: &[usize], in_loop: bool) -> bool {
    let (mut work, mut fetches) = (0, false);
    for &id in region.iter().flat_map(|&b| &m.blocks[b].instructions) {
        match &m.values[id.index()].op {
            _ if is_barrier(m, id) => return false,
            Op::Int(..) | Op::Fp(..) | Op::Cvt(..) | Op::Host(_) => work += 1,
            Op::Mem(access) => fetches |= waits(access),
            _ => {}
        }
    }
    work >= WORK
        && match m.stage {
            HwStage::Ps => true,
            HwStage::Cs => !(fetches && in_loop),
            _ => false,
        }
}

/// A read the wave waits long for: not a constant's and not shared memory's.
fn waits(access: &MemAccess) -> bool {
    let near = matches!(access.space, MemSpace::Scalar | MemSpace::CodeConst | MemSpace::Lds | MemSpace::Gds | MemSpace::Private);
    access.result.is_some() && !near
}
