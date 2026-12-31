use super::*;

/// Per snapshot value, two bits: whether its operand slice holds a phi entering one block (or a lane op without a known exec).
#[derive(Default)]
pub(super) struct HeadSlices(Vec<u64>);

const UNKNOWN: u64 = 0;
const CLEAR: u64 = 1;
const REACHED: u64 = 2;

impl HeadSlices {
    #[inline(always)]
    fn get(&self, v: ValueId) -> u64 {
        self.0[v.index() / 32] >> (v.index() % 32 * 2) & 3
    }

    #[inline(always)]
    fn set(&mut self, v: ValueId, to: u64) {
        let (w, at) = (&mut self.0[v.index() / 32], v.index() % 32 * 2);
        *w = *w & !(3 << at) | to << at;
    }
}

impl Deps {
    /// Whether `b`'s snapshot slice holds a phi entering `h` or a blind lane op, reusing and extending `h`'s earlier walks `known`.
    pub(super) fn reaches_head(&self, h: usize, b: ValueId, known: &mut HeadSlices, scratch: &mut WalkScratch) -> bool {
        if known.0.is_empty() {
            known.0.resize(self.len().div_ceil(32), 0);
        }
        // While `cfg_reach` is kept, no dependency path from a phi entering `h` leaves the blocks `h` reaches.
        let outside = |x: ValueId| {
            self.cfg_reach.as_deref().is_some_and(|cr| {
                let bx = self.blocks[x.index()];
                bx != usize::MAX && !cr.reaches(h, bx)
            })
        };
        match known.get(b) {
            UNKNOWN if outside(b) => {
                known.set(b, CLEAR);
                return false;
            }
            UNKNOWN => {}
            state => return state == REACHED,
        }
        let WalkScratch { work, trail, reader, .. } = scratch;
        if reader.len() < self.len() {
            reader.resize(self.len(), ValueId(0));
        }
        work.clear();
        trail.clear();
        work.push(b);
        trail.push(b);
        known.set(b, CLEAR);
        while let Some(v) = work.pop() {
            let mut hit = self.varies_at(v, h);
            if !hit {
                for &x in self.ops(v) {
                    match known.get(x) {
                        CLEAR => continue,
                        REACHED => {
                            hit = true;
                            break;
                        }
                        _ => {}
                    }
                    known.set(x, CLEAR);
                    if !outside(x) {
                        reader[x.index()] = v;
                        trail.push(x);
                        work.push(x);
                    }
                }
            }
            if hit {
                trail.iter().for_each(|&x| known.set(x, UNKNOWN));
                let mut x = v;
                known.set(x, REACHED);
                while x != b {
                    x = reader[x.index()];
                    known.set(x, REACHED);
                }
                return true;
            }
        }
        false
    }
}

/// Sets `v` in `set`, returning whether it was already set.
pub(super) fn bit_set(set: &mut [u64], v: ValueId) -> bool {
    let (w, b) = (v.index() / 64, 1u64 << (v.index() % 64));
    let old = set[w];
    set[w] = old | b;
    old & b != 0
}

pub(super) fn bit(set: &[u64], v: ValueId) -> bool {
    set.get(v.index() / 64).is_some_and(|w| w >> (v.index() % 64) & 1 != 0)
}
