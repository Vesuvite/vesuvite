use super::*;

/// One snapshot's slice dependency graph: operands, guards and the placing-block exec of lane ops. In-place rewrites
/// after the snapshot (`local`) never reach it, so slices of snapshot values are walked here, not in the live module.
pub(super) struct Deps {
    /// `ops[starts[v]..starts[v + 1]]`: the operand slice edges of `v`.
    starts: Vec<u32>,
    ops: Vec<ValueId>,
    /// Phis every arm of which enters their placing block.
    own_phis: Vec<u64>,
    /// The blocks the arms of every other phi enter.
    odd_phis: FxMap<ValueId, Vec<usize>>,
    /// Lane ops without a known exec.
    blind: Vec<u64>,
    /// Placing block of each snapshot value (`usize::MAX` if unplaced).
    pub(super) blocks: Rc<Vec<usize>>,
    /// The CFG block-reachability matrix, kept only when every snapshot dependency respects it and no lane op is blind.
    pub(super) cfg_reach: Option<Rc<CfgReach>>,
}

/// The edge rows of a `Deps` under construction and whether they respect `reach` so far.
struct Rows<'a> {
    m: &'a Module,
    blocks: &'a [usize],
    reach: Option<&'a CfgReach>,
    dom: Option<&'a Dominance>,
    ops: Vec<ValueId>,
    /// The block of the value whose row is open, and the last other block an operand was admitted from there.
    at: usize,
    ok: usize,
    sound: bool,
}

/// Neither a block nor the `usize::MAX` of an unplaced value.
const NO_BLOCK: usize = usize::MAX - 1;

impl Rows<'_> {
    /// Adds operand `x`, read at the end of block `from` when it is the arm of a phi there.
    #[inline(always)]
    fn add(&mut self, x: ValueId, from: Option<usize>) {
        self.ops.push(x);
        let bx = self.blocks[x.index()];
        if bx != self.at && bx != self.ok {
            self.cross(x, bx, from);
        }
    }

    fn cross(&mut self, x: ValueId, bx: usize, from: Option<usize>) {
        if !self.sound || self.at == usize::MAX {
            return;
        }
        if bx == usize::MAX {
            let xv = &self.m.values[x.index()];
            self.sound = xv.guard.is_none()
                && !matches!(xv.op, Op::Phi(_) | Op::DescriptorPhi(_) | Op::Lane(..))
                && !has_operand(&xv.op);
            return;
        }
        let dominates = |b: usize| self.dom.is_some_and(|d| d.dominates(bx, b));
        self.sound = from.is_some_and(|p| bx == p || dominates(p)) || dominates(self.at) || self.reaches_row(bx);
        self.ok = bx;
    }

    fn reaches_row(&self, b: usize) -> bool {
        self.reach.is_some_and(|cr| b < cr.n_blocks && cr.reaches(b, self.at))
    }

    /// Adds a phi's arms, returning whether it has arms and all enter its block; else `odd` takes the blocks they enter.
    #[inline]
    fn phi(&mut self, arms: impl Iterator<Item = (EdgeId, Option<ValueId>)>, odd: &mut Option<Vec<usize>>) -> bool {
        let mut own = 0;
        for (e, a) in arms {
            let to = self.m.blocks.get(e.from.0).and_then(|blk| super::super::nth_succ(&blk.terminator, e.successor));
            let enters = to == Some(self.at);
            if !enters || odd.is_some() {
                let odd = odd.get_or_insert_with(|| vec![self.at; own]);
                odd.extend(to);
                self.sound &= enters || self.at == usize::MAX || to.is_none_or(|h| self.reaches_row(h));
            }
            own += 1;
            if let Some(a) = a {
                self.add(a, enters.then_some(e.from.0));
            }
        }
        own > 0 && odd.is_none()
    }
}

impl Deps {
    pub(super) fn of(m: &Module, cfg_reach: Option<Rc<CfgReach>>, blocks: Option<Rc<Vec<usize>>>, dom: Option<&Dominance>) -> Self {
        let n = m.values.len();
        let blocks = blocks.filter(|b| b.len() == n).unwrap_or_else(|| Rc::new(value_blocks(m)));
        let mut rows = Rows {
            m,
            blocks: &blocks,
            reach: cfg_reach.as_deref(),
            dom,
            ops: Vec::with_capacity(n * 2),
            at: NO_BLOCK,
            ok: NO_BLOCK,
            sound: cfg_reach.is_some(),
        };
        let mut starts = Vec::with_capacity(n + 1);
        let (mut own_phis, mut blind) = (vec![0u64; n.div_ceil(64)], vec![0u64; n.div_ceil(64)]);
        let mut odd_phis = FxMap::default();
        for (i, (value, &at)) in m.values.iter().zip(blocks.iter()).enumerate() {
            starts.push(rows.ops.len() as u32);
            if at != rows.at {
                (rows.at, rows.ok) = (at, NO_BLOCK);
            }
            let id = ValueId(i as u32);
            match &value.op {
                Op::Int(_, args) | Op::Fp(_, args, _) | Op::Cvt(_, args, _) | Op::Mask(_, args) => {
                    for &a in args.as_slice() {
                        rows.add(a, None);
                    }
                }
                Op::Lane(_, args) => {
                    for &a in args.as_slice() {
                        rows.add(a, None);
                    }
                    match m.blocks.get(at) {
                        Some(blk) => rows.add(blk.exec.0, None),
                        None => {
                            bit_set(&mut blind, id);
                            rows.sound = false;
                        }
                    }
                }
                Op::Phi(_) | Op::DescriptorPhi(_) => {
                    let mut odd = None;
                    let own = match &value.op {
                        Op::Phi(arms) => rows.phi(arms.iter().map(|&(e, a)| (e, Some(a))), &mut odd),
                        Op::DescriptorPhi(arms) => rows.phi(
                            arms.iter().map(|(e, arm)| (*e, if let DescriptorArm::Bound(a) = arm { Some(*a) } else { None })),
                            &mut odd,
                        ),
                        _ => unreachable!(),
                    };
                    if own {
                        bit_set(&mut own_phis, id);
                    }
                    if let Some(odd) = odd {
                        odd_phis.insert(id, odd);
                    }
                }
                op => op.for_each_operand(|a| rows.add(a, None)),
            }
            if let Some(g) = value.guard {
                rows.add(g.0, None);
            }
        }
        starts.push(rows.ops.len() as u32);
        let (ops, sound) = (rows.ops, rows.sound);
        Self { starts, ops, own_phis, odd_phis, blind, blocks, cfg_reach: cfg_reach.filter(|_| sound) }
    }

    pub(super) fn len(&self) -> usize {
        self.starts.len() - 1
    }

    #[inline(always)]
    pub(super) fn ops(&self, v: ValueId) -> &[ValueId] {
        &self.ops[self.starts[v.index()] as usize..self.starts[v.index() + 1] as usize]
    }

    /// `v` is a phi with an arm entering `h`, or a lane op without a known exec.
    #[inline(always)]
    pub(super) fn varies_at(&self, v: ValueId, h: usize) -> bool {
        (bit(&self.own_phis, v) && self.blocks[v.index()] == h)
            || bit(&self.blind, v)
            || (!self.odd_phis.is_empty() && self.odd_phis.get(&v).is_some_and(|entered| entered.contains(&h)))
    }
}
