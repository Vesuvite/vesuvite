use super::is_barrier;
use super::super::*;

#[derive(Default)]
pub(in crate::v2::opt::fold) struct ReadsBackScratch {
    memo_stamp: Vec<u32>,
    memo_val: Vec<bool>,
    memo_mark: u32,
    stamp: Vec<u32>,
    idx: Vec<u32>,
    mark: u32,
    nodes: Vec<ValueId>,
    kids_flat: Vec<ValueId>,
    kids_start: Vec<u32>,
    discover: Vec<ValueId>,
    parent_head: Vec<u32>,
    parent_to: Vec<u32>,
    parent_next: Vec<u32>,
    ok: Vec<bool>,
    work: Vec<usize>,
}

impl ReadsBackScratch {
    #[inline]
    fn begin_memo(&mut self, n: usize) -> u32 {
        if self.memo_stamp.len() < n {
            self.memo_stamp.resize(n, 0);
            self.memo_val.resize(n, false);
        }
        self.memo_mark = self.memo_mark.wrapping_add(1);
        if self.memo_mark == 0 {
            self.memo_stamp.fill(0);
            self.memo_mark = 1;
        }
        self.memo_mark
    }

    #[inline]
    fn begin_graph(&mut self, n: usize) -> u32 {
        if self.stamp.len() < n {
            self.stamp.resize(n, 0);
            self.idx.resize(n, 0);
        }
        self.mark = self.mark.wrapping_add(1);
        if self.mark == 0 {
            self.stamp.fill(0);
            self.mark = 1;
        }
        self.nodes.clear();
        self.kids_flat.clear();
        self.kids_start.clear();
        self.discover.clear();
        self.parent_head.clear();
        self.parent_to.clear();
        self.parent_next.clear();
        self.ok.clear();
        self.work.clear();
        self.mark
    }
}

#[inline(always)]
fn owner_inside(owner: &[usize], stamp: &[u32], v: ValueId, mark: u32) -> bool {
    owner.get(v.index()).is_some_and(|&b| b != usize::MAX && stamp[b] == mark)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn diverging_phis_with(
    m: &Module,
    loops: &Loops,
    owner: &[usize],
    stamp: &[u32],
    mark: u32,
    h: usize,
    order: &[usize],
    merge: usize,
    sub: &Subsets,
    barriers: bool,
    rb: &mut ReadsBackScratch,
    used_implies_false: &mut bool,
) -> Option<Vec<ValueId>> {
    let x = sub.x;
    let used_false = std::cell::Cell::new(false);
    let empty = |c: ValueId| {
        if sub.contains(&c) || implies_in(m, loops, c, x, IMPLY_DEPTH) {
            true
        } else {
            used_false.set(true);
            false
        }
    };
    let inert = order.iter().all(|&b| {
        m.blocks[b].instructions.iter().all(|&id| (barriers && is_barrier(m, id)) || inert_on_empty(m, id, &empty))
    });
    if !inert {
        *used_implies_false = used_false.get();
        return None;
    }
    let strip = |mut v: ValueId| {
        while owner_inside(owner, stamp, v, mark)
            && let Op::Select { condition, no, .. } = &m.values[v.index()].op
            && lane_mask(m, *condition).is_some_and(&empty)
        {
            v = *no;
        }
        v
    };
    let mut diverging = Vec::new();
    for &id in &m.blocks[merge].instructions {
        let arms = match &m.values[id.index()].op {
            Op::Phi(arms) => arms,
            Op::DescriptorPhi(_) => {
                *used_implies_false = used_false.get();
                return None;
            }
            _ => break,
        };
        if m.values[id.index()].ty == Ty::Effect {
            continue;
        }
        let from_region = |e: &EdgeId| stamp[e.from.0] == mark;
        let pre = match arms.iter().find(|(e, _)| e.from.0 == h) {
            Some(&(_, a)) => a,
            None => arms.iter().find(|(e, _)| from_region(e)).map_or(id, |&(_, a)| strip(a)),
        };
        let mut mmark = 0u32;
        let back = !owner_inside(owner, stamp, pre, mark)
            && pre != id
            && arms.iter().all(|&(e, a)| match () {
                _ if e.from.0 == h => a == pre,
                _ if from_region(&e) => reads_back_with(m, owner, stamp, rb, &mut mmark, a, pre, &empty, mark),
                _ => true,
            });
        if !back {
            diverging.push(id);
        }
    }
    *used_implies_false = used_false.get();
    Some(diverging)
}

#[allow(clippy::too_many_arguments)]
fn reads_back_with(
    m: &Module,
    owner: &[usize],
    stamp: &[u32],
    rb: &mut ReadsBackScratch,
    mmark: &mut u32,
    root: ValueId,
    pre: ValueId,
    empty: &impl Fn(ValueId) -> bool,
    mark: u32,
) -> bool {
    if root == pre {
        return true;
    }
    if *mmark != 0 && rb.memo_stamp[root.index()] == *mmark {
        return rb.memo_val[root.index()];
    }
    let mut cur = root;
    let mut chain = [ValueId(0); 16];
    let mut clen = 0usize;
    let resolved = loop {
        if cur == pre {
            break Some(true);
        }
        if *mmark != 0 && rb.memo_stamp[cur.index()] == *mmark {
            break Some(rb.memo_val[cur.index()]);
        }
        if !owner_inside(owner, stamp, cur, mark) {
            break Some(m.values[cur.index()].ty == Ty::Mask && empty(cur) && empty(pre));
        }
        match &m.values[cur.index()].op {
            Op::Select { condition, no, .. } if lane_mask(m, *condition).is_some_and(empty) => {
                if m.values[cur.index()].ty == Ty::Mask && empty(cur) && empty(pre) {
                    break Some(true);
                }
                if clen < chain.len() {
                    chain[clen] = cur;
                    clen += 1;
                    cur = *no;
                } else {
                    break None;
                }
            }
            Op::Select { .. } | Op::Phi(_) | Op::Mask(MaskOp::Or, _) => break None,
            _ => break Some(m.values[cur.index()].ty == Ty::Mask && empty(cur) && empty(pre)),
        }
    };
    if let Some(ans) = resolved {
        if clen >= 4 || *mmark != 0 {
            let mm = if *mmark == 0 {
                let mm = rb.begin_memo(m.values.len());
                *mmark = mm;
                mm
            } else {
                *mmark
            };
            for &v in &chain[..clen] {
                rb.memo_stamp[v.index()] = mm;
                rb.memo_val[v.index()] = ans;
            }
            if cur != pre {
                rb.memo_stamp[cur.index()] = mm;
                rb.memo_val[cur.index()] = ans;
            }
        }
        return ans;
    }
    let n = m.values.len();
    let mm = if *mmark == 0 {
        let mm = rb.begin_memo(n);
        *mmark = mm;
        mm
    } else {
        *mmark
    };
    let gmark = rb.begin_graph(n);
    rb.discover.push(cur);
    rb.kids_start.push(0);
    while let Some(v) = rb.discover.pop() {
        let vi = v.index();
        if rb.memo_stamp[vi] == mm || rb.stamp[vi] == gmark {
            continue;
        }
        let idx = rb.nodes.len();
        rb.stamp[vi] = gmark;
        rb.idx[vi] = idx as u32;
        rb.nodes.push(v);
        let start = rb.kids_flat.len();
        if v != pre && owner_inside(owner, stamp, v, mark) {
            match &m.values[vi].op {
                Op::Select { condition, yes, no } => {
                    if lane_mask(m, *condition).is_some_and(empty) {
                        rb.kids_flat.push(*no);
                    } else {
                        rb.kids_flat.push(*yes);
                        rb.kids_flat.push(*no);
                    }
                }
                Op::Phi(arms) => {
                    for &(_, a) in arms {
                        if a != v {
                            rb.kids_flat.push(a);
                        }
                    }
                }
                Op::Mask(MaskOp::Or, args) => {
                    rb.kids_flat.extend_from_slice(args.as_slice());
                }
                _ => {}
            }
        }
        rb.discover.extend_from_slice(&rb.kids_flat[start..]);
        rb.kids_start.push(rb.kids_flat.len() as u32);
    }
    let k = rb.nodes.len();
    rb.parent_head.resize(k, u32::MAX);
    for i in 0..k {
        let ks = rb.kids_start[i] as usize;
        let ke = rb.kids_start[i + 1] as usize;
        for pos in ks..ke {
            let kid = rb.kids_flat[pos];
            let ki_v = kid.index();
            if rb.stamp[ki_v] == gmark {
                let ki = rb.idx[ki_v] as usize;
                let e = rb.parent_to.len() as u32;
                rb.parent_to.push(i as u32);
                rb.parent_next.push(rb.parent_head[ki]);
                rb.parent_head[ki] = e;
            }
        }
    }
    rb.ok.resize(k, true);
    let eval = |i: usize,
                ok: &[bool],
                nodes: &[ValueId],
                kids_flat: &[ValueId],
                kids_start: &[u32],
                memo_stamp: &[u32],
                memo_val: &[bool],
                gstamp: &[u32],
                gidx: &[u32]|
     -> bool {
        let v = nodes[i];
        if v == pre {
            return true;
        }
        let got = |q: &ValueId| {
            let qi = q.index();
            if memo_stamp[qi] == mm {
                memo_val[qi]
            } else if gstamp[qi] == gmark {
                ok[gidx[qi] as usize]
            } else {
                false
            }
        };
        let ks = &kids_flat[kids_start[i] as usize..kids_start[i + 1] as usize];
        let through = !ks.is_empty()
            && match &m.values[v.index()].op {
                Op::Select { .. } | Op::Phi(_) => ks.iter().all(got),
                Op::Mask(MaskOp::Or, _) => match *ks {
                    [p, q] => (empty(p) && got(&q)) || (empty(q) && got(&p)),
                    _ => false,
                },
                _ => false,
            };
        through || (m.values[v.index()].ty == Ty::Mask && empty(v) && empty(pre))
    };
    for i in 0..k {
        if !eval(i, &rb.ok, &rb.nodes, &rb.kids_flat, &rb.kids_start, &rb.memo_stamp, &rb.memo_val, &rb.stamp, &rb.idx) {
            rb.ok[i] = false;
            rb.work.push(i);
        }
    }
    while let Some(c) = rb.work.pop() {
        let mut e = rb.parent_head[c];
        while e != u32::MAX {
            let p = rb.parent_to[e as usize] as usize;
            if rb.ok[p]
                && !eval(p, &rb.ok, &rb.nodes, &rb.kids_flat, &rb.kids_start, &rb.memo_stamp, &rb.memo_val, &rb.stamp, &rb.idx)
            {
                rb.ok[p] = false;
                rb.work.push(p);
            }
            e = rb.parent_next[e as usize];
        }
    }
    for (&v, &is_ok) in rb.nodes.iter().zip(rb.ok.iter()) {
        rb.memo_stamp[v.index()] = mm;
        rb.memo_val[v.index()] = is_ok;
    }
    let ans = rb.memo_stamp[cur.index()] == mm && rb.memo_val[cur.index()];
    for &v in &chain[..clen] {
        rb.memo_stamp[v.index()] = mm;
        rb.memo_val[v.index()] = ans;
    }
    ans
}
