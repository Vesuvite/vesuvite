use super::dom::Reversed;
use super::*;

fn graph(edges: &[&[usize]]) -> Vec<Vec<usize>> {
    edges.iter().map(|e| e.to_vec()).collect()
}

impl Graph for Vec<Vec<usize>> {
    fn node_count(&self) -> usize {
        self.len()
    }
    fn successors(&self, node: usize, out: &mut Vec<usize>) {
        out.extend_from_slice(&self[node]);
    }
}

#[test]
fn nested_cycles_form_one_component() {
    let g = graph(&[&[1], &[2], &[2, 3], &[1, 4], &[]]);
    let mut c = cyclic_sccs(&g);
    c[0].sort_unstable();
    assert_eq!(c, [vec![1, 2, 3]]);
}

#[test]
fn self_loop_is_cyclic_and_acyclic_nodes_are_not() {
    let g = graph(&[&[1], &[1, 2], &[]]);
    assert_eq!(cyclic_sccs(&g), [vec![1]]);
}

#[test]
fn two_entry_cycle_is_one_component() {
    let g = graph(&[&[1, 2], &[2], &[1, 3], &[]]);
    let mut c = cyclic_sccs(&g);
    c[0].sort_unstable();
    assert_eq!(c, [vec![1, 2]]);
}

#[test]
fn frontiers_cover_diamond_loop_and_skip_unreachable_and_duplicate_preds() {
    // 0 -> {1,2} -> 3 (diamond); 3 -> 4 -> {4, 5}; 4 -> 4 via duplicate edges; 6 unreachable -> 3.
    let g = graph(&[&[1, 2], &[3], &[3], &[4], &[4, 4, 5], &[], &[3]]);
    let dom = Dominance::new(&g, 0);
    let df = dom.frontiers(&g);
    assert_eq!(df[1], [3]);
    assert_eq!(df[2], [3]);
    assert!(df[0].is_empty() && df[3].is_empty());
    assert_eq!(df[4], [4]);
    assert!(df[5].is_empty() && df[6].is_empty());
    assert_eq!((0..7).map(|b| dom.idom(b)).collect::<Vec<_>>(), [None, Some(0), Some(0), Some(0), Some(3), Some(4), None]);
}

fn walk_dominates(dom: &Dominance, a: usize, mut b: usize) -> bool {
    if !dom.reachable(a) || !dom.reachable(b) {
        return false;
    }
    loop {
        if a == b {
            return true;
        }
        match dom.idom(b) {
            Some(d) if dom.rpo(d) >= dom.rpo(a) => b = d,
            _ => return false,
        }
    }
}

fn assert_matches_walk(g: &impl Graph, root: usize) -> Dominance {
    let dom = Dominance::new(g, root);
    let n = g.node_count();
    for a in 0..n + 3 {
        for b in 0..n + 3 {
            assert_eq!(dom.dominates(a, b), walk_dominates(&dom, a, b), "n={n} root={root} a={a} b={b}");
        }
    }
    dom
}

#[test]
fn euler_dominates_matches_walk_on_trivial_graphs() {
    let empty: Vec<Vec<usize>> = Vec::new();
    let dom = assert_matches_walk(&empty, 0);
    assert!(!dom.dominates(0, 0));
    let one = graph(&[&[]]);
    let dom = assert_matches_walk(&one, 0);
    assert!(dom.dominates(0, 0) && !dom.dominates(0, 1));
    let dom = assert_matches_walk(&one, 5);
    assert!(!dom.dominates(0, 0));
}

#[test]
fn euler_dominates_matches_walk_on_deep_chain() {
    let g: Vec<Vec<usize>> = (0..64).map(|i| if i < 63 { vec![i + 1] } else { vec![] }).collect();
    let dom = assert_matches_walk(&g, 0);
    assert!(dom.dominates(0, 63) && dom.dominates(17, 40) && !dom.dominates(40, 17));
}

#[test]
fn euler_dominates_matches_walk_on_diamond_loops_exits_and_unreachable() {
    let g = graph(&[&[1, 2], &[3], &[3], &[4], &[4, 4, 5], &[], &[3]]);
    let dom = assert_matches_walk(&g, 0);
    assert!(!dom.dominates(1, 3) && dom.dominates(3, 5) && !dom.dominates(6, 3) && !dom.dominates(0, 6));
    // Nested loops with a multi-exit inner body and an out-of-range successor: 0->1; 1->{2,7}; 2->{3,6}; 3->{2,4,6}; 4->{1,5}; 5->[]; 6->99; 7->[]; 8->{1,8}.
    let g = graph(&[&[1], &[2, 7], &[3, 6], &[2, 4, 6], &[1, 5], &[], &[99], &[], &[1, 8]]);
    let dom = assert_matches_walk(&g, 0);
    assert!(dom.dominates(2, 6) && !dom.dominates(3, 6) && dom.dominates(1, 5) && !dom.reachable(8));
    assert_matches_walk(&g, 2);
}

#[test]
fn euler_dominates_matches_walk_on_irreducible_two_entry_cycle() {
    let g = graph(&[&[1, 2], &[2], &[1, 3], &[]]);
    let dom = assert_matches_walk(&g, 0);
    assert!(!dom.dominates(1, 2) && !dom.dominates(2, 1) && dom.dominates(0, 3));
}

#[test]
fn euler_dominates_matches_walk_on_post_dominators() {
    // Forward: 0->{1,2}; 1->3; 2->{3,4}; 3->[]; 4->[]; reversed with virtual exit 5 preceding exits 3 and 4.
    let fwd = graph(&[&[1, 2], &[3], &[3, 4], &[], &[]]);
    let n = fwd.len();
    let mut preds = vec![Vec::new(); n + 1];
    for (node, succ) in fwd.iter().enumerate() {
        if succ.is_empty() {
            preds[n].push(node);
        }
        for &s in succ {
            preds[s].push(node);
        }
    }
    let rev = Reversed { preds };
    let dom = assert_matches_walk(&rev, n);
    assert!(dom.dominates(n, 0) && dom.dominates(3, 1) && !dom.dominates(3, 2) && !dom.dominates(4, 0));
}
