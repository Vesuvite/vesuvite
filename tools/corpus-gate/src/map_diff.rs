//! `inspect --map-diff`: one data-flow slice of two shaders, compared as guest code, final IR and SPIR-V.
mod spv;
pub mod walk;

use vesuvite_shader::v2::source_map::{IrGraph, IrNode, MappedModule, SourceMap};
use std::collections::BTreeSet;
use std::fmt::Write as _;
use walk::{Alignment, Difference, Graph, Kind, Node, Place};

const COMPONENTS: [&str; 4] = ["x", "y", "z", "w"];
/// Differences printed per component and layer.
const MAX_PRINT: usize = 12;

/// What a node is to a slice of floating-point arithmetic.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    /// Arithmetic: a step of the slice.
    Step,
    /// A choice between values; its condition is not followed.
    Choice,
    /// Passes its first operand on unchanged.
    Wire,
    /// Anything else (loads, integer work, constants): the slice ends here.
    Input,
}

fn ir_role(label: &str) -> Role {
    let op = label.split_once(' ').map_or(label, |l| if l.0.ends_with(',') { l.1.split_once(' ').map_or("", |r| r.1) } else { l.1 });
    let host = ["Host(Ftz32", "Host(FpSignMod", "Host(Clamp01", "Host(FpHelper", "Host(Dot2Helper"];
    match op {
        "Bitcast" => Role::Wire,
        "Select" => Role::Choice,
        _ if op.starts_with("Phi(") => Role::Step,
        _ if op.starts_with("Fp(") || op.starts_with("Cvt(") || host.iter().any(|h| op.starts_with(h)) => Role::Step,
        _ => Role::Input,
    }
}

/// The floating-point data flow into each position component, one root per component and export.
fn ir_slice(g: &IrGraph) -> Graph {
    let commutes = |label: &str| ["Fp(Add", "Fp(Mul", "Fp(Fma", "Fp(Mad"].iter().any(|op| label.contains(op));
    let through = |mut v: u32| {
        while ir_role(&g.nodes[v as usize].label) == Role::Wire {
            v = g.nodes[v as usize].operands[0];
        }
        v as usize
    };
    let node = |n: &IrNode| {
        let operands = match ir_role(&n.label) {
            Role::Step => &n.operands[..],
            Role::Choice => &n.operands[1..],
            Role::Wire | Role::Input => &[],
        };
        Node {
            label: n.label.clone(),
            guest: n.guest.into_iter().collect(),
            operands: operands.iter().map(|&o| through(o)).collect(),
            commutes: commutes(&n.label),
            place: None,
        }
    };
    let roots = g.position_exports.iter().flatten().map(|&v| through(v)).collect();
    Graph { nodes: g.nodes.iter().map(node).collect(), roots }
}

struct Layer {
    title: &'static str,
    /// Prefix of a node number in the text: IR values are `v`, SPIR-V ids `%`.
    sigil: char,
    a: Graph,
    b: Graph,
    /// Node number to print, where it is not the node's index.
    ids: Option<[Vec<u32>; 2]>,
}

struct Component {
    name: String,
    alignment: Alignment,
}

impl Layer {
    fn align(&self) -> Vec<Component> {
        let one = |i: usize| {
            let only = |g: &Graph| Graph { nodes: g.nodes.clone(), roots: vec![g.roots[i]] };
            let export = if self.a.roots.len() > 4 { format!("#{} ", i / 4) } else { String::new() };
            Component { name: format!("{export}{}", COMPONENTS[i % 4]), alignment: walk::align(&only(&self.a), &only(&self.b)) }
        };
        (0..self.a.roots.len().min(self.b.roots.len())).map(one).collect()
    }

    fn name(&self, side: usize, n: usize) -> String {
        format!("{}{}", self.sigil, self.ids.as_ref().map_or(n as u32, |ids| ids[side][n]))
    }

    fn node(&self, side: usize, n: usize, map: &SourceMap) -> String {
        let g = if side == 0 { &self.a } else { &self.b };
        let node = &g.nodes[n];
        let at = match node.guest[..] {
            [] => "@unknown".to_string(),
            [first, ..] => format!("@{first:#x} `{}`", map.guest_text(first).unwrap_or("?")),
        };
        let label: String = node.label.chars().take(150).collect();
        format!("{} {label} {at}", self.name(side, n))
    }

    fn difference(&self, d: &Difference, maps: [&SourceMap; 2]) -> String {
        let (a, b) = (self.node(0, d.a, maps[0]), self.node(1, d.b, maps[1]));
        match d.kind {
            Kind::Changed => format!("changed\n      A {a}\n      B {b}"),
            Kind::OnlyA => format!("only in A\n      A {a}\n      before B {b}"),
            Kind::OnlyB => format!("only in B\n      B {b}\n      before A {a}"),
            Kind::Order => format!("operands exchanged\n      A {a}\n      B {b}"),
        }
    }

    fn render(&self, components: &[Component], maps: [&SourceMap; 2]) -> String {
        let mut out = format!("== {} ==\n", self.title);
        if self.a.roots.len() != self.b.roots.len() {
            let _ = writeln!(out, "  exports differ: A writes {} position components, B {}", self.a.roots.len(), self.b.roots.len());
        }
        // The same difference usually reaches several components; print it once.
        let mut printed: BTreeSet<(usize, usize)> = BTreeSet::new();
        for c in components {
            let d = &c.alignment.differences;
            let _ = writeln!(out, "  {}: {} steps match, {} differ", c.name, c.alignment.pairs.len(), d.len());
            let fresh: Vec<_> = d.iter().filter(|d| printed.insert((d.a, d.b))).collect();
            for d in fresh.iter().take(MAX_PRINT) {
                let _ = writeln!(out, "    {}", self.difference(d, maps));
            }
            if fresh.len() > MAX_PRINT {
                let _ = writeln!(out, "    .. {} more", fresh.len() - MAX_PRINT);
            }
        }
        out
    }
}

/// Aligned operations the driver may fuse whose readers or whose position relative to their reader differ.
fn surroundings(l: &Layer, components: &[Component], maps: [&SourceMap; 2]) -> String {
    let mut out = String::from("== matching SPIR-V multiplies with different surroundings ==\n");
    let mut seen = BTreeSet::new();
    let (mut same, mut differ) = (0, 0);
    for c in components {
        for &(x, y) in &c.alignment.pairs {
            let (n, m) = (&l.a.nodes[x], &l.b.nodes[y]);
            for (&p, &q) in n.operands.iter().zip(&m.operands) {
                // After an exchange the operands pair crosswise.
                let q = if c.alignment.pairs.contains(&(p, q)) { q } else { *m.operands.iter().find(|&&q| c.alignment.pairs.contains(&(p, q))).unwrap_or(&q) };
                let (Some(a), Some(b)) = (l.a.nodes[p].place, l.b.nodes[q].place) else { continue };
                let (Some(ra), Some(rb)) = (n.place, m.place) else { continue };
                if !l.a.nodes[p].label.starts_with("OpFMul") || !seen.insert((x, y, p, q)) {
                    continue;
                }
                let near = |mul: Place, reader: Place| if mul.block == reader.block { "same block" } else { "another block" };
                let (da, db) = ((a.uses, near(a, ra)), (b.uses, near(b, rb)));
                if da == db {
                    same += 1;
                    continue;
                }
                differ += 1;
                let _ = writeln!(out, "  A {} -> {}\n    {} readers, {}", l.node(0, p, maps[0]), l.name(0, x), da.0, da.1);
                let _ = writeln!(out, "  B {} -> {}\n    {} readers, {}", l.node(1, q, maps[1]), l.name(1, y), db.0, db.1);
            }
        }
    }
    let _ = writeln!(out, "  {same} multiplies have the same number of readers and the same block relation in both, {differ} do not");
    out
}

/// Every aligned SPIR-V operation of the slice with the guest instruction behind it on each side.
fn step_table(l: &Layer, components: &[Component], maps: [&SourceMap; 2]) -> String {
    let mut out = String::from(
        "== aligned SPIR-V operations, inputs first (G: the guest instructions are of different kinds; O: operands exchanged) ==\n",
    );
    let mut seen = BTreeSet::new();
    for c in components {
        let exchanged: BTreeSet<_> = c.alignment.differences.iter().filter(|d| d.kind == Kind::Order).map(|d| (d.a, d.b)).collect();
        let _ = writeln!(out, "  {}", c.name);
        for &(x, y) in &c.alignment.pairs {
            if l.a.nodes[x].operands.is_empty() || !seen.insert((x, y)) {
                continue;
            }
            let side = |s: usize, n: usize| {
                let node = &if s == 0 { &l.a } else { &l.b }.nodes[n];
                let at = node.guest.first().copied();
                let text = at.and_then(|a| maps[s].guest_text(a)).unwrap_or("?").to_string();
                (format!("{} {}", l.name(s, n), at.map_or("unknown".into(), |a| format!("{a:#x} {text}"))), text)
            };
            let ((a, ta), (b, tb)) = (side(0, x), side(1, y));
            let kind = |t: &str| t.split(' ').next().unwrap_or("").to_string();
            let guest = if kind(&ta) == kind(&tb) { ' ' } else { 'G' };
            let order = if exchanged.contains(&(x, y)) { 'O' } else { ' ' };
            let _ = writeln!(out, "  {guest}{order} {:<24} A {a:<44} B {b}", l.a.nodes[x].label);
        }
    }
    out
}

/// Compare the position slice of `a` and `b`, naming the first difference of each layer.
pub fn render(name_a: &str, a: &MappedModule, name_b: &str, b: &MappedModule) -> Result<String, String> {
    let maps = [&a.map, &b.map];
    let (sa, sb) = (spv::position_slice(&a.words, &a.map)?, spv::position_slice(&b.words, &b.map)?);
    let mut out = format!("map-diff slice=position A={name_a} {:?} B={name_b} {:?}\n", a.map.stage, b.map.stage);
    let _ = writeln!(out, "position output\n  A {}\n  B {}", sa.outputs.join("; "), sb.outputs.join("; "));
    let layers = [
        Layer { title: "final IR", sigil: 'v', a: ir_slice(&a.lowered), b: ir_slice(&b.lowered), ids: None },
        Layer { title: "SPIR-V", sigil: '%', a: sa.graph, b: sb.graph, ids: Some([sa.ids, sb.ids]) },
    ];
    for l in &layers {
        if l.a.roots.is_empty() || l.b.roots.is_empty() {
            return Err(format!("{}: a shader without a position export", l.title));
        }
    }
    let aligned: Vec<Vec<Component>> = layers.iter().map(Layer::align).collect();
    for (l, c) in layers.iter().zip(&aligned) {
        let first = c.iter().find_map(|c| c.alignment.differences.first().map(|d| (c, d)));
        let _ = match first {
            None => writeln!(out, "{}: every step matches", l.title),
            Some((c, d)) => writeln!(out, "{}: first difference, in {}: {}", l.title, c.name, l.difference(d, maps)),
        };
    }
    for (l, c) in layers.iter().zip(&aligned) {
        out.push_str(&l.render(c, maps));
    }
    out.push_str(&surroundings(&layers[1], &aligned[1], maps));
    out.push_str(&step_table(&layers[1], &aligned[1], maps));
    Ok(out)
}
