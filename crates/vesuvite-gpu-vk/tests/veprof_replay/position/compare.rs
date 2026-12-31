//! Vertex by vertex and pixel by pixel: where a g-buffer draw leaves the depth its prepass wrote.

use serde::Serialize;

use super::super::types::{D3D12_COMPARISON_FUNC_GREATER_EQUAL, D3D12_COMPARISON_FUNC_LESS_EQUAL};

pub const D3D12_COMPARISON_FUNC_EQUAL: u32 = 3;
const MAX_LISTED: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Against {
    Same,
    /// The g-buffer depth fails the test against the prepass depth.
    Fails,
    /// Different depth that still passes.
    Passes,
}

/// Whether `gbuffer` passes `func` against `prepass`, both as exact fractions `z / w`.
pub fn depth_against(prepass: [f32; 2], gbuffer: [f32; 2], func: u32) -> Option<Against> {
    let ([pz, pw], [gz, gw]) = (prepass.map(f64::from), gbuffer.map(f64::from));
    if !(pw > 0.0 && gw > 0.0 && pz.is_finite() && gz.is_finite() && pw.is_finite() && gw.is_finite()) {
        return None;
    }
    // Two 24-bit mantissas multiply exactly in f64.
    let order = (gz * pw).partial_cmp(&(pz * gw))?;
    judge(order, func)
}

fn judge(gbuffer_against_prepass: std::cmp::Ordering, func: u32) -> Option<Against> {
    use std::cmp::Ordering::{Equal, Greater, Less};
    Some(match (gbuffer_against_prepass, func) {
        (Equal, _) => Against::Same,
        (Greater, D3D12_COMPARISON_FUNC_GREATER_EQUAL) | (Less, D3D12_COMPARISON_FUNC_LESS_EQUAL) => Against::Passes,
        (Less, D3D12_COMPARISON_FUNC_GREATER_EQUAL) | (Greater, D3D12_COMPARISON_FUNC_LESS_EQUAL) | (_, D3D12_COMPARISON_FUNC_EQUAL) => Against::Fails,
        _ => return None,
    })
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DifferingVertex {
    pub group: u32,
    pub vertex: u32,
    pub prepass_bits: [String; 4],
    pub gbuffer_bits: [String; 4],
    /// Steps between the two bit patterns per component; 0 where equal.
    pub ulps: [u32; 4],
    pub depth: Option<Against>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct VertexReport {
    pub compared: usize,
    pub only_prepass: usize,
    pub only_gbuffer: usize,
    pub differing: usize,
    pub differing_by_component: [usize; 4],
    pub max_ulps: [u32; 4],
    /// Vertices whose g-buffer depth fails the test against the prepass depth.
    pub behind: usize,
    /// Vertices with another depth that passes.
    pub in_front: usize,
    /// Differing vertices at or behind the eye, where depth has no order.
    pub no_depth_order: usize,
    /// Prepass positions with different bits among the compared vertices; one alone means the inputs were degenerate.
    pub distinct: usize,
    /// Compared prepass vertices inside the view volume.
    pub in_view: usize,
    /// Smallest and largest prepass `x y z w`.
    pub range: Option<[[f32; 4]; 2]>,
    pub listed: Vec<DifferingVertex>,
}

impl VertexReport {
    /// A comparison that could not have failed proves nothing.
    pub fn is_vacuous(&self) -> bool {
        self.distinct < 3 || self.in_view == 0
    }
}

fn ulps(a: u32, b: u32) -> u32 {
    let key = |x: u32| if x >> 31 == 1 { -i64::from(x & 0x7fff_ffff) } else { i64::from(x) };
    u32::try_from((key(a) - key(b)).unsigned_abs()).unwrap_or(u32::MAX)
}

pub type Row = Option<[u32; 4]>;

/// Both row lists count `per_group` vertices per group, so equal indices are the same vertex of the same meshlet or instance.
pub fn compare_vertices(prepass: &[Row], gbuffer: &[Row], per_group: u32, func: u32) -> Result<VertexReport, String> {
    if prepass.len() != gbuffer.len() {
        return Err(format!("the draws have different vertex rows: {} against {}", prepass.len(), gbuffer.len()));
    }
    let mut r = VertexReport::default();
    let mut distinct = std::collections::HashSet::new();
    for (i, pair) in prepass.iter().zip(gbuffer).enumerate() {
        let (p, g) = match pair {
            (None, None) => continue,
            (Some(_), None) => {
                r.only_prepass += 1;
                continue;
            }
            (None, Some(_)) => {
                r.only_gbuffer += 1;
                continue;
            }
            (Some(p), Some(g)) => (p, g),
        };
        r.compared += 1;
        distinct.insert(p);
        let [x, y, z, w] = p.map(f32::from_bits);
        r.in_view += usize::from(w > 0.0 && x.abs() <= w && y.abs() <= w && (0.0..=w).contains(&z));
        let [lo, hi] = r.range.unwrap_or([[f32::INFINITY; 4], [f32::NEG_INFINITY; 4]]);
        let at = [x, y, z, w];
        r.range = Some([std::array::from_fn(|c| lo[c].min(at[c])), std::array::from_fn(|c| hi[c].max(at[c]))]);
        if p == g {
            continue;
        }
        r.differing += 1;
        let ulps: [u32; 4] = std::array::from_fn(|c| ulps(p[c], g[c]));
        for c in 0..4 {
            r.differing_by_component[c] += usize::from(p[c] != g[c]);
            r.max_ulps[c] = r.max_ulps[c].max(ulps[c]);
        }
        let zw = |v: &[u32; 4]| [f32::from_bits(v[2]), f32::from_bits(v[3])];
        let depth = depth_against(zw(p), zw(g), func);
        match depth {
            Some(Against::Fails) => r.behind += 1,
            Some(Against::Passes) => r.in_front += 1,
            Some(Against::Same) => {}
            None => r.no_depth_order += 1,
        }
        // Failing vertices first, so that a short list still names them.
        if r.listed.len() < MAX_LISTED || (depth == Some(Against::Fails) && r.listed.iter().any(|v| v.depth != Some(Against::Fails))) {
            if r.listed.len() == MAX_LISTED {
                let at = r.listed.iter().rposition(|v| v.depth != Some(Against::Fails)).expect("checked above");
                r.listed.remove(at);
            }
            let hex = |v: &[u32; 4]| v.map(|w| format!("{w:08x}"));
            r.listed.push(DifferingVertex { group: i as u32 / per_group, vertex: i as u32 % per_group, prepass_bits: hex(p), gbuffer_bits: hex(g), ulps, depth });
        }
    }
    r.distinct = distinct.len();
    Ok(r)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct PixelReport {
    pub prepass_covered: usize,
    pub gbuffer_covered: usize,
    pub differing: usize,
    /// Pixels the prepass covers where the g-buffer draw would write nothing: its depth fails, or it has none.
    pub holes: usize,
    pub holes_uncovered: usize,
}

/// Compares the depth images both draws leave on a cleared target; `clear` marks an uncovered pixel.
pub fn compare_depth_images(prepass: &[u8], gbuffer: &[u8], clear: f32, func: u32) -> Result<PixelReport, String> {
    if prepass.len() != gbuffer.len() || !prepass.len().is_multiple_of(4) {
        return Err(format!("depth images of {} and {} bytes", prepass.len(), gbuffer.len()));
    }
    let depth = |b: &[u8]| f32::from_le_bytes(b.try_into().expect("4 bytes"));
    let mut r = PixelReport::default();
    for (p, g) in prepass.chunks_exact(4).zip(gbuffer.chunks_exact(4)) {
        let (p_on, g_on) = (depth(p) != clear, depth(g) != clear);
        r.prepass_covered += usize::from(p_on);
        r.gbuffer_covered += usize::from(g_on);
        r.differing += usize::from(p != g);
        if p_on && !g_on {
            r.holes += 1;
            r.holes_uncovered += 1;
        } else if p_on && depth(g).partial_cmp(&depth(p)).and_then(|o| judge(o, func)) == Some(Against::Fails) {
            r.holes += 1;
        }
    }
    Ok(r)
}
