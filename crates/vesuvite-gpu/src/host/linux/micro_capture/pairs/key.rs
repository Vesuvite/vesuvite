//! What a draw binds, reduced to what tells its mesh, its instance and its frame apart.

use vesuvite_perf_format::MeshFamily;
use vesuvite_perf_format::v1::PairRole;

/// The buffers of a draw's geometry stage, outside the title's global table.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DrawKey {
    /// The title's depth resource; two draws of one pass sequence share it, a shadow map does not.
    pub(crate) depth_target: usize,
    /// Addresses of the large buffers: vertices, indices, meshlets.
    pub(crate) meshes: Vec<u64>,
    /// The largest of them; it grows with the mesh. For a dispatch, its groups, or 0 if only the card knows them.
    pub(crate) size: u64,
    pub(crate) dispatch: bool,
    /// Content hashes of the constant buffers, the largest first: it holds the camera, which moves every frame.
    pub(crate) views: Vec<u64>,
    /// Content hashes of the small buffers: transforms and other data of one instance.
    pub(crate) instances: Vec<u64>,
}

impl DrawKey {
    pub(crate) fn shares_mesh(&self, meshes: &[u64]) -> bool {
        self.meshes.iter().any(|m| meshes.contains(m))
    }

    /// Whether the g-buffer draw `other` reads this prepass draw's camera.
    fn shares_view(&self, other: &Self) -> bool {
        self.views.first().is_some_and(|v| other.views.contains(v))
    }
}

/// One matching draw, before the decision whether to record it.
#[derive(Clone, Debug)]
pub(crate) struct DrawSeen {
    /// The operation that records it, set by the planner.
    pub(crate) op: u64,
    /// Its line in a list of pipelines to record single draws of.
    pub(crate) listed: Option<usize>,
    /// The title's frame number when it was recorded; it may change between the passes of one frame.
    pub(crate) frame: u64,
    pub(crate) role: PairRole,
    pub(crate) family: MeshFamily,
    pub(crate) pipeline: u64,
    /// It indexes the resource heap, so the slots it touches must be learned first.
    pub(crate) needs_probe: bool,
    pub(crate) key: DrawKey,
}

pub(super) fn side(role: PairRole) -> usize {
    usize::from(role == PairRole::Gbuffer)
}

/// How far the frame numbers of one frame's two draws may be apart: the title may begin its next frame while it records this one.
pub(super) const PARTNER_FRAMES: u64 = 1;

/// Whether two draws may be of one frame; `strict` asks for the same camera data, else the same frame number is enough.
/// A camera at rest looks the same in every frame, so the frame they are submitted in decides later.
pub(super) fn same_frame(a: &DrawSeen, b: &DrawSeen, strict: bool) -> bool {
    let (p, g) = if a.role == PairRole::Prepass { (a, b) } else { (b, a) };
    a.frame.abs_diff(b.frame) <= PARTNER_FRAMES && (p.key.shares_view(&g.key) || (!strict && a.frame == b.frame))
}

/// Whether two draws show the same instance of their mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Instance {
    /// No other draw shows the mesh, and their data does not differ.
    Only,
    /// Other draws do, but only these two read some instance data.
    Told,
    /// They read different instance data.
    Other,
    Ambiguous,
}

/// Compares two draws of one mesh with `rivals`, the other draws seen; those of another frame, depth target or mesh do not count.
pub(super) fn instance_of<'a>(a: &DrawSeen, b: &DrawSeen, rivals: impl Iterator<Item = &'a DrawSeen>) -> Instance {
    let (one, two) = (&a.key.instances, &b.key.instances);
    let mut shared: Vec<u64> = one.iter().copied().filter(|i| two.contains(i)).collect();
    if shared.is_empty() && !one.is_empty() && !two.is_empty() {
        return Instance::Other;
    }
    let mesh: Vec<u64> = a.key.meshes.iter().copied().filter(|m| b.key.meshes.contains(m)).collect();
    let mut several = false;
    for r in rivals.filter(|r| r.op != a.op && r.op != b.op) {
        let same_side = if r.role == a.role { a } else { b };
        if r.frame != same_side.frame || r.key.depth_target != a.key.depth_target || !mesh.iter().all(|m| r.key.meshes.contains(m)) {
            continue;
        }
        several = true;
        shared.retain(|i| !r.key.instances.contains(i));
    }
    match (several, shared.is_empty()) {
        (false, _) => Instance::Only,
        (true, false) => Instance::Told,
        (true, true) => Instance::Ambiguous,
    }
}

/// A buffer more draws of one frame and pass than this bind is no mesh.
const MAX_DRAWS_PER_MESH: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Match {
    pub(super) prepass: usize,
    pub(super) gbuffer: usize,
    /// The addresses only this mesh has.
    pub(super) meshes: Vec<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Loose {
    NoPartner,
    Ambiguous,
}

struct Candidate {
    draw: usize,
    /// Prepass draws times g-buffer draws of the frame that bind the rarest shared buffer; 1 is this pair alone.
    weight: usize,
    meshes: Vec<u64>,
    instance: Instance,
}

/// The one candidate a draw can only belong to: alone on its buffer, else alone in sharing the instance data.
fn pick(mut candidates: Vec<Candidate>) -> Option<Candidate> {
    let least = candidates.iter().map(|c| c.weight).min()?;
    candidates.retain(|c| c.weight == least && matches!(c.instance, Instance::Only | Instance::Told));
    (candidates.len() == 1).then(|| candidates.remove(0))
}

/// The draws of each buffer by frame number and pass; a list one longer than [`MAX_DRAWS_PER_MESH`] is cut there and says "too many".
struct ByMesh(std::collections::HashMap<(u64, u64), [Vec<usize>; 2]>);

impl ByMesh {
    fn new(draws: &[DrawSeen]) -> Self {
        let mut map: std::collections::HashMap<(u64, u64), [Vec<usize>; 2]> = std::collections::HashMap::new();
        for (i, d) in draws.iter().enumerate() {
            for &m in &d.key.meshes {
                let list = &mut map.entry((m, d.frame)).or_default()[side(d.role)];
                if list.len() <= MAX_DRAWS_PER_MESH {
                    list.push(i);
                }
            }
        }
        Self(map)
    }

    /// `None` if there are too many.
    fn draws(&self, mesh: u64, frame: u64, side: usize) -> Option<&[usize]> {
        let list = self.0.get(&(mesh, frame)).map_or(&[][..], |sides| &sides[side]);
        (list.len() <= MAX_DRAWS_PER_MESH).then_some(list)
    }
}

/// Pairs the draws of a few frames; the second list says why each remaining draw has no partner.
/// Each draw is compared with at most [`MAX_DRAWS_PER_MESH`] others per buffer and frame number.
pub(super) fn match_draws(draws: &[DrawSeen], strict: bool) -> (Vec<Match>, Vec<(usize, Loose)>) {
    let by_mesh = ByMesh::new(draws);
    let linked = |a: usize, b: usize| {
        let (a, b) = (&draws[a], &draws[b]);
        a.key.depth_target == b.key.depth_target && same_frame(a, b, strict)
    };
    // The partners of the nearest frame number that has any.
    let partners = |i: usize, m: u64| -> Option<Vec<usize>> {
        let (d, other) = (&draws[i], 1 - side(draws[i].role));
        for away in 0..=PARTNER_FRAMES {
            let mut found = Vec::new();
            let frames = [Some(d.frame + away), d.frame.checked_sub(away).filter(|_| away > 0)];
            for frame in frames.into_iter().flatten() {
                found.extend(by_mesh.draws(m, frame, other)?.iter().copied().filter(|&p| linked(i, p)));
            }
            if !found.is_empty() {
                return Some(found);
            }
        }
        None
    };
    let candidates = |i: usize| -> Vec<Candidate> {
        let mut out: Vec<Candidate> = Vec::new();
        for &m in &draws[i].key.meshes {
            let Some(partners) = partners(i, m) else { continue };
            let Some(own) = by_mesh.draws(m, draws[i].frame, side(draws[i].role)) else { continue };
            let weight = partners.len() * own.iter().filter(|&&p| linked(p, partners[0])).count();
            for &p in &partners {
                match out.iter_mut().find(|c| c.draw == p) {
                    Some(c) if c.weight == weight => c.meshes.push(m),
                    Some(c) if c.weight < weight => {}
                    slot => {
                        let rivals = own.iter().chain(&partners).map(|&r| &draws[r]);
                        let new = Candidate { draw: p, weight, meshes: vec![m], instance: instance_of(&draws[i], &draws[p], rivals) };
                        match slot {
                            Some(c) => *c = new,
                            None => out.push(new),
                        }
                    }
                }
            }
        }
        out
    };
    let mut had_candidate = vec![false; draws.len()];
    let picked: Vec<Option<Candidate>> = (0..draws.len())
        .map(|i| {
            let c = candidates(i);
            had_candidate[i] = !c.is_empty();
            pick(c)
        })
        .collect();
    let mut matches = Vec::new();
    let mut loose = Vec::new();
    for (i, c) in picked.iter().enumerate() {
        let mutual = c.as_ref().filter(|c| picked[c.draw].as_ref().is_some_and(|back| back.draw == i));
        match mutual {
            Some(c) if draws[i].role == PairRole::Prepass => {
                matches.push(Match { prepass: i, gbuffer: c.draw, meshes: c.meshes.clone() });
            }
            Some(_) => {}
            None => loose.push((i, if had_candidate[i] { Loose::Ambiguous } else { Loose::NoPartner })),
        }
    }
    (matches, loose)
}
