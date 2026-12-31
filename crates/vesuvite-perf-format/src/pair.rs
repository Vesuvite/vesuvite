//! Which shaders draw a mesh into the depth prepass and into the g-buffer, and which meshes a pair capture wants.

use std::collections::HashMap;
use std::path::Path;

use crate::draw_list::DrawList;
use crate::shader_name::shader_family_name;
use crate::v1::{self, PairRole};

/// `characters`, `skinned`, `objects`, `all`, several of them joined by commas, or the path of a list that [`PairList::render`] wrote.
pub const CAPTURE_PAIRS_ENV: &str = "VSV_CAPTURE_PAIRS";
const PRESETS: &str = "characters, skinned, objects, all";
const LIST_HEADER: &str = "vesuvite-capture-pairs 1";

/// Shadow maps and mirrors: another camera, so never the partner of a g-buffer draw. `LinearDepth` and `DepthSkin` fill shadow maps.
const OTHER_VIEW: [&str; 6] = ["CascadeShadow", "Cascade_", "Mirror", "Reflection", "LinearDepth", "DepthSkin"];
const PREPASS: &str = "PositionOnly";
const GBUFFER_PIXEL: [&str; 2] = ["Deferred", "GBuffer"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MeshFamily {
    /// People and animals.
    Characters,
    /// Other meshes with bones: vehicles, weapons, props.
    Skinned,
    Objects,
}

impl MeshFamily {
    const ALL: [Self; 3] = [Self::Characters, Self::Skinned, Self::Objects];

    pub fn label(self) -> &'static str {
        match self {
            Self::Characters => "characters",
            Self::Skinned => "skinned",
            Self::Objects => "objects",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|f| f.label() == raw)
    }

    /// The family of a vertex or mesh shader by its title name.
    pub fn of_geometry(name: &str) -> Option<Self> {
        let family = shader_family_name(name);
        if OTHER_VIEW.iter().any(|v| family.contains(v)) {
            return None;
        }
        if family.contains("PedTransform") {
            Some(Self::Characters)
        } else if family.contains("TransformSkin") {
            Some(Self::Skinned)
        } else if family.contains("_Transform") {
            Some(Self::Objects)
        } else {
            None
        }
    }
}

pub fn is_prepass_geometry(name: &str) -> bool {
    MeshFamily::of_geometry(name).is_some() && shader_family_name(name).contains(PREPASS)
}

pub fn is_gbuffer_pixel(name: &str) -> bool {
    let family = shader_family_name(name);
    GBUFFER_PIXEL.iter().any(|p| family.contains(p)) && !OTHER_VIEW.iter().any(|v| family.contains(v))
}

/// What a listed shader does; a g-buffer draw needs both a `Geometry` and a `Pixel` entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Listed {
    Prepass(MeshFamily),
    Geometry(MeshFamily),
    Pixel,
}

fn listed(name: &str) -> Option<Listed> {
    match MeshFamily::of_geometry(name) {
        _ if name.starts_with("PS_") => is_gbuffer_pixel(name).then_some(Listed::Pixel),
        Some(family) if is_prepass_geometry(name) => Some(Listed::Prepass(family)),
        Some(family) => Some(Listed::Geometry(family)),
        None => None,
    }
}

/// The shaders pairs are made of, by hash; for a run whose shaders carry no names.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PairList {
    shaders: HashMap<u64, Listed>,
}

impl PairList {
    pub fn from_names<'a>(names: impl IntoIterator<Item = (u64, &'a str)>, selection: &PairSelection) -> Self {
        let wanted = |l: &Listed| match l {
            Listed::Prepass(f) | Listed::Geometry(f) => selection.families.contains(f),
            Listed::Pixel => true,
        };
        Self { shaders: names.into_iter().filter_map(|(h, n)| Some((h, listed(n).filter(wanted)?))).collect() }
    }

    pub fn len(&self) -> usize {
        self.shaders.len()
    }

    pub fn is_empty(&self) -> bool {
        self.shaders.is_empty()
    }

    /// One shader per line, `<hash> prepass|geometry <family>` or `<hash> pixel`, sorted.
    pub fn render(&self) -> String {
        let mut lines: Vec<String> = self
            .shaders
            .iter()
            .map(|(hash, l)| match l {
                Listed::Prepass(f) => format!("{hash:016x} prepass {}\n", f.label()),
                Listed::Geometry(f) => format!("{hash:016x} geometry {}\n", f.label()),
                Listed::Pixel => format!("{hash:016x} pixel\n"),
            })
            .collect();
        lines.sort();
        format!("{LIST_HEADER}\n{}", lines.concat())
    }

    pub fn parse(text: &str) -> Result<Self, String> {
        let mut lines = text.lines().map(str::trim);
        if lines.next() != Some(LIST_HEADER) {
            return Err(format!("the first line is not \"{LIST_HEADER}\""));
        }
        let mut shaders = HashMap::new();
        for line in lines.filter(|l| !l.is_empty()) {
            let words: Vec<&str> = line.split_whitespace().collect();
            let hash = words[0];
            let entry = match words[1..] {
                ["prepass", f] => MeshFamily::parse(f).map(Listed::Prepass),
                ["geometry", f] => MeshFamily::parse(f).map(Listed::Geometry),
                ["pixel"] => Some(Listed::Pixel),
                _ => None,
            };
            let hash = (hash.len() == 16).then(|| u64::from_str_radix(hash, 16).ok()).flatten();
            let (Some(hash), Some(entry)) = (hash, entry) else {
                return Err(format!("{line:?} is not \"<16-digit hash> prepass|geometry <family>\" or \"<hash> pixel\""));
            };
            shaders.insert(hash, entry);
        }
        if shaders.is_empty() {
            return Err("the list names no shader".to_owned());
        }
        Ok(Self { shaders })
    }
}

/// One shader stage of a draw as the selection sees it.
#[derive(Clone, Copy, Debug)]
pub struct StageId<'a> {
    pub hash: u64,
    pub name: Option<&'a str>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairSelection {
    label: String,
    families: Vec<MeshFamily>,
    list: Option<PairList>,
    draws: Option<DrawList>,
}

impl PairSelection {
    /// `raw` as given to [`CAPTURE_PAIRS_ENV`]; `read` loads a list file.
    pub fn parse_with(raw: &str, read: impl FnOnce(&Path) -> std::io::Result<String>) -> Result<Self, String> {
        let raw = raw.trim();
        if raw.contains('/') {
            let text = read(Path::new(raw)).map_err(|e| format!("{raw}: {e}"))?;
            if DrawList::is_header(&text) {
                let draws = DrawList::parse(&text).map_err(|e| format!("{raw}: {e}"))?;
                return Ok(Self { label: raw.to_owned(), families: Vec::new(), list: None, draws: Some(draws) });
            }
            let list = PairList::parse(&text).map_err(|e| format!("{raw}: {e}"))?;
            return Ok(Self { label: raw.to_owned(), families: MeshFamily::ALL.to_vec(), list: Some(list), draws: None });
        }
        let mut families = Vec::new();
        for token in raw.split(',').map(|t| t.trim().to_ascii_lowercase()).filter(|t| !t.is_empty()) {
            let add: &[MeshFamily] = match MeshFamily::parse(&token) {
                Some(MeshFamily::Characters) => &[MeshFamily::Characters],
                Some(MeshFamily::Skinned) => &[MeshFamily::Skinned],
                Some(MeshFamily::Objects) => &[MeshFamily::Objects],
                None if token == "all" => &MeshFamily::ALL,
                None => return Err(format!("{token:?} is none of {PRESETS}, and no path to a list (a path contains '/')")),
            };
            for &family in add {
                if !families.contains(&family) {
                    families.push(family);
                }
            }
        }
        if families.is_empty() {
            return Err(format!("expected {PRESETS}, or the path of a list"));
        }
        let label = families.iter().map(|f: &MeshFamily| f.label()).collect::<Vec<_>>().join(",");
        Ok(Self { label, families, list: None, draws: None })
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        Self::parse_with(raw, |p| std::fs::read_to_string(p))
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    /// The pipelines to record single draws of, instead of pairs.
    pub fn draws(&self) -> Option<&DrawList> {
        self.draws.as_ref()
    }

    /// Whether it is a list of shaders for pairs.
    pub fn is_list(&self) -> bool {
        self.list.is_some()
    }

    /// The wanted families, the most wanted first.
    pub fn families(&self) -> &[MeshFamily] {
        &self.families
    }

    /// What a draw with these stages is to the selection, and its family.
    pub fn classify(&self, geometry: StageId<'_>, pixel: Option<StageId<'_>>) -> Option<(PairRole, MeshFamily)> {
        let of = |s: StageId<'_>| match &self.list {
            Some(list) => list.shaders.get(&s.hash).copied(),
            None => s.name.and_then(listed),
        };
        let (role, family) = match of(geometry)? {
            Listed::Prepass(family) => (PairRole::Prepass, family),
            Listed::Geometry(family) if pixel.and_then(of) == Some(Listed::Pixel) => (PairRole::Gbuffer, family),
            Listed::Geometry(_) | Listed::Pixel => return None,
        };
        self.families.contains(&family).then_some((role, family))
    }
}

/// What makes one recorded pair good or bad, as [`judge_pairs`] finds it in a file.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct JudgedPair {
    pub pair_id: u64,
    pub mesh_gpu_va: u64,
    /// Sample positions in the capture.
    pub prepass: Option<usize>,
    pub gbuffer: Option<usize>,
    /// Empty for a pair both draws of which can be replayed and compared.
    pub problems: Vec<String>,
    /// The pixel stage lost inputs: positions and depth compare, colours do not.
    pub geometry_only: bool,
    /// Shared buffers whose contents differ between the draws, which is normal for memory other meshes use too.
    pub changed_buffers: usize,
    /// The passes show different numbers of the mesh's meshlets; those in both can be compared.
    pub other_meshlets: bool,
}

const MESH_STAGES: [v1::ShaderStageKind; 2] = [v1::ShaderStageKind::Vertex, v1::ShaderStageKind::Mesh];

fn is_geometry(stage: i32) -> bool {
    MESH_STAGES.iter().any(|&k| k as i32 == stage)
}

fn blobs_of(sample: &v1::PipelineInputSample, want: impl Fn(v1::BindingSourceKind) -> bool) -> Vec<&[u8]> {
    let source = |b: &v1::BoundResourceInput| v1::BindingSourceKind::try_from(b.source).unwrap_or_default();
    let mut out: Vec<&[u8]> = sample
        .bindings
        .iter()
        .filter(|b| is_geometry(b.stage) && want(source(b)) && !b.blob_sha256.is_empty())
        .map(|b| b.blob_sha256.as_slice())
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// The unsupported bindings that keep a draw's geometry from being replayed.
pub fn lost_geometry(sample: &v1::PipelineInputSample) -> usize {
    sample.unsupported_bindings.iter().filter(|u| is_geometry(u.stage) && !is_depth_contents(u.source)).count()
}

pub fn is_depth_contents(source: i32) -> bool {
    source == v1::BindingSourceKind::DepthBeforeDraw as i32
}

/// Whether two draws do the same work: the same call and the same indirect records.
pub fn same_work(a: &v1::PipelineInputSample, b: &v1::PipelineInputSample) -> bool {
    use v1::BindingSourceKind::{IndirectArgs, IndirectCount};
    let records = |s| blobs_of(s, |k| matches!(k, IndirectArgs | IndirectCount));
    a.dispatch_kind == b.dispatch_kind && a.dispatch_args == b.dispatch_args && records(a) == records(b)
}

/// Whether the draws can be compared although their work differs: each pass culls a mesh into its own meshlet list.
pub fn both_draw_meshlets(a: &v1::PipelineInputSample, b: &v1::PipelineInputSample) -> bool {
    use v1::DispatchKind::{DispatchMesh, DispatchMeshIndirect};
    a.dispatch_kind == b.dispatch_kind && matches!(a.dispatch_kind(), DispatchMesh | DispatchMeshIndirect)
}

/// Whether the g-buffer draw reads the prepass draw's largest constant buffer with equal contents: it holds the camera of the frame.
pub fn same_view(prepass: &v1::PipelineInputSample, gbuffer: &v1::PipelineInputSample) -> bool {
    use v1::BindingSourceKind::{RootCbv, TableCbv};
    let constants = |s: &'_ v1::PipelineInputSample| -> Vec<(u64, Vec<u8>)> {
        let is = |b: &&v1::BoundResourceInput| is_geometry(b.stage) && [TableCbv as i32, RootCbv as i32].contains(&b.source) && !b.blob_sha256.is_empty();
        s.bindings.iter().filter(is).map(|b| (b.byte_len, b.blob_sha256.clone())).collect()
    };
    let theirs = constants(gbuffer);
    constants(prepass).into_iter().max().is_some_and(|camera| theirs.contains(&camera))
}

/// Up to this size a buffer holds the data of one instance, not a mesh.
pub const MAX_INSTANCE_BYTES: u64 = 1024;
/// The title's root parameter 0 is its table of all global buffers, the same for every mesh.
pub const GLOBAL_TABLE_ROOT: u32 = 0;

/// Whether the draws read different instances: both have small buffers in tables of their own, and none is the same.
pub fn other_instance(a: &v1::PipelineInputSample, b: &v1::PipelineInputSample) -> bool {
    let small = |s: &'_ v1::PipelineInputSample| -> Vec<Vec<u8>> {
        let is = |b: &&v1::BoundResourceInput| {
            is_geometry(b.stage)
                && b.source == v1::BindingSourceKind::TableSrv as i32
                && b.resource_kind == v1::ResourceKind::Buffer as i32
                && b.root_slot != GLOBAL_TABLE_ROOT
                && (1..=MAX_INSTANCE_BYTES).contains(&b.byte_len)
                && !b.blob_sha256.is_empty()
        };
        s.bindings.iter().filter(is).map(|b| b.blob_sha256.clone()).collect()
    };
    let (a, b) = (small(a), small(b));
    !a.is_empty() && !b.is_empty() && !a.iter().any(|x| b.contains(x))
}

/// Whether the title submitted both draws in one frame, or `None` if the capture does not say.
fn one_frame(a: &v1::PipelineInputSample, b: &v1::PipelineInputSample) -> Option<bool> {
    let frame = |s: &v1::PipelineInputSample| s.pair.as_ref().map(|l| l.title_frame).filter(|&f| f != 0);
    Some(frame(a)? == frame(b)?)
}

/// Buffers both geometry stages read at one address whose contents changed between the two draws.
fn changed_buffers(a: &v1::PipelineInputSample, b: &v1::PipelineInputSample) -> usize {
    let buffers = |s: &v1::PipelineInputSample| -> std::collections::BTreeMap<(u64, u64), Vec<u8>> {
        let is = |b: &&v1::BoundResourceInput| is_geometry(b.stage) && b.resource_kind == v1::ResourceKind::Buffer as i32 && !b.blob_sha256.is_empty();
        s.bindings.iter().filter(is).map(|b| ((b.title_gpu_va, b.byte_len), b.blob_sha256.clone())).collect()
    };
    let theirs = buffers(b);
    buffers(a).iter().filter(|(at, sha)| theirs.get(at).is_some_and(|t| t != *sha)).count()
}

/// Every pair in `samples`, with what is wrong with each.
pub fn judge_pairs(samples: &[v1::PipelineInputSample]) -> Vec<JudgedPair> {
    let mut by_id: std::collections::BTreeMap<u64, JudgedPair> = std::collections::BTreeMap::new();
    for (i, s) in samples.iter().enumerate() {
        let Some(link) = &s.pair else { continue };
        let pair = by_id.entry(link.pair_id).or_insert_with(|| JudgedPair {
            pair_id: link.pair_id,
            mesh_gpu_va: link.mesh_gpu_va,
            prepass: None,
            gbuffer: None,
            problems: Vec::new(),
            geometry_only: false,
            changed_buffers: 0,
            other_meshlets: false,
        });
        let side = match link.role() {
            PairRole::Prepass => &mut pair.prepass,
            PairRole::Gbuffer => &mut pair.gbuffer,
            PairRole::Unspecified => {
                pair.problems.push("a draw has no role".to_owned());
                continue;
            }
        };
        if side.replace(i).is_some() {
            pair.problems.push("the same side was recorded twice".to_owned());
        }
        pair.geometry_only |= link.geometry_only;
        let lost = lost_geometry(s);
        if lost > 0 {
            pair.problems.push(format!("the {} lost {lost} geometry input(s)", link.role().label()));
        }
        if s.graphics_state.is_none() {
            pair.problems.push(format!("the {} has no depth and raster state", link.role().label()));
        }
        if s.raster_area.is_none() {
            pair.problems.push(format!("the {} has no viewport", link.role().label()));
        }
    }
    for pair in by_id.values_mut() {
        match (pair.prepass, pair.gbuffer) {
            (Some(p), Some(g)) => {
                pair.changed_buffers = changed_buffers(&samples[p], &samples[g]);
                let same = same_work(&samples[p], &samples[g]);
                pair.other_meshlets = !same && both_draw_meshlets(&samples[p], &samples[g]);
                if !same && !pair.other_meshlets {
                    pair.problems.push("the two draws do different work".to_owned());
                }
                match one_frame(&samples[p], &samples[g]) {
                    Some(true) => {}
                    Some(false) => pair.problems.push("the two draws are from different frames".to_owned()),
                    None => pair.problems.push("the capture does not say which frame the draws are from".to_owned()),
                }
                if other_instance(&samples[p], &samples[g]) {
                    pair.problems.push("the two draws read different instance data".to_owned());
                }
                if !same_view(&samples[p], &samples[g]) {
                    pair.problems.push("the two draws read different camera data".to_owned());
                }
            }
            _ => pair.problems.push("one draw is missing".to_owned()),
        }
    }
    by_id.into_values().collect()
}

impl PairRole {
    pub fn label(self) -> &'static str {
        match self {
            Self::Unspecified => "draw without a role",
            Self::Prepass => "prepass draw",
            Self::Gbuffer => "g-buffer draw",
        }
    }
}

#[cfg(test)]
#[path = "pair_tests.rs"]
mod tests;
