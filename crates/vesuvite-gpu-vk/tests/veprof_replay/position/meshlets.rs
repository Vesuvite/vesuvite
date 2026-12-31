//! Which meshlet each workgroup of a mesh draw shows, so that two passes with their own culling lists compare vertex for vertex.

use std::collections::BTreeMap;

use serde::Serialize;
use vesuvite_perf_format::ValidatedPipelineInputs;
use vesuvite_perf_format::v1::{self, BindingSourceKind, ShaderStageKind};

use super::compare::Row;

/// Root constant of the title's mesh shaders: this bit says workgroup n shows entry n of a list, not meshlet n.
const HAS_LIST: u32 = 1 << 28;
/// Heap slot of the list.
const LIST_SLOT: u32 = 0x3ff;
const DXGI_R32_UINT: u32 = 42;

/// The meshlet of each of `groups` workgroups, or `None` for a draw that shows meshlet n in workgroup n.
pub fn listed_meshlets(sample: &v1::PipelineInputSample, blobs: &ValidatedPipelineInputs<'_>, groups: u32) -> Result<Option<Vec<u32>>, String> {
    let Some(stage) = sample.stages.iter().find(|s| s.stage == ShaderStageKind::Mesh as i32) else { return Ok(None) };
    let list_of = |v: u32| {
        sample.bindings.iter().find(|b| {
            b.source == BindingSourceKind::ResourceHeap as i32 && b.stage == stage.stage && b.table_slot_offset == v & LIST_SLOT && b.dxgi_format == DXGI_R32_UINT
        })
    };
    let mut found: Vec<(u32, &v1::BoundResourceInput)> =
        stage.user_data.iter().filter(|&&v| v & HAS_LIST != 0).filter_map(|&v| Some((v, list_of(v)?))).collect();
    found.dedup_by_key(|f| f.0);
    let (constant, list) = match found.as_slice() {
        [] => return Ok(None),
        &[one] => one,
        many => return Err(format!("{} root constants could name the meshlet list", many.len())),
    };
    let bytes = blobs.read_blob(&list.blob_sha256).map_err(|e| e.to_string())?.ok_or("the meshlet list has no contents")?;
    let first = 16 * (constant >> 10 & 0x1_ffff) as usize;
    (0..groups as usize)
        .map(|g| {
            let at = (first + g) * 4;
            let word = bytes.get(at..at + 4).ok_or_else(|| format!("workgroup {g} reads past the meshlet list"))?;
            // The shader takes the low half.
            Ok(u32::from_le_bytes(word.try_into().expect("4 bytes")) & 0xffff)
        })
        .collect::<Result<Vec<u32>, String>>()
        .map(Some)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct MeshletReport {
    /// The passes' own lists say which meshlet a workgroup shows; else workgroup n of both is taken for the same one.
    pub by_list: bool,
    pub shared: usize,
    pub only_prepass: usize,
    pub only_gbuffer: usize,
}

impl MeshletReport {
    pub fn same_set(&self) -> bool {
        self.only_prepass == 0 && self.only_gbuffer == 0
    }
}

pub struct Aligned {
    pub prepass: Vec<Row>,
    pub gbuffer: Vec<Row>,
    /// The meshlet of each block of rows.
    pub ids: Vec<u32>,
    pub report: MeshletReport,
}

/// The rows of the meshlets both draws show, in one order; `per_group` rows make one workgroup.
pub fn align(prepass: &[Row], gbuffer: &[Row], per_group: usize, prepass_ids: &[u32], gbuffer_ids: &[u32]) -> Result<Aligned, String> {
    for (rows, ids) in [(prepass, prepass_ids), (gbuffer, gbuffer_ids)] {
        if rows.len() != ids.len() * per_group {
            return Err(format!("{} vertex rows for {} workgroups of {per_group}", rows.len(), ids.len()));
        }
    }
    let mut places: BTreeMap<u32, [Vec<usize>; 2]> = BTreeMap::new();
    for (side, ids) in [prepass_ids, gbuffer_ids].into_iter().enumerate() {
        for (group, &id) in ids.iter().enumerate() {
            places.entry(id).or_default()[side].push(group);
        }
    }
    let mut out = Aligned { prepass: Vec::new(), gbuffer: Vec::new(), ids: Vec::new(), report: MeshletReport::default() };
    let rows_of = |rows: &[Row], group: usize| rows[group * per_group..(group + 1) * per_group].to_vec();
    for (id, [p, g]) in places {
        let shared = p.len().min(g.len());
        out.report.shared += shared;
        out.report.only_prepass += p.len() - shared;
        out.report.only_gbuffer += g.len() - shared;
        for (&a, &b) in p.iter().zip(&g) {
            out.prepass.extend(rows_of(prepass, a));
            out.gbuffer.extend(rows_of(gbuffer, b));
            out.ids.push(id);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use vesuvite_perf_format::{ReadCapture, StringTable, validate_pipeline_inputs};

    use super::*;

    fn capture(constant: u32, list: &[u32]) -> ReadCapture {
        let blob = v1::PipelineInputBlob::from_bytes(list.iter().flat_map(|v| v.to_le_bytes()).collect());
        let mesh = ShaderStageKind::Mesh as i32;
        let bound = v1::BoundResourceInput {
            stage: mesh,
            source: BindingSourceKind::ResourceHeap as i32,
            resource_kind: v1::ResourceKind::Buffer as i32,
            table_slot_offset: 0x96,
            dxgi_format: DXGI_R32_UINT,
            byte_len: blob.byte_len,
            blob_sha256: blob.sha256.clone(),
            ..Default::default()
        };
        let sample = v1::PipelineInputSample {
            pipeline_id: 1,
            pipeline_name_id: 1,
            dispatch_kind: v1::DispatchKind::DispatchMesh as i32,
            pass_captured_bytes: blob.byte_len,
            stages: vec![v1::StageInputSnapshot { stage: mesh, shader_hash_id: 1, user_data: vec![0x40, constant], ..Default::default() }],
            bindings: vec![bound],
            ..Default::default()
        };
        let capture = v1::Capture { strings: vec![v1::StringEntry { id: 1, value: "mesh".into() }], input_blobs: vec![blob], pipeline_inputs: vec![sample], ..Default::default() };
        ReadCapture { capture, strings: StringTable::new(), truncated: false, finished: true, salvaged_fields: 0 }
    }

    fn meshlets(read: &ReadCapture, groups: u32) -> Result<Option<Vec<u32>>, String> {
        let blobs = validate_pipeline_inputs(&read.capture).expect("a valid capture");
        listed_meshlets(&read.capture.pipeline_inputs[0], &blobs, groups)
    }

    #[test]
    fn a_workgroup_shows_the_meshlet_its_list_entry_names() {
        let mut list = vec![0u32; 40];
        list[16..19].copy_from_slice(&[7, 0x0005_0003, 9]);
        let constant = HAS_LIST | 1 << 10 | 0x96;
        let read = capture(constant, &list);
        assert_eq!(meshlets(&read, 3), Ok(Some(vec![7, 3, 9])));
        assert!(meshlets(&read, 30).unwrap_err().contains("past the meshlet list"));
        assert_eq!(meshlets(&capture(constant & !HAS_LIST, &list), 3), Ok(None), "the shader counts meshlets itself");
        assert_eq!(meshlets(&capture(HAS_LIST | 0x97, &list), 3), Ok(None), "no such list was captured");
    }

    #[test]
    fn rows_are_compared_by_meshlet_whatever_their_order() {
        let rows = |ids: &[u32]| -> Vec<Row> { ids.iter().flat_map(|&id| [Some([id, 0, 0, 0]), Some([id, 1, 0, 0])]).collect() };
        let (p, g) = ([4, 2, 9], [9, 4, 5]);
        let a = align(&rows(&p), &rows(&g), 2, &p, &g).unwrap();
        assert_eq!((a.ids.as_slice(), &a.prepass), ([4, 9].as_slice(), &a.gbuffer));
        assert_eq!(a.prepass, rows(&[4, 9]));
        assert_eq!(a.report, MeshletReport { by_list: false, shared: 2, only_prepass: 1, only_gbuffer: 1 });
        assert!(!a.report.same_set());
        assert!(align(&rows(&p), &rows(&g), 3, &p, &g).is_err());
    }
}
