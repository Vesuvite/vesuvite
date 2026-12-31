//! Generated contents for a vertex buffer the capture lost, and other cameras; the same for both draws of a pair and always named in the report.

use std::collections::BTreeSet;

use vesuvite_perf_format::v1::{self, BindingSourceKind};

/// `<root slot>.<table slot>.<bytes>[.<seed>]`: that table buffer holds random floats in -1..1 instead of what was captured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Generated {
    root_slot: u32,
    table_slot: u32,
    bytes: usize,
    seed: u64,
}

fn number(raw: &str) -> Option<u64> {
    raw.strip_prefix("0x").map_or_else(|| raw.parse().ok(), |hex| u64::from_str_radix(hex, 16).ok())
}

pub fn parse_generated(raw: &str) -> Result<Vec<Generated>, String> {
    let one = |token: &str| {
        let parts: Vec<u64> = token.split('.').map(number).collect::<Option<_>>()?;
        let (&[root, table, bytes], seed) = (parts.first_chunk::<3>()?, parts.get(3).copied().unwrap_or(1));
        let fits = (4..=1 << 30).contains(&bytes) && bytes % 4 == 0 && parts.len() <= 4;
        fits.then_some(Generated { root_slot: u32::try_from(root).ok()?, table_slot: u32::try_from(table).ok()?, bytes: bytes as usize, seed })
    };
    raw.split(',')
        .map(str::trim)
        .map(|t| one(t).ok_or_else(|| format!("{t:?} is not <root slot>.<table slot>.<bytes>[.<seed>] with a multiple of 4 bytes")))
        .collect()
}

/// splitmix64
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// In `-1..1`.
    fn signed(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// How far neighbouring vertices of a character lie apart, and half the size of one, in metres.
const STEP: f32 = 0.015;
const HALF_BODY: [f32; 3] = [0.4, 0.4, 0.95];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    /// Any point of a 2 m cube: large triangles.
    Uniform,
    /// Each vertex a step away from the last, inside a body-sized box: triangles as small as a character's.
    Walk,
}

impl Generated {
    pub fn contents(&self, set: u64, fill: Fill) -> Vec<u8> {
        let mut r = Random(self.seed.wrapping_add(set.wrapping_mul(0x1000_0000_01b3)));
        let mut at = HALF_BODY.map(|h| r.signed() * h);
        let value = |i: usize| match fill {
            Fill::Uniform => r.signed(),
            Fill::Walk => {
                let (c, half) = (i % 3, HALF_BODY[i % 3]);
                let next = at[c] + r.signed() * STEP;
                at[c] = if next.abs() > half { at[c] } else { next };
                at[c]
            }
        };
        (0..self.bytes / 4).map(value).flat_map(f32::to_le_bytes).collect()
    }

    /// Points the buffer at `blob` in `sample`, whose geometry stage must already bind it.
    fn apply(&self, sample: &mut v1::PipelineInputSample, blob: &v1::PipelineInputBlob) -> Result<(), String> {
        let is_table = |b: &&mut v1::BoundResourceInput| {
            b.source == BindingSourceKind::TableSrv as i32 && (b.root_slot, b.table_slot_offset) == (self.root_slot, self.table_slot)
        };
        let mut hits = sample.bindings.iter_mut().filter(is_table);
        let (Some(b), None) = (hits.next(), hits.next()) else {
            return Err(format!("no single buffer at table slot {}.{:#x} to generate", self.root_slot, self.table_slot));
        };
        b.byte_len = blob.byte_len;
        b.blob_sha256 = blob.sha256.clone();
        Ok(())
    }
}

pub fn camera_offset(raw: &str) -> Option<usize> {
    number(raw).filter(|n| n % 4 == 0).and_then(|n| usize::try_from(n).ok())
}

/// One set of generated inputs, the same for both draws of a pair.
pub struct DataSet<'a> {
    pub generated: &'a [Generated],
    /// Byte offset of `clip = x * row0 + y * row1 + z * row2 + row3` in the constant buffer both draws bind.
    pub camera: Option<usize>,
    pub index: usize,
}

impl DataSet<'_> {
    fn fill(&self) -> Fill {
        if self.index.is_multiple_of(4) { Fill::Uniform } else { Fill::Walk }
    }

    /// Rewrites both draws and returns the new contents; `known` holds the captured ones.
    pub fn apply(
        &self,
        prepass: &mut v1::PipelineInputSample,
        gbuffer: &mut v1::PipelineInputSample,
        known: &[v1::PipelineInputBlob],
    ) -> Result<Vec<v1::PipelineInputBlob>, String> {
        let mut out = Vec::new();
        for g in self.generated {
            let blob = v1::PipelineInputBlob::from_bytes(g.contents(self.index as u64, self.fill()));
            g.apply(prepass, &blob)?;
            g.apply(gbuffer, &blob)?;
            out.push(blob);
        }
        if let Some(offset) = self.camera.filter(|_| self.index > 0) {
            out.push(self.move_camera(offset, prepass, gbuffer, known)?);
        }
        Ok(out)
    }

    fn move_camera(
        &self,
        offset: usize,
        prepass: &mut v1::PipelineInputSample,
        gbuffer: &mut v1::PipelineInputSample,
        known: &[v1::PipelineInputBlob],
    ) -> Result<v1::PipelineInputBlob, String> {
        let is_constants = |b: &v1::BoundResourceInput| {
            [BindingSourceKind::TableCbv, BindingSourceKind::RootCbv].iter().any(|&k| b.source == k as i32) && b.byte_len >= offset as u64 + 64
        };
        let hashes = |s: &v1::PipelineInputSample| -> BTreeSet<Vec<u8>> { s.bindings.iter().filter(|b| is_constants(b)).map(|b| b.blob_sha256.clone()).collect() };
        let shared: Vec<Vec<u8>> = hashes(prepass).intersection(&hashes(gbuffer)).cloned().collect();
        let [sha] = shared.as_slice() else { return Err(format!("{} constant buffers with a matrix at {offset:#x} are shared, not one", shared.len())) };
        let old = known.iter().find(|b| b.sha256 == *sha).ok_or("the shared constant buffer is not stored in the capture file")?;
        let mut data = old.data.clone();
        let matrix = &mut data[offset..offset + 64];
        let rows: [[f32; 4]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| f32::from_le_bytes(matrix[r * 16 + c * 4..][..4].try_into().expect("4 bytes"))));
        for (at, v) in moved(rows, &mut Random(0xca3e_0000 + self.index as u64)).ok_or("the camera matrix has no forward direction")?.as_flattened().iter().enumerate() {
            matrix[at * 4..at * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let blob = v1::PipelineInputBlob::from_bytes(data);
        for s in [prepass, gbuffer] {
            s.bindings.iter_mut().filter(|b| b.blob_sha256 == *sha).for_each(|b| b.blob_sha256 = blob.sha256.clone());
        }
        Ok(blob)
    }
}

/// `rows` seen after the mesh was turned up to about 30 degrees and moved up to 6 m ahead.
fn moved(rows: [[f32; 4]; 4], r: &mut Random) -> Option<[[f32; 4]; 4]> {
    let forward = [rows[0][3], rows[1][3], rows[2][3]];
    let length = forward.iter().map(|v| v * v).sum::<f32>().sqrt();
    if !(length.is_finite() && length > 0.0) {
        return None;
    }
    let [a, b, c] = [r.signed() * 0.5, r.signed() * 0.5, r.signed() * 0.5];
    let ((sa, ca), (sb, cb), (sc, cc)) = (a.sin_cos(), b.sin_cos(), c.sin_cos());
    let turn = [[cb * cc, cb * sc, -sb], [sa * sb * cc - ca * sc, sa * sb * sc + ca * cc, sa * cb], [ca * sb * cc + sa * sc, ca * sb * sc - sa * cc, ca * cb]];
    let ahead = (r.signed() + 1.0) * 3.0;
    let shift: [f32; 3] = std::array::from_fn(|i| forward[i] / length * ahead + r.signed() * 0.1 * ahead);
    let mix = |k: [f32; 3], base: [f32; 4]| std::array::from_fn(|col| base[col] + (0..3).map(|j| k[j] * rows[j][col]).sum::<f32>());
    Some([mix(turn[0], [0.0; 4]), mix(turn[1], [0.0; 4]), mix(turn[2], [0.0; 4]), mix(shift, rows[3])])
}
