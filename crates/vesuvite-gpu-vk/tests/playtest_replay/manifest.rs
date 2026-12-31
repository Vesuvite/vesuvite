#![allow(dead_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::{Deserialize, Serialize};
use vesuvite_perf_format::{content_hash, format_hash_hex};

pub const SHADERS_TAG: &[u8; 8] = b"VICPSHD1";
/// Below the home folder.
pub const DEFAULT_SHADERS_PATH: &str =
    ".cache/vesuvite/cache/pipelines/created-shaders.bin";
pub const DEFAULT_SHADERS_JSON_PATH: &str = "/tmp/last_playtest_shaders.json";
pub const DEFAULT_REPLACE_DIR: &str = "/opt/vesuvite-lab/target/shader-replace-spv";
use vesuvite_perf_format::card_rows::CardKind;

const SENTINEL_LIST_START: &str = "list start, before a draw or dispatch";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineKind {
    Compute,
    VertexPixel,
    MeshPixel,
    MeshDepthOnly,
    VertexDepthOnly,
    ReplaceCompute,
    ReplacePixel,
}

impl PipelineKind {
    pub const ALL: [PipelineKind; 7] = [
        PipelineKind::Compute,
        PipelineKind::VertexPixel,
        PipelineKind::MeshPixel,
        PipelineKind::MeshDepthOnly,
        PipelineKind::VertexDepthOnly,
        PipelineKind::ReplaceCompute,
        PipelineKind::ReplacePixel,
    ];

    pub const PLAYTEST_KINDS: [PipelineKind; 5] = [
        PipelineKind::Compute,
        PipelineKind::VertexPixel,
        PipelineKind::MeshPixel,
        PipelineKind::MeshDepthOnly,
        PipelineKind::VertexDepthOnly,
    ];

    pub const REPLACEMENT_KINDS: [PipelineKind; 2] = [
        PipelineKind::ReplaceCompute,
        PipelineKind::ReplacePixel,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::VertexPixel => "vertex_pixel",
            Self::MeshPixel => "mesh_pixel",
            Self::MeshDepthOnly => "mesh_depth_only",
            Self::VertexDepthOnly => "vertex_depth_only",
            Self::ReplaceCompute => "replace_compute",
            Self::ReplacePixel => "replace_pixel",
        }
    }

    pub fn is_replacement(self) -> bool {
        matches!(self, Self::ReplaceCompute | Self::ReplacePixel)
    }

    pub fn is_compute(self) -> bool {
        matches!(self, Self::Compute | Self::ReplaceCompute)
    }

    pub fn is_graphics(self) -> bool {
        !self.is_compute()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaytestEntry {
    pub id: String,
    pub kind: PipelineKind,
    pub label: String,
    pub rank: Option<usize>,
    pub gpu_us_total: u64,
    pub gpu_ms_total: f64,
    pub pct_gpu_time: f64,
    pub invocations: u64,
    pub longest_us: u64,
    pub first_hash: u64,
    pub pixel_hash: Option<u64>,
    pub is_replaced_in_playtest: bool,
    pub replacement_spv_path: Option<String>,
}

#[derive(Debug, Clone)]
pub struct PlaytestManifest {
    pub source_path: String,
    pub total_frames: u64,
    pub total_gpu_us: u64,
    pub layer_entries: Vec<String>,
    pub sentinel_entries: Vec<String>,
    pub entries: Vec<PlaytestEntry>,
    pub replacements: Vec<PlaytestEntry>,
}

pub struct FastCatalogs {
    pub shaders: HashMap<u64, Vec<u8>>,
    pub shaders_sha256: String,
}

pub fn hex16(h: u64) -> String {
    format!("{h:016x}")
}

fn non_empty_env(name: &str) -> Option<String> {
    let val = std::env::var(name).ok()?;
    let trimmed = val.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn parse_hex16(s: &str) -> Result<u64, String> {
    if s.len() != 16 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("expected 16-char hex hash, got {s:?}"));
    }
    u64::from_str_radix(s, 16).map_err(|e| format!("invalid hex hash {s:?}: {e}"))
}

pub fn blake3_shader_hash(bytes: &[u8]) -> u64 {
    let digest = blake3::hash(bytes);
    let prefix: [u8; 8] = digest.as_bytes()[..8].try_into().expect("8-byte prefix");
    u64::from_be_bytes(prefix)
}

pub fn default_shaders_path() -> PathBuf {
    non_empty_env("VSV_CORPUS_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").expect("HOME names the folder of the default shader corpus")).join(DEFAULT_SHADERS_PATH))
}

pub fn replacement_dir() -> PathBuf {
    non_empty_env("VSV_ORACLE_REPLACE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_REPLACE_DIR))
}

impl FastCatalogs {
    pub fn load_from_env() -> Result<Self, String> {
        Self::load(&default_shaders_path())
    }

    pub fn load(shaders_path: &Path) -> Result<Self, String> {
        let data = std::fs::read(shaders_path)
            .map_err(|e| format!("failed to read shader catalog {}: {e}", shaders_path.display()))?;
        Self::from_bytes(&data).map_err(|e| format!("{}: {e}", shaders_path.display()))
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if !data.starts_with(SHADERS_TAG) {
            return Err("invalid shader catalog magic: expected VICPSHD1".into());
        }
        let shaders_sha256 = format_hash_hex(&content_hash(data));
        let mut shaders: HashMap<u64, Vec<u8>> = HashMap::new();
        let mut off = SHADERS_TAG.len();
        while off + 4 <= data.len() {
            let len = u32::from_le_bytes(data[off..off + 4].try_into().expect("4 bytes")) as usize;
            let rec_start = off;
            off += 4;
            let end = off
                .checked_add(len)
                .ok_or_else(|| format!("shader record length overflow at {rec_start:#x}"))?;
            let Some(slice) = data.get(off..end) else {
                return Err(format!(
                    "truncated shader record at {rec_start:#x}: need {len} bytes, have {}",
                    data.len() - off
                ));
            };
            let key = blake3_shader_hash(slice);
            if let Some(existing) = shaders.get(&key) {
                if existing.as_slice() != slice {
                    return Err(format!(
                        "conflicting duplicate shader bytes for hash {}",
                        hex16(key)
                    ));
                }
            } else {
                shaders.insert(key, slice.to_vec());
            }
            off = end;
        }
        if off != data.len() {
            return Err(format!(
                "shader catalog has {} trailing bytes after last record",
                data.len() - off
            ));
        }
        Ok(Self {
            shaders,
            shaders_sha256,
        })
    }

    pub fn get(&self, hash: u64) -> Option<&[u8]> {
        self.shaders.get(&hash).map(Vec::as_slice)
    }
}

#[derive(Debug, Deserialize)]
struct RawTopShadersJson {
    #[serde(default)]
    total_frames: u64,
    #[serde(default)]
    total_gpu_us: u64,
    #[serde(default)]
    entries: Vec<RawShaderEntry>,
}

#[derive(Debug, Deserialize)]
struct RawShaderEntry {
    rank: Option<usize>,
    shader: String,
    #[serde(default)]
    gpu_us_total: u64,
    #[serde(default)]
    gpu_ms_total: f64,
    #[serde(default)]
    pct_gpu_time: f64,
    #[serde(default)]
    invocations: u64,
    #[serde(default)]
    longest_us: u64,
}

enum ClassifiedShader {
    Layer,
    Sentinel,
    Pipeline {
        id: String,
        kind: PipelineKind,
        first_hash: u64,
        pixel_hash: Option<u64>,
    },
}

fn classify_shader_label(label: &str) -> Result<ClassifiedShader, String> {
    if label.starts_with("layer:") {
        return Ok(ClassifiedShader::Layer);
    }
    if label == SENTINEL_LIST_START || !CardKind::of(label).is_shader() {
        return Ok(ClassifiedShader::Sentinel);
    }
    if let Some(rest) = label.strip_prefix("compute ") {
        let h = parse_hex16(rest)
            .map_err(|e| format!("invalid compute shader label {label:?}: {e}"))?;
        return Ok(ClassifiedShader::Pipeline {
            id: format!("cs:{}", hex16(h)),
            kind: PipelineKind::Compute,
            first_hash: h,
            pixel_hash: None,
        });
    }
    if let Some(rest) = label.strip_prefix("draws: vertex ") {
        if let Some((v_str, p_str)) = rest.split_once(" + pixel ") {
            let v = parse_hex16(v_str)
                .map_err(|e| format!("invalid vertex hash in {label:?}: {e}"))?;
            let p = parse_hex16(p_str)
                .map_err(|e| format!("invalid pixel hash in {label:?}: {e}"))?;
            return Ok(ClassifiedShader::Pipeline {
                id: format!("vs_ps:{}+{}", hex16(v), hex16(p)),
                kind: PipelineKind::VertexPixel,
                first_hash: v,
                pixel_hash: Some(p),
            });
        }
        let v = parse_hex16(rest)
            .map_err(|e| format!("invalid vertex-only shader label {label:?}: {e}"))?;
        return Ok(ClassifiedShader::Pipeline {
            id: format!("vs:{}", hex16(v)),
            kind: PipelineKind::VertexDepthOnly,
            first_hash: v,
            pixel_hash: None,
        });
    }
    if let Some(rest) = label.strip_prefix("draws: mesh ") {
        if let Some((m_str, p_str)) = rest.split_once(" + pixel ") {
            let m = parse_hex16(m_str)
                .map_err(|e| format!("invalid mesh hash in {label:?}: {e}"))?;
            let p = parse_hex16(p_str)
                .map_err(|e| format!("invalid pixel hash in {label:?}: {e}"))?;
            return Ok(ClassifiedShader::Pipeline {
                id: format!("ms_ps:{}+{}", hex16(m), hex16(p)),
                kind: PipelineKind::MeshPixel,
                first_hash: m,
                pixel_hash: Some(p),
            });
        }
        let m = parse_hex16(rest)
            .map_err(|e| format!("invalid mesh-only shader label {label:?}: {e}"))?;
        return Ok(ClassifiedShader::Pipeline {
            id: format!("ms:{}", hex16(m)),
            kind: PipelineKind::MeshDepthOnly,
            first_hash: m,
            pixel_hash: None,
        });
    }
    Err(format!("unrecognized playtest shader pattern: {label:?}"))
}

fn find_vesuvite_binary() -> Result<PathBuf, String> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(env_bin) = non_empty_env("VSV_BIN") {
        candidates.push(PathBuf::from(env_bin));
    }
    candidates.push(PathBuf::from("./target/release/vesuvite"));
    let workspace_bin = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("target/release/vesuvite");
    candidates.push(workspace_bin);
    candidates.push(PathBuf::from("/opt/vesuvite-lab/target/release/vesuvite"));
    for cand in &candidates {
        if cand.is_file() {
            return Ok(cand.clone());
        }
    }
    Err(format!(
        "could not locate vesuvite binary to query .veprof (tried: {})",
        candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

fn load_top_shaders_json_from_veprof(veprof_path: &Path) -> Result<String, String> {
    let vesuvite_bin = find_vesuvite_binary()?;
    let output = Command::new(&vesuvite_bin)
        .arg("prof")
        .arg("top-shaders")
        .arg(veprof_path)
        .arg("--n")
        .arg("10000")
        .arg("--json")
        .output()
        .map_err(|e| {
            format!(
                "failed to invoke {} prof top-shaders {}: {e}",
                vesuvite_bin.display(),
                veprof_path.display()
            )
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "{} prof top-shaders failed ({}): {}",
            vesuvite_bin.display(),
            output.status,
            stderr.trim()
        ));
    }
    String::from_utf8(output.stdout)
        .map_err(|e| format!("non-UTF8 JSON output from vesuvite prof top-shaders: {e}"))
}

fn scan_replacements(
    replace_dir: &Path,
    entries: &mut [PlaytestEntry],
) -> Result<Vec<PlaytestEntry>, String> {
    let read_dir = std::fs::read_dir(replace_dir).map_err(|e| {
        format!(
            "failed to read shader replacement directory {}: {e}",
            replace_dir.display()
        )
    })?;

    let mut spv_files: Vec<(String, PathBuf)> = Vec::new();
    for item in read_dir {
        let item = item.map_err(|e| {
            format!(
                "failed to iterate shader replacement directory {}: {e}",
                replace_dir.display()
            )
        })?;
        let file_type = item.file_type().map_err(|e| {
            format!("failed to inspect {}: {e}", item.path().display())
        })?;
        // Ignore subdirectories such as rt-position-fetch/.
        if !file_type.is_file() {
            continue;
        }
        let name = item.file_name().to_string_lossy().into_owned();
        if name.ends_with(".spv") {
            spv_files.push((name, item.path()));
        }
    }
    spv_files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut replacements = Vec::with_capacity(spv_files.len());
    for (name, full_path) in spv_files {
        let full_path_str = full_path.to_string_lossy().into_owned();
        if let Some(stem) = name.strip_suffix(".compute.spv") {
            let hash = parse_hex16(stem)
                .map_err(|e| format!("invalid compute replacement filename {name:?}: {e}"))?;
            let mut matched_meta: Option<(Option<usize>, u64, f64, f64, u64, u64)> = None;
            for entry in entries.iter_mut() {
                if entry.kind == PipelineKind::Compute && entry.first_hash == hash {
                    entry.is_replaced_in_playtest = true;
                    entry.replacement_spv_path = Some(full_path_str.clone());
                    if matched_meta.is_none() {
                        matched_meta = Some((
                            entry.rank,
                            entry.gpu_us_total,
                            entry.gpu_ms_total,
                            entry.pct_gpu_time,
                            entry.invocations,
                            entry.longest_us,
                        ));
                    }
                }
            }
            let (rank, gpu_us_total, gpu_ms_total, pct_gpu_time, invocations, longest_us) =
                matched_meta.unwrap_or((None, 0, 0.0, 0.0, 0, 0));
            replacements.push(PlaytestEntry {
                id: format!("rep_cs:{}", hex16(hash)),
                kind: PipelineKind::ReplaceCompute,
                label: format!("replace compute {}", hex16(hash)),
                rank,
                gpu_us_total,
                gpu_ms_total,
                pct_gpu_time,
                invocations,
                longest_us,
                first_hash: hash,
                pixel_hash: None,
                is_replaced_in_playtest: matched_meta.is_some(),
                replacement_spv_path: Some(full_path_str),
            });
        } else if let Some(stem) = name.strip_suffix(".pixel.spv") {
            let ps_hash = parse_hex16(stem)
                .map_err(|e| format!("invalid pixel replacement filename {name:?}: {e}"))?;
            for entry in entries.iter_mut() {
                if entry.pixel_hash == Some(ps_hash) {
                    entry.is_replaced_in_playtest = true;
                    entry.replacement_spv_path = Some(full_path_str.clone());
                }
            }
            // Prefer VertexPixel over MeshPixel when pairing a pixel replacement, then lowest rank / highest GPU time.
            let paired_idx = entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.pixel_hash == Some(ps_hash))
                .min_by_key(|(_, e)| {
                    (
                        if e.kind == PipelineKind::VertexPixel { 0u8 } else { 1u8 },
                        e.rank.unwrap_or(usize::MAX),
                        std::cmp::Reverse(e.gpu_us_total),
                    )
                })
                .map(|(i, _)| i);

            let (
                first_hash,
                rank,
                gpu_us_total,
                gpu_ms_total,
                pct_gpu_time,
                invocations,
                longest_us,
            ) = match paired_idx {
                Some(i) => {
                    let e = &entries[i];
                    (
                        e.first_hash,
                        e.rank,
                        e.gpu_us_total,
                        e.gpu_ms_total,
                        e.pct_gpu_time,
                        e.invocations,
                        e.longest_us,
                    )
                }
                None => (0, None, 0, 0.0, 0.0, 0, 0),
            };
            replacements.push(PlaytestEntry {
                id: format!("rep_ps:{}+{}", hex16(first_hash), hex16(ps_hash)),
                kind: PipelineKind::ReplacePixel,
                label: format!("replace pixel {} + {}", hex16(first_hash), hex16(ps_hash)),
                rank,
                gpu_us_total,
                gpu_ms_total,
                pct_gpu_time,
                invocations,
                longest_us,
                first_hash,
                pixel_hash: Some(ps_hash),
                is_replaced_in_playtest: paired_idx.is_some(),
                replacement_spv_path: Some(full_path_str),
            });
        } else {
            return Err(format!(
                "unrecognized top-level .spv file in {}: {name:?}",
                replace_dir.display()
            ));
        }
    }

    Ok(replacements)
}

impl PlaytestManifest {
    pub fn load_from_env() -> Result<Self, String> {
        let (source_path, json_text) = if let Some(json_path) =
            non_empty_env("VSV_PLAYTEST_SHADERS_JSON")
        {
            let text = std::fs::read_to_string(&json_path)
                .map_err(|e| format!("failed to read playtest JSON {json_path}: {e}"))?;
            (json_path, text)
        } else if let Some(veprof_path) = non_empty_env("VSV_PLAYTEST_VEPROF") {
            let text = load_top_shaders_json_from_veprof(Path::new(&veprof_path))?;
            (veprof_path, text)
        } else {
            let path = DEFAULT_SHADERS_JSON_PATH.to_owned();
            let text = std::fs::read_to_string(&path)
                .map_err(|e| format!("failed to read playtest JSON {path}: {e}"))?;
            (path, text)
        };

        Self::parse_json_str(&json_text, source_path, Some(&replacement_dir()))
    }

    pub fn parse_json_str(
        json_text: &str,
        source_path: impl Into<String>,
        replace_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let raw: RawTopShadersJson = serde_json::from_str(json_text)
            .map_err(|e| format!("failed to parse playtest shaders JSON: {e}"))?;

        let mut layer_entries = Vec::new();
        let mut sentinel_entries = Vec::new();
        let mut entries = Vec::with_capacity(raw.entries.len());

        for item in raw.entries {
            match classify_shader_label(&item.shader)? {
                ClassifiedShader::Layer => layer_entries.push(item.shader),
                ClassifiedShader::Sentinel => sentinel_entries.push(item.shader),
                ClassifiedShader::Pipeline {
                    id,
                    kind,
                    first_hash,
                    pixel_hash,
                } => entries.push(PlaytestEntry {
                    id,
                    kind,
                    label: item.shader,
                    rank: item.rank,
                    gpu_us_total: item.gpu_us_total,
                    gpu_ms_total: item.gpu_ms_total,
                    pct_gpu_time: item.pct_gpu_time,
                    invocations: item.invocations,
                    longest_us: item.longest_us,
                    first_hash,
                    pixel_hash,
                    is_replaced_in_playtest: false,
                    replacement_spv_path: None,
                }),
            }
        }

        let replacements = match replace_dir {
            Some(dir) => scan_replacements(dir, &mut entries)?,
            None => Vec::new(),
        };

        Ok(Self {
            source_path: source_path.into(),
            total_frames: raw.total_frames,
            total_gpu_us: raw.total_gpu_us,
            layer_entries,
            sentinel_entries,
            entries,
            replacements,
        })
    }

    pub fn with_filtered_entries(
        &self,
        entries: Vec<PlaytestEntry>,
        replacements: Vec<PlaytestEntry>,
    ) -> Self {
        Self {
            source_path: self.source_path.clone(),
            total_frames: self.total_frames,
            total_gpu_us: self.total_gpu_us,
            layer_entries: self.layer_entries.clone(),
            sentinel_entries: self.sentinel_entries.clone(),
            entries,
            replacements,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "vesuvite_playtest_manifest_{tag}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn parses_all_shader_patterns_and_replacements() {
        let json = r#"{
            "blocks_matched": 10,
            "total_frames": 100,
            "total_gpu_us": 500000,
            "unique_shaders": 7,
            "entries": [
                {"rank": 1, "shader": "layer: uploads and copies", "gpu_us_total": 1000, "gpu_ms_total": 1.0, "pct_gpu_time": 0.2, "invocations": 10, "longest_us": 100},
                {"rank": 2, "shader": "list start, before a draw or dispatch", "gpu_us_total": 500, "gpu_ms_total": 0.5, "pct_gpu_time": 0.1, "invocations": 5, "longest_us": 50},
                {"rank": 3, "shader": "compute f0c91b4d2578f5bf", "gpu_us_total": 2000, "gpu_ms_total": 2.0, "pct_gpu_time": 0.4, "invocations": 20, "longest_us": 200},
                {"rank": 4, "shader": "draws: vertex 022926508d7aa8ba + pixel c3f65a5eb6b8cbb3", "gpu_us_total": 1500, "gpu_ms_total": 1.5, "pct_gpu_time": 0.3, "invocations": 15, "longest_us": 150},
                {"rank": 5, "shader": "draws: mesh f841ad74ec6e7367 + pixel 6695d7f5e3f6d351", "gpu_us_total": 1200, "gpu_ms_total": 1.2, "pct_gpu_time": 0.24, "invocations": 12, "longest_us": 120},
                {"rank": 6, "shader": "draws: mesh db875f50a166bd91", "gpu_us_total": 800, "gpu_ms_total": 0.8, "pct_gpu_time": 0.16, "invocations": 8, "longest_us": 80},
                {"rank": 7, "shader": "draws: vertex 58c9487ae46facf1", "gpu_us_total": 400, "gpu_ms_total": 0.4, "pct_gpu_time": 0.08, "invocations": 4, "longest_us": 40}
            ]
        }"#;

        let dir = temp_dir("patterns");
        std::fs::write(dir.join("f0c91b4d2578f5bf.compute.spv"), b"spv").unwrap();
        std::fs::write(dir.join("0000000000000001.compute.spv"), b"spv").unwrap();
        std::fs::write(dir.join("c3f65a5eb6b8cbb3.pixel.spv"), b"spv").unwrap();
        std::fs::write(dir.join("0000000000000002.pixel.spv"), b"spv").unwrap();
        std::fs::write(dir.join("f0c91b4d2578f5bf.compute.interface"), b"meta").unwrap();
        std::fs::create_dir_all(dir.join("rt-position-fetch")).unwrap();
        std::fs::write(
            dir.join("rt-position-fetch").join("deadbeefdeadbeef.compute.spv"),
            b"ignored",
        )
        .unwrap();

        let manifest =
            PlaytestManifest::parse_json_str(json, "test.json", Some(&dir)).expect("parse");
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(manifest.total_frames, 100);
        assert_eq!(manifest.total_gpu_us, 500000);
        assert_eq!(manifest.layer_entries.len(), 1);
        assert_eq!(manifest.sentinel_entries.len(), 1);
        assert_eq!(manifest.entries.len(), 5);
        assert_eq!(manifest.replacements.len(), 4);

        assert_eq!(manifest.entries[0].id, "cs:f0c91b4d2578f5bf");
        assert!(manifest.entries[0].is_replaced_in_playtest);
        assert!(manifest.entries[0].replacement_spv_path.is_some());

        assert_eq!(
            manifest.entries[1].id,
            "vs_ps:022926508d7aa8ba+c3f65a5eb6b8cbb3"
        );
        assert!(manifest.entries[1].is_replaced_in_playtest);
        assert_eq!(
            manifest.entries[2].id,
            "ms_ps:f841ad74ec6e7367+6695d7f5e3f6d351"
        );
        assert!(!manifest.entries[2].is_replaced_in_playtest);
        assert_eq!(manifest.entries[3].id, "ms:db875f50a166bd91");
        assert_eq!(manifest.entries[4].id, "vs:58c9487ae46facf1");

        let rep_ps_paired = manifest
            .replacements
            .iter()
            .find(|r| r.id == "rep_ps:022926508d7aa8ba+c3f65a5eb6b8cbb3")
            .expect("paired pixel replacement");
        assert_eq!(rep_ps_paired.rank, Some(4));
        assert_eq!(rep_ps_paired.gpu_us_total, 1500);
        assert!(rep_ps_paired.is_replaced_in_playtest);

        let rep_ps_unpaired = manifest
            .replacements
            .iter()
            .find(|r| r.id == "rep_ps:0000000000000000+0000000000000002")
            .expect("unpaired pixel replacement fallback");
        assert_eq!(rep_ps_unpaired.first_hash, 0);
        assert_eq!(rep_ps_unpaired.pixel_hash, Some(2));
        assert!(!rep_ps_unpaired.is_replaced_in_playtest);
    }

    #[test]
    fn rejects_unrecognized_shader_pattern() {
        let json = r#"{
            "entries": [
                {"rank": 1, "shader": "unknown stage abcdef0123456789"}
            ]
        }"#;
        let err = PlaytestManifest::parse_json_str(json, "bad.json", None).unwrap_err();
        assert!(err.contains("unrecognized playtest shader pattern"));
    }

    #[test]
    fn fast_catalogs_parses_vicpshd1() {
        let blob_a = b"shader_a_bytes";
        let blob_b = b"shader_b_longer_bytes";
        let mut buf = SHADERS_TAG.to_vec();
        buf.extend_from_slice(&(blob_a.len() as u32).to_le_bytes());
        buf.extend_from_slice(blob_a);
        buf.extend_from_slice(&(blob_b.len() as u32).to_le_bytes());
        buf.extend_from_slice(blob_b);

        let cat = FastCatalogs::from_bytes(&buf).expect("parse catalog");
        let hash_a = blake3_shader_hash(blob_a);
        let hash_b = blake3_shader_hash(blob_b);
        assert_eq!(cat.get(hash_a), Some(blob_a.as_slice()));
        assert_eq!(cat.get(hash_b), Some(blob_b.as_slice()));
        assert_eq!(cat.shaders_sha256.len(), 64);
    }
}
