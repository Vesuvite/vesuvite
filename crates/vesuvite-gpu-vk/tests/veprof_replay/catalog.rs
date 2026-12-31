use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Read;
use std::ops::Range;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

use vesuvite_perf_format::{content_hash, format_hash_hex};

pub const SHADERS_TAG: &[u8; 8] = b"VICPSHD1";
pub const PIPELINES_TAG: &[u8; 8] = b"VICPSOS1";
pub const INPUT_LAYOUT_SUBOBJECT_KIND: u32 = 12;
pub const STAGE_NAMES: [&str; 8] = [
    "vertex",
    "pixel",
    "domain",
    "hull",
    "geometry",
    "compute",
    "amplification",
    "mesh",
];
/// Below the home folder.
pub const DEFAULT_SHADERS_PATH: &str =
    ".cache/vesuvite/cache/pipelines/created-shaders.bin";

pub fn sha256_hex(bytes: &[u8]) -> String {
    format_hash_hex(&content_hash(bytes))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpectedFile<'a> {
    pub byte_len: u64,
    pub sha256: &'a str,
}

pub fn read_file_bounded(
    path: &Path,
    max_bytes: u64,
    exact_expected_bytes: Option<u64>,
) -> Result<Vec<u8>, String> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
        .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("failed to stat {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    let len = meta.len();
    if len > max_bytes {
        return Err(format!(
            "{} is {len} bytes, over the {max_bytes}-byte ceiling",
            path.display()
        ));
    }
    if let Some(exp) = exact_expected_bytes
        && len != exp
    {
        return Err(format!(
            "{} is {len} bytes, expected exactly {exp}",
            path.display()
        ));
    }
    let capacity = usize::try_from(len)
        .map_err(|_| format!("{} length {len} does not fit in memory", path.display()))?;
    let mut bytes = Vec::with_capacity(capacity);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let read = bytes.len() as u64;
    if read > max_bytes {
        return Err(format!(
            "{} grew past the {max_bytes}-byte ceiling while being read",
            path.display()
        ));
    }
    if let Some(exp) = exact_expected_bytes
        && read != exp
    {
        return Err(format!(
            "{} changed while being read: read {read} bytes, expected exactly {exp}",
            path.display()
        ));
    }
    Ok(bytes)
}

pub fn read_pinned_file(
    path: &Path,
    max_bytes: u64,
    expected: Option<ExpectedFile<'_>>,
) -> Result<(Vec<u8>, String), String> {
    let bytes = read_file_bounded(path, max_bytes, expected.map(|e| e.byte_len))?;
    let sha256 = sha256_hex(&bytes);
    if let Some(exp) = expected
        && sha256 != exp.sha256
    {
        return Err(format!(
            "{} SHA-256 mismatch: expected {}, got {sha256}",
            path.display(),
            exp.sha256
        ));
    }
    Ok((bytes, sha256))
}

pub fn blake3_shader_hash(bytes: &[u8]) -> u64 {
    let digest = blake3::hash(bytes);
    let prefix: [u8; 8] = digest.as_bytes()[..8].try_into().expect("8 bytes");
    u64::from_be_bytes(prefix)
}

fn non_empty_env_path(name: &str) -> Option<PathBuf> {
    let val = std::env::var_os(name)?;
    if val.is_empty() {
        return None;
    }
    Some(PathBuf::from(val))
}

pub fn discover_shader_catalog_path() -> PathBuf {
    if let Some(p) = non_empty_env_path("VSV_CORPUS_PATH") {
        return p;
    }
    if let Some(p) = non_empty_env_path("VSV_PIPELINE_CACHE_DIR") {
        return p.join("created-shaders.bin");
    }
    if let Some(p) = non_empty_env_path("VSV_CACHE_DIR") {
        return p.join("pipelines").join("created-shaders.bin");
    }
    PathBuf::from(std::env::var_os("HOME").expect("HOME names the folder of the default shader corpus")).join(DEFAULT_SHADERS_PATH)
}

pub fn discover_pipeline_catalog_path(shader_catalog_path: &Path) -> PathBuf {
    if let Some(p) = non_empty_env_path("VSV_PIPELINES_CATALOG_PATH") {
        return p;
    }
    shader_catalog_path.with_file_name("created-pipelines.bin")
}

pub struct ShaderCatalog {
    pub sha256: String,
    pub data: Vec<u8>,
    pub by_hash: HashMap<u64, Range<usize>>,
    pub duplicates: usize,
}

impl ShaderCatalog {
    pub const MAX_BYTES: u64 = 512 * 1024 * 1024;

    pub fn load(path: &Path, expected: Option<ExpectedFile<'_>>) -> Result<Self, String> {
        let (data, sha256) = read_pinned_file(path, Self::MAX_BYTES, expected)?;
        Self::parse(data, sha256, blake3_shader_hash)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn from_bytes(data: Vec<u8>) -> Result<Self, String> {
        let sha256 = sha256_hex(&data);
        Self::parse(data, sha256, blake3_shader_hash)
    }

    fn parse(data: Vec<u8>, sha256: String, hash_of: fn(&[u8]) -> u64) -> Result<Self, String> {
        if !data.starts_with(SHADERS_TAG) {
            return Err("invalid shader catalog magic: expected VICPSHD1".into());
        }
        let mut by_hash: HashMap<u64, Range<usize>> = HashMap::new();
        let mut duplicates = 0usize;
        let mut off = SHADERS_TAG.len();
        while off + 4 <= data.len() {
            let len = u32::from_le_bytes(data[off..off + 4].try_into().expect("4 bytes")) as usize;
            let rec_start = off;
            off += 4;
            let end = off.checked_add(len).ok_or_else(|| {
                format!("shader record at {rec_start:#x} length overflow ({len})")
            })?;
            let Some(bytes) = data.get(off..end) else {
                return Err(format!(
                    "truncated shader record at {rec_start:#x}: need {len} bytes, have {}",
                    data.len() - off
                ));
            };
            let hash = hash_of(bytes);
            match by_hash.get(&hash) {
                Some(existing) if data[existing.clone()] == *bytes => duplicates += 1,
                Some(existing) => {
                    return Err(format!(
                        "conflicting duplicate shader bytes for hash {hash:016x}: record at {rec_start:#x} ({len} bytes) differs from record at {:#x} ({} bytes)",
                        existing.start - 4,
                        existing.len()
                    ));
                }
                None => {
                    by_hash.insert(hash, off..end);
                }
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
            sha256,
            data,
            by_hash,
            duplicates,
        })
    }

    pub fn get(&self, hash: u64) -> Option<&[u8]> {
        self.by_hash.get(&hash).map(|r| &self.data[r.clone()])
    }

    pub fn verify_contains_hashes(
        &self,
        required: impl IntoIterator<Item = u64>,
    ) -> Result<(), Vec<u64>> {
        let mut missing: Vec<u64> = required
            .into_iter()
            .filter(|h| !self.by_hash.contains_key(h))
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        missing.sort_unstable();
        missing.dedup();
        Err(missing)
    }

    pub fn byte_len(&self) -> u64 {
        self.data.len() as u64
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputLayoutElement {
    pub semantic_name: String,
    pub semantic_index: u32,
    pub dxgi_format: u32,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
    pub input_slot_class: u32,
    pub instance_data_step_rate: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineRecord {
    pub shaders: Vec<(u8, u64)>,
    pub has_state: bool,
    pub input_layout: Option<Vec<InputLayoutElement>>,
    pub raw_subobjects: Vec<(u32, Vec<u8>)>,
}

pub struct PipelineCatalog {
    pub sha256: String,
    pub byte_len: u64,
    pub total_records: usize,
    pub by_stages: HashMap<Vec<(u8, u64)>, Vec<PipelineRecord>>,
}

impl PipelineCatalog {
    pub const MAX_BYTES: u64 = 256 * 1024 * 1024;

    pub fn load(path: &Path, expected: Option<ExpectedFile<'_>>) -> Result<Self, String> {
        let (data, sha256) = read_pinned_file(path, Self::MAX_BYTES, expected)?;
        Self::parse(&data, sha256).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        Self::parse(data, sha256_hex(data))
    }

    fn parse(data: &[u8], sha256: String) -> Result<Self, String> {
        if !data.starts_with(PIPELINES_TAG) {
            return Err("invalid pipeline catalog magic: expected VICPSOS1".into());
        }
        let mut by_stages: HashMap<Vec<(u8, u64)>, Vec<PipelineRecord>> = HashMap::new();
        let mut total_records = 0usize;
        let mut off = PIPELINES_TAG.len();
        while off + 4 <= data.len() {
            let len = u32::from_le_bytes(data[off..off + 4].try_into().expect("4 bytes")) as usize;
            let rec_start = off;
            off += 4;
            let end = off.checked_add(len).ok_or_else(|| {
                format!("pipeline record at {rec_start:#x} length overflow ({len})")
            })?;
            let Some(body) = data.get(off..end) else {
                return Err(format!(
                    "truncated pipeline record at {rec_start:#x}: need {len} bytes, have {}",
                    data.len() - off
                ));
            };
            let record = parse_pipeline_body(body).map_err(|e| {
                format!("invalid pipeline record #{total_records} at {rec_start:#x}: {e}")
            })?;
            let key = canonical_stage_key(&record.shaders);
            by_stages.entry(key).or_default().push(record);
            total_records += 1;
            off = end;
        }
        if off != data.len() {
            return Err(format!(
                "pipeline catalog has {} trailing bytes after last record",
                data.len() - off
            ));
        }
        Ok(Self {
            sha256,
            byte_len: data.len() as u64,
            total_records,
            by_stages,
        })
    }

    pub fn lookup(&self, stages: &[(u8, u64)]) -> &[PipelineRecord] {
        let key = canonical_stage_key(stages);
        self.by_stages.get(&key).map(Vec::as_slice).unwrap_or(&[])
    }
}

pub fn canonical_stage_key(stages: &[(u8, u64)]) -> Vec<(u8, u64)> {
    let mut key = stages.to_vec();
    key.sort_unstable();
    key
}

struct SliceReader<'a>(&'a [u8]);

impl<'a> SliceReader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8], String> {
        let Some((head, tail)) = self.0.split_at_checked(len) else {
            return Err(format!(
                "unexpected EOF: need {len} bytes, have {}",
                self.0.len()
            ));
        };
        self.0 = tail;
        Ok(head)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

fn parse_input_layout(data: &[u8]) -> Result<Vec<InputLayoutElement>, String> {
    let mut r = SliceReader(data);
    let count = r.u32()? as usize;
    let mut elements = Vec::with_capacity(count.min(64));
    for _ in 0..count {
        let name_len = r.u32()? as usize;
        let name_bytes = r.take(name_len)?;
        let semantic_name = String::from_utf8(name_bytes.to_vec())
            .map_err(|e| format!("invalid UTF-8 semantic name in input layout: {e}"))?;
        let semantic_index = r.u32()?;
        let dxgi_format = r.u32()?;
        let input_slot = r.u32()?;
        let aligned_byte_offset = r.u32()?;
        let input_slot_class = r.u32()?;
        let instance_data_step_rate = r.u32()?;
        elements.push(InputLayoutElement {
            semantic_name,
            semantic_index,
            dxgi_format,
            input_slot,
            aligned_byte_offset,
            input_slot_class,
            instance_data_step_rate,
        });
    }
    if !r.is_empty() {
        return Err(format!(
            "input layout subobject has {} trailing bytes",
            r.0.len()
        ));
    }
    Ok(elements)
}

fn parse_pipeline_body(body: &[u8]) -> Result<PipelineRecord, String> {
    let mut r = SliceReader(body);
    let shader_count = r.u8()? as usize;
    let mut shaders = Vec::with_capacity(shader_count);
    for _ in 0..shader_count {
        let stage_idx = r.u8()?;
        if usize::from(stage_idx) >= STAGE_NAMES.len() {
            return Err(format!("invalid stage index {stage_idx}"));
        }
        let hash = r.u64()?;
        shaders.push((stage_idx, hash));
    }
    let has_state = r.u8()? != 0;
    let mut input_layout = None;
    let mut raw_subobjects = Vec::new();
    if !has_state {
        if !r.is_empty() {
            return Err(format!(
                "pipeline record with has_state=0 has {} trailing bytes",
                r.0.len()
            ));
        }
    } else {
        while !r.is_empty() {
            let kind = r.u32()?;
            let data_len = r.u32()? as usize;
            let payload = r.take(data_len)?;
            if kind == INPUT_LAYOUT_SUBOBJECT_KIND {
                input_layout = Some(parse_input_layout(payload)?);
            } else {
                raw_subobjects.push((kind, payload.to_vec()));
            }
        }
    }
    Ok(PipelineRecord {
        shaders,
        has_state,
        input_layout,
        raw_subobjects,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_shader_catalog(blobs: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::from(SHADERS_TAG.as_slice());
        for blob in blobs {
            out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
            out.extend_from_slice(blob);
        }
        out
    }

    fn encode_input_layout(elements: &[InputLayoutElement]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(elements.len() as u32).to_le_bytes());
        for e in elements {
            out.extend_from_slice(&(e.semantic_name.len() as u32).to_le_bytes());
            out.extend_from_slice(e.semantic_name.as_bytes());
            for f in [
                e.semantic_index,
                e.dxgi_format,
                e.input_slot,
                e.aligned_byte_offset,
                e.input_slot_class,
                e.instance_data_step_rate,
            ] {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        out
    }

    fn encode_pipeline_record(
        shaders: &[(u8, u64)],
        subobjects: Option<&[(u32, Vec<u8>)]>,
    ) -> Vec<u8> {
        let mut body = vec![shaders.len() as u8];
        for &(stage, hash) in shaders {
            body.push(stage);
            body.extend_from_slice(&hash.to_le_bytes());
        }
        match subobjects {
            None => body.push(0),
            Some(subs) => {
                body.push(1);
                for (kind, data) in subs {
                    body.extend_from_slice(&kind.to_le_bytes());
                    body.extend_from_slice(&(data.len() as u32).to_le_bytes());
                    body.extend_from_slice(data);
                }
            }
        }
        let mut rec = Vec::with_capacity(4 + body.len());
        rec.extend_from_slice(&(body.len() as u32).to_le_bytes());
        rec.extend_from_slice(&body);
        rec
    }

    #[test]
    fn shader_catalog_round_trip_and_duplicates() {
        let s1 = b"DXBC_FAKE_SHADER_ONE";
        let s2 = b"DXBC_FAKE_SHADER_TWO_LONGER";
        let bytes = encode_shader_catalog(&[s1, s2, s1]);
        let expected_sha = sha256_hex(&bytes);
        let cat = ShaderCatalog::from_bytes(bytes).expect("valid catalog");
        assert_eq!(cat.sha256, expected_sha);
        assert_eq!(cat.by_hash.len(), 2);
        assert_eq!(cat.duplicates, 1);
        assert_eq!(cat.get(blake3_shader_hash(s1)), Some(s1.as_slice()));
        assert_eq!(cat.get(blake3_shader_hash(s2)), Some(s2.as_slice()));
        assert_eq!(cat.get(0xdead_beef), None);
    }

    #[test]
    fn shader_catalog_identical_duplicate_under_forced_hash_is_counted() {
        let s = b"DXBC_SAME_BYTES";
        let bytes = encode_shader_catalog(&[s, s]);
        let sha = sha256_hex(&bytes);
        let cat = ShaderCatalog::parse(bytes, sha, |_| 0x42).expect("identical duplicate");
        assert_eq!(cat.duplicates, 1);
        assert_eq!(cat.by_hash.len(), 1);
        assert_eq!(cat.get(0x42), Some(s.as_slice()));
    }

    #[test]
    fn shader_catalog_rejects_distinct_bytes_under_same_hash() {
        let bytes = encode_shader_catalog(&[b"DXBC_FIRST", b"DXBC_SECOND"]);
        let sha = sha256_hex(&bytes);
        let err = ShaderCatalog::parse(bytes, sha, |_| 0x42)
            .err()
            .expect("distinct bytes under one hash must be rejected");
        assert!(
            err.contains("conflicting duplicate shader bytes for hash 0000000000000042"),
            "{err}"
        );
    }

    struct TempFile(PathBuf);

    impl TempFile {
        fn new(tag: &str, contents: &[u8]) -> Self {
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("time")
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "veprof_replay_{tag}_{}_{nonce}.bin",
                std::process::id()
            ));
            std::fs::write(&path, contents).expect("write temp file");
            Self(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn read_file_bounded_accepts_within_ceiling_and_exact_len() {
        let tmp = TempFile::new("bounded_ok", b"0123456789");
        assert_eq!(read_file_bounded(&tmp.0, 10, None).unwrap(), b"0123456789");
        assert_eq!(read_file_bounded(&tmp.0, 64, Some(10)).unwrap(), b"0123456789");
    }

    #[test]
    fn read_file_bounded_rejects_oversize_from_metadata() {
        let tmp = TempFile::new("bounded_oversize", &[0u8; 11]);
        let err = read_file_bounded(&tmp.0, 10, None).unwrap_err();
        assert!(err.contains("is 11 bytes, over the 10-byte ceiling"), "{err}");
    }

    #[test]
    fn read_file_bounded_rejects_exact_len_mismatch() {
        let tmp = TempFile::new("bounded_exact", &[0u8; 9]);
        let err = read_file_bounded(&tmp.0, 64, Some(10)).unwrap_err();
        assert!(err.contains("is 9 bytes, expected exactly 10"), "{err}");
    }

    #[test]
    fn read_file_bounded_rejects_non_regular_file() {
        let err = read_file_bounded(&std::env::temp_dir(), u64::MAX, None).unwrap_err();
        assert!(err.contains("is not a regular file"), "{err}");
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("time")
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "veprof_replay_{tag}_{}_{nonce}",
                std::process::id()
            ));
            std::fs::create_dir(&path).expect("create temp dir");
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn read_bounded_off_thread(path: PathBuf) -> Result<Vec<u8>, String> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(read_file_bounded(&path, 64, None));
        });
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .expect("read_file_bounded blocked on a writer-less FIFO")
    }

    #[test]
    fn read_file_bounded_rejects_fifo_and_symlinked_fifo_without_blocking() {
        use std::os::unix::ffi::OsStrExt;
        let dir = TempDir::new("fifo");
        let fifo = dir.0.join("pipe");
        let c_path = std::ffi::CString::new(fifo.as_os_str().as_bytes()).expect("no NUL in path");
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0, "mkfifo failed");
        let link = dir.0.join("pipe_link");
        std::os::unix::fs::symlink(&fifo, &link).expect("symlink to fifo");
        for path in [fifo, link] {
            let err = read_bounded_off_thread(path.clone()).unwrap_err();
            assert!(err.contains("is not a regular file"), "{}: {err}", path.display());
        }
    }

    #[test]
    fn read_file_bounded_follows_symlink_to_regular_file() {
        let tmp = TempFile::new("bounded_link_target", b"abc");
        let dir = TempDir::new("link");
        let link = dir.0.join("file_link");
        std::os::unix::fs::symlink(&tmp.0, &link).expect("symlink to file");
        assert_eq!(read_file_bounded(&link, 64, Some(3)).unwrap(), b"abc");
    }

    #[test]
    fn read_pinned_file_rejects_sha256_mismatch() {
        let tmp = TempFile::new("pinned_sha", b"abc");
        let good = sha256_hex(b"abc");
        let (bytes, sha) = read_pinned_file(
            &tmp.0,
            64,
            Some(ExpectedFile { byte_len: 3, sha256: &good }),
        )
        .unwrap();
        assert_eq!((bytes.as_slice(), sha.as_str()), (b"abc".as_slice(), good.as_str()));
        let wrong = "0".repeat(64);
        let err = read_pinned_file(&tmp.0, 64, Some(ExpectedFile { byte_len: 3, sha256: &wrong }))
            .unwrap_err();
        assert!(err.contains("SHA-256 mismatch"), "{err}");
    }

    #[test]
    fn catalog_loaders_enforce_pins() {
        let shader_bytes = encode_shader_catalog(&[b"DXBC_X"]);
        let shaders = TempFile::new("shader_pin", &shader_bytes);
        let sha = sha256_hex(&shader_bytes);
        let pin = ExpectedFile { byte_len: shader_bytes.len() as u64, sha256: &sha };
        assert_eq!(ShaderCatalog::load(&shaders.0, Some(pin)).unwrap().sha256, sha);
        let short = ExpectedFile { byte_len: pin.byte_len - 1, ..pin };
        assert!(ShaderCatalog::load(&shaders.0, Some(short)).is_err());

        let mut pipe_bytes = Vec::from(PIPELINES_TAG.as_slice());
        pipe_bytes.extend_from_slice(&encode_pipeline_record(&[(5, 0x1234)], None));
        let pipes = TempFile::new("pipeline_pin", &pipe_bytes);
        let psha = sha256_hex(&pipe_bytes);
        let ppin = ExpectedFile { byte_len: pipe_bytes.len() as u64, sha256: &psha };
        let cat = PipelineCatalog::load(&pipes.0, Some(ppin)).unwrap();
        assert_eq!((cat.sha256.as_str(), cat.total_records), (psha.as_str(), 1));
        let wrong = "f".repeat(64);
        assert!(PipelineCatalog::load(&pipes.0, Some(ExpectedFile { sha256: &wrong, ..ppin })).is_err());
    }

    #[test]
    fn grown_shader_catalog_loads_unpinned_and_verifies_required_hashes() {
        let s1 = b"DXBC_BASE_ONE";
        let s2 = b"DXBC_BASE_TWO";
        let s3 = b"DXBC_APPENDED_THREE";
        let base_bytes = encode_shader_catalog(&[s1, s2]);
        let base_sha = sha256_hex(&base_bytes);
        let base_pin = ExpectedFile { byte_len: base_bytes.len() as u64, sha256: &base_sha };

        let grown_bytes = encode_shader_catalog(&[s1, s2, s3]);
        assert!(grown_bytes.len() > base_bytes.len());
        let grown_file = TempFile::new("grown_shaders", &grown_bytes);

        assert!(ShaderCatalog::load(&grown_file.0, Some(base_pin)).is_err());
        let cat = ShaderCatalog::load(&grown_file.0, None).expect("grown catalog loads unpinned");
        assert_eq!(cat.by_hash.len(), 3);
        let (h1, h2, h3) = (blake3_shader_hash(s1), blake3_shader_hash(s2), blake3_shader_hash(s3));
        assert_eq!(cat.verify_contains_hashes([h1, h2]), Ok(()));
        assert_eq!(cat.verify_contains_hashes([h1, h2, h3, h1]), Ok(()));

        let err = cat
            .verify_contains_hashes([0xdead_0002, h1, 0xdead_0001, 0xdead_0002, h3])
            .unwrap_err();
        assert_eq!(err, vec![0xdead_0001, 0xdead_0002]);
    }

    #[test]
    fn shader_catalog_rejects_bad_magic_truncated_and_trailing() {
        assert!(ShaderCatalog::from_bytes(b"BADMAGIC".to_vec()).is_err());

        let mut truncated = Vec::from(SHADERS_TAG.as_slice());
        truncated.extend_from_slice(&16u32.to_le_bytes());
        truncated.extend_from_slice(&[1, 2, 3]);
        assert!(ShaderCatalog::from_bytes(truncated).is_err());

        let mut trailing = encode_shader_catalog(&[b"abc"]);
        trailing.extend_from_slice(&[0xaa, 0xbb]);
        assert!(ShaderCatalog::from_bytes(trailing).is_err());
    }

    #[test]
    fn pipeline_catalog_round_trip_with_input_layout_and_raw_subobjects() {
        let layout_elems = vec![
            InputLayoutElement {
                semantic_name: "POSITION".into(),
                semantic_index: 0,
                dxgi_format: 6,
                input_slot: 0,
                aligned_byte_offset: 0,
                input_slot_class: 0,
                instance_data_step_rate: 0,
            },
            InputLayoutElement {
                semantic_name: "TEXCOORD".into(),
                semantic_index: 1,
                dxgi_format: 16,
                input_slot: 1,
                aligned_byte_offset: 12,
                input_slot_class: 1,
                instance_data_step_rate: 1,
            },
        ];
        let subs_a = vec![
            (INPUT_LAYOUT_SUBOBJECT_KIND, encode_input_layout(&layout_elems)),
            (17u32, vec![0x11, 0x22, 0x33, 0x44]),
        ];
        let subs_b = vec![(17u32, vec![0x55, 0x66])];

        let mut bytes = Vec::from(PIPELINES_TAG.as_slice());
        bytes.extend_from_slice(&encode_pipeline_record(
            &[(0, 0xaaaa), (1, 0xbbbb)],
            Some(&subs_a),
        ));
        bytes.extend_from_slice(&encode_pipeline_record(
            &[(1, 0xbbbb), (0, 0xaaaa)],
            Some(&subs_b),
        ));
        bytes.extend_from_slice(&encode_pipeline_record(&[(5, 0xcccc)], None));

        let expected_sha = sha256_hex(&bytes);
        let cat = PipelineCatalog::from_bytes(&bytes).expect("valid pipeline catalog");
        assert_eq!(cat.sha256, expected_sha);
        assert_eq!(cat.total_records, 3);

        let gfx = cat.lookup(&[(1, 0xbbbb), (0, 0xaaaa)]);
        assert_eq!(gfx.len(), 2);
        assert_eq!(gfx[0].input_layout.as_deref(), Some(layout_elems.as_slice()));
        assert_eq!(gfx[0].raw_subobjects, vec![(17, vec![0x11, 0x22, 0x33, 0x44])]);
        assert_eq!(gfx[1].input_layout, None);
        assert_eq!(gfx[1].raw_subobjects, vec![(17, vec![0x55, 0x66])]);

        let cs = cat.lookup(&[(5, 0xcccc)]);
        assert_eq!(cs.len(), 1);
        assert!(!cs[0].has_state);
        assert!(cs[0].input_layout.is_none());
        assert!(cs[0].raw_subobjects.is_empty());
    }

    #[test]
    fn pipeline_catalog_rejects_bad_magic_truncated_and_trailing() {
        assert!(PipelineCatalog::from_bytes(b"BADMAGIC").is_err());

        let mut truncated = Vec::from(PIPELINES_TAG.as_slice());
        truncated.extend_from_slice(&32u32.to_le_bytes());
        truncated.extend_from_slice(&[1, 5, 0, 0]);
        assert!(PipelineCatalog::from_bytes(&truncated).is_err());

        let mut trailing = Vec::from(PIPELINES_TAG.as_slice());
        trailing.extend_from_slice(&encode_pipeline_record(&[(5, 0x1234)], None));
        trailing.push(0xff);
        assert!(PipelineCatalog::from_bytes(&trailing).is_err());

        let mut bad_stage = Vec::from(PIPELINES_TAG.as_slice());
        bad_stage.extend_from_slice(&encode_pipeline_record(&[(99, 0x1234)], None));
        assert!(PipelineCatalog::from_bytes(&bad_stage).is_err());
    }
}
