//! Deterministic per-translation blake3 digest TSV writer, parser, and parity comparator.
use crate::parity::{FaultInfo, RefusalInfo, parse_hex64_strict};
use vesuvite_shader::{SelectError, SelectFailure, ShaderError};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const TSV_HEADER: &str = "hash\twave\tstatus\tdigest";
pub const NON_OK_DIGEST: &str = "-";

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Computes lowercase hex `blake3(words_le_bytes)` without allocating an intermediate byte buffer.
pub fn hash_spirv_words(words: &[u32]) -> String {
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 4096];
    for chunk in words.chunks(1024) {
        for (i, &word) in chunk.iter().enumerate() {
            buf[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        hasher.update(&buf[..chunk.len() * 4]);
    }
    hasher.finalize().to_hex().to_string()
}

fn sanitize_field(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = false;
    for ch in raw.chars() {
        let mapped = match ch {
            '\t' | '\r' | '\n' => ' ',
            c if c.is_control() => ' ',
            c => c,
        };
        if mapped == ' ' {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(mapped);
            prev_space = false;
        }
    }
    while out.ends_with(' ') {
        out.pop();
    }
    if out.is_empty() {
        "unknown".to_string()
    } else {
        out
    }
}

fn is_valid_blake3_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_valid_wave(wave: u32) -> bool {
    wave == 32 || wave == 64
}

fn has_forbidden_tsv_char(s: &str) -> bool {
    s.bytes().any(|b| matches!(b, b'\t' | b'\r' | b'\n'))
}

/// One deterministic `(hash, wave, status, digest)` row in a corpus digest TSV.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DigestRow {
    pub hash: u64,
    pub wave: u32,
    pub status: String,
    pub digest: String,
}

impl DigestRow {
    pub fn ok(hash: u64, wave: u32, words: &[u32]) -> Self {
        Self {
            hash,
            wave,
            status: "OK".to_string(),
            digest: hash_spirv_words(words),
        }
    }

    pub fn refused(hash: u64, wave: u32, phase: &str, obligation: &str) -> Self {
        Self {
            hash,
            wave,
            status: format!("REFUSED:{}:{}", sanitize_field(phase), sanitize_field(obligation)),
            digest: NON_OK_DIGEST.to_string(),
        }
    }

    pub fn error(hash: u64, wave: u32, detail: &str) -> Self {
        Self {
            hash,
            wave,
            status: format!("ERROR:{}", sanitize_field(detail)),
            digest: NON_OK_DIGEST.to_string(),
        }
    }

    pub fn from_select_error(hash: u64, wave: u32, err: &SelectError) -> Self {
        match &err.error {
            SelectFailure::Refused { phase, obligation, .. } => {
                Self::refused(hash, wave, &format!("{phase:?}"), obligation)
            }
            SelectFailure::Input(ShaderError::Unsupported { what, .. }) => {
                Self::refused(hash, wave, "Unsupported", what)
            }
            SelectFailure::Input(other) => Self::error(hash, wave, &format!("Input:{other}")),
            SelectFailure::Invalid(msg) => Self::error(hash, wave, &format!("Invalid:{msg}")),
            SelectFailure::Options(msg) => Self::error(hash, wave, &format!("Options:{msg}")),
            #[allow(unreachable_patterns)]
            _ => Self::error(hash, wave, &err.to_string()),
        }
    }

    pub fn from_refusal_info(hash: u64, wave: u32, info: &RefusalInfo) -> Self {
        let phase = info.variant.strip_prefix("V2Refused:").unwrap_or(&info.variant);
        Self::refused(hash, wave, phase, &info.reason)
    }

    pub fn from_fault_info(hash: u64, wave: u32, info: &FaultInfo) -> Self {
        Self::error(hash, wave, &format!("{:?}:{}", info.kind, info.message))
    }

    pub fn is_ok(&self) -> bool {
        self.status == "OK"
    }

    pub fn is_refused(&self) -> bool {
        self.status.starts_with("REFUSED:")
    }

    pub fn is_error(&self) -> bool {
        self.status.starts_with("ERROR:")
    }

    pub fn key(&self) -> (u64, u32) {
        (self.hash, self.wave)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !is_valid_wave(self.wave) {
            return Err(format!("invalid wave {} for shader {:016x} (expected 32 or 64)", self.wave, self.hash));
        }
        if has_forbidden_tsv_char(&self.status) || has_forbidden_tsv_char(&self.digest) {
            return Err(format!("digest row ({:016x}, wave {}) contains forbidden TSV whitespace", self.hash, self.wave));
        }
        if self.status == "OK" {
            if !is_valid_blake3_hex(&self.digest) {
                return Err(format!(
                    "OK digest row ({:016x}, wave {}) has invalid blake3 hex {:?}",
                    self.hash, self.wave, self.digest
                ));
            }
            return Ok(());
        }
        if let Some(rest) = self.status.strip_prefix("REFUSED:") {
            if rest.is_empty() {
                return Err(format!("REFUSED row ({:016x}, wave {}) has empty refusal marker", self.hash, self.wave));
            }
            if self.digest != NON_OK_DIGEST {
                return Err(format!(
                    "REFUSED row ({:016x}, wave {}) must have digest {NON_OK_DIGEST:?}, got {:?}",
                    self.hash, self.wave, self.digest
                ));
            }
            return Ok(());
        }
        if let Some(rest) = self.status.strip_prefix("ERROR:") {
            if rest.is_empty() {
                return Err(format!("ERROR row ({:016x}, wave {}) has empty error marker", self.hash, self.wave));
            }
            if self.digest != NON_OK_DIGEST {
                return Err(format!(
                    "ERROR row ({:016x}, wave {}) must have digest {NON_OK_DIGEST:?}, got {:?}",
                    self.hash, self.wave, self.digest
                ));
            }
            return Ok(());
        }
        Err(format!(
            "invalid digest status {:?} for ({:016x}, wave {}) (expected OK, REFUSED:..., or ERROR:...)",
            self.status, self.hash, self.wave
        ))
    }
}

/// Validated, canonically sorted `(hash, wave)` digest table with fail-closed coverage guarantees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DigestTable {
    rows: Vec<DigestRow>,
}

fn validate_requested_waves(requested_waves: &[u32]) -> Result<Vec<u32>, String> {
    if requested_waves.is_empty() {
        return Err("empty wave coverage: 0 requested waves".to_string());
    }
    let mut unique = BTreeSet::new();
    for &wave in requested_waves {
        if !is_valid_wave(wave) {
            return Err(format!("invalid requested wave {wave} (expected 32 or 64)"));
        }
        if !unique.insert(wave) {
            return Err(format!("duplicate requested wave {wave}"));
        }
    }
    Ok(unique.into_iter().collect())
}

fn sort_and_dedup_check(mut rows: Vec<DigestRow>) -> Result<Vec<DigestRow>, String> {
    if rows.is_empty() {
        return Err("empty digest table: 0 rows produced".to_string());
    }
    for row in &rows {
        row.validate()?;
    }
    rows.sort_by_key(DigestRow::key);
    for pair in rows.windows(2) {
        if pair[0].key() == pair[1].key() {
            return Err(format!(
                "duplicate digest row for ({:016x}, wave {})",
                pair[0].hash, pair[0].wave
            ));
        }
    }
    Ok(rows)
}

impl DigestTable {
    /// Builds a sorted table and verifies exact Cartesian coverage over `expected_hashes x requested_waves`.
    pub fn from_rows_for_coverage(
        rows: Vec<DigestRow>,
        expected_hashes: &[u64],
        requested_waves: &[u32],
    ) -> Result<Self, String> {
        if expected_hashes.is_empty() {
            return Err("empty corpus coverage: 0 expected shaders".to_string());
        }
        let sorted_waves = validate_requested_waves(requested_waves)?;
        let mut unique_hashes = BTreeSet::new();
        for &hash in expected_hashes {
            if !unique_hashes.insert(hash) {
                return Err(format!("duplicate expected shader hash {hash:016x}"));
            }
        }
        let expected_total = unique_hashes
            .len()
            .checked_mul(sorted_waves.len())
            .ok_or_else(|| "expected digest row count overflow".to_string())?;
        let sorted_rows = sort_and_dedup_check(rows)?;
        if sorted_rows.len() != expected_total {
            return Err(format!(
                "incomplete corpus coverage: got {} digest row(s), expected {} ({} shader(s) x {} wave(s))",
                sorted_rows.len(),
                expected_total,
                unique_hashes.len(),
                sorted_waves.len()
            ));
        }
        let mut expected_keys = unique_hashes
            .iter()
            .flat_map(|&hash| sorted_waves.iter().map(move |&wave| (hash, wave)));
        for row in &sorted_rows {
            let expected = expected_keys
                .next()
                .ok_or_else(|| "unexpected extra digest row beyond expected coverage".to_string())?;
            if row.key() != expected {
                return Err(format!(
                    "corpus coverage key mismatch: got ({:016x}, wave {}), expected ({:016x}, wave {})",
                    row.hash, row.wave, expected.0, expected.1
                ));
            }
        }
        Ok(Self { rows: sorted_rows })
    }

    /// Builds a sorted table and verifies `expected_shaders * requested_waves.len()` complete coverage without duplicate or missing wave cells.
    pub fn from_rows_checked(
        rows: Vec<DigestRow>,
        expected_shaders: usize,
        requested_waves: &[u32],
    ) -> Result<Self, String> {
        if expected_shaders == 0 {
            return Err("empty corpus coverage: 0 expected shaders".to_string());
        }
        let sorted_waves = validate_requested_waves(requested_waves)?;
        let expected_total = expected_shaders
            .checked_mul(sorted_waves.len())
            .ok_or_else(|| "expected digest row count overflow".to_string())?;
        let sorted_rows = sort_and_dedup_check(rows)?;
        if sorted_rows.len() != expected_total {
            return Err(format!(
                "incomplete corpus coverage: got {} digest row(s), expected {} ({expected_shaders} shader(s) x {} wave(s))",
                sorted_rows.len(),
                expected_total,
                sorted_waves.len()
            ));
        }
        let wave_set: BTreeSet<u32> = sorted_waves.iter().copied().collect();
        let mut per_hash: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
        for row in &sorted_rows {
            if !wave_set.contains(&row.wave) {
                return Err(format!(
                    "unexpected wave {} for shader {:016x} (requested {:?})",
                    row.wave, row.hash, sorted_waves
                ));
            }
            per_hash.entry(row.hash).or_default().push(row.wave);
        }
        if per_hash.len() != expected_shaders {
            return Err(format!(
                "incomplete corpus coverage: got {} unique shader(s), expected {expected_shaders}",
                per_hash.len()
            ));
        }
        for (hash, waves) in per_hash {
            if waves != sorted_waves {
                return Err(format!(
                    "incomplete wave coverage for shader {hash:016x}: got {waves:?}, expected {sorted_waves:?}"
                ));
            }
        }
        Ok(Self { rows: sorted_rows })
    }

    pub fn rows(&self) -> &[DigestRow] {
        &self.rows
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn ok_count(&self) -> usize {
        self.rows.iter().filter(|r| r.is_ok()).count()
    }

    pub fn refused_count(&self) -> usize {
        self.rows.iter().filter(|r| r.is_refused()).count()
    }

    pub fn error_count(&self) -> usize {
        self.rows.iter().filter(|r| r.is_error()).count()
    }

    pub fn render_tsv(&self) -> Result<String, String> {
        let mut out = String::with_capacity(TSV_HEADER.len() + 1 + self.rows.len().saturating_mul(96));
        writeln!(out, "{TSV_HEADER}").map_err(|e| format!("format digest header: {e}"))?;
        for row in &self.rows {
            writeln!(out, "{:016x}\t{}\t{}\t{}", row.hash, row.wave, row.status, row.digest)
                .map_err(|e| format!("format digest row ({:016x}, wave {}): {e}", row.hash, row.wave))?;
        }
        Ok(out)
    }

    /// Writes the TSV atomically via a sibling temp file, flushing, syncing, and renaming; fails closed on any I/O error.
    pub fn write_tsv_atomic(&self, path: &Path) -> Result<(), String> {
        write_atomic(path, self.render_tsv()?.as_bytes())
    }
}

/// Writes `bytes` to a sibling temp file, syncs and renames it to `path`; fails closed on any I/O error.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    validate_output_path(path)?;
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            std::fs::create_dir_all(p).map_err(|e| format!("create digest output directory {}: {e}", p.display()))?;
            p
        }
        _ => Path::new("."),
    };
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("digest output path {} has no valid file name", path.display()))?;
    let (tmp_path, file) = create_temp_sibling(parent, file_name)?;
    if let Err(err) = write_flush_sync(file, bytes, &tmp_path) {
        return Err(cleanup_tmp(&tmp_path, err));
    }
    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let msg = format!("atomic rename {} -> {}: {err}", tmp_path.display(), path.display());
        return Err(cleanup_tmp(&tmp_path, msg));
    }
    Ok(())
}

fn validate_output_path(path: &Path) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Err("digest output path must not be empty".to_string());
    }
    if path.as_os_str() == std::ffi::OsStr::new("-") {
        return Err("digest output path '-' is not supported; give a file path".to_string());
    }
    let raw = path.to_string_lossy();
    if raw.ends_with(std::path::MAIN_SEPARATOR) || raw.ends_with('/') {
        return Err(format!("digest output path {} is a directory path, not a file", path.display()));
    }
    if path.is_dir() {
        return Err(format!("digest output path {} is a directory", path.display()));
    }
    Ok(())
}

fn create_temp_sibling(parent: &Path, file_name: &str) -> Result<(PathBuf, File), String> {
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.vesuvite-digest-{pid}-{seq}.tmp"));
        match OpenOptions::new().write(true).create_new(true).open(&tmp_path) {
            Ok(file) => return Ok((tmp_path, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(format!("create temp digest file {}: {e}", tmp_path.display()));
            }
        }
    }
    Err(format!("exhausted temp file names in {} for {file_name}", parent.display()))
}

fn write_flush_sync(file: File, bytes: &[u8], tmp_path: &Path) -> Result<(), String> {
    let mut writer = BufWriter::new(file);
    writer
        .write_all(bytes)
        .map_err(|e| format!("write temp digest file {}: {e}", tmp_path.display()))?;
    writer
        .flush()
        .map_err(|e| format!("flush temp digest file {}: {e}", tmp_path.display()))?;
    let inner = writer
        .into_inner()
        .map_err(|e| format!("finalize buffered digest file {}: {}", tmp_path.display(), e.error()))?;
    inner
        .sync_all()
        .map_err(|e| format!("sync temp digest file {}: {e}", tmp_path.display()))?;
    Ok(())
}

fn cleanup_tmp(tmp_path: &Path, cause: String) -> String {
    match std::fs::remove_file(tmp_path) {
        Ok(()) => cause,
        Err(rm_err) => {
            format!("{cause} (also failed to remove temp file {}: {rm_err})", tmp_path.display())
        }
    }
}

/// Parses a canonical sorted digest TSV and fails closed on header, format, ordering, duplicate, or empty errors.
pub fn parse_tsv(text: &str) -> Result<DigestTable, String> {
    let mut lines = text.lines();
    match lines.next() {
        Some(header) if header == TSV_HEADER => {}
        Some(other) => {
            return Err(format!("invalid digest TSV header {other:?}, expected {TSV_HEADER:?}"));
        }
        None => return Err("empty digest TSV (missing header)".to_string()),
    }
    let mut rows = Vec::new();
    let mut prev_key: Option<(u64, u32)> = None;
    for (idx, line) in lines.enumerate() {
        let line_no = idx + 2;
        if line.is_empty() {
            return Err(format!("line {line_no}: unexpected empty line in digest TSV"));
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 4 {
            return Err(format!("line {line_no}: expected 4 tab-separated columns, got {}", cols.len()));
        }
        let hash = parse_hex64_strict(cols[0])
            .map_err(|e| format!("line {line_no}: invalid hash {:?}: {e}", cols[0]))?;
        let wave = cols[1]
            .parse::<u32>()
            .map_err(|e| format!("line {line_no}: invalid wave {:?}: {e}", cols[1]))?;
        let row = DigestRow {
            hash,
            wave,
            status: cols[2].to_string(),
            digest: cols[3].to_string(),
        };
        row.validate().map_err(|e| format!("line {line_no}: {e}"))?;
        let key = row.key();
        if let Some(prev) = prev_key {
            if key == prev {
                return Err(format!("line {line_no}: duplicate key ({:016x}, wave {})", key.0, key.1));
            }
            if key < prev {
                return Err(format!(
                    "line {line_no}: unsorted key ({:016x}, wave {}) after ({:016x}, wave {})",
                    key.0, key.1, prev.0, prev.1
                ));
            }
        }
        prev_key = Some(key);
        rows.push(row);
    }
    if rows.is_empty() {
        return Err("empty digest TSV: 0 data rows".to_string());
    }
    Ok(DigestTable { rows })
}

pub fn read_tsv(path: &Path) -> Result<DigestTable, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("read digest TSV {}: {e}", path.display()))?;
    parse_tsv(&text).map_err(|e| format!("{}: {e}", path.display()))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DigestRowDiff {
    pub hash: u64,
    pub wave: u32,
    pub left_status: String,
    pub right_status: String,
    pub left_digest: String,
    pub right_digest: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DigestComparison {
    pub left_rows: usize,
    pub right_rows: usize,
    pub left_ok: usize,
    pub right_ok: usize,
    pub left_refused: usize,
    pub right_refused: usize,
    pub left_errors: usize,
    pub right_errors: usize,
    pub missing_in_right: Vec<(u64, u32)>,
    pub extra_in_right: Vec<(u64, u32)>,
    pub status_diffs: Vec<DigestRowDiff>,
    pub blake3_diffs: Vec<DigestRowDiff>,
}

impl DigestComparison {
    pub fn is_exact_match(&self) -> bool {
        self.left_rows == self.right_rows
            && self.left_ok == self.right_ok
            && self.left_refused == self.right_refused
            && self.left_errors == self.right_errors
            && self.missing_in_right.is_empty()
            && self.extra_in_right.is_empty()
            && self.status_diffs.is_empty()
            && self.blake3_diffs.is_empty()
    }
}

/// Compares two sorted `DigestTable`s in linear time for key parity, refusal counts, and blake3 diffs.
pub fn compare_tables(left: &DigestTable, right: &DigestTable) -> DigestComparison {
    let mut cmp = DigestComparison {
        left_rows: left.len(),
        right_rows: right.len(),
        left_ok: left.ok_count(),
        right_ok: right.ok_count(),
        left_refused: left.refused_count(),
        right_refused: right.refused_count(),
        left_errors: left.error_count(),
        right_errors: right.error_count(),
        missing_in_right: Vec::new(),
        extra_in_right: Vec::new(),
        status_diffs: Vec::new(),
        blake3_diffs: Vec::new(),
    };
    let mut i = 0usize;
    let mut j = 0usize;
    while i < left.rows.len() && j < right.rows.len() {
        let l = &left.rows[i];
        let r = &right.rows[j];
        match l.key().cmp(&r.key()) {
            std::cmp::Ordering::Less => {
                cmp.missing_in_right.push(l.key());
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                cmp.extra_in_right.push(r.key());
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                if l.status != r.status {
                    cmp.status_diffs.push(DigestRowDiff {
                        hash: l.hash,
                        wave: l.wave,
                        left_status: l.status.clone(),
                        right_status: r.status.clone(),
                        left_digest: l.digest.clone(),
                        right_digest: r.digest.clone(),
                    });
                } else if l.digest != r.digest {
                    cmp.blake3_diffs.push(DigestRowDiff {
                        hash: l.hash,
                        wave: l.wave,
                        left_status: l.status.clone(),
                        right_status: r.status.clone(),
                        left_digest: l.digest.clone(),
                        right_digest: r.digest.clone(),
                    });
                }
                i += 1;
                j += 1;
            }
        }
    }
    while i < left.rows.len() {
        cmp.missing_in_right.push(left.rows[i].key());
        i += 1;
    }
    while j < right.rows.len() {
        cmp.extra_in_right.push(right.rows[j].key());
        j += 1;
    }
    cmp
}

/// Verifies exact row-count/key parity, zero blake3 diffs, and matching refusal/status counts between two tables.
pub fn check_tables_match(left: &DigestTable, right: &DigestTable) -> Result<DigestComparison, String> {
    let cmp = compare_tables(left, right);
    if cmp.is_exact_match() {
        return Ok(cmp);
    }
    let mut details = Vec::new();
    if cmp.left_rows != cmp.right_rows {
        details.push(format!("row count {} != {}", cmp.left_rows, cmp.right_rows));
    }
    if cmp.left_refused != cmp.right_refused {
        details.push(format!("refusal count {} != {}", cmp.left_refused, cmp.right_refused));
    }
    if cmp.left_errors != cmp.right_errors {
        details.push(format!("error count {} != {}", cmp.left_errors, cmp.right_errors));
    }
    if !cmp.missing_in_right.is_empty() {
        let sample = cmp.missing_in_right[0];
        details.push(format!(
            "{} missing key(s) in right (first: {:016x} w{})",
            cmp.missing_in_right.len(),
            sample.0,
            sample.1
        ));
    }
    if !cmp.extra_in_right.is_empty() {
        let sample = cmp.extra_in_right[0];
        details.push(format!(
            "{} extra key(s) in right (first: {:016x} w{})",
            cmp.extra_in_right.len(),
            sample.0,
            sample.1
        ));
    }
    if !cmp.status_diffs.is_empty() {
        let sample = &cmp.status_diffs[0];
        details.push(format!(
            "{} status diff(s) (first: {:016x} w{} {:?} != {:?})",
            cmp.status_diffs.len(),
            sample.hash,
            sample.wave,
            sample.left_status,
            sample.right_status
        ));
    }
    if !cmp.blake3_diffs.is_empty() {
        let sample = &cmp.blake3_diffs[0];
        details.push(format!(
            "{} blake3 diff(s) (first: {:016x} w{} {} != {})",
            cmp.blake3_diffs.len(),
            sample.hash,
            sample.wave,
            sample.left_digest,
            sample.right_digest
        ));
    }
    Err(format!("digest TSV mismatch: {}", details.join("; ")))
}

pub fn compare_tsv_str(left_tsv: &str, right_tsv: &str) -> Result<DigestComparison, String> {
    let left = parse_tsv(left_tsv).map_err(|e| format!("left digest TSV: {e}"))?;
    let right = parse_tsv(right_tsv).map_err(|e| format!("right digest TSV: {e}"))?;
    check_tables_match(&left, &right)
}

pub fn compare_tsv_files(left_path: &Path, right_path: &Path) -> Result<DigestComparison, String> {
    let left = read_tsv(left_path)?;
    let right = read_tsv(right_path)?;
    check_tables_match(&left, &right)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parity::FaultKind;
    use vesuvite_shader::CompilerProvenance;
    use vesuvite_shader::v2::contracts::Phase;

    fn unique_test_dir(tag: &str) -> PathBuf {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("vesuvite-cg-digest-{tag}-{}-{seq}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("clean stale test dir");
        }
        std::fs::create_dir_all(&dir).expect("create test dir");
        dir
    }

    #[test]
    fn hash_spirv_words_matches_le_bytes_blake3() {
        for len in [0usize, 1, 7, 1024, 1025, 2500] {
            let words: Vec<u32> = (0..len).map(|i| (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x0723_0203).collect();
            let mut le = Vec::with_capacity(words.len() * 4);
            for &w in &words {
                le.extend_from_slice(&w.to_le_bytes());
            }
            assert_eq!(hash_spirv_words(&words), blake3::hash(&le).to_hex().to_string());
        }
    }

    #[test]
    fn explicit_refusal_and_error_rows_format_and_round_trip() {
        let refused_v2 = SelectError {
            compiler: CompilerProvenance::V2,
            error: SelectFailure::Refused {
                phase: Phase::Lift,
                offset: Some(0x40),
                obligation: "wave64\tsubgroup\nobligation",
            },
        };
        let r1 = DigestRow::from_select_error(0x20, 64, &refused_v2);
        assert_eq!(r1.status, "REFUSED:Lift:wave64 subgroup obligation");
        assert_eq!(r1.digest, "-");
        assert!(r1.is_refused() && !r1.is_ok() && !r1.is_error());

        let refused_input = SelectError {
            compiler: CompilerProvenance::V2,
            error: SelectFailure::Input(ShaderError::Unsupported { offset: 0x10, what: "ray_query" }),
        };
        let r2 = DigestRow::from_select_error(0x20, 32, &refused_input);
        assert_eq!(r2.status, "REFUSED:Unsupported:ray_query");
        assert_eq!(r2.digest, "-");

        let info = RefusalInfo {
            profile_id: "linux-w32-v1".to_string(),
            variant: "V2Refused:Lower".to_string(),
            reason: "unsupported op".to_string(),
            offset: 0x18,
        };
        let r3 = DigestRow::from_refusal_info(0x10, 32, &info);
        assert_eq!(r3.status, "REFUSED:Lower:unsupported op");
        assert_eq!(r3.digest, "-");

        let fault = FaultInfo {
            profile_id: "linux-w64-v1".to_string(),
            kind: FaultKind::SpirvValTool,
            message: "bad\top\nline2".to_string(),
            offset: None,
        };
        let r4 = DigestRow::from_fault_info(0x10, 64, &fault);
        assert_eq!(r4.status, "ERROR:SpirvValTool:bad op line2");
        assert_eq!(r4.digest, "-");
        assert!(r4.is_error());

        let ok32 = DigestRow::ok(0x30, 32, &[0x0723_0203, 0x0001_0600]);
        let ok64 = DigestRow::ok(0x30, 64, &[0x0723_0203, 0x0001_0601]);
        let table = DigestTable::from_rows_for_coverage(
            vec![r1, ok64, r4, r2, ok32, r3],
            &[0x30, 0x10, 0x20],
            &[64, 32],
        )
        .expect("sorted valid table");
        assert_eq!(table.len(), 6);
        assert_eq!((table.ok_count(), table.refused_count(), table.error_count()), (2, 3, 1));
        let keys: Vec<(u64, u32)> = table.rows().iter().map(DigestRow::key).collect();
        assert_eq!(keys, vec![(0x10, 32), (0x10, 64), (0x20, 32), (0x20, 64), (0x30, 32), (0x30, 64)]);

        let tsv = table.render_tsv().expect("render");
        let parsed = parse_tsv(&tsv).expect("parse");
        assert_eq!(parsed, table);
        assert_eq!(parsed.render_tsv().expect("re-render"), tsv);
    }

    #[test]
    fn rejects_empty_incomplete_duplicate_and_malformed_coverage() {
        let ok1_32 = DigestRow::ok(0x01, 32, &[1, 2, 3]);
        let ok1_64 = DigestRow::ok(0x01, 64, &[1, 2, 4]);
        let ok2_32 = DigestRow::ok(0x02, 32, &[5, 6, 7]);
        let ok2_64 = DigestRow::ok(0x02, 64, &[5, 6, 8]);

        let err = DigestTable::from_rows_for_coverage(vec![], &[], &[32, 64]).unwrap_err();
        assert!(err.contains("empty corpus coverage"), "{err}");

        let err = DigestTable::from_rows_for_coverage(vec![ok1_32.clone()], &[0x01], &[]).unwrap_err();
        assert!(err.contains("empty wave coverage"), "{err}");

        let err = DigestTable::from_rows_for_coverage(vec![ok1_32.clone(), ok1_32.clone()], &[0x01], &[32, 32]).unwrap_err();
        assert!(err.contains("duplicate requested wave"), "{err}");

        let err = DigestTable::from_rows_for_coverage(vec![ok1_32.clone(), ok1_64.clone(), ok2_32.clone()], &[0x01, 0x02], &[32, 64]).unwrap_err();
        assert!(err.contains("incomplete corpus coverage"), "{err}");

        let err = DigestTable::from_rows_for_coverage(
            vec![ok1_32.clone(), ok1_32.clone(), ok2_32.clone(), ok2_64.clone()],
            &[0x01, 0x02],
            &[32, 64],
        )
        .unwrap_err();
        assert!(err.contains("duplicate digest row"), "{err}");

        let wrong_hash = DigestRow::ok(0x03, 64, &[9]);
        let err = DigestTable::from_rows_for_coverage(
            vec![ok1_32.clone(), ok1_64.clone(), ok2_32.clone(), wrong_hash],
            &[0x01, 0x02],
            &[32, 64],
        )
        .unwrap_err();
        assert!(err.contains("coverage key mismatch"), "{err}");

        let err = DigestTable::from_rows_checked(vec![], 0, &[32]).unwrap_err();
        assert!(err.contains("empty corpus coverage"), "{err}");

        let err = DigestTable::from_rows_checked(vec![ok1_32.clone(), ok1_64.clone(), ok2_32.clone()], 2, &[32, 64]).unwrap_err();
        assert!(err.contains("incomplete corpus coverage"), "{err}");

        assert!(parse_tsv("").is_err());
        assert!(parse_tsv(&format!("{TSV_HEADER}\n")).is_err());
        assert!(parse_tsv("wrong\theader\tstatus\tdigest\n").is_err());
        let unsorted = format!(
            "{TSV_HEADER}\n0000000000000002\t32\tOK\t{}\n0000000000000001\t32\tOK\t{}\n",
            ok2_32.digest, ok1_32.digest
        );
        assert!(parse_tsv(&unsorted).unwrap_err().contains("unsorted"));
        let dup_tsv = format!(
            "{TSV_HEADER}\n0000000000000001\t32\tOK\t{}\n0000000000000001\t32\tOK\t{}\n",
            ok1_32.digest, ok1_32.digest
        );
        assert!(parse_tsv(&dup_tsv).unwrap_err().contains("duplicate"));
    }

    #[test]
    fn compare_tsv_detects_exact_match_blake3_diffs_refusal_diffs_and_key_drift() {
        let base_rows = vec![
            DigestRow::ok(0x10, 32, &[10, 20, 30]),
            DigestRow::refused(0x10, 64, "Lower", "unsupported wave64"),
            DigestRow::ok(0x20, 32, &[40, 50, 60]),
            DigestRow::ok(0x20, 64, &[70, 80, 90]),
        ];
        let left = DigestTable::from_rows_for_coverage(base_rows.clone(), &[0x10, 0x20], &[32, 64]).expect("left");
        let left_tsv = left.render_tsv().expect("render left");

        let exact = compare_tsv_str(&left_tsv, &left_tsv).expect("exact match");
        assert!(exact.is_exact_match());
        assert_eq!((exact.left_rows, exact.left_ok, exact.left_refused, exact.left_errors), (4, 3, 1, 0));

        let mut flipped_digest = base_rows.clone();
        flipped_digest[0] = DigestRow::ok(0x10, 32, &[10, 20, 31]);
        let right_diff = DigestTable::from_rows_for_coverage(flipped_digest, &[0x10, 0x20], &[32, 64]).expect("right");
        let err = check_tables_match(&left, &right_diff).unwrap_err();
        assert!(err.contains("1 blake3 diff(s)"), "{err}");

        let mut flipped_refusal = base_rows.clone();
        flipped_refusal[2] = DigestRow::refused(0x20, 32, "Lift", "new refusal");
        let right_ref = DigestTable::from_rows_for_coverage(flipped_refusal, &[0x10, 0x20], &[32, 64]).expect("right");
        let err = check_tables_match(&left, &right_ref).unwrap_err();
        assert!(err.contains("refusal count 1 != 2") && err.contains("1 status diff(s)"), "{err}");

        let shorter = DigestTable::from_rows_for_coverage(
            vec![base_rows[0].clone(), base_rows[1].clone()],
            &[0x10],
            &[32, 64],
        )
        .expect("shorter");
        let err = check_tables_match(&left, &shorter).unwrap_err();
        assert!(err.contains("row count 4 != 2") && err.contains("2 missing key(s)"), "{err}");
    }

    #[test]
    fn write_tsv_atomic_succeeds_and_fails_closed_on_bad_destinations() {
        let dir = unique_test_dir("atomic");
        let table = DigestTable::from_rows_for_coverage(
            vec![DigestRow::ok(0xaa, 32, &[1, 2]), DigestRow::refused(0xaa, 64, "Lift", "test")],
            &[0xaa],
            &[32, 64],
        )
        .expect("table");

        assert!(table.write_tsv_atomic(Path::new("")).is_err());
        assert!(table.write_tsv_atomic(Path::new("-")).is_err());
        assert!(table.write_tsv_atomic(&dir).is_err());

        let file_as_parent = dir.join("not-a-dir");
        std::fs::write(&file_as_parent, b"occupied").expect("write blocker");
        assert!(table.write_tsv_atomic(&file_as_parent.join("out.tsv")).is_err());

        let target = dir.join("nested").join("digests.tsv");
        table.write_tsv_atomic(&target).expect("atomic write");
        let read_back = read_tsv(&target).expect("read back");
        assert_eq!(read_back, table);
        let cmp = compare_tsv_files(&target, &target).expect("self compare");
        assert!(cmp.is_exact_match());

        let entries: Vec<_> = std::fs::read_dir(dir.join("nested"))
            .expect("read nested")
            .map(|e| e.expect("entry").file_name())
            .collect();
        assert_eq!(entries.len(), 1, "no leftover temp files expected: {entries:?}");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let ro_dir = dir.join("readonly");
            std::fs::create_dir_all(&ro_dir).expect("mkdir ro");
            std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o555)).expect("chmod 555");
            let ro_res = table.write_tsv_atomic(&ro_dir.join("out.tsv"));
            let root_bypass = OpenOptions::new().write(true).create_new(true).open(ro_dir.join("root-check")).is_ok();
            std::fs::set_permissions(&ro_dir, std::fs::Permissions::from_mode(0o755)).expect("chmod 755");
            if root_bypass {
                std::fs::remove_file(ro_dir.join("root-check")).expect("rm probe");
            } else {
                assert!(ro_res.is_err(), "writing to read-only dir must fail closed");
            }
        }

        std::fs::remove_dir_all(&dir).expect("cleanup test dir");
    }
}
