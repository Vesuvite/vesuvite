use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read};
use std::path::Path;
use std::time::UNIX_EPOCH;

use crate::gpu_probe::hex_lower;
use crate::model::{
    CacheProbeInput, CacheReadiness, CacheReport, DriverCacheFile, DriverCacheKind, DriverKind,
    EnvProfile, FileFacts, GpuInfo, HeaderProblem, JournalSnapshot, OldStoreDir, PipelineScope,
    PrewarmAttempt, PrewarmStamp, RecordCounts, SetupReason, ShaderGeneration, StoreDirReport,
    StoreHeader,
};

mod scan;

pub use scan::scan_index;

pub const MAGIC: [u8; 8] = *b"VSVPB2\0\0";
pub const HEADER_LEN: usize = 64;
pub const RECORD_LEN: usize = 64;
pub const FORMAT_VERSION: u32 = 3;

const CATALOG_FILE: &str = "created-pipelines.bin";
const STORES_DIR: &str = "pipeline-binaries";
const JOURNAL_DIR: &str = ".journal";
const IDX_FILE: &str = "pipelines.bin.idx";
const DAT_FILE: &str = "pipelines.bin.dat";
const VK_PIPELINE_CACHE_HEADER_LEN: usize = 32;
const VK_PIPELINE_CACHE_HEADER_VERSION_ONE: u32 = 1;
const MAX_WARMED_NAMES_SCAN_BYTES: u64 = 1024 * 1024;
const WARMED_BUILD_HEX_LEN: usize = 64;
const WARMED_FP_HEX_LEN: usize = 32;
const JOURNAL_GEN_HEX_LEN: usize = 32;

pub fn probe(input: &CacheProbeInput) -> CacheReport {
    let catalog = file_facts(&input.pipelines_dir.join(CATALOG_FILE));

    let mut stores = Vec::new();
    let mut old_dirs = Vec::new();
    let pb_dir = input.pipelines_dir.join(STORES_DIR);
    let pb_is_real_dir =
        std::fs::symlink_metadata(&pb_dir).is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir());
    if pb_is_real_dir && let Ok(entries) = std::fs::read_dir(&pb_dir) {
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() || !ft.is_dir() {
                continue;
            }
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            if is_hex_lower(name, 16) {
                stores.push(inspect_store_dir(
                    &pb_dir,
                    &entry.path(),
                    name,
                    input.check_locks,
                ));
            } else if let Some((base, created_unix, seq)) = parse_old_dir(name) {
                old_dirs.push(OldStoreDir {
                    path: entry.path(),
                    base,
                    created_unix,
                    seq,
                });
            }
        }
    }
    stores.sort_by(|a, b| a.dir_name.cmp(&b.dir_name));
    old_dirs.sort_by(|a, b| a.path.cmp(&b.path));

    let active_store = stores
        .iter()
        .enumerate()
        .filter(|(_, s)| s.header.is_ok())
        .max_by_key(|(_, s)| {
            (
                s.idx.map_or(0, |f| f.modified_unix),
                s.records.valid_records,
                s.header.as_ref().map_or(0, |h| h.created_unix),
            )
        })
        .map(|(i, _)| i);

    let mut driver_caches = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&input.pipelines_dir) {
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_file() {
                continue;
            }
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            let Some((kind, uuid_hex, suffixes)) = parse_driver_cache_name(name) else {
                continue;
            };
            let path = entry.path();
            let Some(facts) = file_facts(&path) else {
                continue;
            };
            let (header_valid, warmed_build_hex) = match kind {
                DriverCacheKind::PipelineCache => {
                    (has_valid_vk_pipeline_cache_header(&path, &uuid_hex), None)
                }
                DriverCacheKind::WarmedNames => {
                    let build = validate_warmed_names_file(&path);
                    (build.is_some(), build)
                }
            };
            driver_caches.push(DriverCacheFile {
                kind,
                uuid_hex,
                suffixes,
                facts,
                header_valid,
                warmed_build_hex,
            });
        }
    }
    driver_caches.sort_by(|a, b| {
        a.uuid_hex
            .cmp(&b.uuid_hex)
            .then_with(|| driver_kind_rank(a.kind).cmp(&driver_kind_rank(b.kind)))
            .then_with(|| a.suffixes.cmp(&b.suffixes))
    });

    let journal = probe_journal(&input.shaders_dir);
    let busy = stores.iter().any(|s| s.locked == Some(true));
    let total_bytes = dir_size(&input.pipelines_dir);

    let engine = input.engine.as_ref().map_or_else(
        crate::model::EngineFingerprint::default,
        |e| crate::engine_fp::fingerprint(e, crate::engine_fp::global_memo()),
    );
    let mut report = CacheReport {
        pipelines_dir: input.pipelines_dir.clone(),
        pipelines_from: input.pipelines_from.clone(),
        catalog,
        stores,
        active_store,
        old_dirs,
        driver_caches,
        journal,
        busy,
        locks_checked: input.check_locks,
        total_bytes,
        readiness: CacheReadiness::NoCatalog,
        probe_gen: 0,
        engine,
        engine_selection_gen: input.engine_selection_gen,
    };
    report.readiness = classify(
        &report,
        input.gpu_uuid_hex.as_deref(),
        &input.env_fingerprint,
        input.stamp.as_ref(),
        input.attempt.as_ref(),
    );
    report
}

fn inspect_store_dir(
    pb_dir: &Path,
    dir: &Path,
    dir_name: &str,
    check_locks: bool,
) -> StoreDirReport {
    let idx_path = dir.join(IDX_FILE);
    let dat_path = dir.join(DAT_FILE);
    let idx = file_facts(&idx_path);
    let dat = file_facts(&dat_path);

    let mut file_id = None;
    let (header, records) = match File::open(&idx_path) {
        Err(_) => (Err(HeaderProblem::Missing), RecordCounts::default()),
        Ok(mut idx_file) => {
            file_id = file_identity_of(&idx_file);
            let mut idx_bytes = Vec::new();
            match idx_file.read_to_end(&mut idx_bytes) {
                Err(_) => (Err(HeaderProblem::Missing), RecordCounts::default()),
                Ok(_) => match parse_header(&idx_bytes, dir_name) {
                    Err(problem) => (Err(problem), RecordCounts::default()),
                    Ok(hdr) => {
                        if idx_bytes.len() < HEADER_LEN {
                            (Err(HeaderProblem::Short), RecordCounts::default())
                        } else {
                            match open_and_read_header_64(&dat_path) {
                                Ok((mut dat_file, dat_hdr)) if dat_hdr == idx_bytes[..HEADER_LEN] => {
                                    let dat_len = dat_file
                                        .metadata()
                                        .map_or_else(|_| dat.map_or(0, |f| f.len), |m| m.len());
                                    (Ok(hdr), scan_index(&idx_bytes, &mut dat_file, dat_len))
                                }
                                _ => (Err(HeaderProblem::IdxDatDisagree), RecordCounts::default()),
                            }
                        }
                    }
                },
            }
        }
    };

    let locked = if check_locks {
        let lock_path = pb_dir.join(format!("{dir_name}.lock"));
        lock_is_held(&lock_path).ok()
    } else {
        None
    };

    StoreDirReport {
        dir_name: dir_name.to_owned(),
        path: dir.to_path_buf(),
        header,
        idx,
        dat,
        records,
        locked,
        file_id,
    }
}

pub fn read_store_identity(dir: &Path) -> Option<crate::model::StoreIdentity> {
    let dir_name = dir.file_name()?.to_str()?;
    let mut file = File::open(dir.join(IDX_FILE)).ok()?;
    let file_id = file_identity_of(&file);
    let mut buf = [0u8; HEADER_LEN];
    file.read_exact(&mut buf).ok()?;
    let hdr = parse_header(&buf, dir_name).ok()?;
    Some(crate::model::StoreIdentity {
        created_unix: hdr.created_unix,
        file_id,
    })
}

#[cfg(unix)]
fn file_identity_of(file: &File) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    file.metadata().ok().map(|m| (m.dev(), m.ino()))
}

#[cfg(windows)]
fn file_identity_of(file: &File) -> Option<(u64, u64)> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };

    let handle = file.as_raw_handle() as HANDLE;
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    let ok = unsafe { GetFileInformationByHandle(handle, &mut info) };
    if ok == 0 {
        return None;
    }
    let idx = (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow);
    Some((u64::from(info.dwVolumeSerialNumber), idx))
}

#[cfg(not(any(unix, windows)))]
fn file_identity_of(_file: &File) -> Option<(u64, u64)> {
    None
}

fn open_and_read_header_64(path: &Path) -> io::Result<(File, [u8; HEADER_LEN])> {
    let mut file = File::open(path)?;
    let mut buf = [0u8; HEADER_LEN];
    file.read_exact(&mut buf)?;
    Ok((file, buf))
}

fn file_facts(path: &Path) -> Option<FileFacts> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let modified_unix = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    Some(FileFacts {
        len: meta.len(),
        modified_unix,
    })
}

fn driver_kind_rank(kind: DriverCacheKind) -> u8 {
    match kind {
        DriverCacheKind::PipelineCache => 0,
        DriverCacheKind::WarmedNames => 1,
    }
}

fn is_hex_lower(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn parse_header(buf: &[u8], dir_name: &str) -> Result<StoreHeader, HeaderProblem> {
    if buf.len() < 56 {
        return Err(HeaderProblem::Short);
    }
    if buf[0..8] != MAGIC {
        return Err(HeaderProblem::BadMagic);
    }
    let version = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
    if version != FORMAT_VERSION {
        return Err(HeaderProblem::BadVersion(version));
    }
    let flags = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
    if flags != 0 {
        return Err(HeaderProblem::BadFlags(flags));
    }
    if hex_lower(&buf[16..24]) != dir_name {
        return Err(HeaderProblem::DirNameMismatch);
    }
    let fingerprint_hex = hex_lower(&buf[16..48]);
    let created_unix = u64::from_le_bytes([
        buf[48], buf[49], buf[50], buf[51], buf[52], buf[53], buf[54], buf[55],
    ]);
    Ok(StoreHeader {
        version,
        flags,
        fingerprint_hex,
        created_unix,
    })
}

pub fn crc4(bytes: &[u8]) -> u32 {
    let h = blake3::hash(bytes);
    let b = h.as_bytes();
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

pub fn parse_old_dir(name: &str) -> Option<(String, Option<u64>, Option<u32>)> {
    let stem = name.strip_suffix(".old")?;
    let mut parts = stem.split('.');
    let base = parts.next()?;
    if !is_hex_lower(base, 16) {
        return None;
    }
    let created_unix = match parts.next() {
        None => return Some((base.to_owned(), None, None)),
        Some(s) => s.parse::<u64>().ok()?,
    };
    let seq = match parts.next() {
        None => None,
        Some(s) => Some(s.parse::<u32>().ok()?),
    };
    if parts.next().is_some() {
        return None;
    }
    Some((base.to_owned(), Some(created_unix), seq))
}

pub fn parse_driver_cache_name(name: &str) -> Option<(DriverCacheKind, String, Vec<String>)> {
    let (kind, rest) = if let Some(r) = name
        .strip_prefix("vk-pipeline-cache-")
        .and_then(|s| s.strip_suffix(".bin"))
    {
        (DriverCacheKind::PipelineCache, r)
    } else {
        let r = name
            .strip_prefix("vk-warmed-names-")
            .and_then(|s| s.strip_suffix(".txt"))?;
        (DriverCacheKind::WarmedNames, r)
    };

    if rest.len() < 32 || !rest.is_char_boundary(32) {
        return None;
    }
    let (uuid, tail) = rest.split_at(32);
    if !is_hex_lower(uuid, 32) {
        return None;
    }
    let suffixes = if tail.is_empty() {
        Vec::new()
    } else {
        let after_dash = tail.strip_prefix('-')?;
        if after_dash.split('-').any(str::is_empty) {
            return None;
        }
        after_dash.split('-').map(str::to_owned).collect()
    };

    Some((kind, uuid.to_owned(), suffixes))
}

fn has_valid_vk_pipeline_cache_header(path: &Path, expected_uuid_hex: &str) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let Ok(meta) = file.metadata() else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    let file_len = meta.len();
    if file_len <= VK_PIPELINE_CACHE_HEADER_LEN as u64 {
        return false;
    }
    let mut hdr = [0u8; VK_PIPELINE_CACHE_HEADER_LEN];
    if file.read_exact(&mut hdr).is_err() {
        return false;
    }
    valid_vk_pipeline_cache_header(&hdr, file_len, expected_uuid_hex)
}

fn valid_vk_pipeline_cache_header(
    hdr: &[u8; VK_PIPELINE_CACHE_HEADER_LEN],
    file_len: u64,
    expected_uuid_hex: &str,
) -> bool {
    let header_size = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let header_version = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    let vendor_id = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    header_size >= VK_PIPELINE_CACHE_HEADER_LEN as u32
        && header_version == VK_PIPELINE_CACHE_HEADER_VERSION_ONE
        && vendor_id != 0
        && file_len > u64::from(header_size)
        && hex_lower(&hdr[16..32]) == expected_uuid_hex
}

fn is_valid_warmed_fp(fp: &str) -> bool {
    fp.len() == WARMED_FP_HEX_LEN && fp.bytes().all(|b| b.is_ascii_hexdigit())
}

fn probe_journal(shaders_dir: &Path) -> JournalSnapshot {
    if shaders_dir.as_os_str().is_empty() {
        return JournalSnapshot::default();
    }
    let journal_dir = shaders_dir.join(JOURNAL_DIR);
    let is_real_dir = std::fs::symlink_metadata(&journal_dir)
        .is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir());
    if !is_real_dir {
        return JournalSnapshot::default();
    }
    let Ok(entries) = std::fs::read_dir(&journal_dir) else {
        return JournalSnapshot::default();
    };
    let mut present_gens = Vec::new();
    let mut newest: Option<(u128, String)> = None;
    for entry in entries.flatten() {
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        let Some(stem) = name.strip_suffix(".keys") else {
            continue;
        };
        if !is_hex_lower(stem, JOURNAL_GEN_HEX_LEN) {
            continue;
        }
        let Ok(meta) = std::fs::symlink_metadata(entry.path()) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            continue;
        }
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0u128, |d| d.as_nanos());
        let gen_owned = stem.to_owned();
        let is_newer = match &newest {
            None => true,
            Some((best_ns, best_stem)) => {
                (mtime_ns, gen_owned.as_str()) > (*best_ns, best_stem.as_str())
            }
        };
        if is_newer {
            newest = Some((mtime_ns, gen_owned.clone()));
        }
        present_gens.push(gen_owned);
    }
    present_gens.sort();
    present_gens.dedup();
    JournalSnapshot {
        newest_gen: newest.map(|(_, stem)| stem),
        present_gens,
    }
}

fn validate_warmed_names_file(path: &Path) -> Option<String> {
    let file = File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() == 0 {
        return None;
    }
    let mut reader = BufReader::new(file.take(MAX_WARMED_NAMES_SCAN_BYTES));
    let mut line = String::new();
    if reader.read_line(&mut line).ok().unwrap_or(0) == 0 {
        return None;
    }
    let build_tag = line.trim().strip_prefix("#build=")?;
    if !is_hex_lower(build_tag, WARMED_BUILD_HEX_LEN) {
        return None;
    }
    let build_hex = build_tag.to_owned();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => return None,
            Ok(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if let Some((key, fp)) = trimmed.split_once('\t')
                    && !key.trim().is_empty()
                    && is_valid_warmed_fp(fp.trim())
                {
                    return Some(build_hex);
                }
            }
        }
    }
}

fn env_str<'a>(env: &'a EnvProfile, key: &str) -> Option<&'a str> {
    env.get(key).and_then(|v| v.to_str())
}

fn env_default_on(env: &EnvProfile, key: &str) -> bool {
    let Some(v) = env_str(env, key) else {
        return true;
    };
    let t = v.trim();
    !(t == "0"
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("no"))
}

fn env_default_off(env: &EnvProfile, key: &str) -> bool {
    let Some(v) = env_str(env, key) else {
        return false;
    };
    let t = v.trim();
    t == "1"
        || t.eq_ignore_ascii_case("true")
        || t.eq_ignore_ascii_case("on")
        || t.eq_ignore_ascii_case("yes")
}

fn mesa_cache_disabled(val: Option<&str>) -> bool {
    val.map(str::trim)
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

fn in_memory_cache_policy(
    vesuvite_env: Option<&str>,
    driver: DriverKind,
    gl_disk_cache: Option<&str>,
    mesa_cache_disable: Option<&str>,
) -> bool {
    match vesuvite_env.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => {
            let nvidia_glcache = driver == DriverKind::NvidiaProprietary
                && gl_disk_cache.map(str::trim) != Some("0");
            let radv_disk_cache =
                driver == DriverKind::MesaRadv && !mesa_cache_disabled(mesa_cache_disable);
            !(nvidia_glcache || radv_disk_cache)
        }
    }
}

pub fn expected_driver_suffixes(gpu: &GpuInfo, env: &EnvProfile) -> Option<Vec<String>> {
    let pipeline_binary_active =
        gpu.pipeline_binary_capable && env_default_on(env, "VSV_VK_PIPELINE_BINARY");
    if pipeline_binary_active {
        return None;
    }

    let caps = gpu.cache_mode_caps;
    let maint8 = caps.maint8 && env_default_on(env, "VSV_VK_MAINT8");
    let descbuf = caps.descbuf && env_default_on(env, "VSV_VK_DESC_BUFFER");
    let eds3_on = env_default_on(env, "VSV_VK_EDS3");
    let eds3_depth_clip = caps.eds3_depth_clip && eds3_on;
    let eds3_polygon_mode = caps.eds3_polygon_mode && eds3_on;
    let gpl_lto = caps.gpl_lto && env_default_on(env, "VSV_VK_GPL_LTO");
    let depth_bias_control = caps.depth_bias_control;
    let depth_clamp_zero_one = caps.depth_clamp_zero_one;
    let robust_on = env_default_off(env, "VSV_VK_ROBUST_ACCESS");
    let rba = robust_on && caps.robust_buffer_access;
    let rba2 = robust_on && caps.robust_buffer_access && caps.robust_buffer_access2;
    let ria2 = robust_on && caps.robust_image_access2;
    let prba2ssbo = env_default_on(env, "VSV_VK_ROBUST_SSBO_LOADS")
        && if descbuf {
            caps.pipeline_robustness_ssbo2_descbuf
        } else {
            caps.pipeline_robustness_ssbo2
        };

    let mut suffixes = Vec::new();
    for (enabled, token) in [
        (maint8, "maint8"),
        (descbuf, "descbuf"),
        (eds3_depth_clip, "eds3dc"),
        (eds3_polygon_mode, "eds3pm"),
        (gpl_lto, "lto"),
        (depth_bias_control, "dbc"),
        (depth_clamp_zero_one, "dczo"),
        (rba, "rba"),
        (rba2, "rba2"),
        (ria2, "ria2"),
        (prba2ssbo, "prba2ssbo"),
    ] {
        if enabled {
            suffixes.push(token.to_owned());
        }
    }

    let in_memory = in_memory_cache_policy(
        env_str(env, "VSV_VK_PIPELINE_CACHE"),
        gpu.driver,
        env_str(env, "__GL_SHADER_DISK_CACHE"),
        env_str(env, "MESA_SHADER_CACHE_DISABLE"),
    );
    if !in_memory {
        suffixes.push("drv".to_owned());
    }
    Some(suffixes)
}

fn is_usable_driver_cache(c: &DriverCacheFile, expected_suffixes: Option<&[String]>) -> bool {
    if !c.header_valid || c.facts.len == 0 || c.suffixes.iter().any(|s| s == "pbin") {
        return false;
    }
    let is_drv_tail = |suffixes: &[String]| suffixes.last().map(String::as_str) == Some("drv");
    match expected_suffixes {
        Some(want) => {
            if c.suffixes.as_slice() != want {
                return false;
            }
            let expected_kind = if is_drv_tail(want) {
                DriverCacheKind::WarmedNames
            } else {
                DriverCacheKind::PipelineCache
            };
            c.kind == expected_kind
        }
        None => match c.kind {
            DriverCacheKind::WarmedNames => is_drv_tail(&c.suffixes),
            DriverCacheKind::PipelineCache => !c.suffixes.iter().any(|s| s == "drv"),
        },
    }
}

pub(crate) fn observed_warmed_build_hex<'a>(
    report: &'a CacheReport,
    target_uuid: Option<&str>,
    expected_driver_suffixes: Option<&[String]>,
) -> Option<&'a str> {
    let req_suffixes = expected_driver_suffixes?;
    let uuid = target_uuid.filter(|u| !u.is_empty())?;
    report
        .driver_caches
        .iter()
        .filter(|c| {
            c.kind == DriverCacheKind::WarmedNames
                && c.uuid_hex == uuid
                && is_usable_driver_cache(c, Some(req_suffixes))
                && c.warmed_build_hex.is_some()
        })
        .max_by_key(|c| c.facts.modified_unix)
        .and_then(|c| c.warmed_build_hex.as_deref())
}

pub(crate) fn shader_gen_drifted(
    stamped: Option<&ShaderGeneration>,
    observed_warmed_build_hex: Option<&str>,
) -> bool {
    let Some(st) = stamped else {
        return false;
    };
    matches!(
        (st.warmed_build_hex.as_deref(), observed_warmed_build_hex),
        (Some(a), Some(b)) if a != b
    )
}

#[allow(dead_code)]
pub(crate) fn capture_shader_generation(
    report: &CacheReport,
    target_uuid: Option<&str>,
    expected_driver_suffixes: Option<&[String]>,
) -> Option<ShaderGeneration> {
    let journal_gen = report.journal.newest_gen.clone();
    let warmed_build_hex =
        observed_warmed_build_hex(report, target_uuid, expected_driver_suffixes).map(str::to_owned);
    if journal_gen.is_none() && warmed_build_hex.is_none() {
        None
    } else {
        Some(ShaderGeneration {
            journal_gen,
            warmed_build_hex,
        })
    }
}

pub fn classify(
    report: &CacheReport,
    gpu_uuid_hex: Option<&str>,
    env_fingerprint: &str,
    stamp: Option<&PrewarmStamp>,
    attempt: Option<&PrewarmAttempt>,
) -> CacheReadiness {
    classify_for_mode(report, gpu_uuid_hex, env_fingerprint, stamp, attempt, None, None)
}

pub fn classify_for_mode(
    report: &CacheReport,
    gpu_uuid_hex: Option<&str>,
    env_fingerprint: &str,
    stamp: Option<&PrewarmStamp>,
    attempt: Option<&PrewarmAttempt>,
    prefer_v3: Option<bool>,
    expected_driver_suffixes: Option<&[String]>,
) -> CacheReadiness {
    classify_for_scope(
        report,
        gpu_uuid_hex,
        env_fingerprint,
        stamp,
        attempt,
        prefer_v3,
        expected_driver_suffixes,
        None,
    )
}

/// A Bounded stamp cannot satisfy a Full request; Full covers Bounded, and legacy stamps (no scope) stay accepted.
fn stamp_scope_insufficient(
    stamp_scope: Option<PipelineScope>,
    desired_scope: Option<PipelineScope>,
) -> bool {
    matches!(
        (stamp_scope, desired_scope),
        (Some(PipelineScope::Bounded), Some(PipelineScope::Full))
    )
}

#[allow(clippy::too_many_arguments)]
pub fn classify_for_scope(
    report: &CacheReport,
    gpu_uuid_hex: Option<&str>,
    env_fingerprint: &str,
    stamp: Option<&PrewarmStamp>,
    attempt: Option<&PrewarmAttempt>,
    prefer_v3: Option<bool>,
    expected_driver_suffixes: Option<&[String]>,
    desired_scope: Option<PipelineScope>,
) -> CacheReadiness {
    let bound_v3_dir = attempt
        .filter(|a| a.pipelines_dir == report.pipelines_dir)
        .and_then(|a| a.v3_store_dir.as_deref())
        .or_else(|| {
            stamp
                .filter(|s| s.pipelines_dir == report.pipelines_dir)
                .and_then(|s| s.v3_store_dir.as_deref())
        });
    if is_busy_for_target(report, bound_v3_dir) {
        return CacheReadiness::Busy;
    }
    let Some(catalog) = report.catalog.filter(|c| c.len > 0) else {
        return CacheReadiness::NoCatalog;
    };
    if let Some(a) = attempt
        && attempt_matches(
            a,
            &report.pipelines_dir,
            env_fingerprint,
            catalog.len,
            catalog.modified_unix,
            gpu_uuid_hex,
        )
    {
        if a.engine
            .as_ref()
            .is_some_and(|e| !e.same_executable(&report.engine))
        {
            return CacheReadiness::NeedsSetup {
                reason: SetupReason::EngineUpdated,
            };
        }
        return CacheReadiness::NeedsSetup {
            reason: SetupReason::Incomplete {
                progress: (a.total > 0).then_some((a.done, a.total)),
            },
        };
    }
    if let (Some(st), Some(now)) = (stamp, gpu_uuid_hex)
        && st.pipeline_cache_uuid_hex != now
    {
        return CacheReadiness::DriverChanged {
            was: Some(st.pipeline_cache_uuid_hex.clone()),
            now: now.to_owned(),
        };
    }

    let active_store = report.active_store.and_then(|i| report.stores.get(i));
    let active_has_records =
        active_store.is_some_and(|s| s.header.is_ok() && s.records.pipelines > 0);
    let active_idx_mtime = active_store.and_then(|s| s.idx).map(|f| f.modified_unix);

    if stamp.is_none()
        && let Some(now) = gpu_uuid_hex
    {
        let has_matching_drv = report
            .driver_caches
            .iter()
            .any(|c| is_usable_driver_cache(c, expected_driver_suffixes) && c.uuid_hex == now);
        let newest_mismatched = report
            .driver_caches
            .iter()
            .filter(|c| c.uuid_hex != now)
            .max_by_key(|c| c.facts.modified_unix);
        if !has_matching_drv && let Some(mismatched) = newest_mismatched {
            let v3_suppresses = match prefer_v3 {
                Some(false) => false,
                Some(true) | None => {
                    active_has_records
                        && active_idx_mtime
                            .is_some_and(|idx_mtime| idx_mtime > mismatched.facts.modified_unix)
                }
            };
            if !v3_suppresses {
                return CacheReadiness::DriverChanged {
                    was: Some(mismatched.uuid_hex.clone()),
                    now: now.to_owned(),
                };
            }
        }
    }

    let mut stale_reason = None;
    if let Some(st) = stamp {
        let target_uuid = gpu_uuid_hex.or(Some(st.pipeline_cache_uuid_hex.as_str()));
        let obs_warmed = observed_warmed_build_hex(report, target_uuid, expected_driver_suffixes);
        if !st
            .engine
            .as_ref()
            .is_some_and(|e| e.same_executable(&report.engine))
            || shader_gen_drifted(st.shader_gen.as_ref(), obs_warmed)
        {
            stale_reason = Some(SetupReason::EngineUpdated);
        } else if st.env_fingerprint != env_fingerprint
            || stamp_scope_insufficient(st.scope, desired_scope)
        {
            stale_reason = Some(SetupReason::EnvChanged);
        } else {
            let target_uuid = target_uuid.unwrap_or("");
            let matching_driver_cache = !target_uuid.is_empty()
                && report.driver_caches.iter().any(|c| {
                    is_usable_driver_cache(c, expected_driver_suffixes)
                        && c.uuid_hex == target_uuid
                });
            let matching_v3_store = match st.v3_store_dir.as_deref() {
                Some(expected_dir) => report
                    .stores
                    .iter()
                    .find(|s| store_matches_dir(s, expected_dir))
                    .is_some_and(|s| {
                        s.header.as_ref().is_ok_and(|h| {
                            st.v3_store_identity.is_none_or(|id| {
                                h.created_unix == id.created_unix
                                    && id.file_id.is_none_or(|want| s.file_id == Some(want))
                            })
                        }) && s.records.pipelines > 0
                    }),
                None => active_has_records,
            };
            let has_ready_evidence = match prefer_v3 {
                Some(true) => matching_v3_store,
                Some(false) => matching_driver_cache,
                None => matching_v3_store || matching_driver_cache,
            };
            if st.pipelines_dir == report.pipelines_dir && has_ready_evidence {
                return CacheReadiness::Ready;
            }
            stale_reason = Some(SetupReason::CacheMissing);
        }
    }

    if let Some(reason) = stale_reason {
        return CacheReadiness::NeedsSetup { reason };
    }

    let inferred_from_store =
        active_has_records && active_idx_mtime.is_some_and(|mtime| mtime >= catalog.modified_unix);
    let inferred_from_driver = gpu_uuid_hex.is_some_and(|now| {
        report.driver_caches.iter().any(|c| {
            is_usable_driver_cache(c, expected_driver_suffixes)
                && c.uuid_hex == now
                && c.facts.modified_unix >= catalog.modified_unix
        })
    });
    let inferred_ready = match prefer_v3 {
        Some(true) => inferred_from_store,
        Some(false) => inferred_from_driver,
        None => inferred_from_store || inferred_from_driver,
    };
    if inferred_ready {
        return CacheReadiness::NeedsSetup {
            reason: SetupReason::Incomplete { progress: None },
        };
    }

    CacheReadiness::NeedsSetup {
        reason: SetupReason::NeverPrepared,
    }
}

pub(crate) fn is_busy_for_target(report: &CacheReport, target_dir: Option<&Path>) -> bool {
    if let Some(dir) = target_dir
        && report.stores.iter().any(|s| s.locked == Some(true))
        && let Some(store) = report.stores.iter().find(|s| store_matches_dir(s, dir))
        && let Some(locked) = store.locked
    {
        return locked;
    }
    report.busy
}

pub(crate) fn store_matches_dir(store: &StoreDirReport, target: &Path) -> bool {
    store.path == target
        || target
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|name| name == store.dir_name)
}

pub(crate) fn attempt_matches(
    attempt: &PrewarmAttempt,
    pipelines_dir: &Path,
    env_fingerprint: &str,
    catalog_len: u64,
    catalog_modified_unix: u64,
    gpu_uuid_hex: Option<&str>,
) -> bool {
    attempt.pipelines_dir == pipelines_dir
        && attempt.env_fingerprint == env_fingerprint
        && attempt.catalog_len == catalog_len
        && attempt.catalog_modified_unix == catalog_modified_unix
        && gpu_uuid_hex.is_none_or(|now| {
            !attempt.pipeline_cache_uuid_hex.is_empty() && attempt.pipeline_cache_uuid_hex == now
        })
}

pub fn lock_is_held(lock_path: &Path) -> io::Result<bool> {
    let file = match OpenOptions::new().read(true).open(lock_path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    lock_is_held_file(&file)
}

#[cfg(unix)]
fn lock_is_held_file(file: &File) -> io::Result<bool> {
    use std::os::unix::io::AsRawFd;
    let fd = file.as_raw_fd();
    loop {
        let rc = unsafe { libc::flock(fd, libc::LOCK_SH | libc::LOCK_NB) };
        if rc == 0 {
            let _ = unsafe { libc::flock(fd, libc::LOCK_UN) };
            return Ok(false);
        }
        let err = io::Error::last_os_error();
        match err.raw_os_error() {
            Some(code) if code == libc::EINTR => continue,
            Some(code) if code == libc::EWOULDBLOCK || code == libc::EAGAIN => return Ok(true),
            _ => return Err(err),
        }
    }
}

#[cfg(windows)]
fn lock_is_held_file(file: &File) -> io::Result<bool> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{ERROR_IO_PENDING, ERROR_LOCK_VIOLATION, HANDLE};
    use windows_sys::Win32::Storage::FileSystem::{
        LOCKFILE_FAIL_IMMEDIATELY, LockFileEx, UnlockFileEx,
    };
    use windows_sys::Win32::System::IO::OVERLAPPED;

    let handle = file.as_raw_handle() as HANDLE;
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    let ok = unsafe { LockFileEx(handle, LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &mut overlapped) };
    if ok != 0 {
        let mut unlock_ov: OVERLAPPED = unsafe { std::mem::zeroed() };
        let _ = unsafe { UnlockFileEx(handle, 0, 1, 0, &mut unlock_ov) };
        return Ok(false);
    }
    let err = io::Error::last_os_error();
    let code = err.raw_os_error();
    if code == Some(ERROR_LOCK_VIOLATION as i32) || code == Some(ERROR_IO_PENDING as i32) {
        return Ok(true);
    }
    Err(err)
}

#[cfg(not(any(unix, windows)))]
fn lock_is_held_file(_file: &File) -> io::Result<bool> {
    Ok(false)
}

pub fn remove_old_dirs(report: &CacheReport) -> io::Result<usize> {
    if report.old_dirs.is_empty() {
        return Ok(0);
    }
    remove_old_dirs_impl(report)
}

#[cfg(unix)]
struct DirGuard {
    ptr: *mut libc::DIR,
}

#[cfg(unix)]
impl DirGuard {
    fn from_fd(fd: std::os::fd::OwnedFd) -> io::Result<Self> {
        use std::os::fd::IntoRawFd;
        let raw = fd.into_raw_fd();
        let ptr = unsafe { libc::fdopendir(raw) };
        if ptr.is_null() {
            let err = io::Error::last_os_error();
            let _ = unsafe { libc::close(raw) };
            return Err(err);
        }
        Ok(Self { ptr })
    }

    fn raw_fd(&self) -> std::os::fd::RawFd {
        unsafe { libc::dirfd(self.ptr) }
    }
}

#[cfg(unix)]
impl Drop for DirGuard {
    fn drop(&mut self) {
        unsafe {
            libc::closedir(self.ptr);
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn clear_errno() {
    unsafe {
        *libc::__errno_location() = 0;
    }
}

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "openbsd"
))]
fn clear_errno() {
    unsafe {
        *libc::__error() = 0;
    }
}

#[cfg(unix)]
fn open_dir_nofollow(path: &Path) -> io::Result<Option<std::os::fd::OwnedFd>> {
    use std::ffi::CString;
    use std::os::fd::{FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;

    let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
        return Ok(None);
    };
    let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
    loop {
        let fd = unsafe { libc::open(cpath.as_ptr(), flags) };
        if fd >= 0 {
            return Ok(Some(unsafe { OwnedFd::from_raw_fd(fd) }));
        }
        let err = io::Error::last_os_error();
        match err.raw_os_error() {
            Some(code) if code == libc::EINTR => continue,
            Some(code) if code == libc::ENOENT || code == libc::ENOTDIR || code == libc::ELOOP => {
                return Ok(None);
            }
            _ => return Err(err),
        }
    }
}

#[cfg(unix)]
fn openat_dir_nofollow(
    dir_fd: std::os::fd::RawFd,
    name: &std::ffi::CStr,
) -> io::Result<Option<std::os::fd::OwnedFd>> {
    use std::os::fd::{FromRawFd, OwnedFd};

    let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
    loop {
        let fd = unsafe { libc::openat(dir_fd, name.as_ptr(), flags) };
        if fd >= 0 {
            return Ok(Some(unsafe { OwnedFd::from_raw_fd(fd) }));
        }
        let err = io::Error::last_os_error();
        match err.raw_os_error() {
            Some(code) if code == libc::EINTR => continue,
            Some(code) if code == libc::ENOENT || code == libc::ENOTDIR || code == libc::ELOOP => {
                return Ok(None);
            }
            _ => return Err(err),
        }
    }
}

#[cfg(unix)]
fn unlinkat_entry(
    dir_fd: std::os::fd::RawFd,
    name: &std::ffi::CStr,
    flags: libc::c_int,
) -> io::Result<bool> {
    loop {
        let rc = unsafe { libc::unlinkat(dir_fd, name.as_ptr(), flags) };
        if rc == 0 {
            return Ok(true);
        }
        let err = io::Error::last_os_error();
        match err.raw_os_error() {
            Some(code) if code == libc::EINTR => continue,
            Some(code) if code == libc::ENOENT => return Ok(false),
            _ => return Err(err),
        }
    }
}

#[cfg(unix)]
fn read_dir_entry_names(dir: &DirGuard) -> io::Result<Vec<std::ffi::CString>> {
    use std::ffi::CStr;

    let mut names = Vec::new();
    loop {
        clear_errno();
        let entry = unsafe { libc::readdir(dir.ptr) };
        if entry.is_null() {
            let err = io::Error::last_os_error();
            if err.raw_os_error().is_some_and(|code| code != 0) {
                return Err(err);
            }
            break;
        }
        let name = unsafe { CStr::from_ptr((*entry).d_name.as_ptr()) };
        if name.to_bytes() != b"." && name.to_bytes() != b".." {
            names.push(name.to_owned());
        }
    }
    Ok(names)
}

#[cfg(unix)]
fn drain_dir_fd(dir_fd: std::os::fd::OwnedFd) -> io::Result<()> {
    let dir = DirGuard::from_fd(dir_fd)?;
    let names = read_dir_entry_names(&dir)?;
    let raw_fd = dir.raw_fd();
    for name in names {
        match unlinkat_entry(raw_fd, &name, 0) {
            Ok(_) => {}
            Err(e)
                if matches!(
                    e.raw_os_error(),
                    Some(code) if code == libc::EISDIR || code == libc::EPERM
                ) =>
            {
                if let Some(child_fd) = openat_dir_nofollow(raw_fd, &name)? {
                    drain_dir_fd(child_fd)?;
                    let _ = unlinkat_entry(raw_fd, &name, libc::AT_REMOVEDIR)?;
                } else {
                    let _ = unlinkat_entry(raw_fd, &name, 0)?;
                }
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn remove_old_dirs_impl(report: &CacheReport) -> io::Result<usize> {
    use std::ffi::CString;
    use std::os::fd::AsRawFd;

    let Some(root_fd) = open_dir_nofollow(&report.pipelines_dir)? else {
        return Ok(0);
    };
    let Some(pb_fd) = openat_dir_nofollow(root_fd.as_raw_fd(), c"pipeline-binaries")? else {
        return Ok(0);
    };
    let expected_pb = report.pipelines_dir.join(STORES_DIR);
    let mut removed = 0usize;
    for old in &report.old_dirs {
        if old.path.parent() != Some(expected_pb.as_path()) {
            continue;
        }
        let Some(name) = old.path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if parse_old_dir(name).is_none() {
            continue;
        }
        let Ok(cname) = CString::new(name) else {
            continue;
        };
        let Some(old_fd) = openat_dir_nofollow(pb_fd.as_raw_fd(), &cname)? else {
            continue;
        };
        drain_dir_fd(old_fd)?;
        if unlinkat_entry(pb_fd.as_raw_fd(), &cname, libc::AT_REMOVEDIR)? {
            removed += 1;
        }
    }
    Ok(removed)
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn split_windows_path_components(path: &str) -> Option<(String, Vec<String>)> {
    if path.is_empty() || path.contains('\0') {
        return None;
    }
    let (verbatim, rest) = match path.strip_prefix(r"\\?\") {
        Some(r) => (true, r),
        None => {
            if path.starts_with(r"\\") || path.starts_with("//") {
                return None;
            }
            (false, path)
        }
    };
    let bytes = rest.as_bytes();
    if bytes.len() < 3 || !bytes[0].is_ascii_alphabetic() || bytes[1] != b':' {
        return None;
    }
    let sep = bytes[2];
    if verbatim {
        if sep != b'\\' {
            return None;
        }
    } else if sep != b'\\' && sep != b'/' {
        return None;
    }
    let drive = (bytes[0] as char).to_ascii_uppercase();
    let root = format!(r"\\?\{drive}:\");
    let tail = &rest[3..];
    if verbatim && tail.contains('/') {
        return None;
    }
    let mut components = Vec::new();
    if verbatim {
        let trimmed = tail.strip_suffix('\\').unwrap_or(tail);
        if !trimmed.is_empty() {
            for part in trimmed.split('\\') {
                if part.is_empty() || part == "." || part == ".." || part.contains(':') {
                    return None;
                }
                components.push(part.to_owned());
            }
        }
    } else {
        for part in tail.split(['\\', '/']) {
            if part.is_empty() {
                continue;
            }
            if part == "." || part == ".." || part.contains(':') {
                return None;
            }
            components.push(part.to_owned());
        }
    }
    Some((root, components))
}

#[cfg(any(windows, test))]
fn walk_dir_components<H, OpenRoot, OpenChild>(
    path: &str,
    mut open_root: OpenRoot,
    mut open_child: OpenChild,
) -> io::Result<Option<H>>
where
    OpenRoot: FnMut(&str) -> io::Result<Option<H>>,
    OpenChild: FnMut(&H, &str) -> io::Result<Option<H>>,
{
    let Some((volume_root, components)) = split_windows_path_components(path) else {
        return Ok(None);
    };
    let Some(mut current) = open_root(&volume_root)? else {
        return Ok(None);
    };
    for component in components {
        let Some(next) = open_child(&current, &component)? else {
            return Ok(None);
        };
        current = next;
    }
    Ok(Some(current))
}

#[cfg(windows)]
mod win_rm {
    use std::ffi::c_void;
    use std::io;
    use std::path::Path;

    use super::{CacheReport, STORES_DIR, parse_old_dir};

    const INVALID_HANDLE_VALUE: *mut c_void = -1isize as *mut c_void;
    const FILE_LIST_DIRECTORY: u32 = 0x0000_0001;
    const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
    const DELETE: u32 = 0x0001_0000;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;
    const SHARE_ALL: u32 = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
    const OBJ_CASE_INSENSITIVE: u32 = 0x0000_0040;
    const FILE_DIRECTORY_FILE: u32 = 0x0000_0001;
    const FILE_SYNCHRONOUS_IO_NONALERT: u32 = 0x0000_0020;
    const FILE_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_DISPOSITION_INFO_CLASS: i32 = 4;
    const FILE_ATTRIBUTE_TAG_INFO_CLASS: i32 = 9;
    const FILE_FULL_DIRECTORY_INFO_CLASS: i32 = 14;
    const FILE_FULL_DIRECTORY_RESTART_INFO_CLASS: i32 = 15;
    const ERROR_FILE_NOT_FOUND: i32 = 2;
    const ERROR_PATH_NOT_FOUND: i32 = 3;
    const ERROR_NO_MORE_FILES: i32 = 18;
    const ERROR_DIRECTORY: i32 = 267;
    const STATUS_OBJECT_NAME_NOT_FOUND: i32 = 0xC000_0034u32 as i32;
    const STATUS_OBJECT_PATH_NOT_FOUND: i32 = 0xC000_003Au32 as i32;
    const STATUS_DELETE_PENDING: i32 = 0xC000_0056u32 as i32;
    const STATUS_NOT_A_DIRECTORY: i32 = 0xC000_0103u32 as i32;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileDispositionInfo {
        delete_file: u8,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileAttributeTagInfo {
        file_attributes: u32,
        reparse_tag: u32,
    }

    #[allow(dead_code)]
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FileFullDirInfo {
        next_entry_offset: u32,
        file_index: u32,
        creation_time: i64,
        last_access_time: i64,
        last_write_time: i64,
        change_time: i64,
        end_of_file: i64,
        allocation_size: i64,
        file_attributes: u32,
        file_name_length: u32,
        ea_size: u32,
        file_name: [u16; 1],
    }

    #[repr(C)]
    struct UnicodeString {
        length: u16,
        maximum_length: u16,
        buffer: *mut u16,
    }

    #[repr(C)]
    struct ObjectAttributes {
        length: u32,
        root_directory: *mut c_void,
        object_name: *const UnicodeString,
        attributes: u32,
        security_descriptor: *const c_void,
        security_quality_of_service: *const c_void,
    }

    #[allow(dead_code)]
    #[repr(C)]
    union IoStatusBlockStatus {
        status: i32,
        pointer: *mut c_void,
    }

    #[allow(dead_code)]
    #[repr(C)]
    struct IoStatusBlock {
        status_or_ptr: IoStatusBlockStatus,
        information: usize,
    }

    impl IoStatusBlock {
        fn zeroed() -> Self {
            Self {
                status_or_ptr: IoStatusBlockStatus {
                    pointer: std::ptr::null_mut(),
                },
                information: 0,
            }
        }
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *const c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: *mut c_void,
        ) -> *mut c_void;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn GetFileInformationByHandleEx(
            h_file: *mut c_void,
            file_information_class: i32,
            lp_file_information: *mut c_void,
            dw_buffer_size: u32,
        ) -> i32;
        fn SetFileInformationByHandle(
            h_file: *mut c_void,
            file_information_class: i32,
            lp_file_information: *const c_void,
            dw_buffer_size: u32,
        ) -> i32;
    }

    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtOpenFile(
            file_handle: *mut *mut c_void,
            desired_access: u32,
            object_attributes: *const ObjectAttributes,
            io_status_block: *mut IoStatusBlock,
            share_access: u32,
            open_options: u32,
        ) -> i32;
        fn RtlNtStatusToDosError(status: i32) -> u32;
    }

    struct WinHandle(*mut c_void);

    impl WinHandle {
        fn from_raw(raw: *mut c_void) -> Option<Self> {
            if raw.is_null() || raw == INVALID_HANDLE_VALUE {
                None
            } else {
                Some(Self(raw))
            }
        }

        fn raw(&self) -> *mut c_void {
            self.0
        }
    }

    impl Drop for WinHandle {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }

    fn is_real_dir(attrs: u32) -> bool {
        (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0 && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) == 0
    }

    fn is_dot_or_dotdot(name: &[u16]) -> bool {
        name == [b'.' as u16] || name == [b'.' as u16, b'.' as u16]
    }

    fn is_single_component_utf16(name: &[u16]) -> bool {
        !name.is_empty()
            && !is_dot_or_dotdot(name)
            && name.len().saturating_mul(2) <= usize::from(u16::MAX)
            && !name
                .iter()
                .any(|&c| c == 0 || c == b'\\' as u16 || c == b'/' as u16)
    }

    fn get_file_attributes(handle: &WinHandle) -> io::Result<u32> {
        let mut info = FileAttributeTagInfo::default();
        let ok = unsafe {
            GetFileInformationByHandleEx(
                handle.raw(),
                FILE_ATTRIBUTE_TAG_INFO_CLASS,
                (&mut info as *mut FileAttributeTagInfo).cast::<c_void>(),
                std::mem::size_of::<FileAttributeTagInfo>() as u32,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(info.file_attributes)
    }

    fn mark_for_deletion(handle: &WinHandle) -> io::Result<()> {
        let disp = FileDispositionInfo { delete_file: 1 };
        let ok = unsafe {
            SetFileInformationByHandle(
                handle.raw(),
                FILE_DISPOSITION_INFO_CLASS,
                (&disp as *const FileDispositionInfo).cast::<c_void>(),
                std::mem::size_of::<FileDispositionInfo>() as u32,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn open_volume_root(volume_root: &str) -> io::Result<Option<WinHandle>> {
        let mut wide: Vec<u16> = volume_root.encode_utf16().collect();
        if wide.is_empty() || wide.contains(&0) {
            return Ok(None);
        }
        wide.push(0);
        let raw = unsafe {
            CreateFileW(
                wide.as_ptr(),
                FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | SYNCHRONIZE,
                SHARE_ALL,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS,
                std::ptr::null_mut(),
            )
        };
        let Some(handle) = WinHandle::from_raw(raw) else {
            let err = io::Error::last_os_error();
            if matches!(
                err.raw_os_error(),
                Some(ERROR_FILE_NOT_FOUND | ERROR_PATH_NOT_FOUND | ERROR_DIRECTORY)
            ) {
                return Ok(None);
            }
            return Err(err);
        };
        let attrs = get_file_attributes(&handle)?;
        if !is_real_dir(attrs) {
            return Ok(None);
        }
        Ok(Some(handle))
    }

    fn open_dir_root(path: &Path) -> io::Result<Option<WinHandle>> {
        let Some(path_str) = path.to_str() else {
            return Ok(None);
        };
        let access = FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | SYNCHRONIZE;
        super::walk_dir_components(path_str, open_volume_root, |parent, component| {
            let utf16: Vec<u16> = component.encode_utf16().collect();
            open_child_dir(parent, &utf16, access)
        })
    }

    fn nt_open_relative(
        parent: &WinHandle,
        name_utf16: &[u16],
        desired_access: u32,
        open_options: u32,
    ) -> io::Result<Option<WinHandle>> {
        if !is_single_component_utf16(name_utf16) {
            return Ok(None);
        }
        let byte_len = (name_utf16.len() * 2) as u16;
        let uname = UnicodeString {
            length: byte_len,
            maximum_length: byte_len,
            buffer: name_utf16.as_ptr().cast_mut(),
        };
        let obj_attr = ObjectAttributes {
            length: std::mem::size_of::<ObjectAttributes>() as u32,
            root_directory: parent.raw(),
            object_name: &uname,
            attributes: OBJ_CASE_INSENSITIVE,
            security_descriptor: std::ptr::null(),
            security_quality_of_service: std::ptr::null(),
        };
        let mut iosb = IoStatusBlock::zeroed();
        let mut raw = std::ptr::null_mut();
        let status = unsafe {
            NtOpenFile(
                &mut raw,
                desired_access,
                &obj_attr,
                &mut iosb,
                SHARE_ALL,
                open_options,
            )
        };
        if status >= 0 {
            return Ok(WinHandle::from_raw(raw));
        }
        if matches!(
            status,
            STATUS_OBJECT_NAME_NOT_FOUND
                | STATUS_OBJECT_PATH_NOT_FOUND
                | STATUS_NOT_A_DIRECTORY
                | STATUS_DELETE_PENDING
        ) {
            return Ok(None);
        }
        let dos = unsafe { RtlNtStatusToDosError(status) };
        Err(io::Error::from_raw_os_error(dos as i32))
    }

    fn open_child_dir(
        parent: &WinHandle,
        name_utf16: &[u16],
        desired_access: u32,
    ) -> io::Result<Option<WinHandle>> {
        let opts = FILE_DIRECTORY_FILE | FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT;
        let Some(handle) = nt_open_relative(parent, name_utf16, desired_access, opts)? else {
            return Ok(None);
        };
        let attrs = get_file_attributes(&handle)?;
        if !is_real_dir(attrs) {
            return Ok(None);
        }
        Ok(Some(handle))
    }

    fn read_dir_entries(dir: &WinHandle) -> io::Result<Vec<(Vec<u16>, u32)>> {
        let mut buf = vec![0u64; 8192];
        let buf_byte_len = buf.len() * std::mem::size_of::<u64>();
        let mut out = Vec::new();
        let mut first = true;
        let attrs_field_off = std::mem::offset_of!(FileFullDirInfo, file_attributes);
        let name_len_field_off = std::mem::offset_of!(FileFullDirInfo, file_name_length);
        let name_field_off = std::mem::offset_of!(FileFullDirInfo, file_name);

        loop {
            let class = if first {
                FILE_FULL_DIRECTORY_RESTART_INFO_CLASS
            } else {
                FILE_FULL_DIRECTORY_INFO_CLASS
            };
            first = false;
            let ok = unsafe {
                GetFileInformationByHandleEx(
                    dir.raw(),
                    class,
                    buf.as_mut_ptr().cast::<c_void>(),
                    buf_byte_len as u32,
                )
            };
            if ok == 0 {
                let err = io::Error::last_os_error();
                if matches!(
                    err.raw_os_error(),
                    Some(ERROR_NO_MORE_FILES | ERROR_FILE_NOT_FOUND)
                ) {
                    break;
                }
                return Err(err);
            }
            let bytes =
                unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf_byte_len) };
            let mut offset = 0usize;
            loop {
                if offset
                    .checked_add(name_field_off)
                    .is_none_or(|end| end > bytes.len())
                {
                    break;
                }
                let next_entry_offset = u32::from_le_bytes([
                    bytes[offset],
                    bytes[offset + 1],
                    bytes[offset + 2],
                    bytes[offset + 3],
                ]);
                let attrs_off = offset + attrs_field_off;
                let file_attributes = u32::from_le_bytes([
                    bytes[attrs_off],
                    bytes[attrs_off + 1],
                    bytes[attrs_off + 2],
                    bytes[attrs_off + 3],
                ]);
                let name_len_off = offset + name_len_field_off;
                let name_byte_len = u32::from_le_bytes([
                    bytes[name_len_off],
                    bytes[name_len_off + 1],
                    bytes[name_len_off + 2],
                    bytes[name_len_off + 3],
                ]) as usize;
                let name_start = offset + name_field_off;
                let Some(name_end) = name_start.checked_add(name_byte_len) else {
                    break;
                };
                if name_end > bytes.len() || !name_byte_len.is_multiple_of(2) {
                    break;
                }
                let mut name_utf16 = Vec::with_capacity(name_byte_len / 2);
                for pair in bytes[name_start..name_end].chunks_exact(2) {
                    name_utf16.push(u16::from_le_bytes([pair[0], pair[1]]));
                }
                if !is_dot_or_dotdot(&name_utf16) && is_single_component_utf16(&name_utf16) {
                    out.push((name_utf16, file_attributes));
                }
                if next_entry_offset == 0 {
                    break;
                }
                let Some(next) = offset.checked_add(next_entry_offset as usize) else {
                    break;
                };
                if next <= offset || next >= bytes.len() {
                    break;
                }
                offset = next;
            }
        }
        Ok(out)
    }

    fn delete_child(parent: &WinHandle, name_utf16: &[u16], hint_attrs: u32) -> io::Result<()> {
        if is_real_dir(hint_attrs) {
            let access = FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | DELETE | SYNCHRONIZE;
            let opts = FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT;
            let Some(child) = nt_open_relative(parent, name_utf16, access, opts)? else {
                return Ok(());
            };
            let attrs = get_file_attributes(&child)?;
            if is_real_dir(attrs) {
                return drain_and_delete_dir(child);
            }
            return mark_for_deletion(&child);
        }
        let access = DELETE | FILE_READ_ATTRIBUTES | SYNCHRONIZE;
        let opts = FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT;
        let Some(child) = nt_open_relative(parent, name_utf16, access, opts)? else {
            return Ok(());
        };
        let attrs = get_file_attributes(&child)?;
        if !is_real_dir(attrs) {
            return mark_for_deletion(&child);
        }
        drop(child);
        let dir_access = FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | DELETE | SYNCHRONIZE;
        let dir_opts = FILE_DIRECTORY_FILE | FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT;
        let Some(dir_child) = nt_open_relative(parent, name_utf16, dir_access, dir_opts)? else {
            return Ok(());
        };
        let dir_attrs = get_file_attributes(&dir_child)?;
        if is_real_dir(dir_attrs) {
            drain_and_delete_dir(dir_child)
        } else {
            mark_for_deletion(&dir_child)
        }
    }

    fn drain_and_delete_dir(dir_handle: WinHandle) -> io::Result<()> {
        let entries = read_dir_entries(&dir_handle)?;
        for (name_utf16, hint_attrs) in entries {
            delete_child(&dir_handle, &name_utf16, hint_attrs)?;
        }
        mark_for_deletion(&dir_handle)
    }

    pub(super) fn remove_old_dirs_impl(report: &CacheReport) -> io::Result<usize> {
        let Some(root_handle) = open_dir_root(&report.pipelines_dir)? else {
            return Ok(0);
        };
        let dir_traverse_access = FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | SYNCHRONIZE;
        let dir_delete_access = dir_traverse_access | DELETE;
        let pb_utf16: Vec<u16> = STORES_DIR.encode_utf16().collect();
        let Some(pb_handle) = open_child_dir(&root_handle, &pb_utf16, dir_traverse_access)? else {
            return Ok(0);
        };
        let expected_pb = report.pipelines_dir.join(STORES_DIR);
        let mut removed = 0usize;
        for old in &report.old_dirs {
            if old.path.parent() != Some(expected_pb.as_path()) {
                continue;
            }
            let Some(name) = old.path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if parse_old_dir(name).is_none() {
                continue;
            }
            let name_utf16: Vec<u16> = name.encode_utf16().collect();
            let Some(old_handle) = open_child_dir(&pb_handle, &name_utf16, dir_delete_access)?
            else {
                continue;
            };
            drain_and_delete_dir(old_handle)?;
            removed += 1;
        }
        Ok(removed)
    }
}

#[cfg(windows)]
fn remove_old_dirs_impl(report: &CacheReport) -> io::Result<usize> {
    win_rm::remove_old_dirs_impl(report)
}

#[cfg(not(any(unix, windows)))]
fn remove_old_dirs_impl(_report: &CacheReport) -> io::Result<usize> {
    Ok(0)
}

pub fn dir_size(path: &Path) -> u64 {
    let Ok(root_meta) = std::fs::metadata(path) else {
        return 0;
    };
    if root_meta.is_file() {
        return root_meta.len();
    }
    if !root_meta.is_dir() {
        return 0;
    }
    let mut total = 0u64;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                stack.push(entry.path());
            } else if ft.is_file()
                && let Ok(meta) = entry.metadata()
            {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::path::PathBuf;

    use super::scan::PAYLOAD_BUF_LEN;
    use super::scan::tests::old_scan_index;
    use super::*;
    use crate::model::Provenance;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("vesuvite-test-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    pub(super) fn encode_header(fp: [u8; 32], created_unix: u64) -> [u8; HEADER_LEN] {
        let mut buf = [0u8; HEADER_LEN];
        buf[0..8].copy_from_slice(&MAGIC);
        buf[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        buf[12..16].copy_from_slice(&0u32.to_le_bytes());
        buf[16..48].copy_from_slice(&fp);
        buf[48..56].copy_from_slice(&created_unix.to_le_bytes());
        buf
    }

    fn make_dat(fp: [u8; 32], total_len: usize) -> Vec<u8> {
        let len = total_len.max(HEADER_LEN);
        let mut dat = vec![0u8; len];
        dat[..HEADER_LEN].copy_from_slice(&encode_header(fp, 1_700_000_000));
        for (i, b) in dat[HEADER_LEN..].iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31)).wrapping_add(7) & 0xff) as u8;
        }
        dat
    }

    pub(super) fn encode_record_with_crc(
        kind: u8,
        stored: u8,
        key: [u8; 32],
        off: u64,
        len: u32,
        payload_crc: u32,
    ) -> [u8; RECORD_LEN] {
        let mut buf = [0u8; RECORD_LEN];
        buf[0..32].copy_from_slice(&key);
        buf[32..40].copy_from_slice(&off.to_le_bytes());
        buf[40..44].copy_from_slice(&len.to_le_bytes());
        buf[44..48].copy_from_slice(&payload_crc.to_le_bytes());
        buf[48] = kind;
        buf[49] = stored;
        let hash = crc4(&buf[0..52]);
        buf[52..56].copy_from_slice(&hash.to_le_bytes());
        buf
    }

    fn encode_record_for_dat(
        kind: u8,
        stored: u8,
        key: [u8; 32],
        off: u64,
        len: u32,
        dat: &[u8],
    ) -> [u8; RECORD_LEN] {
        let payload_crc = usize::try_from(off)
            .ok()
            .and_then(|start| start.checked_add(len as usize).map(|end| (start, end)))
            .and_then(|(start, end)| dat.get(start..end))
            .map_or(0x1234_5678, crc4);
        encode_record_with_crc(kind, stored, key, off, len, payload_crc)
    }

    fn scan_bytes(idx: &[u8], dat: &[u8], dat_len: u64) -> RecordCounts {
        let counts = scan_index(idx, &mut Cursor::new(dat), dat_len);
        assert_eq!(counts, old_scan_index(idx, &mut Cursor::new(dat), dat_len));
        counts
    }

    fn write_store(
        dir: &Path,
        fp: [u8; 32],
        records: &[(u8, u8, [u8; 32], u64, u32)],
        dat_len: u64,
    ) {
        std::fs::create_dir_all(dir).expect("create store dir");
        let hdr = encode_header(fp, 1_700_000_000);
        let dat = make_dat(fp, dat_len as usize);
        let mut idx = Vec::with_capacity(HEADER_LEN + records.len() * RECORD_LEN);
        idx.extend_from_slice(&hdr);
        for &(kind, stored, key, off, len) in records {
            idx.extend_from_slice(&encode_record_for_dat(kind, stored, key, off, len, &dat));
        }
        std::fs::write(dir.join(IDX_FILE), &idx).expect("write idx");
        std::fs::write(dir.join(DAT_FILE), &dat).expect("write dat");
    }

    fn base_report(dir: &Path) -> CacheReport {
        CacheReport {
            pipelines_dir: dir.to_path_buf(),
            pipelines_from: Provenance::Default,
            catalog: Some(FileFacts {
                len: 4096,
                modified_unix: 1_700_000_100,
            }),
            stores: Vec::new(),
            active_store: None,
            old_dirs: Vec::new(),
            driver_caches: Vec::new(),
            journal: crate::model::JournalSnapshot::default(),
            busy: false,
            locks_checked: true,
            total_bytes: 0,
            readiness: CacheReadiness::NoCatalog,
            probe_gen: 0,
            engine: crate::model::EngineFingerprint::test_fixture(
                "cache-probe-base",
                crate::model::ShaderReplaceFlavor::Standard,
            ),
            engine_selection_gen: 0,
        }
    }

    fn make_store_report(valid: bool, valid_records: u64, idx_mtime: u64) -> StoreDirReport {
        StoreDirReport {
            dir_name: "0102030405060708".to_owned(),
            path: PathBuf::from("/tmp/0102030405060708"),
            header: if valid {
                Ok(StoreHeader {
                    version: FORMAT_VERSION,
                    flags: 0,
                    fingerprint_hex: "0102030405060708".repeat(4),
                    created_unix: 1_700_000_000,
                })
            } else {
                Err(HeaderProblem::BadMagic)
            },
            idx: Some(FileFacts {
                len: 128,
                modified_unix: idx_mtime,
            }),
            dat: Some(FileFacts {
                len: 512,
                modified_unix: idx_mtime,
            }),
            records: RecordCounts {
                pipelines: valid_records,
                valid_records,
                ..RecordCounts::default()
            },
            locked: Some(false),
            file_id: None,
        }
    }

    fn make_stamp(dir: &Path, uuid: &str, env_fp: &str) -> PrewarmStamp {
        PrewarmStamp {
            pipeline_cache_uuid_hex: uuid.to_owned(),
            driver_info: "580.95.5".to_owned(),
            env_fingerprint: env_fp.to_owned(),
            catalog_len: 4096,
            catalog_modified_unix: 1_700_000_100,
            finished_unix: 1_700_000_200,
            pipelines_dir: dir.to_path_buf(),
            v3_store_dir: None,
            v3_store_identity: None,
            engine: Some(crate::model::EngineFingerprint::test_fixture(
                "cache-probe-base",
                crate::model::ShaderReplaceFlavor::Standard,
            )),
            shader_gen: None,
            scope: None,
        }
    }

    fn make_attempt(dir: &Path, uuid: &str, env_fp: &str, done: u64, total: u64) -> PrewarmAttempt {
        PrewarmAttempt {
            pipelines_dir: dir.to_path_buf(),
            pipeline_cache_uuid_hex: uuid.to_owned(),
            env_fingerprint: env_fp.to_owned(),
            catalog_len: 4096,
            catalog_modified_unix: 1_700_000_100,
            started_unix: 1_700_000_150,
            done,
            total,
            v3_store_dir: None,
            v3_store_identity: None,
            engine: None,
            scope: None,
        }
    }

    fn incomplete(progress: Option<(u64, u64)>) -> CacheReadiness {
        CacheReadiness::NeedsSetup {
            reason: SetupReason::Incomplete { progress },
        }
    }

    fn encode_vk_cache_blob(
        header_size: u32,
        header_version: u32,
        vendor_id: u32,
        device_id: u32,
        uuid: [u8; 16],
        payload: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(VK_PIPELINE_CACHE_HEADER_LEN + payload.len());
        out.extend_from_slice(&header_size.to_le_bytes());
        out.extend_from_slice(&header_version.to_le_bytes());
        out.extend_from_slice(&vendor_id.to_le_bytes());
        out.extend_from_slice(&device_id.to_le_bytes());
        out.extend_from_slice(&uuid);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn header_valid_and_each_problem() {
        let mut fp = [0u8; 32];
        for (i, b) in fp.iter_mut().enumerate() {
            *b = i as u8;
        }
        let dir_name = hex_lower(&fp[..8]);
        let hdr = encode_header(fp, 1_700_000_123);

        let parsed = parse_header(&hdr, &dir_name).expect("valid header");
        assert_eq!(parsed.version, 3);
        assert_eq!(parsed.flags, 0);
        assert_eq!(parsed.fingerprint_hex, hex_lower(&fp));
        assert_eq!(parsed.created_unix, 1_700_000_123);
        assert!(parse_header(&hdr[..56], &dir_name).is_ok());

        assert_eq!(
            parse_header(&hdr[..55], &dir_name),
            Err(HeaderProblem::Short)
        );

        let mut bad_magic = hdr;
        bad_magic[0] = b'X';
        assert_eq!(
            parse_header(&bad_magic, &dir_name),
            Err(HeaderProblem::BadMagic)
        );

        let mut bad_ver = hdr;
        bad_ver[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            parse_header(&bad_ver, &dir_name),
            Err(HeaderProblem::BadVersion(2))
        );

        let mut bad_flags = hdr;
        bad_flags[12..16].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            parse_header(&bad_flags, &dir_name),
            Err(HeaderProblem::BadFlags(1))
        );
    }

    #[test]
    fn dir_name_must_match_fp_prefix() {
        let fp = [0xAB; 32];
        let hdr = encode_header(fp, 42);
        assert_eq!(
            parse_header(&hdr, "0000000000000000"),
            Err(HeaderProblem::DirNameMismatch)
        );
        assert!(parse_header(&hdr, "abababababababab").is_ok());
    }

    #[test]
    fn scan_counts_unique_keys_per_kind() {
        let fp = [0x11; 32];
        let dat = make_dat(fp, 512);
        let mut idx = encode_header(fp, 1).to_vec();
        let k1 = [1u8; 32];
        let k2 = [2u8; 32];
        let k3 = [3u8; 32];
        let k4 = [4u8; 32];

        idx.extend_from_slice(&encode_record_for_dat(1, 1, k1, 64, 32, &dat));
        idx.extend_from_slice(&encode_record_for_dat(1, 5, k1, 96, 32, &dat));
        idx.extend_from_slice(&encode_record_for_dat(1, 2, k2, 128, 32, &dat));
        idx.extend_from_slice(&encode_record_for_dat(2, 0, k2, 160, 16, &dat));
        idx.extend_from_slice(&encode_record_for_dat(3, 0, k3, 176, 16, &dat));
        idx.extend_from_slice(&encode_record_for_dat(4, 0, k4, 192, 8, &dat));

        let counts = scan_bytes(&idx, &dat, 512);
        assert_eq!(counts.pipelines, 2);
        assert_eq!(counts.shared_blobs, 1);
        assert_eq!(counts.aliases, 1);
        assert_eq!(counts.epochs, 1);
        assert_eq!(counts.valid_records, 6);
        assert_eq!(counts.torn_tail_bytes, 0);
    }

    #[test]
    fn scan_stops_at_bad_crc_and_reports_torn_tail() {
        let fp = [0x22; 32];
        let dat = make_dat(fp, 512);
        let mut idx = encode_header(fp, 1).to_vec();
        idx.extend_from_slice(&encode_record_for_dat(1, 1, [1; 32], 64, 16, &dat));
        let mut corrupt = encode_record_for_dat(1, 2, [2; 32], 80, 16, &dat);
        corrupt[52] ^= 0xff;
        idx.extend_from_slice(&corrupt);
        idx.extend_from_slice(&encode_record_for_dat(1, 3, [3; 32], 96, 16, &dat));
        idx.extend_from_slice(&[0u8; 7]);

        let counts = scan_bytes(&idx, &dat, 512);
        assert_eq!(counts.pipelines, 1);
        assert_eq!(counts.valid_records, 1);
        assert_eq!(counts.torn_tail_bytes, (RECORD_LEN * 2 + 7) as u64);
    }

    #[test]
    fn scan_rejects_dat_out_of_bounds_and_bad_epoch_len() {
        let fp = [0x33; 32];
        let dat = make_dat(fp, 512);
        let mut idx = encode_header(fp, 1).to_vec();
        idx.extend_from_slice(&encode_record_for_dat(1, 1, [1; 32], 64, 16, &dat));
        idx.extend_from_slice(&encode_record_for_dat(1, 1, [2; 32], 80, 100, &dat));
        let counts = scan_bytes(&idx, &dat[..100], 100);
        assert_eq!(counts.valid_records, 1);
        assert_eq!(counts.torn_tail_bytes, RECORD_LEN as u64);

        let mut idx_overflow = encode_header(fp, 1).to_vec();
        idx_overflow.extend_from_slice(&encode_record_for_dat(
            1,
            1,
            [1; 32],
            u64::MAX - 4,
            16,
            &dat,
        ));
        assert_eq!(scan_bytes(&idx_overflow, &dat, u64::MAX).valid_records, 0);

        let mut idx_bad_off = encode_header(fp, 1).to_vec();
        idx_bad_off.extend_from_slice(&encode_record_for_dat(1, 1, [1; 32], 32, 16, &dat));
        assert_eq!(scan_bytes(&idx_bad_off, &dat, 512).valid_records, 0);

        let mut idx_zero_len = encode_header(fp, 1).to_vec();
        idx_zero_len.extend_from_slice(&encode_record_for_dat(1, 1, [1; 32], 64, 0, &dat));
        assert_eq!(scan_bytes(&idx_zero_len, &dat, 512).valid_records, 0);

        let mut idx_bad_epoch = encode_header(fp, 1).to_vec();
        idx_bad_epoch.extend_from_slice(&encode_record_for_dat(4, 0, [1; 32], 64, 16, &dat));
        assert_eq!(scan_bytes(&idx_bad_epoch, &dat, 512).valid_records, 0);
    }

    #[test]
    fn scan_rejects_stored_kind_mismatch() {
        let fp = [0x44; 32];
        let dat = make_dat(fp, 512);
        for bad_pipe_stored in [0u8, 6u8] {
            let mut idx = encode_header(fp, 1).to_vec();
            idx.extend_from_slice(&encode_record_for_dat(
                1,
                bad_pipe_stored,
                [1; 32],
                64,
                16,
                &dat,
            ));
            assert_eq!(scan_bytes(&idx, &dat, 512).valid_records, 0);
        }
        for kind in [2u8, 3u8, 4u8] {
            let mut idx = encode_header(fp, 1).to_vec();
            idx.extend_from_slice(&encode_record_for_dat(kind, 1, [1; 32], 64, 8, &dat));
            assert_eq!(scan_bytes(&idx, &dat, 512).valid_records, 0);
        }
        let mut bad_kind = encode_header(fp, 1).to_vec();
        bad_kind.extend_from_slice(&encode_record_for_dat(5, 0, [1; 32], 64, 8, &dat));
        assert_eq!(scan_bytes(&bad_kind, &dat, 512).valid_records, 0);
    }

    #[test]
    fn scan_rejects_corrupt_dat_payload_crc() {
        let fp = [0x45; 32];
        let big_len = (PAYLOAD_BUF_LEN + 1024) as u32;
        let dat = make_dat(fp, HEADER_LEN + 64 + big_len as usize);
        let mut idx = encode_header(fp, 1).to_vec();
        idx.extend_from_slice(&encode_record_for_dat(1, 1, [1; 32], 64, 64, &dat));
        idx.extend_from_slice(&encode_record_for_dat(1, 2, [2; 32], 128, big_len, &dat));

        let ok = scan_bytes(&idx, &dat, dat.len() as u64);
        assert_eq!(ok.valid_records, 2);
        assert_eq!(ok.pipelines, 2);
        assert_eq!(ok.torn_tail_bytes, 0);

        let mut corrupt_second = dat.clone();
        corrupt_second[128 + PAYLOAD_BUF_LEN + 17] ^= 0x01;
        let partial = scan_bytes(&idx, &corrupt_second, corrupt_second.len() as u64);
        assert_eq!(partial.valid_records, 1);
        assert_eq!(partial.pipelines, 1);
        assert_eq!(partial.torn_tail_bytes, RECORD_LEN as u64);

        let mut corrupt_first = dat.clone();
        corrupt_first[64] ^= 0x80;
        let none = scan_bytes(&idx, &corrupt_first, corrupt_first.len() as u64);
        assert_eq!(none.valid_records, 0);
        assert_eq!(none.pipelines, 0);
        assert_eq!(none.torn_tail_bytes, (RECORD_LEN * 2) as u64);

        let tmp = TempDir::new("corrupt-dat-probe");
        let root = tmp.path();
        std::fs::write(root.join(CATALOG_FILE), vec![0u8; 64]).expect("write catalog");
        let dir_name = hex_lower(&fp[..8]);
        let store_dir = root.join(STORES_DIR).join(&dir_name);
        write_store(&store_dir, fp, &[(1, 1, [9u8; 32], 64, 32)], 128);
        let dat_path = store_dir.join(DAT_FILE);
        let mut on_disk = std::fs::read(&dat_path).expect("read dat");
        on_disk[70] ^= 0xff;
        std::fs::write(&dat_path, &on_disk).expect("corrupt dat payload");

        let report = probe(&CacheProbeInput {
            pipelines_dir: root.to_path_buf(),
            pipelines_from: Provenance::Default,
            gpu_uuid_hex: None,
            env_fingerprint: String::new(),
            stamp: None,
            attempt: None,
            shaders_dir: PathBuf::new(),
            check_locks: false,
            engine: None,
            engine_selection_gen: 0,
        });
        assert_eq!(report.stores.len(), 1);
        assert_eq!(report.stores[0].records.valid_records, 0);
        assert_eq!(
            report.readiness,
            CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            }
        );
    }

    fn engine_with_digest(digest: &str) -> crate::model::EngineFingerprint {
        if digest.is_empty() {
            return crate::model::EngineFingerprint::default();
        }
        crate::model::EngineFingerprint::test_fixture(
            digest,
            crate::model::ShaderReplaceFlavor::Unknown,
        )
    }

    fn ready_candidate_report(dir: &Path, digest: &str) -> CacheReport {
        let mut report = base_report(dir);
        report
            .stores
            .push(make_store_report(true, 10, 1_700_000_250));
        report.active_store = Some(0);
        report.engine = engine_with_digest(digest);
        report
    }

    fn engine_updated() -> CacheReadiness {
        CacheReadiness::NeedsSetup {
            reason: SetupReason::EngineUpdated,
        }
    }

    #[test]
    fn engine_mismatch_marks_engine_updated() {
        let dir = Path::new("/tmp/pipelines");
        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let mut stamp = make_stamp(dir, uuid, "env1");
        stamp.engine = Some(engine_with_digest("engine-a"));

        let same = ready_candidate_report(dir, "engine-a");
        assert_eq!(
            classify_for_mode(&same, Some(uuid), "env1", Some(&stamp), None, Some(true), None),
            CacheReadiness::Ready
        );

        let changed = ready_candidate_report(dir, "engine-b");
        assert_eq!(
            classify_for_mode(&changed, Some(uuid), "env1", Some(&stamp), None, Some(true), None),
            engine_updated()
        );
    }

    #[test]
    fn legacy_stamp_without_engine_is_engine_updated() {
        let dir = Path::new("/tmp/pipelines");
        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let mut stamp = make_stamp(dir, uuid, "env1");
        stamp.engine = None;

        let report = ready_candidate_report(dir, "");
        assert_eq!(
            classify_for_mode(&report, Some(uuid), "env1", Some(&stamp), None, Some(true), None),
            engine_updated()
        );
    }

    #[test]
    fn matching_engine_keeps_ready() {
        let dir = Path::new("/tmp/pipelines");
        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let mut stamp = make_stamp(dir, uuid, "env1");
        stamp.engine = Some(engine_with_digest("engine-a"));

        let report = ready_candidate_report(dir, "engine-a");
        assert_eq!(
            classify_for_mode(&report, Some(uuid), "env1", Some(&stamp), None, Some(true), None),
            CacheReadiness::Ready
        );
    }

    #[test]
    fn driver_change_outranks_engine_update() {
        let dir = Path::new("/tmp/pipelines");
        let uuid_old = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let uuid_now = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let mut stamp = make_stamp(dir, uuid_old, "env1");
        stamp.engine = Some(engine_with_digest("engine-a"));

        let report = ready_candidate_report(dir, "engine-b");
        assert_eq!(
            classify_for_mode(
                &report,
                Some(uuid_now),
                "env1",
                Some(&stamp),
                None,
                Some(true),
                None,
            ),
            CacheReadiness::DriverChanged {
                was: Some(uuid_old.to_owned()),
                now: uuid_now.to_owned(),
            }
        );
    }

    #[test]
    fn matching_attempt_with_other_engine_is_engine_updated() {
        let dir = Path::new("/tmp/pipelines");
        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let report = ready_candidate_report(dir, "engine-b");

        let mut other = make_attempt(dir, uuid, "env1", 3, 10);
        other.engine = Some(engine_with_digest("engine-a"));
        assert_eq!(
            classify_for_mode(&report, Some(uuid), "env1", None, Some(&other), Some(true), None),
            engine_updated()
        );

        let mut same = make_attempt(dir, uuid, "env1", 3, 10);
        same.engine = Some(engine_with_digest("engine-b"));
        assert_eq!(
            classify_for_mode(&report, Some(uuid), "env1", None, Some(&same), Some(true), None),
            incomplete(Some((3, 10)))
        );

        let legacy = make_attempt(dir, uuid, "env1", 3, 10);
        assert!(legacy.engine.is_none());
        assert_eq!(
            classify_for_mode(&report, Some(uuid), "env1", None, Some(&legacy), Some(true), None),
            incomplete(Some((3, 10)))
        );
    }

    #[test]
    fn probe_with_engine_input_fills_report_engine() {
        let tmp = TempDir::new("engine-input-probe");
        let root = tmp.path();
        std::fs::write(root.join(CATALOG_FILE), vec![0u8; 64]).expect("write catalog");
        let vesuvite_exe = root.join("vesuvite-test.bin");
        std::fs::write(&vesuvite_exe, b"vesuvite engine bytes").expect("write vesuvite exe");

        let report = probe(&CacheProbeInput {
            pipelines_dir: root.to_path_buf(),
            pipelines_from: Provenance::Default,
            gpu_uuid_hex: None,
            env_fingerprint: String::new(),
            stamp: None,
            attempt: None,
            shaders_dir: PathBuf::new(),
            check_locks: false,
            engine: Some(crate::model::EngineProbe {
                vesuvite_exe: Some(vesuvite_exe),
                shader_replace: crate::model::ShaderReplaceSource::Off,
                seed: None,
            }),
            engine_selection_gen: 7,
        });
        assert!(!report.engine.digest.is_empty());
        assert_eq!(report.engine_selection_gen, 7);

        let without = probe(&CacheProbeInput {
            pipelines_dir: root.to_path_buf(),
            pipelines_from: Provenance::Default,
            gpu_uuid_hex: None,
            env_fingerprint: String::new(),
            stamp: None,
            attempt: None,
            shaders_dir: PathBuf::new(),
            check_locks: false,
            engine: None,
            engine_selection_gen: 0,
        });
        assert!(without.engine.digest.is_empty());
    }

    #[test]
    fn old_dir_names_parse() {
        assert_eq!(
            parse_old_dir("0123456789abcdef.1700000000.old"),
            Some(("0123456789abcdef".to_owned(), Some(1_700_000_000), None))
        );
        assert_eq!(
            parse_old_dir("0123456789abcdef.1700000000.3.old"),
            Some(("0123456789abcdef".to_owned(), Some(1_700_000_000), Some(3)))
        );
        assert_eq!(
            parse_old_dir("0123456789abcdef.old"),
            Some(("0123456789abcdef".to_owned(), None, None))
        );
        assert_eq!(parse_old_dir("0123456789abcdef"), None);
        assert_eq!(parse_old_dir("0123456789ABCDEF.1700000000.old"), None);
        assert_eq!(parse_old_dir("short.1700000000.old"), None);
        assert_eq!(parse_old_dir("0123456789abcdef.notnum.old"), None);
        assert_eq!(parse_old_dir("0123456789abcdef.1.2.3.old"), None);
    }

    #[test]
    fn driver_cache_names_parse_uuid_and_suffixes() {
        let uuid = "0123456789abcdef0123456789abcdef";
        assert_eq!(
            parse_driver_cache_name(&format!(
                "vk-pipeline-cache-{uuid}-maint8-descbuf-eds3dc-eds3pm-lto-drv.bin"
            )),
            Some((
                DriverCacheKind::PipelineCache,
                uuid.to_owned(),
                vec![
                    "maint8".into(),
                    "descbuf".into(),
                    "eds3dc".into(),
                    "eds3pm".into(),
                    "lto".into(),
                    "drv".into()
                ]
            ))
        );
        assert_eq!(
            parse_driver_cache_name(&format!("vk-warmed-names-{uuid}-descbuf.txt")),
            Some((
                DriverCacheKind::WarmedNames,
                uuid.to_owned(),
                vec!["descbuf".into()]
            ))
        );
        assert_eq!(
            parse_driver_cache_name(&format!("vk-pipeline-cache-{uuid}.bin")),
            Some((DriverCacheKind::PipelineCache, uuid.to_owned(), Vec::new()))
        );
    }

    #[test]
    fn legacy_driver_cache_without_uuid_is_ignored() {
        assert_eq!(parse_driver_cache_name("vk-pipeline-cache.bin"), None);
        assert_eq!(parse_driver_cache_name("vk-warmed-names.txt"), None);
        assert_eq!(
            parse_driver_cache_name("vk-pipeline-cache-descbuf.bin"),
            None
        );
        assert_eq!(
            parse_driver_cache_name("vk-pipeline-cache-0123456789abcdef0123456789abcdef00.bin"),
            None
        );
        assert_eq!(
            parse_driver_cache_name("vk-pipeline-cache-0123456789abcdef0123456789abcdef.bin.tmp"),
            None
        );
    }

    #[test]
    fn classify_for_scope_rejects_bounded_stamp_for_full_request() {
        use PipelineScope::{Bounded, Full};
        let dir = Path::new("/tmp/pipelines");
        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let mut report = base_report(dir);
        report.stores.push(make_store_report(true, 10, 1_700_000_050));
        report.active_store = Some(0);
        let env_changed = CacheReadiness::NeedsSetup {
            reason: SetupReason::EnvChanged,
        };
        let cases = [
            (Some(Bounded), Some(Full), env_changed.clone()),
            (Some(Bounded), Some(Bounded), CacheReadiness::Ready),
            (Some(Full), Some(Full), CacheReadiness::Ready),
            (Some(Full), Some(Bounded), CacheReadiness::Ready),
            (None, Some(Full), CacheReadiness::Ready),
            (None, Some(Bounded), CacheReadiness::Ready),
            (Some(Bounded), None, CacheReadiness::Ready),
        ];
        for (stamp_scope, desired, want) in cases {
            let mut stamp = make_stamp(dir, uuid, "env1");
            stamp.scope = stamp_scope;
            let got = classify_for_scope(
                &report,
                Some(uuid),
                "env1",
                Some(&stamp),
                None,
                None,
                None,
                desired,
            );
            assert_eq!(got, want, "stamp {stamp_scope:?} desired {desired:?}");
        }
        let mut bounded = make_stamp(dir, uuid, "env1");
        bounded.scope = Some(Bounded);
        assert_eq!(
            classify_for_mode(
                &report,
                Some(uuid),
                "env1",
                Some(&bounded),
                None,
                None,
                None
            ),
            CacheReadiness::Ready
        );
    }

    #[test]
    fn classify_matrix() {
        let dir = Path::new("/tmp/pipelines");
        let uuid_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let uuid_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

        let mut r1 = base_report(dir);
        r1.busy = true;
        assert_eq!(
            classify(&r1, Some(uuid_a), "env1", None, None),
            CacheReadiness::Busy
        );

        let mut r2 = base_report(dir);
        r2.catalog = None;
        assert_eq!(
            classify(&r2, Some(uuid_a), "env1", None, None),
            CacheReadiness::NoCatalog
        );

        let r3 = base_report(dir);
        let stamp_old = make_stamp(dir, uuid_a, "env1");
        assert_eq!(
            classify(&r3, Some(uuid_b), "env1", Some(&stamp_old), None),
            CacheReadiness::DriverChanged {
                was: Some(uuid_a.to_owned()),
                now: uuid_b.to_owned(),
            }
        );

        let mut r4 = base_report(dir);
        let uuid_old = "cccccccccccccccccccccccccccccccc";
        r4.driver_caches.push(DriverCacheFile {
            kind: DriverCacheKind::PipelineCache,
            uuid_hex: uuid_old.to_owned(),
            suffixes: vec!["descbuf".into()],
            facts: FileFacts {
                len: 512,
                modified_unix: 1_700_000_010,
            },
            header_valid: true,
            warmed_build_hex: None,
        });
        r4.driver_caches.push(DriverCacheFile {
            kind: DriverCacheKind::PipelineCache,
            uuid_hex: uuid_a.to_owned(),
            suffixes: vec!["descbuf".into()],
            facts: FileFacts {
                len: 1024,
                modified_unix: 1_700_000_050,
            },
            header_valid: true,
            warmed_build_hex: None,
        });
        assert_eq!(
            classify(&r4, Some(uuid_b), "env1", None, None),
            CacheReadiness::DriverChanged {
                was: Some(uuid_a.to_owned()),
                now: uuid_b.to_owned(),
            }
        );

        let r5 = base_report(dir);
        let stamp_env = make_stamp(dir, uuid_a, "env1");
        assert_eq!(
            classify(&r5, Some(uuid_a), "env2", Some(&stamp_env), None),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EnvChanged,
            }
        );

        let mut r6 = base_report(dir);
        r6.stores.push(make_store_report(true, 10, 1_700_000_050));
        r6.active_store = Some(0);
        let stamp_ok = make_stamp(dir, uuid_a, "env1");
        assert_eq!(
            classify(&r6, Some(uuid_a), "env1", Some(&stamp_ok), None),
            CacheReadiness::Ready
        );

        let mut r6_drv = base_report(dir);
        r6_drv.driver_caches.push(DriverCacheFile {
            kind: DriverCacheKind::WarmedNames,
            uuid_hex: uuid_a.to_owned(),
            suffixes: vec!["descbuf".into(), "drv".into()],
            facts: FileFacts {
                len: 256,
                modified_unix: 1_700_000_050,
            },
            header_valid: true,
            warmed_build_hex: None,
        });
        assert_eq!(
            classify(&r6_drv, Some(uuid_a), "env1", Some(&stamp_ok), None),
            CacheReadiness::Ready
        );

        let r7 = base_report(dir);
        assert_eq!(
            classify(&r7, Some(uuid_a), "env1", Some(&stamp_ok), None),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::CacheMissing,
            }
        );

        let stamp_other_dir = make_stamp(Path::new("/tmp/other-pipelines"), uuid_a, "env1");
        assert_eq!(
            classify(&r6, Some(uuid_a), "env1", Some(&stamp_other_dir), None),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::CacheMissing,
            }
        );

        let mut r8_store = base_report(dir);
        r8_store
            .stores
            .push(make_store_report(true, 5, 1_700_000_100));
        r8_store.active_store = Some(0);
        assert_eq!(
            classify(&r8_store, Some(uuid_a), "env1", None, None),
            incomplete(None)
        );

        let mut r8_drv = base_report(dir);
        r8_drv.driver_caches.push(DriverCacheFile {
            kind: DriverCacheKind::WarmedNames,
            uuid_hex: uuid_a.to_owned(),
            suffixes: vec!["descbuf".into(), "drv".into()],
            facts: FileFacts {
                len: 128,
                modified_unix: 1_700_000_150,
            },
            header_valid: true,
            warmed_build_hex: None,
        });
        assert_eq!(
            classify(&r8_drv, Some(uuid_a), "env1", None, None),
            incomplete(None)
        );

        let mut r9 = base_report(dir);
        r9.stores.push(make_store_report(true, 5, 1_699_999_999));
        r9.active_store = Some(0);
        assert_eq!(
            classify(&r9, Some(uuid_a), "env1", None, None),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            }
        );
    }

    #[test]
    fn probe_end_to_end_on_fixture_tree() {
        let tmp = TempDir::new("probe-e2e");
        let root = tmp.path();
        std::fs::write(root.join(CATALOG_FILE), vec![0u8; 256]).expect("write catalog");

        let fp = [0x5a; 32];
        let dir_name = hex_lower(&fp[..8]);
        let store_dir = root.join(STORES_DIR).join(&dir_name);
        write_store(
            &store_dir,
            fp,
            &[(1, 1, [7u8; 32], 64, 32), (2, 0, [8u8; 32], 96, 16)],
            256,
        );

        let bad_fp = [0x6b; 32];
        let bad_name = hex_lower(&bad_fp[..8]);
        let bad_dir = root.join(STORES_DIR).join(&bad_name);
        write_store(&bad_dir, bad_fp, &[], 64);
        std::fs::write(bad_dir.join(DAT_FILE), vec![0u8; 64]).expect("corrupt dat header");

        let old_dir = root
            .join(STORES_DIR)
            .join(format!("{dir_name}.1700000000.1.old"));
        std::fs::create_dir_all(&old_dir).expect("create old dir");
        std::fs::write(old_dir.join("stale.bin"), [1u8; 12]).expect("write stale");

        let uuid_bytes: [u8; 16] = [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab,
            0xcd, 0xef,
        ];
        let uuid = "0123456789abcdef0123456789abcdef";
        std::fs::write(
            root.join(format!("vk-pipeline-cache-{uuid}-descbuf-drv.bin")),
            encode_vk_cache_blob(32, 1, 0x10DE, 0x2684, uuid_bytes, &[2u8; 32]),
        )
        .expect("write driver cache");
        std::fs::write(root.join("vk-pipeline-cache.bin"), [3u8; 32]).expect("write legacy");

        let report = probe(&CacheProbeInput {
            pipelines_dir: root.to_path_buf(),
            pipelines_from: Provenance::Default,
            gpu_uuid_hex: Some(uuid.to_owned()),
            env_fingerprint: "envfp".to_owned(),
            stamp: None,
            attempt: None,
            shaders_dir: PathBuf::new(),
            check_locks: true,
            engine: None,
            engine_selection_gen: 0,
        });

        assert_eq!(report.catalog.map(|f| f.len), Some(256));
        assert_eq!(report.stores.len(), 2);
        let active_idx = report.active_store.expect("active store");
        assert_eq!(report.stores[active_idx].dir_name, dir_name);
        assert_eq!(report.stores[active_idx].records.pipelines, 1);
        assert_eq!(report.stores[active_idx].records.shared_blobs, 1);
        assert_eq!(report.stores[active_idx].locked, Some(false));

        let bad_store = report
            .stores
            .iter()
            .find(|s| s.dir_name == bad_name)
            .expect("bad store");
        assert_eq!(bad_store.header, Err(HeaderProblem::IdxDatDisagree));

        assert_eq!(report.old_dirs.len(), 1);
        assert_eq!(report.old_dirs[0].base, dir_name);
        assert_eq!(report.old_dirs[0].seq, Some(1));

        assert_eq!(report.driver_caches.len(), 1);
        assert_eq!(report.driver_caches[0].uuid_hex, uuid);
        assert_eq!(report.driver_caches[0].suffixes, vec!["descbuf", "drv"]);
        assert!(report.driver_caches[0].header_valid);
        assert!(!report.busy);
        assert!(report.total_bytes >= 256 + 64 + 32 + 12);
        assert_eq!(report.readiness, incomplete(None));
    }

    fn snapshot_tree(root: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p.clone());
                }
                out.push(p);
            }
        }
        out.sort();
        out
    }

    #[test]
    fn probe_never_creates_files() {
        let tmp = TempDir::new("probe-readonly");
        let missing = tmp.path().join("nonexistent-pipelines");
        let _ = probe(&CacheProbeInput {
            pipelines_dir: missing.clone(),
            pipelines_from: Provenance::Default,
            gpu_uuid_hex: None,
            env_fingerprint: String::new(),
            stamp: None,
            attempt: None,
            shaders_dir: PathBuf::new(),
            check_locks: true,
            engine: None,
            engine_selection_gen: 0,
        });
        assert!(!missing.exists());

        let fp = [0x99; 32];
        let dir_name = hex_lower(&fp[..8]);
        write_store(
            &tmp.path().join(STORES_DIR).join(&dir_name),
            fp,
            &[],
            HEADER_LEN as u64,
        );
        let before = snapshot_tree(tmp.path());
        let _ = probe(&CacheProbeInput {
            pipelines_dir: tmp.path().to_path_buf(),
            pipelines_from: Provenance::Default,
            gpu_uuid_hex: None,
            env_fingerprint: String::new(),
            stamp: None,
            attempt: None,
            shaders_dir: PathBuf::new(),
            check_locks: true,
            engine: None,
            engine_selection_gen: 0,
        });
        let after = snapshot_tree(tmp.path());
        assert_eq!(before, after);
    }

    #[cfg(unix)]
    fn acquire_exclusive_lock(path: &Path) -> File {
        use std::os::unix::io::AsRawFd;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .expect("open lock");
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        assert_eq!(rc, 0, "acquire exclusive flock");
        file
    }

    #[cfg(windows)]
    fn acquire_exclusive_lock(path: &Path) -> File {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::HANDLE;
        use windows_sys::Win32::Storage::FileSystem::{
            LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY, LockFileEx,
        };
        use windows_sys::Win32::System::IO::OVERLAPPED;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .expect("open lock");
        let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
        let ok = unsafe {
            LockFileEx(
                file.as_raw_handle() as HANDLE,
                LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                0,
                1,
                0,
                &mut overlapped,
            )
        };
        assert_ne!(ok, 0, "acquire exclusive LockFileEx");
        file
    }

    #[test]
    fn lock_detects_holder() {
        let tmp = TempDir::new("lock-holder");
        let root = tmp.path();
        std::fs::write(root.join(CATALOG_FILE), vec![0u8; 64]).expect("write catalog");
        let fp = [0xab; 32];
        let dir_name = hex_lower(&fp[..8]);
        write_store(
            &root.join(STORES_DIR).join(&dir_name),
            fp,
            &[(1, 1, [1; 32], 64, 16)],
            128,
        );
        let lock_path = root.join(STORES_DIR).join(format!("{dir_name}.lock"));
        assert!(!lock_is_held(&lock_path).expect("missing lock"));
        assert!(!lock_path.exists());

        let holder = acquire_exclusive_lock(&lock_path);
        assert!(lock_is_held(&lock_path).expect("held lock"));

        let busy_report = probe(&CacheProbeInput {
            pipelines_dir: root.to_path_buf(),
            pipelines_from: Provenance::Default,
            gpu_uuid_hex: None,
            env_fingerprint: String::new(),
            stamp: None,
            attempt: None,
            shaders_dir: PathBuf::new(),
            check_locks: true,
            engine: None,
            engine_selection_gen: 0,
        });
        assert!(busy_report.busy);
        assert_eq!(busy_report.readiness, CacheReadiness::Busy);

        let skipped_report = probe(&CacheProbeInput {
            pipelines_dir: root.to_path_buf(),
            pipelines_from: Provenance::Default,
            gpu_uuid_hex: None,
            env_fingerprint: String::new(),
            stamp: None,
            attempt: None,
            shaders_dir: PathBuf::new(),
            check_locks: false,
            engine: None,
            engine_selection_gen: 0,
        });
        assert!(!skipped_report.busy);
        assert_eq!(skipped_report.stores[0].locked, None);
        assert_eq!(skipped_report.readiness, incomplete(None));

        drop(holder);
        assert!(!lock_is_held(&lock_path).expect("released lock"));
    }

    #[test]
    fn remove_old_dirs_only_touches_old() {
        let tmp = TempDir::new("remove-old");
        let pb = tmp.path().join(STORES_DIR);
        let live = pb.join("0123456789abcdef");
        let old1 = pb.join("0123456789abcdef.1700000000.old");
        let decoy = pb.join("not-an-old-dir");
        std::fs::create_dir_all(&live).expect("create live");
        std::fs::create_dir_all(&old1).expect("create old1");
        std::fs::create_dir_all(&decoy).expect("create decoy");
        std::fs::write(old1.join("file.bin"), [1u8; 4]).expect("write old1 file");

        let mut report = base_report(tmp.path());
        report.old_dirs.push(OldStoreDir {
            path: old1.clone(),
            base: "0123456789abcdef".to_owned(),
            created_unix: Some(1_700_000_000),
            seq: None,
        });
        report.old_dirs.push(OldStoreDir {
            path: decoy.clone(),
            base: "not-an-old-dir".to_owned(),
            created_unix: None,
            seq: None,
        });

        let removed = remove_old_dirs(&report).expect("remove old dirs");
        assert_eq!(removed, 1);
        assert!(!old1.exists());
        assert!(live.exists());
        assert!(decoy.exists());
    }

    #[test]
    fn remove_old_dirs_refuses_path_outside_pipelines_dir() {
        let tmp = TempDir::new("remove-old-outside");
        let pipelines = tmp.path().join("pipelines");
        let pb = pipelines.join(STORES_DIR);
        let outside_old = tmp.path().join("0123456789abcdef.1700000000.old");
        std::fs::create_dir_all(&pb).expect("create pb");
        std::fs::create_dir_all(&outside_old).expect("create outside old");
        let keep = outside_old.join("keep.bin");
        std::fs::write(&keep, [9u8; 8]).expect("write keep");

        let mut report = base_report(&pipelines);
        report.old_dirs.push(OldStoreDir {
            path: outside_old,
            base: "0123456789abcdef".to_owned(),
            created_unix: Some(1_700_000_000),
            seq: None,
        });

        let removed = remove_old_dirs(&report).expect("outside path skipped");
        assert_eq!(removed, 0);
        assert!(keep.exists());
    }

    #[cfg(unix)]
    #[test]
    fn remove_old_dirs_and_probe_refuse_symlinks() {
        use std::os::unix::fs::symlink;

        let tmp = TempDir::new("remove-old-symlinks");
        let outside = tmp.path().join("outside");
        let outside_old = outside.join("0123456789abcdef.1700000000.old");
        std::fs::create_dir_all(&outside_old).expect("create outside old");
        let secret = outside_old.join("secret.bin");
        std::fs::write(&secret, [7u8; 16]).expect("write secret");

        let fp = [0x5a; 32];
        let dir_name = hex_lower(&fp[..8]);
        write_store(
            &outside.join(&dir_name),
            fp,
            &[(1, 1, [1u8; 32], 64, 16)],
            128,
        );

        let pipelines_sym_pb = tmp.path().join("pipelines-sym-pb");
        std::fs::create_dir_all(&pipelines_sym_pb).expect("create pipelines_sym_pb");
        symlink(&outside, pipelines_sym_pb.join(STORES_DIR)).expect("symlink pb");

        let probed = probe(&CacheProbeInput {
            pipelines_dir: pipelines_sym_pb.clone(),
            pipelines_from: Provenance::Default,
            gpu_uuid_hex: None,
            env_fingerprint: String::new(),
            stamp: None,
            attempt: None,
            shaders_dir: PathBuf::new(),
            check_locks: false,
            engine: None,
            engine_selection_gen: 0,
        });
        assert!(probed.stores.is_empty());
        assert!(probed.old_dirs.is_empty());

        let mut forged = base_report(&pipelines_sym_pb);
        forged.old_dirs.push(OldStoreDir {
            path: pipelines_sym_pb
                .join(STORES_DIR)
                .join("0123456789abcdef.1700000000.old"),
            base: "0123456789abcdef".to_owned(),
            created_unix: Some(1_700_000_000),
            seq: None,
        });
        assert_eq!(remove_old_dirs(&forged).expect("skip symlink pb"), 0);
        assert!(secret.exists());

        let outside_root = tmp.path().join("outside-root");
        let outside_root_old = outside_root
            .join(STORES_DIR)
            .join("0123456789abcdef.1700000002.old");
        std::fs::create_dir_all(&outside_root_old).expect("create outside root old");
        let root_secret = outside_root_old.join("keep.bin");
        std::fs::write(&root_secret, [5u8; 8]).expect("write root secret");
        let pipelines_sym_root = tmp.path().join("pipelines-sym-root");
        symlink(&outside_root, &pipelines_sym_root).expect("symlink pipelines_dir");
        let mut forged_root = base_report(&pipelines_sym_root);
        forged_root.old_dirs.push(OldStoreDir {
            path: pipelines_sym_root
                .join(STORES_DIR)
                .join("0123456789abcdef.1700000002.old"),
            base: "0123456789abcdef".to_owned(),
            created_unix: Some(1_700_000_002),
            seq: None,
        });
        assert_eq!(remove_old_dirs(&forged_root).expect("skip symlink root"), 0);
        assert!(root_secret.exists());

        let pipelines_sym_old = tmp.path().join("pipelines-sym-old");
        let pb = pipelines_sym_old.join(STORES_DIR);
        std::fs::create_dir_all(&pb).expect("create pb");
        let sym_old = pb.join("0123456789abcdef.1700000000.old");
        symlink(&outside_old, &sym_old).expect("symlink old dir");

        let probed_sym_old = probe(&CacheProbeInput {
            pipelines_dir: pipelines_sym_old.clone(),
            pipelines_from: Provenance::Default,
            gpu_uuid_hex: None,
            env_fingerprint: String::new(),
            stamp: None,
            attempt: None,
            shaders_dir: PathBuf::new(),
            check_locks: false,
            engine: None,
            engine_selection_gen: 0,
        });
        assert!(probed_sym_old.old_dirs.is_empty());

        let mut report_sym_old = base_report(&pipelines_sym_old);
        report_sym_old.old_dirs.push(OldStoreDir {
            path: sym_old,
            base: "0123456789abcdef".to_owned(),
            created_unix: Some(1_700_000_000),
            seq: None,
        });
        assert_eq!(remove_old_dirs(&report_sym_old).expect("skip symlink"), 0);
        assert!(secret.exists());

        let real_old = pb.join("0123456789abcdef.1700000001.old");
        std::fs::create_dir_all(real_old.join("nested/sub")).expect("create real old");
        std::fs::write(real_old.join("local.bin"), [3u8; 4]).expect("write local");
        std::fs::write(real_old.join("nested/sub/deep.bin"), [4u8; 4]).expect("write deep");
        symlink(&outside_old, real_old.join("escape")).expect("symlink nested");
        symlink(&outside_old, real_old.join("nested/escape2")).expect("symlink deep nested");

        let mut report_nested = base_report(&pipelines_sym_old);
        report_nested.old_dirs.push(OldStoreDir {
            path: real_old.clone(),
            base: "0123456789abcdef".to_owned(),
            created_unix: Some(1_700_000_001),
            seq: None,
        });
        assert_eq!(remove_old_dirs(&report_nested).expect("remove real old"), 1);
        assert!(!real_old.exists());
        assert!(secret.exists());
    }

    #[test]
    fn driver_cache_strictness_rejects_empty_warmed_names_and_wrong_mode() {
        let dir = Path::new("/tmp/pipelines");
        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let stamp = make_stamp(dir, uuid, "env1");

        let bad_cases = [
            DriverCacheFile {
                kind: DriverCacheKind::PipelineCache,
                uuid_hex: uuid.to_owned(),
                suffixes: vec!["descbuf".into()],
                facts: FileFacts {
                    len: 0,
                    modified_unix: 1_700_000_200,
                },
                header_valid: true,
            warmed_build_hex: None,
            },
            DriverCacheFile {
                kind: DriverCacheKind::PipelineCache,
                uuid_hex: uuid.to_owned(),
                suffixes: vec!["descbuf".into()],
                facts: FileFacts {
                    len: 128,
                    modified_unix: 1_700_000_200,
                },
                header_valid: false,
            warmed_build_hex: None,
            },
            DriverCacheFile {
                kind: DriverCacheKind::PipelineCache,
                uuid_hex: uuid.to_owned(),
                suffixes: vec!["descbuf".into(), "drv".into()],
                facts: FileFacts {
                    len: 512,
                    modified_unix: 1_700_000_200,
                },
                header_valid: true,
            warmed_build_hex: None,
            },
            DriverCacheFile {
                kind: DriverCacheKind::WarmedNames,
                uuid_hex: uuid.to_owned(),
                suffixes: vec!["descbuf".into(), "drv".into()],
                facts: FileFacts {
                    len: 0,
                    modified_unix: 1_700_000_200,
                },
                header_valid: true,
            warmed_build_hex: None,
            },
            DriverCacheFile {
                kind: DriverCacheKind::WarmedNames,
                uuid_hex: uuid.to_owned(),
                suffixes: vec!["descbuf".into(), "drv".into()],
                facts: FileFacts {
                    len: 128,
                    modified_unix: 1_700_000_200,
                },
                header_valid: false,
            warmed_build_hex: None,
            },
            DriverCacheFile {
                kind: DriverCacheKind::WarmedNames,
                uuid_hex: uuid.to_owned(),
                suffixes: vec!["descbuf".into()],
                facts: FileFacts {
                    len: 128,
                    modified_unix: 1_700_000_200,
                },
                header_valid: true,
            warmed_build_hex: None,
            },
            DriverCacheFile {
                kind: DriverCacheKind::PipelineCache,
                uuid_hex: uuid.to_owned(),
                suffixes: vec!["descbuf".into(), "pbin".into()],
                facts: FileFacts {
                    len: 512,
                    modified_unix: 1_700_000_200,
                },
                header_valid: true,
            warmed_build_hex: None,
            },
            DriverCacheFile {
                kind: DriverCacheKind::WarmedNames,
                uuid_hex: uuid.to_owned(),
                suffixes: vec!["descbuf".into(), "pbin".into()],
                facts: FileFacts {
                    len: 512,
                    modified_unix: 1_700_000_200,
                },
                header_valid: true,
            warmed_build_hex: None,
            },
        ];

        for bad in bad_cases {
            let mut report = base_report(dir);
            report.driver_caches.push(bad);
            assert_eq!(
                classify(&report, Some(uuid), "env1", None, None),
                CacheReadiness::NeedsSetup {
                    reason: SetupReason::NeverPrepared,
                }
            );
            assert_eq!(
                classify(&report, Some(uuid), "env1", Some(&stamp), None),
                CacheReadiness::NeedsSetup {
                    reason: SetupReason::CacheMissing,
                }
            );
            assert_eq!(
                classify_for_mode(&report, Some(uuid), "env1", None, None, Some(false), None),
                CacheReadiness::NeedsSetup {
                    reason: SetupReason::NeverPrepared,
                }
            );
        }
    }

    #[test]
    fn classify_for_mode_enforces_active_mode_and_driver_change() {
        let dir = Path::new("/tmp/pipelines");
        let uuid_old = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let uuid_now = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let stamp_now = make_stamp(dir, uuid_now, "env1");

        let drv_now = DriverCacheFile {
            kind: DriverCacheKind::WarmedNames,
            uuid_hex: uuid_now.to_owned(),
            suffixes: vec!["descbuf".into(), "drv".into()],
            facts: FileFacts {
                len: 1024,
                modified_unix: 1_700_000_150,
            },
            header_valid: true,
            warmed_build_hex: None,
        };
        let drv_old = DriverCacheFile {
            kind: DriverCacheKind::WarmedNames,
            uuid_hex: uuid_old.to_owned(),
            suffixes: vec!["descbuf".into(), "drv".into()],
            facts: FileFacts {
                len: 1024,
                modified_unix: 1_700_000_150,
            },
            header_valid: true,
            warmed_build_hex: None,
        };

        let mut drv_only = base_report(dir);
        drv_only.driver_caches.push(drv_now);
        assert_eq!(
            classify_for_mode(&drv_only, Some(uuid_now), "env1", None, None, Some(true), None),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            }
        );
        assert_eq!(
            classify_for_mode(
                &drv_only,
                Some(uuid_now),
                "env1",
                Some(&stamp_now),
                None,
                Some(true),
                None,
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::CacheMissing,
            }
        );
        assert_eq!(
            classify_for_mode(&drv_only, Some(uuid_now), "env1", None, None, Some(false), None),
            incomplete(None)
        );

        let mut v3_only = base_report(dir);
        v3_only
            .stores
            .push(make_store_report(true, 10, 1_700_000_250));
        v3_only.active_store = Some(0);
        assert_eq!(
            classify_for_mode(&v3_only, Some(uuid_now), "env1", None, None, Some(false), None),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            }
        );
        assert_eq!(
            classify_for_mode(
                &v3_only,
                Some(uuid_now),
                "env1",
                Some(&stamp_now),
                None,
                Some(false),
                None,
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::CacheMissing,
            }
        );
        assert_eq!(
            classify_for_mode(&v3_only, Some(uuid_now), "env1", None, None, Some(true), None),
            incomplete(None)
        );

        let mut leftover_v3_and_old_drv = base_report(dir);
        leftover_v3_and_old_drv
            .stores
            .push(make_store_report(true, 10, 1_700_000_300));
        leftover_v3_and_old_drv.active_store = Some(0);
        leftover_v3_and_old_drv.driver_caches.push(drv_old.clone());
        assert_eq!(
            classify_for_mode(
                &leftover_v3_and_old_drv,
                Some(uuid_now),
                "env1",
                None,
                None,
                Some(false),
                None,
            ),
            CacheReadiness::DriverChanged {
                was: Some(uuid_old.to_owned()),
                now: uuid_now.to_owned(),
            }
        );
        assert_eq!(
            classify_for_mode(
                &leftover_v3_and_old_drv,
                Some(uuid_now),
                "env1",
                None,
                None,
                None,
                None,
            ),
            incomplete(None)
        );

        let mut older_v3_and_old_drv = base_report(dir);
        older_v3_and_old_drv
            .stores
            .push(make_store_report(true, 10, 1_700_000_150));
        older_v3_and_old_drv.active_store = Some(0);
        older_v3_and_old_drv.driver_caches.push(drv_old);
        assert_eq!(
            classify_for_mode(
                &older_v3_and_old_drv,
                Some(uuid_now),
                "env1",
                None,
                None,
                None,
                None,
            ),
            CacheReadiness::DriverChanged {
                was: Some(uuid_old.to_owned()),
                now: uuid_now.to_owned(),
            }
        );
        assert_eq!(
            classify_for_mode(
                &older_v3_and_old_drv,
                Some(uuid_now),
                "env1",
                None,
                None,
                Some(true),
                None,
            ),
            CacheReadiness::DriverChanged {
                was: Some(uuid_old.to_owned()),
                now: uuid_now.to_owned(),
            }
        );
    }

    fn partial_store_report(dir: &Path) -> CacheReport {
        let mut report = base_report(dir);
        report
            .stores
            .push(make_store_report(true, 10, 1_700_000_250));
        report.active_store = Some(0);
        report
    }

    #[test]
    fn matching_attempt_marks_partial_store_incomplete_with_progress() {
        let dir = Path::new("/tmp/pipelines");
        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let attempt = make_attempt(dir, uuid, "env1", 500, 24265);

        assert_eq!(
            classify(&partial_store_report(dir), Some(uuid), "env1", None, Some(&attempt)),
            incomplete(Some((500, 24265)))
        );
        assert_eq!(
            classify(&base_report(dir), Some(uuid), "env1", None, Some(&attempt)),
            incomplete(Some((500, 24265)))
        );
        assert_eq!(
            classify(&partial_store_report(dir), None, "env1", None, Some(&attempt)),
            incomplete(Some((500, 24265)))
        );

        let other_uuid_attempt =
            make_attempt(dir, "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "env1", 7, 9);
        assert_eq!(
            classify(
                &partial_store_report(dir),
                None,
                "env1",
                None,
                Some(&other_uuid_attempt)
            ),
            incomplete(Some((7, 9)))
        );
    }

    #[test]
    fn matching_attempt_with_zero_total_has_no_progress() {
        let dir = Path::new("/tmp/pipelines");
        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let attempt = make_attempt(dir, uuid, "env1", 0, 0);
        assert_eq!(
            classify(&base_report(dir), Some(uuid), "env1", None, Some(&attempt)),
            incomplete(None)
        );
    }

    #[test]
    fn matching_attempt_supersedes_matching_stamp_on_cancelled_rebuild() {
        let dir = Path::new("/tmp/pipelines");
        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let stamp = make_stamp(dir, uuid, "env1");
        let attempt = make_attempt(dir, uuid, "env1", 1, 24265);
        assert_eq!(
            classify(
                &partial_store_report(dir),
                Some(uuid),
                "env1",
                Some(&stamp),
                Some(&attempt)
            ),
            incomplete(Some((1, 24265)))
        );
        assert_eq!(
            classify(&partial_store_report(dir), Some(uuid), "env1", Some(&stamp), None),
            CacheReadiness::Ready
        );
    }

    #[test]
    fn non_matching_attempt_leaves_valid_stamp_ready() {
        let dir = Path::new("/tmp/pipelines");
        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let stamp = make_stamp(dir, uuid, "env1");
        let good = make_attempt(dir, uuid, "env1", 500, 24265);

        let mut wrong_dir = good.clone();
        wrong_dir.pipelines_dir = PathBuf::from("/tmp/other-pipelines");
        let mut wrong_catalog = good.clone();
        wrong_catalog.catalog_len += 1;
        let mut wrong_uuid = good;
        wrong_uuid.pipeline_cache_uuid_hex = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_owned();

        for (label, attempt) in [
            ("dir", wrong_dir),
            ("catalog", wrong_catalog),
            ("uuid", wrong_uuid),
        ] {
            assert_eq!(
                classify(
                    &partial_store_report(dir),
                    Some(uuid),
                    "env1",
                    Some(&stamp),
                    Some(&attempt)
                ),
                CacheReadiness::Ready,
                "{label}"
            );
        }
    }

    #[test]
    fn mismatched_attempt_is_ignored() {
        let dir = Path::new("/tmp/pipelines");
        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let good = make_attempt(dir, uuid, "env1", 500, 24265);

        let mut wrong_dir = good.clone();
        wrong_dir.pipelines_dir = PathBuf::from("/tmp/other-pipelines");
        let mut wrong_env = good.clone();
        wrong_env.env_fingerprint = "env2".to_owned();
        let mut wrong_len = good.clone();
        wrong_len.catalog_len += 1;
        let mut wrong_mtime = good.clone();
        wrong_mtime.catalog_modified_unix += 1;
        let mut wrong_uuid = good.clone();
        wrong_uuid.pipeline_cache_uuid_hex = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_owned();
        let mut empty_uuid = good.clone();
        empty_uuid.pipeline_cache_uuid_hex.clear();

        for (label, attempt) in [
            ("dir", wrong_dir),
            ("env", wrong_env),
            ("catalog_len", wrong_len),
            ("catalog_mtime", wrong_mtime),
            ("uuid", wrong_uuid),
            ("empty_uuid", empty_uuid),
        ] {
            assert_eq!(
                classify(&partial_store_report(dir), Some(uuid), "env1", None, Some(&attempt)),
                incomplete(None),
                "{label}"
            );
            assert_eq!(
                classify(&base_report(dir), Some(uuid), "env1", None, Some(&attempt)),
                CacheReadiness::NeedsSetup {
                    reason: SetupReason::NeverPrepared,
                },
                "{label}"
            );
        }
    }

    #[test]
    fn stale_stamp_with_matching_attempt_reports_incomplete_progress() {
        let dir = Path::new("/tmp/pipelines");
        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let stamp = make_stamp(dir, uuid, "env1");

        let mut grew = partial_store_report(dir);
        grew.catalog = Some(FileFacts {
            len: 8192,
            modified_unix: 1_700_000_120,
        });
        let mut grew_attempt = make_attempt(dir, uuid, "env1", 500, 24265);
        grew_attempt.catalog_len = 8192;
        grew_attempt.catalog_modified_unix = 1_700_000_120;
        assert_eq!(
            classify(&grew, Some(uuid), "env1", Some(&stamp), None),
            CacheReadiness::Ready
        );
        assert_eq!(
            classify(&grew, Some(uuid), "env1", Some(&stamp), Some(&grew_attempt)),
            incomplete(Some((500, 24265)))
        );

        let env_attempt = make_attempt(dir, uuid, "env2", 12, 40);
        assert_eq!(
            classify(
                &partial_store_report(dir),
                Some(uuid),
                "env2",
                Some(&stamp),
                None
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EnvChanged,
            }
        );
        assert_eq!(
            classify(
                &partial_store_report(dir),
                Some(uuid),
                "env2",
                Some(&stamp),
                Some(&env_attempt)
            ),
            incomplete(Some((12, 40)))
        );
        assert_eq!(
            classify(
                &partial_store_report(dir),
                Some(uuid),
                "env2",
                Some(&stamp),
                Some(&make_attempt(dir, uuid, "env1", 12, 40))
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EnvChanged,
            }
        );
    }

    #[test]
    fn busy_and_nocatalog_precede_attempt_which_precedes_driver_changed() {
        let dir = Path::new("/tmp/pipelines");
        let uuid_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let uuid_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let attempt_b = make_attempt(dir, uuid_b, "env1", 500, 24265);

        let mut busy = partial_store_report(dir);
        busy.busy = true;
        assert_eq!(
            classify(&busy, Some(uuid_b), "env1", None, Some(&attempt_b)),
            CacheReadiness::Busy
        );

        let mut no_catalog = partial_store_report(dir);
        no_catalog.catalog = None;
        assert_eq!(
            classify(&no_catalog, Some(uuid_b), "env1", None, Some(&attempt_b)),
            CacheReadiness::NoCatalog
        );

        let stamp_a = make_stamp(dir, uuid_a, "env1");
        assert_eq!(
            classify(
                &partial_store_report(dir),
                Some(uuid_b),
                "env1",
                Some(&stamp_a),
                Some(&attempt_b)
            ),
            incomplete(Some((500, 24265)))
        );
        let attempt_a = make_attempt(dir, uuid_a, "env1", 500, 24265);
        assert_eq!(
            classify(
                &partial_store_report(dir),
                Some(uuid_b),
                "env1",
                Some(&stamp_a),
                Some(&attempt_a)
            ),
            CacheReadiness::DriverChanged {
                was: Some(uuid_a.to_owned()),
                now: uuid_b.to_owned(),
            }
        );

        let mut old_drv = base_report(dir);
        old_drv.driver_caches.push(DriverCacheFile {
            kind: DriverCacheKind::PipelineCache,
            uuid_hex: uuid_a.to_owned(),
            suffixes: vec!["descbuf".into()],
            facts: FileFacts {
                len: 1024,
                modified_unix: 1_700_000_050,
            },
            header_valid: true,
            warmed_build_hex: None,
        });
        assert_eq!(
            classify(&old_drv, Some(uuid_b), "env1", None, Some(&attempt_b)),
            incomplete(Some((500, 24265)))
        );
        assert_eq!(
            classify(&old_drv, Some(uuid_b), "env1", None, Some(&attempt_a)),
            CacheReadiness::DriverChanged {
                was: Some(uuid_a.to_owned()),
                now: uuid_b.to_owned(),
            }
        );
    }

    #[test]
    fn classify_keeps_ready_when_catalog_grows() {
        let dir = Path::new("/tmp/pipelines");
        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let stamp = make_stamp(dir, uuid, "env1");

        let mut report = base_report(dir);
        report
            .stores
            .push(make_store_report(true, 10, 1_700_000_200));
        report.active_store = Some(0);
        assert_eq!(
            classify(&report, Some(uuid), "env1", Some(&stamp), None),
            CacheReadiness::Ready
        );

        let mut len_changed = report.clone();
        len_changed.catalog = Some(FileFacts {
            len: 4097,
            modified_unix: 1_700_000_100,
        });
        assert_eq!(
            classify(&len_changed, Some(uuid), "env1", Some(&stamp), None),
            CacheReadiness::Ready
        );

        let mut mtime_changed = report;
        mtime_changed.catalog = Some(FileFacts {
            len: 4096,
            modified_unix: 1_700_000_101,
        });
        assert_eq!(
            classify(&mtime_changed, Some(uuid), "env1", Some(&stamp), None),
            CacheReadiness::Ready
        );
    }

    #[test]
    fn driver_cache_vk_header_validation_in_probe() {
        let uuid_bytes = [0xaa; 16];
        let other_uuid = [0xbb; 16];
        let uuid_hex = hex_lower(&uuid_bytes);
        let cache_name = format!("vk-pipeline-cache-{uuid_hex}-descbuf.bin");

        let probe_blob = |label: &str, bytes: &[u8]| -> CacheReport {
            let tmp = TempDir::new(label);
            let root = tmp.path();
            std::fs::write(root.join(CATALOG_FILE), vec![0u8; 64]).expect("write catalog");
            std::fs::write(root.join(&cache_name), bytes).expect("write driver cache");
            probe(&CacheProbeInput {
                pipelines_dir: root.to_path_buf(),
                pipelines_from: Provenance::Default,
                gpu_uuid_hex: Some(uuid_hex.clone()),
                env_fingerprint: "env1".to_owned(),
                stamp: None,
                attempt: None,
                shaders_dir: PathBuf::new(),
            check_locks: false,
                engine: None,
                engine_selection_gen: 0,
            })
        };

        let one_byte = probe_blob("vk-hdr-one-byte", &[0x42]);
        assert_eq!(one_byte.driver_caches.len(), 1);
        assert!(!one_byte.driver_caches[0].header_valid);
        assert_eq!(
            one_byte.readiness,
            CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            }
        );

        let header_only_bytes = encode_vk_cache_blob(32, 1, 0x10DE, 0x2684, uuid_bytes, &[]);
        let header_only = probe_blob("vk-hdr-only", &header_only_bytes);
        assert_eq!(header_only.driver_caches.len(), 1);
        assert!(!header_only.driver_caches[0].header_valid);
        assert_eq!(
            header_only.readiness,
            CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            }
        );

        let wrong_uuid_bytes = encode_vk_cache_blob(32, 1, 0x10DE, 0x2684, other_uuid, &[1, 2, 3]);
        let wrong_uuid = probe_blob("vk-hdr-wrong-uuid", &wrong_uuid_bytes);
        assert_eq!(wrong_uuid.driver_caches.len(), 1);
        assert!(!wrong_uuid.driver_caches[0].header_valid);
        assert_eq!(
            wrong_uuid.readiness,
            CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            }
        );

        let zero_vendor_bytes = encode_vk_cache_blob(32, 1, 0, 0x2684, uuid_bytes, &[1, 2, 3]);
        let zero_vendor = probe_blob("vk-hdr-zero-vendor", &zero_vendor_bytes);
        assert!(!zero_vendor.driver_caches[0].header_valid);

        let bad_ver_bytes = encode_vk_cache_blob(32, 2, 0x10DE, 0x2684, uuid_bytes, &[1, 2, 3]);
        let bad_ver = probe_blob("vk-hdr-bad-ver", &bad_ver_bytes);
        assert!(!bad_ver.driver_caches[0].header_valid);

        let oversized_hdr = encode_vk_cache_blob(64, 1, 0x10DE, 0x2684, uuid_bytes, &[1; 32]);
        let no_payload_after_hdr = probe_blob("vk-hdr-oversized", &oversized_hdr);
        assert!(!no_payload_after_hdr.driver_caches[0].header_valid);

        let valid_bytes = encode_vk_cache_blob(32, 1, 0x10DE, 0x2684, uuid_bytes, &[9u8; 16]);
        let valid = probe_blob("vk-hdr-valid", &valid_bytes);
        assert_eq!(valid.driver_caches.len(), 1);
        assert!(valid.driver_caches[0].header_valid);
        assert_eq!(valid.readiness, incomplete(None));

        let tmp_warmed = TempDir::new("vk-hdr-warmed");
        std::fs::write(tmp_warmed.path().join(CATALOG_FILE), vec![0u8; 64]).expect("catalog");
        std::fs::write(
            tmp_warmed
                .path()
                .join(format!("vk-warmed-names-{uuid_hex}-drv.txt")),
            &valid_bytes,
        )
        .expect("warmed names");
        let warmed = probe(&CacheProbeInput {
            pipelines_dir: tmp_warmed.path().to_path_buf(),
            pipelines_from: Provenance::Default,
            gpu_uuid_hex: Some(uuid_hex),
            env_fingerprint: "env1".to_owned(),
            stamp: None,
            attempt: None,
            shaders_dir: PathBuf::new(),
            check_locks: false,
            engine: None,
            engine_selection_gen: 0,
        });
        assert_eq!(warmed.driver_caches.len(), 1);
        assert_eq!(warmed.driver_caches[0].kind, DriverCacheKind::WarmedNames);
        assert!(!warmed.driver_caches[0].header_valid);
    }

    fn make_gpu(
        driver: DriverKind,
        pipeline_binary_capable: bool,
        cache_mode_caps: crate::model::CacheModeCaps,
    ) -> GpuInfo {
        GpuInfo {
            name: "Test GPU".to_owned(),
            vendor_id: 0x10DE,
            device_id: 0x2684,
            device_kind: crate::model::DeviceKind::Discrete,
            driver,
            driver_name: String::new(),
            driver_info: String::new(),
            driver_version: String::new(),
            api_version: (1, 4, 0),
            pipeline_cache_uuid_hex: "aa".repeat(16),
            device_uuid_hex: "11".repeat(16),
            driver_uuid_hex: "22".repeat(16),
            subgroup_size: 32,
            vram_mb: 16384,
            score: 1850,
            pipeline_binary_capable,
            cache_mode_caps,
            extensions: Vec::new(),
        }
    }

    fn all_mode_caps() -> crate::model::CacheModeCaps {
        crate::model::CacheModeCaps {
            maint8: true,
            descbuf: true,
            eds3_depth_clip: true,
            eds3_polygon_mode: true,
            gpl_lto: true,
            depth_bias_control: true,
            depth_clamp_zero_one: true,
            robust_buffer_access: true,
            robust_buffer_access2: true,
            robust_image_access2: true,
            pipeline_robustness_ssbo2: true,
            pipeline_robustness_ssbo2_descbuf: true,
        }
    }

    fn strs(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn expected_driver_suffixes_matches_cache_mode_table_order_and_env_toggles() {
        let nv_pbin = make_gpu(DriverKind::NvidiaProprietary, true, all_mode_caps());
        assert_eq!(
            expected_driver_suffixes(&nv_pbin, &EnvProfile::default()),
            None
        );

        let mut env_no_pbin = EnvProfile::default();
        env_no_pbin.set("VSV_VK_PIPELINE_BINARY", "0", Provenance::Env);
        assert_eq!(
            expected_driver_suffixes(&nv_pbin, &env_no_pbin),
            Some(strs(&[
                "maint8", "descbuf", "eds3dc", "eds3pm", "lto", "dbc", "dczo", "prba2ssbo", "drv",
            ]))
        );

        let mut env_robust = env_no_pbin.clone();
        env_robust.set("VSV_VK_ROBUST_ACCESS", "1", Provenance::Env);
        assert_eq!(
            expected_driver_suffixes(&nv_pbin, &env_robust),
            Some(strs(&[
                "maint8", "descbuf", "eds3dc", "eds3pm", "lto", "dbc", "dczo", "rba", "rba2",
                "ria2", "prba2ssbo", "drv",
            ]))
        );

        let mut no_core_rba_caps = all_mode_caps();
        no_core_rba_caps.robust_buffer_access = false;
        let gpu_no_rba = make_gpu(DriverKind::NvidiaProprietary, false, no_core_rba_caps);
        assert_eq!(
            expected_driver_suffixes(&gpu_no_rba, &env_robust),
            Some(strs(&[
                "maint8", "descbuf", "eds3dc", "eds3pm", "lto", "dbc", "dczo", "ria2", "prba2ssbo",
                "drv",
            ]))
        );

        let mut env_toggles = env_no_pbin.clone();
        env_toggles.set("VSV_VK_MAINT8", "false", Provenance::Env);
        env_toggles.set("VSV_VK_DESC_BUFFER", "off", Provenance::Env);
        env_toggles.set("VSV_VK_EDS3", "no", Provenance::Env);
        env_toggles.set("VSV_VK_GPL_LTO", "0", Provenance::Env);
        env_toggles.set("VSV_VK_ROBUST_SSBO_LOADS", "0", Provenance::Env);
        assert_eq!(
            expected_driver_suffixes(&nv_pbin, &env_toggles),
            Some(strs(&["dbc", "dczo", "drv"]))
        );

        let mut env_nv_glcache_off = env_no_pbin.clone();
        env_nv_glcache_off.set("__GL_SHADER_DISK_CACHE", " 0 ", Provenance::Env);
        assert_eq!(
            expected_driver_suffixes(&nv_pbin, &env_nv_glcache_off),
            Some(strs(&[
                "maint8", "descbuf", "eds3dc", "eds3pm", "lto", "dbc", "dczo", "prba2ssbo",
            ]))
        );

        let radv = make_gpu(
            DriverKind::MesaRadv,
            false,
            crate::model::CacheModeCaps {
                maint8: true,
                descbuf: true,
                ..crate::model::CacheModeCaps::default()
            },
        );
        assert_eq!(
            expected_driver_suffixes(&radv, &EnvProfile::default()),
            Some(strs(&["maint8", "descbuf", "drv"]))
        );
        let mut env_mesa_off = EnvProfile::default();
        env_mesa_off.set("MESA_SHADER_CACHE_DISABLE", "TRUE", Provenance::Env);
        assert_eq!(
            expected_driver_suffixes(&radv, &env_mesa_off),
            Some(strs(&["maint8", "descbuf"]))
        );
        env_mesa_off.set("VSV_VK_PIPELINE_CACHE", "0", Provenance::Env);
        assert_eq!(
            expected_driver_suffixes(&radv, &env_mesa_off),
            Some(strs(&["maint8", "descbuf", "drv"]))
        );

        let intel = make_gpu(
            DriverKind::IntelMesa,
            false,
            crate::model::CacheModeCaps {
                descbuf: true,
                ..crate::model::CacheModeCaps::default()
            },
        );
        assert_eq!(
            expected_driver_suffixes(&intel, &EnvProfile::default()),
            Some(strs(&["descbuf"]))
        );
        let mut env_force_drv = EnvProfile::default();
        env_force_drv.set("VSV_VK_PIPELINE_CACHE", "0", Provenance::Env);
        assert_eq!(
            expected_driver_suffixes(&intel, &env_force_drv),
            Some(strs(&["descbuf", "drv"]))
        );
        let mut env_force_mem = EnvProfile::default();
        env_force_mem.set("VSV_VK_PIPELINE_CACHE", "1", Provenance::Env);
        assert_eq!(
            expected_driver_suffixes(&radv, &env_force_mem),
            Some(strs(&["maint8", "descbuf"]))
        );
    }

    #[test]
    fn expected_driver_suffixes_prba2ssbo_opt_out_and_descbuf_gate() {
        let mut caps = crate::model::CacheModeCaps::default();
        caps.descbuf = true;
        caps.pipeline_robustness_ssbo2 = true;
        caps.pipeline_robustness_ssbo2_descbuf = false;
        let gpu_mismatch = make_gpu(DriverKind::IntelMesa, false, caps);

        assert_eq!(
            expected_driver_suffixes(&gpu_mismatch, &EnvProfile::default()),
            Some(strs(&["descbuf"]))
        );

        let mut env_no_descbuf = EnvProfile::default();
        env_no_descbuf.set("VSV_VK_DESC_BUFFER", "0", Provenance::Env);
        assert_eq!(
            expected_driver_suffixes(&gpu_mismatch, &env_no_descbuf),
            Some(strs(&["prba2ssbo"]))
        );

        caps.pipeline_robustness_ssbo2_descbuf = true;
        let gpu_ok = make_gpu(DriverKind::IntelMesa, false, caps);
        assert_eq!(
            expected_driver_suffixes(&gpu_ok, &EnvProfile::default()),
            Some(strs(&["descbuf", "prba2ssbo"]))
        );

        for off in ["0", "false", "OFF", "no"] {
            let mut env_off = EnvProfile::default();
            env_off.set("VSV_VK_ROBUST_SSBO_LOADS", off, Provenance::Env);
            assert_eq!(
                expected_driver_suffixes(&gpu_ok, &env_off),
                Some(strs(&["descbuf"])),
                "opt-out value {off:?} should suppress prba2ssbo"
            );
        }

        let uuid = "0123456789abcdef0123456789abcdef";
        assert_eq!(
            parse_driver_cache_name(&format!(
                "vk-warmed-names-{uuid}-descbuf-prba2ssbo-drv.txt"
            )),
            Some((
                DriverCacheKind::WarmedNames,
                uuid.to_owned(),
                strs(&["descbuf", "prba2ssbo", "drv"]),
            ))
        );
        assert_eq!(
            parse_driver_cache_name(&format!("vk-pipeline-cache-{uuid}-prba2ssbo.bin")),
            Some((
                DriverCacheKind::PipelineCache,
                uuid.to_owned(),
                strs(&["prba2ssbo"]),
            ))
        );
    }

    #[test]
    fn classify_for_mode_requires_exact_driver_cache_suffixes() {
        let dir = Path::new("/tmp/pipelines");
        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let stamp = make_stamp(dir, uuid, "env1");
        let want_maint8_descbuf_drv = strs(&["maint8", "descbuf", "drv"]);

        let wrong_only_drv = DriverCacheFile {
            kind: DriverCacheKind::WarmedNames,
            uuid_hex: uuid.to_owned(),
            suffixes: strs(&["drv"]),
            facts: FileFacts {
                len: 1024,
                modified_unix: 1_700_000_200,
            },
            header_valid: true,
            warmed_build_hex: None,
        };
        let wrong_descbuf_drv = DriverCacheFile {
            kind: DriverCacheKind::WarmedNames,
            uuid_hex: uuid.to_owned(),
            suffixes: strs(&["descbuf", "drv"]),
            facts: FileFacts {
                len: 1024,
                modified_unix: 1_700_000_200,
            },
            header_valid: true,
            warmed_build_hex: None,
        };
        let wrong_kind_bin_drv = DriverCacheFile {
            kind: DriverCacheKind::PipelineCache,
            uuid_hex: uuid.to_owned(),
            suffixes: want_maint8_descbuf_drv.clone(),
            facts: FileFacts {
                len: 1024,
                modified_unix: 1_700_000_200,
            },
            header_valid: true,
            warmed_build_hex: None,
        };
        let exact_match = DriverCacheFile {
            kind: DriverCacheKind::WarmedNames,
            uuid_hex: uuid.to_owned(),
            suffixes: want_maint8_descbuf_drv.clone(),
            facts: FileFacts {
                len: 1024,
                modified_unix: 1_700_000_200,
            },
            header_valid: true,
            warmed_build_hex: None,
        };

        for wrong in [wrong_only_drv, wrong_descbuf_drv, wrong_kind_bin_drv] {
            let mut report = base_report(dir);
            report.driver_caches.push(wrong);
            assert_eq!(
                classify_for_mode(
                    &report,
                    Some(uuid),
                    "env1",
                    None,
                    None,
                    Some(false),
                    Some(&want_maint8_descbuf_drv),
                ),
                CacheReadiness::NeedsSetup {
                    reason: SetupReason::NeverPrepared,
                }
            );
            assert_eq!(
                classify_for_mode(
                    &report,
                    Some(uuid),
                    "env1",
                    Some(&stamp),
                    None,
                    Some(false),
                    Some(&want_maint8_descbuf_drv),
                ),
                CacheReadiness::NeedsSetup {
                    reason: SetupReason::CacheMissing,
                }
            );
        }

        let mut exact_report = base_report(dir);
        exact_report.driver_caches.push(exact_match);
        assert_eq!(
            classify_for_mode(
                &exact_report,
                Some(uuid),
                "env1",
                None,
                None,
                Some(false),
                Some(&want_maint8_descbuf_drv),
            ),
            incomplete(None)
        );
        assert_eq!(
            classify_for_mode(
                &exact_report,
                Some(uuid),
                "env1",
                Some(&stamp),
                None,
                Some(false),
                Some(&want_maint8_descbuf_drv),
            ),
            CacheReadiness::Ready
        );

        let want_in_memory = strs(&["descbuf"]);
        let mut mem_report = base_report(dir);
        mem_report.driver_caches.push(DriverCacheFile {
            kind: DriverCacheKind::PipelineCache,
            uuid_hex: uuid.to_owned(),
            suffixes: strs(&["descbuf", "drv"]),
            facts: FileFacts {
                len: 1024,
                modified_unix: 1_700_000_200,
            },
            header_valid: true,
            warmed_build_hex: None,
        });
        mem_report.driver_caches.push(DriverCacheFile {
            kind: DriverCacheKind::WarmedNames,
            uuid_hex: uuid.to_owned(),
            suffixes: want_in_memory.clone(),
            facts: FileFacts {
                len: 1024,
                modified_unix: 1_700_000_200,
            },
            header_valid: true,
            warmed_build_hex: None,
        });
        assert_eq!(
            classify_for_mode(
                &mem_report,
                Some(uuid),
                "env1",
                None,
                None,
                Some(false),
                Some(&want_in_memory),
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            }
        );
        mem_report.driver_caches.push(DriverCacheFile {
            kind: DriverCacheKind::PipelineCache,
            uuid_hex: uuid.to_owned(),
            suffixes: want_in_memory.clone(),
            facts: FileFacts {
                len: 1024,
                modified_unix: 1_700_000_200,
            },
            header_valid: true,
            warmed_build_hex: None,
        });
        assert_eq!(
            classify_for_mode(
                &mem_report,
                Some(uuid),
                "env1",
                None,
                None,
                Some(false),
                Some(&want_in_memory),
            ),
            incomplete(None)
        );

        let mut pbin_report = base_report(dir);
        let pbin_suffixes = strs(&["descbuf", "pbin"]);
        pbin_report.driver_caches.push(DriverCacheFile {
            kind: DriverCacheKind::PipelineCache,
            uuid_hex: uuid.to_owned(),
            suffixes: pbin_suffixes.clone(),
            facts: FileFacts {
                len: 1024,
                modified_unix: 1_700_000_200,
            },
            header_valid: true,
            warmed_build_hex: None,
        });
        assert_eq!(
            classify_for_mode(
                &pbin_report,
                Some(uuid),
                "env1",
                None,
                None,
                Some(false),
                Some(&pbin_suffixes),
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            }
        );

        assert_eq!(
            parse_driver_cache_name(&format!("vk-pipeline-cache-{uuid}--drv.bin")),
            None
        );
    }

    #[test]
    fn warmed_names_validation_in_probe_and_drv_mode() {
        let uuid_bytes = [0xcc; 16];
        let uuid_hex = hex_lower(&uuid_bytes);
        let want_drv = strs(&["maint8", "descbuf", "drv"]);
        let want_mem = strs(&["maint8", "descbuf"]);

        let probe_file = |label: &str, name: &str, bytes: &[u8]| -> CacheReport {
            let tmp = TempDir::new(label);
            let root = tmp.path();
            std::fs::write(root.join(CATALOG_FILE), vec![0u8; 64]).expect("write catalog");
            std::fs::write(root.join(name), bytes).expect("write artifact");
            probe(&CacheProbeInput {
                pipelines_dir: root.to_path_buf(),
                pipelines_from: Provenance::Default,
                gpu_uuid_hex: Some(uuid_hex.clone()),
                env_fingerprint: "env1".to_owned(),
                stamp: None,
                attempt: None,
                shaders_dir: PathBuf::new(),
            check_locks: false,
                engine: None,
                engine_selection_gen: 0,
            })
        };

        let drv_name = format!("vk-warmed-names-{uuid_hex}-maint8-descbuf-drv.txt");
        let build_hex = "0123456789abcdef".repeat(4);
        let fp_hex = "0123456789abcdef0123456789abcdef";
        let fp_upper = "0123456789ABCDEF0123456789abcdef";
        let valid_v2_lf = format!("#build={build_hex}\n#v=2\npipe_1\t{fp_hex}\n");
        let valid_v2_crlf = format!("#build={build_hex}\r\n#v=2\r\npipe_1\t{fp_hex}\r\n");
        let valid_v2_upper_fp = format!("#build={build_hex}\n#v=2\npipe_1\t{fp_upper}\n");
        let valid_v2_mixed =
            format!("#build={build_hex}\n#v=2\nbare_key\nbad_fp\tzz\npipe_1\t{fp_hex}\n");

        for (label, content) in [
            ("warmed-valid-v2-lf", valid_v2_lf.as_bytes()),
            ("warmed-valid-v2-crlf", valid_v2_crlf.as_bytes()),
            ("warmed-valid-v2-upper-fp", valid_v2_upper_fp.as_bytes()),
            ("warmed-valid-v2-mixed", valid_v2_mixed.as_bytes()),
        ] {
            let valid = probe_file(label, &drv_name, content);
            assert_eq!(valid.driver_caches.len(), 1, "{label}");
            assert!(valid.driver_caches[0].header_valid, "{label}");
            assert_eq!(
                valid.driver_caches[0].warmed_build_hex.as_deref(),
                Some(build_hex.as_str()),
                "{label}"
            );
            assert_eq!(
                classify_for_mode(
                    &valid,
                    Some(&uuid_hex),
                    "env1",
                    None,
                    None,
                    Some(false),
                    Some(&want_drv),
                ),
                incomplete(None),
                "{label}"
            );
        }

        let bare_only_valid_build = format!("#build={build_hex}\n#v=2\npipe_1\n");
        let short_build_with_fp = format!("#build=deadbeef\n#v=2\npipe_1\t{fp_hex}\n");
        let upper_build_with_fp = format!(
            "#build={}\n#v=2\npipe_1\t{fp_hex}\n",
            build_hex.to_ascii_uppercase()
        );
        let non_hex_build_with_fp = format!("#build={}\n#v=2\npipe_1\t{fp_hex}\n", "g".repeat(64));
        let padded_build_with_fp = format!("#build= {build_hex}\n#v=2\npipe_1\t{fp_hex}\n");
        let zero_entries_valid_build = format!("#build={build_hex}\n");
        let comments_only_valid_build = format!("#build={build_hex}\n#v=2\n   \n#another\n");
        let bad_fp_non_hex = format!("#build={build_hex}\n#v=2\npipe_1\tnot32hex\n");
        let bad_fp_short = format!("#build={build_hex}\n#v=2\npipe_1\t0123\n");
        let bad_fp_long = format!("#build={build_hex}\n#v=2\npipe_1\t{fp_hex}00\n");
        let bad_fp_32_non_hex =
            format!("#build={build_hex}\n#v=2\npipe_1\t0123456789abcdef0123456789abcdeg\n");
        let bad_fp_extra_col = format!("#build={build_hex}\n#v=2\npipe_1\t{fp_hex}\textra\n");
        let empty_key_with_fp = format!("#build={build_hex}\n#v=2\n\t{fp_hex}\n");
        let space_key_with_fp = format!("#build={build_hex}\n#v=2\n   \t{fp_hex}\n");

        for (label, content) in [
            (
                "warmed-no-build",
                b"pipe_1\t0123456789abcdef0123456789abcdef\n".as_slice(),
            ),
            (
                "warmed-empty-build",
                b"#build=\npipe_1\t0123456789abcdef0123456789abcdef\n".as_slice(),
            ),
            (
                "warmed-space-build",
                b"#build=   \npipe_1\t0123456789abcdef0123456789abcdef\n".as_slice(),
            ),
            (
                "warmed-bare-short-build",
                b"#build=deadbeef\npipe_1\n".as_slice(),
            ),
            ("warmed-bare-valid-build", bare_only_valid_build.as_bytes()),
            ("warmed-short-build-with-fp", short_build_with_fp.as_bytes()),
            ("warmed-upper-build-with-fp", upper_build_with_fp.as_bytes()),
            (
                "warmed-non-hex-build-with-fp",
                non_hex_build_with_fp.as_bytes(),
            ),
            (
                "warmed-padded-build-with-fp",
                padded_build_with_fp.as_bytes(),
            ),
            ("warmed-zero-entries", zero_entries_valid_build.as_bytes()),
            ("warmed-comments-only", comments_only_valid_build.as_bytes()),
            ("warmed-bad-fp-non-hex", bad_fp_non_hex.as_bytes()),
            ("warmed-bad-fp-short", bad_fp_short.as_bytes()),
            ("warmed-bad-fp-long", bad_fp_long.as_bytes()),
            ("warmed-bad-fp-32-non-hex", bad_fp_32_non_hex.as_bytes()),
            ("warmed-bad-fp-extra-col", bad_fp_extra_col.as_bytes()),
            ("warmed-empty-key-with-fp", empty_key_with_fp.as_bytes()),
            ("warmed-space-key-with-fp", space_key_with_fp.as_bytes()),
            ("warmed-empty-file", b"".as_slice()),
        ] {
            let r = probe_file(label, &drv_name, content);
            assert_eq!(r.driver_caches.len(), 1, "{label}");
            assert!(!r.driver_caches[0].header_valid, "{label}");
            assert_eq!(r.driver_caches[0].warmed_build_hex, None, "{label}");
            assert_eq!(
                classify_for_mode(
                    &r,
                    Some(&uuid_hex),
                    "env1",
                    None,
                    None,
                    Some(false),
                    Some(&want_drv),
                ),
                CacheReadiness::NeedsSetup {
                    reason: SetupReason::NeverPrepared,
                },
                "{label}"
            );
            let cat = r.catalog.expect("catalog");
            let test_engine = crate::model::EngineFingerprint::test_fixture(
                "warmed-test",
                crate::model::ShaderReplaceFlavor::Standard,
            );
            let mut r = r;
            r.engine = test_engine.clone();
            let stamp = PrewarmStamp {
                pipeline_cache_uuid_hex: uuid_hex.clone(),
                driver_info: "test".to_owned(),
                env_fingerprint: "env1".to_owned(),
                catalog_len: cat.len,
                catalog_modified_unix: cat.modified_unix,
                finished_unix: cat.modified_unix,
                pipelines_dir: r.pipelines_dir.clone(),
                v3_store_dir: None,
                v3_store_identity: None,
                engine: Some(test_engine),
                shader_gen: None,
                scope: None,
            };
            assert_eq!(
                classify_for_mode(
                    &r,
                    Some(&uuid_hex),
                    "env1",
                    Some(&stamp),
                    None,
                    Some(false),
                    Some(&want_drv),
                ),
                CacheReadiness::NeedsSetup {
                    reason: SetupReason::CacheMissing,
                },
                "{label} (stamped)"
            );
        }

        let wrong_suffix_warmed = probe_file(
            "warmed-wrong-suffix",
            &format!("vk-warmed-names-{uuid_hex}-descbuf-drv.txt"),
            valid_v2_lf.as_bytes(),
        );
        assert!(wrong_suffix_warmed.driver_caches[0].header_valid);
        assert_eq!(
            classify_for_mode(
                &wrong_suffix_warmed,
                Some(&uuid_hex),
                "env1",
                None,
                None,
                Some(false),
                Some(&want_drv),
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            }
        );

        let valid_bin = encode_vk_cache_blob(32, 1, 0x10DE, 0x2684, uuid_bytes, &[7u8; 32]);
        let bare_drv_bin = probe_file(
            "warmed-bare-drv-bin",
            &format!("vk-pipeline-cache-{uuid_hex}-maint8-descbuf-drv.bin"),
            &valid_bin,
        );
        assert!(bare_drv_bin.driver_caches[0].header_valid);
        assert_eq!(
            classify_for_mode(
                &bare_drv_bin,
                Some(&uuid_hex),
                "env1",
                None,
                None,
                Some(false),
                Some(&want_drv),
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            }
        );

        let app_mem_bin = probe_file(
            "app-mem-valid-bin",
            &format!("vk-pipeline-cache-{uuid_hex}-maint8-descbuf.bin"),
            &valid_bin,
        );
        assert!(app_mem_bin.driver_caches[0].header_valid);
        assert_eq!(
            classify_for_mode(
                &app_mem_bin,
                Some(&uuid_hex),
                "env1",
                None,
                None,
                Some(false),
                Some(&want_mem),
            ),
            incomplete(None)
        );

        let app_mem_warmed_only = probe_file(
            "app-mem-warmed-only",
            &format!("vk-warmed-names-{uuid_hex}-maint8-descbuf.txt"),
            valid_v2_lf.as_bytes(),
        );
        assert!(app_mem_warmed_only.driver_caches[0].header_valid);
        assert_eq!(
            classify_for_mode(
                &app_mem_warmed_only,
                Some(&uuid_hex),
                "env1",
                None,
                None,
                Some(false),
                Some(&want_mem),
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            }
        );

        let app_mem_one_byte = probe_file(
            "app-mem-one-byte",
            &format!("vk-pipeline-cache-{uuid_hex}-maint8-descbuf.bin"),
            &[1u8],
        );
        assert!(!app_mem_one_byte.driver_caches[0].header_valid);
        assert_eq!(
            classify_for_mode(
                &app_mem_one_byte,
                Some(&uuid_hex),
                "env1",
                None,
                None,
                Some(false),
                Some(&want_mem),
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            }
        );

        let app_mem_wrong_suffix = probe_file(
            "app-mem-wrong-suffix",
            &format!("vk-pipeline-cache-{uuid_hex}-descbuf.bin"),
            &valid_bin,
        );
        assert!(app_mem_wrong_suffix.driver_caches[0].header_valid);
        assert_eq!(
            classify_for_mode(
                &app_mem_wrong_suffix,
                Some(&uuid_hex),
                "env1",
                None,
                None,
                Some(false),
                Some(&want_mem),
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::NeverPrepared,
            }
        );
    }

    #[test]
    fn split_windows_path_components_validates_and_normalizes() {
        assert_eq!(
            split_windows_path_components(r"C:\Users\alice\AppData\Local\vesuvite\pipelines"),
            Some((
                r"\\?\C:\".to_owned(),
                strs(&["Users", "alice", "AppData", "Local", "vesuvite", "pipelines"]),
            ))
        );
        assert_eq!(
            split_windows_path_components("d:/cache/vesuvite/pipelines/"),
            Some((r"\\?\D:\".to_owned(), strs(&["cache", "vesuvite", "pipelines"])))
        );
        assert_eq!(
            split_windows_path_components(r"\\?\c:\Users\alice\pipelines\"),
            Some((
                r"\\?\C:\".to_owned(),
                strs(&["Users", "alice", "pipelines"])
            ))
        );
        assert_eq!(
            split_windows_path_components(r"C:\"),
            Some((r"\\?\C:\".to_owned(), Vec::new()))
        );
        assert_eq!(
            split_windows_path_components(r"\\?\E:\"),
            Some((r"\\?\E:\".to_owned(), Vec::new()))
        );

        for invalid in [
            "",
            "relative\\path",
            "relative/path",
            "C:",
            r"C:relative\path",
            r"\rooted\no\drive",
            "/rooted/no/drive",
            r"\\server\share\pipelines",
            "//server/share/pipelines",
            r"\\?\UNC\server\share\pipelines",
            r"\\.\C:\pipelines",
            r"\\?\Volume{00000000-0000-0000-0000-000000000000}\pipelines",
            r"C:\Users\..\Windows",
            r"C:\Users\.\alice",
            r"\\?\C:\Users\..\Windows",
            r"\\?\C:\Users\.\alice",
            r"\\?\C:\Users/alice",
            r"\\?\C:\\Users\alice",
            "C:\\Users\\alice\0evil",
            r"C:\Users\alice:stream",
            r"1:\not-a-drive",
        ] {
            assert_eq!(
                split_windows_path_components(invalid),
                None,
                "expected rejection for {invalid:?}"
            );
        }
    }

    #[test]
    fn walk_dir_components_stops_at_ancestor_reparse_point() {
        let mut opened_root = None;
        let mut visited = Vec::new();
        let ok = walk_dir_components(
            r"C:\Users\alice\cache\pipelines",
            |root| {
                opened_root = Some(root.to_owned());
                Ok(Some(vec![root.to_owned()]))
            },
            |parent, comp| {
                visited.push((parent.last().cloned().unwrap_or_default(), comp.to_owned()));
                let mut next = parent.clone();
                next.push(comp.to_owned());
                Ok(Some(next))
            },
        )
        .expect("walk ok");
        assert_eq!(opened_root.as_deref(), Some(r"\\?\C:\"));
        assert_eq!(
            visited,
            vec![
                (r"\\?\C:\".to_owned(), "Users".to_owned()),
                ("Users".to_owned(), "alice".to_owned()),
                ("alice".to_owned(), "cache".to_owned()),
                ("cache".to_owned(), "pipelines".to_owned()),
            ]
        );
        assert_eq!(
            ok,
            Some(strs(&[r"\\?\C:\", "Users", "alice", "cache", "pipelines"]))
        );

        let mut visited_before_junction = Vec::new();
        let blocked = walk_dir_components(
            r"C:\Users\alice\cache\pipelines",
            |root| Ok(Some(root.to_owned())),
            |_parent, comp| {
                visited_before_junction.push(comp.to_owned());
                if comp == "cache" {
                    return Ok(None);
                }
                Ok(Some(comp.to_owned()))
            },
        )
        .expect("junction returns Ok(None)");
        assert_eq!(blocked, None);
        assert_eq!(visited_before_junction, strs(&["Users", "alice", "cache"]));

        let mut root_called = false;
        let rejected = walk_dir_components(
            r"C:\Users\..\Windows",
            |_| {
                root_called = true;
                Ok(Some(()))
            },
            |_, _| Ok(Some(())),
        )
        .expect("invalid path rejected");
        assert_eq!(rejected, None);
        assert!(!root_called);
    }

    #[test]
    fn stamp_bound_to_v3_store_dir_rejects_sibling_store_when_target_missing_or_empty() {
        let dir = Path::new("/cache/pipelines");
        let mut r = base_report(dir);
        let mut sibling = make_store_report(true, 100, 1_700_000_200);
        sibling.dir_name = "aaaa1111bbbb2222".to_owned();
        sibling.path = dir.join("pipeline-binaries/aaaa1111bbbb2222");
        let mut target = make_store_report(true, 0, 1_700_000_210);
        target.dir_name = "cccc3333dddd4444".to_owned();
        target.path = dir.join("pipeline-binaries/cccc3333dddd4444");
        r.stores = vec![sibling, target.clone()];
        r.active_store = Some(0);

        let mut stamp = make_stamp(dir, "0123456789abcdef0123456789abcdef", "env1");
        stamp.v3_store_dir = Some(target.path.clone());
        assert_eq!(
            classify_for_mode(
                &r,
                Some("0123456789abcdef0123456789abcdef"),
                "env1",
                Some(&stamp),
                None,
                Some(true),
                None,
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::CacheMissing,
            }
        );

        r.stores.pop();
        assert_eq!(
            classify_for_mode(
                &r,
                Some("0123456789abcdef0123456789abcdef"),
                "env1",
                Some(&stamp),
                None,
                Some(true),
                None,
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::CacheMissing,
            }
        );
    }

    #[test]
    fn replaced_v3_store_with_new_created_unix_invalidates_old_stamp() {
        let dir = Path::new("/cache/pipelines");
        let mut r = base_report(dir);
        let mut store = make_store_report(true, 10, 1_700_000_200);
        store.header.as_mut().unwrap().created_unix = 1_700_000_050;
        let store_path = store.path.clone();
        r.stores = vec![store];
        r.active_store = Some(0);

        let mut stamp = make_stamp(dir, "0123456789abcdef0123456789abcdef", "env1");
        stamp.v3_store_dir = Some(store_path);
        stamp.v3_store_identity = Some(crate::model::StoreIdentity {
            created_unix: 1_700_000_050,
            file_id: Some((7, 1001)),
        });
        r.stores[0].file_id = Some((7, 1001));
        assert_eq!(
            classify_for_mode(
                &r,
                Some("0123456789abcdef0123456789abcdef"),
                "env1",
                Some(&stamp),
                None,
                Some(true),
                None,
            ),
            CacheReadiness::Ready
        );

        r.stores[0].file_id = Some((7, 2002));
        assert_eq!(
            classify_for_mode(
                &r,
                Some("0123456789abcdef0123456789abcdef"),
                "env1",
                Some(&stamp),
                None,
                Some(true),
                None,
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::CacheMissing,
            }
        );

        r.stores[0].file_id = Some((7, 1001));
        r.stores[0].header.as_mut().unwrap().created_unix = 1_700_000_999;
        assert_eq!(
            classify_for_mode(
                &r,
                Some("0123456789abcdef0123456789abcdef"),
                "env1",
                Some(&stamp),
                None,
                Some(true),
                None,
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::CacheMissing,
            }
        );
    }

    #[test]
    fn read_store_identity_distinguishes_same_second_replaced_store() {
        let root = TempDir::new("same-sec-store-id");
        let fp = [0xABu8; 32];
        let dir_name = "abababababababab";
        let store_dir = root.path().join(STORES_DIR).join(dir_name);
        std::fs::create_dir_all(&store_dir).unwrap();
        let hdr = encode_header(fp, 1_700_000_555);
        std::fs::write(store_dir.join(IDX_FILE), hdr).unwrap();
        std::fs::write(store_dir.join(DAT_FILE), hdr).unwrap();

        let id1 = read_store_identity(&store_dir).expect("id1");
        assert_eq!(id1.created_unix, 1_700_000_555);
        assert!(id1.file_id.is_some());

        let old_dir = root
            .path()
            .join(STORES_DIR)
            .join(format!("{dir_name}.1700000555.old"));
        std::fs::rename(&store_dir, &old_dir).unwrap();
        std::fs::create_dir_all(&store_dir).unwrap();
        std::fs::write(store_dir.join(IDX_FILE), hdr).unwrap();
        std::fs::write(store_dir.join(DAT_FILE), hdr).unwrap();

        let id2 = read_store_identity(&store_dir).expect("id2");
        assert_eq!(id2.created_unix, 1_700_000_555);
        assert_ne!(id1.file_id, id2.file_id);
    }

    fn set_file_mtime_secs(path: &Path, secs: u64) {
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .expect("open for mtime")
            .set_modified(UNIX_EPOCH + std::time::Duration::from_secs(secs))
            .expect("set mtime");
    }

    fn warmed_names_text(build_hex: &str) -> String {
        format!("#build={build_hex}\n#v=2\npipe_1\t0123456789abcdef0123456789abcdef\n")
    }

    fn write_valid_v3_store(pipelines_dir: &Path) -> PathBuf {
        let fp = [0x12u8; 32];
        let store_dir = pipelines_dir.join(STORES_DIR).join("1212121212121212");
        write_store(&store_dir, fp, &[(1, 1, [0x34u8; 32], 64, 32)], 128);
        store_dir
    }

    #[test]
    fn catalog_and_drawn_growth_keep_ready_while_missing_or_zero_byte_returns_no_catalog() {
        let root = TempDir::new("catalog-drawn-zero");
        let pipelines_dir = root.path().join("pipelines");
        std::fs::create_dir_all(&pipelines_dir).unwrap();
        let store_dir = write_valid_v3_store(&pipelines_dir);
        let catalog_path = pipelines_dir.join(CATALOG_FILE);
        std::fs::write(&catalog_path, vec![1u8; 128]).unwrap();
        set_file_mtime_secs(&catalog_path, 1_700_000_100);

        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let exe = root.path().join("vesuvite.exe");
        std::fs::write(&exe, b"bin shader-replace-spv tail").unwrap();
        let eng_probe = crate::model::EngineProbe {
            vesuvite_exe: Some(exe),
            shader_replace: crate::model::ShaderReplaceSource::Off,
            seed: None,
        };
        let eng_fp = crate::engine_fp::fingerprint(&eng_probe, &crate::engine_fp::FileHashMemo::new());
        let mut stamp = make_stamp(&pipelines_dir, uuid, "env1");
        stamp.catalog_len = 128;
        stamp.catalog_modified_unix = 1_700_000_100;
        stamp.v3_store_dir = Some(store_dir.clone());
        stamp.v3_store_identity = read_store_identity(&store_dir);
        stamp.engine = Some(eng_fp);

        let run_probe = |st: &PrewarmStamp| {
            let report = probe(&CacheProbeInput {
                pipelines_dir: pipelines_dir.clone(),
                shaders_dir: root.path().join("shaders"),
                pipelines_from: Provenance::Default,
                gpu_uuid_hex: Some(uuid.to_owned()),
                env_fingerprint: "env1".to_owned(),
                stamp: Some(st.clone()),
                attempt: None,
                check_locks: false,
                engine: Some(eng_probe.clone()),
                engine_selection_gen: 0,
            });
            classify_for_mode(
                &report,
                Some(uuid),
                "env1",
                Some(st),
                None,
                Some(true),
                None,
            )
        };

        assert_eq!(run_probe(&stamp), CacheReadiness::Ready);

        std::fs::write(&catalog_path, vec![2u8; 512]).unwrap();
        set_file_mtime_secs(&catalog_path, 1_700_000_250);
        assert_eq!(run_probe(&stamp), CacheReadiness::Ready);

        let drawn_path = pipelines_dir.join("drawn-pipelines.txt");
        std::fs::write(&drawn_path, "pipe_a\n").unwrap();
        assert_eq!(run_probe(&stamp), CacheReadiness::Ready);
        std::fs::write(&drawn_path, "pipe_a\npipe_b\npipe_c\n").unwrap();
        assert_eq!(run_probe(&stamp), CacheReadiness::Ready);

        std::fs::write(&catalog_path, []).unwrap();
        assert_eq!(run_probe(&stamp), CacheReadiness::NoCatalog);

        std::fs::remove_file(&catalog_path).unwrap();
        assert_eq!(run_probe(&stamp), CacheReadiness::NoCatalog);

        let mut zero_report = base_report(&pipelines_dir);
        zero_report.stores.push(make_store_report(true, 10, 1_700_000_200));
        zero_report.active_store = Some(0);
        zero_report.catalog = Some(FileFacts {
            len: 0,
            modified_unix: 1_700_000_100,
        });
        assert_eq!(
            classify(&zero_report, Some(uuid), "env1", Some(&stamp), None),
            CacheReadiness::NoCatalog
        );
    }

    #[test]
    fn same_flavor_rebuild_triggers_engine_updated_while_unchanged_v1_migration_stays_ready() {
        let root = TempDir::new("engine-compat-classify");
        let pipelines_dir = root.path().join("pipelines");
        let sr_dir = root.path().join("shader-replace-spv");
        std::fs::create_dir_all(&sr_dir).unwrap();
        std::fs::write(sr_dir.join("a.spv"), b"spv-v1").unwrap();

        let std_a = root.path().join("vesuvite-std-a.exe");
        let std_b = root.path().join("vesuvite-std-b.exe");
        let diag_c = root.path().join("vesuvite-diag-c.exe");
        let diag_d = root.path().join("vesuvite-diag-d.exe");
        std::fs::write(&std_a, b"build-a shader-replace-spv end").unwrap();
        std::fs::write(&std_b, b"build-b-rebuilt shader-replace-spv end").unwrap();
        std::fs::write(&diag_c, b"build-c shader-replace-spv-diag end").unwrap();
        std::fs::write(&diag_d, b"build-d-rebuilt shader-replace-spv-diag end").unwrap();

        let fp_of = |exe: &Path| {
            crate::engine_fp::fingerprint(
                &crate::model::EngineProbe {
                    vesuvite_exe: Some(exe.to_path_buf()),
                    shader_replace: crate::model::ShaderReplaceSource::Named(sr_dir.clone()),
                    seed: None,
                },
                &crate::engine_fp::FileHashMemo::new(),
            )
        };

        let fp_std_a = fp_of(&std_a);
        let fp_std_b = fp_of(&std_b);
        let fp_diag_c = fp_of(&diag_c);
        let fp_diag_d = fp_of(&diag_d);
        assert!(!fp_std_a.same_executable(&fp_std_b));
        assert!(!fp_std_a.same_cache_compat(&fp_std_b));
        assert!(fp_std_a.binary_changed_from(&fp_std_b));

        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let mut report = base_report(&pipelines_dir);
        report.stores.push(make_store_report(true, 10, 1_700_000_200));
        report.active_store = Some(0);

        let mut stamp = make_stamp(&pipelines_dir, uuid, "env1");
        stamp.engine = Some(fp_std_a.clone());

        report.engine = fp_std_b.clone();
        assert_eq!(
            classify_for_mode(&report, Some(uuid), "env1", Some(&stamp), None, Some(true), None),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EngineUpdated,
            }
        );

        let mut v1_fp = fp_std_a.clone();
        let mut h = blake3::Hasher::new();
        h.update(b"vesuvite-engine-v1\0");
        h.update(v1_fp.vesuvite.as_ref().unwrap().blake3_hex.as_bytes());
        h.update(b"\0");
        h.update(v1_fp.shader_replace.source.as_bytes());
        h.update(b"\0");
        h.update(v1_fp.shader_replace.content_hex.as_bytes());
        v1_fp.digest = h.finalize().to_hex().to_string();
        assert_ne!(v1_fp.digest, fp_std_a.digest);

        let mut v1_stamp = stamp.clone();
        v1_stamp.engine = Some(v1_fp);
        report.engine = fp_std_a.clone();
        assert_eq!(
            classify_for_mode(
                &report,
                Some(uuid),
                "env1",
                Some(&v1_stamp),
                None,
                Some(true),
                None,
            ),
            CacheReadiness::Ready
        );

        report.engine = fp_std_b.clone();
        assert_eq!(
            classify_for_mode(
                &report,
                Some(uuid),
                "env1",
                Some(&v1_stamp),
                None,
                Some(true),
                None,
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EngineUpdated,
            }
        );

        report.engine = fp_diag_c.clone();
        assert_eq!(
            classify_for_mode(&report, Some(uuid), "env1", Some(&stamp), None, Some(true), None),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EngineUpdated,
            }
        );

        let mut diag_stamp = stamp.clone();
        diag_stamp.engine = Some(fp_diag_c);
        report.engine = fp_diag_d;
        assert_eq!(
            classify_for_mode(
                &report,
                Some(uuid),
                "env1",
                Some(&diag_stamp),
                None,
                Some(true),
                None,
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EngineUpdated,
            }
        );

        std::fs::write(sr_dir.join("a.spv"), b"spv-v2").unwrap();
        report.engine = fp_of(&std_a);
        assert_eq!(
            classify_for_mode(&report, Some(uuid), "env1", Some(&stamp), None, Some(true), None),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EngineUpdated,
            }
        );
    }

    #[test]
    fn journal_probing_is_diagnostic_only_and_never_invalidates_ready() {
        let root = TempDir::new("journal-diagnostic");
        let pipelines_dir = root.path().join("pipelines");
        let shaders_dir = root.path().join("shaders");
        let journal_dir = shaders_dir.join(JOURNAL_DIR);
        std::fs::create_dir_all(&pipelines_dir).unwrap();
        std::fs::create_dir_all(&journal_dir).unwrap();
        let store_dir = write_valid_v3_store(&pipelines_dir);
        std::fs::write(pipelines_dir.join(CATALOG_FILE), vec![1u8; 64]).unwrap();

        let gen_a = "11111111111111111111111111111111";
        let gen_b = "22222222222222222222222222222222";
        let gen_c = "33333333333333333333333333333333";
        let key_a = journal_dir.join(format!("{gen_a}.keys"));
        let key_b = journal_dir.join(format!("{gen_b}.keys"));
        std::fs::write(&key_a, b"k1").unwrap();
        set_file_mtime_secs(&key_a, 1_700_000_100);
        std::fs::write(&key_b, b"k2").unwrap();
        set_file_mtime_secs(&key_b, 1_700_000_100);
        std::fs::write(journal_dir.join(format!("{gen_a}.done")), b"").unwrap();
        std::fs::write(journal_dir.join("short.keys"), b"bad").unwrap();
        std::fs::write(
            journal_dir.join("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA.keys"),
            b"upper",
        )
        .unwrap();
        std::fs::create_dir_all(journal_dir.join(format!("{gen_c}.keys"))).unwrap();

        #[cfg(unix)]
        {
            let target = root.path().join("outside.keys");
            std::fs::write(&target, b"sym").unwrap();
            std::os::unix::fs::symlink(
                &target,
                journal_dir.join("44444444444444444444444444444444.keys"),
            )
            .unwrap();
        }

        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let exe = root.path().join("vesuvite.exe");
        std::fs::write(&exe, b"bin shader-replace-spv tail").unwrap();
        let eng_probe = crate::model::EngineProbe {
            vesuvite_exe: Some(exe),
            shader_replace: crate::model::ShaderReplaceSource::Off,
            seed: None,
        };
        let eng_fp = crate::engine_fp::fingerprint(&eng_probe, &crate::engine_fp::FileHashMemo::new());
        let mut stamp = make_stamp(&pipelines_dir, uuid, "env1");
        stamp.v3_store_dir = Some(store_dir.clone());
        stamp.v3_store_identity = read_store_identity(&store_dir);
        stamp.engine = Some(eng_fp);
        stamp.shader_gen = Some(ShaderGeneration {
            journal_gen: Some(gen_a.to_owned()),
            warmed_build_hex: None,
        });

        let do_probe = || {
            probe(&CacheProbeInput {
                pipelines_dir: pipelines_dir.clone(),
                shaders_dir: shaders_dir.clone(),
                pipelines_from: Provenance::Default,
                gpu_uuid_hex: Some(uuid.to_owned()),
                env_fingerprint: "env1".to_owned(),
                stamp: Some(stamp.clone()),
                attempt: None,
                check_locks: false,
                engine: Some(eng_probe.clone()),
                engine_selection_gen: 0,
            })
        };

        let first = do_probe();
        assert_eq!(first.journal.newest_gen.as_deref(), Some(gen_b));
        assert_eq!(
            first.journal.present_gens,
            vec![gen_a.to_owned(), gen_b.to_owned()]
        );
        assert_eq!(
            classify_for_mode(&first, Some(uuid), "env1", Some(&stamp), None, Some(true), None),
            CacheReadiness::Ready
        );

        let key_d = journal_dir.join("55555555555555555555555555555555.keys");
        std::fs::write(&key_d, b"k3").unwrap();
        set_file_mtime_secs(&key_d, 1_700_000_200);
        let added = do_probe();
        assert_eq!(
            added.journal.newest_gen.as_deref(),
            Some("55555555555555555555555555555555")
        );
        assert_eq!(
            classify_for_mode(&added, Some(uuid), "env1", Some(&stamp), None, Some(true), None),
            CacheReadiness::Ready
        );

        std::fs::remove_file(&key_a).unwrap();
        let evicted = do_probe();
        assert!(!evicted.journal.present_gens.iter().any(|g| g == gen_a));
        assert_eq!(
            classify_for_mode(&evicted, Some(uuid), "env1", Some(&stamp), None, Some(true), None),
            CacheReadiness::Ready
        );

        #[cfg(unix)]
        {
            let sym_shaders = root.path().join("sym-shaders");
            std::fs::create_dir_all(&sym_shaders).unwrap();
            std::os::unix::fs::symlink(&journal_dir, sym_shaders.join(JOURNAL_DIR)).unwrap();
            assert_eq!(probe_journal(&sym_shaders), JournalSnapshot::default());
        }
    }

    #[test]
    fn v3_mode_ignores_same_uuid_drv_warmed_names_file() {
        let root = TempDir::new("v3-ignores-drv-warmed");
        let pipelines_dir = root.path().join("pipelines");
        std::fs::create_dir_all(&pipelines_dir).unwrap();
        let store_dir = write_valid_v3_store(&pipelines_dir);
        std::fs::write(pipelines_dir.join(CATALOG_FILE), vec![1u8; 64]).unwrap();

        let uuid = "cccccccccccccccccccccccccccccccc";
        let build_a = "1111111111111111".repeat(4);
        let build_b = "2222222222222222".repeat(4);
        std::fs::write(
            pipelines_dir.join(format!("vk-warmed-names-{uuid}-descbuf-drv.txt")),
            warmed_names_text(&build_b),
        )
        .unwrap();

        let mut report = probe(&CacheProbeInput {
            pipelines_dir: pipelines_dir.clone(),
            shaders_dir: root.path().join("shaders"),
            pipelines_from: Provenance::Default,
            gpu_uuid_hex: Some(uuid.to_owned()),
            env_fingerprint: "env1".to_owned(),
            stamp: None,
            attempt: None,
            check_locks: false,
            engine: None,
            engine_selection_gen: 0,
        });
        let eng = crate::model::EngineFingerprint::test_fixture(
            "v3-mode",
            crate::model::ShaderReplaceFlavor::Standard,
        );
        report.engine = eng.clone();
        assert_eq!(report.driver_caches.len(), 1);
        assert_eq!(
            report.driver_caches[0].warmed_build_hex.as_deref(),
            Some(build_b.as_str())
        );
        assert_eq!(observed_warmed_build_hex(&report, Some(uuid), None), None);

        let mut stamp = make_stamp(&pipelines_dir, uuid, "env1");
        stamp.v3_store_dir = Some(store_dir.clone());
        stamp.v3_store_identity = read_store_identity(&store_dir);
        stamp.engine = Some(eng);
        stamp.shader_gen = Some(ShaderGeneration {
            journal_gen: None,
            warmed_build_hex: Some(build_a),
        });
        assert_eq!(
            classify_for_mode(&report, Some(uuid), "env1", Some(&stamp), None, Some(true), None),
            CacheReadiness::Ready
        );
    }

    #[test]
    fn observed_warmed_build_hex_ignores_wrong_suffix_pbin_and_wrong_uuid() {
        let root = TempDir::new("warmed-wrong-suffix-uuid");
        let pipelines_dir = root.path().join("pipelines");
        std::fs::create_dir_all(&pipelines_dir).unwrap();
        std::fs::write(pipelines_dir.join(CATALOG_FILE), vec![1u8; 64]).unwrap();

        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let other_uuid = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let want_drv = strs(&["maint8", "descbuf", "drv"]);
        let build_pbin = "1111111111111111".repeat(4);
        let build_wrong_sfx = "2222222222222222".repeat(4);
        let build_wrong_uuid = "3333333333333333".repeat(4);
        let build_right = "4444444444444444".repeat(4);

        let pbin_path = pipelines_dir.join(format!("vk-warmed-names-{uuid}-descbuf-pbin.txt"));
        let wrong_sfx_path = pipelines_dir.join(format!("vk-warmed-names-{uuid}-descbuf-drv.txt"));
        let wrong_uuid_path =
            pipelines_dir.join(format!("vk-warmed-names-{other_uuid}-maint8-descbuf-drv.txt"));
        std::fs::write(&pbin_path, warmed_names_text(&build_pbin)).unwrap();
        std::fs::write(&wrong_sfx_path, warmed_names_text(&build_wrong_sfx)).unwrap();
        std::fs::write(&wrong_uuid_path, warmed_names_text(&build_wrong_uuid)).unwrap();
        set_file_mtime_secs(&pbin_path, 1_700_000_500);
        set_file_mtime_secs(&wrong_sfx_path, 1_700_000_500);
        set_file_mtime_secs(&wrong_uuid_path, 1_700_000_500);

        let probe_now = || {
            probe(&CacheProbeInput {
                pipelines_dir: pipelines_dir.clone(),
                shaders_dir: root.path().join("shaders"),
                pipelines_from: Provenance::Default,
                gpu_uuid_hex: Some(uuid.to_owned()),
                env_fingerprint: "env1".to_owned(),
                stamp: None,
                attempt: None,
                check_locks: false,
                engine: None,
                engine_selection_gen: 0,
            })
        };

        let only_wrong = probe_now();
        assert_eq!(
            observed_warmed_build_hex(&only_wrong, Some(uuid), Some(&want_drv)),
            None
        );

        let right_path =
            pipelines_dir.join(format!("vk-warmed-names-{uuid}-maint8-descbuf-drv.txt"));
        std::fs::write(&right_path, warmed_names_text(&build_right)).unwrap();
        set_file_mtime_secs(&right_path, 1_700_000_100);
        let with_right = probe_now();
        assert_eq!(
            observed_warmed_build_hex(&with_right, Some(uuid), Some(&want_drv)),
            Some(build_right.as_str())
        );
        assert_eq!(
            observed_warmed_build_hex(&with_right, Some(uuid), None),
            None
        );
    }

    #[test]
    fn driver_mode_warmed_build_hex_change_triggers_engine_updated() {
        let root = TempDir::new("drv-warmed-drift");
        let pipelines_dir = root.path().join("pipelines");
        std::fs::create_dir_all(&pipelines_dir).unwrap();
        std::fs::write(pipelines_dir.join(CATALOG_FILE), vec![1u8; 64]).unwrap();

        let uuid = "dddddddddddddddddddddddddddddddd";
        let want_drv = strs(&["maint8", "descbuf", "drv"]);
        let build_a = "aaaaaaaaaaaaaaaa".repeat(4);
        let build_b = "bbbbbbbbbbbbbbbb".repeat(4);
        let warmed_path =
            pipelines_dir.join(format!("vk-warmed-names-{uuid}-maint8-descbuf-drv.txt"));
        std::fs::write(&warmed_path, warmed_names_text(&build_a)).unwrap();

        let eng = crate::model::EngineFingerprint::test_fixture(
            "drv-mode",
            crate::model::ShaderReplaceFlavor::Standard,
        );
        let probe_with_eng = || {
            let mut r = probe(&CacheProbeInput {
                pipelines_dir: pipelines_dir.clone(),
                shaders_dir: root.path().join("shaders"),
                pipelines_from: Provenance::Default,
                gpu_uuid_hex: Some(uuid.to_owned()),
                env_fingerprint: "env1".to_owned(),
                stamp: None,
                attempt: None,
                check_locks: false,
                engine: None,
                engine_selection_gen: 0,
            });
            r.engine = eng.clone();
            r
        };

        let report_a = probe_with_eng();
        let captured = capture_shader_generation(&report_a, Some(uuid), Some(&want_drv));
        assert_eq!(
            captured,
            Some(ShaderGeneration {
                journal_gen: None,
                warmed_build_hex: Some(build_a.clone()),
            })
        );
        let mut stamp = make_stamp(&pipelines_dir, uuid, "env1");
        stamp.engine = Some(eng.clone());
        stamp.shader_gen = captured;

        assert_eq!(
            classify_for_mode(
                &report_a,
                Some(uuid),
                "env1",
                Some(&stamp),
                None,
                Some(false),
                Some(&want_drv),
            ),
            CacheReadiness::Ready
        );

        std::fs::write(&warmed_path, warmed_names_text(&build_b)).unwrap();
        let report_b = probe_with_eng();
        assert_eq!(
            observed_warmed_build_hex(&report_b, Some(uuid), Some(&want_drv)),
            Some(build_b.as_str())
        );
        assert!(shader_gen_drifted(stamp.shader_gen.as_ref(), Some(&build_b)));
        assert_eq!(
            classify_for_mode(
                &report_b,
                Some(uuid),
                "env1",
                Some(&stamp),
                None,
                Some(false),
                Some(&want_drv),
            ),
            CacheReadiness::NeedsSetup {
                reason: SetupReason::EngineUpdated,
            }
        );
    }

    #[test]
    fn capture_shader_generation_conflicting_journal_and_warmed_reclassifies_ready() {
        let root = TempDir::new("capture-conflicting-gen");
        let pipelines_dir = root.path().join("pipelines");
        let shaders_dir = root.path().join("shaders");
        let journal_dir = shaders_dir.join(JOURNAL_DIR);
        std::fs::create_dir_all(&pipelines_dir).unwrap();
        std::fs::create_dir_all(&journal_dir).unwrap();
        std::fs::write(pipelines_dir.join(CATALOG_FILE), vec![1u8; 64]).unwrap();

        let uuid = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
        let want_drv = strs(&["maint8", "descbuf", "drv"]);
        let build_a = "aaaaaaaaaaaaaaaa".repeat(4);
        let gen_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

        let empty_report = base_report(&pipelines_dir);
        assert_eq!(
            capture_shader_generation(&empty_report, Some(uuid), Some(&want_drv)),
            None
        );

        std::fs::write(
            pipelines_dir.join(format!("vk-warmed-names-{uuid}-maint8-descbuf-drv.txt")),
            warmed_names_text(&build_a),
        )
        .unwrap();
        std::fs::write(journal_dir.join(format!("{gen_b}.keys")), b"keys").unwrap();

        let eng = crate::model::EngineFingerprint::test_fixture(
            "conflict-capture",
            crate::model::ShaderReplaceFlavor::Standard,
        );
        let mut report = probe(&CacheProbeInput {
            pipelines_dir: pipelines_dir.clone(),
            shaders_dir,
            pipelines_from: Provenance::Default,
            gpu_uuid_hex: Some(uuid.to_owned()),
            env_fingerprint: "env1".to_owned(),
            stamp: None,
            attempt: None,
            check_locks: false,
            engine: None,
            engine_selection_gen: 0,
        });
        report.engine = eng.clone();

        let captured = capture_shader_generation(&report, Some(uuid), Some(&want_drv));
        assert_eq!(
            captured,
            Some(ShaderGeneration {
                journal_gen: Some(gen_b.to_owned()),
                warmed_build_hex: Some(build_a.clone()),
            })
        );

        let mut stamp = make_stamp(&pipelines_dir, uuid, "env1");
        stamp.engine = Some(eng);
        stamp.shader_gen = captured;
        assert_eq!(
            classify_for_mode(
                &report,
                Some(uuid),
                "env1",
                Some(&stamp),
                None,
                Some(false),
                Some(&want_drv),
            ),
            CacheReadiness::Ready
        );
    }

    #[test]
    fn legacy_stamp_without_shader_gen_never_false_nags() {
        let root = TempDir::new("legacy-shader-gen-none");
        let pipelines_dir = root.path().join("pipelines");
        std::fs::create_dir_all(&pipelines_dir).unwrap();
        std::fs::write(pipelines_dir.join(CATALOG_FILE), vec![1u8; 64]).unwrap();

        let uuid = "ffffffffffffffffffffffffffffffff";
        let want_drv = strs(&["maint8", "descbuf", "drv"]);
        let build_a = "1234567890abcdef".repeat(4);
        std::fs::write(
            pipelines_dir.join(format!("vk-warmed-names-{uuid}-maint8-descbuf-drv.txt")),
            warmed_names_text(&build_a),
        )
        .unwrap();

        let eng = crate::model::EngineFingerprint::test_fixture(
            "legacy-none",
            crate::model::ShaderReplaceFlavor::Standard,
        );
        let mut report = probe(&CacheProbeInput {
            pipelines_dir: pipelines_dir.clone(),
            shaders_dir: root.path().join("shaders"),
            pipelines_from: Provenance::Default,
            gpu_uuid_hex: Some(uuid.to_owned()),
            env_fingerprint: "env1".to_owned(),
            stamp: None,
            attempt: None,
            check_locks: false,
            engine: None,
            engine_selection_gen: 0,
        });
        report.engine = eng.clone();

        assert!(!shader_gen_drifted(None, Some(&build_a)));
        let mut stamp = make_stamp(&pipelines_dir, uuid, "env1");
        stamp.engine = Some(eng);
        stamp.shader_gen = None;
        assert_eq!(
            classify_for_mode(
                &report,
                Some(uuid),
                "env1",
                Some(&stamp),
                None,
                Some(false),
                Some(&want_drv),
            ),
            CacheReadiness::Ready
        );
    }

    #[test]
    fn shader_compiler_switches_invalidate_env_fingerprint_to_env_changed() {
        let dir = Path::new("/tmp/pipelines");
        let uuid = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let base_env = EnvProfile::default();
        let base_fp = base_env.fingerprint();

        let mut report = base_report(dir);
        report.stores.push(make_store_report(true, 10, 1_700_000_200));
        report.active_store = Some(0);
        let stamp = make_stamp(dir, uuid, &base_fp);
        assert_eq!(
            classify_for_mode(&report, Some(uuid), &base_fp, Some(&stamp), None, Some(true), None),
            CacheReadiness::Ready
        );

        for switch in [
            "VSV_LOOP_REPORT",
            "VSV_SHADER_LOOP_LIMIT",
        ] {
            let mut env = base_env.clone();
            env.set(switch, "1", Provenance::Env);
            let fp = env.fingerprint();
            assert_ne!(fp, base_fp, "{switch}");
            assert_eq!(
                classify_for_mode(&report, Some(uuid), &fp, Some(&stamp), None, Some(true), None),
                CacheReadiness::NeedsSetup {
                    reason: SetupReason::EnvChanged,
                },
                "{switch}"
            );
        }
    }
}
