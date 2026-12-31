//! Our own compiled shaders in place of the translator's output, chosen by
//! the title program's hash (the binding contract: `shaders/replace/README.md`).
//!
//! The folder ([`folder`]) is `VSV_SHADER_REPLACE=<folder>` when that is
//! set, else the first that exists of `shader-replace-spv` in the executable's
//! folder (a distribution's layout), then the build tree's
//! `target\shader-replace-spv`, where the build compiles the replacements
//! ([`candidates`] lists them).
//! `vesuvite run` and `translate` stop at their start, with the folders
//! they looked for, when none is found or it cannot be read ([`open`]):
//! the programs the layer runs are those with their replacements.
//!
//! The folder holds `<hash>.<stage>.dxil`: the 16 hex digits the layer
//! prints for a program, and `vertex`, `pixel`, `compute` or `mesh`. Only
//! the code is replaced: the translation still runs (or comes from the
//! shader cache, which therefore never holds a replacement) and its
//! [`HostShader`] is kept, its `dxil` swapped for the file's bytes. So a
//! replacement binds a subset of what the translation binds; that is
//! checked against the container's `PSV0` at the program's first use.
//!
//! The folder is read once per process, at [`open`]; every file is checked
//! then and a file that is not a usable container is refused with one
//! line. A refused file, or a replacement whose bindings the host does not
//! declare, leaves the translation in place.
//!
//! Beside a container, `<hash>.<stage>.views` declares the structure views
//! the replacement traces with ray queries ([`View`]): what the translation
//! of a program in `sites::TABLE` declares when its walk is substituted, for
//! a program whose walk is not. [`apply`] adds them to the translation's
//! interface. A view declared with `positions` also has its top level's
//! instance array and the pool of the triangles' positions (`crate::rt`) and
//! the counters (`u252`) bound, for the replacement's position reads. A
//! `heap` line says the replacement also traces structures it picks from the
//! view heap by index, which the layer shows in their slots (`crate::rt`
//! "heap slots").
//!
//! A replacement is bound with the console's user-data words of the
//! translation and the host words its `<hash>.<stage>.interface`
//! ([`Interface`]) pins, never the translation's host words
//! ([`bind_user_data`]). A program that does not translate has no interface
//! to take: its file says `standalone`, and the interface is made from the
//! console's layout and that file ([`standalone`]).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use vesuvite_shader::emit::sites::{RTAS_VIEWS, SLOT_RT_COUNTS, SLOT_RTAS, USER_RTAS, is_rtas_slot};
use vesuvite_shader::emit::{HostShader, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, StaticSampler, UserData};
use vesuvite_shader::{HwStage, NativeProgram, ResourceType, RootType, ShaderKind};

#[cfg(not(feature = "diagnostics"))]
const FOLDER_NAME: &str = "shader-replace-spv";
#[cfg(feature = "diagnostics")]
const FOLDER_NAME: &str = "shader-replace-spv-diag";

const SHADER_EXT: &str = ".spv";

const SPIRV_MAGIC: u32 = 0x0723_0203;

/// The stages a replacement can be for, as the layer names them.
const STAGES: [(&str, ShaderKind); 4] = [
    ("vertex", ShaderKind::Vertex),
    ("pixel", ShaderKind::Pixel),
    ("compute", ShaderKind::Compute),
    ("mesh", ShaderKind::Mesh),
];

/// The layer's name of a translated program's stage.
pub fn stage_name(stage: HwStage) -> Option<&'static str> {
    match stage {
        HwStage::Vs => Some("vertex"),
        HwStage::Ps => Some("pixel"),
        HwStage::Cs => Some("compute"),
        HwStage::Ms => Some("mesh"),
        _ => None,
    }
}

/// A structure view a replacement declares: the host top level bound at
/// `t<SLOT_RTAS + k> space1` is the one the title's view names that begins
/// at dword `dword` of the descriptor table at root parameter `slot`, as the
/// translation of a substituted walk declares it (`emit::sites`: root SRV
/// `SLOT_RTAS + k` and a user-data dword of kind `USER_RTAS + k` naming the
/// table and dword, which the shader does not read).
///
/// With `positions` (the word after the dword): also the root UAVs
/// `u<SLOT_INSTANCES + k> space1`, the instance array of that top level,
/// `u<SLOT_POOL> space1`, the pool of the bottom levels' copies of their
/// triangles' positions, and `u<SLOT_RT_COUNTS> space1`, the counters the
/// replacement adds to (`crate::rt::POSITION_COUNTS_AT`), all read only but
/// the counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct View {
    k: u8,
    slot: u8,
    dword: u32,
    positions: bool,
}

/// A compact key for the replacement filename's 16 hexadecimal digits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ReplacementHash(u64);

impl ReplacementHash {
    fn parse(hash: &str) -> Option<Self> {
        if hash.len() != 16 || !hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return None;
        }
        u64::from_str_radix(hash, 16).ok().map(Self)
    }
}

/// A usable file of the folder.
struct File {
    path: PathBuf,
    /// The container, its digest set if the file's did not match.
    bytes: Vec<u8>,
    /// The structure views its `.views` file declares (none without one).
    views: Vec<View>,
    /// Its `.views` file has a `heap` line: it picks structures from the view heap.
    heap: bool,
    /// Its `.interface` file ([`Interface`]): the host words it is bound with, and for a
    /// program that does not translate its whole interface.
    interface: Option<Interface>,
    /// The user-data dwords its code reads ([`user_data_reads`]).
    user_reads: std::collections::BTreeSet<u32>,
    required_static_samplers: Vec<u32>,
    /// Whether the replacement SPIR-V binds `t<SLOT_STRIDES> space1`.
    uses_strides: bool,
    /// Sidecar `-Od` build for drivers whose compiler OOMs on the `-O3` binary.
    od: Option<Box<File>>,
    pf: Option<Box<File>>,
    /// The same shader under the records interface.
    records: records::Forms,
}

impl File {
    pub(super) fn required_samplers_covered(&self, sampler_count: usize) -> bool {
        let covered = |f: &File| f.required_static_samplers.iter().all(|&b| (b as usize) < sampler_count);
        covered(self)
            && self.od.as_deref().is_none_or(covered)
            && self.pf.as_deref().is_none_or(covered)
    }

    pub(super) fn any_uses_strides(&self) -> bool {
        self.uses_strides
            || self.od.as_deref().is_some_and(|f| f.uses_strides)
            || self.pf.as_deref().is_some_and(|f| f.uses_strides)
    }
}

/// The usable files of the folder, or why the folder was not read.
static FOLDER: OnceLock<Result<HashMap<(ReplacementHash, &'static str), File>, String>> =
    OnceLock::new();

/// Programs replaced; files refused (when the folder was read, or at a
/// program's first use); files whose program does not translate.
static REPLACED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static UNTRANSLATED: AtomicU64 = AtomicU64::new(0);
/// Programs replaced without a translation (an interface from the layout and the file).
static WITHOUT: AtomicU64 = AtomicU64::new(0);

static PF_BINDING_REFUSED: OnceLock<std::sync::Mutex<HashSet<(ReplacementHash, &'static str)>>> =
    OnceLock::new();
static PF_BINDING_REFUSED_GEN: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug)]
struct SelectionPolicy {
    caps: Option<vesuvite_gpu_abi::DeviceCapabilities>,
    pf_env_enabled: bool,
}

impl SelectionPolicy {
    fn live() -> Self {
        Self::for_caps(crate::backend::backend().map(|b| b.capabilities()))
    }

    fn for_caps(caps: Option<vesuvite_gpu_abi::DeviceCapabilities>) -> Self {
        Self { caps, pf_env_enabled: rt_position_fetch_env_enabled() }
    }

    fn pf_allowed(self) -> bool {
        self.pf_env_enabled && self.caps.is_some_and(|c| c.rt_position_fetch)
    }
}

#[derive(Clone, Copy)]
struct PfRefusal<'a> {
    file: &'a File,
    reason: &'static str,
    fresh: bool,
}

#[derive(Clone, Copy)]
enum VariantPlan<'a> {
    PositionFetch { pf: &'a File, pool: &'a File },
    Standard { file: &'a File, pf_refused: Option<PfRefusal<'a>> },
}

pub(crate) fn parse_rt_position_fetch_env(value: Option<&str>) -> bool {
    !value.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no" | "none"
        )
    })
}

fn rt_position_fetch_env_enabled() -> bool {
    let val = std::env::var("VSV_RT_POSITION_FETCH").ok();
    parse_rt_position_fetch_env(val.as_deref())
}

fn pf_binding_refused_map() -> &'static std::sync::Mutex<HashSet<(ReplacementHash, &'static str)>> {
    PF_BINDING_REFUSED.get_or_init(|| std::sync::Mutex::new(HashSet::new()))
}

fn record_pf_binding_refusal(hash: &str, stage: &str) {
    let Some(stage) = STAGES.iter().find(|s| s.0 == stage).map(|s| s.0) else {
        return;
    };
    let Some(hash) = ReplacementHash::parse(hash) else {
        return;
    };
    let mut set = pf_binding_refused_map()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if set.insert((hash, stage)) {
        PF_BINDING_REFUSED_GEN.fetch_add(1, Relaxed);
    }
}

/// Whether the build of program `hash` that fetches hit positions itself was refused at its first use.
fn pf_was_refused(hash: &str, stage: &str) -> bool {
    if PF_BINDING_REFUSED_GEN.load(Relaxed) == 0 {
        return false;
    }
    let refused = pf_binding_refused_map().lock().unwrap_or_else(|e| e.into_inner());
    ReplacementHash::parse(hash).is_some_and(|hash| refused.iter().any(|(of, at)| *of == hash && *at == stage))
}

fn pf_binding_refused_snapshot() -> HashSet<(ReplacementHash, &'static str)> {
    pf_binding_refused_map()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

fn check_static_pf_admission(
    pf: &File,
    caps: Option<vesuvite_gpu_abi::DeviceCapabilities>,
) -> Result<(), &'static str> {
    check_replacement_caps(&pf.bytes, caps)?;
    if let Some(iface) = pf.interface.as_ref()
        && iface.is_standalone()
        && pf.required_static_samplers.iter().any(|&b| (b as usize) >= iface.samplers.len())
    {
        return Err("required static sampler missing from standalone interface");
    }
    Ok(())
}

fn select_variant_with_refusals<'a>(
    entry_key: Option<(ReplacementHash, &'static str)>,
    base: &'a File,
    policy: SelectionPolicy,
    pf_refused: &HashSet<(ReplacementHash, &'static str)>,
) -> VariantPlan<'a> {
    if policy.pf_allowed()
        && let Some(pf) = base.pf.as_deref()
    {
        if entry_key.is_some_and(|k| pf_refused.contains(&k)) {
            return VariantPlan::Standard {
                file: base,
                pf_refused: Some(PfRefusal {
                    file: pf,
                    reason: "previous binding refusal",
                    fresh: false,
                }),
            };
        }
        match check_static_pf_admission(pf, policy.caps) {
            Ok(()) => return VariantPlan::PositionFetch { pf, pool: base },
            Err(reason) => {
                return VariantPlan::Standard {
                    file: base,
                    pf_refused: Some(PfRefusal { file: pf, reason, fresh: true }),
                };
            }
        }
    }
    VariantPlan::Standard { file: base, pf_refused: None }
}

fn entry(hash: &str, stage: &str) -> Option<&'static File> {
    let stage = STAGES.iter().find(|s| s.0 == stage)?.0;
    let hash = ReplacementHash::parse(hash)?;
    files().get(&(hash, stage))
}

/// Reads the folder, once. Called at the start of `vesuvite run` and
/// `translate`, before any program is translated; each stops on the error,
/// which names the folders looked for.
pub fn open() -> Result<(), String> {
    FOLDER
        .get_or_init(|| {
            if switched_off() {
                tracing::info!(
                    "shader replacements: off (VSV_SHADER_REPLACE=0), every shader is the translation's"
                );
                return Ok(HashMap::new());
            }
            folder().and_then(|dir| read(&dir).map(compact))
        })
        .as_ref()
        .map(|_| ())
        .map_err(Clone::clone)
}

/// Whether [`open`] ran, failed or not.
#[cfg(test)]
pub(crate) fn is_open() -> bool {
    FOLDER.get().is_some()
}

/// `VSV_SHADER_REPLACE=0` (or `off`): no replacement is read and every
/// shader is the translation's, to tell a fault that goes with a
/// replacement from one that does not without moving the folder.
fn switched_off() -> bool {
    std::env::var("VSV_SHADER_REPLACE").is_ok_and(|v| off_value(&v))
}

/// Whether a `VSV_SHADER_REPLACE` value is an off value: `0`, `off` or
/// `none`, in any case, the spaces around it left out. (`OFF` was taken
/// for a folder of that name, and `vesuvite run` stopped at the start.)
fn off_value(value: &str) -> bool {
    let value = value.trim();
    ["0", "off", "none"].iter().any(|off| value.eq_ignore_ascii_case(off))
}

/// The folder a `VSV_SHADER_REPLACE` value names, the spaces around it
/// left out: a cmd line's `set X=<folder> && ...` keeps the one before
/// `&&`, no Windows name ends in a space, and the folder with it could not
/// be read, which stopped `vesuvite run` at the start. Spaces alone name none
/// (the default folders are looked for, as when it is unset).
fn named_folder(value: &std::ffi::OsStr) -> Option<PathBuf> {
    match value.to_str() {
        Some(text) => Some(text.trim()).filter(|t| !t.is_empty()).map(PathBuf::from),
        None => Some(PathBuf::from(value)),
    }
}

/// The usable files, read by [`open`] at the start.
fn files() -> &'static HashMap<(ReplacementHash, &'static str), File> {
    FOLDER.get().and_then(|f| f.as_ref().ok()).expect("shader_replace::open succeeded at the start")
}

/// The replacements' folder: `VSV_SHADER_REPLACE` when set (and not
/// [`switched_off`]), else the
/// first that exists of [`candidates`].
fn folder() -> Result<PathBuf, String> {
    if let Some(dir) = std::env::var_os("VSV_SHADER_REPLACE").as_deref().and_then(named_folder) {
        return Ok(dir);
    }
    let exe = std::env::current_exe()
        .map_err(|e| format!("no replacement shaders: the executable's folder is not known ({e})"))?;
    let at = exe.parent().unwrap_or(Path::new("."));
    let looked = candidates(at);
    looked.iter().find(|d| d.is_dir()).cloned().ok_or_else(|| {
        let looked: Vec<String> = looked.iter().map(|d| d.display().to_string()).collect();
        format!(
            "no replacement shaders: none of these folders exists: {} (VSV_SHADER_REPLACE=<folder> names another)",
            looked.join(", ")
        )
    })
}

/// Where the replacements' folder is looked for, in order, from the
/// executable's folder `at`: beside the executable (a distribution's
/// layout), then the build tree's `target\shader-replace-spv`, which `build.rs`
/// writes: one level up from `target\<profile>\` (a plain `cargo build`,
/// as the README builds) and two levels up from `target\<target>\<profile>\`
/// (a build with `--target`).
fn candidates(at: &Path) -> Vec<PathBuf> {
    [Some(at), at.parent(), at.parent().and_then(Path::parent)]
        .into_iter()
        .flatten()
        .map(|d| d.join(FOLDER_NAME))
        .collect()
}

fn read(dir: &Path) -> Result<HashMap<(String, &'static str), File>, String> {
    let mut files = HashMap::new();
    let mut refused = 0u64;
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("the replacement shaders' folder {} cannot be read: {e}", dir.display()))?;
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    paths.sort();
    // The names as this pass saw them, for the warning below (no second listing).
    let names = file_names(&paths);
    let (declarations, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "views"));
    let (interfaces, paths): (Vec<PathBuf>, Vec<PathBuf>) =
        paths.into_iter().partition(|p| p.extension().is_some_and(|e| e == "interface"));
    for path in paths {
        match load(&path) {
            Ok((key, file)) => {
                files.insert(key, file);
            }
            Err(why) => {
                refused += 1;
                tracing::warn!(file = %path.display(), "shader replacement refused: {why}; the translation is used");
            }
        }
    }
    for path in declarations {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".views").ok_or_else(|| {
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.views".to_owned()
        });
        let declared = declared.and_then(|(hash, stage, _)| {
            let key = (hash, stage);
            if !files.contains_key(&key) {
                return Err(format!(
                    "a declaration of structure views with no usable {}.{}{} beside it",
                    key.0, key.1, SHADER_EXT
                ));
            }
            let views = views(&path);
            match views {
                Ok((views, heap)) => {
                    let file = files.get_mut(&key).expect("checked above");
                    file.views = views;
                    file.heap = heap;
                    Ok(())
                }
                Err(why) => {
                    // The container was written to trace these views: without them it is not used.
                    let name = files.remove(&key).map(|f| f.path.display().to_string()).unwrap_or_default();
                    Err(format!("{why}; the replacement {name} beside it is not used"))
                }
            }
        });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader replacement refused: {why}; the translation is used");
        }
    }
    for path in interfaces {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".interface")
            .ok_or_else(|| "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.interface".to_owned())
            .and_then(|(hash, stage, _)| {
                let key = (hash, stage);
                if !files.contains_key(&key) {
                    return Err(format!("an interface with no usable {}.{}{} beside it", key.0, key.1, SHADER_EXT));
                }
                match read_interface(&path) {
                    Ok(interface) => {
                        files.get_mut(&key).expect("checked above").interface = Some(interface);
                        Ok(())
                    }
                    Err(why) => {
                        let name = files.remove(&key).map(|f| f.path.display().to_string()).unwrap_or_default();
                        Err(format!("{why}; the replacement {name} beside it is not used"))
                    }
                }
            });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(file = %path.display(), "shader replacement interface refused: {why}");
        }
    }
    attach_variants(dir, &mut files, &mut refused);
    refused += records::read(dir, &mut files);
    REFUSED.fetch_add(refused, Relaxed);
    tracing::info!(
        folder = %dir.display(),
        usable = files.len(),
        with_structure_views = files.values().filter(|f| !f.views.is_empty()).count(),
        with_interface = files.values().filter(|f| f.interface.is_some()).count(),
        refused,
        "shader replacements: folder read"
    );
    if let Some(why) = nothing_usable(files.len(), &names) {
        tracing::warn!(folder = %dir.display(), "shader replacements: {why}");
    }
    Ok(files)
}

fn load_variant(path: &Path, base: &File, label: &str, refused: &mut u64) -> Option<File> {
    if !path.is_file() {
        return None;
    }
    match load(path) {
        Ok((_, mut variant)) => {
            variant.views.clone_from(&base.views);
            variant.interface.clone_from(&base.interface);
            variant.heap = base.heap;
            Some(variant)
        }
        Err(why) => {
            *refused += 1;
            tracing::warn!(file = %path.display(), "{label} shader replacement refused: {why}");
            None
        }
    }
}

fn compact(
    files: HashMap<(String, &'static str), File>,
) -> HashMap<(ReplacementHash, &'static str), File> {
    files
        .into_iter()
        .map(|((hash, stage), file)| {
            let hash =
                ReplacementHash::parse(&hash).expect("key() validated the replacement hash");
            ((hash, stage), file)
        })
        .collect()
}

/// A variant inherits the portable file's interface and structure views.
/// Only installed replacements qualify, so removing one also removes its variant.
fn attach_variants(dir: &Path, files: &mut HashMap<(String, &'static str), File>, refused: &mut u64) {
    for file in files.values_mut() {
        let fname = file
            .path
            .file_name()
            .expect("loaded from the folder")
            .to_owned();
        file.pf = load_variant(&dir.join("rt-position-fetch").join(&fname), file, "rt-position-fetch", refused)
            .map(Box::new);
        file.od = load_variant(&dir.join("nvidia-od").join(&fname), file, "-Od", refused).map(Box::new);
    }
}

/// The file names of `paths` (those that are not valid Unicode left out).
fn file_names(paths: &[PathBuf]) -> Vec<String> {
    paths.iter().filter_map(|p| p.file_name()?.to_str().map(str::to_owned)).collect()
}

/// Whether `name` is an HLSL source, by its extension in any case.
fn is_hlsl(name: &str) -> bool {
    Path::new(name).extension().is_some_and(|e| e.eq_ignore_ascii_case("hlsl"))
}

/// Why a folder that gave no usable replacement deserves a warning: every
/// program then runs as translated, and the ray tracing programs among them
/// (the distant shadow traces, the shadow rays, the VBuffer trace) walk the
/// console's own structures, which nothing builds under host ray tracing, so
/// their effects silently miss (`rt::walks_unbuilt`). The usual cause is
/// naming the HLSL sources (`shaders\replace`) in place of the compiled
/// folder the build writes (`target\shader-replace-spv`). `None` when something
/// is usable.
fn nothing_usable(usable: usize, names: &[String]) -> Option<String> {
    if usable > 0 {
        return None;
    }
    let sources = names.iter().filter(|n| is_hlsl(n)).count();
    Some(if sources > 0 {
        format!(
            "no usable replacement: the folder holds {sources} HLSL sources (.hlsl), not compiled .spv files; \
             name the compiled folder the build writes (target\\shader-replace-spv, or bin\\shader-replace-spv in the \
             package). Without them ray traced shadows and reflections are missing"
        )
    } else {
        "no usable replacement in the folder: every program runs as translated, and ray traced shadows and \
         reflections are missing (VSV_SHADER_REPLACE=0 is the way to run without them on purpose)"
            .to_owned()
    })
}

#[cfg(test)]
#[test]
fn a_folder_of_sources_or_of_nothing_is_warned_about_and_a_usable_one_is_not() {
    let names = |list: &[&str]| list.iter().map(|n| (*n).to_owned()).collect::<Vec<_>>();
    let sources = names(&["002e93a6cc2aa355.compute.hlsl", "002e93a6cc2aa355.compute.views"]);
    assert!(nothing_usable(0, &sources).is_some_and(|w| w.contains("1 HLSL sources") && w.contains("bin\\shader-replace-spv")));
    assert!(nothing_usable(0, &names(&[])).is_some_and(|w| w.contains("no usable replacement in the folder")));
    assert_eq!(nothing_usable(85, &sources), None);
    // Any case of the extension.
    assert!(nothing_usable(0, &names(&["002E93A6CC2AA355.COMPUTE.HLSL"])).is_some_and(|w| w.contains("1 HLSL sources")));
}

#[cfg(test)]
#[test]
fn a_folder_of_hlsl_sources_reads_as_nothing_usable_and_its_names_give_the_hint() {
    let dir = std::env::temp_dir().join(format!("vesuvite-shader-replace-sources-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for name in ["002e93a6cc2aa355.compute.hlsl", "02737aba304c298a.compute.HLSL", "002e93a6cc2aa355.compute.views"] {
        std::fs::write(dir.join(name), b"// source, not a container").unwrap();
    }
    let files = read(&dir).expect("a readable folder");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).collect();
    paths.sort();
    let warning = nothing_usable(files.len(), &file_names(&paths));
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(files.is_empty());
    assert!(warning.is_some_and(|w| w.contains("2 HLSL sources") && w.contains("bin\\shader-replace-spv")));
}

#[cfg(test)]
#[test]
fn malformed_interface_removes_companion_replacement_from_usable_files() {
    use vesuvite_shader::emit_spirv::types::{cap as spv_cap, op as spv_op};
    let dir = std::env::temp_dir().join(format!("vesuvite-shader-replace-bad-interface-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut words = vec![SPIRV_MAGIC, 0x0001_0600, 0, 16, 0];
    let push = |w: &mut Vec<u32>, opcode: u16, ops: &[u32]| {
        w.push((((ops.len() + 1) as u32) << 16) | u32::from(opcode));
        w.extend_from_slice(ops);
    };
    push(&mut words, spv_op::CAPABILITY, &[spv_cap::SHADER]);
    push(&mut words, spv_op::MEMORY_MODEL, &[0, 1]);
    push(&mut words, spv_op::ENTRY_POINT, &[5, 3, u32::from_le_bytes(*b"main"), 0]);
    push(&mut words, spv_op::EXECUTION_MODE, &[3, 17, 8, 8, 1]);
    push(&mut words, spv_op::TYPE_VOID, &[1]);
    push(&mut words, spv_op::TYPE_FUNCTION, &[2, 1]);
    push(&mut words, spv_op::FUNCTION, &[1, 3, 0, 2]);
    push(&mut words, spv_op::LABEL, &[4]);
    push(&mut words, spv_op::RETURN, &[]);
    push(&mut words, spv_op::FUNCTION_END, &[]);
    let spv: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let hash_bad = "deadbeef00000001";
    let hash_ok = "deadbeef00000002";
    std::fs::write(dir.join(format!("{hash_bad}.compute.spv")), &spv).unwrap();
    std::fs::write(dir.join(format!("{hash_bad}.compute.interface")), b"not-a-valid-directive\n").unwrap();
    std::fs::write(dir.join(format!("{hash_ok}.compute.spv")), &spv).unwrap();
    std::fs::write(dir.join(format!("{hash_ok}.compute.interface")), b"standalone\n").unwrap();
    let files = read(&dir).expect("a readable folder");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!files.contains_key(&(hash_bad.to_owned(), "compute")));
    assert!(files.get(&(hash_ok.to_owned(), "compute")).is_some_and(|f| f.interface.is_some()));
}

/// The (hash, stage name, stage) a file of the folder is for, by its name:
/// `<16 lower-case hex digits>.<stage><suffix>`.
fn key(name: &str, suffix: &str) -> Option<(String, &'static str, ShaderKind)> {
    name.strip_suffix(suffix)
        .and_then(|stem| stem.split_once('.'))
        .filter(|(hash, _)| ReplacementHash::parse(hash).is_some())
        .and_then(|(hash, stage)| STAGES.iter().find(|s| s.0 == stage).map(|s| (hash.to_owned(), s.0, s.1)))
}

mod interface;
#[allow(unused_imports)]
pub use interface::*;
mod records;
pub(crate) use records::{NoRecords, RecordsForm, records_form};
pub use records::complete;

mod records_decl;
mod caps;
#[cfg(test)]
use caps::check_formatless_reqs;
use caps::{check_replacement_caps, spirv_cap_requirements};

mod interface_decl;
pub use interface_decl::{Interface, bind_user_data, is_host_word, parse_interface, read_interface, user_data_reads};

/// What the host declares for a stage translated as `host`, for the log.
fn interface(host: &HostShader) -> String {
    let slots = |s: &[u8]| s.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    let user = host
        .user_data
        .iter()
        .map(|u| format!("{}:{}/{:?}/{}", u.index, u.slot, u.root, u.dword))
        .collect::<Vec<_>>()
        .join(" ");
    let (structures, raw): (Vec<u8>, Vec<u8>) = host.root_srvs.iter().partition(|&&s| is_rtas_slot(s));
    format!(
        "user data b0 space0 {} dwords [dword:root parameter/type/dword {user}]; root CBVs b space1 [{}]; raw SRVs t \
         space1 [{}]; structures t space1 [{}]; raw UAVs u space1 [{}]; immediate samplers s0..s{} space0",
        host.user_data_dwords(),
        slots(&host.root_cbvs),
        slots(&raw),
        slots(&structures),
        slots(&host.root_uavs),
        host.static_samplers.len() as i64 - 1,
    )
}

fn views_text(views: &[View], omit_position_pool_slots: bool) -> String {
    if views.is_empty() {
        return "none declared".to_owned();
    }
    let positions = |v: &View| {
        if !v.positions {
            String::new()
        } else if omit_position_pool_slots {
            format!("+positions(fetch,u{SLOT_RT_COUNTS})")
        } else {
            format!("+positions(u{},u{})", crate::rt::SLOT_INSTANCES + v.k, crate::rt::SLOT_POOL)
        }
    };
    views
        .iter()
        .map(|v| format!("t{}={}/{}{}", SLOT_RTAS + v.k, v.slot, v.dword, positions(v)))
        .collect::<Vec<_>>()
        .join(" ")
}

fn reads_positions(file: &File) -> bool {
    file.views.iter().any(|v| v.positions)
}

fn positions_need_pool_in_catalog(
    map: &HashMap<(ReplacementHash, &'static str), File>,
    policy: SelectionPolicy,
    pf_refused: &HashSet<(ReplacementHash, &'static str)>,
) -> bool {
    map.iter().any(|(&key, file)| {
        let plan = select_variant_with_refusals(Some(key), file, policy, pf_refused);
        reads_positions(file) && !matches!(plan, VariantPlan::PositionFetch { .. })
    })
}

pub fn positions_need_pool(caps: &vesuvite_gpu_abi::DeviceCapabilities) -> bool {
    let Some(Ok(map)) = FOLDER.get() else {
        return false;
    };
    let policy = SelectionPolicy::for_caps(Some(*caps));
    let refused = pf_binding_refused_snapshot();
    positions_need_pool_in_catalog(map, policy, &refused)
}

/// `host` with the structure views `views` declared as the translation of a
/// substituted walk declares them (`emit::sites`): root SRV `SLOT_RTAS + k`,
/// and a user-data dword of kind `USER_RTAS + k` naming the view's table and
/// dword, at the first dword after the translation's last (so the root
/// constants, `user_data_dwords`, cover it). A view the translation already
/// declares must be declared at the same place; why not otherwise.
fn with_views(host: &HostShader, views: &[View], omit_position_pool_slots: bool) -> Result<HostShader, String> {
    let mut with = host.clone();
    for v in views {
        let root = RootType::Other(USER_RTAS + u32::from(v.k));
        if let Some(u) = host.user_data.iter().find(|u| u.root == root) {
            if (u.slot, u.dword) != (v.slot, v.dword) {
                return Err(format!(
                    "it declares structure view {} at root parameter {} dword {}, the translation at root parameter {} \
                     dword {}",
                    v.k, v.slot, v.dword, u.slot, u.dword
                ));
            }
        } else {
            let index = with.user_data.iter().map(|u| u.index + 1).max().unwrap_or(0);
            with.user_data.push(UserData { index, slot: v.slot, root, dword: v.dword });
        }
        let slot = SLOT_RTAS + v.k;
        if !with.root_srvs.contains(&slot) {
            with.root_srvs.push(slot);
        }
        if v.positions {
            if omit_position_pool_slots {
                if !with.root_uavs.contains(&SLOT_RT_COUNTS) {
                    with.root_uavs.push(SLOT_RT_COUNTS);
                }
            } else {
                for slot in [crate::rt::SLOT_INSTANCES + v.k, crate::rt::SLOT_POOL, SLOT_RT_COUNTS] {
                    if !with.root_uavs.contains(&slot) {
                        with.root_uavs.push(slot);
                    }
                }
            }
        }
    }
    Ok(with)
}

mod apply;
#[allow(unused_imports)]
pub use apply::*;

mod fallback;
#[allow(unused_imports)]
pub use fallback::*;

/// Whether the replacement in use for program `hash` picks structures from
/// the view heap (its `.views` file's `heap` line).
pub fn heap_structures(hash: &str) -> bool {
    has_candidate(hash, "compute") && entry(hash, "compute").is_some_and(|file| file.heap) && records_form(hash, "compute").is_ok()
}

/// Programs replaced, files refused and files for programs that do not
/// translate (and have no interface of their own), since the start.
pub fn counts() -> [u64; 3] {
    [REPLACED.load(Relaxed), REFUSED.load(Relaxed), UNTRANSLATED.load(Relaxed)]
}

fn hash_replace_file_leaf(h: &mut blake3::Hasher, file: &File) {
    let name = file.path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    h.update(&(name.len() as u64).to_le_bytes());
    h.update(name.as_bytes());
    h.update(&(file.bytes.len() as u64).to_le_bytes());
    h.update(&file.bytes);
    h.update(&[u8::from(file.heap)]);
    h.update(&(file.views.len() as u64).to_le_bytes());
    for v in &file.views {
        h.update(&[v.k, v.slot, u8::from(v.positions)]);
        h.update(&v.dword.to_le_bytes());
    }
    match &file.interface {
        Some(iface) => {
            h.update(&[1, u8::from(iface.standalone)]);
            h.update(&(iface.user.len() as u64).to_le_bytes());
            for u in &iface.user {
                let RootType::Other(kind) = u.root else { unreachable!("an .interface declares host words only") };
                for w in [u.index, u32::from(u.slot), kind, u.dword] {
                    h.update(&w.to_le_bytes());
                }
            }
            h.update(&[u8::from(iface.strides)]);
            h.update(&(iface.samplers.len() as u64).to_le_bytes());
            for (words, cmp) in &iface.samplers {
                for w in words {
                    h.update(&w.to_le_bytes());
                }
                h.update(&[u8::from(*cmp)]);
            }
        }
        None => {
            h.update(&[0]);
        }
    }
}

fn replace_hash_with_policy(
    map: &HashMap<(ReplacementHash, &'static str), File>,
    policy: SelectionPolicy,
    pf_refused: &HashSet<(ReplacementHash, &'static str)>,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"vesuvite-replace-v2");
    if map.is_empty() {
        return *h.finalize().as_bytes();
    }
    let mut entries: Vec<(&(ReplacementHash, &'static str), &File)> = map.iter().collect();
    entries.sort_unstable_by(|a, b| a.0.0.0.cmp(&b.0.0.0).then_with(|| a.0.1.cmp(b.0.1)));
    h.update(&(entries.len() as u64).to_le_bytes());
    for (&(hash, stage), file) in entries {
        h.update(&hash.0.to_le_bytes());
        h.update(&(stage.len() as u64).to_le_bytes());
        h.update(stage.as_bytes());
        match select_variant_with_refusals(Some((hash, stage)), file, policy, pf_refused) {
            VariantPlan::PositionFetch { pf, pool } => {
                h.update(&[2]);
                hash_replace_file_leaf(&mut h, pf);
                hash_replace_file_leaf(&mut h, pool);
            }
            VariantPlan::Standard { file: selected, .. } => {
                h.update(&[1]);
                hash_replace_file_leaf(&mut h, selected);
                match file.od.as_deref() {
                    Some(od) => {
                        h.update(&[1]);
                        hash_replace_file_leaf(&mut h, od);
                    }
                    None => {
                        h.update(&[0]);
                    }
                }
            }
        }
    }
    *h.finalize().as_bytes()
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ReplaceHashCacheKey {
    pf_allowed: bool,
    has_caps: bool,
    storage_read: bool,
    storage_write: bool,
    rt_position_fetch: bool,
    pf_refused_gen: u64,
}

impl ReplaceHashCacheKey {
    fn of(policy: SelectionPolicy, pf_refused_gen: u64) -> Self {
        let caps = policy.caps.unwrap_or_default();
        Self {
            pf_allowed: policy.pf_allowed(),
            has_caps: policy.caps.is_some(),
            storage_read: caps.storage_image_read_without_format,
            storage_write: caps.storage_image_write_without_format,
            rt_position_fetch: caps.rt_position_fetch,
            pf_refused_gen,
        }
    }
}

pub(crate) fn replace_hash() -> [u8; 32] {
    static CACHED: std::sync::Mutex<Option<(ReplaceHashCacheKey, [u8; 32])>> =
        std::sync::Mutex::new(None);
    let Some(Ok(map)) = FOLDER.get() else {
        return *blake3::hash(b"vesuvite-replace-v2").as_bytes();
    };
    let policy = SelectionPolicy::live();
    let refused_gen = PF_BINDING_REFUSED_GEN.load(Relaxed);
    let key = ReplaceHashCacheKey::of(policy, refused_gen);
    if let Some((cached_key, digest)) = *CACHED.lock().unwrap_or_else(|e| e.into_inner())
        && cached_key == key
    {
        return digest;
    }
    let refused = pf_binding_refused_snapshot();
    let digest = replace_hash_with_policy(map, policy, &refused);
    *CACHED.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, digest));
    digest
}

#[cfg(test)]
pub(crate) fn replace_hash_from_raw(entries: &[(&str, &[u8])]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"vesuvite-replace-v1");
    if entries.is_empty() {
        return *h.finalize().as_bytes();
    }
    let mut sorted: Vec<(&str, &[u8])> = entries.to_vec();
    sorted.sort_unstable_by(|a, b| a.0.cmp(b.0));
    h.update(&(sorted.len() as u64).to_le_bytes());
    for (name, bytes) in sorted {
        h.update(&(name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(bytes);
    }
    *h.finalize().as_bytes()
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let [replaced, refused, untranslated] = counts();
    let without_translation = WITHOUT.load(Relaxed);
    tracing::debug!(
        replaced,
        without_translation,
        refused,
        untranslated,
        "shader replacements since the start: programs replaced, of which without a translation (an interface \
         from the layout), files refused (when the folder was read or at the program's first use), files for \
         programs that do not translate"
    );
}

#[cfg(test)]
mod heap_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod env_tests {
    use super::{named_folder, off_value};
    use std::ffi::OsStr;
    use std::path::PathBuf;

    #[test]
    fn the_off_values_are_read_whatever_their_case_and_spaces() {
        for v in ["0", "off", "none", "OFF", "Off", " None ", "0 "] {
            assert!(off_value(v), "{v:?} turns the replacements off");
        }
        for v in ["1", r"D:\shaders", "offline"] {
            assert!(!off_value(v), "{v:?} is not an off value");
        }
    }

    #[test]
    fn a_named_folder_is_taken_without_the_spaces_around_it() {
        // `set VSV_SHADER_REPLACE=D:\x && vesuvite ...` in cmd keeps the space
        // before `&&`; Windows names never end in a space.
        assert_eq!(named_folder(OsStr::new(r"D:\vesuvite\shader-replace ")), Some(PathBuf::from(r"D:\vesuvite\shader-replace")));
        assert_eq!(named_folder(OsStr::new(r"D:\vesuvite\shader-replace")), Some(PathBuf::from(r"D:\vesuvite\shader-replace")));
        // Only spaces: as if unset, the default folders are looked for.
        assert_eq!(named_folder(OsStr::new("  ")), None);
    }
}
