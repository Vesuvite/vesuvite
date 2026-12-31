//! The replacements for records: each module is held against its push plan, the structures its `.views` file declares, and the root layout of the title's program, by the rules the engine loads them with.
use super::caps::check_replacement_caps;
use super::records_decl::{NoForm, PROVEN, fnv1, parse_plan, proven, selected, slot_word};
use super::{abi_issue, parse_replacement_filename, read_dir_sorted};
use crate::parity::{Issue, ReplacementArtifact, ReplacementView, repl_abi_key};
use crate::spirv::{ModuleIndex, SpvType};
use vesuvite_gpu_abi::DeviceCapabilities;
use vesuvite_gpu_abi::push_plan::{HOST_BLOCK_AT, QUAD_MASK_AT, RootWord, StagePlan, place_roots};
use vesuvite_shader::emit_spirv::remap_dxc_spirv;
use vesuvite_shader::emit_spirv::types::{op, storage};
use vesuvite_shader::{HwStage, NativeProgram};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The folder beside the modules for lists, and the one in it for modules that fetch hit positions themselves.
pub(super) const FOLDER: &str = "records";
const POSITIONS: &str = "rt-position-fetch";

/// The programs that run only on a card with position fetch: their other form reads a structure's instance table, whose address no record has.
pub(super) const NEED_POSITION_FETCH: [u64; 6] = [
    0x08e5_0a38_1bf0_a55d,
    0x0fa0_a1fc_b90a_8d21,
    0x381e_f164_94cc_782d,
    0x41d9_4341_5588_0e8a,
    0x6d7f_e774_5ab9_c6d8,
    0x8e5d_070d_8d47_93ea,
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordsModule {
    pub path: PathBuf,
    pub words: Vec<u32>,
    pub plan: StagePlan,
    /// It fetches hit positions itself, which a card may not offer or a switch may forbid.
    pub positions: bool,
    /// It is the module that was held against its other form ([`PROVEN`]).
    pub proven: bool,
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// `path` and its plan, behind the step the engine's loader takes.
fn read(path: &Path, title_be: u64, stage: HwStage, positions: bool) -> Result<RecordsModule, String> {
    let code = std::fs::read(path).map_err(|e| format!("unreadable: {e}"))?;
    let text = std::fs::read_to_string(path.with_extension("plan")).map_err(|e| format!("a module without its push plan: {e}"))?;
    let (plan, of) = parse_plan(&text).map_err(|why| format!("its push plan: {why}"))?;
    let digest = fnv1(&code);
    if of != digest {
        return Err(format!("its push plan is of another module: {of:016x}, not {digest:016x}"));
    }
    if !code.len().is_multiple_of(4) {
        return Err("no SPIR-V module".into());
    }
    let raw: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let words = remap_dxc_spirv(&raw, stage).map_err(|e| format!("the loader's step failed: {e}"))?;
    let name = super::stage_replace_name(stage).ok_or("a stage no replacement has")?;
    let proven = proven(PROVEN, &format!("{title_be:016x}"), name, fnv1(&bytes(&words)));
    Ok(RecordsModule { path: path.to_path_buf(), words, plan, positions, proven })
}

/// Gives each of `artifacts` its forms from the folder [`FOLDER`] of `dir`. One without any is an issue.
pub(super) fn load(dir: &Path, artifacts: &mut BTreeMap<(u64, HwStage), ReplacementArtifact>, issues: &mut Vec<Issue>) -> Result<(), String> {
    let dir = dir.join(FOLDER);
    for (dir, folder) in [(dir.clone(), FOLDER), (dir.join(POSITIONS), POSITIONS)] {
        let paths = if dir.is_dir() { read_dir_sorted(&dir)? } else { Vec::new() };
        for path in paths {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
            if name.ends_with(".plan") && path.with_extension("spv").is_file() || path.is_dir() && folder == FOLDER && name == POSITIONS {
                continue;
            }
            let parsed = parse_replacement_filename(name, ".spv").filter(|_| path.is_file());
            let Some((art, title_be, stage)) = parsed.and_then(|(title_be, stage, ..)| Some((artifacts.get_mut(&(title_be, stage))?, title_be, stage))) else {
                issues.push(abi_issue("unknown_records_replacement", None, None, None, format!("no replacement for lists stands beside {}", path.display())));
                continue;
            };
            match read(&path, title_be, stage, folder == POSITIONS) {
                Ok(module) => art.records.push(module),
                Err(why) => {
                    let key = repl_abi_key(folder, title_be, stage);
                    issues.push(abi_issue("malformed_records_replacement", Some(key), Some(title_be), Some(stage), format!("{}: {why}", path.display())));
                }
            }
        }
    }
    for (&(title_be, stage), art) in artifacts.iter().filter(|(_, art)| art.records.is_empty()) {
        let why = format!("{} has no form for records in {}", art.path.display(), dir.display());
        issues.push(abi_issue("missing_records_replacement", Some(repl_abi_key(FOLDER, title_be, stage)), Some(title_be), Some(stage), why));
    }
    Ok(())
}

/// The words of push data `index` reads, by the offsets and strides its block declares.
fn pushed_words(index: &ModuleIndex<'_>) -> Result<BTreeSet<u32>, String> {
    let pushed: BTreeSet<u32> = index.global_variables().filter(|v| v.storage_class == storage::PUSH_CONSTANT).map(|v| v.id).collect();
    let mut words = BTreeSet::new();
    for inst in index.functions.iter().flat_map(|f| index.function_instructions(f)) {
        if !inst.operands.iter().skip(2).any(|id| pushed.contains(id)) {
            continue;
        }
        let read = match (inst.opcode, inst.operands) {
            (op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN, [_, result, block, parts @ ..]) if pushed.contains(block) => read_words(index, *result, *block, parts),
            _ => None,
        };
        words.extend(read.ok_or_else(|| format!("push data read by instruction {} at word {}", inst.opcode, inst.word_offset))?);
    }
    Ok(words)
}

/// The words behind the pointer `result` to the part `parts` of `block`: whole ones at a constant place.
fn read_words(index: &ModuleIndex<'_>, result: u32, block: u32, parts: &[u32]) -> Option<std::ops::Range<u32>> {
    let parts: Vec<u32> = parts.iter().map(|&at| index.const_u32(at)).collect::<Option<_>>()?;
    let byte = index.bytes_to(index.value_pointer_info(block)?.1, &parts)?;
    let scalar = |ty: u32| match index.type_of(ty)? {
        SpvType::Int { width, .. } | SpvType::Float { width } => Some(width / 32),
        _ => None,
    };
    let ty = index.value_pointer_info(result)?.1;
    let count = match index.type_of(ty)? {
        SpvType::Vector { elem, count } => scalar(*elem)? * count,
        _ => scalar(ty)?,
    };
    (byte % 4 == 0 && count > 0).then(|| byte / 4..byte / 4 + count)
}

/// The words `plan` and the interface give a module.
fn given(plan: &StagePlan) -> BTreeSet<u32> {
    let host = [HOST_BLOCK_AT, HOST_BLOCK_AT + 1, QUAD_MASK_AT];
    let roots = plan.roots.iter().flat_map(|root| root.at..root.at + root.kind.words());
    let words = plan.words.iter().filter(|w| w.what.kind().words() != 0).flat_map(|w| w.at..w.at + w.what.kind().words());
    host.into_iter().chain(roots).chain(words).map(u32::from).collect()
}

/// What is wrong with one module: the words it reads, the structures it is told of, the roots its plan starts with.
fn faults(module: &RecordsModule, views: &[ReplacementView], native: Option<&NativeProgram>) -> Vec<(&'static str, String)> {
    let mut out = Vec::new();
    let read = ModuleIndex::build(&module.words).map_err(|e| e.to_string()).and_then(|index| pushed_words(&index));
    match read {
        Err(why) => out.push(("records_push_reads_unknown", why)),
        Ok(read) => {
            let given = given(&module.plan);
            let not_given: Vec<_> = read.difference(&given).collect();
            if !not_given.is_empty() {
                out.push(("records_push_word_not_planned", format!("it reads words {not_given:?} of push data, which its plan does not name")));
            }
            for view in views {
                match slot_word(&module.plan, (view.slot, view.dword)) {
                    None => out.push(("records_structure_not_pushed", format!("structure view {}: no word holds the slot of dword {} of the table at root parameter {}", view.k, view.dword, view.slot))),
                    Some(at) if !read.contains(&at.into()) => out.push(("records_structure_not_read", format!("structure view {}: the module does not read word {at}, its slot", view.k))),
                    Some(_) => {}
                }
            }
        }
    }
    if let Some(native) = native {
        let title: Result<Vec<RootWord>, _> = place_roots(vesuvite_shader::root_params(&native.layout));
        if title.as_ref() != Ok(&module.plan.roots) {
            out.push(("records_roots_differ", format!("its plan has the roots {:?}, the title's program {title:?}", module.plan.roots)));
        }
    }
    out
}

/// What [`check`] looked at.
#[derive(Debug, Default)]
pub(super) struct Checked {
    pub(super) programs: u64,
    pub(super) modules: u64,
    /// Programs whose standard form no card runs, or that have none: they run where the card fetches hit positions, and only there.
    pub(super) only_with_position_fetch: BTreeSet<u64>,
}

/// The form of `art` a card runs, by the engine's own rule.
fn on_card(art: &ReplacementArtifact, position_fetch: bool) -> Result<&RecordsModule, NoForm> {
    let card = DeviceCapabilities {
        storage_image_read_without_format: true,
        storage_image_write_without_format: true,
        rt_position_fetch: position_fetch,
        ..Default::default()
    };
    selected(
        [false, true].map(|positions| art.records.iter().find(|module| module.positions == positions)),
        position_fetch,
        |module| &module.plan,
        art.views.iter().map(|view| (view.slot, view.dword)),
        |module| module.proven,
        |module| check_replacement_caps(&bytes(&module.words), Some(card)),
    )
}

/// Holds every form of `art` against its plan, its views and the title's layout, and asks which one a card with position fetch runs, and one without.
pub(super) fn check(art: &ReplacementArtifact, native: Option<&NativeProgram>, checked: &mut Checked, mut emit: impl FnMut(&'static str, String)) {
    if art.records.is_empty() {
        return;
    }
    checked.programs += u64::from(native.is_some());
    for module in &art.records {
        checked.modules += 1;
        for (code, why) in faults(module, &art.views, native) {
            emit(code, format!("{}: {why}", module.path.display()));
        }
    }
    let [plain, fetching] = [false, true].map(|position_fetch| on_card(art, position_fetch));
    if let Err(why) = fetching {
        emit("records_no_form_runs", format!("{}: no form for records runs on a card with position fetch: {why}", art.path.display()));
    }
    match (plain, NEED_POSITION_FETCH.contains(&art.title_be)) {
        (Ok(_), false) => {}
        (Err(NoForm::Structure(_) | NoForm::Missing), true) => {
            // Where the other form does not run either, that was said above.
            if fetching.is_ok() {
                checked.only_with_position_fetch.insert(art.title_be);
            }
        }
        (Ok(_), true) => emit("records_position_fetch_not_needed", format!("{}: it is listed as one that needs position fetch, and runs without", art.path.display())),
        (Err(why), _) => emit("records_no_form_without_position_fetch", format!("{}: no form for records runs on a card without position fetch: {why}", art.path.display())),
    }
}

#[cfg(test)]
mod tests;
