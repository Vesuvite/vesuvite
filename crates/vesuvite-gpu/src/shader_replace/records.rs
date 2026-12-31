//! The replacements under the records interface: the same shaders converted (`scripts/replacement_interface`), each with the push plan it was compiled for. The build puts them into the folder `records` beside today's (`<hash>.<stage>.spv` and `<hash>.<stage>.plan`), those that fetch hit positions themselves into `rt-position-fetch` there.
//!
//! A module without its plan, a plan of another module, or one that breaks a rule of [`StagePlan::check`] is refused at the start, by name, and its program stays on lists. So does one that was not held against its lists form ([`PROVEN`]), unless `VSV_RECORDS_REPLACEMENTS=all` asks for it.

use std::path::Path;

use vesuvite_gpu_abi::push_plan::StagePlan;

use crate::shader_interface::{RefusalKind, StartRefused};

use super::records_decl::{NoForm, PROVEN, fnv1, no_structure, parse_plan, proven, selected};
use super::*;

/// The folder beside today's modules.
const FOLDER: &str = "records";
const POSITIONS: &str = "rt-position-fetch";

/// A converted module and how it is bound.
pub(crate) struct RecordsForm {
    pub(crate) code: Vec<u8>,
    pub(crate) plan: StagePlan,
    /// [`fnv1`] of the code as the driver gets it: what the lists of proven modules and the keys of its pipelines name it by.
    pub(crate) digest: u64,
}

impl RecordsForm {
    /// [`no_structure`] of this form.
    fn no_structure(&self, views: &[View]) -> Option<&'static str> {
        no_structure(&self.plan, views.iter().map(|v| (v.slot, v.dword)))
    }
}

/// Both builds of one replacement.
#[derive(Default)]
pub(super) struct Forms {
    standard: Option<RecordsForm>,
    positions: Option<RecordsForm>,
}

/// `code` behind the step the loader takes with today's form too ([`super::load`]): Vulkan's memory model, ray queries that skip boxes, and the check of the result. The step finds nothing of today's interface to replace here: the arrays of set 0 stand at their own bindings already.
fn as_today(code: &[u8]) -> Result<Vec<u8>, String> {
    let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let words = vesuvite_shader::emit_spirv::remap_dxc_spirv(&words, vesuvite_shader::HwStage::Cs).map_err(|e| format!("the loader's step failed: {e}"))?;
    Ok(words.into_iter().flat_map(u32::to_le_bytes).collect())
}

fn read_form(module: &Path) -> Result<Option<RecordsForm>, String> {
    if !module.is_file() {
        return Ok(None);
    }
    let code = std::fs::read(module).map_err(|e| format!("unreadable: {e}"))?;
    if code.len() < 20 || !code.len().is_multiple_of(4) || code[..4] != SPIRV_MAGIC.to_le_bytes() {
        return Err("no SPIR-V module".into());
    }
    let text = std::fs::read_to_string(module.with_extension("plan")).map_err(|e| format!("a module without its push plan: {e}"))?;
    let (plan, of) = parse_plan(&text).map_err(|why| format!("its push plan: {why}"))?;
    let digest = fnv1(&code);
    if of != digest {
        return Err(format!("its push plan is of another module: {of:016x}, not {digest:016x}"));
    }
    let code = as_today(&code)?;
    Ok(Some(RecordsForm { digest: fnv1(&code), code, plan }))
}

/// The records forms of `files` from `dir`, today's folder. How many were refused.
pub(super) fn read(dir: &Path, files: &mut HashMap<(String, &'static str), File>) -> u64 {
    let dir = dir.join(FOLDER);
    let (mut refused, mut barred, mut compared, mut with, mut without) = (0, 0, 0, 0, 0);
    for ((hash, stage), file) in files.iter_mut() {
        // Graphics stages share libraries by the program's name, which says no module.
        if *stage != "compute" {
            continue;
        }
        let name = file.path.file_name().expect("loaded from the folder").to_owned();
        let mut take = |path: &Path| {
            read_form(path).unwrap_or_else(|why| {
                refused += 1;
                tracing::error!(file = %path.display(), "shader replacement under records refused: {why}; its program stays on lists");
                None
            })
        };
        let forms = Forms { standard: take(&dir.join(&name)), positions: take(&dir.join(POSITIONS).join(&name)) };
        for (form, variant) in [(&forms.standard, "standard"), (&forms.positions, POSITIONS)] {
            if let Some(why) = form.as_ref().and_then(|form| form.no_structure(&file.views)) {
                barred += 1;
                tracing::warn!(file = ?name, variant, "shader replacement under records: this form is not run: {why}");
            }
            let Some(form) = form else { continue };
            if proven(PROVEN, hash, stage, form.digest) {
                compared += 1;
            } else {
                tracing::warn!(file = ?name, variant, digest = format_args!("{:016x}", form.digest), "shader replacement under records: nobody compared this module with the form for lists (records_proven.txt)");
            }
        }
        file.records = forms;
        *(if file.records.standard.is_some() { &mut with } else { &mut without }) += 1;
    }
    tracing::info!(folder = %dir.display(), with, without, compared, barred, refused, "shader replacements under records: folder read");
    refused
}

/// The final pass of the title's frame: left out, every picture is black. Its replacement is retired, so the title's own runs.
const FINAL_PASS: &str = "7c649c422f6208e4.pixel";

/// Refuses a start whose replaced programs cannot run: each without a records form is left out of every list. Expects: [`super::open`] succeeded.
pub fn complete() -> Result<(), StartRefused> {
    let mut without: Vec<String> = files()
        .iter()
        // Of graphics none has one (`read`).
        .filter(|((_, stage), file)| *stage != "compute" || file.records.standard.is_none())
        .map(|((hash, stage), _)| format!("{:016x}.{stage}", hash.0))
        .collect();
    without.sort();
    judge(files().len(), &without).map_err(|detail| StartRefused { kind: RefusalKind::Replacements, detail })
}

/// `without`: those of the `all` replaced programs that have no records form. Said if there is one; an error, for the player, where no picture could come of it.
fn judge(all: usize, without: &[String]) -> Result<(), String> {
    if without.is_empty() {
        return Ok(());
    }
    let refused = without.len() == all || without.iter().any(|name| name == FINAL_PASS);
    tracing::error!(without = without.len(), all, refused, names = without.join(" "), "shader replacements under records: these replaced programs have no records form in the folder, so their draws and dispatches are left out (expected 0)");
    if refused {
        return Err(format!("Cannot start: {} of {all} shaders this version of vesuvite brings along are missing or incomplete. Install the whole package again, with its folder {FOLDER_NAME}.", without.len()));
    }
    eprintln!("vesuvite: {} of {all} shaders of this version are missing or incomplete: parts of the picture will be missing. Install the whole package again, with its folder {FOLDER_NAME}.", without.len());
    Ok(())
}

/// Whether unproven ones are taken too: for the runs that prove them.
fn all_asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| match std::env::var("VSV_RECORDS_REPLACEMENTS").as_deref().map(str::trim) {
        Err(_) | Ok("" | "proven") => false,
        Ok("all") => {
            tracing::warn!("shader replacements under records: all are taken, those too that were never held against their lists form (VSV_RECORDS_REPLACEMENTS=all)");
            true
        }
        Ok(other) => {
            tracing::error!(other, "VSV_RECORDS_REPLACEMENTS is neither \"proven\" nor \"all\"; only proven ones are taken");
            false
        }
    })
}

/// Why a replaced program stays on lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoRecords {
    /// It has no records form, or one that nobody held against the other.
    NotReady,
    /// It reaches a ray structure in a way no bind sees to ([`RecordsForm::no_structure`]), which was said when the folder was read.
    Structure,
}

/// The records form that program `hash` of `stage` runs.
pub(crate) fn records_form(hash: &str, stage: &str) -> Result<&'static RecordsForm, NoRecords> {
    let file = entry(hash, stage).ok_or(NoRecords::NotReady)?;
    let policy = SelectionPolicy::live();
    // As the lists form: one whose bindings the host refused at its first use is not asked for again.
    let positions = policy.pf_allowed() && !pf_was_refused(hash, stage);
    let forms = [file.records.standard.as_ref(), file.records.positions.as_ref()];
    let form = selected(
        forms,
        positions,
        |form| &form.plan,
        file.views.iter().map(|v| (v.slot, v.dword)),
        |form| proven(PROVEN, hash, stage, form.digest) || all_asked(),
        |form| check_replacement_caps(&form.code, policy.caps),
    );
    form.map_err(|why| match why {
        NoForm::Structure(_) => NoRecords::Structure,
        NoForm::Missing | NoForm::Unproven => NoRecords::NotReady,
        NoForm::Card(why) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::error!(hash, stage, "shader replacement under records: {why}; the pipelines of this program, and of any other it is true of, are not made (said once)"));
            NoRecords::NotReady
        }
    })
}

#[cfg(test)]
#[path = "records_tests.rs"]
mod tests;
