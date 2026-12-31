//! A records module from outside with a push plan of its own, in the place of a program's records form: one of our replacements, as `scripts/replacement_interface` makes it.
//! The case then runs as any other: the title's program on lists against this module.

use std::path::{Path, PathBuf};

use vesuvite_gpu_abi::push_plan::{RootKind, Side, StagePlan, Wanted, What, place_roots};
use serde_json::Value;

use super::super::translate::SPIRV_VAL_ENV;
use super::super::types::{Loops, StageRole};
use super::translate::Sets;

/// A module and its `.plan.json`, meant for one program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Own {
    pub program: u64,
    pub module: PathBuf,
    pub plan: PathBuf,
}

/// `<program>=<module>+<plan>`, separated by commas.
pub fn parse(said: &str) -> Result<Vec<Own>, String> {
    let one = |part: &str| {
        let (program, files) = part.split_once('=')?;
        let (module, plan) = files.split_once('+')?;
        let program = (program.len() == 16).then(|| u64::from_str_radix(program, 16).ok())??;
        (!module.is_empty() && !plan.is_empty()).then(|| Own { program, module: module.into(), plan: plan.into() })
    };
    said.split(',').map(|part| one(part).ok_or_else(|| format!("{part:?} is not <program, 16 digits>=<module>+<plan>"))).collect()
}

fn small<T: TryFrom<u64>>(of: &Value, field: &str) -> Result<T, String> {
    of[field].as_u64().and_then(|n| T::try_from(n).ok()).ok_or_else(|| format!("{field} is {}", of[field]))
}

/// The plan of `scripts/replacement_interface/records.py`. The places are worked out here again, and must be the file's.
pub fn plan(text: &str) -> Result<StagePlan, String> {
    let file: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    if file["side"] != "Compute" {
        return Err(format!("side {}: only compute programs", file["side"]));
    }
    let list = |field: &str| file[field].as_array().ok_or_else(|| format!("no {field}"));
    let root = |r: &Value| -> Result<_, String> {
        let kind = match r["kind"].as_str() {
            Some("Table") => RootKind::Table,
            Some("View") => RootKind::View,
            Some("Constants") => RootKind::Constants(small(r, "words")?),
            _ => return Err(format!("a root parameter of kind {}", r["kind"])),
        };
        Ok((small::<u8>(r, "slot")?, kind))
    };
    let word = |w: &Value| -> Result<_, String> {
        let what = match w["kind"].as_str() {
            Some("Slot") => What::Slot,
            Some("Constant") => What::Constant { end: small(w, "end")? },
            Some("Records") => What::Records,
            Some("TitleAddress") => What::TitleAddress,
            Some("CardAddress") => What::CardAddress,
            Some("Check") => What::Check { end: small(w, "end")? },
            _ => return Err(format!("a word of kind {}", w["kind"])),
        };
        Ok(Wanted { slot: small(w, "slot")?, entry: small(w, "entry")?, what })
    };
    let persistent = if file["persistent"].is_null() { None } else { Some(small(&file, "persistent")?) };
    let roots = place_roots(list("roots")?.iter().map(root).collect::<Result<Vec<_>, _>>()?).map_err(|e| format!("{e:?}"))?;
    let wanted = list("words")?.iter().map(word).collect::<Result<Vec<_>, _>>()?;
    let plan = StagePlan::seal(Side::Compute, roots, wanted, persistent, small(&file, "left_in_memory")?).map_err(|e| format!("{e:?}"))?;
    for r in list("roots")? {
        if !plan.roots.iter().any(|p| Ok(p.slot) == small(r, "slot") && Ok(p.at) == small(r, "at")) {
            return Err(format!("the file has root {r} at another place than {:?}", plan.roots));
        }
    }
    for w in list("words")? {
        let same = |p: &&vesuvite_gpu_abi::push_plan::PlanWord| Ok(p.slot) == small(w, "slot") && Ok(p.entry) == small(w, "entry") && w["kind"] == format!("{:?}", p.what.kind());
        if plan.words.iter().find(same).is_none_or(|p| Ok(p.at) != small(w, "at")) {
            return Err(format!("the file has word {w} at another place than the rules give"));
        }
    }
    Ok(plan)
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// The module in the place of `program`'s own in every case that has it, and how many those are.
fn stand_in(sets: &mut Sets, program: u64, words: &[u32], loops: Loops, plan: &StagePlan) -> Result<usize, String> {
    let mut cases = 0;
    for stage in sets.values_mut().flatten().flat_map(|set| &mut set.stages).filter(|s| s.shader_hash == program) {
        if stage.role != StageRole::Compute {
            return Err("not a compute program".into());
        }
        if stage.plan.roots != plan.roots {
            return Err(format!("root parameters {:?}, the title's {:?}", plan.roots, stage.plan.roots));
        }
        (stage.spirv_words, stage.plan, stage.loops) = (words.to_vec(), plan.clone(), loops);
        cases += 1;
    }
    if cases == 0 { Err("no case has a records form of this program".into()) } else { Ok(cases) }
}

/// Puts each module into the records form of its program. A program no case has, or one without a records form of its own to stand in for, is an error.
pub fn put(sets: &mut Sets, own: &[Own]) -> Result<(), String> {
    for o in own {
        let named = |e: String| format!("own records module of {:016x}: {e}", o.program);
        let words: Vec<u32> = read(&o.module).map_err(named)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes"))).collect();
        vesuvite_shader::spirv_val::validate_words(&words, SPIRV_VAL_ENV).map_err(|e| named(e.to_string()))?;
        let plan = plan(&String::from_utf8(read(&o.plan).map_err(named)?).map_err(|e| named(e.to_string()))?).map_err(named)?;
        let cases = stand_in(sets, o.program, &words, Loops::of_words(&words).map_err(named)?, &plan).map_err(named)?;
        println!("OWN RECORDS {:016x}: {} in {cases} cases, samplers and wave size stay the title's", o.program, o.module.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = r#"{"side":"Compute","roots":[{"slot":0,"kind":"Table","words":1,"at":4},{"slot":1,"kind":"Table","words":1,"at":5},{"slot":2,"kind":"Constants","words":2,"at":6}],
        "persistent":0,"left_in_memory":0,"words":[{"slot":0,"entry":99,"kind":"Check","end":236,"at":0},{"slot":1,"entry":1,"kind":"Slot","at":8},{"slot":1,"entry":3,"kind":"Constant","end":64,"at":9}]}"#;

    #[test]
    fn the_file_and_the_rules_give_one_plan() {
        let plan = plan(FILE).unwrap();
        assert_eq!((plan.persistent, plan.roots.len()), (Some(0), 3));
        assert_eq!(plan.words.iter().map(|w| (w.slot, w.entry, w.what, w.at)).collect::<Vec<_>>(), [(0, 99, What::Check { end: 236 }, 0), (1, 1, What::Slot, 8), (1, 3, What::Constant { end: 64 }, 9)]);
    }

    #[test]
    fn a_file_with_a_word_or_a_root_elsewhere_is_refused() {
        for (from, to) in [(r#""kind":"Slot","at":8"#, r#""kind":"Slot","at":9"#), (r#""words":2,"at":6"#, r#""words":2,"at":7"#), (r#""side":"Compute""#, r#""side":"Pixel""#), (r#""kind":"Slot""#, r#""kind":"Other""#), (r#""end":64,"#, "")] {
            let broken = FILE.replace(from, to);
            assert_ne!(broken, FILE);
            assert!(plan(&broken).is_err(), "{to}");
        }
    }

    #[test]
    fn a_program_needs_16_digits_and_two_files() {
        assert_eq!(parse("7c1419b5888b6d38=a.spv+b.json").unwrap(), [Own { program: 0x7c14_19b5_888b_6d38, module: "a.spv".into(), plan: "b.json".into() }]);
        for bad in ["7c1419b5=a.spv+b.json", "7c1419b5888b6d38=a.spv", "7c1419b5888b6d38=+b.json", ""] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_module_stands_in_for_its_own_program_alone() {
        use super::super::fixture::{set, stage, stage_plan};
        let ours = StagePlan::seal(Side::Compute, stage_plan(Side::Compute, None, &[]).roots, vec![Wanted { slot: 1, entry: 5, what: What::Slot }], None, 0).unwrap();
        let sets = |role, program| {
            let title = super::super::plan::RecordsStage { shader_hash: program, ..stage(role, stage_plan(Side::Compute, None, &[(0, 3, What::Slot)]), vec![1]) };
            Sets::from([(super::super::super::types::CaseId("a case".into()), Ok(set(vec![title]))), (super::super::super::types::CaseId("refused".into()), Err("no form".into()))])
        };
        let mut one = sets(StageRole::Compute, 7);
        assert_eq!(stand_in(&mut one, 7, &[2, 3], Loops { any: true, reported: false }, &ours), Ok(1));
        let now = &one.values().flatten().next().unwrap().stages[0];
        assert_eq!((&now.spirv_words[..], &now.plan), (&[2, 3][..], &ours));
        assert!(now.loops.any && !now.loops.reported, "its loops, not those of the title's module");
        assert!(stand_in(&mut sets(StageRole::Compute, 8), 7, &[2], Loops::default(), &ours).unwrap_err().contains("no case"));
        assert!(stand_in(&mut sets(StageRole::Mesh, 7), 7, &[2], Loops::default(), &ours).unwrap_err().contains("not a compute"));
        let two = plan(FILE).unwrap();
        assert!(stand_in(&mut sets(StageRole::Compute, 7), 7, &[2], Loops::default(), &two).unwrap_err().contains("root parameters"));
    }
}
