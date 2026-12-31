//! What a draw's mesh or vertex stage hands on, output by output, and the pictures it makes: lists, records, and records with the pick check, each written to files for a comparison outside.

use super::super::executor::tap_run::TapBuffer;
use super::super::executor::{RunOutput, Start, run_plan_from};
use super::super::position::tap::{TapRows, output_variables, tap};
use super::super::position::tap_rows;
use super::*;

/// The pictures alone, lists and records in the game's binding, from the pipelines the compile mode left; one folder a case.
pub fn pictures(dev: &TargetDevice, forms: &Forms, folder: &Path) -> Result<(), String> {
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    dev.set_binding(Binding::chosen(Binding::Game)?)?;
    let mut lists: Option<RunOutput> = None;
    for (form, plan) in [("lists", &forms.lists), ("records", &forms.records)] {
        let bundle = build_as_bound(dev, plan).map_err(|e| format!("{form}: {e}"))?;
        let out = run_plan_from(dev, plan, &bundle, Start { depth: forms.depth.as_deref(), count: true, ..Start::default() }).map_err(|e| format!("{form}: {e}"))?;
        if !out.loop_report_zero || !out.faults_zero {
            return Err(format!("{form}: loop caps or faults"));
        }
        keep(folder, &format!("{form}.whole"), &out)?;
        let against = lists.as_ref().map_or("the first".into(), |f| difference(&f.outputs, &out.outputs).map_or("equal to the lists".into(), |d| format!("DIFFERS from the lists: {d:?}")));
        println!("PICTURE {form} | {} | {:?} pixels, {:?} triangles into and out of clipping | {against}", plan.case_id, out.shaded, out.clipped);
        lists.get_or_insert(out);
    }
    Ok(())
}

/// Every output of `out` as `<name>.<i>.bin` and what each is in `<name>.txt`.
fn keep(folder: &Path, name: &str, out: &RunOutput) -> Result<(), String> {
    let put = |name: &str, bytes: &[u8]| std::fs::write(folder.join(name), bytes).map_err(|e| format!("{name}: {e}"));
    for (i, o) in out.outputs.iter().enumerate() {
        put(&format!("{name}.{i}.bin"), &o.bytes)?;
    }
    let what: Vec<String> = out.outputs.iter().map(|o| format!("{} {:?} {:?} {} bytes", o.key, o.format, o.aspect, o.bytes.len())).collect();
    put(&format!("{name}.txt"), (what.join("\n") + "\n").as_bytes())
}

/// `plan` with every store to its output `var` written to `buffer` as well.
fn tapped(plan: &ReplayPlan, stage: usize, rows: TapRows, var: u32, buffer: &TapBuffer<'_>) -> Result<ReplayPlan, String> {
    let mut tapped = plan.clone();
    tapped.stages[stage].spirv_words = tap(&plan.stages[stage].spirv_words, matches!(rows, TapRows::Mesh { .. }), rows, buffer.va(), Some(var))?;
    vesuvite_shader::spirv_val::validate_words(&tapped.stages[stage].spirv_words, super::super::translate::SPIRV_VAL_ENV).map_err(|e| format!("tapped module: {e}"))?;
    Ok(tapped)
}

/// The machine code of what [`write`] runs for the outputs `only`, both forms; nothing is submitted.
pub fn code(dev: &TargetDevice, forms: &Forms, only: &[String], folder: &Path) -> Result<(), String> {
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    dev.set_binding(Binding::chosen(Binding::Game)?)?;
    for (form, plan) in [("lists", &forms.lists), ("records", &forms.records)] {
        let rows = tap_rows(plan)?;
        let stage = plan.stages.iter().position(|s| s.role != StageRole::Pixel).ok_or("no first stage")?;
        for (name, var) in output_variables(&plan.stages[stage].spirv_words)?.into_iter().filter(|(name, _)| only.contains(name)) {
            let buffer = TapBuffer::new(dev, rows.bytes().ok_or("rows overflow")?)?;
            machine_code::write_plan(dev, &format!("{form}.{name}.tapped"), &tapped(plan, stage, rows, var, &buffer)?, folder)?;
            println!("CODE {form} | {name} | the program with the store to {:#x}", buffer.va());
        }
    }
    Ok(())
}

/// `plain` has the records form without the check, `checked` with it, which runs only where it was asked for. Bound and linked as `dev`'s settings say, by default as in the game.
/// `only` names the outputs wanted (see `output_variables`); empty is all. Every line is said at once: a turn that ends on time keeps what it has.
pub fn write(dev: &TargetDevice, plain: &Forms, checked: Option<&Forms>, only: &[String], folder: &Path) -> Result<(), String> {
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    dev.set_binding(Binding::chosen(Binding::Game)?)?;
    let put = |name: &str, bytes: &[u8]| std::fs::write(folder.join(name), bytes).map_err(|e| format!("{name}: {e}"));
    let start = Start { depth: plain.depth.as_deref(), count: true, ..Start::default() };
    let ran = |plan: &ReplayPlan| -> Result<RunOutput, String> {
        let out = run_plan_from(dev, plan, &*build_as_bound(dev, plan)?, start)?;
        if out.loop_report_zero && out.faults_zero { Ok(out) } else { Err("loop caps or faults".into()) }
    };
    let bound = format!("{}, {}", dev.binding().name(), if draws_linked(dev, &plain.lists)? { "linked from libraries" } else { "built whole" });
    let mut forms = vec![("lists", &plain.lists), ("records", &plain.records)];
    forms.extend(checked.map(|c| ("checked", &c.records)));
    let mut first: Option<RunOutput> = None;
    for &(form, plan) in &forms {
        let out = ran(plan).map_err(|e| format!("{form}: {e}"))?;
        keep(folder, &format!("{form}.whole"), &out)?;
        let against = first.as_ref().map_or("the first".into(), |f| difference(&f.outputs, &out.outputs).map_or("equal to the lists".into(), |d| format!("DIFFERS from the lists: {d:?}")));
        println!("PICTURE {form} | {bound} | {:?} pixels, {:?} triangles into and out of clipping | {against}", out.shaded, out.clipped);
        first.get_or_insert(out);
    }
    for (form, plan) in forms {
        for s in &plan.stages {
            let bytes: Vec<u8> = s.spirv_words.iter().flat_map(|w| w.to_le_bytes()).collect();
            put(&format!("{form}.{:?}.{:016x}.spv", s.role, s.shader_hash), &bytes)?;
        }
        let rows = tap_rows(plan)?;
        let stage = plan.stages.iter().position(|s| s.role != StageRole::Pixel).ok_or("no first stage")?;
        let outputs = output_variables(&plan.stages[stage].spirv_words)?;
        if let Some(missing) = only.iter().find(|o| !outputs.iter().any(|(name, _)| name == *o)) {
            return Err(format!("{form}: no output {missing:?} among {:?}", outputs.iter().map(|o| &o.0).collect::<Vec<_>>()));
        }
        for (name, var) in outputs.into_iter().filter(|(name, _)| only.is_empty() || only.contains(name)) {
            let one = || -> Result<String, String> {
                let buffer = TapBuffer::new(dev, rows.bytes().ok_or("rows overflow")?)?;
                let tapped = tapped(plan, stage, rows, var, &buffer)?;
                // The store changes the machine code: the module is kept, so that its code can be made and looked at without the card.
                put(&format!("{form}.{name}.tapped.spv"), &tapped.stages[stage].spirv_words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())?;
                let out = ran(&tapped)?;
                let words = buffer.words()?;
                put(&format!("{form}.{name}.u32"), &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())?;
                Ok(format!("{} words, {} outside the rows, {:?} pixels", words.len(), words[0], out.shaded))
            };
            println!("OUTPUT {form} | {name} | {rows:?} | {}", one().unwrap_or_else(|e| format!("NOT TAPPED: {e}")));
        }
    }
    Ok(())
}
