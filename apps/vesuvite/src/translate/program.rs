use super::*;

/// Translates exactly the frozen `(program index, stage)` pairs of one container through V2.
pub(super) fn translate_frozen(
    container: &[u8],
    programs: &[NativeProgram],
    frozen: &[(u32, HwStage)],
    dxil: &Digest,
    selector: &Selector,
    example: &dyn Fn() -> String,
    t: &mut Tally,
    checks: &Checks,
) {
    for &(program, stage) in frozen {
        let key = EntryKey { dxil: *dxil, program, stage };
        let Some(p) = programs.get(program as usize).filter(|p| p.stage == stage) else {
            let reason = format!("input changed: program {program} is no {stage:?} program");
            fail_entry(t, key, reason, || format!("{} {stage:?} #{program}", example()));
            continue;
        };
        let label = || format!("{} {:?} #{program}", example(), p.stage);
        translate_v2(container, p, key, selector, &label, t, checks);
    }
}

pub(super) fn fail_entry(
    t: &mut Tally,
    key: EntryKey,
    reason: String,
    example: impl FnOnce() -> String,
) {
    t.fail(reason.clone(), example);
    t.record(key, Row { compiler: CompilerProvenance::V2, outcome: Outcome::Failed(reason) });
}

fn translate_v2(
    container: &[u8],
    p: &NativeProgram,
    key: EntryKey,
    selector: &Selector,
    label: &dyn Fn() -> String,
    t: &mut Tally,
    checks: &Checks,
) {
    let _zone = vesuvite_tracy::zone!("translate program (v2)", "{:?}", p.stage);
    let mut one = Tally { list: t.list, ..Tally::default() };
    one.programs += 1;
    *counter(&mut one, p.stage, 0) += 1;
    let row = match vesuvite_shader::translate_raw_selected(container, p, &selector.options()) {
        Ok(s) if s.compiler == CompilerProvenance::V2 && s.translation_identity.is_some() => {
            *counter(&mut one, p.stage, 1) += 1;
            check_spirv(&s.translated.shader, &mut one, checks, label);
            let outcome = if let Some((reason, _)) = one.failed.iter().next() {
                Outcome::Failed(reason.clone())
            } else if checks.spirv_val.is_some() && *counter(&mut one, p.stage, 2) == 1 {
                Outcome::Validated
            } else {
                Outcome::Emitted
            };
            Row { compiler: s.compiler, outcome }
        }
        Ok(s) => {
            let reason = format!(
                "selected V2 but got {:?} (identity {})",
                s.compiler,
                if s.translation_identity.is_some() { "present" } else { "absent" }
            );
            one.fail(reason.clone(), label);
            Row { compiler: s.compiler, outcome: Outcome::Failed(reason) }
        }
        Err(e) => {
            let reason = e.to_string();
            one.fail(reason.clone(), label);
            Row { compiler: e.compiler, outcome: Outcome::Failed(reason) }
        }
    };
    t.merge(one);
    t.record(key, row);
}
