//! Whether a case writes the same whatever way its descriptors are bound: plain sets against the game's descriptor buffer, for both forms.

use super::super::executor::game_set::Binding;
use super::verdict::{complaint, difference};
use super::*;

/// Both forms, or each of their modules with one writer where the program races for texels.
fn plans(forms: &Forms) -> Result<Vec<(String, [ReplayPlan; 2])>, String> {
    match writers::race(forms) {
        None => Ok(vec![(String::new(), [forms.lists.clone(), forms.records.clone()])]),
        Some(race) => (0..race.block * race.block).map(|place| Ok((format!(", writer {place}"), writers::plans(forms, race, place)?))).collect(),
    }
}

fn twice(dev: &TargetDevice, plan: &ReplayPlan, depth: Option<&[u8]>, binding: Binding) -> Result<[RunOutput; 2], String> {
    dev.set_binding(binding)?;
    let bundle = build_as_bound(dev, plan)?;
    let once = || run_plan_from(dev, plan, &bundle, Start { depth, count: true, ..Start::default() });
    Ok([once()?, once()?])
}

/// One line a form. `Err` where a run failed or anything differs, with the same lines.
pub fn compare(dev: &TargetDevice, forms: &Forms) -> Result<String, String> {
    let (mut said, mut wrong) = (String::new(), false);
    for (which, plans) in plans(forms)? {
        for (form, plan) in ["lists", "records"].into_iter().zip(&plans) {
            let runs = Binding::ALL.map(|binding| twice(dev, plan, forms.depth.as_deref(), binding).map_err(|e| format!("{form}{which}, {}: {e}", binding.name())));
            dev.set_binding(Binding::Sets)?;
            let [sets, game] = runs;
            let (sets, game) = (sets?, game?);
            let own = difference(&sets[0].outputs, &sets[1].outputs);
            let other = game.iter().find_map(|g| difference(&sets[0].outputs, &g.outputs));
            let what = match (sets.iter().chain(&game).find_map(complaint), own, other) {
                (Some(why), ..) => format!("FAILED: {why}"),
                (_, Some(d), _) => format!("UNSETTLED: plain sets differ from themselves, {d:?}"),
                (.., Some(d)) => format!("DIFFERS: {d:?}"),
                _ => "equal".into(),
            };
            wrong |= what != "equal";
            said += &format!("{form}{which} | plain sets against the game's binding: {what} | {} bytes written, {:?} and {:?} invocations of the last stage\n", sets[0].written_bytes, sets[0].shaded, game[0].shaded);
        }
    }
    if wrong { Err(said) } else { Ok(said) }
}

/// Every pipeline of `compare` into the cache.
pub fn compile(dev: &TargetDevice, forms: &Forms) -> Result<(), String> {
    let made = plans(forms).and_then(|all| {
        for binding in Binding::ALL {
            dev.set_binding(binding)?;
            for plan in all.iter().flat_map(|(_, plans)| plans) {
                build_as_bound(dev, plan)?;
            }
        }
        Ok(())
    });
    dev.set_binding(Binding::Sets)?;
    made
}
