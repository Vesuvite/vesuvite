//! Every module of a program timed behind different things that ran right before it: see `executor::before`.

use super::super::executor::bench_run::{L2Flusher, hold_ahead};
use super::super::executor::before::{Helpers, SharedImage, Step, time};
use super::*;

const PASSES: usize = 4;
/// Untimed and timed runs behind each step of a pass.
const RUNS: (usize, usize) = (2, 4);

/// `<8 digits of a program>:<image>@<part>+<image>...;<program>:...`: the images the pass before leaves in the L2, and which last part of their rows.
pub fn parse(said: &str) -> Result<Vec<(String, Vec<SharedImage>)>, String> {
    let image = |raw: &str| -> Option<SharedImage> {
        let (key, part) = raw.split_once('@').map_or((raw, "1"), |(k, p)| (k, p));
        let part: f64 = part.parse().ok()?;
        (!key.is_empty() && part > 0.0 && part <= 1.0).then(|| SharedImage { key: key.into(), part })
    };
    let one = |raw: &str| -> Option<(String, Vec<SharedImage>)> {
        let (program, images) = raw.split_once(':')?;
        let hex = program.len() == 8 && program.chars().all(|c| c.is_ascii_hexdigit());
        let images = images.split('+').map(image).collect::<Option<Vec<_>>>()?;
        hex.then(|| (program.to_owned(), images))
    };
    said.split(';').map(|raw| one(raw).ok_or_else(|| format!("{raw:?} is not <8 digits>:<image>@<part>+<image>"))).collect()
}

pub fn run(dev: &TargetDevice, flusher: &mut L2Flusher<'_>, given: &[given::Given], forms: &Forms, shared: &[(String, Vec<SharedImage>)]) -> Result<(), String> {
    dev.set_binding(Binding::chosen(Binding::Game)?)?;
    if forms.lists.stage_combo != StageCombo::Compute {
        return Err("only compute programs are timed behind a step".into());
    }
    let program = format!("{:016x}", forms.lists.stages.first().ok_or("a plan without stages")?.shader_hash);
    let near: &[SharedImage] = shared.iter().find(|(p, _)| program.starts_with(p.as_str())).map_or(&[], |(_, images)| images);
    println!("BEFORE {program} | shares with the pass before it: {}", if near.is_empty() { "nothing, so b does what c does".into() } else { format!("{near:?}") });
    let mut plans = vec![("lists".to_owned(), forms.lists.clone()), ("records".to_owned(), forms.records.clone())];
    plans.extend(given::plans(given, forms)?);
    let bundles = plans.iter().map(|(_, plan)| build_bench_pipeline(dev, plan, false)).collect::<Result<Vec<_>, _>>()?;
    let _held = hold_ahead(dev, in_turn::HELD_AHEAD_MIB)?;
    let helpers = Helpers::new(dev)?;
    let mut all: Vec<BTreeMap<Step, Vec<Duration>>> = vec![BTreeMap::new(); plans.len()];
    for pass in 0..PASSES {
        let _moved = hold_ahead(dev, in_turn::PASS_AHEAD_MIB * pass as u64)?;
        for form in (0..plans.len()).map(|i| (i + pass) % plans.len()) {
            let (name, plan) = &plans[form];
            let seconds = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
            let from = seconds();
            let (steps, said) = time(&helpers, flusher, plan, &bundles[form], near, RUNS, pass == 0).map_err(|e| format!("{name}: {e}"))?;
            let to = seconds();
            if pass == 0 {
                println!("BEFORE {program} | {name} | {said}");
            }
            for (step, spans) in steps {
                let ms: Vec<f64> = spans.iter().map(|d| d.as_secs_f64() * 1e3).collect();
                println!("PASS {pass} | {} | {name}__{} | from {from:.3} to {to:.3} | driver's analysis thread ran ms not asked | ms as it is {ms:.4?} | emptied []", plan.case_id, step.name());
                all[form].entry(step).or_default().extend(spans);
            }
        }
    }
    for ((name, _), steps) in plans.iter().zip(&all) {
        let medians: Vec<String> = steps.iter().map(|(step, spans)| format!("{} {:.4}", step.name(), pick_cost::spread(spans)[2] / 1e3)).collect();
        println!("BEFORE {program} | {name} | median ms | {}", medians.join(" | "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_images_a_program_shares_are_named_by_program_key_and_part() {
        let said = parse("df11dcd0:cs/table_srv/1/7@0.25+cs/table_srv/1/5;915ed81e:cs/table_srv/0/50").unwrap();
        let image = |key: &str, part| SharedImage { key: key.into(), part };
        assert_eq!(said, [("df11dcd0".into(), vec![image("cs/table_srv/1/7", 0.25), image("cs/table_srv/1/5", 1.0)]), ("915ed81e".into(), vec![image("cs/table_srv/0/50", 1.0)])]);
        for wrong in ["", "df11:a", "df11dcd0", "df11dcd0:", "df11dcd0:a@0", "df11dcd0:a@1.5", "df11dcd0:a+", "df11dcd0:a@x", "xf11dcd0:a"] {
            assert!(parse(wrong).is_err(), "{wrong:?}");
        }
    }
}
