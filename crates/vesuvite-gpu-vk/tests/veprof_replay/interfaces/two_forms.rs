//! One of our replacements that exists for lists alone, against the title's own program on records: TWO FORMS. The title's runs in the game's form, ours in the old one, in which the game still draws it.
//!
//! The title's own lists run beside ours: where they equal the title's records, what ours gives else is not the form's doing.

use super::super::executor::bench_run::L2Flusher;
use super::super::executor::work_done::Counted;
use super::super::executor::{Start, run_plan_from};
use super::super::diff::TypedOutput;
use super::given::{Given, Timed};
use super::*;

/// How far two images are from each other in the numbers their format holds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Steps {
    pub texels: u64,
    pub texels_apart: u64,
    /// Texels by their largest channel's distance: 1, 2, 3 and more steps.
    pub by_distance: [u64; 4],
    /// The largest distance of each channel.
    pub largest: [u32; 4],
}

/// The numbers of a texel in steps of its format: neighbours differ by 1. `None` for a format nobody asked for yet.
fn channels(format: vk::Format, texel: u32) -> Option<[u32; 4]> {
    use vk::Format as F;
    Some(match format {
        F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32 => [texel & 0x3ff, texel >> 10 & 0x3ff, texel >> 20 & 0x3ff, texel >> 30],
        // Small floats without a sign: their bits stand in the order of their values.
        F::B10G11R11_UFLOAT_PACK32 => [texel & 0x7ff, texel >> 11 & 0x7ff, texel >> 22, 0],
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => texel.to_le_bytes().map(u32::from),
        _ => return None,
    })
}

pub fn steps(a: &TypedOutput, b: &TypedOutput) -> Option<Steps> {
    channels(a.format, 0)?;
    let mut out = Steps::default();
    let word = |w: &[u8]| u32::from_le_bytes(w.try_into().expect("4 bytes"));
    for (a4, b4) in a.bytes.chunks_exact(4).zip(b.bytes.chunks_exact(4)) {
        out.texels += 1;
        if a4 == b4 {
            continue;
        }
        let (x, y) = (channels(a.format, word(a4))?, channels(b.format, word(b4))?);
        let apart: [u32; 4] = std::array::from_fn(|i| x[i].abs_diff(y[i]));
        out.texels_apart += 1;
        for (most, d) in out.largest.iter_mut().zip(apart) {
            *most = (*most).max(d);
        }
        out.by_distance[(apart.into_iter().max().unwrap_or(0).clamp(1, 4) - 1) as usize] += 1;
    }
    Some(out)
}

/// Every output of `b` against `a`'s, one phrase each.
fn against(a: &RunOutput, b: &RunOutput) -> Vec<String> {
    let one = |(a, b): (&TypedOutput, &TypedOutput)| {
        if a.bytes == b.bytes {
            return format!("{}: equal, {} bytes", a.key, a.bytes.len());
        }
        let bytes = a.bytes.iter().zip(&b.bytes).filter(|(a, b)| a != b).count();
        match steps(a, b) {
            Some(s) => format!("{} {:?}: {} of {} texels apart; by 1, 2, 3, more steps {:?}; largest by channel {:?}", a.key, a.format, s.texels_apart, s.texels, s.by_distance, s.largest),
            None => format!("{} {:?}: DIFFERS in {bytes} of {} bytes", a.key, a.format, a.bytes.len()),
        }
    };
    if a.outputs.len() != b.outputs.len() {
        return vec![format!("{} outputs against {}", a.outputs.len(), b.outputs.len())];
    }
    a.outputs.iter().zip(&b.outputs).map(one).collect()
}

/// Both sides' pipelines, ours as the game links it over its descriptor buffer; nothing is submitted.
pub fn compile(on: On<'_>, given: &[Given], forms: &Forms) -> Result<(), String> {
    let lists_on = on.lists.ok_or("two forms need two devices")?;
    lists_on.set_binding(Binding::Game)?;
    build_as_bound(on.records, &forms.records)?;
    println!("MADE title_records | {} | {} | {}", forms.records.case_id, given::hashes(&forms.records), on.records.form_name());
    for (name, plan) in std::iter::once(("title_lists".to_owned(), forms.lists.clone())).chain(given::plans(given, forms)?) {
        build_as_bound(lists_on, &plan)?;
        println!("MADE {name} | {} | {} | {} | {}", plan.case_id, given::hashes(&plan), code_of(lists_on, &plan)?, lists_on.form_name());
    }
    // With the numbers of slots the game has on this card, so that the module is the game's to the byte.
    for (name, role, file) in given::replacements(given, forms) {
        let mut plan = forms.lists.clone();
        plan.heap_layout = plan.heap_layout.as_the_game_on_a_4090();
        given::put_replacement(&mut plan, role, &given::words_of(file)?, &forms.first_outputs)?;
        super::super::executor::engine_desc::store_on_lists(on.records, &plan)?;
        println!("STORED {name} | {} | {} | as the game has it on lists, for a comparison by name in its store", plan.case_id, given::hashes(&plan));
    }
    Ok(())
}

/// The title's records twice in the game's form, then its lists and every given module for lists twice in the old one, each against the title's records; `guard` asked behind each, the outputs into `folder`.
/// Then the times, where asked for, each side on its own device in turns of its own: they are times of two forms, and stand only for what each side costs in the game that draws it so.
pub fn run(on: On<'_>, given: &[Given], forms: &Forms, folder: Option<&Path>, timed: Option<Timed<'_>>, guard: &dyn Fn(&str)) -> Result<(), String> {
    let lists_on = on.lists.ok_or("two forms need two devices")?;
    lists_on.set_binding(Binding::Game)?;
    println!("TWO FORMS | {}", on.name());
    let twice = |name: &str, plan: &ReplayPlan| -> Result<[RunOutput; 2], String> {
        let dev = on.of(plan)?;
        let bundle = build_as_bound(dev, plan).map_err(|e| format!("{name}: {e}"))?;
        let once = || {
            let out = run_plan_from(dev, plan, &bundle, Start { depth: forms.depth.as_deref(), count: true, ..Start::default() }).map_err(|e| format!("{name}: {e}"))?;
            verdict::complaint(&out).map_or(Ok(out), |why| Err(format!("{name}: {why}")))
        };
        let runs = [once()?, once()?];
        for (i, o) in runs[0].outputs.iter().enumerate().take(folder.map_or(0, |_| usize::MAX)) {
            let to = folder.expect("a folder was named").join(format!("{name}.whole.{i}.bin"));
            std::fs::write(&to, &o.bytes).map_err(|e| format!("{}: {e}", to.display()))?;
        }
        let itself = difference(&runs[0].outputs, &runs[1].outputs).map_or("repeats".into(), |d| format!("DIFFERS FROM ITSELF: {d:?}"));
        println!("RAN {name} | {} | {:?} {} | {} of {} bytes written | {itself} | {}", given::hashes(plan), runs[0].shaded, Counted::on(dev, plan).name(), runs[0].written_bytes, runs[0].total_output_bytes, dev.form_name());
        guard(name);
        Ok(runs)
    };
    let title = twice("title_records", &forms.records)?;
    let nothing = verdict::empty(&title[0]);
    let mut lists = vec![("title_lists".to_owned(), forms.lists.clone())];
    lists.extend(given::plans(given, forms)?);
    if let Some((name, _)) = lists.iter().find(|(_, plan)| plan.records.is_some()) {
        return Err(format!("{name} is a module on records: it belongs to a comparison in the game's form alone"));
    }
    for (name, plan) in &lists {
        let runs = twice(name, plan)?;
        for said in against(&title[0], &runs[0]) {
            match nothing.as_ref().or(verdict::empty(&runs[0]).as_ref()) {
                Some(why) => println!("TWO FORMS {name} | NOTHING DRAWN OR WRITTEN, NOTHING COMPARED: {why} | {said}"),
                None => println!("TWO FORMS {name} against title_records | {said}"),
            }
        }
    }
    let Some(Timed { rows, .. }) = timed else { return Ok(()) };
    let mut flushers = (L2Flusher::new(on.records)?, L2Flusher::new(lists_on)?);
    let title: Vec<(&str, &ReplayPlan)> = vec![("title_records", &forms.records)];
    let ours: Vec<(&str, &ReplayPlan)> = lists.iter().skip(1).map(|(name, plan)| (name.as_str(), plan)).collect();
    let depth = forms.depth.as_deref();
    for turn in 0..2 {
        println!("TIMES OF TWO FORMS, turn {turn}: the title's in {}, ours in {}", on.records.form_name(), lists_on.form_name());
        for (dev, flusher, forms) in [(on.records, &mut flushers.0, &title), (lists_on, &mut flushers.1, &ours)] {
            if rows.is_empty() { in_turn::time(dev, flusher, forms, depth).map(drop)? } else { in_rows::time(dev, flusher, forms, depth, rows)? }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::super::diff::OutputClass;
    use super::*;

    fn image(format: vk::Format, texels: &[u32]) -> TypedOutput {
        TypedOutput { key: "color/0".into(), class: OutputClass::ColorAttachment, format, aspect: vk::ImageAspectFlags::COLOR, bytes: texels.iter().flat_map(|t| t.to_le_bytes()).collect() }
    }

    #[test]
    fn a_picture_is_told_in_steps_of_its_format() {
        let ten = |r: u32, g: u32, b: u32| r | g << 10 | b << 20 | 3 << 30;
        let f = vk::Format::A2B10G10R10_UNORM_PACK32;
        let seen = steps(&image(f, &[ten(5, 5, 5), ten(5, 5, 5), ten(0, 1023, 7), 0]), &image(f, &[ten(5, 5, 5), ten(5, 6, 4), ten(9, 1023, 7), 0])).unwrap();
        assert_eq!(seen, Steps { texels: 4, texels_apart: 2, by_distance: [1, 0, 0, 1], largest: [9, 1, 1, 0] });
        // A carry between two channels is one step in one of them and not a thousand.
        assert_eq!(steps(&image(f, &[ten(1023, 0, 0)]), &image(f, &[ten(1022, 0, 0)])).unwrap().largest, [1, 0, 0, 0]);
        assert_eq!(steps(&image(vk::Format::R32_UINT, &[1]), &image(vk::Format::R32_UINT, &[2])), None);
    }

    #[test]
    fn a_small_float_steps_through_its_bits() {
        let f = vk::Format::B10G11R11_UFLOAT_PACK32;
        assert_eq!(steps(&image(f, &[0x3c0]), &image(f, &[0x3bf])).unwrap().largest, [1, 0, 0, 0], "1.0 and the number below it");
    }
}
