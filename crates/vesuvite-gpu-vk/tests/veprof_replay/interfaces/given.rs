//! In the old form: modules from outside in the place of a program's own: each is compared with the program's lists; equal ones are timed in turn with each other.

use super::super::executor::bench_run::L2Flusher;
use super::super::executor::rows::Row;
use super::super::executor::{Start, run_plan_from};
use super::*;

#[derive(Clone, Debug)]
pub struct Given {
    pub name: String,
    records: bool,
    /// One of our replacements as the shader compiler left it: the layer's own rewriting puts it on lists.
    replacement: bool,
    role: StageRole,
    file: PathBuf,
}

impl Given {
    /// A name that begins with 8 digits of a program and `_` is meant for that program alone.
    fn is_for(&self, forms: &Forms) -> bool {
        let of = self.name.split_once('_').map(|(p, _)| p).filter(|p| p.len() == 8 && p.chars().all(|c| c.is_ascii_hexdigit()));
        of.is_none_or(|p| forms.lists.stages.iter().any(|s| format!("{:016x}", s.shader_hash).starts_with(p)))
    }
}

/// `<name>=<lists|records|ours>:<compute|mesh|vertex|pixel>:<file>`, separated by commas. A name is letters, digits and `_`.
pub fn parse(said: &str) -> Result<Vec<Given>, String> {
    let one = |part: &str| {
        let (name, rest) = part.split_once('=')?;
        let (form, rest) = rest.split_once(':')?;
        let (role, file) = rest.split_once(':')?;
        let role = match role {
            "compute" => StageRole::Compute,
            "mesh" => StageRole::Mesh,
            "vertex" => StageRole::Vertex,
            "pixel" => StageRole::Pixel,
            _ => return None,
        };
        let (records, replacement) = match form {
            "lists" => (false, false),
            "records" => (true, false),
            "ours" => (false, true),
            _ => return None,
        };
        let plain = !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        plain.then(|| Given { name: name.into(), records, replacement, role, file: file.into() })
    };
    said.split(',').map(|part| one(part).ok_or_else(|| format!("{part:?} is not <name>=<lists|records|ours>:<compute|mesh|vertex|pixel>:<file>"))).collect()
}

/// Puts a replacement in the place of the title's stage, on lists; a pixel stage takes its inputs where the stage before it puts them, by their names, as the layer links it.
pub fn put_replacement(plan: &mut ReplayPlan, role: StageRole, words: &[u32], first_outputs: &[vesuvite_shader::emit_spirv::IoSemantic]) -> Result<(), String> {
    let mut words = on_lists(words, role, plan.heap_layout)?;
    let env = super::super::translate::SPIRV_VAL_ENV;
    if role == StageRole::Pixel {
        let first = plan.stages.iter().find(|s| s.role != StageRole::Pixel).ok_or("a pixel program without a stage before it")?;
        if first_outputs.is_empty() {
            return Err("nobody said what the stage before the pixels hands on, so the replacement's inputs cannot be placed".into());
        }
        words = vesuvite_shader::emit_spirv::link_stage_io(&[], first_outputs, &words, &[]).map_err(|e| format!("linking it to the stage before: {e}"))?.unwrap_or(words);
        super::super::translate::check_stage_interface(&first.spirv_words, &words, first.role == StageRole::Mesh)?;
    }
    vesuvite_shader::spirv_val::validate_words(&words, env).map_err(|e| format!("the replacement: {e}"))?;
    plan.stages.iter_mut().find(|s| s.role == role).ok_or("the stage is there, it was found before").map_err(str::to_owned).and_then(|stage| put_words(stage, words))
}

/// The files of the replacements of a case, as they were given.
pub fn replacements<'g>(given: &'g [Given], forms: &'g Forms) -> impl Iterator<Item = (&'g str, StageRole, &'g Path)> {
    given.iter().filter(|g| g.replacement && g.is_for(forms)).map(|g| (g.name.as_str(), g.role, g.file.as_path()))
}

/// A replacement as the layer hands it to the driver (`shader_replace::load` and its heap limits): the engine's own rewriting, then this case's numbers of slots in the place of the build's.
fn on_lists(words: &[u32], role: StageRole, heap: super::super::types::ReplayHeapLayout) -> Result<Vec<u32>, String> {
    let stage = match role {
        StageRole::Pixel => vesuvite_shader::native::HwStage::Ps,
        StageRole::Compute => vesuvite_shader::native::HwStage::Cs,
        other => return Err(format!("no replacement of a {other:?} program is on lists")),
    };
    let mut out = vesuvite_shader::emit_spirv::remap_dxc_spirv(words, stage).map_err(|e| format!("the layer's rewriting refuses it: {e}"))?;
    limit_slots(&mut out, [heap.title_limit + 1, heap.title_limit, heap.view_null]);
    Ok(out)
}

/// The build's slot of the view heap, end of the title's slots and null slot (`view_heap_layout.hlsli`), in this order.
const SLOTS_OF_THE_BUILD: [u32; 3] = [606_783, 606_782, 999_999];

fn limit_slots(words: &mut [u32], ours: [u32; 3]) {
    const OP_TYPE_INT: u32 = 21;
    const OP_CONSTANT: u32 = 43;
    let (mut unsigned, mut at) = (BTreeSet::new(), 5);
    while at < words.len() {
        let (op, len) = (words[at] & 0xffff, (words[at] >> 16) as usize);
        if len == 0 || at + len > words.len() {
            return;
        }
        if op == OP_TYPE_INT && len == 4 && words[at + 2..at + 4] == [32, 0] {
            unsigned.insert(words[at + 1]);
        } else if op == OP_CONSTANT && len == 4 && unsigned.contains(&words[at + 1])
            && let Some(which) = SLOTS_OF_THE_BUILD.iter().position(|&s| s == words[at + 3])
        {
            words[at + 3] = ours[which];
        }
        at += len;
    }
}

pub fn words_of(file: &Path) -> Result<Vec<u32>, String> {
    let bytes = std::fs::read(file).map_err(|e| format!("{}: {e}", file.display()))?;
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes"))).collect())
}

/// The plan of its form for every given module, its words in the place of the program's own.
pub fn plans(given: &[Given], forms: &Forms) -> Result<Vec<(String, ReplayPlan)>, String> {
    let one = |g: &Given| -> Result<(String, ReplayPlan), String> {
        let mut plan = if g.records { &forms.records } else { &forms.lists }.clone();
        let words = words_of(&g.file)?;
        if g.replacement {
            put_replacement(&mut plan, g.role, &words, &forms.first_outputs)?;
            return Ok((g.name.clone(), plan));
        }
        let stage = plan.stages.iter_mut().find(|s| s.role == g.role).ok_or_else(|| format!("the work has no {:?} stage", g.role))?;
        put_words(stage, words)?;
        vesuvite_shader::spirv_val::validate_words(&stage.spirv_words, super::super::translate::SPIRV_VAL_ENV).map_err(|e| format!("{}: {e}", g.file.display()))?;
        Ok((g.name.clone(), plan))
    };
    let plans: Vec<(String, ReplayPlan)> = given.iter().filter(|g| g.is_for(forms)).map(|g| one(g).map_err(|e| format!("{}: {e}", g.name))).collect::<Result<_, _>>()?;
    let own = [("the program's lists", &forms.lists), ("the program's records", &forms.records)];
    for (name, _) in own.into_iter().chain(plans.iter().map(|(name, plan)| (name.as_str(), plan))).filter(|(_, plan)| !plan.loops_watched()) {
        println!("LOOPS NOT WATCHED in {name}: where its outputs are called equal below, a loop cut off alike in both would not show");
    }
    Ok(plans)
}

/// A module from outside in the place of a stage's own, with what is known of its own loops.
fn put_words(stage: &mut super::super::types::TranslatedStageModule, words: Vec<u32>) -> Result<(), String> {
    stage.set_loops(super::super::types::Loops::of_words(&words)?);
    stage.spirv_words = words;
    Ok(())
}

/// The game's form has no lists.
pub fn only_records(given: &[Given]) -> Result<(), String> {
    match given.iter().find(|g| !g.records) {
        Some(g) => Err(format!("{} is a module for lists, which have no place in the game's form", g.name)),
        None => Ok(()),
    }
}

pub fn hashes(plan: &ReplayPlan) -> String {
    plan.stages.iter().map(|s| format!("{:?} blake3 {}", s.role, checked::hash(&s.spirv_words))).collect::<Vec<_>>().join(" ")
}

/// Follows the given records modules' reads by address on the CPU; none may be wild. The lists' descriptors keep their reads inside.
pub fn check(given: &[Given], forms: &Forms) -> Result<(), String> {
    for (g, (name, plan)) in given.iter().filter(|g| g.is_for(forms)).zip(plans(given, forms)?) {
        if !g.records {
            println!("GIVEN {name} | {} | a form of the lists, nothing to follow", hashes(&plan));
            continue;
        }
        let seen = reach(&plan, REACH_TIME).map_err(|e| format!("{name}: {e}"))?;
        println!("GIVEN {name} | {} | {seen:?}", hashes(&plan));
        if let Reach::Wild(why) = seen {
            return Err(format!("{name} is WILD: {why}"));
        }
    }
    Ok(())
}

pub fn compile(dev: &TargetDevice, given: &[Given], forms: &Forms) -> Result<(), String> {
    dev.set_binding(Binding::chosen(Binding::Game)?)?;
    for (name, plan) in plans(given, forms)? {
        println!("GIVEN {name} | {}", code_of(dev, &plan)?);
        build_as_bound(dev, &plan)?;
        for alone in writers::alone(forms, &name, &plan)? {
            build_as_bound(dev, &alone)?;
        }
    }
    for alone in writers::alone(forms, "lists", &forms.lists)? {
        build_as_bound(dev, &alone)?;
    }
    build_as_bound(dev, &forms.records)?;
    build_as_bound(dev, &forms.lists).map(drop)
}

/// The machine code of every given module in the program's pipeline, as the game makes it; nothing is submitted.
pub fn code(dev: &TargetDevice, given: &[Given], forms: &Forms, folder: &Path) -> Result<(), String> {
    dev.set_binding(Binding::chosen(Binding::Game)?)?;
    let plans = plans(given, forms)?;
    if plans.is_empty() {
        return Err("no given module is meant for this program".into());
    }
    for (name, plan) in plans {
        machine_code::write_plan(dev, &name, &plan, folder)?;
        println!("GIVEN {name} | {} | machine code in {}", hashes(&plan), folder.display());
    }
    Ok(())
}

/// What is timed behind the comparison.
#[derive(Clone, Copy)]
pub struct Timed<'a> {
    /// Empty: one draw or dispatch a pass.
    pub rows: &'a [Row],
    /// Timed although their outputs differ.
    pub differing: &'a BTreeSet<String>,
}

/// One run of each against the program's own module of the same interface (its lists where it races for texels), its outputs into `folder` and `guard` asked behind it.
/// Then, where `timed`, the passes of the equal ones in turn. One that differs is left out unless its name is asked for; both is said. A lists module is also held against the program's records, which decide where today's lists are the faulty ones.
pub fn run(dev: &TargetDevice, flusher: &mut L2Flusher<'_>, given: &[Given], forms: &Forms, folder: Option<&Path>, timed: Option<Timed<'_>>, guard: &dyn Fn(&str)) -> Result<(), String> {
    dev.set_binding(Binding::chosen(Binding::Game)?)?;
    let ran = |name: &str, plan: &ReplayPlan| -> Result<_, String> {
        let bundle = build_as_bound(dev, plan)?;
        let out = run_plan_from(dev, plan, &bundle, Start { depth: forms.depth.as_deref(), ..Start::default() })?;
        for (i, o) in out.outputs.iter().enumerate().take(folder.map_or(0, |_| usize::MAX)) {
            let to = folder.expect("a folder was named").join(format!("{name}.whole.{i}.bin"));
            std::fs::write(&to, &o.bytes).map_err(|e| format!("{}: {e}", to.display()))?;
        }
        if out.loop_report_zero && out.faults_zero { Ok(out.outputs) } else { Err(format!("{name}: loop caps or faults")) }
    };
    let own = ran("own_lists", &forms.lists)?;
    // A program that races for texels differs from itself; with one writer at a time it does not.
    let alone = |name: &str, plan: &ReplayPlan| writers::alone(forms, name, plan)?.iter().map(|p| ran(name, p)).collect::<Result<Vec<_>, String>>();
    let own_alone = alone("lists_one_writer", &forms.lists)?;
    if own_alone.is_empty() && difference(&own, &ran("own_lists", &forms.lists)?).is_some() {
        let why = "the program's lists differ from themselves, and no rule for one writer is known for it: one-program.sh judges it by groups";
        // Without times the outputs in the folder are what was asked for: a module the driver spoils differs from itself, too.
        // Times of the named are wanted all the same.
        if folder.is_none() || timed.is_some_and(|t| t.differing.is_empty()) {
            return Err(why.into());
        }
        println!("WARNING: {why}; what is said below about equal lists means nothing, compare the files");
    }
    let plans = plans(given, forms)?;
    let own_records = if own_alone.is_empty() && plans.iter().any(|(_, plan)| plan.records.is_some()) {
        let records = ran("own_records", &forms.records)?;
        println!("GIVEN own records | {}", difference(&own, &records).map_or("equal to the program's lists".into(), |d| format!("DIFFER from the program's lists: {d:?}")));
        guard("own_records");
        Some(records)
    } else {
        None
    };
    let mut to_time = Vec::new();
    for (name, plan) in &plans {
        let (like, against) = match &own_records {
            Some(records) if plan.records.is_some() => ("records", records),
            _ => ("lists", &own),
        };
        let apart = if own_alone.is_empty() {
            let out = ran(name, plan)?;
            if let (Some(records), "lists") = (&own_records, like) {
                println!("JUDGED {name} | {}", difference(records, &out).map_or("EQUAL to the program's records".into(), |d| format!("NOT equal to the program's records: {d:?}")));
            }
            difference(against, &out)
        } else {
            own_alone.iter().zip(alone(&format!("{name}_one_writer"), plan)?).find_map(|(a, b)| difference(a, &b))
        };
        guard(name);
        let named = timed.is_some_and(|t| t.differing.contains(name));
        if apart.is_none() || named {
            to_time.push((name.as_str(), plan));
        }
        if apart.is_some() && timed.is_some() {
            println!("{} {name}: its outputs differ", if named { "TIMED ALL THE SAME" } else { "NOT TIMED" });
        }
        let bytes: usize = own.iter().map(|o| o.bytes.len()).sum();
        println!("GIVEN {name} | {} | {bytes} bytes | {}", hashes(plan), apart.map_or(if own_alone.is_empty() { format!("equal to the program's {like}") } else { format!("equal to the program's lists in each of {} modules with one writer", own_alone.len()) }, |d| format!("DIFFERS from the program's {like}: {d:?}")));
    }
    let Some(Timed { rows, .. }) = timed else { return Ok(()) };
    if to_time.is_empty() {
        return Err("every given module differs, so nothing is timed".into());
    }
    let depth = forms.depth.as_deref();
    if rows.is_empty() { in_turn::time(dev, flusher, &to_time, depth).map(drop) } else { in_rows::time(dev, flusher, &to_time, depth, rows) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_replacement_gets_the_slots_of_the_case() {
        let int = |id: u32, signed: u32| [4 << 16 | 21, id, 32, signed];
        let constant = |ty: u32, id: u32, value: u32| [4 << 16 | 43, ty, id, value];
        let mut words = [[0; 5].as_slice(), &int(1, 0), &int(2, 1), &constant(1, 3, 999_999), &constant(1, 4, 606_783), &constant(2, 5, 999_999), &constant(1, 6, 606_782), &constant(1, 7, 12)].concat();
        limit_slots(&mut words, [101, 100, 200]);
        let values: Vec<u32> = words[5..].chunks(4).filter(|c| c[0] & 0xffff == 43).map(|c| c[3]).collect();
        assert_eq!(values, [200, 101, 999_999, 100, 12], "only unsigned numbers are slots");
        let given = parse("ours=ours:pixel:/a.spv").unwrap();
        assert!(given[0].replacement && !given[0].records && only_records(&given).is_err());
    }

    #[test]
    fn a_given_module_names_itself_its_form_its_stage_and_its_file() {
        let given = parse("lists_new=lists:compute:/a/b.spv,wide=records:pixel:/c.spv").unwrap();
        let said: Vec<_> = given.iter().map(|g| (g.name.as_str(), g.records, g.role, g.file.to_str().unwrap())).collect();
        assert_eq!(said, [("lists_new", false, StageRole::Compute, "/a/b.spv"), ("wide", true, StageRole::Pixel, "/c.spv")]);
        for wrong in ["", "a", "a=b", "a=lists:/c", "a=other:mesh:/c", "a=lists:hull:/c", "=lists:mesh:/c", "a-b=lists:mesh:/c", "a=lists:mesh:/c,"] {
            assert!(parse(wrong).is_err(), "{wrong:?}");
        }
    }
}
