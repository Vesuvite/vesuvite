//! In which form a turn runs: the game's, asked of the engine, unless the old one is named; and what each may be asked.

use super::*;

/// `game` (default) or `old`. The old form binds plain sets or a descriptor buffer of the replay's own and makes compute pipelines: neither its machine code nor its times are the game's.
const ENV_FORM: &str = "VSV_VEPROF_FORM";
/// `1`: the program's lists, in the old form on a second device, against its records in the game's form; in the mode given also our replacements for lists (`<name>=ours:<stage>:<file>`), whose times stand for the old form in which the game draws them. All of it says TWO FORMS.
const ENV_TWO_FORMS: &str = "VSV_INTERFACES_TWO_FORMS";
/// The folder for the driver binaries of a turn in the game's form, one of the replay's own; without it `<results>.store`.
const ENV_STORE: &str = "VSV_VEPROF_STORE";
/// Settings that mean something in the old form alone.
const OF_THE_OLD: [&str; 3] = ["VSV_VEPROF_BINDING", "VSV_VEPROF_DRAWS", "VSV_VEPROF_MESH_QUERIES"];
/// What a case says that was never on a card.
pub const NONE_RAN: &str = "no form: nothing ran";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Chosen {
    Game { store: PathBuf, two_forms: bool },
    Old,
}

impl Chosen {
    pub fn parse(get: impl Fn(&str) -> Option<String>, mode: Mode, timed: bool, out: &Path) -> Result<Self, String> {
        let two_forms = match get(ENV_TWO_FORMS).as_deref() {
            None | Some("0") => false,
            Some("1") => true,
            Some(other) => return Err(format!("{ENV_TWO_FORMS} is 0 or 1, got {other:?}")),
        };
        match get(ENV_FORM).as_deref() {
            None | Some("game") => {}
            Some("old") if two_forms => return Err(format!("{ENV_TWO_FORMS} compares the old form with the game's, and {ENV_FORM} asks for the old one alone")),
            Some("old") => return Ok(Self::Old),
            Some(other) => return Err(format!("{ENV_FORM} is game or old, got {other:?}")),
        }
        if let Some(name) = OF_THE_OLD.iter().find(|name| get(name).is_some()) {
            return Err(format!("{name} belongs to the old form ({ENV_FORM}=old); in the game's form the engine decides"));
        }
        if !matches!(mode, Mode::Run | Mode::Admit | Mode::Compile | Mode::Given | Mode::Report) {
            return Err(format!("the mode {mode:?} is there in the old form alone: {ENV_FORM}=old runs it, and its results say so"));
        }
        if two_forms && !(mode == Mode::Run && !timed || matches!(mode, Mode::Given | Mode::Compile | Mode::Admit)) {
            return Err(format!("{ENV_TWO_FORMS} compares outputs; times of two forms are taken only of one of our replacements, in the mode given"));
        }
        let store = get(ENV_STORE).map_or_else(|| out.with_extension("store"), PathBuf::from);
        Ok(Self::Game { store, two_forms })
    }
}

/// What the modules of a turn have that the game's have not.
pub fn modules(loop_report: bool, check: CheckPicks) -> &'static str {
    match (loop_report, check.any()) {
        (false, false) => "",
        (true, false) => ", its modules with the loop report",
        (false, true) => ", its modules with the check of picks",
        (true, true) => ", its modules with the loop report and the check of picks",
    }
}

/// The devices of a turn: `lists` runs the programs on lists, if any do.
#[derive(Clone, Copy)]
pub struct On<'d> {
    pub lists: Option<&'d TargetDevice>,
    pub records: &'d TargetDevice,
}

impl<'d> On<'d> {
    pub fn of(self, plan: &ReplayPlan) -> Result<&'d TargetDevice, String> {
        if plan.records.is_some() { Ok(self.records) } else { self.lists.ok_or_else(|| format!("a program on lists runs only in the old form, beside the game's with {ENV_TWO_FORMS}=1")) }
    }

    /// Of everything this turn finds out.
    pub fn name(self) -> String {
        match self.lists {
            Some(lists) if lists.form_name() != self.records.form_name() => format!("TWO FORMS: lists in the {}; records in {}", lists.form_name(), self.records.form_name()),
            _ => self.records.form_name(),
        }
    }
}

/// Whether results of the form `a` may stand beside those of `b`. Results from before the forms were said are of the old one.
fn same(a: &str, b: &str) -> bool {
    let old = |s: &str| s.is_empty() || s.starts_with(super::super::executor::game_set::OLD_FORM);
    a == b || old(a) && old(b)
}

/// Refuses results of another form than `now` (or, without it, of two forms) in one file: no summary, order of work or comparison may mix them.
pub fn check<'l>(lines: impl IntoIterator<Item = &'l Line>, now: Option<&str>) -> Result<(), String> {
    let mut first = now.map(|now| (now, "this turn"));
    for line in lines.into_iter().filter(|l| !matches!(l.verdict, Verdict::NotRun { .. })) {
        match first {
            None => first = Some((&line.form, &line.case)),
            Some((form, _)) if same(form, &line.form) => {}
            Some((form, of)) => {
                let name = |form: &str| if form.is_empty() { "a form that was not said, so the old one".to_owned() } else { form.to_owned() };
                return Err(format!("REFUSED, two forms: {of} is of {}, {} of {}; take another file of results", name(form), line.case, name(&line.form)));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chosen(set: &[(&str, &str)], mode: Mode, timed: bool) -> Result<Chosen, String> {
        Chosen::parse(|name| set.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).to_owned()), mode, timed, Path::new("/r/a.jsonl"))
    }

    #[test]
    fn the_games_form_is_the_rule_and_the_old_one_must_be_named() {
        let game = |two_forms| Ok(Chosen::Game { store: "/r/a.store".into(), two_forms });
        for mode in [Mode::Run, Mode::Compile, Mode::Given, Mode::Admit] {
            assert_eq!(chosen(&[], mode, true), game(false));
        }
        assert_eq!(chosen(&[(ENV_STORE, "/own")], Mode::Run, false), Ok(Chosen::Game { store: "/own".into(), two_forms: false }));
        assert_eq!(chosen(&[(ENV_TWO_FORMS, "1")], Mode::Run, false), game(true));
        for mode in [Mode::Time, Mode::Many, Mode::Binding, Mode::Before, Mode::Corners] {
            assert!(chosen(&[], mode, false).unwrap_err().contains("old form alone"));
            assert_eq!(chosen(&[(ENV_FORM, "old")], mode, true), Ok(Chosen::Old));
        }
    }

    #[test]
    fn two_forms_are_never_timed_and_old_settings_never_ignored() {
        assert!(chosen(&[(ENV_TWO_FORMS, "1")], Mode::Run, true).unwrap_err().contains("times of two forms"));
        assert_eq!(chosen(&[(ENV_TWO_FORMS, "1")], Mode::Given, true), Ok(Chosen::Game { store: "/r/a.store".into(), two_forms: true }));
        assert!(chosen(&[(ENV_TWO_FORMS, "1")], Mode::Report, false).is_err());
        assert!(chosen(&[(ENV_TWO_FORMS, "1"), (ENV_FORM, "old")], Mode::Run, false).is_err());
        for name in OF_THE_OLD {
            assert!(chosen(&[(name, "game")], Mode::Run, false).unwrap_err().contains(name));
            assert_eq!(chosen(&[(name, "game"), (ENV_FORM, "old")], Mode::Run, false), Ok(Chosen::Old));
        }
        for wrong in [(ENV_FORM, "new"), (ENV_TWO_FORMS, "yes")] {
            assert!(chosen(&[wrong], Mode::Run, false).is_err());
        }
    }

    #[test]
    fn results_of_two_forms_are_refused_side_by_side() {
        let line = |case: &str, form: &str, verdict| Line { form: form.into(), ..Line::bare(case.into(), verdict) };
        let (new, old) = ("the game's form 36f3 of engine a", "OLD FORM, NOT THE GAME'S: a descriptor buffer");
        let ran = |form| line("ran", form, Verdict::Equal);
        assert_eq!(check(&[ran(new), ran(new)], Some(new)), Ok(()));
        assert_eq!(check(&[ran(""), ran(old)], None), Ok(()), "what does not say its form is of the old one");
        for (lines, now) in [(vec![ran(old)], Some(new)), (vec![ran("")], Some(new)), (vec![ran(new)], Some("the game's form 36f3 of engine b")), (vec![ran(new), ran(old)], None)] {
            assert!(check(&lines, now).unwrap_err().contains("REFUSED, two forms"));
        }
        let kept_off = line("off", NONE_RAN, Verdict::NotRun { why: "held".into() });
        assert_eq!(check(&[kept_off, ran(new)], Some(new)), Ok(()), "a case that never ran has no form");
    }

    #[test]
    fn modules_that_are_not_the_games_make_another_form() {
        let names: BTreeSet<&str> = [(false, None), (true, None), (false, Some("pixel")), (true, Some("both"))].into_iter().map(|(report, check)| modules(report, CheckPicks::parse(check).unwrap())).collect();
        assert_eq!(names.len(), 4);
        assert_eq!(modules(false, CheckPicks::default()), "");
    }
}
