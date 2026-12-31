//! How many of the title's programs run on records, how many are left out, and why: what the engine decided for the pipelines it was asked for. A pixel shader's variant is code of its own and counts beside the programs.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use super::{Choice, Run, Shader, Why, choose, variant};

const STAGES: [(&str, &str); 4] = [("vertex", "vs"), ("mesh", "ms"), ("pixel", "ps"), ("compute", "cs")];
const VARIANTS: [&str; 4] = ["", "quad", "dual", "quad_dual"];
const REASONS: [&str; 9] = ["open_reads", "refused", "replacement", "ray_structure", "no_device", "not_asked", "too_many_checks", "plan_fault", "partner"];
/// Nothing speaks against the program: another stage of each of its pipelines keeps them from being made.
const PARTNER: usize = REASONS.len() - 1;

fn reason(why: Why) -> usize {
    match why {
        Why::OpenReads => 0,
        Why::Refused(_) => 1,
        Why::Replacement => 2,
        Why::RayStructure => 3,
        Why::Device(_) => 4,
        Why::NotAsked => 5,
        Why::TooManyChecks => 6,
        Why::PlanFault => 7,
    }
}

/// A program or variant: stage, hash, [`variant`].
type Program = (&'static str, String, usize);

/// One program or variant over all of its pipelines: how many are on records, and how many are left out for each reason.
#[derive(Clone, Copy, Default)]
struct Seen {
    records: u32,
    left_out: [u32; REASONS.len()],
}

impl Seen {
    fn of(&mut self, against: Option<usize>) -> &mut u32 {
        match against {
            None => &mut self.records,
            Some(why) => &mut self.left_out[why],
        }
    }

    /// Why it is left out, if a pipeline of it is: a reason of its own goes before its partners'.
    fn why(&self) -> Option<usize> {
        self.left_out.iter().position(|&n| n != 0)
    }
}

/// The places of [`Counts`]: the stages and any other one, then the variants.
const KINDS: usize = STAGES.len() + 1 + VARIANTS.len() - 1;
const PLAIN: std::ops::Range<usize> = 0..STAGES.len() + 1;

fn kind((stage, _, variant): &Program) -> usize {
    match *variant {
        0 => STAGES.iter().position(|(name, _)| name == stage).unwrap_or(STAGES.len()),
        variant => PLAIN.end + variant - 1,
    }
}

/// How many programs and variants run on what. Kept as pipelines are noted, so that the line never walks them: there are tens of thousands.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct Counts {
    /// On records in a pipeline at least.
    records: [u32; KINDS],
    /// Left out in all of theirs.
    left_out: [u32; KINDS],
    /// By program and variant: those of `records` that are left out in others, and why those of `left_out` are.
    both: [u32; 2],
    why: [[u32; REASONS.len()]; 2],
}

impl Counts {
    /// Takes in (`count` 1) or takes back (its opposite) one program or variant that is as `seen`.
    fn change(&mut self, program: &Program, seen: &Seen, count: i32) {
        let (kind, records, why) = (kind(program), seen.records != 0, seen.why());
        let of = usize::from(!PLAIN.contains(&kind));
        let add = |n: &mut u32| *n = n.wrapping_add_signed(count);
        match (records, why) {
            (true, why) => {
                add(&mut self.records[kind]);
                if why.is_some() {
                    add(&mut self.both[of]);
                }
            }
            (false, Some(why)) => {
                add(&mut self.left_out[kind]);
                add(&mut self.why[of][why]);
            }
            (false, None) => {}
        }
    }

    pub(super) fn line(&self) -> String {
        let mut out = "shader_programs[".to_owned();
        let (stages, variants) = (STAGES.map(|stage| stage.1), &VARIANTS[1..]);
        for (of, name, names, kinds) in [(0, "programs", &stages[..], PLAIN), (1, "; variants", variants, PLAIN.end..KINDS)] {
            for (on, counts) in [("on records", &self.records), ("left out", &self.left_out)] {
                let counts = &counts[kinds.clone()];
                let parts: Vec<String> = names.iter().zip(counts).map(|(name, n)| format!("{name}={n}")).collect();
                let _ = write!(out, "{} {on}={} ({})", if on == "on records" { name } else { "" }, counts.iter().sum::<u32>(), parts.join(" "));
            }
            out.push_str(" why:");
            for (name, n) in REASONS.iter().zip(self.why[of]).filter(|(_, n)| *n != 0) {
                let _ = write!(out, " {name}={n}");
            }
            if self.why[of] == [0; REASONS.len()] {
                out.push_str(" none");
            }
            let _ = write!(out, ", of those on records in some pipelines left out={}", self.both[of]);
        }
        out.push(']');
        out
    }
}

#[derive(Default)]
pub(super) struct Programs {
    /// By pipeline, its programs, each with what speaks against it where the pipeline is left out.
    pipelines: HashMap<String, Vec<(Program, Option<usize>)>>,
    /// Each of those programs, by what its pipelines say of it.
    seen: HashMap<Program, Seen>,
    counts: Counts,
    said: Counts,
}

/// What a pipeline of `shaders` with `choice` in `run` says of each of its programs; may read the shader cache.
fn said_of(run: Result<Run, Why>, choice: Choice, shaders: &[Arc<Shader>], quad: bool, dual_src: bool) -> Vec<(Program, Option<usize>)> {
    let of = |shader: &Arc<Shader>| {
        let (quad, dual_src) = shader.own_variant(quad, dual_src);
        // The pipeline's reason may be another stage's, so this one is asked alone.
        let against = (choice != Choice::Records).then(|| match choose(run, std::slice::from_ref(shader), quad, dual_src) {
            Choice::LeftOut(why) => reason(why),
            Choice::Records => PARTNER,
        });
        ((shader.stage, shader.hash.clone(), variant(quad, dual_src)), against)
    };
    shaders.iter().map(of).collect()
}

/// Notes that the pipeline `key` of `shaders` got `choice` in this run, for the first time or anew.
pub(super) fn note(run: Result<Run, Why>, key: &str, choice: Choice, shaders: &[Arc<Shader>], quad: bool, dual_src: bool) {
    if choice != Choice::LeftOut(Why::NotAsked) {
        // Outside the lock.
        let said = said_of(run, choice, shaders, quad, dual_src);
        programs().set(key, said);
    }
}

impl Programs {
    /// The pipeline `key` says `said` of its programs, and no more what it said before.
    fn set(&mut self, key: &str, said: Vec<(Program, Option<usize>)>) {
        for (program, against) in &said {
            self.change(program, *against, 1);
        }
        for (program, against) in self.pipelines.insert(key.to_owned(), said).into_iter().flatten() {
            self.change(&program, against, -1);
        }
    }

    fn change(&mut self, program: &Program, against: Option<usize>, count: i32) {
        if !self.seen.contains_key(program) {
            self.seen.insert(program.clone(), Seen::default());
        }
        let seen = self.seen.get_mut(program).expect("put in above");
        self.counts.change(program, seen, -1);
        let n = seen.of(against);
        *n = n.wrapping_add_signed(count);
        self.counts.change(program, seen, 1);
    }

    pub(super) fn counts(&self) -> Counts {
        self.counts
    }

    /// The counts, unless they were asked for before as they are.
    pub(super) fn news(&mut self) -> Option<Counts> {
        (std::mem::replace(&mut self.said, self.counts) != self.counts).then_some(self.counts)
    }
}

pub(super) fn programs() -> MutexGuard<'static, Programs> {
    static ALL: LazyLock<Mutex<Programs>> = LazyLock::new(Mutex::default);
    ALL.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
#[path = "programs_tests.rs"]
mod tests;
