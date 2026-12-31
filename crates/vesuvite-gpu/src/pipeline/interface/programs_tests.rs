use super::super::tests::{a_run as run, open_reads, shader};
use super::*;

impl Programs {
    /// As the engine does: chooses for the pipeline `key`, and notes it.
    fn pipeline(&mut self, run: Result<Run, Why>, key: &str, shaders: &[&Arc<Shader>], quad: bool, dual_src: bool) {
        let shaders: Vec<Arc<Shader>> = shaders.iter().map(|&shader| Arc::clone(shader)).collect();
        let choice = choose(run, &shaders, quad, dual_src);
        self.set(key, said_of(run, choice, &shaders, quad, dual_src));
    }

    fn line(&self) -> String {
        self.counts().line()
    }

    /// The counts by a walk over all pipelines.
    fn walked(&self) -> Counts {
        let mut all: HashMap<&Program, Seen> = HashMap::new();
        for (program, against) in self.pipelines.values().flatten() {
            *all.entry(program).or_default().of(*against) += 1;
        }
        let mut counts = Counts::default();
        for (program, seen) in all {
            let (kind, why) = (kind(program), seen.why());
            let of = usize::from(program.2 != 0);
            let on_records = seen.records != 0;
            counts.records[kind] += u32::from(on_records);
            counts.left_out[kind] += u32::from(!on_records);
            counts.both[of] += u32::from(on_records && why.is_some());
            why.filter(|_| !on_records).into_iter().for_each(|why| counts.why[of][why] += 1);
        }
        counts
    }
}

#[test]
fn each_program_counts_once_by_what_was_decided_and_a_variant_for_itself() {
    let (vs, ps) = (shader("vertex", "2a00000000000001"), shader("pixel", "2a00000000000002"));
    let mut all = Programs::default();
    assert_eq!(all.news(), None, "nothing was decided yet");
    all.pipeline(run(), "a", &[&vs, &ps], false, false);
    all.pipeline(run(), "b", &[&vs, &ps], false, false);
    all.pipeline(run(), "b quad", &[&vs, &ps], true, false);
    assert_eq!(
        all.line(),
        "shader_programs[programs on records=2 (vs=1 ms=0 ps=1 cs=0) left out=0 (vs=0 ms=0 ps=0 cs=0) why: none, of those on records in some pipelines left out=0; \
         variants on records=1 (quad=1 dual=0 quad_dual=0) left out=0 (quad=0 dual=0 quad_dual=0) why: none, of those on records in some pipelines left out=0]"
    );
    assert_eq!((all.news(), all.news()), (Some(all.counts()), None), "said once");
    all.pipeline(run(), "b dual", &[&vs, &ps], false, true);
    all.pipeline(run(), "c", &[&shader("vertex", "2a00000000000004"), &shader("pixel", "2a00000000000003")], false, false);
    let line = all.line();
    assert!(line.starts_with("shader_programs[programs on records=4 (vs=2 ms=0 ps=2 cs=0) left out=0 "), "{line}");
    assert!(line.contains("variants on records=2 (quad=1 dual=1 quad_dual=0) left out=0 "), "{line}");
}

#[test]
fn a_program_left_out_has_its_own_reason_and_not_its_partners() {
    let (vs, ps) = (shader("vertex", "2a00000000000001"), shader("pixel", "2a00000000000002"));
    let of = |run, stages: &[&Arc<Shader>]| {
        let mut all = Programs::default();
        all.pipeline(run, "a", stages, false, false);
        let line = all.line();
        let why = line.split_once(" why: ").unwrap().1.split(',').next().unwrap().to_owned();
        (all, why)
    };
    let refused = shader("pixel", "2a00000000000006");
    refused.records(0).note_refused(false, false, "helper lanes");
    let structure = shader("pixel", "2a00000000000007");
    let super::super::Under::Title(own) = &structure.under else { unreachable!() };
    own.reads_structure.set(true).unwrap();
    for (partner, why) in [
        (open_reads("vertex", "2a00000000000008"), "open_reads=1 partner=1"),
        (refused, "refused=1 partner=1"),
        (structure, "ray_structure=1 partner=1"),
    ] {
        let stages = if partner.stage == "pixel" { [&vs, &partner] } else { [&partner, &ps] };
        assert_eq!(of(run(), &stages).1, why);
    }
    assert_eq!(of(Err(Why::Device("no final set")), &[&vs, &ps]).1, "no_device=2");
    // Its next pipeline has a partner that nothing speaks against; one that is chosen anew counts as it is now.
    let alone = shader("mesh", "2a00000000000009");
    alone.records(0).note_refused(false, false, "helper lanes");
    let (mut all, _) = of(run(), &[&alone, &ps]);
    all.pipeline(run(), "b", &[&vs, &ps], false, false);
    assert!(all.line().contains("programs on records=2 (vs=1 ms=0 ps=1 cs=0) left out=1 (vs=0 ms=1 ps=0 cs=0) why: refused=1, of those on records in some pipelines left out=1;"), "{}", all.line());
    all.pipeline(run(), "b", &[&alone, &ps], false, false);
    assert!(all.line().contains("programs on records=0 (vs=0 ms=0 ps=0 cs=0) left out=2 (vs=0 ms=1 ps=1 cs=0) why: refused=1 partner=1,"), "{}", all.line());
}

/// A replacement among them, which needs the folder of replacements that a test process has not.
#[test]
fn every_reason_has_a_name_of_its_own() {
    let whys = [
        Why::OpenReads,
        Why::Refused("any"),
        Why::Replacement,
        Why::RayStructure,
        Why::Device("any"),
        Why::NotAsked,
        Why::TooManyChecks,
        Why::PlanFault,
    ];
    let names: Vec<&str> = whys.map(|why| REASONS[reason(why)]).to_vec();
    assert_eq!([&names[..], &["partner"]].concat(), REASONS);
}

#[test]
fn the_kept_counts_are_those_of_a_walk_over_all_pipelines() {
    let mut random = 0x9e37_79b9_7f4a_7c15u64;
    let mut below = |n: usize| {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        (random % n as u64) as usize
    };
    let mut all = Programs::default();
    let (mut replaced, mut both) = (0, 0);
    for step in 0..4000 {
        let key = below(300).to_string();
        replaced += usize::from(all.pipelines.contains_key(&key));
        // Few programs, a stage without a name of its own among them, and now and then the same one twice.
        let said = (0..1 + below(2))
            .map(|_| {
                let stage = ["vertex", "mesh", "pixel", "compute", "other"][below(5)];
                ((stage, below(30).to_string(), below(VARIANTS.len())), (below(3) != 0).then(|| below(REASONS.len())))
            })
            .collect();
        all.set(&key, said);
        if step % 50 == 0 {
            let walked = all.walked();
            assert_eq!(all.counts(), walked, "after {step}");
            both += walked.both[0];
        }
    }
    assert!(replaced > 3000 && both > 100, "{replaced} {both}");
}
