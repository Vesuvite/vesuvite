//! Real-corpus compute the wave64 sweep skips: console wave32 programs and wave64 programs with heap-direct or other root parameters, stratified the same way and judged by the same RTX wave32 / RADV wave64 / RADV wave32 differential. Heap-direct programs run on `Layout::DIRECT`, whose direct heap slots are backed independently of every table.

use super::*;

/// Append lists (`buffer_atomic_add ... glc`, then a store at the returned index) whose record order across groups is the scheduler's.
const APPEND_SPECS: [Spec; 1] = [Spec { hash: 0x022e_b453_1da1_421b, name: "append u56", policies: &[(1, 3, Policy::Multiset(16))], ..SWEEP_SPEC }];
const DIRECT_SPEC: Spec = Spec { name: "heap direct", layout: Layout::DIRECT, ..SWEEP_SPEC };

fn spec_for(hash: u64, which: Blindspot) -> &'static Spec {
    match which {
        Blindspot::HeapDirectWave64 => &DIRECT_SPEC,
        Blindspot::ConsoleWave32 => APPEND_SPECS.iter().find(|s| s.hash == hash).unwrap_or(&SWEEP_SPEC),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blindspot {
    ConsoleWave32,
    HeapDirectWave64,
}

fn standard_root(r: RootType) -> bool {
    matches!(r, RootType::Table | RootType::Constants | RootType::Descriptor | RootType::ImmediateSampler)
}

/// Whether `p` is in the blind spot: compute, the wave width named, and for heap-direct a root parameter the main sweep's prefilter refuses.
pub fn in_blindspot(p: &NativeProgram, which: Blindspot) -> bool {
    if p.stage != HwStage::Cs {
        return false;
    }
    let standard = p.layout.iter().all(|l| standard_root(l.root)) && p.resources().all(|u| standard_root(u.root));
    match which {
        Blindspot::ConsoleWave32 => !p.wave64 && standard,
        Blindspot::HeapDirectWave64 => p.wave64 && !standard,
    }
}

fn nonstandard_roots(p: &NativeProgram) -> String {
    let roots: BTreeSet<String> = p.layout.iter().map(|l| l.root).chain(p.resources().map(|u| u.root)).filter(|r| !standard_root(*r)).map(|r| format!("{r:?}")).collect();
    roots.into_iter().collect::<Vec<_>>().join("+")
}

/// Whether a direct heap read reaches the output: RADV wave64 dispatched twice with every direct slot backed must agree with itself and differ from the same dispatch with the direct slots null.
fn direct_observed(spec: &Spec, pr: &Prepared, pair: &GpuPair) -> Result<bool, String> {
    let f = build_fixture_with_provenance(spec, &pr.resources, &pr.views(), spec.seeds[0], 0)?;
    let regions = out_regions(spec, &f);
    let backed = pr.job(&f, Mode::RadvW64);
    let mut nulled = pr.job(&f, Mode::RadvW64);
    for b in &mut nulled.set0 {
        for slot in f.layout.direct_slots() {
            b.slots[slot as usize] = Set0Desc::Null;
        }
    }
    let g = host().gpus.get(pair.radv.index).ok_or("the selected RADV device is gone")?;
    let mut g = g.lock().unwrap_or_else(|e| e.into_inner());
    let (first, again, without) = (g.run_corpus(&backed)?, g.run_corpus(&backed)?, g.run_corpus(&nulled)?);
    let bytes = |rb: &CorpusReadback| regions.iter().map(|r| region_bytes(rb, r).map(<[u8]>::to_vec)).collect::<Vec<_>>();
    if bytes(&first) != bytes(&again) {
        return Err("two identical backed dispatches differ, so the direct-slot control cannot tell".into());
    }
    Ok(bytes(&first) != bytes(&without))
}

/// Every failure of a sweep's outcomes: divergence, instability, an incomplete variant, nothing judged in a strict run, and for heap-direct no shader whose output a backed direct slot changed.
pub fn sweep_failures(which: Blindspot, outcomes: &[Outcome], observed: &[u64], strict: bool) -> Vec<String> {
    let mut failures = Vec::new();
    for o in outcomes {
        match &o.verdict {
            Verdict::Divergent { divergent, unstable, .. } => {
                if !divergent.is_empty() {
                    failures.push(format!("{:016x} [{}] seed {} diverges in {} regions", o.hash, o.stratum, o.seed, divergent.len()));
                }
                if !unstable.is_empty() {
                    failures.push(format!("{:016x} [{}] seed {} is unstable in {} regions", o.hash, o.stratum, o.seed, unstable.len()));
                }
            }
            Verdict::Incomplete(e) => failures.push(format!("{:016x} [{}] seed {} is incomplete: {e}", o.hash, o.stratum, o.seed)),
            _ => {}
        }
    }
    let judged = outcomes.iter().filter(|o| !matches!(o.verdict, Verdict::Incomplete(_))).count();
    if strict && judged == 0 {
        failures.push(format!("strict run: the {which:?} sweep judged nothing"));
    }
    if which == Blindspot::HeapDirectWave64 && judged > 0 && observed.is_empty() {
        failures.push("no judged heap-direct shader changed its output through an independently backed direct slot; the direct path went unverified".into());
    }
    failures
}

pub fn run_blindspot_sweep(which: Blindspot) {
    let strict = env_on("VSV_ORACLE_REQUIRE_CORPUS");
    let per = std::env::var("VSV_ORACLE_BLINDSPOT_SWEEP").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(DEFAULT_SWEEP_PER_STRATUM);
    let data = match std::fs::read(corpus_path()) {
        Ok(d) => d,
        Err(e) => {
            assert!(!strict, "VSV_ORACLE_REQUIRE_CORPUS=1: corpus: {e}");
            eprintln!("blindspot {which:?}: skipped, no corpus ({e})");
            return;
        }
    };
    let corpus = parse_corpus(data).unwrap_or_else(|e| panic!("corpus: {e}"));
    let devices: Vec<(DeviceId, GpuInfo)> = host()
        .gpus
        .iter()
        .enumerate()
        .map(|(index, g)| {
            let g = g.lock().unwrap_or_else(|e| e.into_inner());
            (DeviceId { index, uuid: g.device_uuid(), name: g.info.name.clone() }, g.info.clone())
        })
        .collect();
    let pair = match select_pair(&devices) {
        Ok((pair, _)) => pair,
        Err(e) => {
            assert!(!strict && !env_on("VSV_ORACLE_REQUIRE_DUAL_GPU"), "blindspot {which:?}: {e}");
            eprintln!("blindspot {which:?}: skipped, {e}");
            return;
        }
    };
    let mut candidates: Vec<Record> = corpus.records.iter().copied().filter(|r| native(corpus.bytes(r)).is_some_and(|p| in_blindspot(&p, which))).collect();
    candidates.sort_by_key(|r| r.hash);
    let mut roots = BTreeMap::<String, usize>::new();
    if which == Blindspot::HeapDirectWave64 {
        for r in &candidates {
            *roots.entry(nonstandard_roots(&native(corpus.bytes(r)).expect("parsed"))).or_default() += 1;
        }
    }
    eprintln!("blindspot {which:?}: {} candidates of {} records; {per} per stratum; roots {roots:?}", candidates.len(), corpus.records.len());
    let mut admitted = BTreeMap::<Stratum, usize>::new();
    let mut tried = BTreeMap::<Stratum, usize>::new();
    let mut exclusions = BTreeMap::<String, Vec<String>>::new();
    let mut outcomes = Vec::new();
    let mut observed = Vec::new();
    let mut control = Vec::new();
    for rec in &candidates {
        let p = native(corpus.bytes(rec)).expect("parsed");
        let st = stratum_of(&p);
        if per == 0 || admitted.get(&st).is_some_and(|&n| n >= per) || tried.get(&st).is_some_and(|&n| n >= 8 * per) {
            continue;
        }
        *tried.entry(st).or_default() += 1;
        let spec = spec_for(rec.hash, which);
        match prepare(&corpus, rec, spec.layout, pair.caps) {
            Ok(pr) => {
                *admitted.entry(st).or_default() += 1;
                outcomes.extend(run_variants(spec, &pr, rec, &st.to_string(), &pair));
                if which == Blindspot::HeapDirectWave64 {
                    let result = direct_observed(spec, &pr, &pair);
                    if result == Ok(true) {
                        observed.push(rec.hash);
                    }
                    control.push(format!("{:016x}: {}", rec.hash, result.map_or_else(|e| format!("control failed: {e}"), |o| if o { "a backed direct slot changed the output".into() } else { "no output depends on a direct slot".to_string() })));
                }
            }
            Err(e) => {
                let reason = e.split(" at ").next().unwrap_or(&e).chars().take(96).collect::<String>();
                exclusions.entry(reason).or_default().push(format!("{:016x}", rec.hash));
            }
        }
    }
    for o in &outcomes {
        report(o);
    }
    for c in &control {
        eprintln!("blindspot {which:?} direct-slot control {c}");
    }
    eprintln!("blindspot {which:?}: tried per stratum {:?}", tried.iter().map(|(s, n)| (s.to_string(), *n)).collect::<Vec<_>>());
    eprintln!("blindspot {which:?}: admitted per stratum {:?}", admitted.iter().map(|(s, n)| (s.to_string(), *n)).collect::<Vec<_>>());
    for (why, hashes) in &exclusions {
        eprintln!("blindspot {which:?} exclusion: {why}: {} [{}]", hashes.len(), hashes.iter().take(SHOWN).cloned().collect::<Vec<_>>().join(" "));
    }
    let judged = outcomes.iter().filter(|o| !matches!(o.verdict, Verdict::Incomplete(_))).count();
    eprintln!("blindspot {which:?}: judged {judged} of {} variants; direct path observed in {} shaders {observed:x?}", outcomes.len(), observed.len());
    let failures = sweep_failures(which, &outcomes, &observed, strict);
    assert!(failures.is_empty(), "{which:?} real-corpus differential failed:\n{}", failures.join("\n"));
}
