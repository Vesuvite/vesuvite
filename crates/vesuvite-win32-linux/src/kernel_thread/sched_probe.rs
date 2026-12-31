use super::*;

pub(crate) const MAXIMUM_PROCESSORS: u32 = 64;

const SYS_CPU: &str = "/sys/devices/system/cpu";

static CPUS_BEYOND_64: FaultCounter =
    FaultCounter::new(FaultKind::Count, "sched", "cpus_beyond_64").what("online CPUs with id >= 64");
static TOPOLOGY_DEFAULTED: FaultCounter =
    FaultCounter::new(FaultKind::Count, "sched", "topology_defaulted")
        .what("sysfs topology fields defaulted");
static IDEAL_HINT: FaultCounter =
    FaultCounter::new(FaultKind::Count, "sched", "ideal_hint").what("advisory ideal-processor hints");

static IDEAL: LazyLock<Mutex<HashMap<u32, u32>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

pub(crate) struct SchedProbe {
    pub online_mask: u64,
    pub process_mask: u64,
    pub cores: Vec<CoreTopology>,
    pub caches: Vec<CacheTopology>,
}

pub(crate) struct IdealUpdate {
    pub previous: u32,
    pub newly_tracked: bool,
}

pub(crate) fn sched_probe() -> &'static SchedProbe {
    static PROBE: OnceLock<SchedProbe> = OnceLock::new();
    PROBE.get_or_init(build_probe)
}

pub(crate) fn parse_cpu_list_mask(s: &str) -> (u64, bool) {
    let mut mask = 0u64;
    let mut beyond = false;
    for part in s.trim().split(',') {
        let part = part.trim();
        let (lo, hi) = match part.split_once('-') {
            Some((a, b)) => match (a.trim().parse::<u32>(), b.trim().parse::<u32>()) {
                (Ok(lo), Ok(hi)) if lo <= hi => (lo, hi),
                _ => continue,
            },
            None => match part.parse::<u32>() {
                Ok(cpu) => (cpu, cpu),
                Err(_) => continue,
            },
        };
        beyond |= hi >= MAXIMUM_PROCESSORS;
        for cpu in lo..=hi.min(MAXIMUM_PROCESSORS - 1) {
            mask |= 1u64 << cpu;
        }
    }
    (mask, beyond)
}

pub(crate) fn validate_affinity_mask(requested: usize, process_mask: u64) -> bool {
    requested != 0 && (requested as u64) & !process_mask == 0
}

fn parse_cache_size(s: &str) -> Option<u32> {
    let t = s.trim();
    if let Some(n) = t.strip_suffix('K') {
        n.parse::<u32>().ok().map(|n| n.saturating_mul(1024))
    } else if let Some(n) = t.strip_suffix('M') {
        n.parse::<u32>().ok().map(|n| n.saturating_mul(1024 * 1024))
    } else {
        t.parse::<u32>().ok()
    }
}

fn resolve_masks(online: Option<u64>, process: Option<u64>) -> (u64, u64, bool) {
    match (online, process) {
        (Some(o), Some(p)) => (o, p, false),
        (Some(o), None) => (o, o, true),
        (None, Some(p)) => (p, p, true),
        (None, None) => (1, 1, true),
    }
}

fn field_or<T>(value: Option<T>, default: T) -> T {
    value.unwrap_or_else(|| {
        TOPOLOGY_DEFAULTED.hit();
        default
    })
}

fn read_sys(path: &str) -> Option<String> {
    std::fs::read_to_string(path).ok()
}

fn build_probe() -> SchedProbe {
    let process_read = thread_affinity_mask(0)
        .map(|m| m as u64)
        .filter(|m| *m != 0);
    let online_read = read_sys(&format!("{SYS_CPU}/online"))
        .map(|s| {
            let (mask, beyond) = parse_cpu_list_mask(&s);
            if beyond {
                CPUS_BEYOND_64.hit();
            }
            mask
        })
        .filter(|m| *m != 0);
    let (online_mask, process_mask, defaulted) = resolve_masks(online_read, process_read);
    if defaulted {
        TOPOLOGY_DEFAULTED.hit();
    }
    let (cores, caches) = scan_topology(online_mask);
    SchedProbe {
        online_mask,
        process_mask,
        cores,
        caches,
    }
}

fn scan_topology(online_mask: u64) -> (Vec<CoreTopology>, Vec<CacheTopology>) {
    let mut core_masks: BTreeMap<u64, u8> = BTreeMap::new();
    let mut seen_caches: BTreeSet<(u8, u32, u64)> = BTreeSet::new();
    let mut caches = Vec::new();

    for cpu in (0..MAXIMUM_PROCESSORS).filter(|c| online_mask >> c & 1 != 0) {
        let base = format!("{SYS_CPU}/cpu{cpu}");
        let own = 1u64 << cpu;
        let sibs = read_sys(&format!("{base}/topology/thread_siblings_list"))
            .map(|s| parse_cpu_list_mask(&s).0)
            .filter(|m| *m != 0);
        let mask = field_or(sibs, own);
        let cap = match read_sys(&format!("{base}/cpu_capacity")) {
            Some(s) => field_or(s.trim().parse::<u32>().ok(), 1024),
            None => 1024,
        };
        let eff = u8::from(cap >= 1024);
        core_masks.entry(mask).or_insert(eff);

        for idx in 0..8 {
            let cdir = format!("{base}/cache/index{idx}");
            let Some(level_s) = read_sys(&format!("{cdir}/level")) else {
                continue;
            };
            let level = level_s.trim().parse::<u8>().unwrap_or(0);
            if level == 0 {
                continue;
            }
            let ctype = match read_sys(&format!("{cdir}/type")).as_deref().map(str::trim) {
                Some("Instruction") => 1u32,
                Some("Data") => 2u32,
                Some(_) => 0u32,
                None => field_or(None, 0u32),
            };
            let shared = read_sys(&format!("{cdir}/shared_cpu_list"))
                .map(|s| parse_cpu_list_mask(&s).0)
                .filter(|m| *m != 0);
            let shared_mask = field_or(shared, mask);
            if !seen_caches.insert((level, ctype, shared_mask)) {
                continue;
            }
            let size_bytes = field_or(
                read_sys(&format!("{cdir}/size")).and_then(|s| parse_cache_size(&s)),
                0,
            );
            let line_size = field_or(
                read_sys(&format!("{cdir}/coherency_line_size"))
                    .and_then(|s| s.trim().parse::<u16>().ok()),
                64,
            );
            let associativity = field_or(
                read_sys(&format!("{cdir}/ways_of_associativity"))
                    .and_then(|s| s.trim().parse::<u8>().ok()),
                8,
            );
            caches.push(CacheTopology {
                level,
                associativity,
                line_size,
                size_bytes,
                cache_type: ctype,
                mask: shared_mask,
            });
        }
    }

    let min_eff = core_masks.values().copied().min().unwrap_or(0);
    let cores = core_masks
        .into_iter()
        .map(|(mask, eff)| CoreTopology {
            mask,
            efficiency_class: eff.saturating_sub(min_eff),
        })
        .collect();
    (cores, caches)
}

fn ideal_map() -> std::sync::MutexGuard<'static, HashMap<u32, u32>> {
    IDEAL.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn forget_ideal_processor(tid: u32) {
    ideal_map().remove(&tid);
}

pub(crate) fn apply_ideal_processor(
    tid: u32,
    requested: u32,
    online_mask: u64,
) -> Option<IdealUpdate> {
    if requested == MAXIMUM_PROCESSORS {
        let previous = ideal_map().get(&tid).copied().unwrap_or(0);
        return Some(IdealUpdate {
            previous,
            newly_tracked: false,
        });
    }
    if requested >= MAXIMUM_PROCESSORS || (1u64 << requested) & online_mask == 0 {
        return None;
    }
    let prior = ideal_map().insert(tid, requested);
    IDEAL_HINT.hit();
    Some(IdealUpdate {
        previous: prior.unwrap_or(0),
        newly_tracked: prior.is_none(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_loader::linux::teb::get_last_error;

    #[test]
    fn parse_cpu_list_mask_handles_gaps_and_beyond_64() {
        assert_eq!(parse_cpu_list_mask("0-3,8-11\n"), (0xF0F, false));
        assert_eq!(parse_cpu_list_mask("0"), (1, false));
        assert_eq!(parse_cpu_list_mask(" 2 , 5-5 "), (0b10_0100, false));
        assert_eq!(parse_cpu_list_mask("0,64,65"), (1, true));
        assert_eq!(parse_cpu_list_mask("60-70"), (0xF000_0000_0000_0000, true));
        assert_eq!(parse_cpu_list_mask("63"), (1u64 << 63, false));
        assert_eq!(parse_cpu_list_mask("64-4294967295"), (0, true));
        assert_eq!(parse_cpu_list_mask("junk,,5-2,x-3"), (0, false));
        assert_eq!(parse_cpu_list_mask(""), (0, false));
    }

    #[test]
    fn affinity_subset_rule_rejects_outside_mask() {
        assert!(validate_affinity_mask(0b0110, 0b1111));
        assert!(validate_affinity_mask(0b1111, 0b1111));
        assert!(!validate_affinity_mask(0, 0b1111));
        assert!(!validate_affinity_mask(0b1_0000, 0b1111));
        assert!(!validate_affinity_mask(0b1010, 0b0010));
        assert!(!validate_affinity_mask(1, 0));
    }

    #[test]
    fn ideal_processor_returns_previous_per_thread() {
        let (t1, t2) = (0x7ff0_0001u32, 0x7ff0_0002u32);
        let online = 0xFFu64;

        let first = apply_ideal_processor(t1, 3, online).expect("cpu 3 is online");
        assert_eq!((first.previous, first.newly_tracked), (0, true));
        let second = apply_ideal_processor(t1, 5, online).expect("cpu 5 is online");
        assert_eq!((second.previous, second.newly_tracked), (3, false));
        let other = apply_ideal_processor(t2, 1, online).expect("cpu 1 is online");
        assert_eq!((other.previous, other.newly_tracked), (0, true));

        let query = apply_ideal_processor(t1, MAXIMUM_PROCESSORS, online).expect("query");
        assert_eq!((query.previous, query.newly_tracked), (5, false));
        let after_query = apply_ideal_processor(t1, MAXIMUM_PROCESSORS, online).expect("query");
        assert_eq!(after_query.previous, 5);
        let untouched = apply_ideal_processor(0x7ff0_0003, MAXIMUM_PROCESSORS, online)
            .expect("query of unset thread");
        assert_eq!((untouched.previous, untouched.newly_tracked), (0, false));

        assert!(apply_ideal_processor(t1, 8, online).is_none());
        assert!(apply_ideal_processor(t1, 65, online).is_none());
        assert!(apply_ideal_processor(t1, u32::MAX, online).is_none());
        assert_eq!(
            apply_ideal_processor(t1, MAXIMUM_PROCESSORS, online).map(|u| u.previous),
            Some(5)
        );

        forget_ideal_processor(t1);
        forget_ideal_processor(t2);
        let cleared = apply_ideal_processor(t1, MAXIMUM_PROCESSORS, online).expect("query");
        assert_eq!(cleared.previous, 0);
    }

    #[test]
    fn ideal_processor_abi_resolves_thread_handles() {
        let online = sched_probe().online_mask;
        let cpu = online.trailing_zeros();
        let outside = (0..MAXIMUM_PROCESSORS).find(|c| (1u64 << c) & online == 0);
        std::thread::spawn(move || {
            let me = CURRENT_THREAD_HANDLE as *mut c_void;
            assert_eq!(unsafe { set_thread_ideal_processor(me, MAXIMUM_PROCESSORS) }, 0);
            assert_eq!(unsafe { set_thread_ideal_processor(me, cpu) }, 0);
            assert_eq!(unsafe { set_thread_ideal_processor(me, MAXIMUM_PROCESSORS) }, cpu);
            if let Some(bad) = outside {
                assert_eq!(unsafe { set_thread_ideal_processor(me, bad) }, u32::MAX);
                assert_eq!(unsafe { set_thread_ideal_processor(me, MAXIMUM_PROCESSORS) }, cpu);
            }
            assert_eq!(
                unsafe { set_thread_ideal_processor(std::ptr::null_mut(), cpu) },
                u32::MAX
            );

            let ask = ProcessorNumber {
                group: 0,
                number: cpu as u8,
                reserved: 0,
            };
            let mut prev = ProcessorNumber::default();
            assert_eq!(unsafe { set_thread_ideal_processor_ex(me, &ask, &mut prev) }, 1);
            assert_eq!((prev.group, u32::from(prev.number)), (0, cpu));
            assert_eq!(
                unsafe { set_thread_ideal_processor_ex(me, std::ptr::null(), &mut prev) },
                0
            );
            let wrong_group = ProcessorNumber {
                group: 1,
                ..ask
            };
            assert_eq!(
                unsafe { set_thread_ideal_processor_ex(me, &wrong_group, &mut prev) },
                0
            );
        })
        .join()
        .expect("ideal processor thread panicked");
    }

    #[test]
    fn set_thread_affinity_mask_abi_returns_real_previous_mask() {
        let process = sched_probe().process_mask as usize;
        let one = 1usize << process.trailing_zeros();
        let outside = !process;
        std::thread::spawn(move || {
            let me = CURRENT_THREAD_HANDLE as *mut c_void;
            assert_eq!(unsafe { set_thread_affinity_mask(me, 0) }, 0);
            assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);
            if outside != 0 {
                assert_eq!(unsafe { set_thread_affinity_mask(me, outside) }, 0);
                assert_eq!(get_last_error(), ERROR_INVALID_PARAMETER);
            }
            assert_eq!(unsafe { set_thread_affinity_mask(me, one) }, process);
            assert_eq!(unsafe { set_thread_affinity_mask(me, process) }, one);
            let mut ga = GroupAffinity::default();
            assert_eq!(unsafe { get_thread_group_affinity(me, &mut ga) }, 1);
            assert_eq!(ga.mask, process);
            let (mut proc_mask, mut sys_mask) = (0usize, 0usize);
            let pseudo = CURRENT_PROCESS_HANDLE as *mut c_void;
            assert_eq!(
                unsafe { get_process_affinity_mask(pseudo, &mut proc_mask, &mut sys_mask) },
                1
            );
            assert_eq!(proc_mask, process);
            assert_eq!(sys_mask as u64, sched_probe().online_mask);
        })
        .join()
        .expect("affinity thread panicked");
    }

    #[test]
    fn system_mask_is_online_list_not_count() {
        let (mask, _) = parse_cpu_list_mask("0-1,4-5");
        assert_eq!(mask, 0b11_0011);
        assert_ne!(mask, (1u64 << mask.count_ones()) - 1);

        assert_eq!(resolve_masks(Some(0xF0), Some(0x30)), (0xF0, 0x30, false));
        assert_eq!(resolve_masks(Some(0xF0), None), (0xF0, 0xF0, true));
        assert_eq!(resolve_masks(None, Some(0x30)), (0x30, 0x30, true));
        assert_eq!(resolve_masks(None, None), (1, 1, true));

        let probe = sched_probe();
        assert_ne!(probe.online_mask, 0);
        assert_ne!(probe.process_mask, 0);
        assert_eq!(
            online_cpu_count(),
            probe.process_mask.count_ones().max(1)
        );
        assert!(!probe.cores.is_empty());
        assert!(probe.cores.iter().all(|c| c.mask & !probe.online_mask == 0));
    }

    #[test]
    fn cache_size_parses_suffixes() {
        assert_eq!(parse_cache_size("32K\n"), Some(32 * 1024));
        assert_eq!(parse_cache_size("2M"), Some(2 * 1024 * 1024));
        assert_eq!(parse_cache_size("512"), Some(512));
        assert_eq!(parse_cache_size("n/a"), None);
    }
}
