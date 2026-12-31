use super::*;

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

fn figures_of(budget: u64, used: u64) -> Figures {
    Figures { budget, system: budget, size: budget, used }
}

#[test]
fn a_card_of_12_gb_is_small_and_one_of_16_is_not() {
    assert!([8, 10, 12].into_iter().all(|gib| is_small(gib << 30)) && is_small((14 << 30) - 1), "cards of 12 GB and less, all of them");
    assert!(!is_small(14 << 30) && !is_small(24 << 30));
}

#[test]
fn a_large_card_that_others_hold_stays_one_and_a_game_started_then_takes_the_small_way() {
    let held = Figures::of(9700 * MIB, 500 * MIB, 24 * GIB, 0);
    assert!(!is_small(held.size) && held.is_held_by_others());
    assert_eq!(held.target(), figures_of(9700 * MIB, 0).target(), "what is used goes by the budget of the moment");
    let asked = Figures::of(22 * GIB, 0, 24 * GIB, 8 * GIB);
    assert!((asked.budget, asked.size) == (8 * GIB, 8 * GIB) && is_small(asked.size) && !asked.is_held_by_others(), "as a card of 8 GB");
    assert!(!Figures::of(12_600 * MIB, 0, 16 * GIB, 0).is_held_by_others(), "the big way fits beside a full desktop");
    assert!(Figures::of(12_500 * MIB, 0, 24 * GIB, 0).is_held_by_others());
    assert!(!Figures::of(7 * GIB, 0, 8 * GIB, 0).is_held_by_others(), "a small card is one");
    let starts_small = |budget, size, asked| Figures::of(budget, 0, size, asked).starts_small();
    assert!(starts_small(7203 * MIB, 24 * GIB, 0) && starts_small(7 * GIB, 8 * GIB, 0) && starts_small(22 * GIB, 24 * GIB, 8 * GIB));
    assert!(!starts_small(13 * GIB, 16 * GIB, 0) && starts_small(13 * GIB, 13 * GIB, 0) && !starts_small(20 * GIB, 24 * GIB, 0) && !starts_small(20 * GIB, 0, 0));
    assert_eq!(Figures::of(20 * GIB, 0, 0, 0).size, 20 * GIB, "no size reported");
}

#[test]
fn the_steering_never_goes_above_budgets_lowered_for_a_small_card() {
    let _guard = LIVE_BUDGET_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut pool, mut table) = (SERIES_X_POOL, [0u64; 11]);
    let at = (&raw mut pool, (&raw mut table).cast::<u64>());
    register_live_budget(LiveBudgetSlots { page_pool_budget: at.0 as usize, stream_table: at.1 as usize, shrink_safe: true });
    let read = |i: usize| unsafe { at.1.add(i).read_volatile() };
    if live_budget_active() {
        let t0 = Instant::now();
        // The figures are looked at first, then the budgets are lowered.
        step_live_budget(figures_of(8 * GIB, GIB), t0);
        let lowered = align_down_64k(8 * GIB / 3);
        // A Series S's categories, or any other's: they keep the ratio the title has them in.
        let own = [600 * MIB, 90 * MIB, 70 * MIB, 11, 12, 20 * MIB, 13, 20 * MIB];
        unsafe {
            at.0.write_volatile(lowered);
            own.iter().enumerate().for_each(|(i, &bytes)| at.1.add(i).write_volatile(bytes));
        }
        title_budgets_lowered();
        let pool = || unsafe { at.0.read_volatile() };
        let mut least = [lowered; 3];
        for i in 1..800u32 {
            // Over the target all the time, as an 8 GB card is; others take some of it, more, and give it back.
            let (budget, used, phase) = match i {
                ..100 => (8 * GIB, 9 * GIB, 0),
                100..200 => (5 * GIB, 9 * GIB, 1),
                200..300 => (3 * GIB, 9 * GIB, 2),
                300 => (5 * GIB, 9 * GIB, 2),
                301..310 => (8 * GIB, 9 * GIB, 2),
                _ => (8 * GIB, GIB, 2),
            };
            step_live_budget(figures_of(budget, used), t0 + Duration::from_millis(200) * i);
            if i == 300 {
                assert_eq!(pool(), align_down_64k(5 * GIB / 3), "at once when others give it back");
            }
            assert!(pool() <= lowered, "step {i}");
            least[phase] = least[phase].min(pool());
            for slot in [0, 1, 2, 5, 7] {
                assert!((1..=own[slot]).contains(&read(slot)), "step {i}, slot {slot}: {}", read(slot));
            }
            assert_eq!((read(3), read(4)), (11, 12), "not ours");
        }
        assert_eq!(least, [lowered, align_down_64k(5 * GIB / 3), 1_252_655_104], "no further than the budget of the moment gives, with a floor of its own");
        assert_eq!((pool(), read(0)), (lowered, own[0]), "and comes back whole");
    }
    register_live_budget(LiveBudgetSlots { page_pool_budget: 0, stream_table: 0, shrink_safe: false });
}

#[test]
fn target_is_budget_less_margin() {
    assert_eq!(figures_of(10 * GIB, 0).target(), 10 * GIB - 1280 * MIB);
    assert_eq!(figures_of(8 * GIB, 0).target(), 8 * GIB - 1024 * MIB);
    assert_eq!(figures_of(1 * GIB, 0).target(), 1 * GIB - MARGIN_LEAST);
}

#[test]
fn growth_stays_within_target() {
    assert!(within_target(figures_of(24 * GIB, 6 * GIB), 0, 64 * MIB));
    let small = figures_of(8 * GIB, 0);
    let near = Figures { used: small.target() - 32 * MIB, ..small };
    assert!(!within_target(near, 0, 64 * MIB));
    let room = Figures { used: small.target() - 128 * MIB, ..small };
    assert!(within_target(room, 64 * MIB, 64 * MIB));
    assert!(!within_target(room, 128 * MIB, 64 * MIB));
}

#[test]
fn idle_heap_space_pays_for_the_reserve_and_never_for_use_past_the_target() {
    let budget = figures_of(10 * GIB, 0);
    let (target, reserve) = (budget.target(), budget.reserve());
    assert_eq!((target >> 20, reserve >> 20), (8960, 640));
    assert_eq!(figures_of(10 * GIB, target - reserve).wanted_free(0), 0, "the target leaves the whole reserve for growth");
    let near = figures_of(10 * GIB, target - 140 * MIB);
    assert_eq!(near.wanted_free(0), 500 * MIB);
    assert_eq!(near.wanted_free(200 * MIB), 300 * MIB);
    assert_eq!(near.wanted_free(GIB), 0);
    let past = figures_of(10 * GIB, target + 796 * MIB);
    assert_eq!(past.wanted_free(0), reserve, "past the target only the reserve is asked of the heaps");
    assert_eq!(past.wanted_free(1437 * MIB), 0, "the checkpoint's idle 1,437 MB already holds the reserve: nothing kept is dropped for it");
    assert_eq!(past.wanted_free(reserve - MIB), MIB);
}

#[test]
fn idle_heap_space_is_no_class_and_the_kept_textures_are_the_cache() {
    let pools = [(Pool::Streamed, 3000 * MIB), (Pool::Copies, 500 * MIB), (Pool::RayTracing, 1000 * MIB)];
    let by = by_class(pools, 400 * MIB, 1400 * MIB, 7000 * MIB);
    assert_eq!(by[Class::Cache as usize], 400 * MIB);
    assert_eq!(by[Class::TitleDemand as usize], 2600 * MIB);
    assert_eq!(by[Class::Placeable as usize], 500 * MIB);
    assert_eq!(by[Class::Required as usize], 1000 * MIB + 1100 * MIB);
    assert_eq!(by.iter().sum::<u64>() + 1400 * MIB, 7000 * MIB, "classes and idle space add up to the use");
    let by = by_class([(Pool::Streamed, 100 * MIB)], 400 * MIB, 0, 0);
    assert_eq!((by[Class::Cache as usize], by[Class::TitleDemand as usize]), (100 * MIB, 0), "kept bytes are bounded by the streamed pool");
}

#[test]
fn live_budget_controller_rate_limits_and_clamps_to_series_s_floor() {
    let mut ctrl = DynamicBudgetController::new(SERIES_X_POOL);
    let ten_gib = figures_of(10 * GIB, 9_800 * MIB);
    assert_eq!(ten_gib.target(), 8_960 * MIB);
    let first = ctrl.step(ten_gib, 0).expect("tightens immediately on first pressure sample");
    assert!(first.page_pool < SERIES_X_POOL);
    assert!(SERIES_X_POOL - first.page_pool <= 77 * MIB, "proactive step bounded by 768 MiB/s over 100 ms");
    assert!(ctrl.step(ten_gib, 50_000_000).is_none(), "cadence skips steps under 100 ms");
    let acute = figures_of(10 * GIB, 10_800 * MIB);
    let before_acute = ctrl.current_pool;
    let second = ctrl.step(acute, 100_000_000).expect("acute pressure tightens at 100 ms");
    assert!(before_acute - second.page_pool > 77 * MIB);
    assert!(before_acute - second.page_pool <= 154 * MIB, "acute step bounded by 1536 MiB/s over 100 ms");
    let mut now_ns = 200_000_000u64;
    for _ in 0..40 {
        let _ = ctrl.step(figures_of(10 * GIB, 12 * GIB), now_ns);
        now_ns += 100_000_000;
    }
    assert_eq!(ctrl.current_pool, SERIES_S_FLOOR, "never shrinks below Series S floor");
    assert!(ctrl.squeeze_trim > 0 && ctrl.squeeze_trim <= LIVE_MAX_SQUEEZE_TRIM);
}

#[test]
fn live_budget_controller_recovers_smoothly_when_headroom_returns() {
    let mut ctrl = DynamicBudgetController::new(SERIES_X_POOL);
    let pressure = figures_of(10 * GIB, 11 * GIB);
    let mut t = 0u64;
    for _ in 0..10 {
        let _ = ctrl.step(pressure, t);
        t += 100_000_000;
    }
    let tightened = ctrl.current_pool;
    assert!(tightened < SERIES_X_POOL);
    let roomy = figures_of(10 * GIB, 7 * GIB);
    let cooldown_end = ctrl.last_tighten_ns + LIVE_RECOVERY_COOLDOWN_NS;
    while t < cooldown_end {
        assert!(ctrl.step(roomy, t).is_none(), "holds during 3 s recovery cooldown");
        t += 100_000_000;
    }
    let recovered_step = ctrl.step(roomy, t).expect("expands once cooldown passes");
    assert!(recovered_step.page_pool > tightened);
    assert!(recovered_step.page_pool - tightened <= 26 * MIB, "expand step bounded by 256 MiB/s over 100 ms");
    for _ in 0..120 {
        t += 100_000_000;
        let _ = ctrl.step(roomy, t);
    }
    assert_eq!(ctrl.current_pool, SERIES_X_POOL);
}

#[test]
fn live_budget_never_shrinks_when_shrink_safe_is_false() {
    let _guard = LIVE_BUDGET_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut pool = SERIES_X_POOL;
    let mut table = [0u64; 11];
    table[0] = SERIES_X_MAIN;
    let slots = LiveBudgetSlots {
        page_pool_budget: (&mut pool as *mut u64) as usize,
        stream_table: table.as_mut_ptr() as usize,
        shrink_safe: false,
    };
    register_live_budget(slots);
    assert!(!live_budget_active());
    step_live_budget(figures_of(10 * GIB, 12 * GIB), Instant::now());
    assert_eq!(pool, SERIES_X_POOL, "fail-safe keeps title budget untouched");
    assert_eq!(table[0], SERIES_X_MAIN);
}

#[test]
fn live_budget_writes_page_pool_and_stream_table_when_shrink_safe() {
    let _guard = LIVE_BUDGET_TEST_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut pool = SERIES_X_POOL;
    let mut table = [0u64; 11];
    table[0] = SERIES_X_MAIN;
    let slots = LiveBudgetSlots {
        page_pool_budget: (&mut pool as *mut u64) as usize,
        stream_table: table.as_mut_ptr() as usize,
        shrink_safe: true,
    };
    register_live_budget(slots);
    assert_eq!(live_budget_active(), live_budget_env_enabled());
    if live_budget_active() {
        let t0 = Instant::now();
        step_live_budget(figures_of(10 * GIB, 11 * GIB), t0);
        assert!(pool < SERIES_X_POOL);
        assert!(pool >= SERIES_S_FLOOR);
        assert!(table[0] < SERIES_X_MAIN);
        assert!(table[10] <= pool, "slot 10 reserve floor never exceeds page pool");
        assert_eq!(table[5], table[7], "slots 5 and 7 stay mirrored");
    }
    register_live_budget(LiveBudgetSlots { page_pool_budget: 0, stream_table: 0, shrink_safe: false });
}

#[test]
fn live_budget_step_logging_throttles_repeats_and_logs_direction_changes() {
    let mut ctrl = DynamicBudgetController::new(SERIES_X_POOL);
    assert!(ctrl.should_log_step(true, 0), "first tighten logs immediately");
    assert!(!ctrl.should_log_step(true, 500_000_000), "repeat within 2 s is throttled");
    assert!(ctrl.should_log_step(true, LIVE_LOG_INTERVAL_NS), "logs again after 2 s");
    assert!(ctrl.should_log_step(false, LIVE_LOG_INTERVAL_NS + 100_000_000), "direction flip logs immediately");
}

#[test]
fn ten_gib_target_margin_steers_before_budget_peak() {
    let mut ctrl = DynamicBudgetController::new(SERIES_X_POOL);
    let early = figures_of(10 * GIB, 9_100 * MIB);
    assert_eq!(early.target(), 8_960 * MIB);
    let step = ctrl.step(early, 0).expect("1/8 margin starts tightening before spikes reach 10 GiB");
    assert!(step.page_pool < SERIES_X_POOL);
    assert_eq!(ctrl.tighten_steps, 1);
}

#[test]
fn floor_squeeze_accumulates_persistent_excess_at_rate_limit_until_cap() {
    let mut ctrl = DynamicBudgetController::new(SERIES_S_FLOOR);
    let target = figures_of(10 * GIB, 0).target();
    let pressure = figures_of(10 * GIB, target + 100 * MIB);
    let max_step = align_down_64k(
        ((u128::from(LIVE_SQUEEZE_TRIM_RATE_BPS) * u128::from(LIVE_STEP_INTERVAL_NS)) / 1_000_000_000) as u64,
    )
    .max(PAGE_64K);
    let mut now_ns = 0u64;
    let mut steps = 0u64;
    let mut passed_excess = false;
    while ctrl.squeeze_trim < LIVE_MAX_SQUEEZE_TRIM {
        let prev = ctrl.squeeze_trim;
        let next = ctrl.step(pressure, now_ns).expect("accumulates squeeze trim under persistent excess");
        assert_eq!(next.page_pool, SERIES_S_FLOOR);
        let delta = ctrl.squeeze_trim - prev;
        assert!(delta > 0 && delta <= max_step, "step delta {delta} must be within rate limit {max_step}");
        if ctrl.squeeze_trim > 100 * MIB {
            passed_excess = true;
        }
        steps += 1;
        assert!(steps <= 64, "floor squeeze must reach cap within bounded steps");
        now_ns += LIVE_STEP_INTERVAL_NS;
    }
    assert!(passed_excess, "persistent 100 MiB excess must accumulate past 100 MiB");
    assert_eq!(ctrl.squeeze_trim, LIVE_MAX_SQUEEZE_TRIM);
    assert!(ctrl.step(pressure, now_ns).is_none(), "stops returning updates once capped");
    assert_eq!(ctrl.squeeze_trim, LIVE_MAX_SQUEEZE_TRIM);
}

#[test]
fn floor_squeeze_converges_small_excess_and_relaxes_after_cooldown() {
    let mut ctrl = DynamicBudgetController::new(SERIES_S_FLOOR);
    let target = figures_of(10 * GIB, 0).target();
    let small_excess = figures_of(10 * GIB, target + 16 * MIB);
    let mut t = 0u64;
    for expected_mib in [16u64, 32, 48] {
        let step = ctrl.step(small_excess, t).expect("small excess accumulates incrementally");
        assert_eq!(step.page_pool, SERIES_S_FLOOR);
        assert_eq!(ctrl.squeeze_trim, expected_mib * MIB);
        t += LIVE_STEP_INTERVAL_NS;
    }
    let roomy = figures_of(10 * GIB, 7 * GIB);
    let cooldown_end = ctrl.last_tighten_ns + LIVE_RECOVERY_COOLDOWN_NS;
    while t < cooldown_end {
        assert!(ctrl.step(roomy, t).is_none(), "holds squeeze trim during recovery cooldown");
        assert_eq!(ctrl.squeeze_trim, 48 * MIB);
        t += LIVE_STEP_INTERVAL_NS;
    }
    let mut prev_trim = ctrl.squeeze_trim;
    let first_relax = ctrl.step(roomy, t).expect("relaxes squeeze trim after cooldown");
    assert_eq!(first_relax.page_pool, SERIES_S_FLOOR);
    assert!(ctrl.squeeze_trim < prev_trim);
    prev_trim = ctrl.squeeze_trim;
    let mut relax_steps = 1u64;
    while ctrl.squeeze_trim > 0 {
        t += LIVE_STEP_INTERVAL_NS;
        let step = ctrl.step(roomy, t).expect("continues relaxing smoothly to zero");
        assert_eq!(step.page_pool, SERIES_S_FLOOR);
        assert!(ctrl.squeeze_trim < prev_trim);
        prev_trim = ctrl.squeeze_trim;
        relax_steps += 1;
        assert!(relax_steps <= 16, "squeeze trim must relax to zero within bounded steps");
    }
    assert_eq!(ctrl.squeeze_trim, 0);
    assert!(ctrl.step(roomy, t + LIVE_STEP_INTERVAL_NS).is_none(), "stops once fully relaxed");
}

static LIVE_BUDGET_TEST_LOCK: Mutex<()> = Mutex::new(());

/// In use above the new budget: the title is never told of a pool smaller than what it has handed out, and the pool follows as it frees.
#[test]
fn the_pool_is_never_lowered_below_what_is_in_use() {
    if !crate::test_child::run_in_isolated_child_with("VSV_TEST_CARDMEM", "cardmem::tests::the_pool_is_never_lowered_below_what_is_in_use", |_| ()) {
        return;
    }
    let numbers: &'static [AtomicU64; 13] = Box::leak(Box::new([const { AtomicU64::new(0) }; 13]));
    let at = |i: usize| std::ptr::from_ref(&numbers[i]) as usize;
    let (used, pool, main) = (&numbers[0], &numbers[1], &numbers[2]);
    crate::pager::for_test(at(0), at(1));
    let boot = align_down_64k(8 * GIB / 3);
    pool.store(boot, Relaxed);
    main.store(812 * MIB, Relaxed);
    register_live_budget(LiveBudgetSlots { page_pool_budget: at(1), stream_table: at(2), shrink_safe: true });
    if !live_budget_active() {
        return;
    }
    let t0 = Instant::now();
    let mut step = 0;
    let mut steps = |budget: u64, now: u64| {
        for _ in 0..40 {
            step += 1;
            step_live_budget(figures_of(budget, now), t0 + Duration::from_millis(200) * step);
        }
        pool.load(Relaxed)
    };
    used.store(2600 * MIB + 5, Relaxed);
    // Others take the card down to 3.5 GB.
    let held = steps(7 * GIB / 2, 8 * GIB);
    assert_eq!(held, 2600 * MIB + PAGE_64K, "what is in use");
    assert!(main.load(Relaxed) < 400 * MIB, "while its categories ask it to free");
    used.store(2000 * MIB, Relaxed);
    assert_eq!(steps(7 * GIB / 2, 8 * GIB), 2000 * MIB, "it follows");
    used.store(2100 * MIB, Relaxed);
    assert_eq!(steps(7 * GIB / 2, 8 * GIB), 2000 * MIB, "and does not rise again with the use");
    // What the title got past the budget, as it would have ended the game.
    (used.store(2300 * MIB, Relaxed), pool.store(2300 * MIB, Relaxed));
    assert_eq!(steps(7 * GIB / 2, 8 * GIB), 2300 * MIB);
    used.store(600 * MIB, Relaxed);
    assert_eq!(steps(7 * GIB / 2, 8 * GIB), 1_252_655_104, "down to the floor");
    assert_eq!(steps(7 * GIB / 2 + 200 * MIB, 8 * GIB), 1_252_655_104, "which a budget that moves a little leaves alone");
    assert_eq!(steps(4 * GIB, 8 * GIB), align_down_64k(4 * GIB / 3));
    assert_eq!(steps(8 * GIB, 8 * GIB), boot);
}

#[test]
fn a_drivers_lack_takes_the_small_way_whatever_the_switch_and_the_card_say() {
    let lack = Some("the driver has no sparse buffers");
    for asked in [None, Some(false), Some(true)] {
        for small in [false, true] {
            assert!(shares(asked, lack, || small), "{asked:?} {small}");
            assert_eq!(shares(asked, None, || small), asked.unwrap_or(small), "as before where nothing is missing");
            assert_eq!(refused_switch(asked, None), None);
        }
        assert_eq!(refused_switch(asked, lack).is_some(), asked == Some(false));
    }
}

#[test]
fn the_start_says_why_it_takes_the_small_way() {
    let lack = Some("the driver's largest buffer is 4 GiB");
    assert_eq!(small_reason(None, lack, false, false), "the driver's largest buffer is 4 GiB");
    assert_eq!(small_reason(None, None, true, false), "a card with little memory");
    assert_eq!(small_reason(None, lack, true, false), "a card with little memory, and the driver's largest buffer is 4 GiB");
    assert_eq!(small_reason(None, None, true, true), "a card with little memory left by other programs");
    assert_eq!(small_reason(Some(true), None, false, false), "as on a card with little memory, by VSV_ALIAS_SHARE=1");
    assert_eq!(small_reason(Some(false), None, true, false), "a card with little memory", "its areas alone");
}
