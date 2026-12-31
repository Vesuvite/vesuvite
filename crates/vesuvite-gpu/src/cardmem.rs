//! Card VRAM budget accounting, target margin, per-class eviction policy, and live title budget steering.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

pub(crate) mod moved;

/// Eviction/placement class for a VRAM pool in pressure-response order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work and dropped first under memory pressure.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// Returns the VRAM budget class of `pool` (kept streamed textures are separated by `crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// Sets the CLI VRAM budget cap (`vesuvite run --card-budget`) in bytes, overriding the system budget where lower.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget or VSV_CARD_BUDGET_MB); the lower of it and the system's holds", b >> 20);
    }
}

/// The budget the launch asked for (`--card-budget`), in bytes; 0: none.
pub(crate) fn asked() -> u64 {
    ASKED.load(Relaxed)
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory, all of it, or the launch's budget where that is lower: what kind of card it is, whatever other programs hold of it now.
    pub(crate) size: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    fn of(system: u64, used: u64, size: u64, asked: u64) -> Self {
        let most = if asked == 0 { u64::MAX } else { asked };
        // A card whose size nobody knows is one of its budget.
        let size = if size == 0 { system } else { size };
        Self { budget: system.min(most), system, size: size.min(most), used }
    }

    /// Whether other programs hold so much of a card that is not small that the big way does not fit in the rest.
    fn is_held_by_others(&self) -> bool {
        !is_small(self.size) && self.budget < BIG_WAY_NEEDS
    }

    /// Whether a game that starts now takes a small card's way: on a small card, or with no more left of a large one.
    fn starts_small(&self) -> bool {
        is_small(self.size) || self.is_held_by_others()
    }

    /// Target VRAM ceiling: the budget minus an eighth (at least [`MARGIN_LEAST`]).
    pub(crate) fn target(&self) -> u64 {
        self.budget.saturating_sub((self.budget / 8).max(MARGIN_LEAST))
    }

    /// Free-space reserve held in streamed texture heaps near the target: a sixteenth of the budget clamped to [`RESERVE_LEAST`]..=[`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }

    /// The free space the streamed heaps still want beyond `idle` bytes of their own: the reserve less what the target leaves for growth; idle space never counts against use past the target, which falls only as heaps go back.
    pub(crate) fn wanted_free(&self, idle: u64) -> u64 {
        self.reserve().saturating_sub(self.target().saturating_sub(self.used)).saturating_sub(idle)
    }
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 256 << 20;

/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// Cached frame snapshot of system VRAM figures and streamed heap bytes.
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
}

static LOOK: Mutex<Look> = Mutex::new(Look { frame: 0, at: None, figures: None, heaps: 0 });

/// Queries system VRAM figures at most once per frame (or every [`HELD`] between frames) and ticks live budget steering.
fn look() -> (Option<Figures>, u64) {
    let frame = crate::frame::current();
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return (l.figures, l.heaps);
    }
    let asked = ASKED.load(Relaxed);
    let host = crate::host::host();
    let taken = || crate::backend::backend().and_then(|b| b.ram_taken());
    // Our own share on both sides of the one asking, for `moved`.
    let (before, groups, after) = (taken(), host.and_then(|h| h.video_memory_groups()), taken());
    l.figures = groups.map(|[[system, used, size, _], _]| Figures::of(system, used, size, asked));
    if let Some(f) = l.figures {
        say_at_start(&f);
    }
    l.heaps = streamed_heaps();
    PLACED_SINCE.store(0, Relaxed);
    (l.frame, l.at) = (frame, Some(Instant::now()));
    add(LOOKS, 1);
    if l.figures.is_some_and(|f| f.used > f.target()) {
        add(LOOKS_OVER, 1);
    }
    let out = (l.figures, l.heaps);
    drop(l);
    if host.is_some() {
        moved::look(before, groups, after);
    }
    if let Some(f) = out.0 {
        say_unsteered(&f);
        step_live_budget(f, Instant::now());
    }
    out
}

/// The first figures, once.
fn say_at_start(f: &Figures) {
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        let small_way = STARTED.get_or_init(|| *f).starts_small();
        if f.is_held_by_others() {
            let (size_mb, budget_mb) = (f.size >> 20, f.budget >> 20);
            tracing::warn!(size_mb, budget_mb, small_way, "card memory: other programs hold much of this card; the game runs as on a small one until it is started again, and the title streams less while they do");
            eprintln!("vesuvite: only {budget_mb} MB of this card's {size_mb} MB are free for the game, as other programs hold the rest; it runs as on a small card, with less sharp textures. For the full speed close them and start the game again");
        }
    });
}

/// Once: more is in use than there is room for, and nothing lowers what the title streams.
fn say_unsteered(f: &Figures) {
    static SAID: std::sync::Once = std::sync::Once::new();
    if f.used > f.target() && !live_budget_active() {
        SAID.call_once(|| {
            let (used_mb, budget_mb) = (f.used >> 20, f.budget >> 20);
            tracing::warn!(used_mb, budget_mb, by_choice = !live_budget_env_enabled(), "card memory: over the target, and the steering of the title's streaming budget is off: nothing makes room (said once)");
            eprintln!("vesuvite: the game uses {used_mb} MB of the card's {budget_mb} MB and its streaming budget is not steered; what does not fit goes to slow memory");
        });
    }
}

/// Refreshes card memory figures and ticks live budget steering.
pub fn refresh() {
    let _ = figures();
}

/// Evaluates live budget steering against explicit `used` and `budget` byte counts.
pub fn note(used: u64, budget: u64) {
    let asked = ASKED.load(Relaxed);
    step_live_budget(Figures::of(budget, used, 0, asked), Instant::now());
}

const PAGE_64K: u64 = 64 << 10;
const SERIES_X_POOL: u64 = 0x1_85c0_0000;
const SERIES_S_FLOOR: u64 = 0x0_f890_0000;
const SERIES_X_MAIN: u64 = 0x73f0_0000;
const SERIES_S_MAIN: u64 = 0x4050_0000;
const SERIES_X_TRIM_BINK: u64 = 0x0f60_0000;
const SERIES_S_TRIM_BINK: u64 = 0x0600_0000;
const SERIES_X_RENDER_DEPS: u64 = 0x0c80_0000;
const SERIES_S_RENDER_DEPS: u64 = 0x0640_0000;
const SERIES_X_INLINE_UV: u64 = 0x0400_0000;
const SERIES_S_INLINE_UV: u64 = 0x0100_0000;
const MAX_EVICTION_RESERVE: u64 = 256 << 20;
const LIVE_STEP_INTERVAL_NS: u64 = 100_000_000;
const LIVE_RECOVERY_COOLDOWN_NS: u64 = 3_000_000_000;
const LIVE_TIGHTEN_RATE_BPS: u64 = 768 << 20;
const LIVE_PRESSURE_TIGHTEN_RATE_BPS: u64 = 1536 << 20;
const LIVE_EXPAND_RATE_BPS: u64 = 256 << 20;
const LIVE_EXPAND_DEADBAND: u64 = 384 << 20;
const LIVE_MAX_SQUEEZE_TRIM: u64 = 512 << 20;
const LIVE_SQUEEZE_TRIM_RATE_BPS: u64 = 256 << 20;
const LIVE_SQUEEZE_RELAX_RATE_BPS: u64 = 128 << 20;
const LIVE_LOG_INTERVAL_NS: u64 = 2_000_000_000;
/// How far the budget has to move for a small card's floor to follow it.
const FLOOR_MOVES_BY: u64 = 256 << 20;
const OUT_OF_REACH_NS: u64 = 10_000_000_000;

#[inline]
const fn align_down_64k(v: u64) -> u64 {
    v & !(PAGE_64K - 1)
}

fn lerp_64k(lo: u64, hi: u64, num: u64, den: u64) -> u64 {
    if num == 0 || hi <= lo {
        return lo;
    }
    if num >= den {
        return hi;
    }
    let delta = ((u128::from(hi - lo) * u128::from(num)) / u128::from(den)) as u64;
    align_down_64k(lo + delta).clamp(lo, hi)
}

fn reserve_ramp_floor_for_pool(page_pool: u64) -> u64 {
    let pool = align_down_64k(page_pool);
    if pool == 0 {
        return 0;
    }
    let max_reserve = MAX_EVICTION_RESERVE.min(align_down_64k(pool / 8));
    pool.saturating_sub(max_reserve)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScaledBudgets {
    page_pool: u64,
    main: u64,
    trim_and_bink: u64,
    render_deps_and_models: u64,
    inline_and_uv_deferred: u64,
}

impl ScaledBudgets {
    /// These in the ratio of `page_pool` to the pool they are for.
    fn share(self, page_pool: u64) -> Self {
        let of = |own: u64| align_down_64k((u128::from(own) * u128::from(page_pool) / u128::from(self.page_pool.max(1))) as u64);
        Self {
            page_pool,
            main: of(self.main),
            trim_and_bink: of(self.trim_and_bink),
            render_deps_and_models: of(self.render_deps_and_models),
            inline_and_uv_deferred: of(self.inline_and_uv_deferred),
        }
    }
}

fn scale_category_budgets(page_pool: u64, floor_squeeze_trim: u64) -> ScaledBudgets {
    let pool = align_down_64k(page_pool);
    let out = if pool <= SERIES_S_FLOOR {
        ScaledBudgets {
            page_pool: pool,
            main: SERIES_S_MAIN,
            trim_and_bink: SERIES_S_TRIM_BINK,
            render_deps_and_models: SERIES_S_RENDER_DEPS,
            inline_and_uv_deferred: SERIES_S_INLINE_UV,
        }
    } else if pool >= SERIES_X_POOL {
        let scaled_main = align_down_64k(((u128::from(SERIES_X_MAIN) * u128::from(pool)) / u128::from(SERIES_X_POOL)) as u64);
        ScaledBudgets {
            page_pool: pool,
            main: SERIES_X_MAIN.max(scaled_main),
            trim_and_bink: SERIES_X_TRIM_BINK,
            render_deps_and_models: SERIES_X_RENDER_DEPS,
            inline_and_uv_deferred: SERIES_X_INLINE_UV,
        }
    } else {
        let num = pool - SERIES_S_FLOOR;
        let den = SERIES_X_POOL - SERIES_S_FLOOR;
        ScaledBudgets {
            page_pool: pool,
            main: lerp_64k(SERIES_S_MAIN, SERIES_X_MAIN, num, den),
            trim_and_bink: lerp_64k(SERIES_S_TRIM_BINK, SERIES_X_TRIM_BINK, num, den),
            render_deps_and_models: lerp_64k(SERIES_S_RENDER_DEPS, SERIES_X_RENDER_DEPS, num, den),
            inline_and_uv_deferred: lerp_64k(SERIES_S_INLINE_UV, SERIES_X_INLINE_UV, num, den),
        }
    };
    squeezed(out, floor_squeeze_trim)
}

/// `out` with `floor_squeeze_trim` bytes less in its categories.
fn squeezed(mut out: ScaledBudgets, floor_squeeze_trim: u64) -> ScaledBudgets {
    if floor_squeeze_trim > 0 {
        let min_main = (512u64 << 20).min(out.main);
        let min_bink = (48u64 << 20).min(out.trim_and_bink);
        let min_deps = (64u64 << 20).min(out.render_deps_and_models);
        let cap_main = out.main.min(SERIES_S_MAIN) - min_main;
        let cap_bink = out.trim_and_bink.min(SERIES_S_TRIM_BINK) - min_bink;
        let cap_deps = out.render_deps_and_models.min(SERIES_S_RENDER_DEPS) - min_deps;
        let total_cap = (cap_main + cap_bink + cap_deps).max(1);
        let trim = floor_squeeze_trim.min(LIVE_MAX_SQUEEZE_TRIM);
        let d_main = align_down_64k(((u128::from(cap_main) * u128::from(trim)) / u128::from(total_cap)) as u64);
        let d_bink = align_down_64k(((u128::from(cap_bink) * u128::from(trim)) / u128::from(total_cap)) as u64);
        let d_deps = align_down_64k(((u128::from(cap_deps) * u128::from(trim)) / u128::from(total_cap)) as u64);
        out.main = out.main.saturating_sub(d_main).max(min_main);
        out.trim_and_bink = out.trim_and_bink.saturating_sub(d_bink).max(min_bink);
        out.render_deps_and_models = out.render_deps_and_models.saturating_sub(d_deps).max(min_deps);
    }
    out
}

/// Guest memory slots registered by hooks for live VRAM budget steering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveBudgetSlots {
    pub page_pool_budget: usize,
    pub stream_table: usize,
    pub shrink_safe: bool,
}

#[derive(Clone, Debug)]
struct DynamicBudgetController {
    boot_pool: u64,
    /// What the title has at the start where that is less than a Series S's: its budgets keep their ratio then.
    small: Option<ScaledBudgets>,
    current_pool: u64,
    floor_pool: u64,
    /// The budget `floor_pool` goes by, on a small card.
    floor_budget: u64,
    squeeze_trim: u64,
    has_last_step: bool,
    last_step_ns: u64,
    has_last_tighten: bool,
    last_tighten_ns: u64,
    tighten_steps: u64,
    expand_steps: u64,
    last_log_ns: Option<u64>,
    last_log_tighten: Option<bool>,
}

impl DynamicBudgetController {
    fn new(boot_pool: u64) -> Self {
        let aligned = align_down_64k(boot_pool);
        Self {
            boot_pool: aligned,
            small: None,
            current_pool: aligned,
            floor_pool: aligned.min(SERIES_S_FLOOR),
            floor_budget: 0,
            squeeze_trim: 0,
            has_last_step: false,
            last_step_ns: 0,
            has_last_tighten: false,
            last_tighten_ns: 0,
            tighten_steps: 0,
            expand_steps: 0,
            last_log_ns: None,
            last_log_tighten: None,
        }
    }

    /// For a card so small that the title's budgets were lowered below a Series S's to `boot`: they go down to a third of the budget of the moment ([`Self::small_floor`]), what the title would have had if it had started with that, and never above it.
    fn small(boot: ScaledBudgets) -> Self {
        let mut this = Self::new(boot.page_pool);
        this.floor_pool = boot.page_pool;
        this.small = Some(boot);
        this
    }

    /// The least pool while `budget` is the card's: a third of it. A small card's use is over the target most of the time, and little of it is streamed, so the floor is where the title lives and not an exception. Never below seven sixteenths of `boot_pool`, what 3.5 GB of an 8 GB card give.
    fn small_floor(boot_pool: u64, budget: u64) -> u64 {
        align_down_64k(budget / 3).clamp(align_down_64k(boot_pool / 16 * 7), boot_pool)
    }

    fn budgets(&self) -> ScaledBudgets {
        match self.small {
            Some(boot) => squeezed(boot.share(self.current_pool), self.squeeze_trim),
            None => scale_category_budgets(self.current_pool, self.squeeze_trim),
        }
    }

    fn should_log_step(&mut self, tightened: bool, now_ns: u64) -> bool {
        let edge = (tightened && self.current_pool == self.floor_pool && self.squeeze_trim == 0)
            || (!tightened && self.current_pool == self.boot_pool && self.squeeze_trim == 0);
        let due = self.last_log_tighten != Some(tightened)
            || edge
            || self.last_log_ns.is_none_or(|prev| now_ns.saturating_sub(prev) >= LIVE_LOG_INTERVAL_NS);
        if due {
            self.last_log_ns = Some(now_ns);
            self.last_log_tighten = Some(tightened);
        }
        due
    }

    fn step(&mut self, f: Figures, now_ns: u64) -> Option<ScaledBudgets> {
        if self.boot_pool == 0 || f.budget == 0 {
            return None;
        }
        let dt_ns = if self.has_last_step {
            let elapsed = now_ns.saturating_sub(self.last_step_ns);
            if elapsed < LIVE_STEP_INTERVAL_NS {
                return None;
            }
            elapsed
        } else {
            LIVE_STEP_INTERVAL_NS
        };
        self.has_last_step = true;
        self.last_step_ns = now_ns;
        let clamped_dt = dt_ns.clamp(LIVE_STEP_INTERVAL_NS, 1_000_000_000);
        let target = f.target();
        if let Some(boot) = self.small {
            // The budget moves by a little all the time.
            if f.budget.abs_diff(self.floor_budget) >= FLOOR_MOVES_BY {
                self.floor_budget = f.budget;
            }
            self.floor_pool = Self::small_floor(boot.page_pool, self.floor_budget);
            // Other programs gave some back.
            if self.current_pool < self.floor_pool {
                self.current_pool = self.floor_pool;
                self.expand_steps += 1;
                return Some(self.budgets());
            }
        }
        if f.used > target {
            let excess = f.used - target;
            let rate = if f.used > f.budget { LIVE_PRESSURE_TIGHTEN_RATE_BPS } else { LIVE_TIGHTEN_RATE_BPS };
            let max_drop = align_down_64k(((u128::from(rate) * u128::from(clamped_dt)) / 1_000_000_000) as u64).max(PAGE_64K);
            self.has_last_tighten = true;
            self.last_tighten_ns = now_ns;
            if self.current_pool > self.floor_pool {
                let drop = align_down_64k(excess.min(max_drop)).max(PAGE_64K);
                let next_pool = align_down_64k(self.current_pool.saturating_sub(drop)).clamp(self.floor_pool, self.boot_pool);
                if next_pool < self.current_pool {
                    self.current_pool = next_pool;
                    self.tighten_steps += 1;
                    return Some(self.budgets());
                }
            }
            let remaining = LIVE_MAX_SQUEEZE_TRIM.saturating_sub(self.squeeze_trim);
            if remaining > 0 {
                let max_step = align_down_64k(
                    ((u128::from(LIVE_SQUEEZE_TRIM_RATE_BPS) * u128::from(clamped_dt)) / 1_000_000_000) as u64,
                )
                .max(PAGE_64K);
                let add = align_down_64k(excess.min(max_step)).max(PAGE_64K).min(remaining);
                let next_trim = align_down_64k(self.squeeze_trim.saturating_add(add)).min(LIVE_MAX_SQUEEZE_TRIM);
                if next_trim > self.squeeze_trim {
                    self.squeeze_trim = next_trim;
                    self.tighten_steps += 1;
                    return Some(self.budgets());
                }
            }
            return None;
        }
        if self.has_last_tighten && now_ns < self.last_tighten_ns.saturating_add(LIVE_RECOVERY_COOLDOWN_NS) {
            return None;
        }
        let headroom = target.saturating_sub(f.used);
        if headroom <= LIVE_EXPAND_DEADBAND {
            return None;
        }
        let usable_headroom = headroom - LIVE_EXPAND_DEADBAND;
        if self.current_pool < self.boot_pool {
            let max_grow = align_down_64k(((u128::from(LIVE_EXPAND_RATE_BPS) * u128::from(clamped_dt)) / 1_000_000_000) as u64).max(PAGE_64K);
            let grow = align_down_64k(usable_headroom.min(max_grow)).max(PAGE_64K);
            let next_pool = align_down_64k(self.current_pool.saturating_add(grow)).min(self.boot_pool);
            if next_pool > self.current_pool {
                self.current_pool = next_pool;
                if self.squeeze_trim > 0 {
                    let max_relax = align_down_64k(((u128::from(LIVE_SQUEEZE_RELAX_RATE_BPS) * u128::from(clamped_dt)) / 1_000_000_000) as u64).max(PAGE_64K);
                    self.squeeze_trim = self.squeeze_trim.saturating_sub(max_relax);
                }
                self.expand_steps += 1;
                return Some(self.budgets());
            }
        } else if self.squeeze_trim > 0 {
            let max_relax = align_down_64k(((u128::from(LIVE_SQUEEZE_RELAX_RATE_BPS) * u128::from(clamped_dt)) / 1_000_000_000) as u64).max(PAGE_64K);
            let next_trim = self.squeeze_trim.saturating_sub(max_relax);
            if next_trim < self.squeeze_trim {
                self.squeeze_trim = next_trim;
                self.expand_steps += 1;
                return Some(self.budgets());
            }
        }
        None
    }
}

struct LiveBudgetState {
    slots: Option<LiveBudgetSlots>,
    epoch: Option<Instant>,
    controller: Option<DynamicBudgetController>,
}

static LIVE_BUDGET: Mutex<LiveBudgetState> = Mutex::new(LiveBudgetState {
    slots: None,
    epoch: None,
    controller: None,
});
static LIVE_BUDGET_ACTIVE: AtomicBool = AtomicBool::new(false);

fn live_budget_env_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("VSV_LIVE_BUDGET").as_deref() != Some(std::ffi::OsStr::new("0")))
}

fn read_slot_u64(addr: usize) -> Option<u64> {
    if addr == 0 || !addr.is_multiple_of(std::mem::align_of::<AtomicU64>()) {
        return None;
    }
    let val = unsafe { AtomicU64::from_ptr(addr as *mut u64).load(Acquire) };
    Some(val)
}

fn write_slot_u64(addr: usize, value: u64) {
    if addr == 0 || !addr.is_multiple_of(std::mem::align_of::<AtomicU64>()) {
        return;
    }
    unsafe { AtomicU64::from_ptr(addr as *mut u64).store(value, Release) };
}

fn publish_live_budgets(slots: LiveBudgetSlots, b: ScaledBudgets) {
    if !slots.shrink_safe || slots.page_pool_budget == 0 || b.page_pool == 0 {
        return;
    }
    let Some(old_pool) = read_slot_u64(slots.page_pool_budget) else {
        return;
    };
    let shrinking = b.page_pool < old_pool;
    let table_ok = slots.stream_table != 0 && slots.stream_table.is_multiple_of(std::mem::align_of::<AtomicU64>());
    let floor_slot = slots.stream_table.saturating_add(10 * std::mem::size_of::<u64>());
    let new_floor = reserve_ramp_floor_for_pool(b.page_pool);
    if shrinking && table_ok {
        write_slot_u64(floor_slot, new_floor);
    }
    write_slot_u64(slots.page_pool_budget, b.page_pool);
    if table_ok {
        write_slot_u64(slots.stream_table, b.main);
        write_slot_u64(slots.stream_table + 8, b.trim_and_bink);
        write_slot_u64(slots.stream_table + 16, b.render_deps_and_models);
        write_slot_u64(slots.stream_table + 40, b.inline_and_uv_deferred);
        write_slot_u64(slots.stream_table + 56, b.inline_and_uv_deferred);
        if !shrinking {
            write_slot_u64(floor_slot, new_floor);
        }
    }
}

/// Registers the title's live budget memory slots for dynamic VRAM steering.
pub fn register_live_budget(slots: LiveBudgetSlots) {
    let active = slots.shrink_safe && slots.page_pool_budget != 0 && live_budget_env_enabled();
    let mut state = LIVE_BUDGET.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    state.slots = Some(slots);
    state.epoch = None;
    state.controller = None;
    LIVE_BUDGET_ACTIVE.store(active, Release);
    tracing::info!(
        page_pool_budget = format_args!("{:#x}", slots.page_pool_budget),
        stream_table = format_args!("{:#x}", slots.stream_table),
        shrink_safe = slots.shrink_safe,
        active,
        "card memory: live VRAM budget slots registered"
    );
}

/// The title's budgets were lowered for this card (`crate::pager`): the steering starts anew from what they are now, and never goes above it.
pub(crate) fn title_budgets_lowered() {
    LIVE_BUDGET.lock().unwrap_or_else(std::sync::PoisonError::into_inner).controller = None;
}

/// Returns whether live VRAM budget steering is active and shrink-safe.
pub fn live_budget_active() -> bool {
    LIVE_BUDGET_ACTIVE.load(Acquire)
}

fn step_live_budget(f: Figures, now: Instant) {
    if !live_budget_active() {
        return;
    }
    let mut state = LIVE_BUDGET.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(slots) = state.slots else {
        return;
    };
    if !slots.shrink_safe || !live_budget_env_enabled() {
        return;
    }
    let epoch = *state.epoch.get_or_insert(now);
    let now_ns = now.saturating_duration_since(epoch).as_nanos() as u64;
    if state.controller.is_none() {
        let Some(boot_pool) = read_slot_u64(slots.page_pool_budget) else {
            return;
        };
        if boot_pool < PAGE_64K {
            return;
        }
        let category = |i: usize| read_slot_u64(slots.stream_table + i * 8);
        let categories = (boot_pool < SERIES_S_FLOOR && slots.stream_table != 0).then(|| {
            Some(ScaledBudgets { page_pool: boot_pool, main: category(0)?, trim_and_bink: category(1)?, render_deps_and_models: category(2)?, inline_and_uv_deferred: category(5)? })
        });
        state.controller = Some(categories.flatten().map_or_else(|| DynamicBudgetController::new(boot_pool), DynamicBudgetController::small));
    }
    let Some(ctrl) = state.controller.as_mut() else {
        return;
    };
    let prev_tighten = ctrl.tighten_steps;
    let next = ctrl.step(f, now_ns);
    // The title frees what is over its categories' budgets, a little at a time, and refuses all else until it is below the pool's: that one follows what is in use and is never below it.
    let pool = ctrl.budgets().page_pool;
    let now = read_slot_u64(slots.page_pool_budget).unwrap_or(pool);
    let held = crate::pager::least_budget(now).map_or(pool, |least| pool.max(least));
    if next.is_some() || held != now {
        publish_live_budgets(slots, ScaledBudgets { page_pool: held, ..ctrl.budgets() });
    }
    say_out_of_reach(ctrl, &f, held, now_ns);
    if let Some(next) = next {
        let tightened = ctrl.tighten_steps > prev_tighten;
        if ctrl.should_log_step(tightened, now_ns) {
            tracing::info!(
                action = if tightened { "tighten" } else { "expand" },
                used_mib = f.used >> 20,
                target_mib = f.target() >> 20,
                budget_mib = f.budget >> 20,
                pool_mib = next.page_pool >> 20,
                main_mib = next.main >> 20,
                squeeze_mib = ctrl.squeeze_trim >> 20,
                tighten_steps = ctrl.tighten_steps,
                expand_steps = ctrl.expand_steps,
                "card memory: live VRAM budget steered"
            );
        }
    }
}

/// Once: the title streams as little as it may, and the use has been over the target for ten seconds all the same.
fn say_out_of_reach(ctrl: &DynamicBudgetController, f: &Figures, pool: u64, now_ns: u64) {
    static SINCE: AtomicU64 = AtomicU64::new(u64::MAX);
    static SAID: std::sync::Once = std::sync::Once::new();
    if f.used <= f.target() || ctrl.current_pool > ctrl.floor_pool || ctrl.squeeze_trim < LIVE_MAX_SQUEEZE_TRIM {
        SINCE.store(u64::MAX, Relaxed);
        return;
    }
    let since = SINCE.fetch_min(now_ns, Relaxed).min(now_ns);
    if now_ns - since >= OUT_OF_REACH_NS {
        SAID.call_once(|| {
            tracing::warn!(used_mb = f.used >> 20, target_mb = f.target() >> 20, budget_mb = f.budget >> 20, pool_mb = pool >> 20, floor_mb = ctrl.floor_pool >> 20, "card memory: over the target with the title's streaming at its least: the target cannot be reached here (said once)");
        });
    }
}

/// The card's memory as the layer goes by it this frame, or `None` if unreported.
pub(crate) fn figures() -> Option<Figures> {
    look().0
}

/// Streamed texture mip-band drop (0..=2) requested via settings (`Target::TextureDetail`).
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// Maximum mip-band levels [`ask_texture_drop`] can remove while keeping the coarsest band.
const MOST_TEXTURE_DROP: u32 = 2;

/// Number of mip bands dropped below the title's choice.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        vesuvite_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Whether the streamed texture heaps may grow by `bytes` while staying at or under the VRAM target.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let (Some(f), at_look) = look() else { return true };
    within_target(f, streamed_heaps().saturating_sub(at_look), bytes)
}

/// The bytes of the streamed textures' heaps now.
fn streamed_heaps() -> u64 {
    crate::backend::backend().and_then(|b| b.streamed_allocator_stats()).map_or(0, |s| s.heaps_bytes)
}

/// Whether the use, with `grown` bytes the heaps grew by and `bytes` more, stays at or under the target.
fn within_target(f: Figures, grown: u64, bytes: u64) -> bool {
    f.used.saturating_add(grown).saturating_add(bytes) <= f.target()
}

/// Whether a shadow copy of `bytes` may reside in VRAM (keeping usage under four fifths of the budget).
pub(crate) fn may_place(bytes: u64) -> bool {
    let Some(f) = figures() else { return true };
    let may = f.used + PLACED_SINCE.load(Relaxed) + bytes <= f.budget / 10 * 8;
    if may {
        PLACED_SINCE.fetch_add(bytes, Relaxed);
    }
    may
}

/// Whether `bytes` more fit on the card with its use at or under the target, counted with what was allowed since the frame's look; where the system reports no figures, on a card that is not small.
pub(crate) fn has_room(bytes: u64) -> bool {
    let has = figures().map_or_else(|| !share_pool(), |f| within_target(f, PLACED_SINCE.load(Relaxed), bytes));
    if has {
        PLACED_SINCE.fetch_add(bytes, Relaxed);
    }
    has
}

/// Whether a placed arena of `bytes` may be made (`crate::shadow::placed`): its card memory, with what was allowed since the frame's look, keeps the use at or under the target; with no figures it may. A refusal is counted, and the object keeps the copy path.
pub(crate) fn may_place_arena(bytes: u64) -> bool {
    let Some(f) = figures() else { return true };
    let may = within_target(f, PLACED_SINCE.load(Relaxed), bytes);
    if may {
        PLACED_SINCE.fetch_add(bytes, Relaxed);
    } else {
        add(ARENAS_REFUSED, 1);
    }
    may
}

/// Whether this run takes the way of a small card, one of 12 GB or less by its size, or a larger one with no more free at the start ([`Figures::starts_small`]): `VSV_ALIAS_SHARE=1` or `0` says it for the run. A driver that cannot hold the alias pool ([`driver_lack`]) leaves no other way. On one the alias pool's host copies share memory (`crate::poolheap`), geometry past its first four large buffers is on the card only while the use is under the target, else in RAM (`crate::pieces`), and the buffer heap's areas past the first mapped one of each kind the CPU writes are made as they are needed, those in RAM ([`room_for_areas`]).
///
/// What that costs, one city run each on a 4090 at 1440p (24 Dec 2026): 9.3 GB of card memory in place of 10.7, and 25.8 ms on the card in place of 23.4. The part that can be seen is the copies back behind the lists (1.0 ms a frame) and the reads of the areas in RAM (80 MB of them). Parked until the big path is where it should be: making these two cheaper.
pub(crate) fn share_pool() -> bool {
    shares(asked_way(), driver_lack(), room_as_small)
}

/// [`share_pool`] by what `VSV_ALIAS_SHARE` asks, what the driver lacks and whether the start is a small card's.
fn shares(asked: Option<bool>, lack: Option<&str>, small: impl FnOnce() -> bool) -> bool {
    lack.is_some() || asked.unwrap_or_else(small)
}

/// What `VSV_ALIAS_SHARE` asks for.
fn asked_way() -> Option<bool> {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("VSV_ALIAS_SHARE").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    *ASKED
}

/// The reserved buffers over the alias pool's window (`crate::fixed::alias`): itself and two for elements of 12 bytes.
const POOL_BUFFERS: u32 = 3;

/// What the driver lacks to hold the alias pool in buffers of its own, asked once; `None` where it lacks nothing, or with no backend yet.
pub(crate) fn driver_lack() -> Option<&'static str> {
    static LACK: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let known = LACK.get().or_else(|| {
        let backend = crate::backend::backend()?;
        Some(LACK.get_or_init(|| backend.holds_reserved(vesuvite_gpu_abi::address_map::ALIAS_POOL.len, POOL_BUFFERS).err()))
    });
    known?.as_deref()
}

/// Whether `VSV_ALIAS_SHARE=0` asks for what the driver cannot hold: what the refused start says.
pub(crate) fn switch_refused() -> Option<String> {
    refused_switch(asked_way(), driver_lack())
}

fn refused_switch(asked: Option<bool>, lack: Option<&str>) -> Option<String> {
    let gib = vesuvite_gpu_abi::address_map::ALIAS_POOL.len >> 30;
    lack.filter(|_| asked == Some(false)).map(|lack| format!("VSV_ALIAS_SHARE=0 asks for the alias pool in {POOL_BUFFERS} sparse buffers of {gib} GiB, and {lack}: leave it unset"))
}

/// Why this run takes the small way, for the start's lines.
pub(crate) fn why_small() -> String {
    let held = started().is_some_and(|f| f.is_held_by_others());
    small_reason(asked_way(), driver_lack(), room_as_small(), held)
}

fn small_reason(asked: Option<bool>, lack: Option<&str>, small: bool, held: bool) -> String {
    let memory = match (small, held) {
        (true, true) => Some("a card with little memory left by other programs"),
        (true, false) => Some("a card with little memory"),
        (false, _) => (asked == Some(true)).then_some("as on a card with little memory, by VSV_ALIAS_SHARE=1"),
    };
    memory.into_iter().chain(lack).collect::<Vec<_>>().join(", and ")
}

/// [`Figures::starts_small`] of the first reported figures, for the run: a layout made by it never changes.
fn room_as_small() -> bool {
    started().is_some_and(|f| f.starts_small())
}

/// What other programs left of a card that is not small, where the run started the small way for that: the title's streaming is sized by it too.
pub(crate) fn left_by_others() -> Option<u64> {
    started().filter(Figures::is_held_by_others).map(|f| f.budget)
}

/// The first reported figures.
fn started() -> Option<Figures> {
    STARTED.get().copied().or_else(|| figures().map(|f| *STARTED.get_or_init(|| f)))
}

static STARTED: std::sync::OnceLock<Figures> = std::sync::OnceLock::new();

/// Whether the card has room for the buffer heap's areas from the start, mapped memory for what the CPU writes among them (`crate::areas`): on none that is small, has no more free or whose driver cannot hold the alias pool ([`share_pool`]), whatever `VSV_ALIAS_SHARE` says of its alias pool.
pub(crate) fn room_for_areas() -> bool {
    !share_pool() && !room_as_small()
}

/// Whether a card of `size` bytes is a small one.
fn is_small(size: u64) -> bool {
    size < SMALL_BELOW
}

/// The least size of a card that is not small, and the least budget it runs well with: a card of 16 GB has it with a desktop on it, one of 12 never. The city takes 10.7 GB on the big path, which a card of 12 GB has not left beside a desktop.
const SMALL_BELOW: u64 = 14 << 30;

/// The least budget the big way fits in: 10.7 GB of the city stay at the target, an eighth below it. Less than [`SMALL_BELOW`], as a large card may have a full desktop on it.
const BIG_WAY_NEEDS: u64 = (123 << 30) / 10;

/// The bytes [`may_place`] allowed since the last look at the system.
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target and textures given a dedicated heap of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed, 4 KiB placements, and bytes saved below default alignment.
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
/// Placed arenas refused for the target ([`may_place_arena`]).
const ARENAS_REFUSED: usize = 9;
const COUNTS: usize = 10;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// Formats the VRAM budget section of the periodic memory account line (`crate::hostmem::line`).
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let idle = a.free[crate::hostmem::Place::Card as usize];
    let by = by_class(a.largest(crate::hostmem::Place::Card), kept, idle, f.used);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::backend::backend().and_then(|b| b.streamed_allocator_stats()).map_or(String::new(), |s| {
        format!(
            "; the streamed textures' heaps: {} blocks {} MB, {} MB in textures of their own",
            s.block_count,
            mb(s.heaps_bytes),
            mb(s.taken_bytes.saturating_sub(s.pooled_bytes))
        )
    });
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required), idle in the layer's heaps {}{heaps}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB; {} placed arenas refused for the target",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        mb(idle),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
        c[ARENAS_REFUSED],
    )
}

/// The card's use by class from the pools' bytes, `kept` bytes of kept textures (the streamed pool's cache) and `idle` bytes of the heaps' free space, which is no class's: what no pool or idle space names is required.
fn by_class(pools: impl IntoIterator<Item = (Pool, u64)>, kept: u64, idle: u64, used: u64) -> [u64; CLASSES.len()] {
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in pools {
        by[class(pool) as usize] += bytes;
    }
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept;
    let named = by.iter().sum::<u64>() + idle;
    by[Class::Required as usize] += used.saturating_sub(named);
    by
}

#[cfg(test)]
#[path = "cardmem_tests.rs"]
mod tests;
