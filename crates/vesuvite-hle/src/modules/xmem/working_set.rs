use super::*;

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and what it uses (see below). No tools memory: a
/// retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "win64" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let (gpu_optimal, standard) = vesuvite_gpu::console::current().title_memory();
    // "Used" was all the process has committed, the layer's own memory and
    // the card's included (27 GB in one run's gameplay against a limit of
    // 13.5 GB): a title that budgets its streaming from these two figures
    // believes it is far over its limit. The title's own memory
    // ([`title_used`]) is told with `VSV_TITLE_MEMORY=title`, and then
    // both are logged, to compare.
    // What the title is told, logged at the first asking and at every 1,024th.
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    let logged = asked.is_multiple_of(1024);
    // The title's own figure only when it is told it: nothing of it is
    // recorded otherwise ([`tracking`]).
    let title = report_title_memory();
    let own = title.then(title_used).flatten();
    let process = crate::os::mem::process_commit_bytes();
    let Some((used, process)) = used_and_process(own, process, title) else {
        return 0;
    };
    let stats = WorkingSet {
        title_limit: gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed),
        title_used: used,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    if logged {
        tracing::info!(
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            told_mb = stats.title_used >> 20,
            title_mb = ?own.map(|own| own >> 20),
            process_mb = ?process.map(|process| process >> 20),
            "title memory: the title asked how much it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

static WORKING_SET_QUERY_FAILED: vesuvite_core::FaultCounter =
    vesuvite_core::FaultCounter::new(vesuvite_core::FaultKind::Fault, "hle.xmem", "working_set_query_failed");

/// What the title is told it uses, with the process's commit; `None` when the commit is unknown and the title's own figure is not told.
fn used_and_process(own: Option<usize>, process: std::io::Result<usize>, title: bool) -> Option<(usize, Option<usize>)> {
    match process {
        Ok(process) => Some((told(own, process, title), Some(process))),
        Err(e) => {
            if vesuvite_core::should_warn_pow2(WORKING_SET_QUERY_FAILED.hit()) {
                tracing::warn!(%e, "title memory: the process's commit is unknown");
            }
            own.filter(|_| title).map(|own| (own, None))
        }
    }
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "win64" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::debug!(kind, size, "XMemTransferMemory: called");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = vesuvite_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failed() -> std::io::Result<usize> {
        Err(std::io::Error::other("no commit figure"))
    }

    #[test]
    fn a_known_commit_is_told_unless_the_titles_own_figure_is() {
        assert_eq!(used_and_process(Some(5), Ok(9), true), Some((5, Some(9))));
        assert_eq!(used_and_process(Some(5), Ok(9), false), Some((9, Some(9))));
        assert_eq!(used_and_process(None, Ok(9), true), Some((9, Some(9))));
    }

    #[test]
    fn an_unknown_commit_is_counted_and_never_told_as_zero() {
        let before = WORKING_SET_QUERY_FAILED.get();
        assert_eq!(used_and_process(Some(5), failed(), true), Some((5, None)));
        assert_eq!(used_and_process(Some(5), failed(), false), None);
        assert_eq!(used_and_process(None, failed(), true), None);
        assert_eq!(WORKING_SET_QUERY_FAILED.get(), before + 3);
    }
}
