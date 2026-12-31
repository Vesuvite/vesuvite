//! Final host code of vertex, mesh and linked pixel stages: kept from the first pipeline that needs it to the end of the start, then let go, and with it the code of programs translated for a pipeline that was not made yet. A pipeline made later reads its code from the shader cache again.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use vesuvite_core::faults::{FaultCounter, FaultKind};
use vesuvite_gpu_abi::{ShaderBytecode, identity::StageId};

use super::translate::{Shared, SpirvBytes};
use super::{ProducerInterfaceId, Shader, Translated};

/// Set once, before the first memo is emptied, so whatever is made from then on is not kept.
static START_OVER: AtomicBool = AtomicBool::new(false);
/// Set behind the last memo emptied: each lasting worker then has its allocator collect, once.
static LET_GO: AtomicBool = AtomicBool::new(false);

/// Final code by variant, and which code it was once it is let go: what is read later must be the same, as all that was learned of the program goes by it.
struct Kept<K> {
    code: HashMap<K, ShaderBytecode>,
    was: HashMap<K, StageId>,
}

impl<K> Default for Kept<K> {
    fn default() -> Self {
        Self { code: HashMap::new(), was: HashMap::new() }
    }
}

static LOST: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.pipeline", "code_lost")
    .what("programs whose let-go code could neither be read again nor made again; their pipeline is refused");
static OTHER: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.pipeline", "code_differs")
    .what("programs whose code, read again, is not the code they had at the start; their pipeline is refused");

#[derive(Default)]
pub(crate) struct FinalBytecodeMemo {
    stage: Mutex<Kept<bool>>,
    pixel: Mutex<Kept<(bool, ProducerInterfaceId)>>,
    /// The program's own code while final code of it is the same bytes: another variant then shares them and reads no copy.
    shared: Mutex<Option<Arc<Shared>>>,
    /// Emptied for good; read under the map's lock.
    over: AtomicBool,
}

/// Host code bytes all [`FinalBytecodeMemo`]s keep, for the memory lines: code one memo keeps under several keys counts once.
static MEMO_BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn memo_bytes() -> u64 {
    MEMO_BYTES.load(Relaxed)
}

fn distinct_bytes<K>(kept: &HashMap<K, ShaderBytecode>) -> u64 {
    let sizes: HashMap<*const u8, usize> = kept.values().map(|bc| (bc.bytes().as_ptr(), bc.bytes().len())).collect();
    sizes.values().sum::<usize>() as u64
}

/// Code read or made again for a program that had `was` at the start; none, said by name, when it is other code.
fn same_as_it_was(was: Option<&StageId>, made: ShaderBytecode) -> Option<ShaderBytecode> {
    if was.is_none_or(|was| *was == made.content()) {
        return Some(made);
    }
    OTHER.hit();
    tracing::error!(
        shader = format_args!("{:016x}", made.source().unwrap_or(made.title_hash())),
        stage = ?made.stage(),
        "pipelines: a program's code, read again, is not the code it had at the start (another preparation wrote it?); its pipeline is refused"
    );
    None
}

impl FinalBytecodeMemo {
    fn over(&self) -> bool {
        START_OVER.load(Relaxed) || self.over.load(Relaxed)
    }

    fn get<K: Eq + std::hash::Hash>(
        &self,
        memo: &Mutex<Kept<K>>,
        key: K,
        build: impl FnOnce() -> Option<ShaderBytecode>,
    ) -> Option<ShaderBytecode> {
        if super::make::PrepareCodeHold::active() {
            return build();
        }
        if let Some(bc) = memo.lock().unwrap_or_else(|e| e.into_inner()).code.get(&key) {
            return Some(bc.clone());
        }
        let made = build()?;
        let mut kept = memo.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bc) = kept.code.get(&key) {
            return Some(bc.clone());
        }
        // Whoever empties the memos says so first and takes this lock after.
        if self.over() {
            return same_as_it_was(kept.was.get(&key), made);
        }
        if !kept.code.values().any(|bc| Arc::ptr_eq(bc.bytes(), made.bytes())) {
            MEMO_BYTES.fetch_add(made.bytes().len() as u64, Relaxed);
        }
        kept.code.insert(key, made.clone());
        Some(made)
    }

    /// Forgets the code for good; how many bytes went.
    fn let_go(&self) -> u64 {
        fn empty<K: Eq + std::hash::Hash>(memo: &Mutex<Kept<K>>) -> u64 {
            let mut kept = memo.lock().unwrap_or_else(|e| e.into_inner());
            let gone = std::mem::take(&mut kept.code);
            let bytes = distinct_bytes(&gone);
            kept.was.extend(gone.into_iter().map(|(key, bc)| (key, bc.content())));
            bytes
        }
        self.over.store(true, Relaxed);
        drop(self.shared.lock().unwrap_or_else(|e| e.into_inner()).take());
        let bytes = empty(&self.stage) + empty(&self.pixel);
        MEMO_BYTES.fetch_sub(bytes, Relaxed);
        bytes
    }

    /// Notes a read of `shader`'s let-go code back from the shader cache.
    pub(super) fn note_read(&self, shader: &Shader, file: Option<&Path>, took: Duration, found: bool) {
        if self.over() {
            LATE.note(shader, took, found);
        }
        if !found {
            let nth = LOST.hit();
            MISSING.with_borrow_mut(|missing| missing.get_or_insert_default().extend(file.map(Path::to_owned)));
            tracing::error!(?shader, ?file, nth, "pipelines: a program's let-go code is neither in the shader cache nor made again; its pipeline is refused");
        }
    }
}

impl Drop for FinalBytecodeMemo {
    fn drop(&mut self) {
        self.let_go();
    }
}

impl Translated {
    pub(crate) fn memo_stage_bytecode(&self, quad: bool, build: impl FnOnce() -> Option<ShaderBytecode>) -> Option<ShaderBytecode> {
        self.final_memo.get(&self.final_memo.stage, quad, || self.sharing(build()))
    }

    pub(crate) fn memo_pixel_bytecode(
        &self,
        quad: bool,
        producer: ProducerInterfaceId,
        build: impl FnOnce() -> Option<ShaderBytecode>,
    ) -> Option<ShaderBytecode> {
        self.final_memo.get(&self.final_memo.pixel, (quad, producer), || self.sharing(build()))
    }

    /// `made`, about to be kept by the memo, and with it the way for the next variant to share its bytes.
    fn sharing(&self, made: Option<ShaderBytecode>) -> Option<ShaderBytecode> {
        let own = self.spirv_bytes.as_ref().and_then(SpirvBytes::shared);
        if let Some(own) = own.filter(|own| made.as_ref().is_some_and(|bc| Arc::ptr_eq(bc.bytes(), &own.0)))
            && !super::make::PrepareCodeHold::active()
        {
            // Whoever empties the memos says so first and takes this lock after.
            let mut shared = self.final_memo.shared.lock().unwrap_or_else(|e| e.into_inner());
            if !self.final_memo.over() {
                *shared = Some(own);
            }
        }
        made
    }

    #[cfg(test)]
    pub(crate) fn pixel_memo_len(&self) -> usize {
        self.final_memo.pixel.lock().unwrap_or_else(|e| e.into_inner()).code.len()
    }

    #[cfg(test)]
    pub(crate) fn stage_memo_len(&self) -> usize {
        self.final_memo.stage.lock().unwrap_or_else(|e| e.into_inner()).code.len()
    }
}

thread_local! {
    /// The cache files of the programs whose code this thread's making asked for in vain; none while every code was had.
    static MISSING: std::cell::RefCell<Option<Vec<PathBuf>>> = const { std::cell::RefCell::new(None) };
}

/// Why a pipeline was not made that can be tried once more: code that was not to be had, and how its files stood then.
pub(super) struct NoCode {
    since: Instant,
    files: Vec<(PathBuf, FileState)>,
}

type FileState = Option<(SystemTime, u64)>;

fn state_of(file: &Path) -> FileState {
    let meta = std::fs::metadata(file).ok()?;
    Some((meta.modified().ok()?, meta.len()))
}

/// A file may be on its way in: nothing is looked at sooner.
const TRY_AFTER: Duration = Duration::from_millis(250);
/// The second try comes by then, whatever the files look like.
const TRY_BY: Duration = Duration::from_secs(3);

impl NoCode {
    /// Whether the second try is due: some time has gone and a file stands differently, or all the time has.
    pub(super) fn try_now(&self) -> bool {
        let gone = self.since.elapsed();
        gone >= TRY_BY || gone >= TRY_AFTER && self.files.iter().any(|(file, was)| state_of(file) != *was)
    }
}

/// This thread begins to make a pipeline: what an earlier one missed is not its matter.
pub(super) fn making_begins() {
    MISSING.set(None);
}

/// The code this thread's making missed, if it did.
pub(super) fn missed() -> Option<NoCode> {
    let files = MISSING.take()?.into_iter().map(|file| { let state = state_of(&file); (file, state) }).collect();
    Some(NoCode { since: Instant::now(), files })
}

/// Code read from the shader cache after the start.
struct Late {
    reads: AtomicU64,
    /// Of those, on a thread that is no pipeline worker of ours: a title thread that makes or looks up a pipeline itself.
    elsewhere: AtomicU64,
    ns: AtomicU64,
}

static LATE: Late = Late { reads: AtomicU64::new(0), elsewhere: AtomicU64::new(0), ns: AtomicU64::new(0) };

impl Late {
    fn note(&self, shader: &Shader, took: Duration, found: bool) {
        let nth = self.reads.fetch_add(1, Relaxed) + 1;
        self.ns.fetch_add(took.as_nanos() as u64, Relaxed);
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("a title thread");
        if !name.starts_with(super::make::WORKER_NAME) {
            self.elsewhere.fetch_add(1, Relaxed);
        }
        if nth.is_power_of_two() {
            tracing::info!(
                nth,
                elsewhere = self.elsewhere.load(Relaxed),
                ?shader,
                thread = name,
                found,
                ms = format_args!("{:.2}", took.as_secs_f64() * 1e3),
                "pipelines: code read again for a pipeline made after the start (said at each count that doubles)"
            );
        }
    }
}

/// Reads after the start, those not on a worker of ours, and their ms in all.
pub(crate) fn late_reads() -> [u64; 3] {
    [LATE.reads.load(Relaxed), LATE.elsewhere.load(Relaxed), LATE.ns.load(Relaxed) / 1_000_000]
}

impl Shader {
    fn let_go_final_code(&self) -> u64 {
        [&self.translated, &self.quad, &self.dual_src, &self.quad_dual_src]
            .into_iter()
            .filter_map(|t| t.get()?.as_ref())
            .map(|t| t.final_memo.let_go())
            .sum()
    }
}

/// The start is over: every program lets go of its final code, and keeps none from here on.
pub(super) fn let_go_all() {
    let began = std::time::Instant::now();
    let before = crate::host::process_anon();
    BEFORE.store(before.unwrap_or(0), Relaxed);
    START_OVER.store(true, Relaxed);
    let title: Vec<Arc<Shader>> = {
        let shaders = super::SHADERS.lock().unwrap_or_else(|e| e.into_inner());
        shaders.iter().flat_map(HashMap::values).cloned().collect()
    };
    let (mut programs, mut bytes) = (0u64, 0u64);
    let table = super::kept()[3];
    for shader in &title {
        for form in [Some(shader), shader.under_records()].into_iter().flatten() {
            let gone = form.let_go_final_code();
            // Of programs with no pipeline yet: few, but each would hold a page of the allocator's that the others leave.
            form.let_go_code();
            programs += u64::from(gone != 0);
            bytes += gone;
        }
    }
    LET_GO.store(true, std::sync::atomic::Ordering::Release);
    super::make::wake_all();
    collect();
    tracing::info!(
        process_gave_back_mb = %gave_back(before, crate::host::process_anon()),
        programs,
        let_go_mb = bytes >> 20,
        let_go_table_mb = table.saturating_sub(super::kept()[3]) >> 20,
        left_mb = memo_bytes() >> 20,
        allocator_collects = COLLECT.get().is_some(),
        ms = format_args!("{:.1}", began.elapsed().as_secs_f64() * 1e3),
        "pipelines: the start is over, the final shader code is let go; process_gave_back_mb is what private memory of the whole process fell by meanwhile"
    );
}

/// Private memory of the process as the letting go began, in bytes; 0 where it is not known.
static BEFORE: AtomicU64 = AtomicU64::new(0);

/// By how many MB private memory fell, with a minus where it rose.
fn gave_back(before: Option<u64>, after: Option<u64>) -> String {
    before.zip(after).map_or_else(|| "n/a".to_owned(), |(before, after)| ((before as i64 - after as i64) / (1 << 20)).to_string())
}

static COLLECT: OnceLock<fn()> = OnceLock::new();

/// How the program's allocator gives the calling thread's free pages back. Of memory another thread freed mimalloc gives back about two thirds by itself; the rest lies in pages of the threads that made it, which here sleep.
pub fn allocator_collects(collect: fn()) {
    if COLLECT.set(collect).is_err() {
        tracing::error!("pipelines: a second way to collect was given and is not used");
    }
}

fn collect() {
    if let Some(collect) = COLLECT.get() {
        collect();
    }
}

/// Whether a worker that has not `collected` yet should, before it sleeps.
pub(super) fn collect_due(collected: &mut bool) -> bool {
    !*collected && LET_GO.load(std::sync::atomic::Ordering::Acquire) && !std::mem::replace(collected, true)
}

/// Gives this worker's free pages back, without the queue's lock; the last of `workers` says what the process has given back by then.
pub(super) fn collect_here(workers: u64) {
    static DONE: AtomicU64 = AtomicU64::new(0);
    collect();
    if DONE.fetch_add(1, Relaxed) + 1 == workers {
        let before = Some(BEFORE.load(Relaxed)).filter(|b| *b != 0);
        tracing::info!(
            process_gave_back_mb = %gave_back(before, crate::host::process_anon()),
            workers,
            "pipelines: each worker's allocator collected; process_gave_back_mb is counted from before the letting go, and what the title took meanwhile is off it"
        );
    }
}

// They measure by `process_anon` and `malloc_trim`, which Windows does not have.
#[cfg(all(test, target_os = "linux"))]
#[path = "final_code_tests.rs"]
mod tests;
