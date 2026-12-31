#[allow(unused_imports)]
use super::*;
use crate::packets::check::{N, views::asked};
use crate::packets::kinds::{self as packet, BarrierGroup};

/// A GPU wait for a memory value: the list's commands after it run when
/// the value at `address` compares as asked with `reference`. Only
/// 32-bit waits mask the observed word.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    pub(super) address: u64,
    pub(super) comparison: u32,
    pub(super) reference: u64,
    pub(super) mask: Option<u32>,
}

impl ValueWait {
    pub(crate) const fn new(address: u64, comparison: u32, reference: u64, mask: Option<u32>) -> Self {
        Self { address, comparison, reference, mask }
    }

    /// Why the wait can never be told met by reading memory now: a comparison code that is no comparison function, or memory that is not there (a null address is a wait for nothing).
    pub(crate) fn odd(&self) -> Option<&'static str> {
        let (address, bytes) = self.place();
        if address == 0 {
            None
        } else if !(1..=8).contains(&self.comparison) {
            Some("comparison code not known")
        } else if self.read(address, bytes).is_none() {
            Some("memory not there")
        } else {
            None
        }
    }

    /// Whether the memory holds what is waited for now. The comparison codes are the comparison functions' (1 never .. 8 always, value against reference). A code not known, or memory that is not there, is not met ([`Self::odd`]): the queue stands until the present passes the wait (counted and said there).
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (several
    /// runs: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in one run found it in this question).
    pub(crate) fn met(&self) -> bool {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    pub(super) fn holds(&self) -> bool {
        let (address, bytes) = self.place();
        if address == 0 {
            return true;
        }
        self.read(address, bytes).is_some_and(|value| self.holds_for(value))
    }

    /// The low `bytes` bytes at `address` (the rest zero), if the memory is there.
    fn read(&self, address: usize, bytes: usize) -> Option<u64> {
        let mut raw = [0u8; 8];
        crate::host::read_into(address as *const u8, &mut raw[..bytes]).then(|| u64::from_le_bytes(raw))
    }

    /// The raw value at the address now, if the memory is there: for the
    /// stall report.
    pub(crate) fn now(&self) -> Option<u64> {
        let (address, bytes) = self.place();
        if address == 0 { None } else { self.read(address, bytes) }
    }

    /// Where the value waited for is: address and bytes.
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.mask.is_some() { 4 } else { 8 })
    }

    /// Whether the wait is met with `value` at its address.
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let value = self.mask.map_or(value, |mask| u64::from(value as u32 & mask));
        let reference = self.reference;
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            8 => true,
            _ => false,
        }
    }
}

/// Value waits given that no read of memory can meet ([`ValueWait::odd`]).
static ODD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn run_wait(rec: &mut Recording, wait: packet::WaitValue) {
    let _zone = vesuvite_tracy::zone_fine!("list: wait for a memory value");
    let packet::WaitValue { address, comparison, reference, mask } = wait;
    if address != 0 {
        asked(N::AskedWaits, address);
    }
    let wait = ValueWait::new(address, comparison, reference, mask);
    if let Some(why) = wait.odd()
        && ODD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8
    {
        tracing::warn!(?wait, why, "command lists: a wait for a memory value no read can meet; its queue stands until a present passes it");
    }
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::debug!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            ?mask,
            met = wait.met(),
            "command lists: a list waits for a memory value"
        );
    }
    #[cfg(feature = "diagnostics")]
    if let Some(host) = rec.host_list() {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} mask {mask:#x?} met {}",
                wait.met()
            )
        });
    }
    waited_at(&wait);
    // The list is cut here, and the wait stands before what follows.
    cut(rec, wait);
    if let Some(list) = rec.host_list() {
        crate::frameorder::value(list, "wait", address, reference);
    }
}
pub(super) extern "win64" fn wait_value(
    this: This,
    address: u64,
    comparison: u32,
    reference: u32,
    mask: u32,
    _flags: u32,
) {
    called(this, packet::WaitValue { address, comparison, reference: u64::from(reference), mask: Some(mask) });
}
pub(super) extern "win64" fn wait_value64(
    this: This,
    address: u64,
    comparison: u32,
    reference: u64,
    _flags: u32,
) {
    called(this, packet::WaitValue { address, comparison, reference, mask: None });
}

/// The title's wait: its memory is noted now, as a write another list records may run before this list's packets.
fn called(this: This, wait: packet::WaitValue) {
    let packet::WaitValue { address, comparison, reference, mask } = wait;
    waited_at(&ValueWait::new(address, comparison, reference, mask));
    push(this, wait);
}

/// The enhanced barriers `(group count, groups)`: the title's barrier
/// groups, PC `D3D12_BARRIER_GROUP`s of buffer and texture barriers,
/// passed to the host: the buffer barriers as global barriers with their
/// syncs and accesses, the texture barriers on the textures' host copies,
/// which are in the layouts the title states (`crate::barriers`).
pub(super) extern "win64" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    if count > 0 {
        // SAFETY: the title passes `count` groups with their records, or null.
        append(this, |stream| unsafe { stream.barrier_groups(count, groups) });
    }
}

/// `groups` as `crate::barriers::read` takes the title's own: none for a count past its limit.
pub(super) fn run_barrier_groups(rec: &Recording, count: u32, groups: Option<&[BarrierGroup]>) {
    let _zone = vesuvite_tracy::zone_fine!("list: barrier groups");
    // Diagnostics: counted.
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
    let groups: *const u8 = groups.map_or(std::ptr::null(), |groups| groups.as_ptr().cast());
    if let Some(list) = rec.host_list() {
        crate::frameorder::barrier(list, || crate::barriers::named(count, groups));
        let _asker = crate::frameorder::asking(crate::frameorder::TITLE);
        let _orders = crate::barriers::title_groups(list, count, groups);
        #[cfg(feature = "diagnostics")]
        if _orders {
            crate::barriers::title_ordered_indirect(list);
        }
    }
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: made when the work recorded before them has run. Flag 1 writes
/// the GPU timestamp instead (64-bit form), flag 2 the system timestamp.
///
/// A value write into memory a value wait has named ends its host list
/// there ([`end_at_write`]): a queue waiting for it goes on when the work
/// recorded before it has run. Every write is stored in title memory when
/// its flight has run, later than its place and never earlier; for the
/// others that is all there is, which none of their readers can tell: no
/// queue waits for them, and the title's CPU reads them without a fence
/// (the clocks a few frames later for its frame statistics, the
/// watchdog's location markers at a crash).
pub(super) extern "win64" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    push(this, packet::WriteValue32 { address, value });
}
pub(super) extern "win64" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    push(this, packet::WriteValue64 { address, value, flags });
}

pub(super) fn run_write32(rec: &mut Recording, write: packet::WriteValue32) {
    let (address, value) = (write.address, u64::from(write.value));
    crate::queues::write(crate::queues::WRITE_VALUE32);
    order_written(rec, address, value);
    value_written(rec, address, value);
    write_value(rec, address, Written::Value(value), 4);
}

pub(super) fn run_write64(rec: &mut Recording, write: packet::WriteValue64) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let packet::WriteValue64 { address, value, flags } = write;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    crate::queues::write(match what {
        Written::GpuTimestamp => crate::queues::WRITE_GPU_CLOCK,
        Written::SystemTimestamp => crate::queues::WRITE_SYSTEM_CLOCK,
        _ => crate::queues::WRITE_VALUE64,
    });
    if let Written::Value(value) = what {
        order_written(rec, address, value);
        value_written(rec, address, value);
        write_value(rec, address, what, 8);
    } else {
        defer_write(rec.host_list(), address, what, 8);
    }
}

/// A bottom-of-pipe value write: at its place if a value wait has named
/// its memory ([`end_at_write`]), else when its flight has run. Only where
/// submissions are sent ahead (`crate::host::late`): a submission that
/// runs at once has nothing in the air for a queue to wait behind.
fn write_value(rec: &mut Recording, address: u64, what: Written, bytes: usize) {
    if address != 0 && crate::host::late() && rec.host_list().is_some() && waited(address, bytes) {
        crate::queues::write(crate::queues::WRITE_WAITED);
        end_at_write(rec, address, what, bytes);
        return;
    }
    defer_write(rec.host_list(), address, what, bytes);
}

fn order_written(rec: &Recording, address: u64, value: u64) {
    if let Some(list) = rec.host_list() {
        crate::frameorder::value(list, "write", address, value);
    }
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics).
fn value_written(rec: &Recording, address: u64, value: u64) {
    let _zone = vesuvite_tracy::zone_fine!("list: write a value");
    if address == 0 {
        return;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (rec, value);
    #[cfg(feature = "diagnostics")]
    if let Some(host) = rec.host_list() {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!("WRITE VALUE at {address:#x} value {value:#x}")
        });
    }
}

/// A write that lands when the flight of `list` has run.
pub(super) fn defer_write(list: Option<&crate::host::HostList>, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    if let Some(list) = list {
        defer_write_on(list, address, what, bytes);
        return;
    }
    asked(N::AskedWrites, address);
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// [`defer_write`] into host list `list`.
pub(super) fn defer_write_on(list: &crate::host::HostList, address: u64, what: Written, bytes: usize) {
    asked(N::AskedWrites, address);
    // At a piece's address (`crate::pieces`): not memory; refused (counted).
    if crate::pieces::holds(address, bytes as u64) {
        crate::pieces::refused(crate::pieces::Refused::ListWrite, address, bytes as u64);
        return;
    }
    if crate::fixed::refuse_cpu(address, bytes as u64, "a write in a list's order") {
        return;
    }
    // Into a buffer object of `crate::bufobj`'s class: it leaves the
    // class (the write lands in title memory).
    crate::bufobj::destination(address as usize, bytes);
    // Into memory the GPU owns: its host copy does not see it (said
    // once, counted).
    if crate::regions::touches_owned(address as usize, bytes) {
        crate::regions::refused(crate::regions::Refused::Write, address as usize, bytes);
    }
    list.defer_write(address as *mut u8, what, bytes);
}

#[cfg(test)]
mod tight_tests {
    use super::ValueWait;

    #[test]
    fn a_comparison_code_not_known_is_never_met() {
        let word = 5u64;
        let at = std::ptr::from_ref(&word) as u64;
        for code in [0, 9, 0x7fff_ffff] {
            let wait = ValueWait::new(at, code, 5, None);
            assert!(!wait.holds_for(5), "code {code}");
            assert!(!wait.met(), "code {code}");
            assert_eq!(wait.odd(), Some("comparison code not known"));
        }
        assert!(ValueWait::new(at, 8, 99, None).met(), "8 is always");
        assert!(!ValueWait::new(at, 1, 5, None).met(), "1 is never");
        assert!(ValueWait::new(at, 3, 5, None).met());
        assert_eq!(ValueWait::new(at, 3, 5, None).odd(), None);
    }

    #[test]
    fn memory_that_is_not_there_is_not_met_and_a_null_wait_is() {
        let unmapped = ValueWait::new(0x10, 8, 0, None);
        assert!(!unmapped.met(), "nothing read, nothing met");
        assert_eq!(unmapped.odd(), Some("memory not there"));
        assert_eq!(unmapped.now(), None);
        let null = ValueWait::new(0, 3, 1, Some(u32::MAX));
        assert!(null.met());
        assert_eq!(null.odd(), None);
        assert_eq!(null.now(), None);
    }
}

#[cfg(test)]
mod order_tests {
    use super::{wait_value, wait_value64, write32, write64};
    use crate::list::settle;
    use crate::list::work::tests::{TitleList, global, idle};

    #[test]
    fn a_write_that_runs_before_the_waits_packet_still_ends_its_host_list() {
        let _global = global();
        for bits in [32, 64] {
            let word = std::ptr::from_ref(Box::leak(Box::new(0u64))) as u64;
            let (waits, writes) = (TitleList::new(), TitleList::new());
            let ended = || writes.work().lock().earlier.iter().filter(|part| part.host.ends_at_write()).count();
            let write = || if bits == 32 { write32(writes.0, word, 1, 0, 0) } else { write64(writes.0, word, 1, 0, 0) };
            write();
            settle(writes.0);
            assert_eq!(ended(), 0, "{bits}: no list waits for it yet");

            if bits == 32 { wait_value(waits.0, word, 7, 1, u32::MAX, 0) } else { wait_value64(waits.0, word, 7, 1, 0) }
            write();
            idle(1);
            settle(writes.0);
            assert_eq!(ended(), 1, "{bits}");
            assert!(waits.work().holds(), "{bits}: the wait's own packet has not run");
            idle(1);
            settle(waits.0);
            assert_eq!(waits.work().lock().gate.len(), 1, "{bits}: it is one wait");
        }
    }
}
