use std::cell::Cell;

use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};

use super::*;

// The audio coprocessor.

static MESSAGE_DROPPED: FaultCounter = FaultCounter::new(FaultKind::Count, "hle.acp", "message_dropped")
    .what("coprocessor messages lost to a full queue");
static UNSUPPORTED_COMMAND: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.acp", "unsupported_command")
    .what("coprocessor commands refused with E_NOTIMPL");
static COMMAND_WITHOUT_DATA: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.acp", "command_without_data")
    .what("coprocessor commands that read their data but came with none, so their words read as 0");
static NOTIFICATION_UNMAPPED: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.acp", "notification_unmapped")
    .what("command notification words that lie outside the APU heap, so were not written");

pub(super) const LOAD_FLOWGRAPH: u32 = 1;
pub(super) const REGISTER_MESSAGES: u32 = 2;
const UNREGISTER_MESSAGES: u32 = 3;

const FLOWGRAPH_COMPLETED: u32 = 0x02;
pub(super) const COMMAND_COMPLETED: u32 = 0x10;
const DISCONNECTED: u32 = 0x80;

/// Audio frames of 128 samples at 48 kHz.
const FRAMES_PER_SECOND: u64 = 375;

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub(super) struct Message {
    pub(super) kind: u32,
    pub(super) dropped: u32,
    pub(super) usec: u32,
    pub(super) data: [u8; 16],
}

struct State {
    connected: bool,
    /// Message kinds the title registered for.
    mask: u32,
    messages: VecDeque<Message>,
    /// Queue size given to `connect`.
    capacity: usize,
    /// Messages lost to a full queue since the last one queued.
    dropped: u32,
    since: Instant,
}

impl State {
    fn usec(&self) -> u64 {
        self.since.elapsed().as_micros() as u64
    }

    fn frame(&self) -> u32 {
        (self.usec() * FRAMES_PER_SECOND / 1_000_000) as u32
    }

    /// Queues a registered message; a full queue drops it and counts it in
    /// the next one that fits.
    fn post(&mut self, kind: u32, data: &[u8]) {
        if self.mask & kind == 0 {
            return;
        }
        if self.messages.len() >= self.capacity {
            self.dropped = self.dropped.saturating_add(1);
            MESSAGE_DROPPED.hit();
            tracing::debug!(kind, dropped = self.dropped, "coprocessor message dropped");
            return;
        }
        let mut message = Message {
            kind,
            dropped: std::mem::take(&mut self.dropped),
            usec: self.usec() as u32,
            data: [0; 16],
        };
        message.data[..data.len()].copy_from_slice(data);
        self.messages.push_back(message);
    }
}

/// The interface object: its method table, then our state.
#[repr(C)]
pub struct Acp {
    pub(super) vtable: &'static AcpMethods,
    state: Mutex<State>,
}

/// Past the methods we know: a newer title's.
extern "win64" fn beyond<const SLOT: usize>(_: *mut Acp) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "audio coprocessor method not implemented"
    );
    E_NOTIMPL
}

#[repr(C)]
pub(super) struct AcpMethods {
    pub(super) connect: extern "win64" fn(*mut Acp, u32, u32) -> HRESULT,
    pub(super) disconnect: extern "win64" fn(*mut Acp) -> HRESULT,
    pub(super) submit: extern "win64" fn(*mut Acp, u32, u64, u32, *const c_void, u32) -> HRESULT,
    pub(super) pop_message: extern "win64" fn(*mut Acp, *mut Message) -> bool,
    pub(super) message_count: extern "win64" fn(*mut Acp) -> u32,
    pub(super) release: extern "win64" fn(*mut Acp),
    /// So that a method a newer title adds logs instead of jumping into
    /// whatever follows the table.
    spare: [extern "win64" fn(*mut Acp) -> HRESULT; 8],
}

pub(super) static ACP_METHODS: AcpMethods = AcpMethods {
    connect,
    disconnect,
    submit,
    pop_message,
    message_count,
    release,
    spare: [
        beyond::<0x30>,
        beyond::<0x38>,
        beyond::<0x40>,
        beyond::<0x48>,
        beyond::<0x50>,
        beyond::<0x58>,
        beyond::<0x60>,
        beyond::<0x68>,
    ],
};

fn state(this: *mut Acp) -> MutexGuard<'static, State> {
    // SAFETY: title code calls methods on the object `AcpHalCreate` made,
    // which lives until `release`.
    lock(unsafe { &(*this).state })
}

extern "win64" fn connect(this: *mut Acp, commands: u32, messages: u32) -> HRESULT {
    if commands == 0 {
        return E_INVALIDARG;
    }
    let mut state = state(this);
    state.connected = true;
    state.capacity = messages as usize;
    S_OK
}

extern "win64" fn disconnect(this: *mut Acp) -> HRESULT {
    let mut state = state(this);
    if !state.connected {
        return E_FAIL;
    }
    state.post(DISCONNECTED, &[]);
    state.connected = false;
    S_OK
}

static UNSUPPORTED_KINDS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
const UNSUPPORTED_KINDS_CAP: usize = 64;

/// Commands refused as unsupported since start, for the audio meter.
pub fn unsupported_command_count() -> u64 {
    UNSUPPORTED_COMMAND.get()
}

fn note_unsupported(command: u32, id: u64) {
    let total = UNSUPPORTED_COMMAND.hit();
    let first = {
        let mut kinds = lock(&UNSUPPORTED_KINDS);
        let new = !kinds.contains(&command) && kinds.len() < UNSUPPORTED_KINDS_CAP;
        if new {
            kinds.push(command);
        }
        new
    };
    if first {
        tracing::warn!(command, id, total, "audio coprocessor command not supported: refused with E_NOTIMPL");
    }
}

/// Runs at once: registrations take effect, a flowgraph completes unprocessed, a command with an id is acknowledged and its notification word set; an unsupported command is refused with `E_NOTIMPL`, unacknowledged.
extern "win64" fn submit(
    this: *mut Acp,
    command: u32,
    id: u64,
    _frame: u32,
    data: *const c_void,
    notification: u32,
) -> HRESULT {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if command < 64 {
        let bit = 1u64 << command;
        if SEEN.load(Ordering::Relaxed) & bit == 0 && SEEN.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
            tracing::info!(command, "first coprocessor command of this kind");
        }
    }
    let mut state = state(this);
    let missing_data = Cell::new(false);
    let word = |at: usize| -> Option<u32> {
        if data.is_null() {
            missing_data.set(true);
            return None;
        }
        // SAFETY: the command's data starts with these u32 fields.
        Some(unsafe { data.cast::<u32>().add(at).read_unaligned() })
    };
    match command {
        REGISTER_MESSAGES => state.mask |= word(0).unwrap_or(0),
        UNREGISTER_MESSAGES => state.mask &= !word(0).unwrap_or(0),
        LOAD_FLOWGRAPH => {
            let flowgraph = word(1).unwrap_or(0);
            state.post(FLOWGRAPH_COMPLETED, &flowgraph.to_le_bytes());
        }
        _ if xma_command(command, word) => {}
        _ => {
            drop(state);
            note_unsupported(command, id);
            return E_NOTIMPL;
        }
    }
    let notification_unmapped = if notification != 0 {
        match heap_lease(notification, size_of::<u32>()) {
            Some(lease) => {
                let _ = lease.write_from(0, &1u32.to_le_bytes());
                false
            }
            None => true,
        }
    } else {
        false
    };
    if id != 0 {
        let mut done = [0u8; 16];
        done[..4].copy_from_slice(&command.to_le_bytes());
        done[4..12].copy_from_slice(&id.to_le_bytes());
        done[12..].copy_from_slice(&state.frame().to_le_bytes());
        state.post(COMMAND_COMPLETED, &done);
    }
    drop(state);
    if missing_data.get() {
        let nth = COMMAND_WITHOUT_DATA.hit();
        if should_warn_pow2(nth) {
            tracing::warn!(command, id, nth, "audio coprocessor command came without the data it reads: its words read as 0");
        }
    }
    if notification_unmapped {
        let nth = NOTIFICATION_UNMAPPED.hit();
        if should_warn_pow2(nth) {
            tracing::warn!(command, id, notification = format_args!("{notification:#x}"), nth, "audio coprocessor notification word is not in the APU heap: not written");
        }
    }
    S_OK
}

extern "win64" fn pop_message(this: *mut Acp, out: *mut Message) -> bool {
    let Some(message) = state(this).messages.pop_front() else {
        return false;
    };
    if !out.is_null() {
        // SAFETY: the title passes room for one message.
        unsafe { out.write_unaligned(message) };
    }
    true
}

extern "win64" fn message_count(this: *mut Acp) -> u32 {
    state(this).messages.len() as u32
}

extern "win64" fn release(this: *mut Acp) {
    // SAFETY: made by `AcpHalCreate` with `Box::into_raw`; released once.
    drop(unsafe { Box::from_raw(this) });
}

pub extern "win64" fn AcpHalCreate(out: *mut *mut Acp) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let acp = Box::new(Acp {
        vtable: &ACP_METHODS,
        state: Mutex::new(State {
            connected: false,
            mask: 0,
            messages: VecDeque::new(),
            capacity: 0,
            dropped: 0,
            since: Instant::now(),
        }),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(acp)) };
    S_OK
}

