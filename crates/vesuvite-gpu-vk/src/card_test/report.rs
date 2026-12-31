//! One message of the validation layer with every field its callback is given: the text alone leaves some of them out.

use std::cell::Cell;
use std::ffi::CStr;
use std::fmt;
use std::thread::ThreadId;

use ash::vk;

thread_local! {
    static IN_NVIDIAS_CALL: Cell<bool> = const { Cell::new(false) };
    static CALLS: Cell<u64> = const { Cell::new(0) };
}

/// Set directly around the raw call that has NVIDIA's library record one evaluate, on the thread that makes it.
pub(crate) struct NvidiasCall(());

impl NvidiasCall {
    pub(crate) fn begins() -> Self {
        IN_NVIDIAS_CALL.set(true);
        CALLS.set(CALLS.get() + 1);
        Self(())
    }

    /// Of this thread, since the last time it was asked.
    pub(super) fn count() -> u64 {
        CALLS.take()
    }
}

impl Drop for NvidiasCall {
    fn drop(&mut self) {
        IN_NVIDIAS_CALL.set(false);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Object {
    pub(crate) kind: vk::ObjectType,
    pub(crate) handle: u64,
    pub(crate) name: String,
}

#[derive(Clone, Debug)]
pub(crate) struct Report {
    pub(crate) text: String,
    /// The number and the name of the message's kind.
    pub(crate) id: (i32, String),
    pub(crate) objects: Vec<Object>,
    /// The open regions of the command buffer, the innermost first, and of the queue.
    pub(crate) regions: Vec<String>,
    pub(crate) queue_regions: Vec<String>,
    pub(crate) thread: ThreadId,
    /// Said during [`NvidiasCall`], on its thread.
    pub(crate) in_nvidias_call: bool,
}

/// # Safety
/// `p` is null or a string of the callback.
unsafe fn string(p: *const std::ffi::c_char) -> String {
    if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() }
}

/// # Safety
/// `p` is null or `count` things of the callback.
unsafe fn all<'a, T>(p: *const T, count: u32) -> &'a [T] {
    if p.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(p, count as usize) } }
}

impl Report {
    /// On the thread of the callback, while it runs.
    /// # Safety
    /// `data` is what the callback was given.
    pub(crate) unsafe fn of(text: String, data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>) -> Self {
        let mut report = Self {
            text,
            id: Default::default(),
            objects: Vec::new(),
            regions: Vec::new(),
            queue_regions: Vec::new(),
            thread: std::thread::current().id(),
            in_nvidias_call: IN_NVIDIAS_CALL.get(),
        };
        // SAFETY: the callback's own data, valid until it returns.
        if let Some(data) = unsafe { data.as_ref() } {
            unsafe {
                let names = |labels: &[vk::DebugUtilsLabelEXT<'_>]| labels.iter().map(|l| string(l.p_label_name)).collect();
                report.id = (data.message_id_number, string(data.p_message_id_name));
                report.objects = all(data.p_objects, data.object_count).iter().map(|o| Object { kind: o.object_type, handle: o.object_handle, name: string(o.p_object_name) }).collect();
                report.regions = names(all(data.p_cmd_buf_labels, data.cmd_buf_label_count));
                report.queue_regions = names(all(data.p_queue_labels, data.queue_label_count));
            }
        }
        report
    }

    /// All it says beside its text.
    pub(crate) fn fields(&self) -> String {
        let objects: Vec<_> = self.objects.iter().map(|o| format!("{:?} {:#x}[{}]", o.kind, o.handle, o.name)).collect();
        let call = if self.in_nvidias_call { "during" } else { "not during" };
        format!("id {} {:#x}, objects {objects:?}, regions {:?}, queue regions {:?}, {:?}, {call} NVIDIA's call", self.id.1, self.id.0, self.regions, self.queue_regions, self.thread)
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}
