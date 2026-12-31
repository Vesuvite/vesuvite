//! The host GPU: one device, its queues (`crate::queues`), and a window to present on; submissions are sent ahead and land on a thread of their own ([`late`]).

pub use linux::{
    alt_enter, on_alt_enter, on_every_report, on_failure, on_frame_thread, on_report, on_wine, set_borderless,
};
#[cfg(windows)]
pub use linux::attach_title_window;
pub(crate) use linux::*;

mod linux;
