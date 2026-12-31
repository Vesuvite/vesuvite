//! Draws on the host GPU (decision 0007, step 3): a list keeps the title's draw state, each draw brings the host list up to date (pipeline, root signature, user data, buffer and descriptor copies, texture states), and state kept across draws is set on the host list as the title sets it.

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VertexView {
    pub(crate) address: u64,
    pub(crate) size: u32,
    pub(crate) stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IndexView {
    pub(crate) address: u64,
    pub(crate) size: u32,
    pub(crate) format: u32,
}

pub(crate) const BAKE_PIXEL_SHADERS: [&str; 12] = [
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    "fcee612943c008e0",
    "d126bcae5d5d8d26",
    "a467d848ace5810d",
    "8992ac65c3b6b5eb",
    "f9b6e2728e0628b0",
    "1b86ffadd1d70850",
    "8919e24c5ce2816a",
    "2a0d503ba0532798",
];

mod linux;

pub(crate) use linux::{OfPipeline, ReadTable, compare_picked};
pub(crate) use linux::{
    State, dispatched, drawn, dropped_now, log_dump_cpu_stats, records_report,
    reset_dump_cpu_stats, take_drop_report,
};
#[cfg(test)]
pub(crate) use linux::binds_root_view;
#[cfg(feature = "diagnostics")]
pub(crate) use linux::{
    HEAP_VIEWS_ELSEWHERE, input_report, quad_variant_made, quad_variant_translated, take_frame, window_report,
};
