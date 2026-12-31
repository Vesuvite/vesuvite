const RECT_VERTICES: u32 = 6;
const RECT_MAX_SCALARS: u32 = 1024;

mod link;
mod rect_list;

pub use self::link::link_stage_io;
pub use self::rect_list::{rect_list_gs_for_spirv, rect_list_gs_for_spirv_words, rect_list_gs_spirv};
