//! The commands that reach the driver, a line each, by command buffer.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Mutex;

use ash::vk::{self, Handle};

/// A word of a line: a handle or a card address reads by the order in which its list first named it, so that two runs read alike.
enum Word {
    Name(u64),
    Text(String),
}

static LISTS: Mutex<Option<HashMap<u64, Vec<Vec<Word>>>>> = Mutex::new(None);

fn note(cb: vk::CommandBuffer, line: Vec<Word>) {
    LISTS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().entry(cb.as_raw()).or_default().push(line);
}

pub(super) fn begins(cb: vk::CommandBuffer) {
    LISTS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().insert(cb.as_raw(), Vec::new());
}

/// What was recorded into `cb` since it began.
pub(crate) fn said(cb: vk::CommandBuffer) -> Vec<String> {
    let lists = LISTS.lock().unwrap_or_else(|e| e.into_inner());
    let mut names = HashMap::new();
    let lines = lists.as_ref().and_then(|lists| lists.get(&cb.as_raw())).map_or(&[][..], Vec::as_slice);
    lines
        .iter()
        .map(|line| {
            let mut text = String::new();
            for word in line {
                match word {
                    Word::Name(0) => text.push_str(" null"),
                    Word::Name(raw) => {
                        let next = names.len();
                        write!(text, " #{}", *names.entry(*raw).or_insert(next)).unwrap();
                    }
                    Word::Text(word) if text.is_empty() => text.push_str(word),
                    Word::Text(word) => write!(text, " {word}").unwrap(),
                }
            }
            text
        })
        .collect()
}

trait Say {
    fn say(&self, line: &mut Vec<Word>);
}

macro_rules! text {
    ($($t:ty),* $(,)?) => {$(impl Say for $t {
        fn say(&self, line: &mut Vec<Word>) {
            line.push(Word::Text(format!("{self:?}").replace(' ', "")));
        }
    })*};
}
macro_rules! names {
    ($($t:ty),* $(,)?) => {$(impl Say for $t {
        fn say(&self, line: &mut Vec<Word>) {
            line.push(Word::Name(self.as_raw()));
        }
    })*};
}
text!(
    u32, i32, u64, f32, [f32; 4], vk::PipelineBindPoint, vk::ShaderStageFlags, vk::IndexType, vk::PrimitiveTopology, vk::StencilFaceFlags,
    vk::StencilOp, vk::CompareOp, vk::CullModeFlags, vk::FrontFace, vk::PolygonMode, vk::PipelineStageFlags2, vk::ImageLayout, vk::Filter,
    vk::QueryControlFlags,
);
names!(vk::Pipeline, vk::PipelineLayout, vk::Buffer, vk::Image, vk::ImageView, vk::QueryPool, vk::DescriptorSet, vk::ShaderEXT);

/// `count` things from `at`.
unsafe fn list<'a, T>(at: *const T, count: u32) -> &'a [T] {
    // SAFETY: the caller's count of what lies there.
    if at.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(at, count as usize) } }
}

fn dep(line: &mut Vec<Word>, d: &vk::DependencyInfo<'_>) {
    let mut add = |word: String| line.push(Word::Text(word.replace(' ', "")));
    add(format!("{:?}", d.dependency_flags));
    // SAFETY: the barriers of a live call.
    unsafe {
        for b in list(d.p_memory_barriers, d.memory_barrier_count) {
            add(format!("mem({:?},{:?}>{:?},{:?})", b.src_stage_mask, b.src_access_mask, b.dst_stage_mask, b.dst_access_mask));
        }
        for b in list(d.p_buffer_memory_barriers, d.buffer_memory_barrier_count) {
            line.push(Word::Name(b.buffer.as_raw()));
            line.push(Word::Text(format!("buf({:?},{:?}>{:?},{:?},{}+{})", b.src_stage_mask, b.src_access_mask, b.dst_stage_mask, b.dst_access_mask, b.offset, b.size).replace(' ', "")));
        }
        for b in list(d.p_image_memory_barriers, d.image_memory_barrier_count) {
            line.push(Word::Name(b.image.as_raw()));
            let r = b.subresource_range;
            line.push(Word::Text(
                format!(
                    "img({:?},{:?},{:?}>{:?},{:?},{:?},{:?},{}+{},{}+{},{}>{})",
                    b.src_stage_mask, b.src_access_mask, b.old_layout, b.dst_stage_mask, b.dst_access_mask, b.new_layout, r.aspect_mask,
                    r.base_mip_level, r.level_count, r.base_array_layer, r.layer_count, b.src_queue_family_index, b.dst_queue_family_index
                )
                .replace(' ', ""),
            ));
        }
    }
}

fn attachment(line: &mut Vec<Word>, a: &vk::RenderingAttachmentInfo<'_>) {
    a.image_view.say(line);
    a.resolve_image_view.say(line);
    line.push(Word::Text(format!("{:?},{:?},{:?}", a.image_layout, a.load_op, a.store_op)));
}

/// The simple commands: all their arguments, in order.
macro_rules! plain {
    ($($vk:literal $say:ident($($a:ident: $t:ty),*);)*) => {
        $(unsafe extern "system" fn $say(cb: vk::CommandBuffer $(, $a: $t)*) {
            #[allow(unused_mut)]
            let mut line = vec![Word::Text(stringify!($say).to_owned())];
            $($a.say(&mut line);)*
            note(cb, line);
        })*
        fn simple(name: &str) -> vk::PFN_vkVoidFunction {
            Some(match name {
                $($vk => erased!($say as unsafe extern "system" fn(vk::CommandBuffer $(, $t)*)),)*
                _ => return None,
            })
        }
    };
}

plain! {
    "vkCmdBindPipeline" bind_pipeline(point: vk::PipelineBindPoint, pipeline: vk::Pipeline);
    "vkCmdDraw" draw(vertices: u32, instances: u32, vertex: u32, instance: u32);
    "vkCmdDrawIndexed" draw_indexed(indices: u32, instances: u32, index: u32, vertex: i32, instance: u32);
    "vkCmdDrawIndirect" draw_indirect(buffer: vk::Buffer, at: u64, count: u32, stride: u32);
    "vkCmdDrawIndexedIndirect" draw_indexed_indirect(buffer: vk::Buffer, at: u64, count: u32, stride: u32);
    "vkCmdDrawIndirectCount" draw_indirect_count(buffer: vk::Buffer, at: u64, counts: vk::Buffer, count_at: u64, most: u32, stride: u32);
    "vkCmdDrawIndexedIndirectCount" draw_indexed_indirect_count(buffer: vk::Buffer, at: u64, counts: vk::Buffer, count_at: u64, most: u32, stride: u32);
    "vkCmdDrawMeshTasksEXT" draw_mesh_tasks(x: u32, y: u32, z: u32);
    "vkCmdDrawMeshTasksIndirectEXT" draw_mesh_tasks_indirect(buffer: vk::Buffer, at: u64, count: u32, stride: u32);
    "vkCmdDrawMeshTasksIndirectCountEXT" draw_mesh_tasks_indirect_count(buffer: vk::Buffer, at: u64, counts: vk::Buffer, count_at: u64, most: u32, stride: u32);
    "vkCmdDispatch" dispatch(x: u32, y: u32, z: u32);
    "vkCmdDispatchIndirect" dispatch_indirect(buffer: vk::Buffer, at: u64);
    "vkCmdEndRendering" end_rendering();
    "vkCmdBindIndexBuffer" bind_index_buffer(buffer: vk::Buffer, at: u64, kind: vk::IndexType);
    "vkCmdBindIndexBuffer2KHR" bind_index_buffer2(buffer: vk::Buffer, at: u64, bytes: u64, kind: vk::IndexType);
    "vkCmdSetPrimitiveTopology" set_topology(topology: vk::PrimitiveTopology);
    "vkCmdSetPrimitiveRestartEnable" set_restart(on: u32);
    "vkCmdSetStencilReference" set_stencil_reference(face: vk::StencilFaceFlags, value: u32);
    "vkCmdSetStencilCompareMask" set_stencil_compare_mask(face: vk::StencilFaceFlags, value: u32);
    "vkCmdSetStencilWriteMask" set_stencil_write_mask(face: vk::StencilFaceFlags, value: u32);
    "vkCmdSetStencilTestEnable" set_stencil_test(on: u32);
    "vkCmdSetStencilOp" set_stencil_op(face: vk::StencilFaceFlags, fail: vk::StencilOp, pass: vk::StencilOp, depth_fail: vk::StencilOp, compare: vk::CompareOp);
    "vkCmdSetDepthBounds" set_depth_bounds(low: f32, high: f32);
    "vkCmdSetDepthBoundsTestEnable" set_depth_bounds_test(on: u32);
    "vkCmdSetDepthTestEnable" set_depth_test(on: u32);
    "vkCmdSetDepthWriteEnable" set_depth_write(on: u32);
    "vkCmdSetDepthCompareOp" set_depth_compare(op: vk::CompareOp);
    "vkCmdSetDepthBiasEnable" set_depth_bias_enable(on: u32);
    "vkCmdSetDepthBias" set_depth_bias(constant: f32, clamp: f32, slope: f32);
    "vkCmdSetCullMode" set_cull_mode(mode: vk::CullModeFlags);
    "vkCmdSetFrontFace" set_front_face(face: vk::FrontFace);
    "vkCmdSetPolygonModeEXT" set_polygon_mode(mode: vk::PolygonMode);
    "vkCmdSetDepthClipEnableEXT" set_depth_clip(on: u32);
    "vkCmdFillBuffer" fill_buffer(buffer: vk::Buffer, at: u64, bytes: u64, value: u32);
    "vkCmdResetQueryPool" reset_query_pool(pool: vk::QueryPool, first: u32, count: u32);
    "vkCmdWriteTimestamp2" write_timestamp2(stage: vk::PipelineStageFlags2, pool: vk::QueryPool, query: u32);
    "vkCmdBeginQuery" begin_query(pool: vk::QueryPool, query: u32, flags: vk::QueryControlFlags);
    "vkCmdEndQuery" end_query(pool: vk::QueryPool, query: u32);
}

unsafe extern "system" fn push_constants(cb: vk::CommandBuffer, layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, at: u32, bytes: u32, words: *const std::ffi::c_void) {
    let mut line = vec![Word::Text("push_constants".into())];
    layout.say(&mut line);
    stages.say(&mut line);
    at.say(&mut line);
    // SAFETY: the words of a live call.
    let words = unsafe { list(words.cast::<u8>(), bytes) }.chunks(4).map(|w| format!("{:x}", u32::from_ne_bytes(w.try_into().expect("whole words"))));
    line.push(Word::Text(format!(": {}", words.collect::<Vec<_>>().join(" "))));
    note(cb, line);
}

unsafe extern "system" fn barrier2(cb: vk::CommandBuffer, info: *const vk::DependencyInfo<'_>) {
    let mut line = vec![Word::Text("barrier2".into())];
    // SAFETY: the info of a live call.
    dep(&mut line, unsafe { &*info });
    note(cb, line);
}

unsafe extern "system" fn begin_rendering(cb: vk::CommandBuffer, info: *const vk::RenderingInfo<'_>) {
    // SAFETY: as above.
    let info = unsafe { &*info };
    let mut line = vec![Word::Text(format!("begin_rendering {:?} {}", info.flags, info.layer_count))];
    line.push(Word::Text(format!("{:?}", info.render_area).replace(' ', "")));
    // SAFETY: as above.
    unsafe {
        list(info.p_color_attachments, info.color_attachment_count).iter().for_each(|a| attachment(&mut line, a));
        [info.p_depth_attachment, info.p_stencil_attachment].into_iter().filter_map(|a| a.as_ref()).for_each(|a| attachment(&mut line, a));
    }
    note(cb, line);
}

unsafe extern "system" fn bind_vertex_buffers2(cb: vk::CommandBuffer, first: u32, count: u32, buffers: *const vk::Buffer, at: *const u64, bytes: *const u64, strides: *const u64) {
    let mut line = vec![Word::Text(format!("bind_vertex_buffers2 {first}"))];
    // SAFETY: as above.
    unsafe {
        list(buffers, count).iter().for_each(|b| b.say(&mut line));
        [at, bytes, strides].into_iter().for_each(|a| line.push(Word::Text(format!("{:?}", list(a, count)))));
    }
    note(cb, line);
}

unsafe extern "system" fn bind_descriptor_sets(cb: vk::CommandBuffer, point: vk::PipelineBindPoint, layout: vk::PipelineLayout, first: u32, count: u32, sets: *const vk::DescriptorSet, offsets: u32, at: *const u32) {
    let mut line = vec![Word::Text(format!("bind_descriptor_sets {point:?}"))];
    layout.say(&mut line);
    first.say(&mut line);
    // SAFETY: as above.
    unsafe {
        list(sets, count).iter().for_each(|s| s.say(&mut line));
        line.push(Word::Text(format!("{:?}", list(at, offsets))));
    }
    note(cb, line);
}

unsafe extern "system" fn bind_shaders(cb: vk::CommandBuffer, count: u32, stages: *const vk::ShaderStageFlags, shaders: *const vk::ShaderEXT) {
    // SAFETY: as above.
    let mut line = vec![Word::Text(format!("bind_shaders {:?}", unsafe { list(stages, count) }))];
    unsafe { list(shaders, count) }.iter().for_each(|s| s.say(&mut line));
    note(cb, line);
}

unsafe extern "system" fn bind_descriptor_buffers(cb: vk::CommandBuffer, count: u32, infos: *const vk::DescriptorBufferBindingInfoEXT<'_>) {
    let mut line = vec![Word::Text("bind_descriptor_buffers".into())];
    // SAFETY: as above.
    for info in unsafe { list(infos, count) } {
        line.push(Word::Name(info.address));
        line.push(Word::Text(format!("{:?}", info.usage).replace(' ', "")));
    }
    note(cb, line);
}

unsafe extern "system" fn set_descriptor_offsets(cb: vk::CommandBuffer, point: vk::PipelineBindPoint, layout: vk::PipelineLayout, first: u32, count: u32, buffers: *const u32, at: *const u64) {
    let mut line = vec![Word::Text(format!("set_descriptor_offsets {point:?}"))];
    layout.say(&mut line);
    // SAFETY: as above.
    line.push(Word::Text(format!("{first} {:?} {:?}", unsafe { list(buffers, count) }, unsafe { list(at, count) })));
    note(cb, line);
}

unsafe extern "system" fn set_viewports(cb: vk::CommandBuffer, count: u32, viewports: *const vk::Viewport) {
    // SAFETY: as above.
    let all = unsafe { list(viewports, count) }.iter().map(|v| [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth]).collect::<Vec<_>>();
    note(cb, vec![Word::Text(format!("set_viewports {all:?}"))]);
}

unsafe extern "system" fn set_scissors(cb: vk::CommandBuffer, count: u32, scissors: *const vk::Rect2D) {
    // SAFETY: as above.
    note(cb, vec![Word::Text(format!("set_scissors {:?}", unsafe { list(scissors, count) }))]);
}

unsafe extern "system" fn set_blend_constants(cb: vk::CommandBuffer, to: *const [f32; 4]) {
    // SAFETY: as above.
    note(cb, vec![Word::Text(format!("set_blend_constants {:?}", unsafe { *to }))]);
}

unsafe extern "system" fn clear_color_image(cb: vk::CommandBuffer, image: vk::Image, layout: vk::ImageLayout, _: *const vk::ClearColorValue, ranges: u32, _: *const vk::ImageSubresourceRange) {
    let mut line = vec![Word::Text(format!("clear_color_image {layout:?} {ranges}"))];
    image.say(&mut line);
    note(cb, line);
}

unsafe extern "system" fn clear_attachments(cb: vk::CommandBuffer, count: u32, _: *const vk::ClearAttachment, rects: u32, _: *const vk::ClearRect) {
    note(cb, vec![Word::Text(format!("clear_attachments {count} {rects}"))]);
}

unsafe extern "system" fn copy_buffer(cb: vk::CommandBuffer, from: vk::Buffer, to: vk::Buffer, count: u32, _: *const vk::BufferCopy) {
    let mut line = vec![Word::Text(format!("copy_buffer {count}"))];
    from.say(&mut line);
    to.say(&mut line);
    note(cb, line);
}

pub(super) fn find(name: &str) -> vk::PFN_vkVoidFunction {
    simple(name).or_else(|| {
        Some(match name {
            "vkCmdPushConstants" => erased!(push_constants as vk::PFN_vkCmdPushConstants),
            "vkCmdPipelineBarrier2" => erased!(barrier2 as vk::PFN_vkCmdPipelineBarrier2),
            "vkCmdBeginRendering" => erased!(begin_rendering as vk::PFN_vkCmdBeginRendering),
            "vkCmdBindVertexBuffers2" => erased!(bind_vertex_buffers2 as vk::PFN_vkCmdBindVertexBuffers2),
            "vkCmdBindShadersEXT" => erased!(bind_shaders as vk::PFN_vkCmdBindShadersEXT),
            "vkCmdBindDescriptorSets" => erased!(bind_descriptor_sets as vk::PFN_vkCmdBindDescriptorSets),
            "vkCmdBindDescriptorBuffersEXT" => erased!(bind_descriptor_buffers as vk::PFN_vkCmdBindDescriptorBuffersEXT),
            "vkCmdSetDescriptorBufferOffsetsEXT" => erased!(set_descriptor_offsets as vk::PFN_vkCmdSetDescriptorBufferOffsetsEXT),
            "vkCmdSetViewportWithCount" => erased!(set_viewports as vk::PFN_vkCmdSetViewportWithCount),
            "vkCmdSetScissorWithCount" => erased!(set_scissors as vk::PFN_vkCmdSetScissorWithCount),
            "vkCmdSetBlendConstants" => erased!(set_blend_constants as vk::PFN_vkCmdSetBlendConstants),
            "vkCmdClearColorImage" => erased!(clear_color_image as vk::PFN_vkCmdClearColorImage),
            "vkCmdClearAttachments" => erased!(clear_attachments as vk::PFN_vkCmdClearAttachments),
            "vkCmdCopyBuffer" => erased!(copy_buffer as vk::PFN_vkCmdCopyBuffer),
            _ => return None,
        })
    })
}
