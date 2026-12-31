//! Compute programs as shader objects ([`crate::device::ComputeObjects`]): made from SPIR-V or from the driver's binary in the store.

use std::ffi::CStr;

use super::binary_store::CapturedBinary;
use super::*;
use crate::device::pipeline_binary::hex_lower;
use crate::device::{ComputeObjects, StageSubgroupPlan};
use crate::program::Program;
use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

const MAIN: &CStr = c"main";

pub(super) static MADE: FaultCounter = FaultCounter::new(FaultKind::Count, "vk.object", "made").what("compute shader objects compiled from SPIR-V");
pub(super) static RESTORED: FaultCounter = FaultCounter::new(FaultKind::Count, "vk.object", "restored").what("compute shader objects made from the driver's binary in the store");
static CREATE_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.object", "create_failed").what("vkCreateShadersEXT failed for a compute program; its dispatches are missing");
static BINARY_REFUSED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.object", "binary_refused").what("the driver refused a stored shader object binary; compiled from SPIR-V instead");
static SEED_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.object", "seed_failed").what("the store for shader objects could not take over what earlier runs compiled; the next start tries again");
static BINARY_NOT_KEPT: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.object", "binary_not_kept").what("the binary of a shader object could not be read or stored; the next start compiles it again");

/// So that a 0 of theirs is said too.
pub(crate) fn register_object_counters() {
    for counter in [&MADE, &RESTORED, &CREATE_FAILED, &BINARY_REFUSED, &BINARY_NOT_KEPT, &SEED_FAILED] {
        counter.register();
    }
}

/// What a shader object needs to know of the layout it is dispatched with.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ObjectInterface<'a> {
    pub(crate) sets: &'a [vk::DescriptorSetLayout],
    pub(crate) push: vk::PushConstantRange,
}

impl ObjectInterface<'_> {
    /// None for a program that is pushed nothing: a range of size 0 is invalid (VUID-VkPushConstantRange-size-00296).
    pub(crate) fn push_ranges(&self) -> &[vk::PushConstantRange] {
        if self.push.size == 0 { &[] } else { std::slice::from_ref(&self.push) }
    }
}

enum Code<'a> {
    Spirv(&'a [u32]),
    /// 16-byte words, the alignment VUID-VkShaderCreateInfoEXT-pCode-08492 asks for.
    Binary { words: &'a [u128], len: usize },
}

fn subgroup_flags(plan: StageSubgroupPlan) -> vk::ShaderCreateFlagsEXT {
    if plan.require_full_subgroups { vk::ShaderCreateFlagsEXT::REQUIRE_FULL_SUBGROUPS } else { vk::ShaderCreateFlagsEXT::empty() }
}

impl ComputeObjects {
    fn create(&self, code: &Code<'_>, interface: ObjectInterface<'_>, plan: StageSubgroupPlan) -> Result<vk::ShaderEXT, vk::Result> {
        let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let mut info = vk::ShaderCreateInfoEXT::default()
            .flags(subgroup_flags(plan))
            .stage(vk::ShaderStageFlags::COMPUTE)
            .name(MAIN)
            .set_layouts(interface.sets)
            .push_constant_ranges(interface.push_ranges());
        if let Some(lanes) = plan.required_subgroup_size {
            size = size.required_subgroup_size(lanes);
            info.p_next = std::ptr::from_ref(&size).cast();
        }
        (info.code_type, info.p_code, info.code_size) = match *code {
            Code::Spirv(words) => (vk::ShaderCodeTypeEXT::SPIRV, words.as_ptr().cast(), size_of_val(words)),
            Code::Binary { words, len } => (vk::ShaderCodeTypeEXT::BINARY, words.as_ptr().cast(), len),
        };
        match unsafe { self.ext.create_shaders(&[info], None) } {
            Ok(made) => made.first().copied().filter(|s| *s != vk::ShaderEXT::null()).ok_or(vk::Result::ERROR_UNKNOWN),
            Err((_, e)) => Err(e),
        }
    }

    pub(crate) fn create_from_spirv(&self, words: &[u32], interface: ObjectInterface<'_>, plan: StageSubgroupPlan) -> Result<vk::ShaderEXT, vk::Result> {
        self.create(&Code::Spirv(words), interface, plan)
    }

    /// The driver's format of a binary; a stored one of another format is not handed over.
    fn binary_key(&self) -> Vec<u8> {
        [&self.binary_uuid[..], &self.binary_version.to_le_bytes()].concat()
    }

    fn captured(&self, shader: vk::ShaderEXT) -> Result<CapturedBinary, String> {
        let data = unsafe { self.ext.get_shader_binary_data(shader) }.map_err(|e| format!("vkGetShaderBinaryDataEXT: {e:?}"))?;
        let format = self.binary_key();
        let mut key = [0; binary_store::KEY_LEN];
        key[..format.len()].copy_from_slice(&format);
        let binary = CapturedBinary { key, key_size: format.len() as u32, data };
        if binary.is_storable() { Ok(binary) } else { Err(format!("a binary of {} bytes cannot be stored", binary.data.len())) }
    }

    fn create_from_binary(&self, stored: &[CapturedBinary], interface: ObjectInterface<'_>, plan: StageSubgroupPlan) -> Result<vk::ShaderEXT, String> {
        let [binary] = stored else { return Err(format!("{} binaries instead of one", stored.len())) };
        if binary.key.get(..binary.key_size as usize) != Some(&self.binary_key()[..]) {
            return Err("a binary of another format".into());
        }
        let mut words = vec![0u128; binary.data.len().div_ceil(size_of::<u128>())];
        // SAFETY: the words hold at least as many bytes as the binary, and both are plain data.
        unsafe { std::ptr::copy_nonoverlapping(binary.data.as_ptr(), words.as_mut_ptr().cast(), binary.data.len()) };
        self.create(&Code::Binary { words: &words, len: binary.data.len() }, interface, plan).map_err(|e| format!("vkCreateShadersEXT: {e:?}"))
    }
}

fn say(counter: &'static FaultCounter, program: u64, why: &dyn std::fmt::Display) {
    let nth = counter.hit();
    if std::ptr::eq(counter, &CREATE_FAILED) {
        tracing::error!(program = format_args!("{program:016x}"), nth, "vk.object: a compute program could not be made as a shader object: {why}");
    } else if should_warn_pow2(nth) {
        tracing::warn!(program = format_args!("{program:016x}"), nth, "vk.object: {}: {why} (said at each count that doubles)", counter.name());
    }
}

/// One of our own passes, or a probe: compiled from SPIR-V and kept nowhere.
pub(crate) fn make_unstored(device: &VkDevice, name: &str, words: &[u32], interface: ObjectInterface<'_>, plan: StageSubgroupPlan) -> Option<BackendResult<Program>> {
    let objects = device.compute_objects.as_ref()?;
    Some(objects.create_from_spirv(words, interface, plan).map(Program::Object).map_err(|e| {
        CREATE_FAILED.hit();
        tracing::error!(name, "vk.object: one of our own compute programs could not be made as a shader object: {e:?}");
        vk_err("create compute shader object", e)
    }))
}

impl PipelineManager {
    pub(super) fn compute_store_kind(&self) -> StoredKind {
        if self.device.makes_title_objects() { StoredKind::ComputeObject } else { StoredKind::Compute }
    }

    /// The store key of a compute program; that of an object has a kind of its own.
    pub(super) fn compute_store_key(&self, id: &ComputeId) -> ContentKey {
        binary_store::content_key(self.compute_store_kind(), id, self.cache_mode())
    }

    /// The store to open for this device's form of compute programs. That of objects starts with the graphics entries of the pipelines' store: the driver's keys of graphics pipelines are the same.
    /// Beside it a store that was set aside, whose entries [`Self::merge_unseeded`] takes in once this one is open.
    pub(super) fn store_fingerprint_seeded(&self, dir: &Path, pipelines: binary_store::StoreFingerprint) -> (binary_store::StoreFingerprint, Option<PathBuf>) {
        let Some(objects) = &self.device.compute_objects else { return (pipelines, None) };
        let ours = binary_store::objects_fingerprint(pipelines, &objects.binary_uuid, objects.binary_version);
        let began = Instant::now();
        // No compute program: a pipeline and an object have the same alias, so a preparation would take the one for the other and say that all is there.
        let graphics = |kind| !matches!(kind, StoredKind::Compute | StoredKind::ComputeObject);
        // Another process may be about to leave the store.
        let mut tries = 0;
        let start = loop {
            match binary_store::seed_store(dir, pipelines, ours, graphics) {
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && tries < 40 => {
                    tries += 1;
                    std::thread::sleep(std::time::Duration::from_millis(250));
                }
                start => break start,
            }
        };
        match start {
            Ok(start) => {
                if let Some(done) = start.seeded {
                    tracing::info!(?done, again = start.before.is_some(), ms = began.elapsed().as_millis() as u64, "vk.object: a store for shader objects, with the graphics entries of the pipelines' store. Every compute program is made anew, and so are the graphics pipelines of programs on records where the final set is another kind than before: run prepare-pipelines");
                }
                (ours, start.before)
            }
            Err(e) => {
                let nth = SEED_FAILED.hit();
                let noted = binary_store::note_unseeded(dir, ours, &e);
                tracing::error!(error = %e, nth, noted = ?noted.err(), "vk.object: THE GRAPHICS PIPELINES OF EARLIER RUNS COULD NOT BE TAKEN OVER into the store for shader objects: they are all compiled again unless prepare-pipelines runs first. The next start tries again");
                (ours, None)
            }
        }
    }

    /// Takes what an earlier start had to keep in an unseeded store into the open one.
    pub(super) fn merge_unseeded(&self, dir: &Path, store: &binary_store::PipelineBinaryStore, before: &Path) {
        let done = store.merge_from_shards(&[before.to_path_buf()]).and_then(|stats| binary_store::merged(dir, store.fingerprint(), before).map(|()| stats));
        match done {
            Ok(stats) => tracing::info!(?stats, "vk.object: the store that began without the graphics pipelines is part of the new one"),
            Err(e) => {
                SEED_FAILED.hit();
                tracing::error!(error = %e, before = %before.display(), "vk.object: what earlier runs compiled could not be taken over: compiled again. The next start tries again");
            }
        }
    }

    fn restore_compute_object(&self, objects: &ComputeObjects, key: ContentKey, desc: &ComputePipelineDesc, interface: ObjectInterface<'_>, plan: StageSubgroupPlan) -> Option<vk::ShaderEXT> {
        let store = self.binary_store.get()?;
        let began = Instant::now();
        let entry = store.get(&key)?;
        match objects.create_from_binary(&entry.binaries, interface, plan) {
            Ok(shader) => {
                restore_log::note(StoredKind::ComputeObject, &self.stats.restore_compute_us, began.elapsed().as_micros() as u64);
                store.note_hit();
                RESTORED.hit();
                Some(shader)
            }
            Err(why) => {
                store.note_fallback();
                say(&BINARY_REFUSED, desc.cs.title_hash(), &why);
                None
            }
        }
    }

    /// The program of `desc` as a shader object, and whether it came from the store.
    pub(super) fn make_compute_object(&self, objects: &ComputeObjects, desc: &ComputePipelineDesc, plan: StageSubgroupPlan, key: ContentKey, allow_restore: bool) -> BackendResult<(Program, bool)> {
        const OP: &str = "create compute shader object";
        let (sets, push) = self.descriptors.compute_object_interface(&desc.schema)?;
        let interface = ObjectInterface { sets: &sets, push };
        if allow_restore && let Some(shader) = self.restore_compute_object(objects, key, desc, interface, plan) {
            return Ok((Program::Object(shader), true));
        }
        if probe_active() {
            return Err(vk_err(OP, vk::Result::PIPELINE_COMPILE_REQUIRED));
        }
        let program = desc.cs.title_hash();
        let words = spirv_words(&desc.cs).inspect_err(|e| {
            faults::module_rejected(e);
        })?;
        let asked = Instant::now();
        let slot = acquire_compute_compile_slot();
        let began = Instant::now();
        let made = objects.create_from_spirv(&words, interface, plan);
        let compile_us = began.elapsed().as_micros() as u64;
        drop(slot);
        tracing::debug!(
            op = OP, kind = ?StoredKind::ComputeObject,
            program = format_args!("{program:016x}"),
            key = %hex_lower(key.as_bytes()),
            wait_us = (began - asked).as_micros() as u64, compile_us, error = ?made.as_ref().err(),
            "Vulkan pipeline creation"
        );
        let shader = made.map_err(|e| {
            say(&CREATE_FAILED, program, &format_args!("{e:?}"));
            vk_err(OP, e)
        })?;
        MADE.hit();
        if let Some(store) = self.binary_store.get() {
            let kept = objects.captured(shader).and_then(|binary| store.put(&key, StoredKind::ComputeObject, &[binary], &[]).map_err(|e| e.to_string()));
            if let Err(why) = kept {
                say(&BINARY_NOT_KEPT, program, &why);
            }
        }
        Ok((Program::Object(shader), false))
    }
}
