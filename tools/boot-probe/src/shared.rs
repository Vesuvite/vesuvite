//! Shared RAM (BOOT-AMD-WINDOWS.md, section 4): ordinary RAM at the title's own address, imported for the card, under a buffer that asks for that same address.

use std::ffi::c_void;

use ash::vk;

use crate::cpu;
use crate::gpu::failed;
use crate::ranges::{AREAS_AT, GIB, LISTS_AT, MIB, Range};
use crate::tries::{Device, LEN, Made, usage};
use crate::verdict::Outcome;

pub const RAM: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
const PATTERN: u64 = 0x1a2b_3c4d_5e6f_7081;

/// How far one range came.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Came {
    pub ram: bool,
    /// The driver takes this pointer.
    pub pointer: bool,
    /// A buffer on it without a wish.
    pub import: bool,
    /// One that lies at the title's address, asked for or by the driver's own habit.
    pub address: bool,
}

/// RAM at a chosen address, given back when dropped.
struct Ram(u64, u64);

impl Drop for Ram {
    fn drop(&mut self) {
        if let Err(why) = cpu::free(self.0, self.1) {
            println!("    the RAM at {:#x} is not given back: {why}", self.0);
        }
    }
}

/// Why the driver takes no import where it states these features.
fn refused_by(features: vk::ExternalMemoryFeatureFlags) -> Option<&'static str> {
    use vk::ExternalMemoryFeatureFlags as F;
    if !features.contains(F::IMPORTABLE) {
        return Some("the driver's tables allow no import for such a buffer");
    }
    // vesuvite puts no buffer in a memory of its own alone.
    features.contains(F::DEDICATED_ONLY).then_some("the driver's tables allow the import only as dedicated memory")
}

impl Device<'_> {
    /// Every step for `range`, each said by `say`; `step` tells what is tried next.
    pub fn share(&self, range: &Range, ask: bool, step: impl Fn(&str), say: impl Fn(String)) -> Came {
        let mut came = Came::default();
        if self.host_memory.is_none() {
            return came;
        }
        let at = range.at;
        step(&format!("RAM at {at:#x} for {}", range.name));
        let ram = match cpu::commit(at, LEN) {
            Ok(()) => Ram(at, LEN),
            Err(why) => {
                say(format!("    RAM at this address: NO, {why}"));
                return came;
            }
        };
        came.ram = true;
        // SAFETY: the pages just committed, which nobody else has.
        unsafe { (at as *mut u64).write_volatile(PATTERN) };
        say("    RAM at this address: yes".into());

        step(&format!("asking whether the RAM at {at:#x} may be imported"));
        let types = match self.pointer_types(at) {
            Ok(types) => types,
            Err(why) => {
                say(format!("    import allowed for this pointer: NO, {why}"));
                return came;
            }
        };
        came.pointer = types != 0;
        say(format!("    import allowed for this pointer: {}, memory types {types:#x}", if came.pointer { "yes" } else { "NO" }));
        if !came.pointer {
            return came;
        }
        for wish in [false, true].into_iter().filter(|&wish| ask || !wish) {
            let words = if wish { "buffer with the wish for this address" } else { "buffer without a wish" };
            step(&format!("importing the RAM at {at:#x}, {words}"));
            match self.import(at, types, wish) {
                Ok((made, kind)) => {
                    // SAFETY: as above; the import leaves the pages where they are.
                    let same = unsafe { (at as *const u64).read_volatile() } == PATTERN;
                    let outcome = Outcome::At(made.at);
                    came.import |= !wish && same;
                    came.address |= same && outcome.is_at(at);
                    let lies = if wish { outcome.words(at) } else { format!("made, lies at {:#x}", made.at) };
                    say(format!("    {words}: {lies} [{kind}]{}", if same { "" } else { ", but the CPU reads OTHER BYTES there now" }));
                }
                Err(why) => say(format!("    {words}: NO, {why}")),
            }
        }
        // Every buffer and import is gone by now; only then may the pages go.
        drop(ram);
        came
    }

    /// The grid imported pointers and lengths must lie on.
    pub fn import_step(&self) -> u64 {
        self.gpu.limits::<vk::PhysicalDeviceExternalMemoryHostPropertiesEXT>().min_imported_host_pointer_alignment
    }

    /// The memory types the driver takes RAM at `at` as.
    pub fn pointer_types(&self, at: u64) -> Result<u32, String> {
        let ext = self.host_memory.as_ref().ok_or("imports are not switched on")?;
        let mut types = vk::MemoryHostPointerPropertiesEXT::default();
        let answer = unsafe { (ext.fp().get_memory_host_pointer_properties_ext)(ext.device(), RAM, at as *const c_void, &mut types) };
        answer.result().map_err(failed("vkGetMemoryHostPointerPropertiesEXT"))?;
        Ok(types.memory_type_bits)
    }

    /// Why no buffer of these flags and this usage may lie on imported RAM: the extension's handle must not even be named without it.
    pub fn import_refusal(&self, flags: vk::BufferCreateFlags, usage: vk::BufferUsageFlags) -> Option<String> {
        if self.host_memory.is_none() {
            return Some("VK_EXT_external_memory_host is missing".into());
        }
        let info = vk::PhysicalDeviceExternalBufferInfo::default().flags(flags).usage(usage).handle_type(RAM);
        let mut props = vk::ExternalBufferProperties::default();
        unsafe { self.gpu.instance.get_physical_device_external_buffer_properties(self.gpu.physical, &info, &mut props) };
        refused_by(props.external_memory_properties.external_memory_features).map(Into::into)
    }

    /// Tests back-to-back 16 MiB and coalesced startup shared-RAM capture-replay layouts alive at once.
    pub fn share_startup_layout(&self, step: impl Fn(&str), say: impl Fn(String)) {
        if self.host_memory.is_none() {
            return;
        }
        let ram_areas = AREAS_AT + 512 * MIB;
        let per_chunk: Vec<(&str, u64, u64)> = (0..4)
            .map(|i| ("list memory", LISTS_AT + i * 16 * MIB, 16 * MIB))
            .chain((0..6).map(|i| ("buffer area", ram_areas + i * 16 * MIB, 16 * MIB)))
            .collect();
        let coalesced = [("list memory", LISTS_AT, 64 * MIB), ("buffer areas", ram_areas, 96 * MIB), ("geometry pieces", 88 * GIB, 128 * MIB)];
        for (title, specs) in [("back-to-back 16 MiB (list memory + buffer areas)", per_chunk.as_slice()), ("coalesced startup ranges (64 + 96 + 128 MiB)", coalesced.as_slice())] {
            say(format!("  startup shared RAM, {title}:"));
            let mut held_ram = Vec::new();
            let mut held_vk = Vec::new();
            let mut ok = 0usize;
            for &(name, at, len) in specs {
                step(&format!("startup shared RAM {name} {} MiB at {at:#x}", len >> 20));
                let ram = match cpu::commit(at, len) {
                    Ok(()) => Ram(at, len),
                    Err(why) => {
                        say(format!("    {at:#x} {name} ({} MiB): NO, RAM commit: {why}", len >> 20));
                        continue;
                    }
                };
                let types = match self.pointer_types(at) {
                    Ok(types) => types,
                    Err(why) => {
                        say(format!("    {at:#x} {name} ({} MiB): NO, pointer types: {why}", len >> 20));
                        continue;
                    }
                };
                match self.import_len(at, len, types, true) {
                    Ok((made, kind)) => {
                        let outcome = Outcome::At(made.at);
                        if outcome.is_at(at) {
                            ok += 1;
                        }
                        say(format!("    {at:#x} {name} ({} MiB): {} [{kind}]", len >> 20, outcome.words(at)));
                        held_vk.push(made);
                        held_ram.push(ram);
                    }
                    Err(why) => say(format!("    {at:#x} {name} ({} MiB): NO, {why}", len >> 20)),
                }
            }
            // Drop Vulkan buffers and imported memories before releasing host pages.
            drop(held_vk);
            drop(held_ram);
            say(format!("    result: {ok} of {} ranges at their title addresses", specs.len()));
        }
    }

    /// The wish stands on the buffer alone: Vulkan allows none on memory that is imported.
    fn import(&self, at: u64, pointer_types: u32, wish: bool) -> Result<(Made<'_>, String), String> {
        self.import_len(at, LEN, pointer_types, wish)
    }

    fn import_len(&self, at: u64, len: u64, pointer_types: u32, wish: bool) -> Result<(Made<'_>, String), String> {
        use vk::MemoryPropertyFlags as F;
        let raw = &self.raw;
        let kind = if wish { vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY } else { vk::BufferCreateFlags::empty() };
        if let Some(why) = self.import_refusal(kind, usage()) {
            return Err(why);
        }
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(RAM);
        let mut ask = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(at);
        let mut info = vk::BufferCreateInfo::default().size(len).usage(usage()).push_next(&mut external);
        let mut flags = vk::MemoryAllocateFlags::DEVICE_ADDRESS;
        if wish {
            info = info.flags(kind).push_next(&mut ask);
            flags |= vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY;
        }
        let buffer = unsafe { raw.create_buffer(&info, None) }.map_err(failed("vkCreateBuffer"))?;
        let mut made = Made::of(raw, buffer);
        let needs = unsafe { raw.get_buffer_memory_requirements(buffer) };
        if needs.size > len || !at.is_multiple_of(needs.alignment.max(1)) {
            return Err(format!("the buffer wants {:#x} bytes on {:#x}", needs.size, needs.alignment));
        }
        let both = pointer_types & needs.memory_type_bits;
        let types = self.gpu.types();
        let kind = (0..types.len()).find(|&i| both >> i & 1 != 0 && types[i].property_flags.contains(F::HOST_VISIBLE | F::HOST_COHERENT));
        let kind = kind.ok_or_else(|| format!("no CPU-visible memory type for both the pointer ({pointer_types:#x}) and the buffer ({:#x})", needs.memory_type_bits))?;
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(RAM).host_pointer(at as *mut c_void);
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(flags);
        let info = vk::MemoryAllocateInfo::default().allocation_size(len).memory_type_index(kind as u32).push_next(&mut import).push_next(&mut flags);
        made.memory = unsafe { raw.allocate_memory(&info, None) }.map_err(failed("vkAllocateMemory (import)"))?;
        unsafe { raw.bind_buffer_memory(buffer, made.memory, 0) }.map_err(failed("vkBindBufferMemory"))?;
        made.at = self.address(buffer);
        Ok((made, format!("memory type {kind}: {:?}", types[kind].property_flags)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_is_importable_and_not_dedicated_alone_is_imported() {
        use vk::ExternalMemoryFeatureFlags as F;
        assert_eq!(refused_by(F::IMPORTABLE), None);
        assert!(refused_by(F::empty()).is_some() && refused_by(F::EXPORTABLE).is_some());
        assert!(refused_by(F::IMPORTABLE | F::DEDICATED_ONLY).is_some_and(|why| why.contains("dedicated")));
    }
}
