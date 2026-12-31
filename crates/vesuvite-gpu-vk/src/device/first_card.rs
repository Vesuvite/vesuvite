//! Which part of the backend allocated card memory first: the driver fills card addresses from below by the total allocated, so the title's graphics heap (below 4 GiB) must be made before anything else (`MemoryManager::take_graphics_heap`).

use std::collections::HashMap;
use std::fmt::Display;
use std::sync::{Mutex, OnceLock};

use ash::vk;

use super::VkDevice;
use super::taken::Taken;

/// What lies under imported memory: dropping it takes that away.
pub(crate) type Under = Box<dyn Send>;

/// The device's one way to `vkAllocateMemory` and `vkFreeMemory`, remembering who took card memory first and what is still taken.
pub struct FirstCard {
    /// The memory types on the card, one bit each.
    types: u32,
    /// Those whose heap is the card's, as the driver's own figures tell the two apart (`MemoryManager::video_memory_info`): where card and CPU share their memory, more than [`Self::types`].
    in_card_heaps: u32,
    first: OnceLock<String>,
    taken: Taken,
    /// What must outlive its memory object, by that object's handle.
    under: Mutex<HashMap<vk::DeviceMemory, Under>>,
}

impl FirstCard {
    pub(crate) fn new(props: &vk::PhysicalDeviceMemoryProperties) -> Self {
        let those = |is: &dyn Fn(&vk::MemoryType) -> bool| {
            let types = props.memory_types[..props.memory_type_count as usize].iter().enumerate();
            types.filter(|(_, t)| is(t)).fold(0, |bits, (i, _)| bits | 1 << i)
        };
        let types = those(&|t| t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL));
        let in_card_heaps = those(&|t| props.memory_heaps[t.heap_index as usize].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
        Self { types, in_card_heaps, first: OnceLock::new(), taken: Taken::default(), under: Mutex::default() }
    }

    fn is_card(&self, memory_type: u32) -> bool {
        self.types >> memory_type & 1 != 0
    }

    fn note(&self, memory_type: u32, bytes: u64, user: impl Display) {
        if self.is_card(memory_type) && self.first.get().is_none() {
            let _ = self.first.set(format!("{user} ({bytes} bytes)"));
        }
    }

    /// Who allocated card memory first, with its bytes.
    pub fn user(&self) -> Option<&str> {
        self.first.get().map(String::as_str)
    }

    pub(crate) fn allocate(
        &self,
        raw: &ash::Device,
        info: &vk::MemoryAllocateInfo<'_>,
        user: impl Display,
    ) -> Result<vk::DeviceMemory, vk::Result> {
        let memory = self.takes(raw, info)?;
        self.note(info.memory_type_index, info.allocation_size, user);
        Ok(memory)
    }

    fn takes(&self, raw: &ash::Device, info: &vk::MemoryAllocateInfo<'_>) -> Result<vk::DeviceMemory, vk::Result> {
        self.taken.takes(self.in_card_heaps >> info.memory_type_index & 1 != 0, info.allocation_size, || unsafe { raw.allocate_memory(info, None) })
    }

    /// [`Self::allocate`] over `under`, dropped once the memory is freed, or here if there is none. No `user`: a try, noted as nobody's.
    fn allocate_over(&self, raw: &ash::Device, info: &vk::MemoryAllocateInfo<'_>, user: Option<&str>, under: Under) -> Result<vk::DeviceMemory, vk::Result> {
        let memory = self.takes(raw, info)?;
        self.keeps(memory, under);
        if let Some(user) = user {
            self.note(info.memory_type_index, info.allocation_size, user);
        }
        Ok(memory)
    }

    fn under(&self) -> std::sync::MutexGuard<'_, HashMap<vk::DeviceMemory, Under>> {
        self.under.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn keeps(&self, memory: vk::DeviceMemory, under: Under) {
        self.under().insert(memory, under);
    }

    /// `vkFreeMemory`.
    ///
    /// # Safety
    /// As `vkFreeMemory`'s: nothing uses `memory` any more, and it is of `raw`.
    pub(crate) unsafe fn free(&self, raw: &ash::Device, memory: vk::DeviceMemory) {
        self.gives(memory, || unsafe { raw.free_memory(memory, None) });
    }

    /// Runs `give`, the driver's free of `memory`, and only then lets go what lay under it.
    fn gives(&self, memory: vk::DeviceMemory, give: impl FnOnce()) {
        // Taken out first: the driver may give the handle out again at once.
        let under = self.under().remove(&memory);
        self.taken.gives(memory, give);
        drop(under);
    }

    /// Bytes taken of the driver in the PC's memory, and its calls for them begun and ended.
    pub(crate) fn ram(&self) -> [u64; 3] {
        self.taken.ram()
    }

    /// What was not given back: allocations, their bytes on the card and in the PC's memory.
    pub(crate) fn rest(&self) -> (usize, [u64; 2]) {
        self.taken.rest()
    }

    /// The device goes: what was not given back is said.
    pub(crate) fn ends(&self) {
        let (left, [card, ram]) = self.rest();
        if left != 0 {
            tracing::warn!(left, card_mb = card >> 20, ram_mb = ram >> 20, "memory: allocations not given back when the device ended");
        }
    }
}

impl Drop for FirstCard {
    /// The driver may still use what lies under memory that was never freed: it stays for the process (said).
    fn drop(&mut self) {
        let left = std::mem::take(&mut *self.under());
        if !left.is_empty() {
            tracing::error!(left = left.len(), "memory: imported memory was not freed before the device went; the RAM under it is kept");
            left.into_values().for_each(std::mem::forget);
        }
    }
}

impl VkDevice {
    /// The driver's name and version in its own words.
    pub(crate) fn driver(&self) -> String {
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
        unsafe { self.instance.instance.get_physical_device_properties2(self.instance.physical_device, &mut props) };
        let words = |c: Result<&std::ffi::CStr, _>| c.map_or_else(|_| "?".to_owned(), |c| c.to_string_lossy().into_owned());
        format!("{} {}", words(driver.driver_name_as_c_str()), words(driver.driver_info_as_c_str()))
    }

    /// `vkAllocateMemory` for `user`, a part of the backend in words.
    pub(crate) fn allocate_memory(&self, info: &vk::MemoryAllocateInfo<'_>, user: impl Display) -> Result<vk::DeviceMemory, vk::Result> {
        self.first_card.allocate(&self.raw, info, user)
    }

    /// Memory of a try, which the caller frees before anybody else asks for any: it takes nobody's place, so it is not noted as the first; what is taken counts it until then. A card without memory of its own calls its RAM card memory too.
    pub(crate) fn allocate_for_a_try(&self, info: &vk::MemoryAllocateInfo<'_>) -> Result<vk::DeviceMemory, vk::Result> {
        self.first_card.takes(&self.raw, info)
    }

    /// Memory over `under`, which stays until this memory is freed and goes at once if there is none. No `user`: a try, as [`Self::allocate_for_a_try`].
    pub(crate) fn allocate_over(&self, info: &vk::MemoryAllocateInfo<'_>, user: Option<&str>, under: Under) -> Result<vk::DeviceMemory, vk::Result> {
        self.first_card.allocate_over(&self.raw, info, user, under)
    }

    /// `vkFreeMemory`.
    ///
    /// # Safety
    /// As `vkFreeMemory`'s: nothing uses `memory` any more, and it is this device's.
    pub(crate) unsafe fn free_memory(&self, memory: vk::DeviceMemory) {
        unsafe { self.first_card.free(&self.raw, memory) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_types() -> FirstCard {
        let mut props = vk::PhysicalDeviceMemoryProperties { memory_type_count: 2, ..Default::default() };
        props.memory_types[0].property_flags = vk::MemoryPropertyFlags::HOST_VISIBLE;
        props.memory_types[1].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        FirstCard::new(&props)
    }

    #[test]
    fn the_first_user_of_card_memory_is_named_and_ram_is_not_card_memory() {
        let first = two_types();
        first.note(0, 4096, "staging");
        assert_eq!(first.user(), None);
        first.note(1, 65536, "the set0 tables");
        first.note(1, 4096, "a texture");
        assert_eq!(first.user(), Some("the set0 tables (65536 bytes)"));
    }

    #[test]
    fn what_is_taken_is_told_apart_by_the_heap_it_lies_in() {
        let mut props = vk::PhysicalDeviceMemoryProperties { memory_type_count: 3, memory_heap_count: 2, ..Default::default() };
        props.memory_heaps[1].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        // The PC's memory; the card's; the card's heap by a type that does not say so.
        props.memory_types[1] = vk::MemoryType { property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL, heap_index: 1 };
        props.memory_types[2] = vk::MemoryType { property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE, heap_index: 1 };
        let first = FirstCard::new(&props);
        assert_eq!((first.types, first.in_card_heaps), (0b010, 0b110));
    }

    /// Says when it goes.
    struct Goes(&'static str, std::sync::Arc<Mutex<Vec<&'static str>>>);

    impl Drop for Goes {
        fn drop(&mut self) {
            self.1.lock().unwrap().push(self.0);
        }
    }

    #[test]
    fn what_lies_under_memory_goes_after_it_and_never_with_the_next_of_the_same_handle() {
        use ash::vk::Handle;
        let first = two_types();
        let said = std::sync::Arc::new(Mutex::new(Vec::new()));
        let under = |name| Box::new(Goes(name, said.clone()));
        let memory = vk::DeviceMemory::from_raw(7);
        let make = |name| {
            first.taken.takes(false, 4096, || Ok::<_, ()>(memory)).unwrap();
            first.keeps(memory, under(name));
        };
        make("the first pages");
        first.gives(memory, || {
            said.lock().unwrap().push("the first memory");
            // Another thread is given the handle before this call is over.
            make("the second pages");
        });
        assert_eq!(*said.lock().unwrap(), ["the first memory", "the first pages"]);
        first.gives(memory, || said.lock().unwrap().push("the second memory"));
        assert_eq!(*said.lock().unwrap(), ["the first memory", "the first pages", "the second memory", "the second pages"]);
    }

    #[test]
    fn what_lies_under_memory_that_was_never_freed_stays() {
        use ash::vk::Handle;
        let said = std::sync::Arc::new(Mutex::new(Vec::new()));
        let first = two_types();
        first.keeps(vk::DeviceMemory::from_raw(7), Box::new(Goes("the pages", said.clone())));
        drop(first);
        assert!(said.lock().unwrap().is_empty(), "the driver may still use them");
    }

    /// An allocation that goes round [`FirstCard`] could take the heap's place unnamed, and what is taken would be counted wrong.
    #[test]
    fn no_other_source_file_allocates_or_frees_memory_itself() {
        let mut dirs = vec![std::path::PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/src"))];
        let (mut seen, mut found) = (0, Vec::new());
        while let Some(dir) = dirs.pop() {
            for path in std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
                if path.is_dir() {
                    dirs.push(path);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    seen += 1;
                    let text: String = std::fs::read_to_string(&path).unwrap().split_whitespace().collect();
                    let calls = |name: &str| text.split(name).skip(1).filter(|call| call.split(')').next().is_some_and(|args| args.ends_with(",None"))).count();
                    if calls(".allocate_memory(") + calls(".free_memory(") > 0 && !path.ends_with("device/first_card.rs") {
                        found.push(path);
                    }
                }
            }
        }
        assert!(seen > 50, "the sources were not read: {seen} files");
        assert!(found.is_empty(), "vkAllocateMemory or vkFreeMemory called directly: {found:?}");
    }
}
