//! Function starts of PE images that the loader mapped by hand, read from their `.pdata`.

use std::ops::Range;
use std::sync::{Arc, PoisonError, RwLock};

use super::own_memory;

const ENTRY_BYTES: usize = 12;
const EXCEPTION_DIRECTORY: u32 = 3;
const MACHINE_AMD64: u16 = 0x8664;
const MAGIC_PE32_PLUS: u16 = 0x20b;
const UNWIND_CHAINED: u8 = 0x4;
const MAX_CHAIN: usize = 32;
/// Past this distance a "leaf near" label would say more than we know.
const LEAF_REACH: u32 = 4096;

static REGISTRY: RwLock<Registry> = RwLock::new(Registry {
    generation: 0,
    images: Vec::new(),
});

struct Registry {
    generation: u64,
    images: Vec<GuestImage>,
}

#[derive(Clone, Debug)]
pub(super) struct GuestImage {
    pub name: Arc<str>,
    memory: ImageMemory,
    pdata: Option<Range<u32>>,
}

/// Bounds-checked access to `[base, base + size)`.
#[derive(Clone, Copy, Debug)]
struct ImageMemory {
    base: usize,
    size: usize,
}

pub(super) fn register(name: &str, base: usize, size: usize) {
    let memory = ImageMemory { base, size };
    let pdata = find_pdata(memory)
        .inspect_err(|error| {
            tracing::warn!(image = name, base = format_args!("{base:#x}"), size, %error, "guest image has no usable .pdata; its CPU samples are named by page");
        })
        .ok();
    let image = GuestImage {
        name: name.into(),
        memory,
        pdata,
    };
    let mut registry = REGISTRY.write().unwrap_or_else(PoisonError::into_inner);
    registry
        .images
        .retain(|old| !old.memory.overlaps(image.memory));
    registry.images.push(image);
    registry.generation += 1;
}

/// The registered images, unless `seen` is already the current generation.
pub(super) fn changed_since(seen: u64) -> Option<(u64, Vec<GuestImage>)> {
    let registry = REGISTRY.read().unwrap_or_else(PoisonError::into_inner);
    (registry.generation != seen).then(|| (registry.generation, registry.images.clone()))
}

impl ImageMemory {
    fn read<const N: usize>(self, rva: u32) -> Result<[u8; N], String> {
        let mut bytes = [0; N];
        self.read_into(rva, &mut bytes)?;
        Ok(bytes)
    }

    /// Allocates only after the range is known to fit the image.
    fn read_vec(self, range: Range<u32>) -> Result<Vec<u8>, String> {
        self.address_of(range.start, range.len())?;
        let mut bytes = vec![0; range.len()];
        self.read_into(range.start, &mut bytes)?;
        Ok(bytes)
    }

    fn read_into(self, rva: u32, bytes: &mut [u8]) -> Result<(), String> {
        let address = self.address_of(rva, bytes.len())?;
        own_memory::read(address, bytes).map_err(|e| format!("rva {rva:#x} is unreadable: {e}"))
    }

    fn address_of(self, rva: u32, len: usize) -> Result<usize, String> {
        let end = (rva as usize).checked_add(len);
        let inside = end.is_some_and(|end| end <= self.size);
        let address = self.base.checked_add(rva as usize).filter(|_| inside);
        address.ok_or_else(|| format!("{len} bytes at rva {rva:#x} are outside the image"))
    }

    fn u16(self, rva: u32) -> Result<u16, String> {
        self.read(rva).map(u16::from_le_bytes)
    }

    fn u32(self, rva: u32) -> Result<u32, String> {
        self.read(rva).map(u32::from_le_bytes)
    }

    fn overlaps(self, other: Self) -> bool {
        let end = |memory: Self| memory.base.saturating_add(memory.size);
        self.base < end(other) && other.base < end(self)
    }
}

/// The rva range of the exception directory, checked against the image size.
fn find_pdata(memory: ImageMemory) -> Result<Range<u32>, String> {
    if memory.read::<2>(0)? != *b"MZ" {
        return Err("no MZ signature".into());
    }
    let pe = memory.u32(0x3c)?;
    let at = |offset: u32| {
        pe.checked_add(offset)
            .ok_or("the PE header offset overflows".to_owned())
    };
    if memory.read::<4>(pe)? != *b"PE\0\0" {
        return Err("no PE signature".into());
    }
    let (machine, magic) = (memory.u16(at(4)?)?, memory.u16(at(24)?)?);
    if machine != MACHINE_AMD64 || magic != MAGIC_PE32_PLUS {
        return Err(format!(
            "machine {machine:#x} with magic {magic:#x} is not x86-64 PE32+"
        ));
    }
    let directories = memory.u32(at(24 + 108)?)?;
    let optional_bytes = u32::from(memory.u16(at(20)?)?);
    if directories <= EXCEPTION_DIRECTORY || optional_bytes < 112 + 8 * (EXCEPTION_DIRECTORY + 1) {
        return Err("no exception directory".into());
    }
    let directory = at(24 + 112 + 8 * EXCEPTION_DIRECTORY)?;
    let (start, bytes) = (memory.u32(directory)?, memory.u32(directory + 4)?);
    let end = start
        .checked_add(bytes)
        .filter(|&end| end as usize <= memory.size);
    match end {
        _ if start == 0 || bytes == 0 => Err("the exception directory is empty".into()),
        _ if !bytes.is_multiple_of(ENTRY_BYTES as u32) => Err(format!(
            "a .pdata of {bytes} bytes is not a whole number of entries"
        )),
        Some(end) => Ok(start..end),
        None => Err(format!(
            "a .pdata of {bytes} bytes at rva {start:#x} ends outside the image"
        )),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct FunctionEntry {
    begin: u32,
    end: u32,
    unwind: u32,
}

impl FunctionEntry {
    fn decode(bytes: &[u8; ENTRY_BYTES]) -> Self {
        let field = |at: usize| {
            u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        Self {
            begin: field(0),
            end: field(4),
            unwind: field(8),
        }
    }

    fn is_valid(self, size: usize) -> bool {
        self.begin != 0 && self.begin < self.end && self.end as usize <= size
    }
}

/// One guest image with its `.pdata` copied out, sorted and checked.
pub(super) struct GuestFunctions {
    pub image: GuestImage,
    entries: Vec<FunctionEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct GuestFunction {
    pub rva: u32,
    pub symbol: String,
}

impl GuestFunctions {
    pub(super) fn load(image: GuestImage) -> Self {
        let entries = match image.pdata.clone() {
            None => Vec::new(),
            Some(range) => read_entries(&image, range).unwrap_or_else(|error| {
                tracing::warn!(image = %image.name, %error, "guest .pdata cannot be read; its CPU samples are named by page");
                Vec::new()
            }),
        };
        Self { image, entries }
    }

    pub(super) fn contains(&self, address: u64) -> bool {
        let memory = self.image.memory;
        address
            .checked_sub(memory.base as u64)
            .is_some_and(|rva| rva < memory.size as u64)
    }

    /// Names the function at `address`, which must be inside the image.
    pub(super) fn function_at(&self, address: u64) -> GuestFunction {
        let rva = (address - self.image.memory.base as u64) as u32;
        let after = self.entries.partition_point(|e| e.begin <= rva);
        let entry = after.checked_sub(1).map(|index| self.entries[index]);
        match entry {
            Some(entry) if rva < entry.end => {
                let begin = self.primary(entry).begin;
                GuestFunction {
                    rva: begin,
                    symbol: format!("sub_{begin:x}"),
                }
            }
            Some(entry) if rva - entry.end < LEAF_REACH => GuestFunction {
                rva: entry.end,
                symbol: format!("leaf_near_{:x}", entry.end),
            },
            _ => {
                let page = rva & !0xfff;
                GuestFunction {
                    rva: page,
                    symbol: format!("{}+{page:#x}", self.image.name),
                }
            }
        }
    }

    /// Follows chained unwind info from a split-off fragment to the function it belongs to.
    fn primary(&self, fragment: FunctionEntry) -> FunctionEntry {
        let mut entry = fragment;
        for _ in 0..MAX_CHAIN {
            match self.chained_parent(entry) {
                Ok(Some(parent)) if parent.is_valid(self.image.memory.size) => entry = parent,
                Ok(None) => return entry,
                Ok(Some(_)) | Err(_) => break,
            }
        }
        tracing::warn!(image = %self.image.name, rva = format_args!("{:#x}", fragment.begin), "guest unwind chain is broken; the fragment is shown as its own function");
        fragment
    }

    fn chained_parent(&self, entry: FunctionEntry) -> Result<Option<FunctionEntry>, String> {
        let memory = self.image.memory;
        let parent_at = if entry.unwind & 1 != 0 {
            entry.unwind & !1
        } else {
            let [version_flags, _, codes, _] = memory.read::<4>(entry.unwind)?;
            if (version_flags >> 3) & UNWIND_CHAINED == 0 {
                return Ok(None);
            }
            let codes = u32::from(codes).next_multiple_of(2) * 2;
            entry
                .unwind
                .checked_add(4 + codes)
                .ok_or("the unwind info overflows")?
        };
        memory
            .read(parent_at)
            .map(|bytes| Some(FunctionEntry::decode(&bytes)))
    }
}

fn read_entries(image: &GuestImage, range: Range<u32>) -> Result<Vec<FunctionEntry>, String> {
    let bytes = image.memory.read_vec(range)?;
    let (raw, _) = bytes.as_chunks::<ENTRY_BYTES>();
    let mut entries: Vec<_> = raw.iter().map(FunctionEntry::decode).collect();
    entries.retain(|entry| entry.begin != 0 || entry.end != 0);
    let present = entries.len();
    entries.retain(|entry| entry.is_valid(image.memory.size));
    entries.sort_unstable();
    if entries.len() < present {
        tracing::warn!(image = %image.name, dropped = present - entries.len(), present, "guest .pdata entries outside the image were ignored");
    }
    Ok(entries)
}

#[cfg(test)]
#[path = "guest_tests.rs"]
mod tests;
