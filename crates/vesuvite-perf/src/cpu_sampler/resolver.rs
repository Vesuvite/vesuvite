//! Turns sampled addresses into functions, remembering every address it has named.

use std::collections::HashMap;
use std::sync::Arc;

use super::guest::{self, GuestFunctions};
use super::kernel::{KERNEL, KERNEL_HALF, KernelSymbols};
use super::modules::{AddressSpace, Mapping, Modules, loader_counts};

const PAGE_MASK: u64 = !0xfff;
const ANONYMOUS: &str = "[anon]";
const UNMAPPED: &str = "[unmapped]";
/// A cache bound far above the hot code of one capture; passing it only costs lookups.
const MAX_CACHED_ADDRESSES: usize = 1 << 20;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct Function {
    pub module: Arc<str>,
    pub symbol: String,
    /// Relative to the module's base; absolute for `[anon]` and `[unmapped]`, which have none.
    pub offset: u64,
}

#[derive(Default)]
pub(super) struct Resolver {
    guests: Vec<GuestFunctions>,
    guest_generation: u64,
    space: AddressSpace,
    space_is_fresh: bool,
    loader_counts: (u64, u64),
    modules: Modules,
    kernel: Option<Option<KernelSymbols>>,
    functions: Vec<Arc<Function>>,
    ids: HashMap<Arc<Function>, u32>,
    by_address: HashMap<u64, u32>,
}

impl Resolver {
    /// Drops cached names that image registration or `dlclose` may have made stale.
    pub(super) fn begin_window(&mut self) {
        self.space_is_fresh = false;
        let loader_counts = loader_counts();
        if loader_counts != self.loader_counts {
            self.loader_counts = loader_counts;
            self.space = AddressSpace::default();
            self.by_address.clear();
        }
        if let Some((generation, images)) = guest::changed_since(self.guest_generation) {
            self.guest_generation = generation;
            self.guests = images.into_iter().map(GuestFunctions::load).collect();
            self.space = AddressSpace::default();
            self.by_address.clear();
        }
        if self.by_address.len() > MAX_CACHED_ADDRESSES {
            self.by_address.clear();
        }
    }

    /// The id of the function that contains `address`; equal functions share one id.
    pub(super) fn id_of(&mut self, address: u64) -> u32 {
        if let Some(&id) = self.by_address.get(&address) {
            return id;
        }
        let function = self.resolve(address);
        let cacheable = &*function.module != UNMAPPED;
        let id = match self.ids.get(&function) {
            Some(&id) => id,
            None => {
                let id = self.functions.len() as u32;
                let function = Arc::new(function);
                self.functions.push(function.clone());
                self.ids.insert(function, id);
                id
            }
        };
        if cacheable {
            self.by_address.insert(address, id);
        }
        id
    }

    pub(super) fn function(&self, id: u32) -> &Function {
        &self.functions[id as usize]
    }

    fn resolve(&mut self, address: u64) -> Function {
        if address >= KERNEL_HALF {
            return self.resolve_kernel(address);
        }
        if let Some(guest) = self.guests.iter().find(|guest| guest.contains(address)) {
            let found = guest.function_at(address);
            return Function {
                module: guest.image.name.clone(),
                symbol: found.symbol,
                offset: found.rva.into(),
            };
        }
        if self.space.find(address).is_none() && !self.space_is_fresh {
            self.space_is_fresh = true;
            match AddressSpace::read() {
                Ok(space) => self.space = space,
                Err(error) => {
                    tracing::warn!(%error, "cpu sampler cannot read /proc/self/maps; new modules have no names");
                }
            }
        }
        match self.space.find(address) {
            Some(mapping) if mapping.is_image() => {
                resolve_module(&mut self.modules, mapping, address)
            }
            Some(mapping) if mapping.path.is_empty() => by_page(ANONYMOUS.into(), address),
            Some(mapping) => by_page(mapping.path.clone(), address),
            None => by_page(UNMAPPED.into(), address),
        }
    }

    fn resolve_kernel(&mut self, address: u64) -> Function {
        let kernel = self.kernel.get_or_insert_with(|| {
            KernelSymbols::load()
                .inspect_err(|error| {
                    tracing::warn!(%error, "cpu sampler cannot read /proc/kallsyms; kernel time is one [kernel] row");
                })
                .ok()
        });
        match kernel.as_ref().and_then(|k| k.function_at(address)) {
            Some(found) => Function {
                module: found.module,
                symbol: found.symbol,
                offset: found.offset,
            },
            None => Function {
                module: KERNEL.into(),
                symbol: KERNEL.into(),
                offset: 0,
            },
        }
    }
}

fn resolve_module(modules: &mut Modules, mapping: &Mapping, address: u64) -> Function {
    let module = modules.of(mapping);
    let file_offset = mapping.file_offset_of(address);
    let Some((image, offset)) = module
        .image
        .as_ref()
        .and_then(|image| Some((image, image.offset_of(file_offset)?)))
    else {
        return by_page(module.name.clone(), file_offset);
    };
    match image.function_at(offset) {
        Some(found) => Function {
            module: module.name.clone(),
            symbol: found
                .name
                .unwrap_or_else(|| format!("sub_{:x}", found.offset)),
            offset: found.offset,
        },
        None => by_page(module.name.clone(), offset),
    }
}

fn by_page(module: Arc<str>, offset: u64) -> Function {
    let offset = offset & PAGE_MASK;
    Function {
        symbol: format!("{module}+{offset:#x}"),
        module,
        offset,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[inline(never)]
    fn a_function_of_this_binary() -> usize {
        std::hint::black_box(a_function_of_this_binary as fn() -> usize as usize)
    }

    #[test]
    fn addresses_of_one_function_share_an_id() {
        let mut resolver = Resolver::default();
        resolver.begin_window();
        let start = a_function_of_this_binary() as u64;
        let id = resolver.id_of(start);
        assert_eq!(resolver.id_of(start + 1), id);
        let function = resolver.function(id);
        assert_eq!(
            function.symbol,
            "vesuvite_perf::cpu_sampler::resolver::tests::a_function_of_this_binary"
        );
        assert!(function.module.starts_with("vesuvite_perf"));
    }

    #[test]
    fn unmapped_addresses_are_labelled_and_not_remembered() {
        let mut resolver = Resolver::default();
        resolver.begin_window();
        let id = resolver.id_of(0x10);
        assert_eq!(resolver.function(id).symbol, "[unmapped]+0x0");
        assert!(resolver.by_address.is_empty());
    }
}
