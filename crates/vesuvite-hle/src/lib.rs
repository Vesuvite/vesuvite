//! Our implementation of the Xbox system API surface.
//!
//! A title imports from three kinds of DLLs, and each gets its own policy:
//!
//! | kind | examples | handled by |
//! |------|----------|------------|
//! | Windows API sets the console shares with PC | `api-ms-win-core-synch-*`, `ws2_32.dll` | host pass-through, overridden here where console behaviour differs (paths, memory) |
//! | console-only system APIs | `xgameruntime.dll`, `xmem.dll`, `d3d12_xs.dll` | implemented here, in [`modules`] |
//! | anything else | | an unimplemented-import stub from the loader |
//!
//! Resolution order for every import: an implementation in [`modules`],
//! then the host if [`HostPolicy`] allows that DLL, then `Missing`.

/// Asserts a struct's size and field offsets against the Xbox console ABI.
#[cfg(test)]
macro_rules! assert_layout {
    ($t:ty, $size:expr, { $($field:ident: $offset:expr),* $(,)? }) => {{
        assert_eq!(::core::mem::size_of::<$t>(), $size, "size of {}", stringify!($t));
        $(
            assert_eq!(
                ::core::mem::offset_of!($t, $field),
                $offset,
                "{}.{}",
                stringify!($t),
                stringify!($field)
            );
        )*
    }};
}

pub mod firstperson;
mod host;
pub mod mousehook;
pub mod modules;
pub(crate) mod os;
mod registry;
pub mod rainrange;
pub mod runtime;
pub mod scene_save;
pub mod mapmouse;
pub mod settings;
pub mod vehicle;

pub use host::HostPolicy;
pub use registry::{HleExport, HleModule, registry};
pub use vesuvite_gpu::areas;
pub use vesuvite_gpu::bvh;
pub use vesuvite_gpu::cardmem;
pub use vesuvite_gpu::cardzones;
pub use vesuvite_gpu::dlss;
pub use vesuvite_gpu::dlssfg;
pub use vesuvite_gpu::ffx;
pub use vesuvite_gpu::fsr;
pub use vesuvite_gpu::sharpen;
pub use vesuvite_gpu::console;
pub use vesuvite_gpu::copyback;
pub use vesuvite_gpu::on_wine;
pub use vesuvite_gpu::reflex;
pub use modules::xmem::alias_pool_pages;
pub use vesuvite_gpu::title_wc_heap;
pub use vesuvite_gpu::wcdemand;
pub use vesuvite_gpu::descriptor::console_record;
pub use vesuvite_gpu::heapfeed;
pub use vesuvite_gpu::mips;
pub use vesuvite_gpu::slotfree;
#[cfg(feature = "diagnostics")]
pub use vesuvite_gpu::tableslots;
pub use vesuvite_gpu::rootsize;
pub use vesuvite_gpu::pager;
pub use vesuvite_gpu::pieces;
pub use vesuvite_gpu::listmem;
pub use vesuvite_gpu::address_map;
pub use vesuvite_gpu::streamed;
pub use vesuvite_gpu::tablefill;
pub use vesuvite_gpu::texevents;
pub use vesuvite_gpu::texprobe;
pub use vesuvite_gpu::slotguard;
pub use vesuvite_gpu::wcheap;

use vesuvite_loader::{ImportResolver, Provenance, Resolution};
use vesuvite_pe::ImportSymbol;

/// Resolves a title's imports against our runtime and the host.
#[derive(Debug, Default)]
pub struct HleResolver {
    pub host: HostPolicy,
}

impl HleResolver {
    pub fn new(host: HostPolicy) -> Self {
        HleResolver { host }
    }

    /// Where an import would come from, without binding anything.
    pub fn classify(&self, dll: &str, symbol: &ImportSymbol) -> Option<Provenance> {
        match self.resolve(dll, symbol) {
            Resolution::Found { provenance, .. } => Some(provenance),
            Resolution::Missing => None,
        }
    }
}

impl ImportResolver for HleResolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        // Ordinal imports look up `#n`.
        if let Some(address) = registry::lookup(dll, &symbol.to_string()) {
            return Resolution::Found {
                address,
                provenance: Provenance::Hle,
            };
        }
        match self.host.resolve(dll, symbol) {
            Some(address) => Resolution::Found {
                address,
                provenance: Provenance::Host,
            },
            None => Resolution::Missing,
        }
    }
}
