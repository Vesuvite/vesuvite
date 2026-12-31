//! Kernel function names from `/proc/kallsyms`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::sync::Arc;

use super::symbols::demangle;

pub(super) const KERNEL: &str = "[kernel]";
/// Addresses at or above this one belong to the kernel half.
pub(super) const KERNEL_HALF: u64 = 1 << 63;
/// kallsyms has no sizes, so a symbol farther away than this is not taken for the function.
const MAX_FUNCTION_BYTES: u64 = 1 << 20;

pub(super) struct KernelSymbols {
    symbols: Vec<KernelSymbol>,
    names: Vec<u8>,
    modules: Vec<KernelModule>,
}

struct KernelSymbol {
    address: u64,
    name_at: u32,
    name_len: u16,
    module: u16,
}

struct KernelModule {
    name: Arc<str>,
    /// The lowest text symbol; offsets are relative to it, so no KASLR address is exposed.
    base: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct KernelFunction {
    pub module: Arc<str>,
    pub symbol: String,
    pub offset: u64,
}

impl KernelSymbols {
    pub(super) fn load() -> io::Result<Self> {
        Self::parse(BufReader::new(File::open("/proc/kallsyms")?))
    }

    fn parse(mut lines: impl BufRead) -> io::Result<Self> {
        let malformed = || io::Error::new(io::ErrorKind::InvalidData, "malformed kallsyms line");
        let mut modules = vec![KernelModule {
            name: KERNEL.into(),
            base: u64::MAX,
        }];
        let mut module_ids: HashMap<String, u16> = HashMap::new();
        let (mut symbols, mut names) = (Vec::new(), Vec::new());
        let mut line = String::new();
        while lines.read_line(&mut line)? > 0 {
            let mut fields = line.split_ascii_whitespace();
            let (Some(address), Some(kind), Some(name)) =
                (fields.next(), fields.next(), fields.next())
            else {
                return Err(malformed());
            };
            let address = u64::from_str_radix(address, 16).map_err(|_| malformed())?;
            if matches!(kind, "t" | "T" | "w" | "W") && address >= KERNEL_HALF {
                let module = match fields.next() {
                    None => 0,
                    Some(module) => match module_ids.get(module) {
                        Some(&id) => id,
                        None => {
                            let id = u16::try_from(modules.len()).map_err(io::Error::other)?;
                            module_ids.insert(module.to_owned(), id);
                            modules.push(KernelModule {
                                name: module.into(),
                                base: u64::MAX,
                            });
                            id
                        }
                    },
                };
                let base = &mut modules[usize::from(module)].base;
                *base = address.min(*base);
                symbols.push(KernelSymbol {
                    address,
                    name_at: u32::try_from(names.len()).map_err(io::Error::other)?,
                    name_len: u16::try_from(name.len()).map_err(io::Error::other)?,
                    module,
                });
                names.extend_from_slice(name.as_bytes());
            }
            line.clear();
        }
        if symbols.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "every address is hidden; set `kernel.kptr_restrict=0`",
            ));
        }
        symbols.sort_by_key(|symbol| symbol.address);
        symbols.dedup_by_key(|symbol| symbol.address);
        Ok(Self {
            symbols,
            names,
            modules,
        })
    }

    pub(super) fn function_at(&self, address: u64) -> Option<KernelFunction> {
        let after = self.symbols.partition_point(|s| s.address <= address);
        let symbol = &self.symbols[after.checked_sub(1)?];
        if address - symbol.address >= MAX_FUNCTION_BYTES {
            return None;
        }
        let module = &self.modules[usize::from(symbol.module)];
        let name_at = symbol.name_at as usize;
        let name = &self.names[name_at..name_at + usize::from(symbol.name_len)];
        Some(KernelFunction {
            module: module.name.clone(),
            symbol: demangle(name),
            offset: symbol.address - module.base,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modules_and_offsets_come_from_the_nearest_text_symbol() {
        let text = "ffffffff81000000 T _text\n\
                    ffffffff81000400 t do_idle\n\
                    ffffffff81000480 D jiffies\n\
                    ffffffffc0002000 t nv_ioctl\t[nvidia]\n\
                    ffffffffc0001000 t nv_open\t[nvidia]\n";
        let kernel = KernelSymbols::parse(text.as_bytes()).unwrap();
        let find = |address| {
            let found = kernel.function_at(address)?;
            Some((found.module.to_string(), found.symbol, found.offset))
        };
        assert_eq!(
            find(0xffffffff81000490),
            Some((KERNEL.into(), "do_idle".into(), 0x400))
        );
        assert_eq!(
            find(0xffffffffc0002abc),
            Some(("[nvidia]".into(), "nv_ioctl".into(), 0x1000))
        );
        assert_eq!(find(0xffffffff80ffffff), None);
        assert_eq!(find(0xffffffffc0200000), None);
    }

    #[test]
    fn hidden_addresses_are_an_error() {
        let hidden = "0000000000000000 T _text\n0000000000000000 t do_idle\n";
        let error = KernelSymbols::parse(hidden.as_bytes()).err().unwrap();
        assert!(error.to_string().contains("kptr_restrict"));
    }
}
