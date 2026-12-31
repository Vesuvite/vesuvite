//! Function lookup in one ELF image: symbol tables first, unwind table second.

use std::cmp::Reverse;
use std::ops::Range;

use object::LittleEndian;
use object::elf::{
    FileHeader64, PF_X, PT_GNU_EH_FRAME, PT_LOAD, SHT_DYNSYM, SHT_SYMTAB, STB_LOCAL, STT_FUNC,
    STT_GNU_IFUNC, SectionType,
};
use object::read::ReadRef;
use object::read::elf::{FileHeader, ProgramHeader, SectionHeader, SectionTable, Sym};

use super::eh_frame::read_ranges;

type Header = FileHeader64<LittleEndian>;
const ENDIAN: LittleEndian = LittleEndian;
const PAGE: u64 = 4096;

/// Everything a lookup needs, in owned memory; offsets are relative to the lowest loaded address.
#[derive(Debug)]
pub(super) struct ElfImage {
    segments: Vec<Segment>,
    functions: Vec<Function>,
    names: Vec<u8>,
    unwind: Vec<Range<u32>>,
    /// Why some functions of this image will not have a name.
    pub gap: Option<String>,
}

#[derive(Debug)]
struct Segment {
    file: Range<u64>,
    offset: u32,
    executable: bool,
}

/// A named function; its name ends where the next function's name starts.
#[derive(Debug)]
struct Function {
    start: u32,
    end: u32,
    /// The highest `end` up to and including this entry, which bounds the search for an enclosing one.
    reach: u32,
    name_at: u32,
}

/// A function symbol as the file has it, with its name still in the string table.
struct Symbol<'data> {
    start: u32,
    end: u32,
    local: bool,
    name: &'data [u8],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct FoundFunction {
    /// Start of the function relative to the image base.
    pub offset: u64,
    /// `None` when only the unwind table knows the function.
    pub name: Option<String>,
}

impl ElfImage {
    /// Reads only the headers, symbol tables and unwind tables of `data`.
    pub(super) fn parse<'data, R: ReadRef<'data>>(data: R) -> Result<Self, String> {
        let text = |error: object::read::Error| error.to_string();
        let header = Header::parse(data).map_err(text)?;
        if header.endian().map_err(text)? != ENDIAN {
            return Err("the image is big-endian".into());
        }
        let programs = header.program_headers(ENDIAN, data).map_err(text)?;
        let loaded = || programs.iter().filter(|p| p.p_type(ENDIAN) == PT_LOAD);
        let base = loaded()
            .map(|p| p.p_vaddr(ENDIAN) & !(PAGE - 1))
            .min()
            .ok_or("the image has no loadable segment")?;
        let relative = |vaddr: u64| u32::try_from(vaddr.checked_sub(base)?).ok();
        let mut segments = Vec::new();
        for program in loaded() {
            let (start, size) = program.file_range(ENDIAN);
            let vaddr = program.p_vaddr(ENDIAN);
            relative(vaddr.saturating_add(size)).ok_or("the image spans more than 4 GiB")?;
            segments.push(Segment {
                file: start..start.checked_add(size).ok_or("a segment overflows")?,
                offset: (vaddr - base) as u32,
                executable: program.p_flags(ENDIAN).contains(PF_X),
            });
        }

        let unwind = programs
            .iter()
            .find(|p| p.p_type(ENDIAN) == PT_GNU_EH_FRAME)
            .ok_or_else(|| "it has no .eh_frame_hdr".to_owned())
            .and_then(|program| {
                let table = program.data(ENDIAN, data);
                let table = table.map_err(|()| ".eh_frame_hdr lies outside the file")?;
                read_ranges(table, program.p_vaddr(ENDIAN), |vaddr, len| {
                    let offset = relative(vaddr)?;
                    let segment = segments.iter().find(|s| s.contains(offset))?;
                    let start = segment.file.start + u64::from(offset - segment.offset);
                    let inside = start.checked_add(len)? <= segment.file.end;
                    inside.then(|| data.read_bytes_at(start, len).ok())?
                })
            });

        let sections = header.sections(ENDIAN, data).map_err(text)?;
        let code_end = |vaddr: u64| {
            let offset = relative(vaddr)?;
            let segment = segments
                .iter()
                .find(|s| s.executable && s.contains(offset))?;
            Some((offset, segment.offset + segment.len()))
        };
        let mut symbols = Vec::new();
        collect_functions(data, &sections, SHT_SYMTAB, code_end, &mut symbols)?;
        let stripped = symbols.is_empty();
        collect_functions(data, &sections, SHT_DYNSYM, code_end, &mut symbols)?;
        let (functions, names) = pack_functions(symbols)?;

        let unwind = unwind.map(|unwind| {
            let known = unwind.ranges.len();
            let ranges = unwind.ranges.into_iter();
            let ranges: Vec<Range<u32>> = ranges
                .filter_map(|range| Some(relative(range.start)?..relative(range.end)?))
                .collect();
            (unwind.undecoded + known - ranges.len(), ranges)
        });
        let gap = match &unwind {
            Err(error) if stripped => Some(format!("stripped, and {error}")),
            Err(error) => Some(format!("functions without a symbol are missing: {error}")),
            Ok((unusable @ 1.., _)) => Some(format!("{unusable} unwind entries are unusable")),
            Ok(_) => stripped.then(|| {
                "stripped: only exported functions have names, others show as sub_<offset>".into()
            }),
        };
        Ok(Self {
            segments,
            functions,
            names,
            unwind: unwind.map(|(_, ranges)| ranges).unwrap_or_default(),
            gap,
        })
    }

    /// Heap bytes this image keeps for as long as the sampler runs.
    pub(super) fn retained_bytes(&self) -> usize {
        self.segments.capacity() * size_of::<Segment>()
            + self.functions.capacity() * size_of::<Function>()
            + self.unwind.capacity() * size_of::<Range<u32>>()
            + self.names.capacity()
    }

    /// The offset from the image base of the byte that was mapped from `file_offset`.
    pub(super) fn offset_of(&self, file_offset: u64) -> Option<u64> {
        let find = |padding: u64| {
            self.segments.iter().find(|s| {
                let start = s.file.start - s.file.start % padding;
                let end = s.file.end.next_multiple_of(padding);
                s.executable && (start..end).contains(&file_offset)
            })
        };
        // Loading rounds segments out to pages, so an address may sit just outside the exact range.
        let segment = find(1).or_else(|| find(PAGE))?;
        (u64::from(segment.offset) + file_offset).checked_sub(segment.file.start)
    }

    /// The function that contains `offset`, which is relative to the image base.
    pub(super) fn function_at(&self, offset: u64) -> Option<FoundFunction> {
        let offset = u32::try_from(offset).ok()?;
        let after = self.functions.partition_point(|f| f.start <= offset);
        let enclosing = (0..after)
            .rev()
            .take_while(|&index| self.functions[index].reach > offset)
            .find(|&index| self.functions[index].end > offset);
        if let Some(index) = enclosing {
            return Some(self.found(self.functions[index].start, Some(index)));
        }
        let after = self.unwind.partition_point(|range| range.start <= offset);
        let range = &self.unwind[after.checked_sub(1)?];
        // An assembly symbol without a size still names the function that the unwind table bounds.
        let unsized_symbol = self
            .functions
            .binary_search_by_key(&range.start, |f| f.start)
            .ok();
        range
            .contains(&offset)
            .then(|| self.found(range.start, unsized_symbol))
    }

    fn found(&self, start: u32, function: Option<usize>) -> FoundFunction {
        let name = function.map(|index| {
            let end = self.functions.get(index + 1);
            let end = end.map_or(self.names.len(), |next| next.name_at as usize);
            demangle(&self.names[self.functions[index].name_at as usize..end])
        });
        FoundFunction {
            offset: start.into(),
            name,
        }
    }
}

impl Segment {
    fn len(&self) -> u32 {
        (self.file.end - self.file.start) as u32
    }

    fn contains(&self, offset: u32) -> bool {
        offset
            .checked_sub(self.offset)
            .is_some_and(|into| into < self.len())
    }
}

/// Appends the functions of one symbol table; `code_end` bounds an address by its code segment.
fn collect_functions<'data, R: ReadRef<'data>>(
    data: R,
    sections: &SectionTable<'data, Header, R>,
    table: SectionType,
    code_end: impl Fn(u64) -> Option<(u32, u32)>,
    found: &mut Vec<Symbol<'data>>,
) -> Result<(), String> {
    let text = |error: object::read::Error| error.to_string();
    let symbols = sections.symbols(ENDIAN, data, table).map_err(text)?;
    if symbols.is_empty() {
        return Ok(());
    }
    // One read of the whole string table, instead of one small read per name.
    let strings = sections
        .section(symbols.string_section())
        .and_then(|section| section.data(ENDIAN, data))
        .map_err(text)?;
    for symbol in symbols.iter() {
        let is_function = matches!(symbol.st_type(), STT_FUNC | STT_GNU_IFUNC);
        if !is_function || symbol.is_undefined(ENDIAN) {
            continue;
        }
        let Some((start, segment_end)) = code_end(symbol.st_value(ENDIAN)) else {
            continue;
        };
        let name = strings
            .get(symbol.st_name(ENDIAN) as usize..)
            .and_then(|rest| Some(&rest[..rest.iter().position(|&b| b == 0)?]))
            .ok_or("a symbol name lies outside its string table")?;
        if name.is_empty() {
            continue;
        }
        let size = u32::try_from(symbol.st_size(ENDIAN)).unwrap_or(u32::MAX);
        found.push(Symbol {
            start,
            end: start.saturating_add(size).min(segment_end),
            local: symbol.st_bind() == STB_LOCAL,
            name,
        });
    }
    Ok(())
}

/// Sorts by address and keeps one symbol per start: the longest, then a global one.
fn pack_functions(mut symbols: Vec<Symbol<'_>>) -> Result<(Vec<Function>, Vec<u8>), String> {
    symbols.sort_by_key(|s| (s.start, Reverse(s.end), s.local));
    symbols.dedup_by_key(|s| s.start);
    let mut names = Vec::with_capacity(symbols.iter().map(|s| s.name.len()).sum());
    let mut functions = Vec::with_capacity(symbols.len());
    let mut reach = 0;
    for symbol in symbols {
        reach = symbol.end.max(reach);
        functions.push(Function {
            start: symbol.start,
            end: symbol.end,
            reach,
            name_at: u32::try_from(names.len()).map_err(|_| "over 4 GiB of symbol names")?,
        });
        names.extend_from_slice(symbol.name);
    }
    Ok((functions, names))
}

/// The readable form of a Rust symbol without its hash; other names pass through unchanged.
pub(super) fn demangle(name: &[u8]) -> String {
    format!(
        "{:#}",
        rustc_demangle::demangle(&String::from_utf8_lossy(name))
    )
}

#[cfg(test)]
#[path = "symbols_tests.rs"]
mod tests;
