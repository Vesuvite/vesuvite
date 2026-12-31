//! Checked image geometry (headers, sections, relocation table) and the one base-relocation walker every loader path uses.

use crate::PeError;
use crate::image::SectionInfo;

/// `IMAGE_REL_BASED_*` types a PE32+ loader applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocKind {
    High,
    Low,
    HighLow,
    Dir64,
}

impl RelocKind {
    /// Bytes the relocation patches at its RVA.
    pub const fn width(self) -> u32 {
        match self {
            RelocKind::High | RelocKind::Low => 2,
            RelocKind::HighLow => 4,
            RelocKind::Dir64 => 8,
        }
    }

    fn from_raw(kind: u16) -> Option<Self> {
        match kind {
            1 => Some(RelocKind::High),
            2 => Some(RelocKind::Low),
            3 => Some(RelocKind::HighLow),
            10 => Some(RelocKind::Dir64),
            _ => None,
        }
    }
}

/// One base relocation, checked to patch bytes inside `SizeOfImage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BaseReloc {
    pub rva: u32,
    pub kind: RelocKind,
    /// Offset of the 2-byte entry from the start of the relocation directory.
    pub entry_offset: u32,
}

/// The base-relocation data directory and where its bytes are in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelocDir {
    pub rva: u32,
    pub size: u32,
    pub file_offset: u32,
}

/// Image geometry checked by [`ImageInfo::parse`](crate::ImageInfo::parse).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageLayout {
    pub size_of_image: u32,
    /// Never past the file, the image or the first section.
    pub size_of_headers: u32,
    pub reloc_dir: Option<RelocDir>,
}

/// Bytes of a section in memory: the virtual size, or the raw size when that is 0.
pub(crate) fn section_extent(sec: &SectionInfo) -> u32 {
    if sec.virtual_size > 0 {
        sec.virtual_size
    } else {
        sec.file_size
    }
}

/// Bytes of a section that come from the file (raw data past the virtual size is alignment padding).
pub(crate) fn section_backed(sec: &SectionInfo) -> u32 {
    sec.file_size.min(section_extent(sec))
}

fn malformed(msg: String) -> PeError {
    PeError::Malformed(msg)
}

/// Checks headers and sections against the file and `SizeOfImage`, and walks the relocation table once.
pub(crate) fn validate_image_layout(
    file: &[u8],
    size_of_image: u32,
    size_of_headers: u32,
    section_table_end: usize,
    sections: &[SectionInfo],
    reloc: Option<(u32, u32)>,
) -> Result<ImageLayout, PeError> {
    let file_len = file.len();
    if (size_of_headers as usize) < section_table_end {
        return Err(malformed(format!(
            "SizeOfHeaders {size_of_headers:#x} ends before the section table ({section_table_end:#x})"
        )));
    }
    if size_of_headers as usize > file_len {
        return Err(malformed(format!(
            "SizeOfHeaders {size_of_headers:#x} is past the end of the file ({file_len:#x})"
        )));
    }
    if size_of_headers > size_of_image {
        return Err(malformed(format!(
            "SizeOfHeaders {size_of_headers:#x} exceeds SizeOfImage {size_of_image:#x}"
        )));
    }
    if let Some(first) = sections.first()
        && size_of_headers > first.rva
    {
        return Err(malformed(format!(
            "SizeOfHeaders {size_of_headers:#x} overlaps section {} at {:#x}",
            first.name, first.rva
        )));
    }

    let mut prev: Option<(&SectionInfo, u32)> = None;
    for sec in sections {
        let extent = section_extent(sec);
        let end = sec
            .rva
            .checked_add(extent)
            .filter(|&end| end <= size_of_image)
            .ok_or_else(|| {
                malformed(format!(
                    "section {} ({:#x}+{extent:#x}) runs past SizeOfImage {size_of_image:#x}",
                    sec.name, sec.rva
                ))
            })?;
        if let Some((p, prev_end)) = prev
            && (sec.rva <= p.rva || prev_end > sec.rva)
        {
            return Err(malformed(format!(
                "section {} at {:#x} overlaps or precedes section {} ({:#x}..{prev_end:#x})",
                sec.name, sec.rva, p.name, p.rva
            )));
        }
        if sec.file_size > 0
            && (sec.file_offset as usize)
                .checked_add(sec.file_size as usize)
                .is_none_or(|raw_end| raw_end > file_len)
        {
            return Err(malformed(format!(
                "section {} raw data {:#x}+{:#x} is truncated (file is {file_len:#x} bytes)",
                sec.name, sec.file_offset, sec.file_size
            )));
        }
        prev = Some((sec, end));
    }
    check_raw_spans(size_of_headers, sections)?;

    let reloc_dir = match reloc {
        Some((rva, size)) if size > 0 => {
            let dir = locate_reloc_dir(file, sections, rva, size)?;
            walk_base_relocs(dir_bytes(file, &dir)?, size_of_image)?;
            Some(dir)
        }
        _ => None,
    };
    Ok(ImageLayout {
        size_of_image,
        size_of_headers,
        reloc_dir,
    })
}

/// Raw section data must start past the headers and no two sections may share file bytes.
fn check_raw_spans(size_of_headers: u32, sections: &[SectionInfo]) -> Result<(), PeError> {
    let mut spans: Vec<&SectionInfo> = sections.iter().filter(|s| s.file_size > 0).collect();
    spans.sort_unstable_by_key(|s| s.file_offset);
    if let Some(first) = spans.first()
        && first.file_offset < size_of_headers
    {
        return Err(malformed(format!(
            "section {} raw data at {:#x} overlaps the headers (SizeOfHeaders {size_of_headers:#x})",
            first.name, first.file_offset
        )));
    }
    for pair in spans.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if u64::from(a.file_offset) + u64::from(a.file_size) > u64::from(b.file_offset) {
            return Err(malformed(format!(
                "section {} raw data ({:#x}+{:#x}) overlaps section {} raw data at {:#x}",
                a.name, a.file_offset, a.file_size, b.name, b.file_offset
            )));
        }
    }
    Ok(())
}

fn locate_reloc_dir(
    file: &[u8],
    sections: &[SectionInfo],
    rva: u32,
    size: u32,
) -> Result<RelocDir, PeError> {
    let end = rva
        .checked_add(size)
        .ok_or_else(|| malformed(format!("relocation directory {rva:#x}+{size:#x} overflows")))?;
    let sec = sections
        .iter()
        .find(|s| {
            rva >= s.rva
                && s.rva
                    .checked_add(section_backed(s))
                    .is_some_and(|e| end <= e)
        })
        .ok_or_else(|| {
            malformed(format!(
                "relocation directory {rva:#x}+{size:#x} is not file-backed inside one section"
            ))
        })?;
    let file_offset = sec
        .file_offset
        .checked_add(rva - sec.rva)
        .filter(|&off| {
            (off as usize)
                .checked_add(size as usize)
                .is_some_and(|e| e <= file.len())
        })
        .ok_or_else(|| {
            malformed(format!(
                "relocation directory in section {} runs past the end of the file",
                sec.name
            ))
        })?;
    Ok(RelocDir {
        rva,
        size,
        file_offset,
    })
}

pub(crate) fn dir_bytes<'a>(file: &'a [u8], dir: &RelocDir) -> Result<&'a [u8], PeError> {
    let start = dir.file_offset as usize;
    start
        .checked_add(dir.size as usize)
        .and_then(|end| file.get(start..end))
        .ok_or_else(|| {
            malformed(format!(
                "relocation directory {:#x}+{:#x} is outside the file",
                dir.file_offset, dir.size
            ))
        })
}

fn read_u32(dir: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([dir[at], dir[at + 1], dir[at + 2], dir[at + 3]])
}

/// Every base relocation in `dir` (the raw `IMAGE_BASE_RELOCATION` blocks), each checked to stay inside `size_of_image`.
pub fn walk_base_relocs(dir: &[u8], size_of_image: u32) -> Result<Vec<BaseReloc>, PeError> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < dir.len() {
        let rest = &dir[pos..];
        if rest.len() < 8 {
            if rest.iter().all(|&b| b == 0) {
                break;
            }
            return Err(malformed(format!(
                "relocation directory has {} trailing non-zero bytes at {pos:#x}",
                rest.len()
            )));
        }
        let page_rva = read_u32(rest, 0);
        let block_size = read_u32(rest, 4) as usize;
        if block_size < 8 || !block_size.is_multiple_of(4) || block_size > rest.len() {
            return Err(malformed(format!(
                "relocation block at {pos:#x} has bad size {block_size:#x} ({} bytes left)",
                rest.len()
            )));
        }
        if !page_rva.is_multiple_of(0x1000) {
            return Err(malformed(format!(
                "relocation block at {pos:#x} names page {page_rva:#x}, which is not page-aligned"
            )));
        }
        if page_rva >= size_of_image {
            return Err(malformed(format!(
                "relocation block at {pos:#x} names page {page_rva:#x} past SizeOfImage {size_of_image:#x}"
            )));
        }
        for entry_pos in (pos + 8..pos + block_size).step_by(2) {
            let entry = u16::from_le_bytes([dir[entry_pos], dir[entry_pos + 1]]);
            let kind_raw = entry >> 12;
            if kind_raw == 0 {
                continue;
            }
            let off = u32::from(entry & 0x0fff);
            let Some(kind) = RelocKind::from_raw(kind_raw) else {
                return Err(PeError::Unsupported(format!(
                    "base relocation type {kind_raw} at {:#x}",
                    page_rva.wrapping_add(off)
                )));
            };
            let rva = page_rva
                .checked_add(off)
                .filter(|rva| {
                    rva.checked_add(kind.width())
                        .is_some_and(|end| end <= size_of_image)
                })
                .ok_or_else(|| {
                    malformed(format!(
                        "relocation at {:#x} writes past SizeOfImage",
                        page_rva.wrapping_add(off)
                    ))
                })?;
            out.push(BaseReloc {
                rva,
                kind,
                entry_offset: entry_pos as u32,
            });
        }
        pos += block_size;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ImageInfo;

    const SIZE_OF_IMAGE: u32 = 0x4000;
    const RELOC_RVA: u32 = 0x3000;
    const RELOC_RAW: u32 = 0x800;

    struct Sec {
        name: &'static [u8; 8],
        rva: u32,
        vsize: u32,
        raw: u32,
        raw_size: u32,
    }

    fn put(buf: &mut [u8], at: usize, v: &[u8]) {
        buf[at..at + v.len()].copy_from_slice(v);
    }

    fn block(page: u32, entries: &[u16]) -> Vec<u8> {
        let padded = entries.len().next_multiple_of(2);
        let mut b = page.to_le_bytes().to_vec();
        b.extend_from_slice(&((8 + 2 * padded) as u32).to_le_bytes());
        for e in entries {
            b.extend_from_slice(&e.to_le_bytes());
        }
        b.resize(8 + 2 * padded, 0);
        b
    }

    fn set_size_of_headers(buf: &mut [u8], size: u32) {
        put(buf, 0x98 + 0x3C, &size.to_le_bytes());
    }

    fn default_sections() -> Vec<Sec> {
        vec![
            Sec {
                name: b".text\0\0\0",
                rva: 0x1000,
                vsize: 0x200,
                raw: 0x400,
                raw_size: 0x200,
            },
            Sec {
                name: b".data\0\0\0",
                rva: 0x2000,
                vsize: 0x200,
                raw: 0x600,
                raw_size: 0x200,
            },
            Sec {
                name: b".reloc\0\0",
                rva: RELOC_RVA,
                vsize: 0x100,
                raw: RELOC_RAW,
                raw_size: 0x200,
            },
        ]
    }

    fn build(sections: &[Sec], relocs: &[u8], file_len: usize) -> Vec<u8> {
        let mut buf = vec![0u8; file_len];
        put(&mut buf, 0, b"MZ");
        put(&mut buf, 0x3C, &0x80u32.to_le_bytes());
        put(&mut buf, 0x80, b"PE\0\0");
        put(&mut buf, 0x84, &0x8664u16.to_le_bytes());
        put(&mut buf, 0x86, &(sections.len() as u16).to_le_bytes());
        put(&mut buf, 0x94, &0xF0u16.to_le_bytes());
        put(&mut buf, 0x96, &0x2022u16.to_le_bytes());
        let opt = 0x98;
        put(&mut buf, opt, &0x020Bu16.to_le_bytes());
        put(&mut buf, opt + 0x18, &0x1_8000_0000u64.to_le_bytes());
        put(&mut buf, opt + 0x20, &0x1000u32.to_le_bytes());
        put(&mut buf, opt + 0x24, &0x200u32.to_le_bytes());
        put(&mut buf, opt + 0x30, &6u16.to_le_bytes());
        put(&mut buf, opt + 0x38, &SIZE_OF_IMAGE.to_le_bytes());
        put(&mut buf, opt + 0x3C, &0x400u32.to_le_bytes());
        put(&mut buf, opt + 0x44, &3u16.to_le_bytes());
        put(&mut buf, opt + 0x46, &0x0160u16.to_le_bytes());
        put(&mut buf, opt + 0x6C, &16u32.to_le_bytes());
        if !relocs.is_empty() {
            put(&mut buf, opt + 0x70 + 5 * 8, &RELOC_RVA.to_le_bytes());
            put(
                &mut buf,
                opt + 0x70 + 5 * 8 + 4,
                &(relocs.len() as u32).to_le_bytes(),
            );
            put(&mut buf, RELOC_RAW as usize, relocs);
        }
        for (i, s) in sections.iter().enumerate() {
            let at = 0x188 + 40 * i;
            put(&mut buf, at, s.name);
            put(&mut buf, at + 8, &s.vsize.to_le_bytes());
            put(&mut buf, at + 12, &s.rva.to_le_bytes());
            put(&mut buf, at + 16, &s.raw_size.to_le_bytes());
            put(&mut buf, at + 20, &s.raw.to_le_bytes());
            put(&mut buf, at + 36, &0x4000_0040u32.to_le_bytes());
        }
        buf
    }

    fn parse_err(bytes: &[u8]) -> PeError {
        ImageInfo::parse(bytes).expect_err("image must be rejected")
    }

    fn assert_malformed(err: PeError, needle: &str) {
        match err {
            PeError::Malformed(msg) => assert!(msg.contains(needle), "unexpected message: {msg}"),
            other => panic!("expected Malformed, got {other:?}"),
        }
    }

    #[test]
    fn truncated_section_raw_data_is_malformed() {
        let mut sections = default_sections();
        sections.truncate(2);
        let bytes = build(&sections, &[], 0x700);
        assert_malformed(parse_err(&bytes), "section .data raw data");
    }

    #[test]
    fn overlapping_sections_are_malformed() {
        let mut sections = default_sections();
        sections[1].rva = 0x1100;
        let bytes = build(&sections, &block(0x1000, &[0xA000]), 0xA00);
        assert_malformed(parse_err(&bytes), "overlaps or precedes section .text");
    }

    #[test]
    fn size_of_headers_before_section_table_is_malformed() {
        let mut bytes = build(&default_sections(), &[], 0xA00);
        set_size_of_headers(&mut bytes, 0x1C0);
        assert_malformed(
            parse_err(&bytes),
            "SizeOfHeaders 0x1c0 ends before the section table (0x200)",
        );
        set_size_of_headers(&mut bytes, 0x200);
        ImageInfo::parse(&bytes).expect("headers ending with the section table parse");
    }

    #[test]
    fn section_raw_data_overlapping_headers_is_malformed() {
        let mut sections = default_sections();
        sections[0].raw = 0x200;
        let bytes = build(&sections, &[], 0xA00);
        assert_malformed(
            parse_err(&bytes),
            "section .text raw data at 0x200 overlaps the headers",
        );
    }

    #[test]
    fn overlapping_raw_section_spans_are_malformed() {
        let mut sections = default_sections();
        sections[1].raw = 0x500;
        let bytes = build(&sections, &[], 0xA00);
        assert_malformed(
            parse_err(&bytes),
            "section .text raw data (0x400+0x200) overlaps section .data raw data at 0x500",
        );
        sections[1].raw = 0x800;
        sections[2].raw = 0x600;
        let bytes = build(&sections, &[], 0xA00);
        ImageInfo::parse(&bytes).expect("raw spans out of section order but disjoint parse");
    }

    #[test]
    fn unaligned_reloc_page_rva_or_block_size_is_malformed() {
        let unaligned_page = block(0x1004, &[0xA010, 0]);
        assert_malformed(
            walk_base_relocs(&unaligned_page, SIZE_OF_IMAGE).unwrap_err(),
            "page 0x1004, which is not page-aligned",
        );
        let bytes = build(&default_sections(), &unaligned_page, 0xA00);
        assert_malformed(parse_err(&bytes), "not page-aligned");

        let mut two_byte_tail = 0x1000u32.to_le_bytes().to_vec();
        two_byte_tail.extend_from_slice(&10u32.to_le_bytes());
        two_byte_tail.extend_from_slice(&0xA010u16.to_le_bytes());
        two_byte_tail.extend(block(0x2000, &[0xA008, 0]));
        assert_malformed(
            walk_base_relocs(&two_byte_tail, SIZE_OF_IMAGE).unwrap_err(),
            "bad size 0xa",
        );
        let bytes = build(&default_sections(), &two_byte_tail, 0xA00);
        assert_malformed(parse_err(&bytes), "bad size 0xa");
    }

    #[test]
    fn block_size_below_8_is_malformed() {
        let mut relocs = 0x1000u32.to_le_bytes().to_vec();
        relocs.extend_from_slice(&4u32.to_le_bytes());
        let bytes = build(&default_sections(), &relocs, 0xA00);
        assert_malformed(parse_err(&bytes), "bad size 0x4");
    }

    #[test]
    fn odd_block_size_is_malformed() {
        let mut relocs = block(0x1000, &[0xA000, 0]);
        relocs[4] = 11;
        assert_malformed(
            walk_base_relocs(&relocs, SIZE_OF_IMAGE).unwrap_err(),
            "bad size 0xb",
        );
        let bytes = build(&default_sections(), &relocs, 0xA00);
        assert_malformed(parse_err(&bytes), "bad size 0xb");
    }

    #[test]
    fn block_past_directory_is_malformed() {
        let mut relocs = block(0x1000, &[0xA000, 0xA008]);
        relocs[4] = 16;
        let err = walk_base_relocs(&relocs, SIZE_OF_IMAGE).unwrap_err();
        assert_malformed(err, "bad size 0x10 (12 bytes left)");
    }

    #[test]
    fn relocation_past_size_of_image_is_malformed() {
        let relocs = block(0x3000, &[0xAFFC]);
        let err = walk_base_relocs(&relocs, SIZE_OF_IMAGE).unwrap_err();
        assert_malformed(err, "relocation at 0x3ffc writes past SizeOfImage");
        let bytes = build(&default_sections(), &relocs, 0xA00);
        assert_malformed(parse_err(&bytes), "writes past SizeOfImage");
        assert_malformed(
            walk_base_relocs(&block(SIZE_OF_IMAGE, &[0]), SIZE_OF_IMAGE).unwrap_err(),
            "past SizeOfImage",
        );
    }

    #[test]
    fn unknown_reloc_type_is_unsupported() {
        let relocs = block(0x1000, &[0x5010]);
        match walk_base_relocs(&relocs, SIZE_OF_IMAGE) {
            Err(PeError::Unsupported(msg)) => assert!(msg.contains("type 5"), "{msg}"),
            other => panic!("expected Unsupported, got {other:?}"),
        }
        let bytes = build(&default_sections(), &relocs, 0xA00);
        assert!(matches!(parse_err(&bytes), PeError::Unsupported(_)));
    }

    #[test]
    fn zero_padding_tail_is_accepted() {
        let mut relocs = block(0x1000, &[0xA010]);
        relocs.extend_from_slice(&[0; 6]);
        let walked = walk_base_relocs(&relocs, SIZE_OF_IMAGE).expect("padding is fine");
        assert_eq!(walked.len(), 1);
        let bytes = build(&default_sections(), &relocs, 0xA00);
        ImageInfo::parse(&bytes).expect("padded directory parses");
    }

    #[test]
    fn nonzero_trailing_bytes_are_malformed() {
        let mut relocs = block(0x1000, &[0xA010]);
        relocs.extend_from_slice(&[0, 0, 1, 0]);
        assert_malformed(
            walk_base_relocs(&relocs, SIZE_OF_IMAGE).unwrap_err(),
            "4 trailing non-zero bytes",
        );
        let mut zero_block = block(0x1000, &[0xA010]);
        zero_block.extend_from_slice(&[0; 8]);
        assert_malformed(
            walk_base_relocs(&zero_block, SIZE_OF_IMAGE).unwrap_err(),
            "bad size 0x0",
        );
    }

    #[test]
    fn valid_dir64_and_highlow_roundtrip() {
        let mut relocs = block(0x1000, &[0xA010, 0x3020, 0x0000, 0x1030]);
        relocs.extend(block(0x2000, &[0x2008, 0xA1F8]));
        let bytes = build(&default_sections(), &relocs, 0xA00);
        let info = ImageInfo::parse(&bytes).expect("valid image parses");
        assert!(info.has_relocations);
        assert_eq!(
            info.layout,
            ImageLayout {
                size_of_image: SIZE_OF_IMAGE,
                size_of_headers: 0x400,
                reloc_dir: Some(RelocDir {
                    rva: RELOC_RVA,
                    size: relocs.len() as u32,
                    file_offset: RELOC_RAW,
                }),
            }
        );
        let walked = info.base_relocations(&bytes).expect("walk");
        let expect = [
            (0x1010, RelocKind::Dir64, 8),
            (0x1020, RelocKind::HighLow, 10),
            (0x1030, RelocKind::High, 14),
            (0x2008, RelocKind::Low, 24),
            (0x21F8, RelocKind::Dir64, 26),
        ];
        let got: Vec<_> = walked
            .iter()
            .map(|r| (r.rva, r.kind, r.entry_offset))
            .collect();
        assert_eq!(got, expect);
        for r in &walked {
            let at = (RELOC_RAW + r.entry_offset) as usize;
            let entry = u16::from_le_bytes([bytes[at], bytes[at + 1]]);
            assert_eq!(u32::from(entry & 0xfff), r.rva & 0xfff);
        }
    }
}
