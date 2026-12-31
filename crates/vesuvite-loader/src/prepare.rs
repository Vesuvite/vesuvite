//! Turns a title's image into something the Windows loader maps but does
//! not run. Pure byte manipulation, so it is testable on any host.

use vesuvite_pe::layout::{self, dir, dll_flags, file_flags};
use vesuvite_pe::{ImageInfo, PeError, RelocKind};

#[derive(Debug, thiserror::Error)]
pub enum PrepareError {
    #[error(transparent)]
    Pe(#[from] PeError),
    #[error("cannot patch image: {0}")]
    Patch(&'static str),
}

/// A patched copy of an image plus everything we need from the original.
#[derive(Debug, Clone)]
pub struct PreparedImage {
    /// Parsed from the *original* bytes: imports, TLS callbacks and entry
    /// point as the title expects them.
    pub info: ImageInfo,
    /// The patched bytes to hand to the Windows loader.
    pub bytes: Vec<u8>,
    /// BLAKE3 of the original bytes: identifies the exact build.
    pub original_hash: blake3::Hash,
}

impl PreparedImage {
    /// File name for the patched copy, unique per original build.
    pub fn file_name(&self) -> String {
        format!("vesuvite-image-{}.dll", &self.original_hash.to_hex()[..16])
    }
}

/// Produces the patched copy. The changes are:
///
/// * `IMAGE_FILE_DLL` set, entry point cleared: the OS maps it like a DLL
///   and calls nothing;
/// * import directory points to its empty terminator and the bound-import
///   directory is cleared: we bind the original slots using `info.imports`;
/// * TLS callback pointer cleared: the OS still allocates static TLS for
///   the image, but callbacks only run when we call them (after binding);
///   its base relocation is made a no-op so the 0 survives a rebase;
/// * `FORCE_INTEGRITY` cleared, checksum zeroed: the copy is unsigned.
pub fn prepare(original: &[u8]) -> Result<PreparedImage, PrepareError> {
    let info = ImageInfo::parse(original)?;
    let mut bytes = original.to_vec();

    let fh = layout::file_header_offset(&bytes).ok_or(PrepareError::Patch("no file header"))?;
    let opt =
        layout::optional_header_offset(&bytes).ok_or(PrepareError::Patch("no optional header"))?;

    let characteristics = info.characteristics | file_flags::DLL;
    write_u16(
        &mut bytes,
        fh + layout::FILE_HEADER_CHARACTERISTICS,
        characteristics,
    )?;
    write_u32(&mut bytes, opt + layout::OPT_ADDRESS_OF_ENTRY_POINT, 0)?;
    write_u32(&mut bytes, opt + layout::OPT_CHECKSUM, 0)?;
    let dll_characteristics = info.dll_characteristics & !dll_flags::FORCE_INTEGRITY;
    write_u16(
        &mut bytes,
        opt + layout::OPT_DLL_CHARACTERISTICS,
        dll_characteristics,
    )?;

    // Windows 10 assigns static TLS to the prepared DLL when its empty
    // import table is present. The parser has already walked one descriptor
    // per module up to the null terminator, regardless of the recorded Size.
    if let Some(at) = layout::data_directory_offset(&bytes, dir::IMPORT) {
        let rva = layout::read_u32(&bytes, at).ok_or(PrepareError::Patch("no import RVA"))?;
        if rva != 0 {
            let terminator = u32::try_from(info.imports.len())
                .ok()
                .and_then(|count| count.checked_mul(IMPORT_DESCRIPTOR_SIZE))
                .and_then(|offset| rva.checked_add(offset))
                .ok_or(PrepareError::Patch("import terminator RVA overflow"))?;
            write_u32(&mut bytes, at, terminator)?;
            write_u32(&mut bytes, at + 4, IMPORT_DESCRIPTOR_SIZE)?;
        }
    }
    if let Some(at) = layout::data_directory_offset(&bytes, dir::BOUND_IMPORT) {
        write(&mut bytes, at, &[0; layout::DATA_DIRECTORY_SIZE])?;
    }

    if let Some(tls) = &info.tls
        && tls.callbacks_va != 0
    {
        let at = info
            .rva_to_file_offset(tls.directory_rva)
            .ok_or(PrepareError::Patch("TLS directory is not file-backed"))?;
        write_u64(
            &mut bytes,
            at as usize + layout::TLS64_ADDRESS_OF_CALLBACKS,
            0,
        )?;
        // The field's base relocation would turn the 0 into `delta` whenever
        // the loader maps the copy away from its preferred base (Wine always
        // does for DYNAMIC_BASE images), and the loader then reads callbacks
        // from there. Make that entry a no-op.
        let field_rva = tls
            .directory_rva
            .checked_add(layout::TLS64_ADDRESS_OF_CALLBACKS as u32)
            .ok_or(PrepareError::Patch("TLS callback field RVA overflow"))?;
        for (entry, target) in dir64_relocations(&bytes, &info)? {
            if target == field_rva {
                write_u16(&mut bytes, entry, 0)?; // IMAGE_REL_BASED_ABSOLUTE
            }
        }
    }

    Ok(PreparedImage {
        info,
        bytes,
        original_hash: blake3::hash(original),
    })
}

/// Size of an IMAGE_IMPORT_DESCRIPTOR in the PE file.
const IMPORT_DESCRIPTOR_SIZE: u32 = 20;

/// Every `IMAGE_REL_BASED_DIR64` base relocation: (file offset of its entry, RVA it patches).
fn dir64_relocations(bytes: &[u8], info: &ImageInfo) -> Result<Vec<(usize, u32)>, PeError> {
    let Some(dir) = info.layout.reloc_dir else {
        return Ok(Vec::new());
    };
    Ok(info
        .base_relocations(bytes)?
        .into_iter()
        .filter(|r| r.kind == RelocKind::Dir64)
        .map(|r| (dir.file_offset as usize + r.entry_offset as usize, r.rva))
        .collect())
}

fn write_u16(bytes: &mut [u8], at: usize, v: u16) -> Result<(), PrepareError> {
    write(bytes, at, &v.to_le_bytes())
}
fn write_u32(bytes: &mut [u8], at: usize, v: u32) -> Result<(), PrepareError> {
    write(bytes, at, &v.to_le_bytes())
}
fn write_u64(bytes: &mut [u8], at: usize, v: u64) -> Result<(), PrepareError> {
    write(bytes, at, &v.to_le_bytes())
}
fn write(bytes: &mut [u8], at: usize, v: &[u8]) -> Result<(), PrepareError> {
    bytes
        .get_mut(at..at + v.len())
        .ok_or(PrepareError::Patch("header field outside of file"))?
        .copy_from_slice(v);
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) const IMAGE_BASE: u64 = 0x1_8000_0000;
    pub(crate) const SIZE_OF_IMAGE: u32 = 0x4000;
    pub(crate) const TEXT_RAW: usize = 0x400;
    pub(crate) const DATA_RAW: usize = 0x600;
    pub(crate) const RELOC_RAW: usize = 0x800;
    pub(crate) const FILE_LEN: usize = 0xA00;
    const TLS_DIR_RVA: u32 = 0x2000;
    pub(crate) const TLS_CALLBACKS_RVA: u32 = 0x2100;

    fn put(buf: &mut [u8], at: usize, v: &[u8]) {
        buf[at..at + v.len()].copy_from_slice(v);
    }

    /// One `IMAGE_BASE_RELOCATION` block for `page` with `entries`, zero-padded to a DWORD size as linkers emit it.
    pub(crate) fn reloc_block(page: u32, entries: &[u16]) -> Vec<u8> {
        let padded = entries.len().next_multiple_of(2);
        let mut b = page.to_le_bytes().to_vec();
        b.extend_from_slice(&((8 + 2 * padded) as u32).to_le_bytes());
        for e in entries {
            b.extend_from_slice(&e.to_le_bytes());
        }
        b.resize(8 + 2 * padded, 0);
        b
    }

    /// A PE32+ DLL: `.text` at 0x1000, `.data` at 0x2000 (callback array, TLS directory if `tls`), `.reloc` at 0x3000.
    pub(crate) fn synthetic_pe(relocs: &[u8], tls: bool) -> Vec<u8> {
        let mut buf = vec![0u8; FILE_LEN];
        put(&mut buf, 0, b"MZ");
        put(&mut buf, 0x3C, &0x80u32.to_le_bytes());
        put(&mut buf, 0x80, b"PE\0\0");
        put(&mut buf, 0x84, &0x8664u16.to_le_bytes());
        put(&mut buf, 0x86, &3u16.to_le_bytes());
        put(&mut buf, 0x94, &0xF0u16.to_le_bytes());
        put(&mut buf, 0x96, &0x2022u16.to_le_bytes());
        let opt = 0x98;
        put(&mut buf, opt, &0x020Bu16.to_le_bytes());
        put(&mut buf, opt + 0x10, &0x1000u32.to_le_bytes());
        put(&mut buf, opt + 0x18, &IMAGE_BASE.to_le_bytes());
        put(&mut buf, opt + 0x20, &0x1000u32.to_le_bytes());
        put(&mut buf, opt + 0x24, &0x200u32.to_le_bytes());
        put(&mut buf, opt + 0x30, &6u16.to_le_bytes());
        put(&mut buf, opt + 0x38, &SIZE_OF_IMAGE.to_le_bytes());
        put(&mut buf, opt + 0x3C, &0x400u32.to_le_bytes());
        put(&mut buf, opt + 0x44, &3u16.to_le_bytes());
        put(&mut buf, opt + 0x46, &0x0160u16.to_le_bytes());
        put(&mut buf, opt + 0x6C, &16u32.to_le_bytes());
        let dir = |i: usize| opt + layout::OPT_DATA_DIRECTORY + i * layout::DATA_DIRECTORY_SIZE;
        if tls {
            put(&mut buf, dir(9), &TLS_DIR_RVA.to_le_bytes());
            put(&mut buf, dir(9) + 4, &40u32.to_le_bytes());
        }
        if !relocs.is_empty() {
            put(&mut buf, dir(dir::BASERELOC), &0x3000u32.to_le_bytes());
            put(
                &mut buf,
                dir(dir::BASERELOC) + 4,
                &(relocs.len() as u32).to_le_bytes(),
            );
            put(&mut buf, RELOC_RAW, relocs);
        }
        let sections: [(&[u8; 8], u32, usize, u32); 3] = [
            (b".text\0\0\0", 0x1000, TEXT_RAW, 0x6000_0020),
            (b".data\0\0\0", 0x2000, DATA_RAW, 0xC000_0040),
            (b".reloc\0\0", 0x3000, RELOC_RAW, 0x4200_0040),
        ];
        for (i, (name, rva, raw, chars)) in sections.into_iter().enumerate() {
            let at = 0x188 + 40 * i;
            put(&mut buf, at, name);
            put(&mut buf, at + 8, &0x200u32.to_le_bytes());
            put(&mut buf, at + 12, &rva.to_le_bytes());
            put(&mut buf, at + 16, &0x200u32.to_le_bytes());
            put(&mut buf, at + 20, &(raw as u32).to_le_bytes());
            put(&mut buf, at + 36, &chars.to_le_bytes());
        }
        put(&mut buf, TEXT_RAW, &[0xB8, 1, 0, 0, 0, 0xC3]);
        let tls_at = DATA_RAW + (TLS_DIR_RVA - 0x2000) as usize;
        let callbacks_va = IMAGE_BASE + u64::from(TLS_CALLBACKS_RVA);
        put(
            &mut buf,
            tls_at + layout::TLS64_ADDRESS_OF_CALLBACKS,
            &callbacks_va.to_le_bytes(),
        );
        let callbacks_at = DATA_RAW + (TLS_CALLBACKS_RVA - 0x2000) as usize;
        put(&mut buf, callbacks_at, &(IMAGE_BASE + 0x1000).to_le_bytes());
        buf
    }

    fn tls_relocs() -> Vec<u8> {
        reloc_block(0x2000, &[0xA018, 0xA100, 0x0000])
    }

    #[test]
    fn tls_callback_reloc_is_neutralized_via_validated_walk() {
        let original = synthetic_pe(&tls_relocs(), true);
        let prepared = prepare(&original).expect("prepare");
        let tls = prepared.info.tls.as_ref().expect("TLS directory");
        assert_eq!(tls.callback_rvas, [0x1000]);
        let field = DATA_RAW + layout::TLS64_ADDRESS_OF_CALLBACKS;
        assert_eq!(layout::read_u64(&prepared.bytes, field), Some(0));
        assert_eq!(&prepared.bytes[RELOC_RAW + 8..RELOC_RAW + 10], &[0, 0]);
        assert_eq!(
            &prepared.bytes[RELOC_RAW + 10..RELOC_RAW + 12],
            &0xA100u16.to_le_bytes()
        );
        let left = prepared
            .info
            .base_relocations(&prepared.bytes)
            .expect("walk");
        let rvas: Vec<_> = left.iter().map(|r| (r.rva, r.kind)).collect();
        assert_eq!(rvas, [(TLS_CALLBACKS_RVA, RelocKind::Dir64)]);
        let entries = dir64_relocations(&original, &prepared.info).expect("walk original");
        assert_eq!(
            entries,
            [(RELOC_RAW + 8, 0x2018), (RELOC_RAW + 10, TLS_CALLBACKS_RVA)]
        );
    }

    #[test]
    fn prepare_rejects_malformed_relocs() {
        let mut odd = tls_relocs();
        odd[4] = 13;
        let past_image = reloc_block(0x3000, &[0xAFFC]);
        let mut trailing = tls_relocs();
        trailing.extend_from_slice(&[0, 0, 7, 0]);
        for relocs in [odd, past_image, trailing] {
            match prepare(&synthetic_pe(&relocs, true)) {
                Err(PrepareError::Pe(PeError::Malformed(msg))) => {
                    assert!(msg.contains("relocation"), "{msg}")
                }
                other => panic!("expected a malformed relocation error, got {other:?}"),
            }
        }
    }
}
