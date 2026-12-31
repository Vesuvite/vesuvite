//! Function ranges from `.eh_frame_hdr`, the one table that stripped libraries still carry.

use std::ops::Range;

const PE_UDATA4: u8 = 0x03;
const PE_PCREL_SDATA4: u8 = 0x1b;
const PE_DATAREL_SDATA4: u8 = 0x3b;
const HEADER_BYTES: usize = 12;
const TABLE_ENTRY_BYTES: usize = 8;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct UnwindRanges {
    /// Sorted code addresses, one range per frame description.
    pub ranges: Vec<Range<u64>>,
    /// Frame descriptions whose length could not be decoded.
    pub undecoded: usize,
}

/// Reads every range; `header` is the `PT_GNU_EH_FRAME` segment and `read(vaddr, len)` the image.
pub(super) fn read_ranges<'a>(
    header: &[u8],
    header_vaddr: u64,
    read: impl Fn(u64, u64) -> Option<&'a [u8]>,
) -> Result<UnwindRanges, String> {
    let Some((prefix, table)) = header.split_at_checked(HEADER_BYTES) else {
        return Err(".eh_frame_hdr is shorter than its header".into());
    };
    if prefix[..4] != [1, PE_PCREL_SDATA4, PE_UDATA4, PE_DATAREL_SDATA4] {
        return Err(format!(
            "unsupported .eh_frame_hdr version and encodings {:x?}",
            &prefix[..4]
        ));
    }
    let count = read_i32(prefix, 8).unwrap_or(0) as u32 as usize;
    let (entries, _) = table.as_chunks::<TABLE_ENTRY_BYTES>();
    let entries = entries.get(..count).ok_or_else(|| {
        format!(
            ".eh_frame_hdr has room for {} of its {count} entries",
            entries.len()
        )
    })?;
    let at = |bytes: &[u8], at: usize| {
        header_vaddr.wrapping_add_signed(read_i32(bytes, at).unwrap_or(0).into())
    };
    let frame_start = at(prefix, 4).wrapping_add(4);
    let Some(last) = entries.iter().map(|entry| at(entry, 4)).max() else {
        return Err(".eh_frame_hdr lists no function".into());
    };
    let outside = || "the frame descriptions lie outside the image".to_owned();
    let last_length = read(last, 4)
        .and_then(|bytes| read_i32(bytes, 0))
        .ok_or_else(outside)?;
    let frame_end = last.saturating_add(4 + u64::from(last_length as u32));
    let frame = frame_end
        .checked_sub(frame_start)
        .and_then(|len| read(frame_start, len))
        .ok_or_else(outside)?;

    let mut ranges = Vec::with_capacity(count);
    let mut known_cie = None;
    for entry in entries {
        let start = at(entry, 0);
        let length = at(entry, 4)
            .checked_sub(frame_start)
            .and_then(|fde| code_length(frame, fde as usize, &mut known_cie));
        if let Some(end) = length.and_then(|length| start.checked_add(length)) {
            ranges.push(start..end);
        }
    }
    ranges.sort_unstable_by_key(|range| (range.start, range.end));
    Ok(UnwindRanges {
        undecoded: count - ranges.len(),
        ranges,
    })
}

/// The byte length of the code that the FDE at `fde` describes; `known_cie` skips repeated CIEs.
fn code_length(frame: &[u8], fde: usize, known_cie: &mut Option<usize>) -> Option<u64> {
    let distance = read_i32(frame, fde.checked_add(4)?)? as u32 as usize;
    let cie = (fde + 4).checked_sub(distance)?;
    if *known_cie != Some(cie) {
        // Only the 4-byte form that `.eh_frame_hdr` producers pair with an sdata4 table is decoded.
        if cie_pointer_encoding(frame.get(cie..)?)? != PE_PCREL_SDATA4 {
            return None;
        }
        *known_cie = Some(cie);
    }
    read_i32(frame, fde + 12).map(|length| u64::from(length as u32))
}

fn cie_pointer_encoding(cie: &[u8]) -> Option<u8> {
    let version = *cie.get(8)?;
    let mut rest = cie.get(9..)?;
    let augmentation_len = rest.iter().position(|&b| b == 0)?;
    let augmentation = rest[..augmentation_len].strip_prefix(b"z")?;
    rest = &rest[augmentation_len + 1..];
    skip_leb128(&mut rest)?;
    skip_leb128(&mut rest)?;
    if version == 1 {
        rest = rest.get(1..)?;
    } else {
        skip_leb128(&mut rest)?;
    }
    skip_leb128(&mut rest)?;
    for letter in augmentation {
        match letter {
            b'R' => return rest.first().copied(),
            b'L' => rest = rest.get(1..)?,
            b'P' => rest = rest.get(1 + encoded_size(*rest.first()?)?..)?,
            b'S' | b'B' => {}
            _ => return None,
        }
    }
    None
}

fn skip_leb128(bytes: &mut &[u8]) -> Option<()> {
    let len = bytes.iter().position(|&b| b & 0x80 == 0)? + 1;
    *bytes = &bytes[len..];
    Some(())
}

fn encoded_size(encoding: u8) -> Option<usize> {
    match encoding & 0x0f {
        0x00 | 0x04 | 0x0c => Some(8),
        0x02 | 0x0a => Some(2),
        0x03 | 0x0b => Some(4),
        _ => None,
    }
}

fn read_i32(bytes: &[u8], at: usize) -> Option<i32> {
    let bytes = bytes.get(at..at.checked_add(4)?)?;
    Some(i32::from_le_bytes(bytes.try_into().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER_VADDR: u64 = 0x1000;
    const FRAME_VADDR: u64 = 0x2000;

    /// One CIE and one FDE that covers `0x5000..0x5040`.
    fn image(cie_encoding: u8) -> (Vec<u8>, Vec<u8>) {
        let mut frame = Vec::new();
        frame.extend(16u32.to_le_bytes());
        frame.extend(0u32.to_le_bytes());
        frame.extend(*b"\x01zR\0\x01\x78\x10\x01");
        frame.extend([cie_encoding, 0, 0, 0]);
        frame.extend(12u32.to_le_bytes());
        frame.extend(24u32.to_le_bytes());
        frame.extend(0u32.to_le_bytes());
        frame.extend(0x40u32.to_le_bytes());
        let mut header = vec![1, PE_PCREL_SDATA4, PE_UDATA4, PE_DATAREL_SDATA4];
        header.extend(((FRAME_VADDR - HEADER_VADDR - 4) as u32).to_le_bytes());
        header.extend(1u32.to_le_bytes());
        header.extend(0x4000u32.to_le_bytes());
        header.extend(((FRAME_VADDR + 20 - HEADER_VADDR) as u32).to_le_bytes());
        (header, frame)
    }

    fn ranges(header: &[u8], frame: &[u8]) -> Result<UnwindRanges, String> {
        read_ranges(header, HEADER_VADDR, |vaddr, len| {
            let start = vaddr.checked_sub(FRAME_VADDR)? as usize;
            frame.get(start..start.checked_add(len as usize)?)
        })
    }

    #[test]
    fn a_frame_description_gives_its_code_range() {
        let (header, frame) = image(PE_PCREL_SDATA4);
        let read = ranges(&header, &frame).unwrap();
        assert_eq!((read.ranges.len(), read.undecoded), (1, 0));
        assert_eq!(read.ranges[0], 0x5000..0x5040);
        let (header, frame) = image(0);
        let read = ranges(&header, &frame).unwrap();
        assert_eq!((read.ranges, read.undecoded), (vec![], 1));
    }

    #[test]
    fn truncated_tables_are_refused() {
        let (header, frame) = image(PE_PCREL_SDATA4);
        for len in 0..header.len() {
            assert!(ranges(&header[..len], &frame).is_err(), "header of {len}");
        }
        for len in 0..frame.len() {
            assert!(ranges(&header, &frame[..len]).is_err(), "frame of {len}");
        }
        let mut other_encoding = header;
        other_encoding[3] = PE_PCREL_SDATA4;
        assert!(ranges(&other_encoding, &frame).is_err());
    }
}
