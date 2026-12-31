//! D: ISG1/OSG1/PSG1 signature parsing.
use super::super::contracts::{Phase, Semantic, V2Error, refuse};
use crate::ShaderError;
use crate::dxbc::{Container, FourCC};

/// Bytes of one `ISG1`/`OSG1`/`PSG1` element (stream, name, index, system value, type, register, masks, precision).
const ELEMENT: usize = 32;

/// The three signatures of a container; empty for raw programs without one.
#[derive(Debug, Default)]
pub struct Signatures {
    pub inputs: Vec<Semantic>,
    pub outputs: Vec<Semantic>,
    pub primitive_outputs: Vec<Semantic>,
}

fn malformed(what: &'static str) -> V2Error {
    V2Error::Input(ShaderError::Malformed(what))
}

fn word(part: &[u8], at: usize) -> Result<u32, V2Error> {
    at.checked_add(4)
        .and_then(|end| part.get(at..end))
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or_else(|| malformed("signature truncated"))
}

/// Parse one signature part; `per_primitive` marks `PSG1` rows.
pub fn parse(part: &[u8], per_primitive: bool) -> Result<Vec<Semantic>, V2Error> {
    let count = word(part, 0)? as usize;
    let base = word(part, 4)? as usize;
    let fits = count
        .checked_mul(ELEMENT)
        .and_then(|n| n.checked_add(base))
        .is_some_and(|end| end <= part.len());
    if !fits {
        return Err(malformed("signature elements out of bounds"));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + ELEMENT * i;
        if word(part, at)? != 0 {
            return Err(refuse(Phase::Decode, "signature element of another stream"));
        }
        let name_at = word(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .filter(|_| name_at < part.len())
            .ok_or_else(|| malformed("signature name out of bounds"))?;
        let index = word(part, at + 8)?;
        let kind = u8::try_from(word(part, at + 12)?)
            .map_err(|_| refuse(Phase::Decode, "signature system value out of range"))?;
        let comp = match word(part, at + 16)? {
            c @ 1..=6 => c as u8,
            0 => return Err(refuse(Phase::Decode, "signature element of unknown type")),
            _ => return Err(refuse(Phase::Decode, "64-bit signature element")),
        };
        let row = word(part, at + 20)?;
        let mask = part[at + 24] & 0xF;
        if word(part, at + 28)? != 0 {
            return Err(refuse(Phase::Decode, "minimum-precision signature element"));
        }
        let col = if mask == 0 {
            0
        } else {
            mask.trailing_zeros() as u8
        };
        let cols = (mask >> col).count_ones() as u8;
        if mask != 0 && (mask >> col) != (1 << cols) - 1 {
            return Err(refuse(Phase::Decode, "non-contiguous signature mask"));
        }
        out.push(Semantic {
            name: String::from_utf8_lossy(name).into_owned(),
            index,
            kind,
            comp,
            row,
            col,
            cols: cols.max(1),
            location: row,
            component: col,
            per_primitive,
            var_id: 0,
        });
    }
    Ok(out)
}

/// Signatures of `container`; a raw program whose bytes are not DXBC has none.
pub fn signatures(container: &[u8]) -> Result<Signatures, V2Error> {
    let c = match Container::parse(container) {
        Ok(c) => c,
        Err(ShaderError::NotDxbc) => return Ok(Signatures::default()),
        Err(err) => return Err(V2Error::Input(err)),
    };
    let sig = |fourcc, per_primitive| match c.part(fourcc) {
        Some(part) => parse(part.data, per_primitive),
        None => Ok(Vec::new()),
    };
    Ok(Signatures {
        inputs: sig(FourCC::ISG1, false)?,
        outputs: sig(FourCC::OSG1, false)?,
        primitive_outputs: sig(FourCC::PSG1, true)?,
    })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// `(name, index, system value, type, register, mask)` rows of one signature part.
    pub fn part(rows: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend((rows.len() as u32).to_le_bytes());
        out.extend(8u32.to_le_bytes());
        let names_at = 8 + ELEMENT * rows.len();
        let mut names = Vec::new();
        for &(name, index, kind, comp, row, mask) in rows {
            let at = (names_at + names.len()) as u32;
            names.extend(name.as_bytes());
            names.push(0);
            for w in [0, at, index, kind, comp, row] {
                out.extend(w.to_le_bytes());
            }
            out.extend([mask, 0, 0, 0]);
            out.extend(0u32.to_le_bytes());
        }
        out.extend(names);
        out
    }

    /// A DXBC container holding `parts`.
    pub fn container(parts: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let header = 0x20 + 4 * parts.len();
        let mut body = Vec::new();
        let mut offsets = Vec::new();
        for (tag, data) in parts {
            offsets.push((header + body.len()) as u32);
            body.extend(*tag);
            body.extend((data.len() as u32).to_le_bytes());
            body.extend(data);
        }
        let mut out = b"DXBC".to_vec();
        out.extend([0; 16]);
        out.extend([1, 0, 0, 0]);
        out.extend(((header + body.len()) as u32).to_le_bytes());
        out.extend((parts.len() as u32).to_le_bytes());
        for o in offsets {
            out.extend(o.to_le_bytes());
        }
        out.extend(body);
        out
    }

    #[test]
    fn isg1_osg1_psg1_rows_parse_with_columns_and_primitive_flag() {
        let isg1 = part(&[
            ("TEXCOORD", 3, 0, 3, 2, 0b0110),
            ("SV_Position", 0, 1, 3, 0, 0xF),
        ]);
        let osg1 = part(&[("SV_Target", 1, 64, 1, 1, 0b0011)]);
        let psg1 = part(&[("SV_PrimitiveID", 0, 7, 1, 4, 0b0001)]);
        let c = container(&[(b"ISG1", isg1), (b"OSG1", osg1), (b"PSG1", psg1)]);
        let s = signatures(&c).unwrap();
        let t = &s.inputs[0];
        assert_eq!(
            (t.name.as_str(), t.index, t.kind, t.comp),
            ("TEXCOORD", 3, 0, 3)
        );
        assert_eq!(
            (t.row, t.col, t.cols, t.location, t.component),
            (2, 1, 2, 2, 1)
        );
        assert!(!t.per_primitive);
        assert_eq!((s.inputs[1].kind, s.inputs[1].cols), (1, 4));
        let o = &s.outputs[0];
        assert_eq!(
            (o.name.as_str(), o.kind, o.comp, o.row, o.cols),
            ("SV_Target", 64, 1, 1, 2)
        );
        let p = &s.primitive_outputs[0];
        assert!(p.per_primitive);
        assert_eq!((p.kind, p.row), (7, 4));
    }

    #[test]
    fn raw_programs_without_dxbc_have_no_signatures() {
        for bytes in [
            &[][..],
            &[1, 2, 3, 4, 5][..],
            &0xbf81_0000u32.to_le_bytes()[..],
        ] {
            let s = signatures(bytes).unwrap();
            assert!(s.inputs.is_empty() && s.outputs.is_empty() && s.primitive_outputs.is_empty());
        }
        let s = signatures(&container(&[])).unwrap();
        assert!(s.inputs.is_empty());
    }

    #[test]
    fn malformed_and_unsupported_elements_fail_without_panicking() {
        let good = part(&[("A", 0, 0, 3, 0, 0xF)]);
        for cut in 0..good.len() {
            let _ = parse(&good[..cut], false);
        }
        let mut huge = good.clone();
        huge[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(parse(&huge, false), Err(V2Error::Input(_))));
        let mut name = good.clone();
        name[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(parse(&name, false), Err(V2Error::Input(_))));
        let refused = |rows: &[(&str, u32, u32, u32, u32, u8)]| {
            matches!(parse(&part(rows), false), Err(V2Error::Refused(_)))
        };
        assert!(refused(&[("A", 0, 0, 0, 0, 1)]), "unknown type");
        assert!(refused(&[("A", 0, 0, 7, 0, 1)]), "64-bit");
        assert!(refused(&[("A", 0, 0, 3, 0, 0b0101)]), "gap in mask");
        assert!(refused(&[("A", 0, 300, 3, 0, 1)]), "system value");
        let mut stream = good.clone();
        stream[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(parse(&stream, false), Err(V2Error::Refused(_))));
        let mut precision = good;
        precision[36..40].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(parse(&precision, false), Err(V2Error::Refused(_))));
        let mut bad = container(&[]);
        bad[0x18..0x1C].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(signatures(&bad), Err(V2Error::Input(_))));
    }
}
