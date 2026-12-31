use crate::scan::{Counts, ZeroExec};
use std::collections::BTreeMap;
use std::fmt::Write;

pub const VERSION_LINE: &str = "# vesuvite-corpus-gate manifest v1";
pub const COLUMNS_LINE: &str =
    "# columns: hash<TAB>stage<TAB>one cell per wave; cell = E | (V|I)es,is,rd,st,iw,at,bar,br.bal.shr.lat.sel,su";

#[derive(Clone, Debug)]
pub enum Cell {
    Err(String),
    Ok { valid: bool, counts: Counts },
}

impl Cell {
    pub fn encode(&self) -> String {
        match self {
            Cell::Err(_) => "E".to_string(),
            Cell::Ok { valid, counts: c } => {
                let z = c.zero_exec.parts();
                format!(
                    "{}{},{},{},{},{},{},{},{}.{}.{}.{}.{},{}",
                    if *valid { 'V' } else { 'I' },
                    c.exclusive_scan,
                    c.inclusive_scan,
                    c.reduce,
                    c.storage_stores,
                    c.image_writes,
                    c.atomics,
                    c.barriers,
                    z[0],
                    z[1],
                    z[2],
                    z[3],
                    z[4],
                    c.unresolved_stores
                )
            }
        }
    }

    pub fn decode(s: &str) -> Result<Cell, String> {
        if s == "E" {
            return Ok(Cell::Err(String::new()));
        }
        let valid = match s.as_bytes().first() {
            Some(b'V') => true,
            Some(b'I') => false,
            _ => return Err(format!("bad cell {s:?}")),
        };
        let fields: Vec<&str> = s[1..].split(',').collect();
        if fields.len() != 9 {
            return Err(format!("cell {s:?} has {} fields, want 9", fields.len()));
        }
        let num = |i: usize| fields[i].parse::<u32>().map_err(|e| format!("cell {s:?}: {e}"));
        let mut z = [0u32; 5];
        let parts: Vec<&str> = fields[7].split('.').collect();
        if parts.len() != 5 {
            return Err(format!("cell {s:?}: zero-exec needs 5 parts"));
        }
        for (slot, p) in z.iter_mut().zip(parts) {
            *slot = p.parse::<u32>().map_err(|e| format!("cell {s:?}: {e}"))?;
        }
        Ok(Cell::Ok {
            valid,
            counts: Counts {
                exclusive_scan: num(0)?,
                inclusive_scan: num(1)?,
                reduce: num(2)?,
                storage_stores: num(3)?,
                image_writes: num(4)?,
                atomics: num(5)?,
                barriers: num(6)?,
                zero_exec: ZeroExec::from_parts(z),
                unresolved_stores: num(8)?,
            },
        })
    }
}

#[derive(Clone, Debug)]
pub struct Row {
    pub stage: String,
    pub cells: Vec<Cell>,
}

#[derive(Clone, Debug, Default)]
pub struct Manifest {
    pub waves: Vec<u32>,
    pub rows: BTreeMap<u64, Row>,
}

impl Manifest {
    pub fn wave_index(&self, wave: u32) -> Option<usize> {
        self.waves.iter().position(|&w| w == wave)
    }

    pub fn render(&self) -> String {
        let mut out = String::with_capacity(self.rows.len() * 64 + 256);
        let waves: Vec<String> = self.waves.iter().map(u32::to_string).collect();
        let _ = writeln!(out, "{VERSION_LINE}");
        let _ = writeln!(out, "{COLUMNS_LINE}");
        let _ = writeln!(out, "# waves {}", waves.join(","));
        let _ = writeln!(out, "# shaders {}", self.rows.len());
        for (hash, row) in &self.rows {
            let cells: Vec<String> = row.cells.iter().map(Cell::encode).collect();
            let _ = writeln!(out, "{hash:016x}\t{}\t{}", row.stage, cells.join("\t"));
        }
        out
    }

    pub fn parse(text: &str) -> Result<Manifest, String> {
        let mut lines = text.lines();
        if lines.next() != Some(VERSION_LINE) {
            return Err("not a vesuvite-corpus-gate v1 manifest".to_string());
        }
        let mut m = Manifest::default();
        let mut declared = None;
        for (n, line) in lines.enumerate() {
            let at = n + 2;
            if let Some(rest) = line.strip_prefix("# waves ") {
                m.waves = rest
                    .split(',')
                    .map(|w| w.parse::<u32>().map_err(|e| format!("line {at}: {e}")))
                    .collect::<Result<_, _>>()?;
            } else if let Some(rest) = line.strip_prefix("# shaders ") {
                declared = Some(rest.parse::<usize>().map_err(|e| format!("line {at}: {e}"))?);
            } else if line.starts_with('#') || line.is_empty() {
                continue;
            } else {
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() != 2 + m.waves.len() {
                    return Err(format!("line {at}: {} columns, want {}", cols.len(), 2 + m.waves.len()));
                }
                let hash = u64::from_str_radix(cols[0], 16).map_err(|e| format!("line {at}: {e}"))?;
                let cells = cols[2..]
                    .iter()
                    .map(|c| Cell::decode(c).map_err(|e| format!("line {at}: {e}")))
                    .collect::<Result<Vec<_>, _>>()?;
                let row = Row { stage: cols[1].to_string(), cells };
                if m.rows.insert(hash, row).is_some() {
                    return Err(format!("line {at}: duplicate hash {hash:016x}"));
                }
            }
        }
        if m.waves.is_empty() {
            return Err("manifest has no `# waves` line".to_string());
        }
        if let Some(d) = declared
            && d != m.rows.len()
        {
            return Err(format!("manifest declares {d} shaders but holds {}", m.rows.len()));
        }
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(seed: u32) -> Counts {
        Counts {
            exclusive_scan: seed,
            inclusive_scan: seed + 1,
            reduce: seed + 2,
            storage_stores: seed + 3,
            image_writes: seed + 4,
            atomics: seed + 5,
            barriers: seed + 6,
            zero_exec: ZeroExec::from_parts([seed, 0, seed + 1, 0, seed + 2]),
            unresolved_stores: seed + 7,
        }
    }

    fn sample() -> Manifest {
        let mut m = Manifest { waves: vec![32, 64], rows: BTreeMap::new() };
        m.rows.insert(
            0xdead_beef_0000_0001,
            Row { stage: "Cs".into(), cells: vec![Cell::Ok { valid: true, counts: counts(1) }, Cell::Err("x".into())] },
        );
        m.rows.insert(
            0x0000_0000_0000_00ff,
            Row {
                stage: "Ps".into(),
                cells: vec![
                    Cell::Ok { valid: false, counts: Counts::default() },
                    Cell::Ok { valid: true, counts: counts(9) },
                ],
            },
        );
        m
    }

    #[test]
    fn cells_round_trip() {
        for cell in [Cell::Err(String::new()), Cell::Ok { valid: true, counts: counts(3) }, Cell::Ok { valid: false, counts: Counts::default() }] {
            let text = cell.encode();
            assert_eq!(Cell::decode(&text).expect("decode").encode(), text);
        }
        assert_eq!(Cell::Ok { valid: true, counts: counts(1) }.encode(), "V1,2,3,4,5,6,7,1.0.2.0.3,8");
    }

    #[test]
    fn manifest_round_trips_and_sorts_by_hash() {
        let text = sample().render();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[2], "# waves 32,64");
        assert_eq!(lines[3], "# shaders 2");
        assert!(lines[4].starts_with("00000000000000ff\tPs\t"));
        assert!(lines[5].starts_with("deadbeef00000001\tCs\t"));
        let back = Manifest::parse(&text).expect("parse");
        assert_eq!(back.render(), text);
        assert_eq!(back.waves, vec![32, 64]);
    }

    #[test]
    fn render_is_deterministic() {
        assert_eq!(sample().render(), sample().render());
    }

    #[test]
    fn parse_rejects_malformed_input() {
        let good = sample().render();
        assert!(Manifest::parse("nope").is_err());
        assert!(Manifest::parse(&good.replace("# shaders 2", "# shaders 3")).is_err());
        assert!(Manifest::parse(&good.replace("V1,2,3,4,5,6,7,1.0.2.0.3,8", "V1,2,3")).is_err());
        assert!(Manifest::parse(&good.replace("# waves 32,64", "# waves 32")).is_err());
        let dup = format!("{good}00000000000000ff\tPs\tE\tE\n");
        assert!(Manifest::parse(&dup).is_err());
    }
}
