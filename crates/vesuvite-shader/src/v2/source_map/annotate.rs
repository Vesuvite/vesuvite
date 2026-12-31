//! The mapped module as SPIR-V with `OpLine` debug instructions.
use super::{Part, SourceMap, instructions};

const STRING: u16 = 7;
const LINE: u16 = 8;
const EXECUTION_MODE: u16 = 16;
const ENTRY_POINT: u16 = 15;
const EXECUTION_MODE_ID: u16 = 331;
const LOOP_MERGE: u16 = 246;
const SELECTION_MERGE: u16 = 247;
const NO_LINE: u16 = 317;

fn push(out: &mut Vec<u32>, opcode: u16, args: &[u32]) {
    out.push((args.len() as u32 + 1) << 16 | u32::from(opcode));
    out.extend_from_slice(args);
}

/// `s` as a NUL-terminated literal string.
fn literal(s: &str) -> Vec<u32> {
    let mut bytes: Vec<u8> = s.bytes().filter(|&b| b != 0).collect();
    bytes.resize(bytes.len() / 4 * 4 + 4, 0);
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

pub(super) fn with_lines(words: &[u32], map: &SourceMap, file: &str) -> Vec<u32> {
    let mut out = Vec::with_capacity(words.len() * 2);
    out.extend_from_slice(&words[..5]);
    let string = words[3];
    out[3] = string + 1;
    let mut args = vec![string];
    args.extend(literal(file));
    let names_at = instructions(words)
        .filter(|&(_, op, _)| matches!(op, ENTRY_POINT | EXECUTION_MODE | EXECUTION_MODE_ID))
        .last()
        .map_or(5, |(at, _, len)| at + len);
    let (mut line, mut after_merge) = (None, false);
    for (r, (at, op, len)) in map.rows.iter().zip(instructions(words)) {
        debug_assert_eq!(r.word as usize, at, "a map row per instruction");
        if at == names_at {
            push(&mut out, STRING, &args);
        }
        let want = match r.part {
            Part::Module | Part::Helper => None,
            _ => r.guest.first().map(|&a| (a, r.values[0])),
        };
        // A merge must directly precede its branch.
        if want != line && !after_merge {
            match want {
                Some((addr, value)) => push(&mut out, LINE, &[string, addr, value]),
                None => push(&mut out, NO_LINE, &[]),
            }
            line = want;
        }
        after_merge = matches!(op, LOOP_MERGE | SELECTION_MERGE);
        out.extend_from_slice(&words[at..at + len]);
        // The scope of a line ends with its block.
        if (249..=255).contains(&op) || op == 56 {
            line = None;
        }
    }
    out
}
