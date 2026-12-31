//! Outputs the game's own shader races for, judged through modules in which one invocation of the racing ones may write.
//!
//! 3+3 runs per build cannot tell a race from a difference: compare the base with itself first. On 2026-12-23 `df3aef23e6df0b24` differed
//! from another build in 319 to 564 texels of 3+3 runs and from itself in up to 2,460. With one writer the outputs repeat, so two builds
//! either agree in every bit of every `~writer<n>of<count>` case the dump writes, or do differ.
use std::collections::BTreeMap;

/// A compute shader whose every pixel with the greatest depth of its `block`x`block` pixels writes that block's texels.
pub struct Race {
    pub shader: &'static str,
    /// The outputs that depend on which pixel wrote last.
    pub outputs: &'static [&'static str],
    pub block: u32,
}

const FROXELS: &[&str] = &["image/cs/table_uav/1/11", "image/cs/table_uav/1/12"];

/// Each entry's race is in the console code: no order between the invocations that store to one texel.
pub const RACES: &[Race] = &[
    Race { shader: "df3aef23e6df0b24", outputs: FROXELS, block: 3 },
    Race { shader: "90f66a7ce8cd6085", outputs: FROXELS, block: 3 },
    Race { shader: "8bbcbda6008eaa37", outputs: FROXELS, block: 3 },
    Race { shader: "915ed81ea580a276", outputs: FROXELS, block: 3 },
    Race { shader: "7c1419b5888b6d38", outputs: FROXELS, block: 3 },
    Race { shader: "2862e80ae0bfbd1f", outputs: FROXELS, block: 3 },
    Race { shader: "c7feccae4e01e454", outputs: FROXELS, block: 3 },
    Race { shader: "bc6ca78d5425c179", outputs: FROXELS, block: 3 },
];

pub fn race_of(case: &str) -> Option<&'static Race> {
    RACES.iter().find(|r| case.contains(r.shader))
}

const OP_EXT_INST: u32 = 12;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_BOOL: u32 = 20;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_UMUL_EXTENDED: u32 = 151;
const OP_UMOD: u32 = 137;
const OP_LOGICAL_AND: u32 = 167;
const OP_IEQUAL: u32 = 170;
const OP_FORD_EQUAL: u32 = 180;
const GLSL_NMAX: u32 = 80;
const HEADER: usize = 5;

fn insts(words: &[u32]) -> Result<Vec<(usize, u32, &[u32])>, String> {
    let (mut at, mut out) = (HEADER, Vec::new());
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        let args = words.get(at + 1..at + len).filter(|_| len > 0).ok_or("the module's instructions do not fit its length")?;
        out.push((at, words[at] & 0xffff, args));
        at += len;
    }
    Ok(out)
}

fn only<T>(mut found: impl Iterator<Item = T>, what: &str) -> Result<T, String> {
    let first = found.next().ok_or_else(|| format!("no {what}"))?;
    if found.next().is_some() { Err(format!("more than one {what}")) } else { Ok(first) }
}

/// `words`, but only the pixel at `place` (row by row) of each block may write where the race is.
pub fn module(words: &[u32], race: &Race, place: u32) -> Result<Vec<u32>, String> {
    let all = insts(words)?;
    let uint = only(all.iter().filter(|(_, op, a)| *op == OP_TYPE_INT && a[1..] == [32, 0]).map(|i| i.2[0]), "u32 type")?;
    let boolean = only(all.iter().filter(|i| i.1 == OP_TYPE_BOOL).map(|i| i.2[0]), "bool type")?;
    // The greatest depth is the larger of two read ones; `max(0.01, x)` and a tie with it are arithmetic.
    let constants: Vec<u32> = all.iter().filter(|(_, op, _)| *op == OP_CONSTANT).map(|i| i.2[1]).collect();
    let of_two_reads = |a: &[u32]| a[3] == GLSL_NMAX && !a[4..].iter().any(|x| constants.contains(x));
    let maxima: Vec<u32> = all.iter().filter(|(_, op, a)| *op == OP_EXT_INST && of_two_reads(a)).map(|i| i.2[1]).collect();
    let ties = all.iter().filter(|(_, op, a)| *op == OP_FORD_EQUAL && maxima.contains(&a[3]));
    let &(tie_at, _, tie) = only(ties, "comparison with a maximum")?;
    // The block of a pixel is `pixel / block`, a multiply by the reciprocal; its two operands are the pixel.
    let reciprocal = (((2u64 << 32) / u64::from(race.block)) + 1) as u32;
    let divisor = only(all.iter().filter(|(_, op, a)| *op == OP_CONSTANT && a[0] == uint && a[2] == reciprocal).map(|i| i.2[1]), "reciprocal of the block")?;
    let mut pixel: Vec<u32> = all.iter().filter(|(at, op, a)| *op == OP_UMUL_EXTENDED && a[3] == divisor && *at < tie_at).map(|i| i.2[2]).collect();
    pixel.sort_unstable();
    let [x, y] = pixel[..] else { return Err(format!("{} coordinates are divided by the block before the comparison", pixel.len())) };

    let (functions, bound) = (all.iter().find(|i| i.1 == OP_FUNCTION).ok_or("no function")?.0, words[3]);
    let mut constants = BTreeMap::from([(race.block, 0), (place % race.block, 0), (place / race.block, 0)]);
    let mut next = bound;
    let mut id = || {
        next += 1;
        next - 1
    };
    let mut declared = Vec::new();
    for (value, c) in &mut constants {
        *c = id();
        declared.extend([4 << 16 | OP_CONSTANT, uint, *c, *value]);
    }
    let (raw, column, row, in_column, in_row, here) = (id(), id(), id(), id(), id(), id());
    let binary = |op: u32, ty: u32, to: u32, a: u32, b: u32| [5 << 16 | op, ty, to, a, b];
    let gate = [
        binary(OP_FORD_EQUAL, tie[0], raw, tie[2], tie[3]),
        binary(OP_UMOD, uint, column, x, constants[&race.block]),
        binary(OP_UMOD, uint, row, y, constants[&race.block]),
        binary(OP_IEQUAL, boolean, in_column, column, constants[&(place % race.block)]),
        binary(OP_IEQUAL, boolean, in_row, row, constants[&(place / race.block)]),
        binary(OP_LOGICAL_AND, boolean, here, in_column, in_row),
        binary(OP_LOGICAL_AND, boolean, tie[1], raw, here),
    ];
    let mut out = [&words[..functions], &declared, &words[functions..tie_at], gate.as_flattened(), &words[tie_at + 5..]].concat();
    out[3] = next;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `max(depth, other)` and a tie test on it, beside the pixel's division by three.
    fn shape(ties: usize) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0600, 0, 40, 0];
        let mut put = |op: u32, args: &[u32]| {
            w.push((args.len() as u32 + 1) << 16 | op);
            w.extend(args);
        };
        put(OP_TYPE_INT, &[2, 32, 0]);
        put(OP_TYPE_BOOL, &[3]);
        put(OP_CONSTANT, &[2, 4, 0xaaaa_aaab]);
        put(OP_FUNCTION, &[5, 6, 0, 7]);
        put(OP_UMUL_EXTENDED, &[8, 9, 21, 4]);
        put(OP_UMUL_EXTENDED, &[8, 10, 20, 4]);
        put(OP_EXT_INST, &[11, 12, 1, GLSL_NMAX, 13, 14]);
        put(OP_EXT_INST, &[11, 18, 1, GLSL_NMAX, 4, 14]);
        put(OP_FORD_EQUAL, &[3, 19, 13, 18]);
        put(OP_FORD_EQUAL, &[3, 15, 13, 14]);
        for i in 0..ties as u32 {
            put(OP_FORD_EQUAL, &[3, 30 + i, 13, 12]);
        }
        put(OP_LOGICAL_AND, &[3, 16, 30, 17]);
        w
    }

    #[test]
    fn the_tie_test_holds_for_one_place_of_the_block_only() {
        let race = race_of("sweep0:cs.df3aef23e6df0b24#0").unwrap();
        for place in 0..9 {
            let out = module(&shape(1), race, place).unwrap();
            let all = insts(&out).unwrap();
            let value = |id: u32| all.iter().find(|(_, op, a)| *op == OP_CONSTANT && a[1] == id).unwrap().2[2];
            let by_id = |id: u32| all.iter().find(|(_, op, a)| *op >= OP_UMOD && a[1] == id).unwrap();
            let gate = by_id(30).2;
            assert_eq!(by_id(30).1, OP_LOGICAL_AND, "the readers of the test see the gated one");
            assert_eq!((by_id(gate[2]).1, &by_id(gate[2]).2[2..]), (OP_FORD_EQUAL, &[13, 12][..]));
            let at = by_id(gate[3]).2[2..].iter().map(|&eq| {
                let eq = by_id(eq).2;
                let rem = by_id(eq[2]).2;
                (rem[2], value(rem[3]), value(eq[3]))
            });
            assert_eq!(at.collect::<Vec<_>>(), [(20, 3, place % 3), (21, 3, place / 3)]);
            assert!(all.iter().all(|(_, op, a)| *op != OP_CONSTANT || a[1] < out[3]) && out[3] > 40);
        }
    }

    #[test]
    fn a_module_without_exactly_one_tie_test_is_refused() {
        let race = &RACES[0];
        assert_eq!(module(&shape(0), race, 0).unwrap_err(), "no comparison with a maximum");
        assert_eq!(module(&shape(2), race, 0).unwrap_err(), "more than one comparison with a maximum");
        assert!(race_of("sweep0:cs.191ecaed66eea3b1#3").is_none());
    }
}
