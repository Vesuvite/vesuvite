use super::d3_buffer::ssbo_copy_module_with;
use super::*;

/// `words` for a view of `len` dwords; a read of its slot's shift fails the run unless `shift` gives one.
fn run(words: &[u32], len: u64, shift: Option<u32>) -> spv_eval::Trace {
    let host = spv_eval::Host {
        lane: 0,
        push: &ssbo_host::push,
        psb: &|a| ssbo_host::psb(a, shift.unwrap_or(0), 0),
        null: ssbo_host::NULL,
        len: &move |s| if s == ssbo_host::SRC { len } else { 1 << 20 },
        word: &ssbo_host::word,
        rba2: true,
    };
    spv_eval::run(words, &host)
}

/// Every dword inside the view keeps its value and every one outside reads zero, wherever the view ends. Nearer offsets go by address.
#[test]
fn a_fixed_offset_reads_whole_vec4s_of_a_constant_buffer() {
    for n in [1u8, 2, 3, 4, 8, 16] {
        for constant in [65_536, 65_540, 65_544, 65_548, 65_552, 65_564] {
            for pairs in [false, true] {
                let p = ssbo_copy_module_with(ResourceType::Cbv, MemSpace::Scalar, n, constant, pairs, FloatContract::Exact, true);
                let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
                checked_and_valid(&p, &out);
                let first = constant as u64 / 4;
                let end = first + u64::from(n);
                let shares = (first..end - 1).any(|d| d / 4 == (d + 1) / 4);
                let rows: Vec<u64> = if shares { (first / 4 * 4..end.next_multiple_of(4)).collect() } else { (first..end).collect() };
                for len in [0, 16_384, 16_385, 16_386, 16_387, 16_388, 16_392, 16_448] {
                    let ctx = format!("x{n} c={constant} pairs={pairs} len={len}");
                    let t = run(&out.words, len, None);
                    let reads: Vec<u64> = t.reads.iter().filter(|r| r.0 == ssbo_host::SRC).map(|r| r.1).collect();
                    assert_eq!(reads, rows, "{ctx}");
                    for d in first..end {
                        let want = if d < len { ssbo_host::word(ssbo_host::SRC, d) } else { 0 };
                        assert!(t.writes.contains(&(ssbo_host::DST, d, want)), "{ctx} dword {d}: {:?}", t.writes);
                    }
                }
            }
        }
    }
}

/// A resource type only guessed from how a view is read may name one that starts off 16 bytes: its shift still counts.
#[test]
fn a_guessed_constant_buffer_keeps_its_shift() {
    let declared = ssbo_copy_module_with(ResourceType::Cbv, MemSpace::Scalar, 4, 16, false, FloatContract::Exact, true);
    let p = again(&declared, |m, o, _| {
        let Op::Mem(a) = &mut m.values[6].op else { unreachable!() };
        a.flags.inferred_kind = true;
        o.robust_ssbo_loads = true;
    });
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    checked_and_valid(&p, &out);
    for shift in [0u32, 4, 12] {
        let t = run(&out.words, 1 << 20, Some(shift));
        let first = 4 + u64::from(shift) / 4;
        assert_eq!(t.reads, (first..first + 4).map(|d| (ssbo_host::SRC, d)).collect::<Vec<_>>(), "shift {shift}");
    }
}
