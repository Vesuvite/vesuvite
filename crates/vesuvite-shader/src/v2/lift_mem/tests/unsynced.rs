use super::super::unsynced::unsynced_loads;
use super::*;

const BARRIER: u32 = 0xbf8a_0000;
const VSCNT: u32 = 0xbbfd_0000;
const WAITCNT: u32 = 0xbf8c_0000;
const DEPCTR: u32 = 0xbfa3_ffff;

/// Loads `s16` through the CBV at `s8`.
fn load() -> Vec<u32> {
    smem(8, 16, 8, 0x10, NULL).to_vec()
}

fn store() -> Vec<u32> {
    mubuf(0x1c, true, false, 0, 0, 1, 12).to_vec()
}

/// `s_cbranch_scc1` over `words` dwords, negative ones backward.
fn branch(words: i32) -> Vec<u32> {
    vec![0xbf85_0000 | (words as u32 & 0xffff)]
}

/// Whether each scalar load of `parts` is unsynced, in program order.
fn flags(parts: &[Vec<u32>]) -> Vec<bool> {
    let bytes: Vec<u8> = parts.iter().flatten().chain(&[ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
    let code = gfx10::decode(&bytes).unwrap();
    let found = unsynced_loads(&code, bytes.len());
    code.iter().filter(|i| i.encoding == Encoding::Smem && i.name().unwrap().contains("load")).map(|i| found.contains(&i.offset)).collect()
}

#[test]
fn only_a_store_and_then_a_wait_or_barrier_syncs_a_scalar_load() {
    let atomic = mubuf(0x32, true, false, 0, 0, 1, 12).to_vec();
    let vector_load = mubuf(0x0c, true, false, 0, 0, 1, 12).to_vec();
    let gl0_inv = mubuf(0x71, false, false, 0, 0, 0, 0).to_vec();
    for (between, want) in [
        (vec![store()], true),
        (vec![store(), vec![WAITCNT]], true),
        (vec![store(), vector_load, vec![WAITCNT]], true),
        (vec![vec![VSCNT], vec![BARRIER], store()], true),
        (vec![store(), vec![VSCNT]], false),
        (vec![store(), vec![VSCNT | 1]], false),
        (vec![store(), vec![BARRIER]], false),
        (vec![store(), vec![BARRIER], store()], false),
        (vec![vec![DEPCTR]], false),
        (vec![atomic], false),
        (vec![gl0_inv], false),
    ] {
        let parts: Vec<_> = between.iter().cloned().chain([load()]).collect();
        assert_eq!(flags(&parts), [want], "{between:x?}");
    }
}

#[test]
fn a_sync_on_any_path_counts_loops_included() {
    assert_eq!(flags(&[store(), branch(1), vec![VSCNT], load()]), [false], "one arm waits");
    assert_eq!(flags(&[branch(3), store(), vec![VSCNT], load()]), [false], "one arm stores and waits");
    let body = [load(), store(), vec![VSCNT]];
    let back = -(body.iter().flatten().count() as i32 + 1);
    assert_eq!(flags(&[body.concat(), branch(back)]), [false], "the back edge carries the wait");
    assert_eq!(flags(&[load(), store(), branch(-5)]), [true], "a loop that never waits");
    assert_eq!(flags(&[load(), store(), vec![VSCNT], load()]), [true, false], "before and after the wait");
}

#[test]
fn unknown_control_flow_leaves_every_load_synced() {
    let setpc = 0xbe80_2000 | 20;
    assert_eq!(flags(&[load(), vec![setpc]]), [false]);
}

#[test]
fn the_lift_marks_scalar_buffer_loads_alone() {
    for (wait, want) in [(WAITCNT, true), (VSCNT, false)] {
        let code = [
            smem(2, 8, 0, 0x20, NULL).to_vec(),
            smem(2, 12, 0, 0x60, NULL).to_vec(),
            store(),
            vec![wait],
            load(),
            mubuf(0x0c, true, false, 0, 0, 1, 12).to_vec(),
            vec![ENDPGM],
        ];
        let m = pipeline(&code.concat(), &[]).unwrap();
        let loads: Vec<_> = mems(&m).into_iter().filter(|(_, a)| a.op == MemOp::Load).map(|(_, a)| (a.space, a.flags.unsynced)).collect();
        assert_eq!(loads, [(MemSpace::Scalar, want), (MemSpace::Buffer, false)]);
    }
}
