//! The step the loader takes with every replacement before the driver gets it (`shader_replace::load`, and `shader_replace::records` for the records form), for the proof that both forms are the same behind it (`scripts/replacement_interface/prove.py`).
//!
//! `replacement_step <from.spv> <to.spv>...` writes each module behind the step, and prints its digest as `records_proven.txt` has it (FNV-1 of the bytes).

use vesuvite_shader::HwStage;
use vesuvite_shader::emit_spirv::remap_dxc_spirv;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(!args.is_empty() && args.len().is_multiple_of(2), "replacement_step <from.spv> <to.spv>...");
    for pair in args.chunks_exact(2) {
        let code = std::fs::read(&pair[0]).unwrap_or_else(|e| panic!("{}: {e}", pair[0]));
        assert!(code.len().is_multiple_of(4), "{}: no SPIR-V", pair[0]);
        let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let done = remap_dxc_spirv(&words, HwStage::Cs).unwrap_or_else(|e| panic!("{}: {e}", pair[0]));
        let bytes: Vec<u8> = done.into_iter().flat_map(u32::to_le_bytes).collect();
        std::fs::write(&pair[1], &bytes).unwrap_or_else(|e| panic!("{}: {e}", pair[1]));
        let digest = bytes.iter().fold(0xCBF2_9CE4_8422_2325_u64, |h, &byte| h.wrapping_mul(0x0100_0000_01B3) ^ u64::from(byte));
        println!("{} {digest:016x}", pair[0]);
    }
}
