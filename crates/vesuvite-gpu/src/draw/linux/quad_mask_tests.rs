use super::State;

struct Case {
    name: &'static str,
    mask: Option<u64>,
    samples: u32,
    expected: u32,
}

const CASES: &[Case] = &[
    Case { name: "unset_samples_0", mask: None, samples: 0, expected: 0b1111 },
    Case { name: "unset_samples_1", mask: None, samples: 1, expected: 0b1111 },
    Case { name: "unset_samples_2", mask: None, samples: 2, expected: 0b1111 },
    Case { name: "unset_samples_4", mask: None, samples: 4, expected: 0b1111 },
    Case { name: "unset_samples_8", mask: None, samples: 8, expected: 0b1111 },
    Case { name: "unset_samples_16", mask: None, samples: 16, expected: 0b1111 },

    Case { name: "all_off_samples_0", mask: Some(0x0000_0000_0000_0000), samples: 0, expected: 0b0000 },
    Case { name: "all_off_samples_1", mask: Some(0x0000_0000_0000_0000), samples: 1, expected: 0b0000 },
    Case { name: "all_off_samples_2", mask: Some(0x0000_0000_0000_0000), samples: 2, expected: 0b0000 },
    Case { name: "all_off_samples_4", mask: Some(0x0000_0000_0000_0000), samples: 4, expected: 0b0000 },
    Case { name: "all_off_samples_8", mask: Some(0x0000_0000_0000_0000), samples: 8, expected: 0b0000 },
    Case { name: "all_off_samples_16", mask: Some(0x0000_0000_0000_0000), samples: 16, expected: 0b0000 },

    Case { name: "all_on_samples_0", mask: Some(0xffff_ffff_ffff_ffff), samples: 0, expected: 0b1111 },
    Case { name: "all_on_samples_1", mask: Some(0xffff_ffff_ffff_ffff), samples: 1, expected: 0b1111 },
    Case { name: "all_on_samples_2", mask: Some(0xffff_ffff_ffff_ffff), samples: 2, expected: 0b1111 },
    Case { name: "all_on_samples_4", mask: Some(0xffff_ffff_ffff_ffff), samples: 4, expected: 0b1111 },
    Case { name: "all_on_samples_8", mask: Some(0xffff_ffff_ffff_ffff), samples: 8, expected: 0b1111 },
    Case { name: "all_on_samples_16", mask: Some(0xffff_ffff_ffff_ffff), samples: 16, expected: 0b1111 },

    // Sample count 0 is clamped to 1 sample by `samples.max(1)`.
    Case { name: "s0_px0_bit0_on", mask: Some(0x0000_0000_0000_0001), samples: 0, expected: 0b0001 },
    Case { name: "s0_px1_bit0_on", mask: Some(0x0000_0000_0001_0000), samples: 0, expected: 0b0010 },
    Case { name: "s0_px2_bit0_on", mask: Some(0x0000_0001_0000_0000), samples: 0, expected: 0b0100 },
    Case { name: "s0_px3_bit0_on", mask: Some(0x0001_0000_0000_0000), samples: 0, expected: 0b1000 },
    Case { name: "s0_px0_first_missing_off", mask: Some(0x0000_0000_0000_0002), samples: 0, expected: 0b0000 },
    Case { name: "s0_all_px_first_missing_off", mask: Some(0x0002_0002_0002_0002), samples: 0, expected: 0b0000 },
    Case { name: "s0_all_missing_bits_off", mask: Some(0xfffe_fffe_fffe_fffe), samples: 0, expected: 0b0000 },

    Case { name: "s1_px0_last_sample_on", mask: Some(0x0000_0000_0000_0001), samples: 1, expected: 0b0001 },
    Case { name: "s1_px1_last_sample_on", mask: Some(0x0000_0000_0001_0000), samples: 1, expected: 0b0010 },
    Case { name: "s1_px2_last_sample_on", mask: Some(0x0000_0001_0000_0000), samples: 1, expected: 0b0100 },
    Case { name: "s1_px3_last_sample_on", mask: Some(0x0001_0000_0000_0000), samples: 1, expected: 0b1000 },
    Case { name: "s1_px0_first_missing_off", mask: Some(0x0000_0000_0000_0002), samples: 1, expected: 0b0000 },
    Case { name: "s1_all_px_first_missing_off", mask: Some(0x0002_0002_0002_0002), samples: 1, expected: 0b0000 },
    Case { name: "s1_all_missing_bits_off", mask: Some(0xfffe_fffe_fffe_fffe), samples: 1, expected: 0b0000 },

    Case { name: "s2_px0_first_sample_on", mask: Some(0x0000_0000_0000_0001), samples: 2, expected: 0b0001 },
    Case { name: "s2_px1_first_sample_on", mask: Some(0x0000_0000_0001_0000), samples: 2, expected: 0b0010 },
    Case { name: "s2_px2_first_sample_on", mask: Some(0x0000_0001_0000_0000), samples: 2, expected: 0b0100 },
    Case { name: "s2_px3_first_sample_on", mask: Some(0x0001_0000_0000_0000), samples: 2, expected: 0b1000 },
    Case { name: "s2_px0_last_sample_on", mask: Some(0x0000_0000_0000_0002), samples: 2, expected: 0b0001 },
    Case { name: "s2_px1_last_sample_on", mask: Some(0x0000_0000_0002_0000), samples: 2, expected: 0b0010 },
    Case { name: "s2_px2_last_sample_on", mask: Some(0x0000_0002_0000_0000), samples: 2, expected: 0b0100 },
    Case { name: "s2_px3_last_sample_on", mask: Some(0x0002_0000_0000_0000), samples: 2, expected: 0b1000 },
    Case { name: "s2_px0_first_missing_off", mask: Some(0x0000_0000_0000_0004), samples: 2, expected: 0b0000 },
    Case { name: "s2_all_px_first_missing_off", mask: Some(0x0004_0004_0004_0004), samples: 2, expected: 0b0000 },
    Case { name: "s2_all_missing_bits_off", mask: Some(0xfffc_fffc_fffc_fffc), samples: 2, expected: 0b0000 },

    Case { name: "s4_px0_first_sample_on", mask: Some(0x0000_0000_0000_0001), samples: 4, expected: 0b0001 },
    Case { name: "s4_px1_first_sample_on", mask: Some(0x0000_0000_0001_0000), samples: 4, expected: 0b0010 },
    Case { name: "s4_px2_first_sample_on", mask: Some(0x0000_0001_0000_0000), samples: 4, expected: 0b0100 },
    Case { name: "s4_px3_first_sample_on", mask: Some(0x0001_0000_0000_0000), samples: 4, expected: 0b1000 },
    Case { name: "s4_px0_last_sample_on", mask: Some(0x0000_0000_0000_0008), samples: 4, expected: 0b0001 },
    Case { name: "s4_px1_last_sample_on", mask: Some(0x0000_0000_0008_0000), samples: 4, expected: 0b0010 },
    Case { name: "s4_px2_last_sample_on", mask: Some(0x0000_0008_0000_0000), samples: 4, expected: 0b0100 },
    Case { name: "s4_px3_last_sample_on", mask: Some(0x0008_0000_0000_0000), samples: 4, expected: 0b1000 },
    Case { name: "s4_px0_first_missing_off", mask: Some(0x0000_0000_0000_0010), samples: 4, expected: 0b0000 },
    Case { name: "s4_all_px_first_missing_off", mask: Some(0x0010_0010_0010_0010), samples: 4, expected: 0b0000 },
    Case { name: "s4_all_missing_bits_off", mask: Some(0xfff0_fff0_fff0_fff0), samples: 4, expected: 0b0000 },

    Case { name: "s8_px0_first_sample_on", mask: Some(0x0000_0000_0000_0001), samples: 8, expected: 0b0001 },
    Case { name: "s8_px1_first_sample_on", mask: Some(0x0000_0000_0001_0000), samples: 8, expected: 0b0010 },
    Case { name: "s8_px2_first_sample_on", mask: Some(0x0000_0001_0000_0000), samples: 8, expected: 0b0100 },
    Case { name: "s8_px3_first_sample_on", mask: Some(0x0001_0000_0000_0000), samples: 8, expected: 0b1000 },
    Case { name: "s8_px0_last_sample_on", mask: Some(0x0000_0000_0000_0080), samples: 8, expected: 0b0001 },
    Case { name: "s8_px1_last_sample_on", mask: Some(0x0000_0000_0080_0000), samples: 8, expected: 0b0010 },
    Case { name: "s8_px2_last_sample_on", mask: Some(0x0000_0080_0000_0000), samples: 8, expected: 0b0100 },
    Case { name: "s8_px3_last_sample_on", mask: Some(0x0080_0000_0000_0000), samples: 8, expected: 0b1000 },
    Case { name: "s8_px0_first_missing_off", mask: Some(0x0000_0000_0000_0100), samples: 8, expected: 0b0000 },
    Case { name: "s8_all_px_first_missing_off", mask: Some(0x0100_0100_0100_0100), samples: 8, expected: 0b0000 },
    Case { name: "s8_all_missing_bits_off", mask: Some(0xff00_ff00_ff00_ff00), samples: 8, expected: 0b0000 },

    Case { name: "s16_px0_first_sample_on", mask: Some(0x0000_0000_0000_0001), samples: 16, expected: 0b0001 },
    Case { name: "s16_px1_first_sample_on", mask: Some(0x0000_0000_0001_0000), samples: 16, expected: 0b0010 },
    Case { name: "s16_px2_first_sample_on", mask: Some(0x0000_0001_0000_0000), samples: 16, expected: 0b0100 },
    Case { name: "s16_px3_first_sample_on", mask: Some(0x0001_0000_0000_0000), samples: 16, expected: 0b1000 },
    Case { name: "s16_px0_sample8_on", mask: Some(0x0000_0000_0000_0100), samples: 16, expected: 0b0001 },
    Case { name: "s16_px1_sample8_on", mask: Some(0x0000_0000_0100_0000), samples: 16, expected: 0b0010 },
    Case { name: "s16_px2_sample8_on", mask: Some(0x0000_0100_0000_0000), samples: 16, expected: 0b0100 },
    Case { name: "s16_px3_sample8_on", mask: Some(0x0100_0000_0000_0000), samples: 16, expected: 0b1000 },
    Case { name: "s16_px0_last_sample_on", mask: Some(0x0000_0000_0000_8000), samples: 16, expected: 0b0001 },
    Case { name: "s16_px1_last_sample_on", mask: Some(0x0000_0000_8000_0000), samples: 16, expected: 0b0010 },
    Case { name: "s16_px2_last_sample_on", mask: Some(0x0000_8000_0000_0000), samples: 16, expected: 0b0100 },
    Case { name: "s16_px3_last_sample_on", mask: Some(0x8000_0000_0000_0000), samples: 16, expected: 0b1000 },

    Case { name: "s1_mixed_px0_px2_on", mask: Some(0x8000_0001_0002_0001), samples: 1, expected: 0b0101 },
    Case { name: "s4_mixed_px1_px3_on", mask: Some(0x0008_0010_0004_fff0), samples: 4, expected: 0b1010 },
    Case { name: "s8_mixed_px0_px3_on", mask: Some(0x0080_ff00_0100_0001), samples: 8, expected: 0b1001 },
    Case { name: "s16_mixed_px1_px2_high_bits_on", mask: Some(0x0000_8000_0100_0000), samples: 16, expected: 0b0110 },
];

#[test]
fn quad_bits_matches_hand_written_table() {
    let mut failures = Vec::new();
    for case in CASES {
        let mut state = State::default();
        if let Some(mask) = case.mask {
            state.set_quad_mask(mask);
        }
        let got = state.quad_bits(case.samples);
        if got != case.expected {
            failures.push(format!(
                "{} (mask={:#x?}, samples={}): got {got:#06b}, expected {:#06b}",
                case.name, case.mask, case.samples, case.expected
            ));
        }
    }
    assert!(failures.is_empty(), "quad_bits mismatches:\n{}", failures.join("\n"));
}
