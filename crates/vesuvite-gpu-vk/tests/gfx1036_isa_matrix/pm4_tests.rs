use super::drm_bo::DeviceIdentity;
use super::pm4::*;
use super::types::*;

fn device() -> DeviceIdentity {
    DeviceIdentity {
        render_node: Default::default(),
        pci_bdf: String::new(),
        driver_major: 0,
        driver_minor: 0,
        device_id: 0x164e,
        family: 149,
        external_rev: 0,
        ring: 0,
        ib_start_alignment: 256,
        ib_size_alignment: 8,
        num_se: 2,
        num_sa_per_se: 2,
        cu_bitmap: [[3, 4, 0, 0], [5, 6, 0, 0], [0; 4], [0; 4]],
    }
}

fn launch(wave: Wave) -> Launch {
    Launch {
        guest_wave: wave,
        threads: [64, 1, 1],
        groups: [1, 2, 3],
        vgpr_count: 9,
        sgpr_count: 16,
        lds_bytes: 513,
        user_sgpr_count: 16,
        float_mode: RAW_FLOAT_MODE,
        dx10_clamp: RAW_DX10_CLAMP,
        ieee_mode: RAW_IEEE_MODE,
    }
}

#[test]
fn complete_compute_ib_and_wave_bit() {
    let dispatch = |wave| {
        encode_dispatch(
            &device(),
            0xab12_3456_7800,
            &launch(wave),
            std::array::from_fn(|i| i as u32),
        )
        .unwrap()
    };
    let mut expected = vec![
        0xc006_7602,
        0x204,
        0,
        0,
        0,
        64,
        1,
        1,
        0xc002_7602,
        0x20c,
        0x1234_5678,
        0xab,
        0xc002_7602,
        0x212,
        0xe02c_0001,
        0x1_0020,
        0xc006_7602,
        0x215,
        0,
        0x40003,
        0x60005,
        0,
        0,
        0,
        0xc001_7602,
        0x228,
        0,
        0xc010_7602,
        0x240,
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        0xc003_1502,
        1,
        2,
        3,
        0x8045,
    ];
    expected.extend([0xffff_1000; 6]);
    assert_eq!(dispatch(Wave::W32), expected);
    expected[14] = 0xe02c_0002;
    expected[49] ^= 1 << 15;
    assert_eq!(dispatch(Wave::W64), expected);
}

#[test]
fn vgpr_and_lds_rounding_and_limits() {
    for (wave, block, max_blocks) in [(Wave::W32, 8u16, 32u16), (Wave::W64, 4, 64)] {
        let mut l = launch(wave);
        for (count, bits) in [
            (1u16, 0u32),
            (block, 0),
            (block + 1, 1),
            (max_blocks * block, u32::from(max_blocks) - 1),
        ] {
            l.vgpr_count = count;
            assert_eq!(resource_registers(&l).unwrap()[0] & 63, bits);
        }
        for count in [0, max_blocks * block + 1, 512] {
            l.vgpr_count = count;
            assert!(resource_registers(&l).is_err());
        }
    }
    let mut l = launch(Wave::W32);
    for (bytes, blocks) in [(0, 0), (1, 1), (512, 1), (513, 2), (65536, 128)] {
        l.lds_bytes = bytes;
        assert_eq!(resource_registers(&l).unwrap()[1] >> 15, blocks);
    }
    l.lds_bytes += 1;
    assert!(resource_registers(&l).is_err());
    l.lds_bytes = 0;
    l.user_sgpr_count = 17;
    assert!(resource_registers(&l).is_err());
}

#[test]
fn invalid_masks_addresses_and_packets_are_rejected() {
    let mut d = device();
    d.cu_bitmap[1][1] = 0x10000;
    assert!(cu_masks(&d).is_err());
    d.cu_bitmap = [[0; 4]; 4];
    assert!(cu_masks(&d).is_err());
    for va in [0x1010, 1 << 48] {
        assert!(encode_dispatch(&device(), va, &launch(Wave::W32), [0; 16]).is_err());
    }
    assert!(pkt3(NOP, 0).is_err());
    assert!(pkt3(NOP, 0x4000).is_err());
    assert!(pkt3(NOP, 0x4001).is_err());
    assert_eq!(pkt3(NOP, 0x3fff).unwrap(), 0xfffe_1002);
    assert_eq!(pkt3(SET_SH_REG, 0x4000).unwrap(), 0xffff_7602);
}

#[test]
fn single_word_nops_cover_every_padding_boundary() {
    for deficit in [0, 1, 2, 7] {
        let mut words = vec![0x55; 8 - deficit];
        pad_ib(&mut words, 8).unwrap();
        assert_eq!(words.len(), 8);
        assert_eq!(&words[..8 - deficit], &vec![0x55; 8 - deficit]);
        assert_eq!(&words[8 - deficit..], &vec![0xffff_1000; deficit]);
    }
}
