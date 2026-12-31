//! Golden bytes of every pipeline key and sidecar of records pipelines: one byte of drift throws away a player's prepared pipelines in silence.

use vesuvite_gpu_abi::identity::{CacheModeBit, CacheModeSet};
use vesuvite_gpu_abi::interface::ShaderInterface;
use vesuvite_gpu_abi::records_layout::RecordsLayout;
use vesuvite_gpu_abi::{StageBindingSchema, StaticSamplerDesc};

use super::layout::{driver_key_bytes_in, driver_key_bytes_of, driver_key_text_of, kept_name_text_of};
use super::tests::shader;
use super::{checks_picks, driver_key_text, mode_of_name, of, plain_layout_of_name};
use crate::pipeline::host::GraphicsState;
use crate::pipeline::host::sidecar::{self, FragRequestKey, PreRastRequestKey, RequestKey};

const VS: &str = "1e00000000000001";
const PS: &str = "1e00000000000002";
const CS: &str = "1e00000000000003";
const CHILD: &str = "VSV_TEST_GOLDEN_KEYS";
const CHECK: &str = "VSV_CHECK_PICKS";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hash(parts: &[&[u8]]) -> [u8; 32] {
    *blake3::hash(&parts.concat()).as_bytes()
}

/// Descriptor buffers, and the same device with plain records sets.
fn modes() -> [(&'static str, CacheModeSet); 2] {
    let buffers = CacheModeSet::EMPTY.with_bit(CacheModeBit::Descbuf, true);
    [("buffers", buffers), ("plain", buffers.with_plain_records(true))]
}

/// Every key and alias of records pipelines. The build and replacement hashes of an alias move with the compiler and are not 8b's: they are read live, every other byte of its preimage is written out here or in the constants.
fn keys() -> String {
    let (build, replaced) = (crate::shader_cache::build_hash_hex(), crate::shader_replace::replace_hash());
    let g = GraphicsState::default();
    let ms = sidecar::ms_id_of_graphics(&g, false);
    let raster = vesuvite_gpu_abi::identity::RasterId::of(&g.rasterizer, &Default::default());
    let state = [raster.fill as u8, raster.depth_clip as u8, u8::from(raster.conservative)];
    let ms_bytes = [&ms.samples.to_le_bytes()[..], &ms.mask.to_le_bytes(), &[u8::from(ms.alpha_to_coverage)]].concat();
    let mut out = format!("raster {} ms {}\n", hex(&state), hex(&ms_bytes));
    let len = 16u32.to_le_bytes();
    for k_high in [0u32, 0x2d5b] {
        let under = ShaderInterface::Records { k_high };
        let graphics = [shader("vertex", VS), shader("pixel", PS)].map(|s| s.records(k_high));
        let compute = [shader("compute", CS).records(k_high)];
        let name = graphics[1].name().to_owned();
        assert_eq!(name, format!("{PS}{}", driver_key_text(under)));
        out += &format!("k={k_high:x} name{}\n", &name[16..]);
        for (label, mode) in modes() {
            let driver = driver_key_bytes_in(under, mode);
            let plain = label == "plain";
            let layout: &RecordsLayout = mode.records_layout();
            assert_eq!(driver, driver_key_bytes_of(under, layout));
            assert_eq!(driver_key_text_of(under, layout), kept_name_text_of(under, plain));
            out += &format!("k={k_high:x} {label} driver {}\n", hex(&driver));
            out += &format!("k={k_high:x} {label} kept{}\n", kept_name_text_of(under, plain));
            // Mode bits and tail, as each alias has them: written out.
            let records_bits: [u8; 3] = if plain { [0, 0, 0] } else { [2, 0, 0] };
            let own = [build.as_bytes(), &replaced[..], &records_bits[..]].concat();
            for (kind, shaders, state) in [("graphics", &graphics[..], Some(&g)), ("compute", &compute[..], None)] {
                assert_eq!(of(shaders), Some(under));
                let request = RequestKey::of_layout("key", shaders, state, false, &driver);
                out += &format!("k={k_high:x} {label} {kind} request {}\n", hex(&request.0));
                let expected = hash(&[b"vesuvite-alias-v2", &request.0, &own]);
                assert_eq!(sidecar::alias_of_pending("key", shaders, state, false, mode), expected, "alias_of_pending k={k_high:x} {label} {kind}");
            }

            let pre = PreRastRequestKey::of(&graphics, &g, &Default::default()).unwrap();
            let expected = hash(&[b"vesuvite-stage-pre-v3", &own, &len, VS.as_bytes(), &[0, 0], &state, &driver]);
            assert_eq!(sidecar::pre_stage_alias(&pre, mode), expected, "pre_stage_alias k={k_high:x} {label}");
            let frag = FragRequestKey::of(&graphics, &g, false).unwrap();
            assert_eq!(frag.ps_hash.as_deref(), Some(name.as_str()));
            let name_len = u32::try_from(name.len()).unwrap().to_le_bytes();
            let expected = hash(&[b"vesuvite-stage-frag-v3", &own, &[1], &name_len, name.as_bytes(), &[2], &len, VS.as_bytes(), &[0, 0, 0, 1], &ms_bytes, &driver]);
            assert_eq!(sidecar::frag_stage_alias(&frag, mode), expected, "frag_stage_alias k={k_high:x} {label}");

            let layout_of_plain = plain_layout_of_name(&name, mode);
            assert_eq!(layout_of_plain.is_some(), plain);
            out += &format!("k={k_high:x} {label} plain-layout {}\n", layout_of_plain.map_or_else(|| "-".into(), |d| hex(&d)));
            let expected = hash(&[b"vesuvite-stage-frag-ps-v2", &own, &[1], &name_len, name.as_bytes(), layout_of_plain.as_ref().map_or(&[][..], |d| d)]);
            assert_eq!(sidecar::frag_ps_alias(Some(&name), mode), expected, "frag_ps_alias(Some) k={k_high:x} {label}");
            // No name has no records mark: the lists' mode, which keeps the descriptor buffer bit on a plain device too, and no layout.
            assert_eq!(plain_layout_of_name("", mode), None);
            assert_eq!(mode_of_name("", mode).bits(), 2);
            let expected = hash(&[b"vesuvite-stage-frag-ps-v2", build.as_bytes(), &replaced, &[2, 0, 0], &[0]]);
            assert_eq!(sidecar::frag_ps_alias(None, mode), expected, "frag_ps_alias(None) k={k_high:x} {label}");
        }
    }
    out
}

/// Printed by one run at 43ca1075f706edb58c918b38913fd6be26ef38e9 and read field by field against `interface/layout.rs` and `host/sidecar.rs`.
const KEYS: &str = r"raster 020100 ms 010000000100000000
k=0 name records 4c2366c1c7341018
k=0 buffers driver 6c6172702d7265636f726473000000000ee19d0358a13d9baac49167bf289f6dd92f9e2972ba9b0be5f445a544940161ca110acb55084d7c947daee7b54ed7f0bb318c1777cb17b8b3dc52c15183b3b6
k=0 buffers kept records 4c2366c1c7341018
k=0 buffers graphics request 42a7d0f17b045d8a191421b9bbdb118f253fa7b3297c3175c803bbb0092ea952
k=0 buffers compute request 7a0f43d241ed3987dd5057a668ced20209dcd562586b6ab89af922b9e88a1a2a
k=0 buffers plain-layout -
k=0 plain driver 6c6172702d7265636f726473000000000ee19d0358a13d9baac49167bf289f6dd92f9e2972ba9b0be5f445a544940161d9527a1855e32d0f05f9ee1d5144a8a65d5e428c373c5516005e6bfbaa5c1f25
k=0 plain kept records be47fd1a1ce6130d
k=0 plain graphics request f9c2df05bf07035ba26e9eb73ef895aa3bb3ddae03135095348abaf2008e6363
k=0 plain compute request 783d08eb6d0d71e5500e9c57dc00f0fbb61473a34a61d188fe97364191907405
k=0 plain plain-layout d9527a1855e32d0f05f9ee1d5144a8a65d5e428c373c5516005e6bfbaa5c1f25
k=2d5b name records a10c075e2579b7ae
k=2d5b buffers driver 6c6172702d7265636f7264735b2d00000ee19d0358a13d9baac49167bf289f6dd92f9e2972ba9b0be5f445a54494016161da9c7b85569f96d0e85ad93b59f082f183e780e32ba454e41109d47c886079
k=2d5b buffers kept records a10c075e2579b7ae
k=2d5b buffers graphics request b093918af374a5aad9392a957ba10ed50ee8d8d8077f123cfe076429d03af1b1
k=2d5b buffers compute request b5cf48265b74dd95c1105232c4da7045c9c9e112517066e34aa9bda9e2eac487
k=2d5b buffers plain-layout -
k=2d5b plain driver 6c6172702d7265636f7264735b2d00000ee19d0358a13d9baac49167bf289f6dd92f9e2972ba9b0be5f445a5449401614c1696356f89f787471e1c553abfe78b85b2d297fff178c2739d959372404739
k=2d5b plain kept records b8b6d38be7a91f23
k=2d5b plain graphics request 364129471302818625da456f91d67d02ce11a456c970ccbbc2176538de8fd0af
k=2d5b plain compute request 39cfceecbb9c5f63ce83018155956e4f7b3373200257ee212b903f2eb81f5b2a
k=2d5b plain plain-layout d9527a1855e32d0f05f9ee1d5144a8a65d5e428c373c5516005e6bfbaa5c1f25
";
const KEYS_CHECKING_PICKS: &str = r"raster 020100 ms 010000000100000000
k=0 name records 20ceee589620ff5a
k=0 buffers driver 6c6172702d7265636f726473000000000ee19d0358a13d9baac49167bf289f6dd92f9e2972ba9b0be5f445a544940161636865636b73207069636b73ca110acb55084d7c947daee7b54ed7f0bb318c1777cb17b8b3dc52c15183b3b6
k=0 buffers kept records 20ceee589620ff5a
k=0 buffers graphics request dabfb4d4bd933e04356971ab4e76e6a1ba968253b83bb25435843754ba74d091
k=0 buffers compute request 1d140f2c309ae415b0cf4a38bfa8423317fcfe0aab1d34bd95680f702cbfef3b
k=0 buffers plain-layout -
k=0 plain driver 6c6172702d7265636f726473000000000ee19d0358a13d9baac49167bf289f6dd92f9e2972ba9b0be5f445a544940161636865636b73207069636b73d9527a1855e32d0f05f9ee1d5144a8a65d5e428c373c5516005e6bfbaa5c1f25
k=0 plain kept records 95d706480b6596a6
k=0 plain graphics request d97545438f5299cab27f2da4663bfe43c69641c423f4ab6c49db6264636d2703
k=0 plain compute request 714daaa2c29dfbc00584b26557d00393ba91d03660b28cc4527b7c426cff0f27
k=0 plain plain-layout d9527a1855e32d0f05f9ee1d5144a8a65d5e428c373c5516005e6bfbaa5c1f25
k=2d5b name records b95b337a67cf28dd
k=2d5b buffers driver 6c6172702d7265636f7264735b2d00000ee19d0358a13d9baac49167bf289f6dd92f9e2972ba9b0be5f445a544940161636865636b73207069636b7361da9c7b85569f96d0e85ad93b59f082f183e780e32ba454e41109d47c886079
k=2d5b buffers kept records b95b337a67cf28dd
k=2d5b buffers graphics request d5a16efb419e0a01bc3da0d1349c4904718ca285745f72cb794e83ce0e454d9e
k=2d5b buffers compute request 0b50944d1361a2394fd9f535fd1bb2e8943154f39674329b53d66f9d09abf4eb
k=2d5b buffers plain-layout -
k=2d5b plain driver 6c6172702d7265636f7264735b2d00000ee19d0358a13d9baac49167bf289f6dd92f9e2972ba9b0be5f445a544940161636865636b73207069636b734c1696356f89f787471e1c553abfe78b85b2d297fff178c2739d959372404739
k=2d5b plain kept records 8142f8e2d9d089ce
k=2d5b plain graphics request e4ab99a8e024cc8982f85b8b922e7d84e0e5fd01336d3112d5ab6c4fe7d873bf
k=2d5b plain compute request e4c596e7a6c74bc9b85298879d88c4623789549a6f0e6988892bc4921ac559bb
k=2d5b plain plain-layout d9527a1855e32d0f05f9ee1d5144a8a65d5e428c373c5516005e6bfbaa5c1f25
";

#[test]
fn the_keys_and_aliases_of_records_pipelines_keep_their_bytes() {
    let name = "pipeline::interface::golden_tests::the_keys_and_aliases_of_records_pipelines_keep_their_bytes";
    for check in ["0", "1"] {
        // The check of picks is read once a process.
        let in_child = crate::test_child::run_in_isolated_child_with(CHILD, name, |command| {
            command.env(CHECK, check);
        });
        if in_child {
            // By what the parent set, never by what the switch came to.
            let set = std::env::var(CHECK).expect("set by the parent");
            assert_eq!(checks_picks(ShaderInterface::Records { k_high: 0 }), set == "1", "{CHECK}={set}");
            assert_eq!(keys(), if set == "1" { KEYS_CHECKING_PICKS } else { KEYS }, "{CHECK}={set}");
            return;
        }
    }
}

fn schema(k_high: u32) -> StageBindingSchema {
    let sampler = StaticSamplerDesc {
        filter: 0x15,
        address_u: 1,
        address_v: 2,
        address_w: 3,
        mip_lod_bias: -0.5,
        max_anisotropy: 8,
        comparison_func: 4,
        border_color: 2,
        min_lod: 0.25,
        max_lod: 12.75,
        shader_register: 5,
        register_space: 6,
        shader_visibility: 7,
    };
    StageBindingSchema {
        interface: Some(ShaderInterface::Records { k_high }),
        user_data_dwords: 19,
        uses_bda_user_data: true,
        root_cbv_slots: vec![0, 2],
        root_srv_slots: vec![1],
        root_uav_slots: vec![3],
        rtas_slots: vec![9],
        uses_rt_instances: true,
        static_samplers: vec![sampler],
    }
}

/// As [`KEYS`]; the sidecar holds no cache mode and no check of picks.
const SIDECAR_K0: &str = "0301110000000001000000ffffffff08000000040000000100000001000000030700000000130000000200000000000000020000000100000001000000010000000300000001000000090000000100000015000000010000000200000003000000000000bf0800000004000000020000000000803e00004c41050000000600000007000000010000002222222222222222222222222222222222222222222222222222222222222222ae92ebe08b4b3ca8741bdf96b9803297686f9e00371dcb2b120714a482f3656c";
const SIDECAR_K2D5B: &str = "0301110000000001000000ffffffff0800000004000000010000000100000003075b2d0000130000000200000000000000020000000100000001000000010000000300000001000000090000000100000015000000010000000200000003000000000000bf0800000004000000020000000000803e00004c41050000000600000007000000010000002222222222222222222222222222222222222222222222222222222222222222c1fcf9a7760b6d3b8b3df11013b6aa1378bcffdc2f0c8e8ae29248db76c8f6e6";

fn bytes(text: &str) -> Vec<u8> {
    (0..text.len()).step_by(2).map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap()).collect()
}

fn sidecar_of(k_high: u32) -> sidecar::PipelineSidecar {
    sidecar::from_compute_stage(&schema(k_high), Some([8, 4, 1]), vec![[0x22; 32]])
}

#[test]
fn an_encoded_sidecar_keeps_its_bytes_and_decodes_to_what_went_in() {
    let made = [0, 0x2d5b].map(|k| sidecar::encode_bound(&[0x11; 32], &sidecar_of(k), &[[0x33; 32]]));
    assert_eq!(made.each_ref().map(|b| hex(b)), [SIDECAR_K0, SIDECAR_K2D5B].map(str::to_owned));
    assert_ne!(SIDECAR_K0, SIDECAR_K2D5B);
    for (k_high, pinned) in [(0, SIDECAR_K0), (0x2d5b, SIDECAR_K2D5B)] {
        let decoded = sidecar::decode(&bytes(pinned)).expect("the pinned sidecar");
        assert!(decoded.has_valid_evidence(&[0x11; 32], &[[0x33; 32]]));
        assert_eq!(decoded, sidecar::PipelineSidecar { evidence: decoded.evidence, ..sidecar_of(k_high) });
    }
}

/// One an older build left of a pipeline on slot lists.
#[test]
fn a_sidecar_without_the_records_mark_is_refused() {
    let mut old = bytes(SIDECAR_K0);
    old.truncate(old.len() - 32);
    old[0] = sidecar::encode(&sidecar_of(0))[0];
    // Version, kind, flags, 6 words and the stage count stand before the stage's tag and flags.
    let flags = 3 + 6 * 4 + 4 + 1;
    assert_eq!(old[flags], 0b111, "rt instances, bda user data, records");
    old[flags] = 0b011;
    old.drain(flags + 1..flags + 5);
    assert!(sidecar::decode(&old).is_none());
}
