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

/// Pinned golden bytes after the `vesuvite-*` domain rename, verified field by field against `interface/layout.rs` and `host/sidecar.rs`.
const KEYS: &str = r"raster 020100 ms 010000000100000000
k=0 name records c43a3a0c4901dc3a
k=0 buffers driver 76657375766974652d7265636f7264730000000021e069702ea9f481d01c16ac8595b7b1e711211382d9672550031da51b7fbcd8a069d992b03db39f59e1f7e1ef552f195baf6b6d5a82dba284892f9c1e3b35e4
k=0 buffers kept records c43a3a0c4901dc3a
k=0 buffers graphics request 44493bb20509b7440f313d6fdf85ae7c79dc2216a4d6540abfe9d8f1e4618964
k=0 buffers compute request 2717de06e40e9667511c616c7909f1d2e08353733c8cc76c68148ee89d59147c
k=0 buffers plain-layout -
k=0 plain driver 76657375766974652d7265636f7264730000000021e069702ea9f481d01c16ac8595b7b1e711211382d9672550031da51b7fbcd8640471ec8f820c0f468c1bafca0fa2ea569fbb1c89a403341392299ba90135a0
k=0 plain kept records 082e56ef19ff565b
k=0 plain graphics request 762647a4804625ccbaa2eb398e7d44c385e0cf0dc2aa25c4cbc6650772ba06c2
k=0 plain compute request 194ff7b93364024899a3f16db8b61cf9e88b9e01c0485fa0c769fb77ca194812
k=0 plain plain-layout 640471ec8f820c0f468c1bafca0fa2ea569fbb1c89a403341392299ba90135a0
k=2d5b name records c2fe8fc1ccbfd6d3
k=2d5b buffers driver 76657375766974652d7265636f7264735b2d000021e069702ea9f481d01c16ac8595b7b1e711211382d9672550031da51b7fbcd8ea68c1545ac99faed32647085a5cb4f416861bb235027e813eae93f6b8e12a7c
k=2d5b buffers kept records c2fe8fc1ccbfd6d3
k=2d5b buffers graphics request 446fe55400aea1fdb98cbe8c9d882a29b3e43c7c2f30db7ff93c47ead46cbc8b
k=2d5b buffers compute request 510570dd2c5b4eeac054858773f7c74e21cbbc60417b1740a222914dcf4d4fe5
k=2d5b buffers plain-layout -
k=2d5b plain driver 76657375766974652d7265636f7264735b2d000021e069702ea9f481d01c16ac8595b7b1e711211382d9672550031da51b7fbcd8f0f9fb8f6d620bbab0b23bb8e9bd162eed2c025b59d4a2618b9858eb1ce9f1de
k=2d5b plain kept records 9ab9e49f2b42cbca
k=2d5b plain graphics request 8eb16c4a78ac29d917528842b9807791eec00b3ec3c0a9faf1101e1ddc994d0a
k=2d5b plain compute request d21c75f6366cd19a426380a0ad9df47dfb2e478667f1dc4c33fa259df489ece7
k=2d5b plain plain-layout 640471ec8f820c0f468c1bafca0fa2ea569fbb1c89a403341392299ba90135a0
";
const KEYS_CHECKING_PICKS: &str = r"raster 020100 ms 010000000100000000
k=0 name records 7a8c5384a30dfcff
k=0 buffers driver 76657375766974652d7265636f7264730000000021e069702ea9f481d01c16ac8595b7b1e711211382d9672550031da51b7fbcd8636865636b73207069636b73a069d992b03db39f59e1f7e1ef552f195baf6b6d5a82dba284892f9c1e3b35e4
k=0 buffers kept records 7a8c5384a30dfcff
k=0 buffers graphics request f101294b9f2eb72261e484a9b0b48e072fc6bc920ca5376d9fb4ad883b280005
k=0 buffers compute request 07481f71b29c4c6ff7ddf4e24ad33a3c89dd1fe75c19516321a9fa1b06f04ae2
k=0 buffers plain-layout -
k=0 plain driver 76657375766974652d7265636f7264730000000021e069702ea9f481d01c16ac8595b7b1e711211382d9672550031da51b7fbcd8636865636b73207069636b73640471ec8f820c0f468c1bafca0fa2ea569fbb1c89a403341392299ba90135a0
k=0 plain kept records bd8ce912121b1c61
k=0 plain graphics request 27c82709cd73c165da96e76707b9156d762ae780141db77aba8d34e955611088
k=0 plain compute request 80c5a6ec45587ada164c5d6ba3bbcb5b5cbb6da8abb7bfaa68b413a238a57e7d
k=0 plain plain-layout 640471ec8f820c0f468c1bafca0fa2ea569fbb1c89a403341392299ba90135a0
k=2d5b name records 0507b992a3256847
k=2d5b buffers driver 76657375766974652d7265636f7264735b2d000021e069702ea9f481d01c16ac8595b7b1e711211382d9672550031da51b7fbcd8636865636b73207069636b73ea68c1545ac99faed32647085a5cb4f416861bb235027e813eae93f6b8e12a7c
k=2d5b buffers kept records 0507b992a3256847
k=2d5b buffers graphics request ae617c2a77219f1f8a78829e5631e36dd514adf5099c93d37b2d19a5c66a64ec
k=2d5b buffers compute request 2b830268c314317d8a96965df7ffc3efb12a0e3d136c2b8412baf978a3d42030
k=2d5b buffers plain-layout -
k=2d5b plain driver 76657375766974652d7265636f7264735b2d000021e069702ea9f481d01c16ac8595b7b1e711211382d9672550031da51b7fbcd8636865636b73207069636b73f0f9fb8f6d620bbab0b23bb8e9bd162eed2c025b59d4a2618b9858eb1ce9f1de
k=2d5b plain kept records 5bfea80c16af69ae
k=2d5b plain graphics request e53e42ec3561c666d72395d50cf7d3aca47339f54c5892fd1d9cd9040e1c8bd2
k=2d5b plain compute request d531ea8d9c5736c68c7acd48350d0e27befcca2c4cc74e7b07c9729c61e131f4
k=2d5b plain plain-layout 640471ec8f820c0f468c1bafca0fa2ea569fbb1c89a403341392299ba90135a0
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
const SIDECAR_K0: &str = "0301110000000001000000ffffffff08000000040000000100000001000000030700000000130000000200000000000000020000000100000001000000010000000300000001000000090000000100000015000000010000000200000003000000000000bf0800000004000000020000000000803e00004c410500000006000000070000000100000022222222222222222222222222222222222222222222222222222222222222225dff71b42414f08a18b59eeda02c890e69c3fb34db958ce7c17c350b1034d969";
const SIDECAR_K2D5B: &str = "0301110000000001000000ffffffff0800000004000000010000000100000003075b2d0000130000000200000000000000020000000100000001000000010000000300000001000000090000000100000015000000010000000200000003000000000000bf0800000004000000020000000000803e00004c410500000006000000070000000100000022222222222222222222222222222222222222222222222222222222222222224e090e5e3ee4f98802393829e910cec7a0e9d996433a8140150a075ea79442aa";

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
