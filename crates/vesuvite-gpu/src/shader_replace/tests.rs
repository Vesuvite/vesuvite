#[test]
fn replacement_folder_is_looked_for_beside_the_exe_then_in_both_build_tree_layouts() {
    use std::path::Path;
    let repo = Path::new("repo");
    let target = repo.join("target");
    // `cargo build --release -p vesuvite`: target\release\vesuvite.exe, and build.rs
    // writes target\shader-replace, one level up.
    let plain = target.join("release");
    assert_eq!(
        super::candidates(&plain),
        vec![
            plain.join(super::FOLDER_NAME),
            target.join(super::FOLDER_NAME),
            repo.join(super::FOLDER_NAME),
        ]
    );
    // `--target x86_64-pc-windows-msvc`: target\<target>\release\vesuvite.exe,
    // two levels up, as before.
    let explicit = target.join("x86_64-pc-windows-msvc").join("release");
    assert_eq!(super::candidates(&explicit)[2], target.join(super::FOLDER_NAME));
}

#[test]
fn folder_name_separates_diagnostics_and_release_builds() {
    #[cfg(not(feature = "diagnostics"))]
    assert_eq!(super::FOLDER_NAME, "shader-replace-spv");
    #[cfg(feature = "diagnostics")]
    assert_eq!(super::FOLDER_NAME, "shader-replace-spv-diag");
}

#[test]
fn replacement_hash_uses_inline_u64_and_preserves_filename_format() {
    assert_eq!(
        std::mem::size_of::<super::ReplacementHash>(),
        std::mem::size_of::<u64>()
    );
    let hash = super::ReplacementHash::parse("191ecaed66eea3b1").unwrap();
    assert_eq!(hash.0, 0x191ecaed66eea3b1);

    assert!(super::ReplacementHash::parse("191ECAED66EEA3B1").is_none());
    assert!(super::ReplacementHash::parse("191ecaed66eea3").is_none());
    assert!(super::ReplacementHash::parse("191ecaed66eea3bZ").is_none());
    let (parsed, stage, _) = super::key("191ecaed66eea3b1.compute.dxil", ".dxil").unwrap();
    assert_eq!(super::ReplacementHash::parse(&parsed), Some(hash));
    assert_eq!(stage, "compute");
    assert!(super::key("191ECAED66EEA3B1.compute.dxil", ".dxil").is_none());
}

fn empty_host_shader(stage: vesuvite_shader::HwStage) -> vesuvite_shader::emit::HostShader {
    vesuvite_shader::emit::HostShader {
        stage,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0; 2],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
    }
}

fn spv_words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn spv_with_caps(caps: &[u32]) -> Vec<u8> {
    let mut words = Vec::with_capacity(5 + caps.len() * 2);
    words.extend_from_slice(&[super::SPIRV_MAGIC, 0x0001_0600, 0, 16, 0]);
    for &cap in caps {
        words.push((2 << 16) | u32::from(vesuvite_shader::emit_spirv::types::op::CAPABILITY));
        words.push(cap);
    }
    spv_words_to_bytes(&words)
}

fn caps_with(read: bool, write: bool) -> vesuvite_gpu_abi::DeviceCapabilities {
    vesuvite_gpu_abi::DeviceCapabilities {
        storage_image_read_without_format: read,
        storage_image_write_without_format: write,
        ..Default::default()
    }
}

fn dummy_file_with_bytes(
    bytes: Vec<u8>,
    required_static_samplers: Vec<u32>,
    interface: Option<super::Interface>,
) -> super::File {
    super::File {
        path: std::path::PathBuf::from("e4a9f58e3acfcf7b.compute.spv"),
        bytes,
        views: Vec::new(),
        heap: false,
        interface,
        user_reads: Default::default(),
        required_static_samplers,
        uses_strides: false,
        od: None,
        pf: None,
        records: super::records::Forms::default(),
    }
}

fn dummy_file(
    required_static_samplers: Vec<u32>,
    interface: Option<super::Interface>,
) -> super::File {
    dummy_file_with_bytes(spv_with_caps(&[]), required_static_samplers, interface)
}

#[test]
fn spirv_static_sampler_scanner_extracts_stage_sampler_bindings() {
    let words = vec![
        super::SPIRV_MAGIC,
        0x0001_0600,
        0,
        32,
        0,
        (4 << 16) | 71, 10, 34, 0,
        (4 << 16) | 71, 10, 33, 0,
        (4 << 16) | 71, 11, 34, 1,
        (4 << 16) | 71, 11, 33, 2,
        (4 << 16) | 71, 12, 34, 1,
        (4 << 16) | 71, 12, 33, 0,
        (4 << 16) | 71, 13, 34, 1,
        (4 << 16) | 71, 13, 33, 0,
        (4 << 16) | 71, 14, 34, 2,
        (4 << 16) | 71, 14, 33, 0,
        (4 << 16) | 71, 15, 34, 2,
        (4 << 16) | 71, 15, 33, 3,
    ];
    assert_eq!(super::required_static_samplers(&words, vesuvite_shader::HwStage::Cs), vec![0, 2]);
    assert_eq!(super::required_static_samplers(&words, vesuvite_shader::HwStage::Vs), vec![0, 2]);
    assert_eq!(super::required_static_samplers(&words, vesuvite_shader::HwStage::Ms), vec![0, 2]);
    assert_eq!(super::required_static_samplers(&words, vesuvite_shader::HwStage::Ps), vec![0, 3]);
}

#[test]
fn apply_refuses_replacement_when_required_static_sampler_is_missing() {
    let file = dummy_file(vec![0], None);
    let mut host = empty_host_shader(vesuvite_shader::HwStage::Cs);
    host.half_accesses = 7;
    assert!(super::apply_file("e4a9f58e3acfcf7b", "compute", &file, &mut host).is_none());
    assert!(host.static_samplers.is_empty());
    assert_eq!(host.half_accesses, 7);
}

#[test]
fn sampler_only_interface_augments_translated_host_without_skipping_translation() {
    let path = std::env::temp_dir().join(format!(
        "vesuvite-e4a9f58e3acfcf7b-{}.compute.interface",
        std::process::id()
    ));
    std::fs::write(&path, "# decal sampler\nsampler 0 00000092 00c00000 14500000 00000000\n").unwrap();
    let iface = super::read_interface(&path).expect("valid sampler-only interface");
    let _ = std::fs::remove_file(&path);
    assert!(!iface.is_standalone());

    let file = dummy_file(vec![0], Some(iface));
    let native = vesuvite_shader::NativeProgram {
        stage: vesuvite_shader::HwStage::Cs,
        wave64: true,
        vgprs: 0,
        layout: Vec::new(),
        used: Vec::new(),
        io: vesuvite_shader::native::StageIo::None,
        code: Vec::new(),
    };
    assert!(super::without_translation_file("e4a9f58e3acfcf7b", "compute", &file, &native).is_none());

    let mut host = empty_host_shader(vesuvite_shader::HwStage::Cs);
    assert!(super::apply_file("e4a9f58e3acfcf7b", "compute", &file, &mut host).is_some());
    let expected_words = [0x0000_0092, 0x00c0_0000, 0x1450_0000, 0x0000_0000];
    assert_eq!(host.samplers, vec![expected_words]);
    assert_eq!(host.static_samplers, vec![vesuvite_shader::emit::StaticSampler::from_words(expected_words)]);

    let standalone = super::Interface {
        standalone: true,
        strides: true,
        samplers: vec![(expected_words, false)],
        ..Default::default()
    };
    assert!(standalone.is_standalone());
    let standalone_file = dummy_file(vec![0], Some(standalone));
    let built = super::without_translation_file("e4a9f58e3acfcf7b", "compute", &standalone_file, &native)
        .expect("standalone interface builds host shader");
    assert_eq!(built.static_samplers.len(), 1);
}

fn sources_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace")
}

fn ud(index: u32, slot: u8, root: vesuvite_shader::RootType, dword: u32) -> vesuvite_shader::emit::UserData {
    vesuvite_shader::emit::UserData { index, slot, root, dword }
}

#[test]
fn a_v2_translation_binds_02737aba_with_the_host_words_its_sidecar_pins() {
    use vesuvite_shader::RootType::{Other, Table};
    let path = sources_dir().join("02737aba304c298a.compute.interface");
    let iface = super::read_interface(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(!iface.is_standalone());
    let file = dummy_file(Vec::new(), Some(iface));
    let mut host = empty_host_shader(vesuvite_shader::HwStage::Cs);
    host.user_data = vec![ud(4, 0, Table, 0), ud(5, 1, Table, 0), ud(6, 1, Other(257), 0), ud(7, 1, Other(258), 0)];
    assert!(super::apply_file_with_caps("02737aba304c298a", "compute", &file, &mut host, None).is_some());
    assert_eq!(
        host.user_data,
        vec![
            ud(4, 0, Table, 0),
            ud(5, 1, Table, 0),
            ud(6, 0, Other(vesuvite_shader::emit::USER_GROUP_BASE), 0),
            ud(7, 1, Other(vesuvite_shader::emit::USER_VIEW_ADDRESS), 0),
            ud(8, 1, Other(vesuvite_shader::emit::USER_VIEW_ADDRESS + 1), 0),
            ud(9, 0, Other(vesuvite_shader::emit::USER_MEMORY_BASE), 0),
        ]
    );
}

#[test]
fn every_host_word_kind_parses_and_a_bad_line_is_refused() {
    use vesuvite_shader::RootType::Other;
    use vesuvite_shader::emit::{USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
    let rtas = vesuvite_shader::emit::sites::USER_RTAS;
    let f = super::parse_interface(
        "user 9 memory-base\nuser 10 view-address 1 32\nuser 11 view-address-hi 1 32\nuser 12 view-bias 3\n\
         user 13 group-base\nuser 14 structure 2 1 48 # a view\nuser 15 quad-mask\n",
    )
    .unwrap();
    assert!(!f.is_standalone());
    assert_eq!(
        f.user,
        vec![
            ud(9, 0, Other(USER_MEMORY_BASE), 0),
            ud(10, 1, Other(USER_VIEW_ADDRESS), 32),
            ud(11, 1, Other(USER_VIEW_ADDRESS + 1), 32),
            ud(12, 3, Other(USER_VIEW_BIAS), 0),
            ud(13, 0, Other(USER_GROUP_BASE), 0),
            ud(14, 1, Other(rtas + 2), 48),
            ud(15, 0, Other(USER_QUAD_MASK), 0),
        ]
    );
    assert!(super::parse_interface("standalone\nstrides\n").unwrap().is_standalone());
    for (bad, why) in [
        ("user 6 group-base\nuser 6 memory-base\n", "declared twice"),
        ("user 6 group-base\nuser 7 group-base\n", "declared twice"),
        ("strides\n", "without `standalone`"),
        ("user 6 view-address 1\n", "not a host word"),
        ("user 6 structure 4 1 8\n", "structure view 4"),
        ("user x group-base\n", "not a decimal"),
        ("user 6 view-bias 300\n", "root parameter"),
    ] {
        let err = super::parse_interface(bad).expect_err(bad);
        assert!(err.contains(why), "{bad:?}: {err}");
    }
}

#[test]
fn bound_user_data_keeps_console_words_drops_the_translations_host_words_and_checks_reads() {
    use vesuvite_shader::RootType::{Constants, Other, Table};
    let translation = [ud(4, 0, Table, 0), ud(5, 2, Constants, 1), ud(6, 1, Other(257), 0), ud(7, 1, Other(258), 0)];
    let reads = |r: &[u32]| r.iter().copied().collect::<std::collections::BTreeSet<u32>>();
    let none = super::bind_user_data(&translation, None, &reads(&[4, 5])).unwrap();
    assert_eq!(none, vec![ud(4, 0, Table, 0), ud(5, 2, Constants, 1)]);
    let iface = super::parse_interface("user 8 view-address 1 0\nuser 6 group-base\n").unwrap();
    let bound = super::bind_user_data(&translation, Some(&iface), &reads(&[4, 6, 8])).unwrap();
    assert_eq!(bound, vec![ud(4, 0, Table, 0), ud(5, 2, Constants, 1), ud(6, 0, Other(260), 0), ud(8, 1, Other(257), 0)]);
    let unbound = super::bind_user_data(&translation, Some(&iface), &reads(&[7])).unwrap_err();
    assert!(unbound.contains("[7]"), "{unbound}");
    let clash = super::parse_interface("user 5 group-base\n").unwrap();
    let err = super::bind_user_data(&translation, Some(&clash), &reads(&[])).unwrap_err();
    assert!(err.contains("dword 5 is the console's"), "{err}");
}

#[test]
fn a_translation_shaped_host_cannot_lend_its_host_words_to_a_replacement() {
    use vesuvite_shader::RootType::{Other, Table};
    let mut file = dummy_file(Vec::new(), None);
    file.user_reads = [4, 6].into_iter().collect();
    let mut host = empty_host_shader(vesuvite_shader::HwStage::Cs);
    host.user_data = vec![ud(4, 0, Table, 0), ud(6, 1, Other(257), 0)];
    let before = host.clone();
    assert!(super::apply_file_with_caps("02737aba304c298a", "compute", &file, &mut host, None).is_none());
    assert_eq!(host, before);
    file.interface = Some(super::parse_interface("user 6 group-base\n").unwrap());
    assert!(super::apply_file_with_caps("02737aba304c298a", "compute", &file, &mut host, None).is_some());
    assert_eq!(host.user_data, vec![ud(4, 0, Table, 0), ud(6, 0, Other(vesuvite_shader::emit::USER_GROUP_BASE), 0)]);
}

#[test]
fn a_standalone_interface_binds_the_layout_and_its_host_words_and_checks_reads() {
    let native = vesuvite_shader::NativeProgram {
        stage: vesuvite_shader::HwStage::Cs,
        wave64: true,
        vgprs: 0,
        layout: vec![vesuvite_shader::RootParam {
            root: vesuvite_shader::RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 0,
        }],
        used: Vec::new(),
        io: vesuvite_shader::native::StageIo::None,
        code: Vec::new(),
    };
    let iface = super::parse_interface("standalone\nuser 7 group-base\n").unwrap();
    let mut file = dummy_file(Vec::new(), Some(iface));
    file.user_reads = [4, 7].into_iter().collect();
    let host = super::without_translation_file("0e64f14fae060d04", "compute", &file, &native).expect("standalone");
    assert_eq!(
        host.user_data,
        vec![
            ud(4, 0, vesuvite_shader::RootType::Table, 0),
            ud(7, 0, vesuvite_shader::RootType::Other(vesuvite_shader::emit::USER_GROUP_BASE), 0)
        ]
    );
    file.user_reads.insert(8);
    assert!(super::without_translation_file("0e64f14fae060d04", "compute", &file, &native).is_none());
}

fn inst(out: &mut Vec<u32>, op: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | op);
    out.extend_from_slice(operands);
}

/// `cbuffer : register(b0, space0) { uint4 ud[4]; }`, ids 1..12, then `body` in a function.
fn user_data_module(body: impl FnOnce(&mut Vec<u32>)) -> Vec<u32> {
    let mut w = vec![super::SPIRV_MAGIC, 0x0001_0600, 0, 64, 0];
    inst(&mut w, 71, &[7, 34, 0]);
    inst(&mut w, 71, &[7, 33, 100]);
    inst(&mut w, 71, &[4, 6, 16]);
    inst(&mut w, 72, &[5, 0, 35, 0]);
    inst(&mut w, 21, &[1, 32, 0]);
    inst(&mut w, 23, &[2, 1, 4]);
    inst(&mut w, 43, &[1, 3, 4]);
    inst(&mut w, 28, &[4, 2, 3]);
    inst(&mut w, 30, &[5, 4]);
    inst(&mut w, 32, &[6, 2, 5]);
    inst(&mut w, 59, &[6, 7, 2]);
    inst(&mut w, 32, &[8, 2, 2]);
    inst(&mut w, 43, &[1, 9, 0]);
    inst(&mut w, 43, &[1, 10, 1]);
    inst(&mut w, 43, &[1, 11, 2]);
    inst(&mut w, 32, &[12, 2, 1]);
    inst(&mut w, 54, &[1, 50, 0, 51]);
    body(&mut w);
    w
}

#[test]
fn user_data_reads_count_the_lanes_taken_and_whole_ranges_otherwise() {
    let set = |r: &[u32]| r.iter().copied().collect::<std::collections::BTreeSet<u32>>();
    let lanes = user_data_module(|w| {
        inst(w, 65, &[8, 13, 7, 9, 10]);
        inst(w, 61, &[2, 14, 13]);
        inst(w, 81, &[1, 15, 14, 2]);
        inst(w, 65, &[12, 16, 7, 9, 11, 10]);
        inst(w, 61, &[1, 17, 16]);
        inst(w, 128, &[1, 18, 15, 17]);
        inst(w, 65, &[8, 20, 7, 9, 9]);
        inst(w, 61, &[2, 21, 20]);
        inst(w, 79, &[2, 22, 21, 21, 3, 4]);
        inst(w, 65, &[8, 23, 7, 9, 11]);
        inst(w, 61, &[2, 24, 23]);
        inst(w, 65, &[8, 25, 7, 9, 10]);
        inst(w, 61, &[2, 26, 25]);
        inst(w, 124, &[2, 27, 26]);
        inst(w, 81, &[1, 28, 27, 1]);
        inst(w, 12, &[1, 29, 40, 7, 28]);
    });
    assert_eq!(super::user_data_reads(&lanes), Ok(set(&[0, 3, 5, 6, 9])));
    let past = user_data_module(|w| {
        inst(w, 65, &[8, 13, 7, 9, 3]);
        inst(w, 61, &[2, 14, 13]);
    });
    assert!(super::user_data_reads(&past).is_err());
    let whole = user_data_module(|w| {
        inst(w, 65, &[8, 13, 7, 9, 10]);
        inst(w, 61, &[2, 14, 13]);
        inst(w, 62, &[99, 14]);
    });
    assert_eq!(super::user_data_reads(&whole), Ok(set(&[4, 5, 6, 7])));
    let dynamic = user_data_module(|w| {
        inst(w, 65, &[8, 13, 7, 9, 98]);
        inst(w, 61, &[2, 14, 13]);
        inst(w, 81, &[1, 15, 14, 0]);
    });
    assert_eq!(super::user_data_reads(&dynamic), Ok((0..16).collect()));
    let copied = user_data_module(|w| inst(w, 63, &[99, 7]));
    assert!(super::user_data_reads(&copied).is_err());
    let mut literal = user_data_module(|w| {
        inst(w, 65, &[8, 13, 7, 9, 10]);
        inst(w, 61, &[2, 14, 13]);
        inst(w, 81, &[1, 15, 14, 0]);
    });
    let at = literal.iter().position(|&w| w == (4 << 16) | 43).expect("the first constant");
    literal.splice(at..at, [(4 << 16) | 43, 1, 30, 14]);
    assert_eq!(super::user_data_reads(&literal), Ok(set(&[4])), "a global literal equal to a load's id is no use of it");
    let none = user_data_module(|_| {});
    assert_eq!(super::user_data_reads(&none), Ok(set(&[])));
}

#[test]
fn every_sidecar_in_the_sources_parses_and_only_the_untranslatable_are_standalone() {
    const STANDALONE: [&str; 5] =
        ["002e93a6cc2aa355", "07c93bfb77fecebb", "0e64f14fae060d04", "96ccb14ef981fd85", "dbdbf36298727135"];
    let mut seen = 0;
    for e in std::fs::read_dir(sources_dir()).unwrap() {
        let path = e.unwrap().path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
        if !name.ends_with(".interface") {
            continue;
        }
        let f = super::read_interface(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(f.is_standalone(), STANDALONE.iter().any(|h| name.starts_with(h)), "{name}");
        assert!(f.user.iter().all(|u| super::is_host_word(u.root)), "{name}");
        seen += 1;
    }
    assert_eq!(seen, 73);
}

#[test]
fn formatless_requirements_and_check_caps_cover_all_combinations() {
    use vesuvite_shader::emit_spirv::types::cap as spv_cap;

    const CASES: [(&[u32], (bool, bool)); 5] = [
        (&[], (false, false)),
        (&[spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT], (true, false)),
        (&[spv_cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT], (false, true)),
        (
            &[
                spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT,
                spv_cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
            ],
            (true, true),
        ),
        (
            &[
                spv_cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
                spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT,
            ],
            (true, true),
        ),
    ];

    for (caps_list, expected_req) in CASES {
        let bytes = spv_with_caps(caps_list);
        assert_eq!(super::formatless_requirements(&bytes), Ok(expected_req));

        let (needs_read, needs_write) = expected_req;
        for dev_read in [false, true] {
            for dev_write in [false, true] {
                let res = super::check_formatless_caps(&bytes, Some(caps_with(dev_read, dev_write)));
                let expected_ok = (!needs_read || dev_read) && (!needs_write || dev_write);
                assert_eq!(
                    res.is_ok(),
                    expected_ok,
                    "caps_list={caps_list:?} dev=({dev_read},{dev_write}) got {res:?}"
                );
            }
        }

        let absent_res = super::check_formatless_caps(&bytes, None);
        assert_eq!(
            absent_res.is_ok(),
            !needs_read && !needs_write,
            "caps_list={caps_list:?} dev=None got {absent_res:?}"
        );
    }
}

#[test]
fn formatless_requirements_ignores_unrelated_and_handles_duplicates() {
    use vesuvite_shader::emit_spirv::types::{cap as spv_cap, op as spv_op};

    let unrelated = spv_with_caps(&[spv_cap::SHADER, spv_cap::INT64]);
    assert_eq!(super::formatless_requirements(&unrelated), Ok((false, false)));
    assert!(super::check_formatless_caps(&unrelated, None).is_ok());
    assert!(super::check_formatless_caps(&unrelated, Some(caps_with(false, false))).is_ok());

    let mut with_body = vec![
        super::SPIRV_MAGIC,
        0x0001_0600,
        0,
        16,
        0,
        (2 << 16) | u32::from(spv_op::CAPABILITY),
        spv_cap::SHADER,
        (3 << 16) | 14,
        0,
        1,
    ];
    assert_eq!(
        super::formatless_requirements(&spv_words_to_bytes(&with_body)),
        Ok((false, false))
    );
    with_body.extend_from_slice(&[
        (2 << 16) | u32::from(spv_op::CAPABILITY),
        spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT,
    ]);
    assert_eq!(
        super::formatless_requirements(&spv_words_to_bytes(&with_body)),
        Ok((false, false))
    );

    let dup_read = spv_with_caps(&[
        spv_cap::SHADER,
        spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT,
        spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT,
    ]);
    assert_eq!(super::formatless_requirements(&dup_read), Ok((true, false)));
    assert!(super::check_formatless_caps(&dup_read, Some(caps_with(true, false))).is_ok());
    assert!(super::check_formatless_caps(&dup_read, Some(caps_with(false, true))).is_err());

    let dup_write = spv_with_caps(&[
        spv_cap::SHADER,
        spv_cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
        spv_cap::INT64,
        spv_cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
    ]);
    assert_eq!(super::formatless_requirements(&dup_write), Ok((false, true)));
    assert!(super::check_formatless_caps(&dup_write, Some(caps_with(false, true))).is_ok());
    assert!(super::check_formatless_caps(&dup_write, Some(caps_with(true, false))).is_err());

    let dup_both = spv_with_caps(&[
        spv_cap::SHADER,
        spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT,
        spv_cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
        spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT,
        spv_cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
    ]);
    assert_eq!(super::formatless_requirements(&dup_both), Ok((true, true)));
    assert!(super::check_formatless_caps(&dup_both, Some(caps_with(true, true))).is_ok());
    assert!(super::check_formatless_caps(&dup_both, Some(caps_with(true, false))).is_err());
    assert!(super::check_formatless_caps(&dup_both, Some(caps_with(false, true))).is_err());
    assert!(super::check_formatless_caps(&dup_both, None).is_err());
}

#[test]
fn formatless_requirements_rejects_malformed_spirv() {
    use vesuvite_shader::emit_spirv::types::{cap as spv_cap, op as spv_op};

    let cap_op = u32::from(spv_op::CAPABILITY);
    let valid_hdr = spv_with_caps(&[]);

    let malformed: Vec<(&str, Vec<u8>)> = vec![
        ("empty", Vec::new()),
        ("4-byte magic only", vec![0x03, 0x02, 0x23, 0x07]),
        ("16-byte truncated header", valid_hdr[..16].to_vec()),
        ("21-byte unaligned", [valid_hdr.as_slice(), &[0]].concat()),
        ("22-byte unaligned", [valid_hdr.as_slice(), &[0, 0]].concat()),
        ("23-byte unaligned", [valid_hdr.as_slice(), &[0, 0, 0]].concat()),
        (
            "wrong magic",
            spv_words_to_bytes(&[0xdead_beef, 0x0001_0600, 0, 16, 0]),
        ),
        (
            "wc == 0 on capability",
            spv_words_to_bytes(&[super::SPIRV_MAGIC, 0x0001_0600, 0, 16, 0, cap_op]),
        ),
        (
            "wc == 0 on zero word",
            spv_words_to_bytes(&[super::SPIRV_MAGIC, 0x0001_0600, 0, 16, 0, 0]),
        ),
        (
            "truncated capability missing operand",
            spv_words_to_bytes(&[super::SPIRV_MAGIC, 0x0001_0600, 0, 16, 0, (2 << 16) | cap_op]),
        ),
        (
            "truncated capability wc exceeds remaining words",
            spv_words_to_bytes(&[
                super::SPIRV_MAGIC,
                0x0001_0600,
                0,
                16,
                0,
                (5 << 16) | cap_op,
                spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT,
            ]),
        ),
        (
            "OpCapability with wc == 1",
            spv_words_to_bytes(&[super::SPIRV_MAGIC, 0x0001_0600, 0, 16, 0, (1 << 16) | cap_op]),
        ),
        (
            "OpCapability with wc == 3",
            spv_words_to_bytes(&[
                super::SPIRV_MAGIC,
                0x0001_0600,
                0,
                16,
                0,
                (3 << 16) | cap_op,
                spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT,
                0,
            ]),
        ),
    ];

    for (label, bytes) in malformed {
        assert!(
            super::formatless_requirements(&bytes).is_err(),
            "formatless_requirements should reject {label}"
        );
        assert!(
            super::check_formatless_caps(&bytes, Some(caps_with(true, true))).is_err(),
            "check_formatless_caps(all) should reject {label}"
        );
        assert!(
            super::check_formatless_caps(&bytes, None).is_err(),
            "check_formatless_caps(None) should reject {label}"
        );
    }
}

#[test]
fn apply_file_with_caps_refusal_increments_refused_and_preserves_host() {
    use vesuvite_shader::emit_spirv::types::cap as spv_cap;
    use std::sync::atomic::Ordering::Relaxed;

    let sampler0 = [0x0000_0092, 0x00c0_0000, 0x1450_0000, 0x0000_0000];
    let sampler1 = [0x0000_0012, 0x0080_0000, 0x1000_0000, 0x0000_0000];
    let mut host = empty_host_shader(vesuvite_shader::HwStage::Cs);
    host.user_data.push(vesuvite_shader::emit::UserData {
        index: 0,
        slot: 1,
        root: vesuvite_shader::RootType::Table,
        dword: 0,
    });
    host.samplers.push(sampler0);
    host.static_samplers
        .push(vesuvite_shader::emit::StaticSampler::from_words(sampler0));
    host.root_srvs.push(3);
    host.root_uavs.push(4);
    host.half_views.push((1, 8));
    host.half_accesses = 11;
    host.slot_views.push((1, 16));
    host.lds_meetings = [2, 5];

    let iface = super::Interface { samplers: vec![(sampler0, false), (sampler1, true)], ..Default::default() };

    let cases: [(&[u32], Option<vesuvite_gpu_abi::DeviceCapabilities>); 5] = [
        (&[spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT], Some(caps_with(false, true))),
        (&[spv_cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT], Some(caps_with(true, false))),
        (
            &[
                spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT,
                spv_cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
            ],
            Some(caps_with(true, false)),
        ),
        (
            &[
                spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT,
                spv_cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
            ],
            Some(caps_with(false, true)),
        ),
        (&[spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT], None),
    ];

    for (req_caps, dev_caps) in cases {
        let mut file = dummy_file_with_bytes(spv_with_caps(req_caps), vec![0, 1], Some(iface.clone()));
        file.views.push(super::View {
            k: 0,
            slot: 2,
            dword: 8,
            positions: true,
        });

        let before_host = host.clone();
        let before_refused = super::REFUSED.load(Relaxed);
        let result = super::apply_file_with_caps("e4a9f58e3acfcf7b", "compute", &file, &mut host, dev_caps);
        assert!(result.is_none());
        assert!(super::REFUSED.load(Relaxed) >= before_refused + 1);
        assert_eq!(host, before_host);
    }
}

#[test]
fn apply_file_with_caps_admits_when_caps_satisfied_and_merges_interface() {
    use vesuvite_shader::emit_spirv::types::cap as spv_cap;

    let sampler0 = [0x0000_0092, 0x00c0_0000, 0x1450_0000, 0x0000_0000];
    let iface = super::Interface { samplers: vec![(sampler0, false)], ..Default::default() };
    let mut file = dummy_file_with_bytes(
        spv_with_caps(&[
            spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT,
            spv_cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
        ]),
        vec![0],
        Some(iface),
    );
    file.views.push(super::View {
        k: 0,
        slot: 2,
        dword: 8,
        positions: false,
    });

    let mut host = empty_host_shader(vesuvite_shader::HwStage::Cs);
    host.user_data.push(vesuvite_shader::emit::UserData {
        index: 0,
        slot: 1,
        root: vesuvite_shader::RootType::Table,
        dword: 0,
    });
    host.half_views.push((1, 4));
    host.half_accesses = 5;
    host.lds_meetings = [3, 4];

    let applied = super::apply_file_with_caps(
        "e4a9f58e3acfcf7b",
        "compute",
        &file,
        &mut host,
        Some(caps_with(true, true)),
    );
    assert_eq!(applied, Some(file.bytes.as_slice()));
    assert_eq!(host.samplers, vec![sampler0]);
    assert_eq!(
        host.static_samplers,
        vec![vesuvite_shader::emit::StaticSampler::from_words(sampler0)]
    );
    assert!(host.root_srvs.contains(&vesuvite_shader::emit::sites::SLOT_RTAS));
    assert!(host.half_views.is_empty());
    assert_eq!(host.half_accesses, 0);
    assert_eq!(host.lds_meetings, [0; 2]);
    assert_eq!(host.slot_views, vec![(1, vesuvite_shader::emit::EVERY_ENTRY)]);
}

#[test]
fn apply_file_with_caps_uses_selected_variant_bytes() {
    use vesuvite_shader::emit_spirv::types::cap as spv_cap;

    let mut base = dummy_file_with_bytes(
        spv_with_caps(&[spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT]),
        Vec::new(),
        None,
    );
    let od = dummy_file_with_bytes(
        spv_with_caps(&[spv_cap::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT]),
        Vec::new(),
        None,
    );
    base.od = Some(Box::new(od));

    let od_ref = base.od.as_deref().unwrap();

    let mut host = empty_host_shader(vesuvite_shader::HwStage::Cs);
    assert!(super::apply_file_with_caps(
        "191ecaed66eea3b1",
        "compute",
        &base,
        &mut host,
        Some(caps_with(false, true)),
    )
    .is_none());
    assert_eq!(
        super::apply_file_with_caps(
            "191ecaed66eea3b1",
            "compute",
            od_ref,
            &mut host,
            Some(caps_with(false, true)),
        ),
        Some(od_ref.bytes.as_slice())
    );

    assert_eq!(
        super::apply_file_with_caps(
            "191ecaed66eea3b1",
            "compute",
            &base,
            &mut host,
            Some(caps_with(true, false)),
        ),
        Some(base.bytes.as_slice())
    );
    assert!(super::apply_file_with_caps(
        "191ecaed66eea3b1",
        "compute",
        od_ref,
        &mut host,
        Some(caps_with(true, false)),
    )
    .is_none());

    assert!(super::apply_file_with_caps("191ecaed66eea3b1", "compute", &base, &mut host, None).is_none());
    let plain = dummy_file_with_bytes(spv_with_caps(&[]), Vec::new(), None);
    assert_eq!(
        super::apply_file_with_caps("191ecaed66eea3b1", "compute", &plain, &mut host, None),
        Some(plain.bytes.as_slice())
    );
}

#[test]
fn retired_programs_are_those_of_the_lists_each_for_its_stage_alone() {
    use super::interface::retired::{RETIRED_COMPUTE, RETIRED_PIXEL, is_retired};

    const EXPECTED: [&str; 13] = [
        "136986812880cead",
        "a1bf269d5b19f025",
        "1aa247ed3653b616",
        "6871d6e4b3ac9a10",
        "926c46bab3b86bd6",
        "a10179ab7eda0dc3",
        "191ecaed66eea3b1",
        "b96880482a17f632",
        "b1eb5db361c10621",
        "c07823591d4c66c0",
        "2561af9577c47289",
        "7c1419b5888b6d38",
        "1f1fbd86759b3da2",
    ];
    assert_eq!(RETIRED_COMPUTE.len(), EXPECTED.len());

    assert_eq!(RETIRED_PIXEL, ["c3f65a5eb6b8cbb3", "7c649c422f6208e4"]);
    for hash in RETIRED_PIXEL {
        assert!(is_retired(hash, "pixel") && is_retired(&hash.to_ascii_uppercase(), "Pixel"));
        for stage in ["compute", "vertex", "mesh"] {
            assert!(!is_retired(hash, stage), "{hash} must not be retired for {stage}");
        }
    }

    for hash in EXPECTED {
        assert!(RETIRED_COMPUTE.contains(&hash), "missing {hash}");
        assert!(is_retired(hash, "compute"));
        assert!(is_retired(&hash.to_ascii_uppercase(), "compute"));
        assert!(is_retired(&hash.to_ascii_uppercase(), "COMPUTE"));
        for stage in ["pixel", "vertex", "mesh"] {
            assert!(
                !is_retired(hash, stage),
                "{hash} must not be retired for {stage}"
            );
        }
    }

    const ACTIVE: [&str; 5] = [
        "d3c330847c597f3c",
        "07fb4c723c4241ed",
        "b8f3f7979d6bbc50",
        "e4a9f58e3acfcf7b",
        "c4183d3cbee28e8e",
    ];
    for hash in ACTIVE {
        for stage in ["compute", "pixel", "vertex", "mesh"] {
            assert!(
                !is_retired(hash, stage),
                "active hash {hash} must not be retired for {stage}"
            );
        }
    }
}

#[test]
fn a_retired_replacement_is_not_loaded_and_its_file_not_read() {
    let dir = std::env::temp_dir().join(format!("vesuvite-retired-compute-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let hash = super::interface::retired::RETIRED_COMPUTE[0];
    let garbage_path = dir.join(format!("{hash}.compute.spv"));
    std::fs::write(&garbage_path, b"not valid spirv").unwrap();
    let missing_path = dir.join(format!("{}.compute.spv", super::interface::retired::RETIRED_COMPUTE[1]));

    let garbage_res = super::interface::load(&garbage_path);
    let missing_res = super::interface::load(&missing_path);
    let pixel_res = super::interface::load(&dir.join(format!("{}.pixel.spv", super::interface::retired::RETIRED_PIXEL[0])));
    let _ = std::fs::remove_dir_all(&dir);

    let garbage_err = garbage_res.err().expect("retired file must not load");
    let missing_err = missing_res.err().expect("missing retired file must not load");
    let pixel_err = pixel_res.err().expect("a retired pixel program must not load");
    for err in [garbage_err, missing_err, pixel_err] {
        assert!(err.contains("retired"), "before its file is read: {err}");
    }
}

fn caps_pf(read: bool, write: bool, pf: bool) -> vesuvite_gpu_abi::DeviceCapabilities {
    vesuvite_gpu_abi::DeviceCapabilities {
        storage_image_read_without_format: read,
        storage_image_write_without_format: write,
        rt_position_fetch: pf,
        ..Default::default()
    }
}

pub(super) fn minimal_compute_spv(extra_caps: &[u32]) -> Vec<u8> {
    use vesuvite_shader::emit_spirv::types::{cap as spv_cap, op as spv_op};
    let mut w = vec![super::SPIRV_MAGIC, 0x0001_0600, 0, 16, 0];
    inst(&mut w, u32::from(spv_op::CAPABILITY), &[spv_cap::SHADER]);
    for &c in extra_caps {
        inst(&mut w, u32::from(spv_op::CAPABILITY), &[c]);
    }
    inst(&mut w, u32::from(spv_op::MEMORY_MODEL), &[0, 1]);
    inst(&mut w, u32::from(spv_op::ENTRY_POINT), &[5, 3, u32::from_le_bytes(*b"main"), 0]);
    inst(&mut w, u32::from(spv_op::EXECUTION_MODE), &[3, 17, 8, 8, 1]);
    inst(&mut w, u32::from(spv_op::TYPE_VOID), &[1]);
    inst(&mut w, u32::from(spv_op::TYPE_FUNCTION), &[2, 1]);
    inst(&mut w, u32::from(spv_op::FUNCTION), &[1, 3, 0, 2]);
    inst(&mut w, u32::from(spv_op::LABEL), &[4]);
    inst(&mut w, u32::from(spv_op::RETURN), &[]);
    inst(&mut w, u32::from(spv_op::FUNCTION_END), &[]);
    spv_words_to_bytes(&w)
}

fn positions_file(
    name: &str,
    bytes: Vec<u8>,
    views: Vec<super::View>,
    pf: Option<super::File>,
) -> super::File {
    super::File {
        path: std::path::PathBuf::from(name),
        bytes,
        views,
        heap: false,
        interface: None,
        user_reads: Default::default(),
        required_static_samplers: Vec::new(),
        uses_strides: false,
        od: None,
        pf: pf.map(Box::new),
        records: super::records::Forms::default(),
    }
}

#[test]
fn check_replacement_caps_gates_position_fetch_capabilities() {
    let rq_pf = spv_with_caps(&[5391]);
    let rt_pf = spv_with_caps(&[5336]);
    for bytes in [&rq_pf, &rt_pf] {
        assert!(super::check_replacement_caps(bytes, None).is_err());
        assert!(super::check_replacement_caps(bytes, Some(caps_pf(true, true, false))).is_err());
        assert!(super::check_replacement_caps(bytes, Some(caps_pf(false, false, true))).is_ok());
    }
    let both = spv_with_caps(&[
        vesuvite_shader::emit_spirv::types::cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT,
        5391,
    ]);
    assert!(super::check_replacement_caps(&both, Some(caps_pf(false, true, true))).is_err());
    assert!(super::check_replacement_caps(&both, Some(caps_pf(true, false, false))).is_err());
    assert!(super::check_replacement_caps(&both, Some(caps_pf(true, false, true))).is_ok());
}

#[test]
fn read_loads_rt_position_fetch_variant_and_drops_corrupt_pf_sidecar() {
    let dir = std::env::temp_dir().join(format!("vesuvite-pf-read-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let pf_dir = dir.join("rt-position-fetch");
    std::fs::create_dir_all(&pf_dir).unwrap();

    let h_ok = "08e50a381bf0a55d";
    let h_bad = "0fa0a1fcb90a8d21";
    let h_miss = "41d9434155880e8a";
    let base_spv = minimal_compute_spv(&[]);
    let pf_spv = minimal_compute_spv(&[5391]);

    for h in [h_ok, h_bad, h_miss] {
        std::fs::write(dir.join(format!("{h}.compute.spv")), &base_spv).unwrap();
        std::fs::write(dir.join(format!("{h}.compute.views")), "0 1 32 positions\n").unwrap();
    }
    std::fs::write(pf_dir.join(format!("{h_ok}.compute.spv")), &pf_spv).unwrap();
    std::fs::write(pf_dir.join(format!("{h_bad}.compute.spv")), b"corrupt-spv").unwrap();

    let loaded = super::read(&dir).expect("read replacement dir");
    let _ = std::fs::remove_dir_all(&dir);

    let ok_file = loaded.get(&(h_ok.to_owned(), "compute")).expect("h_ok loaded");
    let ok_pf = ok_file.pf.as_deref().expect("h_ok PF variant loaded");
    assert_eq!(ok_pf.views, ok_file.views);
    assert!(super::spirv_cap_requirements(&ok_pf.bytes).unwrap().rt_position_fetch);

    let bad_file = loaded.get(&(h_bad.to_owned(), "compute")).expect("h_bad base loaded");
    assert!(bad_file.pf.is_none());

    let miss_file = loaded.get(&(h_miss.to_owned(), "compute")).expect("h_miss base loaded");
    assert!(miss_file.pf.is_none());
}

#[test]
fn pf_declared_slots_omit_u248_u254_and_keep_rt_counts_only_on_admitted_pf() {
    let views = vec![
        super::View { k: 0, slot: 1, dword: 8, positions: true },
        super::View { k: 1, slot: 1, dword: 32, positions: true },
        super::View { k: 2, slot: 1, dword: 40, positions: false },
    ];
    let pf_bytes = minimal_compute_spv(&[5391]);
    let pool_bytes = minimal_compute_spv(&[]);
    let pf = positions_file("rt-position-fetch/6d7fe7745ab9c6d8.compute.spv", pf_bytes.clone(), views.clone(), None);
    let base = positions_file("6d7fe7745ab9c6d8.compute.spv", pool_bytes.clone(), views, Some(pf));

    let pf_policy = super::SelectionPolicy {
        caps: Some(caps_pf(true, true, true)),
        pf_env_enabled: true,
    };
    let mut host_pf = empty_host_shader(vesuvite_shader::HwStage::Cs);
    let got_pf = super::apply_file_with_policy("6d7fe7745ab9c6d8", "compute", &base, &mut host_pf, pf_policy);
    assert_eq!(got_pf, Some(pf_bytes.as_slice()));
    assert!(host_pf.root_uavs.contains(&vesuvite_shader::emit::sites::SLOT_RT_COUNTS));
    assert!(!host_pf.root_uavs.contains(&crate::rt::SLOT_POOL));
    assert!(!host_pf.root_uavs.contains(&crate::rt::SLOT_INSTANCES));
    assert!(!host_pf.root_uavs.contains(&(crate::rt::SLOT_INSTANCES + 1)));
    assert!(!host_pf.root_uavs.iter().any(|&s| crate::rt::is_positions_slot(s)));
    for k in 0..3u8 {
        assert!(host_pf.root_srvs.contains(&(vesuvite_shader::emit::sites::SLOT_RTAS + k)));
    }

    let cases = [
        (
            "caps.rt_position_fetch=false",
            super::SelectionPolicy { caps: Some(caps_pf(true, true, false)), pf_env_enabled: true },
            pool_bytes.as_slice(),
        ),
        (
            "VSV_RT_POSITION_FETCH=0",
            super::SelectionPolicy { caps: Some(caps_pf(true, true, true)), pf_env_enabled: false },
            pool_bytes.as_slice(),
        ),
    ];
    for (label, policy, expected_bytes) in cases {
        let mut host = empty_host_shader(vesuvite_shader::HwStage::Cs);
        let got = super::apply_file_with_policy("6d7fe7745ab9c6d8", "compute", &base, &mut host, policy);
        assert_eq!(got, Some(expected_bytes), "{label}");
        assert!(host.root_uavs.contains(&vesuvite_shader::emit::sites::SLOT_RT_COUNTS), "{label}");
        assert!(host.root_uavs.contains(&crate::rt::SLOT_POOL), "{label}");
        assert!(host.root_uavs.contains(&crate::rt::SLOT_INSTANCES), "{label}");
        assert!(host.root_uavs.contains(&(crate::rt::SLOT_INSTANCES + 1)), "{label}");
        assert!(host.root_uavs.iter().any(|&s| crate::rt::is_positions_slot(s)), "{label}");
    }
}

#[test]
fn pf_capability_and_binding_refusals_preserve_pool_fallback_and_mark_pool_needed() {
    use vesuvite_shader::emit_spirv::types::cap as spv_cap;

    let views = vec![super::View { k: 0, slot: 1, dword: 32, positions: true }];
    let pool_bytes = minimal_compute_spv(&[]);

    let cap_refused_pf = positions_file(
        "rt-position-fetch/08e50a381bf0a55d.compute.spv",
        minimal_compute_spv(&[5391, spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT]),
        views.clone(),
        None,
    );
    let base_cap = positions_file(
        "08e50a381bf0a55d.compute.spv",
        pool_bytes.clone(),
        views.clone(),
        Some(cap_refused_pf),
    );
    let mut host_cap = empty_host_shader(vesuvite_shader::HwStage::Cs);
    let got_cap = super::apply_file_with_caps(
        "08e50a381bf0a55d",
        "compute",
        &base_cap,
        &mut host_cap,
        Some(caps_pf(false, true, true)),
    );
    assert_eq!(got_cap, Some(pool_bytes.as_slice()));
    assert!(host_cap.root_uavs.contains(&crate::rt::SLOT_INSTANCES));
    assert!(host_cap.root_uavs.contains(&crate::rt::SLOT_POOL));
    assert!(host_cap.root_uavs.contains(&vesuvite_shader::emit::sites::SLOT_RT_COUNTS));

    let mut sampler_refused_pf = positions_file(
        "rt-position-fetch/0fa0a1fcb90a8d21.compute.spv",
        minimal_compute_spv(&[5391]),
        views.clone(),
        None,
    );
    sampler_refused_pf.required_static_samplers = vec![0];
    let base_sampler = positions_file(
        "0fa0a1fcb90a8d21.compute.spv",
        pool_bytes.clone(),
        views.clone(),
        Some(sampler_refused_pf),
    );
    let policy = super::SelectionPolicy {
        caps: Some(caps_pf(true, true, true)),
        pf_env_enabled: true,
    };
    let mut refused_keys = std::collections::HashSet::new();
    let hash_key = super::ReplacementHash::parse("0fa0a1fcb90a8d21").unwrap();
    let mut host_sampler = empty_host_shader(vesuvite_shader::HwStage::Cs);
    let mut binding_refused = false;
    let got_sampler = super::apply_entry_with_policy_and_refusals(
        "0fa0a1fcb90a8d21",
        "compute",
        &base_sampler,
        &mut host_sampler,
        policy,
        &refused_keys,
        || {
            binding_refused = true;
        },
    );
    assert_eq!(got_sampler, Some(pool_bytes.as_slice()));
    assert!(binding_refused);
    refused_keys.insert((hash_key, "compute"));
    assert!(host_sampler.root_uavs.contains(&crate::rt::SLOT_INSTANCES));
    assert!(host_sampler.root_uavs.contains(&crate::rt::SLOT_POOL));
    assert!(host_sampler.root_uavs.contains(&vesuvite_shader::emit::sites::SLOT_RT_COUNTS));

    let mut ud_refused_pf = positions_file(
        "rt-position-fetch/41d9434155880e8a.compute.spv",
        minimal_compute_spv(&[5391]),
        views.clone(),
        None,
    );
    ud_refused_pf.user_reads.insert(9);
    let mut base_ud = positions_file(
        "41d9434155880e8a.compute.spv",
        pool_bytes.clone(),
        views,
        Some(ud_refused_pf),
    );
    base_ud.user_reads.insert(4);
    let mut host_ud = empty_host_shader(vesuvite_shader::HwStage::Cs);
    host_ud.user_data.push(ud(4, 0, vesuvite_shader::RootType::Table, 0));
    let got_ud = super::apply_file_with_policy("41d9434155880e8a", "compute", &base_ud, &mut host_ud, policy);
    assert_eq!(got_ud, Some(pool_bytes.as_slice()));
    assert!(host_ud.root_uavs.contains(&crate::rt::SLOT_INSTANCES));
    assert!(host_ud.root_uavs.contains(&crate::rt::SLOT_POOL));

    let mut catalog = std::collections::HashMap::new();
    catalog.insert((hash_key, "compute"), base_sampler);
    assert!(!super::positions_need_pool_in_catalog(&catalog, policy, &std::collections::HashSet::new()));
    assert!(super::positions_need_pool_in_catalog(&catalog, policy, &refused_keys));
}

#[test]
fn positions_need_pool_covers_mixed_catalogs_and_env_toggle() {
    use vesuvite_shader::emit_spirv::types::cap as spv_cap;

    for off in ["0", " 0 ", "off", "OFF", "false", "no", "none"] {
        assert!(!super::parse_rt_position_fetch_env(Some(off)), "{off:?}");
    }
    for on in [None, Some("1"), Some("on"), Some("true"), Some("yes")] {
        assert!(super::parse_rt_position_fetch_env(on), "{on:?}");
    }

    let pos_views = vec![super::View { k: 0, slot: 1, dword: 32, positions: true }];
    let no_pos_views = vec![super::View { k: 0, slot: 1, dword: 16, positions: false }];
    let pool_bytes = minimal_compute_spv(&[]);
    let pf_ok_bytes = minimal_compute_spv(&[5391]);
    let pf_fmt_bytes = minimal_compute_spv(&[5391, spv_cap::STORAGE_IMAGE_READ_WITHOUT_FORMAT]);

    let make_admissible = |hash: &str| {
        let pf = positions_file(&format!("rt-position-fetch/{hash}.compute.spv"), pf_ok_bytes.clone(), pos_views.clone(), None);
        (
            (super::ReplacementHash::parse(hash).unwrap(), "compute"),
            positions_file(&format!("{hash}.compute.spv"), pool_bytes.clone(), pos_views.clone(), Some(pf)),
        )
    };

    let empty = std::collections::HashMap::new();
    let no_refusals = std::collections::HashSet::new();
    let pf_on = super::SelectionPolicy {
        caps: Some(caps_pf(false, true, true)),
        pf_env_enabled: true,
    };
    assert!(!super::positions_need_pool_in_catalog(&empty, pf_on, &no_refusals));

    let mut all_pf = std::collections::HashMap::new();
    let (k1, f1) = make_admissible("08e50a381bf0a55d");
    let (k2, f2) = (
        (super::ReplacementHash::parse("e4a9f58e3acfcf7b").unwrap(), "compute"),
        positions_file("e4a9f58e3acfcf7b.compute.spv", pool_bytes.clone(), no_pos_views, None),
    );
    all_pf.insert(k1, f1);
    all_pf.insert(k2, f2);
    assert!(!super::positions_need_pool_in_catalog(&all_pf, pf_on, &no_refusals));
    assert!(super::positions_need_pool_in_catalog(
        &all_pf,
        super::SelectionPolicy { pf_env_enabled: false, ..pf_on },
        &no_refusals,
    ));
    assert!(super::positions_need_pool_in_catalog(
        &all_pf,
        super::SelectionPolicy { caps: Some(caps_pf(true, true, false)), ..pf_on },
        &no_refusals,
    ));

    let mut mixed_missing = std::collections::HashMap::new();
    let (km1, fm1) = make_admissible("08e50a381bf0a55d");
    mixed_missing.insert(km1, fm1);
    mixed_missing.insert(
        (super::ReplacementHash::parse("0fa0a1fcb90a8d21").unwrap(), "compute"),
        positions_file("0fa0a1fcb90a8d21.compute.spv", pool_bytes.clone(), pos_views.clone(), None),
    );
    assert!(super::positions_need_pool_in_catalog(&mixed_missing, pf_on, &no_refusals));

    let mut mixed_refused = std::collections::HashMap::new();
    let (kr1, fr1) = make_admissible("08e50a381bf0a55d");
    mixed_refused.insert(kr1, fr1);
    let refused_pf = positions_file("rt-position-fetch/41d9434155880e8a.compute.spv", pf_fmt_bytes, pos_views.clone(), None);
    mixed_refused.insert(
        (super::ReplacementHash::parse("41d9434155880e8a").unwrap(), "compute"),
        positions_file("41d9434155880e8a.compute.spv", pool_bytes, pos_views, Some(refused_pf)),
    );
    assert!(super::positions_need_pool_in_catalog(&mixed_refused, pf_on, &no_refusals));
    assert!(!super::positions_need_pool_in_catalog(
        &mixed_refused,
        super::SelectionPolicy { caps: Some(caps_pf(true, true, true)), ..pf_on },
        &no_refusals,
    ));
}

#[test]
fn warm_cache_toggle_both_directions_on_one_store_isolates_pf_and_pool_identities() {
    use crate::pipeline::host::sidecar::{
        ExpectedStageIdentity, RequestKey, alias_v2, compute_identity_digests, encode_bound,
        from_compute_stage, resolve_warm_alias_exact,
    };
    use vesuvite_gpu_abi::identity::CacheModeSet;
    use vesuvite_gpu_abi::{ComputePipelineDesc, ShaderBytecode, ShaderStage, ShaderTarget, StageBindingSchema};
    use std::collections::{HashMap, HashSet};
    use std::sync::Arc;

    let hash_str = "08e50a381bf0a55d";
    let views = vec![super::View { k: 0, slot: 1, dword: 32, positions: true }];
    let pool_bytes = minimal_compute_spv(&[]);
    let pf_bytes = minimal_compute_spv(&[5391]);

    let pf_file = positions_file("rt-position-fetch/08e50a381bf0a55d.compute.spv", pf_bytes.clone(), views.clone(), None);
    let base_file = positions_file("08e50a381bf0a55d.compute.spv", pool_bytes.clone(), views, Some(pf_file));

    let mut catalog = HashMap::new();
    let key = (super::ReplacementHash::parse(hash_str).unwrap(), "compute");
    catalog.insert(key, base_file);
    let no_refusals = HashSet::new();

    let policy_on = super::SelectionPolicy {
        caps: Some(caps_pf(true, true, true)),
        pf_env_enabled: true,
    };
    let policy_off = super::SelectionPolicy { pf_env_enabled: false, ..policy_on };
    let policy_no_cap = super::SelectionPolicy { caps: Some(caps_pf(true, true, false)), ..policy_on };

    let rep_on = super::replace_hash_with_policy(&catalog, policy_on, &no_refusals);
    let rep_off = super::replace_hash_with_policy(&catalog, policy_off, &no_refusals);
    let rep_no_cap = super::replace_hash_with_policy(&catalog, policy_no_cap, &no_refusals);
    assert_ne!(rep_on, rep_off);
    assert_eq!(rep_off, rep_no_cap);

    let mut refused_one = HashSet::new();
    refused_one.insert(key);
    let rep_binding_refused = super::replace_hash_with_policy(&catalog, policy_on, &refused_one);
    assert_eq!(rep_binding_refused, rep_off);

    let req = RequestKey(*blake3::hash(b"rt-pf-toggle:08e50a381bf0a55d").as_bytes());
    let mode = CacheModeSet::EMPTY;
    let alias_on = alias_v2(&req, "build-test", &rep_on, mode);
    let alias_off = alias_v2(&req, "build-test", &rep_off, mode);
    assert_ne!(alias_on, alias_off);

    let build_entry = |policy: super::SelectionPolicy, alias: [u8; 32], content_key: [u8; 32]| {
        let mut host = empty_host_shader(vesuvite_shader::HwStage::Cs);
        let bytes = super::apply_file_with_policy(hash_str, "compute", &catalog[&key], &mut host, policy)
            .expect("replacement admitted");
        let schema = StageBindingSchema {
            root_srv_slots: host.root_srvs.iter().copied().map(u32::from).collect(),
            root_uav_slots: host.root_uavs.iter().copied().map(u32::from).collect(),
            rtas_slots: vec![u32::from(vesuvite_shader::emit::sites::SLOT_RTAS)],
            uses_rt_instances: host.root_uavs.iter().any(|&s| crate::rt::is_positions_slot(s)),
            ..crate::pipeline::interface::tests::records_schema()
        };
        let desc = ComputePipelineDesc {
            cs: ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Compute, Arc::from(bytes.to_vec()), 0x08e50a381bf0a55d, None),
            schema: schema.clone(),
            cache_key: 0,
        };
        let ids = compute_identity_digests(&desc, mode);
        let sidecar = from_compute_stage(&schema, Some([8, 8, 1]), ids.clone());
        let encoded = encode_bound(&alias, &sidecar, &[content_key]);
        (ids, encoded, schema.uses_rt_instances)
    };

    let key_pf = [0xAAu8; 32];
    let key_pool = [0xBBu8; 32];
    let (ids_pf, sidecar_pf, pf_uses_inst) = build_entry(policy_on, alias_on, key_pf);
    let (ids_pool, sidecar_pool, pool_uses_inst) = build_entry(policy_off, alias_off, key_pool);
    assert!(!pf_uses_inst);
    assert!(pool_uses_inst);
    assert_ne!(ids_pf, ids_pool);

    let resolve = |store: &HashMap<[u8; 32], (Vec<[u8; 32]>, Vec<u8>)>, alias: &[u8; 32], want: &ExpectedStageIdentity| {
        resolve_warm_alias_exact(
            alias,
            want,
            |a| store.get(a).map(|(ks, _)| ks.clone()),
            |a| store.get(a).map(|(_, sc)| sc.clone()),
        )
    };

    let mut store_a: HashMap<[u8; 32], (Vec<[u8; 32]>, Vec<u8>)> = HashMap::new();
    store_a.insert(alias_on, (vec![key_pf], sidecar_pf.clone()));
    assert!(resolve(&store_a, &alias_off, &ExpectedStageIdentity::compute()).is_none());
    assert!(resolve(&store_a, &alias_on, &ExpectedStageIdentity::compute().with_ids(ids_pool.clone())).is_none());
    store_a.insert(alias_off, (vec![key_pool], sidecar_pool.clone()));
    let hit_on = resolve(&store_a, &alias_on, &ExpectedStageIdentity::compute()).expect("toggle back to PF hits PF");
    assert_eq!(hit_on.keys, vec![key_pf]);
    assert!(!hit_on.sidecar.stages[0].schema.uses_rt_instances);
    let hit_off = resolve(&store_a, &alias_off, &ExpectedStageIdentity::compute()).expect("pool alias hits pool");
    assert_eq!(hit_off.keys, vec![key_pool]);
    assert!(hit_off.sidecar.stages[0].schema.uses_rt_instances);

    let mut store_b: HashMap<[u8; 32], (Vec<[u8; 32]>, Vec<u8>)> = HashMap::new();
    store_b.insert(alias_off, (vec![key_pool], sidecar_pool));
    assert!(resolve(&store_b, &alias_on, &ExpectedStageIdentity::compute()).is_none());
    assert!(resolve(&store_b, &alias_off, &ExpectedStageIdentity::compute().with_ids(ids_pf)).is_none());
    store_b.insert(alias_on, (vec![key_pf], sidecar_pf));
    let hit_off_b = resolve(&store_b, &alias_off, &ExpectedStageIdentity::compute()).expect("toggle back to pool hits pool");
    assert_eq!(hit_off_b.keys, vec![key_pool]);
    assert!(hit_off_b.sidecar.stages[0].schema.uses_rt_instances);
    let hit_on_b = resolve(&store_b, &alias_on, &ExpectedStageIdentity::compute()).expect("PF alias hits PF");
    assert_eq!(hit_on_b.keys, vec![key_pf]);
    assert!(!hit_on_b.sidecar.stages[0].schema.uses_rt_instances);
}

#[test]
fn uses_slot_strides_detects_t255_space1_in_raw_dxc_spirv() {
    let with_strides = vec![
        super::SPIRV_MAGIC,
        0x0001_0600,
        0,
        32,
        0,
        (4 << 16) | 71, 10, 34, 1,
        (4 << 16) | 71, 10, 33, 252,
        (4 << 16) | 71, 11, 34, 1,
        (4 << 16) | 71, 11, 33, u32::from(vesuvite_shader::emit::SLOT_STRIDES),
    ];
    assert!(super::uses_slot_strides(&with_strides));

    let without_strides = vec![
        super::SPIRV_MAGIC,
        0x0001_0600,
        0,
        32,
        0,
        (4 << 16) | 71, 10, 34, 1,
        (4 << 16) | 71, 10, 33, 252,
        (4 << 16) | 71, 11, 34, 0,
        (4 << 16) | 71, 11, 33, u32::from(vesuvite_shader::emit::SLOT_STRIDES),
    ];
    assert!(!super::uses_slot_strides(&without_strides));
}

#[test]
fn pre_translation_interface_admits_complete_non_standalone_and_fails_closed_when_incomplete() {
    use vesuvite_shader::emit::{SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};
    use std::sync::atomic::Ordering::Relaxed;

    let native = vesuvite_shader::NativeProgram {
        stage: vesuvite_shader::HwStage::Cs,
        wave64: true,
        vgprs: 0,
        layout: vec![vesuvite_shader::RootParam {
            root: vesuvite_shader::RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 0,
        }],
        used: vec![vesuvite_shader::UsedResource {
            kind: vesuvite_shader::ResourceType::Srv,
            root: vesuvite_shader::RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 4,
            slot: 0,
        }],
        io: vesuvite_shader::native::StageIo::None,
        code: Vec::new(),
    };
    let s0 = [0x0000_0092, 0x00c0_0000, 0x1400_0000, 0x0000_0000];
    let s1 = [0x0000_3092, 0x00c0_0000, 0x1850_0000, 0x0000_0000];
    let iface = super::parse_interface(
        "user 7 group-base\n\
         sampler 0 00000092 00c00000 14000000 00000000\n\
         sampler 1 00003092 00c00000 18500000 00000000 compare\n",
    )
    .expect("valid non-standalone interface");
    assert!(!iface.is_standalone());

    let mut file = dummy_file(vec![0, 1], Some(iface.clone()));
    file.uses_strides = true;
    file.user_reads = [4, 7].into_iter().collect();

    assert!(
        super::pre_translation_file("1250dc0656b3c091", "compute", &file, false, &native).is_none(),
        "parity mode keeps non-standalone replacements on v2"
    );
    let mut built = super::pre_translation_file("1250dc0656b3c091", "compute", &file, true, &native)
        .expect("complete non-standalone interface builds before v2");
    assert!(built.root_srvs.contains(&SLOT_TABLES));
    assert!(built.root_srvs.contains(&SLOT_SHIFTS));
    assert!(built.root_srvs.contains(&SLOT_STRIDES));
    assert_eq!(built.samplers, vec![s0, s1]);
    assert_eq!(built.static_samplers[1].filter & 0x80, 0x80);
    assert!(super::apply_file_with_caps("1250dc0656b3c091", "compute", &file, &mut built, None).is_some());

    // Fail-closed when base or any variant requires a sampler missing from `.interface`.
    let mut missing_base = file.clone_with_samplers(vec![0, 1, 2]);
    assert!(super::pre_translation_file("1250dc0656b3c091", "compute", &missing_base, true, &native).is_none());
    missing_base.required_static_samplers = vec![0, 1];
    missing_base.pf = Some(Box::new(dummy_file(vec![2], Some(iface.clone()))));
    assert!(
        super::pre_translation_file("1250dc0656b3c091", "compute", &missing_base, true, &native).is_none(),
        "missing sampler on pf variant fails closed"
    );

    // Spilled layout on non-standalone falls through to v2 cleanly without incrementing REFUSED.
    let mut spilled = native.clone();
    spilled.io = vesuvite_shader::StageIo::Cs(vesuvite_shader::ComputeIo { rsrc2: 6 << 1, threads: [8, 8, 1] });
    spilled.layout.push(vesuvite_shader::RootParam {
        root: vesuvite_shader::RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data: 16,
        slot: 1,
    });
    assert!(spilled.is_spilled());
    let refused_before = super::REFUSED.load(Relaxed);
    assert!(super::pre_translation_file("1250dc0656b3c091", "compute", &file, true, &spilled).is_none());
    assert_eq!(super::REFUSED.load(Relaxed), refused_before);
}

#[test]
fn non_standalone_rt_sidecars_declare_expected_static_samplers() {
    for hash in ["ffd9788ba9fec033", "1250dc0656b3c091", "fb515ca95d694c18", "7ec122fc9eedf367"] {
        let path = sources_dir().join(format!("{hash}.compute.interface"));
        let iface = super::read_interface(&path).unwrap_or_else(|e| panic!("{hash}: {e}"));
        assert!(!iface.is_standalone(), "{hash}");
        assert_eq!(iface.samplers.len(), 4, "{hash}: 4 static samplers");
    }
    let cmp_path = sources_dir().join("7c1419b5888b6d38.compute.interface");
    let cmp_iface = super::read_interface(&cmp_path).expect("7c1419b5888b6d38");
    assert_eq!(cmp_iface.samplers.len(), 7);
    assert!(cmp_iface.samplers[6].1, "s6 is a comparison sampler");
    assert!(cmp_iface.samplers[..6].iter().all(|&(_, cmp)| !cmp));
}

impl super::File {
    fn clone_with_samplers(&self, required_static_samplers: Vec<u32>) -> Self {
        Self {
            path: self.path.clone(),
            bytes: self.bytes.clone(),
            views: self.views.clone(),
            heap: self.heap,
            interface: self.interface.clone(),
            user_reads: self.user_reads.clone(),
            required_static_samplers,
            uses_strides: self.uses_strides,
                od: None,
            pf: None,
            records: super::records::Forms::default(),
        }
    }
}
