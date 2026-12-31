use vesuvite_shader::HwStage;
use vesuvite_shader::native::{ComputeIo, NativeProgram, StageIo};

use super::super::catalog::{ShaderCatalog, discover_shader_catalog_path};
use super::drm_bo::{DeviceIdentity, Session, SessionState};
use super::drm_ffi::*;
use super::exec::*;
use super::program::{NativeLaunch, launch_program, native_launch};
use super::types::{Failure, FailurePhase};

const ENV_FAULT_INJECTION: &str = "VSV_VEPROF_PM4_FAULT_INJECTION";

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn dwords(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
}

fn launch(code: &[u32], wave64: bool, vgprs: u16, rsrc2: u32, threads: [u32; 3]) -> NativeLaunch {
    launch_program(NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo { rsrc2, threads }),
        code: bytes(code),
    })
    .expect("a launchable program")
}

/// A `V#` of `records` elements of `stride` bytes, its base left to a relocation.
fn vsharp(stride: u32, records: u32) -> [u32; 4] {
    [0, stride << 16, records, 0xfac | 22 << 12 | 1 << 24]
}

fn reloc(site: RelocSite, target: RelocTarget, encoding: RelocEncoding) -> Reloc {
    Reloc { site, target, byte_offset: 0, encoding }
}

fn part(groups: [u32; 3], user: &[u32]) -> NativePart {
    let mut user_data = [0; 16];
    user_data[..user.len()].copy_from_slice(user);
    NativePart { groups, user_data }
}

#[test]
fn every_encoding_replaces_only_its_address_bits() {
    let vas = ([0x1234_5678_9a00_u64], [0x0004_2000_u64]);
    let ones = || Relocated {
        buffers: vec![vec![0xff; 0x200]],
        tables: vec![vec![0xff; 32]],
        parts: vec![NativePart { groups: [1; 3], user_data: [u32::MAX; 16] }],
    };
    let cases = [
        (RelocEncoding::Va64, RelocTarget::Buffer(0), [0x5678_9b00, 0x1234]),
        (RelocEncoding::Va32, RelocTarget::Table(0), [0x0004_2010, u32::MAX]),
        (RelocEncoding::VSharpBase, RelocTarget::Buffer(0), [0x5678_9b00, 0xffff_1234]),
        (RelocEncoding::TSharpBase { alignment: 256 }, RelocTarget::Buffer(0), [0x3456_789b, 0xffff_ff12]),
    ];
    for (encoding, target, expected) in cases {
        let byte_offset = if encoding == RelocEncoding::Va32 { 0x10 } else { 0x100 };
        let sites = [
            RelocSite::Table { index: 0, byte: 8 },
            RelocSite::Buffer { index: 0, byte: 8 },
            RelocSite::UserSgpr { part: 0, index: 2 },
        ];
        for site in sites {
            let mut memory = ones();
            memory.apply(&[Reloc { site, target, byte_offset, encoding }], &vas.0, &vas.1).unwrap();
            let seen = match site {
                RelocSite::Table { .. } => dwords(&memory.tables[0]),
                RelocSite::Buffer { .. } => dwords(&memory.buffers[0]),
                RelocSite::UserSgpr { .. } => memory.parts[0].user_data.to_vec(),
            };
            assert_eq!(seen[2..4], expected, "{encoding:?} at {site:?}");
            assert!(seen.iter().enumerate().all(|(i, &w)| (2..4).contains(&i) || w == u32::MAX));
        }
    }
}

#[test]
fn a_relocation_that_cannot_hold_its_address_is_refused() {
    let memory = || Relocated {
        buffers: vec![vec![0; 0x200]],
        tables: vec![vec![0; 32]],
        parts: vec![NativePart { groups: [1; 3], user_data: [0; 16] }],
    };
    let table = |byte| RelocSite::Table { index: 0, byte };
    let good = reloc(table(24), RelocTarget::Buffer(0), RelocEncoding::TSharpBase { alignment: 256 });
    memory().apply(&[good], &[0x100], &[0x1000]).unwrap();
    for (bad, why) in [
        (Reloc { byte_offset: 0x80, ..good }, "256-byte aligned"),
        (Reloc { encoding: RelocEncoding::TSharpBase { alignment: 4096 }, ..good }, "4096-byte aligned"),
        (Reloc { byte_offset: 0x300, ..good }, "past the"),
        (Reloc { site: table(28), ..good }, "past its allocation"),
        (Reloc { site: RelocSite::Table { index: 1, byte: 0 }, ..good }, "no such site"),
        (Reloc { site: RelocSite::UserSgpr { part: 0, index: 15 }, ..good }, "user SGPRs"),
        (Reloc { site: RelocSite::UserSgpr { part: 1, index: 0 }, ..good }, "no such part"),
        (Reloc { target: RelocTarget::Buffer(1), ..good }, "no such target"),
        (Reloc { encoding: RelocEncoding::Va32, ..good }, "table target"),
    ] {
        match memory().apply(&[bad], &[0x100], &[0x1000]) {
            Err(NativeFailure::Invalid(e)) => assert!(e.contains(why), "{e}"),
            other => panic!("{bad:?}: {other:?}"),
        }
    }
    let wide = reloc(table(0), RelocTarget::Table(0), RelocEncoding::Va32);
    assert!(memory().apply(&[wide], &[0x100], &[1 << 32]).is_err());
}

fn identity() -> DeviceIdentity {
    DeviceIdentity {
        render_node: Default::default(),
        pci_bdf: String::new(),
        driver_major: 3,
        driver_minor: 64,
        device_id: 0x164e,
        family: 149,
        external_rev: 0,
        ring: 0,
        ib_start_alignment: 256,
        ib_size_alignment: 8,
        num_se: 1,
        num_sa_per_se: 1,
        cu_bitmap: [[1; 4]; 4],
    }
}

/// A driver whose jobs all end at once without running, and whose fault query fails after the first job while [`FAULT_QUERY_FAILS`] is set.
struct FakeDrm(DrmSymbols);

impl DrmApi for FakeDrm {
    fn symbols(&self) -> &DrmSymbols {
        &self.0
    }
    fn close(&self, _: i32) {}
}

thread_local! {
    static FAULT_QUERY_FAILS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static SUBMITTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

const FAKE_BO_BYTES: usize = 4096;

fn fake_gpu(killed: bool, unmap_fails: bool) -> NativeGpu {
    unsafe extern "C" fn alloc(_: AmdgpuDeviceHandle, _: *mut AmdgpuBoAllocRequest, bo: *mut AmdgpuBoHandle) -> i32 {
        unsafe { bo.write(Box::into_raw(Box::new([0u64; FAKE_BO_BYTES / 8])).cast()) };
        0
    }
    unsafe extern "C" fn free(bo: AmdgpuBoHandle) -> i32 {
        drop(unsafe { Box::from_raw(bo.cast::<[u64; FAKE_BO_BYTES / 8]>()) });
        0
    }
    unsafe extern "C" fn cpu_map(bo: AmdgpuBoHandle, cpu: *mut *mut std::ffi::c_void) -> i32 {
        unsafe { cpu.write(bo) };
        0
    }
    unsafe extern "C" fn reserve(
        _: AmdgpuDeviceHandle,
        _: u32,
        _: u64,
        _: u64,
        _: u64,
        va: *mut u64,
        range: *mut AmdgpuVaHandle,
        _: u64,
    ) -> i32 {
        unsafe {
            va.write(0x10_0000);
            range.write(std::ptr::dangling_mut());
        }
        0
    }
    unsafe extern "C" fn refuse_unmap(_: AmdgpuDeviceHandle, _: AmdgpuBoHandle, _: u64, _: u64, _: u64, _: u64, op: u32) -> i32 {
        if op == AMDGPU_VA_OP_UNMAP { -libc::EIO } else { 0 }
    }
    unsafe extern "C" fn submit(_: AmdgpuDeviceHandle, _: AmdgpuContextHandle, _: u32, _: i32, _: *mut DrmAmdgpuCsChunk, _: *mut u64) -> i32 {
        SUBMITTED.set(SUBMITTED.get() + 1);
        0
    }
    unsafe extern "C" fn signalled(_: *mut AmdgpuCsFence, _: u64, _: u64, expired: *mut u32) -> i32 {
        unsafe { expired.write(1) };
        0
    }
    unsafe extern "C" fn killed_fence(_: *mut AmdgpuCsFence, _: u64, _: u64, _: *mut u32) -> i32 {
        -libc::ETIME
    }
    unsafe extern "C" fn healthy(_: AmdgpuContextHandle, flags: *mut u64) -> i32 {
        unsafe { flags.write(0) };
        0
    }
    unsafe extern "C" fn query(_: AmdgpuDeviceHandle, what: u32, _: u32, _: *mut std::ffi::c_void) -> i32 {
        if what == AMDGPU_INFO_GPUVM_FAULT && FAULT_QUERY_FAILS.get() && SUBMITTED.get() > 0 { -libc::EIO } else { 0 }
    }
    let mut symbols = DrmSymbols {
        amdgpu_bo_alloc: alloc,
        amdgpu_bo_free: free,
        amdgpu_bo_cpu_map: cpu_map,
        amdgpu_va_range_alloc: reserve,
        amdgpu_cs_submit_raw2: submit,
        amdgpu_cs_query_fence_status: if killed { killed_fence } else { signalled },
        amdgpu_cs_query_reset_state2: healthy,
        amdgpu_query_info: query,
        ..DrmSymbols::recording()
    };
    if unmap_fails {
        symbols.amdgpu_bo_va_op_raw = refuse_unmap;
    }
    let mut session = Box::new(Session::new(Box::new(FakeDrm(symbols)), -1));
    session.alignment = FAKE_BO_BYTES as u64;
    NativeGpu { identity: identity(), state: SessionState::Ready(session), vm_faults: VmFaultReporting::Checked }
}

/// Runs a case twice and returns both ends with the submissions made.
fn twice(mut gpu: NativeGpu, fault_query_fails: bool) -> ([NativeFailure; 2], usize) {
    let l = launch(&[0xbf81_0000], false, 1, 0, [1; 3]);
    let case = NativeCase { launch: &l, buffers: vec![], tables: vec![], relocs: vec![], parts: vec![part([1; 3], &[])] };
    SUBMITTED.set(0);
    let ends = [fault_query_fails, false].map(|fails| {
        FAULT_QUERY_FAILS.set(fails);
        gpu.run(&case, &[]).expect_err("a job that never wrote its marker")
    });
    assert!(gpu.state.ready().is_err(), "the session stayed usable");
    (ends, SUBMITTED.get())
}

#[test]
fn any_doubt_after_a_submission_quarantines_the_session() {
    // A killed job whose fault query fails, a signalled one whose query fails, and one that never wrote its marker.
    for (killed, fault_query_fails, want) in [(true, true, "returned -62"), (false, true, "a signalled fence"), (false, false, "last wave ended")] {
        let ([first, second], submitted) = twice(fake_gpu(killed, false), fault_query_fails);
        assert!(first.ends_the_run() && first.to_string().contains(want), "{first:?}");
        assert!(matches!(second, NativeFailure::Quarantined(_)), "{second:?}");
        assert_eq!(submitted, 1);
    }
}

#[test]
fn a_late_fault_query_that_fails_ends_the_session_and_a_failed_teardown_is_never_masked() {
    (FAULT_QUERY_FAILS.set(true), SUBMITTED.set(1));
    let mut gpu = fake_gpu(false, false);
    let e = gpu.check_late_fault().unwrap_err();
    FAULT_QUERY_FAILS.set(false);
    assert!(matches!(&e, NativeFailure::Quarantined(w) if w.contains("amdgpu_query_info")), "{e:?}");
    assert!(gpu.state.ready().is_err());

    // The recoverable refusal of a case must not hide that its buffers could not be unmapped.
    let l = launch(&[0xbf81_0000], false, 1, 0, [1; 3]);
    let bad = reloc(RelocSite::Table { index: 0, byte: 0 }, RelocTarget::Buffer(0), RelocEncoding::Va64);
    let case = NativeCase { launch: &l, buffers: vec![], tables: vec![], relocs: vec![bad], parts: vec![part([1; 3], &[])] };
    assert!(matches!(fake_gpu(false, false).run(&case, &[]), Err(NativeFailure::Invalid(_))));
    let e = fake_gpu(false, true).run(&case, &[]).unwrap_err();
    assert!(e.ends_the_run(), "{e:?}");
}

#[test]
fn a_quarantined_session_names_its_reason_to_every_later_run() {
    let failure = |phase, is_gpu_fault| Failure { phase, target: None, case: None, detail: "d".into(), is_gpu_fault };
    assert_eq!(NativeFailure::from(failure(FailurePhase::Wait, true)), NativeFailure::Hang("d".into()));
    assert_eq!(NativeFailure::from(failure(FailurePhase::Submit, true)), NativeFailure::Quarantined("d".into()));
    assert_eq!(NativeFailure::from(failure(FailurePhase::Submit, false)), NativeFailure::Device("d".into()));

    let mut gpu = NativeGpu {
        identity: identity(),
        state: SessionState::Quarantined("compute fence 7 timed out".into()),
        vm_faults: VmFaultReporting::Checked,
    };
    let l = launch(&[0xbf81_0000], false, 1, 0, [1; 3]);
    let case = NativeCase { launch: &l, buffers: vec![], tables: vec![], relocs: vec![], parts: vec![part([1; 3], &[])] };
    for _ in 0..2 {
        match gpu.run(&case, &[]) {
            Err(NativeFailure::Quarantined(why)) => assert!(why.contains("fence 7 timed out"), "{why}"),
            other => panic!("{other:?}"),
        }
    }
}

/// Stores `{thread id, group id, LDS word of the mirrored thread, record}` per thread through the `V#` in entry 1 of the
/// table `s0` points at.
const SYSTEM_VALUES: [u32; 38] = [
    0xbe81_0380, // s_mov_b32 s1, 0
    0xf408_0200, 0xfa00_0020, // s_load_dwordx4 s[8:11], s[0:1], 0x20
    0x9306_8203, // s_mul_i32 s6, s3, 2
    0x9307_8604, // s_mul_i32 s7, s4, 6
    0x8106_0706, // s_add_i32 s6, s6, s7
    0x8106_0206, // s_add_i32 s6, s6, s2
    0x8f07_8606, // s_lshl_b32 s7, s6, 6
    0x8f0c_8803, // s_lshl_b32 s12, s3, 8
    0x880c_020c, // s_or_b32 s12, s12, s2
    0x8f0d_9004, // s_lshl_b32 s13, s4, 16
    0x880c_0d0c, // s_or_b32 s12, s12, s13
    0x8f0e_9006, // s_lshl_b32 s14, s6, 16
    0xd76f_0003, 0x0401_0701, // v_lshl_or_b32 v3, v1, 3, v0
    0xd76f_0003, 0x040d_0b02, // v_lshl_or_b32 v3, v2, 5, v3
    0x3408_0682, // v_lshlrev_b32 v4, 2, v3
    0x380a_060e, // v_or_b32 v5, s14, v3
    0xd834_0000, 0x0000_0504, // ds_write_b32 v4, v5
    0xbf8c_0000, // s_waitcnt 0
    0xbf8a_0000, // s_barrier
    0x4c08_06bf, // v_sub_nc_u32 v4, 63, v3
    0x3408_0882, // v_lshlrev_b32 v4, 2, v4
    0xd8d8_0000, 0x0800_0004, // ds_read_b32 v8, v4
    0x4a12_0607, // v_add_nc_u32 v9, s7, v3
    0xd76f_0006, 0x0401_1101, // v_lshl_or_b32 v6, v1, 8, v0
    0xd76f_0006, 0x0419_2102, // v_lshl_or_b32 v6, v2, 16, v6
    0x7e0e_020c, // v_mov_b32 v7, s12
    0xbf8c_0000, // s_waitcnt 0
    0xe078_2000, 0x8002_0609, // buffer_store_dwordx4 v[6:9], v9, s[8:11], 0 idxen
    0xbf81_0000, // s_endpgm
    0xbf9f_0000, // s_code_end
];

#[test]
#[ignore = "submits to the gfx1036 iGPU"]
fn live_system_values_and_lds_reach_the_program_in_both_waves() {
    let mut gpu = NativeGpu::open().expect("the gfx1036 iGPU");
    assert_eq!(gpu.vm_fault_reporting(), &VmFaultReporting::Checked);
    let (threads, groups) = ([8, 4, 2], [2, 3, 2]);
    let records = 64 * 12;
    // Two user SGPRs, all group ids, three thread ids and one LDS granule.
    let rsrc2 = 2 << 1 | 0b111 << 7 | 2 << 11 | 1 << 15;
    for wave64 in [false, true] {
        let l = launch(&SYSTEM_VALUES, wave64, 10, rsrc2, threads);
        let mut table = vec![0; 8];
        table.extend(vsharp(16, records));
        let case = NativeCase {
            launch: &l,
            buffers: vec![vec![0; 16 * records as usize]],
            tables: vec![bytes(&table)],
            relocs: vec![
                reloc(RelocSite::Table { index: 0, byte: 32 }, RelocTarget::Buffer(0), RelocEncoding::VSharpBase),
                reloc(RelocSite::UserSgpr { part: 0, index: 0 }, RelocTarget::Table(0), RelocEncoding::Va32),
            ],
            parts: vec![part(groups, &[0, 0xdead_beef])],
        };
        let out = gpu.run(&case, &[0]).unwrap_or_else(|e| panic!("wave64={wave64}: {e}"));
        for (record, seen) in dwords(&out[0]).chunks_exact(4).enumerate() {
            let (group, thread) = (record as u32 / 64, record as u32 % 64);
            let expected = [
                thread % 8 | (thread / 8 % 4) << 8 | (thread / 32) << 16,
                group % 2 | (group / 2 % 3) << 8 | (group / 6) << 16,
                group << 16 | (63 - thread),
                record as u32,
            ];
            assert_eq!(seen, expected, "wave64={wave64} record {record}");
        }
        assert_eq!(gpu.bo_count(), Ok(0));
    }
}

/// `V#[table s0][thread] = *(s[2:3] + 4 * thread) + s4`.
const ADD_FROM_POINTER: [u32; 13] = [
    0xbe81_0380, // s_mov_b32 s1, 0
    0xf408_0200, 0xfa00_0000, // s_load_dwordx4 s[8:11], s[0:1], null
    0xbf8c_0000, // s_waitcnt 0
    0xd746_0000, 0x0401_0c05, // v_lshl_add_u32 v0, s5, 6, v0
    0x3402_0082, // v_lshlrev_b32 v1, 2, v0
    0xdc30_8000, 0x0202_0001, // global_load_dword v2, v1, s[2:3]
    0xbf8c_0000, // s_waitcnt 0
    0x4a04_0404, // v_add_nc_u32 v2, s4, v2
    0xe070_2000, 0x8002_0200, // buffer_store_dword v2, v0, s[8:11], 0 idxen
];

fn add_launch(wave64: bool) -> NativeLaunch {
    let mut code = ADD_FROM_POINTER.to_vec();
    code.push(0xbf81_0000);
    launch(&code, wave64, 3, 5 << 1 | 1 << 7, [64, 1, 1])
}

/// One part of `ADD_FROM_POINTER` writing `records` elements into the `1`-th buffer.
fn add_case<'a>(launch: &'a NativeLaunch, source: Option<RelocTarget>, sink: RelocTarget, records: u32) -> NativeCase<'a> {
    let mut relocs = vec![
        reloc(RelocSite::Table { index: 0, byte: 0 }, sink, RelocEncoding::VSharpBase),
        reloc(RelocSite::UserSgpr { part: 0, index: 0 }, RelocTarget::Table(0), RelocEncoding::Va32),
    ];
    if let Some(source) = source {
        relocs.push(reloc(RelocSite::UserSgpr { part: 0, index: 2 }, source, RelocEncoding::Va64));
    }
    NativeCase {
        launch,
        buffers: vec![bytes(&(0..256).collect::<Vec<_>>()), vec![0; 1024]],
        tables: vec![bytes(&vsharp(4, records))],
        relocs,
        parts: vec![part([4, 1, 1], &[0, 0, 0x2000_0000, 0x5555, 7])],
    }
}

#[test]
#[ignore = "submits to the gfx1036 iGPU"]
fn live_a_part_reads_the_writes_of_the_part_before_it() {
    let mut gpu = NativeGpu::open().expect("the gfx1036 iGPU");
    let n = 64 * 1024;
    let input: Vec<u32> = (0..n).map(|i: u32| i.wrapping_mul(0x9e37_79b9)).collect();
    for wave64 in [false, true] {
        let l = add_launch(wave64);
        let table = |i| RelocSite::Table { index: i, byte: 0 };
        let user = |part, index| RelocSite::UserSgpr { part, index };
        let case = NativeCase {
            launch: &l,
            buffers: vec![bytes(&input), vec![0; 4 * n as usize], vec![0; 4 * n as usize]],
            tables: vec![bytes(&vsharp(4, n)), bytes(&vsharp(4, n))],
            relocs: vec![
                reloc(table(0), RelocTarget::Buffer(1), RelocEncoding::VSharpBase),
                reloc(table(1), RelocTarget::Buffer(2), RelocEncoding::VSharpBase),
                reloc(user(0, 0), RelocTarget::Table(0), RelocEncoding::Va32),
                reloc(user(1, 0), RelocTarget::Table(1), RelocEncoding::Va32),
                reloc(user(0, 2), RelocTarget::Buffer(0), RelocEncoding::Va64),
                reloc(user(1, 2), RelocTarget::Buffer(1), RelocEncoding::Va64),
            ],
            parts: vec![part([n / 64, 1, 1], &[0, 0, 0, 0, 3]), part([n / 64, 1, 1], &[0, 0, 0, 0, 40])],
        };
        let out = gpu.run(&case, &[2, 0]).unwrap_or_else(|e| panic!("wave64={wave64}: {e}"));
        assert!(dwords(&out[0]).iter().zip(&input).all(|(o, i)| *o == i.wrapping_add(43)), "wave64={wave64}");
        assert_eq!(out[1], bytes(&input), "the source is untouched");
        assert_eq!(gpu.bo_count(), Ok(0));
    }
}

#[test]
#[ignore = "faults on purpose: each fault stalls the iGPU for 2 s and may reset it under every other process"]
fn fault_injection_never_passes_as_a_result() {
    assert_eq!(
        std::env::var(ENV_FAULT_INJECTION).as_deref(),
        Ok("1"),
        "refused: this test faults the gfx1036 iGPU on purpose, which resets it under the desktop and every other \
         process on its render node; set {ENV_FAULT_INJECTION}=1 only when losing that session is acceptable"
    );
    let mut gpu = NativeGpu::open().expect("the gfx1036 iGPU");
    let l = add_launch(false);
    let good = add_case(&l, Some(RelocTarget::Buffer(0)), RelocTarget::Buffer(1), 256);
    let expected = bytes(&(7..263).collect::<Vec<_>>());
    for round in 0..2 {
        // The same unmapped address again: a record of the first fault must not hide the second.
        match gpu.run(&add_case(&l, None, RelocTarget::Buffer(1), 256), &[1]) {
            Err(NativeFailure::VmFault { addr, status }) => {
                assert_eq!(addr & !0xfff, 0x5555_2000_0000, "round {round}");
                assert_ne!(status, 0);
            }
            other => panic!("round {round}: an unmapped read returned {other:?}"),
        }
        assert_eq!(gpu.bo_count(), Ok(0));
        assert_eq!(gpu.run(&good, &[1]).as_deref(), Ok(&[expected.clone()][..]), "round {round}");
    }
}

#[test]
#[ignore = "submits to the gfx1036 iGPU"]
fn live_a_write_past_a_buffer_is_reported() {
    let mut gpu = NativeGpu::open().expect("the gfx1036 iGPU");
    let l = add_launch(false);
    let mut case = add_case(&l, Some(RelocTarget::Buffer(0)), RelocTarget::Buffer(1), 256);
    case.buffers[1].truncate(1000);
    assert_eq!(gpu.run(&case, &[]), Err(NativeFailure::GuardOverwritten { buffer: 1, byte: 1000 }));
}

#[test]
#[ignore = "submits to the gfx1036 iGPU"]
fn live_header_nop_consumes_its_literal() {
    let code = [
        0xbe81_0380, // s_mov_b32 s1, 0
        0xf408_0200, 0xfa00_0000, // s_load_dwordx4 s[8:11], s[0:1], null
        0xbe86_0385, // s_mov_b32 s6, 5
        0xd580_0000, 0x03fc_0000, 0xbe86_0389, // v_nop holding `s_mov_b32 s6, 9` as its literal
        0x7e02_0206, // v_mov_b32 v1, s6
        0xbf8c_0000, // s_waitcnt 0
        0xe070_2000, 0x8002_0100, // buffer_store_dword v1, v0, s[8:11], 0 idxen
        0xbf81_0000, // s_endpgm
    ];
    let l = launch(&code, false, 2, 5 << 1, [1; 3]);
    let mut case = add_case(&l, None, RelocTarget::Buffer(1), 1);
    case.parts[0].groups = [1; 3];
    let out = NativeGpu::open().expect("the gfx1036 iGPU").run(&case, &[1]).unwrap();
    assert_eq!(dwords(&out[0])[..2], [5, 0]);
}

#[test]
#[ignore = "reads the live shader corpus and submits to the gfx1036 iGPU"]
fn live_an_untouched_title_program_runs() {
    let catalog = ShaderCatalog::load(&discover_shader_catalog_path(), None).expect("shader corpus");
    let container = &catalog.data[catalog.by_hash[&0x4848_dd3d_7139_514c].clone()];
    let l = native_launch(container).unwrap();
    let table = l.layout.iter().find(|p| p.sgprs > 0).expect("its descriptor table").user_data;
    let case = NativeCase {
        launch: &l,
        buffers: vec![vec![0xcc; 32]],
        tables: vec![bytes(&vsharp(16, 2))],
        relocs: vec![
            reloc(RelocSite::Table { index: 0, byte: 0 }, RelocTarget::Buffer(0), RelocEncoding::VSharpBase),
            reloc(RelocSite::UserSgpr { part: 0, index: table.into() }, RelocTarget::Table(0), RelocEncoding::Va32),
        ],
        parts: vec![part([1; 3], &[])],
    };
    let out = NativeGpu::open().expect("the gfx1036 iGPU").run(&case, &[0]).unwrap();
    assert_eq!(dwords(&out[0]), [0, 1, 0, 0, 0xcccc_cccc, 0xcccc_cccc, 0xcccc_cccc, 0xcccc_cccc]);
}

/// Why the scan must refuse removed opcodes: `1 * 2 + 4` comes out as 0, and nothing else reports it.
#[test]
#[ignore = "submits undefined opcodes to the gfx1036 iGPU"]
fn live_a_removed_opcode_silently_writes_zero() {
    let mut gpu = NativeGpu::open().expect("the gfx1036 iGPU");
    let forms: [(&str, &[u32], f32); 5] = [
        ("v_fmac_f32", &[0x5606_0501], 6.0),
        ("v_mad_f32", &[0xd541_0003, 0x040e_0501], 0.0),
        ("v_mac_f32", &[0x3e06_0501], 0.0),
        ("v_mac_f32 vop3", &[0xd51f_0003, 0x0202_0501], 0.0),
        ("v_madak_f32", &[0x4206_0501, 0x4080_0000], 0.0),
    ];
    for (name, words, expected) in forms {
        let mut code = vec![
            0xbe81_0380, // s_mov_b32 s1, 0
            0xf408_0200, 0xfa00_0000, // s_load_dwordx4 s[8:11], s[0:1], null
            0x7e02_02f2, // v_mov_b32 v1, 1.0
            0x7e04_02f4, // v_mov_b32 v2, 2.0
            0x7e06_02f6, // v_mov_b32 v3, 4.0
        ];
        code.extend(words);
        code.extend([
            0xbf8c_0000, // s_waitcnt 0
            0xe070_2000, 0x8002_0300, // buffer_store_dword v3, v0, s[8:11], 0 idxen
            0xbf81_0000, // s_endpgm
        ]);
        let l = NativeLaunch { code: bytes(&code), vgprs: 4, ..launch(&[0xbf81_0000], false, 4, 5 << 1, [1; 3]) };
        let mut case = add_case(&l, None, RelocTarget::Buffer(1), 1);
        case.parts[0].groups = [1; 3];
        case.buffers[1].fill(0xcc);
        let out = gpu.run(&case, &[1]).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(dwords(&out[0])[0], expected.to_bits(), "{name}");
    }
}
