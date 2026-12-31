use std::ffi::c_void;
use std::os::fd::RawFd;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use super::drm_bo::*;
use super::drm_ffi::*;

struct FakeDrmApi(DrmSymbols);

impl DrmApi for FakeDrmApi {
    fn symbols(&self) -> &DrmSymbols {
        &self.0
    }
    fn close(&self, _: RawFd) {
        record_call("close");
    }
}

impl Drop for FakeDrmApi {
    fn drop(&mut self) {
        record_call("drop_library");
    }
}

#[test]
fn va_flags_permissions_and_last_low_page_are_checked() {
    unsafe extern "C" fn alloc(
        device: AmdgpuDeviceHandle,
        _: *mut AmdgpuBoAllocRequest,
        bo: *mut AmdgpuBoHandle,
    ) -> i32 {
        unsafe { bo.write(device) };
        0
    }
    unsafe extern "C" fn cpu_map(bo: AmdgpuBoHandle, cpu: *mut *mut c_void) -> i32 {
        unsafe { cpu.write(bo) };
        0
    }
    unsafe extern "C" fn reserve(
        device: AmdgpuDeviceHandle,
        kind: u32,
        _: u64,
        alignment: u64,
        required: u64,
        addr: *mut u64,
        range: *mut AmdgpuVaHandle,
        flags: u64,
    ) -> i32 {
        if kind != 0 || required != 0 || alignment != 4096 || flags > 1 {
            return -libc::EINVAL;
        }
        unsafe {
            addr.write(if flags == 1 {
                0xffff_f000
            } else {
                0x1_0000_0000
            });
            range.write(device);
        }
        0
    }
    unsafe extern "C" fn map(
        device: AmdgpuDeviceHandle,
        bo: AmdgpuBoHandle,
        offset: u64,
        size: u64,
        va: u64,
        flags: u64,
        op: u32,
    ) -> i32 {
        if device.is_null() || bo != device || offset != 0 || size != 4096 || va == 0 {
            return -libc::EINVAL;
        }
        match (op, flags) {
            (1, 2) => record_call("read"),
            (1, 6) => record_call("read/write"),
            (1, 10) => record_call("read/execute"),
            (2, 0) => record_call("unmap"),
            _ => return -libc::EINVAL,
        }
        0
    }
    let mut backing = [0u8; 8192];
    let symbols = DrmSymbols {
        amdgpu_bo_alloc: alloc,
        amdgpu_bo_cpu_map: cpu_map,
        amdgpu_va_range_alloc: reserve,
        amdgpu_bo_va_op_raw: map,
        ..DrmSymbols::recording()
    };
    let mut session = Session::new(Box::new(FakeDrmApi(symbols)), -1);
    session.device = backing.as_mut_ptr().cast();
    session.alignment = 4096;
    for (kind, permission) in [
        (BoKind::Code, "read/execute"),
        (BoKind::Ib, "read/execute"),
        (BoKind::Data, "read/write"),
        (BoKind::GuestTable, "read"),
    ] {
        CALLS.with_borrow_mut(Vec::clear);
        let bo = session.allocate(32, kind).unwrap();
        assert_eq!(
            session.va(bo),
            if kind == BoKind::GuestTable {
                0xffff_f000
            } else {
                0x1_0000_0000
            }
        );
        session.truncate(0).unwrap();
        CALLS.with_borrow(|calls| {
            assert_eq!(calls[0], permission);
            assert_eq!(calls[2], "unmap");
        });
    }
    CALLS.with_borrow_mut(Vec::clear);
    assert!(session.allocate(4097, BoKind::GuestTable).is_err());
    session.truncate(0).unwrap();
    CALLS.with_borrow(|calls| {
        assert_eq!(
            calls.as_slice(),
            [
                "amdgpu_va_range_free",
                "amdgpu_bo_cpu_unmap",
                "amdgpu_bo_free"
            ]
        )
    });
}

#[derive(Clone, Copy)]
enum Response {
    Complete,
    SubmitError,
    Timeout,
    FenceError,
    FenceKilled,
    Reset,
    ResetError,
}

fn fixture(response: Response) -> (SessionState, usize) {
    CALLS.with_borrow_mut(Vec::clear);
    unsafe extern "C" fn completed(
        _: *mut AmdgpuCsFence,
        _: u64,
        _: u64,
        expired: *mut u32,
    ) -> i32 {
        record_call("amdgpu_cs_query_fence_status");
        unsafe { expired.write(1) };
        0
    }
    unsafe extern "C" fn healthy(_: AmdgpuContextHandle, flags: *mut u64) -> i32 {
        record_call("amdgpu_cs_query_reset_state2");
        unsafe { flags.write(0) };
        0
    }
    let mut symbols = DrmSymbols::recording();
    symbols.amdgpu_cs_query_fence_status = completed;
    symbols.amdgpu_cs_query_reset_state2 = healthy;
    match response {
        Response::Complete => {}
        Response::Timeout => {
            symbols.amdgpu_cs_query_fence_status =
                DrmSymbols::recording().amdgpu_cs_query_fence_status
        }
        Response::Reset => {
            unsafe extern "C" fn reset(_: AmdgpuContextHandle, flags: *mut u64) -> i32 {
                unsafe { flags.write(1) };
                0
            }
            symbols.amdgpu_cs_query_reset_state2 = reset;
        }
        Response::SubmitError => {
            unsafe extern "C" fn fail(
                _: AmdgpuDeviceHandle,
                _: AmdgpuContextHandle,
                _: u32,
                _: i32,
                _: *mut DrmAmdgpuCsChunk,
                _: *mut u64,
            ) -> i32 {
                -libc::EIO
            }
            symbols.amdgpu_cs_submit_raw2 = fail;
        }
        Response::FenceError => {
            unsafe extern "C" fn fail(
                _: *mut AmdgpuCsFence,
                _: u64,
                _: u64,
                expired: *mut u32,
            ) -> i32 {
                unsafe { expired.write(1) };
                -libc::EIO
            }
            symbols.amdgpu_cs_query_fence_status = fail;
        }
        Response::FenceKilled => {
            unsafe extern "C" fn fail(
                _: *mut AmdgpuCsFence,
                _: u64,
                _: u64,
                _: *mut u32,
            ) -> i32 {
                -libc::ETIME
            }
            symbols.amdgpu_cs_query_fence_status = fail;
        }
        Response::ResetError => {
            unsafe extern "C" fn fail(_: AmdgpuContextHandle, flags: *mut u64) -> i32 {
                unsafe { flags.write(0) };
                -libc::EIO
            }
            symbols.amdgpu_cs_query_reset_state2 = fail;
        }
    }
    let mut session = Box::new(Session::new(Box::new(FakeDrmApi(symbols)), -1));
    session.device = ptr::dangling_mut();
    session.context = ptr::dangling_mut();
    session.bos.push(MappedBo {
        handle: ptr::dangling_mut(),
        cpu: ptr::dangling_mut(),
        range: ptr::dangling_mut(),
        va: 0x1000,
        size: 4096,
        kms: 1,
        mapped: true,
    });
    let address = ptr::from_ref(&*session) as usize;
    (SessionState::Ready(session), address)
}

#[test]
fn healthy_fence_releases_dependencies_in_reverse_order() {
    let (mut state, _) = fixture(Response::Complete);
    state.submit(&[BoId(0)], BoId(0), 32, 1).unwrap();
    assert!(state.ready().is_ok());
    drop(state);
    CALLS.with_borrow(|calls| {
        assert_eq!(
            calls.as_slice(),
            [
                "amdgpu_bo_list_create_raw",
                "amdgpu_cs_submit_raw2",
                "amdgpu_cs_query_fence_status",
                "amdgpu_cs_query_reset_state2",
                "amdgpu_bo_list_destroy_raw",
                "amdgpu_bo_va_op_raw",
                "amdgpu_va_range_free",
                "amdgpu_bo_cpu_unmap",
                "amdgpu_bo_free",
                "amdgpu_cs_ctx_free",
                "amdgpu_device_deinitialize",
                "close",
                "drop_library",
            ]
        )
    });
}

fn assert_quarantined(mut state: SessionState, address: usize, reason: &str) {
    assert!(state.ready().is_err());
    assert!(state.submit(&[BoId(0)], BoId(0), 32, 1).is_err());
    drop(state);
    let records = QUARANTINE.lock().unwrap();
    assert!(
        records
            .iter()
            .any(|r| r.address == address && r.reason.contains(reason)),
        "{records:?}"
    );
    CALLS.with_borrow(|calls| {
        assert!(
            calls.iter().all(|s| matches!(
                *s,
                "amdgpu_bo_list_create_raw"
                    | "amdgpu_cs_submit_raw2"
                    | "amdgpu_cs_query_fence_status"
                    | "amdgpu_cs_query_reset_state2"
            )),
            "{calls:?}"
        )
    });
}

#[test]
fn uncertain_submissions_never_release_any_dependency() {
    for (response, reason) in [
        (Response::Timeout, "timed out"),
        (Response::Reset, "reset flags 0x1"),
        (Response::SubmitError, "amdgpu_cs_submit_raw2 returned -5"),
        (
            Response::FenceError,
            "amdgpu_cs_query_fence_status returned -5",
        ),
        (
            Response::FenceKilled,
            "amdgpu_cs_query_fence_status returned -62",
        ),
        (
            Response::ResetError,
            "amdgpu_cs_query_reset_state2 returned -5",
        ),
    ] {
        let (mut state, address) = fixture(response);
        let err = state.submit(&[BoId(0)], BoId(0), 32, 1).unwrap_err();
        assert!(err.is_gpu_fault && err.detail.contains(reason), "{err}");
        assert_quarantined(state, address, reason);
    }
}

#[test]
fn a_killed_job_keeps_its_session_only_when_the_fence_signalled() {
    for (response, signalled) in [
        (Response::FenceKilled, true),
        (Response::Reset, true),
        (Response::Timeout, false),
        (Response::FenceError, false),
    ] {
        let (mut state, _) = fixture(response);
        let end = state.submit_until_signalled(&[BoId(0)], BoId(0), 32, 1);
        assert_eq!(matches!(end, Ok(Some(_))), signalled, "{end:?}");
        assert_eq!(state.ready().is_ok(), signalled);
    }
}

pub(crate) fn fake_unmap_fail_state() -> SessionState {
    CALLS.with_borrow_mut(Vec::clear);
    unsafe extern "C" fn fail_unmap(
        _: AmdgpuDeviceHandle,
        _: AmdgpuBoHandle,
        _: u64,
        _: u64,
        _: u64,
        _: u64,
        op: u32,
    ) -> i32 {
        record_call("amdgpu_bo_va_op_raw");
        if op == AMDGPU_VA_OP_UNMAP {
            -libc::EIO
        } else {
            0
        }
    }
    let mut symbols = DrmSymbols::recording();
    symbols.amdgpu_bo_va_op_raw = fail_unmap;
    let mut session = Box::new(Session::new(Box::new(FakeDrmApi(symbols)), -1));
    session.device = ptr::dangling_mut();
    session.context = ptr::dangling_mut();
    SessionState::Ready(session)
}

pub(crate) fn recorded_drm_calls() -> Vec<&'static str> {
    CALLS.with_borrow(Clone::clone)
}

#[test]
fn list_destroy_failure_retains_list_and_quarantines_session() {
    CALLS.with_borrow_mut(Vec::clear);
    unsafe extern "C" fn fail_list_destroy(_: AmdgpuDeviceHandle, _: u32) -> i32 {
        record_call("amdgpu_bo_list_destroy_raw");
        -libc::EIO
    }
    let mut symbols = DrmSymbols::recording();
    symbols.amdgpu_bo_list_destroy_raw = fail_list_destroy;
    let mut session = Box::new(Session::new(Box::new(FakeDrmApi(symbols)), -1));
    session.device = ptr::dangling_mut();
    session.context = ptr::dangling_mut();
    session.push_fake_mapped_bo_for_test();
    session.list = Some(BoList {
        handle: 7,
        _entries: Vec::new(),
    });
    let address = ptr::from_ref(&*session) as usize;
    let mut state = SessionState::Ready(session);

    let err = state.truncate(0).unwrap_err();
    assert!(err.is_gpu_fault);
    assert!(
        err.detail
            .contains("amdgpu_bo_list_destroy_raw returned -5")
    );
    assert!(state.ready().is_err());
    assert!(state.submit(&[BoId(0)], BoId(0), 32, 1).is_err());
    drop(state);
    CALLS.with_borrow(|calls| {
        assert_eq!(calls.as_slice(), ["amdgpu_bo_list_destroy_raw"]);
        assert!(!calls.contains(&"amdgpu_bo_va_op_raw"));
        assert!(!calls.contains(&"amdgpu_va_range_free"));
        assert!(!calls.contains(&"amdgpu_bo_free"));
    });
    let records = QUARANTINE.lock().unwrap();
    assert!(
        records.iter().any(|r| {
            r.address == address && r.reason.contains("amdgpu_bo_list_destroy_raw")
        })
    );
}

#[test]
fn unmap_failure_preserves_va_range_and_quarantines_session() {
    CALLS.with_borrow_mut(Vec::clear);
    unsafe extern "C" fn fail_unmap(
        _: AmdgpuDeviceHandle,
        _: AmdgpuBoHandle,
        _: u64,
        _: u64,
        _: u64,
        _: u64,
        op: u32,
    ) -> i32 {
        record_call("amdgpu_bo_va_op_raw");
        if op == AMDGPU_VA_OP_UNMAP {
            -libc::EIO
        } else {
            0
        }
    }
    let mut symbols = DrmSymbols::recording();
    symbols.amdgpu_bo_va_op_raw = fail_unmap;
    let mut session = Box::new(Session::new(Box::new(FakeDrmApi(symbols)), -1));
    session.device = ptr::dangling_mut();
    session.context = ptr::dangling_mut();
    session.bos.push(MappedBo {
        handle: ptr::dangling_mut(),
        cpu: ptr::dangling_mut(),
        range: ptr::dangling_mut(),
        va: 0x2000,
        size: 4096,
        kms: 1,
        mapped: true,
    });
    let address = ptr::from_ref(&*session) as usize;
    let mut state = SessionState::Ready(session);

    let err = state.truncate(0).unwrap_err();
    assert!(err.is_gpu_fault);
    assert!(err.detail.contains("amdgpu_bo_va_op_raw returned -5"));
    assert!(state.ready().is_err());
    assert!(state.submit(&[BoId(0)], BoId(0), 32, 1).is_err());
    drop(state);
    CALLS.with_borrow(|calls| {
        assert_eq!(calls.as_slice(), ["amdgpu_bo_va_op_raw"]);
        assert!(!calls.contains(&"amdgpu_va_range_free"));
        assert!(!calls.contains(&"amdgpu_bo_cpu_unmap"));
        assert!(!calls.contains(&"amdgpu_bo_free"));
    });
    let records = QUARANTINE.lock().unwrap();
    assert!(
        records
            .iter()
            .any(|r| r.address == address && r.reason.contains("amdgpu_bo_va_op_raw"))
    );
}

#[test]
fn unwinding_with_an_armed_guard_retains_the_entire_session() {
    let (mut state, address) = fixture(Response::Complete);
    state
        .ready()
        .unwrap()
        .prepare(&[BoId(0)], BoId(0), 32, 1)
        .unwrap();
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _guard = InFlightGuard::arm(&mut state);
            panic!("simulated unwind");
        }))
        .is_err()
    );
    assert_quarantined(state, address, "unwind");
}
