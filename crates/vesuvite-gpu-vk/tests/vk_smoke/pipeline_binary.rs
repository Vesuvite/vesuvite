use std::ffi::{CStr, c_void};
use std::fmt::Write as _;
use std::os::unix::process::ExitStatusExt as _;

use ash::vk;

use super::*;

const PBIN_EXT: &CStr = c"VK_KHR_pipeline_binary";
const STYPE_FEATURES: vk::StructureType = vk::StructureType::from_raw(1_000_483_000);
const STYPE_KEY: vk::StructureType = vk::StructureType::from_raw(1_000_483_003);
const STYPE_PROPERTIES: vk::StructureType = vk::StructureType::from_raw(1_000_483_004);
const STYPE_PIPELINE_CREATE_INFO: vk::StructureType = vk::StructureType::from_raw(1_000_483_007);
const STYPE_CACHE_CONTROL: vk::StructureType = vk::StructureType::from_raw(1_000_483_008);
const MAX_KEY_SIZE: usize = 32;
const CANARY_BYTES: usize = 4096;
const CANARY: u8 = 0xA5;
const REG_NAMES: [&str; 6] = ["rbx", "rbp", "r12", "r13", "r14", "r15"];
const SENTINELS: [u64; 6] = [
    0x5EB0_0BB0_C0DE_0001,
    0x5EB0_0BB0_C0DE_0002,
    0x5EB0_0BB0_C0DE_0003,
    0x5EB0_0BB0_C0DE_0004,
    0x5EB0_0BB0_C0DE_0005,
    0x5EB0_0BB0_C0DE_0006,
];

#[repr(C)]
struct PbinFeatures {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pipeline_binaries: vk::Bool32,
}

unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PbinFeatures {}
unsafe impl vk::ExtendsDeviceCreateInfo for PbinFeatures {}

#[repr(C)]
struct PbinProperties {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    internal_cache: vk::Bool32,
    internal_cache_control: vk::Bool32,
    prefers_internal_cache: vk::Bool32,
    precompiled_internal_cache: vk::Bool32,
    compressed_data: vk::Bool32,
}

unsafe impl vk::ExtendsPhysicalDeviceProperties2 for PbinProperties {}

#[repr(C)]
struct PbinCacheControl {
    s_type: vk::StructureType,
    p_next: *const c_void,
    disable_internal_cache: vk::Bool32,
}

unsafe impl vk::ExtendsDeviceCreateInfo for PbinCacheControl {}

#[repr(C)]
#[derive(Clone, Copy)]
struct PbinKey {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    key_size: u32,
    key: [u8; MAX_KEY_SIZE],
}

#[repr(C)]
struct PipelineCreateInfoKhr {
    s_type: vk::StructureType,
    p_next: *const c_void,
}

#[repr(C)]
struct KeyWithCanary {
    key: PbinKey,
    canary: [u8; CANARY_BYTES],
}

#[repr(C)]
struct RegFrame {
    sentinel: [u64; 6],
    after: [u64; 6],
}

type PfnGetPipelineKey =
    unsafe extern "system" fn(vk::Device, *const PipelineCreateInfoKhr, *mut PbinKey) -> vk::Result;

const _: () = {
    assert!(size_of::<PbinFeatures>() == 24);
    assert!(size_of::<PbinProperties>() == 40);
    assert!(size_of::<PbinCacheControl>() == 24);
    assert!(size_of::<PbinKey>() == 56);
    assert!(std::mem::offset_of!(KeyWithCanary, canary) == 56);
    assert!(std::mem::offset_of!(RegFrame, after) == 48);
};

struct KeyCall {
    result: vk::Result,
    key_size: u32,
    clobbered: u8,
    after: [u64; 6],
    header_intact: bool,
    canary_dirty: usize,
    canary_first_dirty: Option<usize>,
}

impl KeyCall {
    fn clean(&self) -> bool {
        self.clobbered == 0 && self.header_intact && self.canary_dirty == 0
    }

    fn describe(&self) -> String {
        let mut s = format!(
            "result={:?}({}) key_size={}",
            self.result,
            self.result.as_raw(),
            self.key_size
        );
        if self.clobbered == 0 {
            s.push_str(" clobbered=none");
        } else {
            s.push_str(" clobbered=");
            for (i, name) in REG_NAMES
                .iter()
                .enumerate()
                .filter(|(i, _)| self.clobbered & (1 << i) != 0)
            {
                let _ = write!(s, "{name}:{:#018x}->{:#018x},", SENTINELS[i], self.after[i]);
            }
            s.pop();
        }
        s.push_str(if self.header_intact {
            " header=ok"
        } else {
            " header=OVERWRITTEN"
        });
        match self.canary_first_dirty {
            None => s.push_str(" canary=intact"),
            Some(off) => {
                let _ = write!(
                    s,
                    " canary=DIRTY({} bytes, first at +{off})",
                    self.canary_dirty
                );
            }
        }
        s.push_str(if self.clean() {
            " verdict=clean"
        } else {
            " verdict=BAD"
        });
        s
    }
}

unsafe fn call_with_reg_check(
    f: PfnGetPipelineKey,
    device: vk::Device,
    info: *const PipelineCreateInfoKhr,
    key: *mut PbinKey,
) -> (vk::Result, [u64; 6]) {
    use ash::vk::Handle as _;
    let mut frame = RegFrame {
        sentinel: SENTINELS,
        after: [0; 6],
    };
    let ret: u64;
    unsafe {
        std::arch::asm!(
            "push rbp",
            "push rbx",
            "push r12",
            "push r13",
            "push r14",
            "push r15",
            "push r10",
            "sub rsp, 8",
            "mov rbx, [r10]",
            "mov rbp, [r10 + 8]",
            "mov r12, [r10 + 16]",
            "mov r13, [r10 + 24]",
            "mov r14, [r10 + 32]",
            "mov r15, [r10 + 40]",
            "call r11",
            "add rsp, 8",
            "pop rcx",
            "mov [rcx + 48], rbx",
            "mov [rcx + 56], rbp",
            "mov [rcx + 64], r12",
            "mov [rcx + 72], r13",
            "mov [rcx + 80], r14",
            "mov [rcx + 88], r15",
            "pop r15",
            "pop r14",
            "pop r13",
            "pop r12",
            "pop rbx",
            "pop rbp",
            in("r10") &raw mut frame,
            in("r11") f as usize,
            in("rdi") device.as_raw(),
            in("rsi") info,
            in("rdx") key,
            lateout("rax") ret,
            clobber_abi("C"),
        );
    }
    (vk::Result::from_raw(ret as u32 as i32), frame.after)
}

unsafe fn probe_key_call(
    f: PfnGetPipelineKey,
    device: vk::Device,
    info: *const PipelineCreateInfoKhr,
) -> KeyCall {
    let mut buf = Box::new(KeyWithCanary {
        key: PbinKey {
            s_type: STYPE_KEY,
            p_next: std::ptr::null_mut(),
            key_size: 0,
            key: [0; MAX_KEY_SIZE],
        },
        canary: [CANARY; CANARY_BYTES],
    });
    let (result, after) = unsafe { call_with_reg_check(f, device, info, &raw mut buf.key) };
    let clobbered = (0..6).fold(0u8, |m, i| m | (u8::from(after[i] != SENTINELS[i]) << i));
    let canary_dirty = buf.canary.iter().filter(|&&b| b != CANARY).count();
    KeyCall {
        result,
        key_size: buf.key.key_size,
        clobbered,
        after,
        header_intact: buf.key.s_type == STYPE_KEY && buf.key.p_next.is_null(),
        canary_dirty,
        canary_first_dirty: buf.canary.iter().position(|&b| b != CANARY),
    }
}

unsafe extern "system" fn well_behaved_key(
    _device: vk::Device,
    _info: *const PipelineCreateInfoKhr,
    key: *mut PbinKey,
) -> vk::Result {
    unsafe {
        (*key).key_size = MAX_KEY_SIZE as u32;
        (*key).key = [0x42; MAX_KEY_SIZE];
    }
    vk::Result::SUCCESS
}

#[unsafe(naked)]
unsafe extern "system" fn clobbering_key(
    _device: vk::Device,
    _info: *const PipelineCreateInfoKhr,
    _key: *mut PbinKey,
) -> vk::Result {
    std::arch::naked_asm!(
        "mov rbx, 0x1",
        "mov r14, 0x2",
        "mov dword ptr [rdx + 16], 32",
        "mov qword ptr [rdx + 56 + 100], 0x3",
        "xor eax, eax",
        "ret",
    )
}

#[test]
fn pipeline_binary_reg_probe_passes_well_behaved_callee() {
    let call = unsafe { probe_key_call(well_behaved_key, vk::Device::null(), std::ptr::null()) };
    println!("self-test well-behaved: {}", call.describe());
    assert_eq!(call.result, vk::Result::SUCCESS);
    assert_eq!(call.key_size, MAX_KEY_SIZE as u32);
    assert!(call.clean(), "{}", call.describe());
}

#[test]
fn pipeline_binary_reg_probe_flags_rbx_r14_and_canary_clobber() {
    let call = unsafe { probe_key_call(clobbering_key, vk::Device::null(), std::ptr::null()) };
    println!("self-test clobbering: {}", call.describe());
    assert_eq!(call.result, vk::Result::SUCCESS);
    assert_eq!(call.key_size, MAX_KEY_SIZE as u32);
    assert_eq!(call.clobbered, 0b01_0001, "{}", call.describe());
    assert_eq!(call.after[0], 1);
    assert_eq!(call.after[4], 2);
    assert!(call.header_intact);
    assert_eq!(call.canary_first_dirty, Some(100));
    assert_eq!(call.canary_dirty, 8);
    assert!(!call.clean());
}

fn spawn_child(test: &str, envs: &[(&str, &str)]) -> (std::process::ExitStatus, String) {
    let out = std::process::Command::new(std::env::current_exe().expect("current_exe"))
        .args([
            "--exact",
            test,
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env_remove("VSV_VK_PIPELINE_BINARY")
        .env_remove("VSV_VK_PIPELINE_BINARY_DISABLE_INTERNAL_CACHE")
        .env("VSV_VK_SMOKE_CHILD", "1")
        .envs(envs.iter().copied())
        .output()
        .expect("spawn probe child");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    (out.status, stdout)
}

fn is_child() -> bool {
    std::env::var("VSV_VK_SMOKE_CHILD").as_deref() == Ok("1")
}

#[test]
#[ignore]
// Private device: child process that checks the pipeline-binary default of a fresh device before and after set_dir.
fn vk_pipeline_binary_default_child() {
    if !is_child() {
        return;
    }
    let backend = create_backend();
    let active_before = backend.pipeline_binary_active();
    let uuid_before = backend.pipeline_cache_uuid_hex().expect("uuid hex");
    let dir = std::env::temp_dir().join(format!("vesuvite-vk-pbin-default-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    backend.pipeline_cache_set_dir(&dir);
    let active_after = backend.pipeline_binary_active();
    let uuid_after = backend.pipeline_cache_uuid_hex().expect("uuid hex");
    backend.shutdown();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(!active_before, "pipeline_binary_active must be false before pipeline_cache_set_dir");
    assert_eq!(uuid_before, uuid_after, "pipeline_cache_uuid_hex changed across pipeline_cache_set_dir");
    println!("PBIN_DEFAULT active={active_after} uuid={uuid_after}");
}

#[test]
fn vk_pipeline_binary_store_defaults_on_and_opt_out_disables_it() {
    let parse = |stdout: &str| -> (bool, String) {
        let rest = stdout
            .lines()
            .find_map(|l| l.split_once("PBIN_DEFAULT ").map(|(_, v)| v.trim()))
            .unwrap_or_else(|| panic!("child printed no PBIN_DEFAULT:\n{stdout}"));
        let mut active = None;
        let mut uuid = None;
        for part in rest.split_whitespace() {
            if let Some(v) = part.strip_prefix("active=") {
                active = Some(v == "true");
            } else if let Some(v) = part.strip_prefix("uuid=") {
                uuid = Some(v.to_owned());
            }
        }
        (
            active.unwrap_or_else(|| panic!("missing active in {rest}")),
            uuid.unwrap_or_else(|| panic!("missing uuid in {rest}")),
        )
    };

    let (status, stdout) = spawn_child("pipeline_binary::vk_pipeline_binary_default_child", &[]);
    assert!(status.success(), "default child failed ({status}):\n{stdout}");
    let (default_active, default_uuid) = parse(&stdout);
    assert_eq!(
        default_uuid.ends_with("-pbin"),
        default_active,
        "uuid suffix mismatch for default device: active={default_active} uuid={default_uuid}"
    );

    let (off_status, off_stdout) = spawn_child(
        "pipeline_binary::vk_pipeline_binary_default_child",
        &[("VSV_VK_PIPELINE_BINARY", "0")],
    );
    assert!(off_status.success(), "opt-out child failed ({off_status}):\n{off_stdout}");
    let (off_active, off_uuid) = parse(&off_stdout);
    assert!(!off_active, "VSV_VK_PIPELINE_BINARY=0 must disable pipeline binary store");
    assert!(
        !off_uuid.ends_with("-pbin"),
        "VSV_VK_PIPELINE_BINARY=0 must not use -pbin cache suffix: {off_uuid}"
    );
}

struct ProbeDevice {
    device: ash::Device,
    get_key: PfnGetPipelineKey,
}

fn create_probe_device(
    inst: &VkInstance,
    disable_internal_cache: bool,
) -> Result<ProbeDevice, String> {
    let vi = &inst.instance;
    let pdev = inst.physical_device;
    let exts = unsafe { vi.enumerate_device_extension_properties(pdev) }
        .map_err(|e| format!("enumerate_device_extension_properties: {e:?}"))?;
    let has = |n: &CStr| {
        exts.iter()
            .any(|e| e.extension_name_as_c_str().ok() == Some(n))
    };
    if !has(PBIN_EXT) || !has(vk::KHR_MAINTENANCE5_NAME) {
        return Err("skip=ext-absent".into());
    }
    let mut q_pbin = PbinFeatures {
        s_type: STYPE_FEATURES,
        p_next: std::ptr::null_mut(),
        pipeline_binaries: vk::FALSE,
    };
    let mut q_maint5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
    let mut q_feats = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut q_pbin)
        .push_next(&mut q_maint5);
    unsafe { vi.get_physical_device_features2(pdev, &mut q_feats) };
    let mut props = PbinProperties {
        s_type: STYPE_PROPERTIES,
        p_next: std::ptr::null_mut(),
        internal_cache: vk::FALSE,
        internal_cache_control: vk::FALSE,
        prefers_internal_cache: vk::FALSE,
        precompiled_internal_cache: vk::FALSE,
        compressed_data: vk::FALSE,
    };
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
    unsafe { vi.get_physical_device_properties2(pdev, &mut props2) };
    println!(
        "PBIN_PROBE_CAPS device={:?} internal_cache={} internal_cache_control={} prefers_internal_cache={} precompiled_internal_cache={} compressed_data={}",
        inst.device_name,
        props.internal_cache,
        props.internal_cache_control,
        props.prefers_internal_cache,
        props.precompiled_internal_cache,
        props.compressed_data
    );
    if q_pbin.pipeline_binaries != vk::TRUE || q_maint5.maintenance5 != vk::TRUE {
        return Err("skip=feature-absent".into());
    }
    if disable_internal_cache && props.internal_cache_control != vk::TRUE {
        return Err("skip=no-internal-cache-control(VUID-09602)".into());
    }
    let families = unsafe { vi.get_physical_device_queue_family_properties(pdev) };
    let family = families
        .iter()
        .position(|f| f.queue_count > 0 && f.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .ok_or("skip=no-compute-queue")? as u32;
    let prio = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&prio)];
    let ext_ptrs = [PBIN_EXT.as_ptr(), vk::KHR_MAINTENANCE5_NAME.as_ptr()];
    let mut e_pbin = PbinFeatures {
        s_type: STYPE_FEATURES,
        p_next: std::ptr::null_mut(),
        pipeline_binaries: vk::TRUE,
    };
    let mut e_maint5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);
    let mut e_ctrl = PbinCacheControl {
        s_type: STYPE_CACHE_CONTROL,
        p_next: std::ptr::null(),
        disable_internal_cache: vk::TRUE,
    };
    let mut info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .enabled_extension_names(&ext_ptrs)
        .push_next(&mut e_pbin)
        .push_next(&mut e_maint5);
    if disable_internal_cache {
        info = info.push_next(&mut e_ctrl);
    }
    let device = unsafe { vi.create_device(pdev, &info, None) }
        .map_err(|e| format!("vkCreateDevice: {e:?}"))?;
    let Some(raw) =
        (unsafe { vi.get_device_proc_addr(device.handle(), c"vkGetPipelineKeyKHR".as_ptr()) })
    else {
        unsafe { device.destroy_device(None) };
        return Err("vkGetPipelineKeyKHR missing".into());
    };
    let get_key =
        unsafe { std::mem::transmute::<unsafe extern "system" fn(), PfnGetPipelineKey>(raw) };
    Ok(ProbeDevice { device, get_key })
}

#[test]
#[ignore]
fn vk_pipeline_binary_key_abi_probe_child() {
    if !is_child() {
        return;
    }
    let disable = std::env::var("VSV_VK_PBIN_PROBE_DISABLE_INTERNAL_CACHE").as_deref() == Ok("1");
    let inst = VkInstance::new(&[]).expect("VkInstance::new failed");
    let pd = match create_probe_device(&inst, disable) {
        Ok(pd) => pd,
        Err(why) if why.starts_with("skip=") => return println!("PBIN_PROBE_SKIP {why}"),
        Err(why) => panic!("probe device: {why}"),
    };
    let handle = pd.device.handle();
    println!("PBIN_PROBE_BEGIN case=global");
    let global = unsafe { probe_key_call(pd.get_key, handle, std::ptr::null()) };
    println!("PBIN_PROBE case=global {}", global.describe());

    let spv = minimal_comp_spv();
    let words: Vec<u32> = spv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let module = unsafe {
        pd.device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
    }
    .expect("create_shader_module");
    let layout = unsafe {
        pd.device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
    }
    .expect("create_pipeline_layout");
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let compute = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let pci = PipelineCreateInfoKhr {
        s_type: STYPE_PIPELINE_CREATE_INFO,
        p_next: (&raw const compute).cast(),
    };
    println!("PBIN_PROBE_BEGIN case=compute");
    let comp = unsafe { probe_key_call(pd.get_key, handle, &pci) };
    println!("PBIN_PROBE case=compute {}", comp.describe());

    unsafe {
        pd.device.destroy_pipeline_layout(layout, None);
        pd.device.destroy_shader_module(module, None);
        pd.device.destroy_device(None);
    }
}

#[test]
#[ignore]
fn vk_pipeline_binary_key_abi_probe() {
    if is_child() {
        return;
    }
    let mut summary = String::from("vkGetPipelineKeyKHR callee-saved/canary probe:\n");
    let mut bad = Vec::new();
    let mut skipped = Vec::new();
    for disable in [false, true] {
        let (status, stdout) = spawn_child(
            "pipeline_binary::vk_pipeline_binary_key_abi_probe_child",
            &[(
                "VSV_VK_PBIN_PROBE_DISABLE_INTERNAL_CACHE",
                if disable { "1" } else { "0" },
            )],
        );
        let lines: Vec<&str> = stdout
            .lines()
            .filter_map(|l| l.find("PBIN_PROBE").map(|i| &l[i..]))
            .collect();
        let status_text = match (status.code(), status.signal()) {
            (Some(code), _) => format!("exit={code}"),
            (None, Some(sig)) => format!("SIGNAL={sig}"),
            (None, None) => "unknown".to_owned(),
        };
        let _ = writeln!(summary, "  disableInternalCache={disable} {status_text}");
        for l in &lines {
            let _ = writeln!(summary, "    {l}");
        }
        skipped.extend(lines.iter().filter(|l| l.starts_with("PBIN_PROBE_SKIP")).map(|l| format!("disableInternalCache={disable} {l}")));
        let begun = lines
            .iter()
            .filter(|l| l.starts_with("PBIN_PROBE_BEGIN"))
            .count();
        let finished = lines
            .iter()
            .filter(|l| l.starts_with("PBIN_PROBE case="))
            .count();
        let ran = |case: &str| lines.iter().filter(|l| l.starts_with(&format!("PBIN_PROBE case={case} "))).count() == 1;
        let complete = lines.iter().any(|l| l.starts_with("PBIN_PROBE_SKIP")) || (ran("global") && ran("compute"));
        if !status.success() || !complete || begun != finished || lines.iter().any(|l| l.contains("verdict=BAD"))
        {
            if let Some(last) = lines
                .iter()
                .rev()
                .find(|l| l.starts_with("PBIN_PROBE_BEGIN"))
                .filter(|_| begun != finished)
            {
                let _ = writeln!(summary, "    crashed inside: {last}");
            }
            bad.push(disable);
        }
    }
    println!("{summary}");
    assert!(
        bad.is_empty(),
        "vkGetPipelineKeyKHR ABI violations or incomplete probes for disableInternalCache={bad:?}\n{summary}"
    );
    if !skipped.is_empty() {
        super::device_gate::skip(skipped.join("; "));
    }
}
