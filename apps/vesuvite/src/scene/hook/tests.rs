use super::*;

#[test]
fn a_run_that_never_enters_or_whose_scripts_stand_is_ended() {
    let s = Duration::from_secs;
    assert_eq!(standing(s(899), false, 0), None);
    assert!(standing(s(900), false, 0).unwrap().contains("not reached"));
    assert_eq!(standing(s(1_000), true, 900_000), None);
    assert!(standing(s(1_020), true, 900_000).unwrap().contains("stood for 120 s"));
}

/// Checks the title on this machine: its hash, the hook's bytes and every script function.
#[test]
#[ignore = "reads the title: VSV_GAME_EXE=... cargo test -p vesuvite scene -- --ignored"]
fn the_title_on_this_machine_has_every_address() {
    let exe = std::env::var_os("VSV_GAME_EXE").expect("VSV_GAME_EXE names the title's executable");
    let file = std::fs::read(exe).unwrap();
    let hash = blake3::hash(&file).to_hex();
    let vm = vesuvite_game::hooks::hooks(&hash).and_then(|h| h.script_vm).expect("a build with a table");
    let info = vesuvite_pe::ImageInfo::parse(&file).unwrap();
    let mut image = vec![0u8; info.size_of_image as usize];
    for s in &info.sections {
        let len = s.file_size.min(s.virtual_size) as usize;
        image[s.rva as usize..][..len].copy_from_slice(&file[s.file_offset as usize..][..len]);
    }
    let range = |name: &str| {
        let s = info.sections.iter().find(|s| s.name == name).unwrap();
        s.rva as usize..(s.rva + s.virtual_size) as usize
    };
    assert_eq!(&image[vm.call.rva..][..vm.call.entry.len()], vm.call.entry);
    let functions = addresses::functions(&image[range(".pdata")]);
    let found = addresses::handlers(&image, range(".text"), &functions, vm.natives).unwrap();
    assert!(vm.natives.iter().all(|n| found[n.native as usize] == n.rva));
    camera::check(&image[..range(".text").end], &vm.camera.sites()).unwrap();
    camera::check(&image[..range(".text").end], &[vm.reset.ask, vm.reset.begins, vm.reset.ends]).unwrap();
    Starter::check(&image[..range(".text").end], vm.camera).unwrap();
    let data = range(".data");
    assert!(data.contains(&vm.frame_number) && data.contains(&vm.player_ped));
}

/// The interpreter's entry as the title has it, over a body of ours: hooked, it still returns its result, and the hook sees `rcx`.
#[test]
#[cfg(target_os = "linux")]
fn the_hooked_entry_runs_the_hook_first_and_then_the_function_unchanged() {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    unsafe extern "C" fn seen(regs: *mut Regs) {
        // SAFETY: the thunk's saved registers.
        SEEN.store(unsafe { (*regs).rcx }, Ordering::Relaxed);
    }
    let entry = vesuvite_game::hooks::hooks(crate::scene::tests::BUILD).unwrap().script_vm.unwrap().call.entry;
    // lea rax, [rcx+rdx]; add rax, r8; add rax, r9; add rsp, 30h; pop rbx, rbp, rdi, rsi, r12, r14, r15; ret.
    let body = [
        0x48, 0x8D, 0x04, 0x11, 0x4C, 0x01, 0xC0, 0x4C, 0x01, 0xC8, 0x48, 0x83, 0xC4, 0x30, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41,
        0x5E, 0x41, 0x5F, 0xC3,
    ];
    // SAFETY: a page of the test's own, written before it runs, hooked while nothing runs it.
    let f: extern "win64" fn(u64, u64, u64, u64) -> u64 = unsafe {
        let prot = libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC;
        let page = libc::mmap(std::ptr::null_mut(), 4096, prot, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0).cast::<u8>();
        assert_ne!(page, libc::MAP_FAILED.cast());
        std::ptr::copy_nonoverlapping(entry.as_ptr(), page, entry.len());
        std::ptr::copy_nonoverlapping(body.as_ptr(), page.add(entry.len()), body.len());
        let mut other = entry.to_vec();
        other[0] ^= 1;
        assert!(callhook::hook_entry(page as usize, &other, seen).is_err(), "other bytes are refused");
        callhook::hook_entry(page as usize, entry, seen).unwrap();
        std::mem::transmute(page)
    };
    assert_eq!(f(1_000, 200, 30, 4), 1_234);
    assert_eq!(SEEN.load(Ordering::Relaxed), 1_000);
}
