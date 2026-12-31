//! A split host's title threads by role, in a process of its own: the split is set once per process.
#![cfg(target_os = "linux")]

use vesuvite_gpu::ccd::roles::{Role, noticed};

/// The calling thread's processors, 0 to 63.
fn current() -> u64 {
    // SAFETY: `cpu_set_t` is plain data and `set` is valid for the size given.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        assert_eq!(libc::sched_getaffinity(0, std::mem::size_of_val(&set), &mut set), 0);
        (0..64).filter(|&cpu| libc::CPU_ISSET(cpu, &set)).fold(0, |all, cpu| all | 1 << cpu)
    }
}

fn after(role: Role) -> u64 {
    std::thread::spawn(move || {
        noticed(role);
        current()
    })
    .join()
    .expect("the title thread")
}

#[test]
fn threads_seen_working_on_the_frame_move_to_its_ccd_and_audio_stays() {
    let all = current();
    let frame = all & all.wrapping_neg();
    assert_eq!(after(Role::Recorder), all, "an unsplit host binds nothing");
    vesuvite_gpu::ccd::set_split(frame, all & !frame, all);
    if all == frame {
        eprintln!("one processor: nothing to tell apart");
        return;
    }
    for role in [Role::Recorder, Role::Render, Role::Submit] {
        assert_eq!(after(role), frame, "{role:?}");
    }
    assert_eq!(after(Role::Audio), all);
}
