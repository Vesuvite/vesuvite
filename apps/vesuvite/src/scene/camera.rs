//! The title's own scripted camera, flown by us: made, placed, shown and given back.
//!
//! Ported from PengVIn (`crates/pengvin-runtime/src/route/flight.rs`, GPL-3.0). The title stops a
//! script camera no script of its own asked for; while a flight has the screen, that one stop is
//! held back by a detour. What the title streams follows the camera, not the player.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use anyhow::{Context as _, Result, ensure};
use vesuvite_game::hooks::{CodeSite, Native, ScriptCamera};

use super::route::Pose;
use super::world::{Natives, f, vector};

const FOV: f32 = 60.0;
/// The rotation order the title's own scripts give.
const ROTATION_ORDER: u64 = 2;

/// A camera that has the screen.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Rig {
    pub(super) camera: i32,
    pub(super) director: usize,
}

/// The director whose stop is held back; 0 outside a flight.
static GUARDED: AtomicUsize = AtomicUsize::new(0);
static HELD_FROM: AtomicUsize = AtomicUsize::new(0);
static HELD_BACK: AtomicU32 = AtomicU32::new(0);
static STOP: AtomicUsize = AtomicUsize::new(0);

/// Compares every place a flight uses with the mapped title and places the guard.
///
/// # Safety
/// The title is mapped at `base` with `code` its bytes up to the end of its code, and none of its threads runs yet.
pub(super) unsafe fn install(base: usize, code: &[u8], camera: &ScriptCamera) -> Result<()> {
    check(code, &camera.sites())?;
    HELD_FROM.store(base + camera.held_from, Ordering::Relaxed);
    let stop = camera.stop;
    // SAFETY: the caller's promise; the function's bytes are compared again by the detour.
    unsafe { vesuvite_loader::detour(base + stop.rva, stop.entry, stop.rip_relative, stop_entered as *const () as usize, &STOP) }
        .context("the guard on camBaseDirector::StopRendering")
}

pub(super) fn check(code: &[u8], sites: &[CodeSite]) -> Result<()> {
    for site in sites {
        let found = code.get(site.rva..site.rva + site.bytes.len());
        ensure!(found == Some(site.bytes), "{} at title+{:#x} is not the code 1.0.2.1 has there", site.name, site.rva);
    }
    Ok(())
}

/// Adds where the stop was called from as a fourth argument.
#[unsafe(naked)]
extern "win64" fn stop_entered() {
    core::arch::naked_asm!("mov r9, [rsp]", "jmp {guarded}", guarded = sym stop_guarded)
}

extern "win64" fn stop_guarded(director: usize, blend_ms: u32, flag: u8, from: usize) {
    if director != 0 && director == GUARDED.load(Ordering::Acquire) {
        if from == HELD_FROM.load(Ordering::Relaxed) {
            HELD_BACK.fetch_add(1, Ordering::Relaxed);
            return;
        }
        tracing::warn!(from = format_args!("{from:#x}"), blend_ms, "flight: a stop of the script camera is let through");
    }
    // SAFETY: the function as it was, stored by the detour before the title ran.
    let stop: extern "win64" fn(usize, u32, u8) = unsafe { std::mem::transmute(STOP.load(Ordering::Acquire)) };
    stop(director, blend_ms, flag);
}

/// Enters `body`, the code behind `push rsi; push rdi; sub rsp, 28h` and a check, with that frame made.
#[unsafe(naked)]
unsafe extern "win64" fn enter_body(_director: usize, _metadata: u32, _body: usize) -> i32 {
    core::arch::naked_asm!("push rsi", "push rdi", "sub rsp, 0x28", "jmp r8")
}

#[repr(C, align(16))]
struct Vector([f32; 4]);

/// The title's camera functions, on its script thread inside a tick.
pub(super) struct Camera<'a> {
    pub(super) base: usize,
    pub(super) at: &'a ScriptCamera,
    pub(super) natives: &'a Natives<'a>,
}

impl Camera<'_> {
    pub(super) fn begin(&self, pose: &Pose) -> Result<Rig, String> {
        // SAFETY: `install` compared the function; it takes nothing.
        let director = unsafe {
            let get: extern "win64" fn() -> usize = std::mem::transmute(self.base + self.at.director.rva);
            get()
        };
        if director < 0x1_0000 {
            return Err(format!("the title has no script camera director ({director:#x})"));
        }
        let camera = self.create(director);
        if camera < 0 {
            return Err("the title made no script camera".to_owned());
        }
        let rig = Rig { camera, director };
        self.set(Native::SetCamFov, camera, &[f(FOV)]);
        self.place(&rig, pose);
        self.set(Native::SetCamActive, camera, &[1]);
        HELD_BACK.store(0, Ordering::Relaxed);
        GUARDED.store(director, Ordering::Release);
        self.render(director);
        self.focus(pose);
        Ok(rig)
    }

    fn create(&self, director: usize) -> i32 {
        // SAFETY: `install` compared the lock's functions and the camera's code up to the body; the director is live.
        unsafe {
            let enter: extern "win64" fn(usize) = std::mem::transmute(self.base + self.at.lock_enter.rva);
            let leave: extern "win64" fn(usize) = std::mem::transmute(self.base + self.at.lock_leave.rva);
            enter(self.base + self.at.lock);
            let camera = enter_body(director, self.at.metadata, self.base + self.at.create_body);
            leave(self.base + self.at.lock);
            camera
        }
    }

    fn render(&self, director: usize) {
        // SAFETY: `install` compared the function; the director is live.
        unsafe {
            let start: extern "win64" fn(usize, u32, u8) = std::mem::transmute(self.base + self.at.start.rva);
            start(director, 0, 1);
        }
    }

    fn set(&self, native: Native, camera: i32, rest: &[u64]) {
        let mut args = vec![u64::from(camera as u32)];
        args.extend_from_slice(rest);
        self.natives.call(native, &args, 0);
    }

    fn place(&self, rig: &Rig, pose: &Pose) {
        self.set(Native::SetCamCoord, rig.camera, &vector(pose.at));
        let [a, b] = vector([pose.pitch.to_radians(), 0.0, pose.heading.to_radians()]);
        self.set(Native::SetCamRot, rig.camera, &[a, b, ROTATION_ORDER, 0]);
    }

    fn focus(&self, pose: &Pose) {
        let ([x, y, z], [vx, vy, vz]) = (pose.at, pose.velocity);
        let (at, velocity) = (Vector([x, y, z, 0.0]), Vector([vx, vy, vz, 0.0]));
        // SAFETY: `install` compared the function; it reads two aligned vectors.
        unsafe {
            let focus: extern "win64" fn(*const Vector, *const Vector) = std::mem::transmute(self.base + self.at.focus.rva);
            focus(&at, &velocity);
        }
    }

    /// Moves the camera; true if the title had stopped showing it, which is then undone.
    pub(super) fn fly(&self, rig: &Rig, pose: &Pose) -> Result<bool, String> {
        if self.natives.call(Native::DoesCamExist, &[u64::from(rig.camera as u32)], 1)[0] as u32 == 0 {
            GUARDED.store(0, Ordering::Release);
            return Err("the title removed the flight's camera".to_owned());
        }
        self.place(rig, pose);
        self.focus(pose);
        // SAFETY: a dword of the live director.
        let state = unsafe { ((rig.director + self.at.render_state) as *const u32).read_volatile() };
        let stopped = state > 1;
        if stopped {
            self.render(rig.director);
        }
        Ok(stopped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_site_with_other_bytes_is_refused_by_name() {
        let sites = [CodeSite { name: "first", rva: 2, bytes: &[1, 2] }, CodeSite { name: "second", rva: 6, bytes: &[3] }];
        let code = [0, 0, 1, 2, 0, 0, 3];
        assert!(check(&code, &sites).is_ok());
        let why = check(&[0, 0, 1, 2, 0, 0, 4], &sites).unwrap_err().to_string();
        assert!(why.contains("second") && why.contains("title+0x6"), "{why}");
        assert!(check(&code[..6], &sites).is_err(), "outside the code");
    }

    #[test]
    fn only_the_titles_own_stop_of_the_flights_camera_is_held_back() {
        static STOPS: AtomicU32 = AtomicU32::new(0);
        extern "win64" fn stop(_: usize, _: u32, _: u8) {
            STOPS.fetch_add(1, Ordering::Relaxed);
        }
        STOP.store(stop as *const () as usize, Ordering::Release);
        HELD_FROM.store(0x55, Ordering::Relaxed);
        stop_guarded(7, 0, 0, 0x55);
        assert_eq!(STOPS.load(Ordering::Relaxed), 1, "no flight: every stop goes through");
        GUARDED.store(7, Ordering::Release);
        stop_guarded(7, 0, 0, 0x55);
        assert_eq!((STOPS.load(Ordering::Relaxed), HELD_BACK.load(Ordering::Relaxed)), (1, 1));
        stop_guarded(7, 0, 0, 0x99);
        stop_guarded(8, 0, 0, 0x55);
        assert_eq!(STOPS.load(Ordering::Relaxed), 3, "another caller or director is not held back");
        // Through the real entry, whose return address is this test's own code.
        // SAFETY: the entry has the stop's signature.
        let entry: extern "win64" fn(usize, u32, u8) = unsafe { std::mem::transmute(stop_entered as *const ()) };
        entry(7, 0, 0);
        assert_eq!(STOPS.load(Ordering::Relaxed), 4);
        GUARDED.store(0, Ordering::Release);
    }
}
