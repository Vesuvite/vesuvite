//! A fire on the ground, by the title's own start of a fire (build 1.0.2.1).
//!
//! START_SCRIPT_FIRE makes this request, has the fire started, and then gives it to the handler of the current script.
//! Our tick runs in whichever script comes first in a frame, mostly a plain one: those have no handler, and the title
//! faulted on the null (title+0x19F4535). START_ENTITY_FIRE starts its fire by the same function and gives it to nobody;
//! so do we. The fire ends with its time, not with a script.

use vesuvite_game::hooks::{CodeSite, START_FIRE, ScriptCamera};

use super::super::camera;

/// How long it burns, longer than any scene looks at it.
const BURN_S: f32 = 600.0;

/// What the title's function reads, as START_SCRIPT_FIRE fills it (0x29E8970).
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
struct Request {
    at: [f32; 4],
    /// What burns; null: the ground.
    entity: usize,
    /// The part of the entity; -1: none named.
    part: i32,
    /// 0 and 1 in every request of the title's.
    from: f32,
    to: f32,
    seconds: f32,
    /// The hash of a kind of fire; 0: none named.
    kind: u32,
    /// -1: not said.
    unsaid: [f32; 2],
    /// 4 is for ever.
    flags: u32,
}

const _: () = assert!(std::mem::offset_of!(Request, part) == 0x18 && std::mem::offset_of!(Request, flags) == 0x34);

impl Request {
    fn new([x, y, z]: [f32; 3]) -> Self {
        Self { at: [x, y, z, 0.0], entity: 0, part: -1, from: 0.0, to: 1.0, seconds: BURN_S, kind: 0, unsaid: [-1.0; 2], flags: 0 }
    }
}

/// The addresses of the title's function, and of the script lock every script function is under.
#[derive(Debug, Clone, Copy)]
pub(in super::super) struct Starter {
    start: usize,
    enter: usize,
    leave: usize,
    lock: usize,
}

impl Starter {
    fn sites(camera: &ScriptCamera) -> [CodeSite; 4] {
        [START_FIRE, camera.lock_enter, camera.lock_leave, camera.lock_named]
    }

    /// Compares every place this uses with the title's `code`.
    pub(in super::super) fn check(code: &[u8], camera: &ScriptCamera) -> anyhow::Result<()> {
        camera::check(code, &Self::sites(camera))
    }

    pub(in super::super) fn new(base: usize, camera: &ScriptCamera) -> Self {
        Self { start: base + START_FIRE.rva, enter: base + camera.lock_enter.rva, leave: base + camera.lock_leave.rva, lock: base + camera.lock }
    }

    /// Asks for a fire at a place; false if the title takes none.
    ///
    /// # Safety
    /// The addresses are the title's (`check`), and this runs on its script thread, outside the lock's own functions.
    pub(in super::super) unsafe fn light(&self, at: [f32; 3]) -> bool {
        let request = Request::new(at);
        // SAFETY: the caller's promise; the function reads the request alone and keeps no pointer to it.
        unsafe {
            let enter: extern "win64" fn(usize) = std::mem::transmute(self.enter);
            let start: extern "win64" fn(*const Request) -> i32 = std::mem::transmute(self.start);
            let leave: extern "win64" fn(usize) = std::mem::transmute(self.leave);
            enter(self.lock);
            let number = start(&request);
            leave(self.lock);
            number != -1
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use super::*;

    #[derive(Debug, PartialEq)]
    enum Did {
        Enter(usize),
        Start([u32; 14]),
        Leave(usize),
    }

    thread_local! {
        static DID: RefCell<Vec<Did>> = const { RefCell::new(Vec::new()) };
        static NUMBER: Cell<i32> = const { Cell::new(1) };
    }

    fn did(what: Did) {
        DID.with_borrow_mut(|d| d.push(what));
    }
    extern "win64" fn enter(lock: usize) {
        did(Did::Enter(lock));
    }
    extern "win64" fn leave(lock: usize) {
        did(Did::Leave(lock));
    }
    extern "win64" fn start(request: *const Request) -> i32 {
        assert!(request.is_aligned(), "the title loads the place with an aligned move");
        // SAFETY: a live request, 0x38 bytes of it without a gap.
        did(Did::Start(unsafe { request.cast::<[u32; 14]>().read() }));
        NUMBER.get()
    }

    /// The first eleven words are those START_SCRIPT_FIRE itself had made on the stack of the run that faulted behind it
    /// (process 101966, 25 Dec 2026), where the title's function had taken the fire as number 1; the last three, by then
    /// overwritten, are read from the code that fills them.
    #[test]
    fn the_request_is_the_titles_own_and_the_start_is_under_the_lock() {
        const TITLES: [u32; 14] =
            [0xC43A_2000, 0x4561_2000, 0x413E_B596, 0, 0, 0, 0xFFFF_FFFF, 0, 0x3F80_0000, 0x4416_0000, 0, 0xBF80_0000, 0xBF80_0000, 0];
        let starter = Starter { start: start as *const () as usize, enter: enter as *const () as usize, leave: leave as *const () as usize, lock: 7 };
        let place = [0xC43A_2000, 0x4561_2000, 0x413E_B596].map(f32::from_bits);
        // SAFETY: every function is the test's own.
        assert!(unsafe { starter.light(place) });
        assert_eq!(DID.take(), [Did::Enter(7), Did::Start(TITLES), Did::Leave(7)]);
        NUMBER.set(-1);
        // SAFETY: as above.
        assert!(!unsafe { starter.light(place) }, "-1: no fire was taken");
        assert_eq!(DID.take().len(), 3, "the lock is left then too");
    }

    #[test]
    fn the_addresses_are_the_builds_and_other_code_there_is_refused_by_name() {
        let camera = vesuvite_game::hooks::hooks(crate::scene::tests::BUILD).unwrap().script_vm.unwrap().camera;
        let s = Starter::new(0x1_4000_0000, camera);
        assert_eq!([s.start, s.enter, s.leave, s.lock], [0x1_43A1_1DD0, 0x1_4000_4B40, 0x1_44D9_DAB0, 0x1_4AAD_44E0]);
        let sites = Starter::sites(camera);
        let mut code = vec![0u8; sites.iter().map(|s| s.rva + s.bytes.len()).max().unwrap()];
        for site in sites {
            code[site.rva..][..site.bytes.len()].copy_from_slice(site.bytes);
        }
        Starter::check(&code, camera).unwrap();
        code[START_FIRE.rva + 22] ^= 1;
        let why = Starter::check(&code, camera).unwrap_err().to_string();
        assert!(why.contains(START_FIRE.name) && why.contains("title+0x3a11dd0"), "{why}");
    }
}
