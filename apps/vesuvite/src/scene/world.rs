//! What a scene asks of the title, and how each ask is one or two of its script functions.
//!
//! Ported from PengVIn (`crates/pengvin-runtime/src/route/mod.rs` and `script_hook.rs`, GPL-3.0):
//! the argument cells of each function are the ones its handler reads in build 1.0.2.1.

use vesuvite_game::hooks::{Native, ScriptCamera};

use super::camera::{Camera, Rig};
use super::fire::Starter;
use super::route::Pose;

/// The title's world, as a scene sees it; a test stands in its own.
pub(super) trait World {
    /// What the world still waits for before the player can be placed, `None` in play.
    fn waiting_for(&self) -> Option<&'static str> {
        None
    }
    fn coords(&self) -> [f32; 3] {
        [0.0; 3]
    }
    fn max_wanted_level(&self, _level: u32) {}
    fn invincible(&self) {}
    /// The interior whose box the player stands in, and whether they are in one of its rooms.
    fn interior(&self) -> Option<Interior> {
        None
    }
    /// The loaded interior one of whose rooms holds this place, whatever the title counts the player in.
    fn room_at(&self, _at: [f32; 3]) -> Option<u32> {
        None
    }
    /// The interior and the room the camera is in: what is drawn follows it, not the player.
    fn view_room(&self) -> Option<(u32, u32)> {
        None
    }
    /// Has the title look again which room holds the player; false where no loaded interior is.
    fn search_room(&self) -> bool {
        false
    }
    fn request_collision(&self, _at: [f32; 3]) {}
    fn collision_loaded(&self) -> bool {
        true
    }
    fn start_teleport(&self, _at: [f32; 3], _radians: f32) {}
    fn teleport_active(&self) -> bool {
        false
    }
    fn finish_teleport(&self) {}
    fn stop_teleport(&self) {}
    fn clock(&self) -> (u32, u32) {
        (0, 0)
    }
    fn set_clock(&self, _h: u32, _m: u32) {}
    /// The hash of the weather the title goes to.
    fn weather(&self) -> u32 {
        0
    }
    fn set_weather(&self, _hash: u32) {}
    /// The gameplay camera's heading and pitch relative to the player, in radians.
    fn camera(&self, _heading: f32, _pitch: f32) {}
    fn time_scale(&self, _scale: f32) {}
    fn wind_speed(&self, _speed: f32) {}
    fn player_visible(&self, _on: bool) {}
    fn player_shown(&self) -> bool {
        true
    }
    /// No new people or traffic: asked each tick.
    fn no_population(&self) {}
    /// Hands the limits that `no_population` keeps set back to the title.
    fn population_back(&self) {}
    /// Those there go, as far as no script of the title holds them.
    fn clear_streets(&self) {}
    /// The people and cars the title lists as near the player.
    fn people(&self) -> Vec<Near> {
        Vec::new()
    }
    fn cars(&self) -> Vec<Near> {
        Vec::new()
    }
    /// The game's clock in milliseconds.
    fn game_ms(&self) -> u32 {
        0
    }
    fn player_frozen(&self, _on: bool) {}
    /// The place so many metres ahead of the player and to their right, at their feet.
    fn beside(&self, _ahead: f32, _right: f32) -> [f32; 3] {
        [0.0; 3]
    }
    /// Asks for a fire on the ground at a place; false if the title takes none.
    fn light(&self, _at: [f32; 3]) -> bool {
        true
    }
    /// A molotov's explosion at a place.
    fn molotov(&self, _at: [f32; 3]) {}
    /// Plants that are objects of their own within `metres` of the player, the nearest of each model.
    fn plants(&self, _metres: f32) -> Vec<Near> {
        Vec::new()
    }
    /// How many fires burn within `metres` of a place.
    fn fires(&self, _at: [f32; 3], _metres: f32) -> u32 {
        0
    }
    /// Asks for an entity to be set on fire.
    fn burn(&self, _id: [u64; 2]) {}
    fn burns(&self, _id: [u64; 2]) -> bool {
        false
    }
    /// Whether the player swims under the surface.
    fn under_water(&self) -> bool {
        false
    }
    /// Gives the screen to a camera of ours at `pose`.
    fn fly_begin(&self, _pose: &Pose) -> Result<Rig, String> {
        Ok(Rig::default())
    }
    /// Moves it; true if the title had taken the screen back, which is then undone.
    fn fly(&self, _rig: &Rig, _pose: &Pose) -> Result<bool, String> {
        Ok(false)
    }
}

/// An interior by its place in the title's list. Its box also covers ground beside the building.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Interior {
    pub(super) index: u32,
    pub(super) loaded: bool,
    pub(super) inside: bool,
    /// The title's hash of the room's name, 0 outside of all.
    pub(super) room: u32,
}

/// A person or car near the player.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Near {
    pub(super) id: [u64; 2],
    pub(super) at: [f32; 3],
    /// How the title came to place it: 1 to 5 are the street's own.
    pub(super) kind: u32,
}

/// The title's hash of a name (Jenkins one-at-a-time, lower case).
pub(super) const fn joaat(name: &[u8]) -> u32 {
    let mut h = 0u32;
    let mut i = 0;
    while i < name.len() {
        h = h.wrapping_add(name[i].to_ascii_lowercase() as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// How far the player's own place is above their feet.
pub(super) const FEET_M: f32 = 1.0;

/// How long an entity set on fire burns, where the title asks.
const ENTITY_S: f32 = 60.0;
/// EXP_TAG_MOLOTOV, by the title's own table of the names (0x61FC9D4: the grenade is 0) and its switch (0x6074BD).
const MOLOTOV: u64 = 2;
/// Plants with a burning form of their own (the effect technique `deferred2gbufffire`) that stand as objects, by the title's hash
/// of the model, from the core of process 101966. All others there are parts of a batch, which no script function can name.
const PLANTS: [u64; 2] = [0xCADA_4197_04DC_0FF0, 0xA376_844F_96D6_ED49];

/// The most argument or result cells any call here has.
const CELLS: usize = 16;

/// What a handler is called with: its argument and result cells, and how many of each.
#[repr(C)]
struct Context {
    args: *mut u64,
    ret: *mut u64,
    argc: i32,
    retc: u32,
}

#[repr(C, align(16))]
struct Cells([u64; CELLS]);

/// The title's script functions, callable on its script thread inside a tick.
pub(super) struct Natives<'a> {
    handlers: &'a [usize; Native::COUNT],
    base: usize,
    camera: &'a ScriptCamera,
}

type Ped = [u64; 2];

pub(super) const fn f(value: f32) -> u64 {
    value.to_bits() as u64
}

pub(super) fn vector([x, y, z]: [f32; 3]) -> [u64; 2] {
    [f(x) | f(y) << 32, f(z)]
}

/// A place as the title returns it.
fn place([xy, z]: [u64; 2]) -> [f32; 3] {
    [xy as u32, (xy >> 32) as u32, z as u32].map(f32::from_bits)
}

impl<'a> Natives<'a> {
    /// # Safety
    /// Each handler is the title's own for its [`Native`], and this is used on the title's script thread, inside a script's outermost call; for a flight, `camera::install` has passed for the title at `base`.
    pub(super) unsafe fn new(handlers: &'a [usize; Native::COUNT], base: usize, camera: &'a ScriptCamera) -> Self {
        Self { handlers, base, camera }
    }

    pub(super) fn call(&self, native: Native, args: &[u64], results: usize) -> [u64; 2] {
        let (mut cells, mut ret) = (Cells([0; CELLS]), Cells([0; CELLS]));
        cells.0[..args.len()].copy_from_slice(args);
        let mut context = Context {
            args: cells.0.as_mut_ptr(),
            ret: if results == 0 { std::ptr::null_mut() } else { ret.0.as_mut_ptr() },
            argc: args.len() as i32,
            retc: results as u32,
        };
        // SAFETY: the promise of `new`; every handler takes the context alone.
        unsafe {
            let handler: extern "win64" fn(*mut Context) = std::mem::transmute(self.handlers[native as usize]);
            handler(&mut context);
        }
        [ret.0[0], ret.0[1]]
    }

    fn flag(&self, native: Native, args: &[u64]) -> bool {
        self.call(native, args, 1)[0] & 0xFF != 0
    }

    fn player(&self) -> Ped {
        self.call(Native::PlayerPedId, &[], 2)
    }

    fn coords_of(&self, [a, b]: Ped) -> [f32; 3] {
        place(self.call(Native::GetEntityCoords, &[a, b, 1], 2))
    }

    /// The array `list` makes in the title's script memory, as entities.
    fn near(&self, list: Native, more: &[u64]) -> Vec<Near> {
        let ([a, b], mut array) = (self.player(), 0u64);
        let args = [&[a, b, (&raw mut array) as u64][..], more].concat();
        self.call(list, &args, 0);
        // SAFETY: the title wrote the address of an array it has just made, on this thread, or nothing.
        let found = unsafe { entities((&raw const array).read_volatile() as *const u8) };
        let kind = |[a, b]: Ped| self.call(Native::GetPopulationType, &[a, b], 1)[0] as u32;
        found.into_iter().filter(|&id| id != [a, b]).map(|id| Near { id, at: self.coords_of(id), kind: kind(id) }).collect()
    }
}

/// The entities of a script array: its count at +8, the size of an item at +10h, the items from +28h.
///
/// # Safety
/// `array` is null or a whole array of the title's.
unsafe fn entities(array: *const u8) -> Vec<Ped> {
    const MOST: u32 = 1024;
    if array.is_null() {
        return Vec::new();
    }
    // SAFETY: an array's header, and as many items as it counts.
    unsafe {
        let word = |at: usize| array.add(at).cast::<u32>().read_unaligned();
        let (count, size) = (word(8), word(0x10));
        if count > MOST || size as usize != size_of::<Ped>() {
            tracing::error!(count, size, "scene: a list of the title's is not what this build should give; who is near is not known");
            return Vec::new();
        }
        let items = array.add(0x28).cast::<Ped>();
        (0..count as usize).map(|i| items.add(i).read_unaligned()).filter(|id| *id != [0; 2]).collect()
    }
}

impl World for Natives<'_> {
    fn waiting_for(&self) -> Option<&'static str> {
        let on = |native| self.flag(native, &[]);
        let me = self.player();
        if me == [0; 2] {
            Some("the player")
        } else if on(Native::GetIsLoadingScreenActive) || on(Native::IsLoadSceneActive) {
            Some("the world to load")
        } else if on(Native::IsPlayerSwitchInProgress) || on(Native::IsCutscenePlaying) {
            Some("a cutscene or player switch to end")
        } else if !on(Native::IsScreenFadedIn) {
            Some("the screen to fade in")
        } else if !self.flag(Native::HasCollisionLoadedAroundEntity, &me) {
            Some("collision around the player")
        } else if !on(Native::IsGameplayCamRendering) {
            Some("the gameplay camera")
        } else {
            None
        }
    }

    fn coords(&self) -> [f32; 3] {
        self.coords_of(self.player())
    }

    fn max_wanted_level(&self, level: u32) {
        self.call(Native::SetMaxWantedLevel, &[u64::from(level)], 0);
    }

    fn invincible(&self) {
        let [a, b] = self.player();
        self.call(Native::SetEntityInvincible, &[a, b, 1], 0);
    }

    /// An interior's number is its index and, in the low byte, how often that place in the list was given anew; 0 is none.
    fn interior(&self) -> Option<Interior> {
        let me = self.player();
        let at = self.call(Native::GetInteriorAtCoords, &vector(self.coords_of(me)), 1)[0] as u32;
        let inside = self.call(Native::GetInteriorFromEntity, &me, 1)[0] as u32;
        let id = if inside == 0 { at } else { inside };
        (id != 0).then(|| Interior {
            index: id >> 8,
            loaded: self.flag(Native::IsInteriorReady, &[u64::from(id)]),
            inside: inside != 0,
            room: self.call(Native::GetRoomKeyFromEntity, &me, 1)[0] as u32,
        })
    }

    /// Despite the function's name no collision is asked: it sums up the closed volumes of the loaded rooms (title+0x4DECF40).
    fn room_at(&self, at: [f32; 3]) -> Option<u32> {
        let id = self.call(Native::GetInteriorFromCollision, &vector(at), 1)[0] as u32;
        (id != 0).then_some(id >> 8)
    }

    fn view_room(&self) -> Option<(u32, u32)> {
        let id = self.call(Native::GetInteriorFromPrimaryView, &[], 1)[0] as u32;
        (id != 0).then(|| (id >> 8, self.call(Native::GetRoomKeyForGameViewport, &[], 1)[0] as u32))
    }

    /// The entity, the interior, and a room's hash this build does not read: it takes the entity out of its room and asks for a
    /// new search by its place (title+0x3EB37F0), and does nothing where the interior is not loaded.
    fn search_room(&self) -> bool {
        let [a, b] = self.player();
        let id = self.call(Native::GetInteriorAtCoords, &vector(self.coords_of([a, b])), 1)[0];
        if id as u32 == 0 || !self.flag(Native::IsInteriorReady, &[id]) {
            return false;
        }
        self.call(Native::ForceRoomForEntity, &[a, b, id, 0], 0);
        true
    }

    fn request_collision(&self, at: [f32; 3]) {
        self.call(Native::RequestCollisionAtCoord, &vector(at), 0);
    }

    fn collision_loaded(&self) -> bool {
        self.flag(Native::HasCollisionLoadedAroundEntity, &self.player())
    }

    /// Player 0 is the local one; the last five cells are flags the title's own calls leave 0.
    fn start_teleport(&self, at: [f32; 3], radians: f32) {
        let [xy, z] = vector(at);
        self.call(Native::StartPlayerTeleport, &[0, xy, z, f(radians), 0, 0, 0, 0, 0], 0);
    }

    fn teleport_active(&self) -> bool {
        self.flag(Native::IsPlayerTeleportActive, &[])
    }

    fn finish_teleport(&self) {
        self.flag(Native::UpdatePlayerTeleport, &[0]);
    }

    fn stop_teleport(&self) {
        self.call(Native::StopPlayerTeleport, &[], 0);
    }

    fn clock(&self) -> (u32, u32) {
        let read = |native| self.call(native, &[], 1)[0] as u32;
        (read(Native::GetClockHours), read(Native::GetClockMinutes))
    }

    fn set_clock(&self, h: u32, m: u32) {
        self.call(Native::SetClockTime, &[u64::from(h), u64::from(m), 0, 0], 0);
    }

    fn weather(&self) -> u32 {
        self.call(Native::GetNextWeatherType, &[], 1)[0] as u32
    }

    fn set_weather(&self, hash: u32) {
        self.call(Native::SetWeatherType, &[u64::from(hash), 1, 1, 0, 0, 0, 0], 0);
    }

    fn camera(&self, heading: f32, pitch: f32) {
        self.call(Native::SetCamRelative, &[f(heading), f(pitch), f(1.0)], 0);
    }

    fn time_scale(&self, scale: f32) {
        self.call(Native::SetTimeScale, &[f(scale)], 0);
    }

    fn wind_speed(&self, speed: f32) {
        self.call(Native::SetWindSpeed, &[f(speed)], 0);
    }

    fn player_visible(&self, on: bool) {
        let [a, b] = self.player();
        self.call(Native::SetEntityVisible, &[a, b, u64::from(on)], 0);
    }

    fn player_shown(&self) -> bool {
        self.flag(Native::IsEntityVisible, &self.player())
    }

    fn no_population(&self) {
        for native in [
            Native::SetPedDensity,
            Native::SetWanderingPedDensity,
            Native::SetMaxPedDensity,
            Native::SetVehicleDensity,
            Native::SetRandomVehicleDensity,
            Native::SetParkedVehicleDensity,
        ] {
            self.call(native, &[f(0.0)], 0);
        }
        self.call(Native::PausePerscharSpawning, &[], 0);
    }

    fn population_back(&self) {
        self.call(Native::SetMaxPedDensity, &[f(1.0)], 0);
        self.call(Native::AllowPerscharSpawning, &[], 0);
    }

    /// Through the title's own population: CLEAR_AREA deleted entities the title still held, and it faulted (PengVIn).
    /// The three flags would also take what scripts hold and people in cars from under their wheels.
    fn clear_streets(&self) {
        self.call(Native::ClearAmbientRoadPopulation, &[], 0);
        self.call(Native::ClearAllPeds, &[0, 0, 0], 0);
    }

    /// The last cell is the population type to leave out: none.
    fn people(&self) -> Vec<Near> {
        self.near(Native::GetNearbyPeds, &[u64::from(u32::MAX)])
    }

    fn cars(&self) -> Vec<Near> {
        self.near(Native::GetNearbyVehicles, &[])
    }

    fn game_ms(&self) -> u32 {
        self.call(Native::GetGameTimer, &[], 1)[0] as u32
    }

    fn player_frozen(&self, on: bool) {
        let [a, b] = self.player();
        self.call(Native::FreezeEntityPosition, &[a, b, u64::from(on)], 0);
    }

    /// GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS: the entity, then the offset (right, ahead, up).
    fn beside(&self, ahead: f32, right: f32) -> [f32; 3] {
        let ([a, b], [xy, z]) = (self.player(), vector([right, ahead, -FEET_M]));
        place(self.call(Native::GetOffsetInWorld, &[a, b, xy, z], 2))
    }

    /// Not by START_SCRIPT_FIRE, which needs a script with a handler: see `ground`.
    fn light(&self, at: [f32; 3]) -> bool {
        // SAFETY: the promise of `new`; `Starter::check` has passed for a scene with this step.
        unsafe { Starter::new(self.base, self.camera).light(at) }
    }

    /// The place, the kind, how much damage, heard, not seen, how much the camera shakes.
    fn molotov(&self, at: [f32; 3]) {
        let [xy, z] = vector(at);
        self.call(Native::AddExplosion, &[xy, z, MOLOTOV, f(1.0), 1, 0, f(0.0)], 0);
    }

    /// The place, metres, the model's hash, a cell not read, and whether only the calling script's own count: that alone asks for a
    /// script's handler.
    fn plants(&self, metres: f32) -> Vec<Near> {
        let [xy, z] = vector(self.coords());
        let closest = |model: &u64| self.call(Native::GetClosestObject, &[xy, z, f(metres), *model, 0, 0], 2);
        PLANTS.iter().map(closest).filter(|&id| id != [0; 2]).map(|id| Near { id, at: self.coords_of(id), kind: 0 }).collect()
    }

    fn fires(&self, at: [f32; 3], metres: f32) -> u32 {
        let [xy, z] = vector(at);
        self.call(Native::GetNumberOfFiresInRange, &[xy, z, f(metres)], 1)[0] as u32
    }

    /// The entity, seconds (not read for a vehicle, which burns as long as the title has them burn), the part of it
    /// (-1: the title's choice) and flags.
    fn burn(&self, [a, b]: Ped) {
        self.call(Native::StartEntityFire, &[a, b, f(ENTITY_S), u64::from(u32::MAX), 0], 0);
    }

    fn burns(&self, id: Ped) -> bool {
        self.flag(Native::IsEntityOnFire, &id)
    }

    fn under_water(&self) -> bool {
        self.flag(Native::IsSwimmingUnderWater, &self.player())
    }

    fn fly_begin(&self, pose: &Pose) -> Result<Rig, String> {
        Camera { base: self.base, at: self.camera, natives: self }.begin(pose)
    }

    fn fly(&self, rig: &Rig, pose: &Pose) -> Result<bool, String> {
        Camera { base: self.base, at: self.camera, natives: self }.fly(rig, pose)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    type Seen = (Vec<u64>, u32, bool);

    thread_local! {
        static SEEN: RefCell<Vec<Seen>> = const { RefCell::new(Vec::new()) };
    }

    /// A handler: notes its arguments and answers x 1, y 2, z 3 where a result is asked for.
    extern "win64" fn handler(context: *mut Context) {
        // SAFETY: called by `Natives::call` alone, with its live cells.
        unsafe {
            let c = &*context;
            let args = std::slice::from_raw_parts(c.args, c.argc as usize).to_vec();
            SEEN.with_borrow_mut(|s| s.push((args, c.retc, c.ret.is_null())));
            if !c.ret.is_null() {
                *c.ret = vector([1.0, 2.0, 3.0])[0];
                *c.ret.add(1) = vector([1.0, 2.0, 3.0])[1];
            }
        }
    }

    #[test]
    fn a_call_hands_over_its_cells_and_reads_the_answer() {
        let handlers = [handler as *const () as usize; Native::COUNT];
        // SAFETY: every handler is the test's own.
        let camera = vesuvite_game::hooks::hooks(crate::scene::tests::BUILD).unwrap().script_vm.unwrap().camera;
        let natives = unsafe { Natives::new(&handlers, 0, camera) };
        assert_eq!(natives.coords(), [1.0, 2.0, 3.0]);
        natives.start_teleport([4.0, 5.0, 6.0], 0.5);
        natives.set_clock(12, 30);
        let seen = SEEN.with_borrow_mut(std::mem::take);
        let [ped, z] = vector([1.0, 2.0, 3.0]);
        let [xy, high] = vector([4.0, 5.0, 6.0]);
        assert_eq!(seen[1], (vec![ped, z, 1], 2, false), "GET_ENTITY_COORDS(ped, alive)");
        assert_eq!(seen[2], (vec![0, xy, high, f(0.5), 0, 0, 0, 0, 0], 0, true), "START_PLAYER_TELEPORT");
        assert_eq!(seen[3], (vec![12, 30, 0, 0], 0, true), "SET_CLOCK_TIME");
        assert_eq!(natives.beside(4.0, -2.0), [1.0, 2.0, 3.0]);
        natives.fires([4.0, 5.0, 6.0], 3.0);
        natives.burn([7, 8]);
        assert!(!natives.burns([7, 8]), "the low byte of x = 1.0 is 0");
        let seen = SEEN.with_borrow_mut(std::mem::take);
        let [offset, down] = vector([-2.0, 4.0, -1.0]);
        assert_eq!(seen[1], (vec![ped, z, offset, down], 2, false), "GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS(ped, right, ahead, up)");
        assert_eq!(seen[2], (vec![xy, high, f(3.0)], 1, false), "GET_NUMBER_OF_FIRES_IN_RANGE");
        assert_eq!(seen[3], (vec![7, 8, f(60.0), 0xFFFF_FFFF, 0], 0, true), "START_ENTITY_FIRE");
        assert_eq!(seen[4], (vec![7, 8], 1, false), "IS_ENTITY_ON_FIRE");
        assert_eq!(natives.interior(), Some(Interior { index: 0x3F_8000, loaded: false, inside: true, room: 0x3F80_0000 }));
        let seen = SEEN.with_borrow_mut(std::mem::take);
        assert_eq!(seen[2], (vec![ped, z], 1, false), "GET_INTERIOR_AT_COORDS");
        assert_eq!(seen[3], (vec![ped, z], 1, false), "GET_INTERIOR_FROM_ENTITY");
        assert_eq!(seen[4], (vec![0x3F80_0000], 1, false), "IS_INTERIOR_READY");
        assert_eq!(seen[5], (vec![ped, z], 1, false), "GET_ROOM_KEY_FROM_ENTITY");
        assert_eq!(natives.room_at([4.0, 5.0, 6.0]), Some(0x3F_8000));
        assert_eq!(natives.view_room(), Some((0x3F_8000, 0x3F80_0000)));
        assert!(!natives.search_room(), "IS_INTERIOR_READY's low byte is 0: nothing is asked of an interior that is not loaded");
        let seen = SEEN.with_borrow_mut(std::mem::take);
        assert_eq!(seen[0], (vec![xy, high], 1, false), "GET_INTERIOR_FROM_COLLISION");
        assert_eq!((&seen[1], &seen[2]), (&(vec![], 1, false), &(vec![], 1, false)), "the view's interior and room");
        assert_eq!(seen.len(), 7, "FORCE_ROOM_FOR_ENTITY is not reached");
        natives.molotov([4.0, 5.0, 6.0]);
        assert_eq!(natives.plants(9.0).len(), 2);
        let seen = SEEN.with_borrow_mut(std::mem::take);
        assert_eq!(seen[0], (vec![xy, high, 2, f(1.0), 1, 0, 0], 0, true), "ADD_EXPLOSION");
        let asks: Vec<_> = seen.iter().filter(|s| s.0.len() == 6).collect();
        assert_eq!(asks.len(), 2);
        assert_eq!(*asks[0], (vec![ped, z, f(9.0), 0xCADA_4197_04DC_0FF0, 0, 0], 2, false), "GET_CLOSEST_OBJECT_OF_TYPE");
    }

    #[test]
    fn a_list_of_the_titles_is_read_by_its_own_count_and_no_other_shape_is() {
        let mut array = [0u64; 5 + 2 * 4];
        let header = |count: u64, room: u64, size: u64| (count | room << 32, size);
        (array[1], array[2]) = header(3, 4, 16);
        array[5..13].copy_from_slice(&[11, 12, 0, 0, 31, 32, 0xBAD, 0xBAD]);
        // SAFETY: a whole array of the test's own; the last item is room beyond its count.
        let read = |array: &[u64]| unsafe { entities(array.as_ptr().cast()) };
        assert_eq!(read(&array), [[11, 12], [31, 32]]);
        (array[1], array[2]) = header(3, 4, 8);
        assert!(read(&array).is_empty(), "items of another size");
        (array[1], array[2]) = header(1 << 20, 4, 16);
        assert!(read(&array).is_empty(), "a count no list has");
        // SAFETY: null is an answer the title may give.
        assert!(unsafe { entities(std::ptr::null()) }.is_empty());
    }

    #[test]
    fn a_name_hashes_as_the_title_hashes_it() {
        assert_eq!(joaat(b"adder"), 0xB779_A091);
        assert_eq!(joaat(b"AM_Sunny"), joaat(b"am_sunny"));
    }
}
