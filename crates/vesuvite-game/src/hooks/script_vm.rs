//! The title's script interpreter and the script functions (natives) a scene calls.
//!
//! Ported from PengVIn (`crates/pengvin-runtime/src/script_hook.rs`, GPL-3.0): the interpreter's
//! entry, the thread offsets and each native's id and handler. All of them were compared with this
//! build's executable: every id is in `.text` once, in the handler listed for it.

use super::*;

/// How a scene gets a turn on the title's script thread (`apps/vesuvite` `scene`).
#[derive(Debug, Clone, Copy)]
pub struct ScriptVm {
    /// `script_call(thread, ..)`: runs one call of a script; every script's tick goes through it.
    pub call: Function,
    /// Offset in the image of the title's frame number (a dword).
    pub frame_number: usize,
    /// Offset in the image of the player's ped pointer, null until the world has one.
    pub player_ped: usize,
    /// Offsets in the thread's static TLS block: the current script thread, its id, and whether the interpreter is up.
    pub tls_thread: usize,
    pub tls_id: usize,
    pub tls_ready: usize,
    /// Offsets in a script thread: its instance, and how many of its calls are under way.
    pub thread_instance: usize,
    pub thread_calls: usize,
    /// Offset in an instance of its id.
    pub instance_id: usize,
    pub natives: &'static [NativeAddress],
    pub camera: &'static ScriptCamera,
    pub reset: &'static FrameReset,
}

/// The title's frame reset (0x2473560): at a frame boundary the render thread frees the alias pool, makes the targets, pools and passes anew and builds the pool again.
#[derive(Debug, Clone, Copy)]
pub struct FrameReset {
    /// Offsets in the image of two bytes: 1 asks for a reset, and the reset clears it; 1 while a reset runs, cleared behind the new pool.
    pub request: usize,
    pub running: usize,
    /// The title's own function that asks, and where the reset sets and clears the second byte.
    pub ask: CodeSite,
    pub begins: CodeSite,
    pub ends: CodeSite,
}

pub(super) const RESET: FrameReset = FrameReset {
    request: 0x75D_E420,
    running: 0x75D_E421,
    // mov byte [request], 1; ret.
    ask: CodeSite { name: "the request for a frame reset", rva: 0x247_3670, bytes: &[0xC6, 0x05, 0xA9, 0xAD, 0x16, 0x05, 0x01, 0xC3] },
    begins: CodeSite { name: "the frame reset's begin", rva: 0x247_35A4, bytes: &[0xC6, 0x05, 0x76, 0xAE, 0x16, 0x05, 0x01] },
    ends: CodeSite { name: "the frame reset's end", rva: 0x247_3619, bytes: &[0xC6, 0x05, 0x01, 0xAE, 0x16, 0x05, 0x00] },
};

/// A place in the title's code and the bytes it must have.
#[derive(Debug, Clone, Copy)]
pub struct CodeSite {
    pub name: &'static str,
    pub rva: usize,
    pub bytes: &'static [u8],
}

/// `StartFire(request) -> number`: the title's own start of a fire, -1 if it takes none. START_SCRIPT_FIRE (0x3C170A0) and
/// START_ENTITY_FIRE (0x3C16D70) both end here. The first then gives the fire to the current script's handler, unasked
/// whether that script has one; most have none, and it faults (title+0x19F4535). So a scene calls this.
pub const START_FIRE: CodeSite = CodeSite {
    name: "the title's start of a fire",
    rva: 0x3A1_1DD0,
    // push r15, r14, r13, r12, rsi, rdi, rbp, rbx; sub rsp, 118h; mov rdi, [rcx+10h]: the entity; mov rsi, rcx; test rdi, rdi; je; mov cl, [rdi+30h].
    bytes: &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x18, 0x01, 0x00, 0x00, 0x48, 0x8B, 0x79,
        0x10, 0x48, 0x89, 0xCE, 0x48, 0x85, 0xFF, 0x74, 0x29, 0x8A, 0x4F, 0x30,
    ],
};

/// The title's own scripted camera, for a flight. Ported from PengVIn
/// (`crates/pengvin-runtime/src/route/flight.rs`, GPL-3.0); the names are its.
#[derive(Debug, Clone, Copy)]
pub struct ScriptCamera {
    /// `GetScriptCamDirector() -> director`.
    pub director: CodeSite,
    /// `camScriptDirector::CreateCamera(director, metadata) -> handle`, entered at `create_body`
    /// past its check of a flag that is 0 in play; the body does not read the flag.
    pub create: CodeSite,
    pub create_body: usize,
    /// `camBaseDirector::StartRendering(director, blend ms, flag)`.
    pub start: CodeSite,
    /// `camBaseDirector::StopRendering(director, blend ms, flag)`; the call that returns to
    /// `held_from` is the title's own stop of a script camera no script asked for.
    pub stop: Function,
    pub stop_call: CodeSite,
    pub held_from: usize,
    /// `Streaming_SetFocusPosAndVel(position, velocity)`: what the title streams around.
    pub focus: CodeSite,
    /// The script lock, taken around `create`: `Lock_Enter(lock)`, `Lock_Leave(lock)`, and where
    /// SET_CAM_ACTIVE names the lock.
    pub lock_enter: CodeSite,
    pub lock_leave: CodeSite,
    pub lock_named: CodeSite,
    pub lock: usize,
    /// Offset in the director of its rendering state: above 1 it is stopping or stopped.
    pub render_state: usize,
    /// The metadata of the plain scripted camera.
    pub metadata: u32,
}

impl ScriptCamera {
    /// Every place that is compared before a flight.
    pub fn sites(&self) -> [CodeSite; 9] {
        let stop = CodeSite { name: "camBaseDirector::StopRendering", rva: self.stop.rva, bytes: self.stop.entry };
        [
            self.director, self.create, self.start, stop, self.stop_call, self.focus, self.lock_enter, self.lock_leave, self.lock_named,
        ]
    }
}

pub(super) const CAMERA: ScriptCamera = ScriptCamera {
    director: CodeSite { name: "GetScriptCamDirector", rva: 0x4EE_7630, bytes: &[0x48, 0x8B, 0x05, 0xB9, 0x76, 0xB1, 0x04, 0xC3] },
    create: CodeSite {
        name: "camScriptDirector::CreateCamera",
        rva: 0x5A7_34C0,
        // push rsi, rdi; sub rsp, 28h; cmp byte [the flag], 1; jne; then the body.
        bytes: &[
            0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x80, 0x3D, 0xCB, 0xC4, 0x10, 0x05, 0x01, 0x75, 0x66, 0x48, 0x89, 0xCF, 0x89, 0xD1, 0xBA,
            0x88, 0xCE, 0x12,
        ],
    },
    create_body: 0x5A7_34CF,
    start: CodeSite {
        name: "camBaseDirector::StartRendering",
        rva: 0x5B7_EDC0,
        bytes: &[
            0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x85, 0xD2, 0x75, 0x15, 0xC7, 0x81, 0x58, 0x02, 0x00, 0x00, 0x01,
            0x00, 0x00, 0x00,
        ],
    },
    // push r15, r14, rsi, rdi, rbp, rbx; sub rsp, 28h.
    stop: Function { rva: 0x18E_DFA0, entry: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28], rip_relative: &[] },
    stop_call: CodeSite { name: "the script camera's own stop", rva: 0x18E_DDE1, bytes: &[0xE8, 0xBA, 0x01, 0x00, 0x00] },
    held_from: 0x18E_DDE6,
    focus: CodeSite {
        name: "Streaming_SetFocusPosAndVel",
        rva: 0x275_FF60,
        bytes: &[
            0xC7, 0x05, 0xB6, 0x6F, 0x3F, 0x08, 0x02, 0x00, 0x00, 0x00, 0xC5, 0xF8, 0x28, 0x01, 0xC5, 0xF8, 0x29, 0x05, 0xBA, 0x6F, 0x3F,
            0x08, 0xC5, 0xF8,
        ],
    },
    // Up to its load of the thread's TLS array, which the loader rewrites.
    lock_enter: CodeSite {
        name: "Lock_Enter",
        rva: 0x4B40,
        bytes: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x8B, 0x69, 0x1C, 0x48, 0x8B, 0x19],
    },
    lock_leave: CodeSite {
        name: "Lock_Leave",
        rva: 0x4D9_DAB0,
        bytes: &[
            0x48, 0x8B, 0x01, 0xFF, 0x49, 0x10, 0x75, 0x2A, 0x49, 0xB8, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x44, 0x8D, 0x48,
            0xFF, 0x48, 0x89,
        ],
    },
    // lea rdi, [the lock].
    lock_named: CodeSite { name: "the script lock in SET_CAM_ACTIVE", rva: 0x3CD_64AF, bytes: &[0x48, 0x8D, 0x3D, 0x2A, 0xE0, 0xDF, 0x06] },
    lock: 0xAAD_44E0,
    render_state: 0x258,
    metadata: 0x0192_86A9,
};

/// One native: the id its handler registers, and the handler's offset in the image.
#[derive(Debug, Clone, Copy)]
pub struct NativeAddress {
    pub native: Native,
    pub name: &'static str,
    pub id: u64,
    pub rva: usize,
}

macro_rules! natives {
    ($($native:ident $name:literal $id:literal $rva:literal,)*) => {
        /// The natives a scene calls, in the table's order.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Native { $($native,)* }

        impl Native {
            pub const COUNT: usize = [$($name,)*].len();
        }

        pub(super) const NATIVES: &[NativeAddress] = &[
            $(NativeAddress { native: Native::$native, name: $name, id: $id, rva: $rva },)*
        ];
    };
}

natives! {
    PlayerPedId "PLAYER_PED_ID" 0x6471_F11F_F69D_8A77 0x450_4480,
    GetEntityCoords "GET_ENTITY_COORDS" 0x6C66_0BB2_5792_A0F9 0x3C0_9D00,
    RequestCollisionAtCoord "REQUEST_COLLISION_AT_COORD" 0x9D5F_CC36_F5C8_DF0E 0x446_9E80,
    HasCollisionLoadedAroundEntity "HAS_COLLISION_LOADED_AROUND_ENTITY" 0xAD46_30A3_414E_9FF6 0x3C0_CE60,
    SetMaxWantedLevel "SET_MAX_WANTED_LEVEL" 0x11DC_91E6_D75B_42D3 0x3E9_0B70,
    SetEntityInvincible "SET_ENTITY_INVINCIBLE" 0x3BD9_0347_5A3C_78C9 0x3C1_4370,
    StartPlayerTeleport "START_PLAYER_TELEPORT" 0xA122_59A4_2077_DD3A 0x450_9330,
    UpdatePlayerTeleport "UPDATE_PLAYER_TELEPORT" 0x8D34_043E_3C62_31B9 0x450_AC70,
    IsPlayerTeleportActive "IS_PLAYER_TELEPORT_ACTIVE" 0x787C_014A_F7A1_1514 0x450_3460,
    StopPlayerTeleport "STOP_PLAYER_TELEPORT" 0xB99F_E417_F7A7_479E 0x450_93D0,
    GetClockHours "GET_CLOCK_HOURS" 0x3D4E_6E66_37D3_0DF7 0x3CD_0E10,
    GetClockMinutes "GET_CLOCK_MINUTES" 0x47DC_2440_B1E9_DDCE 0x3CD_0E60,
    SetClockTime "SET_CLOCK_TIME" 0x04D2_1127_C5AD_3A60 0x3CD_69A0,
    SetWeatherType "SET_WEATHER_TYPE" 0x01F6_A4A5_A6E8_B0E5 0x3E9_20D0,
    GetNextWeatherType "GET_NEXT_WEATHER_TYPE_HASH_NAME" 0x09D5_557C_AEFD_E2C9 0x3E8_6810,
    SetCamRelative "_0x9DE5429C2D9AB686 (camera heading, pitch, rate)" 0x9DE5_429C_2D9A_B686 0x3CC_DBD0,
    IsScreenFadedIn "IS_SCREEN_FADED_IN" 0x0430_B50D_C806_5BD9 0x3CD_48C0,
    GetIsLoadingScreenActive "GET_IS_LOADING_SCREEN_ACTIVE" 0x6F9A_64F3_8E2B_40A7 0x3CC_E040,
    IsLoadSceneActive "IS_LOAD_SCENE_ACTIVE" 0x3888_A0D5_30BA_20AF 0x445_FA10,
    IsGameplayCamRendering "IS_GAMEPLAY_CAM_RENDERING" 0xB7CB_1BED_799F_158E 0x3CD_4260,
    IsCutscenePlaying "_IS_CUTSCENE_PLAYING" 0x5729_0336_25ED_A6F2 0x4BF_56C0,
    IsPlayerSwitchInProgress "IS_PLAYER_SWITCH_IN_PROGRESS" 0xAD68_86E2_12DF_34E0 0x445_FE00,
    SetTimeScale "SET_TIME_SCALE" 0xAF7A_B7A9_697D_509F 0x3E9_1720,
    SetWindSpeed "SET_WIND_SPEED" 0x23FB_5660_2FF3_D27D 0x3E9_21A0,
    SetEntityVisible "SET_ENTITY_VISIBLE" 0x37B2_7ED0_E86B_4B03 0x3C1_4F80,
    IsEntityVisible "IS_ENTITY_VISIBLE" 0x805B_FB35_0036_9134 0x3C0_E7D0,
    SetPedDensity "SET_PED_DENSITY_MULTIPLIER_THIS_FRAME" 0x20E1_0293_D13A_DD21 0x4BD_8960,
    SetWanderingPedDensity "_SET_WANDERING_PED_DENSITY_MULTIPLIER_THIS_FRAME" 0x1DF5_91DA_54F2_AAC0 0x4BD_BD40,
    SetMaxPedDensity "_SET_MAX_AMBIENT_PED_DENSITY_MULTIPLIER" 0x370C_EFE9_9581_8886 0x450_6C90,
    PausePerscharSpawning "_PAUSE_ALL_PERSCHAR_SPAWNING" 0xF1F4_6645_103A_3998 0x4BD_2BA0,
    AllowPerscharSpawning "_ALLOW_PERSCHAR_GLOBAL_SPAWNING" 0xE0D3_9E36_D16A_8557 0x4BC_6760,
    SetVehicleDensity "SET_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME" 0x03D8_4ECC_9F9C_8B14 0x4A9_2990,
    SetRandomVehicleDensity "SET_RANDOM_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME" 0x6F1E_15F3_E06E_2BBB 0x4A9_0FD0,
    SetParkedVehicleDensity "SET_PARKED_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME" 0xC729_E2B5_0120_5689 0x4A9_08C0,
    ClearAllPeds "_CLEAR_ALL_PED_POPULATION" 0x6191_1F28_A157_AEF7 0x4BC_7700,
    GetNearbyPeds "GET_PED_NEARBY_PEDS" 0x8173_B594_DC07_0A03 0x4BC_B640,
    GetNearbyVehicles "GET_PED_NEARBY_VEHICLES" 0x05DE_F27D_3007_9634 0x4BC_B6A0,
    GetPopulationType "GET_ENTITY_POPULATION_TYPE" 0x4928_47A4_521D_779D 0x3C0_A5A0,
    GetGameTimer "GET_GAME_TIMER" 0x582C_0998_B098_1713 0x3E8_5810,
    ClearAmbientRoadPopulation "_CLEAR_AMBIENT_ROAD_POPULATION" 0xAA02_2C2D_AAC9_1D0E 0x44F_D090,
    FreezeEntityPosition "FREEZE_ENTITY_POSITION" 0x294E_68AB_8261_0485 0x3C0_8A00,
    GetOffsetInWorld "GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS" 0x4F1E_D7B7_E766_0CD7 0x3C0_BD10,
    StartEntityFire "START_ENTITY_FIRE" 0x5BB2_97DD_3B23_8BE7 0x3C1_6D70,
    IsEntityOnFire "IS_ENTITY_ON_FIRE" 0x31DA_83C1_E428_3C8E 0x3C0_E2C0,
    GetNumberOfFiresInRange "GET_NUMBER_OF_FIRES_IN_RANGE" 0x0519_E1F7_069E_8439 0x3C0_BC20,
    AddExplosion "ADD_EXPLOSION" 0x6256_DACF_8290_A709 0x3C0_4930,
    GetClosestObject "GET_CLOSEST_OBJECT_OF_TYPE" 0xB6C9_BC96_1EBC_05DD 0x4C1_32F0,
    GetInteriorAtCoords "GET_INTERIOR_AT_COORDS" 0xA3B9_6F8F_322C_9361 0x3E8_5D40,
    GetInteriorFromEntity "GET_INTERIOR_FROM_ENTITY" 0xA89B_909E_4BE8_9767 0x3E8_5E00,
    IsInteriorReady "IS_INTERIOR_READY" 0x2BA2_4037_6BEA_9F2D 0x3E8_BDF0,
    GetInteriorFromCollision "GET_INTERIOR_FROM_COLLISION" 0xDE70_5969_AFAB_2E5A 0x3E9_3280,
    GetRoomKeyFromEntity "GET_ROOM_KEY_FROM_ENTITY" 0x14AD_5039_F891_B91F 0x3E8_76E0,
    GetInteriorFromPrimaryView "GET_INTERIOR_FROM_PRIMARY_VIEW" 0x0EDA_39AA_4375_D7E0 0x3E8_5E60,
    GetRoomKeyForGameViewport "GET_ROOM_KEY_FOR_GAME_VIEWPORT" 0xF2ED_D71C_5A9A_E9B1 0x3E9_32E0,
    ForceRoomForEntity "FORCE_ROOM_FOR_ENTITY" 0xB368_96BA_43D6_5676 0x3E8_4810,
    IsSwimmingUnderWater "IS_PED_SWIMMING_UNDER_WATER" 0xAC66_D0CB_3FDB_7965 0x4BD_1A30,
    SetCamActive "SET_CAM_ACTIVE" 0x9EC7_FF37_78D6_A435 0x3CD_64A0,
    DoesCamExist "DOES_CAM_EXIST" 0x89B0_28FB_EAC5_2BA8 0x3CD_0250,
    SetCamCoord "SET_CAM_COORD" 0x611B_6219_0611_82BE 0x3CD_6540,
    SetCamRot "SET_CAM_ROT" 0xF528_78E6_9C20_597E 0x3CD_67E0,
    SetCamFov "SET_CAM_FOV" 0x7726_2BD6_D899_91A6 0x3CD_6640,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every rva a site's own bytes name agrees with the one listed.
    #[test]
    fn the_cameras_sites_name_each_other() {
        let c = CAMERA;
        let to = |site: CodeSite, at: usize| {
            let rel = i32::from_le_bytes(site.bytes[at..at + 4].try_into().unwrap());
            (site.rva + at + 4).checked_add_signed(rel as isize).unwrap()
        };
        assert_eq!(to(c.stop_call, 1), c.stop.rva);
        assert_eq!(c.stop_call.rva + c.stop_call.bytes.len(), c.held_from);
        assert_eq!(to(c.lock_named, 3), c.lock);
        assert_eq!(&c.create.bytes[c.create_body - c.create.rva..][..3], [0x48, 0x89, 0xCF]);
    }

    #[test]
    fn the_frame_resets_code_names_its_two_bytes() {
        // Each is `mov byte [rip + rel32], imm8`, seven bytes long.
        let to = |site: CodeSite| (site.rva + 7).checked_add_signed(i32::from_le_bytes(site.bytes[2..6].try_into().unwrap()) as isize).unwrap();
        assert_eq!((to(RESET.ask), to(RESET.begins), to(RESET.ends)), (RESET.request, RESET.running, RESET.running));
        let hud = crate::hooks::hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93").unwrap().upscaler_mode.unwrap();
        assert_eq!(RESET.request, hud.reset_request, "the byte the HUD code writes");
    }

    #[test]
    fn each_native_is_listed_once_at_its_own_index() {
        assert_eq!(NATIVES.len(), Native::COUNT);
        for (i, n) in NATIVES.iter().enumerate() {
            assert_eq!(n.native as usize, i, "{}", n.name);
            assert!(NATIVES[i + 1..].iter().all(|m| m.id != n.id && m.rva != n.rva), "{} is listed twice", n.name);
        }
    }
}
