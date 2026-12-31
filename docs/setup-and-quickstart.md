# Setup, Quick Start & Save Migration Guide

> **Important:** This repository contains **only** the open-source `vesuvite.exe` compatibility layer (`GPL-3.0-or-later`). It contains **no** game files, assets, or proprietary SDK DLLs.

---

## 1. Prerequisites & Folder Layout

To run the game, you need **two things**:
1. **Your unpacked game folder** containing `game_scarlett_master.exe`, the `.rpf` archives (`appdata0.rpf`, `common.rpf`, `levels.rpf`, etc.), and `data\ttdb\graphics\ttdb_graphics.ttpf` (`34,411,776` bytes).
2. **The full Vesuvite runtime folder** (which includes `configure.cmd`, `series-s.cmd`, `series-x.cmd`, `options.ini`, `bin\dlss\`, `bin\fsr\`, `bin\shader-replace-spv\`, and `bin\SDL3.dll`).

> [!WARNING]
> **Download a `...-FULL.zip` release package (not "Source code (zip)")!**
> Running `vesuvite.exe` outside a `Vesuvite\bin\` folder without `shader-replace-spv\` will fail immediately with:
> `Error: no replacement shaders: none of these folders exists: ...\shader-replace-spv`
> Download the **`...-FULL.zip`** for your channel from [**Releases**](https://github.com/Vesuvite/vesuvite/releases/latest) for a first install, or extract **`...-UPDATE.zip`** over an existing `Vesuvite\` folder to update without losing saves or caches.

Expected `Vesuvite\` folder layout:
```text
Vesuvite\
├── configure.cmd
├── series-s.cmd
├── series-x.cmd
├── options.ini
├── controls.ini          (optional — see docs/controls.example.ini)
├── game-dir.txt          (created by configure.cmd)
├── mods\                 (optional — drop .dll / .asi trainers here)
└── bin\
    ├── vesuvite.exe          <-- replace this with the Enhanced release binary
    ├── launch.ps1
    ├── SDL3.dll
    ├── dlss\               (DLSS)
    ├── fsr\
    └── shader-replace-spv\
```

---

## 2. Step-by-Step First Launch

### Step 1 — Point Vesuvite to your game folder
Double-click **`configure.cmd`** inside your `Vesuvite\` folder and select your unpacked game directory (the folder containing `game_scarlett_master.exe`). This writes `game-dir.txt`.

### Step 2 — Apply the NVIDIA Shader Heap Fix (NVIDIA GPUs only)
By default, NVIDIA's D3D12 driver limits the shader heap to **512 MiB**, which causes **`exit -2005270523` (`0x887A0005` Device Removed)** right after the loading screen.

With the Enhanced `vesuvite.exe`, you **do not** need NVIDIA Profile Inspector. Open **Windows PowerShell as Administrator** and run **one** line (replace the path with your actual `Vesuvite\bin\vesuvite.exe` path):

- **For 12 GB+ VRAM cards** (RTX 3060 12GB, 3080 12GB, 3090, 4070+, 5070+, 5080, 5090):
  ```powershell
  & "C:\path\to\Vesuvite\bin\vesuvite.exe" nv-profile --mb 2048
  ```
- **For 8–10 GB VRAM cards** (RTX 3060 Ti, 3070, 3070 Ti, 3080 10GB, 4060, 4060 Ti 8GB):
  ```powershell
  & "C:\path\to\Vesuvite\bin\vesuvite.exe" nv-profile --mb 1024
  ```

*(You can check the current setting anytime without admin rights using `& "C:\path\to\Vesuvite\bin\vesuvite.exe" nv-profile`.)*

### Step 3 — Laptop / Dual-GPU Users: Dedicated GPU Selection
Since **v1.1.8 (#852)**, `vesuvite.exe` automatically prefers a dedicated GPU; the Vulkan host ranks devices by Vulkan version, supported extensions, and dedicated over integrated. If your laptop still routes `vesuvite.exe` to an iGPU (e.g., `exit -1073740791` / `WaterTarget`), also set it manually:
1. Open **Windows Settings > System > Display > Graphics**.
2. Click **Add desktop app** and select `Vesuvite\bin\vesuvite.exe`.
3. Set GPU preference to **High Performance** (your dedicated RTX / Radeon GPU).

### Step 4 — Choose `series-s.cmd` or `series-x.cmd` by VRAM

| GPU VRAM | Recommended Launcher | Recommended `options.ini` | Recommended `F10` Menu Settings |
|---|---|---|---|
| **16–32 GB** (RTX 4080/4090/5070 Ti/5080/5090, RX 7900/9070 XT) | `series-x.cmd` | `stream_budget = default` | DLSS/FSR Quality, Reflex On |
| **12 GB** (RTX 3060 12GB, 4070, 5070, RX 6700 XT / 9060 XT) | `series-s.cmd` *(or `series-x.cmd` w/ budget)* | `stream_budget = 3000` (if Series X) | DLSS/FSR Quality or Balanced |
| **8–10 GB** (RTX 3070, 3070 Ti, 3080 10GB, 4060 Ti 8GB) | **`series-s.cmd`** | `stream_budget = 2500` (8 GB cards: auto ≈2500 if unset) | DLSS Quality or Balanced, Texture Detail Default/-1 |
| **6 GB** (RTX 2060, 3060 Laptop, 4050 Laptop — *tight!*) | **`series-s.cmd`** | `stream_budget = 1500` | DLSS Performance, Texture Detail -2, close browsers/overlays |

> [!NOTE]
> **Do I always launch via `series-s.cmd` or `series-x.cmd`?**
> Yes! Do **not** double-click `vesuvite.exe` directly — `series-s.cmd` and `series-x.cmd` set `VSV_CACHE_DIR`, `VSV_DATA_DIR`, `VSV_DLSS_PATH`, and `VSV_FSR_PATH`. You can right-click `series-s.cmd` or `series-x.cmd` and click **Send to > Desktop (create shortcut)** for one-click launching.
>
> **Prefer separate one-click launchers for KB+M, Xbox, and PlayStation gamepads?** See [docs/launchers/README.md](launchers/README.md) for pure-ASCII `.bat` templates with matching on-screen prompts (`keys` / `xbox` / `playstation` + DualSense adaptive triggers).

### Step 5 — Wait for Shader Precompilation at Startup!
On first launch (or after clearing `Vesuvite\cache`), **all keyboard, mouse, and controller input is intentionally held** until the pipeline compilation counter at the top of the window reaches 100%. Once `play.log` prints:
```text
pipelines: every queued one is made, the title gets its input
```
your controller, keyboard, and mouse will immediately work!

Right after the counter reaches 100%, the title lands on its idle screen, which can look like a plain grey screen that waits for a **Start** press — that is expected, not a hang. Press **Enter** (keyboard) or **Start**/**A** (controller) to continue to the title menu.

---

## 3. Updating GPU Drivers, Moving the Cache, or Updating `vesuvite.exe`

- **Driver updates (v1.1.7+):** Native Windows pipeline caches are automatically scoped by adapter, driver version, and PIX mode (`cache\pipelines\blobs-windows-v1-<adapter>-<driver>-plain`, PR #376), so driver updates safely create a fresh folder without colliding with old blobs. You can delete older driver folders (or the legacy `cache\pipelines\blobs\` folder) to reclaim ~6 GB of disk space.
- **Move pipeline cache to another drive (#512):** Set `VSV_PIPELINE_CACHE_DIR=D:\vesuvite-pipelines` or add `pipeline_cache_dir = D:\vesuvite-pipelines` in `data\7952987A\settings.ini`.
- **Faster first compilation on Windows:** Optionally run `2b-Optional-Defender-Exclusion-RunAsAdmin.bat` (included in Windows zips) to exclude `cache\pipelines` from real-time antivirus scans.
- **Deleting `Vesuvite\cache` never touches your saves** — saves always live in `Vesuvite\data\`.

---

## 4. Migrating Game Saves (Darner / VIctory / FoxHound ↔ Vesuvite)

Saves are **100% compatible** across Darner, VIctory, FoxHound, and Vesuvite because they all use the same Xbox save container format — **as long as you copy BOTH `saves` and `storage` into the exact folder level**:

1. **Close the game completely.**
2. Open your source save directory:
   - **Darner:** `%LOCALAPPDATA%\darner\data\7952987A\`
   - **VIctory / FoxHound:** `%LOCALAPPDATA%\victory\data\7952987A\`
3. Copy **both** the **`saves`** folder and the **`storage`** folder.
4. Paste them directly into **`Vesuvite\data\7952987A\`** so the final paths are:
   - `Vesuvite\data\7952987A\saves\`
   - `Vesuvite\data\7952987A\storage\`

> [!IMPORTANT]
> If you only copy `saves` without `storage`, or accidentally create an extra nested folder (`Vesuvite\data\7952987A\7952987A\saves`), the game will treat the profile as empty, start from scratch, and overwrite it! Always keep a backup copy first.

---

## 5. Using `vesuvite` Inside AmericasLauncher (Optional)

Vesuvite does not require an external launcher, but if you want to build and launch this fork from **AmericasLauncher** (credit to `u/xI_AM_AFRICAx`):

1. Close **AmericasLauncher**.
2. Open `<AmericasLauncher>\Data\runners.json` in Notepad.
3. Add a comma `,` after the last `}` entry before the closing `]`, and add:
   ```json
   {
     "id": "vesuvite",
     "name": "Vesuvite (Enhanced)",
     "gitUrl": "https://github.com/Vesuvite/vesuvite.git",
     "dependencies": [
       { "name": "Git", "wingetId": "Git.Git", "check": "command:git" },
       { "name": "Visual Studio Build Tools (C++)", "wingetId": "Microsoft.VisualStudio.2022.BuildTools", "check": "vsbuildtools" },
       { "name": "Rust (rustup)", "wingetId": "Rustlang.Rustup", "check": "command:rustup" }
     ],
     "buildCommands": [
       "cargo build --release -p vesuvite"
     ],
     "exe": "target\\release\\vesuvite.exe",
     "launchArgs": "run \"{gameExe}\" --execute",
     "notes": "Community Enhanced Vesuvite fork.",
     "recommended": {}
   }
   ```
4. Note that when launching outside `Vesuvite\bin\`, you must also point `VSV_SHADER_REPLACE`, `VSV_DLSS_PATH`, and `VSV_FSR_PATH` to the folders from the Vesuvite runtime package.

---

## 6. MFG Unlocker and Streamline DLSS Frame Generation

The Vulkan host has neither an MFG unlocker nor a Streamline backend; both belonged to the D3D12 host, which was removed. DLSS frame generation is for Linux only in this version (the Windows build refuses it and says so). It uses vesuvite's own NGX path: put NVIDIA's `libnvidia-ngx-dlss.so.<version>` and `libnvidia-ngx-dlssg.so.<version>` in the model folder (`VSV_DLSS_PATH`, or `dlss/` beside `vesuvite`), have DLSS on as the upscaler, and set **Frame generation** to `2x` in the `F10` menu, `settings.ini` or `VSV_FRAME_GENERATION`. It is off by default. 2x looks smoother but does not react faster: each real picture is held back about half a frame. It takes about 540 MB of graphics memory at 3840x2160 (366 MB at 2560x1440, 215 MB at 1920x1080). 3x to 6x are limited to 2x when available. A value saved earlier in `settings.ini` counts.

vesuvite loads no external `winmm.dll` / `MFGUnlocker.dll` and no Streamline DLLs. `VSV_MFG_UNLOCKER` and `VSV_FG_BACKEND` have no effect.
