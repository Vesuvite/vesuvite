# Running vesuvite on Linux (Proton / Wine)

`vesuvite.exe` compiles on Linux as a Windows `x86_64-pc-windows-msvc` binary via `cargo-xwin`, then runs through `umu-launcher` and Steam Proton (`vkd3d-proton`).

## Proprietary and Copyrighted Files

This repository contains **zero** game files, Windows system DLLs, MSVC/Windows SDK redistributables, or GPU vendor binaries. You must supply your own:

- **Game files**: your own Xbox Series title directory (for example, `game_scarlett_master.exe` and its archives).
- **Proton**: installed locally through Steam (`Proton - Experimental` recommended).
- **Windows cross-compilation SDK**: downloaded locally at build time by `cargo-xwin` into your user cache (never committed to the repo).
- **Native `d3dcompiler_47.dll`**: fetched locally into your Proton prefix at setup time via `winetricks` (`linux/setup.sh`).
- **Optional NVIDIA DLSS / AMD FSR DLLs**: `nvngx_dlssg.dll` / `nvngx_dlssd.dll` come from your installed NVIDIA driver's Wine directory, while `nvngx_dlss.dll` (or AMD FidelityFX DLLs) must be supplied from your own game or SDK copy.

Runtime caches, saves, logs, and the Proton prefix are always kept outside the repository because of `.vesuvite-root` (`~/.local/share/vesuvite` and `~/.cache/vesuvite` by default, or `VSV_HOME` if configured).

---

## Requirements

### Nix / NixOS (`devenv`, `direnv`, or `nix develop`)

The included [devenv.nix](../devenv.nix), [devenv.yaml](../devenv.yaml), [.envrc](../.envrc), and [flake.nix](../flake.nix) provide every non-Rust build and runtime dependency (`cargo-xwin`, unwrapped `clang-cl`, `lld-link`, `dxc`, `umu-run`, `winetricks`, `cabextract`, `shellcheck`). You only need `rustup` with the toolchain from [rust-toolchain.toml](../rust-toolchain.toml) and `x86_64-pc-windows-msvc`:

```bash
rustup toolchain install 1.99.1 --profile minimal --target x86_64-pc-windows-msvc
```

Choose whichever workflow you prefer:

- **`devenv`**: run `devenv shell` in the repository root, or invoke the bundled commands (`vesuvite-build`, `vesuvite-setup`, `vesuvite-run`, `vesuvite-check`).
- **`direnv`**: run `direnv allow` once so entering the repository directory loads `devenv` automatically (falling back to `use flake` when `devenv` is not installed).
- **`nix develop` / scripts directly**: the scripts under `linux/` automatically enter `nix develop` when `nix` is installed and any tool is missing (set `VSV_NO_NIX_AUTO=1` to disable).

### Arch / Fedora / Debian & Ubuntu

Install the cross-compile and Proton runtime dependencies with your package manager:

- **Arch Linux**: `pacman -S clang lld llvm cargo-xwin directx-shader-compiler umu-launcher winetricks cabextract`
- **Fedora**: `dnf install clang lld llvm cargo-xwin directx-shader-compiler umu-launcher winetricks cabextract`
- **Debian / Ubuntu**: install `clang`, `lld`, `llvm`, `winetricks`, `cabextract`, `umu-launcher` (or Steam runtime), `cargo install cargo-xwin`, and `dxc` from the DirectXShaderCompiler releases.
- **All distros**: install the pinned Rust target via `rustup toolchain install 1.99.1 --profile minimal --target x86_64-pc-windows-msvc`.

Install **Proton - Experimental** through Steam (or set `PROTONPATH=/path/to/proton`). On X11/Wayland multi-GPU systems (e.g., Intel/AMD iGPU + discrete NVIDIA), ensure Vulkan ICDs are installed for your discrete GPU.

---

## Quickstart

1. **Cross-compile `vesuvite.exe` and replacement SPIR-V shaders:**

   ```bash
   ./linux/build.sh --windows --install-toolchain
   ```

   Pass `--diag` for diagnostics builds or `--tracy` for Tracy builds.

2. **Prepare runtime directories, Proton prefix, native `d3dcompiler_47.dll`, and NVIDIA DLSS links:**

   ```bash
   ./linux/setup.sh
   ```

   If using NVIDIA DLSS upscaling, pass `--dlss-dir /path/to/folder/with/nvngx_dlss.dll` (or copy `nvngx_dlss.dll` into `~/.local/share/vesuvite/dlss/`). Run `./linux/setup.sh --check` at any time for a read-only status summary.

3. **Launch the title:**

   ```bash
   ./linux/run.sh /path/to/game/game_scarlett_master.exe
   ```

   Full output is written to `play.log` inside your data directory and streamed to the terminal (`--no-tail` disables streaming; `--dry-run` skips `--execute`).

---

## Persistent Configuration (`~/.config/vesuvite/linux.env`)

Copy [linux/config.example.env](../linux/config.example.env) to `~/.config/vesuvite/linux.env` to store your local game path, custom data directory (`VSV_HOME`), Proton path, or preferred `VSV_*` defaults without modifying tracked files:

```bash
mkdir -p ~/.config/vesuvite
cp linux/config.example.env ~/.config/vesuvite/linux.env
```

Once configured, you can start the game simply with:

```bash
./linux/run.sh
```

`linux/run.sh` automatically exposes non-standard directories (and any resolved symlink targets, such as external DLSS DLLs) to Proton's `steamrt4` container via `PRESSURE_VESSEL_FILESYSTEMS_RW`.

---

## GPU & Driver Notes

### NVIDIA

- Enables `PROTON_FORCE_NVAPI=1`, `VKD3D_FILTER_DEVICE_NAME=NVIDIA`, `DXVK_FILTER_DEVICE_NAME=NVIDIA`, and persistent NVIDIA GL/Vulkan shader caches outside the repo.
- Enables `VSV_UPSCALER=dlss`, `VSV_UPSCALER_SCALE=balanced`, and `VSV_REFLEX=boost` when `nvngx_dlss.dll` is present. Frame generation stays off until you choose it (`F10`, or `VSV_FRAME_GENERATION=2x`).
- `VKD3D_CONFIG=pipeline_library_app_cache` keeps compiled pipelines in `vesuvite`'s own disk cache instead of duplicating them in `vkd3d-proton.cache`.

### AMD

- Defaults `AMD_VULKAN_ICD=RADV`.

---

## First-Run Shader Pre-Warming & Controls

- **Two-stage pipeline pre-warming**: on a cold first launch, `vesuvite` pre-warms roughly `~60,000` startup pipelines while holding title input on the landing screen (`Compiling pipelines` bar at the top). Press **Cross (`X`) / `A` / `Enter`** after input unlocks to start loading, which triggers a second render-phase batch (`~23,500` pipelines). Both batches cache to disk for fast subsequent launches.
- **Overlays & windowing**:
  - `F9`: Toggle performance overlay.
  - `F10`: Toggle live `vesuvite` settings menu (writes to `settings.ini`).
  - `Alt+Enter` (the native Linux build also takes `F11`): Toggle borderless fullscreen.
  - `VSV_DISPLAY_MODE` starts the window in a mode (the F10 menu's "Window mode" row sets it too and switches at once). `borderless` (also `fullscreen`, `exclusive`, `borderless-fullscreen`, `borderless_fullscreen`, any case) starts frameless over the window's monitor; `windowed` (the default) leaves the window as it opens. Any other value leaves the window as it opens. The native Linux build (SDL3) uses SDL's borderless fullscreen at the desktop mode, never an exclusive mode switch, and prints a line for an unknown value or a window manager that refuses it; under Proton/Wine the Windows host path does the same switch on the window's own thread.
- **Controllers & KB+M**: DualSense/DualShock 4 controllers work natively over Bluetooth/USB HID; once a controller button is pressed, keyboard-to-pad fallback steps aside automatically.

---

## Troubleshooting

- **Host ray tracing says `disabled` / `Load4` shader compile error**: run `./linux/setup.sh` so native Microsoft `d3dcompiler_47.dll` is installed in the Wine prefix. Wine's builtin `d3dcompiler_47.dll` (`vkd3d-shader`) cannot compile `RWByteAddressBuffer::Load4`.
- **`int3` / `0x80000003` crash at startup with custom resolution**: leave `VSV_RESOLUTION` unset on Series X builds. The title allocates a fixed 64 MiB 4K backbuffer arena and asserts if lower resolutions leave too much of that arena unused; `vesuvite` scales the window automatically.
- **Blank/frozen window under X11 compositors (`picom`, etc.) or tiling WMs**: toggle fullscreen with your window manager or `Alt+Enter` so the compositor unredirects the swap chain window.
- **Single slow frames (80 ms and up)**: with `VSV_VK_STATS=1` or during a veprof capture, each prints `slow_frame: frame= ms= memstall_us= compact_stall= allocstall= thp_fallback= window_ms=`. The counts are system-wide deltas over `window_ms`; `na` is a counter the kernel lacks, and `slow_frame_skipped:` counts frames past 4 lines a second. `vesuvite run` turns transparent huge pages off for its own process.
- **Debugging stalls or black frames**: launch with `VSV_STALL_S=5` (dumps all thread stacks on stalls) or `VSV_CAPTURE=/tmp/vesuvite-capture` (saves presented PNGs), e.g. `VSV_STALL_S=5 ./linux/run.sh`.

---

## Coming from larp

Earlier versions were named `larp` and read `LARP_*` environment variables.

- **Config file (`linux.env`)**: the first time `linux/run.sh` runs with no `~/.config/vesuvite/linux.env` (and `VSV_LINUX_CONFIG` unset), it copies `~/.config/larp/linux.env` to `~/.config/vesuvite/linux.env` and rewrites `LARP_*` variable names and `$LARP_*`/`${LARP_*...}` references to `VSV_*`. Values and the old file are left untouched.
- **Saves, settings, and DLSS files**: on the first normal start of `vesuvite run` or `vesuvite-launcher`, if `~/.local/share/vesuvite/data` (or `$XDG_DATA_HOME/vesuvite/data`) is missing or empty, player saves, settings, and title storage from `LARP_DATA_DIR`, `~/.local/share/larp/data`, or `~/.cache/larp/data` are copied once into it. Likewise, `~/.local/share/larp/dlss` is copied once into `~/.local/share/vesuvite/dlss` when the new folder is empty and `VSV_DLSS_PATH` is unset. Nothing under the old folders is ever modified or deleted.
- **Old shader cache**: `~/.cache/larp` is not copied (shaders and pipelines are prepared anew in `~/.cache/vesuvite`). Once you no longer need the old version, you may delete `~/.cache/larp`.
- **Old `LARP_*` variables**: `LARP_*` variables are not applied; any that remain set print a startup warning naming the `VSV_*` variable to set instead.
