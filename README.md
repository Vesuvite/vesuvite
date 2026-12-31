# Vesuvite

[![CI](https://github.com/Vesuvite/vesuvite/actions/workflows/ci.yml/badge.svg)](https://github.com/Vesuvite/vesuvite/actions/workflows/ci.yml)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

A modified version of [VIctory](https://github.com/Marvisak/VIctory), a
compatibility layer that runs an Xbox Series title from files the user supplies.
This version, 0.1.0, runs natively on Linux (Vulkan, no Wine). It was called `larp` before.

**This repository contains no game files, code or assets.** You need your own
copy of the game. It is not affiliated with or endorsed by the game's
developer or publisher.

> **Questions, Saves & Setup Help:** Use **[GitHub Discussions (Q&A)](https://github.com/Vesuvite/vesuvite/discussions)** or join **[Fluxer](https://fluxer.gg/AIsq2bg7)** (keep **GitHub Issues** for bug reports).
>
> **Want to Help Review or Contribute?** Read **[CONTRIBUTING.md](CONTRIBUTING.md)**.

---

## What It Runs On

| | 0.1.0 |
|---|---|
| **Linux + NVIDIA** | Yes. Tested on one card only, an RTX 4090. |
| **Linux + AMD** | Should start, **nobody has played it**. Our start, a dispatch, a draw and a ray query came out right on an AMD chip (RADV), and the AMD compiler takes all shaders. The game itself was never run on one. |
| **Windows** | Should start, **never tried on a real Windows PC**. The Windows program showed the menu and the world under Wine on Linux. No frame generation there. |

Your driver must offer Vulkan 1.4 and `VK_KHR_ray_tracing_position_fetch`, and **Resizable BAR** must be on in the BIOS. If something is missing, the start ends with one sentence that names the problem. For AMD that means RDNA 2 (RX 6000) or newer. Not sure? The small **boot probe** in the packages tests your card and driver without the game.

What changed, what is known and what to send when something looks wrong: **[Notes for 0.1.0](docs/notes-0.1.0.md)**. Can you help with AMD or Windows? **[Where they stand](docs/porting.md)**.

---

## Quick Start

Packages for Linux and Windows are on the [Releases page](https://github.com/Vesuvite/vesuvite/releases); each has a `START-HERE.md`. To build it yourself on Linux you need the Rust toolchain (`rustup` / `cargo`), `dxc` in `PATH`, SDL3 and the Vulkan loader.

1. **Check that everything is there:**
   ```bash
   ./linux/build.sh --check-deps
   ```
2. **Build:**
   ```bash
   ./linux/build.sh
   ```
3. **Start it with your own game files:**
   ```bash
   ./linux/run.sh /path/to/game_scarlett_master.exe
   ```
4. **Wait for the first start.** It prepares all shaders, in two parts. At the menu, keyboard, mouse and controller do nothing until the counter at the top of the screen is through. Then start the story: it loads for minutes once more. On our PC (12 cores, 24 threads) that was 9 and 8 minutes; a smaller processor needs longer. The next start took one minute.

**Coming from `larp`?** Your saves and settings are copied once from the old folder; the old folder stays as it is. Variables called `LARP_...` do nothing any more: use the same name with `VSV_`. The start names each one that is still set.

To keep your game path, copy [`linux/config.example.env`](linux/config.example.env) to `~/.config/vesuvite/linux.env`. With `run.sh`, saves lie in `~/.local/share/vesuvite` and caches in `~/.cache/vesuvite`, unless you set `VSV_HOME`.

There is also a launcher with a window: `cargo build --release -p vesuvite-launcher` builds `target/release/vesuvite-launcher`.

**Upscaling.** `F10` offers three ways:
- **FSR 3.1.4** (AMD, open source) is built in and needs no file. We tested it on the RTX 4090 only.
- **DLSS** needs NVIDIA's own file for Linux: `libnvidia-ngx-dlss.so.<version>` from [github.com/NVIDIA/DLSS](https://github.com/NVIDIA/DLSS/tree/main/lib/Linux_x86_64/rel), put into `~/.local/share/vesuvite/dlss/`. The Windows files (`nvngx_dlss.dll`) do not work on Linux.
- **Off:** the game uses its own upscaler.

**Frame generation 2x** (Linux, NVIDIA RTX 40 or newer) works with DLSS and needs a second file from the same page: `libnvidia-ngx-dlssg.so.<version>`. FSR frame generation is not in this version.

In the game, **`F10`** opens the settings, **`F9`** the performance overlay, and **`Alt+Enter`** or **`F11`** switches to fullscreen.

---

## Documentation Hub

| Guide | What It Covers |
|---|---|
| **[Notes for 0.1.0](docs/notes-0.1.0.md)** | What changed, why a start can be refused, what is known, what to send us |
| **[Releases](docs/releases.md)** | What there is to get, updating, the shader cache label |
| **[Controls, Mouse & Keyboard, DualSense & Mods](docs/controls-and-input.md)** | Keys, mouse, [`controls.example.ini`](docs/controls.example.ini), controllers |
| **[CLI & Environment Variables Reference](docs/environment-variables.md)** | Every command and `VSV_*` switch |

These guides were written for the older Windows builds. Much in them does not apply to 0.1.0:
[Setup & Save Migration](docs/setup-and-quickstart.md), [Troubleshooting & Crash Offsets](docs/troubleshooting-and-crashes.md), [Community FAQ](docs/faq.md), [Linux with Proton / Wine](docs/linux.md).

---

## Reporting Bugs (`vesuvite zip-logs`)

Make a report on the launcher's report page, or pack your logs with `./target/release/vesuvite zip-logs`. The archive replaces the names and paths it recognizes, not all of them: look through it before you send it. It does not look for e-mail and IP addresses, serial numbers or names of other people, and a name that is very short or a common word stays in running text.

Add your card, driver version, processor, RAM, where you were in the game and what you saw. The [notes](docs/notes-0.1.0.md#if-something-looks-wrong) say which lines of the log matter most.

See **[CONTRIBUTING.md](CONTRIBUTING.md)** for PR rules and CI checks.

---

## Credits, Contributors & License

### Upstream Foundations
- **CNF (`larp` commit `1c2a608`, `GPL-3.0-or-later`)** — original `larp` base preserved untouched on the [`stock-original`](https://github.com/gamingwithhomie/larp/tree/stock-original) branch.
- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and contributors (`GPL-3.0-or-later`).
- **[Darner](https://github.com/tyr0nsur/Darner)** and contributors (`GPL-3.0-or-later`) for DualSense HID, button prompts, `nv-profile`, HDR10, exposure, AMD `amdxc64` fixes, phone audio, direct mouse camera, and Z-ROX controller hold.
- **[PengVIn](https://git.pengvin.dev/pengvin/pengvin)** and contributors (`GPL-3.0`; also `lobomfz/PengVIn` on GitHub) for the scene scripts and camera flights, the way into the title's scripts, the store of pipeline binaries (#1370), batched ray structure builds (#1322), and the pacing and inputs of DLSS frame generation.
- **[XCL](https://github.com/ivall/xcl)** by ivall and contributors (`GPL-2.0-only`) as behavioral reference.

### Included Work of Others
- **AMD FidelityFX Super Resolution 3.1.4** (MIT) and **NVIDIA Image Scaling 1.0.3** (MIT): texts in [`licenses/`](licenses/).

### Community Contributors & Maintainers
Huge thanks to everyone whose PRs, debugging, DRED/RGD captures, and hardware testing made this fork possible:
- **Core Reviewers, GPU, Shaders, Memory & Stability:** `@vanya890`, `@ZerefDragnee1l`, `@Kal0s-design`, `@weidana678-star`, `@snakeed`, `@erdtreefaithful`, `@yyc160`, `@kadiratesdev`, `@ambrosia-works`, `@Lakanya`, `@smacket-dev`, `@prikhi`, `@SteamEngineAmur`, `@ExzoTikStyle`, `@unluckiestly`, `@mikakod`, `@az1111mb`, `@HolyRoses`, `@DriifterSelf`, `@Logan1h`, `@iws322112`, `@rtho782`, `@kirksw`, `@talfour`, `@Sans0001010`, `@owsware`, `@Bud-Open`, **Mitto** (`drawn-pipelines.txt` hot-PSO residency design).
- **AMD RDNA Debugging, Live-Quads Breakthrough & Community Forks:** `@Dyll-Dot`, `@Skilletz-ttv`, `@Spo7ty`, `@iceboerg00` (`larp-amd`), `@Bov3rs` (`larp-amd`), `@Zelbrad` (`VIda-LARP`), `@StormicK` (`larp-amd-linux`), `@MrStuffnStuff` ([`MrStuffnStuff/larp-amd-linux`](https://github.com/MrStuffnStuff/larp-amd-linux)).
- **Linux / SteamOS / Proton:** `@cadae`, `@r32601366`.
- **Controls, Input, Ultrawide, UI & Localisation:** `@greedtv92`, `@IndianStalker`, `@Kassadd`, `@860776819`, `@Logard0`, `@Lynat1k`, `@Wraithstalker90`, `@H-Bole`, `@Magn-coder`, `@SheppardX`, `@Omnicrash`, `@compl3xity1337`.
- **Fluxer Community Moderators:** **Xinsys** (`Xinsys#6772`) and **NotPecunia** (`9soqko#7988`).

Licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE).

