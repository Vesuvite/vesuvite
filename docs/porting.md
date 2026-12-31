# AMD cards and Windows: where they stand

We work on Linux with an NVIDIA RTX 4090. 0.1.0 is built so that it should also start on AMD cards under Linux and on Windows, but **we have never run the game on either**. This page says what we checked, what we did not, and where to look. What is marked *measured* we ran ourselves on 30 December 2026.

If you have such a PC, start with the **boot probe** (`vesuvite-boot-probe`, in the packages): it needs no game, takes seconds and says what your driver can do. Send us what stands between its two `==========` lines.

## The one idea behind both
Every buffer lies on the card at the address the game itself uses. The shaders, tables and push data count on that.

| | NVIDIA, Linux | AMD (RADV), Linux | Windows |
|---|---|---|---|
| Buffers at the game's addresses | asked of the driver | the driver would choose others, so our own `amdgpu_va_range_alloc` gives it the game's | asked of the driver; **no real Windows driver was ever asked** |
| What the game writes | card memory, mapped at the game's address | the same | RAM at the game's address, which the card reads directly: slower |
| Shaders | the same for all: nothing is built per maker | the same | the same |

If one of these cannot be had, the start ends with a sentence that names it. There is no quiet second way.

## AMD under Linux
**Checked on one AMD chip** (Radeon graphics in a Ryzen 9 7900X, RDNA 2, RADV, Mesa 26.3), *measured*:
- The memory of our start lies at the game's addresses, in full size.
- Our own start is through; one dispatch, one draw and one ray query give the right answers.
- All 19,068 shaders of our catalog pass the AMD compiler. None is refused.

**Not checked:** the game itself, its picture, its speed, FSR on an AMD card, AMD's own driver (AMDVLK), cards before RDNA 2 (they lack ray tracing and are refused).

**Expect it to be slow.** AMD's compiler makes 3.7 times as many instructions of our shaders as the console's had (middle of 4,310 shaders, *measured*). Nearly all of that is our way of keeping the console's rounding rules, which AMD chips could do by themselves. That is the best place to start for somebody who wants speed there.

Where to look: `crates/vesuvite-gpu-vk/src/memory/` (addresses), `crates/vesuvite-gpu-vk/src/descriptors/final_set.rs` (the descriptor buffer), `crates/vesuvite-shader/` (the compiler).

## Windows
**Checked under Wine on Linux with the RTX 4090,** *measured*: the Windows program starts the game, shows the menu and the world with a right picture, and ends cleanly. Wine runs our Windows code but uses the Linux driver, so this says nothing about a Windows driver.

**Not checked:** any real Windows PC. The first open question is whether a Windows driver gives a buffer the game's addresses. The boot probe asks exactly that.

**Good to know:**
- The program may start itself again up to three times. Windows sometimes puts something at an address the game needs, and a new start draws other places. The log says so.
- Frame generation is off on Windows in this version.
- The game's buffers lie in RAM, so it will be slower than under Linux.
- NVIDIA's DLSS files for Windows (`nvngx_dlss.dll`) go into `bin\dlss`.

`linux/build.sh --windows` builds `vesuvite.exe` on Linux with `cargo-xwin`.

## If you work on this
- Tell the others in [GitHub Discussions](https://github.com/Vesuvite/vesuvite/discussions), so that two people do not build the same thing.
- Keep the NVIDIA way as it is: it must give the same shaders, byte for byte. A change under `crates/vesuvite-shader`, `shaders` or in `shader_cache.rs` makes everybody prepare all shaders again.
- Say in the pull request on which card, driver and system you ran the game.
