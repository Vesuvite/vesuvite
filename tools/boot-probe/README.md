# vesuvite boot probe

One small program that says whether a graphics driver can give vesuvite what its start needs, above all: buffers at the addresses the game uses, or at a fixed offset K from them. It needs no game and no vesuvite.

**For testers.** Windows: double-click `vesuvite-boot-probe.exe`. Linux: run `./vesuvite-boot-probe` in a terminal. After a few seconds, at most a minute, it has printed one block of text; copy everything between the two `==========` lines and paste it back to us. It changes nothing on the PC, gives no work to the card (but with `--work`, below), and prints no user name, path, serial number or UUID. Best run with no game open.

**What it does.** Each Vulkan device is looked at in a process of its own, so a driver that crashes or hangs (20 seconds of silence) ends only that part, and the step is named.

- What the start of vesuvite demands, and what it uses where it is there: there or missing.
- For each address range of the title's: a buffer with 2 MiB of memory asked for there, with the wish on the buffer, then on the memory, and on both if neither works. The address that came back is compared: a driver may ignore a wish without an error.
- If a range is refused: the same at an offset K. First the K of vesuvite's rule (from where the driver puts replayable memory by itself; only where that is at 0x2000_0000_0000 or above), then two trial values.
- A sparse buffer without memory at the alias pool's address.
- Whether the process can keep the title's CPU addresses. It takes them before the driver is loaded and holds them, as vesuvite does; whether they are free again behind the driver is told for information. And whether memory can be mapped there (`VK_EXT_map_memory_placed`).

- Way L (Linux, AMD): RADV asks `amdgpu_va_range_alloc` of libdrm for every address. This program exports a function of that name, so the driver calls it; it hands every call on unchanged but the one for a buffer of the title's that is being made right now, which gets the title's address. Each range twice, so the second try shows that the first was freed. Other drivers never call it.
- Shared RAM: 2 MiB of ordinary RAM at the title's address, imported by `VK_EXT_external_memory_host`, under a buffer without a wish and under one that asks for the same address on the card.
- Full sizes, by the way that was found (the title's own addresses, else way L, else K), all alive at the same time, then freed and made once more. **Mix 1, as vesuvite starts:** what the engine makes until its first picture, in the form this card gets (a small card's, or the big one with the alias pool's three sparse buffers of 12 GiB, without memory). **Mix 2, stress:** more than that. The verdict rests on mix 1. Each is held against the free memory of the heaps it goes to and of the PC, and is "not tried", with the numbers, where 256 MiB of a heap or 1 GiB of RAM would not stay free. Without placed maps, what the CPU writes is imported RAM. The CPU writes and reads the first and last word of what it can reach. Where no address can be asked for, the sizes alone are tried, and the answer is NOT TRIED.

**One device alone.** `--device-name <part>` looks only at devices with this in their name (capitals do not count): `--device-name 4090`, `--device-name radv`. The drivers of the others are still loaded, as the names come from them, but nothing is made on them.

**Work on the card, `--work`, off by itself.** `vesuvite-boot-probe --work` also lets the card read and write through the addresses. **A driver that does not get along with it may reset the card: the picture can freeze or go black for seconds, and other programs that use the card may close. Save your work first.** Before anything is recorded every access is checked: its buffer is alive and lies where it was asked for, and the access is whole inside it, on 16 bytes. Then exactly three submissions to one queue, one after the other:

1. 8 copies of 64 KiB into the first and last 64 KiB of the graphics heap, its views, an area and a geometry buffer of the card alone.
2. 16 dispatches of one group: `src/report/full/work.comp` reads the first and last 64 KiB of these four and of four that the CPU wrote (an area, two list segments, geometry in RAM) through the 64-bit address. The CPU compares every word.
3. 4 dispatches of one group: the same program writes 1 KiB inside one page of 4 KiB into each of the four that the CPU wrote. The CPU looks at it at the title's address, and at its own 63 KiB around it.

**Two time limits.** The card has 10 seconds for each answer. If one does not come, the test ends by itself: nothing in flight is given back, nothing more is submitted. And a test that says nothing at all for 20 seconds is ended by the program, so a driver that hangs in a call cannot hold it either. Either way line 12 says what became of the work, also where it was asked for and could not be tried.

**What it cannot tell.** Whether memory of the alias pool's is given in full size, or anything after a driver has filled its own memory; whether memory can be bound to the sparse buffer, and, without `--work`, whether the card reads the right bytes: nothing is submitted then. Whether vesuvite is fast or right on that card. Buffers are asked for without the ray tracing usage vesuvite adds. "Could vesuvite as it is today start here" is only what follows from the lines above it.

**Building.** `CARGO_TARGET_DIR=<folder> ./build.sh` makes both programs. Tests: `cargo +1.99.1 test`; the two that need llvmpipe alone and an installed libdrm (no card): `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo +1.99.1 test -- --ignored --nocapture`. The tests compare the addresses and limits here with `crates/vesuvite-gpu-abi`; the list of extensions and features is by hand from `crates/vesuvite-gpu-vk/src/device/creation.rs`.
