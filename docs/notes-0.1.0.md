# vesuvite 0.1.0: notes for players

0.1.0 is made for Linux with an NVIDIA card, and tested on one card only, an RTX 4090. The Linux program should also start on AMD cards (RDNA 2 or newer), and there is a Windows program. **Neither was ever tried by us on a real PC of that kind:** [where they stand](porting.md).

## What changed
- **A new name.** The program was called `larp`. Its files are now in `~/.local/share/vesuvite`, `~/.config/vesuvite` and `~/.cache/vesuvite`. At the first start your saves and settings are copied over once, and the program says so. The old folders stay as they are. Every `LARP_...` variable is now `VSV_...`; an old one that is still set does nothing, and the start names it.
- **FSR 3.1.4.** AMD's own upscaler is built in, beside DLSS: `F10`, "Upscaler", or `VSV_UPSCALER=fsr`. On the RTX 4090, from 2560x1440 to 4K, it took 0.9 ms a frame where DLSS took 2.25 ms, and about 300 MB of graphics memory. The picture was sharp and without trails in our scenes: noon, night, rain, fog and walking. No AMD card has run it.
- **Frame generation 2x with DLSS**, on Linux. It looks smoother and does not react faster. FSR frame generation is not in this version.
- **There is one way of drawing now.** The older one is gone, and no setting brings it back.
- **We compared it with the older way** on 804 recorded pieces of the game's work, on the RTX 4090. 707 came out the same in every byte. One differs in a few pixels ("A few pixels at edges" below). 10 change from run to run even in the older way, so they prove nothing. The other 86 drew nothing or could not be compared.
- **The first start prepares all shaders again.** Shaders are the small programs your card runs to draw the picture. You wait twice: at the menu, where the controls do nothing until the counter is through, and once more while the story loads. On our PC (12 cores, 24 threads) that was 9 and 8 minutes; a smaller processor needs longer. The next start took one minute.
- **It needs less memory (RAM).** In 95 minutes around the map the game took at most 11.8 GB. The version of 26 December took up to 13.4 GB on a long tour. These are single runs on our PC.

## If it does not start
The game now ends with one sentence that says why, in your language, and with exit code 78. The launcher shows the sentence.

| It says "Cannot start: ..." | What it means |
|---|---|
| "this graphics card or driver lacks a required feature or setting" | Update the driver and switch on Resizable BAR in the BIOS. The card must also support ray tracing with `VK_KHR_ray_tracing_position_fetch`. |
| "your graphics driver or operating system does not support a required memory feature" | On Linux: the driver lacks `VK_EXT_map_memory_placed`. Update it. |
| "the graphics memory locations needed could not be reserved" | Update the driver and close other programs and overlays. |
| "there is not enough free graphics card memory", or a block of memory could not be reserved or placed | Close other programs and try again. |
| "a VSV_ environment variable is set to a value this version does not support" | Remove the setting that the log names. |

## Known and rare
- **After you change the upscaler, the picture is far too bright for a few seconds.** The game's own exposure starts anew. The first use of FSR in a run also stops the game for about a second.
- **Frame generation needs DLSS** as the upscaler and NVIDIA's second file, `libnvidia-ngx-dlssg.so.<version>`. With FSR nothing is generated; the menu says why. On Windows it is off in this version.
- **Frame generation on a screen.** Checked in a desktop window on the RTX 4090 (240 Hz SDR display) after the HDR fix: DLSS 2x generated and presented every frame cleanly (about 34 rendered / 68 presented fps, 0 drops, 0 Xids).
- **HDR is not tried on a screen.** `VSV_HDR=1` is built in and its parts are tested, but we had no display in HDR mode. If colours are wrong, leave it off, and tell us.
- **DLSS needs a file from NVIDIA** that we do not ship: `libnvidia-ngx-dlss.so.<version>` from github.com/NVIDIA/DLSS (folder `lib/Linux_x86_64/rel`), into `~/.local/share/vesuvite/dlss/`. The settings menu says so when it is missing.
- **Memory in long sessions.** The game's memory (RAM) grows slowly, by about 0.25 GB an hour in our test of 95 minutes. We do not know yet what grows. If your PC runs short after many hours, start the game again.
- **Shadows of lights.** Five shaders for ray-traced light shadows never ran in any of our test scenes. They passed our tests, but nobody has seen their picture in the game.
- **A possible hang.** If one of these five uses ray tracing data that was never built, or is already gone, the graphics card can hang. We have not seen this happen.
- **Late textures.** A surface can show its earlier picture until the new one is on the card. With little card memory this takes longer.
- **Short waits with little card memory.** The game can wait a millisecond or more, now and then. This concerns cards under 14 GB, or a start with less than 12.3 GB free. We tried it on the 4090 with a memory limit, not on a smaller card.
- **A full card.** We did not test what happens when other programs fill the card's memory while you play. Close large ones first.
- **Colours with 8 GB.** With 8 GB of card memory some surfaces look cleaner and bluer than they should.
- **A few pixels at edges.** On surfaces seen almost edge-on, single pixels can come out a little sharper or softer than they should. We found this in one shader by comparing numbers, not by eye.
- **Shaders tested without the card.** Our recorded scenes do not reach 439 of the game's shaders. We checked those on the processor only, so a fault that shows only on the card could remain.

## If something looks wrong
Make a report on the launcher's report page, or pack the logs with `./target/release/vesuvite zip-logs`. Its last line says where the archive is.

**Look through the archive before you send it.** It replaces the user name, home and personal folders and computer name it recognizes, not all of them. It does not take out:
- a user or computer name that is very short or a common word, where it stands in running text
- e-mail and IP addresses, and serial numbers
- names of other people

If you use a `linux.env`, name your folders with `VSV_DATA_DIR` and `VSV_LINUX_LOG` when you run `zip-logs`. Otherwise logs can be missing or old; the program says so.

If you start the game with `linux/run.sh`, its log is `~/.local/share/vesuvite/play.log`, or the file you named with `VSV_LINUX_LOG`.

**After a crash, if you have started the game again,** the log of the crash is in `play.previous.log` beside it. `zip-logs` does not pack that file, so send it too. No names are taken out of it: look through it first. One more start overwrites it.

Tell us your card, driver version, processor, RAM, where you were in the game and what you saw. A screenshot helps. If you send only parts of the log, send these lines:
- `start refused`: why it did not start
- `faults:` near the end: everything the game counted as wrong
- the last `black[`: textures that stayed black
- `picks its ray structure`: one of the five shadow shaders ran
- `picked_before_built`: the possible hang above
- if the screen says "Part of the picture is missing": the lines with `on_lists_while_off`
