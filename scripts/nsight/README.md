# Nsight GPU Trace of single shaders

Only one Nsight session may run on the card at a time: two at once wrote 198 Xid 13 lines (`FECS Exception: Logging error 0x2`) into the kernel log.
`trace.sh` therefore runs itself through `gpu-turn.sh time`, and `trace-game.sh` holds `gpu.lock` for its whole session.

`profile.sh <shader hash or case id> [capture] [tag]` runs the replay bench on the RTX 4090 under two GPU Traces and prints one fixed
breakdown per shader (also `runs/<tag>.json`). Nsight Graphics 2026.4 must be in `/opt/nsight-graphics`; the profiler and the bench run
as the calling user with `CAP_PERFMON`, which `sudo -n setpriv` grants: the driver allows counters to administrators only, and full root
is not needed. Nothing is presented: the trace starts after a number of submits.

The bench must be built first: `cargo test --profile gpu-test -p vesuvite-gpu-vk --test veprof_replay --no-run`, then copy the binary to
`$NS_ROOT/bin/bench`. `NS_ROOT` defaults to `/opt/vesuvite-lab/parity-4090/nsight`.

## Columns

Shares are percent of warp samples (`--real-time-shader-profiler`). A warp is in one state per sample, but warps overlap, so shares are not milliseconds.

| column | Nsight stall reason, and for scoreboards the producer |
|---|---|
| issuing | Selected |
| buffer/table memory | Long Scoreboard on global loads and stores, Short Scoreboard on constant-buffer loads, Immediate Constant Cache Miss, LG Throttle |
| texture | Long Scoreboard on TEX, TLD, TXQ, SULD, SUST; Texture Throttle |
| shared mem/atomics | Short Scoreboard on LDS, STS, ATOMS; Long Scoreboard on global and image atomics; MIO Throttle |
| barriers/other lanes | Barrier, Memory Barrier, Sleeping, Short Scoreboard on SHFL |
| earlier arithmetic | Wait (fixed latency), Short Scoreboard on MUFU, conversions, votes, R2UR |
| instruction fetch | No Instructions |
| ready but SM busy | Not Selected, Math Pipe Throttle, Dispatch Stall |
| other | Branch Resolving, Miscellaneous, Drain, ray-tracing reasons, anything unmapped (printed as a warning) |

Next to them, from the counters trace (`Top-Level Triage`): warps resident (`CS SM Warp Occupancy`, `Pixel Warps`, `Vertex/Tess/Geometry Warps`),
SM idle (one minus resident plus `Unallocated Warps in Active SMs`, over 48), `SM Issue Stage Throughput`, `CS`/`3D Register Allocation`,
`L1TEX Hit-Rate`, `L2 Hit-Rate for L1TEX`, `VRAM Read Bandwidth` (percent of 1,008 GB/s) and `PCIe RX Bandwidth`.

## Limits

- A warp waiting for a texture and a buffer at once counts for both producers. The Long Scoreboard share is split in proportion;
  `long_scoreboard_bounds_pct` in the JSON holds the lowest and highest share each could have.
- The public build leaves opcode names empty and has no SASS view. The ids in `breakdown.py` were matched to SASS opcode counts of four shaders and
  checked with `controls/*.comp`, one kind of work each.
- The replay is not the game: tables are in video memory, descriptors are classic sets, and each dispatch runs alone.

`waits.py <tag>` guesses which load each hot line waits for; `isa.py <map id> <tag>` sums the samples per RDNA2 instruction, from
`vesuvite-corpus-gate inspect <hash> --emit-map maps`.

## The running game

`VESUVITE=<build> trace-game.sh` runs the game on a reflinked copy of the cache, waits for Enter in the terminal (or `--after SECONDS`), takes two traces of
the same moment (`stalls`: warp samples, `caches`: L1, register and idle counters; Ada cannot record both sets at once), closes the game, and writes
`report.txt` in the background with `frame.py`. Tested with vkcube, the replay bench and a compute program, not with the game.

- **Finish with `q`.** With Nsight loaded, even a plain C program that was never traced crashes in its exit handlers. `q` sends SIGTERM, which `vesuvite`
  answers without running them. Traces are complete before that.
- Nsight has two crash reporters. `NV_AGORA_FORCE_BREAKPAD=-1` leaves out the one of `ngfx`, `NVIDIA_PROCESS_INJECTION_CRASH_REPORTING=0` (not in NVIDIA's
  documentation) the one in the traced program. Both are set.
- The game's own SIGSEGV handler stays in charge: 179,000 faults on guarded pages reached it during traces.
- `pause-for-game.py` stops programs that work under `parity-4090`, so the traces go to `vesuvite-vk/target/logs` and `trace_game.py` carries its exempt word.
- Collecting shader code changes the driver's global pipeline-binary key (`8fc53f8e` became `88bfe1ce` in `controls/pbin.c`), and binaries made under the
  other key are refused. The script starts with `--disable-collect-shader-pipelines`, which keeps the key. `--shaders` collects the code and pays for one
  full rebuild. DISPLAY changes the key too; `VSV_NAMES` does not.
- Stop conditions must be given to `ngfx`; the attach call cannot add them.
- The counters are the whole card's, so other programs that use it are included. The buffers are in system memory (2 to 3 GB while attached).
- The script sets `VSV_NAMES=1`; builds with "name every game pipeline after its shaders" then show stage and hash. The layer's own pipelines have no name.
- Reading time grows with the length of the trace: about a minute for 80 ms, 15 minutes for 700 ms.
- This metric set has zcull, RASTER, PROP, ZROP and CROP counters, but no compression counters.
