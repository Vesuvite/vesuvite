# Engineering Lessons & Empirical Postmortems

Concrete cases where surface symptoms pointed the wrong way, and inspecting real hardware/SASS/profiles exposed the true root cause. Read before abandoning an architecture or chasing a proxy metric.

---

## 1. `SplitExchange` measured slower than `LanePairs` (`16–18×` slower on `5ee34f7a`)
- **Surface symptom:** Moving Wave64 compute shaders from `LanePairs` to `SplitExchange` lowered registers (`168 → 96`, `244 → 128`) and shrank SASS (`-29%`), yet **8 of 10** timed shaders got *slower* on the RTX 4090 (`5ee34f7a`: `0.083 ms` vs `0.005 ms` as `LanePairs`).
- **Wrong reaction #1:** "Abandon `SplitExchange` and flip everything to `LanePairs`."
- **Wrong reaction #2 (caught by real timing!):** Assuming correlation = causation: `SplitExchange` shaders with `≥4` `OpControlBarrier(Device)` fences (`MEMBAR.SC.GPU`) correlated with 93% of the slowdown, **but** narrowing them to `Workgroup` scope (`MEMBAR.SC.VC`) over 168 shaders (2 runs each) saved only **`0.03 ms/f`** (`5ee34f7a`: `0.083 → 0.082 ms`), while `LanePairs` saved **`1.6 ms/f`** (`0.005 ms`).
- **Status:** Real mechanism inside `SplitExchange` on `5ee34f7a7bdae85b` / `7cd148448c6f5f5e` is still open (next isolation: no fences, no `Coherent`, and both, one change at a time).
- **Rule:** Never abandon an architecture on surface timing, AND never declare a root cause proven from correlation + SASS until the targeted fix actually moves real RTX 4090 ms.

## 2. Apparent `+40%` NVVM compile-time regression after `cf376df94`
- **Surface symptom:** `prepare-pipelines` `compute` phase jumped from `417 s` (`b4575ab19`) to `583–590 s` (`e5534f3db`) after `cf376df94` (branch-free `SplitExchange` stores).
- **Wrong reaction:** "Revert or rewrite `cf376df94` because dynamic-index LDS stores killed NVVM alias analysis."
- **Actual root cause (found via single-threaded `nv_compute_compile_bench` across all 2,677 compute shaders):**
  - Across all 565 modules changed by `cf376df94`, NVVM CPU time was **flat (`-0.3%`)** and SASS was `+0.8%`. All 810 `SplitExchange` modules combined are only **4.6%** of compute compile time; the 23-shard runs had `361–643 s` host-contention variance even before `cf376df94`.
  - **True law:** `NVVM compile CPU ∝ SASS^1.39` (`R² = 0.985`), and **92.8%** (`6,117 s / 6,590 s`) + **275/298** `≥250`-reg shaders live in **Native W32**.

## 3. Native W32 RT shaders pegged at `255` registers (`90f66a7c`, `2.52 ms/f`)
- **Surface symptom:** `275/298` `≥250`-reg compute shaders are Native W32, and our SPIR-V has visible `EXEC`-derived predicate + `OpSelect` chains and FP FTZ emulation.
- **Wrong reaction:** "Keep stripping FP FTZ and `EXEC`-predicate/`OpSelect` chains to drop register tiers."
- **Actual root cause (found via real RTX 4090 SASS + console RDNA2 register floor):**
  - Removing ALL input FTZ + legacy zero guards + `SignedZeroInfNanPreserve`: `-6.6%` SASS, **zero** register-tier movement.
  - Simplifying Native W32 predicates & `OpSelect` chains: NVVM already folds most of them (`0–2%` SASS, often *raises* registers).
  - **Hardware physics:** The original Xbox Series X RDNA2 code for `90f66a7c` already uses **`144 VGPR + 95 SGPR`** at its peak. RDNA2 has separate VGPR/SGPR files; Ada has one unified `255`-reg file (`R0–R254`) + `64` uniform regs (`UR0–UR63`). Lowering register tiers requires **reducing peak live values** (rematerialization + keeping scalars uniform so NVVM puts them in `UR0–UR63`), not boolean/FP cleanup.

## 4. Live `NVRM: Xid 109` GPU hang blamed on `5cf00dc39042edaf`
- **Surface symptom:** `hang_dump` reported `5cf00dc39042edaf` as the hung shader.
- **Wrong reaction:** "Patch `5cf00dc39042edaf` or guess-patch barriers."
- **Actual root cause (found via `VK_KHR_pipeline_binary` + `nvdisasm` SM89 SASS):**
  - `hang_dump` recorded the marker *before* `vkCmdDispatch`; the real culprit was **`0a5ecfee6b79e13b`**.
  - NVIDIA's compiler (driver `620.85.02`, filed as **NVIDIA Bug #7347321**) emitted lane-0-predicated `@!P6 WARPSYNC 0xffffffff` ahead of `BAR.SYNC 0x0` when a `SplitExchange` elected LDS store was branch-guarded (`if (elected) { shared[i] = v; }`). Making the store branch-free (`cf376df94`) eliminated all `5/579` bad SM89 instructions (`Xid 109 → 0.031 ms`).

## 5. "Green" `veprof_replay` hiding `0/103` coverage of `≥250`-reg shaders
- **Surface symptom:** `veprof_replay` ran `234/267` compute shaders cleanly and reported green.
- **Actual root cause:** Bindless exclusions (`ResourceHeap`, `ImageLayout`, `Unproven/Unresolved` backing, `PassCap`) excluded **100% (103/103)** of captured `≥250`-reg compute shaders. Always check the denominator of the *target* subset, not just total passing count.

## 6. Vulkan-level batching & async compute vs CPU submit wait
- **Surface symptom:** `1440p + TAA` ran at `12.8 FPS` (`78 ms/f`) with `10,315` draws, `2,715` dispatches, and `~1,557` barriers/frame.
- **Actual root cause (measured in `perf-only` breakdown):**
  - **30.5 ms/f** was the GPU sitting idle waiting on CPU recording (`resolve_table_slot` `8.5–10.5 ms` × 8 threads — fixed in `7fb2689c9`).
  - Adjacent small dispatches on NVIDIA proprietary cost only **`0.33 µs`**; all Vulkan structural gaps combined are only `1–2.5 ms` (and PengVIn's `434b239` batching is NVK/Patched-RADV-only).
  - The remaining **`48.3 ms`** GPU busy wall is almost purely shader execution.

## 7. 41 of 84 dropped ideas had no sound reason
- **Surface symptom:** Notes and plans full of verdicts such as "slower", "not worth it" and "defer", repeated by every later study.
- **Audit (2026-12-23):** 84 dropped ideas: 23 fell to a structure of ours that can change, 18 to a measurement that does not carry the verdict, 35 for a reason that holds, 8 without a written reason.
- **Example:** Async compute was reverted as slower. It had run on a second graphics queue, with four times the submissions. In a replay on the 4090, ray bins beside a draw batch take `423 µs` on the compute-only family, `722 µs` on one queue and `867 µs` on the second graphics queue (best case, two pairs, equal outputs).
- **How it happened:** registers or code size were measured instead of time; the test hardly ran the idea; several things changed at once; a fact about our own design was written as a fact about the hardware; the short verdict was copied onward without its conditions.
- **Rule:** Every verdict names what was timed on the 4090, how much of the frame it covered, what else changed, and which design fact it rests on. "Dropped" needs a hardware, driver or legal reason, or a timing of the idea itself. Everything else is "parked until X changes", with X written down.

## 8. "`MUTABLE_FORMAT` and `GENERAL` cost us NVIDIA's compression" (they do not)
- **Suspicion:** every image is `MUTABLE_FORMAT | EXTENDED_USAGE` with integer formats listed and stays in `GENERAL`, so compression, ZCULL and fast clears must be lost (guess: 2–5 ms/f).
- **Measured (`image_settings_bench`, RTX 4090, 2560x1440, one change at a time; Nsight counters):** format lists, `EXTENDED_USAGE`, `STORAGE`, layouts, the `ALIAS` flag and load op against clear command change no draw, dispatch or copy beyond noise. Under the backend's settings a g-buffer fill already writes 23 MB for 88 MB of pixels and ZCULL drops 99.6% of hidden pixels.
- **What was lost:** only the fast clear, which the driver gives to dedicated allocations: colour clears `-76%`, depth clears `-50%`. All clears of a frame are 0.33 ms, so the gain is an estimated 0.16–0.22 ms/f.
- **Measurement trap (`image_placement_bench`):** the first images a process allocates can be slower where a pass reads many of them at once. `LightCompute` (seven images) on the first of several identical sets: mean +10%, worst +44%, at least +10% in 6 of 16 processes; with 64 MiB or more allocated before it 0 of 14, on later sets 3 of 80.
  - **What it is:** more L2 misses (84% hits against 92–94%, 12.6 MB against 4 MB read from video memory). That the pages share the L2 badly is inferred: the driver shows no physical addresses.
  - **What it is not:** clocks or order (shuffled, and it does not fade), first use, page size or slow memory (each image alone, and buffers read in order, scattered or from the L2, are level). Content too rough to fit the L2 hides it.
  - **In the game:** the first video memory is the 96 MiB `set0` descriptor buffer, long before any large target, and two captured shaders show no difference. Nothing to fix; in a benchmark, put the baseline in twice, shuffle the order, and allocate 64 MiB first.

## 9. "The shared memory of the process grows": the driver's command memory
- **Surface symptom:** in an eleven-minute tour `shmem_mb` and `file_mb` both rose by some 600 MB and never fell, while our own Vulkan allocations in RAM stayed at 344 MB.
- **First, the count:** the kernel books each page of NVIDIA's system memory twice, once in `RssFile` and once in `RssShmem` (64 MB allocated: +64 and +64; PSS and `RssAnon + RssFile` count it once). Our own shared pages (`memfd:xmem-phys`) are in `RssShmem` only.
- **What it is:** mappings of `/dev/nvidiactl`, 2 MB each, 284 to 470 of them in the city. In a test program (driver 620.85.02, RTX 4090, nothing submitted) they grow with recorded dispatches, about 440 bytes each with its push constants. Barriers go to the C heap instead. Draws were not measured by themselves.
- **Two facts, 100 command pools of 3,000 dispatches each:**
  - The driver never gives a piece back to the system: not at a reset, a trim, a reset with `RELEASE_RESOURCES`, or when the pools are destroyed. What is held is the most that all pools ever kept at once.
  - A pool that is reset plainly keeps its share: 100 more pools took another 142 MB. After `RELEASE_RESOURCES` the share serves other pools: they recorded 6,000 dispatches each with nothing new.
- **Costs:** a release 0.02 ms a pool, and recording afterwards no slower beyond noise. The first recording into new pieces took 16.3 ms a pool in one run and 1.5 ms in another, against 0.7 ms into old ones, so growth costs time as well.
- **In the game:** each title list keeps a pool, which stayed as large as the largest list it ever recorded. `cmd/pool_room.rs` releases a pool with room for four times what it recorded last.
- **Rule:** find the owner of growing memory by its mapping (`/proc/<pid>/maps`, by name and size) before a theory about our own objects, and check whether two counters show the same pages.

## 10. After many other tests in one process the driver gives uncompressed pipeline binaries
- 24 December 2026, RTX 4090: in both runs of all of `vesuvite-gpu-vk`'s unit tests in one thread (the second time four tries in a row), in none of the other runs known to us: alone, with the 78 tests of the pipeline store, or all of them in several threads. So something earlier in the process seems to decide it, not chance; what, is not known.
- `repacked_binaries_hold_the_drivers_content_and_restore` asks up to four times and then says `NOTHING CHECKED`. In a full run in one thread it therefore proves nothing: run it alone too.

## 11. "74% of the samples stand in this loop, so removing it gives at most 3.8x" (it gave 14x)
- **Case:** `CS_SortRayTiles` looped over the different addresses of a returning shared-memory add. A profile put 74% of its samples there; one ballot per address bit instead took the dispatch from 0.49 to 0.035 ms (replay, RTX 4090, 3,772 tiles).
- **Why:** a sample counts a busy warp, not the length of the dispatch. One of 32 groups had work; the other 31 ran only their start-up and added samples, no time. One group alone took as long as all 32.
- **Rule:** before a share of samples becomes a limit, time one group alone and an empty dispatch. In 16 cases today's time was 0.015 ms plus 0.42 us for each round of the loop.

## 12. Dropping the console's skip branches made every warp run blocks no lane wanted
- **What we did:** `opt::elide_skip_branches` (Rule 9) took out every `s_cbranch_execz` over a block that does nothing on an empty EXEC, however long the block. It came with the first compiler as a help for proofs (barriers behind a skip, descriptor arms), never as a speed rule, and had no size limit. 79 of 90 were gone in the lighting shader `60aa3af5`, among them four blocks of 411 instructions; 95 of 104 in the vehicle paint `19acd330`.
- **How it was found:** a plain GLSL conversion of the console code took 0.25 ms against 0.63. Taking our habits out of our own module one at a time left 0.13 ms unexplained; counting the skip branches explained it.
- **The first guesses for a limit were wrong.** "From 48 values on" cost the fog march `915ed81e` 23 %; "from 128 on, that never lost" was true only with plain descriptor sets: with the game's binding it lost 24 %. Arithmetic per fetch does not tell the fog (loses) from the sun shadow (gains): both have 32 to 48.
- **What decides:** a dispatch of few warps that march through a loop does nothing but wait for fetches. Flat, the fetches of several blocks wait side by side; a branch puts them one behind the other. So in compute a block with fetches inside a loop stays flat. A pixel shader fills the card and keeps all branches from 48 arithmetic values on.
- **Measured (RTX 4090, ms, L2 emptied, outputs bit-equal; compute bound as in the game, slots as numbers in both):** masks `f0c91b4d` 0.306 -> 0.260, sun shadow `191ecaed` 0.351 -> 0.274, lighting `60aa3af5` 0.483 -> 0.395, vehicle paint `19acd330` 0.116 -> 0.101, textured `b3756505` 0.065 -> 0.058, FinalGather 0.466 -> 0.460, the fogs unchanged.
- **Mesh stages lose:** their one large block is the whole vertex, no warp skips it, and the branch alone made two draws 11 and 13 % slower (`0a2ea81c`, `ba8d52f4`). They stay flat. The same shape in compute, `34fb51b8`, loses 3 % (0.308 -> 0.318); no rule for it was found.
- **Trap:** a branch over a barrier has to go where the proofs allow it, or the program is refused (7 of 2,788).

## 13. About 1,100 MB of shader code "let go" for weeks, and none of it freed
- **Surface symptom:** every counter said the code was gone (`table_mb`, `memo_mb=0`), the tests passed, and private memory of the game did not fall.
- **Actual root cause:** the table of translations kept `Weak<[u8]>`. The bytes of an `Arc<[u8]>` lie in one allocation with its counters, and a weak reference keeps that allocation. `upgrade()` gives nothing while all the memory stays, so the tests asked the wrong question.
- **Fix:** the shared code lies one step away (`Arc<Shared>`, `Shared(Arc<[u8]>)`): a weak reference keeps a few words.
- **Rule:** no `Weak` to a slice or another large value. A test that memory goes reads the process's private memory, and the log says what the process gave back, not what we let go.
