# Shader v2 · IR→IR host lowering (`HostModule`)

Frozen end-state for Waves 8–12. Documentation only (`Cache: NONE`); no code ships with this file.

Every path, type and line below is checked against HEAD `493fe6a4`. Items marked **[HEAD]** exist today. Items marked **[target]** are the end-state this document freezes and do not exist yet (`rg HostModule|HostOp|Op::Host crates/` is empty at HEAD). Line numbers are a HEAD citation aid only. Re-anchor by symbol when HEAD moves.

Parent design: [shader-v2-ssa-ir-architecture.md](shader-v2-ssa-ir-architecture.md) (one graph, one order, no retry). Debug workflow: [vulkan-shader-fixing.md](vulkan-shader-fixing.md).

## 1. The decision

Wave lowering becomes an IR→IR rewrite. `wave::lower` consumes a guest-width `Module` plus the certified route and returns a `HostModule`, a module whose every op already means exactly what one host subgroup executes. `emit_spirv` then prints it 1:1. Today the same decisions are spread across a side-table (`WaveSchedule`, `RoutePlan`) and about a dozen `self.model == WaveModel::LanePairs` / `Lanes::{Low,High}` / `Exchange::*` branches inside the emitter.

Three consequences are the point of the change:

1. Lowering decisions become IR that `HostModule::verify` can check and `opt::post` can optimize. Today they are invisible to every optimizer.
2. The emitter loses its semantic selection. The parent doc already states "All semantic selection occurs on typed IR" (architecture doc, *Arithmetic and final emission*). This work finishes it for wave decisions.
3. `EmissionTrace` shrinks from re-deriving F's whole effect contract out of G's SPIR-V to checking that the SPIR-V is the image of the post-opt `HostModule`.

## 2. Pipeline

```text
lift → opt → Bind → certify → wave::lower → HostModule::verify → opt::post → 1:1 printer → EmissionTrace
```

| # | Stage | HEAD anchor | End-state change |
|---|---|---|---|
| 1 | lift | `driver.rs:94-101` `LiftCfg → LiftAlu → LiftMem → LiftIo`, `seal()` | none |
| 2 | opt | `driver.rs:102` `opt::Optimize` (`opt.rs:19,31`) | none (guest-width `Module`, `Checkpoint::Opt`) |
| 3 | Bind | `driver.rs:113` `lift_mem::Bind` | none (`Checkpoint::Bind`) |
| 4 | certify | `CertifiedRoute::certify_selected` `certify.rs:477`, `certify_with` `:482`; route choice `wave.rs:106` `analyze_route` | still produces the sealed `Execution` evidence (`certify.rs:66`). Stops producing `WaveSchedule`. |
| 5 | wave::lower | `WavePlan::lower` `certify.rs:675` → `Wave::lower` `wave.rs:24`; plans `PairPlan` `wave/pairs.rs:11`, `ExchangePlan` `wave/exchange.rs:109`, `BarrierPlan` `wave/barriers.rs:502` | **[target]** consumes those plans and materializes them as `Op::Host` values, slice-owned values and host CFG. Returns `HostModule`. |
| 6 | `HostModule::verify` | `Module::verify` `ir.rs:1582` (guest invariants only) | **[target]** adds §7. Runs after lowering and again after `opt::post`. |
| 7 | `opt::post` | none; `opt.rs` is guest-width only | **[target]** the post-lowering passes of §6. |
| 8 | 1:1 printer | `ProgramEmitter::encode` `emit_spirv.rs:47` (consults `WavePlan`) | **[target]** fixed template per host op; never reads `RoutePlan`, `WaveModel` or `Lanes`. |
| 9 | `EmissionTrace` | `WavePlan::check_emission` `certify.rs:708`, `schedule.rs:1125` `EmissionTrace` | **[target]** checks printer output against the post-opt module and the sealed `Execution`. |

`driver.rs:115-117` is today `WavePlan::lower(...)` then `plan.emit_with(...)`. The `Checkpoint` enum (`driver.rs:7`, `Lift/Opt/Bind/Wave`) gains `Host` and `Post`, so `corpus-gate inspect` can diff the module before and after `opt::post`.

### 2.1 Hard requirements carried over from HEAD

- One compiler, one order, no retry, no second emission. A refusal names phase, offset and obligation (`Phase::Wave` for lowering and verify, `Phase::Validate` for the trace).
- `Execution` (`certify.rs:66`) stays the single sealed statement of what was certified: `stage, guest, effective, pinned, model, logical, physical, remap, barriers, convergence, maximal, quad_derivatives, fp32_mode`. Nothing after step 4 may change a field.
- `WavePlan` stays immutable once sealed (`certify.rs:90` is a private tuple struct with `&` accessors only). In the target, "sealed" means sealed *after* `opt::post`.

## 3. Schedule-proof freshness around `opt::post`

**Why HEAD is safe without a rule.** Every id-keyed fact is derived from the module in its final shape, then frozen:

- `m.normalize_edges()` (`certify.rs:519`, `cfg.rs:186`) is the last topology edit. The pre-analysis from `analyze_route` is reused only when `dead.is_empty() && blocks == m.blocks.len()` (`certify.rs:520-528`); otherwise barriers are re-planned.
- `WaveSchedule::lower(...).exchanged(...)` (`certify.rs:663`, `schedule.rs:404,458`) runs on that module.
- The sealed `WavePlan` has no `&mut` path, so nothing can invalidate those facts afterwards.

**What would go stale.** The facts below are all keyed by `ValueId`, `BlockId` or `EdgeId` of the sealed module:

- `PairPlan.shared: Vec<bool>` by value index, plus `ordered/coalesced/serial/stores: Vec<ValueId>`.
- `ExchangePlan.sites` (value and block), `rendezvous` and `rendezvous_loops` (block ids), `BarrierPlan.elided`.
- `Execution.barriers: BarrierTrace(Vec<ValueId>)` (`certify.rs:35`).
- `WaveSchedule` steps (`Step.value`), `EmittedLayout.blocks/values/guards` (`schedule.rs:368`).
- `Witness` edges in `RoutePlan.dead`.

Any pass that deletes, duplicates or renumbers a value or block silently invalidates them. `opt::Optimize` already pays for this inside the guest pipeline with `facts.renumber(&remap)` (`opt.rs`, `opt/verify.rs:281`, `opt/pre_hoist.rs:379`).

**Rules frozen for the target.**

- **F1: recompute, never patch.** After `opt::post`, `WaveSchedule` and the expected `EmittedLayout` are recomputed from the post-opt `HostModule` and sealed `Execution`. No schedule or plan table survives `opt::post` as an input. Lowering consumes `PairPlan`/`ExchangePlan`/`BarrierPlan` by materializing them as IR and then drops them.
- **F2: effect-class host ops keep identity.** Barriers, `ScratchStore`, `SlotToggle`, vote stores and every other effect-token consumer are DCE roots. `opt::post` never deletes, duplicates or reorders them across each other. It may only change the CFG around them where §6 allows.
- **F3: remaps are explicit.** A pass that deletes blocks or values returns a `PostRemap { values, blocks }`. Sealing re-keys the certified `BarrierTrace` through it. A certified barrier that is absent from the remap, or has two images, is a refusal (`"barrier order or participation"`, the existing obligation text at `certify.rs:529`).
- **F4: trace-preserving.** The ordered sequence of workgroup barriers, with each barrier's `Visit` proof (`wave/barriers.rs:492`), is identical before and after `opt::post`. `HostModule::verify` after `opt::post` recomputes it with `BarrierPlan::certify` (`barriers.rs:622`) and compares it to `Execution.barriers`.
- **F5: `normalize_edges` form survives.** Each `OpPhi` names each predecessor once (architecture doc, step 6). A topology edit inside `opt::post` re-runs the same normalization. "Any topology edit invalidates edge facts" (architecture doc, step 4) still holds, including for `Witness` edges.
- **F6: seal last.** `WavePlan::seal` takes the post-opt `HostModule`. The type system makes a plan with a stale schedule unconstructible: there is no `WavePlan` before `opt::post` finishes, only `CertifiedRoute`.

## 4. Why `emit_spirv` becomes a 1:1 encoder

HEAD emitter code that makes wave-lowering decisions and so must go (anchors are representative, not exhaustive):

| Decision in the emitter today | Anchor |
|---|---|
| per-half emission loops over `Lanes::{Low,High}` for `LanePairs` | `emit_spirv/interface.rs:1299`, `memory.rs:2371`, `memory.rs:1046` |
| ballot halves, joint ballot | `emit_spirv/math.rs` `ballot_halves` (~2727) |
| `Any(Ballot(p))` → `OpGroupNonUniformAny` peephole (`vote_any_source`) | `emit_spirv/math.rs:2713` |
| exchange publication, slot ping-pong, site value read | `emit_spirv/memory.rs:2146-2163` |
| rendezvous `If`/`Loop` with `WgAny` votes | `emit_spirv/control.rs:1077,1112`, `memory.rs:1994` (`exchange_vote_wg`) |
| `SerialStore`/`SerialAtomic`/`CoalescedAdd` loops and handoff barriers | `schedule.rs:94` `EffectKind`, `emit_spirv/memory.rs` `mem_serial_store` |

Why this is wrong long-term:

- **Two implementations of one contract.** F decides, G realizes, and `EmissionTrace` re-derives F's contract from G's output (`schedule.rs:1123`). Every new lowering means three coordinated edits and a trace rule.
- **No optimization point.** Duplicated halves, scratch traffic and barriers exist only as emitter output, so nothing can CSE a duplicated uniform, drop a dead scratch publish or fuse two serial stores.
- **A per-route emitter.** `self.model` branches multiply with every route (`Native`, `WidthIndependent`, `IndependentHalves`, `LanePairs`, `SplitExchange`, `LowHalfLaunched`; `contracts.rs:106`).

**Definition of 1:1.** For every value of a `HostModule`, the printer chooses its SPIR-V instruction template from the pair `(Op kind, Ty)` alone, plus module-level ABI fields of `Execution` (stage, physical `LocalSize`, pinned subgroup size, convergence and quad modes, fp32 mode) for declarations. It reads no `RoutePlan`, no `WaveModel`, no `Lanes`.

The printer may still intern types, constants, ids and the out-of-line math helper functions. That is deterministic bookkeeping, not selection (architecture doc, *Arithmetic and final emission*).

`EmissionTrace` stays as an independent check. Its input shrinks to: one-id-namespace and structured-block rules, the barrier and scratch sequence the `HostModule` contains, and the sealed `Execution` modes. The F4 guard-shape and operand-root re-derivation (`GuardShape`, `OperandMap`) retires with the duplication it checked.

## 5. `HostModule` and `Op::Host(HostOp)`

### 5.1 Representation

- **`HostModule` is a wrapper, not a new `Module` field [target].** `HostModule { module: Module, host: HostState }`, with `HostState` holding the slice ownership table, scratch declarations and rendezvous records. Adding a field to `Module` touches 60+ `Module { … }` literals; adding `Op` variants touches the exhaustive matches in `ir.rs`, `wave/dependence.rs`, `wave/barriers.rs`, `lift_mem/provenance.rs` and `emit_spirv/math.rs`.
- **One `Op` variant, paid once.** `Op::Host(Box<HostOp>)` is added to `ir.rs:1000` in Wave 8 with exactly one `HostOp` (`SubgroupAny`). Later waves add `HostOp` variants only, so the exhaustive-match ripple is paid once, in a single reviewed update (architecture doc, *Parallel implementation plan*: "Freeze new opcode variants … in one reviewed update before their consumers branch").
- **Guest verify rejects `Op::Host`.** `Module::verify` (`ir.rs:1582`) stays the guest-form check. `HostModule::verify` calls the same typing, effect-chain and dominance code and additionally admits `Op::Host`. A guest module that contains `Op::Host`, or a `HostModule` that still contains a guest op needing route knowledge (§7 H2), is `Phase::Wave` "uncertified lane remapping"-class refusal.
- **Slice ownership.** `HostState.owner[value]` is `Shared | Slice(k)` with `k < N` (§5.3). It generalizes `Lanes::{Native,Low,High,Workgroup}` (`schedule.rs:16`): `Native`→`Shared` with `N = 1`, `Low`/`High`→`Slice(0)`/`Slice(1)`, `Workgroup` is a property of barrier ops, not of values. `PairPlan.shared` (`pairs.rs:16`) is the proof that a value may be `Shared`.
- **Effects.** Host ops that read or write memory, scratch or the vote word consume and produce an effect token exactly like `Mem`/`Io` (`Ty::Effect`, `Op::Loaded`). Pure host ops (`SubgroupAny`, ballots, shuffles) take no token.

### 5.2 `HostOp` inventory by wave

`W` is the wave that introduces the op. "Replaces" names the HEAD construct it subsumes.

| `HostOp` (frozen name) | W | Operands → result | Class | Replaces at HEAD |
|---|---|---|---|---|
| `SubgroupAny { pred }` | 8 | `Bool → Bool` | pure, subgroup-collective | `Exchange::SubgroupAny` plan tag (`wave/exchange.rs:38`), `schedule.rs:476`, `memory.rs:2159` site read, `math.rs:2713` `vote_any`; selected by `Dependence.pure_skip_anys` (`wave/dependence.rs:83`) |
| `BallotSlice { pred }` | 9 | `Bool → U32` (host-width word) | pure, subgroup-collective | `MaskOp::Ballot` on a split guest wave (`ballot_halves`) |
| `MaskJoin { slices }` | 9 | `[U32; N] → Mask` | pure | `MaskOp::FromBits`/`ToBits` and `Half{high}` over a split wave (`ir.rs:571`) |
| `ScratchStore { site, word, value }` | 9 | `(effect, U32) → effect` | effect, workgroup memory | exchange publish: `Exchange::{MaskWords,LaneScalar,FirstLane,Lanes}` (`exchange.rs:27`), `layout.exchange_scratch` |
| `ScratchLoad { site, word }` | 9 | `effect → U32` | effect-read, workgroup memory | `memory.rs:2159` read of the ping-pong slot |
| `ExchangeBarrier { publish }` | 9 | `effect → effect` | workgroup barrier | `Action::Exchange { publish }` steps (`schedule.rs:24`, `exchanged()` `:458`) |
| `SlotToggle` | 9 | `effect → effect` | function-local state | `layout.exchange_slot` 2-slot ping-pong (`schedule.rs:381`) |
| `LeaderBroadcast { value }` | 9 | `(effect, V) → V` | effect, workgroup memory | `BarrierPlan::broadcast_loads` + `layout.broadcasts` |
| `WgVoteStore` / `WgVoteAny` | 10 | `Bool → effect` / `effect → Bool` | effect, workgroup barrier pair | `layout.exchange_vote`, `exchange_vote_wg` (`memory.rs:1994`), `RendezvousShape`/`RendezvousLoopShape` (`schedule.rs:342,357`) |
| `RendezvousIf { … }` / `RendezvousLoop { … }` | 10 | CFG construct (§5.4) | host CFG | `RendezvousIf`/`RendezvousLoop` plans (`exchange.rs:64,81`) |
| `Elect` | 11 | `() → Bool` | pure, subgroup-collective | the elected invocation of `SerialAtomic`/`SerialStore`/`CoalescedAdd` |
| `SliceDup { src, k }` | 11 | `V → V` (owner `Slice(k)`) | pure | the per-half duplicate of a varying value (`PairPlan.shared == false`) |
| `SerialRound { … }` | 11 | CFG construct | host CFG | `EffectKind::{SerialAtomic,SerialStore,UniformSerialStore,CoalescedAdd}` + `Waterfall` (`schedule.rs:94,129`) |
| `Shuffle { kind, value, lane }` | 12 | `(V, U32) → V` | pure, subgroup-collective | new: `Idx/Up/Down/Xor`, replaces a same-slice exchange (§5.6) |

Rules for the inventory:

- Scratch sizes stay formulas of the guest/host widths and `dwords`. The N=2 constants at `exchange.rs:43-50` (`8`, `4·d`, `(2+2d)·4`, `(2+64d)·4`) become `Exchange::scratch_bytes(guest, host)` with a unit test that pins N=2 to those exact values.
- Every `HostOp` has exactly one printer template and one entry in the §7 verify table. Adding a variant without both is a compile error (exhaustive `match`, no `_ =>`).
- Op count is frozen at the table above through Wave 12. A further op needs a design update to this document.

### 5.3 `N = guest_width / host_width`

| guest | host | N | route today |
|---|---|---|---|
| 32 | 32 | 1 | `Native(W32)` |
| 64 | 64 | 1 | `Native(W64)` |
| 64 | 32 | 2 | `IndependentHalves` / `LanePairs` / `SplitExchange` / `LowHalfLaunched` (`certify.rs:530` `halves`) |
| 32 | 64 | 1 | `WidthIndependent` (guest local wave runs unpinned on a wider host, F227) |
| 64 | 16 | 4 | not enabled |
| 64 | 8 | 8 | not enabled |
| 32 | 16 | 2 | not enabled |
| 32 | 8 | 4 | not enabled |

`N` is a power of two, `1 ≤ N ≤ 8`. A host subgroup wider than the guest wave (`host > guest`) stays the existing `WidthIndependent` single-owner case with `N = 1`.

N=2 literals that Wave 10 must retire from lowering code:

| Literal | Anchor |
|---|---|
| `Lanes::{Low,High}` | `schedule.rs:16` |
| `Remap::PairBy32`, `IndependentHalves` | `certify.rs:19` |
| `halves = guest == W64 && effective == W32` | `certify.rs:530` |
| `Mode::Halves` | `wave/dependence.rs:30` |
| `high: bool` in `MaskOp::Half`/`Mbcnt` | `ir.rs:~587` |
| `PairPlan::logical_index(t, high)`, `logical_coords` | `wave/pairs.rs:185,190` |
| `i` / `i + 32` pairing | `pairs.rs:9` |
| `Width` has only `W32/W64`; `from_lanes` accepts only 32/64 | `ir.rs:119-141` |
| scratch constants 8 / `2+64d` | `exchange.rs:43-50` |
| `Exchange::Lanes` "all 32 lanes" | `exchange.rs:35` |

**Readiness boundary (end of Wave 10).** Lowering, `HostModule::verify` and the printer are written in `(G, H, N)`. They are unit-tested at N ∈ {1, 2} against production behaviour, and at N ∈ {4, 8} on synthetic `HostModule`s that exercise verify and printer only (no hardware, no route selection). The boundary stops there:

- `Width` does not gain `W16`/`W8` and `analyze_route` still refuses a host narrower than 32 (`"no wave route for this guest width"`, `wave.rs:137`).
- No `TargetCaps` pin set, `SpirvProfile` bit, subgroup-size query or hardware parity run exists for 16/8.
- Enabling Wave16/Wave8 needs its own change: new `WaveModel` bytes and a `HEADER_SCHEMA` bump (`contracts.rs:13`) because `model_byte`/`width_byte` are in the cache identity, new pin policy, and dual-GPU parity on hardware that has those sizes.

### 5.4 Rendezvous CFG lowering (Wave 10)

At HEAD, multi-wave `SplitExchange` runs a divergent `If` as sequential uniform-rendezvous arms and a divergent `Loop` with per-wave active tracking plus a workgroup `WgAny` latch vote. `RendezvousIf`/`RendezvousLoop` (`exchange.rs:64,81`) are plans. `RendezvousShape`/`RendezvousLoopShape` (`schedule.rs:342,357`) are what G reports back. The emitter does the CFG surgery (`control.rs:1077,1112`; break retargeting in `WaveSchedule::exchanged`, `schedule.rs:493-540`).

Target: lowering performs the surgery on the `HostModule`, in blocks and edges, with `WgVoteStore`/`WgVoteAny` and the two `ExchangeBarrier`s per rendezvous (`schedule.rs:480-490` pushes exactly two per `If` header and per loop continuing block). The verifier checks the resulting CFG, and the printer sees ordinary blocks.

### 5.5 LanePairs duplication and serial-store fusion (Wave 11)

- **Duplication.** For every guest value with `PairPlan.shared == false`, lowering emits `SliceDup`-owned copies; shared values stay single. Guarded effects are duplicated per slice with the same guard predicates the emitter builds now (`GuardShape`).
- **Serial-store fusion.** At HEAD each `PairPlan.stores` LDS store is its own elected loop with a handoff barrier before the loop header and one opening its merge (`Handoff`, `schedule.rs:937`, F520). Wave 11 may fuse **adjacent** serial stores into one loop. Legality is a proof, not a pattern:
  - same `remaining` set (same exec, guard, predicate);
  - no LDS load, atomic or barrier between them;
  - **cross-lane disjointness**: the unfused order is "all lanes of store A, then all lanes of store B". Fused is "per round, A then B". These differ whenever store A of a later lane can alias store B of an earlier lane (final byte is B's unfused, A's fused). Fusion is legal only if distinct lanes' A and B keys never overlap, using the same `store_key_shift` keys (`pairs.rs:39`), or both addresses are proven lane-private by `lane_private_across_visits`;
  - handoff barriers are preserved (two per surviving loop); the F4 trace sees fewer loops, never fewer barriers per loop.

### 5.6 `opt::post`, SHFL and LDS (Wave 12)

- A same-slice `LaneScalar`/`FirstLane` exchange (reader and source in one host subgroup, `N = 1` for that value) becomes a `Shuffle`, with no scratch and no barrier. A cross-slice exchange keeps scratch.
- LDS scratch passes: dead-publish elimination, slot coalescing across disjoint live ranges, and merging adjacent `ExchangeBarrier`s with nothing between them, each under §6 guards.
- Printer finishes 1:1. `ProgramEmitter` no longer branches on `WaveModel`.

## 6. Post-lowering pass classes (`opt::post`)

The pass list for `opt::post` is closed. Every pass is in exactly one class. A pass not listed here is **forbidden** until this table is amended.

### 6.1 Safe (verify only)

Allowed with `HostModule::verify` as the only gate.

| Pass | Condition |
|---|---|
| CSE/GVN of pure host ops | key includes op, type, slice owner, guard, `FpMode` and memory version (architecture doc, step 4). `Shared` and `Slice(k)` values never merge across owners. Never merges `SubgroupAny`/`BallotSlice`/`Shuffle` with a copy under a different active-lane set (the mask value is part of the key). |
| DCE | roots = control, masks, effects, barriers, scratch stores that some `ScratchLoad` reads, vote stores, observable outputs, required proofs. A `ScratchStore` is a root while any `ScratchLoad` of its site survives. Removing a dead publish together with its barrier is a §6.2 pass, not DCE. |
| algebraic and constant fold | must not change the set of FP32 sites or their modes (`Fp32Plan.sites`, `wave.rs:219`); `Execution.fp32_mode` is one entry-wide statement (F267) |
| dead-branch / empty-skip / chain merge / diamond if-convert | reuses `fold::prune_empty_skips`, `dce::merge_chains`, `fold::if_convert_diamonds`; F5 renormalization; no barrier, vote or scratch op may leave a path it was on |

### 6.2 Guarded (verify plus a named proof)

Each needs the listed proof discharged in the pass, and a negative test per proof.

| Pass | Required proof |
|---|---|
| barrier motion, merge or elision | the F4 trace and every `Visit` are unchanged; the barrier stays unguarded and uniformly visited; no memory op in `MemSpace::Lds`/global crosses it unless proved non-aliasing; `Workgroup` scope and acquire/release semantics from constants are preserved |
| shuffle / ballot / vote motion or hoist (including LICM) | same active-lane set before and after (the two masks are the same `ValueId` or proven equal in the IR); convergence mode in `Execution` still covers the new position (`maximal` or `SubgroupUniform`, `certify.rs:603-618`); never into or out of divergent control |
| scratch store sink/hoist, slot coalescing | publish still precedes its barrier, which still precedes every read of the same slot generation; offsets stay disjoint per site (`ExchangeSite.offset/bytes`); `slot_toggle` parity unchanged; total scratch ≤ the certified `ExchangePlan.bytes` |
| exchange → `Shuffle` replacement | source and reader proven in one host subgroup (same slice, `N = 1` for that value); exec of the read covers the source lane; no path where the source lane is inactive and the old exchange published its stale value |
| serial-store fusion | §5.5 |
| speculation of a pure op past a branch | only ops with no trap, no collective semantics, no helper/derivative sensitivity; never loads (D3 OOB window, `contracts.rs:15-18`) |

### 6.3 Forbidden

`HostModule::verify` rejects the first group by construction. The second group is a review rule.

- Re-introducing a guest-width assumption: any value, constant or type derived from the guest lane count where `N > 1` (a 64-bit ballot as one op, a `Launch`/`Helpers` mask widened to guest width, a 64-lane literal, a `Lanes::High` reference). Ops that need `RoutePlan` or `WaveModel` to interpret.
- Changing a certified exchange or scratch invariant: scratch size, site offsets, slot count or parity, number of barriers per rendezvous, `ExchangeSite.visit`, vote-word declaration.
- Changing anything in `Execution`: barrier trace, `physical` launch, `pinned`, `convergence`, `quad_derivatives`, `fp32_mode`.
- Adding, removing or duplicating a barrier-class op on any path, or moving a collective into divergent control.
- Routing `f32`/`f16` ALU through `f64` or heavy software emulation to make an edge case pass (zero spurious `Float64` is a standing rule for every `emit_spirv` math change).
- Any renumbering without a `PostRemap` (F3), and any code that patches the schedule instead of recomputing it (F1).

### 6.4 Which pixel descriptors are uniform

`seal_mem_meta` drops `NonUniform` from a pixel shader's descriptor only when `wave::barriers::DrawInvariant` proves its index. Vulkan wants the index dynamically uniform in the invocation group, and a group never holds pixels of two drawing commands, so "one value per draw" is enough and "one value per console wave" is not: a host subgroup is filled from other pixels than the console's wave was.

| Index | Verdict | Why every pixel of one warp has the same value |
|---|---|---|
| literal | uniform | it is in the code |
| user data dword | uniform | push constants, or the root table a push constant points to; both are set per drawing command, and the table is written once before the draw |
| table pointer, table entry, heap slot of such an index | uniform | the root table and the slot maps are read at that same index |
| scalar load at such an address | uniform | an `s_load` runs in every invocation that reaches it, EXEC or not (helpers too); a module that may write the buffer, or a `glc`/`dlc` load, is refused |
| pure function of the above | uniform | same inputs, same bits |
| join of two of them | uniform only if a value of this table decides every branch between the split and the join | else the two sides carry different values |
| loop counter or value carried round a loop | the same rule for every exit and branch | all pixels are in the same trip whenever they run one instance of the access |
| interpolant, flat attribute, `SV_*` input | stays `NonUniform` | differs per pixel or per primitive |
| anything read through a lane mask, ballot, vote, `v_readlane` or `v_readfirstlane` | stays `NonUniform` | the host's lanes are not the console's |
| vector load, guarded value | stays `NonUniform` | the lanes left out, helpers among them, hold zero |

Cases that could put two values into one warp:

- **Instances.** A pixel sees its instance only through an attribute, which is never admitted.
- **`ExecuteIndirect` with several records.** They become one `vkCmdDraw*Indirect` with one set of push constants. A signature that changes root arguments per record is refused (`vesuvite-gpu/src/list.rs`, `signature_kind`), and Vulkan puts each record into its own invocation group anyway. If root arguments are ever supported, each record must stay a separate command or bring its own proof.
- **Primitives of several meshlets.** They share the draw's user data. What the mesh stage exports per vertex or primitive arrives as an attribute, which is never admitted.
- **Helper pixels.** They read the same push constants and run the same scalar loads. Values the entry EXEC masks (it leaves helpers out) are not admitted.
- **Memory changed while the draw runs.** The console loads the word once per wave, so any pixel may already see the old or the new texture there; the host picks one of the same two.

### 6.5 What the driver is asked (`DriverFloats`)

SPIR-V leaves `OpConvertFToU`/`OpConvertFToS` open for a NaN and out of range, and lets a driver treat "round to a half, widen again" as nothing. The console (and Direct3D) define both. Spelled out by hand they cost 5 to 7 and 12 instructions; the 4090's own forms cost 1 and 3.

- **The question.** `VkDevice::ask_driver_floats` runs one dispatch when the backend is made: 4 million chosen inputs, compared with integer arithmetic. It uses system memory, because the title's graphics heap must be the first card memory. The log says which way was taken. `int_casts` and `half_rounding` are separate answers. A check that the card has not finished after 60 s, a failed submit and a lost device end the start with the reason.
- **The key.** The answer is in `SpirvOptions`, `V2Options` and both shader keys. A device that was not asked, or answers no, gets the long forms.
- **Conversions.** `emit_spirv/math/cvt.rs::to_int`. A constant always keeps the long form, since a compiler may fold a constant out of range to anything.
- **Halves.** `post::half_unpack`. The driver (620.85.2) folds unpack(pack(x)) to x even with every fast-math flag off. **The zero that is OR-ed in is what stops it**: the top byte of the first pushed address, which is zero under both interfaces and which no compiler can know. Do not simplify it away. A half whose NaN payload some reader sees keeps the integer form.
- **Proof.** `device::driver_floats::tests::the_driver_converts_every_float_as_the_console_does` (ignored, needs the card) runs the shader of the start check over all 2^32 floats. `tools/rule-finder/prove.py` holds the neighbours and readers of each form.
- **Which halves.** `fp_lower::comes_from_f32_narrow` alone decides whether a half was rounded from a float. `post::half_unpack` asks it once more at the end, about every plain widening left and every 16-bit image operand, so that no later pass and no widening in the emitter escapes. Before 24 Dec 2026 that was missing: 3,570 of 19,066 programs, most by 16-bit interpolation (`v_interp_p1ll_f16`), kept 24 bits where the console keeps 11.
- **In the corpus gate:** `--driver-floats none|casts|halves|all`; the live 4090 is `all`.
- **The check.** `half_chains` in the corpus gate reads the final SPIR-V and follows every rounded half through moves, vectors, phis, packing, limits, other lanes and memory at the same address; validation and the digests fail on one that is widened without the zero. `check --half-chains <file>` counts them over a corpus. Loads from another address of the same variable are only counted: a driver cannot forward them.

### 6.6 What a group barrier owes the card (`schedule::device_order`)

Until 25 Dec 2026 one write to a picture or buffer anywhere in a program made every barrier of the title card-wide, and one device-ordering barrier made every writable view `Coherent`. On the 4090 a coherent picture write skips the group's cache: TAA2 `df11dcd0` took 0.344 ms where 0.231 ms do, with equal output.

`DeviceOrder` asks for each barrier what may run before it and what after it (`write_order::entry_facts`, the walker `early_loads` uses, once forward and once back, loops included), by kind of memory: buffers or pictures.

| On the two sides, in one kind of memory | Barrier | Written views |
|---|---|---|
| nothing meets | shared memory only (`Reach::Shared`) | `Aliased` |
| a read before, a write after | group scope, with picture and buffer memory (`Reach::Group`) | `Aliased` |
| a write before, a write after | card scope (`Reach::Device`) | `Aliased` |
| a write before, a read after | card scope | `Coherent` |

- **Kinds, not bindings.** Two views of one kind may be one memory: a table may hold one address twice (`f0c91b4d` does), and F533 holds for buffers. A picture and a buffer never are while both are in use.
- **What is no read:** a declared constant buffer, a picture bound for sampling, a size query. D3D12 lets nothing write those meanwhile. A guessed resource type is never taken for one.
- **Atomics, GLC and DLC** count as reads and writes of both kinds: another group may learn of a write by them.
- **Our own device fences** (`Exchange::Fenced`, between the halves of a split wave) follow the same table but never drop below `Reach::Group`.
- **The console's cache instructions prove nothing.** No program of the corpus has a `buffer_gl0_inv` or a GLC or DLC load or store, but the title runs in CU mode (`WGP_MODE` 0): a group's lanes share one L0 cache, so they need none. `0aa7934094794dbf` passes buffer data between its waves on `s_barrier` alone.
- **Switches:** `RELEASED.narrow_barriers` for the first column, `RELEASED.plain_views` for the second; each off gives the old form.
- **The checks.** `EmissionTrace` holds every barrier to its reach and every asked kind to its marks. `check --barrier-order <file>` in the corpus gate reads the final SPIR-V, searches from each barrier afresh and names every pair of accesses that a barrier lets pass or leaves unseen.

## 7. `HostModule::verify`: structural invariants

Runs after `wave::lower` and again after `opt::post`. Every invariant has a negative unit test that mutates one valid module and expects the exact refusal, calling the production `HostModule::verify` (never a test-only clone).

| # | Invariant |
|---|---|
| H1 | all guest invariants of `Module::verify` hold: arena ownership, value and mask types, phi coverage per `EdgeId`, effect chain, dominance |
| H2 | no op needs a route to be interpreted: no guest `MaskOp::{Half,Mbcnt,ToBits,FromBits}` or `LaneOp` on a split route, `Module::refuse_survivors` (`ir.rs:1502`) passes: no `Op::Refused`, no pending descriptor arm |
| H3 | slice ownership is consistent: every operand of a `Slice(k)` value is `Shared` or `Slice(k)`; `k < N`; a `Shared` value is proven shared by lowering |
| H4 | scratch: every `ScratchLoad` has a dominating `ScratchStore` of the same site and slot generation with an `ExchangeBarrier` between; per-site byte ranges are disjoint and inside the declared scratch; `SlotToggle` pairing matches the declared slot count |
| H5 | barriers: recomputed trace equals `Execution.barriers` modulo `PostRemap`; every barrier is unguarded and has a valid `Visit` |
| H6 | rendezvous: each vote store has its `WgVoteAny` read, each rendezvous construct carries exactly two `ExchangeBarrier`s, breaks/continues land on the retargeted blocks |
| H7 | effect token threads through every effect-class host op like `Mem`/`Io` |
| H8 | every lane-indexed host op is host-width: ballot words are `U32` (not guest `U64`), lane indices `< H` |
| H9 | convergence: every collective host op sits in a position the certified `Execution.convergence` covers (the "collective convergence proof missing" check, `certify.rs:618`) |
| H10 | declared scratch, vote word and slot toggle exist iff some op uses them; `Execution.physical` equals the lowered launch |

## 8. Migration order and gates

Each wave is one reviewed target and one landing. Waves 8–11 are **representation changes**; Wave 12 is the first that is allowed to change emitted bytes.

| Wave | Content | Output-byte expectation |
|---|---|---|
| 8 | `HostModule` wrapper, `Op::Host` with `SubgroupAny` only, `HostModule::verify` skeleton (H1, H2, H3, H8), printer template for `SubgroupAny`, `Checkpoint::{Host,Post}` taps; `opt::post` is the identity. Expected touch points: `ir.rs`, `driver.rs`, `certify.rs`, `lib.rs` `sources()`, `emit_spirv/math.rs`, `inspect.rs`, one new `host.rs` module | **zero diff** |
| 9 | exchange / ballot / scratch ops (§5.2 W9) replace `Exchange::{MaskWords,LaneScalar,FirstLane,Lanes,Fenced}` and leader broadcast; H4, H5, H7, H10 | zero diff expected; any difference is a reviewed, enumerated hash list |
| 10 | rendezvous CFG lowering; `(G, H, N)` parameterization; retire N=2 literals (§5.3); H6; readiness boundary | zero diff expected, same rule |
| 11 | LanePairs duplication, `SliceDup`, `SerialRound`, fusion legality (§5.5) | zero diff for unfused; fused shaders are an enumerated list |
| 12 | `opt::post` (§6), `Shuffle`, scratch/barrier passes, printer finished (no `WaveModel` branch left) | diffs expected; gated by parity, not digest |

### 8.1 Gates (every wave)

1. **Digest gate.** Before the wave's first code change, capture the baseline at the parent commit and re-run after:

   ```text
   corpus-gate check --digest-out <tsv> --waves 32,64 --profile 00
   corpus-gate check --digest-out <tsv> --waves 32,64 --profile 07
   ```

   `--digest-out` (`tools/corpus-gate/src/main.rs:50`) writes the sorted `(hash, wave, status, digest)` blake3 TSV. At Wave 8 the two TSVs must be byte-identical (`diff` empty). `corpus-gate inspect --compiler both --spirv --diff <hash>` explains any difference.
2. **Corpus gates.** `corpus-gate check --parity` stays green: 0 unlisted `g6_ledger`, 0 `g2_features`, no new refusal obligation, no spirv-val failure, barrier counts within `--barrier-slack 0`.
3. **Structural gate.** `HostModule::verify` zero failures over 100% of the corpus at both widths (it also runs inside lowering as an unconditional check, not `debug_assert`), plus the per-invariant negative tests.
4. **Trace gate.** `EmissionTrace` (`check_emission`) refuses nothing that HEAD accepted and accepts nothing HEAD refused.
5. **Dual-GPU parity.** Waves that touch routes (9–12): the `gfx1036_isa_matrix` and oracle ledgers on RTX 4090 (subgroup 32) and on RADV (`Radv32`/`Radv64` targets) with counts at or above the recorded baseline (architecture doc, *Oracle burn-down*, step 2). A wave that changes only `LanePairs`/`SplitExchange` still runs both, because the route selected for one guest shader differs per target (`TargetCaps.pin32_stages`/`pin64_stages`, `default_width`).
6. **Compile-time guard.** `vesuvite translate --jobs 8 <path>` wall time before and after on the same corpus; no regression above noise. Use `tools/corpus-gate/scripts/prof-shader.sh <hash>` for any hotspot.

### 8.2 Repository rules (`AGENTS.md`)

- Waves 8–12 touch `crates/vesuvite-shader/` → `Cache: FULL`, batched into the active `Cache: FULL` milestone. This document itself is `Cache: NONE`.
- Any new `crates/vesuvite-shader/src/` module (the `HostModule` module, the `opt::post` module) is registered in `vesuvite_shader::sources()` (`crates/vesuvite-shader/src/lib.rs:55`) in the same change as its declaration.
- Wave32 (NVIDIA) and wave64 (AMD) impact are both confirmed for each PR. Linux/AMD-only workarounds stay behind `is_amd()` / `on_wine()`.
- Each PR carries a regression test that calls the production helper and fails without the fix; "Before/After" numbers per `AGENTS.md` §3.

## 9. Non-goals and open items

Non-goals for Waves 8–12:

- Enabling Wave16/Wave8 hosts (§5.3 boundary).
- Changing the certified semantics of any route; this is a representation refactor plus optimization.
- Any selection of a different compiler or retry (architecture doc: no second emission).

Items the parent must rule on, not decided here:

1. **Waves 9–11 digest policy.** This document defaults to "zero diff, otherwise an enumerated hash list in the PR". If the parent prefers a looser gate for 11 (fusion changes bytes by design), amend §8.
2. **Where `HostState` lives.** §5.1 freezes a wrapper, but the exact module name and whether `HostState` is `pub(in crate::v2)` is a Wave 8 implementation choice.
3. **`SliceDup` vs. owner-table-only.** §5.2 uses an explicit `SliceDup` op for duplicates. An alternative is only the owner table plus implicit duplication in the printer, but that reintroduces a printer-side duplication decision and is rejected by §4.
