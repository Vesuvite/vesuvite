# Replacement shaders behind one interface

`convert.py` writes the shaders of `shaders/replace` again so that every access to the binding interface is a call of a
`li_` function. The functions stand in one file, `replacement_interface.hlsli`, once per interface:

| Include folder | Interface |
|---|---|
| `include/today` | table lists, starts, strides, the descriptor heap, user data `b0` (`shaders/replace/README.md`) |
| `include/records` | the new one, version 1 (`interface.md`, frozen 24 Dec 2026): 32-byte records, push data by a plan. How the persistent table is read is still open: both forms are in it |

Converted shaders do not go into git. They are made again from `shaders/replace` whenever the interface changes.

## Use

```bash
R=scripts/replacement_interface; W=<work folder>
python3 $R/convert.py shaders/replace $W/out --census $W/census.json      # exit code 1 if one does not convert

# Today's interface: the proof that the conversion changes nothing
python3 $R/build.py shaders/replace $W/before
python3 $R/build.py $W/out $W/today --include $R/include/today --include shaders/replace --define LI_LANES_AS_BEFORE
python3 $R/compare.py $W/before $W/today                                  # must say equal for all

# The new interface
python3 $R/signatures.py <created-shaders.bin> shaders/replace $W/signatures.json
python3 $R/records.py $W/out $W/signatures.json $W/v1                     # shaders and plans in $W/v1/placed

# What the program's build does (apps/vesuvite/build.rs), and the first proof of its modules
python3 $R/ship.py shaders/replace $W/ship $W/records
cargo build -p vesuvite-gpu --example replacement_step                          # what the loader does with every module
python3 $R/prove.py shaders/replace $W/ship $W/records $W/proof --step target/debug/examples/replacement_step   # lines for records_proven.txt

python3 -m unittest discover -s $R/tests
```

`build.py` uses the flags of `apps/vesuvite/build.rs`: a change there belongs here too. Other builds of a shader:
`--define VSV_DIAGNOSTICS=1`, `--define VSV_RT_POSITION_FETCH=1`. Each has its own plan, so its own work folder.

## The push plan

`records.py` compiles a draft of each shader, in which every plan word is a read of its own. `plan.py` lists them out of the
module, `push_plan.py` gives them their places, and the places go into the shader's text (`LI_ROOTS`, `LI_PLAN`). The shader is
compiled in both forms of the persistent table (`LI_PERSISTENT_UNIFORM`), and the plan is read back from both: it must be the
same, and nothing may be read that has no place.

- **Places:** `push_plan.py`, eight rules in its header. `crates/vesuvite-gpu-abi/src/push_plan.rs` has the same ones, and
  `tests/push_plan_vectors.json` holds cases for both sides.
- **Which table is persistent:** root slot 0, if the program has a table at slot 1 too or 100 entries or more in table 0
  (step3-spec.md 2.1). The root signature comes from the title's own program (`signatures.py`). A shader whose program is not in the
  file, or a root parameter of an unknown kind, is an error.
- **Host words** come from the `.interface` file; `HOST_WORDS` in `convert.py` names those of the five shaders that read one
  without having that file.
- **Refused by name:** a stride of an entry that has plan words; the address of a ray structure in a table read in memory; an entry
  at a computed place; a load or store by an address that comes from anywhere but a record, the plan or the host block.
- `placed/<shader>.plan.json`: side, roots, persistent table, words with place, and `end` for `Constant` and `Check`.

## The functions

| Function | Gives |
|---|---|
| `li_entry(root, byte)` | the view at that byte of the table at a root parameter. Both are literals once all is inlined |
| `li_entry_key`, `li_entry_by_key` | the same in two steps, where a shader hands the place of an entry to a function |
| `li_heap(i)`, `li_heap_tested(i)`, `li_shows_structure(i)` | the view heap at a computed index |
| `li_view`, `li_const_view`, `li_half` | the view as buffer or image, as constants, as the unsigned twin of 16-bit halves |
| `li_start`, `li_const_start`, `li_any_start`, `li_const_place` | the bytes the view starts inside its descriptor |
| `li_stride` | bytes per element |
| `li_load*(v, at)`, `li_rw_*(v, at, ...)` | raw reads, stores, atomics. `at` has the start in it |
| `li_load_literal*(v, at, literal)`, `li_const_literal*(v, at, literal)` | reads at a literal offset. `literal` counts from the view's start |
| `li_Texture2D_float4(v)` and so on (`include/shapes.hlsli`) | the view as that resource |
| `li_nonuniform(v)` | the same view, marked as different between lanes |
| `li_pack`, `li_unpack` | a view in a group-shared dword |
| `li_records(root, byte)`, `li_title_address(root, byte)`, `li_heap_records(i)`, `li_heap_title_address(i)` | number of records and title's address, read as data: 0 of a null view (new interface only) |
| `li_user(i)`, `li_group_base()`, `li_quad_mask()`, `li_structure_address(p, d)` | root constants and host words |
| `LI_SAMPLER`, `LI_SCENE`, `LI_INSTANCES`, `LI_POSITIONS`, `LI_COUNTS` with `li_sampler`, `li_scene`, ... | samplers and the ray-tracing buffers |

## How it works, and what is checked

- `hlsl.py` parses, `names.py` binds names, `values.py` says what an expression is (a view, an offset, a user word),
  `rewrite.py` and `emit.py` write the text. Statements whose results nothing reads, and which need something the new
  interface does not have (title memory by address, placed list entries), are left out.
- An access in a form the script does not know is an error with file and line, and that shader is not written.
- A view has its own type (`LiView`), so the compiler refuses a view used as a number and the other way round.
- A function that gets a literal offset is written twice where it is also called with a computed one (`..._lit_<name>`).
- `compare.py` proves the conversion with today's include: same branches, stores, atomics, ray-query calls and values,
  block by block. Its header says what it treats as equal.
- `tests/run_module.py` runs a compiled fixture for one lane over records, tables and push data. `test_records.py` uses it for
  every kind of plan word, each null rule, both forms, K, and tables that do not fit.
