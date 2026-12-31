# frame_order.py: how much of a frame's order is needed

Reads what `VSV_FRAME_ORDER` recorded and answers four questions. Python 3.10+, standard library only.

```sh
VSV_FRAME_ORDER=4 linux/run.sh --scene SCENE     # SCENE needs `record start`, then `wait 20` or more before `exit`
python3 tools/frame-order/frame_order.py DATA/dumps/dump-f*/frame-order.jsonl --json numbers.json
python3 -m unittest discover tools/frame-order
```

| Part of the report | Answers |
| --- | --- |
| 1. Order | levels, longest chain, ms a level, barriers left, compute that could run beside the g-buffer draws |
| 2. Unknown reach | shaders that pick memory by an index or address of their own; which of them make the longest chain longer |
| 3. Who empties the card | places where all work ends before more begins: asked for by the title or by us alone, and which of ours nothing needs |
| 4. Same as a frame ago | ms in passes whose inputs did not change |

## How it decides

- **Two answers.** "A wall": a step of unknown reach may touch every buffer or image (as the shader's own record says), so it
  waits for all writes of that kind and later writes wait for it. "Only what was seen": unknown reach counts as nothing. The
  truth lies between.
- **A step waits for another** when they share memory, one of them writes, and a barrier command or the end of a submission
  stood between them. With no barrier between, the title already lets them run together.
- **Memory is the title's.** Two textures over the same bytes meet. Two views of one texture meet only where they show the same
  mips, slices and planes.
- **Draws into the same targets with no barrier between are one step.** The card keeps their order itself.
- **A barrier of ours is needless** when nothing ahead of it, back to the last one that stays, meets anything behind it. That
  is judged with every step left where it is.
- **Card time** of commands that share one timestamp is split evenly.

## What it cannot see

- What the title's threads read or write between submissions, and which submissions wait for the CPU.
- What a shader picked by a free index. Launch sizes of indirect work.
- The present's own list, work on the copy queue, and set 0 uploads: their barriers are only counted.
- A texture the CPU changed without a copy step counts as unchanged in part 4. So does a large buffer whose bytes were not read.
- Times are today's. A chain of slow shaders gets shorter when they do.
