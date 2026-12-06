# Data movement and ordering (issue 28, item E)

First piece of [issue 28](https://github.com/SiliconBadgers/software/issues/28)
work item E, built on the [compiler foundation](compiler.md). For one tiled
matmul it assigns SRAM buffers, emits the command format's `TRANSFER` and
`MATRIX` records with queue-progress wait targets, and checks the result with
an independent ordering checker. The output is a symbolic plan: nothing is
encoded, addressed in HBM or executed.

The records are not yet the proposed output-stationary Matrix interface; see
[Matrix interface gaps](#matrix-interface-gaps). Every report and every
`--commands-out` file states this.

## Use

From `engine/`:

```sh
uv run --locked python -m sbengine.codegen.movement \
  ../results/2026-09-27_1839_windows-2/graphs/pp128-fa-on/prefill.json.gz \
  --phase prefill --tensor-id 18 > ../build/compiler/movement-18.json
```

Options: `--tile M,N,K` (maximum tile sizes for D's `TiledMatmul`, default `8,16,8`), `--sram-bytes`,
`--reuse-after {complete,inputs_released}` and `--commands-out PATH` for every
command as JSON lines. `--commands-out` only creates a new file: it refuses a
path that already exists or that resolves to the input capture.

The report holds the buffers, counts, bytes moved, a
SHA-256 digest of the command stream, the first commands, the assumptions used
and the checker result. The command exits 1 if the checker finds a violation.

## How the plan is built

| Operand | Placement | Transfers |
| --- | --- | --- |
| B (activations, K x N) | Resident for the whole matmul | One load before any `MATRIX` |
| C (output, M x N) | Resident; `MATRIX` writes tiles into it | One store after the last writer's 3j+3 |
| A (weights, M x K) | Streamed in panels of `tile_m` rows, two slots | One load per panel; panel p reuses the slot of panel p - 2 |

Each `MATRIX` waits for its A panel's load to complete (Memory 2j+2). Because
milestones publish in order, that also covers the earlier B load. A panel load
that reuses a slot waits for the last `MATRIX` reading the previous occupant to
reach its release milestone. The release milestone is configurable:

| `reuse_after` | Waits for | Status |
| --- | --- | --- |
| `inputs_released` (default) | 3j+1 | All of the command's Matrix SRAM reads have finished (Zeb, 2026-10-29) |
| `complete` | 3j+3 | Conservative option; also waits for accumulation and output writes |

The output store waits for the last writer's 3j+3, which waits until the
output writes are committed to SRAM (Zeb, 2026-10-29). The Matrix unit's raw
done signal can fire earlier (Abhi), so the plan never waits on it.

Tiles come from D's `TiledMatmul` ([`tile.py`](../engine/sbengine/codegen/tile.py),
#32): the plan, maximum tile sizes and an iterator in run order with k
innermost. `MovementPlan` accepts only a `TiledMatmul` and calls its
`validate()` first, so bad tile limits fail before planning. The planner
requires A panels (m blocks) to be visited in order, each once.

## Checks

`movement_check.py` reads only the commands, the tiles they claim to implement
and the target facts. It does not reuse the planner's bookkeeping. It checks
whole-row transfers inside SRAM and the declared HBM buffers; that every
`MATRIX` input comes from a completed load that brought the right HBM bytes
to the addresses read; that no later load overwrites an input before the
reader's release milestone; that the store waits for every overlapping write;
that only C is stored back, every row of every written C tile reaches its own
bytes in C's HBM buffer, and the stored rows cover the whole C tensor exactly
once; that every store, including any extra one, copies only SRAM bytes that
hold the C bytes it writes, and no two stores write the same C bytes; that no
write lands in a load destination; and that the two queues cannot block each
other.

`engine/tests/test_movement.py` runs valid plans for whole and edge tiles under
both release policies, and thirteen deliberately broken plans: a stale input, a
read before its load, an early reuse, a partial-row transfer, an early store, a
wait cycle, an SRAM overflow, an output written into a load destination, a C
store cut short (8 x 128 x 8: 512 of 4,096 B), a C store sent to A's HBM
buffer, a C store at the wrong HBM offset, an extra store that copies B over
C's HBM bytes after the correct one, and a duplicate C store. Each must fail with the matching
violation. Three CLI tests check that `--commands-out` writes a new file and
leaves an existing file and the input capture unchanged.
A plan built for `inputs_released` must fail when checked under `complete`.
A tiler test checks that bad tile limits and anything other than a
`TiledMatmul` are rejected.

```sh
uv run --locked python -m unittest discover -s engine/tests -p test_movement.py -v
```

## Projection result (tensor 18)

`M=6144, N=128, K=2048`, tile limits 8/16/8, default target:

| Item | Value |
| --- | --- |
| `MATRIX` commands | 1,572,864 |
| `TRANSFER` commands | 770 (1 B load, 768 A panel loads, 1 C store) |
| SRAM used | 3,440,640 B (B 256 KiB, C 3 MiB, two 16 KiB A slots) |
| HBM to SRAM | 12,845,056 B (each weight byte once, B once) |
| SRAM to HBM | 3,145,728 B (4-byte C) |
| Checker | passed, 0 violations |
| Run time | about 23 s for planning plus checking |

Two observations for B and D. With 8/16/8 tiles, each `MATRIX` does 1,024
multiply-accumulates, so this one projection needs about 1.6 million commands.
Wait targets reach about 4.7 million on the Matrix counter; `CounterWidth` must
keep live dependencies within half its range, which holds here because each
wait is at most one A panel ahead.

## Matrix interface gaps

Abhi's review (2026-10-29) compared these records with the proposed
output-stationary Matrix unit. The symbolic planner stays a first pass until a
target-specific packing and addressing step closes these gaps:

| Item | Proposed Matrix unit | This planner |
| --- | --- | --- |
| Operand roles | A = activations, B = weights | A = weights, B = activations (the plan's MUL_MAT roles) |
| Layout | A k-major, B row-major | Every operand row-major in its logical shape |
| Base alignment | A, B and C bases 512-byte aligned | Buffers and transfers row-aligned; MATRIX bases point inside rows |
| Output tile | 8 x 8 by default | D's 8/16/8 placeholder limits |

Command and byte counts therefore describe this symbolic schedule, not the
command stream the proposed unit would receive.

## Assumptions and limits

* Target formats are INT8 for A and B. C is 4 bytes per element because the
  proposed Matrix unit writes INT32 without block scaling or FP32 with it
  (Zeb, via Abhi); `c_bytes=1` is kept only as a future option that would need
  a requantization step the unit does not provide. The captured `q5_K`
  weights and `f32` activations are provenance only. The host is assumed to
  prepare HBM target buffers in these formats, row-major in the logical matmul
  shape, padded to whole SRAM rows.
* Only the unscaled mode is modeled. The block-scaled FP32 path also reads
  sA/sB scale tables; their SRAM buffers and HBM transfers are not included,
  so that path's traffic would be understated. `block_scaling=True` is
  rejected until the scale-table format (block size, scale bytes, layout) is
  specified.
* 512 B rows and full-row transfers follow the B update (2026-10-28). The
  8 MiB SRAM budget is not confirmed; `--sram-bytes` changes it.
* Only the row-major layout is implemented. Block-quantized target formats
  would need `tile_k` aligned to the format's block size.
* B and C must fit in SRAM. Streaming them, early first-row consumption,
  Vector work, multiple matmuls and counter wraparound are not implemented.
