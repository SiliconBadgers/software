# Command records (issue 28, item E)

[`encode.py`](../engine/sbengine/codegen/encode.py) turns the symbolic
`TRANSFER` and `MATRIX` commands from [compiler-movement.md](compiler-movement.md)
into the binary records the hardware queues take. It decodes them back, and it
checks each record against the rules the receiving unit enforces. This is the
step between the compiler and an RTL simulation: the records can be loaded
into a queue as they are.

The result for the current planner is that it does not yet produce legal Matrix
commands; see [Tensor 18](#tensor-18). The encoder measures that gap against
the unit's own rules instead of a summary of them.

## Sources

The two record formats come from different specifications and do not yet share
one layout.

| Record | Source | Status |
| --- | --- | --- |
| `MATRIX` | Matrix unit specification v1.1, section 7.2 (rtl main, `docs/compute/bpu_matrix_unit_spec.md`), decoded by `rtl/compute/Matrix_Unit/bpu_sa_command_decoder.sv` | Implemented in RTL |
| `TRANSFER` | Memory unit specification, raw command record (rtl PR 32, `docs/memory/memory_unit_spec.md`) | Proposed, not merged |
| `VECTOR_RUN` | None yet | Not encoded |

The Matrix record is a fixed 512-bit layout: kind and version in word 0, 32-bit
Memory and Vector wait targets in words 1 and 2, then addresses, M/N/K, flags
and the output encoding. The Memory unit proposal packs its fields from bit 2
with `CounterWidth`-bit wait targets, as in the generic
[command format](https://github.com/SiliconBadgers/rtl/blob/main/docs/command-format.md).
So the wait targets sit at different places in the two kinds. `RecordFormat`
holds the widths the specifications leave open:

| Field | Default | Why |
| --- | --- | --- |
| `record_bits` | 512 | The Matrix record's width; the system's queue payload |
| `counter_width` | 16 | The merged Matrix system testbench; the Memory proposal defaults to 8 |
| `hbm_address_width` | 34 | Memory proposal, F2 |
| `sram_address_width` | 32 | Memory proposal and Matrix record |
| `transfer_length_width` | 32 | Memory proposal |

E's commands carry HBM offsets inside each operand's buffer.
`default_hbm_bases` places B, A and C back to back from HBM address 0, each
aligned to 4 KiB. Callers can pass their own bases.

## Checks

* **Layout.** The Matrix field table is written out twice: once in
  `encode.py` and once by hand in the test, from the specification table. The
  test compares the two. A hand-built record is compared byte for byte. The
  field positions also match the RTL decoder's `assign` statements: all 20
  fields, checked when this was written.
* **Round trips.** 3,000 random Matrix records and 1,000 random TRANSFER
  records for each of 8-, 16- and 32-bit counters decode to the same fields.
* **Rejection.** Every field one bit too wide, a negative value, an unknown
  field, each of the 176 reserved Matrix bits on its own, a wrong kind or
  version, a TRANSFER's unused bits, and record formats that cannot hold a
  transfer.
* **Matrix legality** (specification 7.2, "Illegal commands"). Each rule has a
  test:
  * 2: encoding above 4, fractional bits above 31, a transpose bit set.
  * 3: K = 0, or M or N = 0 or larger than the 8 x 8 array.
  * 4: an address in use that is not 512-byte aligned. That means A and B; C only
    with `write_output`; the scale tables only when block-scaled.
  * 5: INT4 or block scaling in a build without it.
  * 6: `clear_acc = 0` without kept sums, or with kept sums of another kind or
    shape.

  An illegal command is accepted and faults, so it keeps no sums. The commands
  chained after it then break rule 6 as well.
* **Memory legality.** A TRANSFER is illegal if it has zero length, falls
  outside the 8 MiB SRAM or the HBM, or is not whole 512-byte rows under the
  merged SRAM baseline.
* **Wraparound.** A wait target that is a multiple of `2^CounterWidth` wraps to
  0. Zero is the no-wait sentinel, so the wait would silently disappear
  (command format, "Counter wraparound"). The encoder reports it.

```sh
uv run --locked python -m unittest discover -s engine/tests -p test_encode.py -v
```

## Use

From `engine/`:

```sh
uv run --locked python -m sbengine.codegen.encode \
  ../results/2026-09-27_1839_windows-2/graphs/pp128-fa-on/prefill.json.gz \
  --phase prefill --tensor-id 18 --records-out ../build/compiler/records-18
```

It prints a JSON report: record counts, illegal records per queue, violations
by rule, the first violation of each rule and sample records in hex. With
`--records-out` it writes `memory.bin` and `matrix.bin` to a new directory,
each record little-endian at `record_bits / 8` bytes. The CLI refuses a
directory that exists. Options: `--tile`, `--counter-width` and
`--out-format`; written C uses `int32` by default. The command exits 1 if any
record is illegal.

## Tensor 18

`M=6144, N=128, K=2048`, default target. These are counts from the encoder on
the current planner; they show what the packing and addressing step has to fix.

| Tiles, counter | MATRIX records | Illegal MATRIX | Violations | TRANSFER |
| --- | --- | --- | --- | --- |
| 8/16/8, 16-bit | 1,572,864 | 1,572,864 (all) | rule 3: 1,572,864 (N = 16 > 8); rule 4: 2,929,920; rule 6: 1,566,720 (after illegal chain starts) | 770, C store wait wraps to 0 |
| 8/8/8, 16-bit | 3,145,728 | 3,142,656 | rule 4: 6,057,216 | 770, C store wait wraps to 0 |
| 8/8/8, 32-bit | 3,145,728 | 3,142,656 | rule 4: 6,057,216 | 770, legal |
| 8/8/512, 32-bit | 49,152 | 46,080 | rule 4: 57,600; rule 6: 34,560 | 770, legal |

* Only the first K tile of each output tile is legal with 8/8/8 tiles. At
  `k0 = 0`, A and B start on a row. Every later K tile points inside a row.
  Fixing this needs the target layout: A k-major, B packed so that each
  command's operands start on a 512-byte row.
* The C store waits for Matrix milestone 4,718,592 with 8/16/8 tiles and
  9,437,184 with 8/8/8 tiles. Both are exact multiples of 2^16, so with 16-bit
  counters the store would not wait at all. With 8-bit counters, the Memory
  proposal's default, many more targets would wrap. A scheduler has to avoid
  targets that wrap to 0. It can wait on another milestone or insert an
  ordering command.
* All TRANSFER records are legal under the Memory proposal and the SRAM
  baseline, apart from that wrap.
* Run time is about 27 s (8/16/8) and 50 s (8/8/8) for planning plus encoding.

## Limits

* The half-range rule is not checked: live dependencies must stay within
  `2^(CounterWidth - 1)` of the counter. That needs the queues' progress at
  issue time, not just the records.
* The TRANSFER layout follows an unmerged proposal. Its widths, and whether
  the Matrix and Memory records will share wait-target positions, are open.
* No VECTOR_RUN records, scale tables (`scaled = 0`), INT4 weights or
  requantization fields are produced.
* Legality is necessary, not sufficient. A legal record can still read the
  wrong bytes if the operand layout differs from the unit's (for example A
  row-major instead of k-major). The value checks of C (#33) and the Matrix
  unit's golden model cover that.
