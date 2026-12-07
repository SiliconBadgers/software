"""Binary command records for E's TRANSFER and MATRIX commands (issue 28).

Turns the symbolic commands from `movement.py` into the little-endian records
the hardware queues take, decodes them back, and checks each record against the
rules the receiving unit enforces. The two record formats come from different
specifications and do not yet share one layout:

* MATRIX follows the version-1 record of the Matrix unit specification
  (rtl main, docs/compute/bpu_matrix_unit_spec.md, version 1.1, section 7.2),
  implemented by rtl/compute/Matrix_Unit/bpu_sa_command_decoder.sv. It is a
  fixed 512-bit record with 32-bit wait-target words.
* TRANSFER follows the raw command record of the Memory unit specification
  proposed in rtl PR 32 (docs/memory/memory_unit_spec.md, not merged). Its
  fields are packed from bit 2 with `CounterWidth`-bit wait targets; the widths
  are `RecordFormat` fields because the specification leaves them open.

The legality rules are the Matrix unit's "Illegal commands" list (section 7.2)
and the Memory unit's record validation, plus the counter rule that a wait
target which wraps to zero silently becomes "no wait" (command format,
"Counter wraparound"). An illegal record is reported, never silently encoded.
"""
import argparse
from dataclasses import dataclass, field
import json
import os
import sys

SCHEMA = "siliconbadgers.compiler-records.v0"

KIND_TRANSFER, KIND_MATRIX = 0, 1

# --------------------------------------------------------------------------
# Field layouts
# --------------------------------------------------------------------------

# Matrix version-1 record: (name, least significant bit, width). Word w is
# bits 32w+31 : 32w. Every bit not listed is reserved and must be zero.
MATRIX_FIELDS = (
    ("kind", 0, 2), ("version", 8, 8),
    ("memory_wait", 32, 32), ("vector_wait", 64, 32),
    ("a_address", 96, 32), ("b_address", 128, 32), ("c_address", 160, 32),
    ("a_scale_address", 192, 32), ("b_scale_address", 224, 32),
    ("m", 256, 16), ("n", 272, 16), ("k", 288, 16),
    ("transpose_a", 304, 1), ("transpose_b", 305, 1),
    ("clear_acc", 306, 1), ("write_output", 307, 1),
    ("int4", 308, 1), ("scaled", 309, 1),
    ("out_format", 310, 3), ("out_frac", 313, 6),
    ("requant_mul", 320, 32), ("requant_shift", 352, 7),
)
MATRIX_RECORD_BITS = 512
MATRIX_VERSION = 1
OUT_FORMATS = {"legacy": 0, "int32": 1, "fp32": 2, "fp16": 3, "int8": 4}


@dataclass(frozen=True)
class RecordFormat:
    """Widths shared by hardware and software; one value per configuration.

    Defaults: a 512-bit system record (the Matrix record's width), the 16-bit
    counters of the merged Matrix system testbench, and the Memory unit
    proposal's address and length widths."""
    record_bits: int = 512
    counter_width: int = 16
    hbm_address_width: int = 34
    sram_address_width: int = 32
    transfer_length_width: int = 32

    def validate(self):
        for name in self.__dataclass_fields__:
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise EncodeError(f"{name} must be a positive integer")
        if self.counter_width < 2 or self.counter_width > 32:
            raise EncodeError("counter_width must be 2 to 32 (Matrix wait words are 32 bits)")
        if self.record_bits % 32 or self.record_bits < MATRIX_RECORD_BITS:
            raise EncodeError("record_bits must be whole 32-bit words and hold the 512-bit "
                              "Matrix record")
        if self.transfer_bits() > self.record_bits:
            raise EncodeError(f"a TRANSFER needs {self.transfer_bits()} bits but the record "
                              f"has {self.record_bits}")

    def transfer_fields(self):
        cw, a, s = self.counter_width, self.hbm_address_width, self.sram_address_width
        h = 2 + 2 * cw
        return (("kind", 0, 2), ("matrix_wait", 2, cw), ("vector_wait", 2 + cw, cw),
                ("direction", h, 1), ("hbm_address", h + 1, a),
                ("sram_address", h + 1 + a, s),
                ("length_bytes", h + 1 + a + s, self.transfer_length_width))

    def transfer_bits(self):
        name, lsb, width = self.transfer_fields()[-1]
        return lsb + width


@dataclass(frozen=True)
class MatrixBuild:
    """The Matrix unit build the records target (spec section 3, system values)."""
    rows: int = 8
    cols: int = 8
    row_bytes: int = 512            # DataW / 8
    int4: bool = True
    scale: bool = True


@dataclass(frozen=True)
class MemoryBuild:
    """The Memory unit and SRAM limits a TRANSFER is checked against."""
    sram_bytes: int = 8 * 1024 * 1024
    hbm_bytes: int = 2 ** 34
    row_bytes: int = 512
    full_rows_only: bool = True     # the merged SRAM arbiter baseline


class EncodeError(ValueError):
    """A field does not fit its record, or the format itself is invalid."""


class DecodeError(ValueError):
    """A record has the wrong kind or version or a reserved bit set."""


# --------------------------------------------------------------------------
# Packing
# --------------------------------------------------------------------------

def _pack(fields, layout, kind):
    known = {name for name, _, _ in layout}
    extra = set(fields) - known
    if extra:
        raise EncodeError(f"unknown {kind} fields: {sorted(extra)}")
    record = 0
    for name, lsb, width in layout:
        value = int(fields.get(name, 0))
        if type(fields.get(name, 0)) not in (int, bool) or not 0 <= value < 1 << width:
            raise EncodeError(f"{kind} field {name}={fields.get(name)!r} does not fit "
                              f"{width} bits")
        record |= value << lsb
    return record


def _unpack(record, layout, record_bits):
    if record < 0 or record >> record_bits:
        raise DecodeError(f"record does not fit {record_bits} bits")
    used = 0
    fields = {}
    for name, lsb, width in layout:
        mask = (1 << width) - 1
        fields[name] = (record >> lsb) & mask
        used |= mask << lsb
    return fields, record & ~used


def encode_matrix(fields):
    """Fields (names as in MATRIX_FIELDS) -> 512-bit record. Kind and version are set."""
    fields = dict(fields, kind=KIND_MATRIX, version=fields.get("version", MATRIX_VERSION))
    return _pack(fields, MATRIX_FIELDS, "MATRIX")


def decode_matrix(record, record_bits=MATRIX_RECORD_BITS):
    """Record -> fields. Raises DecodeError for another kind or version or a reserved bit."""
    fields, reserved = _unpack(record, MATRIX_FIELDS, record_bits)
    if fields["kind"] != KIND_MATRIX or fields["version"] != MATRIX_VERSION:
        raise DecodeError(f"not a version-1 MATRIX record (kind {fields['kind']}, "
                          f"version {fields['version']})")
    if reserved:
        raise DecodeError(f"reserved bits set: {reserved:#x}")
    return fields


def encode_transfer(fields, fmt=RecordFormat()):
    fields = dict(fields, kind=KIND_TRANSFER)
    return _pack(fields, fmt.transfer_fields(), "TRANSFER")


def decode_transfer(record, fmt=RecordFormat()):
    fields, unused = _unpack(record, fmt.transfer_fields(), fmt.record_bits)
    if fields["kind"] != KIND_TRANSFER:
        raise DecodeError(f"not a TRANSFER record (kind {fields['kind']})")
    if unused:
        raise DecodeError(f"unused bits set: {unused:#x}")
    return fields


def to_bytes(record, record_bits):
    """Little-endian bytes, as stored in the queues."""
    return record.to_bytes(record_bits // 8, "little")


# --------------------------------------------------------------------------
# Legality
# --------------------------------------------------------------------------

def matrix_violations(stream, build=MatrixBuild()):
    """Matrix spec 7.2 illegal-command rules 2 to 6 over decoded records in queue order.

    Yields (index, rule, detail). Rule 1 (bits above 511) cannot occur in a
    512-bit record. Rule 6 tracks the sums kept between chained commands; an
    illegal command leaves them as they were."""
    kept = None                                 # (scaled, m, n) of the kept sums
    for i, f in enumerate(stream):
        problems = []
        if f["out_format"] > OUT_FORMATS["int8"]:
            problems.append((2, f"output encoding {f['out_format']} is above 4"))
        if f["out_frac"] > 31:
            problems.append((2, f"{f['out_frac']} fractional bits is above 31"))
        if f["transpose_a"] or f["transpose_b"]:
            problems.append((2, "a transpose bit is set"))
        if f["k"] == 0:
            problems.append((3, "K is 0"))
        if not 1 <= f["m"] <= build.rows or not 1 <= f["n"] <= build.cols:
            problems.append((3, f"M x N = {f['m']} x {f['n']} is outside the "
                                f"{build.rows} x {build.cols} array"))
        in_use = ["a_address", "b_address"] + (["c_address"] if f["write_output"] else []) + (
            ["a_scale_address", "b_scale_address"] if f["scaled"] else [])
        for name in in_use:
            if f[name] % build.row_bytes:
                problems.append((4, f"{name} {f[name]} is not a multiple of "
                                    f"{build.row_bytes}"))
        if f["int4"] and not build.int4:
            problems.append((5, "INT4 weights in a build without Int4"))
        if f["scaled"] and not build.scale:
            problems.append((5, "block scaling in a build without Scale"))
        if not f["clear_acc"]:
            if kept is None:
                problems.append((6, "clear_acc is 0 but no sums are kept"))
            elif kept != (f["scaled"], f["m"], f["n"]):
                problems.append((6, f"kept sums are {kept}, this command is "
                                    f"{(f['scaled'], f['m'], f['n'])}"))
        for rule, detail in problems:
            yield i, rule, detail
        if not problems:
            kept = None if f["write_output"] else (f["scaled"], f["m"], f["n"])


def transfer_violations(stream, build=MemoryBuild()):
    """Memory unit record validation and the SRAM baseline over decoded TRANSFERs."""
    for i, f in enumerate(stream):
        length, sram, hbm = f["length_bytes"], f["sram_address"], f["hbm_address"]
        if length == 0:
            yield i, "length", "zero-length transfer"
        if sram + length > build.sram_bytes:
            yield i, "range", f"SRAM [{sram}, {sram + length}) is outside {build.sram_bytes} B"
        if hbm + length > build.hbm_bytes:
            yield i, "range", f"HBM [{hbm}, {hbm + length}) is outside {build.hbm_bytes} B"
        if build.full_rows_only and (sram % build.row_bytes or length % build.row_bytes):
            yield i, "rows", (f"SRAM address {sram} or length {length} is not whole "
                              f"{build.row_bytes} B rows")


def wrap_target(target, counter_width):
    """A wait target modulo 2^CounterWidth, or None if it wraps to the no-wait sentinel."""
    wrapped = target % (1 << counter_width)
    return None if target and not wrapped else wrapped


# --------------------------------------------------------------------------
# E's commands -> records
# --------------------------------------------------------------------------

def default_hbm_bases(movement, align=4096):
    """Place B, A and C back to back from HBM address 0, each aligned to `align` bytes."""
    bases, address = {}, 0
    for operand in ("b", "a", "c"):
        bases[operand] = address
        address += -(-movement.hbm_bytes[operand] // align) * align
    return bases


@dataclass
class Encoded:
    memory: list = field(default_factory=list)      # TRANSFER records, queue order
    matrix: list = field(default_factory=list)      # MATRIX records, queue order
    violations: list = field(default_factory=list)  # dicts: queue, index, rule, detail


def encode_movement(movement, fmt=RecordFormat(), hbm_bases=None,
                    out_format="int32", matrix_build=MatrixBuild(),
                    memory_build=MemoryBuild()):
    """Encode every command of a MovementPlan and check each record as its unit would."""
    fmt.validate()
    if out_format not in OUT_FORMATS:
        raise EncodeError(f"output encoding must be one of {sorted(OUT_FORMATS)}")
    bases = hbm_bases if hbm_bases is not None else default_hbm_bases(movement)
    out = Encoded()

    def target(queue, index, name, value):
        wrapped = wrap_target(value, fmt.counter_width)
        if wrapped is None:
            out.violations.append({
                "queue": queue, "index": index, "rule": "wrap",
                "detail": f"{name} {value} wraps to 0, the no-wait sentinel, with "
                          f"{fmt.counter_width}-bit counters"})
            return 0
        return wrapped

    decoded = []
    for x in movement.transfers:
        fields = {"matrix_wait": target("memory", x.index, "matrix wait", x.wait_matrix),
                  "vector_wait": target("memory", x.index, "vector wait", x.wait_vector),
                  "direction": 0 if x.direction == "hbm_to_sram" else 1,
                  "hbm_address": bases[x.operand] + x.hbm_offset,
                  "sram_address": x.sram_address, "length_bytes": x.length_bytes}
        record = encode_transfer(fields, fmt)
        out.memory.append(record)
        decoded.append(decode_transfer(record, fmt))
    for i, rule, detail in transfer_violations(decoded, memory_build):
        out.violations.append({"queue": "memory", "index": i, "rule": rule, "detail": detail})

    def matrix_stream():
        for c in movement.matrix_commands():
            fields = {"memory_wait": target("matrix", c.index, "memory wait", c.wait_memory),
                      "vector_wait": target("matrix", c.index, "vector wait", c.wait_vector),
                      "a_address": c.a_base, "b_address": c.b_base,
                      "c_address": c.c_base if c.write_output else 0,
                      "m": c.m, "n": c.n, "k": c.k,
                      "transpose_a": int(c.transpose_a), "transpose_b": int(c.transpose_b),
                      "clear_acc": int(c.clear_acc), "write_output": int(c.write_output),
                      "out_format": OUT_FORMATS[out_format] if c.write_output else 0}
            record = encode_matrix(fields)
            out.matrix.append(record)
            yield decode_matrix(record)
    for i, rule, detail in matrix_violations(matrix_stream(), matrix_build):
        out.violations.append({"queue": "matrix", "index": i, "rule": rule, "detail": detail})
    return out


def summarize(encoded, fmt, bases, sample=3):
    by_rule = {}
    examples = {}
    for v in encoded.violations:
        key = f"{v['queue']}:{v['rule']}"
        by_rule[key] = by_rule.get(key, 0) + 1
        examples.setdefault(key, v)
    illegal = {q: len({v["index"] for v in encoded.violations if v["queue"] == q})
               for q in ("memory", "matrix")}
    return {
        "schema": SCHEMA,
        "format": {name: getattr(fmt, name) for name in fmt.__dataclass_fields__},
        "hbm_bases": bases,
        "records": {"memory": len(encoded.memory), "matrix": len(encoded.matrix)},
        "record_bytes": {"memory": fmt.record_bits // 8, "matrix": fmt.record_bits // 8},
        "illegal_records": illegal,
        "violations_by_rule": dict(sorted(by_rule.items())),
        "first_violation_by_rule": examples,
        "legal": not encoded.violations,
        "sources": {
            "matrix": "rtl main docs/compute/bpu_matrix_unit_spec.md v1.1, section 7.2",
            "transfer": "rtl PR 32 docs/memory/memory_unit_spec.md (proposed, not merged)",
        },
        "sample_records_hex": {
            "memory": [to_bytes(r, fmt.record_bits).hex() for r in encoded.memory[:sample]],
            "matrix": [to_bytes(r, fmt.record_bits).hex() for r in encoded.matrix[:sample]],
        },
    }


def main(argv=None):
    from .movement import TargetMemory, MovementPlan      # noqa: E402 (CLI only)
    from .tile import TiledMatmul
    from .lower import lower_matmul
    parser = argparse.ArgumentParser(prog="encode.py", description=__doc__.split("\n")[0])
    parser.add_argument("capture")
    parser.add_argument("--phase", required=True, choices=["prefill", "decode"])
    parser.add_argument("--tensor-id", type=int, required=True)
    parser.add_argument("--tile", default="8,16,8", help="maximum tile_m,tile_n,tile_k")
    parser.add_argument("--counter-width", type=int, default=RecordFormat.counter_width)
    parser.add_argument("--out-format", default="int32", choices=sorted(OUT_FORMATS))
    parser.add_argument("--records-out", help="new directory for memory.bin and matrix.bin")
    args = parser.parse_args(argv)
    if args.records_out and os.path.lexists(args.records_out):
        parser.error(f"--records-out {args.records_out} already exists; choose a new path")
    tm, tn, tk = (int(v) for v in args.tile.split(","))
    from cdfg import Graph
    plan = lower_matmul(Graph(args.capture, args.phase), args.tensor_id)
    movement = MovementPlan(TiledMatmul(plan, tm, tn, tk), TargetMemory())
    fmt = RecordFormat(counter_width=args.counter_width)
    bases = default_hbm_bases(movement)
    encoded = encode_movement(movement, fmt, bases, args.out_format)
    if args.records_out:
        os.makedirs(args.records_out)
        for name, records in (("memory", encoded.memory), ("matrix", encoded.matrix)):
            with open(os.path.join(args.records_out, f"{name}.bin"), "xb") as handle:
                for record in records:
                    handle.write(to_bytes(record, fmt.record_bits))
    report = summarize(encoded, fmt, bases)
    report["tiles"] = {"tile_m": tm, "tile_n": tn, "tile_k": tk}
    json.dump(report, sys.stdout, indent=2)
    print()
    return 0 if report["legal"] else 1


if __name__ == "__main__":
    sys.exit(main())
