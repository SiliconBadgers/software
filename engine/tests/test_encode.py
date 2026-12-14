"""Binary records for E's commands: layout, round trips, and the units' legality rules."""
import contextlib
import dataclasses
import io
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile
import unittest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from sbengine.codegen import lower_matmul
from sbengine.codegen.encode import (MATRIX_FIELDS, DecodeError, EncodeError, MatrixBuild,
                                     RecordFormat, decode_matrix, decode_transfer,
                                     encode_matrix, encode_movement, encode_transfer, main,
                                     matrix_violations, to_bytes, transfer_violations,
                                     wrap_target)
from sbengine.codegen.movement import MovementPlan
from sbengine.codegen.tile import TiledMatmul
from sbengine.graph import Graph

FIXTURE = ENGINE / "tests/fixtures/compiler-matmul.json"

# Field positions copied by hand from the table in rtl docs/compute/bpu_matrix_unit_spec.md
# (v1.1, section 7.2) and checked against rtl tb/compute/Matrix_Unit/bpu_matrix_record_tb_pkg.sv.
# They are written out again here so a mistake in MATRIX_FIELDS cannot hide itself.
SPEC_MATRIX = {
    "kind": (0, 2), "version": (8, 8), "memory_wait": (32, 32), "vector_wait": (64, 32),
    "a_address": (96, 32), "b_address": (128, 32), "c_address": (160, 32),
    "a_scale_address": (192, 32), "b_scale_address": (224, 32),
    "m": (256, 16), "n": (272, 16), "k": (288, 16),
    "transpose_a": (304, 1), "transpose_b": (305, 1), "clear_acc": (306, 1),
    "write_output": (307, 1), "int4": (308, 1), "scaled": (309, 1),
    "out_format": (32 * 9 + 22, 3), "out_frac": (32 * 9 + 25, 6),
    "requant_mul": (320, 32), "requant_shift": (352, 7),
}


def resized(plan, m, n, k):
    def ref(tensor, inner, outer):
        size = {"bf16": 2, "f32": 4}[tensor.dtype]
        span = inner * outer * size
        return dataclasses.replace(tensor, shape=(inner, outer, 1, 1),
                                   strides_bytes=(size, inner * size, span, span),
                                   span_bytes=span, logical_bytes=span, storage_span_bytes=span)
    return dataclasses.replace(plan, m=m, n=n, k=k, a=ref(plan.a, k, m), b=ref(plan.b, k, n),
                               c=ref(plan.c, m, n))


def legal_matrix(**changes):
    fields = {"a_address": 0, "b_address": 512, "c_address": 1024, "m": 8, "n": 8, "k": 64,
              "clear_acc": 1, "write_output": 1, "out_format": 1}
    fields.update(changes)
    return decode_matrix(encode_matrix(fields))


def random_matrix(rng):
    return {name: rng.getrandbits(width) for name, (_, width) in SPEC_MATRIX.items()
            if name not in ("kind", "version")}


class MatrixRecord(unittest.TestCase):
    def test_layout_matches_the_spec_table(self):
        self.assertEqual({n: (lsb, w) for n, lsb, w in MATRIX_FIELDS}, SPEC_MATRIX)
        used = 0
        for lsb, width in SPEC_MATRIX.values():
            mask = ((1 << width) - 1) << lsb
            self.assertFalse(used & mask, "fields overlap")
            used |= mask
        self.assertLess(used.bit_length(), 512)

    def test_known_record_bytes(self):
        # Built by hand from the spec: kind 1, version 1, waits 5/0, A 0x200, B 0x400,
        # C 0x600, M 8, N 8, K 64, clear_acc and write_output, INT32 output.
        words = [0] * 16
        words[0] = 1 | 1 << 8
        words[1] = 5
        words[3], words[4], words[5] = 0x200, 0x400, 0x600
        words[8] = 8 | 8 << 16
        words[9] = 64 | 1 << 18 | 1 << 19 | 1 << 22
        expected = b"".join(w.to_bytes(4, "little") for w in words)
        record = encode_matrix({"memory_wait": 5, "a_address": 0x200, "b_address": 0x400,
                                "c_address": 0x600, "m": 8, "n": 8, "k": 64, "clear_acc": 1,
                                "write_output": 1, "out_format": 1})
        self.assertEqual(to_bytes(record, 512), expected)

    def test_round_trip(self):
        rng = random.Random(28)
        for _ in range(3000):
            fields = random_matrix(rng)
            decoded = decode_matrix(encode_matrix(fields))
            self.assertEqual({k: v for k, v in decoded.items() if k not in ("kind", "version")},
                             fields)

    def test_oversized_fields_are_rejected(self):
        for name, (_, width) in SPEC_MATRIX.items():
            if name in ("kind", "version"):
                continue
            with self.subTest(name=name), self.assertRaises(EncodeError):
                encode_matrix({name: 1 << width})
        with self.assertRaises(EncodeError):
            encode_matrix({"m": -1})
        with self.assertRaises(EncodeError):
            encode_matrix({"stride": 4})

    def test_reserved_bits_kind_and_version_are_rejected(self):
        record = encode_matrix({"m": 8})
        used = 0
        for lsb, width in SPEC_MATRIX.values():
            used |= ((1 << width) - 1) << lsb
        reserved = [bit for bit in range(512) if not used >> bit & 1]
        self.assertEqual(len(reserved), 512 - sum(w for _, w in SPEC_MATRIX.values()))
        for bit in reserved:
            with self.assertRaises(DecodeError):
                decode_matrix(record | 1 << bit)
        with self.assertRaises(DecodeError):
            decode_matrix(record ^ 0b11)                       # kind 2
        with self.assertRaises(DecodeError):
            decode_matrix(record ^ (3 << 8))                   # version 2
        with self.assertRaises(DecodeError):
            decode_matrix(record | 1 << 512)                   # above bit 511


class MatrixLegality(unittest.TestCase):
    def rules(self, *stream, build=MatrixBuild()):
        return [(i, rule) for i, rule, _ in matrix_violations(stream, build)]

    def test_legal_chain(self):
        stream = [legal_matrix(write_output=0), legal_matrix(clear_acc=0, write_output=0),
                  legal_matrix(clear_acc=0), legal_matrix()]
        self.assertEqual(self.rules(*stream), [])

    def test_each_rule(self):
        cases = [
            (legal_matrix(out_format=5), 2), (legal_matrix(out_frac=32), 2),
            (legal_matrix(transpose_b=1), 2),
            (legal_matrix(k=0), 3), (legal_matrix(m=0), 3), (legal_matrix(n=16), 3),
            (legal_matrix(a_address=64), 4), (legal_matrix(c_address=8), 4),
            (legal_matrix(scaled=1, a_scale_address=4), 4),
        ]
        for record, rule in cases:
            with self.subTest(rule=rule, record=record):
                self.assertIn((0, rule), self.rules(record))
        # C is not in use without write_output, so its alignment does not matter.
        self.assertEqual(self.rules(legal_matrix(write_output=0, c_address=8)), [])
        self.assertEqual(self.rules(legal_matrix(int4=1), build=MatrixBuild(int4=False)),
                         [(0, 5)])
        self.assertEqual(self.rules(legal_matrix(scaled=1), build=MatrixBuild(scale=False)),
                         [(0, 5)])

    def test_kept_sums(self):
        self.assertEqual(self.rules(legal_matrix(clear_acc=0)), [(0, 6)])
        first = legal_matrix(write_output=0)
        self.assertEqual(self.rules(first, legal_matrix(clear_acc=0, n=4)), [(1, 6)])
        self.assertEqual(self.rules(first, legal_matrix(clear_acc=0, scaled=1)), [(1, 6)])
        # The sums are gone once a command writes them out.
        self.assertEqual(self.rules(legal_matrix(), legal_matrix(clear_acc=0)), [(1, 6)])


class TransferRecord(unittest.TestCase):
    def test_layout_follows_the_memory_unit_proposal(self):
        fmt = RecordFormat(counter_width=8, record_bits=512)
        lsbs = {name: lsb for name, lsb, _ in fmt.transfer_fields()}
        # H = 2 + 2 * CounterWidth = 18; used bits end at bit 116 with the defaults.
        self.assertEqual(lsbs, {"kind": 0, "matrix_wait": 2, "vector_wait": 10,
                                "direction": 18, "hbm_address": 19, "sram_address": 53,
                                "length_bytes": 85})
        self.assertEqual(fmt.transfer_bits(), 117)

    def test_round_trip_and_rejection(self):
        rng = random.Random(32)
        for cw in (8, 16, 32):
            fmt = RecordFormat(counter_width=cw)
            for _ in range(1000):
                fields = {name: rng.getrandbits(width)
                          for name, _, width in fmt.transfer_fields() if name != "kind"}
                decoded = decode_transfer(encode_transfer(fields, fmt), fmt)
                self.assertEqual({k: v for k, v in decoded.items() if k != "kind"}, fields)
            record = encode_transfer({"length_bytes": 512}, fmt)
            with self.assertRaises(DecodeError):
                decode_transfer(record | 1 << fmt.transfer_bits(), fmt)
            with self.assertRaises(DecodeError):
                decode_transfer(record | 1, fmt)
            with self.assertRaises(EncodeError):
                encode_transfer({"matrix_wait": 1 << cw}, fmt)

    def test_formats_that_cannot_hold_a_transfer_are_rejected(self):
        with self.assertRaises(EncodeError):
            RecordFormat(record_bits=500).validate()
        with self.assertRaises(EncodeError):
            RecordFormat(counter_width=1).validate()
        with self.assertRaises(EncodeError):
            RecordFormat(hbm_address_width=480).validate()

    def test_legality(self):
        def rules(**f):
            fields = {"sram_address": 0, "hbm_address": 0, "length_bytes": 512}
            fields.update(f)
            return {rule for _, rule, _ in transfer_violations([fields])}
        self.assertEqual(rules(), set())
        self.assertEqual(rules(length_bytes=0), {"length"})
        self.assertEqual(rules(length_bytes=100), {"rows"})
        self.assertEqual(rules(sram_address=8 * 1024 * 1024), {"range"})
        self.assertEqual(rules(hbm_address=2 ** 34 - 256), {"range"})

    def test_wrap(self):
        self.assertEqual(wrap_target(0, 16), 0)
        self.assertEqual(wrap_target(65537, 16), 1)
        self.assertIsNone(wrap_target(65536, 16))


class EncodePlans(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = lower_matmul(Graph(str(FIXTURE), "prefill"), 30)

    def encoded(self, plan, tiles, **kwargs):
        return encode_movement(MovementPlan(TiledMatmul(plan, *tiles)), **kwargs)

    def test_records_decode_to_the_commands(self):
        movement = MovementPlan(TiledMatmul(self.plan, 2, 2, 2))
        out = encode_movement(movement, hbm_bases={"a": 4096, "b": 0, "c": 8192})
        self.assertEqual(len(out.memory), len(movement.transfers))
        for x, record in zip(movement.transfers, out.memory):
            f = decode_transfer(record)
            self.assertEqual((f["direction"], f["sram_address"], f["length_bytes"],
                              f["matrix_wait"]),
                             (int(x.direction == "sram_to_hbm"), x.sram_address,
                              x.length_bytes, x.wait_matrix))
            self.assertEqual(f["hbm_address"],
                             {"a": 4096, "b": 0, "c": 8192}[x.operand] + x.hbm_offset)
        for c, record in zip(movement.matrix_commands(), out.matrix):
            f = decode_matrix(record)
            self.assertEqual((f["a_address"], f["b_address"], f["m"], f["n"], f["k"],
                              f["clear_acc"], f["write_output"], f["memory_wait"]),
                             (c.a_base, c.b_base, c.m, c.n, c.k, c.clear_acc,
                              c.write_output, c.wait_memory))
            self.assertEqual(f["out_format"], 1 if c.write_output else 0)

    def test_current_plans_break_matrix_rules_3_and_4(self):
        # E's records still point inside SRAM rows, and an 8 x 16 tile is wider than the
        # 8 x 8 array: exactly the Matrix interface gaps the planner reports.
        out = self.encoded(resized(self.plan, 8, 128, 8), (8, 16, 8))
        rules = {(v["queue"], v["rule"]) for v in out.violations}
        self.assertEqual(rules, {("matrix", 3), ("matrix", 4)})
        out = self.encoded(resized(self.plan, 8, 128, 512), (8, 8, 512))
        self.assertEqual({(v["queue"], v["rule"]) for v in out.violations}, {("matrix", 4)})

    def test_a_target_that_wraps_to_zero_is_caught(self):
        # 2 x 1 x 1 with 1 x 1 x 1 tiles: Matrix command 0 waits for its A panel load,
        # Memory command 1, so for Memory 2*1+2 = 4. With 2-bit counters 4 wraps to 0,
        # which would silently drop the wait.
        out = self.encoded(resized(self.plan, 2, 1, 1), (1, 1, 1),
                           fmt=RecordFormat(counter_width=2))
        wraps = [v for v in out.violations if v["rule"] == "wrap"]
        self.assertEqual([(v["queue"], v["index"]) for v in wraps], [("matrix", 0)])
        self.assertIn("no-wait sentinel", wraps[0]["detail"])
        self.assertEqual(decode_matrix(out.matrix[0])["memory_wait"], 0)
        clean = self.encoded(resized(self.plan, 2, 1, 1), (1, 1, 1),
                             fmt=RecordFormat(counter_width=8))
        self.assertFalse([v for v in clean.violations if v["rule"] == "wrap"])


class EncodeCli(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.capture = Path(self.dir.name) / "capture.json"
        shutil.copyfile(FIXTURE, self.capture)

    def run_main(self, *extra):
        args = [str(self.capture), "--phase", "prefill", "--tensor-id", "30", *extra]
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                code = main(args)
            except SystemExit as exit_:
                code = exit_.code
        return code, out.getvalue()

    def test_report_and_records(self):
        target = Path(self.dir.name) / "records"
        code, text = self.run_main("--tile", "2,2,2", "--records-out", str(target))
        report = json.loads(text)
        self.assertEqual(code, 1)                      # rule 4: bases inside SRAM rows
        self.assertFalse(report["legal"])
        self.assertIn("matrix:4", report["violations_by_rule"])
        self.assertEqual((target / "matrix.bin").stat().st_size,
                         64 * report["records"]["matrix"])
        self.assertEqual((target / "memory.bin").stat().st_size,
                         64 * report["records"]["memory"])
        code, _ = self.run_main("--tile", "2,2,2", "--records-out", str(target))
        self.assertEqual(code, 2)                      # refuses an existing directory


if __name__ == "__main__":
    unittest.main()
