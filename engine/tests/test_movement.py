"""Data-movement plans pass the independent checker, and broken plans do not."""
import contextlib
import dataclasses
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))

from sbengine.codegen import lower_matmul
from sbengine.codegen.movement import MovementError, MovementPlan, TargetMemory, main, memory_done
from sbengine.codegen.movement_check import check
from sbengine.codegen.tile import TiledMatmul
from sbengine.graph import Graph

FIXTURE = ENGINE / "tests/fixtures/compiler-matmul.json"


def resized(plan, m, n, k):
    """The fixture matmul with new M/N/K and consistent captured tensor records."""
    def ref(tensor, inner, outer):
        size = {"bf16": 2, "f32": 4}[tensor.dtype]
        span = inner * outer * size
        return dataclasses.replace(tensor, shape=(inner, outer, 1, 1),
                                   strides_bytes=(size, inner * size, span, span),
                                   span_bytes=span, logical_bytes=span, storage_span_bytes=span)
    return dataclasses.replace(plan, m=m, n=n, k=k, a=ref(plan.a, k, m), b=ref(plan.b, k, n),
                               c=ref(plan.c, m, n))


def mutate(movement, transfers=None, matrix=None):
    """Apply a deliberate defect to a valid plan's commands."""
    if transfers:
        movement.transfers = transfers(list(movement.transfers))
    if matrix:
        original = movement.matrix_commands
        movement.matrix_commands = lambda: (matrix(c) for c in original())
    return movement


class MovementPlans(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = lower_matmul(Graph(str(FIXTURE), "prefill"), 30)  # 5 x 7 times 7 x 3

    def movement(self, tiles=(2, 2, 2), **target):
        return MovementPlan(TiledMatmul(self.plan, *tiles), TargetMemory(**target))

    def kinds(self, movement):
        result = check(movement)
        self.assertFalse(result["passed"])
        return {v["kind"] for v in result["violations"]}

    def test_valid_plans_pass_for_edge_and_whole_tiles(self):
        for tiles in [(2, 2, 2), (2, 2, 4), (1, 1, 1), (5, 3, 7), (4, 3, 3)]:
            for reuse in ("complete", "inputs_released"):
                result = check(self.movement(tiles, reuse_after=reuse))
                self.assertTrue(result["passed"], (tiles, reuse, result["violations"]))
                self.assertEqual(result["observed"]["matrix"],
                                 len(list(TiledMatmul(self.plan, *tiles).tiles())))

    def test_layout_rows_and_waits(self):
        movement = self.movement()
        self.assertEqual([x.operand for x in movement.transfers], ["b", "a", "a", "a", "c"])
        for x in movement.transfers:
            self.assertEqual(x.sram_address % 512, 0)
            self.assertEqual(x.length_bytes % 512, 0)
        # The third A panel reuses slot 0 once panel 0's last reader (matrix 7) has
        # finished its SRAM reads (3j+1).
        self.assertEqual(movement.transfers[3].wait_matrix, 3 * 7 + 1)
        conservative = self.movement(reuse_after="complete")
        self.assertEqual(conservative.transfers[3].wait_matrix, 3 * 7 + 3)
        self.assertEqual(movement.transfers[4].wait_matrix, 3 * (movement.matrix_count - 1) + 3)

    def test_default_output_is_four_bytes_and_gaps_are_reported(self):
        movement = self.movement()
        self.assertEqual(movement.target.c_bytes, 4)
        self.assertEqual(movement.tensor_bytes["c"], 5 * 3 * 4)
        self.assertFalse(movement.target.block_scaling)
        self.assertTrue(any("scale tables" in a for a in movement.target.assumptions()))
        summary = movement.summary(check(movement))
        self.assertFalse(summary["matrix_interface"]["matches_proposed_unit"])
        self.assertEqual(len(summary["matrix_interface"]["gaps"]), 4)
        self.assertTrue(check(self.movement(c_bytes=1))["passed"])

    def test_same_input_gives_same_commands(self):
        self.assertEqual(self.movement().digest(), self.movement().digest())
        self.assertNotEqual(self.movement().digest(), self.movement((2, 2, 4)).digest())

    def test_stale_input_is_caught(self):
        # Panel 2's tiles wait only for panel 1's load, so slot 0 still holds panel 0.
        movement = mutate(self.movement(), matrix=lambda c: c._replace(
            wait_memory=memory_done(2)) if c.wait_memory == memory_done(3) else c)
        self.assertIn("data", self.kinds(movement))

    def test_read_before_load_is_caught(self):
        movement = mutate(self.movement(), matrix=lambda c: c._replace(wait_memory=0)
                          if c.index == 0 else c)
        self.assertIn("raw", self.kinds(movement))

    def test_early_reuse_is_caught(self):
        movement = mutate(self.movement(), transfers=lambda t: [
            x._replace(wait_matrix=0) if x.operand == "a" and x.wait_matrix else x for x in t])
        self.assertEqual(self.kinds(movement), {"war"})

    def test_partial_row_transfer_is_caught(self):
        movement = mutate(self.movement(), transfers=lambda t: [
            x._replace(length_bytes=100) if x.index == 1 else x for x in t])
        self.assertIn("alignment", self.kinds(movement))

    def test_early_store_is_caught(self):
        movement = mutate(self.movement(), transfers=lambda t: [
            x._replace(wait_matrix=3) if x.direction == "sram_to_hbm" else x for x in t])
        self.assertEqual(self.kinds(movement), {"store"})

    def test_wait_cycle_is_caught(self):
        movement = mutate(self.movement(), transfers=lambda t: [
            x._replace(wait_matrix=10**6) if x.index == 3 else x for x in t])
        self.assertIn("deadlock", self.kinds(movement))

    def test_output_into_load_destination_is_caught(self):
        # The planner never points C at a load destination; a broken plan that
        # writes the output into A slot 0 must be flagged.
        a0 = self.movement().buffers[2].sram_address
        movement = mutate(self.movement(), matrix=lambda c: c._replace(c_base=a0)
                          if c.index == 0 else c)
        self.assertIn("waw", self.kinds(movement))

    def wide(self):
        """8 x 128 x 8: one A panel, a 4,096 B C written by eight 8 x 16 tiles."""
        return MovementPlan(TiledMatmul(resized(self.plan, 8, 128, 8), 8, 16, 8))

    def test_short_store_is_caught(self):
        self.assertTrue(check(self.wide())["passed"])
        movement = mutate(self.wide(), transfers=lambda t: [
            x._replace(length_bytes=512) if x.direction == "sram_to_hbm" else x for x in t])
        self.assertIn("data", self.kinds(movement))   # rows past the first 512 B
        self.assertIn("store", self.kinds(movement))  # C not fully covered

    def test_store_to_wrong_buffer_or_offset_is_caught(self):
        movement = mutate(self.wide(), transfers=lambda t: [
            x._replace(operand="a") if x.direction == "sram_to_hbm" else x for x in t])
        self.assertIn("store", self.kinds(movement))
        movement = mutate(self.movement(), transfers=lambda t: [
            x._replace(hbm_offset=x.hbm_offset + 512) if x.direction == "sram_to_hbm" else x
            for x in t])
        self.assertIn("data", self.kinds(movement))

    def extra_store(self, movement, source):
        """Append a store from `source`'s SRAM bytes onto C's HBM bytes after the real one."""
        def add(t):
            store = t[-1]
            return t + [store._replace(index=len(t), sram_address=source.sram_address,
                                       length_bytes=source.size_bytes)]
        return mutate(movement, transfers=add)

    def test_extra_store_over_c_is_caught(self):
        # Every C row already has a correct store, so only replaying the extra
        # store shows that B's bytes overwrite C in HBM.
        movement = self.wide()
        b = movement.buffers[0]
        self.assertEqual(b.operand, "b")
        kinds = self.kinds(self.extra_store(movement, b))
        self.assertEqual(kinds, {"store"})
        result = check(self.extra_store(self.wide(), self.wide().buffers[0]))
        details = " ".join(v["detail"] for v in result["violations"])
        self.assertIn("do not hold that part of C", details)
        self.assertIn("both write C bytes", details)

    def test_duplicate_correct_store_is_caught(self):
        movement = self.wide()
        c = movement.buffers[1]
        self.assertEqual(c.operand, "c")
        result = check(self.extra_store(movement, c))
        self.assertFalse(result["passed"])
        self.assertEqual({v["kind"] for v in result["violations"]}, {"store"})
        self.assertIn("both write C bytes", result["violations"][0]["detail"])

    def test_sram_overflow_is_caught(self):
        movement = mutate(self.movement(), transfers=lambda t: [
            x._replace(sram_address=8 * 1024 * 1024) if x.index == 1 else x for x in t])
        self.assertIn("bounds", self.kinds(movement))

    def test_reuse_policy_matters(self):
        movement = self.movement(reuse_after="inputs_released")
        self.assertTrue(check(movement)["passed"])
        movement.target = dataclasses.replace(movement.target, reuse_after="complete")
        self.assertEqual(self.kinds(movement), {"war"})

    def test_unsupported_targets_are_rejected(self):
        with self.assertRaises(MovementError):
            self.movement(sram_bytes=1024)  # B, C and two A panels need 2 KiB
        with self.assertRaises(MovementError):
            self.movement(layout="tiled")
        with self.assertRaises(MovementError):
            self.movement(reuse_after="matrix_done")
        with self.assertRaises(MovementError):
            self.movement(block_scaling=True)  # scale tables are not modeled yet

    def test_tiler_is_validated(self):
        # MovementPlan calls TiledMatmul.validate(), so bad limits fail before planning.
        for limits in [(0, 2, 2), (2, -1, 2), (2, 2, 1.5)]:
            with self.assertRaises(MovementError):
                MovementPlan(TiledMatmul(self.plan, *limits))
        with self.assertRaises(MovementError):
            MovementPlan(TiledMatmul("not a plan", 2, 2, 2))

        class Stub:                                  # only the shared tiler is accepted
            plan, tile_m, tile_n, tile_k = self.plan, 2, 2, 2
        with self.assertRaises(MovementError):
            MovementPlan(Stub())

    def test_tiles_must_visit_panels_in_order(self):
        tiles = list(TiledMatmul(self.plan, 2, 2, 2).tiles())

        class Reversed(TiledMatmul):
            def tiles(self):
                return iter(tiles[::-1])
        with self.assertRaises(MovementError):
            MovementPlan(Reversed(self.plan, 2, 2, 2))


class CommandsOut(unittest.TestCase):
    """--commands-out never replaces an existing file or the input capture."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.capture = Path(self.dir.name) / "capture.json"
        shutil.copyfile(FIXTURE, self.capture)
        self.original = self.capture.read_bytes()

    def run_main(self, out):
        args = [str(self.capture), "--phase", "prefill", "--tensor-id", "30",
                "--tile", "2,2,2", "--commands-out", str(out)]
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                return main(args), err.getvalue()
            except SystemExit as exit_:
                return exit_.code, err.getvalue()

    def test_new_path_is_written(self):
        out = Path(self.dir.name) / "commands.jsonl"
        code, _ = self.run_main(out)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.read_text().splitlines()[0])["queue"], "meta")

    def test_input_capture_is_rejected(self):
        for path in (self.capture, Path(self.dir.name) / "." / "capture.json"):
            code, err = self.run_main(path)
            self.assertEqual(code, 2)
            self.assertIn("input capture", err)
            self.assertEqual(self.capture.read_bytes(), self.original)

    def test_existing_file_is_rejected(self):
        out = Path(self.dir.name) / "commands.jsonl"
        out.write_text("keep me\n")
        code, err = self.run_main(out)
        self.assertEqual(code, 2)
        self.assertIn("already exists", err)
        self.assertEqual(out.read_text(), "keep me\n")


if __name__ == "__main__":
    unittest.main()
