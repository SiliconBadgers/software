"""Profile one symbolic movement plan per distinct matmul shape in two captures."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "engine"), str(ROOT / "core")]

from cdfg import Graph
from sbengine.codegen.lower import compile_graph
from sbengine.codegen.movement import MovementPlan, TargetMemory
from sbengine.codegen.tile import TiledMatmul
from sbengine.codegen.movement_check import check

DEFAULT_CAPTURES = ROOT / "results/2026-09-27_1839_windows-2/graphs/pp128-fa-on"
MIB = 1024 * 1024
OUTPUT = ROOT / "build/compiler/movement-profile"


def new_output(path=None):
    """Reserve a fresh directory inside the repository's ignored build tree."""
    base = (ROOT / "build").resolve()
    if path is None:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix="run-", dir=OUTPUT))
    path = Path(path).resolve()
    if not path.is_relative_to(base) or path == base:
        raise ValueError("output must be a new directory inside build/")
    path.mkdir(parents=True, exist_ok=False)
    return path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, default=DEFAULT_CAPTURES)
    parser.add_argument("--sram-bytes", type=int, default=8 * MIB)
    parser.add_argument("--tile", default="8,16,8", help="symbolic M,N,K tile limits")
    parser.add_argument("--output", type=Path, help="new output directory inside build/")
    args = parser.parse_args(argv)
    tm, tn, tk = (int(part) for part in args.tile.split(","))
    if min(tm, tn, tk, args.sram_bytes) < 1:
        parser.error("tile dimensions and SRAM budget must be positive")
    TargetMemory(sram_bytes=args.sram_bytes).validate()
    output = new_output(args.output)
    print(f"Output: {output}", flush=True)

    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    rows = []
    captures = {}
    for phase in ("prefill", "decode"):
        capture = (args.captures / f"{phase}.json.gz").resolve()
        graph = Graph(str(capture), phase)
        compiled = compile_graph(graph)
        matmul_nodes = sum(node.op == "MUL_MAT" for node in graph.nodes)
        if len(compiled.plans) != matmul_nodes:
            raise RuntimeError(f"{phase}: lowered {len(compiled.plans)} of {matmul_nodes} matmuls")
        groups = defaultdict(list)
        for plan in compiled.plans:
            groups[(plan.m, plan.n, plan.k)].append(plan)
        captures[phase] = {"path": Path(os.path.relpath(capture, ROOT)).as_posix(),
                           "sha256_compressed": sha256(capture),
                           "matmul_instances": matmul_nodes,
                           "distinct_shapes": len(groups)}
        for m, n, k in sorted(groups):
            representative = groups[(m, n, k)][0]
            print(f"{phase}: M={m} N={n} K={k}, instances={len(groups[(m,n,k)])}",
                  file=sys.stderr, flush=True)
            start = time.monotonic()
            # Ask the planner for its allocation rather than duplicating its formula.
            tiled = TiledMatmul(representative, tm, tn, tk)
            probe = MovementPlan(tiled, TargetMemory(sram_bytes=1 << 60))
            needed = probe.sram_used
            fits = needed <= args.sram_bytes
            target = TargetMemory(sram_bytes=max(args.sram_bytes, needed))
            movement = MovementPlan(tiled, target)
            checked = check(movement)
            if not checked["passed"]:
                raise RuntimeError(f"{phase} {(m,n,k)}: {checked['violations'][:3]}")
            transfers = movement.transfers
            row = {"phase": phase, "m": m, "n": n, "k": k,
                   "instances": len(groups[(m, n, k)]),
                   "sample_tensor_id": representative.tensor_id,
                   "sample_name": representative.c.name,
                   "sram_used_bytes": movement.sram_used,
                   "fits_budget": fits,
                   "matrix_commands": movement.matrix_count,
                   "transfer_commands": len(transfers),
                   "hbm_to_sram_bytes": sum(x.length_bytes for x in transfers
                                            if x.direction == "hbm_to_sram"),
                   "sram_to_hbm_bytes": sum(x.length_bytes for x in transfers
                                            if x.direction == "sram_to_hbm"),
                   "checker_passed": checked["passed"],
                   "elapsed_seconds": round(time.monotonic() - start, 2)}
            rows.append(row)
            print(f"  checked {row['matrix_commands']:,} MATRIX commands in "
                  f"{row['elapsed_seconds']:.2f}s", file=sys.stderr, flush=True)

    totals = {}
    for phase in ("prefill", "decode"):
        subset = [row for row in rows if row["phase"] == phase]
        totals[phase] = {
            "matmul_instances": sum(row["instances"] for row in subset),
            "matrix_commands": sum(row["instances"] * row["matrix_commands"] for row in subset),
            "transfer_commands": sum(row["instances"] * row["transfer_commands"] for row in subset),
            "hbm_to_sram_bytes": sum(row["instances"] * row["hbm_to_sram_bytes"] for row in subset),
            "sram_to_hbm_bytes": sum(row["instances"] * row["sram_to_hbm_bytes"] for row in subset),
            "peak_sram_bytes": max(row["sram_used_bytes"] for row in subset),
            "unfit_instances": sum(row["instances"] for row in subset if not row["fits_budget"]),
        }

    payload = {"schema": "siliconbadgers.movement-sweep.v0",
               "planner_revision": revision,
               "python_version": sys.version.split()[0],
               "capture": captures,
               "target": {"sram_bytes": args.sram_bytes, "tile_m": tm,
                          "tile_n": tn, "tile_k": tk, "row_bytes": 512,
                          "a_bytes": 1, "b_bytes": 1, "c_bytes": 4,
                          "a_slots": 2, "reuse_after": "inputs_released",
                          "block_scaling": False},
               "rows": rows, "weighted_totals": totals}
    with (output / "summary.json").open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2) + "\n")
    with (output / "summary.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(totals, indent=2), flush=True)


if __name__ == "__main__":
    main()
