"""Check that one movement CLI invocation per shape matches the sweep table."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[2]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="sweep run directory inside build/")
    args = parser.parse_args(argv)
    run = args.run.resolve()
    if not run.is_relative_to((ROOT / "build").resolve()):
        parser.error("run directory must be inside build/")
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    target = summary["target"]
    raw = run / "cli"
    if raw.exists() or (run / "cli_verification.json").exists():
        parser.error("verification output already exists; choose a fresh sweep run")
    # Verify input identity before creating any output.
    for capture in summary["capture"].values():
        path = ROOT / capture["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != capture["sha256_compressed"]:
            raise RuntimeError(f"capture changed since sweep: {path}")
    raw.mkdir(exist_ok=False)
    verified = []
    for row in summary["rows"]:
        phase, tensor_id = row["phase"], row["sample_tensor_id"]
        capture = ROOT / summary["capture"][phase]["path"]
        command = [sys.executable, "-m", "sbengine.codegen.movement", str(capture),
                   "--phase", phase, "--tensor-id", str(tensor_id),
                   "--tile", ','.join(str(target[key]) for key in ("tile_m", "tile_n", "tile_k")),
                   "--sram-bytes", str(target["sram_bytes"]),
                   "--reuse-after", target["reuse_after"]]
        print(f"{phase} {row['m']}x{row['n']}x{row['k']} tensor {tensor_id}",
              file=sys.stderr, flush=True)
        start = time.monotonic()
        result = subprocess.run(command, cwd=ROOT / "engine", text=True,
                                capture_output=True, check=False)
        fits = row["sram_used_bytes"] <= target["sram_bytes"]
        if fits != row["fits_budget"]:
            raise RuntimeError("summary has inconsistent SRAM fit status")
        if not fits:
            if result.returncode == 0 or "streaming B or C is not implemented" not in result.stderr:
                raise RuntimeError("CLI did not reject the selected SRAM budget as expected")
            # Counts in an unfit row are hypothetical. Verify them separately
            # at the explicitly enlarged capacity recorded by sram_used_bytes.
            command[command.index("--sram-bytes") + 1] = str(row["sram_used_bytes"])
            result = subprocess.run(command, cwd=ROOT / "engine", text=True,
                                    capture_output=True, check=False)
        if result.returncode:
            raise RuntimeError(f"CLI failed for {phase} tensor {tensor_id}: {result.stderr}")
        output = json.loads(result.stdout)
        expected = {
            "sram_used_bytes": row["sram_used_bytes"],
            "matrix_commands": row["matrix_commands"],
            "transfer_commands": row["transfer_commands"],
            "hbm_to_sram_bytes": row["hbm_to_sram_bytes"],
            "sram_to_hbm_bytes": row["sram_to_hbm_bytes"],
        }
        actual = {
            "sram_used_bytes": output["sram_used_bytes"],
            "matrix_commands": output["counts"]["matrix"],
            "transfer_commands": output["counts"]["transfers"],
            "hbm_to_sram_bytes": output["bytes"]["hbm_to_sram"],
            "sram_to_hbm_bytes": output["bytes"]["sram_to_hbm"],
        }
        if (actual != expected or not output["check"]["passed"]
                or output["dimensions"] != {key: row[key] for key in ("m", "n", "k")}
                or any(output["tiles"][key] != target[key]
                       for key in ("tile_m", "tile_n", "tile_k"))
                or output["target"]["sram_bytes"] != max(target["sram_bytes"], row["sram_used_bytes"])):
            raise RuntimeError(f"CLI disagrees for {phase} tensor {tensor_id}: "
                               f"expected={expected}, actual={actual}, check={output['check']}")
        with (raw / f"{phase}-tensor-{tensor_id}.json").open("x", encoding="utf-8") as handle:
            handle.write(result.stdout)
        verified.append({"phase": phase, "tensor_id": tensor_id,
                         "shape": [row["m"], row["n"], row["k"]],
                         "matches_sweep": True,
                         "checker_passed": True,
                         "fits_selected_budget": fits,
                         "elapsed_seconds": round(time.monotonic() - start, 2)})
        print(f"  matched in {verified[-1]['elapsed_seconds']:.2f}s",
              file=sys.stderr, flush=True)
    with (run / "cli_verification.json").open("x", encoding="utf-8") as handle:
        handle.write(json.dumps({"verified_shapes": len(verified), "rows": verified}, indent=2) + "\n")
    print(f"Verified {len(verified)} CLI runs against the sweep table")


if __name__ == "__main__":
    main()
