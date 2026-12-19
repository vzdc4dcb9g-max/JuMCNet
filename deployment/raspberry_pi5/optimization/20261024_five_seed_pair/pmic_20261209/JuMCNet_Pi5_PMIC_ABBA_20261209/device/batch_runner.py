"""Run four complete ABBA blocks on the Pi using previously exported FP32 models."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


HERE = Path(__file__).resolve().parent
BASE = Path("/home/admin/projects/jujube-benchmark")
MULTI = BASE / "paired_remaining4_20261024"
SINGLE = BASE / "retest_seed2222_current_20261015"
SEEDS = (2222, 3333, 4444, 5555)
ORDER = ["plain_1", "optimized_1", "optimized_2", "plain_2"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def status(path, **values):
    temp = path.with_suffix(".tmp")
    values["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    temp.write_text(json.dumps(values, indent=2), encoding="utf-8")
    temp.replace(path)
    print(json.dumps(values), flush=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_assets(expected):
    if digest(MULTI / "scripts/device_worker.py") != expected["worker_sha256"]:
        raise ValueError("Device inference worker differs from the original experiment")
    for seed in SEEDS:
        ref = expected["seeds"][str(seed)]
        if seed == 2222:
            manifest = SINGLE / "manifest.json"
            reference = SINGLE / "reference/onnx_logits.npy"
            models = SINGLE / "models"
            prefix = "seed2222_current_"
        else:
            manifest = MULTI / "manifests" / f"seed{seed}.json"
            reference = MULTI / "reference" / f"seed{seed}_onnx_logits.npy"
            models = MULTI / "models"
            prefix = f"seed{seed}_"
        if load(manifest)["checkpoint_sha256"] != ref["checkpoint_sha256"]:
            raise ValueError(f"Unexpected checkpoint for seed {seed}")
        if digest(reference) != ref["reference_sha256"]:
            raise ValueError(f"Unexpected FP32 reference for seed {seed}")
        for variant in ("plain", "optimized"):
            if digest(models / f"{prefix}{variant}.onnx") != ref[variant]:
                raise ValueError(f"Unexpected {variant} model for seed {seed}")


def main():
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    progress = out / "progress.json"
    completed = []
    current = None
    try:
        status(progress, status="checking_assets", completed=completed)
        expected = load(HERE / "expected.json")
        verify_assets(expected)
        for current in SEEDS:
            folder = out / f"seed{current}"
            status(progress, status="running", seed=current, completed=completed)
            if not folder.exists():
                subprocess.run([sys.executable, "-B", "-u", str(HERE / "measure_batch.py"), str(folder)],
                               env=dict(os.environ, JMC_POWER_SEED=str(current)), check=True)
            done = load(folder / "progress.json")
            rows = load(folder / "power_results.json")
            if done["status"] != "completed" or done["completed"] != ORDER or [r["run"] for r in rows] != ORDER:
                raise ValueError(f"Incomplete ABBA block for {current}")
            identity = expected["seeds"][str(current)]
            for row in rows:
                if (row["model_sha256"] != identity[row["variant"]] or row["seed"] != current
                        or row["checkpoint_sha256"] != identity["checkpoint_sha256"]):
                    raise ValueError(f"Run identity check failed for {current}")
            completed.append(current)
        status(progress, status="completed", completed=completed)
    except BaseException as exc:
        status(progress, status="error", seed=current, completed=completed, error=str(exc), traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
