"""One FP32 Pi inference process with PMIC sampling windows for one archived table-6 job."""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["KMP_BLOCKTIME"] = "0"

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def measure(job_id, out):
    batch = read(Path(__file__).with_name("manifest.json"))
    expected, = [entry for entry in batch["jobs"] if entry["job_id"] == job_id]
    archive = Path(batch["archive_root"])
    sys.path.insert(0, str(archive / "scripts"))
    from common import metrics, preprocess, session, sha256
    from device_core import hardware, stats, temperature

    out.mkdir(exist_ok=True, parents=True)
    if any((out / name).exists() for name in ("result.json", "predictions.csv", "power_windows.json", "logits.npy")):
        raise FileExistsError(f"Existing measurement in {out}")

    def phase(name):
        write(out / "phase.json", {"phase": name, "job_id": job_id})

    phase("loading_and_verifying")
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    job = archive / "runs" / job_id
    manifest = job / "manifest.json"
    desktop_path = job / "reference" / f"{job_id}_full.npz"
    previous_path = job / "results" / f"{job_id}_logits.npy"
    meta = read(manifest)
    spec, = [item for item in meta["models"] if item["id"] == job_id]
    seed = int(spec["seed"])
    require((seed, spec["name"], spec["key"]) == (expected["seed"], expected["model"], expected["model_key"]),
            f"{job_id}: run identity mismatch")
    # Some manifests were subsequently annotated with parameter-equivalent checkpoints.
    # The historical table result identifies the checkpoint used for the archived model file.
    old_result = read(job / "results" / f"{job_id}_result.json")
    require(old_result["model_sha256"] == expected["model_sha256"] and int(old_result["seed"]) == seed,
            f"{job_id}: historical Pi result identifies a different exported model")
    model = job / spec["onnx"]
    model_hash = sha256(model)
    require(model_hash == expected["model_sha256"] == spec["onnx_sha256"], f"{job_id}: ONNX mismatch")
    require(sha256(desktop_path) == expected["reference_sha256"] and sha256(previous_path) == expected["device_logits_sha256"],
            f"{job_id}: historical reference mismatch")

    samples = meta["samples"]
    canonical = json.dumps(samples, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    require(hashlib.sha256(canonical).hexdigest() == expected["samples_sha256"],
            f"{job_id}: archived sample list mismatch")
    targets = np.array([row["target"] for row in samples])
    test_paths = [archive.parent / "data" / row["path"] for row in samples]
    require(len(set(test_paths)) == len(test_paths) == meta["test_count"] == 2325, "Unexpected test set")
    for path, row in zip(test_paths, samples):
        require(sha256(path) == row["sha256"], f"Test image hash mismatch: {path}")
    with np.load(desktop_path, allow_pickle=False) as saved:
        require(np.array_equal(saved["targets"], targets), "Reference labels differ")
        desktop_logits = saved["onnx_logits"]
    historical_logits = np.load(previous_path, allow_pickle=False)
    require(desktop_logits.shape == historical_logits.shape == (len(targets), 6), "Unexpected FP32 reference shape")

    validation = archive.parent / "opt_mnn_fusion_20260917/validation"
    validation_rows = read(validation / "manifest.json")["samples"]
    validation_paths = [validation / "images" / row["path"] for row in validation_rows]
    require(len(set(validation_paths)) == len(validation_paths) == 48, "Unexpected validation bank")
    for path, row in zip(validation_paths, validation_rows):
        require(sha256(path) == row["sha256"], f"Validation image hash mismatch: {path}")
    bank = [preprocess(path) for path in validation_paths]
    runtime = session(model, 4)
    settings = runtime.get_session_options()
    model_input, = runtime.get_inputs()
    require(runtime.get_providers() == ["CPUExecutionProvider"] and model_input.shape == [1, 3, 224, 224]
            and model_input.type == "tensor(float)" and model_input.name == "image", "Wrong provider or input")
    require(settings.intra_op_num_threads == 4 and settings.inter_op_num_threads == 1 and
            settings.execution_mode.name == "ORT_SEQUENTIAL" and settings.graph_optimization_level.name == "ORT_ENABLE_ALL"
            and all(settings.get_session_config_entry(f"session.{scope}_op.allow_spinning") == "0" for scope in ("intra", "inter")),
            "Runtime settings differ from deployment protocol")

    def infer(x):
        return runtime.run(None, {"image": x})[0]

    phase("cooldown")
    cooldown_start = time.monotonic()
    while time.monotonic() - cooldown_start < 60:
        time.sleep(1)
        if time.monotonic() - cooldown_start >= 12 and temperature() <= 50:
            break
    cooldown_seconds = time.monotonic() - cooldown_start
    first = hardware()
    require(first["throttled"] == "throttled=0x0", "Initial throttle/undervoltage flag")
    phase("idle")
    idle_start = time.perf_counter_ns()
    time.sleep(30)
    idle_end = time.perf_counter_ns()
    phase("warmup_and_forward")
    temperature_after_idle = temperature()
    for i in range(100):
        infer(bank[i % len(bank)])
    pure = []
    for i in range(500):
        t = time.perf_counter_ns()
        infer(bank[i % len(bank)])
        pure.append((time.perf_counter_ns() - t) / 1e6)

    phase("end_to_end")
    logits = []
    records = []
    work_start = time.perf_counter_ns()
    for path in test_paths:
        t = time.perf_counter_ns()
        x = preprocess(path)
        u = time.perf_counter_ns()
        y = infer(x)
        v = time.perf_counter_ns()
        pred = int(y.argmax())
        prob = np.exp(y - y.max())
        prob /= prob.sum()
        end = time.perf_counter_ns()
        logits.append(y[0].copy())
        records.append({"preprocess_ms": (u-t)/1e6, "inference_ms": (v-u)/1e6, "latency_ms": (end-t)/1e6})
    work_end = time.perf_counter_ns()
    write(out / "power_windows.json", {"idle": [idle_start, idle_end], "full": [work_start, work_end],
                                        "temperature_after_idle_c": temperature_after_idle})
    phase("validating")
    last = hardware()
    require(last["throttled"] == "throttled=0x0", "Final throttle/undervoltage flag")
    logits = np.asarray(logits)
    require(logits.shape == (2325, 6) and logits.dtype == np.float32 and np.isfinite(logits).all(), "Invalid logits")
    predicted = logits.argmax(axis=1)
    errors = {}
    for label, ref in (("desktop_onnx", desktop_logits), ("previous_pi", historical_logits)):
        errors[label] = float(np.abs(logits-ref).max())
        require(np.allclose(logits, ref, atol=2e-4, rtol=2e-4) and np.array_equal(predicted, ref.argmax(1)),
                f"{job_id}: {label} reference check failed, max abs diff {errors[label]}")
    np.save(out / "logits.npy", logits, allow_pickle=False)
    with (out / "predictions.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "target", "prediction", "preprocess_ms", "inference_ms", "latency_ms"])
        writer.writeheader()
        for sample, pred, timing in zip(samples, predicted, records):
            writer.writerow(dict(path=sample["path"], target=sample["target"], prediction=int(pred), **timing))
    full = {"wall_ms": (work_end-work_start)/1e6, "records": records}
    for field, name in (("latency_ms", "latency"), ("preprocess_ms", "preprocess"), ("inference_ms", "inference")):
        full[name] = stats([row[field] for row in records])
    write(out / "result.json", {
        "job_id": job_id, "model_key": spec["key"], "model": spec["name"], "seed": seed,
        "model_sha256": model_hash, "checkpoint_sha256": expected["checkpoint_sha256"],
        "checkpoint_sha256_source": "historical Pi result and five-seed table archive",
        "checkpoint_sha256_remote_result": old_result.get("checkpoint_sha256"),
        "checkpoint_sha256_remote_manifest": spec.get("checkpoint_sha256"),
        "checkpoint_sha256_remote_current": spec.get("current_inputs", {}).get("checkpoint", {}).get("sha256"),
        "test_count": len(samples),
        "started_utc": started, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware_start": first, "hardware_end": last, "cooldown_seconds": cooldown_seconds,
        "settings": {"precision": "FP32", "actual_intra_threads": settings.intra_op_num_threads,
                     "actual_inter_threads": settings.inter_op_num_threads, "warmup": 100, "pure_iterations": 500,
                     "fixed_validation_inputs": len(bank), "single_image": True, "execution_mode": settings.execution_mode.name,
                     "graph_optimization": settings.graph_optimization_level.name, "spinning": False},
        "pure": stats(pure), "pure_raw_ms": pure, "full": full, "metrics": metrics(targets, predicted),
        "consistency": {"finite": True, "allclose": True, "prediction_mismatches": [], "max_abs": errors},
    })
    phase("done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id")
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    measure(arguments.job_id, arguments.output)
