"""Read-only, local-only supplementary audit of the completed Pi 5 batch.

This program never contacts the Pi, launches measurements, or writes files.
It emits one JSON document to stdout and exits 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import sys
import traceback

import numpy as np


DEFAULT_BATCH = Path(__file__).resolve().parents[1] / "original_batch"
DEFAULT_ARCHIVE = Path(
    "E:/vsCodeWorkspace/JujubeDefectBench/deployment/raspberry_pi5/"
    "comparison/20261101_comparators_ema"
)
DEFAULT_FAILURE_CAPTURE = Path(__file__).resolve().with_name("failure_capture.json")
DEFAULT_PARTIAL_HASHES = Path(__file__).resolve().with_name("original_partial_hashes.json")
DEFAULT_RECOVERY_JOURNAL = Path(__file__).resolve().with_name("recovery_journal.json")
AUTHORIZED_FAILED_JOB = "resnet18_seed2222"
# Freeze the pre-recovery evidence. These snapshots must not be silently replaced
# by a later sync or edited to excuse another failed measurement.
ORIGINAL_PARTIAL_SHA256 = "27b4671e013c06b2354a1a51a239372e5967e9e42c63480e1c5f7008b116e607"
FAILURE_CAPTURE_SHA256 = "342bbdd1549254cddaf30a67cae6696295333f6d12ea3f98642053d9a1b857a6"
SEEDS = {1111, 2222, 3333, 4444, 5555}
COUNT = 2325
RAILS = {"3V7_WL_SW", "3V3_SYS", "1V8_SYS", "DDR_VDD2", "DDR_VDDQ", "1V1_SYS",
         "0V8_SW", "VDD_CORE", "3V3_DAC", "3V3_ADC", "0V8_AON", "HDMI"}
METRICS = ("rail_mean_w", "rail_gross_mj_per_image", "rail_idle_w", "rail_net_mj_per_image",
           "wall_ms_per_image", "image_latency_ms", "accuracy_pct", "macro_f1_pct")
SOURCE_NAMES = {"device_infer.py", "runner.py", "legacy_meter.py"}
REQUIRED_RUN_FILES = {"result.json", "power.json", "power_windows.json", "rails.csv",
                      "predictions.csv", "logits.npy", "worker.log", "phase.json"}
FAILED_ATTEMPT_FILES = {"phase.json", "worker.log", "rails.csv", "power_windows.json"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def near(actual, expected, label):
    actual, expected = float(actual), float(expected)
    require(math.isfinite(actual) and math.isfinite(expected)
            and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10),
            f"{label}: {actual!r} != {expected!r}")


def safe_file(root, relative):
    rel = PurePosixPath(relative)
    require(relative and not rel.is_absolute() and ".." not in rel.parts
            and "\\" not in relative and ":" not in relative,
            f"Unsafe inventory path: {relative!r}")
    candidate = root.joinpath(*rel.parts)
    require(candidate.resolve().is_relative_to(root.resolve()),
            f"Inventory path escapes device directory: {relative}")
    require(candidate.is_file() and not candidate.is_symlink(),
            f"Missing or symbolic-link inventory file: {relative}")
    return candidate


def utc_time(value, label):
    require(isinstance(value, str), f"{label}: expected UTC timestamp")
    parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    require(parsed.utcoffset() is not None and parsed.utcoffset().total_seconds() == 0,
            f"{label}: timestamp must explicitly use UTC")
    return parsed


def flag_bits(value, label):
    require(isinstance(value, str) and value.startswith("throttled=0x"),
            f"{label}: invalid throttled reading")
    return int(value.split("=", 1)[1], 16)


def audit_thermal_recovery(device, state, identifiers, failure_capture,
                           original_partial, recovery_journal, report):
    """Match every archived thermal failure and every authorized resumption."""
    require(sha256(failure_capture) == FAILURE_CAPTURE_SHA256,
            "Original failure_capture.json differs from the frozen evidence")
    captured = read_json(failure_capture)
    require(captured["failed_job"] == AUTHORIZED_FAILED_JOB
            and captured["remote_parent"] == state["remote_parent"]
            and identifiers[19] == AUTHORIZED_FAILED_JOB, "Original failed-job identity differs")
    sources = dict(state["upload_sha256"], **{"manifest.json": state["manifest_sha256"]})
    for relative, expected in sources.items():
        require(captured["hashes"].get(relative) == expected, f"Original source differs: {relative}")
    for relative in ("results/protocol.json", "results/initial_pmic_readout.txt"):
        require(sha256(safe_file(device, relative)) == captured["hashes"][relative],
                f"Original protocol evidence changed: {relative}")
    require(sha256(original_partial) == ORIGINAL_PARTIAL_SHA256,
            "Original 19-run partial inventory changed")
    partial = read_json(original_partial)
    original_jobs = identifiers[:19]
    expected_prior = {f"results/runs/{job}/{name}" for job in original_jobs for name in REQUIRED_RUN_FILES}
    require(set(partial) == expected_prior and len(partial) == 152,
            "Original partial inventory is not exactly the original 19 completed runs")
    for relative, expected in partial.items():
        require(sha256(safe_file(device, relative)) == expected, f"Original completed evidence changed: {relative}")
    report["pre_recovery_completed_runs"] = {
        "count": 19, "files_sha256_verified_unchanged": 152,
        "original_partial_sha256": ORIGINAL_PARTIAL_SHA256, "jobs": original_jobs,
    }
    # The earlier proposed 45 C guard was never dispatched. Recovery uses runner.py.
    for unused in ("resume_guard.py", "recovery_authorization.json", "recovery_attempt_claims", "recovery_events"):
        require(not (device / unused).exists(), f"Unexpected superseded recovery-guard artifact: {unused}")
    journal = read_json(recovery_journal)
    require(journal["schema"] == "pi5-thermal-recovery-v2"
            and journal["remote_parent"] == state["remote_parent"]
            and journal["original_source_sha256"] == sources, "Recovery journal registration differs")
    events = journal["events"]
    require(events and len(events) % 2 == 0 and len({e["id"] for e in events}) == len(events),
            "Journal must pair uniquely identified failures with successful dispatches")
    failures, dispatches = [], []
    last_time = None
    last_completed = 19
    pending = None
    for index, event in enumerate(events):
        kind = "failure" if index % 2 == 0 else "dispatch"
        require(event["type"] == kind, "Recovery journal events are not failure/dispatch pairs")
        completed = event["completed_jobs"]
        require(isinstance(completed, list) and 19 <= len(completed) < 50
                and completed == identifiers[:len(completed)] and len(completed) >= last_completed,
                f"{event['id']}: completed jobs are not a monotonic prefix of the original plan")
        stamp = utc_time(event["observed_utc" if kind == "failure" else "dispatched_utc"], event["id"])
        require(last_time is None or stamp >= last_time, "Recovery event timestamps are out of order")
        last_time = stamp
        temperature = float(event["temperature_c"])
        require(math.isfinite(temperature) and 0 < temperature < 120, f"{event['id']}: invalid temperature")
        if "hardware_reading_utc" in event:
            utc_time(event["hardware_reading_utc"], event["id"] + " hardware reading")
        bits = flag_bits(event["throttled"], event["id"])
        if kind == "failure":
            require(event["job_id"] == identifiers[len(completed)],
                    f"{event['id']}: failed job is not the next unfinished job")
            require(bits & 0x80008 and not bits & 0x10001,
                    f"{event['id']}: no explicit soft-temperature evidence, or undervoltage also present; review required")
            require(event["reason"] in {"Initial throttle/undervoltage flag", "Final throttle/undervoltage flag"},
                    f"{event['id']}: failure is not the registered hardware-state check")
            hashes = event["files_sha256"]
            require(isinstance(hashes, dict) and {"worker.log", "phase.json", "rails.csv"}.issubset(hashes)
                    and set(hashes).issubset(REQUIRED_RUN_FILES), f"{event['id']}: incomplete failure evidence")
            require(all(isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
                        for v in hashes.values()), f"{event['id']}: invalid failure SHA256")
            if not failures:
                prefix = f"results/runs/{AUTHORIZED_FAILED_JOB}/"
                first_hashes = {k[len(prefix):]: v for k, v in captured["hashes"].items() if k.startswith(prefix)}
                require(event["job_id"] == AUTHORIZED_FAILED_JOB and completed == original_jobs
                        and hashes == first_hashes, "First journal failure differs from frozen original capture")
            failures.append(event)
            pending = (event, stamp)
        else:
            failure, observed = pending
            require(event["failure_id"] == failure["id"] and completed == failure["completed_jobs"],
                    f"{event['id']}: dispatch does not resume its paired failure")
            wait = float(event["wait_seconds"])
            elapsed = (stamp - observed).total_seconds()
            require(math.isfinite(wait) and wait >= 300 and elapsed >= 300 and wait <= elapsed + 2,
                    f"{event['id']}: fewer than 300 verified seconds after observing the failure")
            require(bits == 0 and isinstance(event["boot_id"], str) and event["boot_id"]
                    and isinstance(event["pid"], int) and event["pid"] > 0,
                    f"{event['id']}: dispatch hardware/boot/PID evidence is invalid")
            if failure.get("boot_id") and flag_bits(failure["throttled"], failure["id"]) & 0xF0000:
                require(event["boot_id"] != failure["boot_id"],
                        f"{event['id']}: latched historical hardware state was not followed by a new boot")
            hashes = event["completed_files_sha256"]
            expected = {f"results/runs/{job}/{name}" for job in completed for name in REQUIRED_RUN_FILES}
            require(set(hashes) == expected, f"{event['id']}: completed-file snapshot is incomplete")
            for relative, digest in hashes.items():
                require(sha256(safe_file(device, relative)) == digest,
                        f"{event['id']}: a previously valid observation changed: {relative}")
            dispatches.append(event)
            last_completed = len(completed)
    incomplete = device / "results/incomplete_attempts"
    require(incomplete.is_dir() and not incomplete.is_symlink(), "Missing archived failed attempts")
    attempts = list(incomplete.iterdir())
    require(len(attempts) == len(failures) and all(p.is_dir() and not p.is_symlink() for p in attempts),
            "Archived failed-attempt count differs from journal")
    unmatched = list(attempts)
    matches = []
    for failure in failures:
        candidates = []
        prefix = failure["job_id"] + "_"
        for attempt in unmatched:
            if not (attempt.name.startswith(prefix) and attempt.name[len(prefix):].isdigit()):
                continue
            paths = list(attempt.iterdir())
            if {p.name for p in paths} != set(failure["files_sha256"]):
                continue
            if all(p.is_file() and not p.is_symlink() and sha256(p) == failure["files_sha256"][p.name] for p in paths):
                candidates.append(attempt)
        require(len(candidates) == 1, f"{failure['id']}: cannot uniquely match preserved failed-attempt hashes")
        attempt = candidates[0]
        phase = read_json(attempt / "phase.json")
        expected_phase = "cooldown" if failure["reason"].startswith("Initial") else "validating"
        require(phase["job_id"] == failure["job_id"] and phase["phase"] == expected_phase
                and ("ValueError: " + failure["reason"]) in (attempt / "worker.log").read_text(encoding="utf-8"),
                f"{failure['id']}: failed-attempt identity or traceback differs")
        unmatched.remove(attempt)
        matches.append({"failure_id": failure["id"], "job_id": failure["job_id"],
                        "archived_attempt": attempt.relative_to(device).as_posix(),
                        "files_sha256": failure["files_sha256"],
                        "diagnostic_throttled": failure["throttled"],
                        "observed_utc": failure["observed_utc"],
                        "hardware_reading_utc": failure.get("hardware_reading_utc")})
    report["thermal_recovery"] = {
        "journal_sha256": sha256(recovery_journal), "excluded_failed_attempts": len(failures),
        "successful_dispatches": len(dispatches), "total_attempts_including_excluded_failures": 50 + len(failures),
        "valid_measurements_per_seed": 1, "minimum_required_wait_seconds": 300,
        "minimum_observed_wait_seconds": min(float(e["wait_seconds"]) for e in dispatches),
        "completed_observations_unchanged_at_every_dispatch": True,
        "original_runner_used": True, "unused_45c_guard_absent": True,
        "failed_attempts": matches,
        "dispatches": [{k: e[k] for k in ("id", "failure_id", "dispatched_utc", "wait_seconds", "boot_id",
                                          "pid", "temperature_c", "throttled")} for e in dispatches],
    }


def audit(batch, archive, report, *, failure_capture=DEFAULT_FAILURE_CAPTURE,
          original_partial=DEFAULT_PARTIAL_HASHES, recovery_journal=DEFAULT_RECOVERY_JOURNAL):
    device = batch / "device"
    state = read_json(batch / "device_run.json")
    manifest = read_json(device / "manifest.json")
    plan = manifest["jobs"]
    identifiers = [job["job_id"] for job in plan]
    require(len(plan) == len(set(identifiers)) == 50, "Expected 50 distinct planned jobs")
    require(state["jobs"] == 50, "Registered batch size differs")
    progress = read_json(device / "results/progress.json")
    require(progress["status"] == "completed" and progress["completed"] == identifiers,
            "Batch is not complete in the registered order; audit is for completed batches only")
    report["completed_jobs"] = len(identifiers)

    inventory = read_json(batch / "download_hashes.json")
    require(isinstance(inventory, dict) and inventory, "Empty download hash inventory")
    checked = 0
    for relative, expected in inventory.items():
        require(isinstance(expected, str) and len(expected) == 64
                and all(c in "0123456789abcdef" for c in expected),
                f"Invalid SHA256 value: {relative}")
        path = safe_file(device, relative)
        require(sha256(path) == expected, f"Downloaded file checksum mismatch: {relative}")
        checked += 1
    actual_files = {p.relative_to(device).as_posix() for p in device.rglob("*") if p.is_file()}
    require(actual_files == set(inventory),
            f"Device file inventory differs: extra={sorted(actual_files-set(inventory))}, "
            f"missing={sorted(set(inventory)-actual_files)}")
    report["download_files_sha256_verified"] = checked
    require(set(state["upload_sha256"]) == SOURCE_NAMES, "Unexpected acquisition source list")
    expected_sources = dict(state["upload_sha256"], **{"manifest.json": state["manifest_sha256"]})
    for name, expected in expected_sources.items():
        require(inventory.get(name) == expected and sha256(device / name) == expected,
                f"Registered source checksum mismatch: {name}")
    local_manifest = read_json(batch / "local_manifest.json")
    canonical = json.dumps(local_manifest, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":")).encode()
    require(hashlib.sha256(canonical).hexdigest() == state["manifest_sha256"]
            and local_manifest == manifest, "Local and device manifests differ")
    report["sources_and_manifest_match_registration"] = True

    groups = {}
    for job in plan:
        key, seed = job["model_key"], int(job["seed"])
        require(job["job_id"] == f"{key}_seed{seed}", f"Unexpected job identity: {job['job_id']}")
        groups.setdefault(key, []).append(job)
    require(len(groups) == 10, "Expected 10 model groups")
    for key, jobs in groups.items():
        require(len(jobs) == 5 and {int(j["seed"]) for j in jobs} == SEEDS,
                f"{key}: invalid five-seed plan")
        require(len({j["checkpoint_sha256"] for j in jobs}) == 5,
                f"{key}: duplicate checkpoint hash")
        require(len({j["model"] for j in jobs}) == 1, f"{key}: model naming differs")
    require(len({job["samples_sha256"] for job in plan}) == 1,
            "Planned sample hashes differ")
    runs_dir = device / "results/runs"
    directories = {p.name for p in runs_dir.iterdir() if p.is_dir()}
    require(directories == set(identifiers), "Run directories differ from the 50 planned jobs")
    require(all(p.is_dir() and not p.is_symlink() for p in runs_dir.iterdir()),
            "Unexpected file or symlink directly inside runs directory")
    audit_thermal_recovery(device, state, identifiers, failure_capture,
                           original_partial, recovery_journal, report)

    protocol = read_json(device / "results/protocol.json")
    require(set(protocol["rails"]) == RAILS and protocol["target_hz"] == 4
            and protocol["n_test"] == COUNT and protocol["measurements_per_seed"] == 1
            and set(protocol["training_seeds"]) == SEEDS, "Unexpected measurement protocol")
    rows = read_csv(batch / "runs.csv")
    summaries = read_csv(batch / "model_summary.csv")
    require(len(rows) == 50 and {r["job_id"] for r in rows} == set(identifiers),
            "runs.csv does not contain the exact 50 jobs")
    by_job = {row["job_id"]: row for row in rows}
    require(len(summaries) == 10 and {r["model_key"] for r in summaries} == set(groups),
            "model_summary.csv does not contain the exact 10 models")
    canonical_samples = None
    max_logit_error = {"previous_pi": 0.0, "desktop_onnx": 0.0}
    source_metric_values = {}
    total_trace_samples = 0
    for job in plan:
        identity = job["job_id"]
        folder = runs_dir / identity
        require(REQUIRED_RUN_FILES.issubset({p.name for p in folder.iterdir() if p.is_file()}),
                f"{identity}: missing raw evidence files")
        result = read_json(folder / "result.json")
        power = read_json(folder / "power.json")
        phase = read_json(folder / "phase.json")
        require(phase == {"phase": "done", "job_id": identity}, f"{identity}: unfinished worker phase")
        for document in (result, power):
            require((document["job_id"], document["model_key"], int(document["seed"]))
                    == (identity, job["model_key"], int(job["seed"])), f"{identity}: run identity differs")
            for field in ("model_sha256", "checkpoint_sha256"):
                require(document[field] == job[field], f"{identity}: {field} differs")
        require(result["settings"]["precision"] == "FP32" and result["test_count"] == COUNT
                and len(result["full"]["records"]) == COUNT and power["test_images"] == COUNT,
                f"{identity}: count or FP32 setting differs")
        consistency = result["consistency"]
        require(consistency["finite"] is True and consistency["allclose"] is True
                and consistency["prediction_mismatches"] == [], f"{identity}: consistency check failed")
        require(set(power["rails"]) == RAILS, f"{identity}: rail set differs")
        predictions = read_csv(folder / "predictions.csv")
        samples = [(r["path"], int(r["target"])) for r in predictions]
        require(len(samples) == len({s[0] for s in samples}) == COUNT,
                f"{identity}: invalid sample count or duplicate sample paths")
        if canonical_samples is None:
            canonical_samples = samples
        require(samples == canonical_samples, f"{identity}: test dataset or order differs")
        logits = np.load(folder / "logits.npy", allow_pickle=False)
        require(logits.dtype == np.dtype("float32") and logits.shape == (COUNT, 6)
                and np.isfinite(logits).all(), f"{identity}: logits are not finite 2325x6 FP32")
        classes = np.asarray([int(row["prediction"]) for row in predictions])
        require(np.array_equal(classes, logits.argmax(1)), f"{identity}: saved classes differ from logits")
        archive_job = archive / "runs" / identity
        old_logits_path = archive_job / "device/results" / f"{identity}_logits.npy"
        desktop_path = archive_job / "reference" / f"{identity}_full.npz"
        require(sha256(old_logits_path) == job["device_logits_sha256"]
                and sha256(desktop_path) == job["reference_sha256"], f"{identity}: reference hash differs")
        old_logits = np.load(old_logits_path, allow_pickle=False)
        with np.load(desktop_path, allow_pickle=False) as reference:
            desktop_logits = reference["onnx_logits"]
            require(np.array_equal(reference["targets"], [s[1] for s in samples]),
                    f"{identity}: desktop reference labels differ")
        archived_predictions = read_csv(archive_job / "device/results" / f"{identity}_predictions.csv")
        require(samples == [(r["path"], int(r["target"])) for r in archived_predictions]
                and np.array_equal(classes, [int(r["prediction"]) for r in archived_predictions]),
                f"{identity}: archived sample identities or predictions differ")
        for label, reference in (("previous_pi", old_logits), ("desktop_onnx", desktop_logits)):
            require(reference.shape == (COUNT, 6) and np.isfinite(reference).all()
                    and np.allclose(logits, reference, atol=2e-4, rtol=2e-4)
                    and np.array_equal(classes, reference.argmax(1)), f"{identity}: {label} FP32 mismatch")
            error = float(np.max(np.abs(logits-reference)))
            near(error, consistency["max_abs"][label], f"{identity}: {label} reported max error")
            max_logit_error[label] = max(max_logit_error[label], error)
        with (folder / "rails.csv").open(encoding="utf-8-sig", newline="") as stream:
            trace = csv.DictReader(stream)
            expected_columns = {"start_ns", "end_ns", "midpoint_ns", "rail_sum_w"}
            expected_columns.update(f"{rail}_{unit}" for rail in RAILS for unit in ("V", "A"))
            require(set(trace.fieldnames or ()) == expected_columns, f"{identity}: raw rail columns differ")
            count = sum(1 for _ in trace)
            require(count > 1, f"{identity}: empty rail trace")
            total_trace_samples += count
        row = by_job[identity]
        require(row["model_key"] == job["model_key"] and row["model"] == job["model"]
                and int(row["seed"]) == int(job["seed"]) and int(row["test_images"]) == COUNT
                and int(row["fp32_reference_prediction_mismatches"]) == 0,
                f"{identity}: runs.csv metadata differs")
        targets = np.asarray([s[1] for s in samples])
        raw_values = {
            "rail_mean_w": power["full"]["mean_w"],
            "rail_gross_mj_per_image": 1000*power["rail_j_per_image"],
            "rail_idle_w": power["idle"]["mean_w"],
            "rail_net_mj_per_image": 1000*power["idle_subtracted_rail_j_per_image"],
            "wall_ms_per_image": power["wall_ms_per_image"],
            "image_latency_ms": math.fsum(float(p["latency_ms"]) for p in predictions)/COUNT,
            "accuracy_pct": 100*int(np.count_nonzero(classes == targets))/COUNT,
            "macro_f1_pct": 100*result["metrics"]["macro_f1"],
        }
        for metric, value in raw_values.items():
            near(row[metric], value, f"{identity}: runs.csv {metric}")
        source_metric_values[identity] = raw_values
    report["raw_runs_verified"] = 50
    report["images_per_run"] = COUNT
    report["total_prediction_records_verified"] = 50*COUNT
    report["fp32_dtype_verified_runs"] = 50
    report["fp32_prediction_mismatches"] = 0
    report["max_abs_logit_error"] = max_logit_error
    report["raw_rail_samples"] = total_trace_samples

    independent_summary = []
    for summary in summaries:
        key = summary["model_key"]
        jobs = groups[key]
        require(summary["model"] == jobs[0]["model"] and int(summary["training_seeds"]) == 5
                and int(summary["measurements_per_seed"]) == 1
                and int(summary["test_images_per_measurement"]) == COUNT,
                f"{key}: summary metadata differs")
        output = {"model": summary["model"], "model_key": key, "seeds": sorted(SEEDS)}
        for metric in METRICS:
            values = [float(by_job[job["job_id"]][metric]) for job in jobs]
            require(all(math.isfinite(value) for value in values), f"{key}: non-finite {metric}")
            mean = math.fsum(values)/5
            sd = math.sqrt(math.fsum((value-mean)**2 for value in values)/4)
            near(statistics.stdev(values), sd, f"{key}: independent n-1 formula {metric}")
            near(summary[metric+"_mean"], mean, f"{key}: summary mean {metric}")
            near(summary[metric+"_sample_sd"], sd, f"{key}: summary sample SD {metric}")
            if metric in ("rail_mean_w", "rail_gross_mj_per_image"):
                output[metric+"_mean"] = mean
                output[metric+"_sample_sd"] = sd
        independent_summary.append(output)
    report["models_verified"] = 10
    report["sample_sd_denominator"] = 4
    report["independent_summary"] = independent_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=DEFAULT_BATCH)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--failure-capture", type=Path, default=DEFAULT_FAILURE_CAPTURE,
                        help="Original failure snapshot; its pre-recovery SHA256 is pinned")
    parser.add_argument("--original-partial-hashes", type=Path, default=DEFAULT_PARTIAL_HASHES,
                        help="Unchanged original 19-run inventory; defaults to work/original_partial_hashes.json")
    parser.add_argument("--recovery-journal", type=Path, default=DEFAULT_RECOVERY_JOURNAL,
                        help="Journal of preserved thermal failures and authorized resumptions")
    args = parser.parse_args()
    report = {"passed": False, "read_only": True, "local_only": True,
              "batch": str(args.batch), "archive": str(args.archive)}
    try:
        audit(args.batch, args.archive, report, failure_capture=args.failure_capture,
              original_partial=args.original_partial_hashes,
              recovery_journal=args.recovery_journal)
        report["passed"] = True
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
