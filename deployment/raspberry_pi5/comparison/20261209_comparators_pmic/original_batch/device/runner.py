"""Record Pi 5 PMIC telemetry for one fixed window per comparator checkpoint."""
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from legacy_meter import EXPECTED_RAILS, PERIOD_NS, dump, read_json, read_rails, window_stats


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
RUNS = OUT / "runs"
SEEDS = {1111, 2222, 3333, 4444, 5555}


def progress(status, completed, current=None, **extra):
    dump(OUT / "progress.json", dict(status=status, completed=completed, current=current, total=50,
                                     updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra))


def summarize_run(folder, job, points):
    windows = read_json(folder / "power_windows.json")
    inference = read_json(folder / "result.json")
    if (inference["test_count"] != 2325 or inference["model_sha256"] != job["model_sha256"]
            or inference["checkpoint_sha256"] != job["checkpoint_sha256"]):
        raise ValueError("Inference evidence does not match the registered checkpoint")
    if windows["idle"][1] >= windows["full"][0]:
        raise ValueError("Idle and end-to-end intervals overlap")
    idle = window_stats(points, *windows["idle"])
    full = window_stats(points, *windows["full"])
    if idle["seconds"] < 29.99:
        raise ValueError("Incomplete idle interval")
    n = inference["test_count"]
    record = dict(run=job["job_id"], job_id=job["job_id"], seed=job["seed"],
                  model_key=job["model_key"], model=job["model"], test_images=n,
                  rails=sorted(EXPECTED_RAILS), idle=idle, full=full,
                  rail_j_per_image=full["joules"]/n, wall_ms_per_image=1000*full["seconds"]/n,
                  idle_subtracted_rail_j_per_image=(full["joules"]-idle["mean_w"]*full["seconds"])/n,
                  model_sha256=job["model_sha256"], checkpoint_sha256=job["checkpoint_sha256"])
    dump(folder / "power.json", record)
    return record


def measure(folder, job, lock_fd):
    folder.mkdir()
    points = []
    names = sorted(EXPECTED_RAILS)
    with (folder / "worker.log").open("x", buffering=1) as log, (folder / "rails.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["start_ns","end_ns","midpoint_ns","rail_sum_w"] +
                        [f"{rail}_{unit}" for rail in names for unit in ("V","A")])
        deadline = time.perf_counter_ns()
        worker = None
        try:
            while True:
                begin, end, rails, _ = read_rails()
                mid = (begin+end)//2
                watts = sum(v*i for v,i in rails.values())
                points.append((mid, watts))
                writer.writerow([begin,end,mid,watts]+[value for rail in names for value in rails[rail]])
                stream.flush()
                if worker is None:
                    worker = subprocess.Popen([sys.executable, "-B", "-u", str(HERE/"device_infer.py"),
                                               job["job_id"], str(folder)], stdout=log, stderr=subprocess.STDOUT,
                                              pass_fds=(lock_fd,), cwd=HERE)
                if worker.poll() is not None:
                    if worker.returncode:
                        raise RuntimeError(f"Inference process exited {worker.returncode}; see {folder.name}/worker.log")
                    break
                deadline = max(deadline+PERIOD_NS, time.perf_counter_ns())
                time.sleep(max(0,(deadline-time.perf_counter_ns())/1e9))
        finally:
            if worker is not None and worker.poll() is None:
                worker.terminate()
                worker.wait(timeout=30)
    return summarize_run(folder, job, points)


def restore(folder, job):
    if (folder/"power.json").is_file():
        record = read_json(folder/"power.json")
        if record["job_id"] != job["job_id"] or record["model_sha256"] != job["model_sha256"] or record["test_images"] != 2325:
            raise ValueError(f"Conflicting completed record for {job['job_id']}")
        return record
    if all((folder / f).is_file() for f in ("rails.csv","result.json","power_windows.json","predictions.csv","logits.npy")):
        try:
            with (folder/"rails.csv").open(newline="") as stream:
                points = [(int(row["midpoint_ns"]),float(row["rail_sum_w"])) for row in csv.DictReader(stream)]
            return summarize_run(folder, job, points)
        except (OSError, ValueError, KeyError, TypeError, IndexError, csv.Error):
            pass
    retired = OUT / "incomplete_attempts"
    retired.mkdir(exist_ok=True)
    folder.rename(retired / f"{folder.name}_{time.time_ns()}")
    return None


def main():
    OUT.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    with (HERE/"run.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = []
        current = None
        try:
            manifest = read_json(HERE/"manifest.json")
            jobs = manifest["jobs"]
            models = set(job["model_key"] for job in jobs)
            if (len(jobs) != 50 or len(models) != 10 or len({j["job_id"] for j in jobs}) != 50
                    or {(j["model_key"],int(j["seed"])) for j in jobs} != {(m,s) for m in models for s in SEEDS}):
                raise ValueError("Expected exactly 10 distinct models and five distinct seeds per model")
            if shutil.disk_usage(OUT).free < 1024**3:
                raise OSError("Insufficient free space for evidence")
            progress("checking_assets", completed)
            _, _, rails, raw = read_rails()
            if not (OUT/"protocol.json").exists():
                (OUT/"initial_pmic_readout.txt").write_text(raw)
                dump(OUT/"protocol.json",dict(rails=sorted(rails),target_hz=4,
                     boundary="12 matched PMIC rails, full test-image processing wall time",
                     integration="Midpoint timestamp; interpolate power to exact window bounds; trapezoidal integration",
                     n_test=2325, idle_seconds=30, training_seeds=sorted(SEEDS), measurements_per_seed=1,
                     warmup=100, pure_iterations=500, validation_inputs=48))
            for job in jobs:
                current = job["job_id"]
                folder = RUNS/current
                progress("running", completed, current)
                record = restore(folder, job) if folder.exists() else None
                if record is None:
                    record = measure(folder, job, lock.fileno())
                completed.append(current)
                print(json.dumps(dict(job=current,count=len(completed),mean_w=record["full"]["mean_w"],
                                      mj_per_image=record["rail_j_per_image"]*1000)), flush=True)
            progress("completed", completed)
        except BaseException as exc:
            progress("error", completed, current, error=str(exc), traceback=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
