"""Paired JuMCNet alpha ablations, with validation-only checkpoint selection."""
import csv
import hashlib
import io
import json
import math
import msvcrt
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil
import yaml

ROOT = Path(__file__).resolve().parent
PROJECT = Path("E:/vsCodeWorkspace/JujubeDefectBench")
REFERENCE = PROJECT / "runs/Jujube12000/jumcnet"
DATA = PROJECT / "dataSets/Jujube12000"
SPLITS = PROJECT / "splits/Jujube12000/split_seed_2222"
CONTROL = PROJECT / "outputs/Jujube12000/mflca_alpha_ablation_20261214"
SEEDS = (1111, 2222, 3333)
MODES = ("fixed_00",)
PLAN = [(name, seed) for name in MODES for seed in SEEDS]


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    for i in range(8):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == 7:
                raise
            time.sleep(.5)


def require(value, message):
    if not value:
        raise RuntimeError(message)


def config_path(group, seed):
    return ROOT / "configs" / group / f"seed_{seed}.yaml"


def output(group, seed):
    return ROOT / "runs" / group / f"seed_{seed}"


def prepare():
    previous = read(CONTROL / "plan.json")
    for p, h in previous["source_sha256"].items():
        if not Path(p).is_relative_to(CONTROL):
            require(digest(Path(p)) == h, f"Changed training source: {p}")
    manifest = {}
    for name, count in (("train", 8115), ("val", 1155), ("test", 2325)):
        file = SPLITS / (name + ".txt")
        records = file.read_text(encoding="utf-8-sig").splitlines()
        require(len(records) == count and all((DATA / line.split("\t")[0]).is_file()
                for line in records), f"Invalid {name} split")
        manifest[name] = digest(file)
    require(manifest == previous["split_sha256"], "Split differs from original alpha controls")
    config_hashes = {}
    for mode, seed in PLAN:
        config = load(REFERENCE / f"seed_{seed}/resolved_config.yaml")
        d, e, m = (config[k] for k in ("dataset", "experiment", "model"))
        require(config["train_seed"] == seed and d["split"]["seed"] == 2222 and
                Path(d["split"]["output_dir"]) == SPLITS and Path(d["data_root"]) == DATA
                and d["loader"]["persistent_workers"] == (seed == 2222), "Invalid reference split")
        require((e["epochs"], e["batch_size"], e["monitor"], e["monitor_mode"]) ==
                (200, 32, "macro_f1", "max") and m["model_name"] == "jumcnet"
                and m["ema"]["enabled"] and m["rcaux"]["enabled"] and not m["pretrained"]
                and (m["rcaux"]["num_codewords"], m["rcaux"]["max_weight"]) == (4, .15),
                "Reference differs from JuMCNet protocol")
        relative = f"configs/fixed_05/seed_{seed}.yaml"
        require(digest(CONTROL / relative) == previous["config_sha256"][relative], "Changed control")
        paired = load(CONTROL / relative)
        require(paired["model"].pop("mflca_alpha") == "fixed_05" and paired == config,
                "Other training settings differ from the paired control")
        # The 3333 loader change was requested before that seed began.
        if seed == 3333:
            require(d["loader"]["num_workers"] == 4 and d["loader"]["persistent_workers"] is False,
                    "Unexpected reference loader for 3333")
            d["loader"]["persistent_workers"] = True
        m["mflca_alpha"] = mode
        path = config_path(mode, seed)
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        require(load(path) == config, f"Changed configuration: {path}")
        config_hashes[path.relative_to(ROOT).as_posix()] = digest(path)
    sources = [PROJECT / "train.py", PROJECT / "test.py", *sorted((PROJECT/"src").rglob("*.py")),
               ROOT / "worker.py", ROOT / "alpha_model.py", ROOT / "run_queue.py"]
    plan = dict(dataset="Jujube12000", split_seed=2222, split_sha256=manifest, epochs=200,
                modes=dict(fixed_00=0.0),
                seeds=list(SEEDS), reference=str(REFERENCE), config_sha256=config_hashes,
                selection="first highest EMA validation Macro-F1, best.pth", test="CPU FP32",
                source_sha256={str(p):digest(p) for p in sources},
                jobs=[dict(group=g, seed=s, output=str(output(g,s))) for g,s in PLAN])
    plan_path = ROOT/"plan.json"
    if plan_path.exists():
        require(plan == read(plan_path), "Plan or model sources changed")
    else:
        save(plan_path, plan)
    return plan


def train_complete(folder):
    log = folder / "train.log"
    return log.is_file() and log.read_text(encoding="utf-8", errors="replace").rstrip().endswith(
        "Run test.py separately for test-set evaluation.")


def verify_train(mode, seed, folder):
    cfg = load(folder / "resolved_config.yaml")
    require(cfg["model"] == load(config_path(mode, seed))["model"] and
            cfg["train_seed"] == seed and cfg["device"] == "cuda", "Wrong training config")
    require(cfg["dataset"]["loader"] == load(config_path(mode,seed))["dataset"]["loader"],
            "Loader differs from the approved configuration")
    h = rows(folder/"train_history.csv")
    require([int(x["epoch"]) for x in h] == list(range(1,201))
            and all(x["weight_source"] == "ema" and math.isfinite(float(x["train_loss"]))
                    and 0 <= float(x["val_macro_f1"]) <= 1 for x in h), "Incomplete training")
    require(math.isclose(float(h[19]["train_rcaux_effective_weight"]), .15, abs_tol=1e-5),
            "RCAux schedule mismatch")
    best = max(h, key=lambda x: float(x["val_macro_f1"]))
    choice = read(folder / "val_checkpoint_compare.json")
    require(choice["best_epoch"] == int(best["epoch"]) and
            Path(choice["best_path"]) == folder/"checkpoints/best.pth" and
            (folder/"checkpoints/last.pth").is_file(), "Incorrect selected epoch")
    return best, h[-1]


def verify_test(mode, seed, folder, best, last):
    check = read(folder / "verified_checkpoint.json")
    m = read(folder / "test_metrics.json")
    require((check["seed"], check["group"], check["epoch"]) == (seed,mode,int(best["epoch"]))
            and math.isclose(check["val_f1"], float(best["val_macro_f1"]), abs_tol=1e-10)
            and m["train_seed"] == seed and m["training_auxiliary_stripped"] and
            Path(m["checkpoint"]) == folder/"checkpoints/best.pth", "Wrong test checkpoint")
    a = check["alpha_by_stage"]
    require(len(a) == 3 and len(set(a)) == 1 and math.isfinite(a[0]) and
            (mode == "fixed_00" and a == [0.0]*3), "Alpha mismatch")
    test = (SPLITS/"test.txt").read_text(encoding="utf-8-sig").splitlines()
    predictions = rows(folder/"test_predictions.csv")
    require(len(predictions) == len(test) == 2325, "Wrong prediction count")
    matrix = [[0]*6 for i in range(6)]
    for line, row in zip(test, predictions):
        image, label, _ = line.split("\t")
        pred = int(row["prediction"])
        require(Path(row["path"]) == DATA/image and int(row["target"]) == int(label)
                and 0 <= pred < 6, "Prediction order or label mismatch")
        matrix[int(label)][pred] += 1
    correct = sum(r[i] for i,r in enumerate(matrix))
    f1 = statistics.mean(2*r[i]/(sum(r)+sum(col[i] for col in matrix)) for i,r in enumerate(matrix))
    require(matrix == m["confusion_matrix"] and math.isclose(correct/len(test),m["accuracy"])
            and math.isclose(f1,m["macro_f1"]), "Test metric mismatch")
    return dict(group=mode, seed=seed, best_epoch=check["epoch"], alpha=a[0],
                val200_accuracy_pct=100*float(last["val_accuracy"]),
                val200_macro_f1_pct=100*float(last["val_macro_f1"]),
                test_accuracy_pct=100*correct/len(test), test_macro_f1_pct=100*f1,
                correct=correct, test_count=len(test), checkpoint_sha256=digest(folder/"checkpoints/best.pth"))


def summarize(reports):
    stats = []
    for group in MODES:
        batch = [r for r in reports if r["group"] == group]
        if len(batch) != len(SEEDS):
            continue
        record = dict(group=group, seeds=len(batch))
        for key in batch[0]:
            if key.endswith("_pct"):
                values = [r[key] for r in batch]
                record[key+"_mean"] = statistics.mean(values)
                record[key+"_sample_sd"] = statistics.stdev(values)
        stats.append(record)
    for filename, data in (("by_seed.csv", reports), ("summary.csv", stats)):
        if data:
            buf = io.StringIO(newline="")
            writer = csv.DictWriter(buf, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
            try:
                (ROOT/filename).write_text(buf.getvalue(), encoding="utf-8-sig", newline="")
            except PermissionError:
                print("CSV open elsewhere, see each result.json:", filename, flush=True)


def run(plan):
    jobs = [dict(j, status="queued") for j in plan["jobs"]]
    reports = []
    prior = read(ROOT/"status.json") if (ROOT/"status.json").is_file() else {}
    start = prior.get("started",now())

    def publish(stage, **extra):
        save(ROOT/"status.json",dict(stage=stage, started=start, updated=now(), queue_pid=os.getpid(),
             completed=len(reports), total=len(jobs), jobs=jobs, **extra))

    def launch(phase, job, folder):
        env = dict(os.environ, PYTHONHASHSEED=str(job["seed"]), PYTHONIOENCODING="utf-8",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
        if phase == "test":
            env.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
        cmd = [sys.executable, "-B", "-u", str(ROOT/"worker.py"), phase,
               str(config_path(job["group"], job["seed"])), str(folder)]
        logfile = folder/(phase+".log")
        with logfile.open("ab") as f:
            child = subprocess.Popen(cmd, cwd=PROJECT, env=env, stdout=f, stderr=subprocess.STDOUT,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
            job.update(status=phase, pid=child.pid, log=str(logfile))
            print(now(),phase,job["group"],job["seed"],child.pid,flush=True)
            while True:
                history = folder/"train_history.csv"
                if history.is_file():
                    job["epoch"] = len(rows(history))
                publish("running", active=job)
                try:
                    code = child.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    pass
            job["exit_code"] = code
            job.pop("pid")
            return code

    publish("preflight")
    with (ROOT/"preflight.log").open("ab") as stream:
        code = subprocess.call([sys.executable, "-B", "-u", str(ROOT/"worker.py"), "preflight"],
                               cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    if code != 0:
        publish("failed", error="Preflight failed; see preflight.log")
        raise RuntimeError("Preflight failed")
    publish("ready")
    for job in jobs:
        mode, seed = job["group"], job["seed"]
        folder = output(mode,seed)
        try:
            for name, h in plan["split_sha256"].items():
                require(digest(SPLITS/(name+".txt")) == h, "Split changed")
            for name,h in plan["source_sha256"].items():
                require(digest(Path(name)) == h, "Training code changed")
            cfg = config_path(mode,seed)
            require(digest(cfg)==plan["config_sha256"][cfg.relative_to(ROOT).as_posix()], "Config changed")
            if seed in (1111,2222) and (folder/"result.json").exists():
                best, last = verify_train(mode, seed, folder)
                report = verify_test(mode, seed, folder, best, last)
                require(report == read(folder/"result.json"), "Earlier result differs from stored predictions")
                prev = next((j for j in prior.get("jobs",[]) if j["seed"]==seed and j["status"]=="completed"),{})
                job.update(prev)
                reports.append(report)
                job.update(status="completed", epoch=200, best_epoch=int(best["epoch"]), result=report)
                continue
            job.update(started=now())
            if not train_complete(folder):
                for attempt in (1,2):
                    if folder.exists():
                        old = ROOT/"incomplete"/mode/(folder.name+"_"+str(time.time_ns()))
                        old.parent.mkdir(parents=True,exist_ok=True)
                        folder.rename(old)
                    folder.mkdir(parents=True)
                    job.update(attempt=attempt,epoch=0)
                    if launch("train",job,folder)==0:
                        break
                    if attempt==1:
                        time.sleep(15)
                require(job["exit_code"]==0 and train_complete(folder),"Training did not complete")
            best, last = verify_train(mode,seed,folder)
            job.update(epoch=200, best_epoch=int(best["epoch"]))
            if not (folder/"test_predictions.csv").exists() or not (folder/"confusion_matrix.csv").exists():
                require(launch("test",job,folder)==0,"Test failed")
            report = verify_test(mode,seed,folder,best,last)
            save(folder/"result.json",report)
            reports.append(report)
            job.update(status="completed",finished=now(),result=report)
            summarize(reports)
            publish("running")
        except Exception as error:
            job.update(status="failed", error=repr(error))
            publish("failed", active=job)
            raise
    publish("completed", finished=now())


if __name__ == "__main__":
    with (ROOT/"queue.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        for proc in psutil.process_iter(["cmdline","name"], ad_value=None):
            args = proc.info["cmdline"] or []
            if (proc.info["name"] or "").lower().startswith("python") and str(ROOT/"worker.py") in args:
                raise RuntimeError(f"An existing worker is running: {proc.pid}")
        current_plan = prepare()
        if sys.argv[1:] == ["--check"]:
            print("Verified paired configs, sources and splits for", len(PLAN), "JuMCNet jobs.")
        elif not sys.argv[1:]:
            run(current_plan)
        else:
            raise SystemExit("Use --check or no arguments")
