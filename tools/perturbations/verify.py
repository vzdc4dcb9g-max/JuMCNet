"""Validate the Table 5 archive from raw predictions. This script does not write files."""
from pathlib import Path
import csv
import hashlib
import json
import os
import statistics
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("JUMCNET_ROOT", HERE.parents[1])).resolve()
CONFIG = PROJECT / "configs/experiments/perturbations"
RESULTS = PROJECT / "runs/Jujube12000/perturbations"
PLAN = json.loads((CONFIG / "protocol.json").read_bytes())
CONDITIONS = tuple(PLAN["conditions"])


def check(ok, context):
    if not ok:
        raise ValueError(context)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def load_samples():
    path = CONFIG / "samples.csv"
    split = PROJECT / PLAN["split"]
    check(digest(path) == PLAN["samples_sha256"], path)
    check(digest(split) == PLAN["split_sha256"], split)
    samples = rows(path)
    items = [l.split("\t") for l in split.read_text(encoding="utf-8-sig").splitlines()]
    check(len(samples) == len(items) == 2325, "sample count")
    for i, (r, fields) in enumerate(zip(samples, items)):
        check(int(r["index"]) == i and [r["path"], r["target"], r["label"]] == fields, i)
        token = hashlib.sha256(("JuMCNet/20261214/" + r["path"]).encode()).digest()[:8]
        check(int(r["noise_seed_hex"], 16) == int.from_bytes(token, "little"), r["path"])
    return samples


def verify_job(job):
    cp = PROJECT / job["checkpoint"]
    for f, key in [(cp, "sha256"), (cp.parents[1] / "resolved_config.yaml", "config_sha256"),
                   (cp.parents[1] / "test_predictions.csv", "archive_sha256")]:
        check(digest(f) == job[key], f)


def metrics(y, pred):
    cm = np.bincount(6 * y.astype(int) + pred.astype(int), minlength=36).reshape(6, 6)
    tp = cm.diagonal()
    acc = 100.0 * tp.sum() / cm.sum()
    f1 = 100.0 * (2 * tp / (cm.sum(axis=0) + cm.sum(axis=1))).mean()
    return int(tp.sum()), float(acc), float(f1)


def load_predictions(record, samples, job):
    p = PROJECT / record["path"]
    c = record["condition"]
    check(digest(p) == record["sha256"], p)
    if p.suffix == ".csv":
        data = rows(p)
        check(len(data) == len(samples) and c == "noise_0.02", p)
        for r, ref in zip(data, samples):
            check(all(r[k] == ref[k] for k in ("index", "path", "target", "prior_overlap_flag")), p)
            check(all(r[k] == record[k] for k in ("model", "condition", "seed")), p)
            check(int(r["correct"]) == (r["target"] == r["prediction"]), p)
        pred = np.array([int(r["prediction"]) for r in data])
        probs = np.array([[float(r["p_" + k]) for k in PLAN["classes"]] for r in data])
    else:
        with np.load(p, allow_pickle=False) as data:
            check(str(data["condition"]) == c and str(data["model"]) == job["model"], p)
            check(int(data["seed"]) == job["seed"] and str(data["checkpoint_sha256"]) == job["sha256"], p)
            check(str(data["plan_sha256"]) == PLAN["original_plan_sha256"][c], p)
            check(str(data["input_sha256"]) == PLAN["normalized_input_sha256"][c], p)
            check(np.array_equal(data["target"], [int(r["target"]) for r in samples]), p)
            pred, probs = data["prediction"], data["probs"]
    check(pred.shape == (2325,) and int(pred.min()) >= 0 and int(pred.max()) < 6, p)
    check(probs.shape == (2325, 6) and np.isfinite(probs).all(), p)
    check(np.allclose(probs.sum(axis=1), 1.0, atol=1e-5) and np.array_equal(probs.argmax(1), pred), p)
    return pred


def main():
    samples = load_samples()
    y = np.array([int(r["target"]) for r in samples])
    jobs = {(j["model"], j["seed"]): j for j in PLAN["jobs"]}
    check(len(jobs) == 55, "expected 55 archives")
    for job in jobs.values():
        verify_job(job)
    values = {}
    for r in rows(RESULTS / "per_seed.csv"):
        key = (r["model"], int(r["seed"]))
        pred = load_predictions(r, samples, jobs[key])
        correct, acc, f1 = metrics(y, pred)
        check(correct == int(r["correct"]) and int(r["n"]) == len(y), key)
        check(abs(acc - float(r["accuracy_pct"])) < 1e-7 and abs(f1 - float(r["macro_f1_pct"])) < 1e-7, key)
        run = (*key, r["condition"])
        check(run not in values, run)
        values[run] = (acc, f1)
    check(set(values) == {(*key, c) for key in jobs for c in CONDITIONS}, "missing condition")
    verified = set()
    for row in rows(RESULTS / "table5.csv"):
        model, c = row["model"], row["condition"]
        for i, what in enumerate(("accuracy_pct", "macro_f1_pct")):
            nums = [values[model, s, c][i] for s in PLAN["seeds"]]
            for suffix, fn in [("_mean", statistics.mean), ("_sample_sd", statistics.stdev)]:
                check(f"{fn(nums):.2f}" == row[what + suffix], (model, c, what, suffix))
            verified.add((model, c, what))
    check(len(verified) == 66 and len(values) == 165, "Table 5 coverage")
    print("Verified 55 checkpoint files, 165 evaluations, 383625 predictions and 66 mean/SD pairs.")


if __name__ == "__main__":
    main()
