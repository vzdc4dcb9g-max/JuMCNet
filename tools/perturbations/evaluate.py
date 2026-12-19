"""Portable evaluation of the three reported perturbations using the project checkpoints."""
from pathlib import Path
import argparse
import hashlib
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from verify import CONDITIONS, PLAN, PROJECT, check, digest, load_samples, metrics, verify_job
sys.path.insert(0, str(PROJECT))

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import Compose
from src.config import load_yaml
from src.datasets import build_transforms
from src.models import create_model
from src.reproducibility import set_seed
from src.utils import resolve_eval_with_experts


def perturb(batch, records, condition):
    if condition == "linear_8":
        return (batch * 0.8).clamp(0, 1)
    if condition == "noise_0.02":
        result = []
        for image, r in zip(batch, records):
            seed = int(r["noise_seed_hex"], 16)
            generator = np.random.Generator(np.random.PCG64(seed))
            z = generator.standard_normal(tuple(image.shape), dtype=np.float32)
            result.append((image + torch.from_numpy(z) * 0.02).clamp_(0, 1))
        return torch.stack(result)
    check(condition == "defocus_1", condition)
    kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.float32) / 5
    src = batch.permute(0, 2, 3, 1).contiguous().numpy()
    dst = np.empty_like(src)
    for image, out in zip(src, dst):
        cv2.filter2D(image, -1, kernel, dst=out, borderType=cv2.BORDER_REFLECT_101)
    np.clip(dst, 0, 1, out=dst)
    return torch.from_numpy(dst).permute(0, 3, 1, 2).contiguous()


def batches(samples, conds, transform):
    before = Compose(transform.transforms[:-1])
    normalize = transform.transforms[-1]
    size = PLAN["batch_size"]
    hashes = {c: hashlib.sha256() for c in conds}
    for start in range(0, len(samples), size):
        sub = samples[start:start + size]
        images = []
        for r in sub:
            f = PROJECT / PLAN["dataset_root"] / r["path"]
            check(digest(f) == r["file_sha256"], f)
            with Image.open(f) as im:
                images.append(before(im.convert("RGB")))
        raw = torch.stack(images)
        for c in conds:
            prepared = normalize(perturb(raw, sub, c)).contiguous()
            hashes[c].update(memoryview(prepared.numpy()).cast("B"))
            yield c, prepared
    for c in conds:
        check(hashes[c].hexdigest() == PLAN["normalized_input_sha256"][c], c + " tensor hash")


def transform_from(cfg):
    tf = build_transforms(cfg["dataset"], cfg["experiment"])[1]
    check(str(tf) == PLAN["transform"], "transform mismatch")
    return tf


def predict(job, device, samples, conds, outdir):
    verify_job(job)
    seed, name = job["seed"], job["model"]
    set_seed(seed, deterministic=True)
    cp = PROJECT / job["checkpoint"]
    cfg = load_yaml(cp.parents[1] / "resolved_config.yaml")
    mc = cfg["model"]
    check(mc["model_name"] == name and cfg["train_seed"] == seed and not mc.get("pretrained"), cp)
    tf = transform_from(cfg)
    model = create_model(mc, num_classes=6, class_names=PLAN["classes"])
    # Only the local checkpoint with the archived file hash is loaded.
    ck = torch.load(cp, map_location="cpu", weights_only=False)
    check(ck.get("weight_source") == "ema" and ck["configs"]["train_seed"] == seed, cp)
    model.load_state_dict(ck["model_state"], strict=True)
    model.to(device)
    if hasattr(model, "set_inference_experts_enabled"):
        model.set_inference_experts_enabled(resolve_eval_with_experts(mc, None))
    if hasattr(model, "prepare_for_inference"):
        model.prepare_for_inference()
    model.eval()
    y = np.array([int(r["target"]) for r in samples], dtype=np.int8)
    scores = {c: [] for c in conds}
    with torch.inference_mode():
        for c, batch in batches(samples, conds, tf):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(batch.to(device))
            scores[c].append(logits.float())
        for c in conds:
            logits = torch.cat(scores[c], dim=0)
            check(logits.shape == (len(samples), 6) and torch.isfinite(logits).all(), c)
            probs = logits.softmax(dim=1).cpu().numpy()
            pred = logits.argmax(dim=1).cpu().numpy().astype(np.int8)
            correct, acc, f1 = metrics(y, pred)
            path = outdir / f"{name}_{seed}_{c}.npz"
            with path.open("xb") as fp:
                np.savez(fp, target=y, prediction=pred, probs=probs, model=name, seed=seed,
                         condition=c, input_sha256=PLAN["normalized_input_sha256"][c],
                         checkpoint_sha256=job["sha256"], accuracy_pct=acc, macro_f1_pct=f1)
            print(name, seed, c, correct, f"accuracy {acc:.6f}%   macro-F1 {f1:.6f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-only", action="store_true", help="Check original image and transformed tensor hashes.")
    parser.add_argument("--model", choices=PLAN["models"])
    parser.add_argument("--seed", choices=PLAN["seeds"], type=int)
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, help="New directory required for inference.")
    args = parser.parse_args()
    if not args.inputs_only and args.output is None:
        parser.error("Choose --inputs-only or provide a new --output directory.")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    samples = load_samples()
    conds = [args.condition] if args.condition else CONDITIONS
    jobs = [j for j in PLAN["jobs"] if (not args.model or j["model"] == args.model)
            and (not args.seed or j["seed"] == args.seed)]
    if args.inputs_only:
        cp = PROJECT / jobs[0]["checkpoint"]
        tf = transform_from(load_yaml(cp.parents[1] / "resolved_config.yaml"))
        for _ in batches(samples, conds, tf):
            pass
        print("Verified 2325 images and normalized tensors", conds)
        return
    check(args.device == "cpu" or torch.cuda.is_available(), "CUDA unavailable")
    args.output.mkdir(parents=True, exist_ok=False)
    for job in jobs:
        predict(job, args.device, samples, conds, args.output)


if __name__ == "__main__":
    main()
