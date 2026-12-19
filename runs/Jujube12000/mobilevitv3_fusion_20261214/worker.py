"""Use the project's original train.py/test.py with the isolated MFLCA factory."""
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(PROJECT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def validate_best(folder, config):
    import torch
    from fusion_model import create_model, validate, blocks
    ck = torch.load(folder / "checkpoints/best.pth", map_location="cpu", weights_only=False)
    group = config["model"]["mflca_control"]
    if (ck["weight_source"] != "ema" or ck["configs"]["train_seed"] != config["train_seed"]
            or ck["configs"]["model"] != config["model"]):
        raise RuntimeError("Unexpected best checkpoint")
    model = create_model(config["model"], 6, config["dataset"]["class_names"])
    model.load_state_dict(ck["model_state"], strict=True)
    alpha = validate(model, group)
    if not all(torch.isfinite(v).all() for v in model.state_dict().values() if torch.is_floating_point(v)):
        raise ValueError("Non-finite weights")
    print("Selected validation epoch:", ck["epoch"], "alpha:", alpha, flush=True)
    return dict(epoch=ck["epoch"], source=ck["weight_source"], val_f1=ck["best_metric"],
                seed=config["train_seed"], group=group, alpha_by_stage=alpha,
                registered_local_keys=[k for k in ck["model_state"] if k.endswith((".local_align.weight", ".local_fuse.weight"))],
                registered_v3_keys=[k for k in ck["model_state"] if k.endswith(".v3_fusion.0.weight")],
                registered_gamma_keys=[k for k in ck["model_state"] if k.endswith(".gamma")])


def main():
    import torch
    from src.config import load_yaml
    from fusion_model import create_model
    if sys.argv[1:] == ["preflight"]:
        from verify_controls import verify
        return verify()
    mode, path, output = sys.argv[1:]
    config = load_yaml(path)
    folder = Path(output).resolve()
    group = config["model"]["mflca_control"]
    if (mode not in ("train", "test") or group not in ('mobilevitv3_fusion',)
            or folder.parent != HERE / group
            or folder.name != f"seed_{int(config['train_seed'])}"):
        raise ValueError("Unexpected mode or output path")
    if (mode == "train") != torch.cuda.is_available():
        raise RuntimeError("Expected CUDA training and CPU FP32 testing")
    source = PROJECT / (mode + ".py")
    spec = importlib.util.spec_from_file_location("jumcnet_" + mode, source)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    entry.create_model = create_model
    args = [str(source), "--resolved-config", path, "--output-dir", output]
    if mode == "test":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
        checkpoint = validate_best(folder, config)
        (folder/"verified_checkpoint.json").write_text(json.dumps(checkpoint,indent=2), encoding="utf-8")
        args += ["--checkpoint", str(folder/"checkpoints/best.pth")]
    print(mode, config["model"]["mflca_control"], "seed", config["train_seed"], flush=True)
    sys.argv = args
    entry.main()


if __name__ == "__main__":
    main()
