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
    from alpha_model import create_model, check, blocks
    ck = torch.load(folder / "checkpoints/best.pth", map_location="cpu", weights_only=False)
    group = config["model"]["mflca_alpha"]
    if (ck["weight_source"] != "ema" or ck["configs"]["train_seed"] != config["train_seed"]
            or ck["configs"]["model"] != config["model"]):
        raise RuntimeError("Unexpected best checkpoint")
    model = create_model(config["model"], 6, config["dataset"]["class_names"])
    model.load_state_dict(ck["model_state"], strict=True)
    alpha = check(model, group)
    if not all(torch.isfinite(b.gamma).all() for b in blocks(model)):
        raise ValueError("Non-finite alpha")
    print("Selected validation epoch:", ck["epoch"], "alpha:", alpha, flush=True)
    return dict(epoch=ck["epoch"], source=ck["weight_source"], val_f1=ck["best_metric"],
                seed=config["train_seed"], group=group, alpha_by_stage=alpha,
                registered_gamma_keys=[k for k in ck["model_state"] if k.endswith(".gamma")])


def preflight():
    from copy import deepcopy
    import torch
    from timm.utils import ModelEmaV3
    from src.config import load_yaml
    from src.reproducibility import set_seed
    from alpha_model import create_model, original_model, blocks, check, GROUPS, FIXED
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    base = load_yaml(PROJECT / "runs/Jujube12000/jumcnet/seed_1111/resolved_config.yaml")
    labels = base["dataset"]["class_names"]
    set_seed(1111)
    torch.set_num_threads(2)
    x = torch.randn(2, 3, 224, 224, device="cuda")
    reference = original_model(base["model"], 6, labels).cuda().eval()
    for group in GROUPS:
        cfg = dict(base["model"], mflca_alpha=group)
        model = create_model(cfg, 6, labels).cuda().eval()
        expected = FIXED.get(group, 0.)
        state = reference.state_dict()
        for k in list(state):
            if k.endswith(".gamma"):
                state[k].fill_(expected)
                if group == "shared" and k not in model.state_dict():
                    del state[k]
        model.load_state_dict(state, strict=True)
        assert check(model, group) == [expected]*3
        ref_y = reference(x)
        static, actual, hooks = [], [], []
        for b in blocks(model):
            assert b.gamma.item() == 0 and not b.gamma.requires_grad
            assert 'gamma' in dict(b.named_buffers()) and 'gamma' not in dict(b.named_parameters())
            hooks.append(b.block.conv_fusion.register_forward_hook(lambda m, a, t: static.append(t.detach())))
            hooks.append(b.register_forward_hook(lambda m, a, t: actual.append(t.detach())))
        y = model(x)
        for hook in hooks:
            hook.remove()
        assert len(static) == len(actual) == 3
        for branch, result in zip(static, actual):
            torch.testing.assert_close(branch, result, atol=0, rtol=0)
        print("Stages 2, 3, 4: frozen alpha=0, outputs exactly match static fusion", flush=True)
        torch.testing.assert_close(ref_y, y, atol=0, rtol=0)
        y.sum().backward()
        for b in blocks(model):
            assert all(p.grad is None or torch.count_nonzero(p.grad).item() == 0 for p in b.mff_fusion.parameters())
            assert any(p.grad is not None and torch.count_nonzero(p.grad).item() > 0 for p in b.block.conv_fusion.parameters())
        ema = ModelEmaV3(model, decay=.5, device=torch.device("cuda:0"), foreach=True)
        check(ema.module, group)
        assert blocks(model)[0].gamma is not blocks(ema.module)[0].gamma
        if group == "shared":
            param = blocks(model)[0].gamma
            assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
            # Match accumulated derivatives in float64 on CPU, without GPU
            # kernel reduction order affecting two separate backward passes.
            ref64 = deepcopy(reference).cpu().double()
            shared64 = deepcopy(model).cpu().double()
            cpu_x = x.cpu().double()
            grads = torch.autograd.grad(ref64(cpu_x).sum(), [b.gamma for b in blocks(ref64)])
            combined, = torch.autograd.grad(shared64(cpu_x).sum(), [blocks(shared64)[0].gamma])
            torch.testing.assert_close(combined, sum(grads), atol=1e-10, rtol=1e-10)
            print("Per-stage gradients:", [g.item() for g in grads], "shared:", combined.item())
            with torch.no_grad():
                param.fill_(.25)
        ema.update(model, step=2)
        assert check(ema.module, group) == [FIXED.get(group, .125)]*3
        restored = create_model(cfg, 6, labels)
        restored.load_state_dict(ema.module.state_dict(), strict=True)
        assert check(restored, group) == [FIXED.get(group, .125)]*3
        model.train()
        with torch.no_grad():
            logits, aux = model(x, return_rcaux=True)
        assert logits.shape == (2,6) and aux
        print(group, "OK: forward, gradients, EMA, reload, RCAux", flush=True)
    print("preflight passed", torch.cuda.get_device_name(0), flush=True)


def main():
    import torch
    from src.config import load_yaml
    from alpha_model import create_model
    if sys.argv[1:] == ["preflight"]:
        return preflight()
    mode, path, output = sys.argv[1:]
    config = load_yaml(path)
    folder = Path(output).resolve()
    group = config["model"]["mflca_alpha"]
    if (mode not in ("train", "test") or group not in ('fixed_00',)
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
    print(mode, config["model"]["mflca_alpha"], "seed", config["train_seed"], flush=True)
    sys.argv = args
    entry.main()


if __name__ == "__main__":
    main()
