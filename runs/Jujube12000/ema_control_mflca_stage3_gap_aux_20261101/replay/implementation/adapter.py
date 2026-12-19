"""Process-local registration and thin upstream entrypoint adapters.

No source files, running processes, or original results are changed.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from typing import Any

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
PROJECT_ROOT = Path(os.environ.get(
    "JUJUBE_SOURCE_ROOT", str(Path(__file__).resolve().parents[5])
)).resolve()
if not (PROJECT_ROOT / "src/models/mobilevit_xxs_dfn.py").is_file():
    raise FileNotFoundError(f"Invalid read-only source root: {PROJECT_ROOT}")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from src.models import model_factory as _factory
import src.models as _models
import src.losses as _losses
from gap_aux_model import MobileViTXXSEmaMflcaStage3GAPAux

MODEL_NAME = "mobilevit_xxs_ema_mflca_stage3_gap_aux"
REFERENCE_NAME = "jumcnet"
_original_create_model = _factory.create_model
_original_build_criterion = _losses.build_training_criterion


class Stage3GAPAuxiliaryLoss(_losses.RCAuxClassificationLoss):
    """Same schedule and two CE reductions as RCAux, without codebook metrics."""

    requires_rcaux = True  # Existing engine's scheduled auxiliary route only.
    requires_gap_aux = True

    def forward(self, logits, targets, rcaux_state=None):
        classification = self.cross_entropy(logits, targets)
        weight = self.effective_weight()
        if rcaux_state is None or weight <= 0.0:
            auxiliary = classification.detach() * 0.0
            total = classification
        else:
            if set(rcaux_state) != {"auxiliary_logits"}:
                raise KeyError("Plain GAP state must contain only auxiliary_logits")
            auxiliary = self.aux_cross_entropy(
                rcaux_state["auxiliary_logits"].float(), targets
            )
            total = classification + weight * auxiliary
        self.last_components = {
            "classification_loss": float(classification.detach().item()),
            "gap_aux_auxiliary_loss": float(auxiliary.detach().item()),
            "gap_aux_effective_weight": float(weight),
        }
        return total


def _mainline_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    # Exact options/defaults of the formal RCAux branch in model_factory.py.
    defaults = {
        "use_high_frequency": False, "use_mff": True,
        "use_stage2_mff": True, "use_stage3_mff": True, "use_stage4_mff": True,
        "use_tail_enhance": False, "use_local_eca": True,
        "use_stage2_local_eca": True, "use_stage3_local_eca": True,
        "use_stage4_local_eca": True,
    }
    kwargs = {key: bool(config.get(key, value)) for key, value in defaults.items()}
    for key, expected in defaults.items():
        if kwargs[key] != expected:
            raise ValueError(f"This fixed MFLCA control requires {key}={expected}")
    kwargs.update(tail_reduction=int(config.get("tail_reduction", 4)),
                  mff_variant=str(config.get("mff_variant", "default")),
                  eca_kernel=int(config.get("eca_kernel", 3)))
    return kwargs


def reference_config(config: dict[str, Any]) -> dict[str, Any]:
    reference = dict(config)
    reference["model_name"] = REFERENCE_NAME
    reference.pop("gap_aux", None)
    reference["rcaux"] = {
        "enabled": True, "reduced_channels": 48, "projection_dim": 64,
        "num_codewords": 4, "assignment_scale": 1.0,
        "max_weight": 0.15, "warmup_end_epoch": 20,
        "decay_start_epoch": 160, "end_epoch": 200,
    }
    return reference


def create_model(model_config: dict[str, Any], num_classes: int,
                 class_names: list[str] | None = None):
    if str(model_config["model_name"]) != MODEL_NAME:
        return _original_create_model(model_config, num_classes, class_names)
    if str(model_config.get("model_source", "custom")).lower() != "custom":
        raise ValueError("The isolated GAP model must have model_source: custom")
    if bool(model_config.get("pretrained", False)):
        raise ValueError("This control is fixed to training from scratch")
    gap = dict(model_config.get("gap_aux", {}))
    if not gap.get("enabled", False):
        raise ValueError("gap_aux.enabled must be true")
    if (int(gap.get("reduced_channels", 48)), int(gap.get("projection_dim", 64))) != (48, 64):
        raise ValueError("This control fixes auxiliary dimensions at 48 and 64")
    initial_cpu_rng = torch.get_rng_state()
    model = MobileViTXXSEmaMflcaStage3GAPAux(
        num_classes=num_classes, pretrained=False,
        dropout=float(model_config.get("dropout", 0.0)),
        reduced_channels=48, projection_dim=64, **_mainline_kwargs(model_config),
    )
    # Different head sizes otherwise consume different CPU random streams before
    # the DataLoader is first iterated. Obtain the formal RCAux post-init state
    # in a CPU-only fork, retain no reference module, and align the continuation.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(initial_cpu_rng)
        reference = _original_create_model(
            reference_config(model_config), num_classes, class_names
        )
        reference_post_init_rng = torch.get_rng_state()
        del reference
    torch.set_rng_state(reference_post_init_rng)
    return model


def build_training_criterion(experiment_config, model_config, dataset_config):
    if str(model_config["model_name"]) != MODEL_NAME:
        return _original_build_criterion(experiment_config, model_config, dataset_config)
    if float(experiment_config["label_smoothing"]) != 0.0:
        raise ValueError("This control requires unsmoothed CE for both branches")
    for key, value in model_config.items():
        if key not in {"ema", "gap_aux"} and isinstance(value, dict) and value.get("enabled", False):
            raise ValueError(f"Additional enabled objective/strategy is unsupported: {key}")
    gap = dict(model_config["gap_aux"])
    schedule = {"max_weight": float(gap.get("max_weight", 0.15)),
                "warmup_end_epoch": int(gap.get("warmup_end_epoch", 20)),
                "decay_start_epoch": int(gap.get("decay_start_epoch", 160)),
                "end_epoch": int(gap.get("end_epoch", 200))}
    if schedule != dict(max_weight=0.15, warmup_end_epoch=20,
                        decay_start_epoch=160, end_epoch=200):
        raise ValueError("This control requires the formal 0.15 / 20 / 160 / 200 schedule")
    return Stage3GAPAuxiliaryLoss(label_smoothing=0.0, **schedule)


def install() -> None:
    """Register only in this Python process; call before importing evaluators."""
    _factory.create_model = create_model
    _models.create_model = create_model
    _losses.build_training_criterion = build_training_criterion


def load_upstream_entrypoint(entry: str):
    if entry not in {"train", "test"}:
        raise ValueError("Only upstream train/test entrypoints are supported")
    source = PROJECT_ROOT / f"{entry}.py"
    spec = importlib.util.spec_from_file_location(f"gap_aux_upstream_{entry}", source)
    if spec is None or spec.loader is None:
        raise ImportError(str(source))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.create_model = create_model
    if entry == "train":
        module.build_training_criterion = build_training_criterion
        original_train_one_epoch = module.train_one_epoch
        original_append_history = module.append_history
        latest_auxiliary_metrics: dict[str, float] = {}

        def train_one_epoch(*args, **kwargs):
            metrics = original_train_one_epoch(*args, **kwargs)
            latest_auxiliary_metrics.clear()
            latest_auxiliary_metrics.update({
                key: float(value) for key, value in metrics.items()
                if key.startswith("gap_aux_")
            })
            return metrics

        def append_history(path, row):
            # The original trainer logs a fixed set of known auxiliary names.
            # Add our actual epoch averages, without fabricating RCAux fields.
            row = dict(row)
            row.update({f"train_{key}": value
                        for key, value in latest_auxiliary_metrics.items()})
            original_append_history(path, row)
            if latest_auxiliary_metrics:
                print("gap_aux_loss="
                      f"{latest_auxiliary_metrics['gap_aux_auxiliary_loss']:.6f} "
                      "gap_aux_weight="
                      f"{latest_auxiliary_metrics['gap_aux_effective_weight']:.6f}",
                      flush=True)

        module.train_one_epoch = train_one_epoch
        module.append_history = append_history
    return module
