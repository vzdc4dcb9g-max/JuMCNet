"""MFLCA scalar controls for the existing JuMCNet factory. No backbone changes."""
import torch
from src.models import create_model as original_model
from src.models.mobilevit_xxs_dfn import MFFMobileVitBlock

FIXED = {"fixed_05": 0.5, "fixed_10": 1.0}
GROUPS = (*FIXED, "shared")


class Follower(MFFMobileVitBlock):
    """Look up the owner's current Parameter even after .to() or EMA deepcopy."""
    @property
    def gamma(self):
        return self._alpha_owner.gamma


def blocks(model):
    result = []
    for i in (2, 3, 4):
        block, = [b for b in model.backbone.stages[i] if isinstance(b, MFFMobileVitBlock)]
        result.append(block)
    if model.rcaux_block is not result[1]:
        raise RuntimeError("Unexpected RCAux tap")
    return result


def check(model, group):
    bs = blocks(model)
    keys = [k for k in model.state_dict() if k.endswith(".gamma")]
    if group == "shared":
        if len(keys) != 1 or not bs[0].gamma.requires_grad or any(
                b.gamma is not bs[0].gamma for b in bs):
            raise RuntimeError("Shared alpha must have exactly one parameter and one EMA key")
    elif len(keys) != 3 or any(b.gamma.requires_grad or b.gamma.item() != FIXED[group] for b in bs):
        raise RuntimeError("Incorrect fixed alpha")
    return [b.gamma.item() for b in bs]


def create_model(model_config, num_classes, class_names=None):
    group = model_config["mflca_alpha"]
    if group not in GROUPS or model_config["model_name"] != "jumcnet":
        raise ValueError("Expected a JuMCNet alpha control")
    model = original_model(model_config, num_classes, class_names)
    bs = blocks(model)
    if any(type(b) is not MFFMobileVitBlock or b.gamma.shape != (1,)
           or b.gamma.item() != 0 for b in bs):
        raise RuntimeError("Expected three original zero-initialized scalars")
    if group in FIXED:
        for b in bs:
            value = torch.full_like(b.gamma, FIXED[group])
            del b.gamma
            b.register_buffer("gamma", value)
    else:
        # Register only in the first block. ModelEmaV3 visits every state_dict
        # key, so registering aliases would apply the EMA more than once.
        for b in bs[1:]:
            del b.gamma
            object.__setattr__(b, "_alpha_owner", bs[0])
            b.__class__ = Follower
    check(model, group)
    return model
