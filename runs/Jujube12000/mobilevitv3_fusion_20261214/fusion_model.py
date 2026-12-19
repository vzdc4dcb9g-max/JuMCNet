"""JuMCNet with the fusion rule from MobileViTv3 (arXiv:2209.15159, Fig. 2a).
Only the fusion is replaced. The original local convolution, LocalECA,
Transformer, Stage 3 RCAux, widths and classifier are unchanged.
"""
import torch
from torch import nn
from src.models import create_model as original_model
from src.models.mobilevit_xxs_dfn import MFFMobileVitBlock, _mobilevit_local_global

V3 = "mobilevitv3_fusion"
FULL = "mflca"
GROUPS = (V3, FULL)
SHAPES = ((64, 48), (80, 64), (96, 80))
OLD = ("gamma", "local_align", "local_fuse", "global_fuse", "mff_fusion")


def blocks(model):
    layers = []
    for stage in (2, 3, 4):
        b, = [m for m in model.backbone.stages[stage] if isinstance(m, MFFMobileVitBlock)]
        layers.append(b)
    if model.rcaux_block is not layers[1]:
        raise RuntimeError("Stage 3 RCAux must reference the Stage 3 backbone block")
    return layers


class V3Fusion(MFFMobileVitBlock):
    def forward(self, inputs):
        shortcut, local, global_feat = _mobilevit_local_global(self.block, inputs)
        if self.capture_relations:
            self.last_local_feat = local
        if self.expose_global or self.capture_relations:
            self.last_global_feat = global_feat
        return shortcut + self.v3_fusion(torch.cat((local, global_feat), dim=1))


def validate(model, mode):
    assert mode in GROUPS
    alpha = []
    for b, (local_c, out_c) in zip(blocks(model), SHAPES):
        assert b.block.conv_1x1.out_channels == local_c and b.out_channels == out_c
        assert isinstance(b.block.conv_kxk, nn.Sequential) and len(b.block.conv_kxk) == 2
        if mode == V3:
            assert type(b) is V3Fusion
            assert not any(hasattr(b,k) for k in OLD) and not hasattr(b.block,"conv_fusion")
            conv, norm, act = b.v3_fusion
            assert conv.weight.shape == (out_c, local_c+out_c, 1, 1) and conv.bias is None
            assert isinstance(norm,nn.BatchNorm2d) and isinstance(act,nn.SiLU)
        else:
            assert type(b) is MFFMobileVitBlock and not hasattr(b,'v3_fusion')
            assert all(hasattr(b,k) for k in OLD) and b.block.conv_fusion is not None
            assert b.gamma.shape==(1,) and b.gamma.requires_grad and torch.isfinite(b.gamma).all()
            alpha.append(b.gamma.detach().item())
    return alpha


def create_model(model_config, num_classes, class_names=None):
    cfg = dict(model_config)
    mode = cfg.pop("mflca_control")
    if mode not in GROUPS or cfg["model_name"]!="jumcnet" or cfg.get("mff_variant")!="default":
        raise ValueError("Unexpected fusion comparison configuration")
    if not cfg['use_local_eca'] or not cfg['rcaux']['enabled']:
        raise ValueError("LocalECA and RCAux are required")
    net = original_model(cfg, num_classes, class_names)
    if mode == V3:
        # Keep the shared initialization and the subsequent CPU RNG stream identical.
        with torch.random.fork_rng(devices=[]):
            for b in blocks(net):
                local_c = b.block.conv_1x1.out_channels
                out_c = b.out_channels
                b.__class__ = V3Fusion
                for name in OLD:
                    delattr(b, name)
                del b.block.conv_fusion
                b.v3_fusion = nn.Sequential(
                    nn.Conv2d(local_c + out_c, out_c, 1, bias=False),
                    nn.BatchNorm2d(out_c), nn.SiLU(inplace=True))
    validate(net, mode)
    return net
