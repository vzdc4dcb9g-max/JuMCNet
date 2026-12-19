"""Two JuMCNet ablations. Keep the original factory and initialization of shared tensors."""
import torch
from src.models import create_model as original_model
from src.models.mobilevit_xxs_dfn import MFFMobileVitBlock, _mobilevit_local_global

GROUPS = ("no_local", "residual_add")


def blocks(model):
    result = []
    for stage in (2, 3, 4):
        b, = [layer for layer in model.backbone.stages[stage] if isinstance(layer, MFFMobileVitBlock)]
        result.append(b)
    if model.rcaux_block is not result[1]:
        raise RuntimeError("Stage 3 auxiliary tap changed")
    return result


class FusionControl(MFFMobileVitBlock):
    def forward(self, inputs):
        x, local, global_feat = _mobilevit_local_global(self.block, inputs)
        if self.capture_relations:
            self.last_local_feat = local
        if self.expose_global or self.capture_relations:
            self.last_global_feat = global_feat
        if self.control == 'no_local':
            # The local feature still feeds the Transformer and the Stage 3 auxiliary head.
            joint = self.global_fuse(global_feat)
        else:
            joint = self.local_fuse(self.local_align(local)) + self.global_fuse(global_feat)
        enhanced = self.mff_fusion(torch.cat((x, joint), dim=1))
        original = self.block.conv_fusion(torch.cat((x, global_feat), dim=1))
        if self.control == 'residual_add':
            return original + enhanced
        return original + self.gamma * (enhanced - original)


def validate(model, mode):
    layers = blocks(model)
    assert mode in GROUPS
    assert all(type(b) is FusionControl and b.control == mode for b in layers)
    assert all(hasattr(b,'global_fuse') and hasattr(b,'mff_fusion') for b in layers)
    assert all(hasattr(b,'local_align') == hasattr(b,'local_fuse') == (mode=='residual_add') for b in layers)
    assert all(hasattr(b,'gamma') == (mode=='no_local') for b in layers)
    if mode == 'no_local':
        assert len({id(b.gamma) for b in layers}) == 3
        assert all(b.gamma.shape==(1,) and b.gamma.requires_grad and torch.isfinite(b.gamma).all() for b in layers)
    return [float(b.gamma.detach().item()) for b in layers] if mode == 'no_local' else []


def create_model(model_config, num_classes, class_names=None):
    cfg = dict(model_config)
    mode = cfg.pop('mflca_control')
    if mode not in GROUPS or cfg['model_name']!='jumcnet' or cfg.get('mff_variant')!='default':
        raise ValueError('Unexpected ablation config')
    net = original_model(cfg, num_classes, class_names)
    for b in blocks(net):
        if type(b) is not MFFMobileVitBlock or b.gamma.shape != (1,):
            raise RuntimeError('Expected an unmodified JuMCNet fusion block')
        # Preserve the module identity used by RCAux and the EMA copy.
        b.__class__ = FusionControl
        b.control = mode
        if mode == 'no_local':
            del b.local_align
            del b.local_fuse
        else:
            del b.gamma
    validate(net,mode)
    return net
