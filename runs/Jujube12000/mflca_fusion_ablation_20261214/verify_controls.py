"""Check both interventions on synthetic CPU data before the queue is armed."""
import hashlib
import json
from worker import HERE, PROJECT


def verify():
    import torch
    from torch.nn.functional import cross_entropy
    from timm.utils import ModelEmaV3
    from src.config import load_yaml
    from src.reproducibility import set_seed
    from fusion_model import create_model, original_model, blocks, validate, GROUPS
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    base=load_yaml(PROJECT/'runs/Jujube12000/jumcnet/seed_1111/resolved_config.yaml')
    labels=base['dataset']['class_names']
    set_seed(1111)
    reference=original_model(base['model'],6,labels).eval()
    state={k:v.clone() for k,v in reference.state_dict().items()}
    x=torch.randn(2,3,224,224)
    y=torch.tensor([1,4])
    report={}
    for mode in GROUPS:
        set_seed(1111)
        cfg=dict(base['model'],mflca_control=mode)
        net=create_model(cfg,6,labels).eval()
        initial=validate(net,mode)
        no_local=mode=='no_local'
        assert initial==([0.]*3 if no_local else [])
        original_keys=set(state)
        current=net.state_dict()
        removed=sorted(original_keys-set(current))
        assert len(removed)==(6 if no_local else 3)
        suffix=('.local_align.weight','.local_fuse.weight') if no_local else ('.gamma',)
        assert all(k.endswith(suffix) for k in removed)
        assert sum(k.endswith('.gamma') for k in current)==(3 if no_local else 0)
        assert sum(k.endswith(('.local_align.weight','.local_fuse.weight')) for k in current)==(0 if no_local else 6)
        assert all(torch.equal(v,state[k]) for k,v in current.items())
        handles=[]
        outputs={}
        def record(key):
            def hook(_mod,_args,out):
                outputs[key]=out.detach().clone()
            return hook
        with torch.no_grad():
            for i,(b,ref) in enumerate(zip(blocks(net),blocks(reference))):
                if no_local:
                    ref.local_fuse.weight.zero_()
                    ref.gamma.fill_((.2,-.3,.6)[i])
                    b.gamma.copy_(ref.gamma)
                for tag,mod in [('s',b.block.conv_fusion),('e',b.mff_fusion),('y',b)]:
                    handles.append(mod.register_forward_hook(record((i,tag))))
            out=net(x)
            assert out.shape==(2,6) and torch.isfinite(out).all()
            for i,b in enumerate(blocks(net)):
                s,e=outputs[i,'s'],outputs[i,'e']
                expected=s+b.gamma*(e-s) if no_local else s+e
                torch.testing.assert_close(outputs[i,'y'],expected,atol=0,rtol=0)
            if no_local:
                torch.testing.assert_close(out,reference(x),atol=0,rtol=0)
                for b in blocks(net):
                    b.gamma.zero_()
        for handle in handles:
            handle.remove()
        ema=ModelEmaV3(net,decay=.9998,device=torch.device('cpu'),foreach=True)
        validate(ema.module,mode)
        net.train()
        pred,aux=net(x,return_rcaux=True)
        loss=cross_entropy(pred,y)+.15*cross_entropy(aux['auxiliary_logits'],y)
        loss.backward()
        checked=[net.rcaux_head.codewords]+[b.gamma if no_local else b.local_fuse.weight for b in blocks(net)]
        assert all(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0 for v in checked)
        ema.update(net,step=1)
        restored=create_model(cfg,6,labels).eval()
        restored.load_state_dict(ema.module.state_dict(),strict=True)
        validate(restored,mode)
        with torch.no_grad():
            before=ema.module.eval()(x)
            after=restored.prepare_for_inference()(x)
            torch.testing.assert_close(before,after,atol=0,rtol=0)
        report[mode]=dict(removed=removed,shared_tensors_equal=len(current),
                          fusion_formula_checks=3,aux_gradient=True,ema_reload_and_strip=True)
        print(mode, 'OK: matched initialization, fusion, auxiliary gradients, EMA, strict test reload, stripped inference')
    report.update(device='cpu',input='synthetic only',passed=True,
        sha256={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest()
        for f in ['fusion_model.py','worker.py','verify_controls.py']})
    (HERE/'preflight.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
