"""Verify the fusion operator, matched initialization, train and deploy behavior on CPU."""
import copy
import hashlib
import json
from worker import HERE, PROJECT


def verify():
    import torch
    from torch.nn.functional import cross_entropy
    from timm.utils import ModelEmaV3
    import thop
    from src.config import load_yaml
    from src.reproducibility import set_seed
    from fusion_model import create_model, original_model, blocks, validate, GROUPS, V3, FULL
    assert not torch.cuda.is_available()
    torch.set_num_threads(3)
    base=load_yaml(PROJECT/'runs/Jujube12000/jumcnet/seed_1111/resolved_config.yaml')
    labels=base['dataset']['class_names']
    set_seed(1111)
    reference=original_model(base['model'],6,labels).eval()
    rng=torch.get_rng_state()
    state=reference.state_dict()
    x=torch.randn(2,3,224,224)
    y=torch.tensor([1,4])
    report={}
    for mode in GROUPS:
        set_seed(1111)
        cfg=dict(base['model'],mflca_control=mode)
        net=create_model(cfg,6,labels).eval()
        assert torch.equal(torch.get_rng_state(),rng)
        is_v3=mode==V3
        initial=validate(net,mode)
        assert initial==([] if is_v3 else [0.]*3)
        current=net.state_dict()
        removed=sorted(set(state)-set(current))
        added=sorted(set(current)-set(state))
        if is_v3:
            assert len(added)==18 and all('.v3_fusion.' in k for k in added)
            assert removed and all(any(t in k for t in ('.block.conv_fusion.', '.gamma','.local_align.', '.local_fuse.', '.global_fuse.', '.mff_fusion.')) for k in removed)
        else:
            assert not added and not removed
        common=set(state)&set(current)
        assert all(torch.equal(current[k],state[k]) for k in common)
        handles=[]
        out={}
        def record(key):
            def hook(_mod,args,val):
                out[key]=(args[0].detach().clone(),val.detach().clone())
            return hook
        with torch.no_grad():
            for i,b in enumerate(blocks(net)):
                mods={'block':b,'local':b.block.conv_1x1,'global':b.block.conv_proj}
                if is_v3:
                    mods['fused']=b.v3_fusion
                else:
                    mods.update(s=b.block.conv_fusion,e=b.mff_fusion)
                for tag,m in mods.items():
                    handles.append(m.register_forward_hook(record((i,tag))))
            pred=net(x)
            assert pred.shape==(2,6) and torch.isfinite(pred).all()
            if not is_v3:
                torch.testing.assert_close(pred,reference(x),atol=0,rtol=0)
            for i,b in enumerate(blocks(net)):
                shortcut,actual=out[i,'block']
                if is_v3:
                    cat,fused=out[i,'fused']
                    local=out[i,'local'][1]
                    assert local.shape[-2:]==[(28,28),(14,14),(7,7)][i]
                    if i==2:
                        # Retain the unmodified backbone's patch alignment (7 -> 8 -> 7).
                        assert tuple(b.block.patch_size)==(2,2)
                        for n in (8,7):
                            local=torch.nn.functional.interpolate(local,(n,n),mode='bilinear',align_corners=False)
                    torch.testing.assert_close(cat,torch.cat((local,out[i,'global'][1]),1),rtol=0,atol=0)
                    expected=shortcut+fused
                else:
                    s,e=out[i,'s'][1],out[i,'e'][1]
                    expected=s+b.gamma*(e-s)
                torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        for handle in handles:
            handle.remove()
        ema=ModelEmaV3(net,decay=.9998,device=torch.device('cpu'),foreach=True)
        validate(ema.module,mode)
        net.train()
        pred,aux=net(x,return_rcaux=True)
        loss=cross_entropy(pred,y)+.15*cross_entropy(aux['auxiliary_logits'],y)
        loss.backward()
        checked=[net.rcaux_head.codewords]+[b.v3_fusion[0].weight if is_v3 else b.gamma for b in blocks(net)]
        assert all(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0 for v in checked)
        ema.update(net,step=1)
        restored=create_model(cfg,6,labels).eval()
        restored.load_state_dict(ema.module.state_dict(),strict=True)
        validate(restored,mode)
        with torch.inference_mode():
            before=ema.module.eval()(x)
            after=restored.prepare_for_inference()(x)
            torch.testing.assert_close(before,after,atol=0,rtol=0)
            assert restored.rcaux_head is None
            params=sum(p.numel() for p in restored.parameters())
            macs,_=thop.profile(copy.deepcopy(restored),inputs=(torch.randn(1,3,224,224),),verbose=False)
        report[mode]=dict(removed=removed,added=added,shared_tensors_equal=len(common),
                          fusion_formula_checks=3,aux_gradient=True,ema_reload_and_strip=True,
                          deployment_params=params,deployment_macs=macs)
        print(mode, 'OK: matched initialization, fusion, auxiliary gradients, EMA, strict reload, stripped inference',params,macs)
    assert report[FULL]['deployment_params']-report[V3]['deployment_params']==473987
    report.update(device='cpu',input='synthetic only',passed=True,
        sha256={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest()
        for f in ['fusion_model.py','worker.py','verify_controls.py']})
    (HERE/'preflight.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
