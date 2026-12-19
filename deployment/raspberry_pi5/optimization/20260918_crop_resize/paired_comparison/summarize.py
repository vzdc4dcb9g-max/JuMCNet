"""Rebuild the crop/resize entries in Tables 10 and 11 from the paired measurements."""
# When running the device scripts in this checkout, pass --shared-root pointing to the project root.
from pathlib import Path
from statistics import mean,stdev
import argparse,csv,json,os,math,hashlib
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=Path(os.environ.get('JUMCNET_ROOT',HERE.parents[4]))
BASE=PROJECT/'deployment/raspberry_pi5/optimization/20260918_crop_resize/results'
PACK=HERE/'device_package'
def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def collect():
    meta=load(PACK/'manifest.json')
    src=load(HERE/'source_hashes.json')
    assert sha(PACK/'manifest.json')==src['project_manifest_sha256']
    assert sha(PROJECT/meta['checkpoint'])==meta['checkpoint_sha256']
    for item in load(PACK/'upload_manifest.json')['files']:
        assert sha(PACK/item['relative'])==item['sha256']
    for key in ('model','reference'):
        assert sha(PACK/meta[key])==meta[key+'_sha256']
    assert load(HERE/'measurements/paired_consistency.json')['all_logits_bitwise_equal']
    assert load(HERE/'measurements/results/baseline_1/input_equivalence.json')['all_bitwise_equal']
    inputs=load(PACK/'validation/manifest.json')['samples']+meta['samples']
    assert len(inputs)==2373
    for r in inputs:
        assert sha(PROJECT/'dataSets/Jujube12000'/r['path'])==r['sha256']
    with (HERE/'five_seed_comparison.csv').open(encoding='utf-8-sig',newline='') as f:
        ref={(r['version'],int(r['seed']),r['configuration']):r for r in csv.DictReader(f)}
    detail=[]
    summary=[]
    names=['pure_ms','preprocess_ms','total_ms','peak_rss_mib']
    for version in ['old','new']:
        for seed in [1111,2222,3333,4444,5555]:
            is_local=seed==2222 and version=='new'
            root=HERE/'measurements/results' if is_local else BASE/f'seed{seed}'
            for variant in ['baseline','resize']:
                pair=[]
                for n in [1,2]:
                    path=root/f'{variant}_{n}'
                    r=load(path/'result.json')
                    if is_local:
                        assert r['manifest_sha256']==src['measured_manifest_sha256']
                        assert r['validation_manifest_sha256']==src['validation_sha256']
                        assert r['checkpoint_sha256']==meta['checkpoint_sha256']
                        assert r['model_sha256']==meta['model_sha256']
                        logits=np.load(path/'logits.npy',allow_pickle=False)
                        assert logits.shape==(2325,6)
                        assert np.array_equal(logits,np.load(root/'baseline_1/logits.npy',allow_pickle=False))
                        with (path/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
                            preds=list(csv.DictReader(f))
                        assert len(preds)==2325 and all(a['path']==b['path'] and int(a['target'])==b['target'] and int(a['prediction'])==int(q) for a,b,q in zip(preds,meta['samples'],logits.argmax(1)))
                    full=r['full']['records']
                    assert len(full)==2325 and len(r['pure_raw_ms'])==500
                    pair.append([mean(r['pure_raw_ms']),mean(x['preprocess_ms'] for x in full),
                                 mean(x['latency_ms'] for x in full),float(r['peak_rss_mib'])])
                row=dict(version=version,seed=seed,configuration=variant)
                for field,values in zip(names,zip(*pair)):
                    row[field]=mean(values)
                    if field in ref[version,seed,variant]:
                        assert math.isclose(row[field],float(ref[version,seed,variant][field]),abs_tol=1e-9)
                detail.append(row)
        for v in ['baseline','resize']:
            matched=[x for x in detail if x['configuration']==v and x['version']==version]
            row=dict(series='manuscript' if version=='new' else 'initial',configuration=v)
            for name in names:
                a=[x[name] for x in matched]
                row[name+'_mean']=f'{mean(a):.2f}'
                row[name+'_sd']=f'{stdev(a):.2f}'
            summary.append(row)
    return summary
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--new-csv',type=Path,help='Write to a new file only')
    args=ap.parse_args()
    data=collect()
    for row in data:print(*row.values())
    if args.new_csv:
        with args.new_csv.open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
    else:
        with (HERE/'tables10_11.csv').open(encoding='utf8',newline='') as f:assert list(csv.DictReader(f))==data
