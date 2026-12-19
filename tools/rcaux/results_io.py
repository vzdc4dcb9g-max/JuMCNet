"""Rebuild Table 8 from validation histories and image-level predictions."""
import os, csv, sys, statistics as st, json, argparse
from pathlib import Path
import yaml
HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("JUMCNET_ROOT", HERE.parents[1]))
RCAUX_RUNS = PROJECT / "runs" / "Jujube12000" / "rcaux"
seeds = [1111,2222,3333,4444,5555]
groups = [('k2_w015',2,.15),('k4_w015',4,.15),('k8_w015',8,.15),('k4_w010',4,.10),('k4_w020',4,.20)]
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def collect():
    split = PROJECT/'splits/Jujube12000/split_seed_2222/test.txt'
    expected = {k:int(v) for k,v,_ in (l.split('\t') for l in split.read_text(encoding='utf-8-sig').splitlines())}
    assert len(expected)==2325
    detail, summary = [], []
    for name,k,w in groups:
        ref=name=='k4_w015'
        root=PROJECT/'runs/Jujube12000/jumcnet' if ref else RCAUX_RUNS/name
        block=[]
        for seed in seeds:
            run=root/f'seed_{seed}'
            cfg=yaml.safe_load((run/'resolved_config.yaml').read_text(encoding='utf-8-sig'))
            aux=cfg['model']['rcaux']
            assert (aux['num_codewords'],aux['max_weight'],cfg['train_seed'])==(k,w,seed)
            assert cfg['dataset']['split']['seed']==2222
            h=read(run/'train_history.csv')
            assert [int(a['epoch']) for a in h]==list(range(1,201)) and h[-1]['weight_source'].lower()=='ema'
            assert (run/'checkpoints/best.pth').stat().st_size>0
            test=run if ref else next(run.glob('test_best_epoch*_cpu'))
            pred=read(test/'test_predictions.csv')
            assert len(pred)==2325
            cm=[[0]*6 for _ in range(6)]
            actual={}
            for r in pred:
                key='/'.join(r['path'].replace('\\','/').split('/')[-2:])
                actual[key]=int(r['target'])
                cm[int(r['target'])][int(r['prediction'])]+=1
            assert actual==expected
            j=json.loads((test/'test_metrics.json').read_text(encoding='utf-8-sig'))
            assert j['confusion_matrix']==cm
            acc=sum(cm[i][i] for i in range(6))/2325
            f1=st.mean(2*cm[i][i]/(sum(cm[i])+sum(z[i] for z in cm)) for i in range(6))
            assert abs(acc-j['accuracy'])<1e-8 and abs(f1-j['macro_f1'])<1e-8
            row=dict(setting=name,seed=seed,val_accuracy=100*float(h[-1]['val_accuracy']),
                     val_macro_f1=100*float(h[-1]['val_macro_f1']),test_accuracy=100*acc,test_macro_f1=100*f1)
            block.append(row)
        detail.extend(block)
        agg=dict(setting=name,codewords=k,weight=w)
        for field in list(block[0])[2:]:
            a=[r[field] for r in block]
            agg[field+'_mean']=f'{st.mean(a):.2f}'
            agg[field+'_sd']=f'{st.stdev(a):.2f}'
        summary.append(agg)
    return detail,summary
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--new-output',type=Path,help='Optional new directory for CSV exports')
    args=parser.parse_args()
    detail,summary=collect()
    if args.new_output:
        args.new_output.mkdir(parents=True,exist_ok=False)
        for n,items in [('by_seed',detail),('table8',summary)]:
            with (args.new_output/(n+'.csv')).open('x',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    else:
        for n,rows in [('by_seed',detail),('table8',summary)]:
            assert read(RCAUX_RUNS/'tables'/(n+'.csv'))==[{k:str(v) for k,v in r.items()} for r in rows],n
    for r in summary:print(*r.values())
if __name__=='__main__':main()
