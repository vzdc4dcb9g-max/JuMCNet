"""List archived jobs by default. Training and testing require an explicit new directory."""
import sys, os, subprocess, argparse
from pathlib import Path
from results_io import groups, seeds, PROJECT, RCAUX_RUNS
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--setting',choices=[g[0] for g in groups if g[0]!='k4_w015'])
    parser.add_argument('--seed',type=int,choices=seeds)
    parser.add_argument('--action',choices=['list','train','test'],default='list')
    parser.add_argument('--new-output',type=Path)
    args=parser.parse_args()
    if args.action!='list':
        if not args.new_output:parser.error('Provide a new destination with --new-output')
        dest=args.new_output.resolve()
        dest.mkdir(parents=True, exist_ok=False)
    for g,k,w in groups:
        if g=='k4_w015' or args.setting and args.setting!=g:continue
        for seed in seeds:
            if args.seed and seed!=args.seed:continue
            cfg=PROJECT/'configs/experiments/rcaux'/g/f'seed_{seed}.yaml'
            print(g,seed,cfg)
            if args.action=='list':continue
            env=dict(os.environ,PYTHONHASHSEED=str(seed),PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8')
            run=dest/g/f'seed_{seed}'
            run.mkdir(parents=True,exist_ok=False)
            cmd=[sys.executable,'-B','-u',str(PROJECT/(args.action+'.py')),'--resolved-config',str(cfg),'--output-dir',str(run)]
            if args.action=='test':
                env['CUDA_VISIBLE_DEVICES']='-1'
                cmd+=['--checkpoint',str(RCAUX_RUNS/g/f'seed_{seed}'/'checkpoints/best.pth')]
            with (run/(args.action+'.log')).open('xb') as log:
                subprocess.run(cmd,cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':main()
