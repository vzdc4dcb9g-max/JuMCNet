"""Reproducible CPU deployment evaluation. No training, calibration, or test-based tuning."""
import argparse,csv,importlib.metadata,json,os,platform,resource,subprocess,sys,threading,time
from pathlib import Path
import numpy as np
import psutil
import onnxruntime as ort
from common import preprocess,metrics,sha256,write_json,session

ROOT=Path(__file__).resolve().parents[1]

def vcg(*args):
    try:return subprocess.check_output(['vcgencmd',*args],text=True,timeout=3).strip()
    except Exception as e:return 'unavailable: '+str(e)

def read(path):
    try:return Path(path).read_text().strip()
    except OSError:return None

def temperature():
    v=read('/sys/class/thermal/thermal_zone0/temp')
    return float(v)/1000 if v else None

def hardware():
    return dict(hostname=platform.node(),platform=platform.platform(),arch=platform.machine(),cpu_count=os.cpu_count(),ram_total_bytes=psutil.virtual_memory().total,os_release=read('/etc/os-release'),board=(read('/proc/device-tree/model') or '').rstrip('\0'),governor=read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'),frequency_khz=read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq'),temperature_c=temperature(),throttled=vcg('get_throttled'),versions={n:importlib.metadata.version(n) for n in ['onnxruntime','numpy','Pillow','psutil']},python=platform.python_version())

class Monitor:
    def __init__(self,path):
        self.path=path;self.stop=threading.Event();self.peak=0;self.rows=[]
        self.process=psutil.Process();self.stage='loading';self.thread=threading.Thread(target=self.sample,daemon=True)
    def sample(self):
        last=0
        while not self.stop.is_set():
            now=time.monotonic();rss=self.process.memory_info().rss;self.peak=max(self.peak,rss)
            if now-last>=1:
                self.rows.append(dict(monotonic_s=now,stage=self.stage,rss_mib=rss/1024**2,temperature_c=temperature(),frequency_khz=read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq')));last=now
            self.stop.wait(.01)
    def start(self):self.thread.start()
    def finish(self):
        self.stop.set();self.thread.join()
        write_json(self.path,self.rows)

def stats(a):
    a=np.asarray(a,dtype=float)
    return dict(n=len(a),mean_ms=float(a.mean()),sd_ms=float(a.std(ddof=1)),median_ms=float(np.median(a)),p95_ms=float(np.percentile(a,95)),min_ms=float(a.min()),max_ms=float(a.max()),throughput_images_per_s=float(1000/a.mean()))

def worker(key,out):
    meta=json.loads((ROOT/'manifest.json').read_text())
    spec=next(m for m in meta['models'] if m['id']==key)
    rows=meta['samples'];targets=[r['target'] for r in rows]
    model=ROOT/spec['onnx'];assert sha256(model)==spec['onnx_sha256']
    start_hw=hardware();before=psutil.Process().memory_info().rss
    mon=Monitor(out/f'{key}_telemetry.json');mon.start()
    load_start=time.perf_counter();sess=session(model,4);load_ms=(time.perf_counter()-load_start)*1000
    assert sess.get_providers()==['CPUExecutionProvider']
    assert sess.get_inputs()[0].shape==[1,3,224,224]
    # Fixed representative images are checked before evaluating the full test set.
    probes=np.load(ROOT/'reference/sanity_inputs.npz')
    sanity=np.load(ROOT/'reference'/f'{key}_sanity.npz')
    p_logits=[];prep_diff=0
    for j,index in enumerate(probes['indices']):
        x=preprocess(ROOT/'data'/rows[int(index)]['path'])
        prep_diff=max(prep_diff,float(np.max(np.abs(x-probes['inputs'][j:j+1]))))
        assert np.array_equal(x,probes['inputs'][j:j+1]),'Cross-device preprocessing differs'
        p_logits.append(sess.run(None,{'image':x})[0][0])
    p_logits=np.array(p_logits)
    assert np.allclose(p_logits,sanity['onnx_logits'],atol=2e-4,rtol=2e-4),'Cross-device logit difference exceeds tolerance'
    assert np.array_equal(p_logits.argmax(1),sanity['onnx_logits'].argmax(1))
    mon.stage='warmup'
    for i in range(100):sess.run(None,{'image':probes['inputs'][i%len(probes['inputs']):i%len(probes['inputs'])+1]})
    warm_rss=psutil.Process().memory_info().rss
    mon.stage='evaluation'
    logits=np.zeros((len(rows),6),dtype=np.float32);e2e=[];inference=[];preprocess_ms=[];pred_rows=[]
    eval_start=time.monotonic()
    for i,r in enumerate(rows):
        a=time.perf_counter_ns();x=preprocess(ROOT/'data'/r['path']);b=time.perf_counter_ns()
        logits[i]=sess.run(None,{'image':x})[0][0];c=time.perf_counter_ns()
        pred=int(np.argmax(logits[i]));prob=np.exp(logits[i]-np.max(logits[i]));prob/=prob.sum();d=time.perf_counter_ns()
        preprocess_ms.append((b-a)/1e6);inference.append((c-b)/1e6);e2e.append((d-a)/1e6)
        pred_rows.append(dict(index=i,path=r['path'],target=r['target'],prediction=pred,confidence=float(prob[pred]),preprocessing_ms=preprocess_ms[-1],inference_ms=inference[-1],end_to_end_ms=e2e[-1]))
        if (i+1)%250==0:print(f'EVAL {key} {i+1}/{len(rows)} elapsed={time.monotonic()-eval_start:.1f}s',flush=True)
    np.save(out/f'{key}_logits.npy',logits)
    with (out/f'{key}_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(pred_rows[0]));w.writeheader();w.writerows(pred_rows)
    ref=np.load(ROOT/'reference'/f'{key}_full.npz')
    diff=np.abs(logits-ref['onnx_logits']);prediction_mismatch=np.flatnonzero(logits.argmax(1)!=ref['onnx_logits'].argmax(1))
    assert np.allclose(logits,ref['onnx_logits'],atol=2e-4,rtol=2e-4),(key,float(diff.max()))
    assert len(prediction_mismatch)==0,(key,prediction_mismatch.tolist())
    mon.stage='benchmark'
    # Preloaded real test tensors: model-forward-only timing excludes disk and preprocessing.
    bank=probes['inputs'];rounds=[];times=[]
    for rnd in range(3):
        one=[]
        for i in range(500):
            j=i%len(bank);x=bank[j:j+1]
            t=time.perf_counter_ns();sess.run(None,{'image':x});elapsed=(time.perf_counter_ns()-t)/1e6
            one.append(elapsed);times.append(dict(round=rnd+1,iteration=i+1,latency_ms=elapsed))
        rounds.append(stats(one));print(f'BENCH {key} round={rnd+1} mean_ms={np.mean(one):.3f}',flush=True)
    with (out/f'{key}_timing.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(times[0]));w.writeheader();w.writerows(times)
    end_hw=hardware();mon.finish()
    summary=dict(model=spec['name'],id=key,seed=spec['seed'],checkpoint_epoch=spec['checkpoint_epoch'],model_sha256=spec['onnx_sha256'],test_count=len(rows),metrics=metrics(targets,logits.argmax(1)),original_record_metrics=spec['original_metrics'],original_amp_prediction_mismatches=np.flatnonzero(logits.argmax(1)!=ref['original_predictions']).tolist(),consistency=dict(preprocessing_max_abs=prep_diff,desktop_onnx_logit_max_abs=float(diff.max()),desktop_onnx_prediction_mismatches=prediction_mismatch.tolist(),passed=True),settings=dict(backend='ONNX Runtime CPUExecutionProvider',precision='FP32',input=[1,3,224,224],intra_threads=4,inter_threads=1,execution_mode='sequential',graph_optimization='all',thread_spinning=False,warmup_iterations=100,benchmark_rounds=3,iterations_per_round=500,speed_input='24 deterministic class-stratified real test tensors, cyclic; no random synthetic inputs'),load_ms=load_ms,classification_run=dict(model_only=stats(inference),preprocessing=stats(preprocess_ms),end_to_end=stats(e2e),scope='End-to-end includes PIL open/decode/RGB/resize/crop/normalize, CPU inference, softmax and argmax; excludes CSV writing, network, model load and startup; warmed OS cache'),benchmark=dict(pooled=stats([r['latency_ms'] for r in times]),rounds=rounds,round_mean_sd_ms=float(np.std([r['mean_ms'] for r in rounds],ddof=1))),memory=dict(baseline_rss_mib=before/1024**2,post_warmup_rss_mib=warm_rss/1024**2,sampled_peak_rss_mib=mon.peak/1024**2,process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,scope='Fresh process per model; RSS includes Python, imports, ONNX session, input/reference data, monitoring and result arrays; Linux ru_maxrss high-water mark, not model weights alone',sampling_interval_s=.01),hardware_start=start_hw,hardware_end=end_hw,power_measurement=dict(status='not_measured',reason='External board-input power meter not connected; no power or energy value inferred from software flags'),max_temperature_c=max((r['temperature_c'] for r in mon.rows if r['temperature_c'] is not None),default=None))
    write_json(out/f'{key}_result.json',summary)
    print('MODEL_DONE '+key+' '+json.dumps({k:summary['metrics'][k] for k in ['accuracy','macro_f1']}),flush=True)

def suite():
    meta=json.loads((ROOT/'manifest.json').read_text())
    out=ROOT/'results'/time.strftime('run_%Y%m%d_%H%M%S');out.mkdir()
    write_json(ROOT/'results/latest_run.json',{'directory':str(out),'status':'running'})
    write_json(out/'hardware.json',hardware())
    print('RUN_DIRECTORY '+str(out),flush=True)
    for r in meta['samples']:
        p=ROOT/'data'/r['path']
        assert p.stat().st_size==r['size'] and sha256(p)==r['sha256'],r['path']
    print('ALL_2325_IMAGE_HASHES_VERIFIED',flush=True)
    reports=[]
    for spec in meta['models']:
        # Cool down before each model; no global governor or system settings are changed.
        cooldown=time.monotonic()
        while time.monotonic()-cooldown<90:
            t=temperature()
            if time.monotonic()-cooldown>=10 and (t is None or t<=45):break
            time.sleep(1)
        completed=subprocess.run([sys.executable,'-u',__file__,'--model',spec['id'],'--output',str(out)])
        if completed.returncode:
            write_json(ROOT/'results/latest_run.json',{'directory':str(out),'status':'failed','model':spec['id']})
            raise SystemExit(completed.returncode)
        reports.append(json.loads((out/f'{spec["id"]}_result.json').read_text()))
    write_json(out/'summary.json',reports)
    fields=['model','seed','accuracy_pct','precision_pct','recall_pct','f1_pct','mean_latency_ms','p95_latency_ms','throughput_images_s','e2e_mean_ms','peak_process_rss_mib','max_temperature_c']
    with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in reports:
            w.writerow(dict(model=r['model'],seed=r['seed'],accuracy_pct=r['metrics']['accuracy']*100,precision_pct=r['metrics']['macro_precision']*100,recall_pct=r['metrics']['macro_recall']*100,f1_pct=r['metrics']['macro_f1']*100,mean_latency_ms=r['benchmark']['pooled']['mean_ms'],p95_latency_ms=r['benchmark']['pooled']['p95_ms'],throughput_images_s=r['benchmark']['pooled']['throughput_images_per_s'],e2e_mean_ms=r['classification_run']['end_to_end']['mean_ms'],peak_process_rss_mib=r['memory']['process_peak_rss_mib'],max_temperature_c=r['max_temperature_c']))
    write_json(ROOT/'results/latest_run.json',{'directory':str(out),'status':'complete'})
    print('SUITE_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model');p.add_argument('--output');a=p.parse_args()
    if a.model:worker(a.model,Path(a.output))
    else:suite()
