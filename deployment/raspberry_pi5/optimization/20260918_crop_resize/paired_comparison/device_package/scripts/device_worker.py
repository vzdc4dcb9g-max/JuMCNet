"""Current seed2222 crop-resize pair; adapted from the 2026-09-18 worker.

Both variants load the SAME optimized ONNX. Only runtime.native's preprocessing
mode differs. Timing loops and device_core.stats retain the original protocol.
"""
import os
os.environ['OMP_WAIT_POLICY'] = 'PASSIVE'
os.environ['KMP_BLOCKTIME'] = '0'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
import csv
import json
import resource
import time
from pathlib import Path

import numpy as np
from common import write_json, sha256, metrics
from preprocess_candidates import crop_rgb, lookup
from device_core import stats, hardware, temperature
from runtime import native as runtime_preprocess, session, candidate_pixels

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument('--shared-root', type=Path)
parser.add_argument('--variant', choices=['baseline', 'resize'], required=True)
parser.add_argument('--repeat', type=int, choices=[1, 2], required=True)
args = parser.parse_args()
ROOT = args.root.resolve()
assert ROOT == Path(__file__).resolve().parents[1], 'Root must contain this scripts directory'
SHARED = args.shared_root.resolve() if args.shared_root else ROOT.parents[2]
out = ROOT / 'results' / f'{args.variant}_{args.repeat}'
out.mkdir(parents=True, exist_ok=False)

manifest_path = ROOT / 'manifest.json'
manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
assert manifest['seed'] == 2222
assert len(manifest['checkpoint_sha256']) == 64
# A single model path is intentional: baseline is not the plain/original graph.
model = ROOT / 'models' / 'model.onnx'
reference_path = ROOT / 'reference' / 'onnx_logits.npy'
assert sha256(model) == manifest['model_sha256']
assert sha256(reference_path) == manifest['reference_sha256']
ss = session(model)
assert ss.get_providers() == ['CPUExecutionProvider']
assert ss.get_inputs()[0].shape == [1, 3, 224, 224]
fn = lambda x: ss.run(None, {'image': x})[0]
preprocess = lambda p: runtime_preprocess(p, args.variant)

vroot = ROOT / 'validation'
validation_manifest = vroot / 'manifest.json'
vrows = json.loads(validation_manifest.read_text(encoding='utf-8'))['samples']
vp = [SHARED / 'dataSets' / 'Jujube12000' / r['path'] for r in vrows]
assert len(vrows) == 48 and len(set(vp)) == 48
assert all(sha256(p) == r['sha256'] for p, r in zip(vp, vrows))
bank = [preprocess(p) for p in vp]
assert all(np.array_equal(x, lookup(p)) for p, x in zip(vp, bank))

rows = manifest['samples']
paths = [SHARED / 'dataSets' / 'Jujube12000' / r['path'] for r in rows]
ref = np.load(reference_path, allow_pickle=False)
assert len(rows) == len(set(paths)) == 2325 and ref.shape == (2325, 6)
assert np.isfinite(ref).all()
assert all(sha256(p) == r['sha256'] for p, r in zip(paths, rows))
if args.repeat == 1 and args.variant == 'baseline':
    failures = []
    for i, path in enumerate(paths):
        pixels_equal = np.array_equal(np.asarray(crop_rgb(path)), candidate_pixels(path))
        tensors_equal = np.array_equal(runtime_preprocess(path, 'baseline'), runtime_preprocess(path, 'resize'))
        if not pixels_equal or not tensors_equal:
            failures.append({'path': str(path), 'pixels_equal': bool(pixels_equal),
                             'tensors_equal': bool(tensors_equal)})
        if (i + 1) % 500 == 0:
            print('INPUT_CHECK', i + 1, flush=True)
    write_json(out / 'input_equivalence.json', {
        'count': len(paths), 'all_bitwise_equal': not failures,
        'rgb_pixels_bitwise_equal': not any(not r['pixels_equal'] for r in failures),
        'fp32_inputs_bitwise_equal': not any(not r['tensors_equal'] for r in failures),
        'failures': failures})
    assert not failures
print('HASHES_AND_PREPROCESS_VERIFIED', 2222, args.variant, args.repeat, flush=True)

cooldown_start = time.monotonic()
cooldown_threshold_reached = False
while time.monotonic() - cooldown_start < 60:
    time.sleep(1)
    temp = temperature()
    assert temp is not None, 'Temperature unavailable; stop before timing'
    if time.monotonic() - cooldown_start >= 12 and temp <= 50:
        cooldown_threshold_reached = True
        break
cooldown_seconds = time.monotonic() - cooldown_start
hw = hardware()
assert hw['throttled'] == 'throttled=0x0', hw['throttled']
for i in range(100):
    fn(bank[i % 48])
ts = []
for i in range(500):
    t = time.perf_counter_ns()
    fn(bank[i % 48])
    ts.append((time.perf_counter_ns() - t) / 1e6)
print('PURE_COMPLETE', 2222, args.variant, args.repeat, stats(ts)['mean_ms'], flush=True)

ys = []
records = []
start = time.perf_counter_ns()
for i, path in enumerate(paths):
    t = time.perf_counter_ns()
    x = preprocess(path)
    u = time.perf_counter_ns()
    y = fn(x)
    v = time.perf_counter_ns()
    pred = int(y.argmax())
    pr = np.exp(y - y.max())
    pr /= pr.sum()
    end = time.perf_counter_ns()
    records.append({'preprocess_ms': (u - t) / 1e6, 'inference_ms': (v - u) / 1e6,
                    'latency_ms': (end - t) / 1e6})
    ys.append(y[0].copy())
    if (i + 1) % 500 == 0:
        print('EVAL', 2222, args.variant, args.repeat, i + 1, '/2325', flush=True)
wall = (time.perf_counter_ns() - start) / 1e6
ys = np.asarray(ys)
np.save(out / 'logits.npy', ys)
check = {
    'reference': 'current_checkpoint_PC_ONNX_FP32',
    'max_abs': float(abs(ref - ys).max()), 'mean_abs': float(abs(ref - ys).mean()),
    'allclose': bool(np.allclose(ref, ys, atol=2e-4, rtol=2e-4)),
    'bit_equal': bool(np.array_equal(ref, ys)), 'finite': bool(np.isfinite(ys).all()),
    'prediction_mismatch_indices': np.flatnonzero(ref.argmax(1) != ys.argmax(1)).tolist(),
    'atol': 2e-4, 'rtol': 2e-4}
result = {
    'variant': args.variant, 'repeat': args.repeat, 'seed': 2222,
    'test_count': len(paths), 'unique_images': len(set(paths)),
    'checkpoint_sha256': manifest['checkpoint_sha256'],
    'model_sha256': sha256(model), 'model_bytes': model.stat().st_size,
    'manifest_sha256': sha256(manifest_path), 'reference_sha256': sha256(reference_path),
    'validation_manifest_sha256': sha256(validation_manifest),
    'cooldown_seconds': cooldown_seconds,
    'cooldown_threshold_reached': cooldown_threshold_reached,
    'cooldown_limit_seconds': 60, 'cooldown_min_seconds': 12,
    'cooldown_target_c': 50,
    'hardware_start': hw, 'hardware_end': hardware(),
    'settings': {'precision': 'FP32', 'intra_threads': 4, 'inter_threads': 1,
                 'warmup': 100, 'pure_iterations': 500, 'fixed_validation_inputs': 48,
                 'single_image': True, 'spinning': False, 'graph_optimization': 'all',
                 'execution_mode': 'sequential', 'same_optimized_model_for_both_variants': True},
    'pure': stats(ts), 'pure_raw_ms': ts,
    'full': {'wall_ms': wall, 'images_per_s': len(paths) * 1000 / wall,
             'amortized_ms': wall / len(paths),
             'latency': stats([r['latency_ms'] for r in records]),
             'preprocess': stats([r['preprocess_ms'] for r in records]),
             'inference': stats([r['inference_ms'] for r in records]), 'records': records},
    'consistency': check, 'metrics': metrics([r['target'] for r in rows], ys.argmax(1)),
    'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
write_json(out / 'result.json', result)
with (out / 'predictions.csv').open('x', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['path', 'target', 'prediction', 'preprocess_ms', 'inference_ms', 'latency_ms'])
    for r, y, timing in zip(rows, ys, records):
        w.writerow([r['path'], r['target'], int(y.argmax()), timing['preprocess_ms'],
                    timing['inference_ms'], timing['latency_ms']])
assert check['allclose'] and check['finite'] and not check['prediction_mismatch_indices']
assert result['hardware_end']['throttled'] == 'throttled=0x0'
print('COMPLETE', json.dumps({'seed': 2222, 'variant': args.variant, 'repeat': args.repeat,
    'pure_ms': result['pure']['mean_ms'], 'total_ms': result['full']['latency']['mean_ms'],
    'accuracy': result['metrics']['accuracy'], 'macro_f1': result['metrics']['macro_f1']}), flush=True)
