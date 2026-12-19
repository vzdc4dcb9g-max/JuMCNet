"""Run the fixed ABBA sequence once; stop on failure and retain all artifacts."""
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
import hashlib
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument('--shared-root', type=Path)
args = parser.parse_args()
ROOT = args.root.resolve()
assert ROOT == Path(__file__).resolve().parents[1]
shared = args.shared_root.resolve() if args.shared_root else ROOT.parents[2]
assert not (ROOT / 'status.json').exists(), 'Output already exists. Use a fresh device package.'
with (ROOT / 'sequence.lock').open('x', encoding='utf-8') as f:
    f.write(str(os.getpid()))
completed = []
started = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

def write_status(status, **extra):
    value = {'status': status, 'completed': completed, 'started_utc': started, **extra}
    (ROOT / 'status.json').write_text(json.dumps(value, indent=2), encoding='utf-8')

try:
    plan = json.loads((ROOT / 'test_plan.json').read_text(encoding='utf-8'))
    order = [['baseline', 1], ['resize', 1], ['resize', 2], ['baseline', 2]]
    assert plan['seed'] == 2222 and plan['order'] == order
    uploads = json.loads((ROOT / 'upload_manifest.json').read_text(encoding='utf-8'))['files']
    for item in uploads:
        p = (ROOT / item['relative']).resolve()
        assert p.is_relative_to(ROOT) and p.is_file(), item['relative']
        assert hashlib.sha256(p.read_bytes()).hexdigest() == item['sha256'], item['relative']
    print('UPLOAD_HASHES_VERIFIED', flush=True)
    (ROOT / 'logs').mkdir(exist_ok=True)
    write_status('running')
    for variant, repeat in order:
        key = f'{variant}_{repeat}'
        write_status('running', current=key)
        command = [sys.executable, '-B', '-u', str(ROOT / 'scripts' / 'device_worker.py'),
                   '--root', str(ROOT), '--shared-root', str(shared),
                   '--variant', variant, '--repeat', str(repeat)]
        with (ROOT / 'logs' / f'{key}.log').open('x', encoding='utf-8') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        completed.append(key)
        write_status('running')
    import numpy as np
    pairs = []
    arrays = {key: np.load(ROOT / 'results' / key / 'logits.npy', allow_pickle=False)
              for key in completed}
    for left, right in itertools.combinations(completed, 2):
        a, b = arrays[left], arrays[right]
        pairs.append({'left': left, 'right': right,
                      'logits_bitwise_equal': bool(np.array_equal(a, b)),
                      'predictions_identical': bool(np.array_equal(a.argmax(1), b.argmax(1))),
                      'max_abs': float(np.max(np.abs(a - b)))})
    consistency = {'pairs': pairs,
                   'all_logits_bitwise_equal': all(x['logits_bitwise_equal'] for x in pairs),
                   'all_predictions_identical': all(x['predictions_identical'] for x in pairs)}
    (ROOT / 'paired_consistency.json').write_text(json.dumps(consistency, indent=2), encoding='utf-8')
    assert consistency['all_logits_bitwise_equal'] and consistency['all_predictions_identical']
    write_status('complete', finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
except Exception as exc:
    write_status('failed', error=repr(exc), failed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    raise
