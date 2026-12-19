"""Measure paired JuMCNet runs on Pi 5 using the PMIC's matched voltage/current rails."""
import argparse
import bisect
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import traceback


PACKAGE = Path("/home/admin/projects/jujube-benchmark/paired_remaining4_20261024")
SEED = int(os.environ["JMC_POWER_SEED"])
if SEED not in (2222, 3333, 4444, 5555):
    raise ValueError("Unexpected power benchmark seed")
HERE = Path(__file__).resolve()
SEQUENCE = (("plain", 1), ("optimized", 1), ("optimized", 2), ("plain", 2))
PERIOD_NS = 250_000_000
EXPECTED_RAILS = {"3V7_WL_SW","3V3_SYS","1V8_SYS","DDR_VDD2","DDR_VDDQ","1V1_SYS",
                  "0V8_SW","VDD_CORE","3V3_DAC","3V3_ADC","0V8_AON","HDMI"}
SENSOR = re.compile(r"^\s*(\S+)_(A|V)\s+\w+\(\s*\d+\s*\)\s*=\s*([-+\d.eE]+)\s*(A|V)\s*$")


def dump(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rails():
    start = time.perf_counter_ns()
    raw = subprocess.check_output(["vcgencmd", "pmic_read_adc"], text=True, timeout=3)
    end = time.perf_counter_ns()
    readings = {"A": {}, "V": {}}
    for line in raw.splitlines():
        match = SENSOR.fullmatch(line)
        if match:
            rail, unit, number, suffix = match.groups()
            value = float(number)
            if unit != suffix or rail in readings[unit] or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid PMIC reading: {line}")
            readings[unit][rail] = value
    names = sorted(readings["A"])
    if set(names) != EXPECTED_RAILS or any(name not in readings["V"] for name in names):
        raise ValueError(f"Expected 12 current rails with a matching voltage: {raw}")
    pairs = {name: (readings["V"][name], readings["A"][name]) for name in names}
    return start, end, pairs, raw


def one_replacement(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError(f"Historical worker does not match the measurement hook: {before}")
    return source.replace(before, after)


def instrument(source):
    if SEED == 2222:
        source = one_replacement(source, "choices=[1111,3333,4444,5555]", "choices=[2222]")
        source = one_replacement(source, "R/'manifests'/f'seed{args.seed}.json'", "R/'manifest.json'")
        source = one_replacement(source, "R/'reference'/f'seed{args.seed}_onnx_logits.npy'", "R/'reference/onnx_logits.npy'")
        source = one_replacement(source, "f'seed{args.seed}_{args.variant}.onnx'", "f'seed2222_current_{args.variant}.onnx'")
    source = one_replacement(source, "R=Path(__file__).resolve().parents[1];SHARED=R.parent",
                             "R=Path(os.environ['JMC_PACKAGE']);SHARED=R.parent")
    source = one_replacement(source, "out=R/'results'/", "out=Path(os.environ['JMC_OUTPUT'])/'results'/")
    source = one_replacement(source, "for i in range(100):fn(bank[i%48])",
        "phase('idle'); idle_start=time.perf_counter_ns(); time.sleep(30); idle_end=time.perf_counter_ns()\n"
        "phase('warmup_and_forward'); temperature_after_idle=temperature()\nfor i in range(100):fn(bank[i%48])")
    source = one_replacement(source, "logits=[];records=[];start=time.perf_counter_ns()",
                             "phase('end_to_end'); logits=[];records=[];start=time.perf_counter_ns()")
    source = one_replacement(source, "wall=(time.perf_counter_ns()-start)/1e6;logits=np.asarray(logits);",
        "full_end=time.perf_counter_ns(); wall=(full_end-start)/1e6\n"
        "write_json(out/'power_windows.json',{'idle':[idle_start,idle_end], 'full':[start,full_end],"
        "'temperature_after_idle_c':temperature_after_idle})\nphase('validating'); logits=np.asarray(logits);")
    return source


def launch_worker(output, variant, repeat):
    script = PACKAGE / "scripts" / "device_worker.py"
    sys.path.insert(0, str(script.parent))
    assets = PACKAGE.parent / "retest_seed2222_current_20261015" if SEED == 2222 else PACKAGE
    os.environ.update(JMC_PACKAGE=str(assets), JMC_OUTPUT=str(output))
    sys.argv = [str(script), "--seed", str(SEED), "--variant", variant, "--repeat", str(repeat)]
    def phase(name):
        dump(output / "phase.json", {"variant":variant, "repeat":repeat, "phase":name})
    phase("loading_and_verifying")
    exec(compile(instrument(script.read_text(encoding="utf-8-sig")), str(script), "exec"),
         {"__file__":str(script), "__name__":"__main__", "phase":phase})


def window_stats(points, start, end):
    times = [row[0] for row in points]
    powers = [row[1] for row in points]
    if not times[0] <= start < end <= times[-1] or any(b <= a for a,b in zip(times,times[1:])):
        raise ValueError("Irregular timestamp order or missing samples bracketing a window.")
    left = bisect.bisect_right(times, start)-1
    right = bisect.bisect_left(times, end)
    gaps = [b-a for a,b in zip(times[left:right],times[left+1:right+1])]
    if not gaps or max(gaps) > PERIOD_NS*4:
        raise ValueError("Insufficient power sampling coverage.")
    def interpolate(t):
        i = bisect.bisect_left(times, t)
        if times[i] == t:
            return powers[i]
        fraction = (t-times[i-1])/(times[i]-times[i-1])
        return powers[i-1] + fraction*(powers[i]-powers[i-1])
    clipped = [(start, interpolate(start))]
    clipped.extend((t,p) for t,p in points[left+1:right] if start<t<end)
    clipped.append((end, interpolate(end)))
    energy = sum((p+q)*0.5*(u-t)/1e9 for (t,p),(u,q) in zip(clipped,clipped[1:]))
    seconds = (end-start)/1e9
    return {"seconds":seconds, "sample_intervals":len(clipped)-1, "max_sample_gap_s":max(gaps)/1e9,
            "median_sample_gap_s":statistics.median(gaps)/1e9, "joules":energy, "mean_w":energy/seconds}


def measure_run(output, variant, repeat, completed):
    label = f"{variant}_{repeat}"
    progress = {"status":"running","run":label,"completed":completed}
    dump(output / "progress.json", progress)
    phase_file = output / "phase.json"
    phase_file.unlink(missing_ok=True)
    with (output / f"{label}_worker.log").open("x") as log, (output / f"{label}_rails.csv").open("x",newline="") as out:
        writer = csv.writer(out)
        names = None
        points = []
        worker = None
        deadline = time.perf_counter_ns()
        phase = None
        try:
            while True:
                start,end,rails,_ = read_rails()
                if names is None:
                    names = sorted(rails)
                    writer.writerow(["start_ns","end_ns","midpoint_ns","rail_sum_w"]+
                                    [f"{rail}_{unit}" for rail in names for unit in ("V","A")])
                if sorted(rails) != names:
                    raise ValueError("PMIC rail coverage changed")
                watts = sum(v*a for v,a in rails.values())
                mid = (start+end)//2
                points.append((mid, watts))
                writer.writerow([start,end,mid,watts]+[n for rail in names for n in rails[rail]])
                out.flush()
                if worker is None:
                    worker = subprocess.Popen([sys.executable,"-B","-u",str(HERE),str(output),
                                               "--worker",variant,str(repeat)],stdout=log,stderr=subprocess.STDOUT)
                if phase_file.exists():
                    observed = read_json(phase_file)["phase"]
                    if observed != phase:
                        phase = observed
                        dump(output / "progress.json",dict(progress,phase=phase,worker_pid=worker.pid))
                rc = worker.poll()
                if rc is not None:
                    if rc:
                        raise RuntimeError(f"{label} exited {rc}; see {log.name}")
                    break
                deadline = max(deadline + PERIOD_NS, time.perf_counter_ns())
                time.sleep(max(0,(deadline-time.perf_counter_ns())/1e9))
        finally:
            if worker is not None and worker.poll() is None:
                worker.terminate()
                worker.wait(timeout=20)
    folder = output / "results" / f"seed{SEED}" / label
    windows, result = read_json(folder/"power_windows.json"), read_json(folder/"result.json")
    if result["test_count"] != 2325 or not result["consistency"]["allclose"] or result["consistency"]["prediction_mismatches"]:
        raise ValueError("Prediction reconciliation failed")
    idle = window_stats(points,*windows["idle"])
    full = window_stats(points,*windows["full"])
    count = result["test_count"]
    if abs(full["seconds"] - result["full"]["wall_ms"]/1000)>1e-8:
        raise RuntimeError("Power window and workload wall clock differ")
    return {"run":label,"variant":variant,"repeat":repeat,"seed":SEED,"test_images":count,"rails":names,
            "idle":idle,"full":full,"rail_j_per_image":full["joules"]/count,
            "idle_subtracted_rail_j_per_image":(full["mean_w"]-idle["mean_w"])*full["seconds"]/count,
            "wall_ms_per_image":1000*full["seconds"]/count,"cpu_temp_start":result["hardware_start"]["temperature_c"],
            "cpu_temp_end":result["hardware_end"]["temperature_c"],"throttled_end":result["hardware_end"]["throttled"],
            "model_sha256":result["model_sha256"],"checkpoint_sha256":result["checkpoint_sha256"],
            "accuracy":result["metrics"]["accuracy"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--worker",nargs=2,metavar=("VARIANT","REPEAT"))
    args = parser.parse_args()
    output = args.output.resolve()
    if args.worker:
        launch_worker(output,args.worker[0],int(args.worker[1]))
        return
    output.mkdir(parents=True,exist_ok=False)
    rows = []
    try:
        original = (PACKAGE/"scripts/device_worker.py").read_bytes()
        compile(instrument(original.decode("utf-8-sig")),str(PACKAGE/"scripts/device_worker.py"),"exec")
        _,_,rails,raw = read_rails()
        (output/"initial_pmic_readout.txt").write_text(raw)
        dump(output/"protocol.json",{"boundary":"sum of 12 matched Pi 5 PMIC rails; excludes bypassed 5V loads",
             "sensor":"vcgencmd pmic_read_adc","target_hz":4,"timestamp_clock":"perf_counter_ns",
             "sample_time":"midpoint of command","rails":sorted(rails),"integration":"linear interpolation at exact window bounds, trapezoid",
             "sequence":list(SEQUENCE),"idle_seconds":30,"seed":SEED,"source_worker_sha256":hashlib.sha256(original).hexdigest()})
        for variant,repeat in SEQUENCE:
            row = measure_run(output,variant,repeat,[x["run"] for x in rows])
            rows.append(row)
            dump(output/"power_results.json",rows)
        dump(output/"progress.json",{"status":"completed","completed":[x["run"] for x in rows]})
    except BaseException as exc:
        dump(output/"progress.json",{"status":"error","error":str(exc),"traceback":traceback.format_exc(),
                                     "completed":[x["run"] for x in rows]})
        raise


if __name__ == "__main__":
    main()
