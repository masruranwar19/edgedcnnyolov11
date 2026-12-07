#!/usr/bin/env python3
# Uji latensi dan akurasi TFLite pada Raspberry Pi.
# Pemakaian:  python3 bench_pi.py --threads 1 4 --warmup 20 --runs 200
import argparse, glob, os, platform, subprocess, time, csv, sys
import numpy as np
from PIL import Image
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter

ap = argparse.ArgumentParser()
ap.add_argument('--models', default='models')
ap.add_argument('--threads', type=int, nargs='+', default=[1, 4])
ap.add_argument('--warmup', type=int, default=20)
ap.add_argument('--runs', type=int, default=200)
ap.add_argument('--out', default='results_pi.csv')
ap.add_argument('--cooldown', type=float, default=30.0, help='detik jeda antar model')
a = ap.parse_args()

def sh(cmd):
    try: return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    except Exception: return ''

def temp_c():
    for p in ('/sys/class/thermal/thermal_zone0/temp',):
        try: return int(open(p).read()) / 1000.0
        except Exception: pass
    return float('nan')

info = dict(
    cpu=sh("grep -m1 'Model name' /proc/cpuinfo | cut -d: -f2") or sh("grep -m1 'Model' /proc/cpuinfo | cut -d: -f2"),
    board=sh('cat /proc/device-tree/model | tr -d "\\0"'),
    mem=sh("grep MemTotal /proc/meminfo | awk '{print $2/1024\" MB\"}'"),
    os=platform.platform(), python=platform.python_version(),
    governor=sh('cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'),
    freq_mhz=sh('cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq'),
)
print('Perangkat:', info)

def load_image(path, size, scale01):
    im = Image.open(path).convert('RGB').resize(size)
    x = np.asarray(im, dtype=np.float32)
    if scale01: x = x / 255.0
    return x[None]

def make_interp(path, threads):
    try: it = Interpreter(model_path=path, num_threads=threads)
    except TypeError: it = Interpreter(model_path=path)
    it.allocate_tensors()
    return it

def prep(x, inp):
    if inp['dtype'] == np.int8:
        s, z = inp['quantization']
        return np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
    if inp['dtype'] == np.uint8:
        s, z = inp['quantization']
        return np.clip(np.round(x / s + z), 0, 255).astype(np.uint8)
    return x.astype(inp['dtype'])

def inputs_for(name, shape):
    shape = [int(v) for v in shape]
    chw = shape[1] == 3 and shape[3] != 3          # YOLO TFLite bisa berformat NCHW
    h, w = (shape[2], shape[3]) if chw else (shape[1], shape[2])
    is_yolo = name.startswith('yolo')
    folder = 'images_yolo' if is_yolo else 'images_' + name.split('_')[0]
    files = sorted(glob.glob(f'{folder}/**/*.jpg', recursive=True) + glob.glob(f'{folder}/**/*.png', recursive=True))
    if files:
        arrs = [load_image(f, (w, h), is_yolo) for f in files]
        real = True
    else:
        rng = np.random.default_rng(0)
        arr = rng.integers(0, 256, (1, h, w, 3)).astype(np.float32)
        arrs = [arr / 255.0 if is_yolo else arr]
        real = False
    if chw:
        arrs = [np.ascontiguousarray(a.transpose(0, 3, 1, 2)) for a in arrs]
    return arrs, real

def accuracy(path, name, threads):
    base = name.split('_')[0]
    root = f'images_{base}'
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(f'{root}/{d}') and d.lower() != 'unlabeled') if os.path.isdir(root) else []
    if not classes or base == 'yolo': return None
    it = make_interp(path, threads)
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    h, w = int(inp['shape'][1]), int(inp['shape'][2])
    ok = n = 0
    for ci, c in enumerate(classes):
        for f in sorted(glob.glob(f'{root}/{c}/*')):
            x = prep(load_image(f, (w, h), False), inp)
            it.set_tensor(inp['index'], x); it.invoke()
            ok += int(np.argmax(it.get_tensor(out['index'])) == ci); n += 1
    return 100.0 * ok / n if n else None

rows = []
paths = sorted(glob.glob(os.path.join(a.models, '*.tflite')))
for p in paths:
    name = os.path.basename(p)[:-7]                 # mis. leaf_int8
    for th in a.threads:
        it = make_interp(p, th)
        inp, out = it.get_input_details()[0], it.get_output_details()[0]
        xs, real = inputs_for(name, inp['shape'])
        t_start = temp_c()
        times = []
        for i in range(a.warmup + a.runs):
            x = prep(xs[i % len(xs)], inp)
            it.set_tensor(inp['index'], x)
            t0 = time.perf_counter()
            it.invoke()
            dt = (time.perf_counter() - t0) * 1000
            it.get_tensor(out['index'])
            if i >= a.warmup: times.append(dt)
        t = np.array(times)
        acc = accuracy(p, name, th) if th == a.threads[0] else None
        row = dict(model=name, threads=th, mean_ms=t.mean(), std_ms=t.std(), median_ms=np.median(t),
                   p95_ms=np.percentile(t, 95), size_mb=os.path.getsize(p) / 1e6, accuracy_pct=acc,
                   real_images=real, temp_start_c=t_start, temp_end_c=temp_c(), **{k: v for k, v in info.items()})
        rows.append(row)
        print(f"{name:12s} th={th}  {t.mean():8.2f} +- {t.std():6.2f} ms  (median {np.median(t):.2f}, p95 {np.percentile(t,95):.2f})"
              f"  acc={acc if acc is None else round(acc,2)}  suhu {t_start:.0f}->{temp_c():.0f} C")
    time.sleep(a.cooldown)

with open(a.out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print('Selesai ->', a.out)
