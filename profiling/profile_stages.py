# profile_stages.py -- profile ResNet-18 stage by stage on this machine
# AI-assisted code generation for this non-researched profiling code - profiles the ResNet-18 model stage by stage on the Raspberry Pi and laptop, generating CSV files for later analysis and simulation.


"""Profile ResNet-18 stage by stage on this machine.

Run the same script on both machines, from the repo root with the venv active:

    python profiling/profile_stages.py

It writes profiling/results/profile_<hostname>.csv (one row per split point)
and profile_<hostname>.meta.json (environment details for the report).

Split points (k = number of blocks run on the Pi):
    k=0  send the raw input, the laptop runs everything
    k=1  after stage 1 (stem + layer1)
    k=2  after stage 2
    k=3  after stage 3
    k=4  after stage 4
    k=5  everything on the Pi, send only the predicted label
"""
import argparse
import csv
import json
import platform
import socket
import statistics
import time
from pathlib import Path
import io
import numpy as np
from PIL import Image
from runtime.common import preprocess, dequantize, build_blocks, quantize
import torch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "profiling" / "results"
HEADER_BYTES = 8  # float32 scale + float32 offset sent with each uint8 tensor
LABEL_BYTES = 8  # int64 class index when everything runs on the Pi



def time_preprocess(n=50, warmup=5):
    stream = ROOT / "experiments" / "test_stream.txt"
    data_dir = ROOT / "data" / "imagenette2-320"
    paths = [ln.strip() for ln in stream.read_text().splitlines() if ln.strip()][:n]
    jpegs = [(data_dir / p).read_bytes() for p in paths]
    for b in jpegs[:warmup]:
        preprocess(Image.open(io.BytesIO(b)))
    samples = []
    for b in jpegs:
        t0 = time.perf_counter()
        preprocess(Image.open(io.BytesIO(b)))
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def unpack(payload, shape, scale, lo):
    q = np.frombuffer(payload, dtype=np.uint8).reshape(shape).copy()
    return dequantize(torch.from_numpy(q), scale, lo)

def time_ms(fn, x, warmup, runs):
    for _ in range(warmup):
        fn(x)
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(x)
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return statistics.median(samples), samples[int(0.9 * (len(samples) - 1))]


def raw_input_bytes(max_images=100):
    """Bytes sent at split 0.

    Uses the median JPEG size of the test stream when the dataset and
    experiments/test_stream.txt exist; otherwise uncompressed 224x224 RGB.
    """
    stream = ROOT / "experiments" / "test_stream.txt"
    data_dir = ROOT / "data" / "imagenette2-320"
    if stream.exists() and data_dir.exists():
        lines = [ln.strip() for ln in stream.read_text().splitlines() if ln.strip()]
        sizes = [(data_dir / p).stat().st_size for p in lines[:max_images] if (data_dir / p).exists()]
        if sizes:
            return int(statistics.median(sizes)), "median JPEG from test stream"
    return 224 * 224 * 3, "uncompressed uint8 RGB (no test stream found)"


def cpu_temp_c():
    """CPU temperature if the OS exposes it (works on the Pi), else None."""
    path = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        return int(path.read_text().strip()) / 1000.0
    except (OSError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=50, help="timed runs per block (default 50)")
    ap.add_argument("--warmup", type=int, default=10, help="untimed warm-up runs per block (default 10)")
    ap.add_argument("--no-weights", action="store_true", help="skip the pretrained-weight download (timing is the same)")
    args = ap.parse_args()

    torch.manual_seed(0)
    host = socket.gethostname()
    RESULTS.mkdir(parents=True, exist_ok=True)

    blocks = build_blocks(pretrained=not args.no_weights)
    x = torch.randn(1, 3, 224, 224)
    raw_bytes, raw_note = raw_input_bytes()
    temp_start = cpu_temp_c()

    pre_ms = time_preprocess()
    rows = [{
        "split": 0, "block": "raw input", "median_ms": 0.0, "p90_ms": 0.0, "quant_ms": 0.0,
        "out_shape": "1x3x224x224", "bytes_fp32": x.numel() * 4, "bytes_sent": raw_bytes, "pre_ms": round(pre_ms, 3), "dequant_ms": 0.0, "note": raw_note,
    }]

    with torch.inference_mode():
        for k, (name, block) in enumerate(blocks, start=1):
            med, p90 = time_ms(block, x, args.warmup, args.runs)
            y = block(x)
            if name == "head":
                deq_ms, quant_ms, sent, note = 0.0, 0.0, LABEL_BYTES, "label only"
            else:
                quant_ms, _ = time_ms(quantize, y, args.warmup, args.runs)
                q, scale, lo = quantize(y)
                payload = q.numpy().tobytes()
                deq_ms, _ = time_ms(lambda p: unpack(p, list(q.shape), scale, lo), payload, args.warmup, args.runs)
                sent, note = y.numel() + HEADER_BYTES, "uint8 tensor + 8-byte header"
            rows.append({
                "split": k, "block": name, "median_ms": round(med, 3), "p90_ms": round(p90, 3),
                "quant_ms": round(quant_ms, 3), "out_shape": "x".join(map(str, y.shape)),
                "bytes_fp32": y.numel() * 4, "bytes_sent": sent, "pre_ms": 0.0, "dequant_ms": round(deq_ms, 3), "note": note,
            })
            x = y

    out_csv = RESULTS / f"profile_{host}.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    meta = {
        "host": host,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "runs": args.runs,
        "warmup": args.warmup,
        "pretrained_weights": not args.no_weights,
        "cpu_temp_start_c": temp_start,
        "cpu_temp_end_c": cpu_temp_c(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (RESULTS / f"profile_{host}.meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\n{host} ({meta['machine']}, torch {meta['torch']}, {meta['threads']} threads)")
    print(f"{'k':>2}  {'block':<10} {'median ms':>10} {'p90 ms':>8} {'quant ms':>9} {'sent bytes':>11}  out shape")
    for r in rows:
        print(f"{r['split']:>2}  {r['block']:<10} {r['median_ms']:>10.2f} {r['p90_ms']:>8.2f} "
              f"{r['quant_ms']:>9.2f} {r['bytes_sent']:>11,}  {r['out_shape']}")
    if meta["cpu_temp_start_c"] is not None:
        print(f"CPU temperature: {meta['cpu_temp_start_c']:.1f} C at start, {meta['cpu_temp_end_c']:.1f} C at end")
    print(f"\nSaved {out_csv.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
