import torch
from runtime import common
from PIL import Image
import time
import csv
import io
import zmq, json
from bandits.registry import add_controller_args, make_controller
from bandits.device import ComputeMonitor
import argparse
import config
from pathlib import Path

# Argument parser for command-line options, allowing the user to specify the number of requests, output file, duration, run ID, bandwidth trace, and controller parameters
ap = argparse.ArgumentParser()
ap.add_argument("--requests", type=int, default=200, help="images to send (default 200)")               # Request count for the number of images to send to the server for inference (default 200)
ap.add_argument("--out", default="experiments/logs/test.csv", help="where to write the log")            # Output file path for logging the results of the inference requests (default "experiments/logs/test.csv") 
ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds")            # Duration in seconds for how long to run the inference requests before stopping (default None, meaning it will run for the specified number of requests)
ap.add_argument("--run-id", default="test", help="label for this run, e.g. e2_linucb_run1")             # Run ID label for identifying the specific run of the inference requests (default "test")
ap.add_argument("--trace", default="none", help="bandwidth trace in use: none, stable, step_drop")      # Bandwidth trace option for simulating different network conditions during the inference requests (default "none", meaning no specific trace is used)
add_controller_args(ap)
args = ap.parse_args()



FIELDS = ["t_wall", "run_id", "controller", "trace", "i", "image", "label",
          "k", "pred", "correct", "ok", "bytes_sent",
          "pi_ms", "server_ms", "transfer_ms", "total_ms", "bw_est_mbps","cpu_temp_c", "cpu_mhz", "slowdown_est"]
TEMP_FILE = Path("/sys/class/thermal/thermal_zone0/temp")               # millidegrees C
FREQ_FILE = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")  # kHz

def make_socket():
    sock = zmq.Context.instance().socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, 5000)   # without this, zmq.Again never happens
    sock.setsockopt(zmq.LINGER, 0)        # lets a stuck socket close immediately
    sock.connect(f"tcp://{config.LAPTOPADDR}:{config.ZMQ_PORT}")
    return sock

def read_sys(path):
    try:
        return round(int(path.read_text()) / 1000, 1)
    except (OSError, ValueError):
        return ""

def keep_going(i, start):
    if args.duration is not None:
        return time.time() - start < args.duration
    return i < args.requests

def do_request(sock, blocks, jpeg, k):
    
    header, payload, pred = {"k": k}, b"", -1
    t0 = time.perf_counter()
    if k == 0:
        payload = jpeg
    else:
        x = common.preprocess(Image.open(io.BytesIO(jpeg)))
        mid = common.run_blocks(blocks, x, 0, k)
        if k == 5:
            pred = mid.argmax(dim=1).item()
        else:
            q, scale, lo = common.quantize(mid)
            header.update(shape=list(q.shape), scale=scale, lo=lo)
            payload = q.numpy().tobytes()
    pi_ms = (time.perf_counter() - t0) * 1000

    server_ms, ok = 0.0, True
    if k < 5:
        try:
            sock.send_multipart([json.dumps(header).encode(), payload])
            reply = sock.recv_json()
            pred, server_ms = reply["pred"], reply["server_ms"]
        except zmq.Again:
            ok = False
    total_ms = (time.perf_counter() - t0) * 1000
    return pred, ok, len(payload), pi_ms, server_ms, total_ms

def read_temp_c():
    with open(TEMP_FILE) as f:
        return int(f.read()) / 1000

@torch.inference_mode()
def main():
    blocks = common.build_blocks()
    torch.set_num_threads(config.PITORCHTHREADS)
    images = common.load_stream()
    controller = make_controller(args)
    monitor = ComputeMonitor(server_host=args.server_host)
    bandwidth_estimation = None
    sock = make_socket()
    f = open(args.out, "w", newline="")
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    writer.writeheader()

    for k in range(6):                        
        for j in range(2):                    
            _, ok, *_ = do_request(sock, blocks, images[j][1], k)
            if not ok:
                sock.close()
                sock = make_socket()

    start, i = time.time(), 0
    try:
        while keep_going(i, start):
            name, jpeg, label = images[i % len(images)]
            cpu_temp = read_temp_c()
            context = {"bw_mbps": bandwidth_estimation or 0.0, "cpu_mhz": read_sys(FREQ_FILE), "slowdown": monitor.slowdown, "temp_c": cpu_temp}
            k = controller.choose(context)

            pred, ok, nbytes, pi_ms, server_ms, total_ms = do_request(sock, blocks, jpeg, k)
            monitor.update(k, pi_ms, ok)
            if not ok:
                sock.close()
                sock = make_socket()
            transfer_ms = total_ms - pi_ms - server_ms

            if ok and k < 5 and transfer_ms > 0 :
                bandwidth_estimation = nbytes * 8 / (transfer_ms * 1000)

            writer.writerow({
                "t_wall": round(time.time(), 3), "run_id": args.run_id,
                "controller": controller.name, "trace": args.trace,
                "i": i, "image": name, "label": label, "k": k, "pred": pred,
                "correct": int(pred == label), "ok": int(ok), "bytes_sent": nbytes,
                "pi_ms": round(pi_ms, 3), "server_ms": round(server_ms, 3),
                "transfer_ms": round(transfer_ms, 3), "total_ms": round(total_ms, 3),
                "bw_est_mbps": round(bandwidth_estimation, 3) if bandwidth_estimation else "",
                "cpu_temp_c": cpu_temp, "cpu_mhz": read_sys(FREQ_FILE), "slowdown_est": context["slowdown"]
            })
            f.flush()
            controller.update(k, context, total_ms)
            i += 1
    finally:
        f.close()
        sock.close()
        

if __name__ == "__main__":
    main()
