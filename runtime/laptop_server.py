import torch
import numpy as np
from runtime import common
from PIL import Image
import time
import traceback
import io
import zmq, json
import config

def make_server_socket():
    sock = zmq.Context.instance().socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)                              # close immediately on shutdown
    sock.bind(f"tcp://{config.LAPTOPADDR}:{config.ZMQ_PORT}")    # cable address only
    return sock

def rebuild_and_run(header_bytes, payload, blocks):
        header = json.loads(header_bytes)
        k = header["k"]
        assert k in range(5), f"server got split {k}, expected 0-4"
        if k == 0:
            x = common.preprocess(Image.open(io.BytesIO(payload)))
        else:
            q = np.frombuffer(payload, dtype=np.uint8).reshape(header["shape"]).copy()
            x = common.dequantize(torch.from_numpy(q), header["scale"], header["lo"])
        output = common.run_blocks(blocks, x, k, 5)
        pred = output.argmax(dim=1).item()
        return pred


@torch.inference_mode()
def main():
    blocks = common.build_blocks(config.LAPTOPTORCHTHREADS)
    sock = make_server_socket()
    print(f"listening on {config.LAPTOPADDR}:{config.ZMQ_PORT}")
    i = 0
    try:
        while True:   
            header_bytes, payload = sock.recv_multipart()
            i += 1
            t0 = time.perf_counter()
            try:
                pred = rebuild_and_run(header_bytes, payload, blocks)
                server_ms = (time.perf_counter() - t0) * 1000
                sock.send_json({"pred": pred, "server_ms": server_ms})
            except Exception as e:
                print(f"request failed: {type(e).__name__}: {e}")
                traceback.print_exc()
                server_ms = (time.perf_counter() - t0) * 1000
                sock.send_json({"pred": -1, "server_ms": server_ms})
            if i % 100 == 0 :
                print(f"Received request #{i}")
    finally:
        sock.close()

if __name__ == "__main__":
    main()