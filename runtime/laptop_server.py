# laptop_server.py
# This file implements the server-side of the split inference system, which runs on the laptop. It listens for incoming requests from the Raspberry Pi, processes the requests by running the appropriate blocks of the neural network model, and sends back the predictions along with timing information.

import torch
import numpy as np
from runtime import common
from PIL import Image
import time
import traceback
import io
import zmq, json
import config

# Make a ZeroMQ socket for the server to listen for incoming requests from the Raspberry Pi. The socket is configured to use the REP (reply) pattern, which allows it to receive requests and send back responses. The socket is bound to the laptop's Ethernet address and the specified port for communication.
def make_server_socket():
    sock = zmq.Context.instance().socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)                              # close immediately on shutdown
    sock.bind(f"tcp://{config.LAPTOPADDR}:{config.ZMQ_PORT}")    # cable address only
    return sock

# This function rebuilds the input tensor from the received header and payload, runs the appropriate blocks of the neural network model based on the split index (k), and returns the predicted class label
def rebuild_and_run(header_bytes, payload, blocks):
        header = json.loads(header_bytes)
        k = header["k"]
        assert k in range(5), f"server got split {k}, expected 0-4"

        # Handles the case where the split index is 0 (no split) by preprocessing the received JPEG image and running the entire model on the laptop. 
        if k == 0:
            x = common.preprocess(Image.open(io.BytesIO(payload)))
        
        # Otherwise, for splits 1-4, it dequantizes the received payload to reconstruct the intermediate tensor and runs the remaining blocks of the model on the laptop to obtain the final output.
        else:
            q = np.frombuffer(payload, dtype=np.uint8).reshape(header["shape"]).copy()
            x = common.dequantize(torch.from_numpy(q), header["scale"], header["lo"])
        output = common.run_blocks(blocks, x, k, 5)
        pred = output.argmax(dim=1).item()
        return pred


@torch.inference_mode() # start inference
def main():
    blocks = common.build_blocks(config.LAPTOPTORCHTHREADS)
    sock = make_server_socket()
    print(f"listening on {config.LAPTOPADDR}:{config.ZMQ_PORT}")
    i = 0

    # try-finally ensures that the socket is properly closed in case of error or user exit
    try:
        while True:   
            header_bytes, payload = sock.recv_multipart()
            i += 1
            t0 = time.perf_counter()  # times the processing of the request to measure server-side latency
            try:
                pred = rebuild_and_run(header_bytes, payload, blocks)
                server_ms = (time.perf_counter() - t0) * 1000 # computes the server-side latency in milliseconds for processing the request
                sock.send_json({"pred": pred, "server_ms": server_ms})
            except Exception as e: # catches any exception that occurs during the processing of the request, logs the error, and sends back a response indicating failure
                print(f"request failed: {type(e).__name__}: {e}")
                traceback.print_exc()
                server_ms = (time.perf_counter() - t0) * 1000  # computes the server-side latency even in case of failure
                sock.send_json({"pred": -1, "server_ms": server_ms})
            if i % 100 == 0 : # Helps keep track of the number of requests processed and provides feedback to the user every 100 requests
                print(f"Received request #{i}")
    finally:
        sock.close()

if __name__ == "__main__":
    main()