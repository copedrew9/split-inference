# fixed.py
# This file implements a fixed controller for the split inference system. The FixedController class allows the
# user to specify a fixed split index (k) that will be used for all requests, regardless of the context or observed latencies. 
# This controller is useful for testing and benchmarking purposes, as it provides a simple baseline for comparison with more sophisticated controllers like LinUCB.

class FixedController:
    name = "fixed"

    def __init__(self, k):
        self.k = k

    def choose(self, context):
        return self.k

    def update(self, k, context, latency_ms):
        pass