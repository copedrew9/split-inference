class FixedController:
    name = "fixed"

    def __init__(self, k):
        self.k = k

    def choose(self, context):
        return self.k

    def update(self, k, context, latency_ms):
        pass