import numpy as np
from collections import deque

class LinUCBController:

    def __init__(self, n_arms=6, alpha=0.5, lam=1.0, seed=0, gamma=0.995, discounted=False, use_context=True):
        self.discounted = discounted
        self.use_context = use_context
        self.d = 2 if use_context else 1
        self.sliding_window = sliding_window
        self.gamma = gamma
        self.n_arms = n_arms
        self.alpha = alpha
        self.lam = lam
        self.A = [self.lam*np.eye(self.d) for _ in range(self.n_arms)]
        self.b = [np.zeros(self.d) for _ in range(self.n_arms)]
        self.rng = np.random.default_rng(seed)
        kind = f"dlinucb_g{gamma}" if discounted else "linucb"
        self.name = f"{kind}_a{alpha}" + ("" if use_context else "_noctx")

    def features(self, context):
        bw = context.get("bw_mbps") or 50.0 
        if self.use_context:
            return np.array([1.0 / bw, 1.0])     
        return np.array([1.0])
    
    def choose(self, context):
        x = self.features(context)
        scores = np.empty(self.n_arms)
        for a in range(self.n_arms):
            theta = np.linalg.solve(self.A[a], self.b[a])
            bonus = np.sqrt(x @ np.linalg.solve(self.A[a], x))
            scores[a] = theta @ x + self.alpha * bonus

        best = scores.max()
        ties = np.flatnonzero(scores >= best - 1e-12)
        return int(self.rng.choice(ties))



    def update(self, k, context, latency_ms):
        latency_ms = min(latency_ms, 500.0) 
        if self.discounted:
            for a in range(self.n_arms):
                self.A[a] = self.gamma * self.A[a] + (1 - self.gamma) * self.lam * np.eye(2)
                self.b[a] = self.b[a]*self.gamma
        x = self.features(context)
        r = -latency_ms / 100
        self.A[k] += np.outer(x, x)
        self.b[k] += r * x

class SWLinUCBController(LinUCBController):
    def __init__(self, window=100, **kwargs):
        super().__init__(**kwargs)
        self.history = deque(maxlen=window)
        self.name = f"swlinucb_w{window}_a{self.alpha}" + ("" if self.use_context else "_noctx")

    def choose(self, context):
        self.A = [self.lam * np.eye(self.d) for _ in range(self.n_arms)]
        self.b = [np.zeros(self.d) for _ in range(self.n_arms)]
        for k, x, r in self.history:
            self.A[k] += np.outer(x, x)
            self.b[k] += r * x
        return super().choose(context)
    
    def update(self, k, context, latency_ms):
        latency_ms = min(latency_ms, 500.0) 
        x = self.features(context)
        self.history.append((k, x, -latency_ms/100))
    