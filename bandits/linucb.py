# LinUCB Controller Classes - written by Drew Cope
# This is the main controller that will be used for the bandits - combines exploration and exploitation


# Some parameters of the LinUCB classes that determine behavior

#   alpha - a parameter that adjusts how much exploration is emphasized
#   lam - a regularization parameter that helps prevent overfitting
#   gamma - a discount factor that determines how much weight is given to recent observations
#   discounted - a boolean that determines whether or not to use discounting
#   use_context - a boolean that determines whether or not to use context features
#   use_device - a boolean that determines whether or not to use device features
#   n_arms - the number of arms (splits) that the controller can choose from
#   seed - a random seed for reproducibility
#   d - the number of features used in the context vector (1 + use_context + use_device)
#   A - a list of matrices that represent the covariance of the context features for each arm
#   b - a list of vectors that represent the expected reward for each arm
#   rng - a random number generator for choosing arms
#   kind - a string that describes the type of LinUCB controller being used

import numpy as np
from collections import deque


# Original LinUCB controller class that implements the LinUCB algorithm for contextual bandits
# algorithm from "A Contextual-Bandit Approach to Personalized News Article Recommendation" by Li et al. (WWW 2010)
# discounted version from "Weighted Linear Contextual Bandits" by Russac et al. (NeurIPS 2019)
# sliding window version from "Learning to Optimize  under non-stationarity" by Cheung et al. (AISTATS 2019)

# The LinUCB algorithm maintains a linear model for each arm (split) and uses the context features to estimate the expected reward for each arm. 
# It then chooses the arm with the highest upper confidence bound, which balances exploration and exploitation.

class LinUCBController:

    # Initialize the Controller - update its parameters based on the input arguments
    def __init__(self, n_arms=6, alpha=0.5, lam=1.0, seed=0, gamma=0.995, discounted=False, use_context=True, use_device=False):
        # Terms for specific conditions for the controller
        self.discounted = discounted
        self.use_device = use_device
        self.use_context = use_context
        self.d = 1 + int(use_context) + int(use_device)

        # Controller parameters
        self.gamma = gamma
        self.n_arms = n_arms
        self.alpha = alpha
        self.lam = lam

        # Initialize the matrices and vectors for each arm
        self.A = [self.lam*np.eye(self.d) for _ in range(self.n_arms)]
        self.b = [np.zeros(self.d) for _ in range(self.n_arms)]

        # Rng for reproducibility
        self.rng = np.random.default_rng(seed)

        # Tracking the name of the controller for logging and debugging purposes
        kind = f"dlinucb_g{gamma}" if discounted else "linucb" + ("_dev" if use_device else "")
        self.name = f"{kind}_a{alpha}" + ("" if use_context else "_noctx") + ("_dev" if use_device else "")

    # Compute the features for the context vector based on the input context dictionary
    # The features are based on the bandwidth, device slowdown, and a bias term
    def features(self, context):
        bw = context.get("bw_mbps") or 50.0 # default to 50 Mbit/s if not provided
        x = []

        # Uses the controller types to determine which features to include in the context vector
        if self.use_context: x.append(1.0 / bw)

        if self.use_device:  x.append(context.get("slowdown") or 1.0)
        
        x.append(1.0)
        return np.array(x)

    # Based on the context features, choose the arm (split) that maximizes the upper confidence bound
    # Returns the index of the chosen arm
    def choose(self, context):
        x = self.features(context) # update the context features based on the input context dictionary
        scores = np.empty(self.n_arms)
        
        for a in range(self.n_arms):
            theta = np.linalg.solve(self.A[a], self.b[a]) # compute the expected reward for each arm based on the context features
            bonus = np.sqrt(x @ np.linalg.solve(self.A[a], x)) # compute the exploration bonus for each arm based on the context features
            scores[a] = theta @ x + self.alpha * bonus # update the scores for each arm
        
        
        best = scores.max() 
        ties = np.flatnonzero(scores >= best - 1e-12)
        return int(self.rng.choice(ties)) # uses rng to ensure that the choice is reproducible and not biased towards any particular arm in case of ties

    # Update the controller's parameters based on the observed latency for the chosen arm
    # The update is based on the observed latency and the context features, and it adjusts the expected reward and covariance matrices for the chosen arm
    # The update is also discounted if the discounted parameter is set to True, which gives more weight to recent observations and less weight to older observations
    def update(self, k, context, latency_ms):
        latency_ms = min(latency_ms, 500.0) # cap the latency to 500 ms to avoid extreme values that could skew the model 

        # Discounted model - use gamma as a discount factor to give more weight to recent observations and less weight to older observations
        if self.discounted:
            for a in range(self.n_arms):
                self.A[a] = self.gamma * self.A[a] + (1 - self.gamma) * self.lam * np.eye(self.d)
                self.b[a] = self.b[a]*self.gamma

        # Update the matrices and vectors for the chosen arm
        x = self.features(context)
        r = -latency_ms / 100
        self.A[k] += np.outer(x, x)
        self.b[k] += r * x

# Sliding Window LinUCB Controller - maintains a history of the last N observations and uses them to update the model

class SWLinUCBController(LinUCBController):

    # Initialize the Sliding Window LinUCB Controller - update its parameters based on the input arguments - inherits many from the LinUCBController class
    def __init__(self, window=100, **kwargs):
        super().__init__(**kwargs)
        self.history = deque(maxlen=window) # deque to maintain a history of the last N observations for the sliding window update, but automaitcally loses the correct element
        self.name = f"swlinucb_w{window}_a{self.alpha}" + ("" if self.use_context else "_noctx")

    # Override the choose method to update the model based on the history of observations before choosing the arm (split) that maximizes the upper confidence bound
    # Returns the index of the chosen arm
    def choose(self, context):
        self.A = [self.lam * np.eye(self.d) for _ in range(self.n_arms)]
        self.b = [np.zeros(self.d) for _ in range(self.n_arms)]
        for k, x, r in self.history:
            self.A[k] += np.outer(x, x)
            self.b[k] += r * x
        return super().choose(context)

    # Override the update method to add the new observation to the history of observations and update the model based on the history of observations
    # The update is based on the observed latency and the context features, and it adjusts the expected reward and covariance matrices for the chosen arm
    def update(self, k, context, latency_ms):
        latency_ms = min(latency_ms, 500.0) 
        x = self.features(context)
        self.history.append((k, x, -latency_ms/100))
    