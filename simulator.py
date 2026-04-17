# simulator.py
import numpy as np
from config import rewards, probs, lam, lambda_cap, window_T

rng = np.random.default_rng()

def sample_class():
    """Return (class_index, reward) for one arrival."""
    j = rng.choice(len(rewards), p=probs)
    return j, rewards[j]

def simulate_window(theta):
    """
    Simulate arrivals during a time window and return:
    - admitted_count
    - total_arrivals
    - empirical_admitted_rate (per second)
    """
    # Number of arrivals ~ Poisson(lambda * T)
    n_arrivals = rng.poisson(lam * window_T)

    admitted = 0
    for _ in range(n_arrivals):
        _, r = sample_class()
        # Threshold policy: admit if reward >= theta
        if r >= theta:
            admitted += 1

    # Avoid division by zero if no arrivals (rare with large lam * T)
    if window_T > 0:
        admitted_rate = admitted / window_T
    else:
        admitted_rate = 0.0

    return admitted, n_arrivals, admitted_rate

def error_theta(theta):
    """Compute stochastic error e = lambda_hat(theta) - lambda_cap."""
    _, _, admitted_rate = simulate_window(theta)
    return admitted_rate - lambda_cap

def expected_admitted_rate(theta):
    # admit all classes with reward >= theta
    mask = rewards >= theta
    return lam * probs[mask].sum()


