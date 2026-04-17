# config.py
import numpy as np

# Job classes
N = 4
rewards = np.array([100.0, 50.0, 10.0, 1.0])
probs = np.array([1/3, 1/12, 1/4, 1/3])

# Sanity check
assert abs(probs.sum() - 1.0) < 1e-8

# Traffic parameters
lam = 1e5          # packets per second
c = 0.5            # fraction of lambda as capacity
lambda_cap = c * lam

# Simulation controls
window_T = 0.001   # seconds per SA iteration (increased for lower variance)
