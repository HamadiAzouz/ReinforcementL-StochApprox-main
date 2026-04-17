# knapsack_optimal.py
import numpy as np
from config import rewards, probs, lam, lambda_cap

def compute_optimal_policy():
    # Expected arrival per class
    lambda_j = lam * probs

    # Sort by reward descending (already sorted, but keep it generic)
    idx = np.argsort(-rewards)
    sorted_rewards = rewards[idx]
    sorted_lambda = lambda_j[idx]

    remaining_cap = lambda_cap
    admit_fraction = np.zeros_like(sorted_rewards)

    for i, rate in enumerate(sorted_lambda):
        if remaining_cap <= 0:
            break
        if rate <= remaining_cap:
            admit_fraction[i] = 1.0
            remaining_cap -= rate
        else:
            admit_fraction[i] = remaining_cap / rate
            remaining_cap = 0.0

    # Map back to original order if you want
    policy = np.zeros_like(rewards, dtype=float)
    policy[idx] = admit_fraction

    return sorted_rewards, admit_fraction, policy

if __name__ == "__main__":
    sr, frac, pol = compute_optimal_policy()
    print("Sorted rewards:", sr)
    print("Admit fractions (sorted):", frac)
    print("Admit probabilities per original class:", pol)
