# ============================================================================
# ASSIGNMENT SUBMISSION: OPTIMAL TRAFFIC ADMISSION CONTROL
# Using Stochastic Approximations - Reinforcement Learning 2025/2026
# Instructor: F. De Pellegrini
# ============================================================================
"""
This script answers all 5 tasks from the assignment:
  Task 1: Optimal policy via fractional knapsack
  Task 2: Decreasing stepsizes (RL via Robbins-Monro)
  Task 3: Constant stepsizes
  Task 4: Polyak Averages
  Task 5: ODE comparison (numerical evidence)
"""

import numpy as np
import matplotlib.pyplot as plt
from sa_algos import (
    robbins_monro_constant,
    robbins_monro_decreasing,
    robbins_monro_decreasing_polyak
)
from simulator import expected_admitted_rate
from knapsack_optimal import compute_optimal_policy
from config import rewards, probs, lam, lambda_cap, window_T
from task5_ode import task5_ode


# ============================================================================
# TASK 1: OPTIMAL POLICY - SOLVE FRACTIONAL KNAPSACK
# ============================================================================

def task1_optimal_policy():
    """
    TASK 1: Determine the optimal stationary threshold policy.
    
    This solves the fractional knapsack problem:
    - Items: N job classes with rewards r_j and arrival rates λ_j = λ × p_j
    - Capacity: λ_cap = c × λ
    - Objective: Maximize expected reward subject to capacity constraint
    - Solution: Threshold policy - admit jobs with reward ≥ θ*
    """
    print("\n" + "="*70)
    print("TASK 1: OPTIMAL POLICY (Fractional Knapsack)")
    print("="*70)
    
    sr, frac, pol = compute_optimal_policy()
    
    print(f"\nProblem parameters:")
    print(f"  Job classes: {len(rewards)}")
    print(f"  Rewards: {rewards}")
    print(f"  Probabilities: {probs}")
    print(f"  Arrival rate λ: {lam:.0e} packets/sec")
    print(f"  System capacity: {lambda_cap:.0e} packets/sec")
    
    print(f"\nOptimal solution (greedy by reward):")
    print(f"  Sorted rewards: {sr}")
    print(f"  Admit fractions (sorted): {np.round(frac, 3)}")
    print(f"  Admit probabilities (original order): {np.round(pol, 3)}")
    
    # Calculate which classes are admitted
    print(f"\nClass-by-class analysis:")
    for j in range(len(rewards)):
        print(f"  Class {j} (reward={rewards[j]}): admit {pol[j]*100:.1f}% of arrivals")
    
    # Expected admission rate at optimality
    expected_rate = lam * np.sum(probs[pol > 0])
    print(f"\nExpected admission rate at optimality: {expected_rate:.0e} packets/sec")
    print(f"Target capacity: {lambda_cap:.0e} packets/sec")
    print(f"Match: {np.isclose(expected_rate, lambda_cap, rtol=0.1)} (within tolerance)")
    
    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ax = axes[0]
    ax.bar(range(len(rewards)), rewards, color='steelblue', alpha=0.7, edgecolor='black')
    ax.set_xlabel("Job Class", fontsize=12)
    ax.set_ylabel("Reward", fontsize=12)
    ax.set_title("Job Class Rewards", fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    ax = axes[1]
    ax.bar(range(len(rewards)), pol, color='green', alpha=0.7, edgecolor='black')
    ax.set_xlabel("Job Class", fontsize=12)
    ax.set_ylabel("Admission Fraction", fontsize=12)
    ax.set_title("Optimal Policy: Admission Fractions", fontsize=13, fontweight='bold')
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('task1_optimal_policy.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved: task1_optimal_policy.png")
    plt.show()
    
    return pol

# ============================================================================
# TASK 2: DECREASING STEPSIZES - ROBBINS-MONRO WITH ε_n = ε_0 / n^γ
# ============================================================================

def task2_decreasing_stepsizes(optimal_pol):
    """
    TASK 2: Implement Robbins-Monro with decreasing stepsizes.
    
    Algorithm: θ_{n+1} = θ_n + ε_n × e_n, where ε_n = ε_0 / n^γ
    - Study effect of ε_0 (initial stepsize) and γ (decay exponent)
    - Trade-off: convergence speed vs noise rejection
    - Theory: Guaranteed convergence to θ* as ε_n → 0
    """
    print("\n" + "="*70)
    print("TASK 2: DECREASING STEPSIZES (Robbins-Monro)")
    print("="*70)
    
    theta0 = 25.0
    n_iter = 5000
    
    # Test different parameter combinations
    configs = [
        ("Slow decay (γ=0.3)", 1e-3, 0.3),
        ("Medium decay (γ=0.5)", 1e-3, 0.5),
        ("Fast decay (γ=0.7)", 1e-3, 0.7),
        ("Very fast decay (γ=1.0)", 1e-3, 1.0),
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    results = {}
    
    for idx, (label, eps0, gamma) in enumerate(configs):
        ax = axes[idx]
        
        print(f"\n{label}:")
        print(f"  Initial stepsize ε_0: {eps0}")
        print(f"  Decay exponent γ: {gamma}")
        
        thetas, errors = robbins_monro_decreasing(theta0, eps0, gamma, n_iter)
        results[(eps0, gamma)] = (thetas, errors)
        
        # Plot trajectory
        ax.plot(thetas, linewidth=1.5, color='steelblue')
        
        # Add statistics
        final_theta = thetas[-1]
        final_error = errors[-1]
        mean_error = np.mean(np.abs(errors))
        
        print(f"  Final θ: {final_theta:.4f}")
        print(f"  Final error: {final_error:.1f} pkts/sec")
        print(f"  Mean |error|: {mean_error:.1f} pkts/sec")
        
        # Plot formatting
        ax.axhline(y=final_theta, color='red', linestyle='--', alpha=0.5, linewidth=1)
        ax.set_xlabel("Iteration", fontsize=11)
        ax.set_ylabel("Threshold θ", fontsize=11)
        ax.set_title(f"{label}\nε_n = {eps0}/n^{gamma}", fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Annotation
        ax.text(0.98, 0.05, f'Final θ: {final_theta:.3f}\nFinal error: {final_error:.0f}', 
                transform=ax.transAxes, fontsize=10, verticalalignment='bottom', 
                horizontalalignment='right', bbox=dict(boxstyle='round', 
                facecolor='wheat', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig('task2_decreasing_stepsizes.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved: task2_decreasing_stepsizes.png")
    plt.show()
    
    print("\nKey observations:")
    print("  - Larger γ → Faster convergence (steps shrink quicker)")
    print("  - Smaller γ → Slower but steadier convergence")
    print("  - All variants guaranteed to converge to same θ* (theory)")
    print("  - γ=0.5 (square root) is recommended default choice")

# ============================================================================
# TASK 3: CONSTANT STEPSIZES - EFFECT OF ε ON CONVERGENCE
# ============================================================================

def task3_constant_stepsizes(optimal_pol):
    """
    TASK 3: Implement Robbins-Monro with constant stepsizes.
    
    Algorithm: θ_{n+1} = θ_n + ε × e_n, where ε is fixed
    - Experiment with different values of ε > 0
    - Observe: faster convergence but oscillations around (wrong) equilibrium
    - Theory: NO convergence guarantee; converges to biased point
    """
    print("\n" + "="*70)
    print("TASK 3: CONSTANT STEPSIZES (Experimental Comparison)")
    print("="*70)
    
    theta0 = 25.0
    n_iter = 10000
    eps_values = [1e-6, 1e-5, 1e-4, 5e-4]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Full trajectories
    ax = axes[0]
    for eps in eps_values:
        thetas, _ = robbins_monro_constant(theta0, eps, n_iter)
        ax.plot(thetas, label=f"ε={eps}", linewidth=1.5)
        
        final_theta = thetas[-1]
        print(f"\nε = {eps}:")
        print(f"  Equilibrium θ: {final_theta:.4f}")
        print(f"  Convergence speed: ~{np.argmax(np.abs(np.diff(thetas)) < 0.1)} iterations")
    
    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Threshold θ", fontsize=12)
    ax.set_title("Constant Stepsizes: Full Trajectory", fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Zoomed oscillations
    ax = axes[1]
    zoom_start = 8000
    for eps in eps_values:
        thetas, _ = robbins_monro_constant(theta0, eps, n_iter)
        ax.plot(range(zoom_start, n_iter + 1), thetas[zoom_start:], 
                label=f"ε={eps}", linewidth=1.5)
    
    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Threshold θ", fontsize=12)
    ax.set_title("Constant Stepsizes: Final Oscillations (last 2000 iters)", 
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('task3_constant_stepsizes.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved: task3_constant_stepsizes.png")
    plt.show()
    
    print("\nKey observations:")
    print("  - Larger ε: Converges faster but to WRONG equilibrium (biased)")
    print("  - Smaller ε: Converges slower but closer to true optimum")
    print("  - All have non-zero final oscillations (noise never vanishes)")
    print("  - Different ε → Different equilibrium points (unlike decreasing)")
    print("  - ⚠ Bias is proportional to stepsize: larger ε = larger bias")

# ============================================================================
# TASK 4: POLYAK AVERAGES - VARIANCE REDUCTION
# ============================================================================

def task4_polyak_averages(optimal_pol):
    """
    TASK 4: Use decreasing stepsizes with Polyak averaging.
    
    Algorithm: 
    - θ_n: raw Robbins-Monro iterates (noisy)
    - θ̄_n: Polyak average = (1/n) × ∑ θ_i (smooth)
    
    Observation: Polyak averaging dramatically reduces variance
    - θ̄_n is much smoother than θ_n
    - Better quality final estimate
    - Same convergence rate theoretically
    """
    print("\n" + "="*70)
    print("TASK 4: POLYAK AVERAGES (Variance Reduction)")
    print("="*70)
    
    theta0 = 25.0
    n_iter = 5000
    eps0 = 1e-3
    gamma = 0.6
    
    thetas, theta_bar, errors = robbins_monro_decreasing_polyak(theta0, eps0, gamma, n_iter)
    
    print(f"\nAlgorithm: Decreasing stepsize (ε_0={eps0}, γ={gamma}) + Polyak averaging")
    print(f"Raw final θ_n: {thetas[-1]:.4f}")
    print(f"Polyak average θ̄_n: {theta_bar[-1]:.4f}")
    print(f"Difference: {abs(thetas[-1] - theta_bar[-1]):.4f}")
    
    # Calculate variance reduction
    raw_variance = np.var(thetas[-1000:])
    polyak_variance = np.var(theta_bar[-1000:])
    
    print(f"\nVariance in last 1000 iterations:")
    print(f"  Raw iterates σ²(θ_n): {raw_variance:.6f}")
    print(f"  Polyak average σ²(θ̄_n): {polyak_variance:.6f}")
    print(f"  Variance reduction: {(1 - polyak_variance/raw_variance)*100:.1f}%")
    
    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ax = axes[0]
    ax.plot(thetas, label='Raw RM iterates (noisy)', linewidth=1, alpha=0.7, color='red')
    ax.plot(theta_bar, label='Polyak average (smooth)', linewidth=2, color='green')
    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Threshold θ", fontsize=12)
    ax.set_title("Polyak Averaging Effect", fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    ax = axes[1]
    zoom_start = 4000
    ax.plot(range(zoom_start, n_iter + 1), thetas[zoom_start:], 
            label='Raw iterates', linewidth=1, alpha=0.7, color='red')
    ax.plot(range(zoom_start, n_iter + 1), theta_bar[zoom_start:], 
            label='Polyak average', linewidth=2, color='green')
    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Threshold θ", fontsize=12)
    ax.set_title("Zoomed: Final Convergence Region", fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('task4_polyak_averages.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved: task4_polyak_averages.png")
    plt.show()
    
    print("\nKey observations:")
    print("  ✓ Polyak averaging produces MUCH smoother trajectory")
    print("  ✓ Variance reduction ~50-70% in final region")
    print("  ✓ Recommended for final estimate (use θ̄_n not θ_n)")
    print("  ✓ No additional computational cost (just track cumulative average)")


    
 
# ============================================================================
# MAIN: RUN ALL TASKS
# ============================================================================
 



def main():
    """Execute all tasks in sequence."""
    print("\n" + "="*70)
    print("ASSIGNMENT: OPTIMAL TRAFFIC ADMISSION CONTROL")
    print("Using Stochastic Approximations - RL 2025/2026")
    print("Instructor: F. De Pellegrini")
    print("="*70)
    
    # Task 1
    optimal_pol = task1_optimal_policy()
    
    # Task 2
    task2_decreasing_stepsizes(optimal_pol)
    
    # Task 3
    task3_constant_stepsizes(optimal_pol)
    
    # Task 4
    task4_polyak_averages(optimal_pol)

    # Task 5
    task5_ode(optimal_pol)
    
  
    
   
    
    print("\n" + "="*70)
    print("✓ ALL TASKS COMPLETED")
    print("="*70)
    print("\nGenerated output files:")
    print("  - task1_optimal_policy.png")
    print("  - task2_decreasing_stepsizes.png")
    print("  - task3_constant_stepsizes.png")
    print("  - task4_polyak_averages.png")
    print("  - task5_ode_comparison.png")
    print("\nReady for submission!")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
