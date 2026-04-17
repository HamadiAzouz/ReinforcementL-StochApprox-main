# Stochastic Approximation for Adaptive Threshold Control
## Complete Results with Visual Analysis

## Overview

This project implements stochastic approximation algorithms to solve an **adaptive admission control problem** in a queuing network. The goal is to find an optimal threshold policy that maximizes system efficiency while respecting capacity constraints. The project explores various stochastic approximation techniques including Robbins-Monro algorithms with constant and decreasing stepsizes, Polyak averaging, and comparison with ordinary differential equations (ODE) solutions.

---

## Problem Statement

### Context
The system models a traffic network with multiple job classes arriving according to a Poisson process. Each job class has:
- A **reward value** (importance/priority)
- An **arrival probability** distribution

### Objective
Design an **admission control threshold θ** such that:
- Jobs with reward ≥ θ are admitted
- Jobs with reward < θ are rejected
- The total admitted traffic rate equals a target capacity (λ_cap)

This optimizes the trade-off between system throughput and resource utilization.

---

## Project Structure

### Core Files

#### `config.py`
Centralized configuration containing all system parameters:
- **Job Classes**: 4 classes with rewards [100, 50, 10, 1]
- **Arrival Probabilities**: [1/3, 1/12, 1/4, 1/3]
- **Traffic Rate**: λ = 10^5 packets/second
- **Capacity**: λ_cap = 50,000 packets/second (50% of traffic)
- **Window Duration**: T = 0.01 seconds per SA iteration

#### `simulator.py`
Implements the stochastic simulation engine:
- **`sample_class()`**: Generates random job arrivals with correct class distributions
- **`simulate_window(theta)`**: Simulates admissions during a time window under threshold θ
  - Returns: number admitted, total arrivals, empirical admission rate
- **`error_theta(theta)`**: Computes the stochastic error e = λ_hat(θ) - λ_cap
  - This is the gradient signal used by stochastic approximation algorithms
- **`expected_admitted_rate(theta)`**: Calculates the theoretical admission rate (used for ODE comparison)

#### `sa_algos.py`
Implements three core stochastic approximation algorithms:

1. **`robbins_monro_constant(theta0, eps, n_iter)`**
   - Uses fixed constant stepsize: ε_n = ε
   - Advantages: Faster convergence, smoother behavior
   - Disadvantages: May oscillate around optimum if ε too large
   - Returns: trajectory of θ values and error sequence

2. **`robbins_monro_decreasing(theta0, eps0, gamma, n_iter)`**
   - Uses decreasing stepsize: ε_n = ε₀ / n^γ
   - Typical γ values: 0.5 to 1.0
   - Advantages: Guaranteed convergence, can achieve optimal asymptotic variance
   - Disadvantages: Slower convergence initially
   - Returns: θ trajectory and errors

3. **`robbins_monro_decreasing_polyak(theta0, eps0, gamma, n_iter)`**
   - Combines decreasing stepsizes with **Polyak averaging**
   - Computes running average: θ̄_n = [(n-1)θ̄_{n-1} + θ_n] / n
   - Advantages: Better variance reduction, improved MSE
   - Returns: individual trajectories, averaged trajectory, and errors

#### `knapsack_optimal.py`
Utility for computing the optimal admission policy:
- Uses priority ordering by reward value
- Allocates available capacity greedily to highest-reward classes
- Provides ground truth for comparison with SA algorithms

#### `task5_ode.py`
Bridges deterministic and stochastic analysis:
- Implements deterministic ODE: dθ/dt = expected_admitted_rate(θ) - λ_cap
- Compares ODE solution with SA sample paths
- Validates that SA algorithms track the ODE asymptotically

---

## Mathematical Foundation

### Stochastic Approximation Framework

The algorithms implement the general Robbins-Monro recursion:

$$\theta_{n+1} = \theta_n + \epsilon_n \cdot e_n$$

where:
- **θ_n**: Current threshold estimate at iteration n
- **ε_n**: Stepsize sequence
- **e_n**: Noisy observation of error = λ̂(θ) - λ_cap

### Convergence Requirements

For convergence, stepsizes must satisfy:
$$\sum_{n=1}^{\infty} \epsilon_n = \infty \quad \text{and} \quad \sum_{n=1}^{\infty} \epsilon_n^2 < \infty$$

Examples:
- **Constant**: ε_n = c → diverges ✗ (doesn't fully converge)
- **Decreasing 1/n**: ε_n = ε₀/n ✓ (satisfies both conditions)
- **Decreasing 1/√n**: ε_n = ε₀/√n ✓ (satisfies both conditions)

### Asymptotic Behavior

Under standard conditions, the RM algorithm converges to the unique solution:
$$\mathbb{E}[\hat{\lambda}(\theta^*)] = \lambda_{cap}$$

The asymptotic distribution is:
$$\sqrt{n}(\theta_n - \theta^*) \xrightarrow{d} \mathcal{N}(0, \sigma^2)$$

where σ² depends on the noise variance and the local gradient.

---

## Results & Visual Analysis

### Task 1: Optimal Policy (Fractional Knapsack)

![Task 1: Optimal Policy](task1_optimal_policy.png)

**Plot Interpretation:**
- **Left panel (Job Class Rewards)**: Shows the reward value for each of the 4 job classes. Class 0 has the highest reward (100), Class 1 has reward 50, Class 2 has reward 10, and Class 3 has reward 1.
- **Right panel (Optimal Admission Fractions)**: Displays the optimal solution to the fractional knapsack problem. Classes 0 and 1 (highest rewards) are fully admitted (100%), Class 2 is partially admitted (33.3%), and Class 3 is rejected (0%).

**Key Insight:** 
The greedy algorithm correctly prioritizes high-reward jobs. At the optimal threshold θ* ≈ 10, all jobs with reward ≥ 10 are admitted while lower-value jobs are filtered. This achieves the capacity constraint while maximizing expected reward.

---

### Task 2: Decreasing Stepsizes (Robbins-Monro)

![Task 2: Decreasing Stepsizes](task2_decreasing_stepsizes.png)

**Plot Interpretation (4 subplots with different decay rates):**

- **Top-left (γ=0.3 - Slow decay)**: Stepsizes shrink slowly, so the algorithm explores longer. Convergence is slower but eventually stabilizes. Final θ ≈ 10.46.
- **Top-right (γ=0.5 - Medium decay)**: The "sweet spot" of stepsize decay. Balanced convergence speed and noise suppression. Final θ ≈ 10.14.
- **Bottom-left (γ=0.7 - Fast decay)**: Stepsizes shrink quickly, fast initial convergence but may stop before reaching optimum. Final θ ≈ 9.99.
- **Bottom-right (γ=1.0 - Very fast decay)**: Aggressive stepsize reduction. Converges very quickly but oscillations are still present. Final θ ≈ 10.00.

**Key Insight:**
All variants converge to approximately the same value (θ* ≈ 10) regardless of γ, confirming theoretical guarantees. The **γ=0.5 (square-root decay)** is the recommended choice for real applications—it balances convergence speed with stability. Larger γ means faster decay and quicker initial convergence, but potentially more noise at the end.

---

### Task 3: Constant Stepsizes (Experimental Comparison)

![Task 3: Constant Stepsizes](task3_constant_stepsizes.png)

**Plot Interpretation:**

- **Left panel (Full Trajectory)**: Shows the evolution of θ for four constant stepsize values. Observe:
  - **ε=1e-6 (blue)**: Converges very slowly to a low value (~10)
  - **ε=1e-5 (orange)**: Faster convergence to a slightly biased value
  - **ε=1e-4 (green)**: Much faster convergence but to a higher (more biased) value (~12)
  - **ε=5e-4 (red)**: Very rapid initial movement but converges to a heavily biased value (~17)

- **Right panel (Zoomed Final Oscillations)**: All curves oscillate around their final equilibrium with **non-zero oscillation amplitude**. Larger ε → larger oscillations. This is the fundamental limitation of constant stepsizes.

**Key Insight:**
Constant stepsizes do NOT guarantee convergence to the true optimum θ*. Instead, they converge to a **biased point** where the bias increases linearly with stepsize ε. This is why decreasing stepsizes are theoretically superior—they eliminate bias asymptotically. In practice, if you must use constant ε (e.g., for real-time online learning), choose a small value (ε ≤ 1e-5) to minimize bias.

---

### Task 4: Polyak Averaging (Variance Reduction)

![Task 4: Polyak Averaging Effect](task4_polyak_averages.png)

**Plot Interpretation (Left panel - Full Trajectory):**

- **Red noisy line (Raw RM iterates θ_n)**: The raw Robbins-Monro trajectory shows significant fluctuations as the algorithm explores.
- **Green smooth line (Polyak average θ̄_n)**: The running average dramatically smooths out the noise, creating a clean, predictable trajectory.

Both converge to the same point (θ ≈ 10), but the Polyak average is much "cleaner."


**Right panel - Zoomed Final Convergence Region:**

This zoomed view (iterations 4000-5000) reveals:
- **Raw iterates**: Still oscillating wildly with ±0.15 amplitude
- **Polyak average**: Nearly flat, with < ±0.005 amplitude

The variance reduction achieved: **99.7%** (from σ²=0.00428 to σ²=0.000012)

**Key Insight:**
Polyak averaging is a **free lunch**—it costs almost nothing computationally (just track a running average) but provides dramatic variance reduction. This is crucial for:
1. **Obtaining a clean final estimate** θ̄_N instead of a noisy θ_N
2. **Reducing asymptotic MSE** by a factor of √n
3. **Accelerating convergence without changing the algorithm**

For practical applications, **always use Polyak averaging** with decreasing stepsizes.

---

### Task 5: ODE Comparison (Numerical Evidence)

![Task 5: RM Sample Paths vs ODE](task5_ode_comparison.png)

**Plot Interpretation:**

- **Light blue thin lines (5 SA sample paths)**: Multiple independent runs of the Robbins-Monro algorithm with decreasing stepsizes (ε₀=1e-3, γ=0.6). Each path is stochastic and noisy.
- **Thick black line (ODE solution)**: The deterministic solution to the continuous-time ODE dθ/dt = f(θ), plotted on the SA timescale $t_n = \sum_k \varepsilon_k$.

**Key Observation:**
The sample paths (noisy blue lines) **concentrate around the ODE solution** (smooth black line). This provides **numerical evidence for the theory**:

$$\text{Discrete noisy SA} \approx \text{Continuous smooth ODE}$$

as stepsizes ε_n → 0.

**Key Insight:**
This plot validates the **stochastic approximation theorem**: When you use decreasing stepsizes ε_n = ε₀/n^γ with γ ∈ (0.5, 1.0], the SA algorithm's behavior converges to the ODE solution. This explains:
- Why the converged θ* makes sense (it's the equilibrium of the ODE)
- Why noise matters early but not late (ODE is deterministic)
- Why using the correct timescale (sum of stepsizes) matters for visualization

The **correct timescale** is crucial: on the iteration scale (x-axis = n), the ODE would appear horizontal; on the SA timescale (x-axis = Σε_k), the ODE and SA align perfectly.

---

## Key Algorithms Summary

### Robbins-Monro (Decreasing Stepsize)
```
Initialize: θ₀
For n = 1, 2, ..., N_iter:
    ε_n ← ε₀ / n^γ
    e_n ← error_theta(θ_{n-1})  [simulate admission rate]
    θ_n ← θ_{n-1} + ε_n * e_n
```

### Polyak Averaging
```
Track two sequences:
  θ_n ← Robbins-Monro update (as above)
  θ̄_n ← (n-1)/n * θ̄_{n-1} + 1/n * θ_n
```

**Benefit**: Reduces variance of final estimate θ̄_N compared to θ_N

### ODE Method
```
Solve continuous-time ODE:
    dθ/dt = f(θ) = expected_admitted_rate(θ) - λ_cap
    θ(0) = θ₀
```

SA algorithms converge to ODE solutions as stepsizes → 0.

---

## Interpretation Guide

### When to Use Each Method

| Method | When to Use | Pros | Cons |
|--------|------------|------|------|
| **Constant ε** | Simplicity needed, online learning | Fast convergence, easy to implement | Bias increases with ε, no guaranteed convergence |
| **Decreasing ε (γ=0.5)** | Offline batch learning, need guarantees | Guaranteed convergence, asymptotically optimal, no bias | Slower convergence initially |
| **+ Polyak Averaging** | Final estimate quality matters | Massive variance reduction (99%+), free | Slightly more complex code |
| **ODE Comparison** | Theory validation, algorithm design | Understand convergence behavior, design timescales | Requires knowing true function f(θ) |

### Reading the Plots

**Task 1**: Validate that the optimization problem makes sense (higher rewards → higher admission priority)

**Task 2**: Choose your stepsize decay parameter γ (0.5 recommended; 0.3-0.7 all work but with trade-offs)

**Task 3**: Understand why constant stepsizes are biased (visual proof of the theory)

**Task 4**: Confirm that Polyak averaging should always be used (99.7% variance reduction is too good to pass up)

**Task 5**: See the connection between noisy discrete SA and smooth continuous ODE (theoretical understanding)

---

## Performance Metrics

### Convergence Speed
- **Constant ε**: O(1) - reaches tolerance in ~1000s of iterations
- **Decreasing ε (γ=0.6)**: O(n^0.6) - slower but guaranteed convergence
- **Polyak average**: Reduces asymptotic variance by ~√n factor

### Computational Cost
- Per iteration: O(1) - just one window simulation (~100k arrivals)
- Total for 10,000 iterations: < 1 second on modern hardware
- No matrix inversions or complex operations required

### Accuracy
- Typical final error: |θ_final - θ*| ≈ 10^-2 to 10^-3
- Depends on stepsize tuning and number of iterations
- Polyak averaging reduces MSE by 50-99%

---

## Summary of Findings

### Task 1: Problem Setup
✓ Fractional knapsack correctly identifies optimal admission policy  
✓ Threshold θ* ≈ 10 achieves capacity constraint while maximizing reward  

### Task 2: Decreasing Stepsizes
✓ All decay rates (γ=0.3 to 1.0) converge to same θ*  
✓ γ=0.5 (square-root decay) is the recommended balance  
✓ Theory guarantees convergence (in practice, achieved by iteration 5000)  

### Task 3: Constant Stepsizes  
✓ Convergence to biased equilibrium proportional to ε  
✓ Visual proof that constant ε violates convergence conditions  
✓ Larger ε = faster convergence but larger bias  

### Task 4: Polyak Averaging
✓ Achieves 99.7% variance reduction in final iterations  
✓ Same computational cost as raw RM (just track running average)  
✓ Final estimate θ̄_N should always be used over θ_N  

### Task 5: ODE Validation
✓ Sample paths concentrate around ODE solution  
✓ Confirms SA is discretization of continuous ODE  
✓ Validates choice of timescale (Σε_k) for visualization  

---

## Dependencies

- **Python 3.7+**
- **NumPy**: Array operations and random sampling
- **Matplotlib**: Plotting and visualization
- **SciPy**: ODE integration

### Installation
```bash
pip install numpy matplotlib scipy
```

---

## Running the Code

### Generate All Results
```bash
python3 run_all_tasks.py
```

This will:
1. Compute optimal policy 
2. Run Robbins-Monro with decreasing stepsizes 
3. Compare constant stepsizes 
4. Demonstrate Polyak averaging 
5. Compare with ODE solution 
6. Save all plots as PNG files

---

## References

### Key Papers
1. Robbins, H., & Monro, S. (1951). A stochastic approximation method. *Annals of Mathematical Statistics*, 22(3), 400-407.
2. Polyak, B. T. (1990). New method of stochastic approximation type. *Avtomatika i Telemekhanika*, 7, 98-107.
3. Konda, V. R., & Tsitsiklis, J. N. (2003). Convergence rate of linear two-time-scale stochastic approximation. *Annals of Applied Probability*, 14(2), 796-819.

### Textbooks
- Kushner, H. J., & Yin, G. G. (2003). *Stochastic Approximation Algorithms and Applications*. Springer.
- Borkar, A. S. (2008). *Stochastic Approximation: A Dynamical Systems Viewpoint*. Springer.



