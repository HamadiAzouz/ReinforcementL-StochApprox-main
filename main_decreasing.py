# main_decreasing.py
import matplotlib.pyplot as plt
from sa_algos import robbins_monro_decreasing, robbins_monro_decreasing_polyak
from config import lambda_cap

def run_decreasing():
    theta0 = 25.0    # initial guess
    eps0 = 1e-4      # tune
    gamma = 0.6
    n_iter = 10000

    # Task 2
    thetas, errors = robbins_monro_decreasing(theta0, eps0, gamma, n_iter)

    # Task 4 (Polyak)
    thetas_p, thetas_bar, errors_p = robbins_monro_decreasing_polyak(theta0, eps0, gamma, n_iter)

    # Plot theta trajectories
    plt.figure()
    plt.plot(thetas, label="theta (RM)")
    plt.plot(thetas_bar, label="theta_bar (Polyak)")
    plt.xlabel("Iteration")
    plt.ylabel("Threshold theta")
    plt.legend()
    plt.title("Decreasing stepsizes with Polyak averaging")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Plot errors (optional)
    plt.figure()
    plt.plot(errors, label="error RM")
    plt.plot(errors_p, label="error RM+Polyak")
    plt.axhline(0.0, color="k", linestyle="--")
    plt.xlabel("Iteration")
    plt.ylabel("e_n = lambda_hat - lambda_cap")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_decreasing()
