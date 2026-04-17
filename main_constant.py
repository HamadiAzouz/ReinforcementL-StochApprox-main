# main_constant.py
import matplotlib.pyplot as plt
from sa_algos import robbins_monro_constant

def run_constant():
    theta0 = 25.0
    n_iter = 10000
    eps_values = [1e-6, 1e-5, 1e-4]

    plt.figure()
    for eps in eps_values:
        thetas, _ = robbins_monro_constant(theta0, eps, n_iter)
        plt.plot(thetas, label=f"eps={eps}")

    plt.xlabel("Iteration")
    plt.ylabel("Threshold theta")
    plt.legend()
    plt.grid(True)
    plt.title("Constant stepsizes")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_constant()
