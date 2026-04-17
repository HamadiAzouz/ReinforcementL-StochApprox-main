# sa_algos.py
import numpy as np
from simulator import error_theta

def robbins_monro_decreasing(theta0, eps0, gamma, n_iter):
    thetas = np.zeros(n_iter + 1)
    thetas[0] = theta0
    errors = np.zeros(n_iter)

    for n in range(1, n_iter + 1):
        eps_n = eps0 / (n ** gamma)
        e_n = error_theta(thetas[n-1])
        errors[n-1] = e_n
        thetas[n] = thetas[n-1] + eps_n * e_n

    return thetas, errors

def robbins_monro_decreasing_polyak(theta0, eps0, gamma, n_iter):
    thetas = np.zeros(n_iter + 1)
    thetas[0] = theta0
    theta_bar = np.zeros(n_iter + 1)
    theta_bar[0] = theta0
    errors = np.zeros(n_iter)

    for n in range(1, n_iter + 1):
        eps_n = eps0 / (n ** gamma)
        e_n = error_theta(thetas[n-1])
        errors[n-1] = e_n

        # Robbins-Monro update
        thetas[n] = thetas[n-1] + eps_n * e_n

        # Polyak average
        theta_bar[n] = ((n - 1) * theta_bar[n-1] + thetas[n]) / n

    return thetas, theta_bar, errors

def robbins_monro_constant(theta0, eps, n_iter):
    thetas = np.zeros(n_iter + 1)
    thetas[0] = theta0
    errors = np.zeros(n_iter)

    for n in range(1, n_iter + 1):
        e_n = error_theta(thetas[n-1])
        errors[n-1] = e_n
        thetas[n] = thetas[n-1] + eps * e_n

    return thetas, errors
