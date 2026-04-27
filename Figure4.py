# -*- coding: utf-8 -*-
"""
Created on Sun Feb 16 14:15:05 2025

@author: saima
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# Model Parameters
beta_j = 0.5
epsilon_l = 0.5
nu_l = 0.5
sigma_j = [0.16, 0.13, 0.42]
p_j = 0.2
phi_j = 0.015
theta = 1 / 12
delta_j = 2.595
d_j = [0.00108, 0.00134, 0.00694]
mu_j = 0.037
g_j = [0.00556, 0.00167]
omega_j = 0.0445
eta_j = 0.1845
c_lj = 0.5
B_j = 1390000

# Initial Conditions
S0, V0, A0, I0, M0 = 500000, 200000, 10000, 5000, 2000

# Time Parameters
T = 30  # Total time
N = 500  # Time steps
t = np.linspace(0, T, N)
dt = t[1] - t[0]
alpha = 0.85  # Fractional order

# Stochastic Noise Level
noise_level = 0.05

# Create a PDF file for saving plots
with PdfPages("Figure4.pdf") as pdf:
    # Initialize State Variables
    S, V, A, I, M = (np.zeros(N) for _ in range(5))
    S_stoch, V_stoch, A_stoch, I_stoch, M_stoch = (np.zeros(N) for _ in range(5))

    # Set Initial Conditions
    S[0], V[0], A[0], I[0], M[0] = S0, V0, A0, I0, M0
    S_stoch[0], V_stoch[0], A_stoch[0], I_stoch[0], M_stoch[0] = S0, V0, A0, I0, M0

    # Numerical Integration
    for n in range(1, N):
        S[n] = max(0, S[n-1] + dt ** alpha * (B_j - c_lj * S[n-1] - phi_j * S[n-1] + theta * V[n-1] - g_j[0] * S[n-1] - d_j[0] * S[n-1]))
        V[n] = max(0, V[n-1] + dt ** alpha * (phi_j * S[n-1] - theta * V[n-1] - sigma_j[0] * c_lj * V[n-1] - g_j[0] * V[n-1] - d_j[0] * V[n-1]))
        A[n] = max(0, A[n-1] + dt ** alpha * ((1 - p_j) * c_lj * S[n-1] - delta_j * A[n-1] - g_j[0] * A[n-1] - d_j[0] * A[n-1]))
        I[n] = max(0, I[n-1] + dt ** alpha * (p_j * c_lj * S[n-1] + sigma_j[0] * c_lj * V[n-1] - (eta_j + mu_j) * I[n-1] - g_j[0] * I[n-1] - d_j[0] * I[n-1]))
        M[n] = max(0, M[n-1] + dt ** alpha * (eta_j * I[n-1] - omega_j * M[n-1] - g_j[0] * M[n-1] - d_j[0] * M[n-1]))

        # Stochastic System (Adding Noise)
        S_stoch[n] = max(0, S_stoch[n-1] + dt ** alpha * (B_j - c_lj * S_stoch[n-1] - phi_j * S_stoch[n-1] + theta * V_stoch[n-1] - g_j[0] * S_stoch[n-1] - d_j[0] * S_stoch[n-1]) + noise_level * S_stoch[n-1] * np.random.randn())
        V_stoch[n] = max(0, V_stoch[n-1] + dt ** alpha * (phi_j * S_stoch[n-1] - theta * V_stoch[n-1] - sigma_j[0] * c_lj * V_stoch[n-1] - g_j[0] * V_stoch[n-1] - d_j[0] * V_stoch[n-1]) + noise_level * V_stoch[n-1] * np.random.randn())
        A_stoch[n] = max(0, A_stoch[n-1] + dt ** alpha * ((1 - p_j) * c_lj * S_stoch[n-1] - delta_j * A_stoch[n-1] - g_j[0] * A_stoch[n-1] - d_j[0] * A_stoch[n-1]) + noise_level * A_stoch[n-1] * np.random.randn())
        I_stoch[n] = max(0, I_stoch[n-1] + dt ** alpha * (p_j * c_lj * S_stoch[n-1] + sigma_j[0] * c_lj * V_stoch[n-1] - (eta_j + mu_j) * I_stoch[n-1] - g_j[0] * I_stoch[n-1] - d_j[0] * I_stoch[n-1]) + noise_level * I_stoch[n-1] * np.random.randn())
        M_stoch[n] = max(0, M_stoch[] + dt ** alpha * (eta_j * I_stoch[n-1] - omega_j * M_stoch[n-1] - g_j[0] * M_stoch[n-1] - d_j[0] * M_stoch[n-1]) + noise_level * M_stoch[n-1] * np.random.randn())

    # Plot Results
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    variables = ["Susceptible (S)", "Vaccinated (V)", "Asymptomatic (A)", "Infected (I)", "Recovered (M)"]
    data = [(S, S_stoch), (V, V_stoch), (A, A_stoch), (I, I_stoch), (M, M_stoch)]
    colors = ['b', 'g', 'r', 'm', 'c']
    
    for i, ((det, stoch), var, color) in enumerate(zip(data, variables, colors)):
        ax = axes[i]
        ax.plot(t, det, color=color, label=f'Deterministic (α=0.95)', linewidth=2.5)
        ax.plot(t, stoch, color=color, linestyle='dashed', label=f'Stochastic (α=0.95)', linewidth=2.5)
        ax.set_title(f"{var} (α=0.85)", fontsize=14, fontweight='bold')
        ax.set_xlabel("Time", fontsize=12, fontweight='bold')
        ax.set_ylabel("Population", fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True)
        ax.tick_params(axis='both', labelsize=10, width=2)

    # Hide the last empty subplot
    axes[-1].axis('off')
    
    # Adjust layout and save to PDF
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
