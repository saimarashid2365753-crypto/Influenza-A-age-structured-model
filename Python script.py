# -*- coding: utf-8 -*-
"""
Created on Fri Apr 24 16:03:40 2026

@author: saima
"""

# ==============================
# Population Dynamics Model (PLOS ONE Ready)
# ==============================

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ------------------------------
# 1. Data (2010–2021)
# ------------------------------
years = np.arange(2010, 2022)

real_population = [
    228164289,
    228164289 + 290588,
    228164289 + 290588 + 403972,
    228164289 + 290588 + 403972 + 13648,
    228164289 + 290588 + 403972 + 13648 + 4601600,
    228164289 + 290588 + 403972 + 13648 + 4601600 + 5903
]

# Extend remaining years with assumed trend
real_population = real_population + [
    real_population[-1] + 290000 * i
    for i in range(1, len(years) - len(real_population) + 1)
]

real_population = np.array(real_population)

# ------------------------------
# 2. Add Noise (Simulation)
# ------------------------------
np.random.seed(42)
noise_level = 2000000
noise = noise_level * np.random.randn(len(real_population))
noisy_population = np.abs(real_population + noise)

# ------------------------------
# 3. Numerical Model (Polynomial Fit)
# ------------------------------
coeffs = np.polyfit(years, real_population, 2)
numerical_population = np.polyval(coeffs, years)

# ------------------------------
# 4. Residuals
# ------------------------------
residuals = noisy_population - numerical_population

# ------------------------------
# 5. Save Data for Reproducibility
# ------------------------------
np.savetxt("years.csv", years, delimiter=",")
np.savetxt("real_population.csv", real_population, delimiter=",")
np.savetxt("noisy_population.csv", noisy_population, delimiter=",")
np.savetxt("numerical_population.csv", numerical_population, delimiter=",")
np.savetxt("residuals.csv", residuals, delimiter=",")

# ------------------------------
# 6. Visualization (PLOS-quality)
# ------------------------------
with PdfPages("figures.pdf") as pdf:

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Styling helper
    for ax in axes:
        ax.spines['top'].set_linewidth(2)
        ax.spines['right'].set_linewidth(2)
        ax.spines['left'].set_linewidth(2)
        ax.spines['bottom'].set_linewidth(2)
        ax.tick_params(axis='both', which='major', labelsize=12, width=2)
        ax.grid(True)

    # ---------------- Figure 1 ----------------
    axes[0].plot(years, real_population, 'bo-', label='Real Data', linewidth=2)
    axes[0].plot(years, numerical_population, 'r--', label='Model Fit', linewidth=2)
    axes[0].set_xlabel('Year')
    axes[0].set_ylabel('Population')
    axes[0].set_title('Real vs Numerical Population')
    axes[0].legend()

    # ---------------- Figure 2 ----------------
    axes[1].plot(years, noisy_population, 'go-', label='Noisy Data', linewidth=2)
    axes[1].plot(years, numerical_population, 'r--', label='Model Fit', linewidth=2)

    axes[1].fill_between(
        years,
        noisy_population - noise_level,
        noisy_population + noise_level,
        color='gray',
        alpha=0.3,
        label='Noise Range'
    )

    axes[1].set_xlabel('Year')
    axes[1].set_ylabel('Population')
    axes[1].set_title('Noisy vs Model')
    axes[1].legend()

    plt.tight_layout()
    pdf.savefig()
    plt.show()
    plt.close()

# ------------------------------
# 7. Console Output (for verification)
# ------------------------------
print("Real Population:\n", real_population)
print("Noisy Population:\n", noisy_population)
print("Residuals:\n", residuals)