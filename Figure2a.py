# -*- coding: utf-8 -*-
"""
Created on Sun Feb 16 17:06:30 2025

@author: saima
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve

# Parameter values from Table 1 (excluding mu in b-e)
r = 0.5
alpha = 0.3
my = 0.2
h1 = 0.1
e_alpha = 1.2
theta = 0.05
phi = 0.07
beta = 0.4
eta = 0.15
h2 = 0.2
delta = 0.1

# Define the isocline equations (2.3) and (2.4)
def isocline_23(x, y):
    return r * (1 - x) - (alpha * (1 - my * y) * y) / (h1 + (1 - my * x) * x)

def isocline_24(x, y, z):
    return (e_alpha * (1 - my * x) * x * y) / (h1 + (1 - my * x) * x) - \
           (beta * (1 - eta * z) * z) / (h2 + (1 - eta * y) * y) - delta

# Create a grid for x and y
x_vals = np.linspace(0, 1, 100)
y_vals = np.linspace(0, 1, 100)
X, Y = np.meshgrid(x_vals, y_vals)

# Compute isocline values over the grid
Z1 = isocline_23(X, Y)  # Red isocline (2.3)
Z2 = isocline_24(X, Y, 0.5)  # Blue isocline (2.4) for a fixed z value

# Contour plot of isoclines
plt.figure(figsize=(8, 6))
contour_23 = plt.contour(X, Y, Z1, levels=[0], colors='r', linewidths=2)
contour_24 = plt.contour(X, Y, Z2, levels=[0], colors='b', linewidths=2)

# Find equilibrium points (intersections of isoclines)
def equilibrium_system(vars):
    x, y = vars
    return [isocline_23(x, y), isocline_24(x, y, 0.5)]

initial_guesses = [[0.5], [0.3, 0.7]]  # Initial guesses for solving
equilibrium_points = [fsolve(equilibrium_system, guess) for guess in initial_guesses]

# Plot equilibrium points as **solid black dots**
for eq in equilibrium_points:
    plt.plot(eq[0], eq[1], 'ko', markersize=8)

# Labels and legend
plt.xlabel('$R_{0}$', fontsize=12, fontweight='bold')
plt.ylabel('$Y$', fontsize=12, fontweight='bold')
plt.title("Graphical depiction of isoclines", fontsize=14)

# Custom legend (since plt.contour() does not support labels)
plt.plot([], [], 'r-', linewidth=3, label='Isocline $\phi1$')
plt.plot([], [], 'b-', linewidth=3, label='Isocline $\phi2$')
plt.plot([], [], 'ko', markersize=8, label='Equilibrium points')

plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.savefig("Figure2a.pdf", format="pdf", dpi=300, bbox_inches="tight")
# Show the plot
plt.show()
