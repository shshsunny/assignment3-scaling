import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
with open("data/isoflops_curves.json", "r") as f:
    runs = json.load(f)

# runs 是 list[dict]
# {
#     "parameters": 49999999,
#     "compute_budget": 6e18,
#     "final_loss": 7.19278
# }

df = pd.DataFrame(runs)

print(df.head())
print(df.columns)
print(df.describe())

N_all = df["parameters"].to_numpy()
D_all = (
    df["compute_budget"].to_numpy()
    / (6 * N_all)
)
L_all = df["final_loss"].to_numpy()

# Normalize N and D to improve numerical stability
def chinchilla_loss(x, E, A, alpha, B, beta):
    N, D = x
    return (
        E
        + A * (N / 1e9) ** (-alpha)
        + B * (D / 1e11) ** (-beta)
    )

popt, pcov = curve_fit(
    chinchilla_loss,
    (N_all, D_all),
    L_all,
    p0=(2.0, 1.0, 0.35, 1.0, 0.30),
    bounds=(
        [0, 0, 0, 0, 0],
        [np.inf, np.inf, 2, np.inf, 2]
    ),
    maxfev=50000
)

E, A, alpha, B, beta = popt

a = beta / (alpha + beta)
b = alpha / (alpha + beta)
gamma = alpha * beta / (alpha + beta)

print(f"E = {E:.4f}")
print(f"alpha = {alpha:.4f}")
print(f"beta = {beta:.4f}")
print(f"a = {a:.4f}")
print(f"b = {b:.4f}")
print(f"gamma = {gamma:.4f}")