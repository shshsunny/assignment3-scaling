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

idx = df.groupby("compute_budget")["final_loss"].idxmin()
optima = df.loc[idx].sort_values("compute_budget")

def power_law(x, a, b):
    return a * x ** b

def log_power_law(log_x, log_a, b):
    return log_a + b * log_x

def loss_scaling_law(C, E, k, gamma):
    return E + k * C ** (-gamma)

C = optima["compute_budget"]
N = optima["parameters"]
D = C / (6 * N)
L = optima["final_loss"]

def plot(C, y, y_label, *args):
    plt.figure(figsize=(8, 6))

    plt.scatter(C, y, label=f"Observed optimal {y_label}")

    extra_C = [1e23, 1e24]
    C = np.concat([C, extra_C]) # extrapolate
    C_fit = np.logspace(
        np.log10(C.min()),
        np.log10(C.max()),
        200
    )
    if y_label == "final loss":
        E, k, gamma = args
        y_fit = E + k * C_fit ** (-gamma)
        extra_y = E + k * extra_C ** (-gamma)
        plt.plot(C_fit, y_fit, label=f"Loss scaling law: E={E:.3f} k={k:.3f}, gamma={gamma:.3f}")
    else:
        a, b = args
        y_fit = a * C_fit ** b
        extra_y = a * extra_C ** b
        plt.plot(C_fit, y_fit, label=f"Power law: a={a:.3f} b={b:.3f}")
    plt.scatter(extra_C, extra_y, label=f"Predicted optimal {y_label}")
    print("Predictions:", ", ".join([str((C, y)) for C, y in zip(extra_C, extra_y)]))

    plt.xscale("log")
    plt.yscale("log")

    plt.xlabel("Compute budget (FLOPs)")
    plt.ylabel(f"Optimal {y_label}")
    plt.title("Chinchilla Scaling Law")

    plt.grid(True)
    plt.legend()
    plt.savefig(f"chinchilla_scaling_{y_label}.png", dpi=300)
    # plt.show()


popt, pcov = curve_fit(
    log_power_law,
    np.log(C),
    np.log(N),
)

a = np.exp(popt[0])
b = popt[1]

plot(C, N, "parameters", a, b)

popt, pcov = curve_fit(
    log_power_law,
    np.log(C),
    np.log(D),
)

a = np.exp(popt[0])
b = popt[1]

plot(C, D, "data points", a, b)

popt, pcov = curve_fit(
    loss_scaling_law,
    C,
    L,
    p0=(1.0, 1e3, 0.1),
    bounds=(
        [0, 0, 0],
        [np.inf, np.inf, np.inf]
    ),
    maxfev=20000
)

E, k, gamma = popt

plot(C, L, "final loss", E, k, gamma)