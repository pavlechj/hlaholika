"""
Bayesovský 2PL IRT model s viacerými skupinami — žiaci vs. učitelia.

Položky  : 38 spoločných hlaholských písmen (učiteľský dotazník bez O (gr.) a f (gr.))
Kľúč     : 13 písmen (rovnaký pre obe skupiny)
Skupiny  :
  - Žiaci   (n=51):  referenčná skupina, θ ~ N(0, 1)
  - Učitelia (n=175): θ ~ N(μ_T, σ_T), μ_T a σ_T sa odhadujú

Výstup:
  - Posteriórne rozdelenie μ_T a σ_T (posun a rozptyl schopností učiteľov)
  - Spoločné parametre položiek b, a
  - Graf: distribúcie θ pre obe skupiny
  - Graf: porovnanie obtiažnosti b medzi skupinami (scatter)
"""

import json
import re
import numpy as np
from letters import CANONICAL_LETTERS
import polars as pl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import arviz as az
import pymc as pm
from pathlib import Path

PARQUET_S    = Path(__file__).parent / "data" / "02_intermediate" / "pismena.parquet"
PARQUET_T    = Path(__file__).parent / "data" / "02_intermediate" / "ucitelia.parquet"
KEY_PATH     = Path(__file__).parent / "data" / "02_intermediate" / "pismena_kluc.json"
REPORT_DIR   = Path(__file__).parent / "plots"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
LETTERS_DIR  = Path(__file__).parent / "plots" / "letters"
TRACE_PATH   = Path(__file__).parent / "data" / "02_intermediate" / "irt_trace_multigroup.nc"

TEAL_DARK  = "#1a7a6e"
TEAL_LIGHT = "#6dbfb3"
BLUE_DARK  = "#1f4e79"
BLUE_LIGHT = "#6baed6"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ---------------------------------------------------------------------------
# Načítanie dát a zostavenie matíc X
# ---------------------------------------------------------------------------

df_s = pl.read_parquet(PARQUET_S)
df_t = pl.read_parquet(PARQUET_T)

with open(KEY_PATH, encoding="utf-8") as fh:
    correct_letters: list[str] = json.load(fh)
correct_set = set(correct_letters)

all_letters = CANONICAL_LETTERS   # 38 common items
n_items     = len(all_letters)
n_students  = df_s.height         # 51
n_teachers  = df_t.height         # 175

def build_X(df, letters, correct_set):
    X = np.zeros((df.height, len(letters)), dtype=int)
    for i, row_letters in enumerate(df["vybrane"].to_list()):
        selected = set(row_letters)
        for j, letter in enumerate(letters):
            if letter in correct_set:
                X[i, j] = 1 if letter in selected else 0
            else:
                X[i, j] = 0 if letter in selected else 1
    return X

X_s = build_X(df_s, all_letters, correct_set)
X_t = build_X(df_t, all_letters, correct_set)   # teacher vybrane may include O(gr)/f(gr) — irrelevant here

p_correct_s = X_s.mean(axis=0)
p_correct_t = X_t.mean(axis=0)

print(f"Žiaci   : n={n_students}, priemerná správnosť={p_correct_s.mean():.2f}")
print(f"Učitelia: n={n_teachers}, priemerná správnosť={p_correct_t.mean():.2f}")


# ---------------------------------------------------------------------------
# Bayesovský 2PL model s viacerými skupinami
# ---------------------------------------------------------------------------

if TRACE_PATH.exists():
    print(f"Načítavam uložený trace: {TRACE_PATH}")
    trace = az.from_netcdf(str(TRACE_PATH))
else:
    with pm.Model() as model_mg:
        # Shared item parameters
        b = pm.Normal("b", mu=0, sigma=3, shape=n_items)
        a = pm.LogNormal("a", mu=0, sigma=1, shape=n_items)

        # Students — reference group: θ ~ N(0, 1)
        theta_s = pm.Normal("theta_s", mu=0, sigma=1, shape=n_students)

        # Teachers — estimated group mean and sd
        mu_t    = pm.Normal("mu_t",    mu=0, sigma=1)
        sigma_t = pm.HalfNormal("sigma_t", sigma=1)
        theta_t = pm.Normal("theta_t", mu=mu_t, sigma=sigma_t, shape=n_teachers)

        # Likelihoods
        logit_p_s = a[None, :] * (theta_s[:, None] - b[None, :])
        pm.Bernoulli("X_s", logit_p=logit_p_s, observed=X_s)

        logit_p_t = a[None, :] * (theta_t[:, None] - b[None, :])
        pm.Bernoulli("X_t", logit_p=logit_p_t, observed=X_t)

        trace = pm.sample(2000, tune=2000, target_accept=0.95,
                          progressbar=True, random_seed=42)

    az.to_netcdf(trace, str(TRACE_PATH))
    print(f"Trace uložený: {TRACE_PATH}")


# ---------------------------------------------------------------------------
# Výsledky
# ---------------------------------------------------------------------------

mu_t_med    = float(trace.posterior["mu_t"].median())
mu_t_hdi    = az.hdi(trace, var_names=["mu_t"],    hdi_prob=0.95)["mu_t"].values
sigma_t_med = float(trace.posterior["sigma_t"].median())
sigma_t_hdi = az.hdi(trace, var_names=["sigma_t"], hdi_prob=0.95)["sigma_t"].values

print(f"\nμ_T  (posun učiteľov voči žiakom): {mu_t_med:.2f}  95% HDI [{mu_t_hdi[0]:.2f}, {mu_t_hdi[1]:.2f}]")
print(f"σ_T  (rozptyl schopností učiteľov): {sigma_t_med:.2f}  95% HDI [{sigma_t_hdi[0]:.2f}, {sigma_t_hdi[1]:.2f}]")

rhat = az.rhat(trace)
print(f"\nR-hat max (b):       {float(rhat['b'].max()):.4f}")
print(f"R-hat max (a):       {float(rhat['a'].max()):.4f}")
print(f"R-hat max (theta_s): {float(rhat['theta_s'].max()):.4f}")
print(f"R-hat max (theta_t): {float(rhat['theta_t'].max()):.4f}")
print(f"R-hat max (mu_t):    {float(rhat['mu_t'].max()):.4f}")
print(f"R-hat max (sigma_t): {float(rhat['sigma_t'].max()):.4f}")


# ---------------------------------------------------------------------------
# Graf 1: Distribúcie θ pre obe skupiny (KDE z posteriórnych mediánov)
# ---------------------------------------------------------------------------

theta_s_med = trace.posterior["theta_s"].median(("chain", "draw")).values
theta_t_med = trace.posterior["theta_t"].median(("chain", "draw")).values

fig, ax = plt.subplots(figsize=(7, 4))

for vals, color, label in [
    (theta_s_med, BLUE_DARK,  f"Žiaci (n={n_students})"),
    (theta_t_med, TEAL_DARK,  f"Učitelia (n={n_teachers})"),
]:
    ax.hist(vals, bins=20, density=True, alpha=0.5, color=color, label=label)
    # mean line
    ax.axvline(vals.mean(), color=color, linewidth=1.5, linestyle="--")

ax.set_xlabel("Latentná schopnosť θ")
ax.set_ylabel("Hustota")
ax.set_title("Rozdelenie schopností θ — žiaci vs. učitelia")
ax.legend(fontsize=9)

fig.tight_layout()
fig.savefig(REPORT_DIR / "17_theta_distribution.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "17_theta_distribution.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("\nGraf 17_theta_distribution uložený.")


# ---------------------------------------------------------------------------
# Graf 2: Posteriórne rozdelenie μ_T a σ_T
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))

for ax, var, color, xlabel, title in [
    (axes[0], "mu_t",    TEAL_DARK, "$\\mu_T$",
     "Posun priemeru θ učiteľov\nvoči žiakom"),
    (axes[1], "sigma_t", TEAL_LIGHT, "$\\sigma_T$",
     "Rozptyl θ učiteľov\n(žiaci = 1)"),
]:
    samples = trace.posterior[var].values.flatten()
    ax.hist(samples, bins=40, color=color, alpha=0.8)
    hdi = az.hdi(trace, var_names=[var], hdi_prob=0.95)[var].values
    ax.axvline(np.median(samples), color="#222222", linewidth=1.5,
               linestyle="--", label=f"medián = {np.median(samples):.2f}")
    ax.axvspan(hdi[0], hdi[1], alpha=0.15, color="#555555",
               label=f"95% HDI [{hdi[0]:.2f}, {hdi[1]:.2f}]")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Počet vzoriek")
    ax.set_title(title)
    ax.legend(fontsize=8)
    if var == "mu_t":
        ax.axvline(0, color="gray", linewidth=0.8, linestyle=":")

fig.tight_layout()
fig.savefig(REPORT_DIR / "18_mu_sigma_posterior.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "18_mu_sigma_posterior.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Graf 18_mu_sigma_posterior uložený.")


# ---------------------------------------------------------------------------
# Graf 3: Porovnanie obtiažnosti b položiek medzi skupinami (scatter)
# ---------------------------------------------------------------------------

b_med_mg = trace.posterior["b"].median(("chain", "draw")).values

# Re-use single-group b estimates for students and teachers
TRACE_S = Path(__file__).parent / "data" / "02_intermediate" / "irt_trace.nc"
TRACE_T = Path(__file__).parent / "data" / "02_intermediate" / "irt_trace_ucitelia.nc"
trace_s = az.from_netcdf(str(TRACE_S))
trace_t = az.from_netcdf(str(TRACE_T))

b_s = trace_s.posterior["b"].median(("chain", "draw")).values   # 38 items
# teacher trace has 40 items — map back to 38 common
from letters import CANONICAL_UCITELIA
common_idx_t = [CANONICAL_UCITELIA.index(l) for l in CANONICAL_LETTERS]
b_t_full = trace_t.posterior["b"].median(("chain", "draw")).values
b_t = b_t_full[common_idx_t]

item_in_key = [l in correct_set for l in all_letters]

# Build letter → image path mapping (files numbered by CANONICAL_UCITELIA position)
letter_to_img = {}
for idx, letter in enumerate(CANONICAL_UCITELIA, start=1):
    matches = sorted(LETTERS_DIR.glob(f"{idx}. *.png"))
    if matches:
        letter_to_img[letter] = matches[0]

fig, ax = plt.subplots(figsize=(8, 8))

lim = max(abs(np.array([b_s, b_t])).max() * 1.1, 3)
ax.axline((0, 0), slope=1, color="gray", linewidth=0.8, linestyle="--", zorder=1)

for j, letter in enumerate(all_letters):
    x, y = float(b_s[j]), float(b_t[j])
    edge_color = TEAL_DARK if item_in_key[j] else "#aaaaaa"
    if letter in letter_to_img:
        img = plt.imread(str(letter_to_img[letter]))
        im = OffsetImage(img, zoom=0.10)
        ab = AnnotationBbox(
            im, (x, y),
            xycoords="data",
            frameon=True,
            bboxprops=dict(edgecolor=edge_color, linewidth=1.5, boxstyle="round,pad=0.1"),
            pad=0.1,
            zorder=3,
        )
        ax.add_artist(ab)
    else:
        ax.scatter([x], [y], c=[edge_color], s=40, alpha=0.85, zorder=3)

ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_xlabel("Obtiažnosť $b$ — žiaci")
ax.set_ylabel("Obtiažnosť $b$ — učitelia")
ax.set_title("Porovnanie obtiažnosti položiek: žiaci vs. učitelia")

legend_handles = [
    mpatches.Patch(color=TEAL_DARK, label="v kľúči (správne)"),
    mpatches.Patch(color="#aaaaaa",  label="mimo kľúča"),
]
ax.legend(handles=legend_handles, fontsize=9, frameon=False)

fig.tight_layout()
fig.savefig(REPORT_DIR / "19_b_scatter.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "19_b_scatter.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Graf 19_b_scatter uložený.")
