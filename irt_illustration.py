"""
Ilustrácia parametrov IRT modelu (b = obtiažnosť, a = diskriminácia)
pomocou terčov a "výstrelov" (odpovedí respondentov).

Sústredné kruhy = terč (správna odpoveď).
Body = odpovede respondentov, ofarbené podľa schopnosti θ:
  svetlé = nízke θ,  tmavé = vysoké θ.
  - Vnútri terča  → správna odpoveď
  - Mimo terča    → nesprávna odpoveď
  - Diskriminácia: vysoká → len respondenti s vysokým θ zasiahnu ťažkú položku
  - Obtiažnosť:   ľahká  → väčšina zasiahne, ťažká → väčšina minie
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.special import expit

rng = np.random.default_rng(42)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
})

N_DOTS     = 80
HIT_RADIUS = 0.38
RING_RADII  = [1.0, 0.75, 0.50, HIT_RADIUS]
RING_COLORS = ["#f0f0f0", "#cccccc", "#999999", "#cc2222"]

CMAP = mcolors.LinearSegmentedColormap.from_list(
    "teal_gradient", ["#c2eceb", "#6dbfb3", "#22a090", "#1a7a6e", "#0a3d37"]
)  # light teal (low θ) → very dark teal (high θ)


def draw_target(ax):
    for r, c in zip(RING_RADII, RING_COLORS):
        ax.add_patch(mpatches.Circle((0, 0), r, color=c, zorder=1))
    for xy in [([- 1.1, 1.1], [0, 0]), ([0, 0], [-1.1, 1.1])]:
        ax.plot(xy[0], xy[1], color="#bbbbbb", lw=0.5, zorder=2)


def draw_cell(ax, b, a, n=N_DOTS):
    """
    Generate n respondents with θ ~ N(0,1).
    Each respondent has P = sigmoid(a*(θ - b)).
    Radial position = (1 - P) * R_MAX: high P → near centre, low P → near edge.
    This makes high discrimination show a sharp gap (dots either at centre or
    at edge) and avoids the "ring of near-misses" artefact.
    Dot colour encodes θ (light = low ability, dark = high ability).
    """
    R_MAX = 1.0
    JITTER = 0.07

    theta = rng.normal(0, 1, n)
    p_correct = expit(a * (theta - b))

    radii  = (1 - p_correct) * R_MAX + rng.normal(0, JITTER, n)
    radii  = np.clip(radii, 0, R_MAX)
    angles = rng.uniform(0, 2 * np.pi, n)

    xs = radii * np.cos(angles)
    ys = radii * np.sin(angles)

    theta_norm = (theta - theta.min()) / (theta.max() - theta.min() + 1e-9)
    colors = [CMAP(t) for t in theta_norm]

    ax.scatter(xs, ys, c=colors, s=20, zorder=3, alpha=0.9, linewidths=0)


# -------------------------------------------------------------------
# Grid:  rows = a (diskriminácia), columns = b (obtiažnosť)
#        row 0 = low a,  row 1 = high a
#        col 0 = easy b, col 1 = hard b
# -------------------------------------------------------------------

PARAMS = {
    (0, 0): dict(b=-1.5, a=0.4),
    (0, 1): dict(b= 1.5, a=0.4),
    (1, 0): dict(b=-1.5, a=3.0),
    (1, 1): dict(b= 1.5, a=3.0),
}

fig, axes = plt.subplots(2, 2, figsize=(7, 7.5))
fig.subplots_adjust(hspace=0.08, wspace=0.08)

LIM = 1.2
for (row, col), params in PARAMS.items():
    ax = axes[row][col]
    draw_target(ax)
    draw_cell(ax, **params)
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

# Column headers
for col, label in enumerate(["$b$ nízka  (ľahká položka)", "$b$ vysoká  (ťažká položka)"]):
    axes[0][col].set_title(label, fontsize=11, pad=8)

# Row labels
for row, label in enumerate(["$a$ nízka\n(nízka diskriminácia)", "$a$ vysoká\n(vysoká diskriminácia)"]):
    axes[row][0].set_ylabel(label, fontsize=11, labelpad=10, rotation=90, va="center")

# Colorbar legend for θ
sm = ScalarMappable(cmap=CMAP, norm=Normalize(vmin=0, vmax=1))
sm.set_array([])
cbar_ax = fig.add_axes([0.2, 0.04, 0.6, 0.025])
cb = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
cb.set_ticks([0, 1])
cb.set_ticklabels(["nízke θ  (nízka schopnosť)", "vysoké θ  (vysoká schopnosť)"])
cb.ax.tick_params(labelsize=9)
cb.set_label("farba bodu = schopnosť respondenta θ", fontsize=9, labelpad=4)

fig.suptitle("Interpretácia parametrov IRT: obtiažnosť $b$ a diskriminácia $a$",
             fontsize=12, y=1.0)

fig.savefig("plots/irt_illustration.pdf", bbox_inches="tight")
fig.savefig("plots/irt_illustration.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Ilustrácia uložená.")
