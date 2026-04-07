"""
Bayesovský 2PL IRT model – dotazník učiteľov.

Položky  : všetkých 40 písmen (38 hlaholských + 2 grécke)
Osoby    : 175 respondentov
Odpoveď X[i, j] = 1 ak respondent i odpovedal na položku j správne:
    - písmeno V kľúči    → správne = vybral ho
    - písmeno MIMO kľúča → správne = nevybral ho
Latentná vlastnosť θ: schopnosť správne identifikovať písmená gréckeho pôvodu.
"""

import json
import re
import numpy as np
from letters import CANONICAL_UCITELIA
import polars as pl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.image as mpimg
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import pymc as pm
import arviz as az
from pathlib import Path
from scipy.special import expit

PARQUET          = Path(__file__).parent / "data" / "02_intermediate" / "ucitelia.parquet"
KEY_PATH         = Path(__file__).parent / "data" / "02_intermediate" / "pismena_kluc_ucitelia.json"
LETTERS_DIR      = Path(__file__).parent / "plots" / "letters"
REPORT_DIR       = Path(__file__).parent / "plots"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
LETTERS_TEX_DIR  = REPORT_DIR / "letters_tex_ucitelia"
TRACE_PATH       = Path(__file__).parent / "data" / "02_intermediate" / "irt_trace_ucitelia.nc"


def _build_image_map(letters_dir: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for p in letters_dir.glob("*.png"):
        stem = re.sub(r"^\d+\.\s*", "", p.stem)
        m = re.match(r"^\[(.+?)\](.*)$", stem)
        token = (m.group(1) + m.group(2)).strip() if m else stem
        mapping[token] = p
    return mapping


img_map = _build_image_map(LETTERS_DIR)

TARGET_PX = 110  # normalise all letter images to this height

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

GREEN_DARK = "#1b5e35"
RED_DARK   = "#8b0000"

_NAMED = {"ďerv", "zadný jer", "predný jer", "pavúkové ch"}


def _label(letter: str) -> str:
    if letter in _NAMED:
        return letter
    if letter.endswith(" (2)"):
        return f"[{letter[:-4]}] (2)"
    return f"[{letter}]"


# ---------------------------------------------------------------------------
# Načítanie dát
# ---------------------------------------------------------------------------

df = pl.read_parquet(PARQUET)
with open(KEY_PATH, encoding="utf-8") as fh:
    correct_letters: list[str] = json.load(fh)
correct_set = set(correct_letters)
n_persons = df.height  # 175

all_letters = CANONICAL_UCITELIA
n_items = len(all_letters)
item_in_key = [l in correct_set for l in all_letters]

# ---------------------------------------------------------------------------
# Poznámky k podozrivým vzorcom odpovedí
# ---------------------------------------------------------------------------
# Respondent id=62 označil všetkých 40 písmen, čo vedie k p_correct=0.38
# (správne sú len 15 kľúčových písmen, 25 nekľúčových je nesprávne označených).
# Ide o rovnaký vzorec ako u respondenta 43 v žiackom dotazníku.
# Respondenta sme zo vzorky nevylúčili; 2PL model by mal absorbovať šum
# cez nízky odhad θ pre tohto respondenta.
#
# 7 respondentov (id=29,35,46,47,61,87,150) neoznačilo žiadne písmeno.
# Ich p_correct=0.62 je dôsledok toho, že všetkých 25 nekľúčových písmen
# dostávajú automaticky ako správne (nevybrali ich), no všetkých 15 kľúčových
# majú nesprávne. Táto odpoveď môže reflektovať presvedčenie, že žiadne
# písmeno nie je gréckeho pôvodu, alebo nezáujem o úlohu.
# Ani títo respondenti neboli zo vzorky vylúčení.

# ---------------------------------------------------------------------------
# Matica správnych odpovedí  X[person, item]
# ---------------------------------------------------------------------------

X = np.zeros((n_persons, n_items), dtype=int)
for i, row_letters in enumerate(df["vybrane"].to_list()):
    selected = set(row_letters)
    for j, letter in enumerate(all_letters):
        if letter in correct_set:
            X[i, j] = 1 if letter in selected else 0
        else:
            X[i, j] = 0 if letter in selected else 1

p_correct = X.mean(axis=0)
print(f"Osoby  : {n_persons}")
print(f"Položky: {n_items}")
print(f"Priemerný podiel správnych: {p_correct.mean():.2f}")


# ---------------------------------------------------------------------------
# Bayesovský 2PL model (PyMC)
# ---------------------------------------------------------------------------

if TRACE_PATH.exists():
    print(f"Načítavam uložený trace: {TRACE_PATH}")
    trace = az.from_netcdf(str(TRACE_PATH))
else:
    with pm.Model() as model_2pl:
        theta = pm.Normal("theta", mu=0, sigma=1, shape=n_persons)
        b     = pm.Normal("b",     mu=0, sigma=3, shape=n_items)
        a     = pm.LogNormal("a",  mu=0, sigma=1, shape=n_items)

        logit_p = a[None, :] * (theta[:, None] - b[None, :])
        pm.Bernoulli("X", logit_p=logit_p, observed=X)

        trace = pm.sample(1000, tune=1000, target_accept=0.9,
                          progressbar=True, random_seed=42)

    az.to_netcdf(trace, str(TRACE_PATH))
    print(f"Trace uložený: {TRACE_PATH}")


# ---------------------------------------------------------------------------
# Výsledky
# ---------------------------------------------------------------------------

b_med  = trace.posterior["b"].median(("chain", "draw")).values
b_hdi  = az.hdi(trace, var_names=["b"], hdi_prob=0.95)["b"].values
a_med  = trace.posterior["a"].median(("chain", "draw")).values
a_hdi  = az.hdi(trace, var_names=["a"], hdi_prob=0.95)["a"].values
theta_med = trace.posterior["theta"].median(("chain", "draw")).values

order = np.argsort(b_med)
print(f"\n{'Písmeno':<18} {'Kľúč':>5} {'p_cor':>6} "
      f"{'b (med)':>8} {'95% HDI b':>16} {'a (med)':>8} {'95% HDI a':>16}")
print("-" * 82)
for j in order:
    mark = "✓" if item_in_key[j] else "✗"
    print(f"{_label(all_letters[j]):<18} {mark:>5} {p_correct[j]:>6.2f} "
          f"{b_med[j]:>8.2f} [{b_hdi[j,0]:>5.2f}, {b_hdi[j,1]:>5.2f}] "
          f"{a_med[j]:>8.2f} [{a_hdi[j,0]:>5.2f}, {a_hdi[j,1]:>5.2f}]")

print(f"\nθ: median={theta_med.mean():.3f}  sd={theta_med.std():.3f}  "
      f"min={theta_med.min():.2f}  max={theta_med.max():.2f}")

rhat = az.rhat(trace)
print(f"\nR-hat max (b): {float(rhat['b'].max()):.4f}")
print(f"R-hat max (a): {float(rhat['a'].max()):.4f}")
print(f"R-hat max (theta): {float(rhat['theta'].max()):.4f}")


# ---------------------------------------------------------------------------
# Pomocné funkcie: LaTeX tabuľka
# ---------------------------------------------------------------------------

def _prepare_letter_images() -> dict[str, str]:
    import shutil
    LETTERS_TEX_DIR.mkdir(parents=True, exist_ok=True)
    safe_map: dict[str, str] = {}
    for idx, letter in enumerate(all_letters, start=1):
        src = img_map.get(letter)
        if src is None:
            continue
        name = f"{idx:02d}.png"
        shutil.copy2(src, LETTERS_TEX_DIR / name)
        safe_map[letter] = name
    return safe_map


def _latex_letter(letter: str) -> str:
    if letter in _NAMED:
        return letter
    display = letter.replace("θ", "$\\theta$")
    if display.endswith(" (2)"):
        base = display[:-4]
        return f"{{[{base}]\\,(2)}}"
    return f"{{[{display}]}}"


def _fmt_val(x: float, phantom: bool = False) -> str:
    s = f"{abs(x):.2f}".replace(".", "{,}")
    if x < 0:
        return f"-{s}"
    return f"\\phantom{{-}}{s}" if phantom else s


def _latex_irt_table(b_med, b_hdi, a_med, a_hdi, p_correct, all_letters, item_in_key, img_safe):
    order = np.argsort(b_med)
    rows: list[str] = []
    midrule_added = False
    for j in order:
        if not midrule_added and b_med[j] >= 0:
            rows.append("\\midrule")
            midrule_added = True
        letter = all_letters[j]
        tex_letter = _latex_letter(letter)
        key  = "\\checkmark" if item_in_key[j] else "\\times"
        p    = _fmt_val(p_correct[j])
        b    = _fmt_val(b_med[j],  phantom=True)
        bl   = _fmt_val(b_hdi[j, 0])
        bh   = _fmt_val(b_hdi[j, 1])
        a    = _fmt_val(a_med[j])
        al   = _fmt_val(a_hdi[j, 0])
        ah   = _fmt_val(a_hdi[j, 1])
        img_cmd = (f"\\includegraphics[height=0.8em]{{../plots/letters_tex_ucitelia/{img_safe[letter]}}}"
                   if letter in img_safe else "")
        rows.append(
            f"{img_cmd} & {tex_letter:<22} & ${key}$ & ${p}$"
            f" & ${b}\\ [{bl};\\ {bh}]$"
            f" & ${a}\\ [{al};\\ {ah}]$ \\\\"
        )
    return "\n".join(rows)


img_safe   = _prepare_letter_images()
latex_rows = _latex_irt_table(b_med, b_hdi, a_med, a_hdi, p_correct, all_letters, item_in_key, img_safe)
latex_out  = REPORT_DIR.parent / "data" / "02_intermediate" / "irt_table_rows_ucitelia.tex"
latex_out.write_text(latex_rows, encoding="utf-8")
print(f"\nLaTeX tabuľka uložená: {latex_out}")


# ---------------------------------------------------------------------------
# Graf: ICC krivky
# ICC letters are chosen after inspecting the parameter table above.
# Edit SELECTED to highlight the most informative items.
# ---------------------------------------------------------------------------

SELECTED = {
    "O (gr)":  {"color": "#1b5e35", "ls": "-",  "label": "[O] (gr.)  v kľúči, nízka obtiažnosť"},
    "v":       {"color": "#52a661", "ls": "-",  "label": "[v]  v kľúči, stredná obtiažnosť"},
    "č":       {"color": "#74c476", "ls": "-",  "label": "[č]  v kľúči, vysoká obtiažnosť"},
    "b":       {"color": "#8b0000", "ls": "--", "label": "[b]  mimo kľúča, vysoká diskriminácia"},
    "y (2)":   {"color": "#c94040", "ls": "--", "label": "[y] (2)  mimo kľúča, stredná diskriminácia"},
}

theta_grid = np.linspace(-3.5, 3.5, 300)

fig, ax = plt.subplots(figsize=(8, 4.5))

letters_plotted = []
for letter, style in SELECTED.items():
    if letter not in all_letters:
        continue
    j = all_letters.index(letter)
    p_med_curve = expit(a_med[j] * (theta_grid - b_med[j]))
    short_label = style["label"].split("  ", 1)[1] if "  " in style["label"] else style["label"]
    ax.plot(theta_grid, p_med_curve, color=style["color"], linestyle=style["ls"],
            linewidth=2.0, label=short_label)
    letters_plotted.append(letter)

ax.axvline(0, color="gray", linewidth=0.7, linestyle=":")
ax.axhline(0.5, color="gray", linewidth=0.7, linestyle=":")
ax.set_xlabel("Miera súladu s expertom θ")
ax.set_ylabel("P(správna odpoveď)")
ax.set_title("ICC krivky vybraných položiek (Bayesovský 2PL) — učitelia")
ax.set_ylim(0, 1)
ax.set_xlim(-3.5, 3.5)

leg = ax.legend(fontsize=9, loc="upper left", handlelength=3, handletextpad=4.5, labelspacing=1.1, borderpad=1.2)

fig.tight_layout()
fig.canvas.draw()

renderer = fig.canvas.get_renderer()
fig_w_px = fig.get_size_inches()[0] * fig.dpi
fig_h_px = fig.get_size_inches()[1] * fig.dpi

for i, letter in enumerate(letters_plotted):
    if letter not in img_map or i >= len(leg.legend_handles):
        continue
    handle = leg.legend_handles[i]
    bbox = handle.get_window_extent(renderer)
    img_xf = (bbox.x1 + 3) / fig_w_px
    img_yf = (bbox.y0 + bbox.y1) / 2 / fig_h_px
    img_arr = mpimg.imread(str(img_map[letter]))
    zoom = 0.15 * TARGET_PX / img_arr.shape[0]
    imagebox = OffsetImage(img_arr, zoom=zoom)
    ab = AnnotationBbox(
        imagebox, xy=(img_xf, img_yf), xycoords="figure fraction",
        box_alignment=(0.0, 0.5), frameon=False, clip_on=False, zorder=10,
    )
    fig.add_artist(ab)

fig.savefig(REPORT_DIR / "16_irt_icc_ucitelia.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "16_irt_icc_ucitelia.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("\nGraf ICC uložený.")
