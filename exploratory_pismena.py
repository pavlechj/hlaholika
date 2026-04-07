import json
import re
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.image as mpimg
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.transforms import blended_transform_factory
from pathlib import Path

PARQUET      = Path(__file__).parent / "data" / "02_intermediate" / "pismena.parquet"
KEY_PATH     = Path(__file__).parent / "data" / "02_intermediate" / "pismena_kluc.json"
LETTERS_DIR  = Path(__file__).parent / "plots" / "letters"
REPORT_DIR   = Path(__file__).parent / "plots"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def _build_image_map(letters_dir: Path) -> dict[str, Path]:
    """Map internal letter token → PNG path."""
    mapping: dict[str, Path] = {}
    for p in letters_dir.glob("*.png"):
        stem = re.sub(r"^\d+\.\s*", "", p.stem)
        m = re.match(r"^\[(.+?)\](.*)$", stem)
        token = (m.group(1) + m.group(2)).strip() if m else stem
        mapping[token] = p
    return mapping


img_map = _build_image_map(LETTERS_DIR)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

GREEN_LIGHT = "#74c476"
GREEN_DARK  = "#1b5e35"
RED_LIGHT   = "#e05050"
RED_DARK    = "#8b0000"

_NAMED = {"ďerv", "zadný jer", "predný jer", "pavúkové ch"}


def _label(letter: str) -> str:
    """Human-readable display label for a letter token."""
    if letter in _NAMED:
        return letter
    if letter.endswith(" (2)"):
        return f"[{letter[:-4]}] (2)"
    return f"[{letter}]"


df = pl.read_parquet(PARQUET)
n  = df.height

with open(KEY_PATH, encoding="utf-8") as fh:
    correct_letters: list[str] = json.load(fh)
correct_set = set(correct_letters)


# --- 1. Per-letter selection frequency (horizontal sorted bar) ----------------

freq = (
    df.select("vybrane")
    .explode("vybrane")
    .group_by("vybrane")
    .agg(pl.len().alias("pocet"))
    .sort("pocet")   # ascending → least frequent at bottom, most at top
)

# Also include key letters with zero selections
all_letters = set(freq["vybrane"].to_list()) | correct_set
missing = all_letters - set(freq["vybrane"].to_list())
if missing:
    extra = pl.DataFrame({"vybrane": list(missing), "pocet": [0] * len(missing)})
    freq = pl.concat([extra, freq]).sort("pocet")

labels = [_label(x) for x in freq["vybrane"].to_list()]
counts = freq["pocet"].to_list()
pcts   = [c / n * 100 for c in counts]
is_correct = [x in correct_set for x in freq["vybrane"].to_list()]

# Gradient within each group (correct / incorrect) based on sorted position
import matplotlib.colors as mcolors
c_green = [np.array(mcolors.to_rgb(c)) for c in (GREEN_LIGHT, GREEN_DARK)]
c_red   = [np.array(mcolors.to_rgb(c)) for c in (RED_LIGHT,   RED_DARK)]

correct_indices   = [i for i, c in enumerate(is_correct) if c]
incorrect_indices = [i for i, c in enumerate(is_correct) if not c]

bar_colors = [None] * len(labels)
for rank, i in enumerate(correct_indices):
    t = rank / max(len(correct_indices) - 1, 1)
    bar_colors[i] = c_green[0] + t * (c_green[1] - c_green[0])
for rank, i in enumerate(incorrect_indices):
    t = rank / max(len(incorrect_indices) - 1, 1)
    bar_colors[i] = c_red[0] + t * (c_red[1] - c_red[0])

n_bars = len(labels)
fig, ax = plt.subplots(figsize=(8, max(6, n_bars * 0.33)))

bars = ax.barh(range(n_bars), pcts, color=bar_colors, edgecolor="white", height=0.7)

for bar, pct, cnt in zip(bars, pcts, counts):
    ax.text(
        pct + 0.8,
        bar.get_y() + bar.get_height() / 2,
        f"{cnt}  ({pct:.0f}\u2009%)",
        va="center", fontsize=8.5,
    )

ax.axvline(50, color="gray", linewidth=0.8, linestyle="--", label="50\u2009%", zorder=0)
ax.set_xlabel("Podiel respondentov (%)")
ax.set_title(
    f"Ktoré hlaholské písmená sú gréckeho pôvodu?\n(n\u2009=\u2009{n} respondentov)"
)
ax.set_xlim(0, 115)
ax.set_yticks(range(n_bars))
ax.set_yticklabels([])

# Replace text y-labels with actual Glagolitic letter images
trans = blended_transform_factory(ax.transAxes, ax.transData)
tokens = freq["vybrane"].to_list()
for yi, token in enumerate(tokens):
    if token in img_map:
        img_arr = mpimg.imread(str(img_map[token]))
        imagebox = OffsetImage(img_arr, zoom=0.15)
        ab = AnnotationBbox(
            imagebox,
            xy=(-0.01, yi),
            xycoords=trans,
            box_alignment=(1.0, 0.5),
            frameon=False,
            clip_on=False,
        )
        ax.add_artist(ab)
    else:
        ax.text(-1, yi, _label(token), ha="right", va="center",
                fontsize=8, transform=trans)

legend_handles = [
    mpatches.Patch(color=GREEN_DARK,  label="Správne (podľa kľúča)"),
    mpatches.Patch(color=RED_DARK,    label="Nesprávne (podľa kľúča)"),
    plt.Line2D([0], [0], color="gray", linewidth=0.8, linestyle="--", label="50\u2009%"),
]
ax.legend(handles=legend_handles, fontsize=9, loc="lower right")

fig.tight_layout()
fig.savefig(REPORT_DIR / "06_pismena_frekvencia.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "06_pismena_frekvencia.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Graf 1 uložený.")

print(f"\nSúhrn: n={n}, priemer={df['pocet_vybranych'].mean():.1f}, medián={df['pocet_vybranych'].median():.1f}")
print(f"Kľúč ({len(correct_letters)} písmen): {correct_letters}")
print(f"Priemer správne identifikovaných: {df['pocet_spravnych'].mean():.1f}")
print(f"Priemer navyše (FP): {df['pocet_navyse'].mean():.1f}")
print(f"Priemer zmeškaných (FN): {df['pocet_zmeskanych'].mean():.1f}")
