import json
import re
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.image as mpimg
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.transforms import blended_transform_factory
from pathlib import Path

PARQUET     = Path(__file__).parent / "data" / "02_intermediate" / "ucitelia.parquet"
KEY_PATH    = Path(__file__).parent / "data" / "02_intermediate" / "pismena_kluc_ucitelia.json"
LETTERS_DIR = Path(__file__).parent / "plots" / "letters"
REPORT_DIR  = Path(__file__).parent / "plots"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pl.read_parquet(PARQUET)
n  = df.height

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# --- 1. Gender distribution (donut) ------------------------------------------

counts = (
    df.group_by("pohlavie")
    .agg(pl.len().alias("n"))
    .sort("pohlavie")
)

labels = counts["pohlavie"].to_list()
values = counts["n"].to_list()
colors = ["#4878cf", "#e05050"]   # blue = muž, red = žena

fig, ax = plt.subplots(figsize=(5, 5))

wedges, texts, autotexts = ax.pie(
    values,
    labels=None,
    colors=colors,
    autopct="%1.0f%%",
    pctdistance=0.75,
    startangle=90,
    wedgeprops={"width": 0.5, "edgecolor": "white", "linewidth": 2},
)

for at in autotexts:
    at.set_fontsize(12)
    at.set_fontweight("bold")
    at.set_color("white")

ax.text(0, 0, f"n = {n}", ha="center", va="center", fontsize=13, fontweight="bold")

legend_labels = [f"{lbl} ({cnt})" for lbl, cnt in zip(labels, values)]
ax.legend(wedges, legend_labels, loc="lower center", bbox_to_anchor=(0.5, -0.08),
          ncol=2, fontsize=10, frameon=False)

ax.set_title("Pohlavie respondentov", pad=16)

fig.tight_layout()
fig.savefig(REPORT_DIR / "08_pohlavie.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "08_pohlavie.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Graf 08_pohlavie uložený.")

# --- 2. Status distribution (nested donut) -----------------------------------
#
# Inner ring: teacher vs. student
# Outer ring: subgroups

TEAL_DARK    = "#1a7a6e"
TEAL_LIGHT   = "#6dbfb3"
BLUE_DARK    = "#2a5aab"
BLUE_MID     = "#4878cf"
BLUE_LIGHT   = "#92bce8"

counts_status = df.group_by("status").agg(pl.len().alias("n"))
count_map = dict(zip(counts_status["status"].to_list(), counts_status["n"].to_list()))

n_ucitel_praxi  = count_map["učiteľ v praxi"]
n_ucitel_mimo   = count_map["vyštudovaný učiteľ, ale nevenujem sa učiteľstvu"]
n_student_bc1   = count_map["študent VŠ, 1. ročník Bc."]
n_student_bc23  = count_map["študent VŠ, 2.-3. ročník Bc."]
n_student_mgr   = count_map["študent VŠ, 1.-2. ročník Mgr."]

n_ucitelia = n_ucitel_praxi + n_ucitel_mimo
n_studenti  = n_student_bc1 + n_student_bc23 + n_student_mgr

# Inner ring: [učitelia, študenti]
inner_vals   = [n_ucitelia, n_studenti]
inner_colors = [TEAL_DARK, BLUE_DARK]
inner_labels = [f"učitelia\n({n_ucitelia})", f"študenti\n({n_studenti})"]

# Outer ring: subgroups in same angular order as inner
outer_vals   = [n_ucitel_praxi, n_ucitel_mimo, n_student_bc1, n_student_bc23, n_student_mgr]
outer_colors = [TEAL_DARK, TEAL_LIGHT, BLUE_LIGHT, BLUE_MID, BLUE_DARK]
outer_labels = [
    f"v praxi ({n_ucitel_praxi})",
    f"mimo praxe ({n_ucitel_mimo})",
    f"Bc. 1. r. ({n_student_bc1})",
    f"Bc. 2.–3. r. ({n_student_bc23})",
    f"Mgr. 1.–2. r. ({n_student_mgr})",
]

fig, ax = plt.subplots(figsize=(6, 6))

ax.pie(inner_vals, labels=None, colors=inner_colors,
       radius=0.55, startangle=90,
       wedgeprops={"width": 0.35, "edgecolor": "white", "linewidth": 2},
       autopct="%1.0f\u2009%%", pctdistance=0.66)

ax.pie(outer_vals, labels=outer_labels, colors=outer_colors,
       radius=1.0, startangle=90,
       wedgeprops={"width": 0.35, "edgecolor": "white", "linewidth": 2},
       labeldistance=1.12, textprops={"fontsize": 8.5},
       pctdistance=0.82,
       autopct=lambda p: f"{p:.0f}\u2009%",
       rotatelabels=False)

ax.text(0, 0, f"n = {n}", ha="center", va="center", fontsize=13, fontweight="bold")

import matplotlib.patches as mpatches
legend_handles = [
    mpatches.Patch(color=TEAL_DARK, label=f"učitelia — {n_ucitelia} ({n_ucitelia/n*100:.0f}\u2009%)"),
    mpatches.Patch(color=BLUE_DARK,   label=f"študenti — {n_studenti} ({n_studenti/n*100:.0f}\u2009%)"),
]
ax.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.06),
          ncol=2, fontsize=10, frameon=False)

ax.set_title("Status respondentov", pad=16)

fig.tight_layout()
fig.savefig(REPORT_DIR / "09_status.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "09_status.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Graf 09_status uložený.")

# --- 3. Age distribution (vertical bar) --------------------------------------

VEK_ORDER = [
    "16 - 19 rokov",
    "20 - 25 rokov",
    "26 - 30 rokov",
    "31 - 40 rokov",
    "41 - 60 rokov",
    "61 a viac rokov",
]
VEK_LABELS = ["16–19", "20–25", "26–30", "31–40", "41–60", "61+"]
vek_colors = ["#1a7a6e", "#22a090", "#3dbdb0", "#6bcec8", "#9addd9", "#c2eceb"]

counts_vek = df.group_by("vek").agg(pl.len().alias("n"))
vek_map = dict(zip(counts_vek["vek"].to_list(), counts_vek["n"].to_list()))
values_v = [vek_map.get(v, 0) for v in VEK_ORDER]

fig, ax = plt.subplots(figsize=(7, 4))

bars = ax.bar(VEK_LABELS, values_v, color=vek_colors, edgecolor="white", linewidth=1.5, width=0.6)

for bar, val in zip(bars, values_v):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.8,
        f"{val}\n({val / n * 100:.0f}\u2009%)",
        ha="center", va="bottom", fontsize=9,
    )

ax.set_xlabel("Vek")
ax.set_ylabel("Počet respondentov")
ax.set_ylim(0, max(values_v) * 1.25)
ax.set_title("Vekové rozloženie respondentov")

fig.tight_layout()
fig.savefig(REPORT_DIR / "10_vek.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "10_vek.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Graf 10_vek uložený.")

# --- 4. Aprobácia (horizontal bar, sorted) ------------------------------------
#
# Each respondent can have multiple subjects, so counts sum to more than n.
# Each bar = number of respondents who listed that subject (base = n = 175).

TARGET = {"slovenský jazyk a literatúra", "dejepis"}

aprobacia_counts = (
    df.select("aprobacia")
    .explode("aprobacia")
    .drop_nulls()
    .group_by("aprobacia")
    .agg(pl.len().alias("n"))
    .sort("n")
)

labels_a = aprobacia_counts["aprobacia"].to_list()
values_a = aprobacia_counts["n"].to_list()

target_indices = [i for i, l in enumerate(labels_a) if l in TARGET]
other_indices  = [i for i, l in enumerate(labels_a) if l not in TARGET]

teal_lo, teal_hi = np.array(mcolors.to_rgb("#6dbfb3")), np.array(mcolors.to_rgb(TEAL_DARK))
grey_lo, grey_hi = np.array(mcolors.to_rgb("#cccccc")), np.array(mcolors.to_rgb("#555555"))

colors_a = [""] * len(labels_a)
for rank, i in enumerate(target_indices):
    t = rank / max(len(target_indices) - 1, 1)
    colors_a[i] = teal_lo + t * (teal_hi - teal_lo)
for rank, i in enumerate(other_indices):
    t = rank / max(len(other_indices) - 1, 1)
    colors_a[i] = grey_lo + t * (grey_hi - grey_lo)

fig, ax = plt.subplots(figsize=(8, max(5, len(labels_a) * 0.38)))

bars = ax.barh(labels_a, values_a, color=colors_a, edgecolor="white", height=0.7)

for bar, val in zip(bars, values_a):
    ax.text(
        bar.get_width() + 0.5,
        bar.get_y() + bar.get_height() / 2,
        f"{val}  ({val / n * 100:.0f}\u2009%)",
        va="center", fontsize=8.5,
    )

ax.set_xlabel("Počet respondentov s danou aprobáciou\n(jeden respondent môže mať viac aprobácií, súčet > n)")
ax.set_xlim(0, max(values_a) * 1.4)
ax.set_title("Aprobácia respondentov")

legend_handles = [
    mpatches.Patch(color=TEAL_DARK, label="cieľová skupina (SJL, dejepis)"),
    mpatches.Patch(color="#aaaaaa",  label="ostatné aprobácie"),
]
ax.legend(handles=legend_handles, fontsize=9, loc="lower right", frameon=False)

fig.tight_layout()
fig.savefig(REPORT_DIR / "11_aprobacia.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "11_aprobacia.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Graf 11_aprobacia uložený.")

# --- 5. Vzdelanie (horizontal bar) -------------------------------------------

VZDELANIE_ORDER = [
    "stredoškolské bez maturity",
    "stredoškolské s maturitou",
    "vysokoškolské",
]
VZDELANIE_LABELS = [
    "stredoškolské\nbez maturity",
    "stredoškolské\ns maturitou",
    "vysokoškolské",
]
vzdelanie_colors = ["#cccccc", "#6dbfb3", TEAL_DARK]

counts_vz = df.group_by("vzdelanie").agg(pl.len().alias("n"))
vz_map = dict(zip(counts_vz["vzdelanie"].to_list(), counts_vz["n"].to_list()))
values_vz = [vz_map.get(v, 0) for v in VZDELANIE_ORDER]

fig, ax = plt.subplots(figsize=(7, 3))

bars = ax.barh(VZDELANIE_LABELS, values_vz, color=vzdelanie_colors, edgecolor="white", height=0.5)

for bar, val in zip(bars, values_vz):
    ax.text(
        bar.get_width() + 0.5,
        bar.get_y() + bar.get_height() / 2,
        f"{val}  ({val / n * 100:.0f}\u2009%)",
        va="center", fontsize=9,
    )

ax.set_xlabel("Počet respondentov")
ax.set_xlim(0, max(values_vz) * 1.4)
ax.set_title("Najvyššie dosiahnuté vzdelanie respondentov")

fig.tight_layout()
fig.savefig(REPORT_DIR / "12_vzdelanie.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "12_vzdelanie.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Graf 12_vzdelanie uložený.")

# --- 6. Definícia hlaholiky (Cleveland dot plot) ------------------------------

DEF_ITEMS = [
    ("def_male_pismena",  "malé písmená gréckej abecedy"),
    ("def_velke_pismena", "veľké písmená gréckej abecedy"),
    ("def_cyrilika",      "cyrilika"),
    ("def_symbolika",     "kresťanská symbolika"),
    ("def_ine",           "iné"),
]

def_labels = [label for _, label in DEF_ITEMS]
def_values = [df[col].sum() for col, _ in DEF_ITEMS]

# sort ascending so highest value is at top
order = sorted(range(len(def_values)), key=lambda i: def_values[i])
def_labels = [def_labels[i] for i in order]
def_values = [def_values[i] for i in order]

fig, ax = plt.subplots(figsize=(7, 3))

def_colors = [teal_lo + i / (len(def_values) - 1) * (teal_hi - teal_lo) for i in range(len(def_values))]

bars = ax.barh(def_labels, def_values, color=def_colors, edgecolor="white", height=0.5)

for bar, val in zip(bars, def_values):
    ax.text(
        bar.get_width() + 1.5,
        bar.get_y() + bar.get_height() / 2,
        f"{val}  ({val / n * 100:.0f}\u2009%)",
        va="center", fontsize=9,
    )

ax.set_xlabel("Počet respondentov\n(jeden respondent môže vybrať viac možností, súčet > n)")
ax.set_xlim(0, max(def_values) * 1.45)
ax.set_title("Z čoho podľa respondentov pochádza hlaholika?")

fig.tight_layout()
fig.savefig(REPORT_DIR / "13_definicia.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "13_definicia.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Graf 13_definicia uložený.")

# --- 7. Počet vybraných písmen podľa aprobácie --------------------------------

SJL = "slovenský jazyk a literatúra"
DEJ = "dejepis"

APROB_GROUPS = ["SJL", "Dejepis", "SJL a Dejepis", "Iná"]
aprob_colors  = [TEAL_DARK, "#22a090", "#6bcec8", "#aaaaaa"]

df_aprob = df.with_columns([
    pl.col("aprobacia").list.contains(SJL).alias("has_sjl"),
    pl.col("aprobacia").list.contains(DEJ).alias("has_dej"),
]).with_columns(
    pl.when(pl.col("has_sjl") & pl.col("has_dej")).then(pl.lit("SJL a Dejepis"))
    .when(pl.col("has_sjl")).then(pl.lit("SJL"))
    .when(pl.col("has_dej")).then(pl.lit("Dejepis"))
    .otherwise(pl.lit("Iná")).alias("aprob_group")
)

BUCKET_SIZE = 2
BUCKET_BINS = np.arange(0, 42, BUCKET_SIZE)
BUCKET_CENTERS = BUCKET_BINS[:-1] + BUCKET_SIZE / 2
BUCKET_XLABELS = [f"{b}–{b+1}" for b in BUCKET_BINS[:-1]]


def bar_counts_u(ax, vals, color, mean_color="#1a7a6e"):
    counts, _ = np.histogram(vals, bins=BUCKET_BINS)
    ax.bar(BUCKET_CENTERS, counts, color=color, edgecolor="white", width=BUCKET_SIZE * 0.85)
    mean_val = vals.mean()
    ax.axvline(mean_val, color=mean_color, linewidth=1.5, linestyle="--",
               label=f"priemer = {mean_val:.1f}")
    ax.set_xticks(BUCKET_CENTERS)
    ax.set_xticklabels(BUCKET_XLABELS, rotation=45, ha="right", fontsize=7)
    ax.set_xlim(0, 40)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.legend(fontsize=8)


fig = plt.figure(figsize=(10, 8))

ax_all = fig.add_subplot(3, 2, (1, 2))
vals_all = df_aprob["pocet_vybranych"].drop_nulls().to_numpy()
bar_counts_u(ax_all, vals_all, color="#22a090")
ax_all.set_title(f"Všetci respondenti (n={n})")
ax_all.set_xlabel("Počet vybraných písmen (z 40)")
ax_all.set_ylabel("Počet respondentov")

group_ns = {
    g: df_aprob.filter(pl.col("aprob_group") == g).height
    for g in APROB_GROUPS
}

for i, (group, color) in enumerate(zip(APROB_GROUPS, aprob_colors)):
    ax = fig.add_subplot(3, 2, 3 + i)
    vals = df_aprob.filter(pl.col("aprob_group") == group)["pocet_vybranych"].drop_nulls().to_numpy()
    bar_counts_u(ax, vals, color=color)
    ax.set_title(f"{group} (n={group_ns[group]})")
    ax.set_xlabel("Počet vybraných (z 40)")
    ax.set_ylabel("Počet respondentov")

fig.suptitle("Počet vybraných písmen podľa aprobácie", fontsize=12)
fig.tight_layout()
fig.savefig(REPORT_DIR / "14_pocet_vybranych_aprob.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "14_pocet_vybranych_aprob.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Graf 14_pocet_vybranych_aprob uložený.")

# --- 8. Per-letter selection frequency (horizontal sorted bar) ----------------

GREEN_LIGHT = "#74c476"
GREEN_DARK  = "#1b5e35"
RED_LIGHT   = "#e05050"
RED_DARK    = "#8b0000"

_NAMED = {"ďerv", "zadný jer", "predný jer", "pavúkové ch"}

def _label(letter: str) -> str:
    if letter in _NAMED:
        return letter
    if letter.endswith(" (2)"):
        return f"[{letter[:-4]}] (2)"
    return f"[{letter}]"

def _build_image_map(letters_dir: Path) -> dict:
    mapping = {}
    for p in letters_dir.glob("*.png"):
        stem = re.sub(r"^\d+\.\s*", "", p.stem)
        m = re.match(r"^\[(.+?)\](.*)$", stem)
        token = (m.group(1) + m.group(2)).strip() if m else stem
        mapping[token] = p
    return mapping

img_map = _build_image_map(LETTERS_DIR)

with open(KEY_PATH, encoding="utf-8") as fh:
    correct_letters: list = json.load(fh)
correct_set = set(correct_letters)

freq = (
    df.select("vybrane")
    .explode("vybrane")
    .drop_nulls()
    .group_by("vybrane")
    .agg(pl.len().alias("pocet"))
    .sort("pocet")
)

all_letters = set(freq["vybrane"].to_list()) | correct_set
missing = all_letters - set(freq["vybrane"].to_list())
if missing:
    extra = pl.DataFrame({"vybrane": list(missing), "pocet": [0] * len(missing)})
    freq = pl.concat([extra, freq]).sort("pocet")

tokens     = freq["vybrane"].to_list()
labels     = [_label(x) for x in tokens]
counts     = freq["pocet"].to_list()
pcts       = [c / n * 100 for c in counts]
is_correct = [x in correct_set for x in tokens]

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

ax.axvline(50, color="gray", linewidth=0.8, linestyle="--", zorder=0)
ax.set_xlabel("Podiel respondentov (%)")
ax.set_title(f"Ktoré hlaholské písmená sú gréckeho pôvodu?\n(n\u2009=\u2009{n} respondentov)")
ax.set_xlim(0, 115)
ax.set_yticks(range(n_bars))
ax.set_yticklabels([])

TARGET_PX = 110  # normalise all letter images to this height

trans = blended_transform_factory(ax.transAxes, ax.transData)
for yi, token in enumerate(tokens):
    if token in img_map:
        img_arr = mpimg.imread(str(img_map[token]))
        zoom = 0.15 * TARGET_PX / img_arr.shape[0]
        imagebox = OffsetImage(img_arr, zoom=zoom)
        ab = AnnotationBbox(
            imagebox, xy=(-0.01, yi), xycoords=trans,
            box_alignment=(1.0, 0.5), frameon=False, clip_on=False,
        )
        ax.add_artist(ab)
    else:
        ax.text(-1, yi, _label(token), ha="right", va="center", fontsize=8)

legend_handles = [
    mpatches.Patch(color=GREEN_DARK, label="Správne (podľa kľúča)"),
    mpatches.Patch(color=RED_DARK,   label="Nesprávne (podľa kľúča)"),
    plt.Line2D([0], [0], color="gray", linewidth=0.8, linestyle="--", label="50\u2009%"),
]
ax.legend(handles=legend_handles, fontsize=9, loc="lower right")

fig.tight_layout()
fig.savefig(REPORT_DIR / "15_pismena_frekvencia_ucitelia.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "15_pismena_frekvencia_ucitelia.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Graf 15_pismena_frekvencia_ucitelia uložený.")
