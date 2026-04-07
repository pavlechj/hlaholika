import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from matplotlib.path import Path as MplPath
from scipy.stats import binomtest, kruskal
from pathlib import Path

PARQUET = Path(__file__).parent / "data" / "02_intermediate" / "pracovny_list.parquet"
REPORT_DIR = Path(__file__).parent / "plots"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

df = pl.read_parquet(PARQUET)

GRADES = [1, 2, 3, 4]
grade_colors = ["#1f4e79", "#2e75b6", "#5aabdb", "#9dc3e6"]


# --- 1. Počet žiakov podľa ročníka -------------------------------------------

counts = (
    df.group_by("rocnik")
    .agg(pl.len().alias("pocet"))
    .sort("rocnik")
)

fig, ax = plt.subplots(figsize=(5, 4))

bars = ax.bar(
    counts["rocnik"].to_list(),
    counts["pocet"].to_list(),
    color=grade_colors,
    edgecolor="white",
    width=0.6,
)

for bar in bars:
    val = int(bar.get_height())
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.3,
        f"{val}\n({val / df.height * 100:.0f}\u2009%)",
        ha="center", va="bottom", fontsize=9,
    )

ax.set_xlabel("Ročník")
ax.set_ylabel("Počet žiakov")
ax.set_title("Počet žiakov podľa ročníka")
ax.set_xticks(counts["rocnik"].to_list())
ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax.set_ylim(0, counts["pocet"].max() * 1.25)

fig.tight_layout()
fig.savefig(REPORT_DIR / "01_pocet_ziakov_rocnik.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "01_pocet_ziakov_rocnik.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("Počet žiakov podľa ročníka:")
print(counts)
print(f"Celkom: {df.height} žiakov\n")


# --- 2. Faktické otázky — podiel správnych odpovedí podľa ročníka ------------

QUESTIONS = [
    ("q_pocet_pismen_spravne",        "Počet písmen\nhlaholiky (38)"),
    ("q_grecke_ekvivalenty_spravne",  "Počet gréckych\nekvivalentov (27)"),
    ("q_inspiraicia_spravne",         "Inšpirácia nie\npri všetkých"),
]
COLORS = grade_colors

grade_counts = counts.to_pandas().set_index("rocnik")["pocet"].to_dict()

# compute proportion correct per question per grade
accuracy = (
    df.group_by("rocnik")
    .agg([pl.col(col).drop_nulls().mean().alias(col) for col, _ in QUESTIONS])
    .sort("rocnik")
    .to_pandas()
    .set_index("rocnik")
)

n_q = len(QUESTIONS)
n_g = len(GRADES)
group_width = 0.8
bar_width = group_width / n_g
x = np.arange(n_q)

fig, ax = plt.subplots(figsize=(8, 5))

for gi, (grade, color) in enumerate(zip(GRADES, COLORS)):
    offsets = x - group_width / 2 + gi * bar_width + bar_width / 2
    values = [accuracy.loc[grade, col] for col, _ in QUESTIONS]
    bars = ax.bar(offsets, values, width=bar_width * 0.9, color=color,
                  label=f"{grade}. ročník (n={grade_counts[grade]})")
    for center, val in zip(offsets, values):
        ax.text(
            center,
            val + 0.01,
            f"{val:.0%}",
            ha="center", va="bottom", fontsize=8,
        )

ax.set_xticks(x)
ax.set_xticklabels([label for _, label in QUESTIONS])
ax.set_ylabel("Podiel správnych odpovedí")
ax.set_title("Správnosť faktických otázok podľa ročníka")
ax.set_ylim(0, 1.15)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=9)
ax.axhline(1.0, color="gray", linewidth=0.7, linestyle="--")

fig.tight_layout()
fig.savefig(REPORT_DIR / "02_fakticke_otazky_rocnik.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "02_fakticke_otazky_rocnik.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("Podiel správnych odpovedí podľa ročníka:")
print(accuracy)


# --- 3. Počet podobných písmen — stĺpcové grafy ------------------------------

BUCKET_SIZE = 2
BUCKET_BINS = np.arange(0, 40, BUCKET_SIZE)           # edges: 0,2,4,...,38,40
BUCKET_CENTERS = BUCKET_BINS[:-1] + BUCKET_SIZE / 2   # 1,3,5,...,39
BUCKET_XLABELS = [f"{b}–{b+1}" for b in BUCKET_BINS[:-1]]


def bar_counts(ax, vals, color, mean_color="#1f4e79"):
    counts, _ = np.histogram(vals, bins=BUCKET_BINS)
    ax.bar(BUCKET_CENTERS, counts, color=color, edgecolor="white", width=BUCKET_SIZE * 0.85)
    mean_val = vals.mean()
    ax.axvline(mean_val, color=mean_color, linewidth=1.5, linestyle="--",
               label=f"priemer = {mean_val:.1f}")
    ax.set_xticks(BUCKET_CENTERS)
    ax.set_xticklabels(BUCKET_XLABELS, rotation=45, ha="right", fontsize=7)
    ax.set_xlim(0, 40)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.legend(fontsize=8)


fig = plt.figure(figsize=(10, 8))

# top: overall
ax_all = fig.add_subplot(3, 2, (1, 2))
vals_all = df["pocet_ano_overenie"].drop_nulls().cast(pl.Int32).to_numpy()
bar_counts(ax_all, vals_all, color="#2e75b6")
ax_all.set_title("Všetci žiaci (n=51)")
ax_all.set_xlabel("Počet písmen hodnotených ako podobných (z 38)")
ax_all.set_ylabel("Počet žiakov")

# bottom: per grade in 2×2
grade_ns = df.group_by("rocnik").agg(pl.len()).sort("rocnik")["len"].to_list()

for i, (grade, color, n) in enumerate(zip(GRADES, grade_colors, grade_ns)):
    ax = fig.add_subplot(3, 2, 3 + i)
    vals = df.filter(pl.col("rocnik") == grade)["pocet_ano_overenie"].drop_nulls().cast(pl.Int32).to_numpy()
    bar_counts(ax, vals, color=color)
    ax.set_title(f"{grade}. ročník (n={n})")
    ax.set_xlabel("Počet podobných (z 38)")
    ax.set_ylabel("Počet žiakov")

fig.suptitle("Počet písmen hodnotených ako podobných gréckym", fontsize=12)
fig.tight_layout()
fig.savefig(REPORT_DIR / "03_pocet_podobnych.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "03_pocet_podobnych.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("\nPočet podobných — súhrnné štatistiky:")
print(df.select(["rocnik", "pocet_ano_overenie"]).group_by("rocnik").agg([
    pl.col("pocet_ano_overenie").mean().alias("priemer"),
    pl.col("pocet_ano_overenie").std().alias("sd"),
    pl.col("pocet_ano_overenie").median().alias("median"),
]).sort("rocnik"))


# --- 4. Verdict — 3 options --------------------------------------------------

VERDICT_ORDER = ["N", "P", "NJ", "IR"]
VERDICT_LABELS = {"N": "Nepodobá (N)", "P": "Podobá (P)", "NJ": "Nejasné (NJ)", "IR": "Irelevantné (IR)"}
VERDICT_COLORS = {"N": "#005f73", "P": "#0a9396", "NJ": "#48cae4", "IR": "#90e0ef"}

df_v = df.filter(pl.col("verdict").is_not_null())

# precompute counts: overall and per grade
overall_counts = {v: df_v.filter(pl.col("verdict") == v).height for v in VERDICT_ORDER}
grade_verdict_counts = {
    g: {v: df_v.filter((pl.col("rocnik") == g) & (pl.col("verdict") == v)).height
        for v in VERDICT_ORDER}
    for g in GRADES
}

# ---- 4a. Stacked proportional bar -------------------------------------------

groups = GRADES + ["Celkom"]
group_labels = [f"{g}. ročník" for g in GRADES] + ["Celkom"]
group_data = [grade_verdict_counts[g] for g in GRADES] + [overall_counts]
group_ns = [df_v.filter(pl.col("rocnik") == g).height for g in GRADES] + [df_v.height]

fig, ax = plt.subplots(figsize=(7, 5))
bottoms = np.zeros(len(groups))
x = np.arange(len(groups))

for v in VERDICT_ORDER:
    proportions = np.array([d[v] / n for d, n in zip(group_data, group_ns)])
    ax.bar(x, proportions, bottom=bottoms, color=VERDICT_COLORS[v],
           label=VERDICT_LABELS[v], edgecolor="white", width=0.6)
    counts_row = [d[v] for d in group_data]
    for xi, (prop, bot, cnt) in enumerate(zip(proportions, bottoms, counts_row)):
        if prop > 0.04:
            ax.text(xi, bot + prop / 2, f"{cnt}\n({prop:.0%})", ha="center", va="center",
                    fontsize=8, color="white", fontweight="bold")
    bottoms += proportions

ax.set_xticks(x)
ax.set_xticklabels(group_labels, rotation=15, ha="right")
ax.set_ylabel("Podiel žiakov")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_title("Celkový verdikt podľa ročníka")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9)
fig.tight_layout()
fig.savefig(REPORT_DIR / "04a_verdict_stacked.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "04a_verdict_stacked.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("\nVerdict distribúcia:")
print(df_v.group_by(["rocnik", "verdict"]).agg(pl.len().alias("pocet")).sort(["rocnik", "verdict"]))


# --- 5. Sankey: pred (q_inspiraicia) → po (verdict) + chi-square -------------

BEFORE_ORDER = ["áno", "nie"]
BEFORE_COLORS = {"áno": grade_colors[0], "nie": grade_colors[2]}

df_san = df.filter(
    pl.col("q_inspiraicia_vsetky_hlasky").is_not_null() &
    pl.col("verdict").is_not_null()
)

BEFORE_MAP = {True: "áno", False: "nie"}
crosstab = {
    b_label: {v: df_san.filter(
        (pl.col("q_inspiraicia_vsetky_hlasky") == b_val) &
        (pl.col("verdict") == v)
    ).height for v in VERDICT_ORDER}
    for b_val, b_label in [(True, "áno"), (False, "nie")]
}

before_totals = {b: sum(crosstab[b].values()) for b in BEFORE_ORDER}
after_totals = {v: sum(crosstab[b][v] for b in BEFORE_ORDER) for v in VERDICT_ORDER}
n_san = sum(before_totals.values())

# McNemar's test — paired before/after opinion shift
# Only respondents with a clear verdict (P or N); NJ/IR excluded (no clear answer)
df_mcnemar = df.filter(
    pl.col("q_inspiraicia_vsetky_hlasky").is_not_null() &
    pl.col("verdict").is_in(["N", "P"])
)
# Both variables measure the same latent dimension:
#   before: áno (True)  = "resembles Greek"  ↔  after: P
#   before: nie (False) = "doesn't resemble" ↔  after: N
#
# McNemar table (+ = resembles, − = doesn't resemble):
#            After +  After −
# Before +     a        b      (áno → P, áno → N)
# Before −     c        d      (nie → P, nie → N)
a = df_mcnemar.filter((pl.col("q_inspiraicia_vsetky_hlasky") == True)  & (pl.col("verdict") == "P")).height
b = df_mcnemar.filter((pl.col("q_inspiraicia_vsetky_hlasky") == True)  & (pl.col("verdict") == "N")).height
c = df_mcnemar.filter((pl.col("q_inspiraicia_vsetky_hlasky") == False) & (pl.col("verdict") == "P")).height
d = df_mcnemar.filter((pl.col("q_inspiraicia_vsetky_hlasky") == False) & (pl.col("verdict") == "N")).height
mcnemar_result = binomtest(b, b + c, p=0.5)
print(f"\nMcNemarov test (n={df_mcnemar.height}, NJ/IR vylúčené):")
print(f"  Kontingečná tabuľka: a={a}, b={b}, c={c}, d={d}")
print(f"  Diskordantné páry: b={b} (áno→N), c={c} (nie→P), b+c={b+c}")
print(f"  p = {mcnemar_result.pvalue:.4f}")


def sankey_band(ax, x0, x1, y0_top, y0_bot, y1_top, y1_bot, color, alpha=0.45):
    cx = (x0 + x1) / 2
    verts = [
        (x0, y0_top),
        (cx, y0_top), (cx, y1_top), (x1, y1_top),
        (x1, y1_bot),
        (cx, y1_bot), (cx, y0_bot), (x0, y0_bot),
        (x0, y0_top),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(mpatches.PathPatch(MplPath(verts, codes),
                                    facecolor=color, edgecolor="none", alpha=alpha))


NODE_W = 0.03
X_LEFT, X_RIGHT = 0.22, 0.78

# Build node positions (proportional, no gaps, top-to-bottom)
left_pos = {}
y = 1.0
for b in BEFORE_ORDER:
    h = before_totals[b] / n_san
    left_pos[b] = (y - h, y)
    y -= h

right_pos = {}
y = 1.0
for v in VERDICT_ORDER:
    h = after_totals[v] / n_san
    right_pos[v] = (y - h, y)
    y -= h

fig, ax = plt.subplots(figsize=(9, 5))
ax.set_xlim(0, 1)
ax.set_ylim(-0.05, 1.1)
ax.axis("off")

# Draw left nodes
for b in BEFORE_ORDER:
    y_bot, y_top = left_pos[b]
    ax.add_patch(mpatches.Rectangle(
        (X_LEFT - NODE_W / 2, y_bot), NODE_W, y_top - y_bot,
        color=BEFORE_COLORS[b], zorder=3))
    ax.text(X_LEFT - NODE_W / 2 - 0.02, (y_bot + y_top) / 2,
            f"{b}\n(n={before_totals[b]})", ha="right", va="center", fontsize=10)

# Draw right nodes
for v in VERDICT_ORDER:
    y_bot, y_top = right_pos[v]
    ax.add_patch(mpatches.Rectangle(
        (X_RIGHT - NODE_W / 2, y_bot), NODE_W, y_top - y_bot,
        color=VERDICT_COLORS[v], zorder=3))
    ax.text(X_RIGHT + NODE_W / 2 + 0.02, (y_bot + y_top) / 2,
            f"{VERDICT_LABELS[v]}\n(n={after_totals[v]})", ha="left", va="center", fontsize=10)

# Draw bands (áno first fills top of each right node, nie fills bottom)
left_offsets = {b: left_pos[b][1] for b in BEFORE_ORDER}
right_offsets = {v: right_pos[v][1] for v in VERDICT_ORDER}

for b in BEFORE_ORDER:
    for v in VERDICT_ORDER:
        count = crosstab[b][v]
        if count == 0:
            continue
        h = count / n_san
        y0_top = left_offsets[b]
        y0_bot = y0_top - h
        left_offsets[b] = y0_bot

        y1_top = right_offsets[v]
        y1_bot = y1_top - h
        right_offsets[v] = y1_bot

        sankey_band(ax, X_LEFT + NODE_W / 2, X_RIGHT - NODE_W / 2,
                    y0_top, y0_bot, y1_top, y1_bot,
                    color=BEFORE_COLORS[b])

        # label on band if large enough
        if count >= 3:
            cx = (X_LEFT + X_RIGHT) / 2
            cy = (y0_top + y0_bot + y1_top + y1_bot) / 4
            ax.text(cx, cy, str(count), ha="center", va="center", fontsize=8,
                    color="white", fontweight="bold")

ax.set_title("Zmena názoru: pred cvičením (inšpirácia) → po cvičení (verdikt)", fontsize=11)

legend_before = [mpatches.Patch(color=BEFORE_COLORS[b], label=b) for b in BEFORE_ORDER]
legend_verdict = [mpatches.Patch(color=VERDICT_COLORS[v], label=VERDICT_LABELS[v], alpha=0.6)
                  for v in VERDICT_ORDER]
leg1 = ax.legend(handles=legend_before, loc="upper left", fontsize=8, title="Pred (inšpirácia)")
ax.add_artist(leg1)
ax.legend(handles=legend_verdict, loc="upper right", fontsize=8, title="Po (verdikt)")

fig.tight_layout()
fig.savefig(REPORT_DIR / "05_sankey_zmena_nazoru.pdf", bbox_inches="tight")
fig.savefig(REPORT_DIR / "05_sankey_zmena_nazoru.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# --- 6. Kruskal-Wallis: pocet_ano_overenie by grade --------------------------

groups = [
    df.filter(pl.col("rocnik") == g)["pocet_ano_overenie"].drop_nulls().to_numpy()
    for g in GRADES
]

kw_stat, kw_p = kruskal(*groups)

print(f"\nKruskal-Wallis test (pocet_ano_overenie podľa ročníka):")
print(f"  H = {kw_stat:.3f},  p = {kw_p:.4f}")
for g, grp in zip(GRADES, groups):
    print(f"  Ročník {g}: n={len(grp)}, medián={np.median(grp):.1f}, "
          f"priemer={grp.mean():.1f}")


