"""
Generates LaTeX appendix table files for analyza.tex:
  analysis/appendix_irt_params.tex   — b/a comparison: single-group vs multigroup
  analysis/appendix_theta_ziaci.tex  — theta estimates, students (single-group)
  analysis/appendix_theta_ucitelia.tex — theta estimates, teachers (single-group)
  analysis/appendix_theta_multigroup.tex — theta estimates, multigroup model
"""

import json
import numpy as np
import polars as pl
import arviz as az
from pathlib import Path

BASE   = Path(__file__).parent
ANADIR = BASE / "analysis"
DATA   = BASE / "data" / "02_intermediate"

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
from letters import CANONICAL_LETTERS, CANONICAL_UCITELIA

df_s = pl.read_parquet(DATA / "pismena.parquet")
df_t = pl.read_parquet(DATA / "ucitelia.parquet")
with open(DATA / "pismena_kluc.json", encoding="utf-8") as fh:
    correct_set = set(json.load(fh))

trace_s  = az.from_netcdf(str(DATA / "irt_trace.nc"))
trace_t  = az.from_netcdf(str(DATA / "irt_trace_ucitelia.nc"))
trace_mg = az.from_netcdf(str(DATA / "irt_trace_multigroup.nc"))

def median_hdi(trace, var, hdi_prob=0.95):
    med = trace.posterior[var].median(("chain", "draw")).values
    hdi = az.hdi(trace, var_names=[var], hdi_prob=hdi_prob)[var].values
    return med, hdi

def fmt(med, lo, hi):
    return f"${med:+.2f}$ [{lo:+.2f}; {hi:+.2f}]"

STATUS_ABBREV = {
    "učiteľ v praxi": "uč.",
    "vyštudovaný učiteľ, ale nevenujem sa učiteľstvu": "neakt.",
    "študent VŠ, 1. ročník Bc.": "Bc.1",
    "študent VŠ, 2.-3. ročník Bc.": "Bc.2",
    "študent VŠ, 1.-2. ročník Mgr.": "Mgr.",
}

# ---------------------------------------------------------------------------
# 1. IRT parameter comparison table: single-group vs multigroup
# ---------------------------------------------------------------------------
b_s_med, b_s_hdi   = median_hdi(trace_s,  "b")   # 38
b_t_med_full, _    = median_hdi(trace_t,  "b")   # 40 — map to 38
a_s_med, a_s_hdi   = median_hdi(trace_s,  "a")
a_t_med_full, _    = median_hdi(trace_t,  "a")
b_mg_med, b_mg_hdi = median_hdi(trace_mg, "b")   # 38
a_mg_med, a_mg_hdi = median_hdi(trace_mg, "a")

common_idx_t = [CANONICAL_UCITELIA.index(l) for l in CANONICAL_LETTERS]
b_t_med = b_t_med_full[common_idx_t]
a_t_med = a_t_med_full[common_idx_t]

lines = []
lines.append(r"\begin{longtable}{llrrrrrr}")
lines.append(r"\caption{Porovnanie posteriórnych mediánov parametrov položiek:"
             r" jedoskupinové modely (žiaci, učitelia) vs.\ viacskupinový model."
             r" Parametre viacskupinového modelu sú odhadnuté zo zdieľaného modelu"
             r" s predpokladom mernej invariancie.}")
lines.append(r"\label{tab:app_irt_params} \\")
lines.append(r"\toprule")
lines.append(r" & & \multicolumn{3}{c}{$b$ (obtiažnosť)} & \multicolumn{3}{c}{$a$ (diskriminácia)} \\")
lines.append(r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}")
lines.append(r"Grafém & Kľúč & jed.-ž. & viacsup. & jed.-u. & jed.-ž. & viacsup. & jed.-u. \\")
lines.append(r"\midrule")
lines.append(r"\endfirsthead")
lines.append(r"\toprule")
lines.append(r" & & \multicolumn{3}{c}{$b$} & \multicolumn{3}{c}{$a$} \\")
lines.append(r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}")
lines.append(r"Grafém & Kľúč & jed.-ž. & viacsup. & jed.-u. & jed.-ž. & viacsup. & jed.-u. \\")
lines.append(r"\midrule")
lines.append(r"\endhead")
lines.append(r"\midrule \multicolumn{8}{r}{\footnotesize pokračovanie na ďalšej strane} \\")
lines.append(r"\endfoot")
lines.append(r"\bottomrule")
lines.append(r"\endlastfoot")

for j, letter in enumerate(CANONICAL_LETTERS):
    key_mark = r"$\checkmark$" if letter in correct_set else r"$\times$"
    row = (
        f"[{letter}] & {key_mark} & "
        f"${b_s_med[j]:+.2f}$ & ${b_mg_med[j]:+.2f}$ & ${b_t_med[j]:+.2f}$ & "
        f"${a_s_med[j]:.2f}$ & ${a_mg_med[j]:.2f}$ & ${a_t_med[j]:.2f}$ \\\\"
    )
    lines.append(row)

lines.append(r"\end{longtable}")

(ANADIR / "appendix_irt_params.tex").write_text("\n".join(lines), encoding="utf-8")
print("appendix_irt_params.tex written")

# ---------------------------------------------------------------------------
# 2. theta — students, single-group
# ---------------------------------------------------------------------------
theta_s_med, theta_s_hdi = median_hdi(trace_s, "theta")   # (51,), (51,2)

lines = []
lines.append(r"\begin{longtable}{rlr}")
lines.append(r"\caption{Posteriórne odhady latentnej schopnosti $\theta$ — žiaci"
             r" (jedoskupinový 2PL IRT model). Stĺpce: číslo respondenta,"
             r" posteriórny medián $\theta$ s 95\,\% HDI.}")
lines.append(r"\label{tab:app_theta_ziaci} \\")
lines.append(r"\toprule")
lines.append(r"Resp. & $\theta$ (medián) & 95\,\% HDI \\")
lines.append(r"\midrule")
lines.append(r"\endfirsthead")
lines.append(r"\toprule")
lines.append(r"Resp. & $\theta$ (medián) & 95\,\% HDI \\")
lines.append(r"\midrule")
lines.append(r"\endhead")
lines.append(r"\midrule \multicolumn{3}{r}{\footnotesize pokračovanie} \\")
lines.append(r"\endfoot")
lines.append(r"\bottomrule")
lines.append(r"\endlastfoot")

ids_s = df_s["id"].to_list()
for i in range(len(ids_s)):
    med = theta_s_med[i]
    lo, hi = theta_s_hdi[i]
    lines.append(f"{ids_s[i]} & ${med:+.2f}$ & $[{lo:+.2f};\; {hi:+.2f}]$ \\\\")

lines.append(r"\end{longtable}")
(ANADIR / "appendix_theta_ziaci.tex").write_text("\n".join(lines), encoding="utf-8")
print("appendix_theta_ziaci.tex written")

# ---------------------------------------------------------------------------
# 3. theta — teachers, single-group
# ---------------------------------------------------------------------------
theta_t_med, theta_t_hdi = median_hdi(trace_t, "theta")   # (175,), (175,2)

lines = []
lines.append(r"\begin{longtable}{rllr}")
lines.append(r"\caption{Posteriórne odhady latentnej schopnosti $\theta$ — učitelia"
             r" (jedoskupinový 2PL IRT model)."
             r" Skratky statusu: uč.\ = učiteľ v praxi; neakt.\ = vyštudovaný,"
             r" neaktívny; Bc.1/Bc.2 = 1./2.--3. roč.\ Bc.; Mgr.\ = 1.--2. roč.\ Mgr.}")
lines.append(r"\label{tab:app_theta_ucitelia} \\")
lines.append(r"\toprule")
lines.append(r"ID & Status & $\theta$ (medián) & 95\,\% HDI \\")
lines.append(r"\midrule")
lines.append(r"\endfirsthead")
lines.append(r"\toprule")
lines.append(r"ID & Status & $\theta$ (medián) & 95\,\% HDI \\")
lines.append(r"\midrule")
lines.append(r"\endhead")
lines.append(r"\midrule \multicolumn{4}{r}{\footnotesize pokračovanie} \\")
lines.append(r"\endfoot")
lines.append(r"\bottomrule")
lines.append(r"\endlastfoot")

ids_t   = df_t["id"].to_list()
stats_t = df_t["status"].to_list()
for i in range(len(ids_t)):
    med = theta_t_med[i]
    lo, hi = theta_t_hdi[i]
    status = STATUS_ABBREV.get(stats_t[i], stats_t[i][:10])
    lines.append(f"{ids_t[i]} & {status} & ${med:+.2f}$ & $[{lo:+.2f};\; {hi:+.2f}]$ \\\\")

lines.append(r"\end{longtable}")
(ANADIR / "appendix_theta_ucitelia.tex").write_text("\n".join(lines), encoding="utf-8")
print("appendix_theta_ucitelia.tex written")

# ---------------------------------------------------------------------------
# 4. theta — multigroup model (students + teachers)
# ---------------------------------------------------------------------------
theta_mgs_med, theta_mgs_hdi = median_hdi(trace_mg, "theta_s")   # (51,)
theta_mgt_med, theta_mgt_hdi = median_hdi(trace_mg, "theta_t")   # (175,)

# --- students subtable ---
lines = []
lines.append(r"\begin{longtable}{rlr}")
lines.append(r"\caption{Posteriórne odhady $\theta$ — žiaci, viacskupinový 2PL model."
             r" Referenčná skupina: $\theta \sim \mathcal{N}(0, 1)$.}")
lines.append(r"\label{tab:app_theta_mg_ziaci} \\")
lines.append(r"\toprule")
lines.append(r"Resp. & $\theta$ (medián) & 95\,\% HDI \\")
lines.append(r"\midrule")
lines.append(r"\endfirsthead")
lines.append(r"\toprule")
lines.append(r"Resp. & $\theta$ (medián) & 95\,\% HDI \\")
lines.append(r"\midrule")
lines.append(r"\endhead")
lines.append(r"\midrule \multicolumn{3}{r}{\footnotesize pokračovanie} \\")
lines.append(r"\endfoot")
lines.append(r"\bottomrule")
lines.append(r"\endlastfoot")

for i in range(len(ids_s)):
    med = theta_mgs_med[i]
    lo, hi = theta_mgs_hdi[i]
    lines.append(f"{ids_s[i]} & ${med:+.2f}$ & $[{lo:+.2f};\; {hi:+.2f}]$ \\\\")

lines.append(r"\end{longtable}")
(ANADIR / "appendix_theta_mg_ziaci.tex").write_text("\n".join(lines), encoding="utf-8")

# --- teachers subtable ---
lines = []
lines.append(r"\begin{longtable}{rllr}")
lines.append(r"\caption{Posteriórne odhady $\theta$ — učitelia, viacskupinový 2PL model."
             r" Skupina: $\theta \sim \mathcal{N}(\mu_T, \sigma_T)$,"
             r" $\mu_T = -0{,}03$, $\sigma_T = 0{,}67$.}")
lines.append(r"\label{tab:app_theta_mg_ucitelia} \\")
lines.append(r"\toprule")
lines.append(r"ID & Status & $\theta$ (medián) & 95\,\% HDI \\")
lines.append(r"\midrule")
lines.append(r"\endfirsthead")
lines.append(r"\toprule")
lines.append(r"ID & Status & $\theta$ (medián) & 95\,\% HDI \\")
lines.append(r"\midrule")
lines.append(r"\endhead")
lines.append(r"\midrule \multicolumn{4}{r}{\footnotesize pokračovanie} \\")
lines.append(r"\endfoot")
lines.append(r"\bottomrule")
lines.append(r"\endlastfoot")

for i in range(len(ids_t)):
    med = theta_mgt_med[i]
    lo, hi = theta_mgt_hdi[i]
    status = STATUS_ABBREV.get(stats_t[i], stats_t[i][:10])
    lines.append(f"{ids_t[i]} & {status} & ${med:+.2f}$ & $[{lo:+.2f};\; {hi:+.2f}]$ \\\\")

lines.append(r"\end{longtable}")
(ANADIR / "appendix_theta_mg_ucitelia.tex").write_text("\n".join(lines), encoding="utf-8")
print("appendix_theta_mg_*.tex written")

print("\nDone. Files written to analysis/")
