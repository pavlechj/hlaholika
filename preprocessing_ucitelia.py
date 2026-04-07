import json
import re
import polars as pl
from pathlib import Path
from letters import CANONICAL_UCITELIA

RAW_PATH      = Path(__file__).parent / "data" / "01_raw" / "ucitelia.csv"
PROCESSED_DIR = Path(__file__).parent / "data" / "02_intermediate"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
KEY_PATH      = PROCESSED_DIR / "pismena_kluc_ucitelia.json"

# Column indices in the raw CSV
COL_TIMESTAMP      = 0
COL_POHLAVIE       = 1
COL_VEK            = 2
COL_VZDELANIE      = 3
COL_STATUS         = 4
COL_APROBACIA      = 5
# col 6: definicia full (free text) — skipped
COL_DEFINICIA      = 7   # canonical options only
COL_UCEBNICE       = 8
COL_VYBRANE        = 9
COL_KOMENTAR       = 10

VEK_ORD = {
    "16 - 19 rokov": 1,
    "20 - 25 rokov": 2,
    "26 - 30 rokov": 3,
    "31 - 40 rokov": 4,
    "41 - 60 rokov": 5,
    "61 a viac rokov": 6,
}


def _safe_col(letter: str) -> str:
    s = re.sub(r"[^\w]+", "_", letter.lower(), flags=re.UNICODE).strip("_")
    return f"p_{s}"


def _parse_letters(raw: str | None) -> list[str]:
    """Parse the comma-separated letter selection into a list of canonical letter names.

    Handles:
      [xxx]        – plain bracketed letter
      [xxx] (2)    – second variant
      [xxx] (gr)   – Greek-origin variant (phi, omega)
      "name"       – named letter (ďerv, zadný jer, predný jer, pavúkové ch)
    """
    if not raw:
        return []
    tokens: list[str] = []
    for part in raw.split(", "):
        part = part.strip().strip('"')
        m = re.match(r"^\[(.+?)\](\s*\((?:2|gr)\))?$", part)
        if m:
            suffix = m.group(2).strip() if m.group(2) else ""
            letter = m.group(1) + (f" {suffix}" if suffix else "")
        else:
            letter = part
        if letter:
            tokens.append(letter)
    return tokens


def _parse_aprobacia(raw: str | None) -> list[str]:
    if not raw:
        return []
    cleaned = raw.replace("\n", " ")
    return [s.strip() for s in re.split(r",\s*", cleaned) if s.strip()]


def _parse_definicia(raw: str | None) -> dict[str, bool]:
    d = raw or ""
    return {
        "def_male_pismena": "malých písmen" in d,
        "def_velke_pismena": "veľkých písmen" in d,
        "def_cyrilika":      "cyriliky" in d,
        "def_symbolika":     "symboliky" in d,
        "def_ine":           "iné" in d or (
            d.strip() not in ("", ) and
            not any(k in d for k in ("malých písmen", "veľkých písmen", "cyriliky", "symboliky"))
        ),
    }


def preprocess() -> pl.DataFrame:
    raw = pl.read_csv(RAW_PATH, encoding="utf-8", infer_schema_length=0)

    with open(KEY_PATH, encoding="utf-8") as fh:
        correct_letters: list[str] = json.load(fh)
    correct_set = set(correct_letters)

    canonical = CANONICAL_UCITELIA
    canonical_set = set(canonical)

    n_rows = raw.height
    rows_raw = raw.rows()

    ids         = list(range(1, n_rows + 1))
    timestamps  = []
    pohlavie    = []
    vek         = []
    vek_ord     = []
    vzdelanie   = []
    status      = []
    je_ucitel   = []
    je_student  = []
    aprobacia   = []
    definicia   = []
    def_male    = []
    def_velke   = []
    def_cyrilika = []
    def_symbolika = []
    def_ine     = []
    ucebnice    = []
    selected    = []
    komentar    = []

    for row in rows_raw:
        ts_raw = row[COL_TIMESTAMP] or ""
        try:
            import datetime
            ts = datetime.datetime.strptime(ts_raw.strip(), "%d.%m.%Y %H:%M:%S")
        except ValueError:
            ts = None
        timestamps.append(ts)

        pohlavie.append(row[COL_POHLAVIE])

        v = (row[COL_VEK] or "").strip()
        vek.append(v)
        vek_ord.append(VEK_ORD.get(v))

        vzdelanie.append((row[COL_VZDELANIE] or "").strip())

        s = (row[COL_STATUS] or "").strip()
        status.append(s)
        je_ucitel.append(s == "učiteľ v praxi")
        je_student.append("študent" in s)

        aprobacia.append(_parse_aprobacia(row[COL_APROBACIA]))

        d_raw = (row[COL_DEFINICIA] or "").strip()
        definicia.append(d_raw if d_raw else None)
        flags = _parse_definicia(d_raw)
        def_male.append(flags["def_male_pismena"])
        def_velke.append(flags["def_velke_pismena"])
        def_cyrilika.append(flags["def_cyrilika"])
        def_symbolika.append(flags["def_symbolika"])
        def_ine.append(flags["def_ine"])

        u = (row[COL_UCEBNICE] or "").strip()
        ucebnice.append(u if u else None)

        lst = _parse_letters(row[COL_VYBRANE])
        unknown = set(lst) - canonical_set
        assert not unknown, f"Row {ids[-1]}: unknown letters {unknown}"
        selected.append(lst)

        k = (row[COL_KOMENTAR] or "").strip()
        komentar.append(k if k else None)

    df = pl.DataFrame(
        {
            "id":                ids,
            "timestamp":         pl.Series(timestamps, dtype=pl.Datetime),
            "pohlavie":          pohlavie,
            "vek":               vek,
            "vek_ord":           pl.Series(vek_ord, dtype=pl.Int32),
            "vzdelanie":         vzdelanie,
            "status":            status,
            "je_ucitel":         pl.Series(je_ucitel,  dtype=pl.Boolean),
            "je_student":        pl.Series(je_student, dtype=pl.Boolean),
            "aprobacia":         pl.Series(aprobacia,  dtype=pl.List(pl.Utf8)),
            "definicia":         pl.Series(definicia,  dtype=pl.Utf8),
            "def_male_pismena":  pl.Series(def_male,     dtype=pl.Boolean),
            "def_velke_pismena": pl.Series(def_velke,    dtype=pl.Boolean),
            "def_cyrilika":      pl.Series(def_cyrilika, dtype=pl.Boolean),
            "def_symbolika":     pl.Series(def_symbolika,dtype=pl.Boolean),
            "def_ine":           pl.Series(def_ine,      dtype=pl.Boolean),
            "ucebnice":          pl.Series(ucebnice,     dtype=pl.Utf8),
            "vybrane":           pl.Series(selected,     dtype=pl.List(pl.Utf8)),
            "pocet_vybranych":   pl.Series([len(l) for l in selected], dtype=pl.Int32),
            "pocet_spravnych":       pl.Series([sum(1 for x in l if x in correct_set)     for l in selected], dtype=pl.Int32),  # vybrané a sú v kľúči
            "pocet_chybnych":        pl.Series([sum(1 for x in l if x not in correct_set) for l in selected], dtype=pl.Int32),  # vybrané ale nie sú v kľúči
            "pocet_prehliadnutych":  pl.Series([sum(1 for x in correct_set if x not in l) for l in selected], dtype=pl.Int32),  # v kľúči ale nevybrané
            "komentar":          pl.Series(komentar, dtype=pl.Utf8),
            **{
                _safe_col(letter): pl.Series(
                    [letter in lst for lst in selected], dtype=pl.Boolean
                )
                for letter in canonical
            },
        }
    )

    safe_cols = [_safe_col(l) for l in canonical]
    collisions = [l for l, c in zip(canonical, safe_cols) if safe_cols.count(c) > 1]
    assert not collisions, f"_safe_col collisions: {collisions}"

    return df, correct_letters


if __name__ == "__main__":
    df, correct_letters = preprocess()

    print(f"Kľúč správnych odpovedí ({len(correct_letters)} písmen): {correct_letters}")
    print(f"Počet respondentov: {df.height}")
    print(f"Priemer vybraných písmen: {df['pocet_vybranych'].mean():.1f}")
    print(f"Medián vybraných písmen: {df['pocet_vybranych'].median():.1f}")
    print(f"Priemer správne vybraných: {df['pocet_spravnych'].mean():.1f}")
    print(f"Priemer chybne vybraných:  {df['pocet_chybnych'].mean():.1f}")
    print(f"Priemer prehliadnutých z kľúča: {df['pocet_prehliadnutych'].mean():.1f}")

    print(f"\nRozloženie definícií:")
    for col in ("def_male_pismena", "def_velke_pismena", "def_cyrilika", "def_symbolika", "def_ine"):
        print(f"  {col}: {df[col].sum()} / {df.height}")

    print(f"\nRozloženie podľa veku:")
    print(df.group_by("vek").agg(pl.len().alias("n")).sort("vek"))

    out = PROCESSED_DIR / "ucitelia.parquet"
    df.write_parquet(out)
    print(f"\nUložené: {out}")
