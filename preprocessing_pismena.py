import json
import re
import polars as pl
from pathlib import Path
from letters import CANONICAL_LETTERS

RAW_PATH = Path(__file__).parent / "data" / "01_raw" / "pismena.csv"
PROCESSED_DIR = Path(__file__).parent / "data" / "02_intermediate"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def _safe_col(letter: str) -> str:
    """Convert a letter name to a safe Polars column name (prefix p_).

    Keeps Unicode letters intact (no diacritic stripping) to avoid collisions
    between e.g. [z] and [ž], [c] and [č], [o] and [ó], etc.
    """
    s = re.sub(r"[^\w]+", "_", letter.lower(), flags=re.UNICODE).strip("_")
    return f"p_{s}"


def _parse_letters(raw: str | None) -> list[str]:
    """Parse the comma-separated selection string into a list of letter names.

    Handles three token forms found in the data:
      [xxx]       – bracketed letter
      [xxx] (2)   – bracketed letter, second variant
      "name"      – named letter (quoted in source, quotes preserved by CSV parser)
    """
    if not raw:
        return []
    tokens: list[str] = []
    for part in raw.split(", "):
        part = part.strip().strip('"')
        m = re.match(r"^\[(.+?)\](\s*\(2\))?$", part)
        if m:
            letter = m.group(1) + (" (2)" if m.group(2) else "")
        else:
            letter = part
        if letter:
            tokens.append(letter)
    return tokens


def preprocess() -> tuple[pl.DataFrame, list[str]]:
    raw = pl.read_csv(RAW_PATH, encoding="utf-8", infer_schema_length=0)
    raw = raw.rename({raw.columns[0]: "timestamp_raw", raw.columns[1]: "selected_raw"})

    raw = raw.with_columns(
        pl.col("timestamp_raw")
        .str.strptime(pl.Datetime, "%d.%m.%Y %H:%M:%S", strict=False)
        .alias("timestamp")
    )

    # Last row is the answer key (correct letters), not an actual respondent
    correct_letters: list[str] = _parse_letters(raw["selected_raw"][-1])
    raw = raw[:-1]

    selected: list[list[str]] = [
        _parse_letters(r) for r in raw["selected_raw"].to_list()
    ]

    canonical = CANONICAL_LETTERS
    correct_set = set(correct_letters)

    # Verify all letters seen in the data are covered by the canonical list
    seen_in_data = {letter for lst in selected for letter in lst} | correct_set
    unknown = seen_in_data - set(canonical)
    assert not unknown, f"Letters in data not in CANONICAL_LETTERS: {unknown}"

    df = pl.DataFrame(
        {
            "id": list(range(1, len(raw) + 1)),
            "timestamp": raw["timestamp"],
            "pocet_vybranych": [len(lst) for lst in selected],
            "pocet_spravnych":  [sum(1 for l in lst if l in correct_set)     for lst in selected],
            "pocet_navyse":     [sum(1 for l in lst if l not in correct_set) for lst in selected],
            "pocet_zmeskanych": [sum(1 for l in correct_set if l not in lst) for lst in selected],
            "vybrane": pl.Series(selected, dtype=pl.List(pl.Utf8)),
            **{
                _safe_col(letter): pl.Series(
                    [letter in lst for lst in selected], dtype=pl.Boolean
                )
                for letter in canonical
            },
        }
    )
    safe_cols = [_safe_col(l) for l in canonical]
    duplicates = [l for l, c in zip(canonical, safe_cols) if safe_cols.count(c) > 1]
    assert not duplicates, f"_safe_col collisions for: {duplicates}"
    missing = [l for l, c in zip(canonical, safe_cols) if c not in df.columns]
    assert not missing, f"Missing columns for canonical letters: {missing}"
    return df, correct_letters


if __name__ == "__main__":
    df, correct_letters = preprocess()

    print(f"Kľúč správnych odpovedí ({len(correct_letters)} písmen): {correct_letters}")
    print(f"Počet respondentov: {df.height}")
    print(f"Priemer vybraných písmen: {df['pocet_vybranych'].mean():.1f}")
    print(f"Medián vybraných písmen: {df['pocet_vybranych'].median():.1f}")
    print(f"Priemer správne identifikovaných: {df['pocet_spravnych'].mean():.1f}")
    print(f"Priemer navyše (FP): {df['pocet_navyse'].mean():.1f}")
    print(f"Priemer zmeškaných (FN): {df['pocet_zmeskanych'].mean():.1f}")

    letter_cols = [c for c in df.columns if c.startswith("p_")]
    freq = pl.DataFrame(
        {
            "pismeno_col": letter_cols,
            "pocet": [df[c].sum() for c in letter_cols],
        }
    ).sort("pocet", descending=True)
    print(f"\nFrekvencia výberu písmen (z {df.height} respondentov):")
    print(freq.with_columns((pl.col("pocet") / df.height * 100).round(1).alias("%")))

    out = PROCESSED_DIR / "pismena.parquet"
    df.write_parquet(out)
    print(f"\nUložené: {out}")

    key_out = PROCESSED_DIR / "pismena_kluc.json"
    key_out.write_text(json.dumps(correct_letters, ensure_ascii=False), encoding="utf-8")
    print(f"Uložené: {key_out}")
