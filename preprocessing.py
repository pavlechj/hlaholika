import polars as pl
from pathlib import Path

RAW_PATH = Path(__file__).parent / "data" / "01_raw" / "pracovny_list.csv"
PROCESSED_DIR = Path(__file__).parent / "data" / "02_intermediate"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def preprocess() -> pl.DataFrame:
    df = pl.read_csv(RAW_PATH, encoding="utf-8", infer_schema_length=0)

    # Rename by position (col 15 — always 38 — is dropped)
    col_map = {
        df.columns[0]: "id",
        df.columns[1]: "rocnik_raw",
        df.columns[2]: "q_pocet_pismen_raw",
        df.columns[3]: "q_grecke_ekvivalenty_raw",
        df.columns[4]: "q_inspiraicia_vsetky_hlasky_raw",
        df.columns[5]: "pocet_ano_student_raw",
        df.columns[6]: "pocet_ano_overenie_raw",
        df.columns[7]: "komentar_definicia",
        df.columns[8]: "verdict_raw",
        df.columns[9]: "pocet_urcite_ano_raw",
        df.columns[10]: "pocet_skor_ano_raw",
        df.columns[11]: "pocet_skor_nie_raw",
        df.columns[12]: "pocet_urcite_nie_raw",
        df.columns[13]: "pocet_neviem_raw",
        df.columns[14]: "pocet_vynechanych_raw",
    }
    df = df.rename(col_map).select(list(col_map.values()))

    def nullable_int(col: str) -> pl.Expr:
        return (
            pl.when(pl.col(col).str.contains(r"\(vynechané\)"))
            .then(None)
            .otherwise(pl.col(col))
            .cast(pl.Int32)
            .alias(col.removesuffix("_raw"))
        )

    df = df.with_columns(
        pl.col("id").cast(pl.Int32),
        # rocnik: strip whitespace, strip trailing dot, cast to int
        pl.col("rocnik_raw")
        .str.strip_chars()
        .str.strip_chars_end(".")
        .cast(pl.Int32)
        .alias("rocnik"),
        # factual questions
        pl.col("q_pocet_pismen_raw").cast(pl.Int32).alias("q_pocet_pismen"),
        pl.col("q_grecke_ekvivalenty_raw").cast(pl.Int32).alias("q_grecke_ekvivalenty"),
        # boolean question: áno=True, nie=False, (vynechané)=null
        pl.when(pl.col("q_inspiraicia_vsetky_hlasky_raw") == "áno")
        .then(True)
        .when(pl.col("q_inspiraicia_vsetky_hlasky_raw") == "nie")
        .then(False)
        .otherwise(None)
        .alias("q_inspiraicia_vsetky_hlasky"),
        # student sum — may be "(vynechané)"
        nullable_int("pocet_ano_student_raw"),
        # verified sum (overenie) — use this in analysis
        nullable_int("pocet_ano_overenie_raw"),
        # verdict: "-" -> null
        pl.when(pl.col("verdict_raw") == "-")
        .then(None)
        .otherwise(pl.col("verdict_raw"))
        .alias("verdict"),
        # vote counts
        nullable_int("pocet_urcite_ano_raw"),
        nullable_int("pocet_skor_ano_raw"),
        nullable_int("pocet_skor_nie_raw"),
        nullable_int("pocet_urcite_nie_raw"),
        nullable_int("pocet_neviem_raw"),
        nullable_int("pocet_vynechanych_raw"),
    )

    # Derived columns
    df = df.with_columns(
        pl.col("q_pocet_pismen").eq(38).alias("q_pocet_pismen_spravne"),
        pl.col("q_grecke_ekvivalenty").eq(27).alias("q_grecke_ekvivalenty_spravne"),
        # correct answer is "nie" (False)
        pl.col("q_inspiraicia_vsetky_hlasky").eq(False).alias("q_inspiraicia_spravne"),
        (pl.col("pocet_ano_student") == pl.col("pocet_ano_overenie")).alias("pocet_ano_zhoda"),
        (pl.col("pocet_ano_overenie") / 38.0).alias("podiel_ano"),
    )

    return df.select([
        "id", "rocnik",
        "q_pocet_pismen", "q_pocet_pismen_spravne",
        "q_grecke_ekvivalenty", "q_grecke_ekvivalenty_spravne",
        "q_inspiraicia_vsetky_hlasky", "q_inspiraicia_spravne",
        "pocet_ano_student", "pocet_ano_overenie", "pocet_ano_zhoda",
        "komentar_definicia", "verdict",
        "pocet_urcite_ano", "pocet_skor_ano", "pocet_skor_nie",
        "pocet_urcite_nie", "pocet_neviem", "pocet_vynechanych",
        "podiel_ano",
    ])


if __name__ == "__main__":
    df = preprocess()
    print(df)
    out = PROCESSED_DIR / "pracovny_list.parquet"
    df.write_parquet(out)
    print(f"\nUložené: {out}")
