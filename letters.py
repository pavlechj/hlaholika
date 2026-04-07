# Canonical order of all 38 Glagolitic letters used in the questionnaire.
# Matches the official numbering of the worksheet.
CANONICAL_LETTERS: list[str] = [
    "a",            #  1
    "b",            #  2
    "v",            #  3
    "g",            #  4
    "d",            #  5
    "e",            #  6
    "ž",            #  7
    "dz",           #  8
    "z",            #  9
    "y",            # 10
    "i",            # 11
    "ďerv",         # 12
    "k",            # 13
    "l",            # 14
    "m",            # 15
    "n",            # 16
    "o",            # 17
    "p",            # 18  (note: [f] (gr) / position 18 in some lists is skipped;
    "r",            # 19   worksheet uses this numbering)
    "s",            # 20
    "t",            # 21
    "u",            # 22
    "θ",            # 23
    "ch",           # 24
    "ó",            # 25
    "f (2)",        # 26
    "c",            # 27
    "č",            # 28
    "š",            # 29
    "zadný jer",    # 30
    "y (2)",        # 31
    "predný jer",   # 32
    "pavúkové ch",  # 33
    "ä",            # 34
    "jo",           # 35
    "ju",           # 36
    "o (2)",        # 37
    "je",           # 38
]

assert len(CANONICAL_LETTERS) == 38
assert len(set(CANONICAL_LETTERS)) == 38, "Duplicate entries in CANONICAL_LETTERS"


# Canonical order for the teachers' questionnaire (ucitelia) — 40 letters.
# Identical to CANONICAL_LETTERS except:
#   position 18: "f (gr)" inserted (phi — Greek-origin f)
#   position 33: "O (gr)" inserted (omega — Greek-origin O)
CANONICAL_UCITELIA: list[str] = [
    "a",            #  1
    "b",            #  2
    "v",            #  3
    "g",            #  4
    "d",            #  5
    "e",            #  6
    "ž",            #  7
    "dz",           #  8
    "z",            #  9
    "y",            # 10
    "i",            # 11
    "ďerv",         # 12
    "k",            # 13
    "l",            # 14
    "m",            # 15
    "n",            # 16
    "o",            # 17
    "f (gr)",       # 18
    "p",            # 19
    "r",            # 20
    "s",            # 21
    "t",            # 22
    "u",            # 23
    "θ",            # 24
    "ch",           # 25
    "ó",            # 26
    "f (2)",        # 27
    "c",            # 28
    "č",            # 29
    "š",            # 30
    "zadný jer",    # 31
    "y (2)",        # 32
    "O (gr)",       # 33
    "predný jer",   # 34
    "pavúkové ch",  # 35
    "ä",            # 36
    "jo",           # 37
    "ju",           # 38
    "o (2)",        # 39
    "je",           # 40
]

assert len(CANONICAL_UCITELIA) == 40
assert len(set(CANONICAL_UCITELIA)) == 40, "Duplicate entries in CANONICAL_UCITELIA"
