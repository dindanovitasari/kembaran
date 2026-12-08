"""One-to-one pseudonyms for identifying values (names, agent ids, ...).

A masked column keeps its *shape* (digit stays digit, "Ab" stays "Ab", names
stay names) and its frequency structure, but none of the real values. The
mapping is 1:1 so anything keyed on the column (e.g. agent_id -> sales_name,
join_date) stays consistent. The real->fake table exists only while profiling
and is never written to the profile.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata

import numpy as np
import pandas as pd

FIRST = ["Adi", "Agus", "Ayu", "Bagas", "Bambang", "Citra", "Dewi", "Dian", "Eka", "Fajar", "Gita", "Hadi",
         "Indah", "Intan", "Joko", "Kartika", "Lestari", "Maya", "Nadia", "Putra", "Rani", "Rizky", "Sari",
         "Siti", "Tri", "Umar", "Vina", "Wahyu", "Yoga", "Zahra", "Andi", "Budi", "Candra", "Dimas", "Elsa",
         "Feri", "Galuh", "Hana", "Irfan", "Jihan"]
LAST = ["Pratama", "Saputra", "Wijaya", "Lestari", "Hidayat", "Nugroho", "Kusuma", "Santoso", "Utami", "Permata",
        "Setiawan", "Rahmawati", "Firmansyah", "Maulana", "Handayani", "Purnomo", "Susanto", "Anggraini",
        "Ramadhan", "Wibowo", "Syahputra", "Fitriani", "Hakim", "Kurniawan", "Aditya", "Safitri", "Gunawan",
        "Puspita", "Yulianto", "Marlina", "Prabowo", "Salsabila", "Hartono", "Octaviani", "Budiman", "Cahyani",
        "Darmawan", "Effendi", "Ginting", "Harahap"]

EN_FIRST = ["James", "Mary", "John", "Patricia", "Robert", "Jennifer", "Michael", "Linda", "William", "Elizabeth",
            "David", "Barbara", "Richard", "Susan", "Joseph", "Jessica", "Thomas", "Sarah", "Daniel", "Karen",
            "Matthew", "Nancy", "Anthony", "Lisa", "Mark", "Betty", "Steven", "Helen", "Paul", "Sandra"]
EN_LAST = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Miller", "Davis", "Garcia", "Wilson", "Anderson",
           "Taylor", "Thomas", "Moore", "Martin", "Jackson", "Thompson", "White", "Harris", "Clark", "Lewis",
           "Walker", "Hall", "Allen", "Young", "King", "Wright", "Scott", "Green", "Baker", "Adams"]
POOLS = {"id_ID": (FIRST, LAST), "en_US": (EN_FIRST, EN_LAST)}

NAME_HINT = re.compile(r"(name|nama)", re.I)


def char_class(ch: str) -> str | None:
    """"9", "A" or "a" for any Unicode digit / letter / combining mark, None for punctuation."""
    cat = unicodedata.category(ch)
    if cat[0] == "N":
        return "9"
    if cat[0] in "LM":
        return "A" if cat == "Lu" else "a"
    return None


def shifted_dates(s: pd.Series, fmt: str, rng: np.random.Generator) -> pd.Series:
    """Masked dates: every distinct value moves by its own random offset, avoiding real values."""
    real = set(s.dropna())
    used: set[str] = set()
    table = {}
    for v in sorted(real):
        d = pd.to_datetime(v, format=fmt, errors="coerce")
        if pd.isna(d):
            table[v] = None
            continue
        new = None
        for tries in range(200):
            span = 180 + 30 * tries
            new = (d + pd.Timedelta(days=int(rng.integers(-span, span + 1)))).strftime(fmt)
            if new not in real and new not in used:
                break
        used.add(new)
        table[v] = new
    return s.map(table, na_action="ignore")


def shape_token(value: str, rng: np.random.Generator) -> str:
    """Same character classes as `value`, random content."""
    out = []
    for i, ch in enumerate(value):
        cls = char_class(ch)
        if cls == "9":
            lo = 1 if (i == 0 and ch != "0" and len(value) > 1) else 0
            out.append(str(int(rng.integers(lo, 10))))
        elif cls == "A":
            out.append(chr(int(rng.integers(65, 91))))
        elif cls == "a":
            out.append(chr(int(rng.integers(97, 123))))
        else:
            out.append(ch)
    return "".join(out)


def name_token(value: str, rng: np.random.Generator, locale: str = "id_ID") -> str:
    first, last = POOLS.get(locale, POOLS["id_ID"])
    parts = max(1, min(4, len(value.split())))
    picks = [first[int(rng.integers(len(first)))]]
    for _ in range(parts - 2):
        picks.append(first[int(rng.integers(len(first)))])
    if parts > 1:
        picks.append(last[int(rng.integers(len(last)))])
    return " ".join(picks)


def hash_token(value: str, salt: str) -> str:
    """Stable per-profile opaque token: same value -> same token, not reversible without the salt."""
    return "h" + hashlib.sha256((salt + value).encode("utf-8")).hexdigest()[:10]


def pseudonyms(values: list[str], column: str, rng: np.random.Generator, mode: str = "auto",
               locale: str = "id_ID", salt: str = "") -> list[str]:
    """Unique fake value for every real value, same order.

    mode: auto (names for name-like columns, else same-shape tokens), shape, name, hash.
    """
    if mode == "hash":
        make = lambda v, r: hash_token(v, salt)
    else:
        as_name = mode == "name" or (mode == "auto" and bool(NAME_HINT.search(column))
                                     and any(any(c.isalpha() for c in v) for v in values[:50]))
        make = (lambda v, r: name_token(v, r, locale)) if as_name else shape_token
    used: set[str] = set()
    out = []
    for v in values:
        tok = make(v, rng)
        tries = 0
        while tok in used:
            tries += 1
            tok = make(v, rng) if tries < 30 else f"{make(v, rng)}{tries}"
        used.add(tok)
        out.append(tok)
    return out
