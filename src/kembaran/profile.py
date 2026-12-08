"""Learn a privacy-aware statistical profile from a real-data sample.

The profile is plain JSON and is all the generator needs - the sample itself
can be deleted (or never leave the machine it lives on) once a profile exists.

What is learned, per column:
  categorical  value frequencies (real values, unless the column is masked)
  numeric      empirical distribution (exact values when few, else quantiles)
  date         same, on epoch seconds, plus the text format ("%Y-%m-%d" ...)
  text         character-class patterns of ids / reference numbers / free text
and across columns:
  * functional dependencies   site_code -> site_desc, area ... are generated
                              from their parent so they never contradict
  * joint root combinations   categorical columns that are not derived are
                              sampled together, keeping e.g. source x banner
  * drivers                   numeric/date distributions (and null rates) are
                              conditioned on the categorical column that
                              explains them best (price per article ...)
  * gaussian copula           rank correlation between numeric/date columns
  * derived dates             year_month = format(posting_date)

Identifying columns (names, agent ids, msisdn ...) are masked: replaced by 1:1
shape-preserving pseudonyms before anything is stored.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import zlib
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .masking import NAME_HINT, char_class, pseudonyms, shifted_dates
from .readers import _cell
from .rules import check_rules
from .schema import (check_pattern, formula_refs, is_virtual, normalize_schema, parse_formula)

PROFILE_VERSION = 1
_NA = "\x00NA"

_DATE_FORMATS = [
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y",
    "%d-%m-%Y", "%Y/%m/%d", "%d-%b-%Y", "%Y-%m",
]
_DIGIT_DATE_FORMATS = ["%Y%m%d", "%Y%m"]
_ID_HINT = re.compile(r"(^|[_\s])(id|code|kode|no|nomor|number|sku|article|key)($|[_\s])", re.I)
_DATE_HINT = re.compile(r"(date|tgl|tanggal|month|period|bulan|time)", re.I)
_MASK_HINT = re.compile(
    r"(name|nama|msisdn|phone|telp|email|nik|ktp|alamat|address|agent_id|customer|imei|iccid|rekening)", re.I)
_INT_RE = r"-?\d+"
_NUM_RE = r"-?\d+(?:\.\d+)?"


@dataclass
class ProfileOptions:
    max_categories: int = 5000      # most distinct values a column may have and still be "categorical"
    cat_ratio: float = 0.5          # ... and at most this share of the rows
    min_group: int = 20             # smallest group that gets its own conditional distribution
    min_count: int = 1              # drop joint categorical combinations seen fewer times than this
    max_rows: int | None = 500_000  # profile at most this many rows (random subsample)
    mask: list[str] = field(default_factory=list)     # force-mask these columns
    unmask: list[str] = field(default_factory=list)   # never mask these columns
    auto_mask: bool = True          # mask columns whose name looks personal
    dependencies: bool = True       # detect functional dependencies / drivers / copula
    seed: int = 0
    schema: dict | None = None      # per-column overrides, see schema.py

    @classmethod
    def from_dict(cls, d: dict | None) -> "ProfileOptions":
        d = d or {}
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__ and v is not None}
        return cls(**known)


# --------------------------------------------------------------------------- kind inference

def _detect_date_format(s: pd.Series, name: str, date_rx=_DATE_HINT) -> str | None:
    probe = s.iloc[:5000]
    formats = list(_DATE_FORMATS)
    if date_rx.search(name):
        formats += _DIGIT_DATE_FORMATS
    for fmt in formats:
        parsed = pd.to_datetime(probe, format=fmt, errors="coerce")
        if parsed.notna().mean() < 0.98:
            continue
        ok = parsed.notna()
        if (parsed[ok].dt.strftime(fmt) == probe[ok]).mean() >= 0.95:
            return fmt
    return None


def _infer_kind(name: str, s: pd.Series, opts: ProfileOptions, id_rx=_ID_HINT, date_rx=_DATE_HINT) -> dict:
    nn = s.dropna()
    if nn.empty:
        return {"kind": "empty"}
    nu = int(nn.nunique())
    fmt = _detect_date_format(nn, name, date_rx)
    if fmt:
        return {"kind": "date", "fmt": fmt, "has_time": "%H" in fmt}
    plain_num = bool(nn.str.fullmatch(_NUM_RE).all()) and not nn.str.match(r"^-?0\d").any() \
        and bool(nn.str.replace(r"\D", "", regex=True).str.len().max() <= 15)
    low_card = nu <= opts.max_categories and nu <= opts.cat_ratio * len(nn)
    if plain_num:
        if id_rx.search(name):
            if low_card:
                cast = "int" if nn.str.fullmatch(_INT_RE).all() else "float"
                return {"kind": "categorical", "out_cast": cast}
            return {"kind": "text"}
        is_int = bool(nn.str.fullmatch(_INT_RE).all())
        dec = 0 if is_int else int(min(6, nn.str.extract(r"\.(\d+)$")[0].str.len().max()))
        return {"kind": "numeric", "is_int": is_int, "decimals": dec}
    return {"kind": "categorical", "out_cast": None} if low_card else {"kind": "text"}


# --------------------------------------------------------------------------- distributions

def _margin(values: np.ndarray, nq: int, discrete_max: int = 50) -> dict:
    uniq, cnt = np.unique(values, return_counts=True)
    if len(uniq) <= discrete_max:
        cum = np.cumsum(cnt) / cnt.sum()
        cum[-1] = 1.0
        return {"type": "discrete", "values": uniq.tolist(), "cum": cum.tolist()}
    return {"type": "quantile", "q": np.quantile(values, np.linspace(0, 1, nq)).tolist()}


def _factorize(s: pd.Series) -> tuple[np.ndarray, list]:
    """Frequency-ordered integer codes; NaN is a category of its own (None)."""
    filled = s.fillna(_NA)
    vc = filled.value_counts()
    index = {v: i for i, v in enumerate(vc.index)}
    codes = filled.map(index).to_numpy(dtype=np.int64)
    cats = [None if v == _NA else v for v in vc.index]
    return codes, cats


def _text_spec(s: pd.Series, mask: bool, name: str = "", mode: str = "auto", locale: str = "id_ID") -> dict:
    nn = s.dropna().astype(str)
    n = len(nn)
    unique_ = bool(nn.nunique() >= 0.95 * n)
    if mask and (mode == "name" or (mode == "auto" and NAME_HINT.search(name))) \
            and nn.map(lambda v: any(ch.isalpha() for ch in v)).mean() > 0.5:
        return {"names": {"words": _margin(nn.str.split().map(len).to_numpy(float), 11), "locale": locale},
                "unique": unique_}

    def shape(v: str) -> str:
        if mask:
            return "".join(char_class(c) or c for c in v)
        return "".join("9" if "0" <= c <= "9" else "A" if "A" <= c <= "Z" else "a" if "a" <= c <= "z" else c for c in v)

    shapes = nn.map(shape)
    top = shapes.value_counts().head(20)
    unique = bool(nn.nunique() >= 0.95 * n)
    if top.sum() < 0.5 * n:  # free text: keep only word-count / word-length statistics
        words = nn.str.split()
        wl = np.array([len(w) for ws in words for w in ws] or [4])
        return {"free": {"words": _margin(words.map(len).to_numpy(float), 21),
                         "wlen": _margin(wl.astype(float), 21),
                         "capital": float(nn.str[0].str.isupper().mean())}, "unique": unique}
    patterns = []
    for sh, cnt in top.items():
        rows = nn[shapes == sh]
        fixed: list[Any] = []
        for pos, ch in enumerate(sh):
            if ch not in "9Aa":
                fixed.append(None)  # literal punctuation: the shape itself carries it
                continue
            col = rows.str[pos]
            vc = col.value_counts()
            if (not mask) and cnt >= 20 and vc.iloc[0] / cnt >= 0.95:
                fixed.append(vc.index[0])
            else:
                fixed.append(None)
        patterns.append({"shape": sh, "w": float(cnt), "fixed": fixed})
    return {"patterns": patterns, "unique": unique}


def _force_kind(name: str, s: pd.Series, inferred: dict, ov: dict, date_rx) -> dict:
    """Apply `kind:` / `format:` overrides from the schema on top of the inferred kind."""
    nn = s.dropna()
    want = ov.get("kind")
    if nn.empty or (not want and "format" not in ov):
        return inferred
    want = want or inferred["kind"]
    if want == "categorical":
        if inferred["kind"] == "categorical":
            return inferred
        cast = None
        if nn.str.fullmatch(_NUM_RE).all() and not nn.str.match(r"^-?0\d").any():
            cast = "int" if nn.str.fullmatch(_INT_RE).all() else "float"
        return {"kind": "categorical", "out_cast": cast}
    if want == "text":
        return {"kind": "text"}
    if want == "numeric":
        if inferred["kind"] == "numeric":
            return inferred
        if not nn.str.fullmatch(_NUM_RE).all():
            raise ValueError(f"column {name!r}: kind numeric forced but some values are not numbers")
        is_int = bool(nn.str.fullmatch(_INT_RE).all())
        dec = 0 if is_int else int(min(6, nn.str.extract(r"\.(\d+)$")[0].str.len().max()))
        return {"kind": "numeric", "is_int": is_int, "decimals": dec}
    if want == "date":
        fmt = ov.get("format") or (inferred.get("fmt") if inferred["kind"] == "date" else None) \
            or _detect_date_format(nn, name, date_rx)
        if not fmt:
            raise ValueError(f"column {name!r}: kind date forced but no date format detected; give `format:`")
        if pd.to_datetime(nn.iloc[:5000], format=fmt, errors="coerce").notna().mean() < 0.9:
            raise ValueError(f"column {name!r}: values do not match date format {fmt!r}")
        return {"kind": "date", "fmt": fmt, "has_time": "%H" in fmt}
    return inferred


def _epoch(v, fmt: str) -> float:
    return float((pd.to_datetime(v, format=fmt) - pd.Timestamp("1970-01-01")).total_seconds())


def _virtual_spec(name: str, ov: dict, dflt: dict, seed: int) -> dict:
    """A column defined entirely by the schema (no sample needed)."""
    rng = np.random.default_rng(zlib.crc32(name.encode("utf-8")) ^ (seed & 0xFFFFFFFF))
    base = {"name": name, "null_rate": float(ov.get("null_rate", 0.0)), "mask": False, "virtual": True}
    if "null_rate" in ov:
        base["null_override"] = base["null_rate"]
    dec = ov.get("decimals")
    if "values" in ov:
        vals = ov["values"]
        items = list(vals.items()) if isinstance(vals, dict) else [(v, 1.0) for v in vals]
        if not items or any(float(w) < 0 for _, w in items) or sum(float(w) for _, w in items) <= 0:
            raise ValueError(f"column {name!r}: values need at least one positive weight")
        keys = [k for k, _ in items]
        non_null = [k for k in keys if k is not None]
        cast = None
        if non_null and all(isinstance(k, int) and not isinstance(k, bool) for k in non_null):
            cast = "int"
        elif non_null and all(isinstance(k, (int, float)) and not isinstance(k, bool) for k in non_null):
            cast = "float"
        return {**base, "kind": "categorical", "categories": [None if k is None else str(k) for k in keys],
                "freq": [float(w) for _, w in items], "out_cast": cast, "is_root": True}
    if "formula" in ov:
        parse_formula(ov["formula"])
        is_int = bool(ov.get("int", False))
        spec = {**base, "kind": "numeric", "formula": str(ov["formula"]), "is_int": is_int,
                "decimals": int(dec if dec is not None else (0 if is_int else 2))}
        if ov.get("round_to"):
            spec["round_to"] = int(ov["round_to"])
        return spec
    if "pattern" in ov:
        check_pattern(ov["pattern"])
        return {**base, "kind": "text", "template": str(ov["pattern"]), "unique": bool(ov.get("unique", False))}
    kind = ov.get("kind") or ("date" if "format" in ov else "numeric")
    if kind == "date":
        fmt = ov.get("format", "%Y-%m-%d")
        if "range" not in ov:
            raise ValueError(f"column {name!r}: date needs range: [first, last]")
        lo, hi = (_epoch(v, fmt) for v in ov["range"])
        if hi < lo:
            raise ValueError(f"column {name!r}: range is reversed")
        q = np.linspace(lo, hi, 201)
        return {**base, "kind": "date", "fmt": fmt, "has_time": "%H" in fmt, "has_margin": True,
                "margin": {"type": "quantile", "q": q.tolist()}}
    if kind != "numeric":
        raise ValueError(f"column {name!r}: needs one of values / formula / pattern / (numeric|date) distribution")
    dist = ov.get("dist", "uniform")
    rg = [float(v) for v in ov["range"]] if "range" in ov else None
    qs = np.linspace(0, 1, 201)
    if dist == "uniform":
        if not rg:
            raise ValueError(f"column {name!r}: uniform needs range: [low, high]")
        q = rg[0] + (rg[1] - rg[0]) * qs
    else:
        if "mean" not in ov or "std" not in ov:
            raise ValueError(f"column {name!r}: {dist} needs mean and std")
        mean, std = float(ov["mean"]), float(ov["std"])
        if dist == "normal":
            draw = rng.normal(mean, std, 200_000)
        else:
            if mean <= 0:
                raise ValueError(f"column {name!r}: lognormal needs mean > 0")
            sig2 = np.log(1 + (std / mean) ** 2)
            draw = rng.lognormal(np.log(mean) - sig2 / 2, np.sqrt(sig2), 200_000)
        q = np.quantile(draw, qs)
    if rg:
        q = np.clip(q, rg[0], rg[1])
    is_int = bool(ov.get("int", False))
    spec = {**base, "kind": "numeric", "is_int": is_int, "decimals": int(dec if dec is not None else (0 if is_int else 2)),
            "has_margin": True, "margin": {"type": "quantile", "q": q.tolist()}}
    if ov.get("round_to"):
        spec["round_to"] = int(ov["round_to"])
    return spec


# --------------------------------------------------------------------------- dependencies

def _find_parent(child: str, candidates: list[str], nu: dict[str, int], pos: dict[str, int],
                 codes: dict[str, np.ndarray], n: int) -> tuple[str, np.ndarray] | None:
    """Smallest categorical column that functionally determines `child`."""
    key = lambda c: (nu[c], -pos[c])
    ck = codes[child]
    for p in sorted(candidates, key=key):
        if p == child or key(p) <= key(child):
            continue  # strict order => no cycles; equal-cardinality pairs resolve by column order
        cp = codes[p]
        d = pd.DataFrame({"p": cp, "c": ck})
        per = d.groupby("p")["c"].nunique()
        size = np.bincount(cp, minlength=int(cp.max()) + 1)
        det = per.reindex(range(len(size))).fillna(0).to_numpy() <= 1
        if size[det].sum() / n < 0.995 or size[size >= 2].sum() / n < 0.5:
            continue
        return p, _modal_map(cp, ck)
    return None


def _modal_map(cp: np.ndarray, ck: np.ndarray) -> np.ndarray:
    """For every parent code the most frequent child code."""
    d = pd.DataFrame({"p": cp, "c": ck})
    top = (d.groupby(["p", "c"]).size().reset_index(name="n")
            .sort_values("n", ascending=False).drop_duplicates("p").sort_values("p"))
    mapping = np.zeros(int(cp.max()) + 1, dtype=np.int64)
    mapping[top["p"].to_numpy()] = top["c"].to_numpy()
    return mapping


def _pick_driver(x: np.ndarray, cats: dict[str, tuple[np.ndarray, int]], min_group: int) -> str | None:
    ok = ~np.isnan(x)
    n = int(ok.sum())
    if n < 2 * min_group:
        return None
    xm = x[ok]
    mean = xm.mean()
    sst = float(((xm - mean) ** 2).sum())
    if sst == 0:
        return None
    best, best_key = None, (0.05, 0)
    for name, (codes, k) in cats.items():
        cm = codes[ok]
        cnt = np.bincount(cm, minlength=k)
        g = cnt > 0
        ng = int(g.sum())
        if ng < 2 or n / ng < min_group or n - ng <= 0:
            continue
        means = np.bincount(cm, weights=xm, minlength=k)[g] / cnt[g]
        ssb = float((cnt[g] * (means - mean) ** 2).sum())
        adj = 1 - (1 - ssb / sst) * (n - 1) / (n - ng)
        if (adj, -ng) > best_key:
            best, best_key = name, (adj, -ng)
    return best


def _nearest_corr(r: np.ndarray) -> np.ndarray:
    r = np.nan_to_num((r + r.T) / 2)
    np.fill_diagonal(r, 1.0)
    w, v = np.linalg.eigh(r)
    r = (v * np.clip(w, 1e-6, None)) @ v.T
    d = np.sqrt(np.diag(r))
    return r / np.outer(d, d)


# --------------------------------------------------------------------------- main entry

def profile_dataframe(df: pd.DataFrame, options: ProfileOptions | dict | None = None) -> dict:
    opts = options if isinstance(options, ProfileOptions) else ProfileOptions.from_dict(options)
    source_rows = len(df)
    df = df.copy()
    for col in df.columns:  # typed frames (ints, Timestamps) -> the same text form read_sample produces
        s = df[col]
        if s.dtype != object or s.dropna().map(type).ne(str).any():
            df[col] = s.astype(object).map(_cell)
    if opts.max_rows and len(df) > opts.max_rows:
        df = df.sample(opts.max_rows, random_state=opts.seed)
    df = df.reset_index(drop=True)
    n = len(df)
    rng = np.random.default_rng(opts.seed)

    schema = normalize_schema(opts.schema)
    dflt, sc = schema["defaults"], schema["columns"]
    _rx = lambda key, default: re.compile("|".join(dflt[key]), re.I) if dflt.get(key) else default
    mask_rx, id_rx, date_rx = _rx("mask_hints", _MASK_HINT), _rx("id_hints", _ID_HINT), _rx("date_hints", _DATE_HINT)
    auto_mask = bool(dflt.get("auto_mask", True)) and opts.auto_mask
    locale = dflt.get("locale", "id_ID")
    salt = os.urandom(8).hex()  # per-run: hash masks cannot be re-derived from the profile
    virtual = {c: ov for c, ov in sc.items() if is_virtual(ov)}
    unknown = [c for c in sc if c not in df.columns and c not in virtual]
    if unknown:
        raise ValueError(f"schema mentions columns that are not in the sample and not fully defined "
                         f"(need values / formula / pattern / dist): {unknown}")
    all_names = list(df.columns) + [c for c in virtual if c not in df.columns]
    df = df.drop(columns=[c for c in virtual if c in df.columns])
    names = list(df.columns)
    pos = {c: i for i, c in enumerate(names)}

    specs: dict[str, dict] = {}
    for c in names:
        ov = sc.get(c, {})
        spec = {"name": c, **_force_kind(c, df[c], _infer_kind(c, df[c], opts, id_rx, date_rx), ov, date_rx)}
        spec["null_rate"] = float(df[c].isna().mean())
        m = ov.get("mask")
        if m is None:
            hint = bool(mask_rx.search(c)) and auto_mask
            spec["mask"] = (hint or c in opts.mask) and c not in opts.unmask
            spec["mask_mode"] = "auto"
        else:
            spec["mask"] = m != "none"
            spec["mask_mode"] = m if m in ("shape", "name", "hash") else "auto"
        if spec["mask"] and spec["kind"] == "numeric":
            # a margin would store real numbers (msisdn, account no ...): pseudonymise them like ids instead
            nn = df[c].dropna()
            if nn.nunique() <= min(opts.max_categories, opts.cat_ratio * len(nn)):
                cast = "int" if spec["is_int"] else "float"
                spec.update(kind="categorical", out_cast=cast)
            else:
                spec["kind"] = "text"
        elif spec["mask"] and spec["kind"] == "date":
            df[c] = shifted_dates(df[c], spec["fmt"], rng)  # before anything is learned from the column
        specs[c] = spec

    # integer codes for every column that can act as a dependency parent/child
    codes: dict[str, np.ndarray] = {}
    cats: dict[str, list] = {}
    nu: dict[str, int] = {}
    for c, spec in specs.items():
        if spec["kind"] == "empty":
            continue
        nn_u = int(df[c].nunique())
        if spec["kind"] == "categorical" or nn_u <= opts.cat_ratio * n:
            codes[c], cats[c] = _factorize(df[c])
            nu[c] = len(cats[c])
    cat_names = [c for c in names if specs[c]["kind"] == "categorical"]
    constant = {c for c in codes if nu[c] < 2}

    # functional dependencies: child <- smallest categorical parent that determines it
    parent: dict[str, tuple[str, np.ndarray]] = {}
    if opts.dependencies and n >= 20:
        parents = [c for c in cat_names if c not in constant]
        for c in codes:
            if c in constant:
                continue
            want = sc.get(c, {}).get("parent")
            if want in ("none", False):
                continue
            if want:
                if want not in codes or want == c or want not in cat_names:
                    raise ValueError(f"column {c!r}: parent {want!r} must be another categorical column of the sample")
                parent[c] = (want, _modal_map(codes[want], codes[c]))
                continue
            found = _find_parent(c, parents, nu, pos, codes, n)
            if found:
                parent[c] = found
        for c in parent:  # forced parents may close a loop
            seen, cur = {c}, c
            while cur in parent:
                cur = parent[cur][0]
                if cur in seen:
                    raise ValueError(f"column {c!r}: parent chain forms a cycle through {cur!r}")
                seen.add(cur)

    # derived dates: coarser date column that is just a re-formatting of a finer one
    derived: dict[str, str] = {}
    date_cols = [c for c in names if specs[c]["kind"] == "date" and c not in parent]
    parsed = {c: pd.to_datetime(df[c], format=specs[c]["fmt"], errors="coerce") for c in date_cols}
    if opts.dependencies:
        for c in date_cols:
            for p in sorted(date_cols, key=lambda x: -parsed[x].nunique()):
                if p == c or p in derived or parsed[p].nunique() <= parsed[c].nunique():
                    continue
                both = df[c].notna() & parsed[p].notna()
                if both.sum() and (parsed[p][both].dt.strftime(specs[c]["fmt"]) == df[c][both]).mean() >= 0.99:
                    derived[c] = p
                    break

    # masking: pseudonymise categories / mapped child values before storing anything
    def fake(values: list[str], col: str) -> list[str]:
        return pseudonyms(values, col, rng, specs[col]["mask_mode"], locale, salt)

    for c in cat_names:
        spec = specs[c]
        cs = cats[c]
        real = [v for v in cs if v is not None]
        if spec["mask"]:
            tokens = iter(fake(real, c))
            cs = [None if v is None else next(tokens) for v in cs]
        spec["categories"] = cs
        spec["freq"] = np.bincount(codes[c], minlength=len(cs)).tolist()
        if spec.get("out_cast") and spec["mask"] and not all(
                v is None or re.fullmatch(_NUM_RE, v) for v in cs):
            spec["out_cast"] = None  # name / hash tokens are not numbers

    for c, (p, mapping) in parent.items():
        spec = specs[c]
        if spec["kind"] == "categorical":
            spec["fd"] = {"parent": p, "map": mapping.tolist()}
        else:
            vals = [cats[c][i] for i in mapping]
            if spec["mask"] and spec["kind"] != "date":  # dates are already shifted
                real = sorted({v for v in vals if v is not None})
                table = dict(zip(real, fake(real, c)))
                vals = [table.get(v) for v in vals]
            spec["fd"] = {"parent": p, "map": vals}

    # numeric / date columns: margin, driver, null structure, copula inputs
    drivable = {c: (codes[c], nu[c]) for c in cat_names if 2 <= nu[c] <= 500}
    uniforms: dict[str, np.ndarray] = {}
    for c in names:
        spec = specs[c]
        if spec["kind"] not in ("numeric", "date") or c in parent or c in derived:
            continue
        if spec["kind"] == "numeric":
            x = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
        else:
            x = ((parsed[c] - pd.Timestamp("1970-01-01")).dt.total_seconds()).to_numpy(float)
        ok = ~np.isnan(x)
        if not ok.any():
            spec["kind"] = "empty"
            continue
        spec["margin"] = _margin(x[ok], 201)
        if spec["kind"] == "numeric" and spec.get("is_int"):
            step = 1  # prices etc. are often all multiples of 1000: keep that
            while step < 10 ** 6 and not (x[ok] % (step * 10)).any():
                step *= 10
            spec["round_to"] = step
        drv = _pick_driver(x, drivable, opts.min_group) if opts.dependencies else None
        eff = np.full(n, -1, dtype=np.int64)
        if drv:
            spec["driver"] = drv
            dc, k = drivable[drv]
            cnt_ok = np.bincount(dc[ok], minlength=k)
            cnt_all = np.bincount(dc, minlength=k)
            groups = [g for g in np.argsort(-cnt_ok)[:200] if cnt_ok[g] >= opts.min_group]
            spec["group_margins"] = {str(int(g)): _margin(x[ok & (dc == g)], 41) for g in groups}
            spec["null_by_group"] = {str(int(g)): float(1 - cnt_ok[g] / cnt_all[g]) for g in groups}
            for g in groups:
                eff[dc == g] = g
        s = pd.Series(x)
        grp = s.groupby(eff)
        uniforms[c] = (grp.rank(method="average") / (grp.transform("count") + 1)).to_numpy()
        spec["has_margin"] = True

    copula = None
    if opts.dependencies and len(uniforms) >= 2:
        u = pd.DataFrame(uniforms)
        rho = u.corr().to_numpy()
        corr = _nearest_corr(2 * np.sin(np.pi * rho / 6))
        copula = {"cols": list(u.columns), "corr": corr.tolist()}

    for c, p in derived.items():
        specs[c]["derived_from"] = p

    for c in names:
        spec = specs[c]
        if spec["kind"] == "text" and c not in parent:
            spec.update(_text_spec(df[c], spec["mask"], c, spec["mask_mode"], locale))

    # categorical roots (no parent): sampled jointly when the combination table is small
    roots = [c for c in cat_names if c not in parent]
    for c in cat_names:
        specs[c]["is_root"] = c in roots
    root_combos = None
    if len(roots) >= 2:
        keys = np.stack([codes[c] for c in roots], axis=1)
        uniq, cnt = np.unique(keys, axis=0, return_counts=True)
        if len(uniq) <= opts.cat_ratio * n and len(uniq) <= 200_000:
            keep = cnt >= opts.min_count
            if keep.any():  # nothing frequent enough: store no combinations, sample columns independently
                root_combos = {"cols": roots, "codes": uniq[keep].tolist(), "weights": cnt[keep].tolist()}
    pending = sorted(cat_names, key=lambda c: (-nu[c], pos[c]))
    cat_order: list[str] = []
    while pending:  # parents before children, also for forced (non-cardinality-ordered) parents
        ready = [c for c in pending if c not in parent or parent[c][0] in cat_order]
        if not ready:
            raise ValueError("dependency cycle between categorical columns")
        cat_order += ready
        pending = [c for c in pending if c not in ready]

    # per-column overrides that apply to learned columns
    for c in names:
        ov, spec = sc.get(c, {}), specs[c]
        if "range" in ov:
            if spec["kind"] == "numeric":
                spec["clip"] = [float(v) for v in ov["range"]]
            elif spec["kind"] == "date":
                spec["clip"] = [_epoch(v, spec["fmt"]) for v in ov["range"]]
            else:
                raise ValueError(f"column {c!r}: range needs a numeric or date column (it is {spec['kind']})")
        if "round_to" in ov:
            if spec["kind"] != "numeric":
                raise ValueError(f"column {c!r}: round_to needs a numeric column (it is {spec['kind']})")
            spec["round_to"] = int(ov["round_to"])
        if "null_rate" in ov:
            spec["null_rate"] = spec["null_override"] = float(ov["null_rate"])
        if "unique" in ov:
            spec["unique"] = bool(ov["unique"])

    specs_all = dict(specs)
    for c, ov in virtual.items():
        specs_all[c] = _virtual_spec(c, ov, dflt, opts.seed)
        if specs_all[c]["kind"] == "categorical":
            cat_order.append(c)
    _check_references(specs_all, all_names)
    check_rules(schema["rules"], specs_all)

    return {
        "version": PROFILE_VERSION,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "source_rows": source_rows,
        "profiled_rows": n,
        "default_rows": schema["rows"] or n,
        "options": asdict(opts),
        "columns": [specs_all[c] for c in all_names],
        "cat_order": cat_order,
        "root_combos": root_combos,
        "copula": copula,
        "rules": schema["rules"],
    }


def _check_references(specs: dict[str, dict], order: list[str]) -> None:
    for name, spec in specs.items():
        if "formula" in spec:
            for r in formula_refs(spec["formula"]):
                if r not in specs or r == name:
                    raise ValueError(f"column {name!r}: formula uses unknown column {r!r}")
        if "template" in spec:
            for r in check_pattern(spec["template"]):
                if r not in specs or r == name:
                    raise ValueError(f"column {name!r}: pattern uses unknown column {r!r}")


def profile_from_schema(schema: dict, seed: int = 0) -> dict:
    """Profile with no sample at all: every column is defined in the schema."""
    schema = normalize_schema(schema)
    if not schema["columns"]:
        raise ValueError("schema has no columns")
    specs = {c: _virtual_spec(c, ov, schema["defaults"], seed) for c, ov in schema["columns"].items()}
    _check_references(specs, list(specs))
    check_rules(schema["rules"], specs)
    rows = schema["rows"] or 1000
    opts = ProfileOptions(seed=seed, schema=schema)
    return {
        "version": PROFILE_VERSION, "created": dt.datetime.now().isoformat(timespec="seconds"),
        "source_rows": 0, "profiled_rows": rows, "default_rows": rows, "options": asdict(opts),
        "columns": list(specs.values()),
        "cat_order": [c for c, s in specs.items() if s["kind"] == "categorical"],
        "root_combos": None, "copula": None, "rules": schema["rules"],
    }


# --------------------------------------------------------------------------- io + summary

def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def dumps_profile(profile: dict, indent: int | None = None) -> str:
    return json.dumps(profile, default=_np_default, indent=indent, ensure_ascii=False)


def save_profile(profile: dict, path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(dumps_profile(profile))


def load_profile(path_or_text) -> dict:
    text = path_or_text
    if not (isinstance(path_or_text, (str, bytes)) and str(path_or_text).lstrip()[:1] == "{"):
        with open(path_or_text, "r", encoding="utf-8") as fh:
            text = fh.read()
    return parse_profile(text)


def parse_profile(text: str | bytes) -> dict:
    """Profile from JSON text only; never touches the filesystem (use for untrusted input)."""
    profile = json.loads(text)
    if not isinstance(profile, dict) or profile.get("version") != PROFILE_VERSION or "columns" not in profile:
        raise ValueError("not a kembaran profile (wrong or missing version)")
    return profile


def summarize(profile: dict) -> list[dict]:
    """One row per column for humans / the web UI."""
    out = []
    drivers = {c["name"]: c.get("driver") for c in profile["columns"]}
    for c in profile["columns"]:
        if "formula" in c:
            role = f"formula: {c['formula']}"
        elif "template" in c:
            role = f"pattern: {c['template']}"
        elif c.get("virtual") and c["kind"] == "categorical":
            role = "values from schema"
        elif c.get("virtual"):
            role = "distribution from schema"
        elif "fd" in c:
            role = f"derived from {c['fd']['parent']}"
        elif "derived_from" in c:
            role = f"re-formatted {c['derived_from']}"
        elif c["kind"] == "categorical":
            role = "root (sampled jointly)" if c.get("is_root") and profile.get("root_combos") else "root"
        elif c["kind"] in ("numeric", "date"):
            role = "distribution" + (f" by {drivers[c['name']]}" if drivers.get(c["name"]) else "")
            if profile.get("copula") and c["name"] in profile["copula"]["cols"]:
                role += " + correlated"
        elif c["kind"] == "text":
            role = "fake names" if "names" in c else "free text" if "free" in c else "pattern" + (" (unique)" if c.get("unique") else "")
        else:
            role = "always empty"
        n_vals = len(c["categories"]) if "categories" in c else None
        out.append({"name": c["name"], "kind": c["kind"], "role": role, "mask": bool(c["mask"]),
                    "null_rate": round(c["null_rate"], 4), "distinct": n_vals})
    return out
