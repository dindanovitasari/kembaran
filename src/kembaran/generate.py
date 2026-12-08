"""Draw synthetic rows from a profile made by profile.profile_dataframe().

Order of work (mirrors how the profile was learned):
  1. categorical roots   joint combination table, else independent frequencies
  2. categorical derived parent -> child lookups, parents first
  3. other derived cols  numeric / date / text values looked up from a parent
  4. numeric + date      gaussian copula -> per-driver-group inverse CDFs
  5. text                character-class patterns (ids, reference numbers ...)
  6. derived dates       re-formatted from their finer parent date
  7. nulls               per-column (per-driver-group) null rates
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .masking import POOLS
from .rules import apply_rules
from .schema import TOKEN, eval_formula, formula_refs


def _phi(z: np.ndarray) -> np.ndarray:
    """Standard normal CDF (Abramowitz-Stegun erf, |err| < 1.5e-7) - avoids a scipy dependency."""
    x = z / np.sqrt(2.0)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return 0.5 * (1.0 + np.sign(x) * y)


def _inverse(margin: dict, u: np.ndarray) -> np.ndarray:
    if margin["type"] == "discrete":
        vals = np.asarray(margin["values"], dtype=float)
        idx = np.searchsorted(np.asarray(margin["cum"]), u, side="left")
        return vals[np.minimum(idx, len(vals) - 1)]
    q = np.asarray(margin["q"], dtype=float)
    return np.interp(u, np.linspace(0.0, 1.0, len(q)), q)


def _group_index(codes: np.ndarray) -> dict[int, np.ndarray]:
    return {int(k): v for k, v in pd.Series(np.arange(len(codes))).groupby(codes).indices.items()}


def _draw_text(spec: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    out = np.empty(n, dtype=object)
    if "names" in spec:
        FIRST, LAST = POOLS.get(spec["names"].get("locale", "id_ID"), POOLS["id_ID"])
        wc = np.clip(np.rint(_inverse(spec["names"]["words"], rng.random(n))), 1, 4).astype(int)
        first, last = rng.integers(0, len(FIRST), n), rng.integers(0, len(LAST), n)
        mid = rng.integers(0, len(FIRST), n)
        for i in range(n):
            parts = [FIRST[first[i]]] + ([FIRST[mid[i]]] if wc[i] > 2 else []) + ([LAST[last[i]]] if wc[i] > 1 else [])
            out[i] = " ".join(parts)
        return out
    if "free" in spec:
        f = spec["free"]
        wc = np.maximum(1, np.rint(_inverse(f["words"], rng.random(n)))).astype(int)
        letters = np.array(list("abcdefghijklmnopqrstuvwxyz"))
        for i in range(n):
            lens = np.maximum(1, np.rint(_inverse(f["wlen"], rng.random(wc[i])))).astype(int)
            words = ["".join(rng.choice(letters, size=l)) for l in lens]
            if rng.random() < f["capital"]:
                words[0] = words[0].capitalize()
            out[i] = " ".join(words)
        return out
    pats = spec["patterns"]
    w = np.array([p["w"] for p in pats], dtype=float)
    pick = rng.choice(len(pats), size=n, p=w / w.sum())
    for k, p in enumerate(pats):
        rows = np.flatnonzero(pick == k)
        if not len(rows):
            continue
        sh = p["shape"]
        buf = np.empty((len(rows), len(sh)), dtype=np.uint32)
        for j, ch in enumerate(sh):
            fixed = p["fixed"][j]
            if fixed is not None:
                buf[:, j] = ord(fixed)
            elif ch == "9":
                buf[:, j] = rng.integers(48, 58, len(rows))
            elif ch == "A":
                buf[:, j] = rng.integers(65, 91, len(rows))
            elif ch == "a":
                buf[:, j] = rng.integers(97, 123, len(rows))
            else:
                buf[:, j] = ord(ch)
        out[rows] = np.ascontiguousarray(buf).view(f"U{len(sh)}").ravel().astype(object)
    return out


def _make_unique(vals: np.ndarray, spec: dict, rng: np.random.Generator) -> np.ndarray:
    for _ in range(8):
        dup = pd.Series(vals).duplicated().to_numpy()
        if not dup.any():
            return vals
        vals[dup] = _draw_text(spec, int(dup.sum()), rng)
    dup = pd.Series(vals).duplicated().to_numpy()  # pattern space too small: disambiguate
    vals[dup] = [f"{v}-{i}" for i, v in zip(np.flatnonzero(dup), vals[dup])]
    return vals


def generate(profile: dict, n_rows: int | None = None, seed: int | None = None) -> pd.DataFrame:
    n = int(n_rows if n_rows is not None else profile.get("default_rows") or profile["profiled_rows"])
    rng = np.random.default_rng(seed)
    cols = {c["name"]: c for c in profile["columns"]}
    names = [c["name"] for c in profile["columns"]]
    codes: dict[str, np.ndarray] = {}
    values: dict[str, np.ndarray] = {}   # final object arrays (strings / None) or float arrays pre-format

    # 1. categorical roots
    combos = profile.get("root_combos")
    if combos:
        w = np.asarray(combos["weights"], dtype=float)
        pick = rng.choice(len(w), size=n, p=w / w.sum())
        table = np.asarray(combos["codes"], dtype=np.int64)
        for j, c in enumerate(combos["cols"]):
            codes[c] = table[pick, j]
    for name in profile["cat_order"]:
        spec = cols[name]
        if name in codes:
            continue
        if "fd" in spec:
            continue
        f = np.asarray(spec["freq"], dtype=float)
        codes[name] = rng.choice(len(f), size=n, p=f / f.sum())

    # 2. categorical children, parents first (cat_order is sorted parent-before-child)
    for name in profile["cat_order"]:
        spec = cols[name]
        if "fd" in spec:
            codes[name] = np.asarray(spec["fd"]["map"], dtype=np.int64)[codes[spec["fd"]["parent"]]]
    for name in profile["cat_order"]:
        cats = np.empty(len(cols[name]["categories"]), dtype=object)
        cats[:] = cols[name]["categories"]
        values[name] = cats[codes[name]]

    # 3. non-categorical children
    for name in names:
        spec = cols[name]
        if "fd" in spec and spec["kind"] != "categorical":
            m = np.empty(len(spec["fd"]["map"]), dtype=object)
            m[:] = spec["fd"]["map"]
            values[name] = m[codes[spec["fd"]["parent"]]]

    # 4. numeric + date through the copula
    cop = profile.get("copula")
    u_all: dict[str, np.ndarray] = {}
    if cop:
        corr = np.asarray(cop["corr"], dtype=float)
        z = rng.standard_normal((n, len(corr))) @ np.linalg.cholesky(corr).T
        u = _phi(z)
        u_all = {c: u[:, i] for i, c in enumerate(cop["cols"])}
    index_cache: dict[str, dict[int, np.ndarray]] = {}
    for name in names:
        spec = cols[name]
        if not spec.get("has_margin"):
            continue
        u = u_all.get(name)
        if u is None:
            u = rng.random(n)
        x = _inverse(spec["margin"], u)
        override = "null_override" in spec  # applied once at the end instead
        null_rate = np.full(n, 0.0 if override else spec["null_rate"])
        drv = spec.get("driver")
        if drv:
            if drv not in index_cache:
                index_cache[drv] = _group_index(codes[drv])
            idx = index_cache[drv]
            for g, m in spec["group_margins"].items():
                rows = idx.get(int(g))
                if rows is not None:
                    x[rows] = _inverse(m, u[rows])
                    if not override:
                        null_rate[rows] = spec["null_by_group"][g]
        if "clip" in spec:
            x = np.clip(x, spec["clip"][0], spec["clip"][1])
        if spec.get("round_to", 1) > 1:
            x = np.round(x / spec["round_to"]) * spec["round_to"]
        x[rng.random(n) < null_rate] = np.nan
        if spec["kind"] == "date":
            if not spec["has_time"]:
                x = np.round(x / 86400.0) * 86400.0
            dtv = pd.to_datetime(pd.Series(x), unit="s")
            s = dtv.dt.strftime(spec["fmt"]).astype(object)
            values[name] = s.where(dtv.notna(), None).to_numpy(dtype=object)
        else:
            values[name] = x

    # 5. text
    for name in names:
        spec = cols[name]
        if spec["kind"] == "text" and "fd" not in spec and "template" not in spec:
            v = _draw_text(spec, n, rng)
            if spec.get("unique"):
                v = _make_unique(v, spec, rng)
            v[rng.random(n) < (0.0 if "null_override" in spec else spec["null_rate"])] = None
            values[name] = v

    # 6. derived dates
    for name in names:
        spec = cols[name]
        src = spec.get("derived_from")
        if src:
            ps = cols[src]
            parsed = pd.to_datetime(pd.Series(values[src]), format=ps["fmt"], errors="coerce")
            s = parsed.dt.strftime(spec["fmt"]).astype(object)
            values[name] = s.where(parsed.notna(), None).to_numpy(dtype=object)

    # 7. assemble in source column order with source-like dtypes
    out = {}
    for name in names:
        spec = cols[name]
        v = values.get(name)
        if v is None:
            out[name] = pd.Series([None] * n, dtype=object)
            continue
        s = pd.Series(v)
        if spec["kind"] == "numeric":
            s = pd.to_numeric(s, errors="coerce")
            s = s.round().astype("Int64") if spec.get("is_int") else s.round(spec.get("decimals", 0))
        elif spec["kind"] == "categorical" and spec.get("out_cast"):
            s = pd.to_numeric(s, errors="coerce")
            s = s.round().astype("Int64") if spec["out_cast"] == "int" else s
        out[name] = s
    res = pd.DataFrame(out)

    def apply_null_override(virtual: bool) -> None:
        for name in names:
            rate = cols[name].get("null_override")
            if rate and bool(cols[name].get("virtual")) == virtual:
                res[name] = res[name].mask(rng.random(n) < rate)

    apply_null_override(virtual=False)  # sampled columns first, so formulas / patterns see their nulls
    _formulas(res, cols, names)
    _templates(res, cols, names, rng)
    apply_rules(res, cols, profile.get("rules") or [])
    apply_null_override(virtual=True)
    return res


def _formulas(res: pd.DataFrame, cols: dict, names: list[str]) -> None:
    pending = [c for c in names if "formula" in cols[c]]
    while pending:
        ready = [c for c in pending if not (formula_refs(cols[c]["formula"]) & set(pending))]
        if not ready:
            raise ValueError(f"formulas refer to each other in a loop: {pending}")
        for c in ready:
            spec = cols[c]
            env = {r: pd.to_numeric(res[r], errors="coerce").to_numpy(float) for r in formula_refs(spec["formula"])}
            x = np.broadcast_to(eval_formula(spec["formula"], env), (len(res),)).astype(float)
            if spec.get("round_to", 1) > 1:
                x = np.round(x / spec["round_to"]) * spec["round_to"]
            x[~np.isfinite(x)] = np.nan
            s = pd.Series(x)
            res[c] = s.round().astype("Int64") if spec.get("is_int") else s.round(spec.get("decimals", 2))
        pending = [c for c in pending if c not in ready]


def _templates(res: pd.DataFrame, cols: dict, names: list[str], rng: np.random.Generator) -> None:
    n = len(res)
    for c in names:
        tpl = cols[c].get("template")
        if tpl is None:
            continue
        s, pos = pd.Series([""] * n, dtype=object), 0
        for m in TOKEN.finditer(tpl):
            s = s + tpl[pos:m.start()]
            kind, arg = m.groups()
            if kind == "seq":
                part = pd.Series(np.arange(1, n + 1)).astype(str)
                part = part.str.zfill(int(arg)) if arg else part
            elif kind in ("digits", "alpha"):
                w = int(arg)
                lo, hi = (48, 58) if kind == "digits" else (65, 91)
                buf = rng.integers(lo, hi, (n, w)).astype(np.uint32)
                part = pd.Series(np.ascontiguousarray(buf).view(f"U{w}").ravel().astype(object))
            else:
                part = res[arg].astype("string").fillna("").astype(object)
            s = s + part
            pos = m.end()
        res[c] = s + tpl[pos:]
        if cols[c].get("unique") and not res[c].is_unique:
            res[c] = res[c].where(~res[c].duplicated(), res[c] + "-" + pd.Series(np.arange(n)).astype(str))
