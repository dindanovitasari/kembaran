"""Fidelity + privacy report: how close is synthetic data to the real sample?

Fidelity  per-column distance (0 = identical, 1 = disjoint), pairwise
          correlation gap, null-rate gap, broken dependencies.
Privacy   real rows reproduced verbatim, and real values of masked columns
          that appear in the synthetic output.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .rules import violations
from .schema import formula_refs


def _ks(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.sort(a[~np.isnan(a)]), np.sort(b[~np.isnan(b)])
    if not len(a) or not len(b):
        return 1.0 if len(a) != len(b) else 0.0
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a)
                               - np.searchsorted(b, grid, side="right") / len(b))))


def _tvd(a: pd.Series, b: pd.Series, rank_only: bool = False) -> float:
    pa = a.fillna("<NA>").value_counts(normalize=True)
    pb = b.fillna("<NA>").value_counts(normalize=True)
    if rank_only:  # masked column: values differ by design, compare the frequency shape instead
        x, y = np.sort(pa.to_numpy())[::-1], np.sort(pb.to_numpy())[::-1]
        m = max(len(x), len(y))
        x, y = np.pad(x, (0, m - len(x))), np.pad(y, (0, m - len(y)))
        return float(0.5 * np.abs(x - y).sum())
    both = pa.index.union(pb.index)
    return float(0.5 * np.abs(pa.reindex(both, fill_value=0) - pb.reindex(both, fill_value=0)).sum())


def _numeric(s: pd.Series, spec: dict) -> np.ndarray:
    if spec["kind"] == "date":
        p = pd.to_datetime(s.astype(object), format=spec["fmt"], errors="coerce")
        return ((p - pd.Timestamp("1970-01-01")).dt.total_seconds()).to_numpy(float)
    return pd.to_numeric(s, errors="coerce").to_numpy(float)


def evaluate(real: pd.DataFrame, synth: pd.DataFrame, profile: dict) -> dict:
    synth_txt = synth.astype(object).where(synth.notna(), None)
    synth_txt = synth_txt.apply(lambda s: s.map(lambda v: None if v is None else str(v)))
    cols, num_cols = [], []
    for spec in profile["columns"]:
        c = spec["name"]
        if c not in real or c not in synth_txt or spec["kind"] == "empty":
            continue
        row = {"column": c, "kind": spec["kind"], "masked": bool(spec["mask"]),
               "null_gap": round(abs(real[c].isna().mean() - synth_txt[c].isna().mean()), 4)}
        if spec["kind"] == "categorical":
            row["metric"], row["distance"] = "tvd", _tvd(real[c], synth_txt[c], rank_only=spec["mask"])
        elif spec["kind"] in ("numeric", "date"):
            a, b = _numeric(real[c], spec), _numeric(synth_txt[c], spec)
            row["metric"], row["distance"] = "ks", _ks(a, b)
            num_cols.append((c, a, b))
        elif spec["kind"] == "text":
            la, lb = real[c].dropna().str.len(), synth_txt[c].dropna().str.len()
            row["metric"] = "length"
            row["distance"] = float(abs(la.mean() - lb.mean()) / max(la.mean(), 1e-9)) if len(la) and len(lb) else 0.0
        row["distance"] = round(row["distance"], 4)
        cols.append(row)

    corr_gap = None
    if len(num_cols) >= 2:
        r = pd.DataFrame({c: a for c, a, _ in num_cols}).corr(method="spearman").to_numpy()
        s = pd.DataFrame({c: b for c, _, b in num_cols}).corr(method="spearman").to_numpy()
        gap = np.abs(np.nan_to_num(r) - np.nan_to_num(s))
        corr_gap = round(float(gap[np.triu_indices_from(gap, 1)].mean()), 4)

    broken = []
    for spec in profile["columns"]:
        fd = spec.get("fd")
        if fd and spec["name"] in synth_txt and fd["parent"] in synth_txt:
            d = synth_txt[[fd["parent"], spec["name"]]].fillna("<NA>")
            bad = float((d.groupby(fd["parent"])[spec["name"]].nunique() > 1).mean())
            if bad > 0:
                broken.append({"child": spec["name"], "parent": fd["parent"], "violating_parent_share": round(bad, 4)})

    shared = [c for c in real.columns if c in synth_txt.columns]
    real_h = set(pd.util.hash_pandas_object(real[shared].astype("string").fillna("<NA>"), index=False))
    synth_h = pd.util.hash_pandas_object(synth_txt[shared].astype("string").fillna("<NA>"), index=False)
    copied = int(synth_h.isin(real_h).sum())
    leaks = []
    for spec in profile["columns"]:
        c = spec["name"]
        if spec["mask"] and c in shared:
            rv = set(real[c].dropna().astype(str))
            hit = int(synth_txt[c].dropna().isin(rv).sum())
            leaks.append({"column": c, "synthetic_rows_with_real_value": hit,
                          "share": round(hit / max(len(synth_txt), 1), 4)})
    cmap = {s["name"]: s for s in profile["columns"]}
    rule_rows = []
    for r in profile.get("rules") or []:
        if all(c in real and c in synth_txt for c in formula_refs(r["expr"])):
            rule_rows.append({"rule": r["expr"],
                              "real_violation_share": round(float(violations(real, cmap, r).mean()), 4),
                              "synthetic_violation_share": round(float(violations(synth_txt, cmap, r).mean()), 4)})
    return {
        "rows_real": len(real), "rows_synthetic": len(synth),
        "rules": rule_rows,
        "columns": cols,
        "mean_distance": round(float(np.mean([c["distance"] for c in cols])) if cols else 0.0, 4),
        "correlation_gap": corr_gap,
        "broken_dependencies": broken,
        "privacy": {"verbatim_real_rows": copied, "verbatim_share": round(copied / max(len(synth), 1), 4),
                    "masked_columns": leaks},
    }
