"""Business rules between columns, e.g. `posting_date >= join_date`.

Columns are drawn independently of each other unless a dependency or copula links them, so a rule that
holds in the real data (end >= start, paid <= total) can be broken in the synthetic output. A rule is an
expression over columns (same whitelist evaluator as formulas, dates become epoch seconds) plus a repair:

    rules:
      - posting_date >= join_date                       # swap the two values on violating rows (default)
      - {expr: "paid <= total", fix: swap}
      - {expr: "discount <= price", fix: null, column: discount}   # blank one column on violating rows

Rows where any referenced value is empty never count as violations. `swap` needs `A op B` with two plain
columns of the same kind (and the same date format); equal values still violate a strict `>` / `<`, so
prefer `>=` / `<=`. Rules run after formulas and patterns, so a column swapped here should not feed a
formula.
"""
from __future__ import annotations

import ast

import numpy as np
import pandas as pd

from .schema import eval_formula, formula_refs, parse_formula

FIXES = {"swap", "null"}
_ORDER = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)


def normalize_rule(r) -> dict:
    """str | {expr, fix, column} -> {expr, fix, column}; validates syntax only (columns are checked later)."""
    if isinstance(r, str):
        r = {"expr": r}
    if not isinstance(r, dict) or "expr" not in r:
        raise ValueError(f"rule must be an expression string or {{expr, fix, column}}, got {r!r}")
    extra = set(r) - {"expr", "fix", "column"}
    if extra:
        raise ValueError(f"rule {r['expr']!r}: unknown keys {sorted(extra)} (allowed: expr, fix, column)")
    expr = str(r["expr"])
    tree = parse_formula(expr)
    refs = formula_refs(expr)
    if not refs:
        raise ValueError(f"rule {expr!r} does not mention any column")
    fix = r.get("fix") or ("swap" if _swap_pair(tree) else None)
    if fix is None:
        raise ValueError(f"rule {expr!r}: not a simple `col >= col` comparison, so say how to repair it: "
                         f"fix: null with column: <name>")
    if fix not in FIXES:
        raise ValueError(f"rule {expr!r}: fix must be one of {sorted(FIXES)}")
    col = r.get("column")
    if fix == "swap":
        if not _swap_pair(tree):
            raise ValueError(f"rule {expr!r}: fix: swap needs the form `column_a >= column_b`")
        if col:
            raise ValueError(f"rule {expr!r}: `column` only goes with fix: null")
    else:
        if not col:
            raise ValueError(f"rule {expr!r}: fix: null needs `column: <name>`")
        if col not in refs:
            raise ValueError(f"rule {expr!r}: column {col!r} is not used in the expression")
    return {"expr": expr, "fix": fix, "column": col}


def _col_name(node) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "c"
            and len(node.args) == 1 and isinstance(node.args[0], ast.Constant)):
        return str(node.args[0].value)
    return None


def _swap_pair(tree) -> tuple[str, str] | None:
    body = tree.body if isinstance(tree, ast.Expression) else tree
    if isinstance(body, ast.Compare) and len(body.ops) == 1 and isinstance(body.ops[0], _ORDER):
        a, b = _col_name(body.left), _col_name(body.comparators[0])
        if a and b and a != b:
            return a, b
    return None


def check_rules(rules: list[dict], specs: dict[str, dict]) -> None:
    """Rules must name real columns, and a swap needs two columns that can trade values."""
    for r in rules:
        for c in formula_refs(r["expr"]):
            if c not in specs:
                raise ValueError(f"rule {r['expr']!r}: unknown column {c!r}")
            if specs[c]["kind"] not in ("numeric", "date"):
                raise ValueError(f"rule {r['expr']!r}: column {c!r} is {specs[c]['kind']}; "
                                 f"rules compare numeric or date columns")
        if r["fix"] == "swap":
            a, b = _swap_pair(parse_formula(r["expr"]))
            sa, sb = specs[a], specs[b]
            if sa["kind"] != sb["kind"] or (sa["kind"] == "date" and sa.get("fmt") != sb.get("fmt")):
                raise ValueError(f"rule {r['expr']!r}: swap needs two columns of the same kind and date format; "
                                 f"use fix: null with column: instead")


def _num(s: pd.Series, spec: dict) -> np.ndarray:
    if spec["kind"] == "date":
        p = pd.to_datetime(s.astype(object), format=spec["fmt"], errors="coerce")
        return ((p - pd.Timestamp("1970-01-01")).dt.total_seconds()).to_numpy(float)
    return pd.to_numeric(s, errors="coerce").to_numpy(float)


def violations(df: pd.DataFrame, cols: dict[str, dict], rule: dict) -> np.ndarray:
    """Boolean mask of rows that break the rule (rows with an empty referenced value are skipped)."""
    refs = formula_refs(rule["expr"])
    env = {c: _num(df[c], cols[c]) for c in refs}
    ok = np.broadcast_to(eval_formula(rule["expr"], env), (len(df),)).astype(float)
    missing = np.zeros(len(df), dtype=bool)
    for v in env.values():
        missing |= np.isnan(v)
    return (ok == 0) & ~missing


def apply_rules(res: pd.DataFrame, cols: dict[str, dict], rules: list[dict]) -> None:
    """Repair violating rows in place, rule by rule in the order given."""
    for r in rules:
        bad = violations(res, cols, r)
        if not bad.any():
            continue
        if r["fix"] == "null":
            res[r["column"]] = res[r["column"]].mask(bad)
        else:
            a, b = _swap_pair(parse_formula(r["expr"]))
            va, vb = res.loc[bad, a].to_numpy(), res.loc[bad, b].to_numpy()
            res.loc[bad, a] = vb
            res.loc[bad, b] = va
