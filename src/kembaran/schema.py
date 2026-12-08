"""Optional schema file: per-column overrides on top of what is learned from a sample,
or a full column definition when there is no sample at all.

    rows: 5000                          # default row count (schema-only mode)
    rules:                              # business rules between columns, see rules.py
      - posting_date >= join_date
    defaults:
      auto_mask: true
      mask_hints: [name, email, nik]    # regexes on column names that trigger masking (replaces the built-in list)
      id_hints:   [id, code, no]        # numeric-looking columns with these names are ids, not measures
      date_hints: [date, month]         # allow digit-only date formats (20260601) for these names
      locale: id_ID                     # id_ID | en_US   (name pool for masking / fake names)
    columns:
      customer_ref:   {mask: hash}                       # none | shape | name | hash
      status:         {values: {active: 0.8, churn: 0.2}}   # fixed categorical distribution (list = uniform)
      amount:         {range: [1000, 5000000], round_to: 1000, null_rate: 0.02}
      total:          {formula: "qty * unit_price * 0.9", int: true}
      trx_id:         {pattern: "TRX-{col:site_code}-{seq:6}"}
      site_desc:      {parent: site_code}                # force a dependency ("none" forbids one)
      posting_date:   {kind: date, format: "%Y-%m-%d", range: ["2026-01-01", "2026-12-31"]}
      age:            {kind: numeric, dist: normal, mean: 35, std: 9, range: [18, 80], int: true}

Pattern tokens: {seq[:width]}  {digits:N}  {alpha:N}  {col:other_column}
Formula: + - * / // % **, comparisons, & |, abs round floor ceil sqrt log min max where clip,
column names as identifiers or c("odd name"). Evaluated by a whitelist walker, never eval().
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np

COLUMN_KEYS = {"kind", "mask", "values", "range", "round_to", "null_rate", "unique", "pattern", "parent",
               "formula", "format", "dist", "mean", "std", "decimals", "int"}
DEFAULT_KEYS = {"auto_mask", "mask_hints", "id_hints", "date_hints", "locale"}
KINDS = {"categorical", "numeric", "date", "text"}
MASKS = {"none", "shape", "name", "hash"}
LOCALES = {"id_ID", "en_US"}
DISTS = {"uniform", "normal", "lognormal"}
TOKEN = re.compile(r"\{(seq|digits|alpha|col)(?::([^}]*))?\}")


def load_schema(src) -> dict:
    """Path to .json/.yaml/.yml, raw text, or an already-parsed dict -> normalised schema."""
    if isinstance(src, dict):
        return normalize_schema(src)
    if isinstance(src, (bytes, bytearray)):
        src = src.decode("utf-8")
    text = str(src)
    if "\n" not in text and len(text) < 1024 and Path(text).suffix.lower() in (".json", ".yaml", ".yml") \
            and Path(text).exists():
        raw = Path(text).read_text(encoding="utf-8")
    else:
        raw = text
    return parse_schema(raw)


def parse_schema(raw: str) -> dict:
    """Schema from JSON / YAML text only; never touches the filesystem (use for untrusted input)."""
    if raw.lstrip()[:1] == "{":
        data = json.loads(raw)
    else:
        try:
            import yaml
        except ImportError as e:  # pragma: no cover
            raise ValueError("YAML schema needs PyYAML (pip install pyyaml) - or write the schema as JSON") from e
        data = yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise ValueError("schema must be a mapping with 'columns' and/or 'defaults'")
    return normalize_schema(data)


def normalize_schema(s: dict | None) -> dict:
    s = s or {}
    extra = set(s) - {"rows", "defaults", "columns", "rules"}
    if extra:
        raise ValueError(f"unknown schema keys: {sorted(extra)} (allowed: rows, defaults, columns, rules)")
    dflt = dict(s.get("defaults") or {})
    bad = set(dflt) - DEFAULT_KEYS
    if bad:
        raise ValueError(f"unknown defaults: {sorted(bad)} (allowed: {sorted(DEFAULT_KEYS)})")
    for k in ("mask_hints", "id_hints", "date_hints"):
        if k in dflt:
            dflt[k] = [dflt[k]] if isinstance(dflt[k], str) else list(dflt[k])
            for rx in dflt[k]:
                re.compile(rx)
    if dflt.get("locale", "id_ID") not in LOCALES:
        raise ValueError(f"locale must be one of {sorted(LOCALES)}")
    cols = {}
    for name, ov in (s.get("columns") or {}).items():
        ov = dict(ov or {})
        bad = set(ov) - COLUMN_KEYS
        if bad:
            raise ValueError(f"column {name!r}: unknown keys {sorted(bad)} (allowed: {sorted(COLUMN_KEYS)})")
        if "kind" in ov and ov["kind"] not in KINDS:
            raise ValueError(f"column {name!r}: kind must be one of {sorted(KINDS)}")
        m = ov.get("mask")
        if isinstance(m, bool):
            ov["mask"] = "auto" if m else "none"
        elif m is not None and m not in MASKS:
            raise ValueError(f"column {name!r}: mask must be true/false or one of {sorted(MASKS)}")
        if "dist" in ov and ov["dist"] not in DISTS:
            raise ValueError(f"column {name!r}: dist must be one of {sorted(DISTS)}")
        if "range" in ov and not (isinstance(ov["range"], (list, tuple)) and len(ov["range"]) == 2):
            raise ValueError(f"column {name!r}: range must be [low, high]")
        if "null_rate" in ov and not 0 <= float(ov["null_rate"]) <= 1:
            raise ValueError(f"column {name!r}: null_rate must be between 0 and 1")
        if "formula" in ov:
            parse_formula(ov["formula"])
        if "pattern" in ov:
            check_pattern(ov["pattern"])
        cols[str(name)] = ov
    rows = s.get("rows")
    if rows is not None and int(rows) < 1:
        raise ValueError("rows must be >= 1")
    from .rules import normalize_rule  # lazy: rules imports this module
    rules = [normalize_rule(r) for r in (s.get("rules") or [])]
    return {"rows": int(rows) if rows else None, "defaults": dflt, "columns": cols, "rules": rules}


def is_virtual(ov: dict) -> bool:
    """Column fully defined by the schema (not learned from data)."""
    return any(k in ov for k in ("formula", "pattern", "values", "dist"))


def check_pattern(tpl: str) -> list[str]:
    """Validate pattern tokens, return referenced column names."""
    refs = []
    for kind, arg in TOKEN.findall(tpl):
        if kind in ("digits", "alpha") and not (arg or "").isdigit():
            raise ValueError(f"pattern token {{{kind}:N}} needs a width, got {arg!r}")
        if kind == "seq" and arg and not arg.isdigit():
            raise ValueError(f"pattern token {{seq:N}} needs a width, got {arg!r}")
        if kind == "col":
            if not arg:
                raise ValueError("pattern token {col:name} needs a column name")
            refs.append(arg)
    leftover = TOKEN.sub("", tpl)
    if "{" in leftover or "}" in leftover:
        raise ValueError(f"unknown token in pattern {tpl!r}; use seq, digits, alpha or col")
    return refs


# --------------------------------------------------------------------------- formulas

_FUNCS = {
    "abs": np.abs, "round": lambda x, nd=0: np.round(x, int(nd)), "floor": np.floor, "ceil": np.ceil,
    "sqrt": np.sqrt, "log": np.log, "min": np.minimum, "max": np.maximum, "minimum": np.minimum,
    "maximum": np.maximum, "where": np.where, "clip": np.clip,
}
_BIN = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.true_divide,
        ast.FloorDiv: np.floor_divide, ast.Mod: np.mod, ast.Pow: np.power,
        ast.BitAnd: np.logical_and, ast.BitOr: np.logical_or}
_CMP = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal,
        ast.Eq: np.equal, ast.NotEq: np.not_equal}


def parse_formula(expr: str) -> ast.AST:
    try:
        tree = ast.parse(str(expr), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"bad formula {expr!r}: {e.msg}") from e
    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.Load, ast.operator, ast.unaryop, ast.cmpop, ast.boolop)):
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool, str)):
            continue
        if isinstance(node, (ast.Name, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.IfExp)):
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if node.func.id == "c" or node.func.id in _FUNCS:
                continue
        raise ValueError(f"formula {expr!r}: {type(node).__name__} is not allowed")
    return tree


def formula_refs(expr: str) -> set[str]:
    refs = set()
    for node in ast.walk(parse_formula(expr)):
        if isinstance(node, ast.Call) and node.func.id == "c":
            if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant):
                raise ValueError('c() takes one quoted column name, e.g. c("unit price")')
            refs.add(str(node.args[0].value))
        elif isinstance(node, ast.Name) and node.id not in _FUNCS and node.id != "c":
            refs.add(node.id)
    # Name nodes that are the callee of a function call are not column refs
    return {r for r in refs if r not in _FUNCS}


def eval_formula(expr: str, env: dict[str, np.ndarray]) -> np.ndarray:
    tree = parse_formula(expr)

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                raise ValueError(f"formula {expr!r}: strings only allowed inside c(...)")
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise ValueError(f"formula {expr!r}: unknown column {node.id!r}")
            return env[node.id]
        if isinstance(node, ast.BinOp):
            return _BIN[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp):
            v = ev(node.operand)
            return {ast.USub: np.negative, ast.UAdd: np.positive, ast.Not: np.logical_not}[type(node.op)](v)
        if isinstance(node, ast.Compare):
            left, out = ev(node.left), True
            for op, right in zip(node.ops, node.comparators):
                r = ev(right)
                out = np.logical_and(out, _CMP[type(op)](left, r))
                left = r
            return out
        if isinstance(node, ast.BoolOp):
            fn = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            vals = [ev(v) for v in node.values]
            out = vals[0]
            for v in vals[1:]:
                out = fn(out, v)
            return out
        if isinstance(node, ast.IfExp):
            return np.where(ev(node.test), ev(node.body), ev(node.orelse))
        if isinstance(node, ast.Call):
            if node.func.id == "c":
                name = str(node.args[0].value)
                if name not in env:
                    raise ValueError(f"formula {expr!r}: unknown column {name!r}")
                return env[name]
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"formula {expr!r}: unsupported {type(node).__name__}")

    with np.errstate(all="ignore"):
        return np.asarray(ev(tree), dtype=float)
