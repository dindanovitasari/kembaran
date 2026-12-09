"""Read a real-data sample (csv / tsv / xlsx / parquet) into an all-text DataFrame.

Everything comes back as stripped strings (blank -> NaN) on purpose: the
profiler decides what is a number, a date or an id by looking at the text, so
leading zeros ("0017"), long ids (2500006552) and date formats survive exactly
as they appear in the source.
"""
from __future__ import annotations

import datetime as dt
import io
import math
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

Source = Union[str, Path, bytes]
SUPPORTED = (".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".parquet")


def _cell(v):
    """Excel / parquet cell -> stripped text or None."""
    if v is None:
        return None
    if isinstance(v, (str, bytes)):
        s = v.decode() if isinstance(v, bytes) else v
        s = s.strip()
        return s or None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if math.isnan(f):
            return None
        return str(int(f)) if f.is_integer() and abs(f) < 1e15 else repr(f)
    if isinstance(v, (dt.datetime, pd.Timestamp)):
        midnight = (v.hour, v.minute, v.second) == (0, 0, 0)
        return v.strftime("%Y-%m-%d" if midnight else "%Y-%m-%d %H:%M:%S")
    if isinstance(v, dt.date):
        return v.isoformat()
    return str(v).strip() or None


def neutralize_formulas(df: pd.DataFrame) -> pd.DataFrame:
    """Quote-prefix text a spreadsheet would run as a formula (cells and headers); numbers are left alone."""
    def safe(v):
        if not isinstance(v, str) or not v.startswith(("=", "+", "-", "@", "\t", "\r")):
            return v
        try:
            float(v)
            return v
        except ValueError:
            return "'" + v

    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object or isinstance(out[c].dtype, pd.StringDtype):
            out[c] = out[c].map(safe, na_action="ignore")
    out.columns = [safe(c) for c in out.columns]
    return out


def _tidy_columns(df: pd.DataFrame) -> pd.DataFrame:
    seen: dict[str, int] = {}
    names = []
    for i, c in enumerate(df.columns):
        name = str(c).strip() or f"col_{i}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        names.append(name)
    df.columns = names
    # drop the empty "Unnamed: n" columns Excel leaves behind
    junk = [c for c in df.columns if c.startswith("Unnamed:") and df[c].isna().all()]
    return df.drop(columns=junk)


def _sep(head: bytes) -> str:
    line = head.split(b"\n", 1)[0]
    counts = {s: line.count(s.encode()) for s in (",", ";", "\t", "|")}
    best = max(counts, key=counts.get)
    return best if counts[best] else ","


def read_sample(source: Source, filename: str | None = None, sheet=None, max_rows: int | None = None) -> pd.DataFrame:
    """Load a sample file (path or raw bytes + filename) as an all-text frame."""
    if isinstance(source, (bytes, bytearray)):
        if not filename:
            raise ValueError("filename is required when source is raw bytes")
        raw: bytes | None = bytes(source)
        ext = Path(filename).suffix.lower()
    else:
        path = Path(source)
        raw = None
        ext = path.suffix.lower()

    def stream():
        if raw is not None:
            return io.BytesIO(raw)
        try:
            return open(path, "rb")
        except PermissionError as exc:
            raise PermissionError(
                f"cannot read {path}: the file is locked or not downloaded yet. Close it in Excel, and if it is in "
                "OneDrive, wait for the sync to finish (or right-click > Always keep on this device), then retry"
            ) from exc

    if ext == ".xlsb":
        raise ValueError(".xlsb is not supported - save the sheet as .xlsx or .csv first")
    if ext not in SUPPORTED:
        raise ValueError(f"unsupported file type {ext!r}; use one of {', '.join(SUPPORTED)}")

    if ext in (".xlsx", ".xlsm"):
        with stream() as fh:
            df = pd.read_excel(fh, sheet_name=sheet if sheet not in (None, "") else 0,
                               dtype=object, nrows=max_rows, engine="openpyxl")
        df = df.astype(object).map(_cell)
    elif ext == ".parquet":
        with stream() as fh:
            df = pd.read_parquet(fh)
        if max_rows:
            df = df.head(max_rows)
        df = df.astype(object).map(_cell)
    else:
        with stream() as fh:
            head = fh.read(8192)
        sep = "\t" if ext == ".tsv" else _sep(head)
        for enc in ("utf-8-sig", "latin-1"):
            try:
                with stream() as fh:
                    df = pd.read_csv(fh, sep=sep, dtype=str, keep_default_na=False, na_values=[""],
                                     nrows=max_rows, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        df = df.apply(lambda s: s.str.strip()).replace("", np.nan)

    df = _tidy_columns(df).dropna(how="all").reset_index(drop=True)
    if df.empty or not len(df.columns):
        raise ValueError("sample file has no data rows")
    return df
