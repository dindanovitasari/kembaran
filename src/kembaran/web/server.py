"""Local web UI for kembaran. Standard library only (no Flask/FastAPI).

    kembaran-web                 # http://127.0.0.1:8765
    kembaran-web --port 9000

Flow: upload a real sample (or a saved profile.json) -> review how every column
was understood, toggle masking -> preview / download synthetic data.

The sample is held in memory of this process only (last few uploads), never
written to disk and never sent anywhere. The server binds to 127.0.0.1 and
rejects requests whose Host / Origin is not local, so another web page open in
the same browser cannot drive it.
"""
from __future__ import annotations

import argparse
import io
import ipaddress
import json
import threading
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from .. import (ProfileOptions, dumps_profile, evaluate, generate, profile_dataframe, profile_from_schema,
                read_sample, summarize)
from ..profile import parse_profile
from ..readers import neutralize_formulas
from ..schema import parse_schema

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 200 * 1024 * 1024
MAX_ROWS = 2_000_000
PREVIEW_ROWS = 5000
MAX_SESSIONS = 6
FORMATS = {
    "csv": ("text/csv; charset=utf-8", "csv"),
    "parquet": ("application/octet-stream", "parquet"),
    "jsonl": ("application/x-ndjson", "jsonl"),
    "xlsx": ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx"),
}


class Sessions:
    def __init__(self):
        self._items: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, item: dict) -> str:
        sid = uuid.uuid4().hex[:12]
        with self._lock:
            self._items[sid] = item
            while len(self._items) > MAX_SESSIONS:
                self._items.popitem(last=False)
        return sid

    def get(self, sid: str) -> dict:
        with self._lock:
            if sid not in self._items:
                raise KeyError("session expired - upload the sample again")
            self._items.move_to_end(sid)
            return self._items[sid]


SESSIONS = Sessions()


def _describe(sid: str, item: dict) -> dict:
    p = item["profile"]
    return {"session": sid, "filename": item["filename"], "has_sample": item["df"] is not None,
            "source_rows": p["source_rows"], "profiled_rows": p["profiled_rows"],
            "default_rows": p.get("default_rows") or p["profiled_rows"],
            "joint_roots": bool(p.get("root_combos")), "copula": bool(p.get("copula")),
            "options": p["options"], "columns": summarize(p)}


def _table_json(df: pd.DataFrame, rows: int) -> dict:
    head = df.head(rows).astype(object)
    head = head.where(head.notna(), None)
    return {"columns": list(head.columns), "rows": [[None if v is None else str(v) for v in r] for r in head.itertuples(index=False)]}


def _encode(df: pd.DataFrame, fmt: str) -> bytes:
    buf = io.BytesIO()
    if fmt in ("csv", "xlsx"):
        df = neutralize_formulas(df)
    if fmt == "csv":
        buf.write(df.to_csv(index=False).encode("utf-8"))
    elif fmt == "parquet":
        df.to_parquet(buf, index=False, compression="snappy")
    elif fmt == "jsonl":
        buf.write(df.to_json(orient="records", lines=True, force_ascii=False).encode("utf-8"))
    elif fmt == "xlsx":
        if len(df) > 1_000_000:
            raise ValueError("xlsx holds at most ~1M rows; pick csv or parquet")
        df.to_excel(buf, index=False)
    return buf.getvalue()


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return (getattr(ip, "ipv4_mapped", None) or ip).is_loopback


class Handler(BaseHTTPRequestHandler):
    server_version = "kembaran"

    def log_message(self, fmt, *args):  # quiet
        pass

    # ---- guards
    def _local_only(self) -> bool:
        if not _is_loopback(self.client_address[0]):
            return False
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        if host not in ("127.0.0.1", "localhost", "::1"):
            return False
        origin = self.headers.get("Origin")
        if origin:  # same origin only: another app on localhost:<other port> is a different site
            o = urlparse(origin)
            return o.scheme == "http" and o.netloc == self.headers.get("Host")
        return True

    def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status: int = 200):
        self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _body(self, limit: int) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        if n < 0:
            raise ValueError("invalid Content-Length")
        if n > limit:
            raise ValueError(f"upload larger than {limit // (1024 * 1024)} MB")
        return self.rfile.read(n)

    # ---- routes
    def do_GET(self):
        if not self._local_only():
            return self._json({"error": "local access only"}, 403)
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        if url.path.startswith("/api/profile/"):
            try:
                item = SESSIONS.get(url.path.rsplit("/", 1)[1])
            except KeyError as e:
                return self._json({"error": str(e.args[0])}, 404)
            return self._send(200, dumps_profile(item["profile"], indent=1).encode("utf-8"), "application/json",
                              {"Content-Disposition": 'attachment; filename="kembaran_profile.json"'})
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self._local_only():
            return self._json({"error": "local access only"}, 403)
        url = urlparse(self.path)
        try:
            if url.path == "/api/upload":
                return self._upload(url)
            payload = json.loads(self._body(1024 * 1024) or b"{}")
            if url.path == "/api/profile":
                return self._reprofile(payload)
            if url.path == "/api/schema":
                return self._schema_only(payload)
            if url.path == "/api/generate":
                return self._generate(payload)
            self._json({"error": "not found"}, 404)
        except KeyError as e:
            self._json({"error": str(e.args[0])}, 404)
        except (ValueError, json.JSONDecodeError) as e:
            self._json({"error": str(e)}, 400)
        except Exception as e:  # keep the server alive, tell the UI
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def _upload(self, url):
        q = parse_qs(url.query)
        filename = (q.get("filename") or ["upload"])[0][:200]
        sheet = (q.get("sheet") or [None])[0]
        data = self._body(MAX_UPLOAD)
        if filename.lower().endswith(".json"):
            item = {"filename": filename, "df": None, "profile": parse_profile(data.decode("utf-8-sig"))}
        else:
            df = read_sample(data, filename, sheet=sheet)
            item = {"filename": filename, "df": df, "profile": profile_dataframe(df)}
        sid = SESSIONS.put(item)
        self._json(_describe(sid, item))

    def _schema_only(self, p: dict):
        text = str(p.get("schema") or "").strip()
        if not text:
            raise ValueError("schema is empty")
        item = {"filename": "schema", "df": None, "profile": profile_from_schema(parse_schema(text))}
        self._json(_describe(SESSIONS.put(item), item))

    def _reprofile(self, p: dict):
        item = SESSIONS.get(p["session"])
        if item["df"] is None:
            raise ValueError("this session was loaded from a profile.json - there is no sample to re-profile")
        o = p.get("options") or {}
        opts = ProfileOptions.from_dict({
            "mask": o.get("mask", []), "unmask": o.get("unmask", []), "auto_mask": False if "mask" in o else True,
            "max_categories": int(o["max_categories"]) if o.get("max_categories") else None,
            "min_count": int(o["min_count"]) if o.get("min_count") else None,
            "dependencies": bool(o.get("dependencies", True)),
            "schema": parse_schema(str(o["schema"])) if str(o.get("schema") or "").strip() else None,
        })
        item["profile"] = profile_dataframe(item["df"], opts)
        self._json(_describe(p["session"], item))

    def _generate(self, p: dict):
        item = SESSIONS.get(p["session"])
        rows = int(p.get("rows") or item["profile"].get("default_rows") or item["profile"]["profiled_rows"])
        if not 1 <= rows <= MAX_ROWS:
            raise ValueError(f"rows must be between 1 and {MAX_ROWS:,}")
        seed = int(p["seed"]) if str(p.get("seed", "")).strip() != "" else None
        if p.get("preview"):
            df = generate(item["profile"], min(rows, PREVIEW_ROWS), seed)
            out = {"table": _table_json(df, 25), "generated": len(df)}
            if item["df"] is not None:
                out["report"] = evaluate(item["df"], df, item["profile"])
            return self._json(out)
        fmt = p.get("format", "csv")
        if fmt not in FORMATS:
            raise ValueError(f"format must be one of {', '.join(FORMATS)}")
        ctype, ext = FORMATS[fmt]
        body = _encode(generate(item["profile"], rows, seed), fmt)
        self._send(200, body, ctype, {"Content-Disposition": f'attachment; filename="synthetic_{rows}.{ext}"'})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kembaran-web", description="kembaran web UI (local only)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    if not _is_loopback(a.host):
        ap.error("--host must be a loopback address: the web UI has no authentication")
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"kembaran web UI: http://{a.host}:{a.port}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0
