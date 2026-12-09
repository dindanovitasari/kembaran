"""kembaran + kembaran.web: profile -> generate round trip on a small invented sample.
No real data, no network beyond a loopback test server."""
import io
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest

from kembaran import (ProfileOptions, evaluate, generate, load_profile, profile_dataframe,
                                 read_sample, save_profile, summarize)


@pytest.fixture(scope="module")
def real() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 3000
    stores = pd.DataFrame({"site_code": [f"M{i:03d}" for i in range(40)]})
    stores["site_desc"] = [f"STORE {i}" for i in range(40)]
    stores["region"] = rng.choice(["JABO", "SUMBAGSEL", "JATENG"], 40)
    agents = pd.DataFrame({"agent_id": rng.integers(100000, 999999, 150).astype(str)})
    agents["sales_name"] = [f"Person {i} Real" for i in range(150)]
    agents["join_date"] = (pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 600, 150), unit="D")).strftime("%Y-%m-%d")
    s = stores.iloc[rng.integers(0, 40, n)].reset_index(drop=True)
    a = agents.iloc[rng.integers(0, 150, n)].reset_index(drop=True)
    article = rng.integers(0, 6, n)
    price = (article + 1) * 500_000 + rng.integers(-3, 4, n) * 1000
    d = pd.Timestamp("2026-06-01") + pd.to_timedelta(rng.integers(0, 30, n), unit="D")
    return pd.DataFrame({
        "year_month": d.strftime("%Y-%m"), "site_code": s.site_code, "site_desc": s.site_desc, "region": s.region,
        "article_code": (2500000000 + article).astype(str), "unit_price": price,
        "reference_no": [f"SM{i:08d}" for i in rng.permutation(n)],
        "agent_id": a.agent_id, "sales_name": a.sales_name, "join_date": a.join_date,
        "posting_date": d.strftime("%Y-%m-%d"),
    })


@pytest.fixture(scope="module")
def prof(real):
    return profile_dataframe(real, ProfileOptions(seed=1))


def test_kinds_and_dependencies(prof):
    by = {c["name"]: c for c in prof["columns"]}
    assert by["site_desc"]["fd"]["parent"] in ("site_code", "site_desc") or by["site_code"]["fd"]["parent"] == "site_desc"
    assert "fd" in by["region"]
    assert by["sales_name"]["mask"] and by["agent_id"]["mask"]
    assert by["unit_price"]["driver"] == "article_code"
    assert by["year_month"]["derived_from"] == "posting_date"
    assert by["reference_no"]["kind"] == "text" and by["reference_no"]["unique"]
    assert by["article_code"]["kind"] == "categorical" and by["article_code"]["out_cast"] == "int"


def test_generate_shape_dtypes_and_consistency(real, prof):
    fake = generate(prof, 2000, seed=5)
    assert list(fake.columns) == list(real.columns) and len(fake) == 2000
    assert fake["unit_price"].dtype.name == "Int64"
    # dependencies hold in the output
    assert (fake.groupby("site_code")["site_desc"].nunique() == 1).all()
    assert (fake.groupby("site_code")["region"].nunique() == 1).all()
    assert (fake.groupby("agent_id")["join_date"].nunique() == 1).all()
    assert (fake["year_month"] == fake["posting_date"].str[:7]).all()
    assert fake["reference_no"].is_unique
    # conditional numerics: price tracks the article like the real data does
    assert (fake["unit_price"] % 1000 == 0).all()
    corr = fake.assign(a=fake.article_code.astype(float)).eval("a").corr(fake.unit_price.astype(float))
    assert corr > 0.95


def test_seed_reproducible(prof):
    assert generate(prof, 200, seed=9).equals(generate(prof, 200, seed=9))
    assert not generate(prof, 200, seed=9).equals(generate(prof, 200, seed=10))


def test_masking_and_privacy(real, prof):
    fake = generate(prof, 3000, seed=2)
    assert not set(fake["sales_name"]) & set(real["sales_name"])
    assert not set(fake["agent_id"]) & set(real["agent_id"])
    blob = json.dumps(prof)
    assert "Person 7 Real" not in blob and real["agent_id"].iloc[0] not in blob
    rep = evaluate(real, fake, prof)
    assert rep["privacy"]["verbatim_real_rows"] == 0
    assert rep["mean_distance"] < 0.1
    assert rep["broken_dependencies"] == []


def test_unmask_option_keeps_real_names(real):
    p = profile_dataframe(real, ProfileOptions(unmask=["sales_name"]))
    assert not {c["name"]: c for c in p["columns"]}["sales_name"]["mask"]
    assert set(generate(p, 500, seed=1)["sales_name"]) <= set(real["sales_name"])


def test_profile_roundtrip_and_summary(prof, tmp_path):
    path = tmp_path / "p.json"
    save_profile(prof, path)
    again = load_profile(path)
    assert generate(again, 50, seed=1).equals(generate(prof, 50, seed=1))
    assert {r["name"] for r in summarize(again)} == {c["name"] for c in prof["columns"]}
    with pytest.raises(ValueError):
        load_profile('{"version": 99}')


def test_nulls_and_tiny_sample():
    df = pd.DataFrame({"a": ["x", "y", None, "x"], "b": ["1", None, "3", "4"], "c": [None] * 4})
    p = profile_dataframe(df)
    out = generate(p, 100, seed=1)
    assert out["c"].isna().all() and out["a"].isna().any() and len(out) == 100


def test_read_sample_csv_xlsx(tmp_path, real):
    csv = tmp_path / "s.csv"
    real.head(50).to_csv(csv, index=False, sep=";")
    df = read_sample(csv)
    assert df.shape == (50, real.shape[1]) and df["article_code"].iloc[0].startswith("25")
    xl = tmp_path / "s.xlsx"
    real.head(50).assign(posting_date=pd.to_datetime(real.head(50)["posting_date"])).to_excel(xl, index=False)
    assert read_sample(xl)["posting_date"].iloc[0] == real["posting_date"].iloc[0]
    with pytest.raises(ValueError):
        read_sample(b"x", "a.xlsb")


# ---- web layer
@pytest.fixture(scope="module")
def web():
    from kembaran.web.server import Handler
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _post(url, data, headers=None):
    req = urllib.request.Request(url, data=data, method="POST", headers=headers or {})
    return urllib.request.urlopen(req)


def test_web_flow(web, real):
    body = real.to_csv(index=False).encode()
    d = json.load(_post(web + "/api/upload?filename=s.csv", body))
    assert d["has_sample"] and d["profiled_rows"] == len(real)
    sid = d["session"]
    j = lambda o: json.dumps(o).encode()
    hdr = {"Content-Type": "application/json"}
    prev = json.load(_post(web + "/api/generate", j({"session": sid, "rows": 300, "seed": 1, "preview": True}), hdr))
    assert prev["generated"] == 300 and len(prev["table"]["rows"]) == 25 and prev["report"]["privacy"]["verbatim_real_rows"] == 0
    r = _post(web + "/api/generate", j({"session": sid, "rows": 120, "seed": 1, "format": "parquet"}), hdr)
    assert len(pd.read_parquet(io.BytesIO(r.read()))) == 120
    csv = _post(web + "/api/generate", j({"session": sid, "rows": 10, "format": "csv"}), hdr).read().decode()
    assert len(csv.strip().splitlines()) == 11
    re = json.load(_post(web + "/api/profile", j({"session": sid, "options": {"mask": ["region"], "unmask": ["sales_name"]}}), hdr))
    by = {c["name"]: c for c in re["columns"]}
    assert by["region"]["mask"] and not by["sales_name"]["mask"]
    prof_json = urllib.request.urlopen(web + "/api/profile/" + sid).read()
    d2 = json.load(_post(web + "/api/upload?filename=p.json", prof_json))
    assert not d2["has_sample"]
    assert urllib.request.urlopen(web + "/").status == 200


def test_web_rejects_foreign_origin_and_bad_input(web):
    req = urllib.request.Request(web + "/api/upload?filename=a.csv", data=b"a,b\n1,2\n", method="POST",
                                 headers={"Origin": "https://evil.example"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 403
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(web + "/api/generate", b'{"session": "nope", "rows": 5}', {"Content-Type": "application/json"})
    assert e.value.code == 404
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(web + "/api/upload?filename=a.docx", b"zzz")
    assert e.value.code == 400


# ---- schema: overrides, formulas, schema-only mode
from kembaran import load_schema, profile_from_schema  # noqa: E402
from kembaran.schema import eval_formula  # noqa: E402


def test_schema_validation_errors():
    with pytest.raises(ValueError, match="unknown keys"):
        load_schema({"columns": {"a": {"nope": 1}}})
    with pytest.raises(ValueError, match="mask must be"):
        load_schema({"columns": {"a": {"mask": "sha"}}})
    with pytest.raises(ValueError, match="null_rate"):
        load_schema({"columns": {"a": {"null_rate": 2}}})
    with pytest.raises(ValueError, match="not allowed"):
        load_schema({"columns": {"a": {"formula": "__import__('os').system('x')"}}})
    with pytest.raises(ValueError, match="not allowed"):
        load_schema({"columns": {"a": {"formula": "x.__class__"}}})
    with pytest.raises(ValueError, match="unknown token"):
        load_schema({"columns": {"a": {"pattern": "{bogus}"}}})
    assert load_schema('{"columns": {"a": {"values": [1, 2]}}}')["columns"]["a"]["values"] == [1, 2]
    assert load_schema("columns:\n  a: {values: [x, y]}\n")["columns"]["a"]["values"] == ["x", "y"]


def test_formula_evaluator():
    env = {"a": np.array([1.0, 2.0, 3.0]), "b a": np.array([10.0, 20.0, 30.0])}
    assert eval_formula('a * 2 + c("b a")', env).tolist() == [12.0, 24.0, 36.0]
    assert eval_formula("where(a > 1, a, 0)", env).tolist() == [0.0, 2.0, 3.0]
    assert np.isnan(eval_formula("a / 0 - a / 0", env)).all()
    with pytest.raises(ValueError, match="unknown column"):
        eval_formula("zzz + 1", env)


def test_overrides_on_sample(real):
    schema = {
        "defaults": {"locale": "en_US"},
        "columns": {
            "unit_price": {"range": [900_000, 1_600_000], "round_to": 5000, "null_rate": 0.2},
            "sales_name": {"mask": "name"},
            "agent_id": {"mask": "hash"},
            "region": {"parent": "none"},
            "total": {"formula": "unit_price * 2", "int": True},
            "trx": {"pattern": "T-{col:site_code}-{seq:5}"},
            "channel": {"values": {"web": 3, "store": 1}},
            "reference_no": {"unique": True},
        },
    }
    p = profile_dataframe(real, ProfileOptions(schema=schema, seed=1))
    by = {c["name"]: c for c in p["columns"]}
    assert "fd" not in by["region"] and by["total"]["formula"] and by["channel"]["virtual"]
    assert [c["name"] for c in p["columns"]][-3:] == ["total", "trx", "channel"]
    fake = generate(p, 4000, seed=3)
    price = fake["unit_price"].dropna()
    assert price.between(900_000, 1_600_000).all() and (price % 5000 == 0).all()
    assert abs(fake["unit_price"].isna().mean() - 0.2) < 0.03
    assert (fake["total"] == fake["unit_price"] * 2).sum() == fake["unit_price"].notna().sum()
    assert fake["total"][fake["unit_price"].isna()].isna().all()  # formula sees the nulls
    assert fake["trx"].iloc[0] == f"T-{fake.site_code.iloc[0]}-00001"
    assert abs((fake["channel"] == "web").mean() - 0.75) < 0.03
    assert fake["agent_id"].str.fullmatch(r"h[0-9a-f]{10}").all()
    assert not set(fake["agent_id"]) & set(real["agent_id"])
    assert fake["sales_name"].str.split().str[-1].isin(
        ["Smith", "Johnson", "Williams", "Brown", "Jones", "Miller", "Davis", "Garcia", "Wilson", "Anderson",
         "Taylor", "Thomas", "Moore", "Martin", "Jackson", "Thompson", "White", "Harris", "Clark", "Lewis",
         "Walker", "Hall", "Allen", "Young", "King", "Wright", "Scott", "Green", "Baker", "Adams"]).all()
    assert fake["reference_no"].is_unique


def test_forced_parent_and_kind_and_hints(real):
    p = profile_dataframe(real, ProfileOptions(schema={"columns": {
        "region": {"parent": "site_code"},
        "unit_price": {"kind": "categorical"},
        "posting_date": {"kind": "date", "format": "%Y-%m-%d"},
    }, "defaults": {"mask_hints": ["region"], "auto_mask": True}}))
    by = {c["name"]: c for c in p["columns"]}
    assert by["region"]["fd"]["parent"] == "site_code" and by["region"]["mask"]
    assert not by["sales_name"]["mask"]  # built-in hints were replaced, not extended
    assert by["unit_price"]["kind"] == "categorical"
    fake = generate(p, 500, seed=1)
    assert (fake.groupby("site_code")["region"].nunique() == 1).all()
    with pytest.raises(ValueError, match="cycle"):
        profile_dataframe(real, ProfileOptions(schema={"columns": {
            "site_code": {"parent": "region"}, "region": {"parent": "site_code"}}}))
    with pytest.raises(ValueError, match="not in the sample"):
        profile_dataframe(real, ProfileOptions(schema={"columns": {"ghost": {"kind": "numeric"}}}))
    with pytest.raises(ValueError, match="range needs"):
        profile_dataframe(real, ProfileOptions(schema={"columns": {"site_code": {"range": [1, 2]}}}))


def test_schema_only_mode():
    schema = load_schema("""
rows: 600
columns:
  cid:    {pattern: "C{seq:6}"}
  status: {values: {a: 1, b: 1, c: 2}}
  qty:    {kind: numeric, dist: uniform, range: [1, 5], int: true}
  price:  {kind: numeric, dist: lognormal, mean: 250000, std: 120000, int: true, round_to: 1000}
  total:  {formula: "qty * price", int: true}
  day:    {kind: date, range: ["2026-01-01", "2026-03-31"], null_rate: 0.1}
  code:   {values: [10, 20, 30]}
""")
    p = profile_from_schema(schema, seed=4)
    fake = generate(p, seed=1)
    assert len(fake) == 600 and list(fake.columns) == ["cid", "status", "qty", "price", "total", "day", "code"]
    assert fake["cid"].iloc[-1] == "C000600"
    assert set(fake["qty"]) <= {1, 2, 3, 4, 5} and (fake["price"] % 1000 == 0).all()
    assert (fake["total"] == fake["qty"] * fake["price"]).all()
    assert fake["day"].dropna().between("2026-01-01", "2026-03-31").all() and fake["day"].isna().any()
    assert fake["code"].dtype.name == "Int64" and set(fake["code"]) <= {10, 20, 30}
    assert abs(fake["price"].mean() - 250000) < 25000
    with pytest.raises(ValueError, match="needs"):
        profile_from_schema({"columns": {"x": {}}})
    with pytest.raises(ValueError, match="unknown column"):
        profile_from_schema({"columns": {"t": {"formula": "nope * 2"}}})


def test_web_schema_endpoints(web, real):
    hdr = {"Content-Type": "application/json"}
    j = lambda o: json.dumps(o).encode()
    d = json.load(_post(web + "/api/schema", j({"schema": "rows: 50\ncolumns:\n  a: {values: [x, y]}\n  b: {formula: \"1 + 1\", int: true}\n"}), hdr))
    assert not d["has_sample"] and d["default_rows"] == 50
    r = _post(web + "/api/generate", j({"session": d["session"], "format": "csv"}), hdr).read().decode()
    assert len(r.strip().splitlines()) == 51
    s = json.load(_post(web + "/api/upload?filename=s.csv", real.to_csv(index=False).encode()))
    out = json.load(_post(web + "/api/profile", j({"session": s["session"], "options": {
        "schema": "columns:\n  unit_price: {round_to: 5000}\n  flag: {values: [on, off]}\n"}}), hdr))
    assert "flag" in {c["name"] for c in out["columns"]}
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(web + "/api/schema", j({"schema": "columns:\n  a: {formula: \"__import__('os')\"}\n"}), hdr)
    assert e.value.code == 400


# --------------------------------------------------------------------------- business rules

from kembaran.rules import normalize_rule, violations  # noqa: E402


def test_rules_validation():
    assert normalize_rule("b >= a")["fix"] == "swap"
    with pytest.raises(ValueError, match="how to repair"):
        normalize_rule("a + b > 3")
    with pytest.raises(ValueError, match="needs `column"):
        normalize_rule({"expr": "a + b > 3", "fix": "null"})
    with pytest.raises(ValueError, match="unknown keys"):
        normalize_rule({"expr": "a >= b", "oops": 1})
    with pytest.raises(ValueError, match="unknown column"):
        profile_from_schema({"columns": {"a": {"dist": "uniform", "range": [0, 1]}}, "rules": ["a >= zzz"]})
    with pytest.raises(ValueError, match="same kind"):
        profile_from_schema({"columns": {"a": {"dist": "uniform", "range": [0, 1]},
                                         "d": {"kind": "date", "format": "%Y-%m-%d",
                                                "range": ["2026-01-01", "2026-12-31"]}},
                             "rules": ["a >= d"]})


def test_rules_swap_and_null_schema_only():
    schema = {"rows": 3000, "columns": {
        "start": {"kind": "date", "format": "%Y-%m-%d", "range": ["2026-01-01", "2026-12-31"]},
        "end": {"kind": "date", "format": "%Y-%m-%d", "range": ["2026-01-01", "2026-12-31"]},
        "price": {"kind": "numeric", "dist": "uniform", "range": [100, 1000]},
        "discount": {"kind": "numeric", "dist": "uniform", "range": [0, 1000]},
    }}
    free = generate(profile_from_schema(schema, 1), seed=2)
    assert (pd.to_datetime(free["end"]) < pd.to_datetime(free["start"])).mean() > 0.3  # premise: broken without rules

    schema["rules"] = ["end >= start", {"expr": "discount <= price", "fix": "null", "column": "discount"}]
    prof = profile_from_schema(schema, 1)
    fake = generate(prof, seed=2)
    assert len(fake) == 3000
    assert (pd.to_datetime(fake["end"]) >= pd.to_datetime(fake["start"])).all()
    ok = fake["discount"].isna() | (fake["discount"] <= fake["price"])
    assert ok.all() and fake["discount"].isna().any()
    # swap keeps the multiset of values: nothing invented, nothing lost
    assert sorted(fake["start"].tolist() + fake["end"].tolist()) == \
        sorted(free["start"].tolist() + free["end"].tolist())
    cmap = {c["name"]: c for c in prof["columns"]}
    assert not violations(fake, cmap, prof["rules"][0]).any()
    assert profile_from_schema(schema, 1)["rules"] == load_profile(json.dumps(prof))["rules"]


def test_rules_on_sample_and_report(real):
    rule = "posting_date >= join_date"
    prof = profile_dataframe(real, ProfileOptions(schema={"rules": [rule]}))
    fake = generate(prof, 2000, seed=3)
    rep = evaluate(real, fake, prof)
    assert rep["rules"][0]["rule"] == rule
    assert rep["rules"][0]["real_violation_share"] == 0.0
    assert rep["rules"][0]["synthetic_violation_share"] == 0.0


def test_web_editor_json_schema_with_rules(web, real):
    hdr = {"Content-Type": "application/json"}
    j = lambda o: json.dumps(o).encode()
    s = json.load(_post(web + "/api/upload?filename=s.csv", real.to_csv(index=False).encode()))
    editor_schema = json.dumps({"columns": {"unit_price": {"round_to": 5000, "range": [500000, 3000000]}},
                                "rules": ["posting_date >= join_date"]}, indent=2)
    out = json.load(_post(web + "/api/profile", j({"session": s["session"], "options": {"schema": editor_schema}}), hdr))
    assert out["columns"]
    csv = _post(web + "/api/generate", j({"session": s["session"], "rows": 300, "format": "csv", "seed": 1}), hdr).read().decode()
    fake = pd.read_csv(io.StringIO(csv))
    assert (pd.to_datetime(fake["posting_date"]) >= pd.to_datetime(fake["join_date"])).all()
    bad = json.dumps({"rules": ["posting_date >= nope"]})
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(web + "/api/profile", j({"session": s["session"], "options": {"schema": bad}}), hdr)
    assert e.value.code == 400


# --------------------------------------------------------------------------- security regressions

def test_masked_numeric_and_date_keep_no_real_values():
    df = pd.DataFrame({"msisdn": [str(6281200000000 + i * 7919) for i in range(40)] * 5,
                       "phone": [str(6285700000000 + i * 13) for i in range(200)],
                       "tgl": pd.date_range("2026-01-01", periods=200).strftime("%Y-%m-%d")})
    p = profile_dataframe(df, ProfileOptions(mask=["tgl"]))
    blob = json.dumps(p["columns"])
    fake = generate(p, 300, seed=1)
    for c in ("msisdn", "phone"):
        assert not any(v in blob for v in df[c].unique())
        assert fake[c].astype(str).isin(df[c]).mean() < 0.01
    by = {c["name"]: c for c in p["columns"]}
    assert by["tgl"]["kind"] == "date"
    assert pd.to_datetime(fake["tgl"], format="%Y-%m-%d").notna().all()


@pytest.mark.parametrize("repeat", [20, 1])
def test_masking_replaces_non_ascii(repeat):
    values = [f"\u0418\u0432\u0430\u043d\u043e\u0432\u0430 {i}" for i in range(30)] * repeat
    p = profile_dataframe(pd.DataFrame({"alamat": values}))
    assert "\u0418\u0432\u0430\u043d\u043e\u0432\u0430" not in json.dumps(p["columns"], ensure_ascii=False)


def test_min_count_never_falls_back_to_rare_combinations():
    df = pd.DataFrame({"a": [str(i % 5) + "a" for i in range(100)], "b": [str(i % 4) + "b" for i in range(100)]})
    p = profile_dataframe(df, ProfileOptions(min_count=50, dependencies=False))
    assert p["root_combos"] is None


def test_spreadsheet_formulas_are_neutralised(tmp_path):
    from kembaran.cli import write_table
    df = pd.DataFrame({"=h": ["=1+1", "-5", "@x", "ok", None]})
    write_table(df, str(tmp_path / "o.csv"))
    out = pd.read_csv(tmp_path / "o.csv", dtype=str, skip_blank_lines=False)
    assert list(out.columns) == ["'=h"]
    assert out["'=h"].tolist()[:4] == ["'=1+1", "-5", "'@x", "ok"]


def test_web_never_opens_request_strings_as_paths(web, tmp_path):
    secret = tmp_path / "s.json"
    secret.write_text('{"version": 1, "columns": [], "dummy_key": 1}')
    for url, body in [("/api/upload?filename=x.json", str(secret).encode()),
                      ("/api/schema", json.dumps({"schema": str(secret)}).encode())]:
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(web + url, body)
        assert e.value.code in (400, 500) and b"dummy_key" not in e.value.read()


def test_web_origin_must_match_port(web):
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(web + "/api/schema", b"{}", {"Origin": "http://127.0.0.1:1"})
    assert e.value.code == 403
    ok = _post(web + "/api/schema", b'{"schema": "{\\"columns\\": {\\"a\\": {\\"values\\": [1]}}}"}', {"Origin": web})
    assert ok.status == 200


def test_web_negative_content_length_and_non_loopback(web):
    import http.client
    from kembaran.web.server import main
    c = http.client.HTTPConnection(web.split("//")[1], timeout=5)
    c.putrequest("POST", "/api/upload?filename=a.csv")
    c.putheader("Content-Length", "-1")
    c.endheaders()
    assert c.getresponse().status == 400
    c.close()
    with pytest.raises(SystemExit):
        main(["--host", "0.0.0.0"])


def test_readme_no_sample_schema_and_version(tmp_path, capsys):
    """The no-sample example in README.md must keep working; --version must print."""
    import re
    from pathlib import Path
    from kembaran.cli import main
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    block = re.search(r"### No sample at all.*?```yaml\n(.*?)```", readme, re.S).group(1)
    schema = tmp_path / "ns.yaml"
    schema.write_text(block, encoding="utf-8")
    out = tmp_path / "ns.csv"
    assert main(["from-schema", str(schema), "-n", "50", "-o", str(out)]) == 0
    df = pd.read_csv(out)
    assert len(df) == 50 and list(df.columns) == ["region", "quantity", "unit_price", "total", "order_id", "order_date"]
    assert (df["total"] == df["quantity"] * df["unit_price"]).all()
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.startswith("kembaran ")


def test_cli_reports_unreadable_file_without_traceback(tmp_path, monkeypatch):
    from kembaran import readers
    from kembaran.cli import main
    f = tmp_path / "locked.xlsx"
    f.write_bytes(b"x")
    real_open = open

    def deny(p, *a, **k):
        if str(p) == str(f):
            raise PermissionError(13, "Permission denied")
        return real_open(p, *a, **k)

    monkeypatch.setattr("builtins.open", deny)
    with pytest.raises(SystemExit) as e:
        main(["run", str(f), "-n", "5", "-o", str(tmp_path / "o.csv")])
    assert "locked" in str(e.value) and "Excel" in str(e.value)
