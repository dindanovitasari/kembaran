"""Command line: kembaran {profile,generate,run,from-schema,compare,inspect} ...
(also: python -m kembaran ...)"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import (__version__, ProfileOptions, evaluate, generate, load_profile, load_schema, profile_dataframe, profile_from_schema,
               read_sample, save_profile, summarize)
from .readers import neutralize_formulas


def write_table(df: pd.DataFrame, path: str) -> None:
    ext = Path(path).suffix.lower()
    if ext in (".csv", ".xlsx"):
        df = neutralize_formulas(df)
    if ext == ".csv":
        df.to_csv(path, index=False)
    elif ext == ".parquet":
        df.to_parquet(path, index=False, compression="snappy")
    elif ext in (".jsonl", ".ndjson"):
        df.to_json(path, orient="records", lines=True, force_ascii=False)
    elif ext == ".xlsx":
        if len(df) > 1_000_000:
            raise SystemExit("xlsx holds at most ~1M rows; use .csv or .parquet")
        df.to_excel(path, index=False)
    else:
        raise SystemExit(f"unknown output type {ext!r}; use .csv .parquet .jsonl .xlsx")


def _csv(v: str | None) -> list[str]:
    return [x.strip() for x in v.split(",") if x.strip()] if v else []


def _opts(a) -> ProfileOptions:
    return ProfileOptions(max_categories=a.max_categories, min_count=a.min_count, max_rows=a.max_rows,
                          mask=_csv(a.mask), unmask=_csv(a.unmask), auto_mask=not a.no_auto_mask,
                          dependencies=not a.no_dependencies, seed=a.seed or 0,
                          schema=load_schema(a.schema) if a.schema else None)


def _add_profile_args(p):
    p.add_argument("sample", help="real sample: .csv .tsv .xlsx .parquet")
    p.add_argument("--sheet", help="Excel sheet name or index (default first)")
    p.add_argument("--mask", help="comma list of extra columns to pseudonymise")
    p.add_argument("--unmask", help="comma list of columns to keep real even if the name looks personal")
    p.add_argument("--no-auto-mask", action="store_true", help="do not mask columns by name (name, msisdn, agent_id ...)")
    p.add_argument("--no-dependencies", action="store_true", help="treat columns independently (fastest, least realistic)")
    p.add_argument("--max-categories", type=int, default=5000)
    p.add_argument("--min-count", type=int, default=1, help="drop categorical combinations seen fewer times")
    p.add_argument("--max-rows", type=int, default=500_000, help="profile at most this many sample rows")
    p.add_argument("--schema", help="schema.yaml/.json with per-column overrides (see README.md)")


def _print_summary(profile: dict) -> None:
    rows = summarize(profile)
    w = max(len(r["name"]) for r in rows)
    print(f"{'column':<{w}}  {'kind':<11} {'mask':<5} {'null%':>6}  role")
    for r in rows:
        print(f"{r['name']:<{w}}  {r['kind']:<11} {'yes' if r['mask'] else '':<5} {r['null_rate']*100:>5.1f}%  {r['role']}")


def _print_report(rep: dict) -> None:
    print(f"\nfidelity: mean column distance {rep['mean_distance']}, correlation gap {rep['correlation_gap']}")
    for c in sorted(rep["columns"], key=lambda c: -c["distance"])[:8]:
        print(f"  {c['column']:<30} {c['metric']:<7} {c['distance']:<7} null_gap {c['null_gap']}")
    for b in rep["broken_dependencies"]:
        print(f"  broken dependency: {b['child']} <- {b['parent']} ({b['violating_parent_share']})")
    for r in rep.get("rules", []):
        print(f"  rule {r['rule']}: broken in {r['real_violation_share']:.2%} of real rows, "
              f"{r['synthetic_violation_share']:.2%} of synthetic rows")
    p = rep["privacy"]
    print(f"privacy: {p['verbatim_real_rows']} synthetic rows ({p['verbatim_share']:.2%}) equal a real row")
    for m in p["masked_columns"]:
        print(f"  masked {m['column']}: {m['synthetic_rows_with_real_value']} rows carry a real value")


def main(argv=None) -> int:
    try:
        return _main(argv)
    except (OSError, ValueError) as exc:  # bad path, locked file, bad schema ...: a message, not a traceback
        raise SystemExit(f"kembaran: error: {exc}") from None


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kembaran", description=__doc__)
    ap.add_argument("--version", action="version", version=f"kembaran {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("profile", help="learn a profile.json from a real sample")
    _add_profile_args(p)
    p.add_argument("-o", "--out", required=True, help="profile.json to write")
    p.add_argument("--seed", type=int)

    p = sub.add_parser("generate", help="draw synthetic rows from a profile.json")
    p.add_argument("profile")
    p.add_argument("-n", "--rows", type=int, help="rows to generate (default: rows profiled)")
    p.add_argument("-o", "--out", required=True, help=".csv .parquet .jsonl .xlsx")
    p.add_argument("--seed", type=int)

    p = sub.add_parser("run", help="profile + generate (+ report) in one go")
    _add_profile_args(p)
    p.add_argument("-n", "--rows", type=int)
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--save-profile", help="also keep the profile.json here")
    p.add_argument("--report", action="store_true", help="print fidelity + privacy report")
    p.add_argument("--seed", type=int)

    p = sub.add_parser("from-schema", help="generate from a schema file alone - no sample needed")
    p.add_argument("schema")
    p.add_argument("-n", "--rows", type=int, help="rows (default: `rows:` in the schema, else 1000)")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--save-profile")

    p = sub.add_parser("compare", help="fidelity + privacy report for an existing synthetic file")
    p.add_argument("sample")
    p.add_argument("synthetic")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("inspect", help="show what a profile.json contains")
    p.add_argument("profile")

    a = ap.parse_args(argv)
    if a.cmd == "profile":
        prof = profile_dataframe(read_sample(a.sample, sheet=a.sheet), _opts(a))
        save_profile(prof, a.out)
        _print_summary(prof)
        print(f"\nprofile written to {a.out} ({prof['profiled_rows']} sample rows)")
    elif a.cmd == "generate":
        prof = load_profile(a.profile)
        write_table(generate(prof, a.rows, a.seed), a.out)
        print(f"wrote {a.out}")
    elif a.cmd == "run":
        real = read_sample(a.sample, sheet=a.sheet)
        prof = profile_dataframe(real, _opts(a))
        if a.save_profile:
            save_profile(prof, a.save_profile)
        fake = generate(prof, a.rows, a.seed)
        write_table(fake, a.out)
        _print_summary(prof)
        print(f"\nwrote {len(fake)} rows to {a.out}")
        if a.report:
            _print_report(evaluate(real, fake, prof))
    elif a.cmd == "from-schema":
        prof = profile_from_schema(load_schema(a.schema), seed=a.seed or 0)
        if a.save_profile:
            save_profile(prof, a.save_profile)
        fake = generate(prof, a.rows, a.seed)
        write_table(fake, a.out)
        _print_summary(prof)
        print(f"\nwrote {len(fake)} rows to {a.out}")
    elif a.cmd == "compare":
        real = read_sample(a.sample)
        fake = read_sample(a.synthetic)
        rep = evaluate(real, fake, profile_dataframe(real))
        print(json.dumps(rep, indent=2)) if a.json else _print_report(rep)
    elif a.cmd == "inspect":
        _print_summary(load_profile(a.profile))
    return 0


if __name__ == "__main__":
    sys.exit(main())
