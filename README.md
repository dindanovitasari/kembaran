# kembaran - synthetic data from a real sample

Learn the shape of a small real dataset (distributions, hierarchies, correlations, nulls, formats), then
generate as many look-alike rows as you need. Names and ids are replaced by fake values. A profile.json
holds no rows, but unmasked columns keep their real distribution, so treat it as being as sensitive as the
sample. Works for any tabular data; a schema file adapts it to your use case.

```
src/kembaran/        engine + CLI   (pandas + numpy only)
src/kembaran/web/    local web UI   (stdlib http.server, no extra deps)
tests/               pytest suite   (pip install -e ".[dev]" && pytest)
```

## Install

```bash
pip install kembaran            # adds the `kembaran` and `kembaran-web` commands
pip install "kembaran[all]"     # + parquet (pyarrow), xlsx (openpyxl), YAML schemas (pyyaml)
```

Needs only pandas and numpy; the extras are optional (`[parquet]`, `[xlsx]`, `[yaml]` one by one).
Without them, `.parquet` / `.xlsx` files and YAML schemas are unavailable; CSV, JSONL and JSON schemas always work.
Check the install with `kembaran --version`.

From a clone, for development:

```bash
pip install -e ".[dev]"    # editable + test tools
```

## CLI

```bash
# one shot: profile + generate + fidelity/privacy report
kembaran run sample.xlsx -n 100000 -o fake.parquet --report --seed 42

# two steps: the profile.json is all the generator needs, the sample can stay behind
kembaran profile sample.csv -o profile.json
kembaran inspect  profile.json
kembaran generate profile.json -n 1000000 -o fake.csv
kembaran compare  sample.csv fake.csv
```

Useful flags: `--mask a,b` / `--unmask a,b` (override the name-based auto mask), `--min-count K`
(drop rare categorical combinations), `--no-dependencies` (independent columns), `--sheet`.
Output type follows the extension: `.csv .parquet .jsonl .xlsx`.

## Web UI

```bash
kembaran-web            # http://127.0.0.1:8765
```

Upload a sample (or a saved profile.json) -> review how each column was understood and toggle masking
-> preview with fidelity check -> download csv / parquet / jsonl / xlsx.
The sample is kept in memory only, the server binds to localhost and rejects non-local Host/Origin.

## Making it fit any use case: schema file

Nothing in the engine is tied to one dataset: kinds, formats, hierarchies and distributions are all learned
from the sample. An optional `schema.yaml` (or `.json`) overrides or extends that per column - see
[src/kembaran/schema.example.yaml](https://github.com/dindanovitasari/kembaran/blob/main/src/kembaran/schema.example.yaml).

```bash
kembaran run sample.csv -n 50000 -o fake.csv --schema schema.yaml   # learn + override
kembaran from-schema schema.yaml -n 50000 -o fake.csv               # no sample at all
```

### No sample at all

`from-schema` has nothing to learn from, so every column must say how to be filled: `values`, `range`
(or `dist` + `mean` + `std`), `formula` or `pattern`. [schema.example.yaml](https://github.com/dindanovitasari/kembaran/blob/main/src/kembaran/schema.example.yaml)
is for the with-sample mode and fails here. A minimal working file:

```yaml
rows: 1000
columns:
  region:     {values: {Jawa: 0.5, Sumatera: 0.3, Bali: 0.2}}
  quantity:   {range: [1, 20], int: true}
  unit_price: {kind: numeric, dist: lognormal, mean: 50000, std: 20000, round_to: 1000, int: true}
  total:      {formula: "quantity * unit_price", int: true}
  order_id:   {pattern: "ORD-{seq:6}"}
  order_date: {kind: date, format: "%Y-%m-%d", range: ["2026-01-01", "2026-12-31"]}
```

| Key (per column) | Effect |
| --- | --- |
| `kind` / `format` | force categorical / numeric / date / text, give the date format |
| `mask` | `none`, `shape`, `name`, `hash` (or true/false) |
| `values` | fixed categorical distribution, `{value: weight}` or a list |
| `range`, `round_to`, `null_rate`, `unique` | clip, rounding step, null share, unique values |
| `parent` | force a dependency on another categorical column, or `none` to forbid one |
| `formula` | derived numeric column (`qty * price`, `where(a > b, a, b)`); whitelist parser, never `eval` |
| `pattern` | text template with `{seq:6}` `{digits:N}` `{alpha:N}` `{col:other}` |
| `dist`, `mean`, `std`, `int`, `decimals` | numeric distribution for columns that have no sample (uniform / normal / lognormal) |

`defaults` holds `locale` (id_ID, en_US), `auto_mask`, and `mask_hints` / `id_hints` / `date_hints`, which
replace the built-in column-name regexes. In the web UI the same YAML goes in the "Schema overrides" box,
or in the "No sample" box to build everything from the schema. The "Column editor" in the profile step fills
that box for you (kind, mask, parent, range, rounding, null %, formula, pattern, business rules) and
"Download schema.json" saves it for the CLI. Editing the box by hand and then using the editor replaces your
text, after a confirmation.

### Business rules

Columns are drawn independently unless a dependency or correlation links them, so a rule that holds in the
real data (`posting_date >= join_date`, `paid <= total`) can break in the output. `rules:` lists expressions
over numeric or date columns (dates compare as time) and a repair for rows that break them:

```yaml
rules:
  - posting_date >= join_date                                    # swaps the two values on violating rows
  - {expr: "discount <= price", fix: null, column: discount}     # blanks one column instead
```

- `fix: swap` is the default for `a >= b` style rules. Both columns must be the same kind (and date format).
  Equal values still violate a strict `>` or `<`, so write `>=` / `<=`.
- Any other expression needs `fix: null` and the `column` to blank.
- Rows with an empty value in a referenced column are never counted as violations.
- Rules run after formulas and patterns, so a column swapped by a rule should not feed a formula.
- `compare` / `--report` print how often each rule breaks in the real vs the synthetic rows.

## What is preserved

| Aspect | How |
| --- | --- |
| Value distributions | categorical frequencies, numeric/date empirical quantiles |
| Formats | date format strings, int vs float, rounding step (e.g. prices in 1000s), id shapes |
| Hierarchies | functional dependencies: `site_code -> site_desc -> area`, `agent_id -> name, join_date` |
| Categorical co-occurrence | root categorical columns sampled as joint combinations |
| Numeric drivers | price / quantity / nulls conditioned on the best-explaining category (article, ...) |
| Numeric correlation | Gaussian copula on within-group ranks |
| Derived dates | `year_month` re-formatted from `posting_date` |
| Nulls | per-column, per driver group |

## What is not preserved (by design or limit)

- Anything keyed on an unmasked identifier cannot be reproduced exactly: sequences, per-row relations like
  `total = qty * price`, ids embedded in other ids (`POS/M010/...` vs `site_code`).
- Time series structure (trend, weekday seasonality) beyond the overall date distribution.
- Columns with more than `--max-categories` distinct values become random patterns of the same shape.

## Privacy

Names, ids, msisdn-like columns (by column name) are pseudonymised 1:1 before the profile is written;
free text and id columns store only character-class patterns. A masked numeric column is pseudonymised like an
id (it no longer works as a measure), and masked dates are shifted by a random offset per value.
CSV and XLSX output prefixes `'` to text that a spreadsheet would run as a formula.
The web UI only binds to loopback addresses. Unmasked categorical columns
(store names, areas, plan names) keep their real values, because that is the point. Check the privacy block of
the report (`verbatim_real_rows`, masked-column collisions) before sharing output outside the team.

## Contributing, security, license

See [CONTRIBUTING.md](https://github.com/dindanovitasari/kembaran/blob/main/CONTRIBUTING.md), [SECURITY.md](https://github.com/dindanovitasari/kembaran/blob/main/SECURITY.md) and [CHANGELOG.md](https://github.com/dindanovitasari/kembaran/blob/main/CHANGELOG.md).
Released under the [MIT License](https://github.com/dindanovitasari/kembaran/blob/main/LICENSE).
