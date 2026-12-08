# Security policy

## Reporting a vulnerability

Please do not open a public issue. Use **Security > Report a vulnerability** on the GitHub repository
(private vulnerability reporting). Include the version or commit, steps to reproduce with made-up data,
and what you expected to happen. Never attach real data or a profile learned from real data.

## What to expect from kembaran

kembaran reduces what a synthetic dataset reveals. It does not guarantee anonymity.

- Columns are masked by **column name** or by your `--mask` / schema choice. Personal values in a column
  with an unremarkable name are kept as they are.
- A misspelled name in `--mask` is ignored without a warning. Check the `mask` column in the summary.
- Unmasked categorical values, and the distribution of unmasked numbers and dates, are real. Treat
  `profile.json` and the output as being as sensitive as those columns.
- `--min-count` removes rare *combinations* of categorical values, not rare individual values.
- Check the privacy block of the report (`--report`) before sharing output.

## Web UI

The web UI has no authentication. It listens on loopback addresses only and is meant for one user on
their own machine. Do not expose it through a proxy, tunnel or port forward.

Only the latest version is supported.
