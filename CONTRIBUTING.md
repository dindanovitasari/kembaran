# Contributing

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` elsewhere
pip install -e ".[dev]"
pytest
```

- Open an issue before a large change.
- Add a test for every behaviour change. Tests use invented data only.
- Never commit real samples, profiles or generated output.
- Core dependencies stay at pandas and numpy; anything else is an optional extra.
- Contributions are licensed under the [MIT License](LICENSE).

Security problems: see [SECURITY.md](SECURITY.md), not the issue tracker.
