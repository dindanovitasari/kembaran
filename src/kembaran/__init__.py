"""Synthetic data from a real sample: profile once, generate any number of rows.

    from kembaran import read_sample, profile_dataframe, generate
    real = read_sample("sample.csv")
    prof = profile_dataframe(real)   # no rows, but unmasked columns keep real distributions
    fake = generate(prof, n_rows=100_000, seed=1)
"""
from importlib.metadata import PackageNotFoundError, version as _version

from .evaluate import evaluate
from .generate import generate
from .profile import (ProfileOptions, dumps_profile, load_profile, profile_dataframe, profile_from_schema,
                      save_profile, summarize)
from .schema import load_schema
from .readers import read_sample

try:
    __version__ = _version("kembaran")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "unknown"

__all__ = ["__version__", "ProfileOptions", "dumps_profile", "evaluate", "generate", "load_profile", "load_schema", "profile_dataframe", "profile_from_schema",
           "read_sample", "save_profile", "summarize"]
