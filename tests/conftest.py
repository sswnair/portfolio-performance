"""Shared fixtures. Everything here is real: the sample in data/sample, parsed
from WSIB's reports, and excerpts of those reports in tests/fixtures."""

from __future__ import annotations

import json
import pathlib

import pytest

FIXTURES = pathlib.Path(__file__).parent / "fixtures"


def words(name: str) -> list[dict]:
    """Words with their positions from one page of a WSIB quarterly report,
    as pdfplumber reads them (tests/fixtures/<report>_page<n>_words.json)."""
    return json.loads((FIXTURES / f"{name}_words.json").read_text())


@pytest.fixture(scope="session")
def sample():
    from portfolio_performance import data

    return data.load_sample()


@pytest.fixture(scope="session")
def review(sample):
    from portfolio_performance import pipeline

    return pipeline.run(sample)
