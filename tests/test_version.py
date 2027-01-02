"""The release version is written in files that cannot read it from the package."""

from __future__ import annotations

import re
from pathlib import Path

from stockpredictor import __version__

ROOT = Path(__file__).resolve().parent.parent


def test_citation_and_changelog_match_the_package_version():
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert re.search(r"^version: (.+)$", citation, re.M).group(1) == __version__

    # The newest released section, and the link for its heading.
    changelog = (ROOT / "docs" / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(r"^## \[(\d.*?)\]", changelog, re.M).group(1) == __version__
    assert f"[{__version__}]: " in changelog
    assert f"compare/v{__version__}...HEAD" in changelog
