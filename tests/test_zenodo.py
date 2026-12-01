"""`.zenodo.json` — the metadata Zenodo archives each GitHub release under.

When both files exist, Zenodo reads only `.zenodo.json` and ignores `CITATION.cff`,
while GitHub's "Cite this repository" reads only `CITATION.cff`. Two files that say
the same thing drift apart unless something checks them against each other.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
ZENODO = json.loads((REPO / ".zenodo.json").read_text())
CFF = yaml.safe_load((REPO / "CITATION.cff").read_text())
PROJECT = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]


def test_it_describes_software_under_the_package_licence() -> None:
    assert ZENODO["upload_type"] == "software"
    assert ZENODO["license"] == PROJECT["license"].lower() == CFF["license"].lower()


def test_it_has_no_version() -> None:
    """Zenodo takes the version from the release tag. A version written here is one
    more place to bump by hand, and releases are cut by tag only."""
    assert "version" not in ZENODO


def test_the_creators_are_the_citation_authors() -> None:
    cff = [f"{a['family-names']}, {a['given-names']}" for a in CFF["authors"]]
    assert [c["name"] for c in ZENODO["creators"]] == cff


def test_the_creators_have_the_citation_orcids() -> None:
    """Zenodo wants the bare iD, CITATION.cff the full URL; same person either way."""
    cff = [a.get("orcid", "").removeprefix("https://orcid.org/") for a in CFF["authors"]]
    assert [c.get("orcid", "") for c in ZENODO["creators"]] == cff


def test_the_title_and_keywords_match_the_citation() -> None:
    assert ZENODO["title"] == CFF["title"]
    assert ZENODO["keywords"] == CFF["keywords"]


def test_the_survey_is_referenced_by_the_same_doi() -> None:
    dois = {r["identifier"] for r in ZENODO["related_identifiers"] if r["scheme"] == "doi"}
    assert dois == {r["doi"] for r in CFF["references"]}
