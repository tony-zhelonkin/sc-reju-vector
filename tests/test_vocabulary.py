import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(
    r"\b(?:young|old|older|age|aged|metr|rapa|rapamycin)\b"
    r"|\b(?:aging|rejuven|treatment|control|senescen|methionin)\w*",
    re.IGNORECASE,
)


def _vocabulary_findings(*, split_identifiers=False):
    files = [ROOT / "README.md"]
    files.extend((ROOT / "docs").glob("*.md"))
    files.extend(
        path for path in (ROOT / "src").rglob("*")
        if path.is_file() and not (path.suffix == ".pyc" and path.parent.name == "__pycache__")
    )
    findings = []
    for path in sorted(files):
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if split_identifiers:
                line = line.replace("_", " ")
            for match in FORBIDDEN.finditer(line):
                findings.append(f"{path.relative_to(ROOT)}:{number}: {match.group()}")
    return findings


def test_vocabulary():
    findings = _vocabulary_findings()
    assert not findings, "\n".join(findings)


def test_vocabulary_inside_snake_case():
    findings = _vocabulary_findings(split_identifiers=True)
    assert not findings, "\n".join(findings)


@pytest.mark.parametrize("word", [
    "young", "old", "older", "age", "Aged", "metr", "rapa", "rapamycin", "aging",
    "rejuvenated", "treatments", "controlled", "senescence", "methionine",
])
def test_matcher_rejects_word(word):
    assert FORBIDDEN.fullmatch(word)


@pytest.mark.parametrize("word", ["threshold", "metric", "image"])
def test_matcher_allows_word(word):
    assert FORBIDDEN.search(word) is None
