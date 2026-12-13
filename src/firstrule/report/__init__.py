"""Build the team report: one self-contained web page from a results file."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path


def build_report(results: dict, path: str | Path = "report.html") -> Path:
    """Write the report page for ``results`` (as produced by the results builder) to ``path``."""
    template = files(__package__).joinpath("template.html").read_text(encoding="utf-8")
    data = json.dumps(results, separators=(",", ":")).replace("</", "<\\/")
    out = Path(path)
    out.write_text(template.replace("__DATA__", data), encoding="utf-8")
    return out
