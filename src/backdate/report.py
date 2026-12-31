"""A self-contained HTML report comparing models with each other, the benchmarks and reality."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .experiment import Experiment


def write(exp: Experiment, scores: dict) -> Path:
    moment = datetime.fromisoformat(scores["as_of"])
    data = {**scores, "asOfText": f"{moment:%B} {moment.day}, {moment.year}"}
    # "</" would end the script element early if a thesis happened to contain it.
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = (Path(__file__).parent / "report.html").read_text().replace("__DATA__", payload)
    path = exp.dir / "report.html"
    path.write_text(page)
    return path
