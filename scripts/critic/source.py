"""Read rows of the public set from its parquet shards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def shards(paths: list[Path]) -> list[tuple[str, dict[str, Any]]]:
    """Every row of the shards, each with the name of the part of the set it came from (harness/model/split)."""
    out = []
    for path in paths:
        part = "/".join(path.parts[-4:-1])
        for row in pq.read_table(path).to_pylist():
            out.append((part, row))
    return out
